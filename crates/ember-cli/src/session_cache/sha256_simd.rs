//! Runtime-dispatched FIPS 180-4 SHA-256 engine for [`super::BlockChain`].
//!
//! Uses a standard 2-stage cryptographic SHA-256 Merkle-Chain:
//! 1. **Parallel-friendly leaf hash (Stage 1):**
//!    `leaf_i = SHA256(LEAF_PREFIX_64 || token_le_bytes(block_i))`
//!    Because every block leaf is independent, Stage 1 accelerates across
//!    blocks via:
//!    - Hardware `SHA-NI` (via `sha2::Sha256`'s `cpufeatures` dispatch when
//!      `is_x86_feature_detected!("sha")` is true, e.g. AMD Zen 3/4 and Intel
//!      Ice Lake+), OR
//!    - Zen-3-safe **8-way parallel AVX2 SHA-256** (pure AVX2, zero AVX-512,
//!      gated behind `is_x86_feature_detected!("avx2")`, e.g. Intel
//!      Skylake / Cascade Lake), fused directly into an L1-resident 8-block
//!      stack tile (`256 B`, zero intermediate heap allocations and zero OS
//!      thread spawns so C=1024 and 4-rank concurrent admission stay
//!      contention-free), OR
//!    - Exact scalar FIPS 180-4 SHA-256 fallback on all other targets.
//! 2. **Single-block chain step (Stage 2):**
//!    `h_i = SHA256(CHAIN_PREFIX_32 || domain_32 || index_le[..8] || prev[..24] || leaf_i[..23])`
//!    Pre-absorbing the 64-byte `(CHAIN_PREFIX_32 || domain_32)` header once
//!    per chain leaves exactly `55` payload bytes (`8 + 24 + 23`), which fits
//!    in **one single** 64-byte SHA-256 compression block per page (a `10×`
//!    reduction in serial compression blocks vs hashing the full 512-byte
//!    token block serially), with full 64-bit block indices, `192`-bit (`2^96`)
//!    internal chaining, and `184`-bit (`2^92`) leaf collision resistance
//!    (strictly stronger than `BlockDigest`'s `128`-bit `2^64` bound).
//!    Because `index_le[..8]`, `prev[..24]`, and `leaf_i[..23]` are 32-bit
//!    word-aligned, `prev` and `leaf_i` stay in native SHA-256 `u32` words
//!    across consecutive blocks with zero byte-swap round-trips, and Stage 2
//!    dispatches to a batched `bmi1+bmi2` (`rorx`/`andn`) compressor on x86-64
//!    CPUs without hardware `SHA-NI`.
//!
//! Every ISA path (`SHA-NI`, fused `AVX2+BMI1+BMI2`, `AVX2`, `BMI1+BMI2`,
//! scalar) produces 100% bit-identical FIPS 180-4 SHA-256 digests, verified by
//! differential tests against `sha2::Sha256`.

use std::sync::OnceLock;

use sha2::{Digest, Sha256};

use super::{BlockDigest, CHECKPOINT_BLOCKS};

/// Standard FIPS 180-4 SHA-256 initial hash values.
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

/// Standard FIPS 180-4 SHA-256 round constants.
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

/// Fixed 64-byte domain-separation block for Stage-1 leaf hashes.
pub(super) const LEAF_PREFIX_64: [u8; 64] = {
    let tag = b"ember-session-leaf-v2";
    let mut buf = [0u8; 64];
    let mut i = 0;
    while i < tag.len() {
        buf[i] = tag[i];
        i += 1;
    }
    buf
};

/// Fixed 32-byte domain-separation prefix for Stage-2 chain steps (paired with
/// the 32-byte `domain` to form one exact 64-byte SHA-256 midstate block).
pub(super) const CHAIN_PREFIX_32: [u8; 32] = {
    let tag = b"ember-session-prefix-v2";
    let mut buf = [0u8; 32];
    let mut i = 0;
    while i < tag.len() {
        buf[i] = tag[i];
        i += 1;
    }
    buf
};

/// Standard KV page block width accelerated by the specialized 9-block fast path.
const PAGE_128_TOKENS: usize = 128;

/// Total message bit length for `LEAF_PREFIX_64 (64B) || 128 * u32 (512B)`.
const LEAF_128_BIT_LEN: u32 = (64 + PAGE_128_TOKENS as u32 * 4) * 8;

/// Total message bit length for `CHAIN_PREFIX_32 (32B) || domain (32B) || 55B`.
const CHAIN_STEP_BIT_LEN: u32 = (64 + 55) * 8;

/// Compile-time precomputed `SHA256_K[r] + W[r]` schedule for the constant 9th
/// FIPS 180-4 padding block of a 128-token leaf (`0x80 || zeros || 4608u32`).
/// Eliminates 100% of message-schedule computation on the 9th block.
const LEAF_128_PAD_KW: [u32; 64] = {
    let mut w = [0u32; 64];
    w[0] = 0x8000_0000;
    w[15] = LEAF_128_BIT_LEN;
    let mut i = 16;
    while i < 64 {
        let w15 = w[i - 15];
        let w2 = w[i - 2];
        let s0 = w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3);
        let s1 = w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
        i += 1;
    }
    let mut kw = [0u32; 64];
    let mut j = 0;
    while j < 64 {
        kw[j] = SHA256_K[j].wrapping_add(w[j]);
        j += 1;
    }
    kw
};

/// Cached CPU feature flags for runtime SHA-256 dispatch (evaluated once).
#[derive(Clone, Copy, PartialEq, Eq)]
struct CpuDispatch {
    sha_ni: bool,
    avx2: bool,
    bmi12: bool,
}

#[inline]
fn cpu_dispatch() -> CpuDispatch {
    static DISPATCH: OnceLock<CpuDispatch> = OnceLock::new();
    *DISPATCH.get_or_init(|| {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let sha_ni = std::is_x86_feature_detected!("sha")
                && std::is_x86_feature_detected!("ssse3")
                && std::is_x86_feature_detected!("sse4.1");
            let avx2 = std::is_x86_feature_detected!("avx2");
            let bmi12 =
                std::is_x86_feature_detected!("bmi1") && std::is_x86_feature_detected!("bmi2");
            CpuDispatch {
                sha_ni,
                avx2,
                bmi12,
            }
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            CpuDispatch {
                sha_ni: false,
                avx2: false,
                bmi12: false,
            }
        }
    })
}

/// Precomputed `compress_block(SHA256_IV, LEAF_PREFIX_64)` midstate.
#[inline]
fn leaf_prefix_state() -> [u32; 8] {
    static STATE: OnceLock<[u32; 8]> = OnceLock::new();
    *STATE.get_or_init(|| compress_block_bytes_scalar(SHA256_IV, &LEAF_PREFIX_64))
}

/// Precomputed `Sha256` midstate after absorbing `LEAF_PREFIX_64` (used on
/// hardware `SHA-NI` CPUs where `sha2` dispatches directly to `sha256rnds2`,
/// and for arbitrary non-128 block widths).
#[inline]
fn leaf_prefix_sha2() -> &'static Sha256 {
    static BASE: OnceLock<Sha256> = OnceLock::new();
    BASE.get_or_init(|| {
        let mut h = Sha256::new();
        h.update(LEAF_PREFIX_64);
        h
    })
}

/// Parse a 32-byte big-endian SHA-256 digest into its 8 native `u32` words.
#[inline(always)]
fn bytes_to_state(bytes: &[u8; 32]) -> [u32; 8] {
    [
        u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
        u32::from_be_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
        u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]),
        u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]),
        u32::from_be_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]),
        u32::from_be_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]),
    ]
}

/// Serialize an 8-word SHA-256 state to its standard 32-byte big-endian digest.
#[inline(always)]
fn state_to_bytes(state: [u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, word) in state.into_iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Append a completed Stage-2 digest state to `hashes` (and `checkpoint_halves`
/// on every `CHECKPOINT_BLOCKS`-th block).
#[inline(always)]
fn push_state_step(
    state: [u32; 8],
    hashes: &mut Vec<BlockDigest>,
    checkpoint_halves: &mut Vec<BlockDigest>,
) {
    let mut step = [0u8; 16];
    step[0..4].copy_from_slice(&state[0].to_be_bytes());
    step[4..8].copy_from_slice(&state[1].to_be_bytes());
    step[8..12].copy_from_slice(&state[2].to_be_bytes());
    step[12..16].copy_from_slice(&state[3].to_be_bytes());
    hashes.push(step);
    if hashes.len().is_multiple_of(CHECKPOINT_BLOCKS) {
        let mut half = [0u8; 16];
        half[0..4].copy_from_slice(&state[4].to_be_bytes());
        half[4..8].copy_from_slice(&state[5].to_be_bytes());
        half[8..12].copy_from_slice(&state[6].to_be_bytes());
        half[12..16].copy_from_slice(&state[7].to_be_bytes());
        checkpoint_halves.push(half);
    }
}

/// Build the 16 word-aligned FIPS 180-4 message words for one Stage-2 chain
/// step: `index_le[..8] || prev[..24] || leaf[..23] || 0x80 || 0..0 || 952u32`.
#[inline(always)]
fn build_chain_words(index: usize, prev: &[u32; 8], leaf: &[u32; 8]) -> [u32; 16] {
    let idx = index as u64;
    [
        (idx as u32).swap_bytes(),
        ((idx >> 32) as u32).swap_bytes(),
        prev[0],
        prev[1],
        prev[2],
        prev[3],
        prev[4],
        prev[5],
        leaf[0],
        leaf[1],
        leaf[2],
        leaf[3],
        leaf[4],
        (leaf[5] & 0xFFFF_FF00) | 0x80,
        0,
        CHAIN_STEP_BIT_LEN,
    ]
}

/// DSB uop-cache-friendly 16-round-looped FIPS 180-4 SHA-256 block compressor
/// with critical-path-scheduled round additions (`hkw = h + k + w`,
/// `t1 = (hkw + ch) + s1`) so `w0..w15` and `a..h` stay in registers while
/// keeping machine code compact enough to fit inside x86 decoded uop caches.
macro_rules! sha256_compress_words {
    ($state:expr, $w:expr) => {{
        let [mut w0, mut w1, mut w2, mut w3, mut w4, mut w5, mut w6, mut w7, mut w8, mut w9, mut w10, mut w11, mut w12, mut w13, mut w14, mut w15] =
            $w;
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = $state;

        macro_rules! r1 {
            ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $k:expr, $wv:expr) => {{
                let hkw = $h.wrapping_add($k).wrapping_add($wv);
                let s1 = $e.rotate_right(6) ^ $e.rotate_right(11) ^ $e.rotate_right(25);
                let ch = ($e & $f) ^ ((!$e) & $g);
                let t1 = hkw.wrapping_add(ch).wrapping_add(s1);
                let s0 = $a.rotate_right(2) ^ $a.rotate_right(13) ^ $a.rotate_right(22);
                let maj = ($a & $b) | ($c & ($a | $b));
                $d = $d.wrapping_add(t1);
                $h = t1.wrapping_add(s0.wrapping_add(maj));
            }};
        }

        macro_rules! sched {
            ($cur:ident, $p1:ident, $p9:ident, $p14:ident) => {{
                let s0 = $p1.rotate_right(7) ^ $p1.rotate_right(18) ^ ($p1 >> 3);
                let s1 = $p14.rotate_right(17) ^ $p14.rotate_right(19) ^ ($p14 >> 10);
                $cur = $cur
                    .wrapping_add($p9)
                    .wrapping_add(s0)
                    .wrapping_add(s1);
            }};
        }

        // Rounds 0..16
        r1!(a, b, c, d, e, f, g, h, SHA256_K[0], w0);
        r1!(h, a, b, c, d, e, f, g, SHA256_K[1], w1);
        r1!(g, h, a, b, c, d, e, f, SHA256_K[2], w2);
        r1!(f, g, h, a, b, c, d, e, SHA256_K[3], w3);
        r1!(e, f, g, h, a, b, c, d, SHA256_K[4], w4);
        r1!(d, e, f, g, h, a, b, c, SHA256_K[5], w5);
        r1!(c, d, e, f, g, h, a, b, SHA256_K[6], w6);
        r1!(b, c, d, e, f, g, h, a, SHA256_K[7], w7);
        r1!(a, b, c, d, e, f, g, h, SHA256_K[8], w8);
        r1!(h, a, b, c, d, e, f, g, SHA256_K[9], w9);
        r1!(g, h, a, b, c, d, e, f, SHA256_K[10], w10);
        r1!(f, g, h, a, b, c, d, e, SHA256_K[11], w11);
        r1!(e, f, g, h, a, b, c, d, SHA256_K[12], w12);
        r1!(d, e, f, g, h, a, b, c, SHA256_K[13], w13);
        r1!(c, d, e, f, g, h, a, b, SHA256_K[14], w14);
        r1!(b, c, d, e, f, g, h, a, SHA256_K[15], w15);

        // Rounds 16..64 (3 iterations of 16 rounds).
        let mut k0 = 16usize;
        while k0 < 64 {
            let ks = &SHA256_K[k0..k0 + 16];
            sched!(w0, w1, w9, w14);
            r1!(a, b, c, d, e, f, g, h, ks[0], w0);
            sched!(w1, w2, w10, w15);
            r1!(h, a, b, c, d, e, f, g, ks[1], w1);
            sched!(w2, w3, w11, w0);
            r1!(g, h, a, b, c, d, e, f, ks[2], w2);
            sched!(w3, w4, w12, w1);
            r1!(f, g, h, a, b, c, d, e, ks[3], w3);
            sched!(w4, w5, w13, w2);
            r1!(e, f, g, h, a, b, c, d, ks[4], w4);
            sched!(w5, w6, w14, w3);
            r1!(d, e, f, g, h, a, b, c, ks[5], w5);
            sched!(w6, w7, w15, w4);
            r1!(c, d, e, f, g, h, a, b, ks[6], w6);
            sched!(w7, w8, w0, w5);
            r1!(b, c, d, e, f, g, h, a, ks[7], w7);
            sched!(w8, w9, w1, w6);
            r1!(a, b, c, d, e, f, g, h, ks[8], w8);
            sched!(w9, w10, w2, w7);
            r1!(h, a, b, c, d, e, f, g, ks[9], w9);
            sched!(w10, w11, w3, w8);
            r1!(g, h, a, b, c, d, e, f, ks[10], w10);
            sched!(w11, w12, w4, w9);
            r1!(f, g, h, a, b, c, d, e, ks[11], w11);
            sched!(w12, w13, w5, w10);
            r1!(e, f, g, h, a, b, c, d, ks[12], w12);
            sched!(w13, w14, w6, w11);
            r1!(d, e, f, g, h, a, b, c, ks[13], w13);
            sched!(w14, w15, w7, w12);
            r1!(c, d, e, f, g, h, a, b, ks[14], w14);
            sched!(w15, w0, w8, w13);
            r1!(b, c, d, e, f, g, h, a, ks[15], w15);
            k0 += 16;
        }

        [
            $state[0].wrapping_add(a),
            $state[1].wrapping_add(b),
            $state[2].wrapping_add(c),
            $state[3].wrapping_add(d),
            $state[4].wrapping_add(e),
            $state[5].wrapping_add(f),
            $state[6].wrapping_add(g),
            $state[7].wrapping_add(h),
        ]
    }};
}

/// Scalar FIPS 180-4 compression of the constant 9th padding block of a
/// 128-token leaf using [`LEAF_128_PAD_KW`] (zero message-schedule work).
macro_rules! sha256_compress_leaf128_pad {
    ($state:expr) => {{
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = $state;
        macro_rules! rp {
            ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $kw:expr) => {{
                let hk = $h.wrapping_add($kw);
                let s1 = $e.rotate_right(6) ^ $e.rotate_right(11) ^ $e.rotate_right(25);
                let ch = ($e & $f) ^ ((!$e) & $g);
                let t1 = hk.wrapping_add(ch).wrapping_add(s1);
                let s0 = $a.rotate_right(2) ^ $a.rotate_right(13) ^ $a.rotate_right(22);
                let maj = ($a & $b) | ($c & ($a | $b));
                $d = $d.wrapping_add(t1);
                $h = t1.wrapping_add(s0.wrapping_add(maj));
            }};
        }
        let mut r = 0usize;
        while r < 64 {
            let ks = &LEAF_128_PAD_KW[r..r + 8];
            rp!(a, b, c, d, e, f, g, h, ks[0]);
            rp!(h, a, b, c, d, e, f, g, ks[1]);
            rp!(g, h, a, b, c, d, e, f, ks[2]);
            rp!(f, g, h, a, b, c, d, e, ks[3]);
            rp!(e, f, g, h, a, b, c, d, ks[4]);
            rp!(d, e, f, g, h, a, b, c, ks[5]);
            rp!(c, d, e, f, g, h, a, b, ks[6]);
            rp!(b, c, d, e, f, g, h, a, ks[7]);
            r += 8;
        }
        [
            $state[0].wrapping_add(a),
            $state[1].wrapping_add(b),
            $state[2].wrapping_add(c),
            $state[3].wrapping_add(d),
            $state[4].wrapping_add(e),
            $state[5].wrapping_add(f),
            $state[6].wrapping_add(g),
            $state[7].wrapping_add(h),
        ]
    }};
}

/// Hash one 128-token leaf block into native `[u32; 8]` words using the
/// enclosing target's `sha256_compress_words!` instruction set.
macro_rules! hash_leaf_128_words_body {
    ($leaf_iv:expr, $block:expr) => {{
        debug_assert_eq!($block.len(), PAGE_128_TOKENS);
        let mut state = $leaf_iv;
        for chunk in $block.chunks_exact(16) {
            let w = [
                chunk[0].swap_bytes(),
                chunk[1].swap_bytes(),
                chunk[2].swap_bytes(),
                chunk[3].swap_bytes(),
                chunk[4].swap_bytes(),
                chunk[5].swap_bytes(),
                chunk[6].swap_bytes(),
                chunk[7].swap_bytes(),
                chunk[8].swap_bytes(),
                chunk[9].swap_bytes(),
                chunk[10].swap_bytes(),
                chunk[11].swap_bytes(),
                chunk[12].swap_bytes(),
                chunk[13].swap_bytes(),
                chunk[14].swap_bytes(),
                chunk[15].swap_bytes(),
            ];
            state = sha256_compress_words!(state, w);
        }
        sha256_compress_leaf128_pad!(state)
    }};
}

#[inline(always)]
fn compress_block_bytes_scalar(state: [u32; 8], block: &[u8; 64]) -> [u32; 8] {
    let mut w = [0u32; 16];
    for (i, dst) in w.iter_mut().enumerate() {
        let off = i * 4;
        *dst = u32::from_be_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
    }
    sha256_compress_words!(state, w)
}

/// Hash a single leaf block of arbitrary length (`LEAF_PREFIX_64 || tokens_le`)
/// using `sha2::Sha256` (which dispatches to hardware `SHA-NI` when available).
#[inline]
fn hash_leaf_generic_bytes(block: &[u32], scratch: &mut [u8; 512]) -> [u8; 32] {
    let mut hasher = leaf_prefix_sha2().clone();
    let mut chunks = block.chunks_exact(128);
    for chunk in &mut chunks {
        for (dst, &token) in scratch.chunks_exact_mut(4).zip(chunk) {
            dst.copy_from_slice(&token.to_le_bytes());
        }
        hasher.update(&scratch[..]);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let bytes = rem.len() * 4;
        for (dst, &token) in scratch[..bytes].chunks_exact_mut(4).zip(rem) {
            dst.copy_from_slice(&token.to_le_bytes());
        }
        hasher.update(&scratch[..bytes]);
    }
    hasher.finalize().into()
}

/// Hash a single leaf block split across `head ++ tail` using `sha2::Sha256`.
#[inline]
fn hash_leaf_split_generic_bytes(head: &[u32], tail: &[u32], scratch: &mut [u8; 512]) -> [u8; 32] {
    let mut hasher = leaf_prefix_sha2().clone();
    for part in [head, tail] {
        let mut chunks = part.chunks_exact(128);
        for chunk in &mut chunks {
            for (dst, &token) in scratch.chunks_exact_mut(4).zip(chunk) {
                dst.copy_from_slice(&token.to_le_bytes());
            }
            hasher.update(&scratch[..]);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let bytes = rem.len() * 4;
            for (dst, &token) in scratch[..bytes].chunks_exact_mut(4).zip(rem) {
                dst.copy_from_slice(&token.to_le_bytes());
            }
            hasher.update(&scratch[..bytes]);
        }
    }
    hasher.finalize().into()
}

/// Fused 8-way AVX2 Stage-1 + in-register Stage-2 body shared between
/// `avx2,bmi1,bmi2` and plain `avx2` targets. Keeps all 8 intermediate leaves
/// in an L1-resident 256-byte stack tile (`zero` heap allocations, `zero`
/// `vzeroupper` transitions across tiles, and `zero` byte-swap round-trips).
#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_endian = "little"
))]
macro_rules! impl_fused_128_avx2_body {
    ($leaf_iv:expr, $chain_mid:expr, $prev:expr, $tokens:expr, $hashes:expr, $checkpoints:expr) => {{
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        let iv_vec = [
            _mm256_set1_epi32($leaf_iv[0] as i32),
            _mm256_set1_epi32($leaf_iv[1] as i32),
            _mm256_set1_epi32($leaf_iv[2] as i32),
            _mm256_set1_epi32($leaf_iv[3] as i32),
            _mm256_set1_epi32($leaf_iv[4] as i32),
            _mm256_set1_epi32($leaf_iv[5] as i32),
            _mm256_set1_epi32($leaf_iv[6] as i32),
            _mm256_set1_epi32($leaf_iv[7] as i32),
        ];
        let bswap32 = _mm256_setr_epi8(
            3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10,
            9, 8, 15, 14, 13, 12,
        );

        macro_rules! transpose8x8 {
            ($r0:expr, $r1:expr, $r2:expr, $r3:expr, $r4:expr, $r5:expr, $r6:expr, $r7:expr) => {{
                let t0 = _mm256_unpacklo_epi32($r0, $r1);
                let t1 = _mm256_unpackhi_epi32($r0, $r1);
                let t2 = _mm256_unpacklo_epi32($r2, $r3);
                let t3 = _mm256_unpackhi_epi32($r2, $r3);
                let t4 = _mm256_unpacklo_epi32($r4, $r5);
                let t5 = _mm256_unpackhi_epi32($r4, $r5);
                let t6 = _mm256_unpacklo_epi32($r6, $r7);
                let t7 = _mm256_unpackhi_epi32($r6, $r7);

                let u0 = _mm256_unpacklo_epi64(t0, t2);
                let u1 = _mm256_unpackhi_epi64(t0, t2);
                let u2 = _mm256_unpacklo_epi64(t1, t3);
                let u3 = _mm256_unpackhi_epi64(t1, t3);
                let u4 = _mm256_unpacklo_epi64(t4, t6);
                let u5 = _mm256_unpackhi_epi64(t4, t6);
                let u6 = _mm256_unpacklo_epi64(t5, t7);
                let u7 = _mm256_unpackhi_epi64(t5, t7);

                [
                    _mm256_permute2x128_si256::<0x20>(u0, u4),
                    _mm256_permute2x128_si256::<0x20>(u1, u5),
                    _mm256_permute2x128_si256::<0x20>(u2, u6),
                    _mm256_permute2x128_si256::<0x20>(u3, u7),
                    _mm256_permute2x128_si256::<0x31>(u0, u4),
                    _mm256_permute2x128_si256::<0x31>(u1, u5),
                    _mm256_permute2x128_si256::<0x31>(u2, u6),
                    _mm256_permute2x128_si256::<0x31>(u3, u7),
                ]
            }};
        }

        macro_rules! rotr32 {
            ($v:expr, $r:literal, $l:literal) => {
                _mm256_or_si256(_mm256_srli_epi32::<$r>($v), _mm256_slli_epi32::<$l>($v))
            };
        }

        macro_rules! sha_round {
            ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $k:expr, $wv:expr) => {{
                let kvec = _mm256_set1_epi32($k as i32);
                let hkw = _mm256_add_epi32($h, _mm256_add_epi32(kvec, $wv));
                let sig1 = _mm256_xor_si256(
                    _mm256_xor_si256(rotr32!($e, 6, 26), rotr32!($e, 11, 21)),
                    rotr32!($e, 25, 7),
                );
                let ch = _mm256_xor_si256(_mm256_and_si256($e, $f), _mm256_andnot_si256($e, $g));
                let t1 = _mm256_add_epi32(_mm256_add_epi32(hkw, ch), sig1);
                let sig0 = _mm256_xor_si256(
                    _mm256_xor_si256(rotr32!($a, 2, 30), rotr32!($a, 13, 19)),
                    rotr32!($a, 22, 10),
                );
                let maj = _mm256_or_si256(
                    _mm256_and_si256($a, $b),
                    _mm256_and_si256($c, _mm256_or_si256($a, $b)),
                );
                $d = _mm256_add_epi32($d, t1);
                $h = _mm256_add_epi32(t1, _mm256_add_epi32(sig0, maj));
            }};
        }

        macro_rules! sha_round_kw {
            ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $kw:expr) => {{
                let kvec = _mm256_set1_epi32($kw as i32);
                let hk = _mm256_add_epi32($h, kvec);
                let sig1 = _mm256_xor_si256(
                    _mm256_xor_si256(rotr32!($e, 6, 26), rotr32!($e, 11, 21)),
                    rotr32!($e, 25, 7),
                );
                let ch = _mm256_xor_si256(_mm256_and_si256($e, $f), _mm256_andnot_si256($e, $g));
                let t1 = _mm256_add_epi32(_mm256_add_epi32(hk, ch), sig1);
                let sig0 = _mm256_xor_si256(
                    _mm256_xor_si256(rotr32!($a, 2, 30), rotr32!($a, 13, 19)),
                    rotr32!($a, 22, 10),
                );
                let maj = _mm256_or_si256(
                    _mm256_and_si256($a, $b),
                    _mm256_and_si256($c, _mm256_or_si256($a, $b)),
                );
                $d = _mm256_add_epi32($d, t1);
                $h = _mm256_add_epi32(t1, _mm256_add_epi32(sig0, maj));
            }};
        }

        macro_rules! expand_w {
            ($w:ident, $slot:literal, $p1:literal, $p9:literal, $p14:literal) => {{
                let w15 = $w[$p1];
                let w2 = $w[$p14];
                let ls0 = _mm256_xor_si256(
                    _mm256_xor_si256(rotr32!(w15, 7, 25), rotr32!(w15, 18, 14)),
                    _mm256_srli_epi32::<3>(w15),
                );
                let ls1 = _mm256_xor_si256(
                    _mm256_xor_si256(rotr32!(w2, 17, 15), rotr32!(w2, 19, 13)),
                    _mm256_srli_epi32::<10>(w2),
                );
                let nv = _mm256_add_epi32(
                    _mm256_add_epi32($w[$slot], ls0),
                    _mm256_add_epi32($w[$p9], ls1),
                );
                $w[$slot] = nv;
                nv
            }};
        }

        macro_rules! hash_8_leaves {
            ($base_ptr:expr, $tile:expr) => {{
                let mut state = iv_vec;
                for blk in 0..8usize {
                    let wo = blk * 16;
                    // SAFETY: Caller guarantees `$base_ptr` points to at least
                    // `8 * PAGE_128_TOKENS` readable `u32` tokens.
                    let lo = transpose8x8!(
                        _mm256_shuffle_epi8(
                            _mm256_loadu_si256($base_ptr.add(wo) as *const __m256i),
                            bswap32
                        ),
                        _mm256_shuffle_epi8(
                            _mm256_loadu_si256(
                                $base_ptr.add(PAGE_128_TOKENS + wo) as *const __m256i
                            ),
                            bswap32
                        ),
                        _mm256_shuffle_epi8(
                            _mm256_loadu_si256(
                                $base_ptr.add(2 * PAGE_128_TOKENS + wo) as *const __m256i
                            ),
                            bswap32
                        ),
                        _mm256_shuffle_epi8(
                            _mm256_loadu_si256(
                                $base_ptr.add(3 * PAGE_128_TOKENS + wo) as *const __m256i
                            ),
                            bswap32
                        ),
                        _mm256_shuffle_epi8(
                            _mm256_loadu_si256(
                                $base_ptr.add(4 * PAGE_128_TOKENS + wo) as *const __m256i
                            ),
                            bswap32
                        ),
                        _mm256_shuffle_epi8(
                            _mm256_loadu_si256(
                                $base_ptr.add(5 * PAGE_128_TOKENS + wo) as *const __m256i
                            ),
                            bswap32
                        ),
                        _mm256_shuffle_epi8(
                            _mm256_loadu_si256(
                                $base_ptr.add(6 * PAGE_128_TOKENS + wo) as *const __m256i
                            ),
                            bswap32
                        ),
                        _mm256_shuffle_epi8(
                            _mm256_loadu_si256(
                                $base_ptr.add(7 * PAGE_128_TOKENS + wo) as *const __m256i
                            ),
                            bswap32
                        )
                    );
                    let ho = wo + 8;
                    let hi = transpose8x8!(
                        _mm256_shuffle_epi8(
                            _mm256_loadu_si256($base_ptr.add(ho) as *const __m256i),
                            bswap32
                        ),
                        _mm256_shuffle_epi8(
                            _mm256_loadu_si256(
                                $base_ptr.add(PAGE_128_TOKENS + ho) as *const __m256i
                            ),
                            bswap32
                        ),
                        _mm256_shuffle_epi8(
                            _mm256_loadu_si256(
                                $base_ptr.add(2 * PAGE_128_TOKENS + ho) as *const __m256i
                            ),
                            bswap32
                        ),
                        _mm256_shuffle_epi8(
                            _mm256_loadu_si256(
                                $base_ptr.add(3 * PAGE_128_TOKENS + ho) as *const __m256i
                            ),
                            bswap32
                        ),
                        _mm256_shuffle_epi8(
                            _mm256_loadu_si256(
                                $base_ptr.add(4 * PAGE_128_TOKENS + ho) as *const __m256i
                            ),
                            bswap32
                        ),
                        _mm256_shuffle_epi8(
                            _mm256_loadu_si256(
                                $base_ptr.add(5 * PAGE_128_TOKENS + ho) as *const __m256i
                            ),
                            bswap32
                        ),
                        _mm256_shuffle_epi8(
                            _mm256_loadu_si256(
                                $base_ptr.add(6 * PAGE_128_TOKENS + ho) as *const __m256i
                            ),
                            bswap32
                        ),
                        _mm256_shuffle_epi8(
                            _mm256_loadu_si256(
                                $base_ptr.add(7 * PAGE_128_TOKENS + ho) as *const __m256i
                            ),
                            bswap32
                        )
                    );
                    let mut w = [
                        lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7], hi[0], hi[1],
                        hi[2], hi[3], hi[4], hi[5], hi[6], hi[7],
                    ];
                    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;

                    sha_round!(a, b, c, d, e, f, g, h, SHA256_K[0], w[0]);
                    sha_round!(h, a, b, c, d, e, f, g, SHA256_K[1], w[1]);
                    sha_round!(g, h, a, b, c, d, e, f, SHA256_K[2], w[2]);
                    sha_round!(f, g, h, a, b, c, d, e, SHA256_K[3], w[3]);
                    sha_round!(e, f, g, h, a, b, c, d, SHA256_K[4], w[4]);
                    sha_round!(d, e, f, g, h, a, b, c, SHA256_K[5], w[5]);
                    sha_round!(c, d, e, f, g, h, a, b, SHA256_K[6], w[6]);
                    sha_round!(b, c, d, e, f, g, h, a, SHA256_K[7], w[7]);
                    sha_round!(a, b, c, d, e, f, g, h, SHA256_K[8], w[8]);
                    sha_round!(h, a, b, c, d, e, f, g, SHA256_K[9], w[9]);
                    sha_round!(g, h, a, b, c, d, e, f, SHA256_K[10], w[10]);
                    sha_round!(f, g, h, a, b, c, d, e, SHA256_K[11], w[11]);
                    sha_round!(e, f, g, h, a, b, c, d, SHA256_K[12], w[12]);
                    sha_round!(d, e, f, g, h, a, b, c, SHA256_K[13], w[13]);
                    sha_round!(c, d, e, f, g, h, a, b, SHA256_K[14], w[14]);
                    sha_round!(b, c, d, e, f, g, h, a, SHA256_K[15], w[15]);

                    let mut k0 = 16usize;
                    while k0 < 64 {
                        let ks = &SHA256_K[k0..k0 + 16];
                        let v0 = expand_w!(w, 0, 1, 9, 14);
                        sha_round!(a, b, c, d, e, f, g, h, ks[0], v0);
                        let v1 = expand_w!(w, 1, 2, 10, 15);
                        sha_round!(h, a, b, c, d, e, f, g, ks[1], v1);
                        let v2 = expand_w!(w, 2, 3, 11, 0);
                        sha_round!(g, h, a, b, c, d, e, f, ks[2], v2);
                        let v3 = expand_w!(w, 3, 4, 12, 1);
                        sha_round!(f, g, h, a, b, c, d, e, ks[3], v3);
                        let v4 = expand_w!(w, 4, 5, 13, 2);
                        sha_round!(e, f, g, h, a, b, c, d, ks[4], v4);
                        let v5 = expand_w!(w, 5, 6, 14, 3);
                        sha_round!(d, e, f, g, h, a, b, c, ks[5], v5);
                        let v6 = expand_w!(w, 6, 7, 15, 4);
                        sha_round!(c, d, e, f, g, h, a, b, ks[6], v6);
                        let v7 = expand_w!(w, 7, 8, 0, 5);
                        sha_round!(b, c, d, e, f, g, h, a, ks[7], v7);
                        let v8 = expand_w!(w, 8, 9, 1, 6);
                        sha_round!(a, b, c, d, e, f, g, h, ks[8], v8);
                        let v9 = expand_w!(w, 9, 10, 2, 7);
                        sha_round!(h, a, b, c, d, e, f, g, ks[9], v9);
                        let v10 = expand_w!(w, 10, 11, 3, 8);
                        sha_round!(g, h, a, b, c, d, e, f, ks[10], v10);
                        let v11 = expand_w!(w, 11, 12, 4, 9);
                        sha_round!(f, g, h, a, b, c, d, e, ks[11], v11);
                        let v12 = expand_w!(w, 12, 13, 5, 10);
                        sha_round!(e, f, g, h, a, b, c, d, ks[12], v12);
                        let v13 = expand_w!(w, 13, 14, 6, 11);
                        sha_round!(d, e, f, g, h, a, b, c, ks[13], v13);
                        let v14 = expand_w!(w, 14, 15, 7, 12);
                        sha_round!(c, d, e, f, g, h, a, b, ks[14], v14);
                        let v15 = expand_w!(w, 15, 0, 8, 13);
                        sha_round!(b, c, d, e, f, g, h, a, ks[15], v15);
                        k0 += 16;
                    }

                    state[0] = _mm256_add_epi32(state[0], a);
                    state[1] = _mm256_add_epi32(state[1], b);
                    state[2] = _mm256_add_epi32(state[2], c);
                    state[3] = _mm256_add_epi32(state[3], d);
                    state[4] = _mm256_add_epi32(state[4], e);
                    state[5] = _mm256_add_epi32(state[5], f);
                    state[6] = _mm256_add_epi32(state[6], g);
                    state[7] = _mm256_add_epi32(state[7], h);
                }

                // 9th block: precomputed constant padding schedule.
                let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
                let mut r = 0usize;
                while r < 64 {
                    let ks = &LEAF_128_PAD_KW[r..r + 8];
                    sha_round_kw!(a, b, c, d, e, f, g, h, ks[0]);
                    sha_round_kw!(h, a, b, c, d, e, f, g, ks[1]);
                    sha_round_kw!(g, h, a, b, c, d, e, f, ks[2]);
                    sha_round_kw!(f, g, h, a, b, c, d, e, ks[3]);
                    sha_round_kw!(e, f, g, h, a, b, c, d, ks[4]);
                    sha_round_kw!(d, e, f, g, h, a, b, c, ks[5]);
                    sha_round_kw!(c, d, e, f, g, h, a, b, ks[6]);
                    sha_round_kw!(b, c, d, e, f, g, h, a, ks[7]);
                    r += 8;
                }
                state[0] = _mm256_add_epi32(state[0], a);
                state[1] = _mm256_add_epi32(state[1], b);
                state[2] = _mm256_add_epi32(state[2], c);
                state[3] = _mm256_add_epi32(state[3], d);
                state[4] = _mm256_add_epi32(state[4], e);
                state[5] = _mm256_add_epi32(state[5], f);
                state[6] = _mm256_add_epi32(state[6], g);
                state[7] = _mm256_add_epi32(state[7], h);

                let digests = transpose8x8!(
                    state[0], state[1], state[2], state[3], state[4], state[5], state[6], state[7]
                );
                for (dst, &vec) in $tile.iter_mut().zip(digests.iter()) {
                    // SAFETY: `dst` points to `[u32; 8]` (32 writable bytes).
                    _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, vec);
                }
            }};
        }

        let blocks = $tokens.len() / PAGE_128_TOKENS;
        let mut prev = $prev;
        let mut tile = [[0u32; 8]; 8];
        let mut b_idx = 0usize;
        while b_idx + 8 <= blocks {
            // SAFETY: `b_idx + 8 <= blocks` ensures `8 * PAGE_128_TOKENS` elements remain.
            let base_ptr = $tokens.as_ptr().add(b_idx * PAGE_128_TOKENS);
            hash_8_leaves!(base_ptr, tile);
            for leaf in tile.iter() {
                let idx = $hashes.len();
                let w = build_chain_words(idx, &prev, leaf);
                prev = sha256_compress_words!($chain_mid, w);
                push_state_step(prev, $hashes, $checkpoints);
            }
            b_idx += 8;
        }
        let rem = blocks - b_idx;
        if rem >= 4 {
            // 4..=7 trailing blocks: one 8-way AVX2 pass beats 4..=7 scalar blocks.
            let mut pad_buf = [0u32; 8 * PAGE_128_TOKENS];
            let rem_tokens = rem * PAGE_128_TOKENS;
            pad_buf[..rem_tokens].copy_from_slice(
                &$tokens[b_idx * PAGE_128_TOKENS..(b_idx + rem) * PAGE_128_TOKENS],
            );
            hash_8_leaves!(pad_buf.as_ptr(), tile);
            for leaf in tile[..rem].iter() {
                let idx = $hashes.len();
                let w = build_chain_words(idx, &prev, leaf);
                prev = sha256_compress_words!($chain_mid, w);
                push_state_step(prev, $hashes, $checkpoints);
            }
        } else if rem > 0 {
            for blk in $tokens[b_idx * PAGE_128_TOKENS..blocks * PAGE_128_TOKENS]
                .chunks_exact(PAGE_128_TOKENS)
            {
                let leaf = hash_leaf_128_words_body!($leaf_iv, blk);
                let idx = $hashes.len();
                let w = build_chain_words(idx, &prev, &leaf);
                prev = sha256_compress_words!($chain_mid, w);
                push_state_step(prev, $hashes, $checkpoints);
            }
        }
        prev
    }};
}

/// Fused 8-way AVX2 Stage-1 + BMI1/BMI2 Stage-2 over 128-token blocks.
///
/// # Safety
/// Caller must verify `avx2`, `bmi1`, and `bmi2` support.
#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_endian = "little"
))]
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn append_128_avx2_bmi12(
    leaf_iv: [u32; 8],
    chain_mid: [u32; 8],
    prev: [u32; 8],
    tokens: &[u32],
    hashes: &mut Vec<BlockDigest>,
    checkpoints: &mut Vec<BlockDigest>,
) -> [u32; 8] {
    impl_fused_128_avx2_body!(leaf_iv, chain_mid, prev, tokens, hashes, checkpoints)
}

/// Fused 8-way AVX2 Stage-1 + scalar Stage-2 over 128-token blocks (for AVX2
/// x86 CPUs without BMI1/BMI2).
///
/// # Safety
/// Caller must verify `avx2` support.
#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_endian = "little"
))]
#[target_feature(enable = "avx2")]
unsafe fn append_128_avx2_only(
    leaf_iv: [u32; 8],
    chain_mid: [u32; 8],
    prev: [u32; 8],
    tokens: &[u32],
    hashes: &mut Vec<BlockDigest>,
    checkpoints: &mut Vec<BlockDigest>,
) -> [u32; 8] {
    impl_fused_128_avx2_body!(leaf_iv, chain_mid, prev, tokens, hashes, checkpoints)
}

/// BMI1+BMI2 scalar Stage-1 + Stage-2 over 128-token blocks.
///
/// # Safety
/// Caller must verify `bmi1` and `bmi2` support.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "bmi1,bmi2")]
unsafe fn append_128_bmi12(
    leaf_iv: [u32; 8],
    chain_mid: [u32; 8],
    mut prev: [u32; 8],
    tokens: &[u32],
    hashes: &mut Vec<BlockDigest>,
    checkpoints: &mut Vec<BlockDigest>,
) -> [u32; 8] {
    for blk in tokens.chunks_exact(PAGE_128_TOKENS) {
        let leaf = hash_leaf_128_words_body!(leaf_iv, blk);
        let idx = hashes.len();
        let w = build_chain_words(idx, &prev, &leaf);
        prev = sha256_compress_words!(chain_mid, w);
        push_state_step(prev, hashes, checkpoints);
    }
    prev
}

/// Portable scalar Stage-1 + Stage-2 over 128-token blocks.
fn append_128_scalar(
    leaf_iv: [u32; 8],
    chain_mid: [u32; 8],
    mut prev: [u32; 8],
    tokens: &[u32],
    hashes: &mut Vec<BlockDigest>,
    checkpoints: &mut Vec<BlockDigest>,
) -> [u32; 8] {
    for blk in tokens.chunks_exact(PAGE_128_TOKENS) {
        let leaf = hash_leaf_128_words_body!(leaf_iv, blk);
        let idx = hashes.len();
        let w = build_chain_words(idx, &prev, &leaf);
        prev = sha256_compress_words!(chain_mid, w);
        push_state_step(prev, hashes, checkpoints);
    }
    prev
}

/// Pre-absorbed Stage-2 domain context (`CHAIN_PREFIX_32 || domain`).
pub(super) struct ChainDomainState {
    dispatch: CpuDispatch,
    midstate: [u32; 8],
    sha2_base: Option<Sha256>,
}

impl ChainDomainState {
    #[inline]
    pub(super) fn new(domain: [u8; 32]) -> Self {
        let dispatch = cpu_dispatch();
        let mut header64 = [0u8; 64];
        header64[..32].copy_from_slice(&CHAIN_PREFIX_32);
        header64[32..].copy_from_slice(&domain);
        let midstate = compress_block_bytes_scalar(SHA256_IV, &header64);
        let sha2_base = if dispatch.sha_ni {
            let mut h = Sha256::new();
            h.update(header64);
            Some(h)
        } else {
            None
        };
        Self {
            dispatch,
            midstate,
            sha2_base,
        }
    }

    #[inline]
    fn step_sha2(&self, index: usize, previous: &[u8; 32], leaf: &[u8; 32]) -> [u8; 32] {
        let mut block55 = [0u8; 55];
        block55[..8].copy_from_slice(&(index as u64).to_le_bytes());
        block55[8..32].copy_from_slice(&previous[..24]);
        block55[32..55].copy_from_slice(&leaf[..23]);
        let mut h = self
            .sha2_base
            .as_ref()
            .expect("sha2_base present when sha_ni is enabled")
            .clone();
        h.update(block55);
        h.finalize().into()
    }

    #[inline]
    fn step_words(&self, index: usize, prev: [u32; 8], leaf: [u32; 8]) -> [u32; 8] {
        let w = build_chain_words(index, &prev, &leaf);
        sha256_compress_words!(self.midstate, w)
    }

    /// Hash and chain a contiguous slice of whole `block_tokens` blocks into
    /// `hashes` and `checkpoint_halves`, returning the updated 32-byte
    /// `last_digest`.
    pub(super) fn append_contiguous(
        &self,
        block_tokens: usize,
        tokens: &[u32],
        mut previous: [u8; 32],
        hashes: &mut Vec<BlockDigest>,
        checkpoint_halves: &mut Vec<BlockDigest>,
    ) -> [u8; 32] {
        let blocks = tokens.len() / block_tokens;
        if blocks == 0 {
            return previous;
        }
        if self.dispatch.sha_ni {
            let mut scratch = [0u8; 512];
            for blk in tokens.chunks_exact(block_tokens) {
                let leaf = hash_leaf_generic_bytes(blk, &mut scratch);
                let idx = hashes.len();
                previous = self.step_sha2(idx, &previous, &leaf);
                let mut step = [0u8; 16];
                step.copy_from_slice(&previous[..16]);
                hashes.push(step);
                if hashes.len().is_multiple_of(CHECKPOINT_BLOCKS) {
                    let mut half = [0u8; 16];
                    half.copy_from_slice(&previous[16..]);
                    checkpoint_halves.push(half);
                }
            }
            return previous;
        }

        if block_tokens == PAGE_128_TOKENS {
            let leaf_iv = leaf_prefix_state();
            let prev_words = bytes_to_state(&previous);
            let next_words = {
                #[cfg(all(
                    any(target_arch = "x86", target_arch = "x86_64"),
                    target_endian = "little"
                ))]
                {
                    if self.dispatch.avx2 && self.dispatch.bmi12 {
                        // SAFETY: `self.dispatch` verified `avx2`, `bmi1`, and `bmi2`.
                        unsafe {
                            append_128_avx2_bmi12(
                                leaf_iv,
                                self.midstate,
                                prev_words,
                                tokens,
                                hashes,
                                checkpoint_halves,
                            )
                        }
                    } else if self.dispatch.avx2 {
                        // SAFETY: `self.dispatch` verified `avx2`.
                        unsafe {
                            append_128_avx2_only(
                                leaf_iv,
                                self.midstate,
                                prev_words,
                                tokens,
                                hashes,
                                checkpoint_halves,
                            )
                        }
                    } else if self.dispatch.bmi12 {
                        // SAFETY: `self.dispatch` verified `bmi1` and `bmi2`.
                        unsafe {
                            append_128_bmi12(
                                leaf_iv,
                                self.midstate,
                                prev_words,
                                tokens,
                                hashes,
                                checkpoint_halves,
                            )
                        }
                    } else {
                        append_128_scalar(
                            leaf_iv,
                            self.midstate,
                            prev_words,
                            tokens,
                            hashes,
                            checkpoint_halves,
                        )
                    }
                }
                #[cfg(not(all(
                    any(target_arch = "x86", target_arch = "x86_64"),
                    target_endian = "little"
                )))]
                {
                    append_128_scalar(
                        leaf_iv,
                        self.midstate,
                        prev_words,
                        tokens,
                        hashes,
                        checkpoint_halves,
                    )
                }
            };
            return state_to_bytes(next_words);
        }

        // Arbitrary `block_tokens != 128` path.
        let mut scratch = [0u8; 512];
        let mut prev_words = bytes_to_state(&previous);
        for blk in tokens.chunks_exact(block_tokens) {
            let leaf_bytes = hash_leaf_generic_bytes(blk, &mut scratch);
            let leaf_words = bytes_to_state(&leaf_bytes);
            let idx = hashes.len();
            prev_words = self.step_words(idx, prev_words, leaf_words);
            push_state_step(prev_words, hashes, checkpoint_halves);
        }
        state_to_bytes(prev_words)
    }

    /// Hash and chain one single block straddling `head ++ tail`.
    pub(super) fn append_split_block(
        &self,
        head: &[u32],
        tail: &[u32],
        previous: [u8; 32],
        hashes: &mut Vec<BlockDigest>,
        checkpoint_halves: &mut Vec<BlockDigest>,
    ) -> [u8; 32] {
        let mut scratch = [0u8; 512];
        if self.dispatch.sha_ni {
            let leaf = hash_leaf_split_generic_bytes(head, tail, &mut scratch);
            let idx = hashes.len();
            let digest = self.step_sha2(idx, &previous, &leaf);
            let mut step = [0u8; 16];
            step.copy_from_slice(&digest[..16]);
            hashes.push(step);
            if hashes.len().is_multiple_of(CHECKPOINT_BLOCKS) {
                let mut half = [0u8; 16];
                half.copy_from_slice(&digest[16..]);
                checkpoint_halves.push(half);
            }
            return digest;
        }

        let leaf_words = if head.len() + tail.len() == PAGE_128_TOKENS {
            let mut combined = [0u32; PAGE_128_TOKENS];
            combined[..head.len()].copy_from_slice(head);
            combined[head.len()..].copy_from_slice(tail);
            hash_leaf_128_words_body!(leaf_prefix_state(), &combined)
        } else {
            bytes_to_state(&hash_leaf_split_generic_bytes(head, tail, &mut scratch))
        };
        let prev_words = bytes_to_state(&previous);
        let idx = hashes.len();
        let next_words = self.step_words(idx, prev_words, leaf_words);
        push_state_step(next_words, hashes, checkpoint_halves);
        state_to_bytes(next_words)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_leaf_sha256(block: &[u32]) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(LEAF_PREFIX_64);
        for &tok in block {
            h.update(tok.to_le_bytes());
        }
        h.finalize().into()
    }

    fn reference_chain_step_sha256(
        domain: [u8; 32],
        index: usize,
        previous: &[u8; 32],
        leaf: &[u8; 32],
    ) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(CHAIN_PREFIX_32);
        h.update(domain);
        h.update((index as u64).to_le_bytes());
        h.update(&previous[..24]);
        h.update(&leaf[..23]);
        h.finalize().into()
    }

    fn reference_chain_all(
        block_tokens: usize,
        domain: [u8; 32],
        tokens: &[u32],
    ) -> (Vec<BlockDigest>, Vec<BlockDigest>, [u8; 32]) {
        let mut hashes = Vec::new();
        let mut checkpoints = Vec::new();
        let mut prev = [0u8; 32];
        for (idx, blk) in tokens.chunks_exact(block_tokens).enumerate() {
            let leaf = reference_leaf_sha256(blk);
            prev = reference_chain_step_sha256(domain, idx, &prev, &leaf);
            let mut step = [0u8; 16];
            step.copy_from_slice(&prev[..16]);
            hashes.push(step);
            if hashes.len().is_multiple_of(CHECKPOINT_BLOCKS) {
                let mut half = [0u8; 16];
                half.copy_from_slice(&prev[16..]);
                checkpoints.push(half);
            }
        }
        (hashes, checkpoints, prev)
    }

    #[test]
    fn all_isa_paths_match_sha2_oracle_bit_for_bit_across_all_tail_sizes() {
        let domain = [0x42u8; 32];
        let leaf_iv = leaf_prefix_state();
        let state = ChainDomainState::new(domain);

        // Cover every mod-8 remainder (0..=7), including 0, 1..3 (scalar tail),
        // 4..7 (padded 8-way AVX2 tail), 8..16, and large multi-tile runs.
        for &blocks in &[0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 37, 131] {
            let tokens: Vec<u32> = (0..(blocks * PAGE_128_TOKENS) as u32)
                .map(|i| i.wrapping_mul(2_654_435_761) ^ (i >> 7) ^ 0xdead_beef)
                .collect();
            let (want_h, want_cp, want_last) =
                reference_chain_all(PAGE_128_TOKENS, domain, &tokens);

            // Runtime-dispatched path.
            let mut got_h = Vec::new();
            let mut got_cp = Vec::new();
            let got_last = state.append_contiguous(
                PAGE_128_TOKENS,
                &tokens,
                [0u8; 32],
                &mut got_h,
                &mut got_cp,
            );
            assert_eq!(
                (&got_h, &got_cp, got_last),
                (&want_h, &want_cp, want_last),
                "dispatch blocks={blocks}"
            );

            // Portable scalar path.
            let mut sc_h = Vec::new();
            let mut sc_cp = Vec::new();
            let sc_last = state_to_bytes(append_128_scalar(
                leaf_iv,
                state.midstate,
                [0u32; 8],
                &tokens,
                &mut sc_h,
                &mut sc_cp,
            ));
            assert_eq!(
                (&sc_h, &sc_cp, sc_last),
                (&want_h, &want_cp, want_last),
                "scalar blocks={blocks}"
            );

            #[cfg(all(
                any(target_arch = "x86", target_arch = "x86_64"),
                target_endian = "little"
            ))]
            {
                if std::is_x86_feature_detected!("avx2") {
                    let mut av_h = Vec::new();
                    let mut av_cp = Vec::new();
                    // SAFETY: `avx2` support verified above.
                    let av_last = state_to_bytes(unsafe {
                        append_128_avx2_only(
                            leaf_iv,
                            state.midstate,
                            [0u32; 8],
                            &tokens,
                            &mut av_h,
                            &mut av_cp,
                        )
                    });
                    assert_eq!(
                        (&av_h, &av_cp, av_last),
                        (&want_h, &want_cp, want_last),
                        "avx2 blocks={blocks}"
                    );
                }
                if std::is_x86_feature_detected!("bmi1") && std::is_x86_feature_detected!("bmi2") {
                    let mut bm_h = Vec::new();
                    let mut bm_cp = Vec::new();
                    // SAFETY: `bmi1` and `bmi2` support verified above.
                    let bm_last = state_to_bytes(unsafe {
                        append_128_bmi12(
                            leaf_iv,
                            state.midstate,
                            [0u32; 8],
                            &tokens,
                            &mut bm_h,
                            &mut bm_cp,
                        )
                    });
                    assert_eq!(
                        (&bm_h, &bm_cp, bm_last),
                        (&want_h, &want_cp, want_last),
                        "bmi12 blocks={blocks}"
                    );
                }
                if std::is_x86_feature_detected!("avx2")
                    && std::is_x86_feature_detected!("bmi1")
                    && std::is_x86_feature_detected!("bmi2")
                {
                    let mut ab_h = Vec::new();
                    let mut ab_cp = Vec::new();
                    // SAFETY: `avx2`, `bmi1`, and `bmi2` support verified above.
                    let ab_last = state_to_bytes(unsafe {
                        append_128_avx2_bmi12(
                            leaf_iv,
                            state.midstate,
                            [0u32; 8],
                            &tokens,
                            &mut ab_h,
                            &mut ab_cp,
                        )
                    });
                    assert_eq!(
                        (&ab_h, &ab_cp, ab_last),
                        (&want_h, &want_cp, want_last),
                        "avx2+bmi12 blocks={blocks}"
                    );
                }
            }
        }
    }

    #[test]
    fn split_block_non128_width_and_high_64bit_indices_match_sha2_oracle() {
        let domain = [0x99u8; 32];
        let state = ChainDomainState::new(domain);

        // Split-block parity at every offset 0..=128.
        let block: Vec<u32> = (0..128u32)
            .map(|i| i.wrapping_mul(0x9e37_79b9) ^ 0xa5a5_5a5a)
            .collect();
        let ref_leaf = reference_leaf_sha256(&block);
        let init_prev = [0x11u8; 32];
        let want = reference_chain_step_sha256(domain, 0, &init_prev, &ref_leaf);
        for split in 0..=128usize {
            let mut h = Vec::new();
            let mut cp = Vec::new();
            let got = state.append_split_block(
                &block[..split],
                &block[split..],
                init_prev,
                &mut h,
                &mut cp,
            );
            assert_eq!(got, want, "split={split}");
            let want_step: BlockDigest = want[..16].try_into().expect("16B");
            assert_eq!(h, vec![want_step]);
        }

        // Non-128 block widths (e.g., 4, 16, 64, 256).
        for &width in &[4usize, 16, 64, 256] {
            let tokens: Vec<u32> = (0..(width * 10) as u32)
                .map(|i| i.wrapping_mul(31) ^ 0x1234)
                .collect();
            let (want_h, want_cp, want_last) = reference_chain_all(width, domain, &tokens);
            let mut got_h = Vec::new();
            let mut got_cp = Vec::new();
            let got_last =
                state.append_contiguous(width, &tokens, [0u8; 32], &mut got_h, &mut got_cp);
            assert_eq!(
                (got_h, got_cp, got_last),
                (want_h, want_cp, want_last),
                "width={width}"
            );
        }

        // High 64-bit index (`>= 1 << 32`) verification.
        let prev_words = bytes_to_state(&init_prev);
        let leaf_words = bytes_to_state(&ref_leaf);
        for &idx in &[0usize, 1, 7, 255, 10_000, (1usize << 32) + 7, 1usize << 40] {
            let got = state_to_bytes(state.step_words(idx, prev_words, leaf_words));
            let want = reference_chain_step_sha256(domain, idx, &init_prev, &ref_leaf);
            assert_eq!(got, want, "high idx={idx}");
        }
    }

    #[test]
    #[ignore = "CPU release A/B microbenchmark for fused AVX2+BMI12 SHA-256 vs legacy serial"]
    fn bench_sha256_simd_ab() {
        use std::time::Instant;

        let domain = [0x33u8; 32];
        let state = ChainDomainState::new(domain);
        for &blocks in &[128usize, 329, 1_316, 1_924, 3_639] {
            let tokens: Vec<u32> = (0..(blocks * PAGE_128_TOKENS) as u32)
                .map(|i| i.wrapping_mul(2_654_435_761) ^ 0x5a5a_1234)
                .collect();
            let iters = if blocks <= 329 { 200 } else { 40 };

            // Legacy serial 10-block SHA-256 baseline.
            let mut legacy_sink = 0u8;
            let t_leg = Instant::now();
            for rep in 0..iters {
                let mut base = Sha256::new();
                base.update(b"ember-session-prefix-v1");
                base.update(domain);
                let mut prev = [0u8; 32];
                prev[0] = rep as u8;
                let mut header = [0u8; 40];
                let mut scratch = [0u8; 512];
                for (idx, blk) in tokens.chunks_exact(PAGE_128_TOKENS).enumerate() {
                    let mut h = base.clone();
                    header[..8].copy_from_slice(&(idx as u64).to_le_bytes());
                    header[8..].copy_from_slice(&prev);
                    h.update(header);
                    for (dst, &t) in scratch.chunks_exact_mut(4).zip(blk) {
                        dst.copy_from_slice(&t.to_le_bytes());
                    }
                    h.update(scratch);
                    prev = h.finalize().into();
                }
                legacy_sink ^= prev[0];
            }
            let leg_us = t_leg.elapsed().as_secs_f64() * 1e6 / iters as f64;

            // New fused zero-alloc single-threaded Merkle-Chain SHA-256.
            let mut hashes = Vec::with_capacity(blocks);
            let mut checkpoints = Vec::with_capacity(blocks / CHECKPOINT_BLOCKS);
            let mut simd_sink = 0u8;
            // Brief warmup for turbo stabilization.
            state.append_contiguous(
                PAGE_128_TOKENS,
                &tokens,
                [0u8; 32],
                &mut hashes,
                &mut checkpoints,
            );
            let t_simd = Instant::now();
            for rep in 0..iters {
                hashes.clear();
                checkpoints.clear();
                let mut init = [0u8; 32];
                init[0] = rep as u8;
                let last = state.append_contiguous(
                    PAGE_128_TOKENS,
                    &tokens,
                    init,
                    &mut hashes,
                    &mut checkpoints,
                );
                simd_sink ^= last[0];
            }
            let simd_us = t_simd.elapsed().as_secs_f64() * 1e6 / iters as f64;

            println!(
                "SHA256_AB blocks={blocks:4} legacy={leg_us:8.1}us fused_simd={simd_us:7.1}us \
                 speedup={:.2}x (legacy={:.1} ns/blk -> fused={:.1} ns/blk) sinks=({legacy_sink},{simd_sink})",
                leg_us / simd_us,
                leg_us * 1e3 / blocks as f64,
                simd_us * 1e3 / blocks as f64,
            );
        }
    }
}
