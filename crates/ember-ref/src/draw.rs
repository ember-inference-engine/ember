//! The packaged speculative sampler's random draws, keyed by request seed and
//! generated position.
//!
//! The package draws with Philox4x32-10 (Triton's `tl.philox`, CUDA's
//! `curand_Philox4x32_10`): a 64-bit key and a four-word counter. The
//! speculative round uses three streams (hyperflare-recipes `d954b2f1`,
//! `components/speculation.py:39-40`, `components/markov_sampling.py:34,80-105`,
//! `components/vocabulary_sampling.py:603-787`):
//!
//! * draft Gumbel noise: key `seed ^ DRAFT_RNG_DOMAIN`, counter
//!   `(token, draw, draw >> 32, GUMBEL_COUNTER_DOMAIN)`, `draw = base + 4 * step`;
//! * target acceptance: key `seed ^ TARGET_RNG_DOMAIN`, counter
//!   `(draw, draw >> 32, 0, 0)`, `draw = base + step`;
//! * target residual noise: key `seed ^ TARGET_RNG_DOMAIN`, counter
//!   `(token, draw, draw >> 32, GUMBEL_COUNTER_DOMAIN)`, `draw = base + step`.
//!
//! `seed` is the request row's admission seed (Ember's staged `SamplingSeed`:
//! the request seed plus its choice index). In the published package `base`
//! is a per-slot round counter: each valid round adds the graph width's
//! reservation, `4 * ceil((W + 1) / 4)` for the target and `4 * (W - 1)` for
//! the draft. A token's draw therefore depends on every earlier round's graph
//! width, not on its position alone.
//!
//! [`RoundDraw`] is the position-keyed replacement: `base = ROUND_STRIDE * p`,
//! where `p` is the request's generated-token count when the round starts
//! (the package's own `rng_counter`). The round still gets counters no other
//! round uses, which block verification needs: its accept decision reads every
//! step's draw, including steps past the accepted prefix, so a later round must
//! not reuse them. A round always emits at least one token, so `p` strictly
//! increases and the `[ROUND_STRIDE * p, ROUND_STRIDE * (p + 1))` ranges are
//! disjoint.
//!
//! The dense sampler is already position-keyed: FlashInfer draws word 0 of
//! `philox4x32_10(seed, [n, n >> 32, 0, 0])` for the `n`-th generated token
//! (`ignition/components/sampling.py`, `offset = 4 * rng_counter`).

/// The target stream's key domain (`TARGET_RNG_DOMAIN`).
pub const TARGET_RNG_DOMAIN: u64 = 0x4D54_505F_5645_5249;
/// The draft stream's key domain (`DRAFT_RNG_DOMAIN`).
pub const DRAFT_RNG_DOMAIN: u64 = 0x4D54_505F_4452_4146;
/// The fourth counter word of every per-token Gumbel draw.
pub const GUMBEL_COUNTER_DOMAIN: u32 = 0x4755_4D42;
/// Counters reserved per generated position. A round of graph width `W`
/// reserves `4 * ceil((W + 1) / 4)` target counters and `4 * (W - 1)` draft
/// counters (the package's own per-round increments), so every width up to
/// [`MAX_ROUND_WIDTH`] fits.
pub const ROUND_STRIDE: u64 = 64;
/// The widest round whose reservations fit in one [`ROUND_STRIDE`].
pub const MAX_ROUND_WIDTH: u32 = 17;

const ROUND_A: u32 = 0xD251_1F53;
const ROUND_B: u32 = 0xCD9E_8D57;
const KEY_A: u32 = 0x9E37_79B9;
const KEY_B: u32 = 0xBB67_AE85;
/// `2^-32` as FP32, the scale both package conversions use.
const TWO_POW_NEG32: f32 = 2.328_306_4e-10;
/// The largest FP32 value below one; the Gumbel draw clamps to it.
const BELOW_ONE: f32 = 0.999_999_94;

/// Philox4x32-10 with a 64-bit key `(low, high)` and four counter words.
#[must_use]
pub fn philox4x32_10(key: u64, counter: [u32; 4]) -> [u32; 4] {
    let [mut c0, mut c1, mut c2, mut c3] = counter;
    let (mut k0, mut k1) = (key as u32, (key >> 32) as u32);
    for _ in 0..10 {
        let p0 = u64::from(ROUND_A) * u64::from(c0);
        let p1 = u64::from(ROUND_B) * u64::from(c2);
        (c0, c1, c2, c3) = (
            (p1 >> 32) as u32 ^ c1 ^ k0,
            p1 as u32,
            (p0 >> 32) as u32 ^ c3 ^ k1,
            p0 as u32,
        );
        k0 = k0.wrapping_add(KEY_A);
        k1 = k1.wrapping_add(KEY_B);
    }
    [c0, c1, c2, c3]
}

/// The package's FP32 uniform in `(0, 1]` from one Philox word:
/// `(float(bits) + 0.5) * 2^-32`, each step rounded to FP32.
#[must_use]
pub fn uniform(bits: u32) -> f32 {
    (bits as f32 + 0.5) * TWO_POW_NEG32
}

/// The Gumbel draw's uniform: [`uniform`] clamped below one, so a permitted
/// token keeps finite noise. The noise is `-ln(-ln(1 - u))`.
#[must_use]
pub fn gumbel_uniform(bits: u32) -> f32 {
    uniform(bits).min(BELOW_ONE)
}

/// One speculative round's draws for one request row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoundDraw {
    seed: u64,
    base: u64,
}

impl RoundDraw {
    /// The round of the request with admission `seed` that starts at generated
    /// position `position`.
    #[must_use]
    pub fn new(seed: u64, position: u64) -> Self {
        Self {
            seed,
            base: position * ROUND_STRIDE,
        }
    }

    /// The per-row offset word both package streams take: the draft's
    /// `Offsets[row]` and the target's `RngOffset[slot]`.
    #[must_use]
    pub fn offset(self) -> u64 {
        self.base
    }

    /// The acceptance uniform for verification step `step`.
    #[must_use]
    pub fn accept_uniform(self, step: u32) -> f32 {
        let draw = self.base + u64::from(step);
        let key = self.seed ^ TARGET_RNG_DOMAIN;
        uniform(philox4x32_10(key, [draw as u32, (draw >> 32) as u32, 0, 0])[0])
    }

    /// The draft's Gumbel bits for `token` at draft step `step`.
    #[must_use]
    pub fn draft_bits(self, step: u32, token: u32) -> u32 {
        gumbel_bits(
            self.seed ^ DRAFT_RNG_DOMAIN,
            self.base + 4 * u64::from(step),
            token,
        )
    }

    /// The target residual's Gumbel bits for `token` at verification step `step`.
    #[must_use]
    pub fn residual_bits(self, step: u32, token: u32) -> u32 {
        gumbel_bits(
            self.seed ^ TARGET_RNG_DOMAIN,
            self.base + u64::from(step),
            token,
        )
    }
}

fn gumbel_bits(key: u64, draw: u64, token: u32) -> u32 {
    philox4x32_10(
        key,
        [
            token,
            draw as u32,
            (draw >> 32) as u32,
            GUMBEL_COUNTER_DOMAIN,
        ],
    )[0]
}

/// Whether a round of graph width `width` stays inside one [`ROUND_STRIDE`].
#[must_use]
pub const fn fits(width: u32) -> bool {
    let target = 4 * ((width as u64 + 4) / 4);
    let draft = 4 * (width as u64).saturating_sub(1);
    width >= 1 && target <= ROUND_STRIDE && draft <= ROUND_STRIDE
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Random123's published Philox4x32-10 known answers
    /// (`kat_vectors`: zero, all-ones, and the pi digits).
    #[test]
    fn philox_matches_random123_known_answers() {
        assert_eq!(
            philox4x32_10(0, [0; 4]),
            [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]
        );
        assert_eq!(
            philox4x32_10(u64::MAX, [u32::MAX; 4]),
            [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd]
        );
        assert_eq!(
            philox4x32_10(
                0x299f_31d0_a409_3822,
                [0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344]
            ),
            [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1]
        );
    }

    /// The package's own reference, `philox4x32_reference(seed, counter)`
    /// (`ignition/components/sampling.py`), which spreads a 64-bit counter
    /// over the first two words.
    #[test]
    fn philox_matches_the_package_reference() {
        for (seed, counter, want) in [
            (
                0xDEAD_BEEF,
                0u64,
                [0xcab0_8791, 0x5fe5_ff83, 0xec61_bd87, 0x82a4_e06b],
            ),
            (
                0xDEAD_BEEF,
                1,
                [0x63ad_b1c7, 0xca65_142a, 0x4ea8_1475, 0x50c9_63c4],
            ),
            (
                0xDEAD_BEEF,
                (1 << 32) + 5,
                [0x691f_578f, 0x9e17_12ac, 0xfe8a_84ce, 0xafd9_270e],
            ),
            (
                0x0123_4567_89AB_CDEF,
                64 * 1000 + 3,
                [0xfde7_be5d, 0x9e44_fc32, 0xf68c_b382, 0xb4dd_b2d0],
            ),
        ] {
            assert_eq!(
                philox4x32_10(seed, [counter as u32, (counter >> 32) as u32, 0, 0]),
                want,
                "seed {seed:#x} counter {counter}"
            );
        }
    }

    /// Expected values from a Python port of the package kernels with FP32
    /// rounding at every step.
    #[test]
    fn round_draws_match_the_package_kernels() {
        let seed = 0xDEAD_BEEF;
        let accept = [
            (0, 0, 0.243_681_92f32),
            (7, 2, 0.860_882_5),
            (1_000_000, 5, 0.159_559_55),
        ];
        for (position, step, want) in accept {
            let got = RoundDraw::new(seed, position).accept_uniform(step);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "accept p={position} step={step}"
            );
        }
        for (position, step, token, draft, residual) in [
            (0, 0, 0, 0x703a_9fdd, 0x426b_7550),
            (7, 2, 129_279, 0x160c_7429, 0x1883_9751),
            (1_000_000, 5, 4242, 0x653c_8d28, 0x3f79_bdc2),
        ] {
            let round = RoundDraw::new(seed, position);
            assert_eq!(round.draft_bits(step, token), draft, "draft p={position}");
            assert_eq!(
                round.residual_bits(step, token),
                residual,
                "residual p={position}"
            );
        }
        assert_eq!(
            gumbel_uniform(0x703a_9fdd).to_bits(),
            0.438_394_55f32.to_bits()
        );
    }

    /// Consecutive rounds of the widest supported graph never share a counter
    /// in any stream, so no later round reuses a draw block verification read.
    #[test]
    fn consecutive_rounds_use_disjoint_counters() {
        let width = MAX_ROUND_WIDTH;
        assert!(fits(width) && !fits(width + 1) && !fits(0));
        let last_target = u64::from(width);
        let last_draft = 4 * u64::from(width - 2);
        for position in [0u64, 1, 41] {
            let this = RoundDraw::new(9, position);
            let next = RoundDraw::new(9, position + 1);
            assert!(this.offset() + last_target < next.offset());
            assert!(this.offset() + last_draft < next.offset());
        }
    }
}
