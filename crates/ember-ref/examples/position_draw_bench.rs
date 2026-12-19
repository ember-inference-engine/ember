//! Paired CPU micro-benchmark: the packaged speculative sampler's draws keyed
//! by round counters (today) versus by generated position
//! ([`ember_ref::draw::RoundDraw`]).
//!
//! Each step models one speculative round for `rows` live request rows at
//! graph width `width`: per row, derive the round's base counter, draw
//! `width` acceptance uniforms, `(width - 1) * tokens` draft Gumbel words and
//! `width * tokens` residual Gumbel words, then commit. Both arms evaluate the
//! same number of Philox blocks; they differ only in the base and the commit:
//!
//! * `round` (today): `base = generation matches ? offset[slot] : 0` per
//!   stream, and the commit adds the target reservation
//!   `4 * ceil((W + 1) / 4)`, the draft's `4 * (W - 1)`, and the emitted count
//!   to `rng_counter`;
//! * `position`: `base = ROUND_STRIDE * rng_counter[slot]` for both streams,
//!   and the commit adds only the emitted count to `rng_counter`.
//!
//! `tokens` is a vocabulary tile, not the 129,280-token vocabulary: the device
//! draws every token of every row in parallel, so the per-token term is the
//! same in both arms and only scales the absolute numbers. The `key` rows time
//! the base and commit alone, without any Philox evaluation. Arms alternate
//! step by step so drift lands on both.
//!
//! ```text
//! cargo run -p ember-ref --release --example position_draw_bench
//! cargo run -p ember-ref --release --example position_draw_bench -- --steps 20000 --tokens 64
//! ```

use std::hint::black_box;
use std::time::Instant;

use ember_ref::draw::{
    gumbel_uniform, philox4x32_10, uniform, RoundDraw, DRAFT_RNG_DOMAIN, GUMBEL_COUNTER_DOMAIN,
    TARGET_RNG_DOMAIN,
};

const CAPACITY: usize = 64;

/// Per-slot device state both arms read and commit.
struct Slots {
    seed: [u64; CAPACITY],
    generation: [i64; CAPACITY],
    rng_counter: [u64; CAPACITY],
    target_generation: [i64; CAPACITY],
    target_offset: [u64; CAPACITY],
    draft_generation: [i64; CAPACITY],
    draft_offset: [u64; CAPACITY],
}

impl Slots {
    fn new() -> Self {
        let mut seed = [0; CAPACITY];
        for (slot, value) in seed.iter_mut().enumerate() {
            *value = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(slot as u64 + 1);
        }
        Self {
            seed,
            generation: [1; CAPACITY],
            rng_counter: [0; CAPACITY],
            target_generation: [1; CAPACITY],
            target_offset: [0; CAPACITY],
            draft_generation: [1; CAPACITY],
            draft_offset: [0; CAPACITY],
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Arm {
    Round,
    Position,
}

/// The draws of one row's round from its two base counters.
fn draws(seed: u64, target: u64, draft: u64, width: u32, tokens: u32) -> f32 {
    let target_key = seed ^ TARGET_RNG_DOMAIN;
    let draft_key = seed ^ DRAFT_RNG_DOMAIN;
    let mut acc = 0.0f32;
    for step in 0..width {
        let draw = target + u64::from(step);
        let (low, high) = (draw as u32, (draw >> 32) as u32);
        acc += uniform(philox4x32_10(target_key, [low, high, 0, 0])[0]);
        for token in 0..tokens {
            let bits = philox4x32_10(target_key, [token, low, high, GUMBEL_COUNTER_DOMAIN])[0];
            acc += gumbel_uniform(bits);
        }
        if step + 1 < width {
            let draw = draft + 4 * u64::from(step);
            let (low, high) = (draw as u32, (draw >> 32) as u32);
            for token in 0..tokens {
                let bits = philox4x32_10(draft_key, [token, low, high, GUMBEL_COUNTER_DOMAIN])[0];
                acc += gumbel_uniform(bits);
            }
        }
    }
    acc
}

/// One step for `rows` rows; `emitted` stands in for the accepted count.
fn step(slots: &mut Slots, arm: Arm, rows: usize, width: u32, tokens: u32, philox: bool) -> f32 {
    let mut acc = 0.0f32;
    let reservation = 4 * u64::from((width + 1).div_ceil(4));
    for slot in 0..rows {
        let generation = slots.generation[slot];
        let (target, draft) = match arm {
            Arm::Round => (
                if slots.target_generation[slot] == generation {
                    slots.target_offset[slot]
                } else {
                    0
                },
                if slots.draft_generation[slot] == generation {
                    slots.draft_offset[slot]
                } else {
                    0
                },
            ),
            Arm::Position => {
                let offset = RoundDraw::new(slots.seed[slot], slots.rng_counter[slot]).offset();
                (offset, offset)
            }
        };
        if philox {
            acc += draws(slots.seed[slot], target, draft, width, tokens);
        } else {
            acc += black_box(target ^ draft) as f32;
        }
        let emitted = 1 + (slots.rng_counter[slot] % u64::from(width));
        slots.rng_counter[slot] += emitted;
        if arm == Arm::Round {
            slots.target_offset[slot] = target + reservation;
            slots.target_generation[slot] = generation;
            slots.draft_offset[slot] = draft + 4 * u64::from(width - 1);
            slots.draft_generation[slot] = generation;
        }
    }
    acc
}

fn percentile(sorted: &[u64], q: f64) -> u64 {
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

fn arg(args: &[String], name: &str, default: u32) -> u32 {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .map_or(default, |v| v.parse().expect("a numeric argument"))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let steps = arg(&args, "--steps", 4000) as usize;
    let tokens = arg(&args, "--tokens", 32);
    println!("steps {steps} per arm, vocabulary tile {tokens} tokens; ns per step");
    println!(
        "{:>8} {:>4} {:>5} | {:>10} {:>10} | {:>10} {:>10} | {:>8}",
        "what", "rows", "width", "round p50", "round p99", "pos p50", "pos p99", "p50 Δ%"
    );
    for philox in [false, true] {
        for rows in [1usize, 4, 16, 64] {
            for width in [2u32, 4, 6] {
                let mut slots = [Slots::new(), Slots::new()];
                let mut times = [Vec::with_capacity(steps), Vec::with_capacity(steps)];
                let mut sink = 0.0f32;
                for i in 0..steps + steps / 10 {
                    for (index, arm) in [Arm::Round, Arm::Position].into_iter().enumerate() {
                        let started = Instant::now();
                        sink += step(&mut slots[index], arm, rows, width, tokens, philox);
                        let elapsed = started.elapsed().as_nanos() as u64;
                        if i >= steps / 10 {
                            times[index].push(elapsed);
                        }
                    }
                }
                black_box(sink);
                for t in &mut times {
                    t.sort_unstable();
                }
                let (r50, p50) = (percentile(&times[0], 0.5), percentile(&times[1], 0.5));
                println!(
                    "{:>8} {:>4} {:>5} | {:>10} {:>10} | {:>10} {:>10} | {:>+8.1}",
                    if philox { "draws" } else { "key" },
                    rows,
                    width,
                    r50,
                    percentile(&times[0], 0.99),
                    p50,
                    percentile(&times[1], 0.99),
                    (p50 as f64 / r50.max(1) as f64 - 1.0) * 100.0
                );
            }
        }
    }
}
