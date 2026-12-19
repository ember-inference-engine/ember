//! CPU reference for the packed grammar mask and the sampler that consumes it.
//!
//! The device contract is one int32 row per request slot, one bit per token id,
//! least-significant bit first: token `t` is allowed iff
//! `(row[t / 32] >> (t % 32)) & 1 == 1`. `ember_core::grammar::pack_vob` is the
//! producer; this module is the oracle a kernel is checked against. Words past
//! the vocabulary (`ceil(vocab/32)`) are padding: bits set there are never token
//! ids, so every operation here only ever looks at ids `0..vocab`.
//!
//! Sampling order is fixed: the mask is applied to the logits *before* any
//! temperature, top-k, top-p or softmax step. A disallowed logit becomes
//! `-inf`, so its probability is exactly zero after the softmax - never a tiny
//! finite floor produced by masking a distribution after the fact. Top-k and
//! top-p then truncate the support of the masked distribution and the kept mass
//! is renormalised (a distribution must sum to one); the masked tokens do not
//! come back.

use std::fmt;

/// Tokens per packed mask word (the device row is int32).
pub const MASK_BITS_PER_WORD: usize = 32;

/// At or below this temperature the sampler is greedy.
const GREEDY_TEMPERATURE: f32 = 1e-8;

/// Whether `token`'s bit is set in the packed row.
///
/// Returns `false` for a token whose word lies outside `row`; the caller owns
/// the vocabulary bound (bits past the vocabulary are padding, never ids).
pub fn allows(row: &[u32], token: u32) -> bool {
    let word = (token as usize) / MASK_BITS_PER_WORD;
    let bit = (token as usize) % MASK_BITS_PER_WORD;
    match row.get(word) {
        Some(word) => (word >> bit) & 1 == 1,
        None => false,
    }
}

/// Pack `ids` into a `words`-long LSB-first row.
///
/// Ids that fall outside `words * 32` cannot be represented and are dropped;
/// duplicates are idempotent.
pub fn allow_mask_from_ids(ids: &[u32], words: usize) -> Vec<u32> {
    let mut row = vec![0u32; words];
    for &id in ids {
        let word = (id as usize) / MASK_BITS_PER_WORD;
        if let Some(word) = row.get_mut(word) {
            *word |= 1u32 << ((id as usize) % MASK_BITS_PER_WORD);
        }
    }
    row
}

/// A mask row that allows every token: the unconstrained sampling row.
pub fn all_ones(words: usize) -> Vec<u32> {
    vec![u32::MAX; words]
}

/// Sampling knobs applied after the mask.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaskParams {
    /// Logit scale; `<= 1e-8` means greedy.
    pub temperature: f32,
    /// Keep the `top_k` most likely tokens; `0` disables top-k.
    pub top_k: u32,
    /// Keep the smallest prefix whose mass reaches `top_p`; `>= 1` disables
    /// top-p and `<= 0` is refused.
    pub top_p: f32,
}

impl Default for MaskParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
        }
    }
}

/// Why a mask or a sampling request could not be honoured.
#[derive(Debug, Clone, PartialEq)]
pub enum MaskError {
    /// The row is narrower than the vocabulary requires.
    RowTooShort { words: usize, needed: usize },
    /// No token in `0..vocab` is allowed. This is not token 0: a grammar that
    /// cannot extend is the engine's `Complete`, not a mask of zeros handed to
    /// the sampler.
    Empty,
    /// The logit vector is not exactly one value per vocabulary entry.
    BadLogits { len: usize, vocab: usize },
    /// A sampling parameter is not usable (NaN, infinite, or `top_p <= 0`).
    BadParam(String),
    /// Nothing could be sampled: the masked distribution carried no mass.
    NoToken,
}

impl fmt::Display for MaskError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RowTooShort { words, needed } => write!(
                f,
                "mask row has {words} words but a vocabulary of this size needs {needed}"
            ),
            Self::Empty => f.write_str("the mask row allows no token in the vocabulary"),
            Self::BadLogits { len, vocab } => write!(
                f,
                "logits length {len} does not match the vocabulary size {vocab}"
            ),
            Self::BadParam(message) => write!(f, "invalid sampling parameter: {message}"),
            Self::NoToken => f.write_str("no token could be sampled from the masked distribution"),
        }
    }
}

impl std::error::Error for MaskError {}

/// Words a vocabulary of `vocab` tokens occupies.
fn needed_words(vocab: usize) -> usize {
    vocab.div_ceil(MASK_BITS_PER_WORD)
}

/// Shape checks shared by every entry point: logits first, then the row.
fn check_shape(logits: &[f32], row: &[u32], vocab: usize) -> Result<(), MaskError> {
    if logits.len() != vocab {
        return Err(MaskError::BadLogits {
            len: logits.len(),
            vocab,
        });
    }
    let needed = needed_words(vocab);
    if row.len() < needed {
        return Err(MaskError::RowTooShort {
            words: row.len(),
            needed,
        });
    }
    Ok(())
}

/// Parameters must be finite; `top_p` must be positive (values `>= 1` simply
/// disable top-p).
fn check_params(params: &MaskParams) -> Result<(), MaskError> {
    if !params.temperature.is_finite() {
        return Err(MaskError::BadParam(format!(
            "temperature {} is not finite",
            params.temperature
        )));
    }
    if !params.top_p.is_finite() {
        return Err(MaskError::BadParam(format!(
            "top_p {} is not finite",
            params.top_p
        )));
    }
    if params.top_p <= 0.0 {
        return Err(MaskError::BadParam(format!(
            "top_p {} must be greater than zero",
            params.top_p
        )));
    }
    Ok(())
}

#[inline]
fn has_any_allowed(row: &[u32], vocab: usize) -> bool {
    let full_words = vocab / MASK_BITS_PER_WORD;
    if row[..full_words].iter().any(|&w| w != 0) {
        return true;
    }
    let rem_bits = vocab % MASK_BITS_PER_WORD;
    if rem_bits > 0 {
        let rem_mask = (1u32 << rem_bits) - 1;
        return (row[full_words] & rem_mask) != 0;
    }
    false
}

#[inline]
fn count_allowed(row: &[u32], vocab: usize) -> usize {
    let full_words = vocab / MASK_BITS_PER_WORD;
    let mut total: usize = row[..full_words]
        .iter()
        .map(|&w| w.count_ones() as usize)
        .sum();
    let rem_bits = vocab % MASK_BITS_PER_WORD;
    if rem_bits > 0 {
        let rem_mask = (1u32 << rem_bits) - 1;
        total += (row[full_words] & rem_mask).count_ones() as usize;
    }
    total
}

/// Word-wise masked greedy argmax matching
/// `ember_core::tiebreak::argmax_or_lowest(logits, |t| allows(row, t))`:
/// highest real logit wins, ties keep lower token id, NaN and `-inf` never win
/// over any real score, and an all-NaN/all-`-inf` allowed set falls back to
/// the lowest allowed id.
#[inline]
fn masked_argmax_or_lowest(logits: &[f32], row: &[u32], vocab: usize) -> Option<u32> {
    let full_words = vocab / MASK_BITS_PER_WORD;
    let (chunks, tail) = logits.as_chunks::<MASK_BITS_PER_WORD>();
    let mut best_score = f32::NEG_INFINITY;
    let mut best_token: Option<u32> = None;
    let mut lowest_allowed: Option<u32> = None;

    for (word_idx, (chunk, &word)) in chunks.iter().zip(&row[..full_words]).enumerate() {
        if word == 0 {
            continue;
        }
        let base = word_idx * MASK_BITS_PER_WORD;
        if word == u32::MAX {
            lowest_allowed.get_or_insert(base as u32);
            for (bit, &score) in chunk.iter().enumerate() {
                if score > best_score {
                    best_score = score;
                    best_token = Some((base + bit) as u32);
                }
            }
        } else {
            lowest_allowed.get_or_insert((base + word.trailing_zeros() as usize) as u32);
            let mut bits = word;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                let score = chunk[bit];
                if score > best_score {
                    best_score = score;
                    best_token = Some((base + bit) as u32);
                }
                bits &= bits - 1;
            }
        }
    }
    if !tail.is_empty() {
        let rem_mask = (1u32 << tail.len()) - 1;
        let word = row[full_words] & rem_mask;
        if word != 0 {
            let base = full_words * MASK_BITS_PER_WORD;
            lowest_allowed.get_or_insert((base + word.trailing_zeros() as usize) as u32);
            let mut bits = word;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                let score = tail[bit];
                if score > best_score {
                    best_score = score;
                    best_token = Some((base + bit) as u32);
                }
                bits &= bits - 1;
            }
        }
    }
    best_token.or(lowest_allowed)
}

/// Apply the mask to `logits` in place: every disallowed logit becomes `-inf`.
///
/// Bits inside the last word but outside `0..vocab` are padding and are not
/// consulted; a row whose only set bits are padding is [`MaskError::Empty`].
pub fn apply_mask(logits: &mut [f32], row: &[u32], vocab: usize) -> Result<(), MaskError> {
    check_shape(logits, row, vocab)?;
    // Check before mutating: an `Empty` refusal leaves the logits untouched.
    if !has_any_allowed(row, vocab) {
        // Every allowed bit was padding: no token of this vocabulary survives.
        return Err(MaskError::Empty);
    }
    let full_words = vocab / MASK_BITS_PER_WORD;
    let (chunks, tail) = logits.as_chunks_mut::<MASK_BITS_PER_WORD>();
    for (chunk, &word) in chunks.iter_mut().zip(&row[..full_words]) {
        if word == u32::MAX {
            continue;
        }
        if word == 0 {
            chunk.fill(f32::NEG_INFINITY);
            continue;
        }
        let mut disallowed = !word;
        while disallowed != 0 {
            let bit = disallowed.trailing_zeros() as usize;
            chunk[bit] = f32::NEG_INFINITY;
            disallowed &= disallowed - 1;
        }
    }
    if !tail.is_empty() {
        let rem_mask = (1u32 << tail.len()) - 1;
        let mut disallowed = (!row[full_words]) & rem_mask;
        while disallowed != 0 {
            let bit = disallowed.trailing_zeros() as usize;
            tail[bit] = f32::NEG_INFINITY;
            disallowed &= disallowed - 1;
        }
    }
    Ok(())
}

/// The masked, temperature-scaled, top-k/top-p-filtered distribution.
///
/// Returns one entry per surviving token, sorted by token id ascending.
/// Disallowed tokens are absent, so their probability is exactly zero; the
/// returned probabilities sum to one (within f32 rounding). Greedy
/// (`temperature <= 1e-8`) returns the single argmax token with probability one,
/// breaking ties by the lowest id.
pub fn masked_distribution(
    logits: &[f32],
    row: &[u32],
    vocab: usize,
    params: &MaskParams,
) -> Result<Vec<(u32, f32)>, MaskError> {
    check_params(params)?;
    check_shape(logits, row, vocab)?;

    if params.temperature <= GREEDY_TEMPERATURE {
        // The shared decode tie rule: highest logit, ties to the lowest id,
        // NaN never wins (`ember_core::tiebreak`). A masked token cannot win.
        // `masked_argmax_or_lowest` matches `argmax_or_lowest` bit-for-bit
        // without allocating an intermediate allowed-token vector.
        let best = masked_argmax_or_lowest(logits, row, vocab).ok_or(MaskError::Empty)?;
        return Ok(vec![(best, 1.0)]);
    }

    let allowed_count = count_allowed(row, vocab);
    if allowed_count == 0 {
        return Err(MaskError::Empty);
    }

    // Mask-before-softmax: collect only allowed scaled logits in one word-wise
    // pass, then exponentiate in place without a second full allocation.
    let inv_temperature = 1.0 / params.temperature;
    let mut weighted: Vec<(u32, f32)> = Vec::with_capacity(allowed_count);
    let mut max = f32::NEG_INFINITY;
    let full_words = vocab / MASK_BITS_PER_WORD;
    let (chunks, tail) = logits.as_chunks::<MASK_BITS_PER_WORD>();
    for (word_idx, (chunk, &word)) in chunks.iter().zip(&row[..full_words]).enumerate() {
        if word == 0 {
            continue;
        }
        let base = word_idx * MASK_BITS_PER_WORD;
        if word == u32::MAX {
            for (bit, &logit) in chunk.iter().enumerate() {
                let scaled = logit * inv_temperature;
                max = max.max(scaled);
                weighted.push(((base + bit) as u32, scaled));
            }
        } else {
            let mut bits = word;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                let scaled = chunk[bit] * inv_temperature;
                max = max.max(scaled);
                weighted.push(((base + bit) as u32, scaled));
                bits &= bits - 1;
            }
        }
    }
    if !tail.is_empty() {
        let rem_mask = (1u32 << tail.len()) - 1;
        let mut bits = row[full_words] & rem_mask;
        let base = full_words * MASK_BITS_PER_WORD;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            let scaled = tail[bit] * inv_temperature;
            max = max.max(scaled);
            weighted.push(((base + bit) as u32, scaled));
            bits &= bits - 1;
        }
    }

    for entry in &mut weighted {
        entry.1 = (entry.1 - max).exp();
    }

    // Most likely first; equal weights keep the lower token id. Because
    // `compare_ranked` is a strict total order, selecting the top-k prefix
    // with `select_nth_unstable_by` and sorting only the `k` winners yields
    // the exact same sequence as sorting the full vector and truncating.
    if params.top_k > 0 && (params.top_k as usize) < weighted.len() {
        let keep = params.top_k as usize;
        weighted.select_nth_unstable_by(keep, |a, b| ember_core::tiebreak::compare_ranked(*a, *b));
        weighted.truncate(keep);
        weighted.sort_unstable_by(|a, b| ember_core::tiebreak::compare_ranked(*a, *b));
    } else {
        weighted.sort_unstable_by(|a, b| ember_core::tiebreak::compare_ranked(*a, *b));
    }

    if params.top_p < 1.0 {
        let total: f32 = weighted.iter().map(|&(_, weight)| weight).sum();
        if !total.is_finite() || total <= 0.0 {
            return Err(MaskError::NoToken);
        }
        let mut cumulative = 0.0;
        let mut keep = 1;
        for (index, &(_, weight)) in weighted.iter().enumerate() {
            cumulative += weight;
            keep = index + 1;
            if cumulative / total >= params.top_p {
                break;
            }
        }
        weighted.truncate(keep);
    }

    let total: f32 = weighted.iter().map(|&(_, weight)| weight).sum();
    if !total.is_finite() || total <= 0.0 {
        return Err(MaskError::NoToken);
    }
    for entry in &mut weighted {
        entry.1 /= total;
    }
    weighted.sort_unstable_by_key(|&(token, _)| token);
    Ok(weighted)
}

/// The allowed token with the highest logit, ties broken by lowest id.
///
/// This is the masked greedy choice: the mask is consulted per token, so a
/// disallowed logit that dominates the raw vector can never win. The tie rule
/// is [`ember_core::tiebreak`], the single rule the decode path uses; this
/// function is the reference oracle for the device contract.
pub fn sample_argmax(logits: &[f32], row: &[u32], vocab: usize) -> Result<u32, MaskError> {
    check_shape(logits, row, vocab)?;
    masked_argmax_or_lowest(logits, row, vocab).ok_or(MaskError::Empty)
}

/// Sample from the masked distribution with a deterministic xorshift64* stream.
///
/// No `rand` dependency and no global state: the same seed, logits and row give
/// the same token. `temperature <= 1e-8` is greedy and ignores the stream.
pub fn sample_seeded(
    logits: &[f32],
    row: &[u32],
    vocab: usize,
    params: &MaskParams,
    seed: u64,
) -> Result<u32, MaskError> {
    let distribution = masked_distribution(logits, row, vocab, params)?;
    if distribution.len() == 1 {
        return Ok(distribution[0].0);
    }
    let mut rng = Xorshift64Star::new(seed);
    let draw = rng.next_unit_f32();
    let mut cumulative = 0.0f32;
    for &(token, probability) in &distribution {
        cumulative += probability;
        if draw < cumulative {
            return Ok(token);
        }
    }
    // f32 rounding can leave the walk just short of one; the last entry owns
    // the remainder of the unit interval.
    distribution
        .last()
        .map(|&(token, _)| token)
        .ok_or(MaskError::NoToken)
}

/// xorshift64*: deterministic, dependency-free sampling stream.
struct Xorshift64Star {
    state: u64,
}

impl Xorshift64Star {
    fn new(seed: u64) -> Self {
        // A zero state is xorshift's fixed point; use the splitmix constant.
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// A uniform value in `[0, 1)` with 24 random bits.
    fn next_unit_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        bits as f32 / (1u32 << 24) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ember_core::grammar::{GrammarEngine, GrammarRequest, GrammarStep};

    /// A ByteLevel tokenizer covering the bytes a small JSON schema emits, plus
    /// the special stop id 24. Single-byte pieces keep the rows easy to reason
    /// about and the vocabulary inside one 32-bit word.
    const TOKENIZER: &str = r#"{
        "decoder": {"type": "ByteLevel"},
        "model": {"vocab": {
            "{": 0, "}": 1, "[": 2, "]": 3, "\"": 4, ":": 5, ",": 6,
            "0": 7, "1": 8, "2": 9, "3": 10, "4": 11, "5": 12, "6": 13,
            "7": 14, "8": 15, "9": 16, "-": 17, ".": 18, "e": 19, "+": 20,
            "a": 21, "b": 22, "c": 23
        }},
        "added_tokens": [{"id": 24, "content": "<|end|>", "special": true}]
    }"#;

    const VOCAB: usize = 25;
    const STOP: u32 = 24;

    const ENUM_SCHEMA: &str = r#"{"enum": ["c", "ab"]}"#;
    const OBJECT_SCHEMA: &str = r#"{
        "type": "object",
        "properties": {
            "a": {
                "type": "object",
                "properties": {"b": {"type": "integer"}},
                "required": ["b"],
                "additionalProperties": false
            },
            "c": {"type": "string", "enum": ["ab"]}
        },
        "required": ["a", "c"],
        "additionalProperties": false
    }"#;
    const ARRAY_SCHEMA: &str = r#"{
        "type": "array",
        "items": {"type": "integer"},
        "minItems": 2,
        "maxItems": 4
    }"#;

    const SCHEMAS: [&str; 3] = [ENUM_SCHEMA, OBJECT_SCHEMA, ARRAY_SCHEMA];

    fn engine() -> GrammarEngine {
        let engine = GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), STOP, 1)
            .expect("fixture engine");
        assert_eq!(engine.vocab_size(), VOCAB, "fixture vocabulary size");
        assert_eq!(engine.mask_words(), 1);
        engine
    }

    fn request(engine: &GrammarEngine, schema: &str) -> GrammarRequest {
        engine
            .request(schema.parse().expect("schema parses as JSON"))
            .expect("schema compiles")
    }

    fn next_row(req: &mut GrammarRequest) -> Vec<u32> {
        match req.step().expect("a mask step") {
            GrammarStep::Tokens(row) => row,
            GrammarStep::Complete => panic!("the grammar completed where a row was expected"),
        }
    }

    fn prob_of(distribution: &[(u32, f32)], token: u32) -> f32 {
        distribution
            .iter()
            .find(|&&(id, _)| id == token)
            .map_or(0.0, |&(_, probability)| probability)
    }

    /// A token's desirability when driving a grammar to completion: stop ids
    /// first (when the grammar offers one), then closers, then punctuation,
    /// then content. This keeps every request bounded while still exercising
    /// multi-token output.
    fn token_preference(token: u32) -> f32 {
        match token {
            STOP => 0.95,
            1 | 3 => 0.90,   // `}` or `]`
            4 => 0.60,       // `"`
            5 | 6 => 0.55,   // `:` or `,`
            0 | 2 => 0.50,   // `{` or `[`
            7..=16 => 0.10,  // digits
            17..=20 => 0.15, // `-`, `.`, `e`, `+`
            _ => 0.05,       // letters
        }
    }

    /// Logits whose raw argmax is a token the row disallows, plus the allowed
    /// preference ordering. The returned id is the deliberately highest raw
    /// logit; it is `None` only when the row allows the whole vocabulary.
    fn logits_with_disallowed_argmax(row: &[u32], vocab: usize) -> (Vec<f32>, Option<u32>) {
        let mut logits: Vec<f32> = (0..vocab)
            .map(|token| {
                if allows(row, token as u32) {
                    token_preference(token as u32)
                } else {
                    -100.0
                }
            })
            .collect();
        let mut disallowed = None;
        for token in 0..vocab as u32 {
            if !allows(row, token) {
                logits[token as usize] = 100.0;
                disallowed = Some(token);
                break;
            }
        }
        (logits, disallowed)
    }

    fn unmasked_argmax(logits: &[f32]) -> u32 {
        let mut best = (0u32, logits[0]);
        for (token, &logit) in logits.iter().enumerate().skip(1) {
            if logit > best.1 {
                best = (token as u32, logit);
            }
        }
        best.0
    }

    /// The declared device layout, implemented independently: the row is
    /// serialised as little-endian bytes, re-read four bytes at a time, and the
    /// mask plus argmax are applied over `0..vocab`. This mirrors the kernel's
    /// byte contract; it is not GPU execution.
    fn device_mirror_argmax(logits: &[f32], row: &[u32], vocab: usize) -> Option<u32> {
        assert_eq!(logits.len(), vocab, "mirror logits");
        let mut bytes = Vec::with_capacity(row.len() * 4);
        for word in row {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        assert!(
            bytes.len() >= needed_words(vocab) * 4,
            "mirror row has {} bytes for {vocab} tokens",
            bytes.len()
        );
        let mut best: Option<(u32, f32)> = None;
        for (token, &logit) in logits.iter().enumerate() {
            let offset = (token / MASK_BITS_PER_WORD) * 4;
            let chunk = [
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ];
            let word = u32::from_le_bytes(chunk);
            if (word >> (token % MASK_BITS_PER_WORD)) & 1 == 0 {
                continue;
            }
            match best {
                None => best = Some((token as u32, logit)),
                Some((best_token, best_value))
                    if logit > best_value
                        || (logit == best_value && (token as u32) < best_token) =>
                {
                    best = Some((token as u32, logit));
                }
                _ => {}
            }
        }
        best.map(|(token, _)| token)
    }

    /// The bit order is LSB-first, proven three ways: the pack layout, a
    /// byte-level reader, and a deliberate MSB-first permutation that must see
    /// different ids (so a flipped implementation would fail the test).
    #[test]
    fn bit_order_is_lsb_first_and_the_msb_permutation_sees_other_ids() {
        let ids = [5u32, 64, 127];
        let row = allow_mask_from_ids(&ids, 4);
        assert_eq!(row, vec![0x20, 0, 1, 0x8000_0000]);

        let allowed: Vec<u32> = (0..128).filter(|&token| allows(&row, token)).collect();
        assert_eq!(allowed, ids, "exactly the packed ids are allowed");
        for token in [4u32, 6, 63, 65, 126, 31, 96] {
            assert!(!allows(&row, token), "neighbour {token} must be rejected");
        }
        assert!(!allows(&row, 128), "beyond the last word is not a token");
        assert!(!allows(&row, u32::MAX), "far out of range is not a token");

        // Byte-level reader: little-endian words, four bytes at a time.
        let bytes: Vec<u8> = row.iter().flat_map(|word| word.to_le_bytes()).collect();
        for token in 0..128u32 {
            let offset = (token as usize / MASK_BITS_PER_WORD) * 4;
            let word = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
            let bit = (word >> (token % 32)) & 1 == 1;
            assert_eq!(bit, allows(&row, token), "byte reader disagrees at {token}");
        }

        // Deliberate MSB-first interpretation of the same row.
        let msb_first = |token: u32| {
            let word = row[token as usize / MASK_BITS_PER_WORD];
            (word >> (31 - (token % 32))) & 1 == 1
        };
        let permuted: Vec<u32> = (0..128).filter(|&token| msb_first(token)).collect();
        assert_eq!(
            permuted,
            vec![26u32, 95, 96],
            "an MSB-first reader maps the bits to different ids"
        );
        assert_ne!(permuted, ids, "the permutation must be observable");
        for token in ids {
            assert!(
                !msb_first(token),
                "MSB-first does not see packed id {token}"
            );
        }
    }

    /// The mask changes the chosen token, not merely its probability: the raw
    /// argmax is token 0, which the row forbids.
    #[test]
    fn the_mask_changes_the_choice() {
        let vocab = 32;
        let mut logits = vec![0.0f32; vocab];
        logits[0] = 10.0;
        logits[7] = 1.0;
        assert_eq!(unmasked_argmax(&logits), 0, "without a mask token 0 wins");

        let row = allow_mask_from_ids(&[7], 1);
        assert_eq!(
            sample_argmax(&logits, &row, vocab).unwrap(),
            7,
            "the allowed token wins even with the lower logit"
        );
        let distribution = masked_distribution(&logits, &row, vocab, &MaskParams::default())
            .expect("a non-empty row distributes");
        assert_eq!(
            prob_of(&distribution, 0),
            0.0,
            "token 0 has zero probability"
        );
        assert_eq!(prob_of(&distribution, 7), 1.0);

        let mut masked = logits.clone();
        apply_mask(&mut masked, &row, vocab).expect("the row allows token 7");
        assert_eq!(masked[0], f32::NEG_INFINITY, "masking is -inf, not a floor");
        assert_eq!(masked[7], 1.0);
        assert_eq!(
            sample_argmax(&masked, &all_ones(1), vocab).unwrap(),
            7,
            "the masked vector itself picks 7"
        );

        // A two-token row keeps only those two in the distribution.
        let row = allow_mask_from_ids(&[5, 7], 1);
        let distribution = masked_distribution(&logits, &row, vocab, &MaskParams::default())
            .expect("distribution");
        assert_eq!(distribution.len(), 2);
        assert_eq!(distribution[0].0, 5);
        assert_eq!(distribution[1].0, 7);
        assert_eq!(prob_of(&distribution, 0), 0.0);

        // Equal logits break ties by the lowest allowed id.
        let tied = vec![0.0f32; vocab];
        assert_eq!(
            sample_argmax(&tied, &row, vocab).unwrap(),
            5,
            "ties go to the lowest token id"
        );
    }

    /// Temperature, top-k and top-p act after the mask; disallowed tokens stay
    /// at exactly zero probability under every setting.
    #[test]
    fn temperature_top_k_and_top_p_keep_masked_tokens_at_zero() {
        let vocab = 32;
        let row = all_ones(1);
        let logits: Vec<f32> = (0..vocab).map(|token| token as f32).collect();

        let uniform = vec![0.0f32; vocab];
        let default = MaskParams::default();
        let distribution =
            masked_distribution(&uniform, &row, vocab, &default).expect("distribution");
        let sum: f32 = distribution
            .iter()
            .map(|&(_, probability)| probability)
            .sum();
        assert!(
            (sum - 1.0).abs() < 1e-5,
            "default distribution sums to {sum}"
        );
        assert_eq!(distribution.len(), vocab);

        // top-k keeps the k highest logits.
        let top_k = MaskParams {
            top_k: 3,
            ..default
        };
        let distribution = masked_distribution(&logits, &row, vocab, &top_k).expect("top-k");
        let ids: Vec<u32> = distribution.iter().map(|&(token, _)| token).collect();
        assert_eq!(ids, vec![29, 30, 31], "the three highest logits, sorted");
        let sum: f32 = distribution
            .iter()
            .map(|&(_, probability)| probability)
            .sum();
        assert!((sum - 1.0).abs() < 1e-5, "top-k renormalises to {sum}");

        // top-p keeps the shortest prefix whose mass reaches p. Uniform 32-way
        // means 16 tokens carry exactly half the mass, 29 carry 0.90625.
        let top_p_half = MaskParams {
            top_p: 0.5,
            ..default
        };
        let distribution = masked_distribution(&uniform, &row, vocab, &top_p_half).expect("top-p");
        assert_eq!(distribution.len(), 16, "exactly half the uniform mass");
        let sum: f32 = distribution
            .iter()
            .map(|&(_, probability)| probability)
            .sum();
        assert!((sum - 1.0).abs() < 1e-5, "top-p renormalises to {sum}");

        let top_p_ninety = MaskParams {
            top_p: 0.9,
            ..default
        };
        let distribution =
            masked_distribution(&uniform, &row, vocab, &top_p_ninety).expect("top-p");
        assert_eq!(distribution.len(), 29, "29/32 = 0.90625 first reaches 0.9");
        assert!(probability_mass(&distribution) - 1.0 < 1e-5);

        // top_p >= 1 disables the filter.
        let disabled = MaskParams {
            top_p: 2.0,
            ..default
        };
        assert_eq!(
            masked_distribution(&uniform, &row, vocab, &disabled)
                .unwrap()
                .len(),
            vocab
        );

        // Greedy ignores temperature noise and the top-k/top-p knobs.
        let mut dominated = vec![0.0f32; vocab];
        dominated[3] = 5.0;
        let greedy = MaskParams {
            temperature: 0.0,
            top_k: 1,
            top_p: 0.25,
        };
        let distribution = masked_distribution(&dominated, &row, vocab, &greedy).expect("greedy");
        assert_eq!(distribution, vec![(3, 1.0)]);
        for seed in [0u64, 1, 7, u64::MAX] {
            assert_eq!(
                sample_seeded(&dominated, &row, vocab, &greedy, seed).unwrap(),
                3
            );
        }
        let tiny_temperature = MaskParams {
            temperature: 1e-9,
            ..default
        };
        assert_eq!(
            sample_seeded(&dominated, &row, vocab, &tiny_temperature, 42).unwrap(),
            3
        );

        // Mask + every knob: token 3 dominates raw logits but the row forbids it.
        let restricted = allow_mask_from_ids(&[5, 7], 1);
        let mut dominated_by_forbidden = vec![0.0f32; vocab];
        dominated_by_forbidden[3] = 100.0;
        for params in [
            default,
            top_k,
            MaskParams {
                temperature: 0.0,
                ..default
            },
            MaskParams {
                top_p: 0.5,
                ..default
            },
        ] {
            let distribution =
                masked_distribution(&dominated_by_forbidden, &restricted, vocab, &params)
                    .expect("restricted distribution");
            assert_eq!(prob_of(&distribution, 3), 0.0, "{params:?} leaks token 3");
            for &(token, probability) in &distribution {
                assert!(allows(&restricted, token), "{token} is not allowed");
                assert!(probability > 0.0, "{token} has null mass in the support");
            }
            let sum: f32 = distribution
                .iter()
                .map(|&(_, probability)| probability)
                .sum();
            assert!((sum - 1.0).abs() < 1e-5, "{params:?} sums to {sum}");
            let sampled = sample_seeded(&dominated_by_forbidden, &restricted, vocab, &params, 9)
                .expect("sampled");
            assert!(allows(&restricted, sampled));
        }
    }

    fn probability_mass(distribution: &[(u32, f32)]) -> f32 {
        distribution
            .iter()
            .map(|&(_, probability)| probability)
            .sum()
    }

    /// Shape and parameter refusals, including padding bits that look allowed
    /// but are not token ids.
    #[test]
    fn malformed_rows_logits_and_parameters_are_refused() {
        let vocab = 65;
        let mut logits = vec![0.0f32; vocab];
        let short_row = vec![u32::MAX; 2];
        assert_eq!(
            apply_mask(&mut logits, &short_row, vocab),
            Err(MaskError::RowTooShort {
                words: 2,
                needed: 3
            })
        );
        assert_eq!(
            masked_distribution(&logits, &short_row, vocab, &MaskParams::default()),
            Err(MaskError::RowTooShort {
                words: 2,
                needed: 3
            })
        );
        assert_eq!(
            sample_argmax(&logits, &short_row, vocab),
            Err(MaskError::RowTooShort {
                words: 2,
                needed: 3
            })
        );

        let zeros = vec![0u32; 1];
        let mut small = vec![0.0f32; 4];
        assert_eq!(apply_mask(&mut small, &zeros, 4), Err(MaskError::Empty));
        let mut untouched = vec![1.0f32; 4];
        assert_eq!(apply_mask(&mut untouched, &zeros, 4), Err(MaskError::Empty));
        assert_eq!(
            untouched,
            vec![1.0f32; 4],
            "a refused mask leaves the logits untouched"
        );
        assert_eq!(
            masked_distribution(&small, &zeros, 4, &MaskParams::default()),
            Err(MaskError::Empty)
        );
        assert_eq!(sample_argmax(&small, &zeros, 4), Err(MaskError::Empty));
        assert_eq!(
            sample_seeded(&small, &zeros, 4, &MaskParams::default(), 1),
            Err(MaskError::Empty)
        );
        assert_ne!(sample_argmax(&small, &zeros, 4), Ok(0u32));

        // Only padding bits set: still empty, because those bits are not ids.
        let mut five = vec![0.0f32; 5];
        let padding_only = vec![!((1u32 << 5) - 1)];
        assert_eq!(
            apply_mask(&mut five, &padding_only, 5),
            Err(MaskError::Empty),
            "bits 5..32 are padding, not tokens"
        );
        // Padding plus one real bit: only the real token survives.
        let padded = vec![(!((1u32 << 5) - 1)) | (1u32 << 3)];
        let distribution = masked_distribution(&five, &padded, 5, &MaskParams::default())
            .expect("token 3 is allowed");
        assert_eq!(distribution, vec![(3, 1.0)]);

        let bad_len = vec![0.0f32; 5];
        assert_eq!(
            apply_mask(&mut bad_len.clone(), &all_ones(1), 4),
            Err(MaskError::BadLogits { len: 5, vocab: 4 })
        );
        assert_eq!(
            sample_argmax(&bad_len, &all_ones(1), 4),
            Err(MaskError::BadLogits { len: 5, vocab: 4 })
        );
        assert_eq!(
            masked_distribution(&bad_len, &all_ones(1), 4, &MaskParams::default()),
            Err(MaskError::BadLogits { len: 5, vocab: 4 })
        );

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let temperature = MaskParams {
                temperature: bad,
                ..MaskParams::default()
            };
            assert!(
                matches!(
                    masked_distribution(&small, &all_ones(1), 4, &temperature),
                    Err(MaskError::BadParam(_))
                ),
                "temperature {bad} is refused"
            );
            let top_p = MaskParams {
                top_p: bad,
                ..MaskParams::default()
            };
            assert!(
                matches!(
                    masked_distribution(&small, &all_ones(1), 4, &top_p),
                    Err(MaskError::BadParam(_))
                ),
                "top_p {bad} is refused"
            );
            assert!(sample_seeded(&small, &all_ones(1), 4, &temperature, 1).is_err());
        }
        for bad_top_p in [0.0f32, -0.5, -0.0] {
            let params = MaskParams {
                top_p: bad_top_p,
                ..MaskParams::default()
            };
            assert!(
                matches!(
                    masked_distribution(&small, &all_ones(1), 4, &params),
                    Err(MaskError::BadParam(_))
                ),
                "top_p {bad_top_p} must be positive"
            );
        }

        // Ids outside the row's capacity are dropped, not wrapped into a word.
        let dropped = allow_mask_from_ids(&[5, 128, 129], 4);
        assert_eq!(dropped, vec![0x20, 0, 0, 0]);
    }

    /// End-to-end over the package's own engine: 1,000 steps across three
    /// schemas, each with a logit vector whose raw argmax is disallowed.
    #[test]
    fn engine_rows_are_read_lsb_first_and_never_emit_an_invalid_token() {
        let engine = engine();
        let mut steps = 0usize;
        let mut steps_with_disallowed = 0usize;
        let mut requests = 0usize;
        let mut schema_cursor = 0usize;

        while steps < 1_000 {
            requests += 1;
            assert!(requests <= 4_096, "the grammars did not complete");
            let mut req = request(&engine, SCHEMAS[schema_cursor % SCHEMAS.len()]);
            schema_cursor += 1;
            loop {
                match req.step().expect("a mask step") {
                    GrammarStep::Complete => break,
                    GrammarStep::Tokens(row) => {
                        assert_eq!(row.len(), engine.mask_words(), "declared row width");
                        assert_eq!(
                            row[0] >> VOCAB,
                            0,
                            "tail bits past the vocabulary stay clear"
                        );
                        let (logits, disallowed) = logits_with_disallowed_argmax(&row, VOCAB);
                        let chosen = sample_argmax(&logits, &row, VOCAB).expect("a sampled token");
                        assert!(allows(&row, chosen), "token {chosen} must be allowed");
                        if let Some(disallowed) = disallowed {
                            assert_eq!(
                                unmasked_argmax(&logits),
                                disallowed,
                                "the deliberate raw argmax is disallowed"
                            );
                            assert_ne!(chosen, disallowed, "the mask must change the choice");
                            steps_with_disallowed += 1;
                        } else {
                            assert_eq!(unmasked_argmax(&logits), chosen);
                        }
                        req.consume(chosen)
                            .expect("the engine accepts the token its own row allowed");
                        steps += 1;
                        if steps == 1_000 {
                            break;
                        }
                    }
                }
            }
        }

        assert_eq!(steps, 1_000);
        assert_eq!(
            steps_with_disallowed, 1_000,
            "every engine row had at least one disallowed token to dominate its raw argmax"
        );
        println!("engine integration: {steps} steps over {requests} requests, 3 schemas");
    }

    /// The stop token's lifecycle, and the all-zero row that must never be read
    /// as token 0.
    #[test]
    fn the_stop_token_is_masked_mid_grammar_and_ends_an_accepting_one() {
        let engine = engine();

        // Mid-grammar: an object must open with `{`; the stop id is masked.
        let mut req = request(&engine, OBJECT_SCHEMA);
        let opening = next_row(&mut req);
        assert!(allows(&opening, 0), "`{{` opens the object");
        assert!(!allows(&opening, STOP), "the stop id is not a JSON token");
        assert!(!allows(&opening, 7), "a digit cannot open the object");

        // An early stop or an unknown id is rejected by the engine.
        let mut early = request(&engine, ENUM_SCHEMA);
        let _ = next_row(&mut early);
        assert!(
            early.consume(STOP).is_err(),
            "a stop token consumed mid-grammar is refused"
        );
        let mut unknown = request(&engine, ENUM_SCHEMA);
        let _ = next_row(&mut unknown);
        assert!(
            unknown.consume(VOCAB as u32 + 7).is_err(),
            "an id outside the vocabulary is refused"
        );

        // Accepting state that can still advance: after `1`, a number may end, so
        // the engine force-allows the stop id.
        let mut ending = request(&engine, r#"{"type": "number"}"#);
        let first = next_row(&mut ending);
        assert!(!allows(&first, STOP), "the stop id is masked at the start");
        assert!(allows(&first, 8), "digit `1` may start a number");
        ending.consume(8).expect("`1` is allowed");
        assert!(ending.is_accepting(), "one digit is a complete number");
        let accepting = next_row(&mut ending);
        assert!(
            allows(&accepting, STOP),
            "the stop id is force-allowed in an accepting state: {accepting:#x?}"
        );
        let chosen = sample_argmax(&logits_for_preference(&accepting), &accepting, VOCAB)
            .expect("the accepting row is not empty");
        assert_eq!(chosen, STOP, "the preference picks the offered stop");
        ending.consume(STOP).expect("the stop id is allowed here");
        assert!(ending.is_complete(), "consuming the stop ends the grammar");
        assert_eq!(ending.step().unwrap(), GrammarStep::Complete);

        // All-zero row: Empty, never token 0.
        let zeros = vec![0u32; 1];
        let mut logits = vec![1.0f32; VOCAB];
        assert_eq!(
            apply_mask(&mut logits, &zeros, VOCAB),
            Err(MaskError::Empty)
        );
        assert_eq!(sample_argmax(&logits, &zeros, VOCAB), Err(MaskError::Empty));
        assert_ne!(sample_argmax(&logits, &zeros, VOCAB), Ok(0u32));
        assert_eq!(
            sample_seeded(&logits, &zeros, VOCAB, &MaskParams::default(), 3),
            Err(MaskError::Empty)
        );
    }

    fn logits_for_preference(row: &[u32]) -> Vec<f32> {
        (0..VOCAB)
            .map(|token| {
                if allows(row, token as u32) {
                    token_preference(token as u32)
                } else {
                    -100.0
                }
            })
            .collect()
    }

    /// 1,000 steps of the reference sampler against an independent byte-level
    /// mirror of the declared kernel layout. Equal sequences prove both agree
    /// on bit order, tie-breaking and the mask boundary.
    #[test]
    fn the_device_mirror_and_the_reference_agree_that_an_all_zero_row_has_no_token() {
        let vocab = 4;
        let logits = vec![0.0f32; vocab];
        let zero = vec![0u32; 1];
        assert_eq!(device_mirror_argmax(&logits, &zero, vocab), None);
        assert_eq!(sample_argmax(&logits, &zero, vocab), Err(MaskError::Empty));
    }

    /// The synthetic exact tie, pinned in the reference sampler: greedy
    /// selection, the top-k boundary and the top-p boundary all keep the
    /// lowest token ids, and the answer is the same in every row/batch order
    /// because no row identity enters the rule
    /// (`ember_core::tiebreak`, `docs/130`).
    #[test]
    fn an_exact_tie_takes_the_lowest_id_in_greedy_top_k_and_top_p() {
        let row = all_ones(1);
        // Tokens 1, 2 and 3 tie at the top; 0 is lower and 4 lower still.
        let logits = vec![1.0f32, 3.0, 3.0, 3.0, 0.0];
        assert_eq!(sample_argmax(&logits, &row, 5), Ok(1));
        // Masking the lowest tied id promotes the next one, not an arbitrary one.
        let without_one = allow_mask_from_ids(&[0, 2, 3, 4], 1);
        assert_eq!(sample_argmax(&logits, &without_one, 5), Ok(2));
        // Signed zero is one score: -0.0 does not lose to +0.0.
        let signed = vec![0.0f32, -0.0, -0.0];
        assert_eq!(sample_argmax(&signed, &row, 3), Ok(0));

        // Top-k at a tie keeps the k lowest ids of the tied group.
        let params = MaskParams {
            temperature: 1.0,
            top_k: 2,
            top_p: 1.0,
        };
        let ranked = masked_distribution(&logits, &row, 5, &params).unwrap();
        assert_eq!(
            ranked.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
            vec![1, 2],
            "top-k keeps the lowest tied ids"
        );
        assert_eq!(ranked[0].1, ranked[1].1, "the kept tie stays a tie");

        // Top-p at a tie truncates at the lowest id that reaches the mass.
        let params = MaskParams {
            temperature: 1.0,
            top_k: 0,
            // The first tied id alone carries 1/3.185 = 0.314 of the mass, so
            // 0.3 stops on the lowest tied id and keeps exactly it.
            top_p: 0.3,
        };
        let ranked = masked_distribution(&logits, &row, 5, &params).unwrap();
        assert_eq!(
            ranked.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
            vec![1],
            "top-p keeps the lowest tied id"
        );
    }

    #[test]
    fn the_reference_and_the_byte_level_device_mirror_pick_the_same_tokens() {
        let engine = engine();
        let mut reference = Vec::new();
        let mut mirror = Vec::new();
        let mut schema_cursor = 0usize;
        let mut requests = 0usize;

        while reference.len() < 1_000 {
            requests += 1;
            assert!(requests <= 4_096, "the grammars did not complete");
            let mut req = request(&engine, SCHEMAS[schema_cursor % SCHEMAS.len()]);
            schema_cursor += 1;
            loop {
                match req.step().expect("a mask step") {
                    GrammarStep::Complete => break,
                    GrammarStep::Tokens(row) => {
                        let (logits, _) = logits_with_disallowed_argmax(&row, VOCAB);
                        let from_reference =
                            sample_argmax(&logits, &row, VOCAB).expect("reference sampler");
                        let from_mirror = device_mirror_argmax(&logits, &row, VOCAB)
                            .expect("mirror finds an allowed token");
                        assert_eq!(
                            from_reference,
                            from_mirror,
                            "step {} disagrees (row {:08x?})",
                            reference.len(),
                            row
                        );
                        reference.push(from_reference);
                        mirror.push(from_mirror);
                        req.consume(from_mirror)
                            .expect("the engine accepts the token its own row allowed");
                        if reference.len() == 1_000 {
                            break;
                        }
                    }
                }
            }
        }

        assert_eq!(reference, mirror, "the two sampling paths diverged");
        assert_eq!(reference.len(), 1_000);
        println!(
            "device mirror: {} steps compared over {} requests",
            mirror.len(),
            requests
        );
    }

    #[test]
    fn word_wise_mask_argmax_and_distribution_are_bit_exact_with_bit_oracle() {
        fn oracle_distribution(
            logits: &[f32],
            row: &[u32],
            params: &MaskParams,
        ) -> Result<Vec<(u32, f32)>, MaskError> {
            let mut allowed = Vec::new();
            for (t, &l) in logits.iter().enumerate() {
                if allows(row, t as u32) {
                    allowed.push((t as u32, l));
                }
            }
            if allowed.is_empty() {
                return Err(MaskError::Empty);
            }
            if params.temperature <= GREEDY_TEMPERATURE {
                let best = ember_core::tiebreak::argmax_or_lowest(logits, |t| allows(row, t))
                    .ok_or(MaskError::Empty)?;
                return Ok(vec![(best, 1.0)]);
            }
            let inv_t = 1.0 / params.temperature;
            let max = allowed
                .iter()
                .map(|&(_, l)| l * inv_t)
                .fold(f32::NEG_INFINITY, f32::max);
            let mut w: Vec<(u32, f32)> = allowed
                .iter()
                .map(|&(t, l)| (t, (l * inv_t - max).exp()))
                .collect();
            ember_core::tiebreak::rank_descending(&mut w);
            if params.top_k > 0 && (params.top_k as usize) < w.len() {
                w.truncate(params.top_k as usize);
            }
            if params.top_p < 1.0 {
                let total: f32 = w.iter().map(|&(_, p)| p).sum();
                if !total.is_finite() || total <= 0.0 {
                    return Err(MaskError::NoToken);
                }
                let mut cum = 0.0;
                let mut keep = 1;
                for (i, &(_, p)) in w.iter().enumerate() {
                    cum += p;
                    keep = i + 1;
                    if cum / total >= params.top_p {
                        break;
                    }
                }
                w.truncate(keep);
            }
            let total: f32 = w.iter().map(|&(_, p)| p).sum();
            if !total.is_finite() || total <= 0.0 {
                return Err(MaskError::NoToken);
            }
            for e in &mut w {
                e.1 /= total;
            }
            w.sort_by_key(|&(t, _)| t);
            Ok(w)
        }

        let mut rng: u64 = 0xD00D_F00D_1234_5678;
        let mut next_u64 = || {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            rng
        };

        for vocab in [1usize, 7, 31, 32, 33, 63, 64, 65, 129, 257] {
            let words = needed_words(vocab);
            // Set padding bits above `vocab` to 1 to prove tail masking ignores them.
            let mut row: Vec<u32> = (0..words)
                .map(|wi| match wi % 4 {
                    0 => u32::MAX,
                    1 => 0,
                    2 => 0x0010_0005,
                    _ => (next_u64() as u32) | 0x8000_0001,
                })
                .collect();
            if let Some(last) = row.last_mut() {
                *last |= !0u32 << (vocab % 32).min(31);
            }
            let logits: Vec<f32> = (0..vocab)
                .map(|i| match i % 11 {
                    0 => 3.5,
                    1 => -0.0,
                    2 => 0.0,
                    _ => ((next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32)) * 8.0 - 4.0,
                })
                .collect();

            // apply_mask parity.
            let mut got_masked = logits.clone();
            apply_mask(&mut got_masked, &row, vocab).unwrap();
            let mut exp_masked = logits.clone();
            for (t, slot) in exp_masked.iter_mut().enumerate() {
                if !allows(&row, t as u32) {
                    *slot = f32::NEG_INFINITY;
                }
            }
            for (g, e) in got_masked.iter().zip(&exp_masked) {
                assert_eq!(g.to_bits(), e.to_bits(), "apply_mask vocab={vocab}");
            }

            // sample_argmax parity (including dead-row NaN / -inf fallback).
            assert_eq!(
                sample_argmax(&logits, &row, vocab).unwrap(),
                ember_core::tiebreak::argmax_or_lowest(&logits, |t| allows(&row, t)).unwrap()
            );
            let dead = vec![f32::NEG_INFINITY; vocab];
            assert_eq!(
                sample_argmax(&dead, &row, vocab).unwrap(),
                ember_core::tiebreak::argmax_or_lowest(&dead, |t| allows(&row, t)).unwrap()
            );

            // masked_distribution parity across greedy, top-k, top-p, and full.
            for params in [
                MaskParams {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                },
                MaskParams {
                    temperature: 0.7,
                    top_k: 5,
                    top_p: 1.0,
                },
                MaskParams {
                    temperature: 0.8,
                    top_k: 12,
                    top_p: 0.9,
                },
                MaskParams {
                    temperature: 1.0,
                    top_k: 0,
                    top_p: 0.75,
                },
                MaskParams::default(),
            ] {
                let got = masked_distribution(&logits, &row, vocab, &params).unwrap();
                let exp = oracle_distribution(&logits, &row, &params).unwrap();
                assert_eq!(got.len(), exp.len(), "vocab={vocab} params={params:?}");
                for (g, e) in got.iter().zip(&exp) {
                    assert_eq!(g.0, e.0);
                    assert_eq!(
                        g.1.to_bits(),
                        e.1.to_bits(),
                        "vocab={vocab} params={params:?}"
                    );
                }
            }
        }
    }
}
