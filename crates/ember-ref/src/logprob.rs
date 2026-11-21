//! CPU oracle for the scored-prefill (`prompt_logprobs`) reduction.
//!
//! The emitted table stores, per scored prompt position, the chosen token's
//! logprob and ranked alternatives as raw FP32 bits. This module is the
//! reference those values must match: `FP32(logit) - logsumexp(FP32(logits))`,
//! with ties broken by increasing id. It is deliberately scalar and slow.
//!
//! No package currently fills the table packager PR emits the binding
//! without the reduction); these functions define the numeric contract the
//! producer must satisfy. See.

/// Protocol maximum alternatives per position.
pub const MAX_TOP: usize = 20;

/// `out[i] = logits[i] - logsumexp(logits)`, accumulated in f32 like the
/// publisher's reduction. An empty input is an empty output; a non-finite
/// maximum makes every output NaN rather than inventing a value.
#[must_use]
pub fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let Some(max) = logits.iter().copied().reduce(f32::max) else {
        return Vec::new();
    };
    if !max.is_finite() {
        return vec![f32::NAN; logits.len()];
    }
    let sum: f32 = logits.iter().map(|value| (value - max).exp()).sum();
    let lse = max + sum.ln();
    logits.iter().map(|value| value - lse).collect()
}

/// The `k` most likely tokens and their logprobs, ordered by decreasing
/// logprob with ties by increasing id. `None` when any logit or derived value
/// is not finite, because an ordered top-K over NaN has no contract.
#[must_use]
pub fn top_k(logits: &[f32], k: usize) -> Option<Vec<(u32, f32)>> {
    if logits.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let values = log_softmax(logits);
    if values.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let mut ranked: Vec<(u32, f32)> = values
        .into_iter()
        .enumerate()
        .map(|(id, value)| {
            // The publisher normalises signed zero before ranking, and the one
            // tie rule is the lower id (`ember_core::tiebreak`).
            (id as u32, ember_core::tiebreak::normalize_zero(value))
        })
        .collect();
    // A total order, so the unstable sort is safe and gives the same answer
    // for every input permutation.
    ranked.sort_unstable_by(|a, b| ember_core::tiebreak::compare_ranked(*a, *b));
    ranked.truncate(k);
    Some(ranked)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_log_softmax(logits: &[f32]) -> Vec<f64> {
        let max = logits
            .iter()
            .map(|value| f64::from(*value))
            .fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = logits
            .iter()
            .map(|value| (f64::from(*value) - max).exp())
            .sum();
        let lse = max + sum.ln();
        logits.iter().map(|value| f64::from(*value) - lse).collect()
    }

    #[test]
    fn log_softmax_matches_a_f64_reference() {
        let logits = [0.5f32, -1.0, 2.0, 0.0, 3.25];
        for (got, want) in log_softmax(&logits)
            .iter()
            .zip(reference_log_softmax(&logits))
        {
            assert!(
                (f64::from(*got) - want).abs() < 1e-6,
                "got {got}, want {want}"
            );
        }
        assert_eq!(log_softmax(&[]), Vec::<f32>::new());
        assert!(log_softmax(&[f32::NAN]).iter().all(|value| value.is_nan()));
    }

    #[test]
    fn top_k_is_decreasing_then_id_ordered() {
        let ranked = top_k(&[0.0, 2.0, 2.0, -1.0], 3).expect("finite");
        assert_eq!(ranked.len(), 3);
        assert_eq!(ranked[0].0, 1, "equal values break ties by id");
        assert_eq!(ranked[1].0, 2);
        assert_eq!(ranked[2].0, 0);
        assert_eq!(ranked[0].1, ranked[1].1);
        assert!(ranked[1].1 > ranked[2].1);
        assert!(top_k(&[0.0, f32::NAN], 1).is_none());
    }

    /// The ticket's tolerance: every returned top-20 value is within 1e-3 of
    /// the f64 reference computed from the same logits.
    #[test]
    fn top_twenty_values_are_within_one_milli_of_the_reference() {
        let logits: Vec<f32> = (0..128)
            .map(|i| ((i * 37) % 101) as f32 * 0.1 - 5.0)
            .collect();
        let expected = reference_log_softmax(&logits);
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order
            .sort_unstable_by(|&a, &b| expected[b].total_cmp(&expected[a]).then_with(|| a.cmp(&b)));
        let ranked = top_k(&logits, MAX_TOP).expect("finite logits");
        assert_eq!(ranked.len(), MAX_TOP);
        for (position, &(id, value)) in ranked.iter().enumerate() {
            assert_eq!(id as usize, order[position]);
            assert!(
                (f64::from(value) - expected[order[position]]).abs() <= 1e-3,
                "alternative {id}: got {value}, want {}",
                expected[order[position]]
            );
        }
    }
}
