//! CPU oracle for the scored-prefill (`prompt_logprobs`) reduction.
//!
//! The emitted table stores, per scored prompt position, the chosen token's
//! logprob and ranked alternatives as raw FP32 bits. This module is the
//! reference those values must match: `FP32(logit) - logsumexp(FP32(logits))`,
//! with ties broken by increasing id. It is deliberately scalar and slow.
//!
//! No package currently fills the table (flarepack PR #49 emits the binding
//! without the reduction); these functions define the numeric contract the
//! producer must satisfy. See `docs/87-logprobs-runtime-blocked.md`.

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
    if logits.is_empty() {
        return Some(Vec::new());
    }
    let mut max = f32::NEG_INFINITY;
    let mut min = f32::INFINITY;
    for &value in logits {
        if !value.is_finite() {
            return None;
        }
        max = max.max(value);
        min = min.min(value);
    }
    // Exact left-to-right f32 reduction matching `log_softmax`.
    let mut sum = 0.0f32;
    for &value in logits {
        sum += (value - max).exp();
    }
    let lse = max + sum.ln();
    if !lse.is_finite() || !(min - lse).is_finite() || !(max - lse).is_finite() {
        return None;
    }
    if k == 0 {
        return Some(Vec::new());
    }
    let keep = k.min(logits.len());
    if keep <= 64 {
        let mut top: Vec<(u32, f32)> = Vec::with_capacity(keep);
        for (id, &raw) in logits[..keep].iter().enumerate() {
            top.push((id as u32, ember_core::tiebreak::normalize_zero(raw - lse)));
        }
        top.sort_unstable_by(|a, b| ember_core::tiebreak::compare_ranked(*a, *b));
        let mut threshold = top[keep - 1].1;
        for (offset, &raw) in logits[keep..].iter().enumerate() {
            let lp = raw - lse;
            // `id` strictly increases past every entry already in `top`, so a
            // new entry can beat `top[keep - 1]` iff `lp > threshold` strictly
            // (equal logprobs always lose the lower-id tie-break).
            if lp > threshold {
                let norm = ember_core::tiebreak::normalize_zero(lp);
                let item = ((keep + offset) as u32, norm);
                let mut pos = keep - 1;
                while pos > 0 && ember_core::tiebreak::compare_ranked(item, top[pos - 1]).is_lt() {
                    top[pos] = top[pos - 1];
                    pos -= 1;
                }
                top[pos] = item;
                threshold = top[keep - 1].1;
            }
        }
        return Some(top);
    }

    let mut ranked: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(id, &raw)| (id as u32, ember_core::tiebreak::normalize_zero(raw - lse)))
        .collect();
    if keep < ranked.len() {
        ranked.select_nth_unstable_by(keep, |a, b| ember_core::tiebreak::compare_ranked(*a, *b));
        ranked.truncate(keep);
    }
    ranked.sort_unstable_by(|a, b| ember_core::tiebreak::compare_ranked(*a, *b));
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

    #[test]
    fn bounded_top_k_is_bit_exact_with_full_sort_across_ties_zero_and_large_k() {
        fn oracle_top_k(logits: &[f32], k: usize) -> Option<Vec<(u32, f32)>> {
            if logits.iter().any(|v| !v.is_finite()) {
                return None;
            }
            let values = log_softmax(logits);
            if values.iter().any(|v| !v.is_finite()) {
                return None;
            }
            let mut ranked: Vec<(u32, f32)> = values
                .into_iter()
                .enumerate()
                .map(|(id, v)| (id as u32, ember_core::tiebreak::normalize_zero(v)))
                .collect();
            ranked.sort_unstable_by(|a, b| ember_core::tiebreak::compare_ranked(*a, *b));
            ranked.truncate(k);
            Some(ranked)
        }

        // Includes exact ties, sub-ULP close values that round to the same
        // `raw - lse` logprob, and `-0.0` / `+0.0`.
        let mut logits: Vec<f32> = (0..256)
            .map(|i| match i % 17 {
                0 => 10.0,
                1 => 10.0 + 1e-7,
                2 => -0.0,
                3 => 0.0,
                _ => ((i * 53) % 127) as f32 * 0.1 - 6.0,
            })
            .collect();
        logits[200] = 10.0;
        logits[5] = 10.0;

        for k in [0usize, 1, 2, 5, 20, 64, 65, 128, 256, 300] {
            let got = top_k(&logits, k).unwrap();
            let want = oracle_top_k(&logits, k).unwrap();
            assert_eq!(got.len(), want.len(), "k={k}");
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(g.0, w.0, "id mismatch at k={k}");
                assert_eq!(g.1.to_bits(), w.1.to_bits(), "bits mismatch at k={k}");
            }
        }
        assert_eq!(top_k(&[], 5), Some(Vec::new()));
        assert_eq!(top_k(&[1.0, f32::INFINITY], 0), None);
        assert_eq!(top_k(&[1.0, f32::NAN], 0), None);
        // Overflow in `min - lse` must still return None even when k == 0.
        assert_eq!(top_k(&[f32::MAX, -f32::MAX], 0), None);
    }
}
