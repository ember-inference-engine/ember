//! The one tie-break rule for the decode path: **equal scores keep the lower
//! token id**.
//!
//! Sampling selection and reported `top_logprobs` ordering are two views of the
//! same ranking. Ember used to carry a copy of the rule in each layer (the MTP
//! argmax, the CPU reference sampler, the logprob frame reader and the wire
//! assembler); this module is the single implementation they all use, so a
//! future edit cannot make one of them row-dependent while the others stay
//! deterministic.
//!
//! # The rule
//!
//! Two candidates **tie** when their scores are equal after signed zero is
//! normalised (`-0.0` and `+0.0` are the same logprob, `docs/41` and `docs/56`).
//! A tie is resolved by the **lower token id**, and by nothing else:
//!
//! * **Selection** (greedy argmax, top-k truncation, top-p truncation): highest
//!   score first; equal scores keep the lower id. The selected token is the
//!   lowest id among the highest-scoring candidates. The order depends only on
//!   the score vector, never on a row index, batch size, thread order, hash-map
//!   iteration or the stability of a sort.
//! * **Reporting** (`top_logprobs`): descending score, then ascending id. An
//!   alternative is never emitted before a higher-scoring one, and equal scores
//!   are emitted in id order. The frame reader rejects a package table that is
//!   not already in this order ([`ordered_after`]/[`ranked_in_order`]) instead
//!   of re-sorting a stale or row-scrambled read.
//!
//! NaN never wins a selection, so [`argmax`]/[`argmax_where`] skip NaN entries
//! and a row with nothing better than `-inf` has no token. For ordering, NaN is
//! a malformed score: [`ordered_after`] rejects it and NaN sorts last in
//! [`compare_ranked`] so a caller that has not filtered it still cannot put it
//! first. [`argmax_or_lowest`] is the reference oracle's variant that keeps its
//! historical dead-row floor; the tie rule is the same.
//!
//! # Scope
//!
//! The package's own sampling graph publishes the greedy token on this package
//! family; `docs/130-deterministic-tie-break.md` records that boundary. This
//! module is the rule every host-side selector and every wire ordering uses,
//! and the CPU reference sampler's oracle for the device contract. It changes
//! no score, only which of two equal scores wins.

use std::cmp::Ordering;

/// `-0.0` and `+0.0` are the same logprob; `total_cmp` would otherwise order
/// them. Every comparison in this module normalises first.
#[must_use]
pub fn normalize_zero(value: f32) -> f32 {
    if value == 0.0 {
        0.0
    } else {
        value
    }
}

/// Rank two `(token, score)` candidates: the order a `top_logprobs` list is
/// emitted in and the order a sampler consumes before top-k/top-p truncation.
///
/// `Less` means the left candidate comes first: higher score, then lower id.
/// `-0.0`/`+0.0` compare equal; NaN ranks after every real score (a caller
/// should have rejected it already, see [`ordered_after`]).
#[must_use]
pub fn compare_ranked(left: (u32, f32), right: (u32, f32)) -> Ordering {
    match (left.1.is_nan(), right.1.is_nan()) {
        (true, true) => left.0.cmp(&right.0),
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => normalize_zero(right.1)
            .total_cmp(&normalize_zero(left.1))
            .then_with(|| left.0.cmp(&right.0)),
    }
}

/// Sort `(token, score)` candidates into the one documented order: descending
/// score, ties by ascending token id. `sort_by` with this total comparator has
/// one result for every input permutation, so list order cannot leak in.
pub fn rank_descending(candidates: &mut [(u32, f32)]) {
    candidates.sort_by(|left, right| compare_ranked(*left, *right));
}

/// Whether `next` may follow `previous` in a ranked list: a lower (or equal)
/// score, and for an equal score a strictly higher id. NaN is refused.
#[must_use]
pub fn ordered_after(previous: (u32, f32), next: (u32, f32)) -> bool {
    if previous.1.is_nan() || next.1.is_nan() {
        return false;
    }
    compare_ranked(previous, next) == Ordering::Less
}

/// Whether a whole stored alternative list is in the documented order.
#[must_use]
pub fn ranked_in_order(top: &[(u32, f32)]) -> bool {
    top.iter().all(|candidate| !candidate.1.is_nan())
        && top.windows(2).all(|pair| ordered_after(pair[0], pair[1]))
}

/// Greedy selection over one score row: highest score, ties to the lowest id.
///
/// NaN entries never win and `-inf` is the mask/zero-probability floor, so it
/// is never selected. Returns `None` when the row has no candidate better than
/// `-inf` (empty, all-NaN, or all-`-inf`), which is the sampler's fail-closed
/// "no token" answer.
#[must_use]
pub fn argmax(row: &[f32]) -> Option<u32> {
    argmax_where(row, |_| true)
}

/// [`argmax`] restricted to the ids a mask/grammar allows.
///
/// The mask is consulted per token, so a disallowed score that dominates the
/// raw vector can never win, and the tie rule is unchanged: among the allowed
/// highest scores the lowest id wins. A row with no candidate better than
/// `-inf` has no token.
#[must_use]
pub fn argmax_where<F>(row: &[f32], allowed: F) -> Option<u32>
where
    F: Fn(u32) -> bool,
{
    argmax_inner(row, &allowed, false)
}

/// [`argmax_where`] that keeps the CPU reference sampler's historical
/// dead-row floor: if every allowed score is `-inf` (or NaN), return the
/// lowest allowed id instead of `None`.
///
/// This is *not* the device rule (a fully masked launch publishes nothing), so
/// it is only for the reference oracle whose previous behaviour this change
/// must not alter. The tie rule is the same: a real maximum wins, equal maxima
/// keep the lower id.
#[must_use]
pub fn argmax_or_lowest<F>(row: &[f32], allowed: F) -> Option<u32>
where
    F: Fn(u32) -> bool,
{
    argmax_inner(row, &allowed, true)
}

fn argmax_inner<F>(row: &[f32], allowed: &F, dead_row_floor: bool) -> Option<u32>
where
    F: Fn(u32) -> bool,
{
    let mut best: Option<(u32, f32)> = None;
    let mut lowest_allowed: Option<u32> = None;
    for (index, &score) in row.iter().enumerate() {
        // A token id is a u32; a wider row has no id to return for the tail.
        let Ok(token) = u32::try_from(index) else {
            break;
        };
        if !allowed(token) {
            continue;
        }
        lowest_allowed.get_or_insert(token);
        // `-inf` is the mask/zero-probability floor: it is never a selection,
        // so an all-masked row has no token instead of returning id 0. NaN
        // never wins either. +inf is a real (dominant) score.
        if score.is_nan() || score == f32::NEG_INFINITY {
            continue;
        }
        let replace = match best {
            None => true,
            // Strictly greater, or an exact tie with a lower id. Iteration is
            // ascending, so the second arm is explicit documentation rather
            // than a necessity; `-0.0 == +0.0` is the tie it keeps.
            Some((best_token, best_score)) => {
                score > best_score || (score == best_score && token < best_token)
            }
        };
        if replace {
            best = Some((token, score));
        }
    }
    best.map(|(token, _)| token)
        .or(if dead_row_floor { lowest_allowed } else { None })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_exact_tie_selects_the_lowest_id() {
        // The synthetic exact tie: three candidates share the top bf16 score.
        assert_eq!(argmax(&[1.0, 9.5, 9.5, 9.5, 2.0]), Some(1));
        // Order of the surrounding candidates does not matter; only scores do.
        assert_eq!(argmax(&[9.5, 0.0, 9.5]), Some(0));
        // A masked tie keeps the lowest *allowed* id.
        assert_eq!(argmax_where(&[9.5, 9.5, 9.5], |id| id != 0), Some(1));
        assert_eq!(argmax_where(&[9.5, 9.5, 9.5], |id| id == 2), Some(2));
        assert_eq!(argmax_where(&[1.0, 2.0], |_| false), None);
        // The reference oracle's dead-row floor is the lowest allowed id; the
        // device rule (and `argmax`) has no token at all.
        assert_eq!(argmax_where(&[f32::NEG_INFINITY; 3], |_| true), None);
        assert_eq!(argmax_or_lowest(&[f32::NEG_INFINITY; 3], |_| true), Some(0));
        assert_eq!(
            argmax_or_lowest(&[f32::NEG_INFINITY; 3], |id| id >= 2),
            Some(2)
        );
    }

    #[test]
    fn signed_zero_is_one_score_so_the_lower_id_wins() {
        assert_eq!(argmax(&[-0.0, 0.0]), Some(0));
        assert_eq!(argmax(&[0.0, -0.0]), Some(0));
        // The reporting order must agree: -0.0 does not outrank +0.0.
        let mut tied = [(12, 0.0), (11, -0.0)];
        rank_descending(&mut tied);
        assert_eq!(tied, [(11, -0.0), (12, 0.0)]);
        assert!(ordered_after((11, -0.0), (12, 0.0)));
        assert!(!ordered_after((12, 0.0), (11, -0.0)));
    }

    #[test]
    fn nan_never_wins_and_a_dead_row_has_no_token() {
        assert_eq!(argmax(&[f32::NAN, 3.0, 3.0, f32::NAN]), Some(1));
        assert_eq!(argmax(&[f32::NEG_INFINITY, 3.0, 3.0, f32::NAN]), Some(1));
        assert_eq!(argmax(&[f32::NAN, f32::NAN]), None);
        assert_eq!(argmax(&[f32::NEG_INFINITY, f32::NEG_INFINITY]), None);
        assert_eq!(argmax(&[]), None);
        // A malformed score is never ordered as if it outranked a real one.
        let mut values = [(1, f32::NAN), (2, 1.0)];
        rank_descending(&mut values);
        assert_eq!(
            values.iter().map(|c| c.0).collect::<Vec<_>>(),
            vec![2, 1],
            "NaN ranks last, never before a real score"
        );
        assert!(!ordered_after((2, 1.0), (1, f32::NAN)));
        assert!(!ranked_in_order(&[(1, 1.0), (2, f32::NAN)]));
    }

    #[test]
    fn ranking_is_permutation_independent() {
        let input = [(9, 1.0), (3, 2.0), (7, 2.0), (5, -1.0), (1, 2.0)];
        let mut expected = input;
        rank_descending(&mut expected);
        assert_eq!(
            expected,
            [(1, 2.0), (3, 2.0), (7, 2.0), (9, 1.0), (5, -1.0)]
        );
        // Every rotation of the same list ranks identically.
        for shift in 0..input.len() {
            let mut rotated = Vec::from(input);
            rotated.rotate_left(shift);
            rank_descending(&mut rotated);
            assert_eq!(rotated, expected, "rotation {shift}");
        }
        assert!(ranked_in_order(&expected));
    }

    #[test]
    fn the_same_tie_has_one_answer_for_selection_and_reporting() {
        // One score vector, both views: the selected id is the first ranked id,
        // and reporting emits that id first.
        let row = [0.5f32, 4.0, 4.0, 4.0, 1.0];
        let mut ranked: Vec<(u32, f32)> = row
            .iter()
            .copied()
            .enumerate()
            .map(|(i, v)| (i as u32, v))
            .collect();
        rank_descending(&mut ranked);
        let selected = argmax(&row).unwrap();
        assert_eq!(ranked[0].0, selected);
        assert_eq!(
            ranked.iter().map(|c| c.0).collect::<Vec<_>>(),
            vec![1, 2, 3, 4, 0]
        );
        // The rule is a function of the scores, not of a row or batch slot:
        // the same values under different ids keep the same relative answer.
        let mut shifted: Vec<(u32, f32)> = row
            .iter()
            .copied()
            .enumerate()
            .map(|(i, v)| (i as u32 + 100, v))
            .collect();
        rank_descending(&mut shifted);
        assert_eq!(shifted[0].0, 101);
        // Excluding the lowest tied id promotes the next one, exactly once.
        assert_eq!(argmax_where(&row, |id| id != 1), Some(2));
    }
}
