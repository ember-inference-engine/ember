//! One speculative **round** at the logits level: propose, verify, accept.
//!
//! A round is the pure, GPU-free transaction a speculative decoder performs
//! between two target launches. Given the draft model's logits and the target
//! model's verification logits, it answers exactly one question: how much of
//! the proposal survives, and where does the draft cache resume?
//!
//! The semantics are the ones `spec_accept_kernel` implements in the reference
//! runtime (`flarepack_dense.cu`): row `i` of the verification logits is the
//! target distribution for the position that draft `i` guessed, so draft `i`
//! is accepted iff its id equals `argmax(verify[i])`. The first mismatch stops
//! the walk — that row's own argmax is the token the target would have emitted
//! there, so it is committed instead of the rejected draft. When every draft
//! agrees, row `K` supplies one bonus token and the walk ends.
//!
//! # Scope
//!
//! This module is deliberately narrow:
//!
//! - **No CUDA and no kernels.** Nothing here launches, stages or reads a
//!   device buffer; a caller hands in plain host slices and gets plain ids.
//! - **No sampling.** Acceptance is greedy argmax, ties resolved to the lowest
//!   id. Temperature, top-k/top-p and the sampler's RNG live above this layer,
//!   and a sampler that changes the distribution must do so before the logits
//!   reach a round.
//! - **No EOS or budget policy.** The kernel suppresses the bonus token when an
//!   accepted token is terminal; that is a request-level policy, so it is not
//!   modelled here. A round always emits `accepted + 1` tokens — this module
//!   has no notion of terminators, `max_tokens`, context edges or stop strings.
//!
//! # Invariants
//!
//! - `committed.len() == accepted + 1`, always: one accepted prefix plus the
//!   one token that ends the walk (the target's correction, or the bonus).
//!   "Accepted drafts" is therefore `committed.len() - 1` here, the
//!   `accepted + 1 == emitted` shape. The ABI-4 record also admits
//!   `accepted == emitted` when an EOS or budget clip removes the bonus; that
//!   policy is outside this module.
//! - A rejected draft is never published: when a draft is rejected
//!   (`accepted < K`), `committed[accepted]` is the verify row's argmax at the
//!   rejection position and differs from `draft[accepted]`.
//! - [`RoundState::cursor`] is the absolute committed-token position. It
//!   advances by `committed.len()` — never by `K`, never by the proposals that
//!   were rejected — and it never regresses. On any error the cursor is left
//!   exactly as it was: a refused round is a rollback. This counter is
//!   lag-free; the ABI-4 record's field 13 applies the package's draft-cache
//!   lag to its own consumed count, not here.
//!
//! # Determinism
//!
//! Every function here is a pure function of its inputs (plus the cursor for
//! [`RoundState::step`]). There is no clock, no RNG, no float summation whose
//! order depends on a thread count, and no allocation whose address can leak
//! into the result. Two calls with the same slices return the same ids.

/// Why a round cannot be formed or a logits matrix cannot be read.
///
/// Every variant leaves [`RoundState`] untouched: the caller can retry with
/// corrected inputs, and a refused round publishes nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoundError {
    /// A logits row has zero entries: there is no token to pick.
    EmptyRow { row: usize },
    /// A row's width differs from the first row's width in the same matrix.
    RaggedRow {
        row: usize,
        width: usize,
        expected: usize,
    },
    /// The row is well formed but has no token: all-NaN, or every entry is
    /// `-inf` (a fully masked row). Not "token 0" — that would publish a
    /// coin flip as a decision.
    NoToken { row: usize },
    /// The row is wider than a `u32` token id space (`width > u32::MAX`), so
    /// its indices could not be token ids.
    RowTooWide { row: usize, width: usize },
    /// Verification supplied a different number of rows than `draft.len() + 1`.
    VerifyRows { got: usize, expected: usize },
    /// The cursor plus this round's committed length does not fit `usize`.
    CursorOverflow { cursor: usize, advance: usize },
}

impl std::fmt::Display for RoundError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RoundError::EmptyRow { row } => write!(f, "row {row} has no logits"),
            RoundError::RaggedRow {
                row,
                width,
                expected,
            } => write!(f, "row {row} is {width} wide, the matrix is {expected}"),
            RoundError::NoToken { row } => {
                write!(f, "row {row} has no unmasked logit to argmax")
            }
            RoundError::RowTooWide { row, width } => {
                write!(f, "row {row} is {width} wide, past the u32 token space")
            }
            RoundError::VerifyRows { got, expected } => {
                write!(f, "verification has {got} rows, the round needs {expected}")
            }
            RoundError::CursorOverflow { cursor, advance } => {
                write!(f, "cursor {cursor} cannot advance by {advance}")
            }
        }
    }
}

impl std::error::Error for RoundError {}

/// The widest row whose indices are still token ids (`u32`).
const MAX_WIDTH: usize = u32::MAX as usize;

/// Greedy argmax of one logits row.
///
/// Ties resolve to the **lowest id** through [`crate::tiebreak::argmax`], the
/// single rule the sampler, top-k/top-p filtering and the reported
/// `top_logprobs` order share (`docs/130-deterministic-tie-break.md`). NaN
/// entries never win a comparison, so a row containing NaN still picks its best
/// real value; a row with nothing better than `-inf` — all-NaN, all-`-inf` — has
/// no token at all.
fn argmax(row: &[f32], row_index: usize) -> Result<u32, RoundError> {
    crate::tiebreak::argmax(row).ok_or(RoundError::NoToken { row: row_index })
}

/// Validate one logits matrix: no empty row, one common width, and a width
/// that fits a `u32` token space. Returns the common width (0 for no rows).
fn check_rows(rows: &[&[f32]]) -> Result<usize, RoundError> {
    let mut width: Option<usize> = None;
    for (row, r) in rows.iter().enumerate() {
        if r.is_empty() {
            return Err(RoundError::EmptyRow { row });
        }
        if r.len() > MAX_WIDTH {
            return Err(RoundError::RowTooWide {
                row,
                width: r.len(),
            });
        }
        match width {
            None => width = Some(r.len()),
            Some(expected) if expected != r.len() => {
                return Err(RoundError::RaggedRow {
                    row,
                    width: r.len(),
                    expected,
                })
            }
            Some(_) => {}
        }
    }
    Ok(width.unwrap_or(0))
}

/// Propose one draft token per draft row: `K` proposals from `K` rows.
///
/// An empty slice is the legal `K = 0` proposal (a width-one round) and yields
/// an empty vector. Every row is validated as part of one matrix, so a ragged
/// proposal matrix is refused before any token is produced.
pub fn propose(draft_logits: &[&[f32]]) -> Result<Vec<u32>, RoundError> {
    check_rows(draft_logits)?;
    let mut drafts = Vec::with_capacity(draft_logits.len());
    for (row, r) in draft_logits.iter().enumerate() {
        drafts.push(argmax(r, row)?);
    }
    Ok(drafts)
}

/// What a verification walk committed.
///
/// `committed` is the tokens to publish, in order, and always holds
/// `accepted + 1` entries; `accepted` counts drafts that matched, i.e. the
/// committed prefix that came from the proposal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Acceptance {
    /// Tokens to publish, in order: `accepted` draft ids plus the one token
    /// from the row where the walk ended. Never empty.
    pub committed: Vec<u32>,
    /// Drafts accepted before the walk stopped, `0..=committed.len() - 1`.
    pub accepted: usize,
}

/// Verify `draft` against `verify_logits` and accept the longest agreeing
/// prefix.
///
/// `verify_logits` must hold exactly `draft.len() + 1` rows: row `i` verifies
/// draft `i`, and row `draft.len()` supplies the bonus token. Rows past the
/// point where the walk stops are never argmax'd, so a masked row beyond the
/// rejection does not matter; the matrix shape is still validated as a whole.
///
/// The result satisfies `committed.len() == accepted + 1`, `accepted <= K` and
/// `committed.len() <= K + 1`. Every committed token equals the argmax of the
/// verify row at its own position; the mismatching draft id never appears at
/// the rejection slot.
pub fn accept(draft: &[u32], verify_logits: &[&[f32]]) -> Result<Acceptance, RoundError> {
    let expected = draft.len().saturating_add(1);
    let got = verify_logits.len();
    if got != expected {
        return Err(RoundError::VerifyRows { got, expected });
    }
    // Shape first: a ragged or empty matrix is malformed regardless of where
    // the walk would have stopped.
    check_rows(verify_logits)?;

    let mut committed = Vec::with_capacity(expected);
    let mut accepted = 0usize;
    for (i, &proposed) in draft.iter().enumerate() {
        let token = argmax(verify_logits[i], i)?;
        committed.push(token);
        if proposed == token {
            accepted += 1;
        } else {
            // The target's own token replaces the rejected draft; the walk
            // ends here.
            break;
        }
    }
    if accepted == draft.len() {
        // Every draft agreed: row K's argmax is the free bonus token.
        committed.push(argmax(verify_logits[draft.len()], draft.len())?);
    }
    Ok(Acceptance {
        committed,
        accepted,
    })
}

/// One round's result: the tokens to commit and the cursor after them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoundOutcome {
    /// Tokens this round publishes, in order (`accepted + 1` of them).
    pub committed: Vec<u32>,
    /// Drafts accepted before the walk stopped.
    pub accepted: usize,
    /// Absolute committed-token position after this round (lag-free; the
    /// ABI-4 record applies the package's draft-cache lag separately).
    pub next_cursor: usize,
}

/// The per-lane round cursor: an absolute position in the committed stream.
///
/// The field is private so the invariant holds by construction — the cursor
/// changes only through [`RoundState::step`], only after every check passed,
/// and only forward.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RoundState {
    cursor: usize,
}

impl RoundState {
    /// Start a lane at absolute committed-token position `cursor`.
    pub fn new(cursor: usize) -> Self {
        Self { cursor }
    }

    /// The committed-token position the next round resumes from.
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    /// Run one round: propose from `draft_logits`, verify against
    /// `verify_logits`, and advance the cursor by what was committed.
    ///
    /// The mutation is atomic: `propose`, `accept` and the cursor addition all
    /// run before `self.cursor` is written, so any error leaves the state
    /// exactly as it was and publishes nothing. The cursor advances by
    /// `committed.len()` — not by the number of drafts offered — so a round of
    /// rejected proposals advances by one, and it never moves backwards.
    pub fn step(
        &mut self,
        draft_logits: &[&[f32]],
        verify_logits: &[&[f32]],
    ) -> Result<RoundOutcome, RoundError> {
        let draft = propose(draft_logits)?;
        let acceptance = accept(&draft, verify_logits)?;
        let advance = acceptance.committed.len();
        let next_cursor = self
            .cursor
            .checked_add(advance)
            .ok_or(RoundError::CursorOverflow {
                cursor: self.cursor,
                advance,
            })?;
        self.cursor = next_cursor;
        Ok(RoundOutcome {
            committed: acceptance.committed,
            accepted: acceptance.accepted,
            next_cursor,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A SplitMix64 generator: deterministic, self-contained, no crate.
    struct SplitMix64(u64);

    impl SplitMix64 {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        /// Uniform in `0..n` (`n > 0`).
        fn below(&mut self, n: usize) -> usize {
            (self.next_u64() % n as u64) as usize
        }
    }

    /// One verification row whose argmax is `token`: zeros with `1.0` at
    /// `token`, so the argmax is unique and the id is easy to read in a
    /// failure.
    fn row_of(width: usize, token: u32) -> Vec<f32> {
        assert!((token as usize) < width);
        let mut row = vec![0.0f32; width];
        row[token as usize] = 1.0;
        row
    }

    fn refs(rows: &[Vec<f32>]) -> Vec<&[f32]> {
        rows.iter().map(Vec::as_slice).collect()
    }

    /// A draft proposal matrix proposing `drafts` from rows of `width`: the
    /// draft row for `drafts[i]` peaks there.
    fn drafts_of(drafts: &[u32], width: usize) -> Vec<Vec<f32>> {
        drafts.iter().map(|&t| row_of(width, t)).collect()
    }

    // ---- table-driven round shapes ------------------------------------

    /// K = 1..=4, full accept / partial accept / zero accept: the committed
    /// ids, the accepted count, the committed length, the next cursor and the
    /// rejection slot's identity.
    #[test]
    fn round_shapes_commit_the_longest_agreeing_prefix() {
        const WIDTH: usize = 256;
        for k in 1..=4usize {
            // For K = 1 the "partial" shape accepts K/2 = 0 drafts, i.e. it is
            // the zero-accept boundary; it is kept in the table so every K runs
            // the same three shapes.
            let partial = k / 2;
            for full in [true, false] {
                let shapes: Vec<(&str, usize)> = if full {
                    vec![("full", k)]
                } else {
                    vec![("partial", partial), ("zero", 0)]
                };
                for (name, accepted_expected) in shapes {
                    let tid = |i: usize| 10 + i as u32;
                    let drafts: Vec<u32> = (0..k).map(tid).collect();
                    // Rows 0..accepted agree; the row at the stop position
                    // carries a correction token, unless every draft agreed, in
                    // which case row K is the bonus.
                    let mut verify = Vec::with_capacity(k + 1);
                    for (i, &draft) in drafts.iter().enumerate() {
                        if i < accepted_expected {
                            verify.push(row_of(WIDTH, draft));
                        } else if i == accepted_expected {
                            verify.push(row_of(WIDTH, 90 + i as u32));
                        } else {
                            // Never reached by the walk; an unmistakable row
                            // proves the walk does not read past the stop.
                            verify.push(row_of(WIDTH, 200 + i as u32));
                        }
                    }
                    verify.push(row_of(WIDTH, 77));
                    let verify = refs(&verify);

                    let mut state = RoundState::new(5);
                    let out = state
                        .step(&refs(&drafts_of(&drafts, WIDTH)), &verify)
                        .unwrap();

                    assert_eq!(out.accepted, accepted_expected, "K={k} {name}");
                    assert_eq!(
                        out.committed.len(),
                        accepted_expected + 1,
                        "K={k} {name}: committed is accepted + 1"
                    );
                    assert_eq!(out.committed.len(), out.accepted + 1);
                    let mut want: Vec<u32> = drafts[..accepted_expected].to_vec();
                    want.push(if accepted_expected < k {
                        90 + accepted_expected as u32
                    } else {
                        77
                    });
                    assert_eq!(out.committed, want, "K={k} {name}");
                    assert_eq!(out.next_cursor, 5 + out.committed.len());
                    assert_eq!(state.cursor(), out.next_cursor);
                    for (i, &token) in out.committed.iter().enumerate() {
                        assert_eq!(
                            token,
                            argmax(verify[i], i).unwrap(),
                            "K={k} {name}: committed[{i}] is the verify argmax"
                        );
                    }
                    assert_eq!(out.committed[..out.accepted], drafts[..out.accepted]);
                    if accepted_expected < k {
                        assert_ne!(
                            out.committed[accepted_expected], drafts[accepted_expected],
                            "K={k} {name}: the rejected draft is not published"
                        );
                    }
                }
            }
        }
    }

    // ---- seeded property test -----------------------------------------

    /// 1,000 seeded rounds over random K, vocab, cursor and hostile logits
    /// values: every invariant a caller relies on, checked on every case.
    #[test]
    fn seeded_rounds_hold_every_invariant() {
        // Ties, a strict winner, `-inf` and NaN all appear; each row is then
        // forced to keep at least one finite entry.
        const VALUES: [f32; 8] = [0.0, 1.0, 1.0, 2.0, -1.0, f32::NEG_INFINITY, f32::NAN, 0.5];
        let mut rng = SplitMix64::new(0x5EED_1234_ABCD_0001);
        for case in 0..1_000usize {
            let k = 1 + rng.below(4);
            let vocab = 1 + rng.below(6);
            let cursor = rng.below(1_000);

            let mut logits = |rows: usize| -> Vec<Vec<f32>> {
                let mut m = Vec::with_capacity(rows);
                for _ in 0..rows {
                    let mut r: Vec<f32> = (0..vocab)
                        .map(|_| VALUES[rng.below(VALUES.len())])
                        .collect();
                    if !r.iter().any(|x| x.is_finite()) {
                        // Guarantee a token: the round must not be refused by
                        // the generator, only by the semantics under test.
                        r[rng.below(vocab)] = 0.25;
                    }
                    m.push(r);
                }
                m
            };
            let draft_rows = logits(k);
            let verify_rows = logits(k + 1);
            let draft_refs = refs(&draft_rows);
            let verify_refs = refs(&verify_rows);

            let mut state = RoundState::new(cursor);
            let mut again = RoundState::new(cursor);
            let out = state
                .step(&draft_refs, &verify_refs)
                .unwrap_or_else(|e| panic!("case {case}: {e}"));
            let second = again
                .step(&draft_refs, &verify_refs)
                .unwrap_or_else(|e| panic!("case {case} rerun: {e}"));
            assert_eq!(out, second, "case {case}: determinism");
            assert_eq!(state, again, "case {case}: state determinism");

            let proposals = propose(&draft_refs).unwrap();
            assert_eq!(proposals.len(), k, "case {case}");
            assert!(
                (1..=k + 1).contains(&out.committed.len()),
                "case {case}: committed length {} out of 1..={}",
                out.committed.len(),
                k + 1
            );
            assert_eq!(
                out.accepted,
                out.committed.len() - 1,
                "case {case}: accepted is committed - 1"
            );
            assert!(out.accepted <= k, "case {case}");
            assert_eq!(
                out.next_cursor,
                cursor + out.committed.len(),
                "case {case}: cursor advances by the committed length"
            );
            assert!(
                out.next_cursor >= cursor,
                "case {case}: cursor never regresses"
            );
            assert_eq!(state.cursor(), out.next_cursor, "case {case}");
            assert_eq!(again.cursor(), out.next_cursor, "case {case}: lockstep");

            for (i, &token) in out.committed.iter().enumerate() {
                assert_eq!(
                    token,
                    argmax(verify_refs[i], i).unwrap(),
                    "case {case}: committed[{i}] is verify row {i}'s argmax"
                );
            }
            assert_eq!(
                out.committed[..out.accepted],
                proposals[..out.accepted],
                "case {case}: the accepted prefix is the proposal"
            );
            if out.accepted < k {
                assert_ne!(
                    out.committed[out.accepted], proposals[out.accepted],
                    "case {case}: the rejected draft never publishes"
                );
                assert_eq!(
                    out.committed[out.accepted],
                    argmax(verify_refs[out.accepted], out.accepted).unwrap(),
                    "case {case}: the rejection slot carries the target token"
                );
            }
        }
    }

    // ---- refusals and atomicity ---------------------------------------

    /// Every refusal leaves the cursor where it was and returns its typed
    /// error.
    #[test]
    fn refusals_are_typed_and_leave_the_cursor_alone() {
        let draft = drafts_of(&[3], 4);

        // Verification must have exactly draft.len() + 1 rows.
        let short_rows = [row_of(4, 3)];
        let short = refs(&short_rows);
        let mut state = RoundState::new(9);
        assert_eq!(
            state.step(&refs(&draft), &short),
            Err(RoundError::VerifyRows {
                got: 1,
                expected: 2
            })
        );
        assert_eq!(state.cursor(), 9);
        assert_eq!(
            accept(&[3], &short),
            Err(RoundError::VerifyRows {
                got: 1,
                expected: 2
            })
        );

        // A ragged verification matrix names the offending row.
        let ragged_rows = [row_of(4, 3), vec![0.0, 1.0, 0.0]];
        let ragged = refs(&ragged_rows);
        assert_eq!(
            state.step(&refs(&draft), &ragged),
            Err(RoundError::RaggedRow {
                row: 1,
                width: 3,
                expected: 4
            })
        );
        assert_eq!(state.cursor(), 9);

        // Ragged proposals are refused as one matrix too.
        let ragged_draft_rows = [row_of(4, 3), row_of(5, 2)];
        let ragged_drafts = refs(&ragged_draft_rows);
        assert_eq!(
            propose(&ragged_drafts),
            Err(RoundError::RaggedRow {
                row: 1,
                width: 5,
                expected: 4
            })
        );

        // An empty row has no token.
        let empty_rows = [Vec::new(), row_of(4, 3)];
        let empty = refs(&empty_rows);
        assert_eq!(
            state.step(&refs(&draft), &empty),
            Err(RoundError::EmptyRow { row: 0 })
        );
        assert_eq!(state.cursor(), 9);
        assert_eq!(
            propose(&refs(&[Vec::new()])),
            Err(RoundError::EmptyRow { row: 0 })
        );

        // A fully masked row (every logit `-inf`, what a grammar mask leaves)
        // is `NoToken`, not token 0.
        let masked_rows = [vec![f32::NEG_INFINITY; 4], row_of(4, 3)];
        let masked = refs(&masked_rows);
        assert_eq!(
            state.step(&refs(&draft), &masked),
            Err(RoundError::NoToken { row: 0 })
        );
        assert_eq!(state.cursor(), 9);
        // All-NaN is equally tokenless, and NaN next to `-inf` does not
        // rescue the row.
        let nan_rows = [vec![f32::NAN; 4], row_of(4, 3)];
        let nan = refs(&nan_rows);
        assert_eq!(
            state.step(&refs(&draft), &nan),
            Err(RoundError::NoToken { row: 0 })
        );
        let nan_inf_rows = [vec![f32::NAN, f32::NEG_INFINITY], vec![0.0, 1.0]];
        let nan_inf = refs(&nan_inf_rows);
        assert_eq!(
            state.step(&refs(&draft), &nan_inf),
            Err(RoundError::NoToken { row: 0 })
        );
        assert_eq!(state.cursor(), 9);

        // Cursor overflow: the round itself is valid, the position is not.
        let bonus_rows = [row_of(4, 3)];
        let bonus = refs(&bonus_rows);
        let mut full = RoundState::new(usize::MAX);
        assert_eq!(
            full.step(&[], &bonus),
            Err(RoundError::CursorOverflow {
                cursor: usize::MAX,
                advance: 1
            })
        );
        assert_eq!(full.cursor(), usize::MAX, "overflow rolled the cursor back");
    }

    /// A row with some finite value and some `-inf` picks the finite maximum,
    /// and ties resolve to the lowest id.
    #[test]
    fn tie_breaks_and_masked_entries_pick_the_lowest_id() {
        assert_eq!(argmax(&[f32::NEG_INFINITY, 3.0, 3.0, f32::NAN], 0), Ok(1));
        assert_eq!(argmax(&[0.5, 0.5, 0.5], 0), Ok(0));
        assert_eq!(argmax(&[f32::NAN, f32::NAN, 0.0, f32::NAN], 0), Ok(2));
        assert_eq!(argmax(&[7.0], 0), Ok(0));
        assert_eq!(
            argmax(&[f32::NEG_INFINITY], 0),
            Err(RoundError::NoToken { row: 0 })
        );
        // `argmax` itself does not validate width; an empty row simply has no
        // token, and `check_rows` is what names it `EmptyRow`.
        assert_eq!(argmax(&[], 3), Err(RoundError::NoToken { row: 3 }));

        // Through the round: the proposal and the commit both take the lowest
        // tied id, so a tie reads as agreement.
        let tied: &[f32] = &[0.4, 0.4, 0.1];
        let out = accept(&[0], &[tied, tied]).unwrap();
        assert_eq!(
            out,
            Acceptance {
                committed: vec![0, 0],
                accepted: 1
            }
        );
    }

    /// Acceptance is a *prefix* rule: a draft that matches after an earlier
    /// mismatch must not be accepted or published. Only the two tokens up to
    /// the first mismatch commit.
    #[test]
    fn a_later_match_after_a_mismatch_is_not_accepted() {
        let drafts = [2, 3, 5];
        let verify_rows = [row_of(8, 2), row_of(8, 0), row_of(8, 5), row_of(8, 7)];
        let acc = accept(&drafts, &refs(&verify_rows)).unwrap();
        assert_eq!(acc.accepted, 1);
        assert_eq!(acc.committed, vec![2, 0]);
        assert!(
            !acc.committed.contains(&5),
            "draft[2] matched row 2 but is not a prefix"
        );
    }

    /// `K = 0` is a legal round: exactly the one verify token commits and the
    /// cursor advances by one.
    #[test]
    fn zero_draft_round_commits_the_single_verify_token() {
        assert_eq!(propose(&[]), Ok(Vec::new()));
        let verify_rows = [row_of(6, 4)];
        let verify = refs(&verify_rows);
        let acc = accept(&[], &verify).unwrap();
        assert_eq!(
            acc,
            Acceptance {
                committed: vec![4],
                accepted: 0
            }
        );

        let mut state = RoundState::new(5);
        let out = state.step(&[], &verify).unwrap();
        assert_eq!(
            out,
            RoundOutcome {
                committed: vec![4],
                accepted: 0,
                next_cursor: 6
            }
        );
        assert_eq!(state.cursor(), 6);
        assert_eq!(state.cursor(), 5 + out.committed.len());
    }
}
