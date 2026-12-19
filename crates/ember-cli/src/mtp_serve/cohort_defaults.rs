//! Boot-only capability test for the wide cohort. #998 c46188 (the #997 speed
//! gate) measured B8/16/32 width-one continuations and W8/D7 device-prefix
//! packed ladders from one spare row to the captured row budget. The test asks for
//! that structure, not for one export's rung list: upstream's packed catalogue
//! spends a fixed graph budget across every captured batch, so a batch ladder
//! with more batches (hyperflare-inference #555: 6/12/24 added) carries fewer
//! rungs per batch. Extra graphs, their order and the publisher are immaterial.
use super::{SpeculativeCatalog, VerificationPolicy};
use std::fmt;

/// Widest verification-row step between consecutive packed rungs, as
/// `(numerator, denominator)`: a W8 round never pads more than half its rows
/// (`3:2`). Wider speculative horizons (`W > 8`, e.g. two-block `W = 15`) span
/// a wider dynamic range under the same graph budget, so their packed ladders
/// step up to `2:1`.
const MAX_RUNG_STEP: (usize, usize) = (3, 2);
const MAX_WIDE_RUNG_STEP: (usize, usize) = (2, 1);

#[derive(Clone, Copy, Debug)]
pub(crate) enum CohortReason {
    State(&'static str),
    WideState {
        cap: usize,
        width: usize,
    },
    Missing {
        batch: usize,
        width: usize,
        packed: usize,
    },
    Gap {
        batch: usize,
        width: usize,
        lower: usize,
        upper: usize,
        step: (usize, usize),
    },
}

impl fmt::Display for CohortReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::State(text) => f.write_str(text),
            Self::WideState { cap, width } => {
                if *cap == 64 {
                    write!(
                        f,
                        "graphs: B8/16/32/64 W1 + packed W{width} ladder; vocabulary-parallel verifier"
                    )
                } else if *cap > 64 {
                    write!(
                        f,
                        "graphs: B8..{cap} W1 + packed W{width} ladder; vocabulary-parallel verifier"
                    )
                } else {
                    write!(
                        f,
                        "graphs: B8/16/32 W1 + packed W{width} ladder; vocabulary-parallel verifier"
                    )
                }
            }
            Self::Missing {
                batch,
                width,
                packed,
            } => write!(f, "missing: B{batch}/W{width}/P{packed}"),
            Self::Gap {
                batch,
                width,
                lower,
                upper,
                step,
            } => write!(
                f,
                "gap: B{batch}/W{width}/P{lower}..{upper} steps over {}:{}",
                step.0, step.1
            ),
        }
    }
}

/// Minimum speculative verification width / draft count eligible for wide
/// cohort admission and the C4 arm (`D = 5 / W = 6` Export 2+ alongside
/// `D = 7 / W = 8` and wider horizons `W > 8`; narrower `W = 4 / D = 3`
/// captures remain excluded). Single source of truth shared with
/// `mtp_cohort::round::C4_POLICY_MIN_WIDTH` and `serve::mtp::c4`.
const MIN_WIDE_COHORT_WIDTH: usize = crate::mtp_cohort::round::C4_POLICY_MIN_WIDTH;
const MIN_WIDE_COHORT_DRAFTS: usize = MIN_WIDE_COHORT_WIDTH - 1;
const C4_POLICY_LANES: usize = crate::mtp_cohort::round::C4_POLICY_LANES;
const C4_POLICY_MIN_PACKED_ROWS: usize = crate::mtp_cohort::round::C4_POLICY_MIN_PACKED_ROWS;

/// Maximum zero-`DraftProbs` point-mass SA tail extension depth declared by
/// split verify graphs in `catalog` beyond their paired `D + 1` proposal width,
/// or `0` on non-SA packages. Reuses [`SpeculativeCatalog::sa_extension_depth`]
/// as the single source of truth.
#[inline]
fn catalog_sa_extension_depth(catalog: &SpeculativeCatalog) -> usize {
    catalog.sa_extension_depth()
}

#[inline]
fn policy_max_width(catalog: &SpeculativeCatalog, policy: &VerificationPolicy) -> usize {
    if policy.draft_tokens == 0 {
        1
    } else {
        policy
            .draft_tokens
            .saturating_add(1)
            .saturating_add(catalog_sa_extension_depth(catalog))
            .min(super::MAX_SPECULATIVE_WIDTH)
    }
}

/// Widest packed device-prefix verification width present on `B = 8` within
/// `policy.draft_tokens`, falling back to `max_width` on `W < 8` Export 2+
/// boots (`W = 6`) or `8` otherwise so missing-graph diagnostics stay pinned
/// to the expected ladder width.
fn ladder_width(catalog: &SpeculativeCatalog, policy: &VerificationPolicy) -> usize {
    let max_width = policy_max_width(catalog, policy);
    let fallback_width = if (MIN_WIDE_COHORT_WIDTH..8).contains(&max_width) {
        max_width
    } else {
        8
    };
    catalog
        .planning_graphs()
        .iter()
        .filter(|named| {
            let g = named.graph;
            named.device_prefix
                && g.batch == 8
                && g.width >= MIN_WIDE_COHORT_WIDTH
                && g.width <= max_width
                && g.drafts > 0
                && g.drafts <= policy.draft_tokens
                && g.packed > g.batch
        })
        .map(|named| named.graph.width)
        .max()
        .unwrap_or(fallback_width)
}

fn wide_batch(
    catalog: &SpeculativeCatalog,
    batch: usize,
    budget: usize,
    width: usize,
) -> Result<(), CohortReason> {
    if budget < 128 {
        return Err(CohortReason::State("missing: 128-row verification budget"));
    }
    let top = (batch * width).min(budget);
    if top <= batch {
        return Err(CohortReason::Missing {
            batch,
            width,
            packed: batch + 1,
        });
    }
    let mut packed_rows = vec![false; top + 1];
    let target_drafts = width
        .saturating_sub(1)
        .saturating_sub(catalog_sa_extension_depth(catalog));
    let mut continuation = false;
    for named in catalog.planning_graphs() {
        let g = named.graph;
        if g.batch != batch {
            continue;
        }
        if g.width == 1 && g.drafts == 0 {
            continuation = true;
        } else if g.width == width
            && g.packed > batch
            && g.packed <= top
            && named.device_prefix
            && g.drafts == target_drafts.min(g.packed.saturating_sub(1))
        {
            packed_rows[g.packed] = true;
        }
    }
    if !continuation {
        return Err(CohortReason::Missing {
            batch,
            width: 1,
            packed: batch,
        });
    }
    for packed in [batch + 1, top] {
        if !packed_rows[packed] {
            return Err(CohortReason::Missing {
                batch,
                width,
                packed,
            });
        }
    }
    let step = if width > 8 {
        MAX_WIDE_RUNG_STEP
    } else {
        MAX_RUNG_STEP
    };
    let mut lower = batch + 1;
    for upper in (batch + 2..=top).filter(|&p| packed_rows[p]) {
        if upper * step.1 > lower * step.0 {
            return Err(CohortReason::Gap {
                batch,
                width,
                lower,
                upper,
                step,
            });
        }
        lower = upper;
    }
    Ok(())
}

/// Resolve admission and diagnostics together; the per-round planner never scans
/// the inventory for boot policy.
pub(super) fn resolve(
    policy: &VerificationPolicy,
    catalog: Option<&SpeculativeCatalog>,
) -> (usize, bool, CohortReason) {
    use CohortReason::State;
    if !policy.adaptive || policy.draft_tokens == 0 {
        return (0, false, State("fixed or draft-free"));
    }
    let capable = catalog
        .ok_or(State("missing: speculative catalogue"))
        .and_then(|c| {
            if !c.vocabulary_parallel() {
                Err(State("missing: vocabulary-parallel verifier"))
            } else if c.host_staged_engram() {
                Err(State("missing: device-staged wide rounds"))
            } else if policy.draft_tokens < MIN_WIDE_COHORT_DRAFTS {
                Err(State("missing: five-draft budget"))
            } else {
                Ok(c)
            }
        });
    // #998 c47593 attributed the four-lane gain to the exact B4/W8/P8/D7
    // device-prefix capture on W8 catalogues (`B4/W8/P9/D7` is refused).
    // Non-W8 catalogues at `W >= MIN_WIDE_COHORT_WIDTH` (Export 2+ W=6/D=5,
    // intermediate W=7/D=6, and wider `W > 8`) admit any legal device-prefix
    // B4 reserving rung (`P >= C4_POLICY_MIN_PACKED_ROWS`, within budget) with
    // exact `drafts == (W - 1).min(P - 1)` because their geometric midpoint
    // ladders may step past P8 (e.g. P9 on W15).
    let c4 = capable.is_ok_and(|c| {
        let budget = if policy.max_verification_tokens == 0 {
            VerificationPolicy::for_catalog(c).max_verification_tokens
        } else {
            policy.max_verification_tokens
        };
        let max_width = policy_max_width(c, policy);
        let sa_ext = catalog_sa_extension_depth(c);
        (policy.max_verification_tokens == 0
            || policy.max_verification_tokens >= C4_POLICY_MIN_PACKED_ROWS)
            && c.planning_graphs().iter().any(|named| {
                let g = named.graph;
                if !named.device_prefix
                    || g.batch != C4_POLICY_LANES
                    || g.width > max_width
                    || g.drafts > policy.draft_tokens
                {
                    return false;
                }
                if g.width == 8 && sa_ext == 0 {
                    (g.packed, g.drafts) == (C4_POLICY_MIN_PACKED_ROWS, 7)
                } else if g.width >= MIN_WIDE_COHORT_WIDTH {
                    let expected_drafts = g
                        .width
                        .saturating_sub(1)
                        .saturating_sub(sa_ext)
                        .min(g.packed.saturating_sub(1));
                    g.packed >= C4_POLICY_MIN_PACKED_ROWS
                        && (budget == 0 || g.packed <= budget)
                        && g.drafts == expected_drafts
                } else {
                    false
                }
            })
    });
    let narrow = crate::mtp_cohort::DEFAULT_COHORT_MASK_LIMIT;
    let (cap, reason) = capable
        .and_then(|c| {
            let budget = if policy.max_verification_tokens == 0 {
                VerificationPolicy::for_catalog(c).max_verification_tokens
            } else {
                policy.max_verification_tokens
            };
            let width = ladder_width(c, policy);
            for batch in [8, 16, 32] {
                wide_batch(c, batch, budget, width)?;
            }
            let cap = c.wide_cohort_cap(policy);
            if cap >= 64 {
                let mut admitted = 32;
                for tier in [64, 128, 256, 512] {
                    if tier > cap {
                        break;
                    }
                    if let Err(missing) = wide_batch(c, tier, budget, width) {
                        return Ok((admitted, missing));
                    }
                    admitted = tier;
                }
                let ok_reason = if width == 8 && admitted == 64 {
                    State("graphs: B8/16/32/64 W1 + packed W8 ladder; vocabulary-parallel verifier")
                } else {
                    CohortReason::WideState {
                        cap: admitted,
                        width,
                    }
                };
                Ok((admitted, ok_reason))
            } else {
                let ok_reason = if width == 8 {
                    State("graphs: B8/16/32 W1 + packed W8 ladder; vocabulary-parallel verifier")
                } else {
                    CohortReason::WideState {
                        cap: cap.min(32),
                        width,
                    }
                };
                Ok((cap.min(32), ok_reason))
            }
        })
        .unwrap_or_else(|missing| (narrow, missing));
    (cap, c4, reason)
}
