use super::{SpeculativeCatalog, VerificationPolicy};
use std::fmt;

const MAX_RUNG_STEP: (usize, usize) = (3, 2);

#[derive(Clone, Copy, Debug)]
pub(crate) enum CohortReason {
    State(&'static str),
    Missing {
        batch: usize,
        width: usize,
        packed: usize,
    },
    Gap {
        batch: usize,
        lower: usize,
        upper: usize,
    },
}

impl fmt::Display for CohortReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::State(text) => f.write_str(text),
            Self::Missing {
                batch,
                width,
                packed,
            } => write!(f, "missing: B{batch}/W{width}/P{packed}"),
            Self::Gap {
                batch,
                lower,
                upper,
            } => write!(
                f,
                "gap: B{batch}/W8/P{lower}..{upper} steps over {}:{}",
                MAX_RUNG_STEP.0, MAX_RUNG_STEP.1
            ),
        }
    }
}

fn wide_batch(
    catalog: &SpeculativeCatalog,
    batch: usize,
    budget: usize,
) -> Result<(), CohortReason> {
    if budget < 128 {
        return Err(CohortReason::State("missing: 128-row verification budget"));
    }
    // W8 on a 64-lane mask uses at most 512 rows, independent of package size.
    let mut packed_rows = [false; 8 * crate::mtp_cohort::round::MAX_WAVE_LANES + 1];
    let top = (batch * 8).min(budget);
    let mut continuation = false;
    for named in catalog.graphs() {
        let g = named.graph;
        if g.batch != batch {
            continue;
        }
        if g.width == 1 && g.drafts == 0 {
            continuation = true;
        } else if g.width == 8 && g.drafts == 7 && named.device_prefix && g.packed <= top {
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
                width: 8,
                packed,
            });
        }
    }
    let mut lower = batch + 1;
    for upper in (batch + 2..=top).filter(|&p| packed_rows[p]) {
        if upper * MAX_RUNG_STEP.1 > lower * MAX_RUNG_STEP.0 {
            return Err(CohortReason::Gap {
                batch,
                lower,
                upper,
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
            } else if policy.draft_tokens < 7 {
                Err(State("missing: seven-draft budget"))
            } else {
                Ok(c)
            }
        });
    let c4 = capable.is_ok_and(|c| {
        (policy.max_verification_tokens == 0 || policy.max_verification_tokens >= 8)
            && c.graphs().iter().any(|named| {
                let g = named.graph;
                named.device_prefix && (g.batch, g.width, g.packed, g.drafts) == (4, 8, 8, 7)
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
            for batch in [8, 16, 32] {
                wide_batch(c, batch, budget)?;
            }
            let cap = c.wide_cohort_cap(policy);
            if cap == 64 {
                if let Err(missing) = wide_batch(c, 64, budget) {
                    return Ok((32, missing));
                }
                Ok((
                    64,
                    State(
                        "graphs: B8/16/32/64 W1 + packed W8 ladder; vocabulary-parallel verifier",
                    ),
                ))
            } else {
                Ok((
                    cap.min(32),
                    State("graphs: B8/16/32 W1 + packed W8 ladder; vocabulary-parallel verifier"),
                ))
            }
        })
        .unwrap_or_else(|missing| (narrow, missing));
    (cap, c4, reason)
}
