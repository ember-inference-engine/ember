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
fn graph_policy_max_width(
    catalog: &SpeculativeCatalog,
    named: &super::NamedSpecGraph,
    policy: &VerificationPolicy,
) -> usize {
    if policy.draft_tokens == 0 {
        1
    } else {
        policy
            .draft_tokens
            .saturating_add(1)
            .saturating_add(catalog.verifier_sa_extension_depth(named))
            .min(super::MAX_SPECULATIVE_WIDTH)
    }
}

/// Widest eligible draft-bearing batch in `catalog` under `policy`, applying
/// each verifier's own SA extension depth so SA-extended split verifiers stay
/// eligible when `policy.draft_tokens` equals the raw proposal depth.
fn eligible_wide_cap(catalog: &SpeculativeCatalog, policy: &VerificationPolicy) -> usize {
    if catalog.host_staged_engram() || policy.draft_tokens == 0 {
        return 0;
    }
    catalog
        .graphs()
        .iter()
        .chain(catalog.split_verifiers().iter())
        .filter(|named| {
            let g = named.graph;
            let max_width = graph_policy_max_width(catalog, named, policy);
            g.width > 1
                && g.width <= max_width
                && g.drafts > 0
                && g.drafts <= policy.draft_tokens
                && g.packed > g.batch
                && (policy.max_verification_tokens == 0
                    || g.packed <= policy.max_verification_tokens)
        })
        .map(|named| named.graph.batch)
        .max()
        .unwrap_or(0)
        .min(crate::mtp_cohort::MAX_WIDE_COHORT_LANES)
}

/// Widest in-budget packed device-prefix verification width present on `B = 8`
/// within `policy.draft_tokens`, falling back to `fallback_max` on `W < 8`
/// Export 2+ boots (`W = 6`) or `8` otherwise so missing-graph diagnostics stay
/// pinned to the expected ladder width.
fn ladder_width(catalog: &SpeculativeCatalog, policy: &VerificationPolicy, budget: usize) -> usize {
    let fallback_max = if policy.draft_tokens == 0 {
        1
    } else {
        policy
            .draft_tokens
            .saturating_add(1)
            .saturating_add(catalog_sa_extension_depth(catalog))
            .min(super::MAX_SPECULATIVE_WIDTH)
    };
    let fallback_width = if (MIN_WIDE_COHORT_WIDTH..8).contains(&fallback_max) {
        fallback_max
    } else {
        8
    };
    let mut candidate_widths: Vec<usize> = catalog
        .planning_graphs()
        .iter()
        .filter(|named| {
            let g = named.graph;
            let graph_sa = catalog.verifier_sa_extension_depth(named);
            let max_width = graph_policy_max_width(catalog, named, policy);
            let expected_drafts = g
                .width
                .saturating_sub(1)
                .saturating_sub(graph_sa)
                .min(g.packed.saturating_sub(1));
            named.device_prefix
                && g.batch == 8
                && g.width >= MIN_WIDE_COHORT_WIDTH
                && g.width <= max_width
                && g.drafts > 0
                && g.drafts <= policy.draft_tokens
                && g.drafts == expected_drafts
                && g.packed > g.batch
                && (budget == 0 || g.packed <= budget)
        })
        .map(|named| named.graph.width)
        .collect();
    candidate_widths.sort_unstable();
    candidate_widths.dedup();
    candidate_widths
        .iter()
        .rev()
        .copied()
        .find(|&width| {
            [8, 16, 32]
                .into_iter()
                .all(|batch| wide_batch(catalog, batch, budget, width).is_ok())
        })
        .or_else(|| candidate_widths.last().copied())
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
    let mut continuation = false;
    for named in catalog.planning_graphs() {
        let g = named.graph;
        if g.batch != batch {
            continue;
        }
        if g.width == 1 && g.drafts == 0 {
            continuation = true;
        } else if g.width == width && g.packed > batch && g.packed <= top && named.device_prefix {
            let target_drafts = width
                .saturating_sub(1)
                .saturating_sub(catalog.verifier_sa_extension_depth(named));
            if g.drafts > 0 && g.drafts == target_drafts.min(g.packed.saturating_sub(1)) {
                packed_rows[g.packed] = true;
            }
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
        (policy.max_verification_tokens == 0
            || policy.max_verification_tokens >= C4_POLICY_MIN_PACKED_ROWS)
            && c.planning_graphs().iter().any(|named| {
                let g = named.graph;
                let graph_sa = c.verifier_sa_extension_depth(named);
                let max_width = graph_policy_max_width(c, named, policy);
                if !named.device_prefix
                    || g.batch != C4_POLICY_LANES
                    || g.width > max_width
                    || g.drafts == 0
                    || g.drafts > policy.draft_tokens
                {
                    return false;
                }
                if g.width == 8 && graph_sa == 0 {
                    (g.packed, g.drafts) == (C4_POLICY_MIN_PACKED_ROWS, 7)
                } else if g.width >= MIN_WIDE_COHORT_WIDTH {
                    let expected_drafts = g
                        .width
                        .saturating_sub(1)
                        .saturating_sub(graph_sa)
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
            let width = ladder_width(c, policy, budget);
            for batch in [8, 16, 32] {
                wide_batch(c, batch, budget, width)?;
            }
            let cap = eligible_wide_cap(c, policy).max(32);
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

#[cfg(test)]
mod tests {
    use super::super::{
        seeded_dense_fallback, PackageEligibility, SpecSampler, SpeculativeCatalog,
        VerificationPolicy, REQUIRED_INPUTS, SPECULATIVE_KIND,
    };
    use ember_core::contract::{
        CacheContract, ContractInput, FrontendContract, PageTableView, VisionCapacity,
    };
    use ember_core::{GraphContract, ModelContract};

    fn abi6_graph(name: &str, state_rows: u64, device_prefix: bool) -> GraphContract {
        let mut inputs: Vec<ContractInput> = REQUIRED_INPUTS
            .iter()
            .filter(|required| matches!(required.source, 15 | 2 | 3 | 4 | 6 | 29))
            .map(|required| ContractInput {
                name: required.buffer.to_string(),
                source: required.source,
                indexing: required.indexing,
                value_offset: 0,
                padding: required.padding,
                tensor: None,
            })
            .collect();
        inputs.push(ContractInput {
            name: "page_tables".to_string(),
            source: 14,
            indexing: 3,
            value_offset: 0,
            padding: 0,
            tensor: None,
        });
        if device_prefix {
            inputs.push(ContractInput {
                name: ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.to_string(),
                source: ember_core::contract::SPECULATIVE_PREFIX_LIMIT,
                indexing: 2,
                value_offset: 0,
                padding: 0,
                tensor: None,
            });
        } else {
            inputs.push(ContractInput {
                name: "query_lengths".to_string(),
                source: 5,
                indexing: 2,
                value_offset: 0,
                padding: 0,
                tensor: None,
            });
        }
        GraphContract {
            pending_token: None,
            name: name.to_string(),
            kind: SPECULATIVE_KIND,
            state_rows_per_request: state_rows,
            draft_cursor_lag: Some(0),
            inputs,
        }
    }

    fn abi6_catalog(graphs: Vec<GraphContract>) -> SpeculativeCatalog {
        let model = ModelContract {
            version: 4,
            vocabulary: 248_320,
            vision: VisionCapacity::default(),
            cache: CacheContract {
                page_tokens: 128,
                page_tables: vec![PageTableView {
                    buffer: "page_tables".to_string(),
                    page_offset: 0,
                }],
                regions: 1,
            },
            frontend: FrontendContract::default(),
            audio: None,
            graphs,
        };
        let PackageEligibility::Eligible(catalog) = SpeculativeCatalog::classify(&model) else {
            panic!("synthetic ABI-6 catalog must be eligible");
        };
        catalog.with_sampler(SpecSampler::VocabularyUnfiltered)
    }

    #[test]
    fn sa_extended_split_catalog_with_proposal_depth_policy_admits_wide_and_c4() {
        let mut graphs = Vec::new();
        for &(batch, packeds) in &[
            (4usize, &[8usize, 16][..]),
            (8, &[9, 16, 32, 64, 128]),
            (16, &[17, 32, 64, 128, 256]),
            (32, &[33, 64, 128, 256, 512]),
            (64, &[65, 128, 256, 512, 1024]),
        ] {
            graphs.push(abi6_graph(&format!("speculative{batch}x1"), 1, false));
            graphs.push(abi6_graph(
                &format!("packed-proposal{batch}x6-drafts5"),
                6,
                true,
            ));
            for &p in packeds {
                graphs.push(abi6_graph(
                    &format!("packed-verify{batch}x16-drafts5-tokens{p}"),
                    16,
                    true,
                ));
            }
        }
        let cat = abi6_catalog(graphs);
        let policy = VerificationPolicy {
            draft_tokens: 5,
            adaptive: true,
            max_verification_tokens: 1024,
            alpha: 1.0,
        };
        let (costs, reason) = seeded_dense_fallback(&policy, Some(&cat));
        assert_eq!(costs.cohort_mask_limit, 64, "{reason}");
        assert!(costs.wide_cohort, "{reason}");
        assert!(costs.c4_policy, "{reason}");
    }

    #[test]
    fn hybrid_sa_b1_with_non_sa_wide_ladder_admits_c4_and_b64_wide() {
        let mut graphs = vec![
            abi6_graph("speculative1x1", 1, false),
            abi6_graph("packed-proposal1x6-drafts5", 6, true),
            abi6_graph("packed-verify1x16-drafts5-tokens6", 16, true),
            abi6_graph("packed-verify1x16-drafts5-tokens16", 16, true),
        ];
        for &(batch, packeds) in &[
            (4usize, &[8usize, 24][..]),
            (8, &[9, 13, 19, 28, 42, 48]),
            (16, &[17, 25, 37, 55, 82, 96]),
            (32, &[33, 49, 73, 109, 163, 192]),
            (64, &[65, 97, 145, 217, 256]),
        ] {
            graphs.push(abi6_graph(&format!("speculative{batch}x1"), 1, false));
            graphs.push(abi6_graph(
                &format!("packed-proposal{batch}x6-drafts5"),
                6,
                true,
            ));
            for &p in packeds {
                graphs.push(abi6_graph(
                    &format!("packed-verify{batch}x6-drafts5-tokens{p}"),
                    6,
                    true,
                ));
            }
        }
        let cat = abi6_catalog(graphs);
        let policy = VerificationPolicy::for_catalog(&cat);
        let (costs, reason) = seeded_dense_fallback(&policy, Some(&cat));
        assert_eq!(costs.cohort_mask_limit, 64, "{reason}");
        assert!(costs.wide_cohort, "{reason}");
        assert!(costs.c4_policy, "{reason}");
    }

    #[test]
    fn out_of_budget_and_stray_wider_b8_graphs_do_not_reject_valid_wide_ladder() {
        let mut graphs = vec![
            abi6_graph("packed-speculative8x24-drafts23-tokens192", 24, true),
            abi6_graph("packed-speculative8x16-drafts15-tokens16", 16, true),
        ];
        for &(batch, packeds) in &[
            (8usize, &[9usize, 13, 19, 28, 42, 63, 64][..]),
            (16, &[17, 25, 37, 55, 82, 123, 128]),
            (32, &[33, 49, 73, 109, 128]),
        ] {
            graphs.push(abi6_graph(&format!("speculative{batch}x1"), 1, false));
            for &p in packeds {
                graphs.push(abi6_graph(
                    &format!("packed-speculative{batch}x8-drafts7-tokens{p}"),
                    8,
                    true,
                ));
            }
        }
        let cat = abi6_catalog(graphs);
        let policy = VerificationPolicy {
            draft_tokens: 23,
            adaptive: true,
            max_verification_tokens: 128,
            alpha: 1.0,
        };
        let (costs, reason) = seeded_dense_fallback(&policy, Some(&cat));
        assert_eq!(costs.cohort_mask_limit, 32, "{reason}");
        assert!(costs.wide_cohort, "{reason}");
    }
}
