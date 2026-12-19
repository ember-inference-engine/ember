//! Replay-only restore and selector re-run for the non-wave MTP decision.
//!
//! Kept out of `select.rs` so the recorder (step 1) carries no restore path:
//! a boot that only writes the ledger compiles this module without using it,
//! and the CPU replay is the only caller. No production selection reads it.
#![allow(dead_code)]

use crate::mtp_cohort::LaneMask;
use crate::mtp_serve::{
    NamedSpecGraph, RoundCosts, SelectionCatalog, ServingLane, ServingLaneSnapshot,
    VerificationPolicy,
};
use crate::planner_ledger::select::{
    lane_mask_from_positions, selected_plan, MtpDecisionInput, MtpSelect, MtpSelectedGroup,
    MtpSelectedPlan,
};
use anyhow::{bail, Result};

/// Reconstruct the catalogue view a recorded decision read. The caller owns
/// the returned graphs for the selector's borrow.
pub(crate) fn graph_vec(input: &MtpDecisionInput) -> Vec<NamedSpecGraph> {
    input
        .catalog
        .graphs
        .iter()
        .map(|graph| NamedSpecGraph {
            name: graph.name.clone(),
            graph: ember_core::mtp::SpecGraph {
                batch: graph.batch,
                drafts: graph.drafts,
                width: graph.width,
                packed: graph.packed,
            },
            device_prefix: graph.device_prefix,
            draft_bindings: graph.draft_bindings,
            state_rows_per_request: graph.state_rows_per_request,
            draft_cursor_lag: graph.draft_cursor_lag,
        })
        .collect()
}

/// Convert recorded lanes back to the exact selector input.
pub(crate) fn lanes_from(input: &MtpDecisionInput) -> Vec<ServingLane> {
    input
        .lanes
        .iter()
        .map(ServingLaneSnapshot::to_lane)
        .collect()
}

/// Re-run the non-wave selector on a recorded input and return the decision it
/// makes. The replay layer compares this with the recorded `mtp_select`.
pub(crate) fn replay_select(input: &MtpDecisionInput) -> Result<MtpSelect> {
    let graphs = graph_vec(input);
    let catalog = SelectionCatalog {
        graphs: &graphs,
        host_staged_engram: input.catalog.host_staged_engram,
        prior_packed: input.prior.prior_packed,
        decision_id: None,
        sa_extension_depth: 0,
    };
    let lanes = lanes_from(input);
    let policy = input.policy.to_policy();
    let now = std::time::Instant::now();
    let costs = input
        .costs
        .as_ref()
        .map(|costs| RoundCosts::from_snapshot_at(costs, now));
    match input.route.branch.as_str() {
        "legacy_decision" => replay_legacy(input, &catalog, &lanes, &policy, costs.as_ref(), now),
        "deterministic" | "deterministic_cover" | "dense_only" => {
            replay_partition(input, &catalog, &lanes, &policy)
        }
        "one_lane" | "legacy_packed" | "legacy_width_one" => {
            if input.lanes.is_empty() {
                bail!("decision {} recorded no lanes", input.decision_id);
            }
            match catalog.select(
                &lanes,
                &policy,
                costs.as_ref(),
                input.route.prior_pin.map(|pin| pin as usize),
                now,
            ) {
                Ok((plan, value, duration)) => Ok(MtpSelect {
                    decision_id: input.decision_id,
                    site: input.site.clone(),
                    branch: input.route.branch.clone(),
                    submitted: !plan.submitted.is_empty(),
                    reason: plan.width_reason_name().map(str::to_string),
                    plan: Some(selected_plan(
                        &plan,
                        value,
                        duration,
                        costs.as_ref().and_then(|costs| {
                            costs
                                .rank_window_at(now, &plan.named.name)
                                .map(|w| w.rate())
                        }),
                    )),
                }),
                // A recorded refusal is a decision too: compare the same
                // refused target instead of aborting the offline pass.
                Err(_) => Ok(MtpSelect {
                    decision_id: input.decision_id,
                    site: input.site.clone(),
                    branch: input.route.branch.clone(),
                    submitted: false,
                    reason: Some("selector_refused".to_string()),
                    plan: None,
                }),
            }
        }
        branch => bail!("unknown non-wave planner branch {branch:?}"),
    }
}

fn replay_legacy(
    input: &MtpDecisionInput,
    catalog: &SelectionCatalog,
    lanes: &[ServingLane],
    policy: &VerificationPolicy,
    costs: Option<&RoundCosts>,
    now: std::time::Instant,
) -> Result<MtpSelect> {
    let route = &input.route;
    let dense = || MtpSelect {
        decision_id: input.decision_id,
        site: input.site.clone(),
        branch: route.branch.clone(),
        submitted: false,
        reason: Some("dense".to_string()),
        plan: None,
    };
    let sidecar_lanes: Vec<&ServingLane> = lanes
        .iter()
        .filter(|lane| !lane.lane.is_finished())
        .collect();
    if route.live > route.mask_limit
        || route.live < 2
        || !policy.adaptive
        || policy.draft_tokens == 0
        || route.no_sidecar
        || sidecar_lanes.len() < 2
    {
        return Ok(dense());
    }
    let Some(costs) = costs else {
        return Ok(dense());
    };
    let dense_alternative = crate::mtp_serve::DenseAlternative {
        measured_rate: input.dense.measured_rate_bits.map(f64::from_bits),
        trace: input.dense.trace,
    };
    match crate::mtp_serve::legacy_choice(
        catalog,
        costs,
        lanes,
        policy,
        route.live,
        dense_alternative,
        || input.dense.us,
        input.route.prior_pin.map(|pin| pin as usize),
        now,
    ) {
        crate::mtp_serve::LegacyChoice::Dense => Ok(dense()),
        crate::mtp_serve::LegacyChoice::WidthOne(plan, value, duration) => Ok(MtpSelect {
            decision_id: input.decision_id,
            site: input.site.clone(),
            branch: route.branch.clone(),
            submitted: true,
            reason: Some("width_one".to_string()),
            plan: Some(selected_plan(&plan, value, duration, None)),
        }),
        crate::mtp_serve::LegacyChoice::Packed(plan, value, duration) => Ok(MtpSelect {
            decision_id: input.decision_id,
            site: input.site.clone(),
            branch: route.branch.clone(),
            submitted: true,
            reason: Some("packed".to_string()),
            plan: Some(selected_plan(&plan, value, duration, None)),
        }),
    }
}

fn replay_partition(
    input: &MtpDecisionInput,
    catalog: &SelectionCatalog,
    _lanes: &[ServingLane],
    policy: &VerificationPolicy,
) -> Result<MtpSelect> {
    let cover = input.site == "cover";
    let groups = crate::mtp_serve::partition_groups(catalog, &input.route.sidecar, policy, cover);
    let Some(groups) = groups else {
        return Ok(MtpSelect {
            decision_id: input.decision_id,
            site: input.site.clone(),
            branch: input.route.branch.clone(),
            submitted: false,
            reason: Some(
                if cover {
                    "cover_refused"
                } else {
                    "dense_fallback"
                }
                .to_string(),
            ),
            plan: None,
        });
    };
    // A cover plan's lanes are the sidecar subset in live order; a
    // deterministic partition indexes the full live wave.
    let compact: Vec<usize> = if cover {
        (0..input.route.sidecar.len())
            .filter(|&position| input.route.sidecar[position])
            .collect()
    } else {
        (0..input.route.sidecar.len()).collect()
    };
    let mut selected: Vec<MtpSelectedGroup> = Vec::new();
    let mut mask = LaneMask::EMPTY;
    let mut lengths = vec![0usize; compact.len()];
    let mut submitted: Vec<usize> = Vec::new();
    let mut total_rows = 0usize;
    let mut first: Option<(String, Option<String>)> = None;
    for group in &groups {
        let positions: Vec<usize> = group
            .positions
            .iter()
            .filter_map(|position| {
                if cover {
                    compact.binary_search(position).ok()
                } else {
                    (*position < compact.len()).then_some(*position)
                }
            })
            .collect();
        let group_mask = lane_mask_from_positions(&positions);
        mask |= group_mask;
        match &group.plan {
            Some(plan) => {
                let group_lengths: Vec<usize> = plan
                    .lengths
                    .iter()
                    .map(|length| length.unwrap_or(0))
                    .collect();
                let mut group_submitted: Vec<usize> = Vec::new();
                let mut group_rows = 0usize;
                for (row, &position) in positions.iter().enumerate() {
                    let length = group_lengths.get(row).copied().unwrap_or(0);
                    lengths[position] = length;
                    if length > 0 {
                        group_submitted.push(position);
                        group_rows += length;
                        total_rows += length;
                    }
                }
                submitted.extend(group_submitted.clone());
                if first.is_none() {
                    first = Some((group.kind_name().to_string(), Some(plan.named.name.clone())));
                }
                selected.push(MtpSelectedGroup {
                    kind: group.kind_name().to_string(),
                    graph: Some(plan.named.name.clone()),
                    mask: group_mask,
                    lengths: group_lengths,
                    submitted: group_submitted,
                    total_rows: group_rows,
                });
            }
            None => {
                let group_lengths = vec![1usize; positions.len()];
                for &position in &positions {
                    lengths[position] = 1;
                    total_rows += 1;
                }
                if first.is_none() {
                    first = Some(("dense".to_string(), None));
                }
                selected.push(MtpSelectedGroup {
                    kind: "dense".to_string(),
                    graph: None,
                    mask: group_mask,
                    lengths: group_lengths,
                    submitted: Vec::new(),
                    total_rows: positions.len(),
                });
            }
        }
    }
    let all_dense = selected.iter().all(|group| group.kind == "dense");
    let (kind, graph) = first.unwrap_or(("dense".to_string(), None));
    Ok(MtpSelect {
        decision_id: input.decision_id,
        site: input.site.clone(),
        branch: input.route.branch.clone(),
        submitted: !all_dense,
        reason: Some(if all_dense { "dense" } else { "partition" }.to_string()),
        plan: if all_dense {
            None
        } else {
            Some(MtpSelectedPlan {
                kind,
                graph,
                mask,
                lengths,
                submitted,
                total_rows,
                value_bits: 0,
                expected_bits: 0,
                duration_us: None,
                rate_bits: 0,
                groups: selected,
            })
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planner_ledger::select::{
        MtpCatalogSnapshot, MtpDenseSnapshot, MtpGraphSnapshot, MtpPolicySnapshot,
        MtpPriorSnapshot, MtpRouteSnapshot,
    };

    #[test]
    fn selected_plan_preserves_u64_json_below_64_and_exact_512_mask() {
        let graph = ember_core::mtp::SpecGraph::from_name("speculative64x1").unwrap();
        let named = NamedSpecGraph {
            name: "speculative64x1".into(),
            graph,
            device_prefix: false,
            draft_bindings: false,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
        };
        let low_plan = crate::mtp_serve::RoundPlan {
            named: named.clone(),
            lengths: vec![Some(1); 64],
            submitted: vec![0, 3, 63],
            total_rows: 3,
            width_reason: None,
            probe: false,
            ledger_decision: None,
        };
        let low_selected = selected_plan(&low_plan, 3.0, Some(100), Some(30_000.0));
        let expected_low = 1u64 | (1u64 << 3) | (1u64 << 63);
        assert_eq!(low_selected.mask, expected_low);
        let low_json: serde_json::Value = serde_json::to_value(&low_selected).unwrap();
        assert_eq!(low_json["mask"], serde_json::json!(expected_low));
        let low_rt: MtpSelectedPlan = serde_json::from_value(low_json).unwrap();
        assert_eq!(low_rt, low_selected);

        let wide_positions = vec![0, 63, 64, 128, 255, 256, 511];
        let wide_plan = crate::mtp_serve::RoundPlan {
            named,
            lengths: vec![Some(1); 512],
            submitted: wide_positions.clone(),
            total_rows: wide_positions.len(),
            width_reason: None,
            probe: false,
            ledger_decision: None,
        };
        let wide_selected = selected_plan(&wide_plan, 7.0, Some(200), Some(35_000.0));
        assert_eq!(
            wide_selected.mask.iter_ones().collect::<Vec<_>>(),
            wide_positions
        );
        let wide_json: serde_json::Value = serde_json::to_value(&wide_selected).unwrap();
        assert!(
            wide_json["mask"].is_array(),
            "wide mask must serialize as word array"
        );
        let wide_rt: MtpSelectedPlan = serde_json::from_value(wide_json).unwrap();
        assert_eq!(wide_rt, wide_selected);
    }

    #[test]
    fn replay_partition_preserves_masks_across_260_lanes_and_cover() {
        let sidecar: Vec<bool> = (0..260).map(|idx| idx % 4 != 0).collect();
        let make_input = |site: &str, branch: &str| MtpDecisionInput {
            decision_id: 42,
            rank: 0,
            step: 7,
            world_round: 3,
            attempt: 1,
            site: site.to_string(),
            route: MtpRouteSnapshot {
                branch: branch.to_string(),
                live: sidecar.len(),
                mask_limit: 512,
                wide_floor: 4,
                c4: false,
                wide: false,
                deterministic: true,
                dense_decode: false,
                no_sidecar: false,
                sidecar: sidecar.clone(),
                pinned: Vec::new(),
                prior_pin: None,
                calibration: None,
            },
            policy: MtpPolicySnapshot {
                draft_tokens: 7,
                adaptive: true,
                max_verification_tokens: 512,
                alpha_bits: u64::from(1.0f32.to_bits()),
            },
            catalog: MtpCatalogSnapshot {
                host_staged_engram: false,
                max_batch: 64,
                max_drafts: 7,
                graphs: vec![
                    MtpGraphSnapshot {
                        name: "speculative64x1".into(),
                        batch: 64,
                        width: 1,
                        packed: 64,
                        drafts: 1,
                        device_prefix: false,
                        draft_bindings: false,
                        state_rows_per_request: 1,
                        draft_cursor_lag: None,
                    },
                    MtpGraphSnapshot {
                        name: "speculative1x1".into(),
                        batch: 1,
                        width: 1,
                        packed: 1,
                        drafts: 1,
                        device_prefix: false,
                        draft_bindings: false,
                        state_rows_per_request: 1,
                        draft_cursor_lag: None,
                    },
                ],
            },
            lanes: Vec::new(),
            costs: None,
            dense: MtpDenseSnapshot::default(),
            prior: MtpPriorSnapshot {
                prior_packed: 0,
                prior_override: None,
                forecast_prior_bits: Vec::new(),
                calibrated_one_lane_graph: None,
            },
            pricing: None,
        };

        // Full deterministic partition covers all 260 live positions without min(63) clamp.
        let det = replay_select(&make_input("deterministic", "deterministic")).unwrap();
        let det_plan = det.plan.as_ref().expect("partition plan");
        assert_eq!(det_plan.mask, LaneMask::all(260));
        let mut union = LaneMask::EMPTY;
        for group in &det_plan.groups {
            assert!(
                !union.intersects(group.mask),
                "partition groups must have disjoint lane masks"
            );
            union |= group.mask;
        }
        assert_eq!(union, LaneMask::all(260));
        assert!(det_plan.groups.iter().any(|g| g.mask.contains(259)));
        let det_rt: MtpSelect =
            serde_json::from_str(&serde_json::to_string(&det).unwrap()).unwrap();
        assert_eq!(det_rt, det);

        // Cover partition compacts to the 195 sidecar lanes (0..195).
        let cover_len = sidecar.iter().filter(|&&has| has).count();
        assert_eq!(cover_len, 195);
        let cover = replay_select(&make_input("cover", "deterministic_cover")).unwrap();
        let cover_plan = cover.plan.as_ref().expect("cover plan");
        assert_eq!(cover_plan.mask, LaneMask::all(cover_len));
        assert!(cover_plan.groups.iter().any(|g| g.mask.contains(194)));
        let cover_rt: MtpSelect =
            serde_json::from_str(&serde_json::to_string(&cover).unwrap()).unwrap();
        assert_eq!(cover_rt, cover);
    }
}
