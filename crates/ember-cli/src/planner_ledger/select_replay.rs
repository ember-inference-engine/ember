//! Replay-only restore and selector re-run for the non-wave MTP decision.
//!
//! Kept out of `select.rs` so the recorder (step 1) carries no restore path:
//! a boot that only writes the ledger compiles this module without using it,
//! and the CPU replay is the only caller. No production selection reads it.
#![allow(dead_code)]

use crate::mtp_serve::{
    NamedSpecGraph, RoundCosts, SelectionCatalog, ServingLane, ServingLaneSnapshot,
    VerificationPolicy,
};
use crate::planner_ledger::select::{
    selected_plan, MtpDecisionInput, MtpSelect, MtpSelectedGroup, MtpSelectedPlan,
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
    let mut mask = 0u64;
    let mut lengths = vec![0usize; compact.len()];
    let mut submitted: Vec<usize> = Vec::new();
    let mut total_rows = 0usize;
    let mut first: Option<(String, Option<String>)> = None;
    for group in &groups {
        let positions: Vec<usize> = group
            .positions
            .iter()
            .filter_map(|position| compact.iter().position(|&p| p == *position))
            .collect::<Vec<usize>>();
        let group_mask = positions
            .iter()
            .fold(0u64, |mask, &position| mask | (1u64 << position.min(63)));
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
