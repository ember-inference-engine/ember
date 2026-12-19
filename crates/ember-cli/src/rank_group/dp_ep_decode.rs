//! Lockstep DP-EP decode election, including fairness turns during prefill.

use super::{
    dp_ep_hetero_cap, dp_ep_step_fingerprint, split_grammar, try_decide_hetero_decode,
    DpEpRankStepReport, DpEpStepDecision, DpEpStepKind, EpStripPolicy,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DecodeTurn {
    NoPrefill,
    FleetDue,
    MaskedDue,
}

/// If a fairness turn cannot elect a runnable graph, keep the prefill.
pub(super) fn decide_dp_ep_decode_step(
    reports: &[DpEpRankStepReport],
    generation: u64,
    world_step: u64,
    turn: DecodeTurn,
    mut policy: Option<&mut crate::dp_ep_spec_policy::DpEpSpecPolicy>,
) -> Option<DpEpStepDecision> {
    // Prefer speculative decode unless dense decode has already waited.
    let mut max_spec_lanes = 0;
    let mut masked_verifiers = None;
    let mut pending_world = true;
    let mut dense_waited = false;
    for r in reports {
        max_spec_lanes = max_spec_lanes.max(r.spec_lanes);
        if let Some(ladder) = &r.masked_verifiers {
            masked_verifiers = Some(ladder);
        }
        pending_world &= r.pending_only_batch >= r.spec_lanes;
        dense_waited |= r.decode_waited > 0;
    }
    let dense_due = dense_waited
        && reports
            .iter()
            .any(|r| r.decode_lanes > 0 && r.decode_graph.is_some());
    let split = masked_verifiers
        .filter(|_| max_spec_lanes > 0 && (!dense_due || turn == DecodeTurn::MaskedDue))
        .and_then(|ladder| {
            if dense_due {
                // Only check verifier availability so a dense fairness turn
                // does not advance adaptive split policy state.
                split_grammar::baseline_verifier(ladder, reports, max_spec_lanes)
            } else {
                split_grammar::elect_verifier_with_policy(
                    ladder,
                    reports,
                    max_spec_lanes,
                    world_step,
                    policy.as_deref_mut(),
                )
            }
        });
    if turn == DecodeTurn::MaskedDue && split.is_none() {
        return None;
    }
    if max_spec_lanes > 0 && !dense_due {
        let spec_winner = if masked_verifiers.is_some() {
            split.map(|g| {
                (
                    g.graph.batch,
                    g.graph.packed,
                    g.graph.width,
                    g.name.as_str(),
                )
            })
        } else {
            crate::dp_ep_spec_policy::elect_dp_ep_spec_with_policy(
                reports,
                max_spec_lanes,
                pending_world,
                world_step,
                policy,
            )
            .map(|g| (usize::MAX, g.packed, g.width, g.graph))
        };
        if let Some((win_batch, win_packed, win_width, winner_graph)) = spec_winner {
            let split_midpoint_verify = masked_verifiers
                .zip(split)
                .and_then(|(ladder, elected)| {
                    split_grammar::forced_midpoint_verifier(ladder, elected, reports)
                })
                .map(|forced| forced.name.clone());
            let local_live_tokens: Vec<usize> = reports
                .iter()
                .map(|r| {
                    let lanes = r.spec_lanes.min(win_batch);
                    lanes
                        .saturating_mul(win_width.max(1))
                        .min(win_packed.max(lanes))
                })
                .collect();
            let active_ranks = local_live_tokens.iter().map(|&t| t > 0).collect();
            let fingerprint =
                dp_ep_step_fingerprint(3, world_step, winner_graph, &local_live_tokens);
            let fleet_live_lanes = reports.iter().map(|r| r.spec_lanes).sum();
            return Some(DpEpStepDecision {
                kind: DpEpStepKind::Speculative,
                generation,
                world_step,
                graph: winner_graph.to_string(),
                per_rank_actions: Vec::new(),
                local_live_tokens,
                active_ranks,
                fingerprint,
                split_midpoint_verify,
                hetero_parked_decode: 0,
                fleet_live_lanes,
                hetero_split: None,
                cp_prefill: None,
            });
        }
        if turn == DecodeTurn::NoPrefill {
            return Some(DpEpStepDecision {
                kind: DpEpStepKind::UnavailableSpec,
                generation,
                world_step,
                graph: String::new(),
                per_rank_actions: Vec::new(),
                local_live_tokens: Vec::new(),
                active_ranks: Vec::new(),
                fingerprint: ember_cuda::BatchFingerprint::unshaped(),
                split_midpoint_verify: None,
                hetero_parked_decode: 0,
                fleet_live_lanes: 0,
                hetero_split: None,
                cp_prefill: None,
            });
        }
    }

    let (_, _, winner_graph) = reports
        .iter()
        .filter(|r| r.decode_lanes > 0)
        .filter_map(|r| {
            r.decode_graph
                .as_ref()
                .map(|g| (r.decode_lanes, r.decode_tokens, g.as_str()))
        })
        .max()?;
    let hetero_cap = dp_ep_hetero_cap(reports);
    let strip_policy = EpStripPolicy::from_reports(reports);
    if let Some(hetero) = try_decide_hetero_decode(
        reports,
        generation,
        world_step,
        winner_graph,
        hetero_cap,
        strip_policy,
    ) {
        return Some(hetero);
    }
    let local_live_tokens: Vec<usize> = reports
        .iter()
        .map(|r| {
            if r.decode_lanes > 0 {
                r.decode_tokens.max(r.decode_lanes)
            } else {
                0
            }
        })
        .collect();
    let active_ranks = local_live_tokens.iter().map(|&t| t > 0).collect();
    let fingerprint = dp_ep_step_fingerprint(2, world_step, winner_graph, &local_live_tokens);
    let fleet_live_lanes = reports.iter().map(|r| r.decode_lanes).sum();
    Some(DpEpStepDecision {
        kind: DpEpStepKind::Decode,
        generation,
        world_step,
        graph: winner_graph.to_string(),
        per_rank_actions: Vec::new(),
        local_live_tokens,
        active_ranks,
        fingerprint,
        split_midpoint_verify: None,
        hetero_parked_decode: 0,
        fleet_live_lanes,
        hetero_split: None,
        cp_prefill: None,
    })
}
