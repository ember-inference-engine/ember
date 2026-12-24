//! Pre-launch forced-verifier bypass and dual-Engram proposal ticket
//! serialization helpers for [`super`].

use std::cell::Cell;
use std::time::Instant;

use anyhow::Result;

use super::super::NarrowGraphMenu;
use super::{
    narrow_first_draft_floor, narrow_reachable_verifiers, NamedSpecGraph, NarrowStageMeta, Serving,
};
use crate::serve::host_trace;

/// Pre-launch forced verifier `packed` capacity when `midpoint_verifiers`
/// deterministically collapses to one rung without reading
/// `proposal_confidence`:
/// - `sa_active == true` always requires the midpoint SA staging barrier;
/// - otherwise, after [`narrow_first_draft_floor`] prunes unreachable lower
///   rungs, either `reachable.len() == 1` (`SingleCandidate`) or
///   `total_rows <= reachable[0].graph.packed` (`CeilingCap`) uniquely selects
///   `reachable[0]` identically across all ranks, letting unmasked waves chain
///   Phase 1 + Phase 2 back-to-back with zero midpoint GPU sync, confidence
///   D2H readback, or rank barrier.
#[must_use]
pub(super) fn narrow_pre_launch_forced_verify(
    verifiers: &[NamedSpecGraph],
    stage_meta: &[NarrowStageMeta],
    total_rows: usize,
    sa_active: bool,
) -> Option<usize> {
    if sa_active {
        return None;
    }
    let floor = narrow_first_draft_floor(stage_meta);
    let reachable = narrow_reachable_verifiers(verifiers, floor);
    let first = reachable.first()?;
    if reachable.len() == 1 || total_rows <= first.graph.packed {
        Some(first.graph.packed)
    } else {
        None
    }
}

/// Number of physical request-slot rows required to cover every active narrow
/// lane's `completion_speculative_survival` entry.
#[inline]
pub(super) fn narrow_feedback_survival_rows(stage_meta: &[NarrowStageMeta]) -> usize {
    stage_meta
        .iter()
        .map(|row| row.narrow_slot.saturating_add(1))
        .max()
        .unwrap_or(1)
        .max(1)
}

/// Enqueue Phase-2 completion and optional bounded survival readbacks for a
/// narrow split verify launch.
#[inline]
pub(super) fn enqueue_narrow_split_verify_reads(
    serving: &mut Serving,
    report_frame: usize,
    owned_completion_rows: Option<crate::session::CompletionRows>,
    survival_rows: Option<usize>,
) -> bool {
    match owned_completion_rows {
        Some(rows) => serving
            .enqueue_split_verify_reads_bounded(
                report_frame,
                rows,
                survival_rows.is_some(),
                survival_rows.unwrap_or(1),
            )
            .is_ok(),
        None => survival_rows.is_some_and(|n| {
            serving
                .enqueue_split_survival_reads_rows(report_frame, n)
                .is_ok()
        }),
    }
}

/// Serialize a Phase-1 proposal Engram ticket against a Phase-2 verify that
/// also consumes Engram.
///
/// The Engram delivery keeps an armed-launch FIFO, and a single
/// `finish_engram_after` consumes only the oldest ticket. Holding the proposal
/// ticket across a verify launch that arms its own ticket would leave the
/// verify ticket armed: dropping its guard then aborts the whole delivery. Sync
/// the proposal stream and finish its ticket first; otherwise keep the ticket
/// for the shared finish at the end of the round.
pub(super) fn settle_narrow_proposal_engram_ticket<T>(
    prop_ticket: Option<T>,
    prop_armed: bool,
    verify_engram_tokens: usize,
    settle: impl FnOnce() -> Result<()>,
) -> Result<(Option<T>, bool)> {
    if prop_armed && verify_engram_tokens > 0 {
        let ticket = prop_ticket;
        let res = settle();
        drop(ticket);
        res?;
        Ok((None, true))
    } else {
        Ok((prop_ticket, false))
    }
}

/// Verify that every auxiliary Narrow epoch map contains only currently
/// enrolled lane ids so the steady-state prune fast path cannot retain stale
/// keys when map lengths happen to match.
#[must_use]
pub(super) fn narrow_prune_fast_path_maps_clean(epoch: &super::DualModeEpochState) -> bool {
    epoch.pending_seed_by_lane.is_empty()
        && epoch.enrolled_lanes.len() == epoch.narrow_slots_by_lane.len()
        && epoch.mirrored_lanes.len() <= epoch.enrolled_lanes.len()
        && epoch.narrow_mask_cache.len() <= epoch.enrolled_lanes.len()
        && epoch
            .narrow_slots_by_lane
            .keys()
            .all(|id| epoch.enrolled_lanes.contains(id))
        && epoch
            .mirrored_lanes
            .iter()
            .all(|id| epoch.enrolled_lanes.contains(id))
        && epoch
            .narrow_mask_cache
            .keys()
            .all(|id| epoch.enrolled_lanes.contains(id))
        && epoch
            .sharded_kv_lanes
            .keys()
            .all(|id| epoch.enrolled_lanes.contains(id))
}

impl Serving {
    /// Settle any armed Phase-1 proposal Engram ticket before launching a
    /// Phase-2 Narrow verify graph that also consumes Engram.
    pub(super) fn settle_narrow_proposal_engram_before_verify(
        &mut self,
        prop_ticket: Option<crate::engram_delivery::EngramTicketGuard>,
        verify_engram_tokens: usize,
    ) -> std::result::Result<Option<crate::engram_delivery::EngramTicketGuard>, (anyhow::Error, bool)>
    {
        let prop_armed = prop_ticket.is_some();
        let sync_unproven = Cell::new(false);
        match settle_narrow_proposal_engram_ticket(
            prop_ticket,
            prop_armed,
            verify_engram_tokens,
            || {
                let t_sync = host_trace::armed().then(Instant::now);
                let waited = self.s.cuda.stream_sync(self.stream);
                if let Some(t) = t_sync {
                    host_trace::note_sync(
                        u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX),
                    );
                }
                sync_unproven.set(waited.is_err());
                self.finish_engram_after(waited)
            },
        ) {
            Ok((settled, _)) => Ok(settled),
            Err(err) => Err((err, sync_unproven.get())),
        }
    }
}

/// Whether a Narrow split proposal (`narrow-packed-proposal{B}x{W_p}-drafts{D}`)
/// pairs with a Narrow split verifier (`narrow-packed-verify{B}x{W_v}-drafts{D}-tokens{P}`),
/// including zero-`DraftProbs` point-mass SA-extended verifiers where `W_p == D + 1`
/// and `W_v > W_p`.
#[inline]
pub(in crate::serve) fn narrow_split_proposal_matches_verify(
    proposal: ember_core::mtp::SpecGraph,
    verify: ember_core::mtp::SpecGraph,
) -> bool {
    proposal.batch == verify.batch
        && proposal.drafts == verify.drafts
        && (proposal.width == verify.width
            || (verify.width > proposal.width && proposal.width == verify.drafts.saturating_add(1)))
}

/// Per-lane pre-launch KV lookahead priced for Narrow follower mirror page
/// headroom: covers the wider of `policy_draft_tokens + 1` and the widest
/// SA-extended Narrow split verifier declared in `menu`.
#[inline]
pub(in crate::serve) fn narrow_lookahead_tokens(
    policy_draft_tokens: usize,
    menu: &NarrowGraphMenu,
) -> usize {
    let narrow_sa_verify_width = menu.split_pairs.iter().map(|e| e.width).max().unwrap_or(0);
    policy_draft_tokens
        .saturating_add(1)
        .max(narrow_sa_verify_width)
        .max(1)
}

#[cfg(test)]
mod tests {
    use anyhow::bail;

    use super::*;

    #[test]
    fn narrow_pre_launch_forced_verify_bypasses_midpoint_only_when_single_or_ceiling_capped_without_sa(
    ) {
        let mk_verifiers = |batch: usize, width: usize, drafts: usize, packeds: &[usize]| {
            packeds
                .iter()
                .map(|&packed| NamedSpecGraph {
                    name: format!(
                        "narrow-packed-verify{batch}x{width}-drafts{drafts}-tokens{packed}"
                    ),
                    graph: ember_core::mtp::SpecGraph {
                        batch,
                        width,
                        drafts,
                        packed,
                    },
                    device_prefix: true,
                    draft_bindings: false,
                    state_rows_per_request: width as u64,
                    draft_cursor_lag: None,
                })
                .collect::<Vec<_>>()
        };
        let mk_meta = |n: usize, desired_tokens: usize| -> Vec<NarrowStageMeta> {
            (0..n)
                .map(|slot| NarrowStageMeta {
                    narrow_slot: slot,
                    generation: 1,
                    desired_tokens,
                })
                .collect()
        };

        // 1. `first_draft_floor` (`32`) prunes degenerate `P = 17` on `[17, 32]`,
        //    leaving a single reachable verifier -> bypass midpoint pre-launch.
        let v_pruned = mk_verifiers(16, 6, 5, &[17, 32]);
        let meta_full = mk_meta(16, 6);
        assert_eq!(
            narrow_pre_launch_forced_verify(&v_pruned, &meta_full, 96, false),
            Some(32)
        );

        // 2. SA-capable ladder `[96, 256]` on B16 (`total_rows = 96 <= 96`):
        //    bypasses midpoint when SA is inactive (`CeilingCap`), but preserves
        //    midpoint whenever `sa_active == true` so SA tails can stage into `256`.
        let v_sa = mk_verifiers(16, 16, 5, &[96, 256]);
        assert_eq!(
            narrow_pre_launch_forced_verify(&v_sa, &meta_full, 96, false),
            Some(96)
        );
        assert_eq!(
            narrow_pre_launch_forced_verify(&v_sa, &meta_full, 96, true),
            None
        );

        // 3. Budget-end wave (`total_rows = 32 <= 32`) on `[32, 64, 96]` forces
        //    `P = 32` (`CeilingCap`) pre-launch without a midpoint sync.
        let v_multi = mk_verifiers(16, 6, 5, &[32, 64, 96]);
        let meta_low_budget = mk_meta(16, 2);
        assert_eq!(
            narrow_pre_launch_forced_verify(&v_multi, &meta_low_budget, 32, false),
            Some(32)
        );

        // 4. Steady multi-rung wave (`total_rows = 96 > 32`) on `[32, 64, 96]`
        //    keeps adaptive midpoint selection active.
        assert_eq!(
            narrow_pre_launch_forced_verify(&v_multi, &meta_full, 96, false),
            None
        );

        // 5. Empty verifiers safely return `None`.
        assert_eq!(
            narrow_pre_launch_forced_verify(&[], &meta_full, 96, false),
            None
        );
    }

    #[test]
    fn dual_engram_phase2_settles_proposal_ticket_before_verify_launch() {
        let mut events = Vec::new();
        let (ticket, settled) =
            settle_narrow_proposal_engram_ticket(Some(7usize), true, 32, || {
                events.push("sync_and_finish_prop");
                Ok(())
            })
            .expect("settling an armed proposal ticket must succeed");
        assert!(settled);
        assert!(
            ticket.is_none(),
            "settled proposal ticket must not remain armed across verify launch"
        );
        assert_eq!(events, vec!["sync_and_finish_prop"]);

        let (ticket, settled) = settle_narrow_proposal_engram_ticket(Some(7usize), true, 0, || {
            events.push("must_not_settle");
            Ok(())
        })
        .expect("no verify Engram consumption keeps the shared finish");
        assert!(!settled);
        assert_eq!(ticket, Some(7));
        assert_eq!(events, vec!["sync_and_finish_prop"]);

        // An unarmed / already-settled `None` proposal ticket must never call `settle`.
        let (ticket, settled) =
            settle_narrow_proposal_engram_ticket::<usize>(None, false, 32, || {
                events.push("must_not_settle_unarmed");
                Ok(())
            })
            .expect("unarmed proposal ticket must be a no-op");
        assert!(!settled);
        assert!(ticket.is_none());
        assert_eq!(events, vec!["sync_and_finish_prop"]);

        assert!(
            settle_narrow_proposal_engram_ticket::<usize>(Some(7), true, 32, || {
                bail!("proposal finish failed")
            })
            .is_err()
        );
    }

    #[test]
    fn narrow_prune_fast_path_does_not_keep_stale_map_keys() {
        use std::sync::Arc;

        use crate::dual_mode::DualModePolicy;
        use crate::serve::dp_ep_wave::dual_mode_step::{
            dual_mode_lane_id, DualModeEpochState, DualModeWorldState,
        };

        let world = crate::rank_group::RankWorld::new(vec![0, 1]).unwrap();
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            2, 8,
        )));
        let s = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig::default(),
            0,
            &world,
        );
        let (conn, _client) = crate::serve::tests::deferred_pair();
        let mut live = crate::serve::tests::test_live(conn);
        live.lane_uid = 7;
        live.slot = 0;
        let lid = dual_mode_lane_id(0, 7);
        let stale_lid = dual_mode_lane_id(0, 99);
        let lives = vec![live];

        // Same lengths as the active set, but stale keys in the mirror/mask
        // maps must force the slow retain path instead of an early return.
        let mut epoch = DualModeEpochState::new(
            Arc::clone(&dm),
            crate::dual_mode::live::NarrowGraphMenu::default(),
        );
        epoch.enrolled_lanes.insert(lid);
        epoch.narrow_slots_by_lane.insert(lid, 0);
        epoch.mirrored_lanes.insert(stale_lid);
        epoch.narrow_mask_cache.insert(stale_lid, (1, 1, 0, None));
        assert!(s
            .prune_retired_dual_mode_lanes(&mut epoch, &lives)
            .is_empty());
        assert!(!epoch.mirrored_lanes.contains(&stale_lid));
        assert!(!epoch.narrow_mask_cache.contains_key(&stale_lid));
        assert!(epoch.narrow_slots_by_lane.contains_key(&lid));

        // A stale slot mapping swapped in for the active lane must also be
        // pruned; length equality alone is not sufficient for the fast path.
        let mut epoch = DualModeEpochState::new(
            Arc::clone(&dm),
            crate::dual_mode::live::NarrowGraphMenu::default(),
        );
        epoch.enrolled_lanes.insert(lid);
        epoch.narrow_slots_by_lane.insert(stale_lid, 5);
        assert!(s
            .prune_retired_dual_mode_lanes(&mut epoch, &lives)
            .is_empty());
        assert!(!epoch.narrow_slots_by_lane.contains_key(&stale_lid));
    }
}
