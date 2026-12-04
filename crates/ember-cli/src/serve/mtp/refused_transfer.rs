//! Validate MTP state-transfer rows and handle a refused restore.
use super::*;

impl Serving {
    /// The refusal an MTP rung's own completion row carries, or `None` when the
    /// row is usable or the rung is not a state transfer.
    ///
    /// This is the dense `state_transfer_facts`/`state_transfer_refusal` pair
    /// applied to **every** MTP rung, not only the admission
    /// prefill: the init, restore and snapshot rungs each publish a row this
    /// request must own before the next launch reads the state it wrote. A
    /// restore that answered with another endpoint, or status 2 at the wrong
    /// consumed count, used to be accepted silently, so the suffix prefill ran
    /// on a state row that was not this request's.
    ///
    /// The dense status-3 policy is kept: an init/snapshot row at status 3 is
    /// not a refusal (it may still carry the previous launch's attribution),
    /// while a restore the package refused is. The launch's own terminal
    /// status check remains the guard for an init/snapshot that never recovers.
    ///
    /// The row comes from [`Self::mtp_rung_header`]: the rung's own frame **and
    /// the ladder's own physical slot**. The completion table is per slot, so a
    /// lane at slot ≥ 1 that read the table's base validated its restore
    /// against lane 0's record. A copy the
    /// request would refuse is copied again first ([`settle_state_transfer_row`]).
    #[cfg(test)]
    pub(crate) fn mtp_state_transfer_refusal(
        &self,
        state: &MtpPrefillState,
        k: usize,
    ) -> Result<Option<(u64, StateTransferRefusal)>> {
        self.mtp_state_transfer_refusal_with(state, k, ReadFaultPolicy::Fatal)
    }

    /// Validate the rung; planner-backed restores agree on usability before any suffix.
    ///
    /// A planner-backed batch passes [`ReadFaultPolicy::Vote`]: the launch is
    /// already fenced, and a header that never settled is a row this request
    /// cannot prove, so every rank must learn the refusal before the next launch.
    /// Every other caller passes [`ReadFaultPolicy::Fatal`]
    /// and keeps the read error terminal: an unplanned ladder that locally
    /// retired a restore would skip rungs its peers still launch.
    pub(crate) fn mtp_state_transfer_refusal_with(
        &self,
        state: &MtpPrefillState,
        k: usize,
        read_fault: ReadFaultPolicy,
    ) -> Result<Option<(u64, StateTransferRefusal)>> {
        let Some(report) = state.reports.get(k) else {
            return Ok(None);
        };
        // The row reports the request's own generated count at this rung, not
        // a constant zero. Every sampling launch of the prefill prefix
        // publishes one token, so the count is the sampling reports before
        // `k`: 0 at an init, a restore or a store-boundary snapshot, and 1 at
        // the prompt-end snapshot that follows the admission-sampling prefill.
        // The dense loop passes the same live count, and
        // the scheduler compares the row against
        // `request.generated_tokens`. A constant 0 refused the publisher
        // frame's legitimate prompt-end snapshot: a single lane ended before
        // decode, and a cross-rank world suppressed the checkpoint and decoded
        // without a sidecar.
        let generated = state.reports[..k.min(state.reports.len())]
            .iter()
            .filter(|report| report.sample)
            .count();
        let Some((kind, facts)) = state_transfer_facts(
            &self.contracts.model.graphs,
            report,
            &state.resume,
            generated,
        ) else {
            return Ok(None);
        };
        // At most one independent producer-stream copy, even if semantic
        // settlement re-reads a landed but stale row several times.
        let writer = std::cell::Cell::new(Some(self.stream));
        let restore_writer = (kind == crate::contract_stage::kind::RESTORE
            && read_fault == ReadFaultPolicy::Vote)
            .then_some(&writer);
        let read = || self.mtp_rung_header(state.slot, k, report, kind, facts, restore_writer);
        let copy = settle_state_transfer_row(kind, &state.resume, facts, read(), read)
            .with_context(|| format!("the {} MTP completion row could not be read", report.graph));
        let refusal = match copy {
            Ok(row) => state_transfer_refusal(kind, &state.resume, &row, facts),
            Err(error) => {
                // Failure-only evidence: one probe line for the exact
                // completion-header transport fault, on every caller. It
                // never feeds bytes back or changes the decision below.
                if kind == crate::contract_stage::kind::RESTORE
                    && self.s.session.is_some()
                    && crate::session::readback::diagnose::completion_unlanded(&error)
                {
                    use crate::session::readback::diagnose::{
                        diagnose_completion_row, CompletionExpected,
                    };
                    diagnose_completion_row(
                        &self.s,
                        self.stream,
                        &CompletionExpected {
                            rank: self.rank,
                            graph: &report.graph,
                            kind,
                            frame: report.frame,
                            slot: state.slot,
                            generation: facts.generation,
                            sequence: facts.sequence,
                            consumed: facts.consumed,
                            generated: facts.generated,
                        },
                    )
                    .with_context(|| {
                        format!(
                            "diagnosing the {} MTP restore after {error:#}",
                            report.graph
                        )
                    })?;
                }
                if read_fault != ReadFaultPolicy::Vote
                    || kind != crate::contract_stage::kind::RESTORE
                {
                    return Err(error);
                }
                let Some(refusal) = StateTransferRefusal::completion_header_read_fault(&error)
                else {
                    return Err(error);
                };
                serve_err!(
                    "[  warn  ] Prefix.  rank {} lane {}: {error:#}",
                    self.rank,
                    state.slot
                );
                Some(refusal)
            }
        };
        if kind == crate::contract_stage::kind::RESTORE && read_fault == ReadFaultPolicy::Vote {
            if let Some(world) = self.rank_world().filter(|world| world.degree() > 1) {
                let key = crate::rank_group::RestoreVoteKey {
                    wave: self.generation,
                    slot: state.slot,
                    frame: report.frame,
                    sequence: report.sequence,
                };
                // Readable bytes can still belong to another request. The
                // leader may publish at the sampling rung, before the next
                // step plan, so every rank must accept the restored state.
                if !world.agree_restore_header(self.rank, key, refusal.is_none())? {
                    return Ok(Some((kind, StateTransferRefusal::WorldUnvalidated)));
                }
            }
        }
        Ok(refusal.map(|reason| (kind, reason)))
    }

    /// The completion header the `k`th rung of a staged MTP ladder published.
    ///
    /// The table is per *physical slot* (`session::read_record_header`'s doc):
    /// a lane staged with `Placement.slot = s` writes row `s`, so reading the
    /// table's base for a lane at slot 1 reads lane 0's record - a row the
    /// publisher may have cleared, or another live request's sample. The rung's
    /// `Report::frame` names the frame and `state.slot` names the row; both come
    /// from the launch, never from a constant.
    ///
    /// A CPU replay has no frame: the script supplies the same rows keyed by
    /// `(launch, slot)`, and a rung the script leaves out carries the row its
    /// launch would have published (the facts' own attribution at status 2).
    fn mtp_rung_header(
        &self,
        slot: i64,
        k: usize,
        report: &crate::contract_stage::Report,
        kind: u64,
        facts: ember_core::completion::StateTransferFacts,
        restore_writer: Option<&std::cell::Cell<Option<u64>>>,
    ) -> Result<ember_core::completion::RecordHeader> {
        // The CPU replay has no `Session`, so the readback double names the
        // graph instead: the injection stands in for a `read_record_header_at`
        // whose completion-header copy never settled. One shot.
        #[cfg(test)]
        if let Some(error) = crate::serve::sim4::maybe_completion_unsettled(&report.graph) {
            return Err(error);
        }
        #[cfg(test)]
        if let Some(script) = self.scripted.as_ref() {
            let row = script
                .next_prefill_row(k, slot)
                .map(|row| crate::serve::sim4::maybe_refused_row(kind, row))
                .unwrap_or(ember_core::completion::RecordHeader {
                    generation: facts.generation,
                    sequence: facts.sequence,
                    consumed: facts.consumed,
                    generated: facts.generated,
                    sampled: -1,
                    status: 2,
                    error: 0,
                    reserved: 0,
                });
            // The device read decodes the copied words (`read_header`); a
            // scripted copy is held to the same check, so a zeroed copy fails
            // the way the device's does.
            row.check()
                .map_err(ember_core::completion::ReadFault::Record)?;
            return Ok(row);
        }
        #[cfg(not(test))]
        let _ = (k, kind, facts);
        if let Some(writer) = restore_writer {
            return crate::session::read_mtp_restore_header_at(
                &self.s,
                report.frame,
                slot,
                self.rank,
                writer,
            );
        }
        crate::session::read_record_header_at(&self.s, report.frame, slot)
    }

    /// The refusal decision for one MTP state-transfer row, given the launch's
    /// graph kind (the caller has already established that the rung carries a
    /// state row).
    ///
    /// Split from the device read so the scripted MTP replay exercises the same
    /// predicate without a frame.
    #[cfg(test)]
    pub(crate) fn mtp_state_transfer_row(
        &self,
        resume: &crate::contract_stage::Resume,
        report: &crate::contract_stage::Report,
        kind: u64,
        row: &ember_core::completion::RecordHeader,
        generated: usize,
    ) -> Option<(u64, StateTransferRefusal)> {
        let (_, facts) =
            state_transfer_facts(&self.contracts.model.graphs, report, resume, generated)?;
        state_transfer_refusal(kind, resume, row, facts).map(|refusal| (kind, refusal))
    }

    /// Apply one refused MTP state-transfer row on the single-request path.
    ///
    /// The dense rule is [`transfer_refusal_action`]: a restore on a boot that
    /// owns its whole page window re-plans as a full prefill, and anything else
    /// ends with the typed fault. An MTP hit's ladder is the same restore first,
    /// so a static-slice boot re-stages `init` and the store-boundary snapshot
    /// over the same window; the admitted hit ticket is closed as a refusal by
    /// the caller (`MtpPrefill::hit_refused`). A pooled boot cannot take the
    /// window over (the entry's ids are its lease), so it ends exactly like the
    /// dense pooled case. A refused restore is counted once, and its entry is
    /// invalidated before either decision so the next turn cannot restore it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mtp_refuse_single_transfer(
        &mut self,
        state: &MtpPrefillState,
        refusal: MtpStateRefusal,
        ids: &[u32],
        budget: u32,
        window: &[i32],
        slot: i64,
        state_slot: i64,
        execution_rows: u64,
        sampling: &ember_core::stage::Sampling,
        policy: EosPolicy,
        host_stop: bool,
        bypass_cache: bool,
        session_boundary: usize,
        // The request's `--exact-continue` render evidence, so a re-planned
        // full prefill stores the same boundary the admitted ladder would have.
        exact_end_ok: bool,
    ) -> Result<MtpPrefillState> {
        if refusal.kind == crate::contract_stage::kind::RESTORE && state.resume.prefix_len > 0 {
            self.metrics.prefix_refused_restores =
                self.metrics.prefix_refused_restores.saturating_add(1);
            self.invalidate_prefix_entry(
                state.resume.prefix_slot,
                "refused restore completion record",
            );
            serve_err!(
                "[  warn  ] Prefix.  MTP lane {} refused a restore hit: {}; \
                 (ember_prefix_refused_restores_total={})",
                state.slot,
                refusal.refusal,
                self.metrics.prefix_refused_restores
            );
            if self.kv_pool.is_none() {
                serve_err!(
                    "[  warn  ] Prefix.  MTP lane {} re-plans as a full prefill after the \
                     refused restore",
                    state.slot
                );
                let fresh = crate::contract_stage::Resume {
                    prefix_len: 0,
                    ..state.resume
                };
                let store_boundary = self.mtp_request_store_boundary(
                    ids.len(),
                    session_boundary,
                    0,
                    bypass_cache,
                    self.prefix_exact(exact_end_ok),
                );
                let mut restaged = self.stage_mtp_lane(
                    ids,
                    budget,
                    fresh,
                    window,
                    slot,
                    state_slot,
                    execution_rows,
                    sampling,
                    policy,
                    host_stop,
                    store_boundary,
                    state.cohort,
                )?;
                restaged.hit_refused = true;
                return Ok(restaged);
            }
        }
        Err(anyhow::Error::new(StateTransferRefused {
            graph: refusal.graph,
            refusal: refusal.refusal,
        }))
    }
}
