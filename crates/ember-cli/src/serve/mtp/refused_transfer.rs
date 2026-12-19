//! Validate MTP state-transfer rows and handle a refused restore.
use super::*;

impl Serving {
    /// The refusal an MTP rung's own completion row carries, or `None` when the
    /// row is usable or the rung is not a state transfer.
    ///
    /// This is the dense `state_transfer_facts`/`state_transfer_refusal` pair
    /// (`docs/405` §1.3) applied to **every** MTP rung, not only the admission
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
    /// against lane 0's record (#567 review BLOCKER at `2be69af0`). A copy the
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
    #[cfg(test)]
    pub(crate) fn mtp_state_transfer_refusal_with(
        &self,
        state: &MtpPrefillState,
        k: usize,
        read_fault: ReadFaultPolicy,
    ) -> Result<Option<(u64, StateTransferRefusal)>> {
        mtp_state_transfer_refusal_impl(
            self.s.session.as_ref(),
            &self.contracts,
            self.stream,
            self.rank,
            self.generation,
            self.rank_world().as_deref(),
            #[cfg(test)]
            self.scripted.as_ref(),
            state,
            k,
            read_fault,
            true,
            None,
        )
    }

    /// Production caller of [`mtp_state_transfer_refusal_impl`]: consumes any
    /// stream-ordered `CompletionHeader` read-ahead enqueued on `self.stream`
    /// before the rung's single stream sync, falling back to synchronous read
    /// if absent or unsettled.
    pub(crate) fn mtp_state_transfer_refusal_ahead(
        &mut self,
        state: &MtpPrefillState,
        k: usize,
        read_fault: ReadFaultPolicy,
    ) -> Result<Option<(u64, StateTransferRefusal)>> {
        let rank_world = self.rank_world();
        let ahead = self.wave_ahead.take_transfer_header();
        mtp_state_transfer_refusal_impl(
            self.s.session.as_ref(),
            &self.contracts,
            self.stream,
            self.rank,
            self.generation,
            rank_world.as_deref(),
            #[cfg(test)]
            self.scripted.as_ref(),
            state,
            k,
            read_fault,
            true,
            ahead,
        )
    }

    /// Same as [`Self::mtp_state_transfer_refusal_ahead`], using an explicit
    /// per-lane stream-ordered read-ahead slot (for multi-lane DP-EP local
    /// state-transfer bursts).
    ///
    /// Pass `allow_device_recopy = false` when a later launch in the same
    /// unsynced burst wrote to the same completion frame: device memory for
    /// this lane's row has already been zeroed by `_complete`, so `ahead` is
    /// the only valid copy of this launch's completion header.
    pub(crate) fn mtp_state_transfer_refusal_with_ahead(
        &self,
        state: &MtpPrefillState,
        k: usize,
        read_fault: ReadFaultPolicy,
        allow_device_recopy: bool,
        ahead: Option<(
            crate::session::readback::Ahead,
            &mut Option<ember_cuda::Pinned>,
        )>,
    ) -> Result<Option<(u64, StateTransferRefusal)>> {
        let rank_world = self.rank_world();
        mtp_state_transfer_refusal_impl(
            self.s.session.as_ref(),
            &self.contracts,
            self.stream,
            self.rank,
            self.generation,
            rank_world.as_deref(),
            #[cfg(test)]
            self.scripted.as_ref(),
            state,
            k,
            read_fault,
            allow_device_recopy,
            ahead,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn mtp_state_transfer_refusal_impl(
    session: Option<&crate::Session>,
    contracts: &crate::contract_stage::PackageContracts,
    stream: u64,
    rank: usize,
    generation: u64,
    rank_world: Option<&crate::rank_group::RankWorld>,
    #[cfg(test)] scripted: Option<&ScriptedRun>,
    state: &MtpPrefillState,
    k: usize,
    read_fault: ReadFaultPolicy,
    allow_device_recopy: bool,
    ahead: Option<(
        crate::session::readback::Ahead,
        &mut Option<ember_cuda::Pinned>,
    )>,
) -> Result<Option<(u64, StateTransferRefusal)>> {
    let Some(report) = state.reports.get(k) else {
        return Ok(None);
    };
    let generated = state.reports[..k.min(state.reports.len())]
        .iter()
        .filter(|report| report.sample)
        .count();
    let Some((kind, facts)) =
        state_transfer_facts(&contracts.model.graphs, report, &state.resume, generated)
    else {
        return Ok(None);
    };
    // Keep recopies stream-ordered on `stream`, and allow at most one
    // independent producer-stream fresh-`Pinned` copy if sentinel words still
    // exhaust unlanded, even when semantic settlement re-reads a landed stale
    // row several times.
    let allow_recovery = std::cell::Cell::new(stream != 0);
    let first = mtp_rung_header(
        session,
        rank,
        stream,
        #[cfg(test)]
        scripted,
        state.slot,
        k,
        report,
        kind,
        facts,
        read_fault,
        &allow_recovery,
        ahead,
    );
    let settled = if allow_device_recopy {
        let reread = || {
            mtp_rung_header(
                session,
                rank,
                stream,
                #[cfg(test)]
                scripted,
                state.slot,
                k,
                report,
                kind,
                facts,
                read_fault,
                &allow_recovery,
                None,
            )
        };
        settle_state_transfer_row_no_retry(kind, &state.resume, facts, first, reread)
    } else {
        first
    };
    let copy = settled
        .with_context(|| format!("the {} MTP completion row could not be read", report.graph));
    let refusal = match copy {
        Ok(row) => state_transfer_refusal_no_retry(kind, &state.resume, &row, facts),
        Err(error) => {
            if crate::session::readback::diagnose::completion_unlanded(&error) {
                if let Some(s) = session {
                    use crate::session::readback::diagnose::{
                        diagnose_completion_row, CompletionExpected,
                    };
                    diagnose_completion_row(
                        s,
                        stream,
                        &CompletionExpected {
                            rank,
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
                            "diagnosing the {} MTP transfer after {error:#}",
                            report.graph
                        )
                    })?;
                }
            }
            if read_fault != ReadFaultPolicy::Vote || kind != crate::contract_stage::kind::RESTORE {
                return Err(error);
            }
            let Some(refusal) = StateTransferRefusal::completion_header_read_fault(&error) else {
                return Err(error);
            };
            serve_err!(
                "[  warn  ] Prefix.  rank {} lane {}: {error:#}",
                rank,
                state.slot
            );
            Some(refusal)
        }
    };
    if kind == crate::contract_stage::kind::RESTORE && read_fault == ReadFaultPolicy::Vote {
        if let Some(world) =
            rank_world.filter(|world| world.degree() > 1 && !world.parallelism().is_dp_ep())
        {
            let key = crate::rank_group::RestoreVoteKey {
                wave: generation,
                slot: state.slot,
                frame: report.frame,
                sequence: report.sequence,
            };
            if !world.agree_restore_header(rank, key, refusal.is_none())? {
                return Ok(Some((kind, StateTransferRefusal::WorldUnvalidated)));
            }
        }
    }
    Ok(refusal.map(|reason| (kind, reason)))
}

#[allow(clippy::too_many_arguments)]
fn mtp_rung_header(
    session: Option<&crate::Session>,
    rank: usize,
    stream: u64,
    #[cfg(test)] scripted: Option<&ScriptedRun>,
    slot: i64,
    k: usize,
    report: &crate::contract_stage::Report,
    kind: u64,
    facts: ember_core::completion::StateTransferFacts,
    read_fault: ReadFaultPolicy,
    allow_recovery: &std::cell::Cell<bool>,
    ahead: Option<(
        crate::session::readback::Ahead,
        &mut Option<ember_cuda::Pinned>,
    )>,
) -> Result<ember_core::completion::RecordHeader> {
    #[cfg(test)]
    if let Some(error) = crate::serve::sim4::maybe_completion_unsettled(&report.graph) {
        return Err(error);
    }
    #[cfg(test)]
    if let Some(script) = scripted {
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
        row.check()
            .map_err(ember_core::completion::ReadFault::Record)?;
        return Ok(row);
    }
    #[cfg(not(test))]
    let _ = (k, facts);
    let s = session.context("a GPU session is required outside a scripted CPU replay")?;
    if kind == crate::contract_stage::kind::RESTORE && read_fault == ReadFaultPolicy::Vote {
        return crate::session::read_mtp_restore_header_at_or_ahead(
            s,
            report.frame,
            slot,
            rank,
            stream,
            allow_recovery,
            ahead,
        );
    }
    crate::session::readback::read_record_header_on_stream_or_ahead(
        s,
        report.frame,
        slot,
        rank,
        stream,
        allow_recovery,
        ahead,
    )
}

impl Serving {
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
        state_transfer_refusal_no_retry(kind, resume, row, facts).map(|refusal| (kind, refusal))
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
        // Whether the prompt carries a shared session head, so a re-planned
        // full prefill (`prefix_len == 0`) checkpoints `session_boundary` even
        // at `budget == 1`.
        shared_head: bool,
    ) -> Result<MtpPrefillState> {
        if refusal.kind == crate::contract_stage::kind::RESTORE && state.resume.prefix_len > 0 {
            self.metrics.prefix_refused_restores =
                self.metrics.prefix_refused_restores.saturating_add(1);
            self.note_mtp_single_restore_refusal(state, window, &refusal.graph, &refusal.refusal);
            self.invalidate_prefix_entry(
                state.resume.prefix_slot,
                "refused restore completion record",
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
                let replan_exact_end =
                    self.keeps_exact_end(exact_end_ok, shared_head, session_boundary, 0);
                let replan_cold_shared = self.is_cold_shared_head(shared_head, session_boundary, 0);
                let store_boundary = self.mtp_request_store_boundary(
                    ids.len(),
                    session_boundary,
                    0,
                    bypass_cache,
                    self.prefix_exact_for_budget(replan_exact_end, budget, replan_cold_shared),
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
