//! State-transfer facts and refusals; moved out of `serve.rs` unchanged (wave 0).
use super::*;
/// The signed vocabulary the live logprob decoder must enforce. `prove` refuses
/// a package whose vocabulary does not fit the writer's 32-bit argument, so a
/// logprob request cannot reach a boot with an unrepresentable bound; fail
/// closed here rather than silently substituting `u32::MAX`.
pub(crate) fn signed_vocabulary(
    contracts: &crate::contract_stage::PackageContracts,
) -> anyhow::Result<u32> {
    u32::try_from(contracts.model.vocabulary).map_err(|_| {
        LogprobHttpError::internal(format!(
            "the signed vocabulary {} does not fit the 32-bit logprob decoder bound",
            contracts.model.vocabulary
        ))
        .into()
    })
}

/// Whether this graph can sample/publish a token. Contract kinds are
/// authoritative; the name fallback is only for a legacy template whose graph
/// was not present in the parsed contract list.
///
/// Kind 6 (`Resume`) is a sampling class here exactly as it is for
/// `logprobs_claim::prove`: a resume graph carries the same sampler and the
/// generation writer, so excluding it would let a resumed request publish a
/// token without staging its flag or reading its logprob row.
///
/// A terminal export's encoder-only `prefill<cap>` (kind 4 with a
/// `terminal_` twin) writes no generation: the deferral launches it before the
/// terminal chunk, and it stages no grammar or logprob write.
pub(crate) fn is_sampling_launch(
    contracts: &crate::contract_stage::PackageContracts,
    name: &str,
) -> bool {
    let graphs = &contracts.model.graphs;
    graphs
        .iter()
        .find(|graph| graph.name == name)
        .map(|graph| match graph.kind {
            4 => crate::contract_stage::is_ladder_prefill(graphs, graph),
            5 | 6 | 8 | 12 | 14 => true,
            _ => false,
        })
        .unwrap_or_else(|| {
            crate::prefill_policy::prefill_rung_tail(name).is_some()
                || name.starts_with("decode")
                || name.starts_with("resume")
                || name.starts_with("speculative")
                || name.starts_with("scored_prefill")
        })
}

/// The facts a state-transfer launch's completion row must report, or `None`
/// when this launch's row is not one this request owns.
///
/// `Init`, `Restore` and `Snapshot` are the three kinds Ember stages a state
/// command for (`stage_dense_state`). The official runtime validates the same
/// three plus `Vision`; Ember's vision
/// launch stages no request-row command, so the row it runs against still
/// belongs to the preceding init and checking it here would refuse every image
/// request.
///
/// A snapshot's endpoint is the one the ladder staged for it
/// (`Report::boundary`), not the prompt's end: a session ladder also snapshots
/// after a decode step, and `default_ladder_session` records the boundary it
/// wrote. `Report::sequence` is the `submission_sequence` every launch stages,
/// the fence the official predicate compares against.
pub(crate) fn state_transfer_facts(
    graphs: &[ember_core::GraphContract],
    report: &crate::contract_stage::Report,
    resume: &crate::contract_stage::Resume,
    generated: usize,
) -> Option<(u64, ember_core::completion::StateTransferFacts)> {
    use crate::contract_stage::kind;
    let kind = graphs.iter().find(|graph| graph.name == report.graph)?.kind;
    let consumed = match kind {
        kind::INIT => 0,
        kind::RESTORE => resume.prefix_len as i64,
        kind::SNAPSHOT => report.boundary? as i64,
        _ => return None,
    };
    Some((
        kind,
        ember_core::completion::StateTransferFacts {
            generation: resume.generation,
            sequence: report.sequence,
            consumed,
            generated: generated as i64,
        },
    ))
}

/// What a state-transfer row that fails
/// [`RecordHeader::validate_state_transfer`](ember_core::completion::RecordHeader::validate_state_transfer)
/// does to the request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TransferRefusal {
    /// The launch is a restore and this request's own ledger covers the whole
    /// window: drop the refused entry and re-plan the request as a full prefill
    /// over the same page window.
    Refill,
    /// The request ends with the typed fault. Continuing would prefill the
    /// suffix at the wrong position, and this boot cannot take the window over:
    /// a pooled entry's ids are the entry's lease, so a full prefill would need
    /// a new admission the running request does not own.
    End,
}

/// The action for a refused state-transfer row: only a restore has a hit to
/// demote, and only a boot whose request already owns its whole page window can
/// run the replacement full prefill in place.
pub(crate) fn transfer_refusal_action(kind: u64, ledger_owns_window: bool) -> TransferRefusal {
    match kind {
        crate::contract_stage::kind::RESTORE if ledger_owns_window => TransferRefusal::Refill,
        _ => TransferRefusal::End,
    }
}

/// What the batched/continuous finalizer must do after a refused state transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BatchTransferAction {
    /// The lane may run again as a full prefill: the caller stages the
    /// replacement ladder. The lane keeps its hit ticket until the finalizer
    /// closes it as a release (`Live::hit_refused`).
    Replan,
    /// The lane is finished; its failure is answered by `finish_lane`.
    Ended,
}

/// What a refused state-transfer launch does to the running ladder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TransferDecision {
    /// The launch's refusal was handled (a snapshot checkpoint was suppressed,
    /// or no rank refused); the ladder continues.
    Continue,
    /// The lane was ended or re-staged; `prefill_launch` returns `Ok(true)`.
    Stop,
}

/// Why a state-transfer launch's row cannot serve this request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StateTransferRefusal {
    /// The row does not report this request's attribution or counters
    ///
    Mismatch(ember_core::completion::StateTransferFault),
    /// The package itself refused the transfer: status 3, the device's failure
    /// word. A refused *restore* is refused like a mismatch because the retry
    /// seam re-runs the same restore against the same row, so it cannot
    /// recover; init and snapshot keep their existing status-3 retry.
    Device { status: i64, error: i64 },
    /// The completion header itself was never read: the host copy exhausted
    /// its bound ([`crate::session::readback::Unsettled`]). The launch was
    /// already fenced, so this is not a device or collective fault, but the
    /// row cannot prove the restored state belongs to this request. A
    /// planner-backed world treats it as a restore that failed validation
    /// ([`ReadFaultPolicy::Vote`]); every other caller keeps the read error
    /// terminal.
    ReadFault {
        copies: u32,
        unlanded: usize,
        disagreements: u32,
    },
    /// At least one rank could not validate this restore's completion row.
    /// The local row may have been usable, but the lane retires on every
    /// rank before any suffix or sample runs.
    WorldUnvalidated,
}

impl StateTransferRefusal {
    /// The typed read fault this copy gave, when it is the completion header's
    /// exhausted readback. Only [`crate::session::readback::Site::CompletionHeader`]
    /// is eligible: the state-transfer read has no other site, and a device
    /// or layout error must stay terminal.
    pub(crate) fn completion_header_read_fault(error: &anyhow::Error) -> Option<Self> {
        let unsettled = error.downcast_ref::<crate::session::readback::Unsettled>()?;
        (unsettled.site == crate::session::readback::Site::CompletionHeader).then_some(
            Self::ReadFault {
                copies: unsettled.copies,
                unlanded: unsettled.unlanded,
                disagreements: unsettled.disagreements,
            },
        )
    }
}

impl std::fmt::Display for StateTransferRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Mismatch(fault) => fault.fmt(f),
            Self::Device { status, error } => write!(
                f,
                "the package refused the transfer (status {status}, error {error})"
            ),
            Self::ReadFault {
                copies,
                unlanded,
                disagreements,
            } => write!(
                f,
                "readback at completion-header never settled: {copies} copies, \
                 {unlanded} unlanded word(s), {disagreements} disagreement(s)"
            ),
            Self::WorldUnvalidated => f.write_str(
                "the restore completion header was not validated by every rank; \
                 the lane is retired before its suffix runs",
            ),
        }
    }
}

/// Whether a completion-header read fault may be recovered at this call site.
///
/// Only a **planner-backed batch** may turn it into a world decision: every
/// rank is at the same rung of the same staged ladder and the next gate entry
/// is the shared point where the wave can be failed before another graph
/// launches. The single-request and unplanned callers keep the read error
/// terminal: they have no planner that can retire the look-ahead the peers
/// already agreed to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReadFaultPolicy {
    /// Return the read error unchanged.
    Fatal,
    /// Return [`StateTransferRefusal::ReadFault`] so the batch can vote it at
    /// the next launch gate.
    Vote,
}

/// The refusal a state-transfer row carries, or `None` when the row is usable.
///
/// A **restore** the package itself refused (status 3) is refused instead: the
/// retry seam re-runs the same restore against the same row, so it cannot
/// succeed, and it would leave the entry advertised.
pub(crate) fn state_transfer_refusal(
    kind: u64,
    resume: &crate::contract_stage::Resume,
    row: &ember_core::completion::RecordHeader,
    facts: ember_core::completion::StateTransferFacts,
) -> Option<StateTransferRefusal> {
    if row.status == 3 {
        return (kind == crate::contract_stage::kind::RESTORE && resume.prefix_len > 0).then_some(
            StateTransferRefusal::Device {
                status: row.status,
                error: row.error,
            },
        );
    }
    match row.validate_state_transfer(facts) {
        Err(fault) => Some(StateTransferRefusal::Mismatch(fault)),
        Ok(()) => None,
    }
}

/// Settle a state-transfer row before [`state_transfer_refusal`] decides it.
///
/// A copy this request would refuse is copied again
/// ([`crate::session::settle_read`], site `state-transfer`): under relaxed
/// ordering the waited copy can still hold the staging buffer's previous
/// bytes, whose generation or sequence names an earlier launch (see
/// `session::settle`). A copy whose header does not decode at all (the
/// zero-filled destination reads `generation 0 is not positive`) is the same
/// hazard and is copied again too ([`crate::session::header_does_not_decode`]);
/// a device error is returned as it is. The caller decides the returned copy
/// with its own unchanged refusal, so a row that stays refused or undecodable
/// after the bound fails exactly as the first copy would have.
pub(crate) fn settle_state_transfer_row(
    kind: u64,
    resume: &crate::contract_stage::Resume,
    facts: ember_core::completion::StateTransferFacts,
    first: Result<ember_core::completion::RecordHeader>,
    mut recopy: impl FnMut() -> Result<ember_core::completion::RecordHeader>,
) -> Result<ember_core::completion::RecordHeader> {
    let stale = |copy: &Result<ember_core::completion::RecordHeader>| {
        usize::from(match copy {
            Ok(row) => state_transfer_refusal(kind, resume, row, facts).is_some(),
            Err(error) => crate::session::header_does_not_decode(error),
        })
    };
    crate::session::settle_read("state-transfer", first, stale, || Ok(recopy()))?
}

/// A state-transfer launch published a completion row this request cannot use
/// on a boot that cannot re-plan the request as a full prefill.
///
/// The served request ends with the public server error; the prefix entry that
/// produced the row is invalidated first, so the next turn is a miss instead of
/// repeating the refusal.
#[derive(Debug)]
pub(crate) struct StateTransferRefused {
    pub(crate) graph: String,
    pub(crate) refusal: StateTransferRefusal,
}

impl std::fmt::Display for StateTransferRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the {} launch published a completion row this request cannot use: {}; \
             refusing the request instead of prefilling at the wrong position",
            self.graph, self.refusal
        )
    }
}

impl std::error::Error for StateTransferRefused {}

/// A lane the world's step plan retired because one rank read its restore/init
/// completion row back as not this request's.
///
/// The row is known only after the state launch, so the refusing rank keeps
/// running the launches the current plan names (it publishes nothing from the
/// refused state) and reports the lane in its next step report. The plan
/// retires the lane on every rank at that boundary, before any rank decodes the
/// refused state: the launch sequence stays lockstep and no rank publishes a
/// state a peer refused. The world refusal also replaces any suffix-local
/// failure the refused state produced, so the terminal bytes are identical.
/// The display is deliberately rank-independent (it names no graph and no
/// local fault), because the world front compares the bytes every rank answers
/// for the lane.
#[derive(Debug)]
pub(crate) struct WorldRestoreRefused {
    pub(crate) slot: i64,
}

impl std::fmt::Display for WorldRestoreRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the request was retired at step boundary: a state-transfer row for lane {} \
             was refused and the world plan ended the lane",
            self.slot
        )
    }
}

impl std::error::Error for WorldRestoreRefused {}

/// Opt-in integration receipt: response id and the complete generated id sequence.
/// Disabled by default so request text/token data never enters production logs.
pub(crate) fn trace_completion(id: &str, out: &[u32]) {
    if std::env::var("EMBER_TRACE_COMPLETION").is_ok() {
        serve_out!("[ completion ] id={id} tokens={out:?}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract_stage::{kind, Resume};
    use ember_core::completion::{RecordHeader, StateTransferFacts};
    use std::collections::VecDeque;

    /// The facts an init rung of request generation 7 expects.
    const FACTS: StateTransferFacts = StateTransferFacts {
        generation: 7,
        sequence: 12,
        consumed: 0,
        generated: 0,
    };

    fn resume() -> Resume {
        Resume {
            prefix_len: 0,
            prefix_slot: 0,
            snapshot_slot: 1,
            generation: FACTS.generation,
            page_base: 0,
        }
    }

    /// The finished init row request `generation` published.
    fn row(generation: i64) -> RecordHeader {
        RecordHeader {
            generation,
            sequence: FACTS.sequence,
            consumed: FACTS.consumed,
            generated: FACTS.generated,
            sampled: -1,
            status: 2,
            error: 0,
            reserved: 0,
        }
    }

    /// The copy `read_header` returns for a destination still zero-filled.
    fn zeroed() -> anyhow::Result<RecordHeader> {
        let fault = RecordHeader {
            generation: 0,
            sequence: 0,
            consumed: 0,
            generated: 0,
            sampled: 0,
            status: 0,
            error: 0,
            reserved: 0,
        }
        .check()
        .expect_err("a zeroed header does not decode");
        Err(ember_core::completion::ReadFault::Record(fault).into())
    }

    /// Settle the read results `copies` in order. Returns the settled copy and
    /// the copies never taken.
    fn settle(copies: Vec<anyhow::Result<RecordHeader>>) -> (anyhow::Result<RecordHeader>, usize) {
        let mut queue = VecDeque::from(copies);
        let first = queue.pop_front().expect("a first copy");
        let row = settle_state_transfer_row(kind::INIT, &resume(), FACTS, first, || {
            queue.pop_front().expect("every recopy is scripted")
        });
        (row, queue.len())
    }

    /// Settle `copies` in order, then decide the settled copy as every caller
    /// does. Returns the refusal and the copies never taken.
    fn decide(copies: Vec<RecordHeader>) -> (Option<String>, usize) {
        let (row, left) = settle(copies.into_iter().map(Ok).collect());
        let row = row.expect("every copy decodes");
        let refusal = state_transfer_refusal(kind::INIT, &resume(), &row, FACTS);
        (refusal.map(|refusal| refusal.to_string()), left)
    }

    #[test]
    fn a_state_transfer_copy_that_names_the_previous_generation_is_copied_again() {
        assert_eq!(decide(vec![row(6), row(7)]), (None, 0));
    }

    /// A row that never names this generation is refused after the bound, with
    /// the message the unsettled read gave.
    #[test]
    fn a_state_transfer_row_of_another_generation_is_refused_after_the_bound() {
        let limit = usize::try_from(crate::session::RECOPY_LIMIT).expect("a small bound");
        assert_eq!(
            decide(vec![row(6); limit + 2]),
            (
                Some("state-transfer completion generation 6 != expected 7".to_string()),
                1
            )
        );
    }

    #[test]
    fn a_state_transfer_copy_whose_header_does_not_decode_is_copied_again() {
        let (settled, left) = settle(vec![zeroed(), Ok(row(7))]);
        let settled = settled.expect("the fresh copy decodes");
        assert_eq!(settled, row(7));
        assert!(state_transfer_refusal(kind::INIT, &resume(), &settled, FACTS).is_none());
        assert_eq!(left, 0, "the fresh copy was the one read");
    }

    /// A row that never decodes fails after the bound with the read's own
    /// message; a device error is not a stale copy and is returned at once.
    #[test]
    fn an_undecodable_state_transfer_row_fails_after_the_bound_and_a_device_error_at_once() {
        let limit = usize::try_from(crate::session::RECOPY_LIMIT).expect("a small bound");
        let (settled, left) = settle((0..limit + 2).map(|_| zeroed()).collect());
        assert_eq!(
            format!("{:#}", settled.expect_err("the zeroed row fails")),
            "record refused: generation 0 is not positive"
        );
        assert_eq!(left, 1, "one read and RECOPY_LIMIT copies");

        let (settled, left) = settle(vec![
            Err(anyhow::anyhow!("cuMemcpyDtoH failed")),
            Ok(row(7)),
        ]);
        assert_eq!(
            format!("{:#}", settled.expect_err("the device error stands")),
            "cuMemcpyDtoH failed"
        );
        assert_eq!(left, 1, "a device error is not copied again");
    }
}
