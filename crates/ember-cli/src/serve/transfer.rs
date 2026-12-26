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
            4 if ember_core::is_narrow_graph_name(&graph.name) => {
                crate::contract_stage::is_narrow_ladder_prefill(graphs, graph)
            }
            4 => crate::contract_stage::is_ladder_prefill(graphs, graph),
            5 | 6 | 8 | 12 | 14 => true,
            _ => false,
        })
        .unwrap_or_else(|| {
            let logical = ember_core::strip_logical_decode_graph_prefix(name);
            crate::prefill_policy::prefill_rung_tail(logical).is_some()
                || logical.starts_with("decode")
                || logical.starts_with("resume")
                || logical.starts_with("speculative")
                || logical.starts_with("scored_prefill")
        })
}

/// The facts a state-transfer launch's completion row must report, or `None`
/// when this launch's row is not one this request owns.
///
/// `Init`, `Restore` and `Snapshot` are the three kinds Ember stages a state
/// command for (`stage_dense_state`). The official runtime validates the same
/// three plus `Vision` (`helios/src/scheduler.rs:2377-2397`); Ember's vision
/// launch stages no request-row command, so the row it runs against still
/// belongs to the preceding init and checking it here would refuse every image
/// request.
///
/// A snapshot's endpoint is the one the ladder staged for it
/// (`Report::boundary`), not the prompt's end: a session ladder also snapshots
/// after a decode step, and `default_ladder_session` records the boundary it
/// wrote. `Report::sequence` is the `submission_sequence` every launch stages,
/// the fence the official predicate compares against (docs/405 §1.3).
pub(crate) fn state_transfer_facts(
    graphs: &[ember_core::GraphContract],
    report: &crate::contract_stage::Report,
    resume: &crate::contract_stage::Resume,
    generated: usize,
) -> Option<(u64, ember_core::completion::StateTransferFacts)> {
    let kind = graphs.iter().find(|graph| graph.name == report.graph)?.kind;
    state_transfer_facts_for_kind(kind, report, resume, generated)
}

pub(crate) fn state_transfer_facts_for_kind(
    kind: u64,
    report: &crate::contract_stage::Report,
    resume: &crate::contract_stage::Resume,
    generated: usize,
) -> Option<(u64, ember_core::completion::StateTransferFacts)> {
    use crate::contract_stage::kind;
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
    /// (`helios/src/scheduler.rs:2381-2388`).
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
/// Status 3 is the device's own failure word, and the request already has a
/// retry seam for it (`failed && out.is_empty()`, docs/24:567,652): a second
/// request's `init1` reports status 3 with the *previous* row's counters and a
/// generation that never advances, and the retry is what completes the reset.
/// So an init or snapshot at status 3 is never a refusal here, whatever its
/// attribution: the row may still carry the previous launch's generation or
/// sequence, and the ordering in
/// [`RecordHeader::validate_state_transfer`](ember_core::completion::RecordHeader::validate_state_transfer)
/// (the official predicate checks attribution before the status-3 exception)
/// must not turn that documented retry into an `End`.
///
/// A **restore** the package itself refused (status 3) is refused instead: the
/// retry seam re-runs the same restore against the same row, so it cannot
/// succeed, and it would leave the entry advertised (`docs/405` §1.4).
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

/// Whether `row` is a landed device refusal (`status == 3`) attributed to this
/// exact launch (`generation` and `sequence` match `facts`).
///
/// Unlike a stale row from an earlier launch or an unlanded zero-filled
/// readback (`generation == 0`), a device refusal that already carries this
/// launch's `(generation, sequence)` is final: rereading device memory cannot
/// turn a device-refused command into a success, and in a multi-op burst a
/// later launch on the same completion frame overwrites inactive slots with
/// zeros (`_complete`), which would otherwise turn a landed refusal into
/// `generation 0 is not positive`.
pub(crate) fn is_landed_device_refusal(
    row: &ember_core::completion::RecordHeader,
    facts: ember_core::completion::StateTransferFacts,
) -> bool {
    row.status == 3 && row.generation == facts.generation && row.sequence == facts.sequence
}

/// Like [`state_transfer_refusal`], for prefill ladders and rank-local bursts
/// that have no `status == 3` retry seam: a device-refused `SNAPSHOT`
/// (`row.status == 3`) is refused instead of silently accepted, preventing an
/// unwritten or stale snapshot row from being published as a valid prefix
/// checkpoint.
pub(crate) fn state_transfer_refusal_no_retry(
    kind: u64,
    resume: &crate::contract_stage::Resume,
    row: &ember_core::completion::RecordHeader,
    facts: ember_core::completion::StateTransferFacts,
) -> Option<StateTransferRefusal> {
    if row.status == 3 {
        let refused_device = kind == crate::contract_stage::kind::SNAPSHOT
            || (kind == crate::contract_stage::kind::RESTORE && resume.prefix_len > 0);
        return refused_device.then_some(StateTransferRefusal::Device {
            status: row.status,
            error: row.error,
        });
    }
    match row.validate_state_transfer(facts) {
        Err(fault) => Some(StateTransferRefusal::Mismatch(fault)),
        Ok(()) => None,
    }
}

/// Mark each frame overwritten by a later launch for Phase 4. Reject the
/// burst before submission if a required readback would be lost.
///
/// Ignition's `_complete` zeroes every inactive slot on `frame`, so without an
/// in-stream read-ahead captured before the later launch runs, the earlier
/// item's mapped completion row would be wiped before Phase 4 reads it.
pub(crate) fn burst_frame_overwrites<I>(items: I) -> Option<Vec<bool>>
where
    I: IntoIterator<Item = (usize, bool, bool)>,
    I::IntoIter: DoubleEndedIterator + ExactSizeIterator,
{
    let items = items.into_iter();
    let mut overwritten = vec![false; items.len()];
    let mut seen = [0u64; 4];
    let mut sparse = std::collections::HashSet::new();
    for (i, (frame, needs_readback, has_ahead)) in items.enumerate().rev() {
        let repeated = if let Some(word) = seen.get_mut(frame / 64) {
            let bit = 1u64 << (frame % 64);
            let present = *word & bit != 0;
            *word |= bit;
            present
        } else {
            !sparse.insert(frame)
        };
        if repeated && needs_readback && !has_ahead {
            return None;
        }
        overwritten[i] = repeated;
    }
    Some(overwritten)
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
/// a device error is returned as it is. A landed device refusal
/// ([`is_landed_device_refusal`]) is final and returned immediately without
/// recopying. The caller decides the returned copy with its own unchanged
/// refusal, so a row that stays refused or undecodable after the bound fails
/// exactly as the first copy would have.
pub(crate) fn settle_state_transfer_row(
    kind: u64,
    resume: &crate::contract_stage::Resume,
    facts: ember_core::completion::StateTransferFacts,
    first: Result<ember_core::completion::RecordHeader>,
    recopy: impl FnMut() -> Result<ember_core::completion::RecordHeader>,
) -> Result<ember_core::completion::RecordHeader> {
    settle_state_transfer_row_inner(false, kind, resume, facts, first, recopy)
}

/// Variant of [`settle_state_transfer_row`] for callers without a `status == 3`
/// `SNAPSHOT` retry seam (pairs with [`state_transfer_refusal_no_retry`]): a
/// stale `status == 3` row from an earlier generation/sequence on `SNAPSHOT` is
/// recopied so a freshly landed row can replace it, while a landed refusal
/// matching `(generation, sequence)` returns immediately.
pub(crate) fn settle_state_transfer_row_no_retry(
    kind: u64,
    resume: &crate::contract_stage::Resume,
    facts: ember_core::completion::StateTransferFacts,
    first: Result<ember_core::completion::RecordHeader>,
    recopy: impl FnMut() -> Result<ember_core::completion::RecordHeader>,
) -> Result<ember_core::completion::RecordHeader> {
    settle_state_transfer_row_inner(true, kind, resume, facts, first, recopy)
}

fn settle_state_transfer_row_inner(
    strict_snapshot: bool,
    kind: u64,
    resume: &crate::contract_stage::Resume,
    facts: ember_core::completion::StateTransferFacts,
    first: Result<ember_core::completion::RecordHeader>,
    mut recopy: impl FnMut() -> Result<ember_core::completion::RecordHeader>,
) -> Result<ember_core::completion::RecordHeader> {
    let stale = |copy: &Result<ember_core::completion::RecordHeader>| {
        usize::from(match copy {
            Ok(row) => {
                if is_landed_device_refusal(row, facts) {
                    false
                } else if strict_snapshot {
                    state_transfer_refusal_no_retry(kind, resume, row, facts).is_some()
                } else {
                    state_transfer_refusal(kind, resume, row, facts).is_some()
                }
            }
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
/// repeating the refusal (docs/405 §1.4).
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
    if crate::serve_log::trace_completion_enabled() {
        serve_out!("[ completion ] id={id} tokens={out:?}");
    }
}

/// Structured context captured when a Wide or single-path `restore*` launch
/// fails state-transfer validation, formatted onto one greppable `[  warn  ]`
/// line (`david/ember#2516`, parity with `NarrowJoin restore1 refused`).
pub(crate) struct WideRestoreRefusalDiag<'a> {
    pub(crate) rank: usize,
    pub(crate) graph: &'a str,
    pub(crate) request_id: &'a str,
    pub(crate) slot: i64,
    pub(crate) state_slot: i64,
    pub(crate) prefix_slot: i64,
    pub(crate) generation: i64,
    pub(crate) consumed: usize,
    pub(crate) page_tokens: usize,
    pub(crate) pages: &'a [i32],
    pub(crate) peer_cid: Option<u64>,
    pub(crate) peer_hydrated: bool,
    pub(crate) host_tier: bool,
    pub(crate) grammar_enabled: bool,
    pub(crate) native_mask: bool,
    pub(crate) replan: bool,
    pub(crate) total_refusals: u64,
    pub(crate) refusal: &'a StateTransferRefusal,
}

/// Format one structured 1-line diagnostic warning for a refused Wide or
/// single-path `restore*` transfer (pure so unit tests can assert every field).
pub(crate) fn format_wide_restore_refusal(d: &WideRestoreRefusalDiag<'_>) -> String {
    let pt = d.page_tokens.max(1);
    let tail_block = d.consumed / pt;
    let tail_rem = d.consumed % pt;
    let tail_page = d.pages.get(tail_block).copied();
    let source = if d.peer_cid.is_some() {
        "peer_p2p"
    } else if d.host_tier {
        "host_tier"
    } else if d.peer_hydrated {
        "peer_p2p"
    } else {
        "local"
    };
    let request_id = if d.request_id.is_empty() {
        "-"
    } else {
        d.request_id
    };
    let action = if d.replan { "replan" } else { "end" };
    format!(
        "Wide {} refused rank={} id={request_id} slot={} state_slot={} prefix_slot={} gen={} \
         consumed={} tail_block={tail_block} tail_rem={tail_rem} pages_len={} \
         tail_page={tail_page:?} source={source} peer_cid={:?} grammar_enabled={} \
         native_mask={} action={action} (ember_prefix_refused_restores_total={}): {}",
        d.graph,
        d.rank,
        d.slot,
        d.state_slot,
        d.prefix_slot,
        d.generation,
        d.consumed,
        d.pages.len(),
        d.peer_cid,
        d.grammar_enabled,
        d.native_mask,
        d.total_refusals,
        d.refusal,
    )
}

/// Structured context captured when a Narrow speculative verifier round fails
/// commit validation (e.g. `RoundFault::Device { code: 1 }`), formatted onto
/// one greppable `[  warn  ]` line before returning the concise client error
/// (`david/ember#2516`).
pub(crate) struct NarrowSpecFaultDiag<'a> {
    pub(crate) rank: usize,
    pub(crate) request_id: &'a str,
    pub(crate) graph: &'a str,
    pub(crate) proposal: Option<&'a str>,
    pub(crate) slot: usize,
    pub(crate) generation: i64,
    pub(crate) cp4: bool,
    pub(crate) cohort_len: usize,
    pub(crate) width: usize,
    pub(crate) consumed: usize,
    pub(crate) generated: usize,
    pub(crate) pending: i64,
    pub(crate) mask_active: bool,
    pub(crate) grammar: bool,
    pub(crate) bypass_midpoint: bool,
    pub(crate) sa_active: bool,
    pub(crate) sa_offers: Option<(usize, usize)>,
    pub(crate) sampling: &'a ember_core::stage::Sampling,
    pub(crate) record: &'a ember_core::mtp::Record,
    pub(crate) fault: &'a anyhow::Error,
}

/// Format one structured 1-line diagnostic warning for a Narrow speculative
/// commit fault (pure so unit tests can assert every field).
pub(crate) fn format_narrow_spec_fault(d: &NarrowSpecFaultDiag<'_>) -> String {
    let request_id = if d.request_id.is_empty() {
        "-"
    } else {
        d.request_id
    };
    let proposal = d.proposal.unwrap_or("none");
    let r = d.record;
    let s = d.sampling;
    format!(
        "NarrowSpec {} fault rank={} id={request_id} proposal={proposal} slot={} gen={} \
         cp4={} cohort={} width={} consumed={} generated={} pending={} mask_active={} \
         grammar={} bypass_midpoint={} sa_active={} sa_offers={:?} temp={} top_p={} top_k={} \
         min_p={} penalties={} rec_gen={} rec_seq={} rec_status={} rec_err={} \
         rec_consumed={} rec_generated={} rec_sampled={} rec_emitted={} rec_offered={} \
         rec_accepted={} rec_width={} rec_draft_cursor={} rec_copy_mask={:#x}: {:#}",
        d.graph,
        d.rank,
        d.slot,
        d.generation,
        d.cp4,
        d.cohort_len,
        d.width,
        d.consumed,
        d.generated,
        d.pending,
        d.mask_active,
        d.grammar,
        d.bypass_midpoint,
        d.sa_active,
        d.sa_offers,
        s.temperature,
        s.top_p,
        s.top_k,
        s.min_p,
        s.has_active_penalties(),
        r.generation,
        r.sequence,
        r.status,
        r.error,
        r.consumed,
        r.generated,
        r.sampled,
        r.emitted,
        r.offered,
        r.accepted,
        r.width,
        r.draft_cursor,
        r.copy_mask,
        d.fault,
    )
}

/// Structured context captured when a Wide speculative verifier round refuses
/// one lane (`LaneCommit::Refused`), formatted onto one greppable `[  warn  ]`
/// line (`david/ember#2516`, parity with `NarrowSpec` fault diagnostics).
pub(crate) struct WideSpecRefusalDiag<'a> {
    pub(crate) rank: usize,
    pub(crate) request_id: &'a str,
    pub(crate) graph: &'a str,
    pub(crate) proposal: Option<&'a str>,
    pub(crate) slot: i64,
    pub(crate) generation: i64,
    pub(crate) cohort_len: usize,
    pub(crate) width: usize,
    pub(crate) consumed: usize,
    pub(crate) generated: usize,
    pub(crate) prompt_len: usize,
    pub(crate) out_len: usize,
    pub(crate) mask_active: bool,
    pub(crate) grammar: bool,
    pub(crate) sa_offers: Option<(usize, usize)>,
    pub(crate) sampling: &'a ember_core::stage::Sampling,
    pub(crate) bundle: Option<&'a str>,
    pub(crate) refusal: &'a crate::mtp_batch::WaveRefusal,
}

/// Format one structured 1-line diagnostic warning for a Wide speculative
/// per-lane refusal (pure so unit tests can assert every field).
pub(crate) fn format_wide_spec_refusal(d: &WideSpecRefusalDiag<'_>) -> String {
    let request_id = if d.request_id.is_empty() {
        "-"
    } else {
        d.request_id
    };
    let proposal = d.proposal.unwrap_or("none");
    let bundle = d.bundle.unwrap_or("none");
    let s = d.sampling;
    format!(
        "WideSpec {} refused rank={} id={request_id} proposal={proposal} slot={} gen={} \
         cohort={} width={} consumed={} generated={} prompt_len={} out_len={} mask_active={} \
         grammar={} sa_offers={:?} temp={} top_p={} top_k={} min_p={} penalties={} \
         bundle={bundle}: {}",
        d.graph,
        d.rank,
        d.slot,
        d.generation,
        d.cohort_len,
        d.width,
        d.consumed,
        d.generated,
        d.prompt_len,
        d.out_len,
        d.mask_active,
        d.grammar,
        d.sa_offers,
        s.temperature,
        s.top_p,
        s.top_k,
        s.min_p,
        s.has_active_penalties(),
        d.refusal,
    )
}

impl Serving {
    /// Resolve a resident prefix-cache entry by exact slot in O(1) when
    /// `resident_chain_index` is synchronized to `cached` without duplicate
    /// slots, falling back to the exact linear scan when the index is
    /// unsynced or duplicate slots exist.
    #[inline]
    pub(crate) fn cached_entry_by_slot(&self, slot: i64) -> Option<&CachedPrefix> {
        cached_entry_by_slot_in(&self.resident_chain_index, &self.cached, slot, |_| true)
    }

    /// Resolve a resident prefix-cache entry by exact slot matching `matches`
    /// in O(1) when `resident_chain_index` is synchronized to `cached` without
    /// duplicate slots, falling back to the exact linear scan otherwise.
    #[inline]
    pub(crate) fn cached_entry_by_slot_matching(
        &self,
        slot: i64,
        matches: impl Fn(&CachedPrefix) -> bool,
    ) -> Option<&CachedPrefix> {
        cached_entry_by_slot_in(&self.resident_chain_index, &self.cached, slot, matches)
    }

    /// Resolve the deque index of a resident prefix-cache entry by exact slot
    /// matching `matches` in O(1) when `resident_chain_index` is synchronized
    /// to `cached` without duplicate slots, falling back to `position(...)`.
    #[inline]
    pub(crate) fn cached_slot_deque_index_matching(
        &self,
        slot: i64,
        matches: impl Fn(&CachedPrefix) -> bool,
    ) -> Option<usize> {
        cached_slot_deque_index_in(&self.resident_chain_index, &self.cached, slot, matches)
    }

    /// Publication may use any healthy alias covering the requested span,
    /// not necessarily the first diagnostic match for the slot.
    #[inline]
    pub(super) fn cached_slot_covers(&self, slot: i64, span: usize) -> bool {
        cached_slot_covers_in(&self.resident_chain_index, &self.cached, slot, span)
    }

    /// Inspect the local prefix-cache entry backing `prefix_slot` BEFORE
    /// `invalidate_prefix_entry` removes it and clears `wide_p2p_hydrated_sources`.
    pub(crate) fn wide_restore_prefix_origin(&self, prefix_slot: i64) -> (Option<u64>, bool) {
        let Some(entry) = self.cached_entry_by_slot(prefix_slot) else {
            return (None, false);
        };
        let peer_cid = self.wide_p2p_hydrated_sources.get(&entry.seq).copied();
        (peer_cid, entry.host_origin.is_some())
    }

    /// Emit and record a structured 1-line `[  warn  ]` diagnostic for a refused
    /// Wide batch/wave `restore*` hit. Call BEFORE `invalidate_prefix_entry` so
    /// `peer_cid` and `host_origin` are captured while the entry is still present.
    pub(crate) fn note_wide_restore_refusal(
        &mut self,
        live: &Live,
        graph: &str,
        replan: bool,
        refusal: &StateTransferRefusal,
    ) {
        let (peer_cid, entry_host_origin) =
            self.wide_restore_prefix_origin(live.resume.prefix_slot);
        let line = format_wide_restore_refusal(&WideRestoreRefusalDiag {
            rank: self.rank,
            graph,
            request_id: &live.chunk.id,
            slot: live.slot,
            state_slot: live.state_slot,
            prefix_slot: live.resume.prefix_slot,
            generation: live.resume.generation,
            consumed: live.resume.prefix_len,
            page_tokens: self.page_tokens,
            pages: &live.pages,
            peer_cid,
            peer_hydrated: live.per_request.peer_hydrated,
            host_tier: live.host_origin.is_some() || entry_host_origin,
            grammar_enabled: live.grammar.is_some(),
            native_mask: live
                .packed_mask()
                .is_some_and(crate::serve::mtp::packed_mask::MaskLane::is_active),
            replan,
            total_refusals: self.metrics.prefix_refused_restores,
            refusal,
        });
        self.note_prefix_refusal(format!("[  warn  ] {line}"));
    }

    /// Emit and record a structured 1-line `[  warn  ]` diagnostic for a refused
    /// single-path MTP `restore*` hit. Call BEFORE `invalidate_prefix_entry`.
    pub(crate) fn note_mtp_single_restore_refusal(
        &mut self,
        state: &MtpPrefillState,
        window: &[i32],
        graph: &str,
        refusal: &StateTransferRefusal,
    ) {
        let (peer_cid, entry_host_origin) =
            self.wide_restore_prefix_origin(state.resume.prefix_slot);
        let line = format_wide_restore_refusal(&WideRestoreRefusalDiag {
            rank: self.rank,
            graph,
            request_id: "-",
            slot: state.slot,
            state_slot: state.state_slot,
            prefix_slot: state.resume.prefix_slot,
            generation: state.resume.generation,
            consumed: state.resume.prefix_len,
            page_tokens: self.page_tokens,
            pages: window,
            peer_cid,
            peer_hydrated: false,
            host_tier: entry_host_origin,
            grammar_enabled: false,
            native_mask: false,
            replan: self.kv_pool.is_none(),
            total_refusals: self.metrics.prefix_refused_restores,
            refusal,
        });
        self.note_prefix_refusal(format!("[  warn  ] {line}"));
    }
}

/// Shared slot-index lookup used by [`Serving::cached_entry_by_slot`],
/// [`Serving::cached_entry_by_slot_matching`], and
/// [`Serving::cached_slot_deque_index_matching`].
#[inline]
fn cached_slot_deque_index_in(
    index: &ResidentChainIndex,
    cached: &CachedRing,
    slot: i64,
    matches: impl Fn(&CachedPrefix) -> bool,
) -> Option<usize> {
    match index.try_find_slot_deque_index(cached, slot) {
        Some(Some(idx)) => cached.get(idx).is_some_and(matches).then_some(idx),
        Some(None) => None,
        None => cached
            .iter()
            .position(|entry| entry.slot == slot && matches(entry)),
    }
}

/// Shared slot lookup used by [`Serving::cached_entry_by_slot`] and its tests.
#[inline]
fn cached_entry_by_slot_in<'a>(
    index: &ResidentChainIndex,
    cached: &'a CachedRing,
    slot: i64,
    matches: impl Fn(&CachedPrefix) -> bool,
) -> Option<&'a CachedPrefix> {
    cached_slot_deque_index_in(index, cached, slot, matches).and_then(|idx| cached.get(idx))
}

#[inline]
fn cached_slot_covers_in(
    index: &ResidentChainIndex,
    cached: &CachedRing,
    slot: i64,
    span: usize,
) -> bool {
    cached_entry_by_slot_in(index, cached, slot, |entry| {
        !entry.poisoned && entry.key.span() >= span
    })
    .is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract_stage::{kind, Resume};
    use crate::prefix_cache::{PackageIdentity, PrefixIdentity, RenderIdentity, StateArm};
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

    fn slot_entry(slot: i64) -> CachedPrefix {
        CachedPrefix {
            key: PackageIdentity::new(PrefixIdentity {
                tokens: vec![slot as u32; 16].into(),
                render: RenderIdentity {
                    style: 0,
                    thinking: false,
                },
                images: Vec::new(),
                page_tokens: 16,
            }),
            slot,
            page_base: 0,
            pages: Vec::new(),
            lease: None,
            stored_pages: 0,
            page_count: 0,
            snapshot_pages: 0..0,
            in_use: false,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: None,
            writer: None,
            seq: slot as u64,
            last_used: slot as u64,
            last_active_ms: 0,
            arm: StateArm::Speculative,
            chain: None,
            link: None,
        }
    }

    #[test]
    fn publication_accepts_any_healthy_alias_covering_the_boundary() {
        for reverse in [false, true] {
            for poisoned in [false, true] {
                let mut ineligible = slot_entry(7);
                ineligible.poisoned = poisoned;
                if !poisoned {
                    ineligible.key.prefix.tokens.truncate(8);
                }
                let mut aliases = [ineligible, slot_entry(7)];
                if reverse {
                    aliases.reverse();
                }
                let ring = CachedRing::from(VecDeque::from(aliases));
                let mut index = ResidentChainIndex::default();
                for synced in [false, true] {
                    if synced {
                        index.ensure_synced(&ring, 16);
                    }
                    assert!(cached_slot_covers_in(&index, &ring, 7, 16));
                    assert!(!cached_slot_covers_in(&index, &ring, 7, 17));
                    assert!(!cached_slot_covers_in(&index, &ring, 8, 16));
                    let first = cached_entry_by_slot_in(&index, &ring, 7, |_| true).unwrap();
                    assert!(std::ptr::eq(first, &ring[0]));
                }
            }
        }
    }

    /// The indexed lookup must answer exactly like the linear fallback for
    /// synced rings, unsynced/empty indices and duplicate-slot rings.
    #[test]
    fn cached_entry_by_slot_matches_linear_fallback_for_synced_and_stale_index() {
        let ring = CachedRing::from(VecDeque::from([slot_entry(10), slot_entry(20)]));
        let mut index = ResidentChainIndex::default();
        index.ensure_synced(&ring, 16);
        assert_eq!(
            cached_entry_by_slot_in(&index, &ring, 20, |_| true).map(|entry| entry.slot),
            Some(20)
        );
        assert!(cached_entry_by_slot_in(&index, &ring, 30, |_| true).is_none());
        assert!(cached_slot_covers_in(&index, &ring, 20, 16));
        assert!(!cached_slot_covers_in(&index, &ring, 20, 17));

        let stale = ResidentChainIndex::default();
        assert_eq!(
            cached_entry_by_slot_in(&stale, &ring, 10, |_| true).map(|entry| entry.slot),
            Some(10)
        );
        assert!(cached_entry_by_slot_in(&stale, &ring, 30, |_| true).is_none());

        let duplicate = CachedRing::from(VecDeque::from([
            slot_entry(10),
            slot_entry(10),
            slot_entry(20),
        ]));
        let mut duplicate_index = ResidentChainIndex::default();
        duplicate_index.ensure_synced(&duplicate, 16);
        assert_eq!(
            cached_entry_by_slot_in(&duplicate_index, &duplicate, 10, |_| true)
                .map(|entry| entry.slot),
            Some(10)
        );
        assert!(cached_entry_by_slot_in(&duplicate_index, &duplicate, 30, |_| true).is_none());

        // Predicate-filtered index & entry lookups must skip a failing first
        // duplicate alias and find the later matching alias, while still
        // returning O(1) hits and misses when synced without duplicates.
        let mut poisoned_first = slot_entry(10);
        poisoned_first.poisoned = true;
        let healthy_second = slot_entry(10);
        let filtered = CachedRing::from(VecDeque::from([
            poisoned_first,
            slot_entry(20),
            healthy_second,
        ]));
        let mut filtered_index = ResidentChainIndex::default();
        filtered_index.ensure_synced(&filtered, 16);
        assert_eq!(
            cached_slot_deque_index_in(&filtered_index, &filtered, 10, |e| !e.poisoned),
            Some(2)
        );
        assert!(std::ptr::eq(
            cached_entry_by_slot_in(&filtered_index, &filtered, 10, |e| !e.poisoned).unwrap(),
            &filtered[2]
        ));
        assert_eq!(
            cached_slot_deque_index_in(&index, &ring, 20, |e| !e.poisoned),
            Some(1)
        );
        assert_eq!(
            cached_slot_deque_index_in(&index, &ring, 20, |e| e.poisoned),
            None
        );
        assert_eq!(
            cached_slot_deque_index_in(&index, &ring, 30, |e| !e.poisoned),
            None
        );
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

    /// RO READBACK ALL on #603: a 32k prefill was refused with
    /// `state-transfer completion generation 6 != expected 7` and the world
    /// aborted. A copy that still holds the previous request's row is copied
    /// again, and the fresh copy is accepted.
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

    /// #1014 off-arm abort: `the init1 MTP completion row could not be read:
    /// record refused: generation 0 is not positive`. A copy whose header does
    /// not decode was returned as the read's error before the settle loop saw
    /// it. It is copied again, and the fresh copy is accepted.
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

    /// `c141629` regression: a landed device refusal (`status == 3` with this
    /// launch's exact `(generation, sequence)`) is final and must NOT be
    /// discarded for recopies — in a multi-op burst a later launch on the same
    /// completion frame wipes inactive slots to zero (`generation = 0`), so
    /// recopying replaced the refusal with `generation 0 is not positive`.
    /// By contrast, a stale `status == 3` from an earlier generation still
    /// triggers recopy so the fresh landed row can replace it.
    #[test]
    fn landed_device_refusal_is_not_recopied_by_settle() {
        let restore_resume = crate::contract_stage::Resume {
            prefix_len: 4310,
            prefix_slot: 1,
            snapshot_slot: 0,
            generation: FACTS.generation,
            page_base: 0,
        };
        let landed_refusal = RecordHeader {
            status: 3,
            error: 72,
            ..row(FACTS.generation)
        };
        assert!(is_landed_device_refusal(&landed_refusal, FACTS));

        for (strict, kind) in [
            (false, kind::RESTORE),
            (true, kind::RESTORE),
            (true, kind::SNAPSHOT),
        ] {
            let mut recopies = 0usize;
            let settled = if strict {
                settle_state_transfer_row_no_retry(
                    kind,
                    &restore_resume,
                    FACTS,
                    Ok(landed_refusal),
                    || {
                        recopies += 1;
                        zeroed()
                    },
                )
            } else {
                settle_state_transfer_row(kind, &restore_resume, FACTS, Ok(landed_refusal), || {
                    recopies += 1;
                    zeroed()
                })
            };
            assert_eq!(
                settled.expect("landed refusal stands without recopy"),
                landed_refusal,
                "strict={strict} kind={kind}"
            );
            assert_eq!(recopies, 0, "must not recopy a landed device refusal");
        }

        // A stale status-3 row from an earlier generation IS recopied on both
        // RESTORE and strict-SNAPSHOT until the fresh row lands.
        let stale_refusal = RecordHeader {
            status: 3,
            error: 72,
            ..row(FACTS.generation - 1)
        };
        assert!(!is_landed_device_refusal(&stale_refusal, FACTS));
        for kind in [kind::RESTORE, kind::SNAPSHOT] {
            let mut recopies = 0usize;
            let settled = settle_state_transfer_row_no_retry(
                kind,
                &restore_resume,
                FACTS,
                Ok(stale_refusal),
                || {
                    recopies += 1;
                    Ok(row(FACTS.generation))
                },
            )
            .expect("stale status-3 recopies to fresh landed row");
            assert_eq!(settled, row(FACTS.generation));
            assert_eq!(
                recopies, 1,
                "stale status-3 must recopy once for kind={kind}"
            );
        }
    }

    /// Prefill-ladder `SNAPSHOT` launches have no `status == 3` retry seam:
    /// `state_transfer_refusal_no_retry` refuses them with `Device` instead of
    /// silently accepting an unwritten snapshot row, while legacy
    /// `state_transfer_refusal` keeps `None` for `serve/contract.rs`'s retry.
    #[test]
    fn state_transfer_refusal_no_retry_refuses_snapshot_status_three() {
        let device = RecordHeader {
            status: 3,
            error: 72,
            ..row(FACTS.generation)
        };
        assert_eq!(
            state_transfer_refusal(kind::SNAPSHOT, &resume(), &device, FACTS),
            None,
            "legacy single-request retry seam unchanged"
        );
        assert_eq!(
            state_transfer_refusal_no_retry(kind::SNAPSHOT, &resume(), &device, FACTS),
            Some(StateTransferRefusal::Device {
                status: 3,
                error: 72,
            }),
            "no-retry ladder must refuse a device-rejected snapshot"
        );
        assert_eq!(
            state_transfer_refusal_no_retry(kind::INIT, &resume(), &device, FACTS),
            None,
            "init keeps its existing status-3 semantics"
        );
    }

    #[test]
    fn burst_frame_overwrites_detects_mapped_frame_reuse() {
        for frame in [0, 63, 64, 255, 256, usize::MAX] {
            assert_eq!(
                burst_frame_overwrites([(frame, true, false), (1, true, false)]),
                Some(vec![false, false])
            );
            assert_eq!(
                burst_frame_overwrites([
                    (frame, true, true),
                    (1, true, true),
                    (frame, true, true),
                    (frame, true, false),
                ]),
                Some(vec![true, false, true, false])
            );
            assert_eq!(
                burst_frame_overwrites([(frame, false, false), (frame, true, false)]),
                Some(vec![true, false])
            );
            assert_eq!(
                burst_frame_overwrites([
                    (frame, true, false),
                    (1, true, false),
                    (frame, false, false),
                ]),
                None
            );
        }
    }

    #[test]
    fn wide_restore_refusal_formatter_reports_tail_source_and_action() {
        let pages: Vec<i32> = (100..136).collect();
        let refusal = StateTransferRefusal::Device {
            status: 3,
            error: 72,
        };
        let p2p_line = format_wide_restore_refusal(&WideRestoreRefusalDiag {
            rank: 2,
            graph: "restore1",
            request_id: "chatcmpl-test-1",
            slot: 9,
            state_slot: 10,
            prefix_slot: 257,
            generation: 27,
            consumed: 4310,
            page_tokens: 128,
            pages: &pages,
            peer_cid: Some(42),
            peer_hydrated: true,
            host_tier: false,
            grammar_enabled: false,
            native_mask: true,
            replan: false,
            total_refusals: 3,
            refusal: &refusal,
        });
        assert!(p2p_line.contains("Wide restore1 refused rank=2 id=chatcmpl-test-1"));
        assert!(p2p_line.contains("slot=9 state_slot=10 prefix_slot=257 gen=27 consumed=4310"));
        assert!(p2p_line.contains("tail_block=33 tail_rem=86 pages_len=36 tail_page=Some(133)"));
        assert!(p2p_line.contains("source=peer_p2p peer_cid=Some(42)"));
        assert!(p2p_line.contains("grammar_enabled=false native_mask=true action=end"));
        assert!(p2p_line.contains("(ember_prefix_refused_restores_total=3)"));
        assert!(p2p_line.contains("status 3, error 72"));

        // Host-tier source, aligned tail past `pages.len()`, empty id, replan action, and
        // `page_tokens == 0` guard (clamped to 1, no divide-by-zero).
        let host_line = format_wide_restore_refusal(&WideRestoreRefusalDiag {
            rank: 0,
            graph: "restore1",
            request_id: "",
            slot: 0,
            state_slot: 1,
            prefix_slot: 17,
            generation: 5,
            consumed: 256,
            page_tokens: 128,
            pages: &[10, 11],
            peer_cid: None,
            peer_hydrated: false,
            host_tier: true,
            grammar_enabled: true,
            native_mask: false,
            replan: true,
            total_refusals: 1,
            refusal: &refusal,
        });
        assert!(host_line.contains("id=- slot=0 state_slot=1 prefix_slot=17"));
        assert!(host_line.contains("tail_block=2 tail_rem=0 pages_len=2 tail_page=None"));
        assert!(host_line.contains("source=host_tier peer_cid=None"));
        assert!(host_line.contains("grammar_enabled=true native_mask=false action=replan"));

        let local_line = format_wide_restore_refusal(&WideRestoreRefusalDiag {
            rank: 1,
            graph: "restore1",
            request_id: "req-local",
            slot: 3,
            state_slot: 4,
            prefix_slot: 20,
            generation: 2,
            consumed: 16,
            page_tokens: 0,
            pages: &[7],
            peer_cid: None,
            peer_hydrated: false,
            host_tier: false,
            grammar_enabled: false,
            native_mask: false,
            replan: false,
            total_refusals: 1,
            refusal: &refusal,
        });
        assert!(local_line.contains("tail_block=16 tail_rem=0 pages_len=1 tail_page=None"));
        assert!(local_line.contains("source=local peer_cid=None"));

        let hydrated_fallback = format_wide_restore_refusal(&WideRestoreRefusalDiag {
            rank: 3,
            graph: "restore1",
            request_id: "req-p2p-no-cid",
            slot: 4,
            state_slot: 5,
            prefix_slot: 21,
            generation: 8,
            consumed: 128,
            page_tokens: 128,
            pages: &[10, 11],
            peer_cid: None,
            peer_hydrated: true,
            host_tier: false,
            grammar_enabled: false,
            native_mask: false,
            replan: false,
            total_refusals: 2,
            refusal: &refusal,
        });
        assert!(hydrated_fallback.contains("source=peer_p2p peer_cid=None"));
    }

    #[test]
    fn narrow_spec_fault_formatter_reports_graph_mode_sampling_and_record() {
        let sampling = ember_core::stage::Sampling {
            seed: 7,
            temperature: 1.0,
            top_p: 0.95,
            min_p: 0.0,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            top_k: -1,
        };
        let record = ember_core::mtp::Record {
            generation: 19,
            sequence: 4012,
            consumed: 112_345,
            generated: 780,
            sampled: -1,
            status: 3,
            error: 1,
            emitted: 0,
            offered: 15,
            accepted: 0,
            copy_mask: 0x00ff,
            draft_cursor: 112_345,
            width: 16,
            tokens: Vec::new(),
        };
        let fault = anyhow::anyhow!("device error 1 suppressed the round");
        let line = format_narrow_spec_fault(&NarrowSpecFaultDiag {
            rank: 0,
            request_id: "chatcmpl-c143990",
            graph: "narrow-packed-verify-4x16",
            proposal: Some("narrow-packed-proposal-4x16"),
            slot: 2,
            generation: 19,
            cp4: true,
            cohort_len: 4,
            width: 16,
            consumed: 112_345,
            generated: 780,
            pending: 128_001,
            mask_active: true,
            grammar: false,
            bypass_midpoint: false,
            sa_active: true,
            sa_offers: Some((3, 12)),
            sampling: &sampling,
            record: &record,
            fault: &fault,
        });
        assert!(
            line.contains("NarrowSpec narrow-packed-verify-4x16 fault rank=0 id=chatcmpl-c143990")
        );
        assert!(line.contains(
            "proposal=narrow-packed-proposal-4x16 slot=2 gen=19 cp4=true cohort=4 width=16"
        ));
        assert!(line.contains("consumed=112345 generated=780 pending=128001"));
        assert!(line.contains(
            "mask_active=true grammar=false bypass_midpoint=false sa_active=true sa_offers=Some((3, 12))"
        ));
        assert!(line.contains("temp=1 top_p=0.95 top_k=-1 min_p=0 penalties=false"));
        assert!(line.contains("rec_gen=19 rec_seq=4012 rec_status=3 rec_err=1 rec_consumed=112345"));
        assert!(line.contains(
            "rec_generated=780 rec_sampled=-1 rec_emitted=0 rec_offered=15 rec_accepted=0"
        ));
        assert!(line.contains("rec_width=16 rec_draft_cursor=112345 rec_copy_mask=0xff"));
        assert!(line.contains("device error 1 suppressed the round"));

        let mut penalty_sampling = sampling;
        penalty_sampling.presence_penalty = 0.5;
        let plain_line = format_narrow_spec_fault(&NarrowSpecFaultDiag {
            rank: 3,
            request_id: "",
            graph: "narrow-speculative-4x1",
            proposal: None,
            slot: 0,
            generation: 1,
            cp4: false,
            cohort_len: 1,
            width: 1,
            consumed: 64,
            generated: 1,
            pending: -1,
            mask_active: false,
            grammar: true,
            bypass_midpoint: true,
            sa_active: false,
            sa_offers: None,
            sampling: &penalty_sampling,
            record: &record,
            fault: &fault,
        });
        assert!(plain_line.contains("id=- proposal=none slot=0 gen=1 cp4=false"));
        assert!(plain_line
            .contains("mask_active=false grammar=true bypass_midpoint=true sa_active=false"));
        assert!(plain_line.contains("penalties=true"));
    }

    #[test]
    fn wide_spec_refusal_formatter_reports_graph_sa_sampling_bundle_and_refusal() {
        let sampling = ember_core::stage::Sampling {
            seed: 9,
            temperature: 0.7,
            top_p: 0.9,
            min_p: 0.05,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            top_k: 40,
        };
        let refusal = crate::mtp_batch::WaveRefusal::Round {
            lane: 0,
            at: crate::mtp_batch::PhysicalSlot { frame: 1, slot: 4 },
            fault: ember_core::mtp::RoundFault::Device { code: 1 },
        };
        let line = format_wide_spec_refusal(&WideSpecRefusalDiag {
            rank: 1,
            request_id: "chatcmpl-wide-refusal",
            graph: "packed-verify-4x16",
            proposal: Some("packed-proposal-4x16"),
            slot: 4,
            generation: 12,
            cohort_len: 4,
            width: 16,
            consumed: 4096,
            generated: 33,
            prompt_len: 4063,
            out_len: 33,
            mask_active: true,
            grammar: false,
            sa_offers: Some((5, 8)),
            sampling: &sampling,
            bundle: Some("failure-000001.json.gz"),
            refusal: &refusal,
        });
        assert!(
            line.contains("WideSpec packed-verify-4x16 refused rank=1 id=chatcmpl-wide-refusal")
        );
        assert!(line.contains("proposal=packed-proposal-4x16 slot=4 gen=12 cohort=4 width=16"));
        assert!(line.contains("consumed=4096 generated=33 prompt_len=4063 out_len=33"));
        assert!(line.contains("mask_active=true grammar=false sa_offers=Some((5, 8))"));
        assert!(line.contains("temp=0.7 top_p=0.9 top_k=40 min_p=0.05 penalties=false"));
        assert!(line.contains("bundle=failure-000001.json.gz"));
        assert!(line.contains("device error 1 suppressed the round"));

        let mut pen = sampling;
        pen.frequency_penalty = 0.25;
        let fallback = format_wide_spec_refusal(&WideSpecRefusalDiag {
            rank: 0,
            request_id: "",
            graph: "speculative1x1",
            proposal: None,
            slot: 0,
            generation: 1,
            cohort_len: 1,
            width: 1,
            consumed: 16,
            generated: 0,
            prompt_len: 16,
            out_len: 0,
            mask_active: false,
            grammar: true,
            sa_offers: None,
            sampling: &pen,
            bundle: None,
            refusal: &refusal,
        });
        assert!(fallback.contains("id=- proposal=none"));
        assert!(fallback.contains("grammar=true sa_offers=None"));
        assert!(fallback.contains("penalties=true bundle=none"));
    }
}
