//! MTP prefill, `run_mtp` and the speculative wave/groups; moved out of `serve.rs` unchanged (wave 0).
use super::*;
use crate::mtp_serve::{NamedSpecGraph, RoundPlan, SpeculativeCatalog, VerificationPolicy};

mod online;
mod wave_input;

/// The staged path reached a boundary with neither a usable successor nor a
/// plan-carried round. It is not a request failure: the lane is put back and
/// [`Serving::decode_spec_wave`] runs the grouped serial round, which plans
/// from the installed world table. The typed error only carries the fallback
/// across the two calls; no client sees it.
#[derive(Debug)]
struct SpecRoundMissing;

impl std::fmt::Display for SpecRoundMissing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the world plan named no speculative round; the grouped path plans one")
    }
}

impl std::error::Error for SpecRoundMissing {}

/// What a boundary does with the successor the previous round staged.
///
/// The decision is made once from facts both sides can see: the staged round's
/// lane cover, its ceiling, its boot probe, and whether it is the round this
/// boundary's plan names. [`Self::Launch`] is the steady path and issues no
/// host wait on the staging stream; [`Self::Fence`] is the demotion edge (a
/// dense step, a lane that moved, a boundary that chose another round) and
/// orders the device instead of blocking the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StagedBoundary {
    /// The staged successor is this boundary's round: launch it.
    Launch,
    /// The staged successor must not launch: fence it before any other launch.
    Fence,
}

/// What a multi-lane boundary runs under the cohort mask
/// ([`Serving::cohort_step`]).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CohortStep {
    /// Main's `decodeN`; `demote_dense_wave` then drops every sidecar.
    Dense,
    /// The cohort-mask packed round (`packed-speculative{B}x{W}`).
    Packed,
    /// The reference's `speculative{B}x1`: one token per lane, no draft
    /// verified, and the MTP feedback absorbed so every sidecar stays current.
    WidthOne,
}

/// The historical `cohort_step` decision **with the exact round it priced**.
///
/// The serving path no longer calls a bare cohort-step predicate: the
/// leader carries this decision into the step plan, so a follower cannot
/// re-price the same lanes from a table whose 30 s TTL expired between its
/// `fresh_window` and `median` reads. `Packed` is the reference's partial mask;
/// lanes outside `submitted` are skipped for this boundary and keep their
/// sidecars.
#[derive(Debug)]
enum LegacyDecision {
    Dense,
    WidthOne(crate::mtp_serve::RoundPlan),
    Packed(crate::mtp_serve::RoundPlan),
}

impl LegacyDecision {
    #[cfg(test)]
    fn step(&self) -> CohortStep {
        match self {
            Self::Dense => CohortStep::Dense,
            Self::WidthOne(_) => CohortStep::WidthOne,
            Self::Packed(_) => CohortStep::Packed,
        }
    }
}

/// A `< 8`-lane legacy decision carried by the step plan.
///
/// Unlike the [`CohortPlan`], this is the **original full-live**
/// [`RoundPlan`], including `None` lengths for lanes outside the reference's
/// partial mask and its submission order. The executor passes it to
/// `decode_spec_group` with every live lane, exactly as the historical grouped
/// path did, so an unsubmitted lane still reaches `LaneCommit::Idle`, increments
/// its `skipped` counter and receives the round's forecast seeding. It is not a
/// compact partition and never adds a residual launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LegacyKind {
    Dense,
    WidthOne,
    Packed,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LegacyRound {
    /// The ordered lane identity the round was priced for, in admission order.
    pub lanes: Vec<CohortLane>,
    pub kind: LegacyKind,
    /// The original full-live round; absent only for [`LegacyKind::Dense`].
    pub plan: Option<crate::mtp_serve::RoundPlan>,
}

impl LegacyRound {
    /// Whether the carried round still addresses this boundary's live lanes in
    /// the same order and identity. A changed set takes the world fallback
    /// round (or fails closed before a rank-local substitute).
    pub(crate) fn matches(&self, live: &[Live]) -> bool {
        self.lanes.len() == live.len()
            && self.lanes.iter().zip(live).all(|(planned, lane)| {
                !lane.done
                    && lane.slot == planned.slot
                    && cohort_generation(lane) == planned.generation
                    && planned.speculable == lane.mtp.is_some()
            })
    }

    fn lane_meta(live: &[Live]) -> Vec<CohortLane> {
        live.iter()
            .map(|lane| CohortLane {
                slot: lane.slot,
                generation: cohort_generation(lane),
                speculable: lane.mtp.is_some(),
            })
            .collect()
    }
}

/// The first live-lane count at which a boundary runs the leader-priced
/// complete [`CohortPlan`] (`StepPlan::wide_round`). Below it the leader runs
/// the historical measured cohort-mask rule ([`Serving::cohort_step`]) and
/// carries its exact full-live `RoundPlan` in `StepPlan::legacy_round`; the
/// rule is not executed on a follower.
pub(crate) const COHORT_PLAN_MIN_LANES: usize = 8;

/// One launch in a wide boundary: a true dense cohort, or one speculative
/// round with the exact graph and lengths the leader priced.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CohortGroup {
    pub(crate) kind: CohortKind,
    /// Positions in [`CohortPlan::lanes`], ascending admission order.
    pub(crate) lanes: Vec<usize>,
    /// The exact executable round for a speculative group, with lengths
    /// indexed by this group's ascending lane positions. `None` only for
    /// [`CohortKind::Dense`].
    pub(crate) spec: Option<RoundPlan>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CohortKind {
    /// A real dense step; the executor demotes every sidecar in the group.
    Dense,
    /// A packed speculative round (`packed-speculative{B}x{W}`).
    Packed,
    /// The reference's `speculative{B}x1`: one token per lane, sidecars kept.
    WidthOne,
}

/// The lane identity a wide plan was priced for. A plan may only execute on
/// the same physical request rows and generations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CohortLane {
    pub(crate) slot: i64,
    pub(crate) generation: i64,
    pub(crate) speculable: bool,
}

/// The complete shape partition of one wide boundary, decided once by the
/// leader's world plan and executed verbatim by every rank.
///
/// Every live lane appears in exactly one group. A speculative group keeps its
/// sidecar; a dense group deliberately demotes the sidecars it names and is
/// executed only by the true dense path. The executor never re-prices the
/// selected graph: [`Self::matches`] only proves the carried plan is still
/// legal for the post-retirement lane set, ceiling and shape.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CohortPlan {
    pub(crate) lanes: Vec<CohortLane>,
    /// Execution order, as the pure planner emits it: dense groups first, then
    /// packed, then width-one.
    pub(crate) groups: Vec<CohortGroup>,
    /// True when the leader's pure planner priced this complete partition;
    /// false for the shared deterministic safety cover. The `< 8` legacy round
    /// is a separate `StepPlan::legacy_round`, never a `CohortPlan`. Only a
    /// priced plan that ran every group as carried is the wide dispatch the
    /// receipt names.
    pub(crate) priced: bool,
}

impl CohortPlan {
    /// Whether the carried plan is still the plan this boundary may execute.
    ///
    /// Checks the ordered lane identity (physical slot and request
    /// generation), that no lane finished, and every speculative group's graph
    /// and per-lane lengths against the **current** sidecar ceiling. A changed
    /// lane set, a spent budget/context slot or a different graph is a fresh
    /// decision's job: the executor never re-plans and never substitutes a
    /// width-one step for the selected shape.
    pub(crate) fn matches(&self, live: &[Live]) -> bool {
        if self.lanes.len() != live.len() || self.groups.is_empty() {
            return false;
        }
        for (planned, lane) in self.lanes.iter().zip(live) {
            if lane.done
                || lane.slot != planned.slot
                || cohort_generation(lane) != planned.generation
                || planned.speculable != lane.mtp.is_some()
            {
                return false;
            }
        }
        let mut seen = vec![false; live.len()];
        for group in &self.groups {
            if group.lanes.is_empty() {
                return false;
            }
            let mut previous = None;
            for &position in &group.lanes {
                if position >= live.len() || seen[position] {
                    return false;
                }
                if previous.is_some_and(|last| position <= last) {
                    return false;
                }
                previous = Some(position);
                seen[position] = true;
            }
            match (group.kind, group.spec.as_ref()) {
                (CohortKind::Dense, None) => {
                    // Dense steps one token per lane; the executor demotes any
                    // sidecar this group names, so a lane's arm is not re-read.
                }
                (CohortKind::Packed | CohortKind::WidthOne, Some(plan)) => {
                    if !cohort_spec_group_legal(group.kind, &group.lanes, plan, live) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        seen.iter().all(|covered| *covered)
    }
}

/// One lane's request generation. A speculative lane's sidecar carries the
/// generation its state row was written with; a dense lane's admission resume
/// carries the same value.
pub(crate) fn cohort_generation(lane: &Live) -> i64 {
    lane.mtp
        .as_ref()
        .map_or(lane.resume.generation, |sidecar| sidecar.lane.generation)
}

/// The executable identity of every live lane in admission order. A wide plan
/// and its dense fallback describe the same ordered rows.
pub(crate) fn cohort_lanes(live: &[Live]) -> Vec<CohortLane> {
    live.iter()
        .map(|lane| CohortLane {
            slot: lane.slot,
            generation: cohort_generation(lane),
            speculable: lane.mtp.is_some(),
        })
        .collect()
}

/// Whether one speculative group's carried round still fits the current lane
/// state. `live` is the whole wave; `lanes` are positions in it.
fn cohort_spec_group_legal(
    kind: CohortKind,
    lanes: &[usize],
    plan: &RoundPlan,
    live: &[Live],
) -> bool {
    let graph = plan.named.graph;
    let kind_ok = match kind {
        CohortKind::WidthOne => graph.width == 1 && graph.batch >= lanes.len(),
        CohortKind::Packed => graph.width > 1 && graph.batch >= lanes.len(),
        CohortKind::Dense => false,
    };
    if !kind_ok || plan.lengths.len() != lanes.len() || plan.submitted.len() != lanes.len() {
        return false;
    }
    for (row, submitted) in plan.submitted.iter().enumerate() {
        if *submitted != row {
            return false;
        }
    }
    let mut total = 0usize;
    for (row, &position) in lanes.iter().enumerate() {
        let Some(length) = plan.lengths[row] else {
            return false;
        };
        let Some(lane) = live.get(position) else {
            return false;
        };
        let Some(sidecar) = lane.mtp.as_ref() else {
            return false;
        };
        if length == 0 || length > graph.lane_limit() {
            return false;
        }
        let ceiling = ember_core::mtp::lane_ceiling(&sidecar.lane, &sidecar.limits, &graph);
        if length > ceiling {
            return false;
        }
        if sidecar.width_one() && (length != 1 || graph.width != 1) {
            return false;
        }
        if kind == CohortKind::WidthOne && length != 1 {
            return false;
        }
        total = match total.checked_add(length) {
            Some(total) => total,
            None => return false,
        };
    }
    total == plan.total_rows && (plan.named.device_prefix || total <= graph.packed)
}

/// The per-lane ceiling the pure planner prices from: the lane's legal
/// transition before any shape's width/packed cap is applied.
pub(crate) fn cohort_lane_ceiling(lane: &Live, policy: &VerificationPolicy) -> usize {
    let Some(sidecar) = lane.mtp.as_ref() else {
        // A dense lane only has to carry one target token; the dense group is
        // never a speculative prefix.
        return usize::from(!lane.done);
    };
    let remaining = sidecar.lane.remaining(&sidecar.limits);
    let by_context = sidecar
        .limits
        .context_tokens
        .saturating_sub(sidecar.lane.consumed);
    let ceiling = remaining
        .min(by_context)
        .min(policy.draft_tokens.saturating_add(1));
    if sidecar.width_one() {
        ceiling.min(1)
    } else {
        ceiling
    }
}

/// The largest width-one cohort `remaining` lanes can stage, and its graph.
///
/// The deterministic fallback keeps every speculative sidecar current by
/// running the reference's `speculative{B}x1`; a package with no width-one
/// graph (or no width-one cohort that fits `remaining` or the verification
/// budget) has no such cover.
fn width_one_chunk(
    catalog: &SpeculativeCatalog,
    remaining: usize,
    max_verification_tokens: usize,
) -> Option<(usize, NamedSpecGraph)> {
    catalog
        .graphs
        .iter()
        .filter(|named| named.graph.width == 1)
        .filter(|named| {
            max_verification_tokens == 0 || named.graph.packed <= max_verification_tokens
        })
        .map(|named| {
            let packed = if named.device_prefix {
                usize::MAX
            } else {
                named.graph.packed
            };
            (named.graph.batch.min(packed).min(remaining), named)
        })
        .filter(|(take, _)| *take > 0)
        .max_by_key(|(take, named)| (*take, usize::MAX - named.graph.batch))
        .map(|(take, named)| (take, named.clone()))
}

/// Put one cohort group's lanes back into their wave slots after a failed
/// group, so the wave abort can answer every client.
fn restore_cohort_group(
    slots: &mut [Option<Live>],
    indices: &[usize],
    keys: &[i64],
    lanes: Vec<Live>,
) {
    for lane in lanes {
        let at = keys
            .iter()
            .position(|&slot| slot == lane.slot)
            .filter(|&at| slots[indices[at]].is_none())
            .or_else(|| indices.iter().position(|&index| slots[index].is_none()));
        if let Some(at) = at {
            slots[indices[at]] = Some(lane);
        }
    }
}

/// Demote exactly the lanes a priced dense group names, then run the true
/// dense path.
///
/// [`demote_dense_wave`] deliberately leaves a **lone** sidecar lane on its
/// speculative arm (the one-lane C1 arm). This executor is the other case: the
/// world priced that lane dense, so its sidecar must go before the dense
/// commits advance `steps`; leaving it would let a later round restore state
/// from before the dense tokens. The group's size is not always ≥ 2 (a dense
/// complement can be one measured lane), so the single-lane transition is
/// spelled out here.
pub(super) fn demote_cohort_dense(lanes: &mut [Live]) {
    if let [lane] = lanes {
        if lane.mtp.is_some() {
            let committed = super::lane_committed_tokens(lane);
            lane.mtp = None;
            lane.steps = u32::try_from(committed).unwrap_or(u32::MAX);
        }
        return;
    }
    super::demote_dense_wave(lanes);
}

impl Serving {
    /// Fetch the Engram rows the previous launch asked for before a speculative
    /// round. Unlike the diagnostic `serve_ple`, MTP needs the handshake: the
    /// captured operation reads `width` rows per lane from these planes.
    pub(crate) fn mtp_fetch_ple(&mut self, width: usize) -> Result<()> {
        self.resolve_ple();
        let Some(table) = self.ple.as_mut() else {
            return Ok(());
        };
        let rows = crate::session::serve_ple_rows(&mut self.s, table, width)
            .context("fetching speculative Engram rows")?;
        if std::env::var("EMBER_TRACE_PLE").is_ok() {
            serve_out!("[    OK    ] Ple.     MTP fetched {rows} row(s) for width {width}");
        }
        Ok(())
    }

    /// Resolve the package's host-served Engram table once, if it has one.
    pub(super) fn resolve_ple(&mut self) {
        if self.ple.is_none() {
            // Payload-2 packages carry no self-describing tail: the package's own
            // metadata path decides which format the manifest is in.
            self.ple = self
                .s
                .pkg
                .metadata_of(&self.s.man_raw)
                .ok()
                .and_then(|m| ember_core::PleTable::from_metadata(&m).ok());
        }
    }

    /// The refusal an MTP rung's own completion row carries, or `None` when the
    /// row is usable or the rung is not a state transfer.
    ///
    /// This is the dense `state_transfer_facts`/`state_transfer_refusal` pair
    ///  applied to **every** MTP rung, not only the admission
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
    /// against lane 0's record. A copy the request would refuse is copied
    /// again first ([`settle_state_transfer_row`]).
    pub(crate) fn mtp_state_transfer_refusal(
        &self,
        state: &MtpPrefillState,
        k: usize,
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
        // `helios/src/scheduler.rs:2381-2397` compares the row against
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
        let read = || {
            self.mtp_rung_header(state.slot, k, report, kind, facts)
                .with_context(|| {
                    format!("the {} MTP completion row could not be read", report.graph)
                })
        };
        let row = settle_state_transfer_row(kind, &state.resume, facts, read()?, read)?;
        Ok(self.mtp_state_transfer_row(&state.resume, report, kind, &row, generated))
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
    pub(crate) fn mtp_rung_header(
        &self,
        slot: i64,
        k: usize,
        report: &crate::contract_stage::Report,
        kind: u64,
        facts: ember_core::completion::StateTransferFacts,
    ) -> Result<ember_core::completion::RecordHeader> {
        #[cfg(test)]
        if let Some(script) = self.scripted.as_ref() {
            let row = script
                .prefill_rows
                .iter()
                .find(|(launch, row_slot, _)| *launch == k && *row_slot == slot)
                .map(|(_, _, row)| crate::serve::sim4::maybe_refused_row(kind, *row))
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
            return Ok(row);
        }
        #[cfg(not(test))]
        let _ = (k, kind, facts);
        crate::session::read_record_header_at(&self.s, report.frame, slot)
    }

    /// The refusal decision for one MTP state-transfer row, given the launch's
    /// graph kind (the caller has already established that the rung carries a
    /// state row).
    ///
    /// Split from the device read so the scripted MTP replay exercises the same
    /// predicate without a frame.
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

    /// Run the publisher's prefill ladder for one MTP lane up to its admission
    /// record, without launching a speculative round.
    ///
    /// `window` is the lane's already-validated page window; `slot` is the
    /// request row this lane stages (its completion row), and `state_slot` is
    /// the physical state row. The returned launch count is the prefill prefix
    /// of the request's submission sequence. No token is published to a sink:
    /// the caller either runs the single-request round loop (`run_mtp`) or
    /// stores the lane as a batch sidecar.
    ///
    /// `bypass_cache` is the request-level cache bypass: a refused restore that
    /// re-plans as a full prefill must stage no store-boundary snapshot either.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mtp_prefill_lane(
        &mut self,
        ids: &[u32],
        budget: u32,
        resume: crate::contract_stage::Resume,
        window: &[i32],
        slot: i64,
        state_slot: i64,
        execution_rows: u64,
        sampling: &ember_core::stage::Sampling,
        policy: EosPolicy,
        host_stop: bool,
        store_boundary: usize,
        bypass_cache: bool,
        session_boundary: usize,
        mut prof: Option<&mut crate::profile::Profile>,
    ) -> Result<MtpPrefill> {
        let t_stage = std::time::Instant::now();
        let mut state = self.stage_mtp_lane(
            ids,
            budget,
            resume,
            window,
            slot,
            state_slot,
            execution_rows,
            sampling,
            policy,
            host_stop,
            store_boundary,
            0,
        )?;
        if let Some(profile) = prof.as_deref_mut() {
            profile.add("mtp_prefill_stage", t_stage.elapsed().as_micros() as u64);
        }
        // Admission: arm window 0 before the ladder's `init`/`restore` rung,
        // the same arm `prefill_begin` takes for the dense and batch MTP
        // ladders. This single-request path drains the ladder in this call, so
        // the staged frame is the immediately next Engram launch.
        self.prefetch_first_engram_rung(
            ids,
            &state.reports,
            state.whole_ladder,
            &mut state.prearmed,
        )?;
        while state.next < state.reports.len() {
            self.mtp_prefill_launch(&mut state, ids, prof.as_deref_mut())?;
            let Some(refusal) = state.refusal.take() else {
                continue;
            };
            state = self.mtp_refuse_single_transfer(
                &state,
                refusal,
                ids,
                budget,
                window,
                slot,
                state_slot,
                execution_rows,
                sampling,
                policy,
                host_stop,
                bypass_cache,
                session_boundary,
            )?;
        }
        self.finish_mtp_lane(&state)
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
                let store_boundary =
                    self.mtp_request_store_boundary(ids.len(), session_boundary, 0, bypass_cache);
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

    /// Stage an MTP publisher ladder without launching it.
    ///
    /// The caller either drains it immediately (`mtp_prefill_lane`, the wave
    /// and single-request paths) or stores it on a joining lane for the step
    /// plan (`prepare_mtp_lane`). Staging is host-only: no device write and no
    /// launch happens here.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_mtp_lane(
        &mut self,
        ids: &[u32],
        budget: u32,
        resume: crate::contract_stage::Resume,
        window: &[i32],
        slot: i64,
        state_slot: i64,
        execution_rows: u64,
        sampling: &ember_core::stage::Sampling,
        policy: EosPolicy,
        host_stop: bool,
        store_boundary: usize,
        cohort: usize,
    ) -> Result<MtpPrefillState> {
        // A hit starts from the restore rung; a fresh request that may store a
        // prefix uses the same ladder with init and a snapshot at the page
        // boundary the finalizer will advertise. A fresh request that cannot
        // store launches no snapshot: nothing could restore the row it writes
        // (`contract_stage::mtp_prefill_ladder`).
        let (names, windows) = crate::contract_stage::mtp_prefill_ladder(
            &self.contracts,
            ids.len(),
            budget,
            resume.prefix_len,
            store_boundary,
            self.prefill_split,
        )?;
        // The publisher's own prefill expects the request's page table row to
        // exist before the first launch. The single-request path writes the
        // whole table from row 0; a batch lane writes only its own row. A CPU
        // replay has no session, so it stages the frame without the device
        // write (the page ids are the same list the replay asserts on).
        #[cfg(not(test))]
        crate::session::write_page_table_row(&mut self.s, slot.max(0) as usize, window)?;
        #[cfg(test)]
        if self.scripted.is_none() {
            crate::session::write_page_table_row(&mut self.s, slot.max(0) as usize, window)?;
        }
        let refs: Vec<&str> = names.iter().map(|name| name.as_str()).collect();
        let (frame, reports) = crate::contract_stage::ladder(
            &self.contracts,
            self.load_plan(),
            &refs,
            ids,
            Some(resume),
            budget,
            sampling,
            &[],
            &windows,
            crate::contract_stage::Placement {
                slot,
                state_slot,
                execution_rows: execution_rows.max(1),
                page_base: resume.page_base,
                pages: window.to_vec(),
                backed_pages: self.backed_pages(),
                // An MTP lane is text-only: logprobs and grammar are refused
                // before admission and a media request is deferred off the
                // batch path. Stage the same "no feature slot" values the
                // dense batch prefill uses, never slot 0.
                feature_slot: -1,
                audio_feature_slot: -1,
                // The admission launch writes the request state every
                // speculative round reads. The official `ignore_eos` spelling
                // is `admission_eos_count = 0`; `min_tokens` has no device
                // control, so it takes the same count and the host enforces the
                // window at the completion record.
                eos_count: (policy.ignore_eos || policy.min_tokens > 0).then_some(0),
            },
        )?;
        // The fitted report list is authoritative: `fit_prefill_windows` can
        // split a window the named graph cannot hold, so the last suffix
        // prefill may be a report the name list does not enumerate. Use the
        // reports, not `names`, for both the admission read and the plan's
        // launch count.
        let last_prefill = reports
            .iter()
            .rposition(|report| report.graph.starts_with("prefill"))
            .ok_or_else(|| anyhow::anyhow!("the MTP prefill ladder has no prefill launch"))?;
        // The compact Engram rows each report's launch stages. The plan takes
        // this count as part of the world-agreed MTP state; computing it once
        // at staging keeps a snapshot rung from reporting a count it does not
        // consume.
        let mut engram_rows = Vec::with_capacity(reports.len());
        for report in &reports {
            // A CPU replay has no session to ask which graphs consume Engram;
            // its synthetic admission carries no device rows.
            #[cfg(test)]
            let consuming = self.scripted.is_none()
                && self.engram_full()
                && self.engram_consumes(&report.graph);
            #[cfg(not(test))]
            let consuming = self.engram_full() && self.engram_consumes(&report.graph);
            engram_rows.push(if consuming {
                self.engram_rows_for(&report.graph)?
            } else {
                0
            });
        }
        Ok(MtpPrefillState {
            frame,
            reports,
            next: 0,
            last_prefill,
            resume,
            slot,
            state_slot,
            execution_rows: execution_rows.max(1),
            prompt_len: ids.len(),
            budget,
            eos: policy,
            host_stop,
            cache_boundary: resume.prefix_len,
            admission: None,
            first_token: -1,
            engram_rows,
            prearmed: None,
            whole_ladder: true,
            cohort,
            hit_refused: false,
            refusal: None,
        })
    }

    /// Launch exactly one staged MTP rung and read its admission record when it
    /// is the last suffix prefill.
    pub(crate) fn mtp_prefill_launch(
        &mut self,
        state: &mut MtpPrefillState,
        ids: &[u32],
        mut prof: Option<&mut crate::profile::Profile>,
    ) -> Result<()> {
        // The tail syncs the stream: the whole rung is host work between two
        // decode rounds, and the round trace charges it to the gap.
        let launch_began = std::time::Instant::now();
        let k = state.next;
        let Some(report) = state.reports.get(k) else {
            return Ok(());
        };
        let graph = report.graph.clone();
        let sequence = report.sequence;
        let boundary = report.boundary;
        let prompt_start = report.prompt_start;
        let prompt_end = report.prompt_end;
        let pref_stage = std::env::var("EMBER_PROFILE_PREFILL")
            .is_ok()
            .then(std::time::Instant::now);
        let t_stage = std::time::Instant::now();
        let pref_frame = pref_stage.map(|_| std::time::Instant::now());
        let block = state.frame.block(k);
        let frame_us = pref_frame.map_or(0, |t| t.elapsed().as_micros() as u64);
        let pref_copy = pref_stage.map(|_| std::time::Instant::now());
        for write in block {
            let va = staging_va(write, &self.s.plan, &self.s.dir)?;
            let data = write.data.clone().unwrap_or_else(|| vec![0u8; write.len]);
            self.s
                .cuda
                .copy_htod(va, &data)
                .with_context(|| format!("MTP prefill staging {} at {va:#x}", write.buffer))?;
        }
        let copy_us = pref_copy.map_or(0, |t| t.elapsed().as_micros() as u64);
        if matches!(
            graph.as_str(),
            graph if graph.starts_with("init")
                || graph.starts_with("restore")
                || graph.starts_with("snapshot")
        ) {
            stage_state_words(&mut self.s, &graph, state.slot)?;
        }
        crate::session::apply_state_writes(&mut self.s)?;
        if let Some(boundary) = boundary {
            state.cache_boundary = state.cache_boundary.max(boundary);
        }
        if let Some(profile) = prof.as_deref_mut() {
            profile.add("mtp_prefill_stage", t_stage.elapsed().as_micros() as u64);
        }
        // MTP prefill is text-only (media is deferred off the batch path), so
        // it takes the same lane-kernel rule as the single and dense batch
        // prefill paths. Reuse the shared predicate rather than keeping a
        // second copy of the selection condition.
        let lane = lane_prefill_selected(self.lane_attn_available, self.prefill_attn, true, &graph);
        let pref_build = pref_stage.map(|_| std::time::Instant::now());
        let exec = self.ensure_built(&graph, lane, None, None)?;
        let build_us = pref_build.map_or(0, |t| t.elapsed().as_micros() as u64);
        let tokens = state.engram_rows.get(k).copied().unwrap_or(0);
        let (engram_tokens, engram_live) = if tokens > 0 {
            let live = if prompt_end > prompt_start {
                prompt_end.saturating_sub(prompt_start).min(tokens)
            } else {
                tokens
            };
            (tokens, live)
        } else {
            (0, 0)
        };
        // `EMBER_PROFILE_PREFILL` borrows the step timeline's event pair for
        // this launch exactly as the dense ladder does: `Serving::launch`
        // records `begin` after the rank gate releases and `end` behind the
        // graph. A pair that cannot be created leaves the rung unobserved,
        // not failed.
        let pref_exec = pref_stage.map(|_| std::time::Instant::now());
        let pref_events = pref_exec.and_then(|_| {
            let begin = DenseEvent::new(self.s.cuda.clone()).ok()?;
            let end = DenseEvent::new(self.s.cuda.clone()).ok()?;
            self.timeline_events_ok.set(false);
            self.timeline_gate_ns.set(0);
            self.timeline_launch
                .set(Some((begin.handle(), end.handle())));
            Some((begin, end))
        });
        let _ticket = {
            // A lookahead armed this rung's frame while the previous rung ran.
            // It must name the same graph and sequence; a miss is a staging
            // bug and would otherwise launch a graph against another rung's
            // rows. A rung that stages no rows leaves an admission arm for the
            // first consuming rung it names.
            let prearmed = Self::take_prearmed_engram(
                &mut state.prearmed,
                engram_tokens > 0,
                &graph,
                sequence,
            );
            match prearmed {
                Some(prearmed) => self.launch_with_engram_prearmed(exec, &graph, prearmed)?,
                None => {
                    self.launch_with_engram(exec, &graph, sequence, engram_tokens, engram_live)?
                }
            }
        };
        self.timeline_launch.set(None);
        let gate_us = pref_events
            .as_ref()
            .map_or(0, |_| self.timeline_gate_ns.get() / 1_000);
        let pref_events = pref_events.filter(|_| self.timeline_events_ok.get());
        let launch_us = pref_exec.map_or(0, |t| t.elapsed().as_micros() as u64);
        // Only a launch that armed its own ticket may arm or finish one:
        // `finish` pops the oldest ticket, so a rung with no ticket of its own
        // must leave the FIFO head for the consuming rung that owns it (an
        // admission arm for window 0 is already there). Build the next rung's
        // executable and hash and stage its Engram rows while this launch
        // executes, instead of paying both on the next rung's critical path.
        let current_armed = _ticket.is_some();
        let next_rung = state.reports.get(k + 1).map(|next| {
            (
                next.graph.clone(),
                next.sequence,
                next.prompt_start,
                next.prompt_end,
            )
        });
        let mut sync_start = None;
        let mut engram_start = None;
        run_prefill_tail(
            self,
            |s| {
                let Some((graph, sequence, start, end)) = next_rung.as_ref() else {
                    return Ok(());
                };
                let next_lane =
                    lane_prefill_selected(s.lane_attn_available, s.prefill_attn, true, graph);
                s.ensure_built(graph, next_lane, None, None)?;
                if current_armed {
                    // The lookahead chooses its form from `whole_ladder`: a
                    // whole ladder queues the next rung's HtoD early, a
                    // chunk-stepped join gathers into the host buffer.
                    s.prefetch_prefill_lookahead(
                        ids,
                        graph,
                        *sequence,
                        *start,
                        *end,
                        state.whole_ladder,
                        &mut state.prearmed,
                    )?;
                }
                Ok(())
            },
            |s| {
                sync_start = std::env::var("EMBER_PROFILE_PREFILL")
                    .is_ok()
                    .then(std::time::Instant::now);
                s.s.cuda.stream_sync(s.stream)
            },
            |s| {
                if !current_armed {
                    return Ok(());
                }
                engram_start = std::env::var("EMBER_PROFILE_PREFILL")
                    .is_ok()
                    .then(std::time::Instant::now);
                s.finish_engram_delivery()
            },
        )?;
        self.note_gap_prefill(
            state.slot,
            crate::serve::round_trace::micros(launch_began, std::time::Instant::now()),
        );
        let sync_us = sync_start.map_or(0, |t: std::time::Instant| t.elapsed().as_micros() as u64);
        let engram_us =
            engram_start.map_or(0, |t: std::time::Instant| t.elapsed().as_micros() as u64);
        let exec_us = launch_us + sync_us;
        // The stream sync above completed both events. -1 is "not observed".
        let gpu_us = pref_events
            .and_then(|(begin, end)| end.elapsed_since(&begin))
            .map_or(-1, |ns| (ns / 1_000) as i64);
        if let Some(profile) = prof {
            profile.add("mtp_prefill_sync", sync_us);
            profile.add("mtp_prefill_engram", engram_us);
        }
        // The dense ladder's profile line, for the publisher ladder: one line
        // per launched rung with the same fields and the token window the rung
        // covers. `frame_us` is the frame block; `copy_us` is the HtoD loop;
        // `engram_us` is the `finish_engram_delivery` call, exactly as dense.
        if let Some(start) = pref_stage {
            serve_out!(
                "[ prefill ] lane={} graph={graph} stage_us={} frame_us={frame_us} \
                     copy_us={copy_us} build_us={build_us} exec_us={exec_us} engram_us={engram_us} \
                     gate_us={gate_us} gpu_us={gpu_us} prompt_start={prompt_start} \
                     prompt_end={prompt_end}",
                state.slot,
                start.elapsed().as_micros(),
            );
        }
        state.next += 1;
        // Every init/restore/snapshot rung publishes a row this request must
        // own. A refusal stops the ladder before the next launch reads the
        // state it wrote; the caller applies the dense refusal rule.
        if let Some((kind, refusal)) = self.mtp_state_transfer_refusal(state, k)? {
            state.refusal = Some(MtpStateRefusal {
                kind,
                refusal,
                graph: graph.clone(),
            });
            crate::serve_log::trace_mtp_prefill(state.slot, state.next, state.reports.len(), None);
            return Ok(());
        }
        if k == state.last_prefill {
            // The row is read from the frame this rung staged; a copy the
            // admission would refuse is copied again before it is decided.
            let record = crate::session::read_admission_record(
                &self.s,
                state.reports[k].frame,
                state.slot,
                state.resume.generation,
                state.prompt_len,
            )?;
            // ABI-4 field 4 is the sampled admission token. The pending slot
            // can hold a stale positive word from an earlier use of the row;
            // the dense path guards against exactly that, and an MTP lane must
            // not publish the stale id as content.
            state.first_token = record.sampled;
            if state.first_token < 0 {
                state.first_token = crate::session::read_pending(&self.s, state.slot);
            }
            state.admission = Some(record);
        }
        // One line per launch, not one line for the whole ladder: a continuous
        // join advances exactly one rung per boundary, so a trace between two
        // `[ batch ] cohort` lines shows one launch at a time. The last suffix
        // prefill carries the admission record the acceptance parser reads.
        crate::serve_log::trace_mtp_prefill(
            state.slot,
            state.next,
            state.reports.len(),
            if k == state.last_prefill {
                state.admission.as_ref()
            } else {
                None
            },
        );
        Ok(())
    }

    /// Turn a completed staged ladder into the lane sidecar.
    pub(crate) fn finish_mtp_lane(&self, state: &MtpPrefillState) -> Result<MtpPrefill> {
        let admission = state
            .admission
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("MTP admission record was never published"))?;
        let first_token = if state.first_token >= 0 {
            state.first_token
        } else {
            admission.sampled
        };
        let first_token = u32::try_from(first_token)
            .map_err(|_| anyhow::anyhow!("MTP admission published no token"))?;
        let vocab = u32::try_from(self.contracts.model.vocabulary).unwrap_or(u32::MAX);
        let backed_tokens = self
            .backed
            .map(|backed| backed.pages.saturating_mul(self.page_tokens as u64))
            .unwrap_or(self.max_tokens)
            .min(self.max_tokens) as usize;
        let lane = crate::mtp_serve::ServingLane::from_admission_record(
            admission,
            state.resume.generation,
            state.prompt_len,
            first_token,
            state.budget as usize,
            backed_tokens.max(state.prompt_len + 1),
            self.eos.clone(),
            state.eos,
            vocab,
            state.host_stop,
            false,
        )
        .context("admitting the MTP lane")?;
        Ok(MtpPrefill {
            lane,
            launches: state.reports.len(),
            cache_boundary: state.cache_boundary,
            resume: state.resume,
            hit_refused: state.hit_refused,
        })
    }

    /// Launch one rung of a joining lane's staged MTP ladder and install the
    /// sidecar when it was the last.
    pub(crate) fn mtp_prefill_step(&mut self, live: &mut Live) -> Result<()> {
        let Some(mut state) = live.mtp_prefill.take() else {
            return Ok(());
        };
        // A CPU replay has no device or package frame to stage. The boundary
        // still advances exactly one rung per call, which is the plan-owned
        // chunking the four-rank test observes; the synthetic admission is the
        // record the real last suffix prefill would publish.
        #[cfg(test)]
        if self.scripted.is_some() {
            let k = state.next;
            // The replay takes the same decision the device path takes, from
            // the same slot-aware row read: the script supplies the rows and
            // `mtp_rung_header` names this ladder's own slot, so a replay pins
            // the slot the launch was staged for.
            if let Some((kind, refusal)) = self.mtp_state_transfer_refusal(&state, k)? {
                state.refusal = Some(MtpStateRefusal {
                    kind,
                    refusal,
                    graph: state.reports[k].graph.clone(),
                });
            }
            state.next += 1;
            if let Some(refusal) = state.refusal.take() {
                let report = &state.reports[k];
                // A refused checkpoint must not survive as the ladder's
                // advertised boundary: `install_mtp_prefill` copies
                // `state.cache_boundary` into the lane.
                if refusal.kind == crate::contract_stage::kind::SNAPSHOT {
                    state.cache_boundary = 0;
                }
                let decision = self.apply_state_transfer_decision(
                    live,
                    state.cohort,
                    report,
                    refusal.kind,
                    Some(refusal.refusal),
                )?;
                match decision {
                    TransferDecision::Stop => return Ok(()),
                    TransferDecision::Continue => {
                        if state.next >= state.reports.len() {
                            return Ok(());
                        }
                    }
                }
            }
            let finished = state.next >= state.reports.len();
            if finished {
                // The replay tokenizer owns this id, so the admission token
                // streams through the real delta path like a package's would.
                let first = (0u32..1_024)
                    .find(|id| self.tokenizer.token_bytes(*id).is_some())
                    .unwrap_or(0) as i64;
                let mut tokens = [-1i64; 8];
                tokens[0] = first;
                state.first_token = first;
                state.admission = Some(ember_core::mtp::Record {
                    generation: state.resume.generation,
                    sequence: 7,
                    consumed: state.prompt_len as i64,
                    generated: 1,
                    sampled: first,
                    status: 1,
                    error: 0,
                    emitted: 1,
                    offered: 0,
                    accepted: 0,
                    copy_mask: 0,
                    draft_cursor: -1,
                    width: 1,
                    tokens,
                });
            }
            crate::serve_log::trace_mtp_prefill(
                state.slot,
                state.next,
                state.reports.len(),
                if state.next == state.last_prefill + 1 {
                    state.admission.as_ref()
                } else {
                    None
                },
            );
            if !finished {
                live.mtp_prefill = Some(state);
                return Ok(());
            }
            return self.install_mtp_prefill(live, &state);
        }
        while state.next < state.reports.len() {
            self.mtp_prefill_launch(&mut state, &live.ids, None)?;
            if let Some(refusal) = state.refusal.take() {
                // The launched rung is the state transfer the row belongs to.
                let report = &state.reports[state.next - 1];
                if refusal.kind == crate::contract_stage::kind::SNAPSHOT {
                    state.cache_boundary = 0;
                }
                let decision = self.apply_state_transfer_decision(
                    live,
                    state.cohort,
                    report,
                    refusal.kind,
                    Some(refusal.refusal),
                )?;
                match decision {
                    // A re-plan already replaced `live.mtp_prefill`; an ended
                    // or retired lane must not install the refused ladder.
                    TransferDecision::Stop => return Ok(()),
                    TransferDecision::Continue => {
                        if state.next >= state.reports.len() {
                            return Ok(());
                        }
                    }
                }
            }
            if state.next < state.reports.len() {
                live.mtp_prefill = Some(state);
                return Ok(());
            }
        }
        self.install_mtp_prefill(live, &state)
    }

    /// Install a completed MTP prefill as the lane's sidecar and publish its
    /// admission token.
    pub(crate) fn install_mtp_prefill(
        &mut self,
        live: &mut Live,
        state: &MtpPrefillState,
    ) -> Result<()> {
        let prefill = self.finish_mtp_lane(state)?;
        let lane = prefill.lane;
        // The publisher prefill completed: one more epoch for the boundary.
        self.note_plan_progress();
        live.out = lane.lane.text.clone();
        live.pending = lane.lane.pending.map(i64::from).unwrap_or(-1);
        live.generated = lane.lane.generated;
        live.stopped = mtp_end_is_stop(lane.lane.end);
        live.done = lane.lane.end.is_some();
        live.cache_boundary = prefill.cache_boundary;
        // The plan must see how many rungs this ladder launched. A demotion is
        // possible only while this count is zero; a launched rung is the typed
        // prefix failure.
        live.mtp_launches = prefill.launches;
        live.mtp = Some(lane);
        live.mtp_prefill = None;
        live.state_arm = StateArm::Speculative;
        // The admission token is the lane's first visible content; take the
        // clock here as the dense prefill commit does, so a speculative lane
        // reports a ttft measured at publication rather than at `finish_lane`.
        live.timing.note(live.out.len(), std::time::Instant::now());
        // The admission token is content: publish it under the same stop
        // holdback the round loop uses, so a stream that starts inside a stop
        // string does not leak it before the next round proves the match.
        if !live.out.is_empty() {
            if let Err(e) = stream_mtp_delta(live, &self.tokenizer) {
                if !cancel_gone_lane(live, &e, &mut self.metrics) {
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    /// One honest MTP request: the publisher's prefill establishes the
    /// admission token, then every round is a validated ABI-4 transaction.
    /// Only `Publish.published` tokens ever reach the sink.
    ///
    /// `test` carries the request's switches: a cache bypass zeroes the
    /// prefill's store boundary, so the speculative ladder is the cacheless one.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_mtp(
        &mut self,
        ids: &[u32],
        budget: i64,
        policy: EosPolicy,
        sampling: &ember_core::stage::Sampling,
        resume: crate::contract_stage::Resume,
        pooled_pages: &[i32],
        session_boundary: usize,
        host_stop: bool,
        test: TestControls,
        mut on_token: impl FnMut(&[u32]) -> Result<()>,
        prof: &mut crate::profile::Profile,
    ) -> Result<(
        Vec<u32>,
        bool,
        usize,
        usize,
        crate::contract_stage::Resume,
        bool,
    )> {
        let budget = budget.max(1) as u32;
        if let Some(e) = context_refusal(
            ids.len(),
            budget as i64,
            self.context_limit_tokens(),
            self.page_tokens as u32,
            self.backed_pages(),
            0,
        ) {
            return Err(e);
        }
        let catalog = self
            .mtp_catalog
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("MTP was requested without an eligible catalog"))?
            .clone();
        let t_start = std::time::Instant::now();
        let window = crate::contract_stage::validated_page_window(
            self.page_tokens as u32,
            ids.len(),
            budget,
            resume.page_base,
            self.backed_pages(),
            pooled_pages,
        )?;
        self.strict_clear_window(&resume, &window)?;
        crate::session::write_page_table(&mut self.s, &window)?;
        let t_prefill = std::time::Instant::now();
        // A request-level cache bypass takes the cacheless ladder even when
        // the boot has both caches on: its speculative prefill stages no
        // store-boundary snapshot, and the finalizer suppresses any store it
        // could name anyway.
        let store_boundary = self.mtp_request_store_boundary(
            ids.len(),
            session_boundary,
            resume.prefix_len,
            test.bypasses_cache(),
        );
        let prefill = self.mtp_prefill_lane(
            ids,
            budget,
            resume,
            &window,
            0,
            1,
            catalog.execution_rows(),
            sampling,
            policy,
            host_stop,
            store_boundary,
            test.bypasses_cache(),
            session_boundary,
            Some(prof),
        )?;
        let prefill_launches = prefill.launches;
        let cache_boundary = prefill.cache_boundary;
        let effective_resume = prefill.resume;
        let hit_refused = prefill.hit_refused;
        let mut lane = prefill.lane;
        let mut stopped = lane.lane.end == Some(ember_core::mtp::End::Stop);
        if !lane.lane.text.is_empty() {
            on_token(&lane.lane.text)?;
        }
        let mut seq = prefill_launches as i64;
        let mut rounds = 0usize;
        let mut decode_seconds = 0.0f64;
        // The round's frame is mostly constant control inputs. This request
        // keeps the bytes it last wrote so only a changed write is copied; the
        // report is per request, so no other lane's image can leak in.
        let mut round_stager = crate::mtp_batch::RoundStager::new();
        // One locked staging arena per request: the round's frame and Engram
        // bytes are copied into it so every HtoD is a real asynchronous copy
        // from pinned memory. `None` falls back to pageable copies rather than
        // refusing the request.
        let mut upload_arena = crate::session::RoundUploadArena::new(128 << 10).ok();
        // One zero fill, grown to the widest zero write and reused every
        // round, instead of a fresh `Vec` per empty write.
        let mut zero_buf: Vec<u8> = Vec::new();
        // Per-round width evidence: (reserved length, offered, emitted,
        // accepted). Printed once per request under `EMBER_TRACE_TOKENS`.
        let mut widths: std::collections::BTreeMap<(usize, usize, usize, usize), usize> =
            std::collections::BTreeMap::new();
        let mut planned_short = 0usize;
        let mut offered_short = 0usize;
        let max_width = catalog.max_drafts().saturating_add(1);
        while lane.lane.end.is_none() && lane.lane.generated < budget as usize {
            rounds += 1;
            if rounds > budget as usize + 1 {
                anyhow::bail!("MTP made no publishable progress for {rounds} rounds");
            }
            let round_began = std::time::Instant::now();
            let builds_before = self.graph_builds;
            let t_plan = std::time::Instant::now();
            lane.seed_forecast(&self.mtp_forecast_prior, lane.lane.generated as u32);
            let plan = catalog
                .plan_with_costs(
                    std::slice::from_ref(&lane),
                    &self.mtp_policy,
                    &self.mtp_round_costs,
                )
                .context("planning an MTP round")?;
            let plan_us = u64::try_from(t_plan.elapsed().as_micros()).unwrap_or(u64::MAX);
            let length = plan.lengths[0]
                .ok_or_else(|| anyhow::anyhow!("the live MTP lane planned no inputs"))?;
            let execution_rows = catalog.execution_rows_for(&plan.named);
            // The single MTP path always uses serving slot 0.
            let state_slot = crate::contract_stage::speculative_state_slot(0, execution_rows);
            plan.named.apply_commit_lag(&mut lane.limits);
            // A speculative launch's compact Engram position 0 is its pending
            // token, not the request window's first token. Its draft positions
            // are generated inside the captured program, so the host can only
            // stage the pending row; the draft rows are the reference
            // mailbox's work. The tail
            // is built from the three committed predecessors and the pending
            // token, never by concatenating the prompt and answer.
            let t_stage = std::time::Instant::now();
            round_stager.begin_round();
            let engram_us = 0u64;
            let t_ple = std::time::Instant::now();
            self.mtp_fetch_ple(plan.ple_rows().max(1))?;
            let ple_us = u64::try_from(t_ple.elapsed().as_micros()).unwrap_or(u64::MAX);
            seq += 1;
            let t_frame = std::time::Instant::now();
            let staged = crate::contract_stage::speculative_round(
                &self.contracts,
                &self.s.plan,
                &plan.named.name,
                crate::contract_stage::SpecStageLane {
                    row: 0,
                    slot: 0,
                    state_slot,
                    generation: resume.generation,
                    consumed: lane.lane.consumed as i64,
                    length,
                    pending: lane.lane.pending.map(i64::from).unwrap_or(-1),
                    pages: &window,
                    seed: sampling.seed,
                    top_k: sampling.top_k,
                    eos_count: lane.device_eos_count(),
                },
                seq,
                budget,
                sampling,
                &self.eos,
                execution_rows,
            )?;
            let frame_us = u64::try_from(t_frame.elapsed().as_micros()).unwrap_or(u64::MAX);
            // Stage only what changed, then enqueue every copy from the locked
            // arena behind one launch sync. A write whose bytes are exactly
            // what this request staged in the previous round is already in the
            // device buffer and is not copied again.
            let writes = staged.0.block(0);
            let t_copy = std::time::Instant::now();
            let mut changed: Vec<(usize, u64, usize)> = Vec::with_capacity(writes.len());
            for (index, write) in writes.iter().enumerate() {
                let va = staging_va(write, &self.s.plan, &self.s.dir)?;
                let is_changed = match write.data.as_deref() {
                    Some(data) => round_stager.changed(va, data),
                    None => round_stager.changed_zero(va, write.len),
                };
                if is_changed {
                    changed.push((index, va, write.len));
                }
            }
            let copy_us = u64::try_from(t_copy.elapsed().as_micros()).unwrap_or(u64::MAX);
            round_stager.end_round();
            let t_upload = std::time::Instant::now();
            match upload_arena.as_mut() {
                Some(arena) => {
                    let total = changed.iter().map(|(_, _, len)| *len).sum::<usize>();
                    arena.begin_round(total)?;
                    let mut copies: Vec<(u64, usize, usize)> = Vec::with_capacity(changed.len());
                    for (index, va, len) in &changed {
                        let write = &writes[*index];
                        let data = match write.data.as_deref() {
                            Some(data) => data,
                            None => {
                                if zero_buf.len() < *len {
                                    zero_buf.resize(*len, 0);
                                }
                                &zero_buf[..*len]
                            }
                        };
                        copies.push((*va, arena.put(data)?, *len));
                    }
                    for (va, offset, len) in &copies {
                        self.s
                            .cuda
                            .copy_htod_async(self.stream, *va, arena.get(*offset, *len))
                            .with_context(|| format!("MTP round staging at {va:#x}"))?;
                    }
                }
                None => {
                    // The arena could not lock memory at boot; keep the
                    // pageable copies rather than refusing the request.
                    for (index, va, len) in &changed {
                        let write = &writes[*index];
                        let data = match write.data.as_deref() {
                            Some(data) => data,
                            None => {
                                if zero_buf.len() < *len {
                                    zero_buf.resize(*len, 0);
                                }
                                &zero_buf[..*len]
                            }
                        };
                        self.s
                            .cuda
                            .copy_htod_async(self.stream, *va, data)
                            .with_context(|| format!("MTP round staging at {va:#x}"))?;
                    }
                }
            }
            let upload_us = u64::try_from(t_upload.elapsed().as_micros()).unwrap_or(u64::MAX);
            let t_build = std::time::Instant::now();
            let exec = self.ensure_built(&plan.named.name, false, None, None)?;
            let build_us = u64::try_from(t_build.elapsed().as_micros()).unwrap_or(u64::MAX);
            let stage_us = u64::try_from(t_stage.elapsed().as_micros()).unwrap_or(u64::MAX);
            let t_launch = std::time::Instant::now();
            let engram_tokens = if self.engram_full() && self.engram_consumes(&plan.named.name) {
                plan.named.graph.packed
            } else {
                0
            };
            let _ticket =
                self.launch_with_engram(exec, &plan.named.name, seq, engram_tokens, engram_tokens)?;
            let waited = self.s.cuda.stream_sync(self.stream);
            self.finish_engram_after(waited)?;
            let round_elapsed = t_launch.elapsed();
            decode_seconds += round_elapsed.as_secs_f64();
            let sync_us = u64::try_from(round_elapsed.as_micros()).unwrap_or(u64::MAX);
            // Exactly one dump per speculative launch, on the same rule as
            // `stage_spec_wave`: the single-request runner is a speculative
            // launch too, so its committed rounds must appear in the gate's
            // top-1 pairing. Taken after this launch's sync and before the PLE
            // read-ahead can touch the plane; disabled costs a branch.
            if self.logits_dump.is_some() {
                self.dump_logits()?;
            }
            let t_read = std::time::Instant::now();
            let layout = crate::session::record_layout(&self.s.plan)
                .ok_or_else(|| anyhow::anyhow!("the package declares no completion table"))?;
            // A copy whose record fails its check, or is not a later
            // publication for this lane, is copied again before the commit
            // refuses it.
            let copy = || -> Result<_> {
                let frame = crate::session::record_frame(&self.s, &layout);
                let record = crate::session::read_completion_record_at(&self.s, Some(frame), 0);
                Ok((frame, record, crate::session::read_pending(&self.s, 0)))
            };
            let (generation, after) = (lane.lane.generation, lane.lane.last_sequence);
            let stale = |(_, record, _): &(usize, Result<ember_core::mtp::Record>, i64)| {
                usize::from(!record.as_ref().is_ok_and(|record| {
                    record.generation == generation
                        && after.is_none_or(|last| record.sequence > last)
                }))
            };
            let (frame, record, pending_word) =
                crate::session::settle_read("spec-single", copy()?, stale, copy)?;
            let record =
                record.with_context(|| format!("reading {} completion record", plan.named.name))?;
            let record_trace = std::env::var("EMBER_TRACE_TOKENS").is_ok();
            // The two optional frames are the same launch's sidecars, read from
            // the same frame the completion row came from. `proposal_confidence`
            // is the device's marginal draft confidence; the survival frame is
            // the validated cumulative surface (`transport.rs:775-786,970-1005`).
            let confidence = if plan.named.device_prefix && self.mtp_confidence {
                Some(crate::session::read_proposal_confidence(
                    &self.s,
                    frame,
                    0,
                    plan.named.graph.drafts,
                ))
            } else {
                None
            };
            let survival = if plan.named.graph.width > 1 {
                match crate::session::read_speculative_survival(&self.s, frame, 0) {
                    Ok(row) => Some(row),
                    Err(error) => {
                        if record_trace {
                            serve_out!(
                                "[mtp] survival unavailable round={rounds} graph={} error={error:#}; \
                                 learning offered/accepted",
                                plan.named.name
                            );
                        }
                        None
                    }
                }
            } else {
                None
            };
            let read_us = u64::try_from(t_read.elapsed().as_micros()).unwrap_or(u64::MAX);
            let t_commit = std::time::Instant::now();
            let outcome = match lane.commit(&plan.named.graph, length, &record, pending_word) {
                Ok(outcome) => outcome,
                Err(error) => {
                    // A suppression without a code advanced nothing. Retry the
                    // round once at width one, the shape that needs no
                    // verification state; only a second suppression is typed
                    // out.
                    if !lane.force_width_one
                        && matches!(
                            error.downcast_ref::<ember_core::mtp::RoundFault>(),
                            Some(ember_core::mtp::RoundFault::Suppressed { .. })
                        )
                    {
                        if record_trace {
                            serve_out!(
                                "[mtp] retry round={rounds} graph={} slot=0 width-one \
                                 reason={error:#}",
                                plan.named.name
                            );
                        }
                        lane.force_width_one = true;
                        continue;
                    }
                    if record_trace {
                        serve_out!(
                            "[mtp] rollback round={rounds} graph={} slot=0 seq={seq} length={length} \
                             generation={} consumed={} generated={} sampled={} status={} error={} \
                             emitted={} offered={} accepted={} rejected={} copy_mask={:#x} cursor={} \
                             width={} vector={:?} reason={error:#}",
                            plan.named.name,
                            record.generation,
                            record.consumed,
                            record.generated,
                            record.sampled,
                            record.status,
                            record.error,
                            record.emitted,
                            record.offered,
                            record.accepted,
                            record.offered.saturating_sub(record.accepted),
                            record.copy_mask,
                            record.draft_cursor,
                            record.width,
                            record.vector()
                        );
                    }
                    return Err(
                        error.context(format!("committing {} round {rounds}", plan.named.name))
                    );
                }
            };
            let commit_us = u64::try_from(t_commit.elapsed().as_micros()).unwrap_or(u64::MAX);
            // Acceptance is a timing-derived input: only the leader's copy is
            // planned, so a follower must not overwrite its own.
            if self.is_leader() {
                self.mtp_acceptance = lane.acceptance;
            }
            // The reference updates `LiveRequest.acceptance` inside completion,
            // with the record's post-round generated count and the survival row
            // by physical slot (`helios/src/scheduler.rs:2519-2531`). The
            // confidence forecast uses the pre-round count instead
            // (`helios/src/scheduler/rounds.rs:213`).
            let generated_after = u32::try_from(record.generated).unwrap_or(u32::MAX);
            let generated_before =
                generated_after.saturating_sub(u32::try_from(record.emitted).unwrap_or(u32::MAX));
            let rejected = record.emitted > record.accepted;
            let extent =
                crate::mtp_serve::survival_extent(record.offered, record.accepted, rejected);
            let survival_values =
                survival
                    .as_deref()
                    .filter(|row| !row.is_empty())
                    .and_then(
                        |row| match crate::mtp_serve::validate_survival(row, extent) {
                            Ok(()) => Some(row),
                            Err(error) => {
                                if record_trace {
                                    serve_out!(
                                "[mtp] survival invalid round={rounds} graph={} error={error}; \
                                 learning offered/accepted",
                                plan.named.name
                            );
                                }
                                None
                            }
                        },
                    );
            lane.observe_round(
                record.offered,
                record.accepted,
                rejected,
                generated_after,
                survival_values,
            );
            // The device reports the draft head's per-position confidence in
            // `proposal_confidence`; the reference multiplies it into a
            // cumulative prefix forecast and prices the next width from it
            // (`helios/src/scheduler/rounds.rs:206-224`). A package without
            // the frame (or a failed readback) keeps the population prior as
            // its forecast; the host-prefix profile above still learns.
            match confidence {
                Some(Ok(values)) if !values.is_empty() => {
                    lane.observe_confidence(&values, length, generated_before);
                    crate::mtp_serve::AcceptanceProfile::observe_population(
                        &mut self.mtp_forecast_prior,
                        &values,
                        length,
                    );
                    self.mtp_forecast_observed = true;
                }
                Some(Err(error)) if record_trace => {
                    serve_out!(
                        "[mtp] confidence unavailable round={rounds} graph={} error={error:#}",
                        plan.named.name
                    );
                }
                _ => {}
            }
            let t_sink = std::time::Instant::now();
            on_token(&lane.lane.text)?;
            self.serve_ple();
            let sink_us = u64::try_from(t_sink.elapsed().as_micros()).unwrap_or(u64::MAX);
            if outcome.publish.end == Some(ember_core::mtp::End::Stop) {
                stopped = true;
            }
            // The whole round is the policy's unit: plan, stage, launch, sync,
            // readback, commit and sink. `emitted` is this round's count, not
            // the lane's text length.
            let round_micros = u64::try_from(round_began.elapsed().as_micros()).unwrap_or(u64::MAX);
            // Timing tables are measured on the leader and broadcast in the
            // step plan; a follower's wall clock must not become a decision.
            if self.is_leader() {
                let kind = crate::mtp_serve::RoundKind::from_builds(
                    self.graph_builds.saturating_sub(builds_before),
                );
                self.mtp_costs
                    .observe_spec(1, outcome.round_tokens, round_micros, kind);
                self.mtp_round_costs.observe_committed(
                    &plan.named.name,
                    round_micros,
                    outcome.round_tokens,
                    record.offered,
                    record.accepted,
                    kind,
                    1,
                );
            }
            if record_trace {
                *widths
                    .entry((
                        length,
                        record.offered,
                        outcome.round_tokens,
                        record.accepted,
                    ))
                    .or_insert(0) += 1;
                if length < max_width {
                    planned_short += 1;
                }
                if record.offered < length.saturating_sub(1) {
                    offered_short += 1;
                }
            }
            if record_trace {
                serve_out!(
                    "[mtp] round={rounds} graph={} slot=0 seq={seq} length={length} \
                     generation={} consumed={} generated={} sampled={} status={} error={} \
                     emitted={} offered={} accepted={} rejected={} copy_mask={:#x} cursor={} \
                     width={} vector={:?} published={:?} end={:?} us={} plan_us={} stage_us={} \
                     engram_us={} upload_us={} ple_us={} frame_us={} copy_us={} build_us={} \
                     uploads={} skipped={} staged_bytes={} sync_us={} read_us={} commit_us={} \
                     sink_us={} tok_per_s={:.2}",
                    plan.named.name,
                    record.generation,
                    record.consumed,
                    record.generated,
                    record.sampled,
                    record.status,
                    record.error,
                    // `emitted` is this round's published count, the same
                    // number `tok_per_s` and the policy use. The device record's
                    // cumulative `emitted` is not a round rate
                    // note 3).
                    outcome.round_tokens,
                    record.offered,
                    record.accepted,
                    record.offered.saturating_sub(record.accepted),
                    record.copy_mask,
                    record.draft_cursor,
                    record.width,
                    record.vector(),
                    outcome.publish.published,
                    outcome.publish.end,
                    round_micros,
                    plan_us,
                    stage_us,
                    engram_us,
                    upload_us,
                    ple_us,
                    frame_us,
                    copy_us,
                    build_us,
                    round_stager.uploads,
                    round_stager.skipped,
                    round_stager.bytes,
                    sync_us,
                    read_us,
                    commit_us,
                    sink_us,
                    outcome.round_tokens as f64 * 1_000_000.0 / round_micros.max(1) as f64
                );
            }
            if std::env::var("EMBER_TRACE_LADDER").is_ok() {
                serve_out!(
                    "[    OK    ] MTP round {rounds}. {} L={length} emitted={} offered={} accepted={} out={} pending={:?}",
                    plan.named.name,
                    record.emitted,
                    record.offered,
                    record.accepted,
                    lane.lane.text.len(),
                    lane.lane.pending
                );
            }
        }
        self.metrics.prefill_seconds = t_prefill.elapsed().as_secs_f64();
        self.metrics.decode_seconds = decode_seconds;
        prof.add("mtp_total", t_start.elapsed().as_micros() as u64);
        // The policy question the round-cost ticket asks: how often did the
        // host reserve fewer rows than the captured depth, and how often did
        // the device offer fewer drafts than the host reserved? `length` is the
        // staged ceiling (pending included); `offered` is the device record's
        // draft count. Printed once per request so a GPU cell can count them
        // rather than infer from a median.
        if std::env::var("EMBER_TRACE_TOKENS").is_ok() {
            serve_out!(
                "[mtp] widths rounds={rounds} drafts={} max_width={max_width} \
                 planned_short={planned_short} offered_short={offered_short} per_round={widths:?}",
                catalog.max_drafts()
            );
        }
        // A default request keeps the pre-gate counter (the answer's length):
        // a stop token must not add one to `usage.completion_tokens` or
        // Ollama's `eval_count` when no suppression policy was requested.
        // With a gate policy the count is the lane's logical usage: the device
        // stages no stop ids for it, so `generated` includes the tail it
        // committed after an honored stop, which the client never sees.
        let usage_generated = if policy == EosPolicy::default() {
            lane.lane.text.len()
        } else {
            lane.lane.usage
        };
        Ok((
            lane.lane.text,
            stopped,
            usage_generated,
            cache_boundary,
            effective_resume,
            hit_refused,
        ))
    }
}

impl Serving {
    /// Whether a lane structurally pins its round to width one: a lane with
    /// no speculative sidecar or a sidecar already pinned to width one (a
    /// host stop, a grammar, or the serial `suppressed_retry` rule). Such a
    /// lane keeps the width-one round.
    ///
    /// `ServingLane::width_one` is the one predicate the serial partition
    /// reads. A host-stop request is admitted through `host_stop`, so the pin
    /// is world-replicated lane state, not a per-rank guess.
    pub(crate) fn lane_pins_spec_width_one(lane: &Live) -> bool {
        lane.mtp
            .as_ref()
            .is_none_or(crate::mtp_serve::ServingLane::width_one)
    }

    /// Build the wave's host frame image — the one staging step every
    /// speculative round shares. The report's `frame` selector is the
    /// completion frame this launch owns.
    pub(crate) fn build_spec_wave_frame(
        &self,
        plan: &crate::mtp_serve::RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        group: &[Live],
        execution_rows: u64,
        seq: i64,
    ) -> Result<(ember_core::frame::Frame, crate::contract_stage::Report)> {
        // `plan.submitted` is the cohort mask in compact submission-row order:
        // row `r` is the physical row the captured program sees, and its
        // value is the lane index in `group`. A masked-out lane has no row.
        let Some(&first) = plan.submitted.first() else {
            anyhow::bail!("a speculative wave submitted no lane");
        };
        let stage_lanes: Vec<crate::contract_stage::SpecStageLane<'_>> = plan
            .submitted
            .iter()
            .enumerate()
            .map(|(row, &index)| {
                let lane = lanes
                    .get(index)
                    .ok_or_else(|| anyhow::anyhow!("submitted lane {index} is outside the wave"))?;
                let live = group
                    .get(index)
                    .ok_or_else(|| anyhow::anyhow!("submitted lane {index} has no serving lane"))?;
                Ok(crate::contract_stage::SpecStageLane {
                    row,
                    slot: live.slot,
                    // Flare numbers a request's state block `1 + slot * execution_rows`;
                    // using the lane's stable serving slot (not its compact row) keeps a
                    // later sub-wave from re-addressing a sibling's block.
                    state_slot: crate::contract_stage::speculative_state_slot(
                        live.slot,
                        execution_rows,
                    ),
                    generation: lane.lane.generation,
                    consumed: lane.lane.consumed as i64,
                    length: plan.lengths[index].unwrap_or(1),
                    pending: lane.lane.pending.map(i64::from).unwrap_or(-1),
                    pages: &live.pages,
                    seed: live.sampling.seed,
                    top_k: live.sampling.top_k,
                    eos_count: lane.device_eos_count(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let staged = crate::contract_stage::speculative_batch(
            &self.contracts,
            &self.s.plan,
            &plan.named.name,
            &stage_lanes,
            seq,
            group[first].budget,
            &group[first].sampling,
            &self.eos,
            execution_rows,
        )?;
        Ok(staged)
    }

    /// Enqueue a built frame's writes on the serving stream. Stream order puts
    /// these copies behind any earlier launch, so they cannot race a running
    /// predecessor's reads of the same input planes.
    ///
    /// Returns the zero-fallback buffers the copies read for writeless
    /// planes: the caller must keep the frame *and* them alive until the
    /// copies are proven complete (the round's `stream_sync`) —
    /// `cuMemcpyHtoDAsync` may read a source until the stream is
    /// synchronised.
    pub(crate) fn enqueue_spec_frame(
        &self,
        frame: &ember_core::frame::Frame,
    ) -> Result<Vec<Vec<u8>>> {
        self.enqueue_spec_frame_on(frame, self.stream)
    }

    /// [`Self::enqueue_spec_frame`] on an explicit stream.
    ///
    /// The successor's H2D copies run on a staging stream gated by the current
    /// round's completion event. They must not be issued on the serving stream:
    /// a copy enqueued behind a running graph is executed only after the graph,
    /// which is the host boundary the redesign is removing. The caller keeps
    /// the returned zero fallbacks (and the frame) alive until the staging
    /// event has fired.
    pub(crate) fn enqueue_spec_frame_on(
        &self,
        frame: &ember_core::frame::Frame,
        stream: u64,
    ) -> Result<Vec<Vec<u8>>> {
        let writes = frame.block(0);
        let zeros: Vec<Vec<u8>> = writes
            .iter()
            .filter(|write| write.data.is_none())
            .map(|write| vec![0u8; write.len])
            .collect();
        let mut zero_at = 0usize;
        let mut staged: Vec<(u64, &[u8])> = Vec::with_capacity(writes.len());
        for write in writes {
            let va = staging_va(write, &self.s.plan, &self.s.dir)?;
            let data = match write.data.as_deref() {
                Some(data) => data,
                None => {
                    let data = zeros[zero_at].as_slice();
                    zero_at += 1;
                    data
                }
            };
            staged.push((va, data));
        }
        for (va, data) in &staged {
            self.s
                .cuda
                .copy_htod_async(stream, *va, data)
                .with_context(|| format!("MTP wave staging at {va:#x}"))?;
        }
        Ok(zeros)
    }

    /// The round-cost table a speculative round plans from: the installed
    /// world table, which every rank received from the same step plan. The
    /// leader's live table is not a plan input (it is ahead of the world
    /// between two boards,; its report carries it and the plan installs
    /// it here.
    pub(crate) fn serial_round_costs(&self) -> crate::mtp_serve::RoundCosts {
        self.mtp_round_costs.clone()
    }

    /// Observed dense rate at this lane count, otherwise the sum of the
    /// calibrated seed prices for the launches the configured mode stages.
    pub(crate) fn dense_step_price_us(&self, lanes: usize) -> Option<u64> {
        if lanes == 0 {
            return None;
        }
        if let Some(rate) = self
            .mtp_costs
            .dense
            .get(lanes)
            .and_then(|window| window.rate())
        {
            if rate > 0.0 {
                return Some((lanes as f64 * 1_000_000.0 / f64::from(rate)).round() as u64);
            }
        }
        let launches = self.dense_staging_launches(lanes);
        if launches.is_empty() {
            return None;
        }
        let mut us = 0u64;
        for launch in launches {
            us = us.checked_add(self.decode_costs.micros(launch.width, launch.live))?;
        }
        Some(us)
    }

    /// The dense launches [`Self::decode_dense_wave_group`] stages for `lanes`
    /// rows under the boot's configured wave policy, exclusions and package.
    /// `dense_step_price_us` prices exactly these; a `cover` boot is not the
    /// `batched` or `padded` ladder.
    fn dense_staging_launches(&self, lanes: usize) -> Vec<crate::decode_cover::CoverLaunch> {
        use crate::decode_cover::CoverLaunch;
        if lanes == 0 {
            return Vec::new();
        }
        if self.decode_wave.per_lane() && lanes > 1 {
            return (0..lanes)
                .map(|_| CoverLaunch { width: 1, live: 1 })
                .collect();
        }
        if self.decode_wave.cover() {
            return self.cover_launches(lanes);
        }
        let sizes = crate::serve::decode_graph_groups_with(
            &self.contracts.model,
            lanes,
            self.decode_wave,
            &self.decode_exclude,
        );
        if self.decode_wave.padded() {
            return sizes
                .first()
                .map(|&width| vec![CoverLaunch { width, live: lanes }])
                .unwrap_or_default();
        }
        match sizes.as_slice() {
            [] => Vec::new(),
            [width] => {
                // The exact-lane path launches `decode_graph_for(lanes)` with
                // `None` as the covering width; price that graph's width.
                let width = self
                    .decode_graph_for(lanes)
                    .and_then(|name| {
                        name.strip_prefix("decode")
                            .and_then(|digits| digits.parse::<usize>().ok())
                    })
                    .unwrap_or(*width);
                vec![CoverLaunch { width, live: lanes }]
            }
            widths => widths
                .iter()
                .map(|&width| CoverLaunch { width, live: width })
                .collect(),
        }
    }

    /// The per-depth forecast prior a lane starts from at this boundary.
    ///
    /// A multi-lane cohort starts from the recorded agent-text acceptance
    /// ([`crate::mtp_serve::MULTI_LANE_AGENT_TEXT_PRIOR`]): the one-lane prose
    /// prior `0.5^(depth+1)` prices a full P32 packed round below the dense
    /// step even when every lane has a sidecar. The population prior takes
    /// over once a committed packed round's `proposal_confidence` frame has
    /// moved it ([`Self::mtp_forecast_observed`]). One lane keeps the
    /// reference's prior until then, as the recorded C1 arm tests expect.
    pub(crate) fn spec_forecast_prior(&self, lanes: usize) -> &[f32] {
        if lanes > 1 && !self.mtp_forecast_observed {
            &crate::mtp_serve::MULTI_LANE_AGENT_TEXT_PRIOR
        } else {
            &self.mtp_forecast_prior
        }
    }

    /// What this multi-lane boundary runs under the cohort mask.
    ///
    /// The mask itself is chosen by [`crate::mtp_serve::SpeculativeCatalog::plan_with_costs`]
    /// (ported in `mtp_cohort`): the graph's own `batch` bounds the cohort, the
    /// per-lane forecast bounds each ceiling, and a lane outside the mask is not
    /// submitted. This method applies the price guard: the packed plan's
    /// expected tokens per measured microsecond must beat the step it would
    /// replace. That step is the reference's `speculative{B}x1`
    /// (`helios/src/scheduler/policy.rs:280-289`: with MTP on, a decode lane is
    /// always `Speculative`; `ignition/recipes/qwen38/speculative_model.py:179-181`:
    /// width one runs no draft but still absorbs the MTP feedback), so every
    /// sidecar stays current and the next boundary can pack again. Main's
    /// `decodeN` skips that absorb, which is why `demote_dense_wave` must drop
    /// the sidecars for the rest of the request.
    ///
    /// The width-one step is priced by its own measured round (one token per
    /// lane), or by the observed dense window. At eight or more lanes this
    /// predicate is not used for serving: the leader prices the complete
    /// [`CohortPlan`] and carries it in `StepPlan::wide_round`. Below eight it
    /// is the measured-window rule, run by the leader at one
    /// [`std::time::Instant`] frozen for the legacy decision and carried as
    /// the original full-live [`LegacyRound`] in `StepPlan::legacy_round`; no
    /// follower executes it. A tie keeps the width-one step. An unmeasured
    /// packed shape is the reference's optimistic exploration candidate; a
    /// measured packed shape with neither price runs the width-one step,
    /// which fills its window. A wave holding a lane without a sidecar, or
    /// one no captured width-one graph can hold, keeps main's dense step.
    #[cfg(test)]
    pub(crate) fn cohort_step(&self, live: &[Live]) -> CohortStep {
        self.legacy_decision_at(live, std::time::Instant::now())
            .step()
    }

    /// The historical `< 8`-lane decision, with the exact round it priced.
    ///
    /// This is the measured-window rule. The serving path calls it only
    /// on the **leader**, at one instant frozen for the legacy decision, and
    /// the plan carries its graph, mask and lengths to every rank. It never runs
    /// on a follower, so the 30 s TTL of one rank's table cannot make it take
    /// a packed round its peers do not.
    fn legacy_decision_at(&self, live: &[Live], now: std::time::Instant) -> LegacyDecision {
        if live.len() > self.mtp_costs.cohort_mask_limit {
            return LegacyDecision::Dense;
        }
        if live.len() < 2 || !self.mtp_policy.adaptive || self.mtp_policy.draft_tokens == 0 {
            return LegacyDecision::Dense;
        }
        let Some(catalog) = self.mtp_catalog.as_ref() else {
            return LegacyDecision::Dense;
        };
        let active: Vec<&Live> = live.iter().filter(|lane| !lane.done).collect();
        if active.len() < 2 {
            return LegacyDecision::Dense;
        }
        // A lane without a sidecar needs the dense path.
        let prior = self.spec_forecast_prior(active.len());
        let mut lanes: Vec<crate::mtp_serve::ServingLane> = Vec::with_capacity(active.len());
        for lane in &active {
            let Some(mut serving) = lane.mtp.clone() else {
                return LegacyDecision::Dense;
            };
            serving.seed_forecast(prior, serving.lane.generated as u32);
            lanes.push(serving);
        }
        let costs = self.serial_round_costs();
        // The width-one step must be launchable for the whole wave, or the
        // wave keeps main's dense step.
        let mut pinned = lanes.clone();
        for lane in &mut pinned {
            lane.force_width_one = true;
        }
        let Ok((width_one, _, _)) =
            catalog.plan_with_costs_priced_at(&pinned, &self.mtp_policy, &costs, now)
        else {
            return LegacyDecision::Dense;
        };
        // A pinned lane (grammar, host stop, suppressed retry) is structurally
        // width one; the whole wave takes the width-one step with it.
        if lanes.iter().any(crate::mtp_serve::ServingLane::width_one) {
            return LegacyDecision::WidthOne(width_one);
        }
        let Ok((plan, expected, duration)) =
            catalog.plan_with_costs_priced_at(&lanes, &self.mtp_policy, &costs, now)
        else {
            return LegacyDecision::WidthOne(width_one);
        };
        if plan.submitted.is_empty() {
            return LegacyDecision::WidthOne(width_one);
        }
        let rate = |micros: u64, tokens: f64| {
            if micros == 0 {
                0.0
            } else {
                tokens * 1_000_000.0 / micros as f64
            }
        };
        let packed_rate = duration.map(|micros| rate(micros, expected));
        let width_one_rate = costs
            .fresh_window_at(now, &width_one.named.name)
            .filter(|window| window.samples >= crate::mtp_serve::ROUND_COST_MIN_SAMPLES)
            .and_then(|_| costs.median_at(now, &width_one.named.name))
            .map(|micros| rate(micros, width_one.submitted.len() as f64));
        // After a join there is no voted wide plan. Use the same dense
        // counterfactual as a steady wide boundary, using only world costs
        // and the configured launch policy. Width one still takes priority.
        let trace = std::env::var_os("EMBER_TRACE_BATCH").is_some();
        let dense_rate = self
            .mtp_costs
            .dense
            .get(active.len())
            .and_then(crate::mtp_serve::RateWindow::rate)
            .map(f64::from)
            .or_else(|| {
                if active.len() >= COHORT_PLAN_MIN_LANES && (width_one_rate.is_none() || trace) {
                    self.dense_step_price_us(active.len())
                        .map(|micros| rate(micros, active.len() as f64))
                } else {
                    None
                }
            });
        // Write the diagnostic while both candidate plans are still borrowed;
        // selecting the decision moves one of them. An undersampled shape has
        // no measured divisor, not a zero wall.
        let packed_name = plan.named.name.as_str();
        let packed_lanes = plan.submitted.len();
        let width_one_name = width_one.named.name.as_str();
        let packed_wins = crate::mtp_cohort::packed_cohort_wins(
            expected,
            duration,
            width_one_rate.or(dense_rate),
        );
        if trace {
            let packed_samples = costs
                .fresh_window_at(now, packed_name)
                .map_or(0, |window| window.samples);
            let verdict = if packed_wins { "packed" } else { "width-one" };
            serve_out!(
                "[ batch ] spec guard graph {} lanes {} expected {:.2} expected_lane {:.2} \
                 packed_us {} packed_tok_s {:.2} packed_samples {} width_one {} \
                 width_one_tok_s {:.2} dense_tok_s {:.2} exploration={} verdict={}",
                packed_name,
                packed_lanes,
                expected,
                expected / packed_lanes.max(1) as f64,
                duration.unwrap_or(0),
                packed_rate.unwrap_or(0.0),
                packed_samples,
                width_one_name,
                width_one_rate.unwrap_or(0.0),
                dense_rate.unwrap_or(0.0),
                u8::from(duration.is_none()),
                verdict
            );
        }
        if packed_wins {
            LegacyDecision::Packed(plan)
        } else {
            LegacyDecision::WidthOne(width_one)
        }
    }

    /// The leader's `< 8`-lane decision, carrying the original full-live
    /// round exactly as the historical path planned it.
    ///
    /// A packed decision keeps its `None` lengths outside the reference's
    /// partial mask and its `submitted` order; the executor passes the whole
    /// live vector to `decode_spec_group`, so idle lanes keep the historical
    /// sidecar/`skipped` accounting. A width-one decision carries the
    /// width-one graph and lengths the leader priced; a dense decision needs
    /// no round.
    pub(crate) fn legacy_round_plan(
        &self,
        live: &[Live],
        now: std::time::Instant,
    ) -> Option<LegacyRound> {
        if live.iter().any(|lane| lane.done) {
            return None;
        }
        let lanes = LegacyRound::lane_meta(live);
        match self.legacy_decision_at(live, now) {
            LegacyDecision::Dense => Some(LegacyRound {
                lanes,
                kind: LegacyKind::Dense,
                plan: None,
            }),
            LegacyDecision::WidthOne(plan) => Some(LegacyRound {
                lanes,
                kind: LegacyKind::WidthOne,
                plan: Some(plan),
            }),
            LegacyDecision::Packed(plan) => Some(LegacyRound {
                lanes,
                kind: LegacyKind::Packed,
                plan: Some(plan),
            }),
        }
    }

    /// The complete wide-boundary plan for `live`.
    ///
    /// The decision is priced once, by the leader, through the pure
    /// planner (`mtp_cohort::round`): every live lane is in exactly one dense,
    /// packed or width-one group, and the groups are ranked by emitted tokens
    /// per second across the whole wave. Every rank executes the carried plan
    /// verbatim ([`Self::decode_cohort_plan`]); this method is only the
    /// leader's pricing seam.
    ///
    /// An active measured-wide profile owns exactly its explicit priced
    /// widths. Every other width returns `None` and keeps the stock ordinary
    /// dense path, including its stock admission rule: a sparse profile never
    /// forces an unpriced wave through a dense wrapper with mask-wide
    /// admission. Within a priced width the leader carries the measured
    /// template, or the ordinary dense step when no template is feasible;
    /// there is no optimistic exploration fallback in profile mode. Only an
    /// online-wide boot uses this boot's occupied prices for full-width captures.
    pub(crate) fn wide_cohort_plan(&self, live: &[Live]) -> Option<CohortPlan> {
        if !self.mtp_policy.adaptive || self.mtp_policy.draft_tokens == 0 {
            return None;
        }
        if let Some(profile) = self.mtp_wide_profile.as_ref() {
            if !profile.contains(live.len()) {
                return None;
            }
            return self.profiled_cohort_plan(live, profile);
        }
        if live.len() < COHORT_PLAN_MIN_LANES || live.len() > self.mtp_costs.cohort_mask_limit {
            return None;
        }
        // One instant for this wide decision; the legacy round freezes its own.
        let now = std::time::Instant::now();
        if let Some(online) = &self.online_wide {
            return self.online_cohort_plan(live, now, online);
        }
        if let Some(plan) = self.priced_cohort_plan(live, now) {
            return Some(plan);
        }
        Some(self.deterministic_cohort_plan(live))
    }

    /// The leader-priced profile decision for one explicitly measured width.
    ///
    /// Compare forecast all-lane tokens per complete round wall (directly
    /// measured or summed from occupied components) against measured dense.
    /// A dense result is the ordinary dense decision itself, not
    /// a redundant dense translation, so every rank demotes the same sidecars
    /// before the step. A mixed template is translated verbatim; one that does
    /// not translate fails the board closed instead of silently becoming a
    /// dense step the leader did not price.
    fn profiled_cohort_plan(
        &self,
        live: &[Live],
        profile: &crate::serve::ActiveWideProfile,
    ) -> Option<CohortPlan> {
        use crate::mtp_cohort::round::GroupKind;
        let Some(wave) = self.with_cohort_wave(live, std::time::Instant::now(), false, |input| {
            profile.plan(input, live.len())
        }) else {
            return Some(self.ordinary_dense_cohort_plan(live));
        };
        if wave.groups.len() == 1 && wave.groups[0].kind == GroupKind::Dense {
            return Some(self.ordinary_dense_cohort_plan(live));
        }
        self.translate_wave_plan(live, wave, true)
    }

    /// The stock ordinary dense decision for `live`: every lane in one dense
    /// group, carrying one token each. This is the profile's explicit answer
    /// for a width with no feasible measured template; it is not the legacy
    /// width-one sidecar-preserving cover.
    fn ordinary_dense_cohort_plan(&self, live: &[Live]) -> CohortPlan {
        let groups = if live.is_empty() {
            Vec::new()
        } else {
            vec![CohortGroup {
                kind: CohortKind::Dense,
                lanes: (0..live.len()).collect(),
                spec: None,
            }]
        };
        CohortPlan {
            lanes: cohort_lanes(live),
            groups,
            priced: false,
        }
    }

    /// The leader-priced plan, or `None` when the pure planner has no legal
    /// complete partition.
    fn priced_cohort_plan(&self, live: &[Live], now: std::time::Instant) -> Option<CohortPlan> {
        let wave = self.with_cohort_wave(live, now, true, |input| {
            crate::mtp_cohort::round::plan_round(input)
        })??;
        self.translate_wave_plan(live, wave, true)
    }

    /// Translate the pure planner's complete partition into executable launch
    /// data. Group masks/indexes never reach the executor: each speculative
    /// group carries its graph and group-local lengths.
    fn translate_wave_plan(
        &self,
        live: &[Live],
        wave: crate::mtp_cohort::round::WavePlan,
        priced: bool,
    ) -> Option<CohortPlan> {
        use crate::mtp_cohort::round::GroupKind;
        let catalog = self.mtp_catalog.as_ref()?;
        let lanes = cohort_lanes(live);
        let mut groups = Vec::with_capacity(wave.groups.len());
        let mut seen = vec![false; live.len()];
        for group in &wave.groups {
            let positions: Vec<usize> = (0..live.len())
                .filter(|&position| group.mask & (1u64 << position) != 0)
                .collect();
            if positions.is_empty() || positions.iter().any(|&position| seen[position]) {
                debug_assert!(false, "plan_round emitted a non-partition mask");
                return None;
            }
            for &position in &positions {
                seen[position] = true;
            }
            let kind = match group.kind {
                GroupKind::Dense => CohortKind::Dense,
                GroupKind::Packed => CohortKind::Packed,
                GroupKind::WidthOne => CohortKind::WidthOne,
            };
            let spec = match kind {
                CohortKind::Dense => {
                    if group.shape.is_some()
                        || positions
                            .iter()
                            .any(|&position| group.lengths.get(position).copied().unwrap_or(0) != 1)
                    {
                        debug_assert!(false, "a dense group must stage one token per lane");
                        return None;
                    }
                    None
                }
                CohortKind::Packed | CohortKind::WidthOne => {
                    let named = catalog.graphs.get(group.shape?)?.clone();
                    let mut lengths = Vec::with_capacity(positions.len());
                    let mut submitted = Vec::with_capacity(positions.len());
                    let mut total_rows = 0usize;
                    for (row, &position) in positions.iter().enumerate() {
                        let length = group.lengths.get(position).copied().unwrap_or(0);
                        if length == 0 {
                            debug_assert!(false, "a masked lane has no staged length");
                            return None;
                        }
                        lengths.push(Some(length));
                        submitted.push(row);
                        total_rows = total_rows.checked_add(length)?;
                    }
                    Some(RoundPlan {
                        named,
                        lengths,
                        submitted,
                        total_rows,
                    })
                }
            };
            groups.push(CohortGroup {
                kind,
                lanes: positions,
                spec,
            });
        }
        if groups.is_empty() || seen.iter().any(|covered| !covered) {
            debug_assert!(false, "plan_round must cover every live lane once");
            return None;
        }
        let plan = CohortPlan {
            lanes,
            groups,
            priced,
        };
        if !plan.matches(live) {
            debug_assert!(false, "plan_round emitted a plan the executor refuses");
            return None;
        }
        Some(plan)
    }

    /// The sidecar-preserving cover for a boundary the planner could not
    /// price: a true dense group for the lanes that already have no sidecar,
    /// then width-one continuations for every speculative lane. No lane is
    /// demoted by omission, and no local cost table or TTL is read. The
    /// whole-wave dense group is only the last resort when the package has no
    /// width-one graph that can hold the speculative lanes.
    pub(crate) fn deterministic_cohort_plan(&self, live: &[Live]) -> CohortPlan {
        let lanes: Vec<CohortLane> = live
            .iter()
            .map(|lane| CohortLane {
                slot: lane.slot,
                generation: cohort_generation(lane),
                speculable: lane.mtp.is_some(),
            })
            .collect();
        let groups = self.deterministic_groups(live).unwrap_or_else(|| {
            vec![CohortGroup {
                kind: CohortKind::Dense,
                lanes: (0..live.len()).collect(),
                spec: None,
            }]
        });
        CohortPlan {
            lanes,
            groups,
            priced: false,
        }
    }

    fn deterministic_groups(&self, live: &[Live]) -> Option<Vec<CohortGroup>> {
        let mut groups = Vec::new();
        let dense: Vec<usize> = (0..live.len())
            .filter(|&position| live[position].mtp.is_none())
            .collect();
        if !dense.is_empty() {
            groups.push(CohortGroup {
                kind: CohortKind::Dense,
                lanes: dense,
                spec: None,
            });
        }
        let spec: Vec<usize> = (0..live.len())
            .filter(|&position| live[position].mtp.is_some())
            .collect();
        if !spec.is_empty() {
            let catalog = self.mtp_catalog.as_ref()?;
            let mut start = 0usize;
            while start < spec.len() {
                let remaining = spec.len() - start;
                let (take, named) =
                    width_one_chunk(catalog, remaining, self.mtp_policy.max_verification_tokens)?;
                groups.push(CohortGroup {
                    kind: CohortKind::WidthOne,
                    lanes: spec[start..start + take].to_vec(),
                    spec: Some(RoundPlan {
                        named,
                        lengths: vec![Some(1); take],
                        submitted: (0..take).collect(),
                        total_rows: take,
                    }),
                });
                start += take;
            }
        }
        (!groups.is_empty()).then_some(groups)
    }

    /// Execute one world-voted `< 8`-lane historical round in place.
    ///
    /// The carried `RoundPlan` is the original full-live plan: all lanes enter
    /// `decode_spec_group`, so a lane outside the reference's partial mask
    /// reaches `LaneCommit::Idle` and keeps the historical `skipped`/forecast
    /// accounting. No group is sorted, deduped, rebuilt or given a residual
    /// launch.
    pub(crate) fn decode_legacy_round(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
        round: &LegacyRound,
    ) -> Result<Vec<Live>> {
        // A post-vote settlement may change these lanes. A local mismatch
        // cannot safely open another collective; fail before launching.
        if !round.matches(live) {
            anyhow::bail!("the carried legacy round no longer matches the live wave");
        }
        let LegacyKind::Dense = round.kind else {
            let Some(catalog) = self.mtp_catalog.clone() else {
                anyhow::bail!("a legacy round reached the batch without an MTP catalog");
            };
            let Some(plan) = round.plan.as_ref() else {
                anyhow::bail!("a speculative legacy round carries no plan");
            };
            if plan.lengths.len() != live.len() {
                anyhow::bail!(
                    "the carried legacy round names {} lanes for {} live lanes",
                    plan.lengths.len(),
                    live.len()
                );
            }
            if let Some(trace) = self.round_trace.as_mut() {
                trace.mark_spec();
            }
            self.reap_fenced_specs();
            if self.spec_staged.is_some() {
                self.abandon_prepared_successor();
            }
            let width_one = round.kind == LegacyKind::WidthOne;
            let mut group = std::mem::take(live);
            match self.decode_spec_group(
                &mut group,
                &catalog,
                trace_step,
                width_one,
                Some(plan),
                false,
            ) {
                Ok(_) => {
                    let mut done = Vec::new();
                    let mut keep = Vec::new();
                    for lane in group {
                        if lane.done {
                            done.push(lane);
                        } else {
                            keep.push(lane);
                        }
                    }
                    *live = keep;
                    return Ok(done);
                }
                Err(error) => {
                    *live = group;
                    return Err(error);
                }
            }
        };
        self.decode_dense_wave(live, trace_step, true)
    }

    /// Execute the complete wide shape partition the leader priced.
    ///
    /// Groups run in the planner's order. A dense group is real dense work:
    /// its sidecars are demoted exactly once before the launch and the true
    /// dense path runs, never a width-one substitute. A speculative group runs
    /// the carried graph and group-local lengths, never a locally priced one.
    /// The groups are disjoint and cover every live lane, so every lane commits
    /// exactly once and no lane is silently skipped.
    ///
    /// In a single speculative group the leader can price the next partition
    /// during the device window. Its post-commit world board still validates
    /// every lane and carried length; no successor input is uploaded early.
    pub(crate) fn decode_cohort_plan(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
        plan: &CohortPlan,
    ) -> Result<Vec<Live>> {
        if !plan.matches(live) {
            anyhow::bail!("the wide cohort plan no longer matches the live wave");
        }
        // Like decode_spec_wave, label the attempted arm even on a refusal.
        if let Some(trace) = self.round_trace.as_mut() {
            if plan.groups.iter().any(|g| g.kind != CohortKind::Dense) {
                trace.mark_spec();
            }
        }
        let Some(catalog) = self.mtp_catalog.clone() else {
            anyhow::bail!("a wide cohort plan reached the batch without an MTP catalog");
        };
        self.reap_fenced_specs();
        if self.spec_staged.is_some() {
            self.abandon_prepared_successor();
        }
        if plan.groups.len() == 1 && plan.groups[0].kind == CohortKind::Dense {
            // The whole wave takes main's dense arm; per-launch lookahead is
            // safe because no speculative group follows this step.
            let done = self.decode_dense_wave(live, trace_step, true)?;
            if plan.priced {
                self.note_wide_dispatch(plan);
            }
            return Ok(done);
        }
        // The pricing overlap is the single-group steady state only: the group
        // names every live lane, no joiner is pending, and the next boundary
        // has one decode step. The next board checks the post-commit facts.
        // A deterministic safety cover keeps the purely sequential order; it
        // was not the leader's priced schedule.
        let staged_next = plan.priced
            // An online price uses the tokens and wall of the round committing now.
            && self.online_wide.is_none()
            && plan.groups.len() == 1
            && live.len() >= COHORT_PLAN_MIN_LANES
            && plan.groups[0].kind != CohortKind::Dense;
        // The steady wide round is one speculative group over every live lane.
        // Run it in place: there is no sibling group to address and no reason
        // to build a position/slot map for the wave's own vector.
        if let [group] = plan.groups.as_slice() {
            debug_assert_eq!(group.lanes.len(), live.len());
            let Some(exact) = group.spec.as_ref() else {
                anyhow::bail!("a speculative wide cohort carries no plan");
            };
            let width_one = group.kind == CohortKind::WidthOne;
            let executed = self.decode_spec_group(
                live,
                &catalog,
                trace_step,
                width_one,
                Some(exact),
                staged_next,
            )?;
            let mut done = Vec::new();
            let mut keep = Vec::new();
            for lane in std::mem::take(live) {
                if lane.done {
                    done.push(lane);
                } else {
                    keep.push(lane);
                }
            }
            *live = keep;
            if plan.priced && executed {
                self.note_wide_dispatch(plan);
            }
            return Ok(done);
        }
        let mut slots: Vec<Option<Live>> = std::mem::take(live).into_iter().map(Some).collect();
        let mut done = Vec::new();
        // False once a speculative group had to re-plan after a suppressed
        // device round: the carried schedule was not the one that executed, so
        // the round is not reported as a wide dispatch.
        let mut executed_as_planned = true;
        for group in &plan.groups {
            let indices: &[usize] = &group.lanes;
            // The group's physical slots before any lane leaves the wave: a
            // dense launch may reorder rows, and a failed group must restore
            // each lane to its own position, not to the first free one.
            let keys: Vec<i64> = indices
                .iter()
                .map(|&index| slots[index].as_ref().map_or(i64::MIN, |lane| lane.slot))
                .collect();
            let mut group_lanes: Vec<Live> = Vec::with_capacity(indices.len());
            for &index in indices {
                if let Some(lane) = slots[index].take() {
                    group_lanes.push(lane);
                }
            }
            if group_lanes.len() != indices.len() {
                restore_cohort_group(&mut slots, indices, &keys, group_lanes);
                *live = slots.into_iter().flatten().collect();
                live.append(&mut done);
                anyhow::bail!("a wide cohort group lost one of its lanes");
            }
            match group.kind {
                CohortKind::Dense => {
                    demote_cohort_dense(&mut group_lanes);
                    // A dense step may stage its rows in slot order, so the
                    // survivors are matched by their stable physical slot.
                    match self.decode_dense_wave_group(&mut group_lanes, trace_step) {
                        Ok(mut finished) => done.append(&mut finished),
                        Err(error) => {
                            restore_cohort_group(&mut slots, indices, &keys, group_lanes);
                            *live = slots.into_iter().flatten().collect();
                            live.append(&mut done);
                            return Err(error);
                        }
                    }
                    let mut unmatched = Vec::new();
                    for lane in std::mem::take(&mut group_lanes) {
                        match keys.iter().position(|&slot| slot == lane.slot) {
                            Some(at) => slots[indices[at]] = Some(lane),
                            None => unmatched.push(lane),
                        }
                    }
                    if !unmatched.is_empty() {
                        // A later group may already have committed lanes. Put
                        // the unmatched survivors and every earlier group's
                        // finished lanes back into the wave so the abort
                        // answers them; never drop a held lane on this path.
                        restore_cohort_group(&mut slots, indices, &keys, unmatched);
                        *live = slots.into_iter().flatten().collect();
                        live.append(&mut done);
                        anyhow::bail!("a dense cohort survivor lost its slot");
                    }
                }
                CohortKind::Packed | CohortKind::WidthOne => {
                    let Some(exact) = group.spec.as_ref() else {
                        // `matches` proved a speculative group carries its
                        // plan; if that invariant is ever broken, keep the
                        // group and every earlier group's commits in the wave
                        // so the abort can answer them.
                        restore_cohort_group(&mut slots, indices, &keys, group_lanes);
                        *live = slots.into_iter().flatten().collect();
                        live.append(&mut done);
                        anyhow::bail!("a speculative wide cohort carries no plan");
                    };
                    let width_one = group.kind == CohortKind::WidthOne;
                    let result = self.decode_spec_group(
                        &mut group_lanes,
                        &catalog,
                        trace_step,
                        width_one,
                        Some(exact),
                        staged_next,
                    );
                    let executed = match result {
                        Ok(executed) => executed,
                        Err(error) => {
                            restore_cohort_group(&mut slots, indices, &keys, group_lanes);
                            *live = slots.into_iter().flatten().collect();
                            live.append(&mut done);
                            return Err(error);
                        }
                    };
                    executed_as_planned &= executed;
                    // `decode_spec_group` preserves its input order, so a
                    // group's lanes write back to their own positions.
                    for (index, lane) in indices.iter().copied().zip(group_lanes) {
                        slots[index] = Some(lane);
                    }
                }
            }
        }
        let mut keep = Vec::new();
        for lane in slots.into_iter().flatten() {
            if lane.done {
                done.push(lane);
            } else {
                keep.push(lane);
            }
        }
        *live = keep;
        if plan.priced && executed_as_planned {
            self.note_wide_dispatch(plan);
        }
        Ok(done)
    }

    /// Run one concurrent speculative round for every lane in `live`.
    ///
    /// Lanes are grouped into waves no wider than the catalog's widest captured
    /// batch, because one `speculative{B}x{W}` launch cannot verify more rows
    /// than it captured. The plan submits the group's cohort mask; a per-lane
    /// record is then committed against that lane's own host state, and a lane
    /// outside the mask keeps its sidecar for a later round.
    /// A refused lane is finished with its typed error and its siblings keep
    /// running (the failure is answered by `finish_lane`, not by aborting the
    /// wave), unless the launch itself failed.
    ///
    /// The group size is the largest batch that still has a draft-bearing graph
    /// ([`SpeculativeCatalog::wave_batch`]), not `max_batch`. A width-one graph
    /// exists at every captured batch, so the widest batch alone would pin every
    /// C32 round to width one even though the next batch down verifies drafts.
    /// Grammar/host-stop lanes are grouped separately: they are structurally
    /// width one, and in a wave that runs drafts one pinned lane must not force
    /// its wide siblings to drop drafts. `width_one` pins every lane for this
    /// round only (`LegacyKind::WidthOne`). The cohort boundary chooses it for
    /// any multi-lane wave holding a pinned lane, so under the cohort mask
    /// such a wave runs at width one as a whole: its wide siblings skip
    /// this round's drafts but keep their sidecars, where main's dense step
    /// drops them.
    pub(crate) fn decode_spec_wave(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
        width_one: bool,
        pipeline: bool,
    ) -> Result<Vec<Live>> {
        // This grouped entry covers the lone lane (when the pipeline refused),
        // the packed cohort and the width-one cohort. A wide partition executes
        // its speculative groups through `decode_spec_group` directly; the
        // graphs those groups commit name the arm on the round line, and the
        // `dispatch=wide` token names the whole schedule. Marking here must
        // only cover the rounds this entry itself launches.
        if let Some(trace) = self.round_trace.as_mut() {
            trace.mark_spec();
        }
        let Some(catalog) = self.mtp_catalog.clone() else {
            anyhow::bail!("a speculative lane reached the batch without an MTP catalog");
        };
        // Every class of host-blocking device call this step makes is counted;
        // the staged steady round must leave `staging_event_syncs` at zero.
        self.spec_boundary_waits = SpecBoundaryWaits::default();
        self.reap_fenced_specs();
        // The single-lane steady state takes the host-boundary path: the next
        // board, plan and frame are staged while this round is on the device.
        // Every other shape keeps the grouped path below. A staged successor
        // that no longer qualifies is fenced here (or by the dense path when
        // the wave demotes) rather than left armed. A boundary the plan gave
        // no round (the gate's last refusal) falls through to the grouped
        // path: the lane is back in `live`, and the grouped planner prices the
        // round from the installed world table.
        if pipeline {
            match self.decode_spec_pipeline(live, trace_step) {
                Ok(done) => return Ok(done),
                Err(error) if error.downcast_ref::<SpecRoundMissing>().is_some() => {}
                Err(error) => return Err(error),
            }
        }
        if let Some(staged) = self.spec_staged.take() {
            self.abandon_moved_staged(staged)?;
        }
        // Partition from the lanes the wave holds now: `active` indexes the
        // unfinished lanes and `groups` the launch partition
        // (`spec_wave_groups`).
        let (active, _width_one, groups) =
            Self::spec_wave_partition(live, &catalog, &self.mtp_policy, width_one);
        // The wide pricing overlap belongs to the picked wide partition
        // (`decode_cohort_plan`), which alone knows that one group is the whole
        // wave and that its successor plan is the world's. This grouped cover
        // is the pre-wide path kept for a boundary whose carried plan no
        // longer matches; it stays on the post-sync order.
        let stage_next = false;
        // A one-lane boundary whose staged pipeline could not run (a joiner
        // is active, or the frame is outcome-dependent) still executes the
        // round the world plan named. The grouped path must not re-price it
        // from the installed table.
        let carried = if live.len() == 1 && groups.len() == 1 {
            self.spec_round.take()
        } else {
            None
        };
        // Keep every lane addressable while a launch is in flight. A later
        // chunk's launch failure must leave the earlier finished and live lanes
        // in `live`, or `decode_or_abandon` would answer the failed wave without
        // closing clients that already have a committed prefix.
        let mut slots: Vec<Option<Live>> = std::mem::take(live).into_iter().map(Some).collect();
        for positions in groups {
            let indices: Vec<usize> = positions.iter().map(|&position| active[position]).collect();
            let mut group: Vec<Live> = Vec::with_capacity(indices.len());
            for &index in &indices {
                if let Some(lane) = slots[index].take() {
                    group.push(lane);
                }
            }
            let result = self
                .decode_spec_group(
                    &mut group,
                    &catalog,
                    trace_step,
                    width_one,
                    carried.as_ref(),
                    stage_next,
                )
                .map(|_| ());
            for (&index, lane) in indices.iter().zip(group) {
                slots[index] = Some(lane);
            }
            if let Err(e) = result {
                *live = slots.into_iter().flatten().collect();
                return Err(e);
            }
        }
        let mut done = Vec::new();
        let mut keep = Vec::new();
        for lane in slots.into_iter().flatten() {
            if lane.done {
                done.push(lane);
            } else {
                keep.push(lane);
            }
        }
        *live = keep;
        Ok(done)
    }

    /// The wave's active-lane indexes and their width-one pins: a lane's
    /// structural pin, or every lane when `pin_all` is set.
    /// A lane marked `done` is absent: the plan refuses finished lanes
    /// (`plan_inner` filters them and `run_wave` bails when it submits fewer
    /// lanes than it was given), which would fail the whole wave's step.
    pub(crate) fn spec_wave_active(live: &[Live], pin_all: bool) -> (Vec<usize>, Vec<bool>) {
        let active: Vec<usize> = live
            .iter()
            .enumerate()
            .filter_map(|(index, lane)| (!lane.done).then_some(index))
            .collect();
        let width_one: Vec<bool> = active
            .iter()
            .map(|&index| pin_all || Self::lane_pins_spec_width_one(&live[index]))
            .collect();
        (active, width_one)
    }

    /// [`Self::spec_wave_active`] plus the launch partition over it.
    pub(crate) fn spec_wave_partition(
        live: &[Live],
        catalog: &crate::mtp_serve::SpeculativeCatalog,
        policy: &crate::mtp_serve::VerificationPolicy,
        pin_all: bool,
    ) -> (Vec<usize>, Vec<bool>, Vec<Vec<usize>>) {
        let (active, width_one) = Self::spec_wave_active(live, pin_all);
        let groups = crate::mtp_cohort::spec_wave_groups(&width_one, catalog, policy);
        (active, width_one, groups)
    }

    /// Whether `EMBER_TRACE_REPEAT_LOGITS` can attribute this launch's rows.
    ///
    /// The receipt is single-lane and batch one by construction: there the
    /// target row `j` is verification position `j` for the one submitted lane.
    /// A multi-lane or multi-row graph allocates its verification rows inside
    /// the captured program, so the host cannot prove which physical row
    /// belongs to which request and this returns false rather than guessing.
    fn repeat_logits_candidate(&self, graph: &str, lanes: usize, submitted: &[usize]) -> bool {
        self.gathers_repeat_logits()
            && lanes == 1
            && submitted.len() == 1
            && submitted[0] == 0
            && crate::logits_gather::repeat_logits::single_lane_graph(graph)
    }

    /// Whether this boot reads the repeat receipt's snapshot after a commit.
    /// A CPU replay has no session and gathers nothing.
    pub(super) fn gathers_repeat_logits(&self) -> bool {
        self.s.session.as_ref().is_some_and(|session| {
            session
                .logits_gather
                .as_ref()
                .is_some_and(|buffers| buffers.repeat.is_some())
        })
    }

    /// Emit one committed single-lane round's repeat receipt.
    ///
    /// Grouped and staged use the same rule: `generated == text.len()` proves
    /// no emitted token was withheld anywhere in the lane's history, so the
    /// published vector is the record's whole emitted vector and a previous
    /// terminal cannot shift a later position. The snapshot is read only when
    /// the round reaches positions 1..=18.
    fn trace_repeat_lane(
        &mut self,
        lane: &Live,
        outcome: &crate::mtp_serve::CommitOutcome,
        graph: &str,
        path: &'static str,
    ) {
        let Some(sidecar) = lane.mtp.as_ref() else {
            return;
        };
        let Some(before) = crate::logits_gather::repeat_logits::visible_base(
            sidecar.lane.generated,
            sidecar.lane.text.len(),
            outcome.publish.published.len(),
        ) else {
            return;
        };
        let Some(sequence) = sidecar.lane.last_sequence else {
            return;
        };
        crate::logits_gather::trace_repeat_round(
            &mut self.s,
            &lane.chunk.id,
            graph,
            path,
            sequence,
            outcome.publish.offered,
            outcome.publish.accepted,
            before,
            &outcome.publish.published,
        );
    }

    /// Record one committed serial group round in the arm and width tables.
    ///
    /// The serial group round is the path that serves a one-lane C1 cell (the
    /// `[ batch ] spec round... plan_us... apply_us` site. It used to price
    /// the round table without feeding acceptance, which left the width
    /// controller in `CostCalibration` on exactly the cell the controller was
    /// written for. The shared commit helper
    /// ([`crate::mtp_serve::RoundCosts::observe_committed`]) owns the one-lane
    /// steady gate, so this path cannot drift from the per-request loop.
    ///
    /// The sample lands in the leader's **live** table
    /// ([`Serving::measured_round_costs`]), never in the installed world table:
    /// the next step report carries it and the plan installs it on every rank.
    /// A launch decision that read this table directly would be rank-local
    /// (only rank 0 observes at all), which is the identity mismatch.
    pub(crate) fn record_serial_spec_round(
        &mut self,
        graph: &str,
        lanes: usize,
        emitted: usize,
        committed: usize,
        offered: usize,
        accepted: usize,
        round_micros: u64,
        kind: crate::mtp_serve::RoundKind,
    ) {
        // A refused round is not a cost sample: it emitted nothing and would
        // bias the served rate toward dense.
        if !self.is_leader() || committed == 0 {
            return;
        }
        self.mtp_costs
            .observe_spec(lanes, emitted, round_micros, kind);
        if committed == lanes && lanes >= COHORT_PLAN_MIN_LANES {
            if let Some(online) = &mut self.online_wide {
                online.observe_packed(
                    std::time::Instant::now(),
                    graph,
                    lanes,
                    emitted,
                    round_micros,
                    kind,
                );
            }
        }
        if !graph.is_empty() {
            self.measured_round_costs.observe_committed(
                graph,
                round_micros,
                emitted,
                offered,
                accepted,
                kind,
                lanes,
            );
        }
    }

    /// One staged speculative launch and its per-lane commits. The group keeps
    /// every lane, finished or not; `decode_spec_wave` partitions the finished
    /// ones only after every group's launch has succeeded. `width_one` runs the
    /// round at width one without pinning any sidecar past it.
    ///
    /// Returns `true` when the plan that entered the call is the plan that
    /// committed. A suppressed device round on a locally planned group
    /// re-plans once at width one, so the caller's priced shape was not the
    /// executed one. A world-carried multi-lane plan has no local recovery:
    /// it fails closed before a second launch (its shape was not voted).
    pub(crate) fn decode_spec_group(
        &mut self,
        group: &mut [Live],
        catalog: &crate::mtp_serve::SpeculativeCatalog,
        trace_step: i64,
        width_one: bool,
        exact: Option<&RoundPlan>,
        stage_next: bool,
    ) -> Result<bool> {
        let mut lanes: Vec<crate::mtp_serve::ServingLane> = group
            .iter()
            .map(|lane| {
                lane.mtp
                    .clone()
                    .ok_or_else(|| anyhow::anyhow!("a dense lane entered a speculative group"))
            })
            .collect::<Result<_>>()?;
        // The step's pin is not the lane's: restore each lane's own
        // `force_width_one` at write-back so the next boundary can pack it.
        let pinned: Vec<bool> = lanes.iter().map(|lane| lane.force_width_one).collect();
        if width_one {
            for lane in &mut lanes {
                lane.force_width_one = true;
            }
        }
        // The record row is the physical request slot the launch wrote through
        // `row_slot_ids`; a compact submission position is not a row when the
        // wave has a hole.
        let slots: Vec<usize> = group
            .iter()
            .map(|lane| {
                usize::try_from(lane.slot)
                    .with_context(|| format!("speculative lane has negative slot {}", lane.slot))
            })
            .collect::<Result<_>>()?;
        let mut graph_name = String::new();
        let policy = self.mtp_policy;
        let prior = self.spec_forecast_prior(lanes.len());
        for lane in &mut lanes {
            lane.seed_forecast(prior, lane.lane.generated as u32);
        }
        // The exact-plan path (wide, legacy, one-lane carried round) never
        // reads the rank's table. Clone it lazily only for the local grouped
        // path or a one-lane suppression retry.
        let mut costs: Option<crate::mtp_serve::RoundCosts> = None;
        let round_began = std::time::Instant::now();
        let builds_before = self.graph_builds;
        let mut launch_frame = 0usize;
        let mut launch_drafts = 0usize;
        let mut launch_width = 1usize;
        let mut launch_device_prefix = false;
        let mut launch_lengths: Vec<Option<usize>> = Vec::new();
        let mut launch_submitted: Vec<usize> = Vec::new();
        // A device suppression has no error code and advanced nothing: the
        // whole wave is a rollback, so it may be re-run once. The retry asks
        // for width one (`ServingLane::width_one`), the round shape that needs
        // no verification state and still carries the guaranteed target token.
        // A wave with any committed sibling is never retried: re-running it
        // would advance that sibling twice.
        let mut retried = false;
        // A world-planned group executes its carried graph and lengths
        // verbatim; the retry after a device suppression is the only path
        // that may re-plan, and it asks for the width-one recovery shape.
        let mut exact_plan = exact;
        let mut prepare_next = stage_next;
        let (commits, timings) = loop {
            let result = match exact_plan {
                Some(plan) => crate::mtp_batch::run_wave_with_plan(
                    &mut lanes,
                    &slots,
                    plan,
                    |plan, wave_lanes| {
                        graph_name = plan.named.name.clone();
                        let execution_rows = catalog.execution_rows_for(&plan.named);
                        let staged = self.stage_spec_wave(
                            plan,
                            wave_lanes,
                            group,
                            trace_step,
                            execution_rows,
                            prepare_next,
                        )?;
                        launch_frame = staged.1;
                        launch_drafts = plan.named.graph.drafts;
                        launch_width = plan.named.graph.width;
                        launch_device_prefix = plan.named.device_prefix;
                        launch_lengths = plan.lengths.clone();
                        launch_submitted = plan.submitted.clone();
                        Ok(staged)
                    },
                ),
                None => crate::mtp_batch::run_wave_with_costs(
                    catalog,
                    &mut lanes,
                    &slots,
                    &policy,
                    costs.get_or_insert_with(|| self.serial_round_costs()),
                    |plan, wave_lanes| {
                        graph_name = plan.named.name.clone();
                        let execution_rows = catalog.execution_rows_for(&plan.named);
                        let staged = self.stage_spec_wave(
                            plan,
                            wave_lanes,
                            group,
                            trace_step,
                            execution_rows,
                            prepare_next,
                        )?;
                        launch_frame = staged.1;
                        launch_drafts = plan.named.graph.drafts;
                        launch_width = plan.named.graph.width;
                        launch_device_prefix = plan.named.device_prefix;
                        launch_lengths = plan.lengths.clone();
                        launch_submitted = plan.submitted.clone();
                        Ok(staged)
                    },
                ),
            };
            let (commits, timings) = result?;
            if !retried {
                if let Some(refused) = crate::mtp_batch::suppressed_retry(&commits) {
                    if exact_plan.is_some() {
                        // A world-planned round was suppressed on the device.
                        // Re-planning a width-one recovery here would stage a
                        // shape no rank voted for (and a lone lane is still a
                        // world-planned round); fail closed before any launch
                        // instead. Only the local grouped path may re-plan.
                        anyhow::bail!(
                            "the world-planned {} round was suppressed and cannot be \
                             re-planned locally",
                            graph_name
                        );
                    }
                    if std::env::var("EMBER_TRACE_TOKENS").is_ok() {
                        serve_out!(
                            "[mtp] retry graph={graph_name} width-one lanes={refused:?} \
                             reason=suppressed-round"
                        );
                    }
                    for lane in refused {
                        lanes[lane].force_width_one = true;
                    }
                    // The single-lane packed shape advanced nothing; its
                    // recovery is a freshly planned width-one round.
                    exact_plan = None;
                    prepare_next = false;
                    retried = true;
                    continue;
                }
            }
            break (commits, timings);
        };
        // The two sidecars are read once per launch, then indexed by the
        // reference's row rules: confidence by proposal row, survival by
        // physical request slot (`rounds.rs:208-219`, `scheduler.rs:2529-2531`).
        let record_trace = std::env::var("EMBER_TRACE_TOKENS").is_ok();
        let confidence_rows = if launch_device_prefix && self.mtp_confidence {
            self.spec_boundary_waits.readbacks =
                self.spec_boundary_waits.readbacks.saturating_add(1);
            match crate::session::read_proposal_confidence_rows(
                &self.s,
                launch_frame,
                launch_drafts,
                None,
            ) {
                Ok(rows) => Some(rows),
                Err(error) => {
                    if record_trace {
                        serve_out!(
                            "[mtp] confidence unavailable graph={graph_name} error={error:#}"
                        );
                    }
                    None
                }
            }
        } else {
            None
        };
        let survival_rows = if launch_width > 1 {
            self.spec_boundary_waits.readbacks =
                self.spec_boundary_waits.readbacks.saturating_add(1);
            match crate::session::read_speculative_survival_rows(&self.s, launch_frame, None) {
                Ok(rows) => Some(rows),
                Err(error) => {
                    if record_trace {
                        serve_out!("[mtp] survival unavailable graph={graph_name} error={error:#}");
                    }
                    None
                }
            }
        } else {
            None
        };
        // The repeat-logits receipt is collected here and emitted after the
        // round's cost sample: its host readback must not be priced into the
        // width controller the diagnostic is meant to observe. The snapshot
        // is read before the next launch, so deferring it inside this
        // boundary cannot see another round's rows.
        let repeat_trace =
            self.repeat_logits_candidate(&graph_name, group.len(), &launch_submitted);
        // Per-round totals, never cumulative text lengths: `published_tokens`
        // is the lane's whole context and made `tok_per_s` grow with the
        // answer.
        let mut emitted = 0usize;
        let mut committed = 0usize;
        let mut offered = 0usize;
        let mut accepted = 0usize;
        for commit in &commits {
            if let crate::mtp_batch::LaneCommit::Committed(outcome) = commit {
                emitted += outcome.round_tokens;
                committed += 1;
                offered += outcome.publish.offered;
                accepted += outcome.publish.accepted;
            }
        }
        // The graph whose rows commit here is this round's, not the name the
        // next round's plan may carry.
        self.note_round_graph(&graph_name);
        for ((row, mut lane), commit) in lanes.into_iter().enumerate().zip(commits.iter()) {
            match commit {
                crate::mtp_batch::LaneCommit::Committed(outcome) => {
                    // Acceptance feeds the arm and the round forecast. It is a
                    // timing-derived input: only the leader's is planned, and a
                    // follower's copy is replaced by the next step plan.
                    if self.is_leader() {
                        self.mtp_acceptance = lane.acceptance;
                    }
                    // The reference updates both profiles for every committed
                    // packed row: `request.acceptance` from the record and the
                    // slot's survival row, then `Forecasts.requests` from the
                    // proposal row's confidence (`scheduler.rs:2519-2531`,
                    // `rounds.rs:206-224`).
                    let generated_after = u32::try_from(lane.lane.generated).unwrap_or(u32::MAX);
                    let generated_before = generated_after
                        .saturating_sub(u32::try_from(outcome.round_tokens).unwrap_or(u32::MAX));
                    let rejected = outcome.round_tokens > outcome.publish.accepted;
                    let extent = crate::mtp_serve::survival_extent(
                        outcome.publish.offered,
                        outcome.publish.accepted,
                        rejected,
                    );
                    let survival_row = survival_rows
                        .as_ref()
                        .and_then(|rows| rows.get(slots[row]))
                        .filter(|row_values| !row_values.is_empty())
                        .and_then(|row_values| {
                            match crate::mtp_serve::validate_survival(row_values, extent) {
                                Ok(()) => Some(row_values.as_slice()),
                                Err(error) => {
                                    if record_trace {
                                        serve_out!(
                                            "[mtp] survival invalid graph={graph_name} slot={} \
                                             error={error}; learning offered/accepted",
                                            slots[row]
                                        );
                                    }
                                    None
                                }
                            }
                        });
                    // Forecast over the staged length, before observing this
                    // round. On a device-prefix graph that length is a ceiling;
                    // the guard prices only its allocation inside P.
                    if std::env::var("EMBER_TRACE_BATCH").is_ok() {
                        let length = launch_lengths
                            .get(row)
                            .and_then(|length| *length)
                            .unwrap_or(0);
                        let curve = if launch_device_prefix {
                            lane.forecast.curve()
                        } else {
                            lane.survival.curve()
                        };
                        serve_out!(
                            "[ batch ] spec lane graph={graph_name} row={row} slot={} length={length} \
                             emitted={} offered={} accepted={} staged_expected={:.2}",
                            slots[row],
                            outcome.round_tokens,
                            outcome.publish.offered,
                            outcome.publish.accepted,
                            crate::mtp_cohort::expected_tokens(&curve, length, 1.0)
                        );
                    }
                    lane.observe_round(
                        outcome.publish.offered,
                        outcome.publish.accepted,
                        rejected,
                        generated_after,
                        survival_row,
                    );
                    // The confidence frame is row-indexed by the compact
                    // submission row, not by the lane's position in the wave.
                    let submission_row = launch_submitted.iter().position(|&index| index == row);
                    if let Some(values) = submission_row.and_then(|submission_row| {
                        confidence_rows
                            .as_ref()
                            .and_then(|rows| rows.get(submission_row))
                    }) {
                        // The confidence row is the compact submission row;
                        // the planned length is indexed by the lane's row in
                        // the group. A non-contiguous mask makes the two
                        // indexes differ, and reading the former here priced
                        // the lane from a sibling's prefix.
                        let length = launch_lengths
                            .get(row)
                            .and_then(|length| *length)
                            .unwrap_or(0);
                        lane.observe_confidence(values, length, generated_before);
                        crate::mtp_serve::AcceptanceProfile::observe_population(
                            &mut self.mtp_forecast_prior,
                            values,
                            length,
                        );
                        self.mtp_forecast_observed = true;
                    }
                    lane.skipped = 0;
                    if width_one {
                        lane.force_width_one = pinned[row];
                    }
                    group[row].mtp = Some(lane);
                    // The grouped path has no second publication seam: the
                    // outcome is this lane's round row.
                    self.note_round_lane(
                        group[row].slot,
                        outcome.publish.offered,
                        outcome.publish.accepted,
                        outcome.round_tokens,
                    );
                    self.apply_mtp_commit(&mut group[row], outcome, trace_step, &graph_name)?;
                }
                crate::mtp_batch::LaneCommit::Idle => {
                    // Left out of the mask, not finished: count the skip so the
                    // next mask's age term can lift this lane.
                    lane.skipped = lane.skipped.saturating_add(1);
                    if width_one {
                        lane.force_width_one = pinned[row];
                    }
                    group[row].mtp = Some(lane);
                }
                crate::mtp_batch::LaneCommit::Refused(refusal) => {
                    if std::env::var("EMBER_TRACE_TOKENS").is_ok() {
                        serve_out!(
                            "[mtp] rollback graph={} slot={} row={row} reason={refusal}",
                            graph_name,
                            group[row].slot
                        );
                    }
                    group[row].failure = Some(anyhow::Error::new(refusal.clone()));
                    group[row].stopped = true;
                    group[row].done = true;
                    // Drop the sidecar: the request is finished, so a later
                    // request reusing this physical slot must build a fresh
                    // lane from its own admission, never this one.
                    group[row].mtp = None;
                }
            }
        }
        // One measured sample per committed group, for the dense-versus-
        // speculative policy and for the round-rate trace. The clock covers
        // planning, staging, the launch, the sync, the completion read, the
        // per-lane commits and the sink: the whole round the policy compares
        // with a dense step.
        let round_micros = u64::try_from(round_began.elapsed().as_micros()).unwrap_or(u64::MAX);
        let kind = crate::mtp_serve::RoundKind::from_builds(
            self.graph_builds.saturating_sub(builds_before),
        );
        self.record_serial_spec_round(
            &graph_name,
            launch_submitted.len(),
            emitted,
            committed,
            offered,
            accepted,
            round_micros,
            kind,
        );
        if repeat_trace {
            if let Some(crate::mtp_batch::LaneCommit::Committed(outcome)) = commits.first() {
                self.trace_repeat_lane(&group[0], outcome, &graph_name, "group");
            }
        }
        if std::env::var("EMBER_TRACE_BATCH").is_ok() && round_micros > 0 {
            let apply_us = round_micros.saturating_sub(
                timings
                    .plan_us
                    .saturating_add(timings.launch_us)
                    .saturating_add(timings.commit_us),
            );
            let idle = self.spec_idle;
            serve_out!(
                "[ batch ] spec round graph {} lanes {} emitted {} committed={} offered={} \
                 accepted={} us={} plan_us={} stage_us={} sync_us={} read_us={} \
                 commit_us={} apply_us={} idle_us={:?} pre_us={} arm_us={} postsync_frames={} \
                 tok_per_s={:.2}",
                graph_name,
                launch_submitted.len(),
                emitted,
                committed,
                offered,
                accepted,
                round_micros,
                timings.plan_us,
                self.spec_stage_us,
                self.spec_sync_us,
                self.spec_read_us,
                timings.commit_us,
                apply_us,
                idle.idle_us,
                idle.pre_us,
                idle.arm_us,
                self.spec_frames_built_after_sync,
                emitted as f64 * 1_000_000.0 / round_micros as f64
            );
        }
        Ok(!retried)
    }

    /// The submission sequence one wave must stage.
    ///
    /// A recorded round's `sequence` must be greater than the lane's last
    /// committed sequence. MTP prefills stage their own sequence prefix from the
    /// ladder (not from `Serving::submission`), so a lane's admission record can
    /// be ahead of the shared counter. One spec launch stages one
    /// `submission_sequence` for every row, so use the maximum of the counter and
    /// every live lane's last record, then advance.
    pub(crate) fn wave_sequence(&self, lanes: &[crate::mtp_serve::ServingLane]) -> i64 {
        spec_wave_sequence(self.submission, lanes)
    }

    /// Stage and launch one speculative wave, then read its completion table
    /// and per-lane pending words. `plan.submitted` names the mask in compact
    /// submission-row order; row `r` is that lane's slice of the frame.
    ///
    /// `prepare_next` overlaps the leader's next candidate search with this
    /// device launch, not the next world vote or a successor H2D copy.
    #[allow(clippy::type_complexity)]
    pub(crate) fn stage_spec_wave(
        &mut self,
        plan: &crate::mtp_serve::RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        group: &[Live],
        trace_step: i64,
        execution_rows: u64,
        prepare_next: bool,
    ) -> Result<(
        ember_core::completion::RecordLayout,
        usize,
        Vec<u8>,
        Vec<i64>,
    )> {
        if lanes.len() != group.len() {
            anyhow::bail!(
                "{} speculative lane(s) for {} serving lane(s)",
                lanes.len(),
                group.len()
            );
        }
        let t_round = std::time::Instant::now();
        // The sequential path builds this round's frame after the previous
        // round's sync. The counter is the recorded-round test's witness that
        // the host-boundary path performs no such build in its post-sync tail.
        self.note_spec_frame_built(false);
        // The PLE mailbox is read by packed verification row, not by graph
        // width: a host-allocated wave with different per-lane lengths consumes
        // the sum. A device-prefix graph allocates inside its captured `P`, so
        // `P` is the mailbox bound; `ple_rows` makes that choice.
        self.mtp_fetch_ple(plan.ple_rows().max(1))?;
        // Every launch stages `submission_sequence`; the device requires it
        // to advance past the lane's last committed record. The prefill
        // ladder's sequence is not part of `Serving::submission` (MTP
        // prefills do not use the dense counter), so take the maximum of
        // that counter and every live lane's last record. A new lane that
        // joined later can have a lower admission sequence than an older
        // lane's last round; one shared sequence must exceed both.
        let seq = self.wave_sequence(lanes);
        let (frame, _report) =
            self.build_spec_wave_frame(plan, lanes, group, execution_rows, seq)?;
        // A token-mapped Engram consumer reads the rows its captured program
        // hashes, compactly in packed-token order. The host can place a pending
        // row exactly only when that order is one position per lane (a
        // width-one continuation) or there is one lane (packed position 0);
        // the draft positions of a wide round are device-owned, and the
        // reference fills them from its mailbox (`helios/src/engram.rs`). Stage
        // the pending rows before the launch, like the single-round path; the
        // old request-window read-ahead wrote prompt rows into these positions
        // and rebuilt an O(context) staging on every round.
        // Stage the frame with asynchronous copies on the serving stream. A
        // synchronous `copy_htod` per write is one host round trip per buffer;
        // the launch is enqueued on the same stream behind these copies, so a
        // single sync after the launch is enough. The source bytes stay alive
        // (frame data and the zero fallbacks) until that sync.
        // `enqueue_spec_frame` returns the zero-fallback buffers its async
        // copies read; keep them (with the frame) bound until after the
        // `stream_sync` below — `cuMemcpyHtoDAsync` may read a source until
        // the stream is synchronised.
        let staged_zeros = self.enqueue_spec_frame(&frame)?;
        let exec = self.ensure_built(&plan.named.name, false, None, None)?;
        self.submission = seq;
        if std::env::var("EMBER_TRACE_BATCH").is_ok() {
            serve_out!(
                "[ batch ] spec step {trace_step} graph {} lanes {} submitted {:?} lengths {:?} slots {:?}",
                plan.named.name,
                plan.submitted.len(),
                plan.submitted
                    .iter()
                    .map(|&index| group[index].slot)
                    .collect::<Vec<_>>(),
                plan.lengths,
                group.iter().map(|lane| lane.slot).collect::<Vec<_>>()
            );
        }
        let stage_us = u64::try_from(t_round.elapsed().as_micros()).unwrap_or(u64::MAX);
        let t_launch = std::time::Instant::now();
        let engram_tokens = if self.engram_full() && self.engram_consumes(&plan.named.name) {
            plan.named.graph.packed
        } else {
            0
        };
        let _ticket =
            self.launch_with_engram(exec, &plan.named.name, seq, engram_tokens, engram_tokens)?;
        // The idle window this round inherited: from the previous round's
        // observed end to this launch. It is read before the sync below moves
        // `spec_ready_at` to this round's own end.
        let launched_at = std::time::Instant::now();
        self.spec_idle = idle_window(self.spec_ready_at, t_round, launched_at);
        if prepare_next {
            self.prepare_wide_successor(group);
        }
        let waited = self.s.cuda.stream_sync(self.stream);
        self.spec_boundary_waits.serving_syncs =
            self.spec_boundary_waits.serving_syncs.saturating_add(1);
        // The graph's last write retires at the sync's return: the readbacks,
        // the commit and every later boundary cost sit inside the next
        // round's `idle_us`.
        self.spec_ready_at = Some(std::time::Instant::now());
        self.finish_engram_after(waited)?;
        // The sync proved the staging copies consumed; the zero fallbacks
        // (and the frame) may retire now.
        drop(staged_zeros);
        let sync_us = u64::try_from(t_launch.elapsed().as_micros()).unwrap_or(u64::MAX);
        // Exactly one dump per speculative launch, taken from this launch's
        // bytes after its sync and before the PLE read-ahead can touch the
        // plane. A packed round therefore adds one `LDump[n]` line, so the
        // builder can pair the verified-position window with the round by
        // launch order next to a dense step's dump. Disabled costs a branch.
        if self.logits_dump.is_some() {
            self.dump_logits()?;
        }
        self.serve_ple();
        // One copy of the completion table for the whole wave. Every lane in
        // this launch wrote the same frame; the row key is the physical request
        // slot staged into `row_slot_ids`. A copy in which a submitted lane's
        // row is not a later publication for that lane is copied again, with
        // the pending words, before the commit refuses it.
        let t_read = std::time::Instant::now();
        self.spec_boundary_waits.readbacks = self.spec_boundary_waits.readbacks.saturating_add(1);
        let copy = || -> Result<_> {
            let (layout, frame_index, table) = crate::session::read_completion_table(&self.s)?;
            let pending: Vec<i64> = group
                .iter()
                .map(|lane| crate::session::read_pending(&self.s, lane.slot))
                .collect();
            Ok((layout, frame_index, table, pending))
        };
        let stale = |(layout, frame, table, _): &(
            ember_core::completion::RecordLayout,
            usize,
            Vec<u8>,
            Vec<i64>,
        )| {
            plan.lengths
                .iter()
                .zip(lanes.iter().zip(group))
                .filter(|(length, (lane, live))| {
                    length.is_some()
                        && usize::try_from(live.slot).is_ok_and(|slot| {
                            !crate::session::round_row_follows(
                                table,
                                layout,
                                *frame,
                                slot,
                                lane.lane.generation,
                                lane.lane.last_sequence,
                            )
                        })
                })
                .count()
        };
        let (layout, frame_index, table, pending) =
            crate::session::settle_read("spec-wave", copy()?, stale, copy)?;
        self.spec_boundary_waits.readbacks = self
            .spec_boundary_waits
            .readbacks
            .saturating_add(u32::try_from(group.len()).unwrap_or(u32::MAX));
        self.spec_stage_us = stage_us;
        self.spec_sync_us = sync_us;
        self.spec_read_us = u64::try_from(t_read.elapsed().as_micros()).unwrap_or(u64::MAX);
        Ok((layout, frame_index, table, pending))
    }

    /// Publish one committed speculative outcome for its own lane only.
    ///
    /// The sidecar lane is the transaction's result; no raw record value is
    /// read here. `Lane::text` may be shorter than the previous round when a
    /// host stop truncated an already-published tail, so the answer is replaced
    /// rather than extended.
    pub(crate) fn apply_mtp_commit(
        &mut self,
        live: &mut Live,
        outcome: &crate::mtp_serve::CommitOutcome,
        trace_step: i64,
        graph: &str,
    ) -> Result<()> {
        apply_mtp_outcome(
            live,
            outcome,
            &self.tokenizer,
            &mut self.metrics,
            trace_step,
            graph,
        )
    }

    /// Run one dense step per exact-width group and return every lane that
    /// finished. The groups partition `live` in order; a lane that finishes in
    /// one group is returned once, and survivors keep their physical `slot`.
    ///
    /// A step with more than one group uses [`dense_step_schedule`]'s
    /// pipelined order when the completion table has one frame per group:
    /// every group is enqueued before the first group's drain, so the device
    /// computes group 2 while the host commits group 1. The groups, their
    /// order and the staged bytes are unchanged; only the point at which each
    /// launch is issued moves. Too few frames, a logits dump, a logprob lane
    /// or the `EMBER_NO_DENSE_PREFETCH` control keeps the sequential order.
    pub(crate) fn decode_dense_groups(
        &mut self,
        live: &mut Vec<Live>,
        launches: &[crate::decode_cover::CoverLaunch],
        trace_step: i64,
    ) -> Result<Vec<Live>> {
        debug_assert_eq!(
            launches.iter().map(|launch| launch.live).sum::<usize>(),
            live.len()
        );
        let pipeline = self.dense_groups_pipeline(live, launches.len());
        let schedule = dense_step_schedule(launches.len(), false, pipeline);
        let mut slots: Vec<Option<Live>> = std::mem::take(live).into_iter().map(Some).collect();
        let mut launched: Vec<Option<LaunchedDenseGroup>> =
            (0..launches.len()).map(|_| None).collect();
        let mut done = Vec::new();
        let mut start = 0usize;
        for action in schedule {
            match action {
                DenseStepAction::Launch(group) => {
                    let launch = launches[group];
                    let indices: Vec<usize> = (start..start + launch.live).collect();
                    start += launch.live;
                    // Finished lanes leave the group vector, so recover each
                    // survivor's physical row by its stable `slot` rather than
                    // by position.
                    let keyed: Vec<(i64, usize)> = indices
                        .iter()
                        .map(|&index| {
                            let slot = slots[index].as_ref().expect("a group lane is present").slot;
                            (slot, index)
                        })
                        .collect();
                    let group_live: Vec<Live> = indices
                        .iter()
                        .map(|&index| slots[index].take().expect("a group lane is present"))
                        .collect();
                    let graph = match self.dense_step_graph(group_live.len(), Some(launch.width)) {
                        Ok(graph) => graph,
                        Err(error) => {
                            restore_dense_groups(
                                self,
                                &mut slots,
                                &mut launched,
                                group_live,
                                keyed,
                            );
                            *live = slots.into_iter().flatten().collect();
                            // Lanes an earlier group already finished are
                            // not in `slots` any more. Return them to the
                            // wave too: the abort must answer them (and spend
                            // any rank-local fact) instead of dropping them
                            // with a closed socket.
                            live.append(&mut done);
                            return Err(error);
                        }
                    };
                    let refs: Vec<&Live> = group_live.iter().collect();
                    // The first group stages on an idle stream; every later
                    // pipelined group is enqueued behind the previous launch
                    // and records its own event, so its drain never waits for
                    // a later group. The sequential control keeps the old
                    // stream sync.
                    match self.launch_dense_step(
                        &refs,
                        &graph,
                        trace_step,
                        0,
                        self.submission + 1,
                        pipeline && group > 0,
                        pipeline,
                    ) {
                        Ok((inflight, pending_input)) => {
                            launched[group] = Some(LaunchedDenseGroup {
                                inflight,
                                pending_input,
                                lanes: group_live,
                                keyed,
                            });
                        }
                        Err(error) => {
                            restore_dense_groups(
                                self,
                                &mut slots,
                                &mut launched,
                                group_live,
                                keyed,
                            );
                            *live = slots.into_iter().flatten().collect();
                            // Lanes an earlier group already finished are
                            // not in `slots` any more. Return them to the
                            // wave too: the abort must answer them (and spend
                            // any rank-local fact) instead of dropping them
                            // with a closed socket.
                            live.append(&mut done);
                            return Err(error);
                        }
                    }
                }
                DenseStepAction::Drain(group) => {
                    let Some(LaunchedDenseGroup {
                        inflight,
                        pending_input,
                        mut lanes,
                        keyed,
                    }) = launched[group].take()
                    else {
                        continue;
                    };
                    match self.drain_dense_group(inflight, pending_input, &mut lanes, trace_step) {
                        Ok(finished) => {
                            done.extend(finished);
                            for lane in lanes {
                                let at = keyed
                                    .iter()
                                    .position(|(slot, _)| *slot == lane.slot)
                                    .expect("a survivor keeps its physical slot");
                                let (_, index) = keyed[at];
                                slots[index] = Some(lane);
                            }
                        }
                        Err(error) => {
                            // The failed drain already abandoned its own
                            // launch (`drain_dense_group`). Every remaining
                            // pipelined group is undrained and therefore
                            // unproven, so `restore_dense_groups` retains its
                            // record (staged frame and pages) before the lanes
                            // return to the wave; the abort then answers them
                            // and releases their leases into the frozen pool.
                            restore_dense_groups(self, &mut slots, &mut launched, lanes, keyed);
                            *live = slots.into_iter().flatten().collect();
                            // Lanes an earlier group already finished are
                            // not in `slots` any more. Return them to the
                            // wave too: the abort must answer them (and spend
                            // any rank-local fact) instead of dropping them
                            // with a closed socket.
                            live.append(&mut done);
                            return Err(error);
                        }
                    }
                }
                DenseStepAction::Prefetch => {
                    // A split ladder keeps its per-step launch count;
                    // only the successor scheduler step prefetches.
                }
            }
        }
        *live = slots.into_iter().flatten().collect();
        Ok(done)
    }
}

/// The host-boundary redesign's speculative path: one round in flight, the
/// next round's board rendezvous, plan and frame staged while the device runs.
///
/// This block is the successor to [`Serving::decode_spec_wave`] for the
/// single-lane steady state. Everything here is host work: the board call, the
/// plan, the frame build, the H2D copies and the Engram ticket. The device
/// still sees one launch at a time and the same captured graph; no second
/// executable is created.
impl Serving {
    /// Run the boot's three-build probe for every captured speculative graph.
    ///
    /// A graph whose frame moves with the accepted count or the pending token
    /// cannot be staged before the round commits. Those graphs keep today's
    /// post-sync order, and the boot line says which they are. The probe builds
    /// and drops host frames only; it launches nothing and needs no session.
    pub(crate) fn probe_spec_frames(&mut self) {
        let Some(catalog) = self.mtp_catalog.clone() else {
            return;
        };
        if !self.mtp {
            return;
        }
        let mut independent = 0usize;
        let mut bound: Vec<String> = Vec::new();
        let mut unprobed: Vec<String> = Vec::new();
        // A speculative frame's page tables are staged from the request's
        // window, and an empty window stages no page row at all. Probe with a
        // window as wide as the package's page-table row, filled with one
        // valid id: every graph then stages every input, so a skipped
        // `page_tables` cannot masquerade as a counter-bound graph.
        let page_row = usize::try_from(self.page_table_reach).unwrap_or(1).max(1);
        let pages = vec![1i32; page_row];
        for named in catalog.graphs() {
            let width = named.graph.width.max(1);
            let lane = crate::contract_stage::SpecStageLane {
                row: 0,
                slot: 0,
                state_slot: 1,
                generation: 1,
                consumed: 0,
                length: width,
                pending: 1,
                pages: &pages,
                seed: 0,
                top_k: 1,
                eos_count: 0,
            };
            let verdict = crate::contract_spec::speculative_frame_outcome_independence(
                &self.contracts,
                &self.s.plan,
                &named.name,
                lane,
                1,
                16,
                &ember_core::stage::Sampling::default(),
                &self.eos,
                catalog.execution_rows_for(named),
            );
            match verdict {
                Ok(crate::contract_spec::SpecFrameOutcome::Independent) => {
                    independent += 1;
                    self.spec_frame_probe.insert(
                        named.name.clone(),
                        Some(crate::contract_spec::SpecFrameOutcome::Independent),
                    );
                }
                Ok(outcome) => {
                    bound.push(format!("{}={outcome:?}", named.name));
                    self.spec_frame_probe
                        .insert(named.name.clone(), Some(outcome));
                }
                Err(error) => {
                    unprobed.push(format!("{}={error:#}", named.name));
                    self.spec_frame_probe.insert(named.name.clone(), None);
                }
            }
        }
        if !bound.is_empty() || !unprobed.is_empty() {
            serve_out!(
                "[  boot  ] Spec stage.  {} graph(s) bind the outcome counters and {} could not \
                 be probed; those keep the post-sync order: {} {}",
                bound.len(),
                unprobed.len(),
                bound.join(", "),
                unprobed.join(", "),
            );
        } else if independent > 0 {
            serve_out!(
                "[  boot  ] Spec stage.  {independent} captured graph(s) stage an \
                 outcome-independent frame; the next round's board, plan and arm run while the \
                 device holds the current one"
            );
        }
    }

    /// Whether a captured graph may have its successor frame staged before the
    /// current round commits. The default is off until the three-build probe
    /// has answered `Independent`; `None` is a probe failure, not a pass.
    pub(crate) fn spec_frame_is_outcome_independent(&self, graph: &str) -> bool {
        matches!(
            self.spec_frame_probe.get(graph),
            Some(Some(crate::contract_spec::SpecFrameOutcome::Independent))
        )
    }

    /// The first fact that keeps a live set on today's post-sync order.
    ///
    /// The pipeline is deliberately narrow: exactly one speculative lane, no
    /// joining or prepared join, no diagnostic timing modes, no host sink that
    /// reads the round's record, and no pooled lease (a page growth is a
    /// boundary decision this path would have to stage one round late). The
    /// string is the reason a caller can print for `EMBER_TRACE_OVERLAP`; the
    /// current call site only distinguishes a refusal from the staged path.
    pub(crate) fn spec_pipeline_refusal(&self, live: &[Live]) -> Option<&'static str> {
        if live.len() != 1 {
            return Some("not a single-lane step");
        }
        if self.deterministic {
            return Some("deterministic mode removes every overlap");
        }
        if self.s.session.is_none() {
            return Some("a CPU replay has no device round");
        }
        if self.logits_dump.is_some() {
            return Some("a logits dump reads the round's bytes after its sync");
        }
        if self.admission_join_active || !self.prepared_joins.is_empty() {
            return Some("a joining lane needs the boundary's plan");
        }
        let lane = &live[0];
        if lane.gone || lane.done {
            return Some("the lane is already finished");
        }
        let Some(sidecar) = lane.mtp.as_ref() else {
            return Some("the lane is dense");
        };
        if sidecar.force_width_one || sidecar.width_one() {
            return Some("the lane is pinned to width one");
        }
        if lane.logprobs.is_some() || lane.grammar.is_some() {
            return Some("a logprob or grammar lane reads the record on the host");
        }
        if lane.pool_lease.is_some() || self.kv_pool.is_some() {
            return Some("a pooled lane may grow its page table at the boundary");
        }
        if self.spec_next_step.is_none() {
            return Some("no next boundary step was announced");
        }
        if self.spec_inflight {
            return Some("a round is already in flight");
        }
        self.spec_pipeline_round_refusal(lane)
    }

    /// The world-plan half of [`Self::spec_pipeline_refusal`]: the facts that
    /// decide whether this boundary has a round the staged path may launch.
    ///
    /// [`Self::staged_boundary`] is the one decision the pipeline also makes:
    /// a staged successor is this boundary's round when the prepared plan was
    /// installed, or when a fresh plan names the same planned round; it must
    /// still cover the lane and fit its post-commit ceiling. When it does not,
    /// the plan's carried round is the fallback; when the plan names none, the
    /// boundary takes the grouped serial path. A plan without a round is
    /// therefore never a request failure, and a steady staged boundary never
    /// enters the fence.
    ///
    /// The boot's three-build probe is the other gate: a package whose next
    /// frame reads the accepted count or the pending token keeps today's
    /// post-sync order for the whole boot. The round itself is the world
    /// plan's (`StepPlan::spec_round`): a rank stages the carried graph and
    /// lengths, never a rung it derived from its own table.
    pub(crate) fn spec_pipeline_round_refusal(&self, lane: &Live) -> Option<&'static str> {
        if self.spec_staged.is_some() && self.staged_boundary(lane) == StagedBoundary::Launch {
            return None;
        }
        match self.spec_round.as_ref() {
            Some(round) if self.spec_frame_is_outcome_independent(&round.named.name) => None,
            Some(_) => Some("the next frame binds an outcome counter"),
            None => Some("the world plan named no speculative round"),
        }
    }

    /// The round one lane would stage, planned from `costs`.
    ///
    /// `costs` is the only table the decision may read: the leader's live
    /// table when its step report decides the round, and never a follower's
    /// copy. The plan carries that decision to every rank
    /// (`StepPlan::spec_round`), so no rank re-derives a rung from a table the
    /// leader has already advanced.
    pub(crate) fn spec_round_plan_for(
        &self,
        catalog: &crate::mtp_serve::SpeculativeCatalog,
        lane: &Live,
        costs: &crate::mtp_serve::RoundCosts,
    ) -> Result<crate::mtp_serve::RoundPlan> {
        let mut sidecar = lane
            .mtp
            .clone()
            .ok_or_else(|| anyhow::anyhow!("a dense lane reached the speculative pipeline"))?;
        sidecar.seed_forecast(&self.mtp_forecast_prior, sidecar.lane.generated as u32);
        let plan = catalog
            .plan_with_costs(std::slice::from_ref(&sidecar), &self.mtp_policy, costs)
            .context("planning a pipelined MTP round")?;
        Ok(plan)
    }

    /// Build one round's frame, enqueue its staging pass and arm its Engram
    /// ticket. `during_flight` selects the staging stream and the Engram
    /// prefetch; the wave's first round keeps today's serving-stream order.
    fn stage_spec_round(
        &mut self,
        plan: &crate::mtp_serve::RoundPlan,
        lane: &Live,
        catalog: &crate::mtp_serve::SpeculativeCatalog,
        during_flight: bool,
    ) -> Result<StagedSpecRound> {
        let stage_began = std::time::Instant::now();
        let sidecar = lane
            .mtp
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("a dense lane reached the speculative stager"))?;
        // The PLE mailbox is written by the previous launch, so its rows can
        // only be fetched after that launch's sync. A first round (staged on
        // the serving stream, after the sequential path's sync) fetches here;
        // a successor fetches in `decode_spec_pipeline` after its predecessor's
        // sync, because during the device window the mailbox is still being
        // written.
        if !during_flight {
            let rows = plan.ple_rows().max(1);
            self.mtp_fetch_ple(rows)?;
        }
        let length = plan.lengths[0]
            .ok_or_else(|| anyhow::anyhow!("the live MTP lane planned no inputs"))?;
        if length == 0 || length > plan.named.graph.width {
            anyhow::bail!(
                "the staged plan reserves {length} input(s) outside {}'s 1..={} width",
                plan.named.name,
                plan.named.graph.width
            );
        }
        let execution_rows = catalog.execution_rows_for(&plan.named);
        let state_slot = crate::contract_stage::speculative_state_slot(lane.slot, execution_rows);
        let sequence = self.wave_sequence(std::slice::from_ref(sidecar));
        let t_frame = std::time::Instant::now();
        let (frame, report) = crate::contract_stage::speculative_round(
            &self.contracts,
            &self.s.plan,
            &plan.named.name,
            crate::contract_stage::SpecStageLane {
                row: 0,
                slot: lane.slot,
                state_slot,
                generation: sidecar.lane.generation,
                consumed: sidecar.lane.consumed as i64,
                length,
                pending: sidecar.lane.pending.map(i64::from).unwrap_or(-1),
                pages: &lane.pages,
                seed: lane.sampling.seed,
                top_k: lane.sampling.top_k,
                eos_count: sidecar.device_eos_count(),
            },
            sequence,
            lane.budget,
            &lane.sampling,
            &self.eos,
            execution_rows,
        )?;
        let frame_us = micros(t_frame);
        let builds_before = self.graph_builds;
        let exec = self.ensure_built(&plan.named.name, false, None, None)?;
        let (zeros, staged, upload_event, engram) = if during_flight {
            let upload = match self.spec_upload_stream {
                Some(stream) => stream,
                None => {
                    let stream = self.s.cuda.stream_create()?;
                    self.spec_upload_stream = Some(stream);
                    stream
                }
            };
            let consumer = self.spec_consumer_event()?;
            self.s.cuda.stream_wait_event(upload, consumer)?;
            let zeros = self.enqueue_spec_frame_on(&frame, upload)?;
            let event = self.spec_upload_event()?;
            self.s.cuda.event_record(event, upload)?;
            let engram = if self.engram_full() && self.engram_consumes(&plan.named.name) {
                let tokens = self.engram_rows_for(&plan.named.name)?;
                // The serial and packed-wave paths pass this captured extent
                // directly. The contract fallback must agree with it: a
                // different count would upload a grid the graph does not hash.
                debug_assert_eq!(tokens, plan.named.graph.packed);
                let live_tokens = plan.named.graph.packed;
                let generation =
                    self.begin_engram_delivery(&plan.named.name, sequence, tokens, live_tokens)?;
                generation.map(|generation| {
                    self.engram_delivery
                        .as_ref()
                        .expect("an armed delivery owns the guard")
                        .guard(generation)
                })
            } else {
                None
            };
            (zeros, Some(frame), Some(event), engram)
        } else {
            let zeros = self.enqueue_spec_frame(&frame)?;
            (zeros, Some(frame), None, None)
        };
        self.note_spec_frame_built(during_flight);
        Ok(StagedSpecRound {
            plan: plan.clone(),
            graph: plan.named.name.clone(),
            sequence,
            frame: report.frame,
            lengths: plan.lengths.clone(),
            slots: vec![usize::try_from(lane.slot).unwrap_or(usize::MAX)],
            generations: vec![sidecar.lane.generation],
            exec,
            staged,
            zeros,
            engram,
            ticket: None,
            upload_event,
            stage_began,
            launched_at: stage_began,
            plan_us: 0,
            stage_us: frame_us,
            builds_before,
            queued: false,
            launch_us: 0,
        })
    }

    /// The staging stream's consumer event: recorded after the current launch,
    /// so the successor's H2D copies wait for the graph that reads the same
    /// input planes. The event is created once and reused; the context frees it.
    pub(super) fn spec_consumer_event(&mut self) -> Result<u64> {
        if let Some(event) = self.spec_consumer_event {
            return Ok(event);
        }
        let event = self.s.cuda.event_create_disable_timing()?;
        self.spec_consumer_event = Some(event);
        // The name must read as the launch's completion: the event is recorded
        // by `submit_spec_round` after every launch, never at creation.
        Ok(event)
    }

    /// The staging stream's completion event, waited on by the serving stream
    /// immediately before the successor launch. Created once, reused.
    fn spec_upload_event(&mut self) -> Result<u64> {
        if let Some(event) = self.spec_upload_event {
            return Ok(event);
        }
        let event = self.s.cuda.event_create_disable_timing()?;
        self.spec_upload_event = Some(event);
        Ok(event)
    }

    /// Launch the staged round and keep exactly-one-in-flight as an assertion,
    /// not a comment.
    pub(crate) fn launch_staged_spec_round(
        &mut self,
        mut staged: StagedSpecRound,
        lane: &Live,
    ) -> Result<()> {
        assert!(
            !self.spec_inflight && self.spec_queue.round.is_none(),
            "exactly one speculative round may be in flight"
        );
        debug_assert!(
            lane.mtp.is_some(),
            "a staged speculative launch names a sidecar lane"
        );
        // The previous round's post-sync tail must be complete: its read and
        // commit happened, and this launch is its one allowed successor. A
        // missing read or commit is a typed failure, not a silently reordered
        // round.
        if self.spec_post_sync_tail.has_read() {
            self.spec_post_sync_tail.launch()?;
            self.spec_post_sync_tail.reset()?;
        }
        let launched_at = self.submit_spec_round(&mut staged)?;
        let previous = self.spec_ready_at;
        let post_sync = self.spec_post_sync_start.unwrap_or(staged.stage_began);
        self.spec_idle = idle_window(previous, post_sync, launched_at);
        self.spec_inflight = true;
        self.spec_post_sync_launches = self.spec_post_sync_launches.saturating_add(1);
        self.spec_inflight_round = Some(staged);
        Ok(())
    }

    /// Put `staged` on the serving stream: order it behind its staging pass,
    /// launch `staged.exec` with its Engram ticket, and record the consumer
    /// event the next staging pass waits on. Returns the instant the launch
    /// call came back.
    pub(super) fn submit_spec_round(
        &mut self,
        staged: &mut StagedSpecRound,
    ) -> Result<std::time::Instant> {
        if let Some(event) = staged.upload_event {
            self.s.cuda.stream_wait_event(self.stream, event)?;
        }
        self.submission = staged.sequence;
        let graph = staged.graph.clone();
        let engram_tokens = if self.engram_full() && self.engram_consumes(&graph) {
            staged.plan.named.graph.packed
        } else {
            0
        };
        let t_launch = std::time::Instant::now();
        let ticket = match staged.engram.take() {
            Some(guard) => self.launch_with_engram_armed(staged.exec, &graph, guard)?,
            None => self.launch_with_engram(
                staged.exec,
                &graph,
                staged.sequence,
                engram_tokens,
                engram_tokens,
            )?,
        };
        staged.launch_us = micros(t_launch);
        // Record the consumer edge the successor's staging stream waits on.
        // It is after this launch on the serving stream, so a copy cannot race
        // this graph's reads of the input planes.
        let consumer = self.spec_consumer_event()?;
        self.s.cuda.event_record(consumer, self.stream)?;
        let launched_at = std::time::Instant::now();
        staged.ticket = ticket;
        staged.launched_at = launched_at;
        Ok(launched_at)
    }

    /// Fence a staged round that will never launch.
    ///
    /// The H2D copies were enqueued on the staging stream; the host source
    /// bytes must not be freed before they complete. The serving stream is
    /// ordered behind the staging event and the bytes are retained until
    /// [`Self::reap_fenced_specs`] proves the copies complete, so the host does
    /// not block on the staging stream. The Engram guard is aborted here: that
    /// is the delivery's only legal disposition for an unlaunched frame.
    pub(crate) fn abandon_staged_spec_round(&mut self) -> Result<()> {
        let Some(staged) = self.spec_staged.take() else {
            return Ok(());
        };
        self.fence_staged_round(staged)
    }

    /// Prepare the next boundary's plan and the successor round while the
    /// current round is on the device. Returns `None` when the lane is about
    /// to spend its budget and the board/arm would be wasted.
    pub(super) fn prepare_spec_successor(
        &mut self,
        lane: &Live,
        catalog: &crate::mtp_serve::SpeculativeCatalog,
    ) -> Result<Option<StagedSpecRound>> {
        let Some(step) = self.spec_next_step else {
            return Ok(None);
        };
        let sidecar = lane
            .mtp
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("a dense lane reached the successor stager"))?;
        let width = catalog.max_drafts().saturating_add(1);
        if sidecar.lane.generated.saturating_add(width) >= lane.budget as usize {
            return Ok(None);
        }
        let t_plan = std::time::Instant::now();
        // The board runs first: it installs rank 0's live table as the world
        // table and carries the round rank 0 chose from it
        // (`StepPlan::spec_round`). Planning the successor before this install
        // let the leader read samples its peers did not have yet, which is the
        // wave-2 launch-gate identity mismatch.
        let plan = self.prepare_step_plan(
            std::slice::from_ref(lane),
            step,
            &self.spec_next_pool.clone(),
        )?;
        let plan_us = micros(t_plan);
        let _ = plan;
        let Some(round) = self.spec_round.take() else {
            return Ok(None);
        };
        if !self.spec_frame_is_outcome_independent(&round.named.name) {
            return Ok(None);
        }
        let mut staged = self.stage_spec_round(&round, lane, catalog, true)?;
        staged.plan_us = plan_us;
        Ok(Some(staged))
    }

    /// Price a successor while the device runs. The full post-commit board
    /// still runs once: only the expensive graph search is projected. A peer
    /// never branches on this cache and no shared device plane is touched.
    pub(crate) fn prepare_wide_successor(&mut self, lanes: &[Live]) {
        if let Some(step) = self.spec_next_step {
            if self.is_leader() && self.spec_next_pool.is_empty() {
                let projected = self.wide_cohort_plan(lanes);
                self.projected_wide =
                    projected.map(|plan| (self.generation, step, std::sync::Arc::new(plan)));
            }
        }
    }

    /// Run one pipelined speculative round for a single live lane.
    ///
    /// The first round of a wave has no predecessor, so its frame is staged on
    /// the serving stream exactly as today. Every later round launches the
    /// frame staged during the previous round's device window. Its own
    /// successor is prepared before the sync, so the board, the plan and the
    /// arm never sit in the post-sync path, and is launched behind it when
    /// every rank can ([`Self::finish_spec_round`]).
    pub(crate) fn decode_spec_pipeline(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
    ) -> Result<Vec<Live>> {
        let catalog = self.mtp_catalog.clone().ok_or_else(|| {
            anyhow::anyhow!("a speculative lane reached the batch without a catalog")
        })?;
        let lane = live
            .pop()
            .ok_or_else(|| anyhow::anyhow!("the speculative pipeline needs one lane"))?;
        debug_assert!(live.is_empty(), "the pipeline runs one lane at a time");
        {
            if self.spec_inflight {
                anyhow::bail!("exactly one speculative round may be in flight");
            }
            // The boundary runs the round its world plan names. The staged
            // successor is launched when it is that round: either the plan that
            // prepared it is the boundary's plan (`spec_prepared_step_used`), or
            // a fresh plan names the same planned round. Otherwise it is fenced
            // and the round is staged now from the plan.
            let mut staged = self.take_staged_boundary(&lane)?;
            let planned = self.spec_round.take();
            if let (Some(staged), Some(planned)) = (staged.as_ref(), planned.as_ref()) {
                debug_assert!(
                    planned.named.name == staged.graph && planned.lengths == staged.lengths,
                    "the world plan and the staged successor must name one round: \
                     plan {} / staged {}",
                    planned.named.name,
                    staged.graph
                );
            }
            if staged.is_none() {
                let Some(round) = planned else {
                    // The plan gave this boundary no round. Nothing has been
                    // launched: put the lane back and let `decode_spec_wave`
                    // run the grouped path, which plans from the installed
                    // world table. The prepared projection priced the round
                    // that is not there, so the next boundary takes a fresh
                    // board round.
                    self.prepared_step_plan = None;
                    self.spec_round = None;
                    live.push(lane);
                    return Err(anyhow::Error::new(SpecRoundMissing));
                };
                staged = Some(self.stage_spec_round(&round, &lane, &catalog, false)?);
            }
            let staged = staged.expect("a staged round exists");
            self.launch_staged_spec_round(staged, &lane)?;
            self.finish_spec_round(lane, live, Some(&catalog), trace_step, false)
        }
    }

    /// Wait out the round in flight, read its completion and commit it into
    /// `lane`: the pipeline's post-sync half.
    ///
    /// `behind` says a successor was launched behind this round. The serving
    /// stream then cannot be waited on without waiting for that successor too,
    /// so the round's end is its completion copy on the readback stream
    /// ([`Self::wait_spec_round`]). A lane this round ends is returned, and a
    /// round queued behind it is waited out and never read.
    pub(crate) fn settle_spec_round(
        &mut self,
        mut lane: Live,
        live: &mut Vec<Live>,
        trace_step: i64,
        behind: bool,
    ) -> Result<Vec<Live>> {
        self.spec_boundary_waits.serving_syncs =
            self.spec_boundary_waits.serving_syncs.saturating_add(1);
        let (waited, table) = match self.wait_spec_round(behind) {
            Ok(table) => (Ok(()), table),
            Err(error) => (Err(error), None),
        };
        self.finish_engram_after(waited)?;
        self.spec_inflight = false;
        let post_sync = std::time::Instant::now();
        self.spec_post_sync_start = Some(post_sync);
        self.spec_ready_at = Some(post_sync);
        // The PLE mailbox the round just wrote is readable now. Fetch the
        // successor's rows before its launch; this is the one host-side
        // input that cannot be armed during the device window, and why a
        // package whose rows the host serves never queues a launch.
        let ple_rows = self
            .spec_staged
            .as_ref()
            .map(|next| next.plan.ple_rows().max(1));
        if let Some(rows) = ple_rows {
            self.spec_boundary_waits.readbacks =
                self.spec_boundary_waits.readbacks.saturating_add(1);
            self.mtp_fetch_ple(rows)?;
        }
        let Some(inflight) = self.spec_inflight_round.take() else {
            anyhow::bail!("the in-flight round lost its staged record");
        };
        self.spec_post_sync_tail.read()?;
        self.spec_post_sync_reads = self.spec_post_sync_reads.saturating_add(1);
        let mut sidecar = lane
            .mtp
            .clone()
            .ok_or_else(|| anyhow::anyhow!("the pipelined lane lost its sidecar"))?;
        let read = self.read_spec_round(
            &inflight,
            lane.slot,
            table,
            sidecar.lane.generation,
            sidecar.lane.last_sequence,
        )?;
        let read_us = read.read_us;
        let record_trace = std::env::var("EMBER_TRACE_TOKENS").is_ok();
        inflight.plan.named.apply_commit_lag(&mut sidecar.limits);
        let records = crate::mtp_batch::WaveRecords::new(read.layout, &read.table);
        let wave = vec![crate::mtp_batch::WaveLane::submitted(
            inflight.frame,
            usize::try_from(lane.slot).unwrap_or(usize::MAX),
            read.pending,
        )];
        self.spec_post_sync_tail.commit()?;
        let commits = match crate::mtp_batch::commit_lanes(
            &inflight.plan,
            std::slice::from_mut(&mut sidecar),
            &wave,
            &records,
        ) {
            Ok(commits) => commits,
            Err(refusal) => {
                self.end_spec_pipeline()?;
                lane.failure = Some(anyhow::Error::new(refusal.clone()));
                lane.stopped = true;
                lane.done = true;
                lane.mtp = None;
                self.finish_pipeline_lane(&inflight, read_us)?;
                return Ok(vec![lane]);
            }
        };
        let Some(commit) = commits.into_iter().next() else {
            anyhow::bail!("the one-lane pipeline committed no row");
        };
        // The pipeline advances the lane now and publishes after the
        // successor launch; the round's counters are known here either
        // way, so the line does not depend on which tail runs when.
        if let crate::mtp_batch::LaneCommit::Committed(outcome) = &commit {
            self.note_round_graph(&inflight.graph);
            self.note_round_lane(
                lane.slot,
                outcome.publish.offered,
                outcome.publish.accepted,
                outcome.round_tokens,
            );
        }
        match commit {
            crate::mtp_batch::LaneCommit::Committed(outcome) => {
                let generated_after = u32::try_from(sidecar.lane.generated).unwrap_or(u32::MAX);
                let generated_before = generated_after
                    .saturating_sub(u32::try_from(outcome.round_tokens).unwrap_or(u32::MAX));
                let rejected = outcome.round_tokens > outcome.publish.accepted;
                let extent = crate::mtp_serve::survival_extent(
                    outcome.publish.offered,
                    outcome.publish.accepted,
                    rejected,
                );
                let survival = read
                    .survival
                    .as_ref()
                    .and_then(|rows| rows.first())
                    .filter(|row| !row.is_empty())
                    .and_then(
                        |row| match crate::mtp_serve::validate_survival(row, extent) {
                            Ok(()) => Some(row.as_slice()),
                            Err(error) => {
                                if record_trace {
                                    serve_out!(
                                        "[mtp] survival invalid graph={} error={error}; \
                                         learning offered/accepted",
                                        inflight.graph
                                    );
                                }
                                None
                            }
                        },
                    );
                sidecar.observe_round(
                    outcome.publish.offered,
                    outcome.publish.accepted,
                    rejected,
                    generated_after,
                    survival,
                );
                if let Some(values) = read.confidence.as_ref().and_then(|rows| rows.first()) {
                    sidecar.observe_confidence(
                        values,
                        inflight.plan.lengths[0].unwrap_or(0),
                        generated_before,
                    );
                    crate::mtp_serve::AcceptanceProfile::observe_population(
                        &mut self.mtp_forecast_prior,
                        values,
                        inflight.plan.lengths[0].unwrap_or(0),
                    );
                    self.mtp_forecast_observed = true;
                }
                lane.mtp = Some(sidecar);
                self.apply_mtp_commit(&mut lane, &outcome, trace_step, &inflight.graph)?;
                self.record_pipeline_round(
                    &inflight,
                    outcome.publish.offered,
                    outcome.publish.accepted,
                    outcome.round_tokens,
                    read_us,
                )?;
                // Same receipt rule as the grouped path, read after the
                // cost sample so the diagnostic's host time is not priced
                // into the width controller.
                if self.repeat_logits_candidate(&inflight.graph, 1, &inflight.plan.submitted) {
                    self.trace_repeat_lane(&lane, &outcome, &inflight.graph, "staged");
                }
                if lane.done || lane.stopped {
                    self.end_spec_pipeline()?;
                    return Ok(vec![lane]);
                }
            }
            crate::mtp_batch::LaneCommit::Idle => {
                lane.mtp = Some(sidecar);
                self.end_spec_pipeline()?;
                return Ok(vec![lane]);
            }
            crate::mtp_batch::LaneCommit::Refused(refusal) => {
                self.end_spec_pipeline()?;
                lane.failure = Some(anyhow::Error::new(refusal.clone()));
                lane.stopped = true;
                lane.done = true;
                lane.mtp = None;
                self.finish_pipeline_lane(&inflight, read_us)?;
                return Ok(vec![lane]);
            }
        }
        if lane.mtp.is_none() || lane.done {
            return Ok(vec![lane]);
        }
        // The next round is launched at the next call, not here: the batch
        // loop owns the boundary step, and the plan it installs must be the
        // prepared one. The lane stays live.
        live.push(lane);
        Ok(Vec::new())
    }

    /// Whether a staged successor still fits the lane's current legal ceiling.
    /// The frame is outcome-independent, but the budget/context ceiling is not:
    /// a successor staged for a longer remaining budget must not verify rows
    /// past the request's cap.
    fn staged_spec_still_legal(&self, staged: &StagedSpecRound, lane: &Live) -> bool {
        let Some(sidecar) = lane.mtp.as_ref() else {
            return false;
        };
        let Some(length) = staged.lengths.first().copied().flatten() else {
            return false;
        };
        let ceiling =
            ember_core::mtp::lane_ceiling(&sidecar.lane, &sidecar.limits, &staged.plan.named.graph);
        length >= 1 && length <= ceiling.max(1)
    }

    /// Whether this boundary's plan names the round `staged` carries.
    ///
    /// The prepared plan is the authority when the boundary installed it. A
    /// boundary that took a fresh plan (a changed page set, a joiner's plan, a
    /// new wave tag) names its round in `spec_round`; the staged successor is
    /// still this boundary's round when that planned round equals the one the
    /// staged frame was built from, because the frame was built from the same
    /// post-commit lane state the fresh plan priced. Only a genuine difference
    /// is a fence.
    pub(crate) fn staged_boundary_of(
        &self,
        staged: &StagedSpecRound,
        lane: &Live,
    ) -> StagedBoundary {
        if !staged.covers(lane) || !self.staged_spec_still_legal(staged, lane) {
            return StagedBoundary::Fence;
        }
        if !self.spec_frame_is_outcome_independent(&staged.graph) {
            return StagedBoundary::Fence;
        }
        if self.spec_prepared_step_used {
            return StagedBoundary::Launch;
        }
        match self.spec_round.as_ref() {
            Some(round) if round == &staged.plan => StagedBoundary::Launch,
            _ => StagedBoundary::Fence,
        }
    }

    /// Whether the prepared plan's round and any armed successor still fit
    /// this boundary's lanes.
    ///
    /// The plan prices its successor from the lane state before the previous
    /// round commits, and it can install a board decision and then decline to
    /// stage a frame for that graph. A boundary that reuses the plan must
    /// therefore validate the round the plan carries even when no frame is
    /// staged; a missing frame is not a pass. When a frame is staged, it must
    /// also still cover this lane and fit its post-commit ceiling.
    pub(crate) fn prepared_step_plan_fits(
        &self,
        plan: &crate::launch_plan::StepPlan,
        lives: &[Live],
    ) -> bool {
        let carried_fits = match plan.spec_round.as_ref() {
            None => true,
            Some(round) => matches!(lives, [lane] if self.round_fits_lane(round, lane)),
        };
        let staged_fits = match self.spec_staged.as_ref() {
            None => true,
            Some(staged) => matches!(
                lives,
                [lane] if staged.covers(lane) && self.staged_spec_still_legal(staged, lane)
            ),
        };
        carried_fits && staged_fits
    }

    /// Whether a round's reserved length still fits `lane`'s post-commit
    /// ceiling. This is the bound `mtp_batch::validate_plan` applies before a
    /// launch.
    fn round_fits_lane(&self, round: &RoundPlan, lane: &Live) -> bool {
        let Some(sidecar) = lane.mtp.as_ref() else {
            return false;
        };
        let Some(length) = round.lengths.first().copied().flatten() else {
            return false;
        };
        let ceiling =
            ember_core::mtp::lane_ceiling(&sidecar.lane, &sidecar.limits, &round.named.graph);
        length >= 1 && length <= ceiling
    }

    /// [`Self::staged_boundary_of`] for the armed successor, if any.
    pub(crate) fn staged_boundary(&self, lane: &Live) -> StagedBoundary {
        match self.spec_staged.as_ref() {
            Some(staged) => self.staged_boundary_of(staged, lane),
            None => StagedBoundary::Fence,
        }
    }

    /// Take the successor when it is this boundary's round; otherwise fence it.
    ///
    /// This is the one place a boundary abandons a staged successor, so the
    /// gate and the pipeline cannot disagree about it. A fence enqueues the
    /// serving-stream wait and retains the host bytes; it never calls
    /// `cuEventSynchronize` on the staging event.
    pub(crate) fn take_staged_boundary(&mut self, lane: &Live) -> Result<Option<StagedSpecRound>> {
        let Some(staged) = self.spec_staged.take() else {
            return Ok(None);
        };
        if self.staged_boundary_of(&staged, lane) == StagedBoundary::Launch {
            return Ok(Some(staged));
        }
        if std::env::var("EMBER_TRACE_BATCH").is_ok() {
            serve_out!(
                "[ batch ] spec fence staged {} lengths {:?} plan_round {} prepared_used={} slot {}",
                staged.graph,
                staged.lengths,
                self.spec_round
                    .as_ref()
                    .map_or("<none>", |round| round.named.name.as_str()),
                self.spec_prepared_step_used,
                lane.slot
            );
        }
        self.fence_staged_round(staged)?;
        Ok(None)
    }

    /// Enqueue the serving-stream wait that makes a staged round's copies
    /// harmless. Counted here, before the driver call, so the wait ledger also
    /// covers a CPU replay (which has no session and issues no driver call).
    fn enqueue_staging_fence(&mut self, event: u64) -> Result<()> {
        self.spec_boundary_waits.staging_stream_waits = self
            .spec_boundary_waits
            .staging_stream_waits
            .saturating_add(1);
        if self.s.session.is_none() {
            return Ok(());
        }
        self.s.cuda.stream_wait_event(self.stream, event)
    }

    /// Make a staged round's copies harmless without blocking the host.
    ///
    /// The copies are already queued on the staging stream behind the previous
    /// round's consumer event. The serving stream waits for their upload event,
    /// so the next dense or grouped launch cannot read the input planes until
    /// they complete. The host source bytes stay in `spec_fenced` until
    /// `event_query` proves the copies consumed them; the unlaunched round's
    /// Engram guard is aborted at once, so the delivery FIFO never keeps a
    /// ticket no launch will consume.
    pub(super) fn fence_staged_round(&mut self, mut staged: StagedSpecRound) -> Result<()> {
        drop(staged.engram.take());
        drop(staged.ticket.take());
        let Some(event) = staged.upload_event else {
            // A round staged on the serving stream has no queued copies.
            return Ok(());
        };
        // Keep the host bytes before the enqueue: if the driver refuses the
        // wait, the copies may still be queued and the bytes must not be freed.
        self.spec_fenced.push(staged);
        let waited = self.enqueue_staging_fence(event);
        if waited.is_ok() {
            self.reap_fenced_specs();
        }
        waited
    }

    /// Drop the fenced host bytes whose staging event has fired.
    ///
    /// `cuEventQuery` is non-blocking: a copy still queued keeps its round in
    /// `spec_fenced` for a later boundary, and a query the driver refuses (or a
    /// CPU replay with no session) also keeps the bytes, the conservative
    /// disposition.
    pub(crate) fn reap_fenced_specs(&mut self) {
        if self.spec_fenced.is_empty() {
            return;
        }
        let mut keep = Vec::with_capacity(self.spec_fenced.len());
        for staged in std::mem::take(&mut self.spec_fenced) {
            let consumed = match staged.upload_event {
                Some(event) if self.s.session.is_some() => {
                    self.s.cuda.event_query(event).unwrap_or(false)
                }
                Some(_) => false,
                None => true,
            };
            if consumed {
                drop(staged);
            } else {
                keep.push(staged);
            }
        }
        self.spec_fenced = keep;
    }

    fn abandon_moved_staged(&mut self, staged: StagedSpecRound) -> Result<()> {
        self.fence_staged_round(staged)
    }

    pub(crate) fn abandon_prepared_successor(&mut self) {
        if let Some(staged) = self.spec_staged.take() {
            let _ = self.fence_staged_round(staged);
        }
    }

    fn finish_pipeline_lane(&mut self, inflight: &StagedSpecRound, read_us: u64) -> Result<()> {
        let round_micros = inflight.launched_at.elapsed().as_micros();
        if std::env::var("EMBER_TRACE_TOKENS").is_ok() {
            serve_out!(
                "[ batch ] spec round graph {} lanes 1 rolled_back=1 read_us={} us={}",
                inflight.graph,
                read_us,
                u64::try_from(round_micros).unwrap_or(u64::MAX)
            );
        }
        Ok(())
    }

    /// Record one committed pipelined round in the arm and width tables.
    ///
    /// The sample's span starts at this round's launch, not at
    /// `inflight.stage_began`: a successor's frame is staged during the
    /// previous round's device window, so the staging clock reaches one round
    /// back and priced the steered arm near half its served rate. The launch
    /// instant is the start of the round the device actually ran.
    pub(crate) fn record_pipeline_round(
        &mut self,
        inflight: &StagedSpecRound,
        offered: usize,
        accepted: usize,
        emitted: usize,
        read_us: u64,
    ) -> Result<()> {
        let round_micros = inflight.launched_at.elapsed().as_micros();
        let kind = crate::mtp_serve::RoundKind::from_builds(
            self.graph_builds.saturating_sub(inflight.builds_before),
        );
        self.record_serial_spec_round(
            &inflight.graph,
            1,
            emitted,
            1,
            offered,
            accepted,
            u64::try_from(round_micros).unwrap_or(u64::MAX),
            kind,
        );
        if std::env::var("EMBER_TRACE_BATCH").is_ok() {
            let apply_us = u64::try_from(round_micros)
                .unwrap_or(u64::MAX)
                .saturating_sub(read_us);
            let idle = self.spec_idle;
            serve_out!(
                "[ batch ] spec round graph {} lanes 1 emitted {} committed=1 us={} plan_us={} \
                 stage_us={} sync_us={} read_us={} commit_us={} apply_us={} idle_us={:?} \
                 pre_us={} arm_us={} tok_per_s={:.2} queued={} launch_us={}",
                inflight.graph,
                emitted,
                u64::try_from(round_micros).unwrap_or(u64::MAX),
                inflight.plan_us,
                inflight.stage_us,
                0,
                read_us,
                0,
                apply_us,
                idle.idle_us,
                idle.pre_us,
                idle.arm_us,
                emitted as f64 * 1_000_000.0 / round_micros.max(1) as f64,
                u8::from(inflight.queued),
                inflight.launch_us
            );
        }
        Ok(())
    }
}

impl Serving {
    /// Record where one speculative frame was built, for the recorded-round
    /// test and the `[ batch ] spec round` trace.
    pub(crate) fn note_spec_frame_built(&mut self, during_flight: bool) {
        if during_flight {
            self.spec_frames_built_during_flight =
                self.spec_frames_built_during_flight.saturating_add(1);
        } else {
            self.spec_frames_built_after_sync = self.spec_frames_built_after_sync.saturating_add(1);
        }
    }
}

pub(super) fn micros(at: std::time::Instant) -> u64 {
    u64::try_from(at.elapsed().as_micros()).unwrap_or(u64::MAX)
}
