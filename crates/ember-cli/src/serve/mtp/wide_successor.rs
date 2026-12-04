//! The multi-lane round agrees its successor's
//! step plan while it runs on the device.
//!
//! The whole board runs in the window: every rank reports its pre-commit lanes,
//! the leader's report computes the same `wide_cohort_plan` the projection
//! would, and the world agrees the plan before round k syncs. The plan is
//! **not installed** in the window. Round k's post-sync path and the boundary
//! still read the installed tables, plan and wide round. `submit_step_plan`
//! installs it at the boundary when it is usable, and otherwise takes main's
//! fresh board with the next key on every rank.
//!
//! The boundary's reuse check for any prepared plan,
//! [`Serving::prepared_step_plan_fits`], lives here too: it is the gate a
//! window plan's wide partition passes before `submit_step_plan` installs it.

use super::*;
use crate::serve::step_plan::WindowBoard;

impl Serving {
    /// Agree the next boundary's plan for this wide round's lanes while the
    /// round is on the device, without installing it.
    ///
    /// The caller runs this on every rank or on none: `prepare_next` is the
    /// world plan's single-group steady predicate and `spec_next_step` the
    /// world boundary's one-decode-step, no-joiner, no-pending-join fact. The
    /// pool key is the previous boundary's exhaustion set, which main's
    /// projection also requires empty.
    ///
    /// The window board touches CPU and board state only, so its failures do
    /// not widen the abort surface. Every outcome in which the world agreed
    /// nothing usable is a discard, taken by every rank at this key:
    ///
    /// - a typed plan refusal, or a plan with no wide round: one decision
    ///   every rank reads;
    /// - a board timeout ([`crate::launch_plan::PlanTimeout`]): the board
    ///   never decides a round it failed, and every rank that reaches the key,
    ///   before or after the deadline, reads the same failure record, never a
    ///   plan;
    /// - an untagged cohort: a function of the world degree and generation.
    ///
    /// A discard then runs main's window work instead, the leader's
    /// projection ([`Self::prepare_wide_successor`]), so the boundary's fresh
    /// board, which takes the next key on every rank, decides exactly main's
    /// plan, and fails its wave pre-launch if it fails again. Only an error
    /// that has already aborted the world (a lockstep violation, an abort)
    /// propagates.
    pub(crate) fn prepare_wide_plan(&mut self, lanes: &[Live]) -> Result<()> {
        let Some(step) = self.spec_next_step else {
            return Ok(());
        };
        self.prepared_step_plan = None;
        let started = std::time::Instant::now();
        let pool_exhausted = self.spec_next_pool.clone();
        let plan = match self.board_step_plan(lanes, step, &pool_exhausted, true) {
            Ok(plan) => plan,
            Err(error) if window_discards(&error) => {
                self.discard_window_plan(lanes, step, &error);
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        let plan_us = micros(started);
        let (wait_us, wake_us) = match self.rank_world() {
            Some(world) => world.plan_wait_us(self.rank),
            None => (0, 0),
        };
        if let Some(failure) = plan.failure.as_ref() {
            self.discard_window_plan(lanes, step, failure);
            return Ok(());
        }
        if plan.wide_round.is_none() {
            self.discard_window_plan(lanes, step, &"the plan names no wide round");
            return Ok(());
        }
        self.prepared_step_plan = Some(PreparedStepPlan {
            plan,
            step,
            generation: self.generation,
            slots: lanes.iter().map(|lane| lane.slot).collect(),
            pool_exhausted,
            window: Some(WindowBoard {
                plan_us,
                wait_us,
                wake_us,
            }),
        });
        Ok(())
    }

    fn discard_window_plan(&mut self, lanes: &[Live], step: u64, why: &dyn std::fmt::Display) {
        self.window_discards = self.window_discards.saturating_add(1);
        if crate::serve::trace_plan_enabled() {
            serve_out!(
                "[  plan  ] rank {} discarded the window plan for step {step}: {why}",
                self.rank,
            );
        }
        self.prepare_wide_successor(lanes);
    }

    /// Keep a lane whose client hung up at this round's publication in the
    /// launch set while the window plan is pending.
    ///
    /// A hang-up is one rank's observation: a rank whose socket write fails a
    /// round after its peers' sees it a round later. The window plan was
    /// agreed before any rank saw it, and the boundary installs it with no
    /// board key when it still matches the lanes. `cancel_gone_lane` marks
    /// the lane done, so on the observing ranks alone the plan stopped
    /// matching and the boundary took a fresh board at the next key while the
    /// late rank installed the plan: the key sequences split by one, the board
    /// timed out, and every later plan round paired two waves.
    ///
    /// Held here, the lane keeps the finish its committed tokens decide, the
    /// same on every rank, so every rank reaches the same verdict. It launches
    /// with its peers and publishes nothing (`stream_delta` skips a gone
    /// lane), and planned growth still funds its page. Its next report
    /// carries `retire`, so the plan after the window plan retires it on
    /// every rank, as `RetireReason::Client`.
    pub(crate) fn hold_window_hangup(&self, live: &mut Live) {
        let pending = self
            .prepared_step_plan
            .as_ref()
            .is_some_and(|prepared| prepared.window.is_some());
        if !live.gone || !pending {
            return;
        }
        let Some(end) = live.mtp.as_ref().map(|sidecar| sidecar.lane.end) else {
            return;
        };
        live.stopped = mtp_end_is_stop(end);
        live.done = mtp_lane_done(live, end);
    }

    /// A window board is a collective. Use the *agreed* plan, not a fresh
    /// rank-local C4 eligibility check. Below the historical floor only the
    /// C4 policy can produce a priced four-lane wide plan; legacy partial
    /// masks never enter `decode_cohort_plan`.
    pub(crate) fn wide_window_gate(&self, plan: &CohortPlan) -> (bool, usize) {
        use crate::mtp_cohort::round::C4_POLICY_LANES;
        let count = plan.lanes.len();
        let wide_min = if count == C4_POLICY_LANES {
            C4_POLICY_LANES
        } else {
            cohort_plan_min_lanes(self.mtp_costs.cohort_mask_limit, self.mtp_costs.wide_cohort)
        };
        let ready = plan.priced
            && plan.groups.len() == 1
            && count >= wide_min
            && plan.groups[0].kind != CohortKind::Dense;
        (ready, wide_min)
    }

    /// Whether the prepared plan's round and any staged successor still fit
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
        // A wide partition priced on the pre-commit lanes must still name
        // every post-commit lane in order with a legal length: the predicate
        // main's projection reuse applies. Only world-identical lane facts
        // (slot, generation, tokens, done) enter it, so every rank reaches
        // the same verdict.
        let wide_fits = plan
            .wide_round
            .as_ref()
            .is_none_or(|wide| wide.matches(lives));
        let staged_fits = match self.spec_staged.as_ref() {
            None => true,
            Some(staged) => matches!(
                lives,
                [lane]
                    if staged.covers(lane)
                        && staged.page_row_fits(lane)
                        && self.staged_spec_still_legal(staged, lane)
            ),
        };
        carried_fits && staged_fits && wide_fits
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
}

/// Whether a window-board error is one every rank reads at the same key
/// without any rank holding a plan: the board's timeout record, or the
/// untagged-cohort refusal taken before the key.
fn window_discards(error: &anyhow::Error) -> bool {
    error
        .downcast_ref::<crate::launch_plan::PlanTimeout>()
        .is_some()
        || error
            .downcast_ref::<crate::serve::admission::UntaggedCohort>()
            .is_some()
}

/// Step (b): the wide wave's successor host frame, built in the device window.
///
/// The window board's plan names round k+1's exact `RoundPlan`, so round k's
/// window can build k+1's frame from the pre-commit lanes. A frame is the
/// bytes [`SpecWaveInputs`] determine, and the commit moves only the two
/// outcome counters; for a graph whose batch probe answers
/// [`SpecFrameOutcome::Independent`], a window frame whose [`SpecFrameKey`]
/// equals the boundary's fresh inputs is the boundary's frame. The boundary
/// launches it when the key matches and builds fresh otherwise. Nothing here
/// is enqueued or agreed: H2D, the PLE fetch, the stage agreement and the
/// launch stay at the boundary, so a rank that builds no window frame only
/// pays main's build.
/// Pre-compiled staging metadata cached per speculative graph name on
/// [`WideStage`], guarded by a structural fingerprint of `(contracts, plan)`
/// so test overrides invalidate stale entries automatically.
#[derive(Default)]
pub(super) struct CompiledSpecCache {
    fingerprint: (usize, usize, usize, usize, usize, u64, usize),
    entries: std::collections::HashMap<String, CompiledSpecEntry>,
}

pub(super) struct CompiledSpecEntry {
    pub(super) graph_idx: usize,
    pub(super) spec: ember_core::mtp::SpecGraph,
    pub(super) compiled: ember_core::stage_contract::CompiledGraphStage,
}

impl CompiledSpecCache {
    fn fingerprint(
        pkg: &crate::contract_stage::PackageContracts,
        plan: &ember_core::LoadPlan,
    ) -> (usize, usize, usize, usize, usize, u64, usize) {
        (
            std::ptr::from_ref(&pkg.model) as usize,
            pkg.model.graphs.len(),
            std::ptr::from_ref(plan) as usize,
            plan.buffers.len(),
            plan.allocations.len(),
            plan.concurrency,
            pkg.model.cache.page_tables.len(),
        )
    }

    pub(super) fn get_or_compile(
        &mut self,
        pkg: &crate::contract_stage::PackageContracts,
        plan: &ember_core::LoadPlan,
        graph: &str,
    ) -> Option<&CompiledSpecEntry> {
        let fp = Self::fingerprint(pkg, plan);
        if self.fingerprint != fp {
            self.entries.clear();
            self.fingerprint = fp;
        }
        if !self.entries.contains_key(graph) {
            let graph_idx = pkg.model.graphs.iter().position(|c| c.name == graph)?;
            let (_, spec) = ember_core::mtp::SpecGraph::from_any_name(graph)?;
            let contract = &pkg.model.graphs[graph_idx];
            let compiled = ember_core::stage_contract::CompiledGraphStage::compile(
                contract,
                plan,
                Some(&pkg.model.cache),
            );
            self.entries.insert(
                graph.to_string(),
                CompiledSpecEntry {
                    graph_idx,
                    spec,
                    compiled,
                },
            );
        }
        self.entries.get(graph)
    }
}

/// Resident shadow updates for a single-lane pipelined successor staged on
/// `spec_upload_stream` while the previous round ran on `self.stream`.
/// Keyed by submission sequence and tagged with the `WaveResident` epoch at
/// pack time so any intervening invalidation fails closed.
struct C1PendingResident {
    sequence: i64,
    epoch: u64,
    ops: Vec<wave_upload::PendingResidentOp>,
}

#[derive(Default)]
pub(crate) struct WideStage {
    frame: Option<WindowFrame>,
    /// Reusable owned key backing [`Self::frame`]; updated in place on each
    /// window build to eliminate 32+ per-round `Vec<i32>` heap allocations.
    window_key: SpecFrameKey,
    /// Never used as a DMA source while owned here. Reused on a key miss.
    pub(super) upload: wave_upload::WaveUpload,
    /// Two-slot event-fenced pinned staging ring for single-lane pipelined
    /// rounds staged on `spec_upload_stream` (`during_flight == true`).
    pub(super) c1_uploads: [wave_upload::C1PinnedSlot; 2],
    pub(super) c1_upload_next: usize,
    /// Resident updates for the currently staged/queued single-lane successor.
    c1_pending_resident: Option<C1PendingResident>,
    /// Submission sequence of a `during_flight == false` single-lane round
    /// staged through `Serving::wave_upload`, so `wait_spec_round(true)` can
    /// mark `wave_upload.synced()` once that round completes behind a queued
    /// successor.
    c1_active_wave_upload_seq: Option<i64>,
    /// Pre-compiled graph staging tables avoiding per-round graph/buffer/
    /// allocation/page-table linear scans.
    pub(super) compiled: CompiledSpecCache,
    /// The packed batch probe per graph, run in the first window that builds
    /// one; `None` is a probe failure, never a pass.
    probe: std::collections::BTreeMap<String, Option<SpecFrameOutcome>>,
    /// The window build wall of the frame this round launched, 0 when the
    /// boundary built it (StepRec `window_stage_us`).
    pub(crate) stage_us: u64,
    /// Window frames the boundary launched, and window frames it rebuilt
    /// because the key moved.
    pub(crate) reused: u64,
    pub(crate) rebuilt: u64,
}

impl WideStage {
    /// Non-blockingly poll completed `c1_uploads` slots via `cuEventQuery` and
    /// mark any finished pinned arena reusable.
    pub(crate) fn reap_c1_uploads(&mut self, cuda: &ember_cuda::Cuda) {
        for slot in &mut self.c1_uploads {
            if slot.upload.is_unsynced() {
                if let Some(ev) = slot.done_event {
                    if cuda.event_query(ev).unwrap_or(false) {
                        slot.upload.synced();
                    }
                }
            }
        }
    }

    /// Pick a ready, non-unsynced pinned slot for a `during_flight == true`
    /// single-lane round, polling each slot's `done_event` non-blockingly
    /// before checking availability.
    pub(super) fn acquire_c1_upload_slot(&mut self, cuda: &ember_cuda::Cuda) -> Option<usize> {
        self.reap_c1_uploads(cuda);
        let first = self.c1_upload_next & 1;
        for offset in 0..2 {
            let idx = (first + offset) & 1;
            let upload = &self.c1_uploads[idx].upload;
            if !upload.is_unsynced() && !upload.is_lock_failed() {
                return Some(idx);
            }
        }
        None
    }

    pub(super) fn set_c1_pending_resident(
        &mut self,
        sequence: i64,
        epoch: u64,
        ops: Vec<wave_upload::PendingResidentOp>,
    ) {
        self.c1_pending_resident = Some(C1PendingResident {
            sequence,
            epoch,
            ops,
        });
    }

    pub(super) fn take_c1_pending_resident(
        &mut self,
        sequence: Option<i64>,
        epoch: u64,
    ) -> Option<Vec<wave_upload::PendingResidentOp>> {
        let pending = self.c1_pending_resident.take()?;
        if sequence == Some(pending.sequence) && pending.epoch == epoch {
            Some(pending.ops)
        } else {
            None
        }
    }

    pub(super) fn set_c1_active_wave_upload_seq(&mut self, sequence: i64) {
        self.c1_active_wave_upload_seq = Some(sequence);
    }

    pub(super) fn take_c1_active_wave_upload_seq(&mut self, sequence: Option<i64>) -> bool {
        match (self.c1_active_wave_upload_seq, sequence) {
            (Some(active), Some(seq)) if active == seq => {
                self.c1_active_wave_upload_seq = None;
                true
            }
            _ => false,
        }
    }

    pub(super) fn clear_c1_active_wave_upload_seq(&mut self) {
        self.c1_active_wave_upload_seq = None;
    }

    pub(crate) fn clear_c1_resident_tracking(&mut self) {
        self.c1_pending_resident = None;
        self.c1_active_wave_upload_seq = None;
    }
}

struct WindowFrame {
    frame: ember_core::frame::Frame,
    report: crate::contract_stage::Report,
    built_us: u64,
    packed: bool,
    resident_epoch: u64,
}

use crate::contract_spec::{SpecFrameKey, SpecFrameOutcome, SpecWaveInputs};
use crate::serve::mtp::wave_upload::PackedSlot;

/// Build the submitted lanes of one wave in compact submission-row order on the
/// stack for `lanes <= 32` (falling back to a `Vec` only for wider waves) and
/// pass the slice to `f`.
fn with_wave_stage_lanes<'a, R>(
    plan: &RoundPlan,
    lanes: &[crate::mtp_serve::ServingLane],
    group: &'a [Live],
    execution_rows: u64,
    f: impl FnOnce(&[crate::contract_stage::SpecStageLane<'a>]) -> Result<R>,
) -> Result<R> {
    if plan.submitted.is_empty() {
        anyhow::bail!("a speculative wave submitted no lane");
    }
    let build_lane = |row: usize,
                      index: usize|
     -> Result<crate::contract_stage::SpecStageLane<'a>> {
        let lane = lanes
            .get(index)
            .ok_or_else(|| anyhow::anyhow!("submitted lane {index} is outside the wave"))?;
        let live = group
            .get(index)
            .ok_or_else(|| anyhow::anyhow!("submitted lane {index} has no serving lane"))?;
        Ok(crate::contract_stage::SpecStageLane {
            row,
            slot: live.slot,
            state_slot: crate::contract_stage::speculative_state_slot(live.slot, execution_rows),
            generation: lane.lane.generation,
            consumed: lane.lane.consumed as i64,
            length: plan.lengths[index].unwrap_or(1),
            pending: lane.lane.pending.map(i64::from).unwrap_or(-1),
            pages: &live.pages,
            seed: live.sampling.seed,
            top_k: live.sampling.top_k,
            eos_count: lane.device_eos_count(),
        })
    };
    const INLINE_LANES: usize = 32;
    if plan.submitted.len() <= INLINE_LANES {
        let empty_pages: &[i32] = &[];
        let mut stack = [crate::contract_stage::SpecStageLane {
            row: 0,
            slot: 0,
            state_slot: 0,
            generation: 0,
            consumed: 0,
            length: 0,
            pending: 0,
            pages: empty_pages,
            seed: 0,
            top_k: 0,
            eos_count: 0,
        }; INLINE_LANES];
        for (row, &index) in plan.submitted.iter().enumerate() {
            stack[row] = build_lane(row, index)?;
        }
        f(&stack[..plan.submitted.len()])
    } else {
        let heap: Vec<crate::contract_stage::SpecStageLane<'a>> = plan
            .submitted
            .iter()
            .enumerate()
            .map(|(row, &index)| build_lane(row, index))
            .collect::<Result<Vec<_>>>()?;
        f(&heap)
    }
}

/// One wave's build inputs over its stage lanes. `stage_lanes` is non-empty
/// and `plan.submitted[0]` indexes `group` ([`with_wave_stage_lanes`] checked).
fn wave_inputs<'a>(
    plan: &'a RoundPlan,
    group: &'a [Live],
    stage_lanes: &'a [crate::contract_stage::SpecStageLane<'a>],
    seq: i64,
    execution_rows: u64,
) -> SpecWaveInputs<'a> {
    let first = &group[plan.submitted[0]];
    SpecWaveInputs {
        graph: &plan.named.name,
        lanes: stage_lanes,
        seq,
        budget: first.budget,
        sampling: &first.sampling,
        execution_rows,
    }
}

impl Serving {
    /// This round's host frame: the window-built frame when its key is this
    /// wave's inputs and no resident invalidation occurred since it was staged,
    /// else a fresh build (direct-packed straight into `self.wave_upload` when
    /// a session and resident tracker are active). The report's `frame`
    /// selector is the completion frame this launch owns.
    pub(crate) fn wave_frame(
        &mut self,
        plan: &RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        group: &[Live],
        execution_rows: u64,
        seq: i64,
    ) -> Result<(
        ember_core::frame::Frame,
        crate::contract_stage::Report,
        PackedSlot,
        u64,
    )> {
        with_wave_stage_lanes(plan, lanes, group, execution_rows, |stage_lanes| {
            let wave = wave_inputs(plan, group, stage_lanes, seq, execution_rows);
            self.wide_stage.stage_us = 0;
            let current_epoch = self.wave_resident.epoch();
            if let Some(window) = self.wide_stage.frame.take() {
                if self.wide_stage.window_key.matches(&wave)
                    && window.resident_epoch == current_epoch
                    && (!window.packed || !self.wave_upload.is_unsynced())
                {
                    self.wide_stage.reused = self.wide_stage.reused.saturating_add(1);
                    self.wide_stage.stage_us = window.built_us;
                    let slot = if window.packed {
                        PackedSlot::Window
                    } else {
                        PackedSlot::None
                    };
                    return Ok((window.frame, window.report, slot, window.resident_epoch));
                }
                self.wide_stage.rebuilt = self.wide_stage.rebuilt.saturating_add(1);
            }
            // The sequential path builds this round's frame after the previous
            // round's sync. The counter is the recorded-round test's witness that
            // the host-boundary path performs no such build in its post-sync tail.
            self.note_spec_frame_built(false);
            #[cfg(test)]
            let load_plan = self.plan_override.as_ref().unwrap_or_else(|| &self.s.plan);
            #[cfg(not(test))]
            let load_plan = &self.s.plan;
            let can_direct_pack = self.s.session.is_some()
                && !self.wave_upload.is_unsynced()
                && !self.wave_upload.is_lock_failed()
                && self.wave_resident.is_enabled();
            if let Some(entry) =
                self.wide_stage
                    .compiled
                    .get_or_compile(&self.contracts, load_plan, wave.graph)
            {
                let contract = &self.contracts.model.graphs[entry.graph_idx];
                if can_direct_pack {
                    if let Some(report) = self.wave_upload.pack_speculative_wave_compiled(
                        &entry.compiled,
                        contract,
                        entry.spec,
                        &self.contracts,
                        load_plan,
                        &wave,
                        &self.eos,
                        &self.wave_resident,
                        false,
                    )? {
                        return Ok((
                            ember_core::frame::Frame::default(),
                            report,
                            PackedSlot::Active,
                            current_epoch,
                        ));
                    }
                }
                let skip_masks = if self.s.session.is_some()
                    && !self.wave_upload.is_unsynced()
                    && self.wave_upload.has_arena()
                    && self.wave_resident.is_enabled()
                {
                    self.wave_resident
                        .resident_all_ones_mask_slots_indexed(&self.s.staging, false)
                } else {
                    0
                };
                let (frame, report) =
                    crate::contract_stage::speculative_batch_compiled_with_resident_masks(
                        &entry.compiled,
                        contract,
                        entry.spec,
                        &self.contracts,
                        load_plan,
                        wave.graph,
                        wave.lanes,
                        wave.seq,
                        wave.budget,
                        wave.sampling,
                        &self.eos,
                        wave.execution_rows,
                        skip_masks,
                    )?;
                return Ok((frame, report, PackedSlot::None, current_epoch));
            }
            let skip_masks = if self.s.session.is_some()
                && !self.wave_upload.is_unsynced()
                && self.wave_upload.has_arena()
                && self.wave_resident.is_enabled()
            {
                self.wave_resident
                    .resident_all_ones_mask_slots_indexed(&self.s.staging, false)
            } else {
                0
            };
            let (frame, report) =
                wave.build_with_resident_masks(&self.contracts, load_plan, &self.eos, skip_masks)?;
            Ok((frame, report, PackedSlot::None, current_epoch))
        })
    }

    /// Steps (a) and (b) in round k's device window: agree the next
    /// boundary's plan ([`Self::prepare_wide_plan`]), then build its host
    /// frame from the pre-commit lanes ([`Self::stage_window_frame`]).
    pub(crate) fn prepare_wide_window(
        &mut self,
        group: &[Live],
        lanes: &[crate::mtp_serve::ServingLane],
    ) -> Result<()> {
        self.prepare_wide_plan(group)?;
        self.stage_window_frame(group, lanes);
        Ok(())
    }

    /// Build round k+1's host frame while round k is on the device.
    ///
    /// Only a window plan whose wide round is one speculative group over every
    /// lane in order is built: that group's `RoundPlan` indexes the same
    /// `group` and `lanes` positions round k+1 stages. Its sequence is the one
    /// k+1 stages once k commits at `self.submission`. A graph is built only
    /// once its batch probe answers `Independent`. Every refusal or build
    /// error leaves no window frame and the boundary builds as main does; it
    /// is rank-local and changes no byte any rank launches.
    pub(crate) fn stage_window_frame(
        &mut self,
        group: &[Live],
        lanes: &[crate::mtp_serve::ServingLane],
    ) {
        self.wide_stage.frame = None;
        let Some(next) = self
            .prepared_step_plan
            .as_ref()
            .filter(|prepared| prepared.window.is_some())
            .and_then(|prepared| prepared.plan.wide_round.as_ref())
            .and_then(|wide| match wide.groups.as_slice() {
                [only]
                    if only.kind != CohortKind::Dense
                        && only.lanes.iter().copied().eq(0..group.len()) =>
                {
                    only.spec.as_ref()
                }
                _ => None,
            })
            .cloned()
        else {
            return;
        };
        let Some(catalog) = self.mtp_catalog.as_ref() else {
            return;
        };
        if lanes.len() != group.len() {
            return;
        }
        let execution_rows = catalog.execution_rows_for(&next.named);
        let seq =
            crate::serve::wave_plan::next_wave_sequence(self.submission, Some(self.submission));
        let _ = with_wave_stage_lanes(&next, lanes, group, execution_rows, |stage_lanes| {
            let wave = wave_inputs(&next, group, stage_lanes, seq, execution_rows);
            #[cfg(test)]
            let load_plan = self.plan_override.as_ref().unwrap_or_else(|| &self.s.plan);
            #[cfg(not(test))]
            let load_plan = &self.s.plan;
            let verdict = match self.wide_stage.probe.get(&next.named.name) {
                Some(verdict) => *verdict,
                None => {
                    let verdict = crate::contract_spec::speculative_batch_outcome_independence(
                        &self.contracts,
                        load_plan,
                        &self.eos,
                        &wave,
                    )
                    .ok();
                    self.wide_stage
                        .probe
                        .insert(next.named.name.clone(), verdict);
                    verdict
                }
            };
            if verdict != Some(SpecFrameOutcome::Independent) {
                return Ok(());
            }
            let started = std::time::Instant::now();
            let resident_epoch = self.wave_resident.epoch();
            let can_direct_pack = self.s.session.is_some()
                && !self.wide_stage.upload.is_lock_failed()
                && self.wave_resident.is_enabled();
            if let Some(entry) =
                self.wide_stage
                    .compiled
                    .get_or_compile(&self.contracts, load_plan, wave.graph)
            {
                let contract = &self.contracts.model.graphs[entry.graph_idx];
                if can_direct_pack {
                    if let Ok(Some(report)) = self.wide_stage.upload.pack_speculative_wave_compiled(
                        &entry.compiled,
                        contract,
                        entry.spec,
                        &self.contracts,
                        load_plan,
                        &wave,
                        &self.eos,
                        &self.wave_resident,
                        true,
                    ) {
                        self.wide_stage.window_key.update_from(&wave);
                        self.wide_stage.frame = Some(WindowFrame {
                            frame: ember_core::frame::Frame::default(),
                            report,
                            built_us: micros(started),
                            packed: true,
                            resident_epoch,
                        });
                        self.note_spec_frame_built(true);
                        return Ok(());
                    }
                }
                let skip_masks = if self.s.session.is_some()
                    && self.wave_upload.has_arena()
                    && self.wave_resident.is_enabled()
                {
                    self.wave_resident
                        .resident_all_ones_mask_slots_indexed(&self.s.staging, true)
                } else {
                    0
                };
                let Ok((frame, report)) =
                    crate::contract_stage::speculative_batch_compiled_with_resident_masks(
                        &entry.compiled,
                        contract,
                        entry.spec,
                        &self.contracts,
                        load_plan,
                        wave.graph,
                        wave.lanes,
                        wave.seq,
                        wave.budget,
                        wave.sampling,
                        &self.eos,
                        wave.execution_rows,
                        skip_masks,
                    )
                else {
                    return Ok(());
                };
                let packed = self.s.session.is_some()
                    && self
                        .wide_stage
                        .upload
                        .pack_frame_resident_indexed(
                            &frame,
                            &self.s.staging,
                            &self.wave_resident,
                            true,
                        )
                        .unwrap_or(false);
                if !packed && skip_masks != 0 {
                    return Ok(());
                }
                self.wide_stage.window_key.update_from(&wave);
                self.wide_stage.frame = Some(WindowFrame {
                    frame,
                    report,
                    built_us: micros(started),
                    packed,
                    resident_epoch,
                });
                self.note_spec_frame_built(true);
                return Ok(());
            }

            let skip_masks = if self.s.session.is_some()
                && self.wave_upload.has_arena()
                && self.wave_resident.is_enabled()
            {
                self.wave_resident
                    .resident_all_ones_mask_slots_indexed(&self.s.staging, true)
            } else {
                0
            };
            let Ok((frame, report)) =
                wave.build_with_resident_masks(&self.contracts, load_plan, &self.eos, skip_masks)
            else {
                return Ok(());
            };
            // A miss overwrites only host memory. No peer or device fence is
            // needed, and a failed pack retries normally at the boundary.
            let packed = self.s.session.is_some()
                && self
                    .wide_stage
                    .upload
                    .pack_frame_resident_indexed(&frame, &self.s.staging, &self.wave_resident, true)
                    .unwrap_or(false);
            if !packed && skip_masks != 0 {
                return Ok(());
            }
            self.wide_stage.window_key.update_from(&wave);
            self.wide_stage.frame = Some(WindowFrame {
                frame,
                report,
                built_us: micros(started),
                packed,
                resident_epoch,
            });
            self.note_spec_frame_built(true);
            Ok(())
        });
    }
}

#[cfg(test)]
mod c1_tests {
    use super::*;
    use crate::mtp_serve::{RoundCosts, ServingLane, VerificationPolicy};
    use ember_core::mtp::{EosPolicy, Record};

    #[test]
    fn c1_pending_resident_matches_exact_sequence_and_epoch_and_fails_closed() {
        let mut wide = WideStage::default();
        wide.set_c1_pending_resident(42, 7, Vec::new());
        // Wrong sequence fails closed and drops pending state.
        assert!(wide.take_c1_pending_resident(Some(43), 7).is_none());
        assert!(wide.take_c1_pending_resident(Some(42), 7).is_none());

        // Bumped epoch fails closed.
        wide.set_c1_pending_resident(42, 7, Vec::new());
        assert!(wide.take_c1_pending_resident(Some(42), 8).is_none());

        // Exact match returns stored ops once.
        wide.set_c1_pending_resident(42, 7, Vec::new());
        assert!(wide.take_c1_pending_resident(Some(42), 7).is_some());
        assert!(wide.take_c1_pending_resident(Some(42), 7).is_none());

        // Active wave_upload sequence tracking.
        wide.set_c1_active_wave_upload_seq(100);
        assert!(!wide.take_c1_active_wave_upload_seq(Some(99)));
        assert!(wide.take_c1_active_wave_upload_seq(Some(100)));
        assert!(!wide.take_c1_active_wave_upload_seq(Some(100)));
    }

    #[test]
    fn clone_for_planning_matches_full_clone_for_c1_plan_with_costs() {
        let catalog = crate::serve::tests::mtp_seam_catalog();
        let admission = Record {
            generation: 1,
            sequence: 10,
            consumed: 128,
            generated: 1,
            sampled: 99,
            status: 1,
            error: 0,
            emitted: 1,
            offered: 0,
            accepted: 0,
            copy_mask: 0,
            draft_cursor: 128,
            width: 1,
            tokens: vec![99],
        };
        let mut sidecar = ServingLane::from_admission_record(
            &admission,
            1,
            128,
            99,
            8192,
            16_384,
            vec![1, 2, 3],
            EosPolicy::default(),
            128_000,
            false,
            false,
        )
        .unwrap();
        sidecar.lane.stop_strings = vec![vec![11, 12], vec![33]];
        // Simulate a long generated history (T = 4096 tokens).
        sidecar.lane.text = (0..4096u32).collect();
        sidecar.lane.generated = 4096;
        sidecar.lane.consumed = 128 + 4096;

        let prior = vec![0.8f32; crate::mtp_serve::MAX_SPECULATIVE_DRAFTS];
        let policy = VerificationPolicy::default();
        let costs = RoundCosts::default();

        let mut full = sidecar.clone();
        full.seed_forecast(&prior, full.lane.generated as u32);
        let plan_full = catalog
            .plan_with_costs(std::slice::from_ref(&full), &policy, &costs)
            .unwrap();

        let mut light = sidecar.clone_for_planning();
        light.seed_forecast(&prior, light.lane.generated as u32);
        let plan_light = catalog
            .plan_with_costs(std::slice::from_ref(&light), &policy, &costs)
            .unwrap();

        assert_eq!(plan_light.named.name, plan_full.named.name);
        assert_eq!(plan_light.lengths, plan_full.lengths);
        assert_eq!(plan_light.submitted, plan_full.submitted);
        assert_eq!(plan_light.total_rows, plan_full.total_rows);
    }
}
