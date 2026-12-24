//! Step (a) of the wide successor (#998 WIDE SUCCESSOR,
//! `docs/wide-successor-998.md`): the multi-lane round agrees its successor's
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
    /// timed out, and every later plan round paired two waves (#998 c57006).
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
    fingerprint: (usize, usize, usize, usize, usize, usize, u64, usize),
    names: Vec<Box<str>>,
    entries: Vec<CompiledSpecEntry>,
    mru: [usize; 2],
}

pub(super) struct CompiledSpecEntry {
    pub(super) graph_idx: usize,
    pub(super) spec: ember_core::mtp::SpecGraph,
    pub(super) compiled: ember_core::stage_contract::CompiledGraphStage,
    pub(super) mask_buf_offset: u64,
}

impl CompiledSpecCache {
    fn fingerprint(
        pkg: &crate::contract_stage::PackageContracts,
        plan: &ember_core::LoadPlan,
    ) -> (usize, usize, usize, usize, usize, usize, u64, usize) {
        (
            std::ptr::from_ref(&pkg.model) as usize,
            pkg.model.graphs.as_ptr() as usize,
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
            self.names.clear();
            self.entries.clear();
            self.mru = [0, 0];
            self.fingerprint = fp;
        }
        let len = self.names.len();
        if len > 0 {
            let m0 = self.mru[0];
            if m0 < len && self.names[m0].as_ref() == graph {
                return Some(&self.entries[m0]);
            }
            let m1 = self.mru[1];
            if m1 < len && self.names[m1].as_ref() == graph {
                self.mru = [m1, m0];
                return Some(&self.entries[m1]);
            }
            if let Some(idx) = self.names.iter().position(|n| n.as_ref() == graph) {
                self.mru = [idx, m0];
                return Some(&self.entries[idx]);
            }
        }
        let graph_idx = pkg.model.graphs.iter().position(|c| c.name == graph)?;
        let logical = ember_core::strip_logical_decode_graph_prefix(graph);
        let (_, spec) = ember_core::mtp::SpecGraph::from_any_name(logical)?;
        let contract = &pkg.model.graphs[graph_idx];
        let compiled = ember_core::stage_contract::CompiledGraphStage::compile(
            contract,
            plan,
            Some(&pkg.model.cache),
        );
        let mask_buf_offset = plan
            .buffers
            .iter()
            .find(|b| b.name == "sampling_grammar_mask")
            .and_then(|b| b.offset)
            .unwrap_or(0);
        let idx = self.entries.len();
        self.names.push(graph.into());
        self.entries.push(CompiledSpecEntry {
            graph_idx,
            spec,
            compiled,
            mask_buf_offset,
        });
        let prev = if idx > 0 { self.mru[0] } else { 0 };
        self.mru = [idx, prev];
        Some(&self.entries[idx])
    }
}

/// Pre-compiled staging metadata cached for any graph name (`init*`,
/// `snapshot*`, `restore*`, Narrow dense cohorts, Narrow mirror prefill),
/// guarded by the same `(contracts, plan)` structural fingerprint as
/// [`CompiledSpecCache`].
#[derive(Default)]
pub(super) struct CompiledLocalCache {
    fingerprint: (usize, usize, usize, usize, usize, usize, u64, usize),
    names: Vec<Box<str>>,
    entries: Vec<(
        usize,
        (usize, usize),
        ember_core::stage_contract::CompiledGraphStage,
    )>,
    mru: [usize; 2],
}

impl CompiledLocalCache {
    pub(super) fn get_or_compile(
        &mut self,
        pkg: &crate::contract_stage::PackageContracts,
        plan: &ember_core::LoadPlan,
        graph: &str,
    ) -> Option<(usize, &ember_core::stage_contract::CompiledGraphStage)> {
        let fp = CompiledSpecCache::fingerprint(pkg, plan);
        if self.fingerprint != fp {
            self.names.clear();
            self.entries.clear();
            self.mru = [0, 0];
            self.fingerprint = fp;
        }
        let len = self.names.len();
        let found = if len > 0 {
            let m0 = self.mru[0];
            if m0 < len && self.names[m0].as_ref() == graph {
                Some(m0)
            } else {
                let m1 = self.mru[1];
                if m1 < len && self.names[m1].as_ref() == graph {
                    self.mru = [m1, m0];
                    Some(m1)
                } else if let Some(idx) = self.names.iter().position(|n| n.as_ref() == graph) {
                    self.mru = [idx, m0];
                    Some(idx)
                } else {
                    None
                }
            }
        } else {
            None
        };
        if let Some(idx) = found {
            let (graph_idx, inputs_stamp, _) = self.entries[idx];
            let valid = pkg.model.graphs.get(graph_idx).is_some_and(|c| {
                c.name == graph && (c.inputs.as_ptr() as usize, c.inputs.len()) == inputs_stamp
            });
            if valid {
                let entry = &self.entries[idx];
                return Some((entry.0, &entry.2));
            }
            let Some(new_idx) = pkg.model.graphs.iter().position(|c| c.name == graph) else {
                self.names.swap_remove(idx);
                self.entries.swap_remove(idx);
                self.mru = [0, 0];
                return None;
            };
            let contract = &pkg.model.graphs[new_idx];
            let new_stamp = (contract.inputs.as_ptr() as usize, contract.inputs.len());
            let compiled = ember_core::stage_contract::CompiledGraphStage::compile(
                contract,
                plan,
                Some(&pkg.model.cache),
            );
            self.entries[idx] = (new_idx, new_stamp, compiled);
            let entry = &self.entries[idx];
            return Some((entry.0, &entry.2));
        }
        let graph_idx = pkg.model.graphs.iter().position(|c| c.name == graph)?;
        let contract = &pkg.model.graphs[graph_idx];
        let inputs_stamp = (contract.inputs.as_ptr() as usize, contract.inputs.len());
        let compiled = ember_core::stage_contract::CompiledGraphStage::compile(
            contract,
            plan,
            Some(&pkg.model.cache),
        );
        let idx = self.entries.len();
        self.names.push(graph.into());
        self.entries.push((graph_idx, inputs_stamp, compiled));
        let prev = if idx > 0 { self.mru[0] } else { 0 };
        self.mru = [idx, prev];
        let entry = &self.entries[idx];
        Some((entry.0, &entry.2))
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
    /// Pre-compiled graph staging tables for non-speculative graphs (`init*`,
    /// `snapshot*`, `restore*`, Narrow dense cohorts, Narrow mirror prefill,
    /// DP-EP zero-live collectives), avoiding per-launch `GraphContract::clone()`
    /// and linear plan scans.
    pub(super) compiled_local: CompiledLocalCache,
    /// Pre-indexed DP-EP graph metadata (collective kind, dense decode ladder,
    /// wide upcast buckets, terminal completeness, and `completion_records`
    /// frame count) eliminating per-step `O(G)` / `O(G²)` scans.
    pub(in crate::serve) dp_ep_graphs:
        std::cell::RefCell<crate::serve::dp_ep_wave::graph_index::DpEpGraphIndex>,
    /// The packed batch probe per graph, run in the first window that builds
    /// one; `None` is a probe failure, never a pass. Kept in MRU order so
    /// steady-state window builds hit index 0 in a single slice compare.
    probe: Vec<(Box<str>, Option<SpecFrameOutcome>)>,
    /// The window build wall of the frame this round launched, 0 when the
    /// boundary built it (StepRec `window_stage_us`).
    pub(crate) stage_us: u64,
    /// Window frames the boundary launched, and window frames it rebuilt
    /// because the key moved.
    pub(crate) reused: u64,
    pub(crate) rebuilt: u64,
    /// Pages funded in round k's device window for wide multi-lane waves
    /// (`fund_wide_window_pages`) and window frame builds skipped because
    /// predicted growth could not be funded from the world minimum.
    pub(crate) pages_funded: u64,
    pub(crate) page_skips: u64,
    #[cfg(test)]
    pub(in crate::serve) leak_witness: Option<std::rc::Rc<()>>,
}

impl WideStage {
    /// Share speculative graph metadata with DP-EP zero-live participants.
    /// Only addresses and layouts are cached, never a previous launch's bytes.
    #[cfg(test)]
    pub(in crate::serve) fn spec_stage(
        &mut self,
        pkg: &crate::contract_stage::PackageContracts,
        plan: &ember_core::LoadPlan,
        graph: &str,
    ) -> Option<(usize, &ember_core::stage_contract::CompiledGraphStage)> {
        let entry = self.compiled.get_or_compile(pkg, plan, graph)?;
        Some((entry.graph_idx, &entry.compiled))
    }

    /// Look up or compile pre-indexed staging metadata for any declared graph
    /// (`init*`, `snapshot*`, `restore*`, Narrow dense/prefill) without
    /// cloning [`ember_core::GraphContract`].
    pub(in crate::serve) fn graph_stage(
        &mut self,
        pkg: &crate::contract_stage::PackageContracts,
        plan: &ember_core::LoadPlan,
        graph: &str,
    ) -> Option<(usize, &ember_core::stage_contract::CompiledGraphStage)> {
        self.compiled_local.get_or_compile(pkg, plan, graph)
    }

    /// Look up or compile pre-indexed staging metadata for any declared graph,
    /// reusing the speculative cache when `prefer_spec` is true and falling
    /// back to the general local cache for dense/prefill/maintenance graphs.
    pub(in crate::serve) fn any_graph_stage(
        &mut self,
        pkg: &crate::contract_stage::PackageContracts,
        plan: &ember_core::LoadPlan,
        graph: &str,
        prefer_spec: bool,
    ) -> Option<(usize, &ember_core::stage_contract::CompiledGraphStage)> {
        if prefer_spec {
            if let Some(entry) = self.compiled.get_or_compile(pkg, plan, graph) {
                return Some((entry.graph_idx, &entry.compiled));
            }
        }
        self.compiled_local.get_or_compile(pkg, plan, graph)
    }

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

    #[cfg(test)]
    pub(crate) fn has_compiled_spec(&self, graph: &str) -> bool {
        self.compiled.names.iter().any(|n| n.as_ref() == graph)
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

/// Zero-init-free stack-first buffer for `Copy` items: initializes only pushed
/// elements (`0` bytes written when empty) and spills transparently to a heap
/// `Vec<T>` only when length exceeds `N`. Because `T: Copy` has no `Drop`,
/// early `?` or unwind exits cannot leak or double-drop partially written slots.
pub(in crate::serve) struct InlineStackVec<T: Copy, const N: usize> {
    stack: [std::mem::MaybeUninit<T>; N],
    len: usize,
    heap: Vec<T>,
}

impl<T: Copy, const N: usize> InlineStackVec<T, N> {
    #[inline]
    pub(in crate::serve) fn new() -> Self {
        Self {
            stack: [const { std::mem::MaybeUninit::uninit() }; N],
            len: 0,
            heap: Vec::new(),
        }
    }

    #[inline]
    pub(in crate::serve) fn push(&mut self, value: T, spill_hint: usize) {
        if self.heap.is_empty() && self.len < N {
            self.stack[self.len].write(value);
            self.len += 1;
        } else {
            if self.heap.is_empty() {
                self.heap.reserve(spill_hint.max(self.len + 1));
                // SAFETY: `self.len <= N` and elements `0..self.len` were initialized
                // via `MaybeUninit::write`; `MaybeUninit<T>` matches `T`.
                let init = unsafe {
                    std::slice::from_raw_parts(self.stack.as_ptr().cast::<T>(), self.len)
                };
                self.heap.extend_from_slice(init);
            }
            self.heap.push(value);
        }
    }

    #[inline]
    pub(in crate::serve) fn fill_exact(&mut self, count: usize, value: T) {
        debug_assert!(self.len == 0 && self.heap.is_empty());
        if count <= N {
            for slot in &mut self.stack[..count] {
                slot.write(value);
            }
            self.len = count;
        } else {
            self.heap.resize(count, value);
        }
    }

    #[inline]
    fn stack_initialized(&self) -> &[T] {
        // SAFETY: `self.len <= N` and elements `0..self.len` were initialized
        // via `MaybeUninit::write`; `MaybeUninit<T>` has identical layout to `T`.
        unsafe { std::slice::from_raw_parts(self.stack.as_ptr().cast::<T>(), self.len) }
    }

    #[inline]
    pub(in crate::serve) fn as_slice(&self) -> &[T] {
        if self.heap.is_empty() {
            self.stack_initialized()
        } else {
            &self.heap
        }
    }

    #[inline]
    pub(in crate::serve) fn as_mut_slice(&mut self) -> &mut [T] {
        if self.heap.is_empty() {
            // SAFETY: `self.len <= N` and elements `0..self.len` were initialized
            // via `MaybeUninit::write`; `MaybeUninit<T>` has identical layout to `T`.
            unsafe { std::slice::from_raw_parts_mut(self.stack.as_mut_ptr().cast::<T>(), self.len) }
        } else {
            &mut self.heap
        }
    }
}

/// Build the submitted lanes of one wave in compact submission-row order on the
/// stack for `lanes <= 256` (falling back to a `Vec` only for wider waves) and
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
    const INLINE_LANES: usize = 256;
    let mut buf: InlineStackVec<crate::contract_stage::SpecStageLane<'a>, INLINE_LANES> =
        InlineStackVec::new();
    let n = plan.submitted.len();
    for (row, &index) in plan.submitted.iter().enumerate() {
        let lane = lanes
            .get(index)
            .ok_or_else(|| anyhow::anyhow!("submitted lane {index} is outside the wave"))?;
        let live = group
            .get(index)
            .ok_or_else(|| anyhow::anyhow!("submitted lane {index} has no serving lane"))?;
        buf.push(
            crate::contract_stage::SpecStageLane {
                row,
                slot: live.slot,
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
            },
            n,
        );
    }
    f(buf.as_slice())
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
                    ember_core::stage_contract::SlotMask::EMPTY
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
                ember_core::stage_contract::SlotMask::EMPTY
            };
            let (frame, report) =
                wave.build_with_resident_masks(&self.contracts, load_plan, &self.eos, skip_masks)?;
            Ok((frame, report, PackedSlot::None, current_epoch))
        })
    }

    /// Stage one speculative wave—plus optional per-slot `sampling_grammar_mask`
    /// and one-shot `request_pending_token` seed overrides—directly into the
    /// pinned [`WaveUpload`] arena in ascending VA order with resident diffing,
    /// falling back transparently to compiled `Frame` staging when direct
    /// packing cannot cover the wave. Shared by Narrow lockstep speculative
    /// rounds (`narrow_split.rs`) so Narrow gets identical zero-alloc
    /// direct-pack staging to Wide/TP4 even with active grammar masks or
    /// post-`restore*` pending seeds.
    pub(in crate::serve) fn stage_compiled_spec_wave_with_overrides(
        &mut self,
        wave: &SpecWaveInputs<'_>,
        allow_direct_pack: bool,
        overrides: ember_core::stage_contract::DirectSpecOverrides<'_>,
        extra_skip_slots: &[usize],
    ) -> Result<(
        ember_core::frame::Frame,
        crate::contract_stage::Report,
        PackedSlot,
        u64,
    )> {
        let current_epoch = self.wave_resident.epoch();
        #[cfg(test)]
        let load_plan = self.plan_override.as_ref().unwrap_or_else(|| &self.s.plan);
        #[cfg(not(test))]
        let load_plan = &self.s.plan;
        let can_direct_pack = allow_direct_pack
            && self.s.session.is_some()
            && !self.wave_upload.is_unsynced()
            && !self.wave_upload.is_lock_failed()
            && self.wave_resident.is_enabled();
        let can_resident_skip = self.s.session.is_some()
            && !self.wave_upload.is_unsynced()
            && self.wave_upload.has_arena()
            && self.wave_resident.is_enabled();
        if let Some(entry) =
            self.wide_stage
                .compiled
                .get_or_compile(&self.contracts, load_plan, wave.graph)
        {
            let contract = &self.contracts.model.graphs[entry.graph_idx];
            if can_direct_pack {
                if let Some(report) = self
                    .wave_upload
                    .pack_speculative_wave_compiled_with_overrides(
                        &entry.compiled,
                        contract,
                        entry.spec,
                        &self.contracts,
                        load_plan,
                        wave,
                        &self.eos,
                        &self.wave_resident,
                        false,
                        overrides,
                    )?
                {
                    return Ok((
                        ember_core::frame::Frame::default(),
                        report,
                        PackedSlot::Active,
                        current_epoch,
                    ));
                }
            }
            let mut skip_masks = if can_resident_skip {
                self.wave_resident
                    .resident_all_ones_mask_slots_indexed(&self.s.staging, false)
            } else {
                ember_core::stage_contract::SlotMask::EMPTY
            };
            for &slot in extra_skip_slots {
                skip_masks.set(slot);
            }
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
        let mut skip_masks = if can_resident_skip {
            self.wave_resident
                .resident_all_ones_mask_slots_indexed(&self.s.staging, false)
        } else {
            ember_core::stage_contract::SlotMask::EMPTY
        };
        for &slot in extra_skip_slots {
            skip_masks.set(slot);
        }
        let (frame, report) =
            wave.build_with_resident_masks(&self.contracts, load_plan, &self.eos, skip_masks)?;
        Ok((frame, report, PackedSlot::None, current_epoch))
    }

    /// Stage a width-1 (`speculative{B}x1`) DSML wave carrying caller-supplied
    /// constrained per-slot `sampling_grammar_mask` rows directly into the
    /// pinned [`WaveUpload`] arena in ascending VA order with resident diffing,
    /// avoiding intermediate `Frame`, `FrameWrite`, and `16 KiB` `Vec<u8>`
    /// allocations. Falls back to [`Self::wave_frame_with_slot_masks`] when
    /// direct packing is unavailable.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn wave_frame_with_slot_mask_rows(
        &mut self,
        plan: &RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        group: &[Live],
        execution_rows: u64,
        seq: i64,
        words: usize,
        slot_masks: &[(usize, &[u32])],
    ) -> Result<(
        ember_core::frame::Frame,
        crate::contract_stage::Report,
        PackedSlot,
        u64,
    )> {
        let current_epoch = self.wave_resident.epoch();
        let can_direct_pack = self.s.session.is_some()
            && !self.wave_upload.is_unsynced()
            && !self.wave_upload.is_lock_failed()
            && self.wave_resident.is_enabled();
        if can_direct_pack {
            let direct =
                with_wave_stage_lanes(plan, lanes, group, execution_rows, |stage_lanes| {
                    let wave = wave_inputs(plan, group, stage_lanes, seq, execution_rows);
                    #[cfg(test)]
                    let load_plan = self.plan_override.as_ref().unwrap_or_else(|| &self.s.plan);
                    #[cfg(not(test))]
                    let load_plan = &self.s.plan;
                    let Some(entry) = self.wide_stage.compiled.get_or_compile(
                        &self.contracts,
                        load_plan,
                        wave.graph,
                    ) else {
                        return Ok(None);
                    };
                    let contract = &self.contracts.model.graphs[entry.graph_idx];
                    self.wave_upload
                        .pack_speculative_wave_compiled_with_overrides(
                            &entry.compiled,
                            contract,
                            entry.spec,
                            &self.contracts,
                            load_plan,
                            &wave,
                            &self.eos,
                            &self.wave_resident,
                            false,
                            ember_core::stage_contract::DirectSpecOverrides {
                                grammar_words: words,
                                grammar_masks: slot_masks,
                                pending_seeds: &[],
                            },
                        )
                })?;
            if let Some(report) = direct {
                self.wide_stage.stage_us = 0;
                self.wide_stage.frame = None;
                self.note_spec_frame_built(false);
                return Ok((
                    ember_core::frame::Frame::default(),
                    report,
                    PackedSlot::Active,
                    current_epoch,
                ));
            }
        }
        let writes = slot_masks
            .iter()
            .map(|&(slot, mask)| (slot, crate::grammar_serve::mask_write(0, slot, words, mask)))
            .collect();
        self.wave_frame_with_slot_masks(plan, lanes, group, execution_rows, seq, writes)
    }

    /// Build a fresh unpacked wave frame carrying caller-supplied constrained
    /// per-slot `sampling_grammar_mask` writes (used for attested width-1 DSML
    /// hetero overlap). Skips the prebuilt window frame and direct-pack arena so
    /// the constrained writes replace or omit the unconstrained `AllOnes` rows
    /// while staying pairwise disjoint for `pack_frame_resident_indexed`.
    pub(crate) fn wave_frame_with_slot_masks(
        &mut self,
        plan: &RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        group: &[Live],
        execution_rows: u64,
        seq: i64,
        slot_masks: Vec<(usize, ember_core::FrameWrite)>,
    ) -> Result<(
        ember_core::frame::Frame,
        crate::contract_stage::Report,
        PackedSlot,
        u64,
    )> {
        with_wave_stage_lanes(plan, lanes, group, execution_rows, |stage_lanes| {
            let wave = wave_inputs(plan, group, stage_lanes, seq, execution_rows);
            self.wide_stage.stage_us = 0;
            self.wide_stage.frame = None;
            let current_epoch = self.wave_resident.epoch();
            self.note_spec_frame_built(false);
            #[cfg(test)]
            let load_plan = self.plan_override.as_ref().unwrap_or_else(|| &self.s.plan);
            #[cfg(not(test))]
            let load_plan = &self.s.plan;
            let mut skip_masks = if self.s.session.is_some()
                && !self.wave_upload.is_unsynced()
                && self.wave_upload.has_arena()
                && self.wave_resident.is_enabled()
            {
                self.wave_resident
                    .resident_all_ones_mask_slots_indexed(&self.s.staging, false)
            } else {
                ember_core::stage_contract::SlotMask::EMPTY
            };
            for &(slot, _) in &slot_masks {
                skip_masks.set(slot);
            }
            let (mut frame, report, cached_mask_offset) = if let Some(entry) = self
                .wide_stage
                .compiled
                .get_or_compile(&self.contracts, load_plan, wave.graph)
            {
                let contract = &self.contracts.model.graphs[entry.graph_idx];
                let mask_off = entry.mask_buf_offset;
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
                (frame, report, Some(mask_off))
            } else {
                let (frame, report) = wave.build_with_resident_masks(
                    &self.contracts,
                    load_plan,
                    &self.eos,
                    skip_masks,
                )?;
                (frame, report, None)
            };
            let mask_buf_offset = cached_mask_offset.unwrap_or_else(|| {
                load_plan
                    .buffers
                    .iter()
                    .find(|b| b.name == "sampling_grammar_mask")
                    .and_then(|b| b.offset)
                    .unwrap_or(0)
            });
            let orig_writes = frame.writes.len();
            for (_, write) in slot_masks {
                if let Some(existing) = frame.writes[..orig_writes].iter_mut().rev().find(|w| {
                    w.launch == write.launch
                        && w.buffer == write.buffer
                        && w.len == write.len
                        && (w.offset == write.offset
                            || (w.alloc.is_some() && w.offset == mask_buf_offset + write.offset))
                }) {
                    existing.data = write.data;
                } else {
                    frame.writes.push(write);
                }
            }
            Ok((frame, report, PackedSlot::None, current_epoch))
        })
    }

    /// TP can agree a successor here. DP-EP has independent lane sets and
    /// idle participants, so only predict a repeat of this rank's input
    /// shape. Never enter a board, fund a page or enqueue a copy for it.
    pub(super) fn prepare_wave_successor(
        &mut self,
        prepare_next: bool,
        group: &mut [Live],
        lanes: &[crate::mtp_serve::ServingLane],
        plan: &RoundPlan,
        input: &crate::mtp_serve::NamedSpecGraph,
    ) -> Result<()> {
        if prepare_next {
            return self.prepare_wide_window(group, lanes);
        }
        if plan.submitted.len() > 1 && !self.deterministic && self.is_dp_ep_world() {
            self.wide_stage.frame = None;
            // Peer-copy epochs have already waited out the device window.
            // Never apply this rank-local check to TP's collective above.
            if self.last_launch_peer_drained() {
                return Ok(());
            }
            // A fused width-one mask override has its own frame builder.
            // Split proposals, in contrast, precede the verifier's masks.
            if input.graph.width == 1 && group.iter().any(Live::needs_packed_mask) {
                return Ok(());
            }
            if let Some(catalog) = &self.mtp_catalog {
                let execution_rows = catalog.execution_rows_for(input);
                self.stage_window_candidate(group, lanes, plan, &input.name, execution_rows);
            }
        }
        Ok(())
    }

    /// Steps (a) and (b) in round k's device window: agree the next
    /// boundary's plan ([`Self::prepare_wide_plan`]), fund predicted page
    /// crossings from the board's world-minimum free count
    /// ([`Self::fund_wide_window_pages`]), then build its host frame from the
    /// pre-commit lanes ([`Self::stage_window_frame`]).
    pub(crate) fn prepare_wide_window(
        &mut self,
        group: &mut [Live],
        lanes: &[crate::mtp_serve::ServingLane],
    ) -> Result<()> {
        self.prepare_wide_plan(group)?;
        if self.fund_wide_window_pages(group)? {
            self.stage_window_frame(group, lanes);
        } else {
            self.wide_stage.frame = None;
        }
        Ok(())
    }

    /// Fund every pooled lane's predicted two-step KV page deficit inside round
    /// k's device window using the window board's world-minimum `free_pages`
    /// count, preventing boundary page growth from invalidating the pre-packed
    /// `wide_stage` frame across C4–C64 waves (`docs/one-lane-window-998.md` §7).
    ///
    /// Returns `Ok(true)` when the wave has no unfunded predicted growth (so
    /// [`Self::stage_window_frame`] should build the window frame), or
    /// `Ok(false)` when no single-group wide window plan exists or predicted
    /// growth exceeds the world-minimum free count (so the caller skips a
    /// guaranteed-miss window frame build and leaves boundary eviction intact).
    ///
    /// Multi-rank lockstep: every input (`window_page_deficit` per lane and
    /// `plan.free_pages` from the window board) is world-identical across all
    /// TP ranks, so every rank either funds the exact same per-lane suffix
    /// pages or funds none. Round `k` in flight already staged its own page
    /// slice and is unaffected; any lane that finishes, cancels, or aborts
    /// returns all leased pages through `release_lane_pages`.
    pub(crate) fn fund_wide_window_pages(&mut self, group: &mut [Live]) -> Result<bool> {
        let Some(world_free) = self
            .prepared_step_plan
            .as_ref()
            .filter(|prepared| prepared.window.is_some())
            .filter(|prepared| prepared.plan.retire.is_empty() && !prepared.plan.fallback_round)
            .and_then(|prepared| {
                let wide = prepared.plan.wide_round.as_ref()?;
                let single_group = matches!(
                    wide.groups.as_slice(),
                    [only]
                        if only.kind != CohortKind::Dense
                            && only.lanes.iter().copied().eq(0..group.len())
                            && only.spec.is_some()
                );
                single_group.then_some(prepared.plan.free_pages)
            })
        else {
            return Ok(false);
        };
        if self.kv_pool.is_none() || self.hygiene == KvHygiene::Strict {
            return Ok(true);
        }
        const INLINE_LANES: usize = 512;
        let mut deficits: InlineStackVec<(usize, usize), INLINE_LANES> = InlineStackVec::new();
        let mut total_missing = 0usize;
        for (index, lane) in group.iter().enumerate() {
            let Some(missing) = self.window_page_deficit(lane) else {
                continue;
            };
            total_missing = total_missing.saturating_add(missing);
            deficits.push((index, missing), group.len());
        }
        if total_missing == 0 {
            return Ok(true);
        }
        if world_free.is_none_or(|free| free < total_missing) {
            self.wide_stage.page_skips = self.wide_stage.page_skips.saturating_add(1);
            return Ok(false);
        }
        if self
            .kv_pool
            .as_ref()
            .is_none_or(|pool| pool.free_pages() < total_missing)
        {
            anyhow::bail!(
                "wide window: the world funded {total_missing} successor page(s) across {} lane(s) \
                 but this rank's pool cannot satisfy them",
                group.len()
            );
        }
        let deficits: &[(usize, usize)] = deficits.as_slice();
        for &(index, missing) in deficits {
            let slot = group[index].slot;
            if !self.grow_pooled_lane_lease(&mut group[index], missing) {
                anyhow::bail!(
                    "slot {slot}: the world funded {missing} wide-window successor page(s) but \
                     this rank's lease refused them"
                );
            }
        }
        self.wide_stage.pages_funded = self
            .wide_stage
            .pages_funded
            .saturating_add(total_missing as u64);
        Ok(true)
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
        let masked = group.iter().any(Live::needs_packed_mask);
        let next = if self.mtp_split_enabled && (next.named.graph.width > 1 || masked) {
            match self.masked_round_graphs(catalog, &next, masked) {
                Some((proposal, _)) => Self::split_proposal_plan(&proposal, &next, lanes),
                None if masked => return,
                None => next,
            }
        } else {
            next
        };
        let execution_rows = catalog.execution_rows_for(&next.named);
        self.stage_window_candidate(group, lanes, &next, &next.named.name, execution_rows);
    }

    // Split DP-EP uses the agreed verifier's submission and lengths, but
    // the next frame belongs to the proposal, not to the chosen verifier.
    fn stage_window_candidate(
        &mut self,
        group: &[Live],
        lanes: &[crate::mtp_serve::ServingLane],
        next: &RoundPlan,
        graph: &str,
        execution_rows: u64,
    ) {
        let seq = crate::serve::wave_plan::spec_wave_sequence(self.submission, lanes);
        let _ = with_wave_stage_lanes(next, lanes, group, execution_rows, |stage_lanes| {
            let wave = SpecWaveInputs {
                graph,
                ..wave_inputs(next, group, stage_lanes, seq, execution_rows)
            };
            #[cfg(test)]
            let load_plan = self.plan_override.as_ref().unwrap_or_else(|| &self.s.plan);
            #[cfg(not(test))]
            let load_plan = &self.s.plan;
            let verdict = match self.wide_stage.probe.first() {
                Some((k, v)) if k.as_ref() == graph => *v,
                _ => {
                    if let Some(pos) = self
                        .wide_stage
                        .probe
                        .iter()
                        .position(|(k, _)| k.as_ref() == graph)
                    {
                        let v = self.wide_stage.probe[pos].1;
                        self.wide_stage.probe.swap(0, pos);
                        v
                    } else {
                        let verdict = crate::contract_spec::speculative_batch_outcome_independence(
                            &self.contracts,
                            load_plan,
                            &self.eos,
                            &wave,
                        )
                        .ok();
                        let pos = self.wide_stage.probe.len();
                        self.wide_stage.probe.push((graph.into(), verdict));
                        if pos > 0 {
                            self.wide_stage.probe.swap(0, pos);
                        }
                        verdict
                    }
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
                    ember_core::stage_contract::SlotMask::EMPTY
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
                if !packed && skip_masks.any() {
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
                ember_core::stage_contract::SlotMask::EMPTY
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
            if !packed && skip_masks.any() {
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
mod dp_ep_window_tests {
    use super::*;
    use crate::serve::tests::{mtp_advanced_live, replay_serving};

    #[test]
    fn rank_local_preview_reuses_only_exact_independent_fused_or_proposal_frames() {
        const FUSED: &str = "packed-speculative4x8-drafts7-tokens32";
        const PROPOSAL: &str = "packed-proposal4x8-drafts7";
        const VERIFY: &str = "packed-verify4x8-drafts7-tokens32";
        for input in [FUSED, PROPOSAL] {
            for counter in [
                None,
                Some(("pending_token_ids", 8)),
                Some(("consumed_tokens", 19)),
            ] {
                let names = [FUSED, PROPOSAL, VERIFY];
                let (mut pkg, mut load) = crate::contract_spec::measured_packed_gb202(&names);
                pkg.model
                    .graphs
                    .retain(|g| names.contains(&g.name.as_str()));
                let crate::mtp_serve::PackageEligibility::Eligible(catalog) =
                    crate::mtp_serve::SpeculativeCatalog::classify(&pkg.model)
                else {
                    panic!("expected a split catalogue");
                };
                if let Some((name, source)) = counter {
                    crate::contract_spec::bind_counter(&mut pkg, &mut load, input, name, source);
                }
                let mut serving = replay_serving(false, &[], false);
                serving.test_world = Some(crate::serve::dp_ep_wave::dp_ep_audit_tests::dp4_world());
                serving.contracts = pkg;
                serving.plan_override = Some(load);
                let mut group: Vec<_> = (0..4)
                    .map(|slot| {
                        let mut live = mtp_advanced_live(41, 7, 512, &[]).0;
                        live.slot = slot;
                        live.pages = vec![10 + slot as i32, 20 + slot as i32];
                        live
                    })
                    .collect();
                // The Wide executor can move every sidecar out of the live set.
                let mut lanes: Vec<_> = group.iter_mut().map(|l| l.mtp.take().unwrap()).collect();
                let fused = catalog.graphs().iter().find(|g| g.name == FUSED).unwrap();
                let mut plan = RoundPlan {
                    named: if input == PROPOSAL {
                        catalog.split_verifiers()[0].clone()
                    } else {
                        fused.clone()
                    },
                    lengths: vec![Some(8); 4],
                    submitted: vec![0, 1, 2, 3],
                    total_rows: 32,
                    width_reason: None,
                    probe: false,
                    ledger_decision: None,
                };
                let named = if input == PROPOSAL {
                    catalog.split_proposals()[0].clone()
                } else {
                    fused.clone()
                };
                let rows = catalog.execution_rows_for(&named);
                serving.mtp_catalog = Some(catalog);
                serving.submission = serving.wave_sequence(&lanes);
                let seq = serving.wave_sequence(&lanes);
                serving.deterministic = true;
                serving
                    .prepare_wave_successor(false, &mut group, &lanes, &plan, &named)
                    .unwrap();
                assert_eq!(serving.spec_frames_built_during_flight, 0);
                serving.deterministic = false;
                serving.host_tier.force_peer_drained_for_test = true;
                serving
                    .prepare_wave_successor(false, &mut group, &lanes, &plan, &named)
                    .unwrap();
                assert_eq!(serving.spec_frames_built_during_flight, 0);
                serving.host_tier.force_peer_drained_for_test = false;
                serving
                    .prepare_wave_successor(false, &mut group, &lanes, &plan, &named)
                    .unwrap();
                assert!(serving.prepared_step_plan.is_none());
                assert_eq!(
                    serving.spec_frames_built_during_flight,
                    u64::from(counter.is_none())
                );
                plan.named = named;
                lanes[0].lane.consumed += 1;
                lanes[0].lane.pending = Some(17);
                let (preview, report, _, _) = serving
                    .wave_frame(&plan, &lanes, &group, rows, seq)
                    .unwrap();
                assert_eq!(
                    serving.spec_frames_built_after_sync,
                    u64::from(counter.is_some())
                );
                let (fresh, fresh_report, _, _) = serving
                    .wave_frame(&plan, &lanes, &group, rows, seq)
                    .unwrap();
                assert_eq!(preview.writes, fresh.writes);
                assert_eq!(report.frame, fresh_report.frame);
                assert_eq!(report.graph, input);
                if counter.is_some() {
                    continue;
                }
                for change in 0..5 {
                    serving
                        .prepare_wave_successor(false, &mut group, &lanes, &plan, &plan.named)
                        .unwrap();
                    match change {
                        0 => group[3].pages[1] += 1,
                        1 => lanes[1].lane.generation += 1,
                        2 => plan.lengths[2] = Some(7),
                        3 => serving.wave_resident.invalidate(),
                        _ => serving.submission += 1,
                    }
                    let seq = serving.wave_sequence(&lanes);
                    let before = serving.spec_frames_built_after_sync;
                    let (rebuilt, _, _, _) = serving
                        .wave_frame(&plan, &lanes, &group, rows, seq)
                        .unwrap();
                    assert_eq!(serving.spec_frames_built_after_sync, before + 1);
                    let (fresh, _, _, _) = serving
                        .wave_frame(&plan, &lanes, &group, rows, seq)
                        .unwrap();
                    assert_eq!(rebuilt.writes, fresh.writes);
                }
            }
        }
    }
}

#[cfg(test)]
mod c1_tests {
    use super::*;
    use crate::mtp_serve::{
        PackageEligibility, RoundCosts, ServingLane, SpeculativeCatalog, VerificationPolicy,
    };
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
        let (mut pkg, _plan) = crate::contract_spec::measured_packed_gb202(&[
            "packed-speculative1x8-drafts7-tokens8",
            "packed-speculative16x8-drafts7-tokens64",
        ]);
        pkg.model.graphs.retain(|g| {
            matches!(
                g.name.as_str(),
                "packed-speculative1x8-drafts7-tokens8" | "packed-speculative16x8-drafts7-tokens64"
            )
        });
        let PackageEligibility::Eligible(catalog) = SpeculativeCatalog::classify(&pkg.model) else {
            panic!("measured gb202 catalog must be eligible");
        };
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

    #[test]
    fn inline_stack_vec_handles_empty_inline_boundary_spill_and_fill_exact() {
        for count in [0usize, 1, 7, 8, 9, 25] {
            let mut v: InlineStackVec<usize, 8> = InlineStackVec::new();
            for i in 0..count {
                v.push(i * 3 + 1, count);
            }
            let expected: Vec<usize> = (0..count).map(|i| i * 3 + 1).collect();
            assert_eq!(v.as_slice(), expected.as_slice());
            for elem in v.as_mut_slice() {
                *elem += 10;
            }
            let expected_mut: Vec<usize> = expected.iter().map(|&x| x + 10).collect();
            assert_eq!(v.as_slice(), expected_mut.as_slice());

            let mut filled: InlineStackVec<Option<usize>, 8> = InlineStackVec::new();
            filled.fill_exact(count, None);
            assert_eq!(filled.as_slice().len(), count);
            assert!(filled.as_slice().iter().all(Option::is_none));
            for (idx, slot) in filled.as_mut_slice().iter_mut().enumerate() {
                *slot = Some(idx);
            }
            let want_filled: Vec<Option<usize>> = (0..count).map(Some).collect();
            assert_eq!(filled.as_slice(), want_filled.as_slice());
        }
    }

    #[test]
    fn compiled_spec_and_local_cache_mru_alternation_and_invalidation() {
        let (mut pkg, plan) = crate::contract_spec::measured_packed_gb202(&[
            "packed-speculative1x8-drafts7-tokens8",
            "packed-speculative16x8-drafts7-tokens64",
        ]);
        let g0 = "packed-speculative1x8-drafts7-tokens8";
        let g1 = "packed-speculative16x8-drafts7-tokens64";
        let expected_mask_off = plan
            .buffers
            .iter()
            .find(|b| b.name == "sampling_grammar_mask")
            .and_then(|b| b.offset)
            .unwrap_or(0);

        let mut spec_cache = CompiledSpecCache::default();
        let idx0 = spec_cache
            .get_or_compile(&pkg, &plan, g0)
            .unwrap()
            .graph_idx;
        assert_eq!(
            spec_cache
                .get_or_compile(&pkg, &plan, g0)
                .unwrap()
                .mask_buf_offset,
            expected_mask_off
        );
        let idx1 = spec_cache
            .get_or_compile(&pkg, &plan, g1)
            .unwrap()
            .graph_idx;
        assert_ne!(idx0, idx1);
        // Steady-state alternating pair hits 2-slot MRU in both directions.
        for _ in 0..8 {
            assert_eq!(
                spec_cache
                    .get_or_compile(&pkg, &plan, g0)
                    .unwrap()
                    .graph_idx,
                idx0
            );
            assert_eq!(
                spec_cache
                    .get_or_compile(&pkg, &plan, g1)
                    .unwrap()
                    .graph_idx,
                idx1
            );
        }
        assert!(spec_cache.get_or_compile(&pkg, &plan, "missing").is_none());

        let mut local_cache = CompiledLocalCache::default();
        let (l0, _) = local_cache.get_or_compile(&pkg, &plan, g0).unwrap();
        let (l1, _) = local_cache.get_or_compile(&pkg, &plan, g1).unwrap();
        assert_eq!(l0, idx0);
        assert_eq!(l1, idx1);
        assert_eq!(local_cache.get_or_compile(&pkg, &plan, g0).unwrap().0, l0);
        assert_eq!(local_cache.get_or_compile(&pkg, &plan, g1).unwrap().0, l1);

        // Removing a graph from `pkg.model.graphs` invalidates cleanly even with
        // unchanged slice capacity (length changes fingerprint, plus swap_remove path).
        pkg.model.graphs[l0].name = "renamed-graph".to_string();
        assert!(local_cache.get_or_compile(&pkg, &plan, g0).is_none());
        assert_eq!(local_cache.get_or_compile(&pkg, &plan, g1).unwrap().0, l1);
    }

    #[test]
    #[ignore = "microbenchmark: run explicitly with taskset -c 0 cargo test --release -- --ignored --nocapture"]
    fn bench_wide_successor_mru_and_stack_init_ab() {
        use std::hint::black_box;
        use std::time::Instant;
        println!();

        let (pkg, plan) = crate::contract_spec::measured_packed_gb202(&[
            "packed-speculative1x8-drafts7-tokens8",
            "packed-speculative16x8-drafts7-tokens64",
        ]);
        let g0 = "packed-speculative1x8-drafts7-tokens8";
        let g1 = "packed-speculative16x8-drafts7-tokens64";

        // 1. Alternating 2-graph CompiledSpecCache lookup: 2-slot MRU vs SipHash double lookup.
        let mut mru = CompiledSpecCache::default();
        assert!(mru.get_or_compile(&pkg, &plan, g0).is_some());
        assert!(mru.get_or_compile(&pkg, &plan, g1).is_some());

        let mut old_map: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
        old_map.insert(g0.to_string(), 0);
        old_map.insert(g1.to_string(), 1);
        let iters = 400_000usize;
        let t_old = Instant::now();
        let mut acc_old = 0usize;
        for i in 0..iters {
            let g = if i & 1 == 0 { g0 } else { g1 };
            let _fp = black_box(CompiledSpecCache::fingerprint(&pkg, &plan));
            if old_map.contains_key(g) {
                acc_old = acc_old.wrapping_add(*old_map.get(g).unwrap());
            }
        }
        let old_ns = t_old.elapsed().as_nanos() as f64 / iters as f64;
        let t_new = Instant::now();
        let mut acc_new = 0usize;
        for i in 0..iters {
            let g = if i & 1 == 0 { g0 } else { g1 };
            let entry = mru.get_or_compile(&pkg, &plan, black_box(g)).unwrap();
            acc_new = acc_new.wrapping_add(entry.graph_idx);
        }
        let new_ns = t_new.elapsed().as_nanos() as f64 / iters as f64;
        black_box((acc_old, acc_new));
        println!(
            "AB compiled_spec_cache_2graph_alt: old_siphash_double={old_ns:.2} ns/op new_2slot_mru={new_ns:.2} ns/op speedup={:.2}x",
            old_ns / new_ns.max(0.01)
        );

        // 2. with_wave_stage_lanes stack init: [SpecStageLane; 256] vs InlineStackVec<_, 256>.
        let pages: Vec<i32> = (0..16).collect();
        for n in [1usize, 8, 32, 64] {
            let rounds = 200_000usize;
            let t0 = Instant::now();
            let mut sum0 = 0i64;
            for r in 0..rounds {
                let mut stack = [crate::contract_stage::SpecStageLane {
                    row: 0,
                    slot: 0,
                    state_slot: 0,
                    generation: 0,
                    consumed: 0,
                    length: 0,
                    pending: 0,
                    pages: &[],
                    seed: 0,
                    top_k: 0,
                    eos_count: 0,
                }; 256];
                for (row, slot) in stack.iter_mut().enumerate().take(n) {
                    *slot = crate::contract_stage::SpecStageLane {
                        row,
                        slot: row as i64,
                        state_slot: row as i64,
                        generation: 1,
                        consumed: (r + row) as i64,
                        length: 6,
                        pending: 42,
                        pages: &pages,
                        seed: 0,
                        top_k: 0,
                        eos_count: 1,
                    };
                }
                let s = black_box(&stack[..n]);
                sum0 = sum0.wrapping_add(s[n - 1].consumed);
            }
            let ns0 = t0.elapsed().as_nanos() as f64 / rounds as f64;

            let t1 = Instant::now();
            let mut sum1 = 0i64;
            for r in 0..rounds {
                let mut buf: InlineStackVec<crate::contract_stage::SpecStageLane<'_>, 256> =
                    InlineStackVec::new();
                for row in 0..n {
                    buf.push(
                        crate::contract_stage::SpecStageLane {
                            row,
                            slot: row as i64,
                            state_slot: row as i64,
                            generation: 1,
                            consumed: (r + row) as i64,
                            length: 6,
                            pending: 42,
                            pages: &pages,
                            seed: 0,
                            top_k: 0,
                            eos_count: 1,
                        },
                        n,
                    );
                }
                let s = black_box(buf.as_slice());
                sum1 = sum1.wrapping_add(s[n - 1].consumed);
            }
            let ns1 = t1.elapsed().as_nanos() as f64 / rounds as f64;
            assert_eq!(sum0, sum1);
            println!(
                "AB with_wave_stage_lanes C={n:2}: old_24k_zeroinit={ns0:.1} ns/op new_uninit={ns1:.1} ns/op speedup={:.2}x",
                ns0 / ns1.max(0.01)
            );
        }

        // 3. fund_wide_window_pages no-deficit steady path (~98% of decode steps):
        // [(0,0); 512] zero-init vs InlineStackVec<(usize,usize), 512>.
        let rounds = 400_000usize;
        let t0 = Instant::now();
        let mut s0 = 0usize;
        for r in 0..rounds {
            let stack = [(0usize, 0usize); 512];
            let s = black_box(&stack[..0]);
            s0 = s0.wrapping_add(s.len() + (r & 1));
        }
        let ns0 = t0.elapsed().as_nanos() as f64 / rounds as f64;
        let t1 = Instant::now();
        let mut s1 = 0usize;
        for r in 0..rounds {
            let buf: InlineStackVec<(usize, usize), 512> = InlineStackVec::new();
            let s = black_box(buf.as_slice());
            s1 = s1.wrapping_add(s.len() + (r & 1));
        }
        let ns1 = t1.elapsed().as_nanos() as f64 / rounds as f64;
        assert_eq!(s0, s1);
        println!(
            "AB fund_wide_window_pages_nodeficit: old_8k_zeroinit={ns0:.1} ns/op new_uninit={ns1:.1} ns/op speedup={:.2}x",
            ns0 / ns1.max(0.01)
        );
    }
}
