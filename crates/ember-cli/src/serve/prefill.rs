//! The prefill ladder: begin, stage, step, launch and publish a request's
//! prefill, plus its readback; moved out of `serve.rs` unchanged (wave 1).
use super::*;

pub(super) mod pipeline;

/// Direct all-ones `admission_grammar_mask` write without allocating an
/// intermediate `Vec<u32>` (`u32::MAX.to_le_bytes()` is `[0xFF; 4]`).
#[inline]
pub(super) fn disabled_admission_mask_write(
    launch: usize,
    lane: usize,
    words: usize,
) -> ember_core::FrameWrite {
    let byte_len = words * 4;
    ember_core::FrameWrite {
        launch,
        buffer: "admission_grammar_mask".to_string(),
        offset: (lane * byte_len) as u64,
        alloc: None,
        data: Some(vec![0xFFu8; byte_len]),
        len: byte_len,
        addr: 0,
        synchronous: false,
        stream: None,
    }
}

/// Minimum active rank prefill lanes (including the lane being admitted)
/// required to lift non-terminal `EncoderOnly` prefill chunks above
/// `--admission-prefill-chunk` while decode lanes are active.
///
/// Mirrors Flare's `WIDE_ENCODER_BACKLOG_UNCAP_LANES = 2`: a lone sporadic
/// joiner stays capped at `--admission-prefill-chunk` (2,048) to protect
/// low-concurrency decode ITL, and cold-ramp non-pioneers (`active_decode == 0`)
/// stay capped at `--admission-prefill-chunk` so `#2137` shared-head pioneers
/// (admitted with `cap = None`) retain exclusive `prefill4096` priority to
/// publish the shared head first. Once decode is active and a sustained
/// prefill backlog (`>= 2` active prefill lanes on this rank) forms,
/// non-terminal `EncoderOnly` chunks widen to `--prefill-chunk` (4,096) while
/// closing `terminal_prefill*` chunks stay capped at
/// `--admission-prefill-chunk` so `#2179` `HeteroSplit` overlap stays intact.
const JOIN_ENCODER_BACKLOG_UNCAP_LANES: u64 = 2;

/// Resolve the optional `(slot, pages)` page-table row upload for a dense batch
/// prefill launch.
///
/// DSV4.1 / ABI-6 maintenance graphs (`init*`, `restore*`, `snapshot*`) do not
/// bind `page_tables` in their input contracts, yet the device maintenance
/// kernel reads/writes `Tables[slot, endpoint / page_tokens]` whenever
/// `consumed % page_tokens != 0` (`#2552`). Skip emission whenever the launch's
/// staged `writes` already carry a `"page_tables"` write or the pending window
/// has already been uploaded.
fn dense_launch_page_table_arg<'a>(
    state: &PrefillState,
    slot: i64,
    pages: &'a [i32],
    writes: &[&ember_core::frame::FrameWrite],
) -> Result<Option<(usize, &'a [i32])>> {
    if writes.iter().any(|w| w.buffer == "page_tables") {
        return Ok(None);
    }
    state.pending_page_table(slot, pages)
}

/// Whether `prefill_prebuild_first` must leave `state.first_rung = None`.
///
/// Launches backed by [`crate::contract_stage::DeferredLocalLaunches`]
/// (`init*`/`restore*`/`resume*`) hold zero entries in `state.frame.writes`
/// and execute directly through the zero-materialization
/// `enqueue_local_stage_writes_opt_page_table` / `LocalStateBurstArena` path
/// with `AdmissionResident` elision. Skipping `prefill_prebuild_first` keeps
/// `first_rung == None` (preserving `LocalStateBurstArena` eligibility and
/// avoiding `FrameWrite` materialization or stale deferred sequence words).
#[inline]
fn should_skip_prefill_prebuild_first(state: &PrefillState) -> bool {
    state.next != 0
        || state.first_rung.is_some()
        || state.reports.is_empty()
        || state.local_launches.get(0).is_some()
}

/// Replace an existing `(buffer, offset, len)` write in-place (preserving
/// pairwise-disjoint VA ranges for ascending-VA coalescing) or append it when
/// absent.
fn upsert_local_write(
    writes: &mut Vec<ember_core::stage_contract::LocalStageWrite>,
    replacement: ember_core::stage_contract::LocalStageWrite,
) {
    let len = replacement.len();
    if let Some(existing) = writes.iter_mut().find(|w| {
        w.buffer.as_ref() == replacement.buffer.as_ref()
            && w.offset == replacement.offset
            && w.len() == len
    }) {
        *existing = replacement;
    } else {
        writes.push(replacement);
    }
}

/// Outcome of one dense prefill rung step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DenseRungOutcome {
    /// Non-sampling, non-state-transfer rung deferred into `PendingDenseRung`
    /// under depth-2 event-fenced pipelining; caller advances immediately to
    /// `k + 1` with zero `cuStreamSynchronize`.
    Deferred,
    /// Rung drained synchronously; continue to the next rung if any remain.
    Continue,
    /// Rung drained synchronously and ended the ladder early (or completed the
    /// final rung).
    Stop,
}

impl Serving {
    /// Prefill one request and stop at its first decode step.
    ///
    /// The launches up to the first decode are the request's own: its state row, its
    /// page window, its snapshot. Only the decode steps are shared, which is the part
    /// that costs a launch per token per request.
    pub(super) fn prepare_live(&mut self, live: &mut Live, cohort: usize) -> Result<()> {
        // A continuous-admission join may execute its prefill ladder one
        // launch per decode boundary (`--admission-prefill-chunk`); the serial
        // and wave paths execute the same ladder in one call and therefore
        // keep their exact launch sequence.
        self.note_plan_progress();
        // A CPU replay with the boundary-loop opt-in has no package to stage a
        // ladder from: the scripted decode step stands in for prefill
        // publication. Every other scripted test keeps the production ladder
        // helpers it drives.
        #[cfg(test)]
        if self.scripted_decode {
            return Ok(());
        }
        if live.prefill.is_none()
            && live.mtp_prefill.is_none()
            && !self.prefill_begin(live, cohort)?
        {
            return Ok(());
        }
        self.drain_staged_prefill_ladder(live)
    }

    /// Drain an already-staged dense or MTP prefill ladder to completion,
    /// routing whole-ladder runs through depth-2 event-fenced pipelining on
    /// non-deterministic device boots (`drain_mtp_whole_ladder` /
    /// `drain_dense_whole_ladder`) and falling back cleanly to `prefill_step`
    /// on CPU replays, `--deterministic`, or lockstep refused restores.
    pub(super) fn drain_staged_prefill_ladder(&mut self, live: &mut Live) -> Result<()> {
        while live.prefill.is_some() || live.mtp_prefill.is_some() {
            if self.s.session.is_some() && !self.deterministic {
                if live
                    .mtp_prefill
                    .as_ref()
                    .is_some_and(|state| state.whole_ladder)
                {
                    self.drain_mtp_whole_ladder(live)?;
                    continue;
                }
                if live
                    .prefill
                    .as_ref()
                    .is_some_and(|state| state.whole_ladder)
                    && !live.restore_refused()
                {
                    self.drain_dense_whole_ladder(live)?;
                    continue;
                }
            }
            self.prefill_step(live)?;
        }
        Ok(())
    }

    /// Stage the prefill ladder and stop before its first launch. Returns
    /// `false` only when the lane needs no prefill state (a gone lane); a
    /// speculative lane's staged MTP ladder is a normal prefill state that
    /// `prefill_step` drains one rung per boundary.
    pub(super) fn prefill_begin(&mut self, live: &mut Live, cohort: usize) -> Result<bool> {
        let staged = self.prefill_stage_ladder(live, cohort)?;
        if staged {
            // Admission: arm the first Engram-consuming rung before the
            // ladder's `init`/`restore` launch. The frame survives that rung
            // (`take_prearmed_engram` does not consume it for a graph that
            // stages no rows) and the first prefill launch takes it.
            let Live {
                ids,
                prefill,
                mtp_prefill,
                ..
            } = live;
            if let Some(state) = prefill.as_mut() {
                self.prefetch_first_engram_rung(
                    ids,
                    &state.reports,
                    state.whole_ladder,
                    &mut state.prearmed,
                )?;
            } else if let Some(state) = mtp_prefill.as_mut() {
                self.prefetch_first_engram_rung(
                    ids,
                    &state.reports,
                    state.whole_ladder,
                    &mut state.prearmed,
                )?;
            }
        }
        Ok(staged)
    }

    /// Stage one lane's prefill ladder for a multi-lane initial wave drained
    /// through [`Self::run_initial_wave_prefill_cohorts`].
    ///
    /// Clears `state.whole_ladder` before arming the first Engram-consuming
    /// rung so every lane prefetches into the concurrent
    /// `PrearmedEngram::Gathered` pool (which `execute_packed_prefill_cohort_with_next`
    /// stitches via `launch_with_engram_prearmed_concat`) rather than colliding
    /// on the 2-frame `Staged` FIFO.
    pub(super) fn prefill_begin_for_packed_cohort(
        &mut self,
        live: &mut Live,
        cohort: usize,
    ) -> Result<bool> {
        self.note_plan_progress();
        #[cfg(test)]
        if self.scripted_decode {
            return Ok(false);
        }
        if live.prefill.is_some() || live.mtp_prefill.is_some() {
            if let Some(state) = live.prefill.as_mut() {
                state.whole_ladder = false;
            }
            if let Some(state) = live.mtp_prefill.as_mut() {
                state.whole_ladder = false;
            }
            return Ok(true);
        }
        let staged = self.prefill_stage_ladder(live, cohort)?;
        if staged {
            let Live {
                ids,
                prefill,
                mtp_prefill,
                ..
            } = live;
            if let Some(state) = prefill.as_mut() {
                state.whole_ladder = false;
                self.prefetch_first_engram_rung(ids, &state.reports, false, &mut state.prearmed)?;
            } else if let Some(state) = mtp_prefill.as_mut() {
                state.whole_ladder = false;
                self.prefetch_first_engram_rung(ids, &state.reports, false, &mut state.prearmed)?;
            }
        }
        Ok(staged)
    }

    /// Resolve the `(terminal_cap, encoder_cap)` pair for a continuous join.
    ///
    /// - Keeps `terminal_cap` at `cap` (`--admission-prefill-chunk`, 2,048) so
    ///   closing `terminal_prefill*` launches always preserve `#2179`
    ///   `HeteroSplit` decode overlap even if peer DP-EP ranks are decoding.
    /// - On non-TP4 boots (`!self.world || self.is_dp_ep_world()`) whose
    ///   package declares wide `TERMINAL_PREFILL` graphs and whose boot
    ///   `--prefill-chunk` exceeds `cap`, lifts non-terminal `EncoderOnly`
    ///   chunks to `--prefill-chunk` (4,096) when decode is already active and
    ///   a prefill backlog (`active_prefill_lanes >= 2`) is queued on this
    ///   rank.
    /// - Leaves cold-ramp non-pioneers (`active_decode_lanes == 0`, preserving
    ///   exclusive `prefill4096` priority for `#2137` uncapped pioneers), TP4
    ///   lockstep worlds, non-terminal packages, `--prefill-chunk <= cap`, and
    ///   lone sporadic joiners behind active decode completely unchanged.
    pub(super) fn effective_join_prefill_caps(
        &mut self,
        cap: Option<usize>,
    ) -> (Option<usize>, Option<usize>) {
        let Some(join_cap) = cap else {
            return (None, None);
        };
        let boot_chunk = usize::try_from(self.prefill_chunk).unwrap_or(usize::MAX);
        if boot_chunk <= join_cap || (self.world && !self.is_dp_ep_world()) {
            return (Some(join_cap), None);
        }
        self.ensure_contract_cache_ready();
        if !self.dense_resident.contract_cache().has_terminals() {
            return (Some(join_cap), None);
        }
        let active_decode = self
            .metrics
            .active_decode_lanes
            .load(std::sync::atomic::Ordering::Relaxed);
        let active_prefill = self
            .metrics
            .active_prefill_lanes
            .load(std::sync::atomic::Ordering::Relaxed);
        let widen_encoder = active_decode > 0 && active_prefill >= JOIN_ENCODER_BACKLOG_UNCAP_LANES;
        (Some(join_cap), widen_encoder.then_some(boot_chunk))
    }

    /// Stage the prefill ladder under an explicit chunk cap.
    ///
    /// A lane admitted from a continuous join boundary runs its whole ladder
    /// inside [`crate::contract_stage::with_prefill_chunk_caps`], so every
    /// builder it reaches (`plan_ladder`, `default_ladder*`,
    /// `default_ladder_publisher`, `batch_prefill_ladder`, and
    /// `contract_stage::ladder`/`fit_prefill_windows`) sees
    /// `--admission-prefill-chunk` for terminal chunks (preserving `#2179`
    /// `HeteroSplit` overlap), while allowing non-terminal `EncoderOnly`
    /// chunks to widen to `--prefill-chunk` when decode is active and a
    /// prefill backlog (`>= 2` prefill lanes on this rank) is queued. The cap
    /// applies only to that lane: a cold prompt and the initial wave keep the
    /// boot chunk. The #333 final-chunk guard runs inside the same scoped
    /// `chunk_ladder`/`fit_prefill_windows` path, so a joiner never samples
    /// from `prefill256` even when the boot chunk would allow it.
    pub(super) fn prefill_begin_with_cap(
        &mut self,
        live: &mut Live,
        cap: Option<usize>,
        cohort: usize,
    ) -> Result<bool> {
        let (terminal_cap, encoder_cap) = self.effective_join_prefill_caps(cap);
        let staged = match terminal_cap {
            Some(term_cap) => {
                crate::contract_stage::with_prefill_chunk_caps(Some(term_cap), encoder_cap, || {
                    self.prefill_stage_ladder(live, cohort)
                })?
            }
            None => self.prefill_stage_ladder(live, cohort)?,
        };
        if staged {
            // A capped ladder is the chunk-stepped continuous join: it will
            // launch one rung per boundary with decode steps between them, so
            // its lookahead is the deferred form. Arming window 0 here, before
            // the ladder's non-consuming init/restore rung, gives its gather
            // the admission-to-first-rung window instead of the rung's own.
            let Live {
                ids,
                prefill,
                mtp_prefill,
                ..
            } = live;
            let whole_ladder = cap.is_none();
            if let Some(state) = prefill.as_mut() {
                self.prefetch_first_engram_rung(
                    ids,
                    &state.reports,
                    whole_ladder && state.whole_ladder,
                    &mut state.prearmed,
                )?;
            } else if let Some(state) = mtp_prefill.as_mut() {
                self.prefetch_first_engram_rung(
                    ids,
                    &state.reports,
                    whole_ladder && state.whole_ladder,
                    &mut state.prearmed,
                )?;
            }
        }
        Ok(staged)
    }

    /// Build and copy the first rung's host frame before its launch is due.
    ///
    /// A prepared join stages its ladder off the boundary, then issues the
    /// same `frame.block(0)` and H2D copies `prefill_launch` would do. The
    /// copies queue behind the current step on the serving stream but their
    /// host work is off the boundary; the launch and its readback remain in
    /// `prefill_launch`. Best effort: a boot without a device or a failed copy
    /// leaves `first_rung = None`, and the launch redoes the work.
    pub(super) fn prefill_prebuild_first(&mut self, live: &mut Live) -> Result<()> {
        if self.s.session.is_none() {
            return Ok(());
        }
        let Some(mut state) = live.prefill.take() else {
            return Ok(());
        };
        if should_skip_prefill_prebuild_first(&state) {
            live.prefill = Some(state);
            return Ok(());
        }
        let graph = state.reports[0].graph.clone();
        let words = self.grammar.as_ref().map_or(0, |boot| boot.mask_words);
        let admission = graph.starts_with("init") || graph.starts_with("restore");
        let sampling_launch = is_sampling_launch(&self.contracts, &graph);
        let mut extra_writes: Vec<ember_core::FrameWrite> = Vec::with_capacity(3);
        if words > 0 {
            if let Some(lane) = live.grammar.as_mut() {
                if lane.complete {
                    // The launch will short-circuit; no frame to prebuild.
                    live.prefill = Some(state);
                    return Ok(());
                }
                if admission {
                    extra_writes.push(crate::grammar_serve::admission_mask_write(
                        0,
                        0,
                        words,
                        lane.launch_mask(),
                    ));
                    extra_writes.push(crate::grammar_serve::admission_enabled_write(0, 0, true));
                }
                if sampling_launch {
                    extra_writes.push(crate::grammar_serve::mask_write(
                        0,
                        live.slot as usize,
                        words,
                        lane.launch_mask(),
                    ));
                }
            } else {
                if admission {
                    extra_writes.push(disabled_admission_mask_write(0, 0, words));
                    extra_writes.push(crate::grammar_serve::admission_enabled_write(0, 0, false));
                }
                if sampling_launch {
                    extra_writes.push(crate::grammar_serve::disabled_mask_write(
                        0,
                        live.slot as usize,
                        words,
                    ));
                }
            }
        }
        let launch_index = state
            .staging
            .launch_index
            .get_or_insert_with(|| state.frame.launch_index());
        let writes: Vec<&ember_core::frame::FrameWrite> = launch_index
            .indices(0)
            .iter()
            .map(|&i| &state.frame.writes[i])
            .chain(extra_writes.iter())
            .collect();
        let writes_have_page_tables = writes.iter().any(|w| w.buffer == "page_tables");
        let mut immediate = Vec::with_capacity(writes.len());
        let mut deferred = Vec::new();
        for w in writes {
            // A write whose value the next launch may replace cannot be copied
            // now: the state command block and grammar rows are shared, the
            // reserved frame/sequence words (and every single-instance scalar)
            // select this launch's completion row, and a stale selector makes
            // the launch publish into another frame (#570). Everything else is
            // lane-scoped and safe to copy off the boundary.
            if prebuild_defers(&self.s.plan, w) {
                deferred.push(w.clone());
            } else {
                immediate.push(w);
            }
        }
        if !immediate.is_empty() {
            // Pre-admit runs only when no dense or speculative step is in
            // flight (`pre_admit_next_join`), so the serving stream is idle and
            // we can batch all lane-scoped writes through the persistent locked
            // `prefill_upload` arena (coalesced asynchronous HtoD copies and one
            // stream join so the arena stays ready for the actual launch, without
            // allocating a per-request 256 KiB host arena). Only if
            // `prefill_upload` was left unsynced by a prior fault do we fall back
            // to the ladder's local `PrefillStage`.
            let staged = if !self.prefill_upload.is_unsynced() {
                match self.enqueue_prefill_writes(&immediate, None, "prebuild staging") {
                    Ok(mut staged_owner) => {
                        let synced = self
                            .sync_stream_watched(
                                "prefill prebuild staging",
                                super::stall::RoundShape::prefill(None),
                            )
                            .context("prefill prebuild staging stream");
                        if synced.is_ok() {
                            self.prefill_upload.synced();
                            staged_owner.mark_drained();
                        }
                        // On `Err`, `staged_owner` drops with `is_enqueued()`
                        // still true and automatically leaks all submitted
                        // pageable bytes (#563); `prefill_upload.unsynced`
                        // remains armed for the pinned path.
                        synced
                    }
                    Err((mut staged_owner, error)) => {
                        self.settle_abandoned_prefill_upload(&mut staged_owner, true);
                        Err(error)
                    }
                }
            } else {
                self.wave_resident.invalidate();
                staging::stage_prefill_block(
                    &mut state.staging,
                    &immediate,
                    |w| self.s.staging.staging_va(w),
                    |va, data, label| {
                        self.s
                            .cuda
                            .copy_htod_async(self.stream, va, data)
                            .with_context(|| format!("prebuild staging {label} at {va:#x}"))
                    },
                    || {
                        self.sync_stream_watched(
                            "prefill prebuild staging",
                            super::stall::RoundShape::prefill(None),
                        )
                        .context("prefill prebuild staging stream")
                    },
                )
                .map(|_| ())
            };
            if let Err(error) = staged {
                live.prefill = Some(state);
                return Err(error);
            }
        }
        if writes_have_page_tables {
            state.page_table_window_len = 0;
        }
        state.first_rung = Some(PrefillRung { deferred });
        live.prefill = Some(state);
        Ok(())
    }

    /// The ladder staging shared by the uncapped and joiner-capped starts.
    pub(super) fn prefill_stage_ladder(&mut self, live: &mut Live, cohort: usize) -> Result<bool> {
        // The handle was submitted at admission. Taking it here gives this
        // lane its own read-ahead; a lane that takes the MTP path, is gone, or
        // has no handle falls back to the synchronous range stage.
        //
        // A per-lane `decode1` wave has no read-ahead at all: its prefill must
        // reproduce the serial single-request launch byte for byte, and the
        // serial path stages no Engram rows. Staging them here changes the
        // layer-1 state (the first band after `state_row + 0x10800`) and every
        // later band, which is the per-lane prefill divergence this probe
        // found. The batched family stages nothing by default for the same
        // reason (docs/181); only an explicit
        // The pre-#434 host read-ahead no longer exists: every arm delivers
        // through the mailbox (full) or stages nothing (skip).
        if live.gone {
            // The plan, not this rank, decides whether a gone lane still
            // launches. A lane the current plan names keeps running exactly
            // the launches its peers run (its output is not published); the
            // next plan retires it. Only a lane no plan names -- the single
            // path -- short-circuits here: no prefill, no decode, and one
            // bounded offline completion.
            let planned = self
                .current_plan
                .as_ref()
                .is_some_and(|plan| plan.launches_lane(live.slot));
            if !planned {
                live.done = true;
                note_offline_completion(&mut self.metrics, live.public_id(), 0);
                return Ok(false);
            }
        }
        // The plan carries the world's prefix start, and it is the value the
        // ladder stages for a lane the plan priced. Only the wave-start plan is
        // submitted before its prefills, and `planned_prefill_slots` names the
        // slots it priced, so only those may be constrained here: a join's slot
        // may still be named by the previous request's plan (the slot was
        // reused) and that plan's turn list never named this lane. A join's
        // rung is checked against `work.prefill` in `prefill_joiner_turns`, and
        // its prefix is the admission decision the plan applies (the join
        // restore of `docs/458-plan-work-and-hit-lane.md`).
        let mut resume = live.resume;
        if let Some(planned) = self
            .current_plan
            .as_ref()
            .filter(|_| !self.pre_admitting && self.planned_prefill_slots.contains(&live.slot))
            .and_then(|plan| plan.prefix(live.slot))
        {
            anyhow::ensure!(
                planned == resume.prefix_len,
                "launch plan: slot {} plans a {planned}-token restore but this rank admitted {}; \
                 the prefill ladder cannot start at a prefix this rank does not hold",
                live.slot,
                resume.prefix_len
            );
            resume.prefix_len = planned;
        }
        // An eligible batched request takes the publisher's prefill and then
        // keeps its ABI-4 lane as a sidecar; the decode step batches its
        // speculative rounds. A request that is not MTP-eligible stays on the
        // dense ladder.
        //
        // Within the mask limit, prefill the sidecar that the narrow packed
        // or width-one round needs. Above it use the control's dense ladder.
        //
        // A request whose sampling words the captured speculative sampler
        // cannot execute is routed here, before any rung is staged: the dense
        // ladder stages the client's own sampling block, and no speculative
        // prefill or round is attempted on a request the verifier would fail
        // closed (docs/spec-reject.md). The support fact is separate from
        // `mtp_eligible` because an ineligible lane historically kept the
        // publisher ladder selection, which includes the speculative tail; a
        // filtered lane must not reach that tail.
        let sampling_supported = self.mtp_sampling_supported(&live.sampling);
        let mtp_eligible = self.mtp_lane_eligible(live, sampling_supported);
        live.prefill_cohort = cohort;
        let (mut arm, mut arm_reason) = if live.needs_packed_mask() {
            // The prefix lookup already excluded dense-staged checkpoints.
            // Do not take a dense/spec calibration probe for a pinned arm.
            anyhow::ensure!(
                mtp_eligible && live.checkpoint_arm != Some(StateArm::Dense),
                "packed DSML verification requires a speculative prefill and checkpoint"
            );
            (
                crate::mtp_serve::SpecArm::Speculative,
                crate::mtp_serve::ArmReason::PackedGrammar,
            )
        } else if mtp_eligible {
            self.mtp_speculation_arm(cohort, live.slot)
        } else {
            (
                crate::mtp_serve::SpecArm::Dense,
                crate::mtp_serve::ArmReason::NotEligible,
            )
        };
        // A hit on a dense-staged row was admitted for a dense cohort. If the
        // cohort shrank before this prefill (a wave whose siblings left), the
        // measured table could now choose speculative; the restored row has no
        // draft state, so the lane must stay dense. With the mask on, the C4
        // arm can be speculative, but a dense checkpoint is still the fact
        // that forbids it. A package with no dense graphs has no dense arm to
        // fall back to: the hit settles to a fresh destination row below
        // (docs/design/mtp-only-packages.md).
        if mtp_eligible
            && self.dense_decode
            && live.checkpoint_arm == Some(StateArm::Dense)
            && arm != crate::mtp_serve::SpecArm::Dense
        {
            arm = crate::mtp_serve::SpecArm::Dense;
            arm_reason = crate::mtp_serve::ArmReason::DenseCheckpoint;
        }
        // The row a reuse hit may write, settled once the arm is known: the
        // lane's `resume` is what every later launch and the finalizer read.
        let reader_arm =
            StateArm::staged(mtp_eligible && arm == crate::mtp_serve::SpecArm::Speculative);
        if self.settle_hit_destination_row(
            &mut resume,
            live.checkpoint_arm,
            reader_arm,
            &live.ids,
            live.budget,
        ) {
            live.resume.snapshot_slot = resume.snapshot_slot;
        }
        // Both arms are traced: a speculative admission returns into its
        // ladder below, and before this line it left no `[mtp] arm` record at
        // all — the #609 post-merge receipt (comment 27049) had to read the
        // C16 lane's arm off its step lines.
        if self.mtp && crate::serve_log::trace_arms_enabled() {
            serve_out!(
                "[mtp] arm slot={} cohort={} arm={} reason={}",
                live.slot,
                cohort,
                match arm {
                    crate::mtp_serve::SpecArm::Speculative => "speculative",
                    crate::mtp_serve::SpecArm::Dense => "dense",
                },
                arm_reason.as_str()
            );
        }
        if mtp_eligible && arm == crate::mtp_serve::SpecArm::Speculative {
            self.prepare_mtp_lane(live, resume, cohort)?;
            return Ok(true);
        }
        let budget = live.budget;
        // An ineligible lane keeps the publisher ladder only when nothing the
        // ladder itself would break forbids it: a lane filtered by the catalog
        // sampler cannot run the speculative tail, and a generation-logprob
        // lane needs the dense launches whose logprob writer this boot's
        // signed producer covers. The publisher tail writes a different row
        // the proof does not describe, and a dense lane installs no sidecar.
        // An eligible lane that the policy moved to dense must also not reach
        // that tail.
        let allow_mtp = !mtp_eligible && sampling_supported && live.logprobs.is_none();
        // The batched path has a step plan (step 0 is submitted before this
        // call), so its prefill-split checkpoint is the planned ladder's. A
        // DP-EP wave runs `snapshot*` rank-locally ungated without `current_plan`,
        // so it also permits checkpoints. A TP single-request path in a world
        // has no plan: it stages no snapshot, so no rank-local row becomes a
        // gated launch.
        let allow_checkpoint =
            (self.current_plan.is_some() || !self.world || self.is_dp_ep_world())
                && live.images.is_empty();
        // Validate `page_tables[live.slot]` bounds on the host before staging
        // so DSV4.1 / ABI-6 `init*`/`restore*` rungs (whose contracts do not
        // bind `page_tables`) fuse the row upload into launch 0 identically to
        // `stage_mtp_lane` (`#2552` parity for dense batch ladders).
        if let Some(s) = self.s.session.as_ref() {
            let _ =
                crate::session::page_table_row_target(s, live.slot.max(0) as usize, &live.pages)?;
        }
        let dual =
            self.try_stage_dual_checkpoint_dense_lane(live, resume, budget, allow_checkpoint)?;
        let staged = if let Some(dual) = dual {
            dual
        } else {
            let (names, windows) = self.plan_ladder_cached(
                live.ids.len(),
                budget,
                &resume,
                &live.images,
                None,
                allow_mtp,
                allow_checkpoint,
                live.session_boundary,
                live.exact_end_ok,
                live.cold_reply_head || live.cold_shared_head,
                // Ordinary client controls still defer to the single path. The
                // internal DP-EP self-test lane carries its bypass here and through
                // every later narrow restage.
                live.cache_bypass(),
                // The batch decode path stages each step from `decode_batch`; the
                // planned decode launches are cut below before the first one runs,
                // so do not build them for a budget that can be the whole window.
                false,
            )?;
            // This lane's decode steps are not staged from its prefill ladder: the
            // batch decode path stages each step from `decode_batch`. Cut the plan at
            // the first decode launch so a 512-token budget does not build 511
            // launches that this loop never runs. With prefix reuse off (or on an
            // image lane, which never stores a text prefix) no reader can consume a
            // snapshot row either, so its launch and frame are dropped.
            // Launch order and count up to the first decode are unchanged, which is
            // the shape every rank's gate sees.
            let (names, windows) =
                batch_prefill_ladder(names, windows, self.prefix_cache && live.images.is_empty());
            let feature_slot = if live.images.is_empty() {
                -1
            } else {
                let slot = live.vision_feature_slot();
                anyhow::ensure!(
                    slot >= 0,
                    "an image batch lane was admitted without a leased vision feature slot"
                );
                slot
            };
            let mut staged_resume = resume;
            let virtual_transfers = self.stage_overflow_transfers(&mut staged_resume)?;
            let placement = crate::contract_stage::Placement {
                slot: live.slot,
                state_slot: live.state_slot,
                execution_rows: 1,
                page_base: live.resume.page_base,
                pages: &live.pages,
                backed_pages: self.backed_pages(),
                feature_slot,
                audio_feature_slot: -1,
                eos_count: None,
            };
            let refs: Vec<&str> = names.iter().map(|n| n.as_str()).collect();
            let elide_neutral_hist = !self.deterministic;
            let (contracts, plan, _, cache) = self.contract_stage_parts();
            cache.ensure_ready(contracts, plan);
            let sentinel_staged = cache.pending_token_capacity().is_some();
            let (frame, local_launches, reports) =
                crate::contract_stage::ladder_compiled_serving_deferred(
                    cache,
                    contracts,
                    plan,
                    &refs,
                    &live.ids,
                    Some(staged_resume),
                    budget,
                    &live.sampling,
                    &live.images,
                    &windows,
                    placement,
                    elide_neutral_hist,
                )?;
            (
                frame,
                local_launches,
                reports,
                sentinel_staged,
                virtual_transfers,
            )
        };
        let (frame, local_launches, reports, sentinel_staged, virtual_transfers) = staged;
        // The fitted report list is authoritative: `fit_prefill_windows` can
        // split a window the named graph cannot hold, so it may contain more
        // launches than `names`. `prefill_step` therefore budgets the walk by
        // `reports.len()`, never by the pre-fit name count: the old cached
        // count stopped before the inserted trailing launch - the only launch
        // that samples on that shape - and sent the lane to decode with
        // `pending` still `-1`, aborting the world at `decode_batch`.
        //
        // A stored ladder that samples nowhere cannot produce a first decode
        // token. Refuse that lane here (a typed error, before any launch) rather
        // than let the same `-1` reach the decode seam.
        anyhow::ensure!(
            reports.iter().any(|report| report.sample),
            SamplingNoPublication::ladder(live.slot)
        );
        live.prefill = Some(Box::new(PrefillState {
            frame,
            local_launches,
            reports,
            next: 0,
            first_rung: None,
            sentinel_staged,
            cohort,
            prearmed: None,
            // A DP-EP rung may be interrupted even with one local lane: a peer
            // can elect a collective on which this rank is zero-live. Keep
            // Engram lookahead host-deferred until this lane actually launches.
            whole_ladder: !self.is_dp_ep_world(),
            staging: Default::default(),
            page_table_window_len: live.pages.len(),
            virtual_transfers,
        }));
        Ok(true)
    }

    /// Refuse a batch lane's state-transfer completion row.
    ///
    /// A restore on a static-slice boot is recoverable in place: the lane's
    /// `pages` are its whole prompt window and the entry that answered with the
    /// wrong facts is marked unusable, so the lane can be re-staged as a full
    /// prefill (`BatchTransferAction::Replan`; the caller stages the replacement
    /// ladder, so a CPU test can drive this decision through the finalizer).
    /// Any other refusal ends this lane: `finish_lane` answers the socket with
    /// the typed fault and releases the ticket while the wave's siblings
    /// continue. A pooled boot cannot take the window over (the entry's ids are
    /// its lease, and a replacement lease would need a new admission), so a
    /// refused restore there ends the lane too.
    ///
    /// `hit_refused` and `refused_prefix_slot` are what the finalizer needs: the
    /// re-plan zeroes `resume.prefix_len`/`prefix_slot`, so without them the
    /// finalizer would call `prefix_finish_miss` on a hit ticket (`NotThatKind`)
    /// and leave both the ticket open and the source read lease pinned.
    pub(super) fn refuse_batch_state_transfer(
        &mut self,
        live: &mut Live,
        report: &crate::contract_stage::Report,
        kind: u64,
        refusal: StateTransferRefusal,
    ) -> Result<BatchTransferAction> {
        let will_replan =
            transfer_refusal_action(kind, self.kv_pool.is_none()) == TransferRefusal::Refill;
        let logged_restore =
            kind == crate::contract_stage::kind::RESTORE && live.resume.prefix_len > 0;
        if logged_restore {
            self.metrics.prefix_refused_restores += 1;
            self.note_wide_restore_refusal(live, &report.graph, will_replan, &refusal);
            self.release_dual_checkpoint(live);
            self.invalidate_prefix_entry(
                live.resume.prefix_slot,
                "refused restore completion record",
            );
        }
        // A refused split snapshot may have rewritten a reuse hit's own row
        // before the package rejected it. Clear the boundary unconditionally,
        // release any in-flight dual-checkpoint reservation fail-closed (so a
        // refused primary snapshot can never later publish via a surviving
        // secondary boundary), count the refused snapshot in telemetry, and
        // invalidate any reused row so no unwritten checkpoint is published.
        if kind == crate::contract_stage::kind::SNAPSHOT {
            live.cache_boundary = 0;
            self.release_dual_checkpoint(live);
            self.metrics.prefix_refused_snapshots =
                self.metrics.prefix_refused_snapshots.saturating_add(1);
            let total = self.metrics.prefix_refused_snapshots;
            self.note_prefix_refusal(format!(
                "[  warn  ] Prefix.  lane {} refused a snapshot checkpoint: {refusal} \
                 (ember_prefix_refused_snapshots_total={total})",
                live.slot
            ));
            if live.resume.prefix_len > 0 {
                self.invalidate_reused_row(
                    live.resume.prefix_slot,
                    live.resume.snapshot_slot,
                    "a split snapshot writing its reused row was refused",
                );
            }
        }
        if will_replan {
            if !logged_restore {
                serve_err!(
                    "[  warn  ] Prefix.  lane {} refused a restore hit: {refusal}; re-planning \
                     the lane as a full prefill (ember_prefix_refused_restores_total={})",
                    live.slot,
                    self.metrics.prefix_refused_restores
                );
            }
            live.hit_refused = true;
            // Keep `prefix_slot`: `prefix_len = 0` is the miss signal, and the
            // finalizer/abandon paths still need the admitted slot to release
            // the source read lease.
            live.resume = crate::contract_stage::Resume {
                prefix_len: 0,
                ..live.resume
            };
            // A `/v1/completions` group recorded the admitted cached count for
            // this prompt position before the run. The replacement full prefill
            // caches nothing, so the position must report 0 everywhere (the
            // terminal usage, a streaming usage chunk and the metrics sum).
            if let Some(choice) = live
                .completion
                .as_ref()
                .filter(|choice| choice.first_choice)
            {
                choice
                    .group
                    .borrow_mut()
                    .set_cached(choice.prompt_index, live.resume.prefix_len);
            }
            live.cache_boundary = 0;
            // A hit's pending page belongs to the entry's state; the miss plan
            // starts from the fail-closed sentinel the prefill stages.
            live.pending = -1;
            return Ok(BatchTransferAction::Replan);
        }
        live.stopped = true;
        live.done = true;
        live.failure = Some(anyhow::Error::new(StateTransferRefused {
            graph: report.graph.clone(),
            refusal,
        }));
        Ok(BatchTransferAction::Ended)
    }

    /// Run exactly one prefill launch from the lane's stored ladder and stop.
    pub(super) fn prefill_step(&mut self, live: &mut Live) -> Result<()> {
        if live.mtp_prefill.is_some() {
            // A speculative ladder reports the same span the dense one does:
            // its first rung's start to the rung that empties it, scheduling
            // gaps included. Every `--mtp` turn used to report `prefill_us 0`
            // (`docs/559`), so a receipt could not separate the speculative
            // prefill from its queue.
            let began = match live.per_request.prefill_started {
                Some(began) => began,
                None => {
                    let now = std::time::Instant::now();
                    #[cfg(test)]
                    let now = sample_clock::stamp(now);
                    live.per_request.prefill_started = Some(now);
                    now
                }
            };
            let mtp_rung = live.mtp_prefill.as_ref().and_then(|state| {
                state.reports.get(state.next).map(|report| {
                    (
                        state.next,
                        report.prompt_end.saturating_sub(report.prompt_start),
                    )
                })
            });
            let rung_began =
                (self.s.session.is_some() && !self.deterministic && mtp_rung.is_some())
                    .then(std::time::Instant::now);
            let step = self.mtp_prefill_step(live);
            if step.is_ok() {
                if let (Some(began), Some((next_before, tokens))) = (rung_began, mtp_rung) {
                    let advanced = match live.mtp_prefill.as_ref() {
                        Some(state) => state.next > next_before,
                        None => !live.restore_refused(),
                    };
                    if advanced {
                        let wall_us =
                            u64::try_from(began.elapsed().as_micros()).unwrap_or(u64::MAX);
                        self.prefill_rung_costs.observe(tokens, wall_us);
                    }
                }
            }
            if step.is_ok() && live.mtp_prefill.is_none() {
                live.release_vision_resources();
                live.per_request.prefill_measured = true;
                let finished = std::time::Instant::now();
                #[cfg(test)]
                let finished = sample_clock::stamp(finished);
                live.per_request.prefill_us =
                    u64::try_from(finished.duration_since(began).as_micros()).unwrap_or(u64::MAX);
            }
            return step;
        }
        let Some(mut state) = live.prefill.take() else {
            return Ok(());
        };
        if state.next >= state.reports.len() {
            // The stored ladder has no launch left (an empty ladder is refused
            // at staging by the sampling-launch invariant).
            return Ok(());
        }
        let k = state.next;
        state.next += 1;
        // The ladder's wall time runs from its first rung's start to the rung
        // that empties it, so the line reports what the turn actually paid in
        // prefill (scheduling gaps between rungs included). Two clock reads per
        // request, none per later rung.
        let prefill_began = match live.per_request.prefill_started {
            Some(began) => began,
            None => {
                let now = std::time::Instant::now();
                live.per_request.prefill_started = Some(now);
                now
            }
        };
        // One stored rung is one prefill turn; `ember_step_prefill_turns`
        // observes the delta at each boundary.
        self.prefill_launches = self.prefill_launches.saturating_add(1);
        // A rung that already launched may fail afterwards (the publication
        // tail, the next rung's build, a logprob read). On a lane whose state
        // transfer was refused that failure is not the answer: the world's
        // plan retires the lane, and leaving the ladder here would skip rungs
        // its peers still launch (the launch gate then parks them). Record the
        // local failure and keep the ladder lockstep.
        let tokens = state.reports.get(k).map_or(0, |report| {
            report.prompt_end.saturating_sub(report.prompt_start)
        });
        let rung_began =
            (self.s.session.is_some() && !self.deterministic).then(std::time::Instant::now);
        let mut launched = false;
        let stop = match self.prefill_launch(live, &mut state, k, &mut launched) {
            Ok(stop) => stop,
            Err(e) if launched && live.restore_refused() && !self.context_dead => {
                if live.failure.is_none() {
                    live.failure = Some(e);
                }
                if state.next < state.reports.len() {
                    live.prefill = Some(state);
                }
                return Ok(());
            }
            Err(e) => return Err(e),
        };
        if launched {
            if let Some(began) = rung_began {
                let wall_us = u64::try_from(began.elapsed().as_micros()).unwrap_or(u64::MAX);
                self.prefill_rung_costs.observe(tokens, wall_us);
            }
        }
        if !stop && state.next < state.reports.len() {
            live.prefill = Some(state);
        } else {
            live.release_vision_resources();
            live.per_request.prefill_measured = true;
            live.per_request.prefill_us =
                u64::try_from(prefill_began.elapsed().as_micros()).unwrap_or(u64::MAX);
        }
        Ok(())
    }

    /// Drive one stored launch without a device.
    ///
    /// A CPU replay has no package or CUDA session to stage or launch. A
    /// state-transfer launch reads its completion row from
    /// [`ScriptedRun::prefill_rows`] instead of the frame read and then runs
    /// the production [`Self::apply_state_transfer_decision`]. A sampling
    /// launch reads its publication from [`ScriptedRun::prefill_publications`]
    /// and runs the production [`Self::prefill_publish`] tail behind it. A
    /// non-sampling launch publishes nothing and ends here.
    #[cfg(test)]
    pub(super) fn prefill_launch_replay(
        &mut self,
        live: &mut Live,
        state: &mut PrefillState,
        k: usize,
        launched: &mut bool,
    ) -> Result<bool> {
        let Some(report) = state.reports.get(k) else {
            return Ok(false);
        };
        // A rung that already started is lockstep even when its tail fails.
        // The test hook names the rung a device fault would abort before the
        // launch; every other replay rung is a committed launch.
        if let Some(script) = self.scripted.as_ref() {
            if script
                .prefill_errors
                .iter()
                .any(|(at, slot)| *at == k && *slot == live.slot)
            {
                return Err(anyhow::anyhow!(
                    "injected prefill rung failure at launch {k} for slot {}",
                    live.slot
                ));
            }
        }
        let (v_restore, v_snapshot) = state.virtual_transfers.resolve_for_graph(
            &self.contracts.model.graphs,
            &report.graph,
            report.boundary,
        );
        if let Some((vsrc, xfer)) = v_restore {
            self.enqueue_virtual_overflow_restore(vsrc, xfer)?;
        }
        // Under DP-EP, route every replay rung (`init*`, `restore*`,
        // `snapshot*`, `resume*`, `prefill*`, `terminal_prefill*`) through the
        // real `Serving::launch` seam so rank-local maintenance rungs exercise
        // the ungated path and EP-collective rungs enter the real `LaunchGate`.
        if self.is_dp_ep_world() {
            self.launch(0, &report.graph)?;
        }
        if let Some((vdst, xfer)) = v_snapshot {
            self.enqueue_virtual_overflow_snapshot(vdst, xfer)?;
        }
        *launched = true;
        self.metrics
            .phase
            .live_tokens()
            .record_prefill(report.prompt_end.saturating_sub(report.prompt_start) as u64);
        crate::serve::sim4::sleep_prefill();
        crate::serve::sim4::note_prefill(live.slot, &report.graph);
        // The production method records the staged boundary before it reads the
        // row; a refused snapshot must be able to clear it.
        if let Some(boundary) = report.boundary {
            live.cache_boundary = live.cache_boundary.max(boundary);
        }
        let sampling_launch = is_sampling_launch(&self.contracts, &report.graph);
        let Some((kind, facts)) = state_transfer_facts(
            &self.contracts.model.graphs,
            report,
            &live.resume,
            live.generated,
        ) else {
            // A suffix rung carries no state-transfer row. A sampling one still
            // takes the production publication/settlement tail; the others
            // publish nothing.
            return if sampling_launch {
                self.prefill_publish(live, state, k, &report.graph, true)
            } else {
                Ok(false)
            };
        };
        let row = self
            .scripted
            .as_ref()
            .and_then(|script| {
                script
                    .prefill_rows
                    .iter()
                    .find(|(launch, slot, _)| *launch == k && *slot == live.slot)
                    .map(|(_, _, row)| *row)
            })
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
        #[cfg(test)]
        let row = crate::serve::sim4::maybe_refused_row(kind, row);
        let refusal = state_transfer_refusal_no_retry(kind, &live.resume, &row, facts);
        match self.apply_state_transfer_decision(live, state.cohort, report, kind, refusal)? {
            TransferDecision::Stop => Ok(true),
            // A replay has no device to stage or launch. Its scripted
            // publication stands in for the row this launch would have read;
            // every decision after that point - the holdback, the grammar, the
            // no-publication settlement and the lane's one `stream_delta` - is
            // the production tail. A non-sampling launch publishes nothing, so
            // it ends at the decision.
            TransferDecision::Continue if sampling_launch => {
                self.prefill_publish(live, state, k, &report.graph, true)
            }
            TransferDecision::Continue => Ok(false),
        }
    }

    /// Drain a whole-ladder staged dense prefill in `prepare_live` using
    /// depth-2 event-fenced pipelining across consecutive non-sampling chunks,
    /// preserving identical refusal, publication, and timing semantics to
    /// looping [`Self::prefill_step`].
    fn drain_dense_whole_ladder(&mut self, live: &mut Live) -> Result<()> {
        let Some(mut state) = live.prefill.take() else {
            return Ok(());
        };
        if state.next >= state.reports.len() {
            return Ok(());
        }
        let prefill_began = match live.per_request.prefill_started {
            Some(began) => began,
            None => {
                let now = std::time::Instant::now();
                live.per_request.prefill_started = Some(now);
                now
            }
        };
        let mut pending: Option<pipeline::PendingDenseRung> = None;
        let mut stop = false;
        while state.next < state.reports.len() {
            let k = state.next;
            state.next += 1;
            self.prefill_launches = self.prefill_launches.saturating_add(1);
            let tokens = state.reports.get(k).map_or(0, |report| {
                report.prompt_end.saturating_sub(report.prompt_start)
            });
            let rung_began =
                (self.s.session.is_some() && !self.deterministic).then(std::time::Instant::now);
            let mut launched = false;
            let mode = pipeline::SliceTurnPlan::whole_ladder(state.whole_ladder);
            let outcome = match self.prefill_launch_step(
                live,
                &mut state,
                k,
                &mut launched,
                &mut pending,
                rung_began,
                mode,
            ) {
                Ok(outcome) => outcome,
                Err(e) if launched && live.restore_refused() && !self.context_dead => {
                    debug_assert!(pending.is_none());
                    if live.failure.is_none() {
                        live.failure = Some(e);
                    }
                    if state.next < state.reports.len() {
                        live.prefill = Some(state);
                    }
                    return Ok(());
                }
                Err(e) => return Err(e),
            };
            match outcome {
                DenseRungOutcome::Deferred => continue,
                DenseRungOutcome::Continue => {
                    if launched {
                        if let Some(began) = rung_began {
                            let wall_us =
                                u64::try_from(began.elapsed().as_micros()).unwrap_or(u64::MAX);
                            self.prefill_rung_costs.observe(tokens, wall_us);
                        }
                    }
                    if live.restore_refused() && state.next < state.reports.len() {
                        // A refused restore switched to lockstep suffix
                        // execution; hand remaining rungs back to `prefill_step`.
                        live.prefill = Some(state);
                        return Ok(());
                    }
                }
                DenseRungOutcome::Stop => {
                    if launched {
                        if let Some(began) = rung_began {
                            let wall_us =
                                u64::try_from(began.elapsed().as_micros()).unwrap_or(u64::MAX);
                            self.prefill_rung_costs.observe(tokens, wall_us);
                        }
                    }
                    stop = true;
                    break;
                }
            }
        }
        debug_assert!(
            pending.is_none(),
            "final dense prefill rung must drain synchronously"
        );
        if !stop && state.next < state.reports.len() {
            live.prefill = Some(state);
        } else {
            live.release_vision_resources();
            live.per_request.prefill_measured = true;
            live.per_request.prefill_us =
                u64::try_from(prefill_began.elapsed().as_micros()).unwrap_or(u64::MAX);
        }
        Ok(())
    }

    /// Execute a contiguous multi-turn boundary slice (`turns.len() >= 2`, all
    /// naming `live.slot`) of a staged dense prefill ladder using depth-2
    /// event-fenced pipelining across interior turns and draining synchronously
    /// on the slice's terminal turn before yielding back to decode.
    ///
    /// Keeps `state.whole_ladder == false` throughout so the terminal turn arms
    /// the next boundary's Engram lookahead as `Deferred` and preserves every
    /// chunk-stepped join invariant.
    pub(super) fn drain_dense_prefill_slice(
        &mut self,
        live: &mut Live,
        turns: &[crate::launch_plan::PrefillTurn],
        runnable_joiners: usize,
        cross_rank: bool,
        advanced: &mut Vec<i64>,
    ) -> Result<()> {
        let mut pending: Option<pipeline::PendingDenseRung> = None;
        for (turn_idx, turn) in turns.iter().enumerate() {
            let staged = live
                .prefill
                .as_ref()
                .and_then(|state| state.reports.get(state.next))
                .map(|r| (r.prompt_start, r.prompt_end));
            if staged != Some((turn.start, turn.end)) {
                debug_assert!(
                    pending.is_none(),
                    "interior turn only pipelines when the next planned turn matches reports[k + 1]"
                );
                if advanced.contains(&turn.slot) && (staged.is_none() || !cross_rank) {
                    continue;
                }
                anyhow::bail!(
                    "launch plan: slot {} plans prefill window [{}, {}) but this rank staged \
                     {staged:?}",
                    turn.slot,
                    turn.start,
                    turn.end
                );
            }
            #[cfg(test)]
            self.prefill_turns.push(turn.slot);
            if live.per_request.join_runnable == 0 {
                live.per_request.join_runnable = runnable_joiners;
            }
            let Some(mut state) = live.prefill.take() else {
                continue;
            };
            state.whole_ladder = false;
            let prefill_began = match live.per_request.prefill_started {
                Some(began) => began,
                None => {
                    let now = std::time::Instant::now();
                    live.per_request.prefill_started = Some(now);
                    now
                }
            };
            let k = state.next;
            state.next += 1;
            self.prefill_launches = self.prefill_launches.saturating_add(1);
            let tokens = state.reports.get(k).map_or(0, |report| {
                report.prompt_end.saturating_sub(report.prompt_start)
            });
            let rung_began =
                (self.s.session.is_some() && !self.deterministic).then(std::time::Instant::now);
            let next_matches = turns.get(turn_idx + 1).is_some_and(|next_turn| {
                state.reports.get(k + 1).is_some_and(|r| {
                    (r.prompt_start, r.prompt_end) == (next_turn.start, next_turn.end)
                })
            });
            let mode = if live.restore_refused() {
                pipeline::SliceTurnPlan::serial(false)
            } else {
                pipeline::plan_slice_turn(turn_idx, turns.len(), next_matches)
            };
            let mut launched = false;
            let outcome = match self.prefill_launch_step(
                live,
                &mut state,
                k,
                &mut launched,
                &mut pending,
                rung_began,
                mode,
            ) {
                Ok(outcome) => outcome,
                Err(e) if launched && live.restore_refused() && !self.context_dead => {
                    debug_assert!(pending.is_none());
                    if live.failure.is_none() {
                        live.failure = Some(e);
                    }
                    if state.next < state.reports.len() {
                        live.prefill = Some(state);
                    }
                    advanced.push(turn.slot);
                    continue;
                }
                Err(e) => {
                    if let Some(prev) = pending.take() {
                        let mut empty = mtp::wave_upload::PageableUploadOwner::empty();
                        self.abort_pending_dense_rung(prev, &mut state, &mut empty, false);
                    }
                    return Err(e);
                }
            };
            advanced.push(turn.slot);
            match outcome {
                DenseRungOutcome::Deferred => {
                    live.prefill = Some(state);
                }
                DenseRungOutcome::Continue => {
                    if launched {
                        if let Some(began) = rung_began {
                            let wall_us =
                                u64::try_from(began.elapsed().as_micros()).unwrap_or(u64::MAX);
                            self.prefill_rung_costs.observe(tokens, wall_us);
                        }
                    }
                    if state.next < state.reports.len() {
                        live.prefill = Some(state);
                    } else {
                        live.per_request.prefill_measured = true;
                        live.per_request.prefill_us =
                            u64::try_from(prefill_began.elapsed().as_micros()).unwrap_or(u64::MAX);
                    }
                }
                DenseRungOutcome::Stop => {
                    if launched {
                        if let Some(began) = rung_began {
                            let wall_us =
                                u64::try_from(began.elapsed().as_micros()).unwrap_or(u64::MAX);
                            self.prefill_rung_costs.observe(tokens, wall_us);
                        }
                    }
                    live.per_request.prefill_measured = true;
                    live.per_request.prefill_us =
                        u64::try_from(prefill_began.elapsed().as_micros()).unwrap_or(u64::MAX);
                }
            }
        }
        debug_assert!(
            pending.is_none(),
            "terminal dense slice turn must drain synchronously"
        );
        Ok(())
    }

    /// One stored prefill launch. `Ok(true)` means the lane's prefill ladder is
    /// finished (or ended early); the state is not retained.
    pub(super) fn prefill_launch(
        &mut self,
        live: &mut Live,
        state: &mut PrefillState,
        k: usize,
        launched: &mut bool,
    ) -> Result<bool> {
        let mut no_pending = None;
        let mode = pipeline::SliceTurnPlan::serial(state.whole_ladder);
        let outcome =
            self.prefill_launch_step(live, state, k, launched, &mut no_pending, None, mode)?;
        debug_assert!(no_pending.is_none());
        Ok(matches!(outcome, DenseRungOutcome::Stop))
    }

    /// Shared dense prefill rung step for single-step joiners, contiguous
    /// multi-turn boundary slices, and whole-ladder depth-2 pipelining.
    #[allow(clippy::too_many_arguments)]
    fn prefill_launch_step(
        &mut self,
        live: &mut Live,
        state: &mut PrefillState,
        k: usize,
        launched: &mut bool,
        pending: &mut Option<pipeline::PendingDenseRung>,
        rung_began: Option<std::time::Instant>,
        mode: pipeline::SliceTurnPlan,
    ) -> Result<DenseRungOutcome> {
        // The ladder's tail syncs the stream (or defers to `end_event` under
        // depth-2 pipelining), so the whole rung completes on the host between
        // two decode rounds; the round trace charges it to the gap, not to the
        // next round's span.
        let launch_began = std::time::Instant::now();
        // One rung of a long prefill ladder: 164k prompt tokens is ~40
        // launches and tens of seconds. The peers' plan board must see each
        // rung as progress, or the boundary's dead-rank bound would fire
        // between two legitimate launches.
        self.note_plan_progress();
        #[cfg(test)]
        if self.scripted.is_some() {
            debug_assert!(pending.is_none());
            // A CPU replay has no package or device to launch. Every other
            // part of the ladder decision below is the production one.
            return Ok(if self.prefill_launch_replay(live, state, k, launched)? {
                DenseRungOutcome::Stop
            } else {
                DenseRungOutcome::Continue
            });
        }
        // A prefill rung is device work between two speculative rounds; the
        // next round inherits no device-idle window across it.
        self.spec_ready_at = None;
        let budget = live.budget;
        let graph = state
            .reports
            .get(k)
            .map_or_else(|| "?".to_string(), |r| r.graph.clone());
        let report_boundary = state.reports.get(k).and_then(|r| r.boundary);
        let (virtual_restore, virtual_snapshot) = state.virtual_transfers.resolve_for_graph(
            &self.contracts.model.graphs,
            &graph,
            report_boundary,
        );
        if let Some((vsrc, xfer)) = virtual_restore {
            if let Err(error) = self.enqueue_virtual_overflow_restore(vsrc, xfer) {
                if let Some(prev) = pending.take() {
                    let mut empty = mtp::wave_upload::PageableUploadOwner::empty();
                    self.abort_pending_dense_rung(prev, state, &mut empty, false);
                }
                return Err(error);
            }
        }
        let (prompt_start, prompt_end) = state
            .reports
            .get(k)
            .map_or((0, 0), |report| (report.prompt_start, report.prompt_end));
        let tokens_span = prompt_end.saturating_sub(prompt_start);
        let words = self.grammar.as_ref().map_or(0, |boot| boot.mask_words);
        let admission = graph.starts_with("init") || graph.starts_with("restore");
        let sampling_launch = is_sampling_launch(&self.contracts, &graph);
        // A prepared join already built and copied this rung's frame off the
        // boundary. The grammar mask writes, if any, were added at prebuild.
        // The staged block is the first rung's: only rung 0 may consume it, or
        // a later launch would run the wrong frame.
        let prebuilt = if k == 0 {
            state.first_rung.take()
        } else {
            debug_assert!(
                state.first_rung.is_none(),
                "a prepared first rung is only launched at rung 0"
            );
            None
        };
        if prebuilt.is_none() && words > 0 {
            if let Some(lane) = live.grammar.as_ref() {
                if lane.complete {
                    if let Some(prev) = pending.take() {
                        let mut empty = mtp::wave_upload::PageableUploadOwner::empty();
                        self.abort_pending_dense_rung(prev, state, &mut empty, false);
                    }
                    live.stopped = true;
                    live.done = true;
                    return Ok(DenseRungOutcome::Stop);
                }
            }
        }
        let state_override = matches!(
            graph.as_str(),
            g if g.starts_with("init")
                || g.starts_with("restore")
                || g.starts_with("snapshot")
        )
        .then(|| state_word_override(&self.s, &graph))
        .flatten();
        let is_deferred_direct = prebuilt.is_none()
            && !admission
            && state.reports[k].bytes > 0
            && live.images.is_empty()
            && live.media.is_empty()
            && !live.had_images
            && prompt_end > prompt_start
            && prompt_end <= live.ids.len()
            && self.contracts.model.graphs.iter().any(|g| {
                g.name == graph
                    && matches!(
                        g.kind,
                        crate::contract_stage::kind::PREFILL
                            | crate::contract_stage::kind::TERMINAL_PREFILL
                    )
            })
            && state
                .staging
                .launch_index
                .get_or_insert_with(|| state.frame.launch_index())
                .indices(k)
                .is_empty();
        let is_local_rung = prebuilt.is_none() && state.local_launches.get(k).is_some();
        let mut extra_writes: Vec<ember_core::FrameWrite> = Vec::new();
        if !is_local_rung && !is_deferred_direct && prebuilt.is_none() && words > 0 {
            extra_writes.reserve(3);
            if let Some(lane) = live.grammar.as_ref() {
                if admission {
                    extra_writes.push(crate::grammar_serve::admission_mask_write(
                        k,
                        0,
                        words,
                        lane.launch_mask(),
                    ));
                    extra_writes.push(crate::grammar_serve::admission_enabled_write(k, 0, true));
                }
                if sampling_launch {
                    extra_writes.push(crate::grammar_serve::mask_write(
                        k,
                        live.slot as usize,
                        words,
                        lane.launch_mask(),
                    ));
                }
            } else {
                if admission {
                    extra_writes.push(disabled_admission_mask_write(k, 0, words));
                    extra_writes.push(crate::grammar_serve::admission_enabled_write(k, 0, false));
                }
                if sampling_launch {
                    extra_writes.push(crate::grammar_serve::disabled_mask_write(
                        k,
                        live.slot as usize,
                        words,
                    ));
                }
            }
        }
        let profile_prefill = super::profile_prefill_enabled();
        let pref_stage = profile_prefill.then(std::time::Instant::now);
        // A prebuilt rung has already copied its lane-scoped writes; only the
        // shared `state_*` commands wait for this launch. A deferred direct
        // rung streams straight into `prefill_upload` (with inline grammar
        // mask override when applicable) without allocating `FrameWrite`s at
        // admission. Every other rung collects and copies its `state.frame`
        // block here, exactly as before.
        let mut writes: Vec<&ember_core::frame::FrameWrite> = Vec::new();
        let mut deferred_fallback: Option<ember_core::Frame> = None;
        let mut deferred_direct_packed = false;
        let mut local_combined_grammar: Option<Vec<ember_core::stage_contract::LocalStageWrite>> =
            None;
        if is_local_rung {
            if words > 0 && (admission || sampling_launch) {
                let base = state
                    .local_launches
                    .get(k)
                    .expect("is_local_rung guarantees local_launches entry");
                let mut combined = Vec::with_capacity(base.len() + 3);
                combined.extend_from_slice(base);
                let mask_opt = live.grammar.as_ref().map(|lane| lane.launch_mask());
                if admission {
                    upsert_local_write(
                        &mut combined,
                        crate::contract_stage::deferred_local::local_admission_mask_write(
                            0, words, mask_opt,
                        ),
                    );
                    upsert_local_write(
                        &mut combined,
                        crate::contract_stage::deferred_local::local_admission_enabled_write(
                            0,
                            mask_opt.is_some(),
                        ),
                    );
                }
                if sampling_launch {
                    upsert_local_write(
                        &mut combined,
                        crate::contract_stage::deferred_local::local_sampling_mask_write(
                            live.slot as usize,
                            words,
                            mask_opt,
                        ),
                    );
                }
                local_combined_grammar = Some(combined);
            }
        } else if is_deferred_direct {
            let lane_ref = crate::contract_stage::PrefillBatchLaneRef {
                slot: live.slot,
                state_slot: live.state_slot,
                generation: live.resume.generation,
                tokens: &live.ids[prompt_start..prompt_end],
                consumed: prompt_start as i64,
                pages: &live.pages,
                sampling: &live.sampling,
                budget,
                eos_count: self.eos.len(),
                sample: state.reports[k].sample,
            };
            let mut gram_row = [(
                0usize,
                ember_core::stage_contract::DirectGrammarRow::Disabled,
            )];
            let grammar_override = (words > 0 && sampling_launch).then(|| {
                let entry = match live.grammar.as_ref() {
                    Some(lane) => {
                        ember_core::stage_contract::DirectGrammarRow::Mask(lane.launch_mask())
                    }
                    None => ember_core::stage_contract::DirectGrammarRow::Disabled,
                };
                gram_row[0] = (live.slot as usize, entry);
                ember_core::stage_contract::DirectGrammarOverride {
                    words,
                    rows: &gram_row[..],
                    report_bytes:
                        ember_core::stage_contract::DirectGrammarReportBytes::IncludeIfContractBound,
                }
            });
            let allow_direct = state.page_table_window_len == 0 && state_override.is_none();
            match self.stage_single_prefill_into_upload_with_grammar(
                &graph,
                &lane_ref,
                &live.ids,
                state.reports[k].sequence,
                1,
                grammar_override,
                allow_direct,
            ) {
                Ok((None, _)) => {
                    deferred_direct_packed = true;
                }
                Ok((Some(frame), _)) => {
                    deferred_fallback = Some(frame);
                }
                Err(error) => {
                    if let Some(prev) = pending.take() {
                        let mut empty = mtp::wave_upload::PageableUploadOwner::empty();
                        self.abort_pending_dense_rung(prev, state, &mut empty, false);
                    }
                    return Err(error);
                }
            }
        }
        let copy_writes: &[&ember_core::frame::FrameWrite] =
            if is_local_rung || deferred_direct_packed {
                &[]
            } else if let Some(ref frame) = deferred_fallback {
            writes.clear();
            writes.extend(frame.writes.iter());
            &writes
        } else {
            match prebuilt.as_ref() {
                Some(prebuilt) => {
                    writes.reserve(prebuilt.deferred.len());
                    writes.extend(prebuilt.deferred.iter());
                    &writes
                }
                None => {
                    let launch_index = state
                        .staging
                        .launch_index
                        .get_or_insert_with(|| state.frame.launch_index());
                    writes.clear();
                    writes.extend(
                        launch_index
                            .indices(k)
                            .iter()
                            .map(|&i| &state.frame.writes[i])
                            .chain(extra_writes.iter()),
                    );
                    &writes
                }
            }
        };
        let frame_us = if prebuilt.is_some() || deferred_direct_packed {
            0
        } else {
            pref_stage.map_or(0, |start| start.elapsed().as_micros() as u64)
        };
        let pref_copy = profile_prefill.then(std::time::Instant::now);
        let active_local: Option<&[ember_core::stage_contract::LocalStageWrite]> = if is_local_rung
        {
            Some(local_combined_grammar.as_deref().unwrap_or_else(|| {
                state
                    .local_launches
                    .get(k)
                    .expect("is_local_rung guarantees local_launches entry")
            }))
        } else {
            None
        };
        let page_table = if deferred_direct_packed {
            None
        } else if let Some(local_writes) = active_local {
            let pt_res = if local_writes
                .iter()
                .any(|w| w.buffer.as_ref() == "page_tables")
            {
                Ok(None)
            } else {
                state.pending_page_table(live.slot, &live.pages)
            };
            match pt_res {
                Ok(row) => row,
                Err(error) => {
                    if let Some(prev) = pending.take() {
                        let mut empty = mtp::wave_upload::PageableUploadOwner::empty();
                        self.abort_pending_dense_rung(prev, state, &mut empty, false);
                    }
                    return Err(error);
                }
            }
        } else {
            match dense_launch_page_table_arg(state, live.slot, &live.pages, copy_writes) {
                Ok(row) => row,
                Err(error) => {
                    if let Some(prev) = pending.take() {
                        let mut empty = mtp::wave_upload::PageableUploadOwner::empty();
                        self.abort_pending_dense_rung(prev, state, &mut empty, false);
                    }
                    return Err(error);
                }
            }
        };
        let (enqueued_any, upload_res) = if deferred_direct_packed {
            self.enqueue_staged_prefill_or_direct(None, "batch direct staging")
        } else if let Some(local_writes) = active_local {
            let enq = !local_writes.is_empty() || page_table.is_some() || state_override.is_some();
            let res = self.enqueue_local_stage_writes_opt_page_table(
                local_writes,
                page_table,
                state_override,
                "batch staging",
            );
            (enq, res)
        } else {
            let enq = !copy_writes.is_empty() || page_table.is_some() || state_override.is_some();
            let res = self.enqueue_prefill_writes_with_page_table(
                copy_writes,
                page_table,
                state_override,
                "batch staging",
            );
            (enq, res)
        };
        let mut staged_owner = match upload_res {
            Ok(owner) => owner,
            Err((mut owner, error)) => {
                if let Some(prev) = pending.take() {
                    self.abort_pending_dense_rung(prev, state, &mut owner, enqueued_any);
                } else {
                    self.settle_abandoned_prefill_upload(&mut owner, enqueued_any);
                }
                return Err(error);
            }
        };
        state.page_table_window_len = 0;
        let copy_us = pref_copy.map_or(0, |start| start.elapsed().as_micros() as u64);
        if graph.starts_with("init") || graph.starts_with("restore") {
            self.wave_resident
                .invalidate_sampling_grammar_mask_slot(&self.s.staging, live.slot);
        }
        let accept_admission = !live.restore_refused();
        let next_deferred_engram = self.next_deferred_engram_rung(&state.reports, k);
        let mut prelaunched_lookahead = false;
        let launch_step: Result<_> = (|| {
            if sampling_launch {
                let left = (budget as usize).saturating_sub(live.out.len());
                let lanes = [RequestedLane {
                    lane: 0,
                    slot: live.slot as usize,
                    generation: live.resume.generation,
                    sequence: None,
                    request: live.logprobs.as_ref(),
                    max_tokens: live.logprobs.as_ref().map(|_| left),
                }];
                crate::logprobs_live::stage_requests(
                    &mut self.s,
                    self.logprob_geometry.as_ref(),
                    &lanes,
                )?;
            }
            let text_only = live.images.is_empty();
            let lane = lane_prefill_selected(self.lane_attn_available, text_only, &graph);
            let pref_build = profile_prefill.then(std::time::Instant::now);
            let exec = self.ensure_built(&graph, lane, None, None)?;
            let build_us = pref_build.map_or(0, |t| t.elapsed().as_micros() as u64);
            let peer_exec = self.s.cuda.is_peer_copy_graph(exec);
            self.submission += 1;
            if self.trace_batch {
                serve_out!("[ batch ] prefill {k}/{} {graph}", state.reports.len());
            }
            let (engram_tokens, engram_live) = if self.engram_full() && self.engram_consumes(&graph)
            {
                let tokens = self.engram_rows_for(&graph)?;
                let live = state
                    .reports
                    .get(k)
                    .map_or(tokens, |report| Self::engram_live_tokens(report, tokens));
                (tokens, live)
            } else {
                (0, 0)
            };
            let sequence = state
                .reports
                .get(k)
                .map_or(self.submission, |report| report.sequence);
            let prearmed = Self::take_prearmed_engram(
                &mut state.prearmed,
                self.engram_full() && self.engram_consumes(&graph),
                &graph,
                sequence,
            );
            prelaunched_lookahead = match self.try_prelaunch_deferred_engram_lookahead(
                &live.ids,
                next_deferred_engram.as_ref(),
                pipeline::PrelaunchEngramDecisionInput {
                    peer_exec,
                    no_pending_rung: pending.is_none(),
                    arm_staged_engram: mode.arm_staged_engram,
                    accept_admission,
                    current_consumes_engram: engram_tokens > 0,
                    current_has_prearmed: prearmed.is_some(),
                    state_prearmed_empty: state.prearmed.is_none(),
                    has_next_engram_rung: next_deferred_engram.is_some(),
                },
                &mut state.prearmed,
            ) {
                Ok(armed) => armed,
                Err(error) => {
                    drop(prearmed);
                    drop(state.prearmed.take());
                    return Err(error);
                }
            };
            let pref_exec = profile_prefill.then(std::time::Instant::now);
            let perf_started = std::time::Instant::now();
            let pref_events = if self.s.session.is_some() {
                self.arm_spec_launch_events()
            } else {
                None
            };
            let ticket = match prearmed {
                Some(prearmed) => self.launch_with_engram_prearmed(exec, &graph, prearmed),
                None => self.launch_with_engram(exec, &graph, sequence, engram_tokens, engram_live),
            };
            self.timeline_launch.set(None);
            let ticket = ticket?;
            Ok((
                build_us,
                peer_exec,
                pref_exec,
                perf_started,
                pref_events,
                ticket,
            ))
        })();
        let (build_us, peer_exec, pref_exec, perf_started, pref_events, ticket) = match launch_step
        {
            Ok(parts) => parts,
            Err(error) => {
                if prelaunched_lookahead {
                    drop(state.prearmed.take());
                }
                if let Some(prev) = pending.take() {
                    self.abort_pending_dense_rung(prev, state, &mut staged_owner, enqueued_any);
                } else {
                    self.settle_abandoned_prefill_upload(&mut staged_owner, enqueued_any);
                }
                return Err(error);
            }
        };
        let gate_us = pref_events
            .as_ref()
            .map_or(0, |_| self.timeline_gate_ns.get() / 1_000);
        let pref_events = pref_events.filter(|_| self.timeline_events_ok.get());
        let current_armed = ticket.is_some();
        // From here on the rung is on the device: a later failure in its tail
        // is not a skipped launch. `prefill_step` uses this to keep a refused
        // lane's ladder lockstep instead of leaving rungs its peers run.
        *launched = true;
        if let Some(boundary) = state.reports.get(k).and_then(|report| report.boundary) {
            live.cache_boundary = live.cache_boundary.max(boundary);
        }
        let launch_us = pref_exec.map_or(0, |t| t.elapsed().as_micros() as u64);
        let record = Some((state.reports[k].frame, live.slot));

        // Depth-2 retirement: while rung `k` executes on GPU, wait on rung
        // `k - 1`'s `end_event`, release `prefill_upload_alt`, pop `k - 1`'s
        // Engram ticket (freeing its Engram frame before `prefetch(k + 1)`),
        // emit `k - 1`'s telemetry, and run its non-sampling publication tail.
        if let Some(prev) = pending.take() {
            match self.retire_pending_dense_rung(live, state, prev) {
                Ok(false) => {}
                Ok(true) => {
                    // Unlikely early stop on a non-sampling rung (e.g. client
                    // stream gone): cleanly drain launched rung `k` before
                    // returning `Stop`.
                    self.settle_inflight_dense_rung(record, pref_events, &mut staged_owner, ticket);
                    return Ok(DenseRungOutcome::Stop);
                }
                Err(error) => {
                    self.settle_inflight_dense_rung(record, pref_events, &mut staged_owner, ticket);
                    return Err(error);
                }
            }
        }
        if pref_events.is_none() {
            // Cleared strictly after `prev` retired so `prev` still measures
            // against its predecessor end event.
            self.retired_timeline_end = None;
        }

        let next_rung = state
            .reports
            .get(k + 1)
            .map(|next| pipeline::NextEngramRung {
                graph: next.graph.clone(),
                sequence: next.sequence,
                start: next.prompt_start,
                end: next.prompt_end,
            });
        let prepare_next = (|| -> Result<()> {
            if let Some(next) = next_rung.as_ref() {
                let next_lane = lane_prefill_selected(
                    self.lane_attn_available,
                    live.images.is_empty(),
                    &next.graph,
                );
                self.ensure_built(&next.graph, next_lane, None, None)?;
            }
            self.arm_post_launch_engram_lookahead(
                &live.ids,
                next_rung.as_ref(),
                next_deferred_engram.as_ref(),
                prelaunched_lookahead,
                current_armed,
                accept_admission,
                mode.arm_staged_engram,
                peer_exec,
                &mut state.prearmed,
            )
        })();
        if let Err(error) = prepare_next {
            self.settle_inflight_dense_rung(record, pref_events, &mut staged_owner, ticket);
            drop(state.prearmed.take());
            return Err(error);
        }

        let next_engram_unarmed = next_rung.as_ref().is_some_and(|next| {
            self.engram_full()
                && self.engram_consumes(&next.graph)
                && !matches!(state.prearmed, Some(PrearmedEngram::Staged { .. }))
        });
        let (next_needs_logprob_stage, is_state_transfer) = {
            let graph_index = self.dp_ep_graph_index();
            let next_logprob = next_rung.as_ref().is_some_and(|next| {
                live.logprobs.is_some() && graph_index.is_sampling_launch(&next.graph)
            });
            (next_logprob, graph_index.is_state_transfer(&graph))
        };
        let eligibility = pipeline::PrefillPipelineEligibility {
            deterministic: self.deterministic,
            has_session: self.s.session.is_some(),
            whole_ladder: mode.allow_pipeline,
            state_write_enabled: super::state_write_enabled(),
            has_next_rung: next_rung.is_some(),
            is_sampling: sampling_launch || launch_samples(&state.reports, k),
            is_state_transfer,
            has_events: pref_events.is_some(),
            alt_upload_unsynced: self.prefill_upload_alt.is_unsynced(),
            next_engram_unarmed,
            shutdown_requested: super::shutdown::requested(),
            next_blocks_overlap: live.restore_refused() || next_needs_logprob_stage,
        };
        if pipeline::can_pipeline_prefill_rung(&eligibility) {
            let (begin_event, end_event) =
                pref_events.expect("pipeline eligibility requires recorded events");
            std::mem::swap(&mut self.prefill_upload, &mut self.prefill_upload_alt);
            *pending = Some(pipeline::PendingDenseRung {
                k,
                graph,
                prompt_start,
                prompt_end,
                tokens: tokens_span,
                record,
                launch_began,
                perf_started,
                pref_stage,
                rung_began,
                frame_us,
                copy_us,
                build_us,
                launch_us,
                gate_us,
                begin_event,
                end_event,
                engram_guard: ticket,
                staged_owner,
            });
            return Ok(DenseRungOutcome::Deferred);
        }

        // Synchronous drain path. For state-transfer rungs (`init`, `restore`,
        // `snapshot`, `resume`), enqueue the 64-byte `CompletionHeader` D2H on
        // `self.stream` before the single stream sync so post-sync validation
        // reads from pinned memory without a legacy stream-0 synchronous copy.
        let mut sync_start = None;
        let mut engram_start = None;
        let mut drained_ok = false;
        let transfer_header_frame = (eligibility.is_state_transfer && self.s.session.is_some())
            .then(|| state.reports.get(k).map(|r| r.frame))
            .flatten();
        let tail_result = run_prefill_tail(
            self,
            |s| {
                if let Some((vdst, xfer)) = virtual_snapshot {
                    s.enqueue_virtual_overflow_snapshot(vdst, xfer)?;
                }
                if let Some(frame) = transfer_header_frame {
                    let _ = s
                        .wave_ahead
                        .enqueue_transfer_header(&s.s, s.stream, frame, live.slot);
                }
                Ok(())
            },
            |s| {
                sync_start = profile_prefill.then(std::time::Instant::now);
                let synced = s.sync_stream_watched(
                    "prefill drain",
                    super::stall::RoundShape::prefill(record),
                );
                s.wave_ahead.transfer_header_passed(synced.is_ok());
                if synced.is_ok() {
                    s.prefill_upload_synced();
                    s.wave_resident.commit_admission_synced();
                    drained_ok = true;
                } else {
                    s.wave_resident.invalidate();
                }
                synced
            },
            |s| {
                if !current_armed {
                    return Ok(());
                }
                engram_start = profile_prefill.then(std::time::Instant::now);
                s.finish_engram_delivery()
            },
        );
        if drained_ok {
            staged_owner.mark_drained();
        }
        drop(ticket);
        // If `drained_ok` is false, dropping `staged_owner` with `is_enqueued()`
        // still true automatically leaks submitted pageable bytes (#563) while
        // `prefill_upload.unsynced` stays armed for the pinned path.
        tail_result?;
        if let Some(report) = state.reports.get(k) {
            self.metrics
                .phase
                .live_tokens()
                .record_prefill(report.prompt_end.saturating_sub(report.prompt_start) as u64);
        }
        self.note_gap_prefill(
            live.slot,
            crate::serve::round_trace::micros(launch_began, std::time::Instant::now()),
        );
        let sync_us = sync_start.map_or(0, |t: std::time::Instant| t.elapsed().as_micros() as u64);
        let engram_us =
            engram_start.map_or(0, |t: std::time::Instant| t.elapsed().as_micros() as u64);
        let exec_us = launch_us + sync_us;
        // The stream sync above completed both events. -1 is "not observed".
        let gpu_us = pref_events
            .as_ref()
            .and_then(|(begin, end)| end.elapsed_since(begin))
            .map_or(-1, |ns| (ns / 1_000) as i64);
        if let Some((begin, end)) = pref_events {
            if let Some((device_us, wait_us)) = self.read_device_window(&begin, &end) {
                let wall_us = u64::try_from(perf_started.elapsed().as_micros()).unwrap_or(u64::MAX);
                self.record_round_perf(1, Shape::Prefill, wall_us, device_us, wait_us);
            }
            if let Some(prev) = self.retired_timeline_end.replace(end) {
                self.retire_event(prev);
            }
            self.retire_event(begin);
        }
        // The rung completed: publish it as progress for the boundary.
        self.note_plan_progress();
        if let Some(report) = state.reports.get(k) {
            if let Some((kind, facts)) = state_transfer_facts(
                &self.contracts.model.graphs,
                report,
                &live.resume,
                live.generated,
            ) {
                let allow_recovery = std::cell::Cell::new(self.stream != 0);
                let first = crate::session::readback::read_record_header_on_stream_or_ahead(
                    &self.s,
                    report.frame,
                    live.slot,
                    self.rank,
                    self.stream,
                    &allow_recovery,
                    self.wave_ahead.take_transfer_header(),
                );
                let reread = || {
                    crate::session::readback::read_record_header_on_stream_or_ahead(
                        &self.s,
                        report.frame,
                        live.slot,
                        self.rank,
                        self.stream,
                        &allow_recovery,
                        None,
                    )
                };
                let header =
                    settle_state_transfer_row_no_retry(kind, &live.resume, facts, first, reread)?;
                let refusal = state_transfer_refusal_no_retry(kind, &live.resume, &header, facts);
                if self.apply_state_transfer_decision(live, state.cohort, report, kind, refusal)?
                    == TransferDecision::Stop
                {
                    return Ok(DenseRungOutcome::Stop);
                }
            }
        }
        if let Some(start) = pref_stage {
            serve_out!(
                "[ prefill ] lane={} graph={graph} stage_us={} frame_us={frame_us} \
                     copy_us={copy_us} build_us={build_us} exec_us={exec_us} engram_us={engram_us} \
                     gate_us={gate_us} gpu_us={gpu_us} prompt_start={prompt_start} \
                     prompt_end={prompt_end}",
                live.slot,
                start.elapsed().as_micros(),
            );
        }
        if let Some(log) = self.step_log.as_mut() {
            let window = state.reports.get(k);
            log.record_prefill(&crate::profile::PrefillRec {
                graph: &graph,
                prompt_start: window.map_or(0, |report| report.prompt_start),
                prompt_end: window.map_or(0, |report| report.prompt_end),
                total_us: pref_stage.map_or(0, |start| start.elapsed().as_micros() as u64),
                frame_us,
                copy_us,
                build_us,
                exec_us,
                engram_us,
            });
        }
        if sampling_launch {
            self.dump_logits()?;
        }
        let stop = self.prefill_publish(live, state, k, &graph, sampling_launch)?;
        Ok(if stop {
            DenseRungOutcome::Stop
        } else {
            DenseRungOutcome::Continue
        })
    }

    /// Retire a deferred dense prefill rung after its successor has launched on
    /// `self.stream`: synchronize on `prev.end_event`, release
    /// `prefill_upload_alt` and `prev.staged_owner`, pop `prev`'s Engram
    /// ticket, emit exact rung-order telemetry, and run `prefill_publish`.
    fn retire_pending_dense_rung(
        &mut self,
        live: &mut Live,
        state: &PrefillState,
        mut prev: pipeline::PendingDenseRung,
    ) -> Result<bool> {
        let sync_start = prev.pref_stage.map(|_| std::time::Instant::now());
        let waited = self.wait_event_watched(
            "prefill pipeline drain",
            &prev.end_event,
            super::stall::RoundShape::prefill(prev.record),
        );
        if let Err(error) = waited {
            // Leave `prefill_upload_alt` unsynced and `prev.staged_owner`
            // enqueued (#563) so Drop leaks unproven buffers rather than
            // freeing host memory under DMA.
            self.wave_resident.invalidate();
            self.retired_timeline_end = None;
            if prev.engram_guard.is_some() {
                let _ = self.finish_engram_delivery();
            }
            drop(prev.engram_guard);
            return Err(error);
        }
        self.prefill_upload_alt_synced_one();
        prev.staged_owner.mark_drained();
        let sync_us = sync_start.map_or(0, |t| t.elapsed().as_micros() as u64);
        let engram_start = prev
            .pref_stage
            .filter(|_| prev.engram_guard.is_some())
            .map(|_| std::time::Instant::now());
        let finished = if prev.engram_guard.is_some() {
            self.finish_engram_delivery()
        } else {
            Ok(())
        };
        drop(prev.engram_guard);
        if let Err(error) = finished {
            self.retired_timeline_end = None;
            return Err(error);
        }
        let engram_us = engram_start.map_or(0, |t| t.elapsed().as_micros() as u64);
        let now = std::time::Instant::now();
        self.metrics
            .phase
            .live_tokens()
            .record_prefill(prev.prompt_end.saturating_sub(prev.prompt_start) as u64);
        self.note_gap_prefill(
            live.slot,
            crate::serve::round_trace::micros(prev.launch_began, now),
        );
        if let Some(began) = prev.rung_began {
            let wall_us = u64::try_from(now.duration_since(began).as_micros()).unwrap_or(u64::MAX);
            self.prefill_rung_costs.observe(prev.tokens, wall_us);
        }
        let gpu_us = prev
            .end_event
            .elapsed_since(&prev.begin_event)
            .map_or(-1, |ns| (ns / 1_000) as i64);
        if let Some((device_us, wait_us)) =
            self.read_device_window(&prev.begin_event, &prev.end_event)
        {
            let wall_us = u64::try_from(now.duration_since(prev.perf_started).as_micros())
                .unwrap_or(u64::MAX);
            self.record_round_perf(1, Shape::Prefill, wall_us, device_us, wait_us);
        }
        if let Some(old_end) = self.retired_timeline_end.replace(prev.end_event) {
            self.retire_event(old_end);
        }
        self.retire_event(prev.begin_event);
        self.note_plan_progress();
        let exec_us = prev.launch_us + sync_us;
        if let Some(start) = prev.pref_stage {
            serve_out!(
                "[ prefill ] lane={} graph={} stage_us={} frame_us={} \
                     copy_us={} build_us={} exec_us={} engram_us={} \
                     gate_us={} gpu_us={} prompt_start={} \
                     prompt_end={}",
                live.slot,
                prev.graph,
                start.elapsed().as_micros(),
                prev.frame_us,
                prev.copy_us,
                prev.build_us,
                exec_us,
                engram_us,
                prev.gate_us,
                gpu_us,
                prev.prompt_start,
                prev.prompt_end,
            );
        }
        if let Some(log) = self.step_log.as_mut() {
            log.record_prefill(&crate::profile::PrefillRec {
                graph: &prev.graph,
                prompt_start: prev.prompt_start,
                prompt_end: prev.prompt_end,
                total_us: prev
                    .pref_stage
                    .map_or(0, |start| start.elapsed().as_micros() as u64),
                frame_us: prev.frame_us,
                copy_us: prev.copy_us,
                build_us: prev.build_us,
                exec_us,
                engram_us,
            });
        }
        self.prefill_publish_with_end(live, state, prev.k, &prev.graph, false, false)
    }

    /// Recover from a pre-launch failure on dense rung `k` while rung `k - 1`
    /// is in flight in `prev`.
    fn abort_pending_dense_rung(
        &mut self,
        mut prev: pipeline::PendingDenseRung,
        state: &mut PrefillState,
        current_staged_owner: &mut mtp::wave_upload::PageableUploadOwner,
        enqueued_current: bool,
    ) {
        let _ = enqueued_current;
        let drained = !super::shutdown::requested()
            && self
                .sync_stream_watched(
                    "prefill pipeline error drain",
                    super::stall::RoundShape::prefill(None),
                )
                .is_ok();
        if drained {
            self.prefill_upload.synced();
            self.prefill_upload_alt.synced();
            prev.staged_owner.mark_drained();
            current_staged_owner.mark_drained();
            self.retire_event(prev.begin_event);
            self.retire_event(prev.end_event);
        }
        self.wave_resident.invalidate();
        self.retired_timeline_end = None;
        if prev.engram_guard.is_some() {
            let _ = self.finish_engram_delivery();
        }
        drop(prev.engram_guard);
        drop(state.prearmed.take());
    }

    /// Settle a just-launched dense rung `k` after a post-launch error.
    fn settle_inflight_dense_rung(
        &mut self,
        record: Option<(usize, i64)>,
        pref_events: Option<(DenseEvent, DenseEvent)>,
        staged_owner: &mut mtp::wave_upload::PageableUploadOwner,
        ticket: Option<crate::engram_delivery::EngramTicketGuard>,
    ) {
        let drained = !super::shutdown::requested()
            && self
                .sync_stream_watched(
                    "prefill pipeline error drain",
                    super::stall::RoundShape::prefill(record),
                )
                .is_ok();
        if drained {
            self.prefill_upload.synced();
            staged_owner.mark_drained();
            if let Some((begin, end)) = pref_events {
                self.retire_event(begin);
                self.retire_event(end);
            }
        }
        self.wave_resident.invalidate();
        self.retired_timeline_end = None;
        if ticket.is_some() {
            let _ = self.finish_engram_delivery();
        }
        drop(ticket);
    }

    /// Publish one stored prefill launch's sample and advance the lane.
    ///
    /// Split out of [`Serving::prefill_launch`] so the CPU replay runs this
    /// exact production tail: the publication read, the holdback and grammar
    /// advance, the no-publication settlement, and the lane's one
    /// [`stream_delta`]. The device work (staging, launch, row read) stays in
    /// the caller; a replay substitutes its scripted publication at
    /// [`Self::read_prefill_publication`] and [`Self::read_pending_token`].
    /// `Ok(true)` means the lane's ladder is finished here.
    pub(super) fn prefill_publish(
        &mut self,
        live: &mut Live,
        state: &PrefillState,
        k: usize,
        graph: &str,
        sampling_launch: bool,
    ) -> Result<bool> {
        self.prefill_publish_with_end(live, state, k, graph, sampling_launch, true)
    }

    fn prefill_publish_with_end(
        &mut self,
        live: &mut Live,
        state: &PrefillState,
        k: usize,
        graph: &str,
        sampling_launch: bool,
        check_end: bool,
    ) -> Result<bool> {
        let budget = live.budget;
        let before = live.out.len();
        let gen_before = live.generated;
        let mut stopped_here = false;
        let suppressed_terminal;
        let mut publication_last: Option<i64> = None;
        if launch_samples(&state.reports, k) && live.logprobs.is_some() {
            let geometry = self.logprob_geometry.as_ref().ok_or_else(|| {
                LogprobHttpError::internal("validated logprob request lost its package geometry")
            })?;
            // The planner's `Report.sample`, not the graph kind, decides
            // which launch publishes: an intermediate chunk of a chunked
            // prefill is `prefill*` but does not sample, so it must not
            // read the previous occupant's logprob row.
            let report = state.reports.get(k).ok_or_else(|| {
                LogprobHttpError::internal("sampling logprob launch lost its report")
            })?;
            let left = (budget as usize).saturating_sub(live.generated);
            let lanes = [RequestedLane {
                lane: 0,
                slot: live.slot as usize,
                generation: live.resume.generation,
                sequence: Some(report.sequence),
                request: live.logprobs.as_ref(),
                max_tokens: Some(left),
            }];
            let publication = crate::logprobs_live::read_launch(
                &self.s,
                geometry,
                signed_vocabulary(&self.contracts)?,
                &self.eos,
                Some(report.frame),
                &lanes,
            )?
            .pop()
            .ok_or_else(|| {
                LogprobHttpError::invalid_output(
                    "logprob launch returned no publication for its requested lane",
                )
            })?;
            if publication.tokens.len() != publication.entries.len() {
                return Err(LogprobHttpError::invalid_output(
                    "published token and logprob prefix lengths differ",
                )
                .into());
            }
            let terminal = publication.stopped;
            let mut consumed = 0usize;
            let mut matched_stop = false;
            let mut last_token = None;
            for (token, entry) in publication.tokens.into_iter().zip(publication.entries) {
                consumed += 1;
                last_token = Some(token);
                if live.holdback.push_into(
                    token,
                    Some(entry),
                    &mut live.out,
                    Some(&mut live.logprob_entries),
                ) {
                    matched_stop = true;
                    break;
                }
            }
            let terminal_before = live.generated + consumed;
            suppressed_terminal = terminal && live.eos.suppresses(terminal_before);
            live.generated += consumed + usize::from(terminal);
            if let Some(token) = last_token {
                publication_last = Some(i64::from(token));
            }
            if matched_stop {
                live.stopped = true;
                live.done = true;
                stopped_here = true;
            }
            if terminal {
                // The record omits the stop id; it was still sampled, and
                // this launch counted it. Only the policy decides whether it
                // ends the lane.
                stopped_here = true;
                if !suppressed_terminal {
                    live.stopped = true;
                    live.done = true;
                }
            }
        } else {
            // This lane's own record row, read from the completion frame this
            // launch staged. The row's generation is the attribution witness:
            // a row written for a previous request in the same physical slot
            // must never become this lane's answer. Only a sampling launch
            // publishes; init, restore, snapshot and intermediate chunks leave
            // the previous request's row in place.
            let sampled_launch = launch_samples(&state.reports, k);
            let frame = state.reports.get(k).map_or(0, |report| report.frame);
            let pending_input = state
                .reports
                .get(k)
                .is_some_and(|report| report.pending_input);
            let record = if sampled_launch {
                self.read_prefill_publication(k, frame, live.slot, live.resume.generation)
            } else {
                None
            };
            let pending = if sampled_launch {
                self.read_pending_token(k, live.slot)
            } else {
                live.pending
            };
            let toks = sampled_prefill_tokens(
                record,
                live.resume.generation,
                pending,
                sampled_launch,
                pending_input,
            );
            // `extend_answer_with` keeps repeated tokens as content (a
            // launch publishes only its own new tokens) and ends the answer
            // at the package's stop id unless the request policy suppresses
            // it.
            let (hit_stop, sampled, suppressed) = extend_answer_with(
                &mut live.out,
                &toks,
                &self.eos,
                &mut live.holdback,
                live.eos,
                live.generated,
            );
            live.generated += sampled;
            suppressed_terminal = suppressed > 0;
            if hit_stop {
                live.stopped = true;
                live.done = true;
                stopped_here = true;
            } else if suppressed_terminal {
                // The suppressed terminal is counted and stays pending as
                // the next input; it must not be counted again below.
                stopped_here = true;
            }
            // The next decode step consumes the token this launch sampled.
            // The record vector is the publication; the pending page is the
            // same write for a prefill and the consumed *input* for a
            // pending-input graph, so it is only the fallback when the
            // publication carried no token.
            live.pending = toks
                .last()
                .map(|token| i64::from(*token))
                .unwrap_or(pending);
        }
        if sampling_launch && live.logprobs.is_some() {
            let pending_input = state
                .reports
                .get(k)
                .is_some_and(|report| report.pending_input);
            // A suppressed terminal is omitted from the publication's token
            // vector, so the pending page is the only place its id appears.
            live.pending = if suppressed_terminal {
                self.read_pending_token(k, live.slot)
            } else {
                publication_last.unwrap_or_else(|| {
                    if pending_input {
                        -1
                    } else {
                        self.read_pending_token(k, live.slot)
                    }
                })
            };
        }
        if let Some(lane) = live.grammar.as_mut() {
            let consumed = &live.out[before..];
            if !consumed.is_empty() {
                lane.advance(consumed).map_err(anyhow::Error::new)?;
            }
            if lane.complete {
                live.stopped = true;
                live.done = true;
            }
        }
        // A batch lane's pending token is its own row of the per-slot array; the
        // base row is lane 0's. Only a launch that actually sampled publishes
        // that slot, so an intermediate prefill or an admission launch cannot
        // end the answer with the previous occupant's stop id. `sample` is the
        // planner's per-launch fact, not the graph's name/kind. The read
        // happens inside the sampling branch above; a non-sampling launch
        // keeps the previous sample as the lane's pending token.
        let sampled_launch = launch_samples(&state.reports, k);
        let token_stops = live.token_stops.clone();
        apply_sampled_pending_stop_with(
            live,
            sampled_launch,
            &self.eos,
            &token_stops,
            stopped_here,
            live.eos,
        );
        self.metrics
            .phase
            .live_tokens()
            .record_decode(live.generated.saturating_sub(gen_before) as u64);
        if !live.per_request.live_cached_credited
            && !live.restore_refused()
            && (live.done || live.stopped || (check_end && state.next >= state.reports.len()))
        {
            live.per_request.live_cached_credited = true;
            self.metrics
                .phase
                .live_tokens()
                .record_cached_prompt(live.reported_cached_tokens() as u64);
        }
        // The dense single path settles a no-publication sample before its
        // next launch; the batched prefill must do the same. Otherwise the
        // `-1` sentinel is carried into `decode_dense_step` and staged into
        // both decode token inputs, where only a post-decode check would see
        // it. Finish the grammar lane here, and fail a plain lane by name
        // without aborting its siblings.
        let published = live.out.len() > before;
        // The witness for a joiner's no-publication: this launch is the only
        // place the sampling verdict is decided, and `inflight` says whether a
        // prefetched dense successor was still staging the same row inputs
        // when this launch was staged (pre-fix: a joiner's synchronous prefill
        // copies and the successor's stream-ordered copies could land in
        // either order). `pending -1` with `published=false` is the typed
        // failure; the rest of the trace names the lane and the step.
        if sampling_launch && self.trace_batch {
            serve_out!(
                "[ batch ] sample k={k}/{} {graph} slot={} state={} gen={} pending={} \
                 inflight={} join_active={} published={}",
                state.reports.len(),
                live.slot,
                live.state_slot,
                live.resume.generation,
                live.pending,
                self.dense_inflight.is_some(),
                self.admission_join_active,
                published,
            );
        }
        let grammar_settled = settle_sampled_prefill(
            live,
            sampled_launch,
            state.sentinel_staged,
            graph,
            published,
        );
        // A refused lane's remaining rungs still stage and launch in lockstep
        // with its peers. A suffix-local failure on the refused state (the
        // sampler's fail-closed return, for example) is not this rank's answer:
        // the next step plan retires the lane on every rank, and
        // `retire_planned_lanes` lets that world refusal win. Ending the ladder
        // here would skip launches the peers still run.
        if live.failure.is_some() && !live.restore_refused() {
            return Ok(true);
        }
        if live.out.len() as u32 >= budget || live.generated >= budget as usize {
            live.done = true;
        }
        if live.done || live.stopped {
            let rows = live.logprobs.is_some().then_some(&mut live.logprob_entries);
            live.holdback.finish_into(&mut live.out, rows);
        }
        if live.out.len() > before {
            if let Some(native) = live.native.as_mut() {
                let mask_active = native.mask_active();
                if let Some(prov) = native.provenance.as_mut() {
                    prov.record_non_spec(
                        crate::dogfood::ProvenanceMode::Prefill,
                        before,
                        live.out.len() - before,
                        mask_active,
                    );
                }
            }
        }
        live.note_token_output(std::time::Instant::now());
        if let Err(e) = stream_delta(live, &self.tokenizer, live.done || live.stopped) {
            if !cancel_gone_lane(live, &e, &mut self.metrics) {
                return Err(e);
            }
        }
        if grammar_settled && !live.restore_refused() {
            // A completed grammar has no next token to prefetch: finish the
            // lane now, keeping the decode wave free of this row.
            return Ok(true);
        }
        Ok(check_end && state.next >= state.reports.len())
    }

    /// One sampling launch's completion-row publication.
    ///
    /// Production reads the frame the launch staged. A CPU replay has no frame;
    /// its script names the tokens (and the lane generation) the launch would
    /// have written, or leaves the launch out for the fail-closed
    /// no-publication return.
    pub(super) fn read_prefill_publication(
        &self,
        launch: usize,
        frame: usize,
        slot: i64,
        generation: i64,
    ) -> Option<(Vec<u32>, i64)> {
        #[cfg(test)]
        if let Some(token) = crate::serve::sim4::prefill_token(slot) {
            return Some((vec![token], generation));
        }
        #[cfg(test)]
        if let Some(script) = self.scripted.as_ref() {
            let (_, _, tokens, _) = script
                .prefill_publications
                .iter()
                .find(|(at, at_slot, _, _)| *at == launch && *at_slot == slot)?;
            return Some((tokens.clone(), generation));
        }
        #[cfg(not(test))]
        let _ = launch;
        crate::session::read_prefill_publication_at(&self.s, frame, slot, generation)
            .ok()
            .flatten()
            .map(|(tokens, generation, _status, _sequence)| (tokens, generation))
    }

    /// The pending page one sampling launch left on this lane.
    ///
    /// Production reads the request frame. A CPU replay reads the scripted
    /// value; a launch its script leaves out is the staged `-1` sentinel.
    pub(super) fn read_pending_token(&self, launch: usize, slot: i64) -> i64 {
        #[cfg(test)]
        if let Some(token) = crate::serve::sim4::prefill_token(slot) {
            return i64::from(token);
        }
        #[cfg(test)]
        if let Some(script) = self.scripted.as_ref() {
            return script
                .prefill_publications
                .iter()
                .find(|(at, at_slot, _, _)| *at == launch && *at_slot == slot)
                .map_or(-1, |(_, _, _, pending)| *pending);
        }
        #[cfg(not(test))]
        let _ = launch;
        crate::session::read_pending(&self.s, slot)
    }

    /// Drain or conservatively detach an abandoned asynchronous prefill upload
    /// when a fallible step fails between staging enqueue and the rung's tail
    /// stream sync (#563).
    pub(super) fn settle_abandoned_prefill_upload(
        &mut self,
        staged_owner: &mut mtp::wave_upload::PageableUploadOwner,
        enqueued: bool,
    ) {
        self.wave_resident.invalidate();
        if !enqueued && !self.prefill_upload.is_unsynced() && !staged_owner.is_enqueued() {
            return;
        }
        let drained = !super::shutdown::requested()
            && self
                .sync_stream_watched(
                    "prefill staging error drain",
                    super::stall::RoundShape::prefill(None),
                )
                .is_ok();
        if drained {
            self.prefill_upload.synced();
            staged_owner.mark_drained();
        }
        // When `drained` is false, `prefill_upload.unsynced` remains armed and
        // `staged_owner` retains `is_enqueued() == true` so its `Drop` leaks
        // all submitted pageable bytes rather than freeing memory under DMA.
    }
}

#[cfg(test)]
mod join_prefill_cap_tests {
    use super::*;
    use crate::serve::dp_ep_wave::dp_ep_audit_tests::dp4_world;
    use std::sync::atomic::Ordering;

    fn make_dp4_terminal_serving() -> Serving {
        let cfg = crate::serve::sim4::sim::SimConfig::default();
        let world = dp4_world();
        let mut serving = crate::serve::sim4::sim::sim_serving(&cfg, 0, &world);
        serving.contracts.model = crate::contract_stage::terminal_39dbfb93_contract();
        serving.prefill_chunk = 4096;
        serving.admission_prefill_chunk = 2048;
        serving
    }

    #[test]
    fn effective_join_prefill_caps_adapts_by_regime_and_guards_non_dp_ep_and_non_terminal() {
        let mut serving = make_dp4_terminal_serving();

        // 1. Uncapped pioneer/boot call passes straight through.
        assert_eq!(serving.effective_join_prefill_caps(None), (None, None));

        // 2. Cold ramp (active_decode == 0): non-pioneer joins stay capped at
        // 2048 even with multiple prefill lanes so uncapped `#2137` pioneers
        // (`cap = None`) retain exclusive `prefill4096` priority.
        serving
            .metrics
            .active_decode_lanes
            .store(0, Ordering::Relaxed);
        serving
            .metrics
            .active_prefill_lanes
            .store(4, Ordering::Relaxed);
        assert_eq!(
            serving.effective_join_prefill_caps(Some(2048)),
            (Some(2048), None)
        );

        // 3. Active decode + lone sporadic joiner stays capped at 2048 (protects low-C ITL).
        serving
            .metrics
            .active_decode_lanes
            .store(8, Ordering::Relaxed);
        serving
            .metrics
            .active_prefill_lanes
            .store(1, Ordering::Relaxed);
        assert_eq!(
            serving.effective_join_prefill_caps(Some(2048)),
            (Some(2048), None)
        );

        // 4. Active decode + continuous churn backlog (>= 2 prefill lanes):
        // lift encoder chunks to 4096 while preserving terminal cap = 2048 for HeteroSplit.
        serving
            .metrics
            .active_prefill_lanes
            .store(JOIN_ENCODER_BACKLOG_UNCAP_LANES, Ordering::Relaxed);
        assert_eq!(
            serving.effective_join_prefill_caps(Some(2048)),
            (Some(2048), Some(4096))
        );

        // 5. Boot chunk <= admission cap: no widening.
        serving.prefill_chunk = 2048;
        assert_eq!(
            serving.effective_join_prefill_caps(Some(2048)),
            (Some(2048), None)
        );
        serving.prefill_chunk = 4096;

        // 6. Non-terminal package: no widening even during active-decode backlog.
        let cfg = crate::serve::sim4::sim::SimConfig::default();
        let dp_world = dp4_world();
        let mut non_term = crate::serve::sim4::sim::sim_serving(&cfg, 0, &dp_world);
        non_term.prefill_chunk = 4096;
        non_term.admission_prefill_chunk = 1024;
        non_term
            .metrics
            .active_decode_lanes
            .store(8, Ordering::Relaxed);
        non_term
            .metrics
            .active_prefill_lanes
            .store(4, Ordering::Relaxed);
        assert_eq!(
            non_term.effective_join_prefill_caps(Some(1024)),
            (Some(1024), None)
        );

        // 7. TP4 lockstep world (self.world && !is_dp_ep_world): never widens on
        // rank-local counters so all ranks build identical ladders.
        let tp4_world = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1, 2, 3],
            std::time::Duration::from_secs(5),
        )
        .expect("TP4 world");
        let mut tp4 = crate::serve::sim4::sim::sim_serving(&cfg, 0, &tp4_world);
        tp4.contracts.model = crate::contract_stage::terminal_39dbfb93_contract();
        tp4.prefill_chunk = 4096;
        tp4.admission_prefill_chunk = 2048;
        tp4.metrics.active_decode_lanes.store(8, Ordering::Relaxed);
        tp4.metrics.active_prefill_lanes.store(4, Ordering::Relaxed);
        assert_eq!(
            tp4.effective_join_prefill_caps(Some(2048)),
            (Some(2048), None)
        );
    }

    #[test]
    fn prefill_begin_with_cap_stages_prefill4096_encoder_and_capped_terminal_under_churn_backlog() {
        let mut serving = make_dp4_terminal_serving();
        // Enable dense ladder staging without requiring an MTP sidecar.
        serving.mtp_catalog = None;

        let stage_prompt = |serving: &mut Serving, active_decode: u64, active_prefill: u64| {
            serving
                .metrics
                .active_decode_lanes
                .store(active_decode, Ordering::Relaxed);
            serving
                .metrics
                .active_prefill_lanes
                .store(active_prefill, Ordering::Relaxed);
            let (conn, _client) = crate::serve::tests::deferred_pair();
            let mut live = crate::serve::tests::test_live(conn);
            live.lane_uid = 100 + active_prefill;
            live.slot = 0;
            live.state_slot = serving.live_state_slot(0);
            live.ids = Arc::new((0..5000u32).collect());
            live.budget = 16;
            live.pages = (0..100).collect();
            let staged = serving
                .prefill_begin_with_cap(&mut live, Some(2048), 1)
                .expect("prefill_begin_with_cap must stage cleanly");
            assert!(staged, "5000-token join must stage a prefill ladder");
            live.prefill
                .expect("dense join must populate live.prefill")
                .reports
        };

        // Lone joiner under active decode (active_prefill == 1): stays capped
        // at <= 2048 tokens across every prefill chunk (low-C ITL guard).
        let lone_reports = stage_prompt(&mut serving, 8, 1);
        let lone_chunks: Vec<(&str, usize, bool)> = lone_reports
            .iter()
            .filter(|r| r.prompt_end > r.prompt_start)
            .map(|r| (r.graph.as_str(), r.prompt_end - r.prompt_start, r.sample))
            .collect();
        assert!(
            !lone_chunks.is_empty(),
            "lone joiner must stage at least one prefill chunk: {lone_reports:?}"
        );
        assert!(
            lone_chunks.iter().all(|&(_, len, _)| len <= 2048),
            "lone joiner must keep all chunks <= 2048: {lone_chunks:?}"
        );
        assert!(
            lone_chunks.iter().all(|&(g, _, _)| g != "prefill4096"),
            "lone joiner must not widen to prefill4096: {lone_chunks:?}"
        );

        // Churn backlog under active decode (active_prefill >= 2): widens
        // non-terminal EncoderOnly chunk to `prefill4096` while keeping the
        // closing terminal chunk capped at <= 2048 for HeteroSplit overlap.
        let backlog_reports = stage_prompt(&mut serving, 8, JOIN_ENCODER_BACKLOG_UNCAP_LANES);
        let backlog_chunks: Vec<(&str, usize, bool)> = backlog_reports
            .iter()
            .filter(|r| r.prompt_end > r.prompt_start)
            .map(|r| (r.graph.as_str(), r.prompt_end - r.prompt_start, r.sample))
            .collect();
        assert!(
            backlog_chunks
                .iter()
                .any(|&(g, len, sample)| g == "prefill4096" && len == 4096 && !sample),
            "churn backlog join must stage a 4096-token EncoderOnly prefill4096 chunk: {backlog_chunks:?}"
        );
        let &(term_graph, term_len, term_sample) = backlog_chunks
            .last()
            .expect("backlog join must have a closing terminal chunk");
        assert!(
            term_sample && term_len <= 2048 && term_graph.starts_with("terminal_prefill"),
            "closing terminal chunk must stay <= 2048 for HeteroSplit: {backlog_chunks:?}"
        );
    }

    #[test]
    fn pipelined_non_final_prefill_publish_defers_live_cached_credit_until_final_rung() {
        let mut serving = make_dp4_terminal_serving();
        serving.mtp_catalog = None;
        let (conn, _client) = crate::serve::tests::deferred_pair();
        let mut live = crate::serve::tests::test_live(conn);
        live.slot = 0;
        live.state_slot = serving.live_state_slot(0);
        live.ids = Arc::new((0..5000u32).collect());
        live.budget = 16;
        live.pages = (0..100).collect();
        assert!(
            serving
                .prefill_begin_with_cap(&mut live, Some(2048), 1)
                .expect("prefill_begin_with_cap succeeds"),
            "5000-token join must stage a multi-rung prefill ladder"
        );
        live.resume.prefix_len = 1024;
        let mut state = live.prefill.take().expect("staged PrefillState");
        assert!(
            state.reports.len() >= 2,
            "expected multi-rung ladder, got {}",
            state.reports.len()
        );
        // Simulate depth-2 pipelining having already advanced `state.next` past
        // the launched final rung while retiring a non-final rung (`k = 0`)
        // with `check_end = false`.
        state.next = state.reports.len();
        let first_graph = state.reports[0].graph.clone();
        let last_k = state.reports.len() - 1;
        let last_graph = state.reports[last_k].graph.clone();

        let done_early = serving
            .prefill_publish_with_end(&mut live, &state, 0, &first_graph, false, false)
            .expect("non-final pipelined publish succeeds");
        assert!(!done_early);
        assert!(
            !live.per_request.live_cached_credited,
            "check_end=false must not credit cached tokens before final rung completes"
        );
        assert_eq!(
            serving
                .metrics
                .phase
                .live_tokens()
                .snapshot()
                .cached_prompt_tokens,
            0
        );

        let done_final = serving
            .prefill_publish_with_end(&mut live, &state, last_k, &last_graph, false, true)
            .expect("final rung publish succeeds");
        assert!(done_final);
        assert!(live.per_request.live_cached_credited);
        assert_eq!(
            serving
                .metrics
                .phase
                .live_tokens()
                .snapshot()
                .cached_prompt_tokens,
            1024
        );
    }

    #[test]
    fn dense_prefill_stage_arms_pending_page_table_and_skips_when_contract_binds_page_tables() {
        let mut serving = make_dp4_terminal_serving();
        serving.mtp_catalog = None;
        let (conn, _client) = crate::serve::tests::deferred_pair();
        let mut live = crate::serve::tests::test_live(conn);
        live.slot = 3;
        live.state_slot = serving.live_state_slot(3);
        live.ids = Arc::new((0..5_000u32).collect());
        live.budget = 16;
        live.pages = (10..110).collect();
        assert!(serving
            .prefill_begin_with_cap(&mut live, Some(2048), 1)
            .expect("prefill_begin_with_cap succeeds"));
        let mut state = live.prefill.take().expect("staged dense PrefillState");
        assert_eq!(
            state.page_table_window_len, 100,
            "dense prefill staging must arm page_table_window_len to live.pages.len()"
        );

        // Appending decode pages later must still borrow only the staged prefix.
        let staged_pages = live.pages.clone();
        live.pages.push(999);
        let non_pt_write = ember_core::frame::FrameWrite {
            launch: 0,
            buffer: "state_source_slots".to_string(),
            alloc: None,
            addr: 0x1000,
            offset: 0,
            len: 8,
            data: Some(vec![0u8; 8]),
            synchronous: false,
            stream: None,
        };
        let pt_write = ember_core::frame::FrameWrite {
            launch: 0,
            buffer: "page_tables".to_string(),
            alloc: None,
            addr: 0x2000,
            offset: 0,
            len: 20,
            data: Some(vec![0u8; 20]),
            synchronous: false,
            stream: None,
        };

        // DSV4.1 / ABI-6 `restore1` / `init1` does not bind `page_tables`:
        // `dense_launch_page_table_arg` must emit `(slot=3, &staged_pages)`.
        let arg = dense_launch_page_table_arg(&state, live.slot, &live.pages, &[&non_pt_write])
            .expect("pending_page_table succeeds");
        assert_eq!(arg, Some((3, staged_pages.as_slice())));

        // When a graph contract already binds `page_tables`, skip duplicate upload.
        let skipped = dense_launch_page_table_arg(
            &state,
            live.slot,
            &live.pages,
            &[&non_pt_write, &pt_write],
        )
        .expect("skip succeeds");
        assert_eq!(skipped, None);

        // Lease shorter than staged window fails closed.
        assert!(
            dense_launch_page_table_arg(&state, live.slot, &live.pages[..2], &[&non_pt_write])
                .is_err()
        );

        // Once launch 0 clears `page_table_window_len`, later rungs emit `None`.
        state.page_table_window_len = 0;
        assert_eq!(
            dense_launch_page_table_arg(&state, live.slot, &live.pages, &[&non_pt_write]).unwrap(),
            None
        );
    }

    #[test]
    fn prefill_prebuild_first_skips_deferred_local_launch_zero_and_upserts_grammar_in_place() {
        let mut state = PrefillState {
            frame: ember_core::Frame::default(),
            local_launches: crate::contract_stage::DeferredLocalLaunches::default(),
            reports: vec![crate::contract_stage::Report {
                graph: "init1".to_string(),
                bytes: 64,
                skipped: Vec::new(),
                sample: false,
                pending_input: false,
                prompt_start: 0,
                prompt_end: 0,
                frame: 0,
                sequence: 1,
                boundary: None,
            }],
            next: 0,
            first_rung: None,
            sentinel_staged: false,
            cohort: 1,
            prearmed: None,
            whole_ladder: false,
            staging: Default::default(),
            virtual_transfers: crate::serve::snapshot_overflow::VirtualTransferPlan::default(),
            page_table_window_len: 0,
        };
        // Eager launch 0 (no `local_launches` entry) remains eligible for `prefill_prebuild_first`.
        assert!(
            !should_skip_prefill_prebuild_first(&state),
            "eager launch 0 without DeferredLocalLaunches should remain prebuild-eligible"
        );

        // Once launch 0 is backed by `DeferredLocalLaunches`, `prefill_prebuild_first`
        // must skip it so launch 0 stays zero-materialization and `LocalStateBurstArena`-eligible
        // with `first_rung == None` (no dropped writes and no stale deferred sequence words).
        state.local_launches.push(
            0,
            vec![
                ember_core::stage_contract::LocalStageWrite {
                    buffer: std::sync::Arc::from("admission_grammar_mask"),
                    offset: 0,
                    alloc: None,
                    addr: 0,
                    payload: ember_core::stage_contract::LocalWritePayload::Uniform {
                        byte: 0xFF,
                        len: 16,
                    },
                },
                ember_core::stage_contract::LocalStageWrite {
                    buffer: std::sync::Arc::from("admission_grammar_enabled"),
                    offset: 0,
                    alloc: None,
                    addr: 0,
                    payload: ember_core::stage_contract::LocalWritePayload::inline(
                        &0i32.to_le_bytes(),
                    ),
                },
            ],
        );
        assert!(
            should_skip_prefill_prebuild_first(&state),
            "DeferredLocalLaunches-backed launch 0 must skip prefill_prebuild_first"
        );
        assert!(state.first_rung.is_none());

        // `upsert_local_write` replaces matching `(buffer, offset, len)` entries in-place
        // without creating overlapping VA spans, and appends absent targets cleanly.
        let mut combined = state.local_launches.get(0).unwrap().to_vec();
        let mask_words = [0x1234_5678u32, 0x9ABC_DEF0, 0x0, 0xFFFF_FFFF];
        upsert_local_write(
            &mut combined,
            crate::contract_stage::deferred_local::local_admission_mask_write(
                0,
                4,
                Some(&mask_words),
            ),
        );
        upsert_local_write(
            &mut combined,
            crate::contract_stage::deferred_local::local_admission_enabled_write(0, true),
        );
        upsert_local_write(
            &mut combined,
            crate::contract_stage::deferred_local::local_sampling_mask_write(
                2,
                4,
                Some(&mask_words),
            ),
        );
        assert_eq!(
            combined.len(),
            3,
            "admission writes must replace in-place while sampling mask appends"
        );
        assert_eq!(combined[0].buffer.as_ref(), "admission_grammar_mask");
        assert!(matches!(
            combined[0].payload,
            ember_core::stage_contract::LocalWritePayload::Bytes(_)
        ));
        assert_eq!(combined[1].buffer.as_ref(), "admission_grammar_enabled");
        assert_eq!(
            combined[1].payload,
            ember_core::stage_contract::LocalWritePayload::inline(&1i32.to_le_bytes())
        );
        assert_eq!(combined[2].buffer.as_ref(), "sampling_grammar_mask");
        assert_eq!(combined[2].offset, 32);
    }
}
