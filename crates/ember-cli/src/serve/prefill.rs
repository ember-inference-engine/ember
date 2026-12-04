//! The prefill ladder: begin, stage, step, launch and publish a request's
//! prefill, plus its readback; moved out of `serve.rs` unchanged (wave 1).
use super::*;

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
        while live.prefill.is_some() || live.mtp_prefill.is_some() {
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

    /// Stage the prefill ladder under an explicit chunk cap.
    pub(super) fn prefill_begin_with_cap(
        &mut self,
        live: &mut Live,
        cap: Option<usize>,
        cohort: usize,
    ) -> Result<bool> {
        let staged = match cap {
            Some(cap) => crate::contract_stage::with_prefill_chunk_cap(Some(cap), || {
                self.prefill_stage_ladder(live, cohort)
            })?,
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
        if state.next != 0 || state.first_rung.is_some() || state.reports.is_empty() {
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
        let mut writes = Vec::with_capacity(launch_index.indices(0).len() + extra_writes.len());
        let skip_staging = std::env::var_os("EMBER_SKIP_STAGING").is_some();
        unskipped_into(
            launch_index
                .indices(0)
                .iter()
                .map(|&i| &state.frame.writes[i])
                .chain(extra_writes.iter()),
            &self.s.dir,
            skip_staging,
            &mut writes,
        );
        let mut immediate = Vec::with_capacity(writes.len());
        let mut deferred = Vec::new();
        for w in writes {
            // A write whose value the next launch may replace cannot be copied
            // now: the state command block and grammar rows are shared, the
            // reserved frame/sequence words (and every single-instance scalar)
            // select this launch's completion row, and a stale selector makes
            // the launch publish into another frame. Everything else is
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
                        // pageable bytes; `prefill_upload.unsynced`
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
                note_offline_completion(&mut self.metrics, &live.chunk.id, 0);
                return Ok(false);
            }
        }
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
        // closed. The support fact is separate from
        // `mtp_eligible` because an ineligible lane historically kept the
        // publisher ladder selection, which includes the speculative tail; a
        // filtered lane must not reach that tail.
        let sampling_supported = self.mtp_sampling_supported(&live.sampling);
        let mtp_eligible = self.mtp_lane_eligible(live, sampling_supported);
        live.prefill_cohort = cohort;
        let (mut arm, mut arm_reason) = if mtp_eligible {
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
        //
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
        // single-request path in a world has no plan: it stages no snapshot,
        // so no rank-local row becomes a gated launch.
        let allow_checkpoint = self.current_plan.is_some() || !self.world;
        let (names, windows) = self.plan_ladder(
            live.ids.len(),
            budget,
            &resume,
            &[],
            None,
            allow_mtp,
            allow_checkpoint,
            live.session_boundary,
            live.exact_end_ok,
            // A lane never carries a request-level cache bypass: such a row is
            // deferred to the single path at admission.
            false,
            // The batch decode path stages each step from `decode_batch`; the
            // planned decode launches are cut below before the first one runs,
            // so do not build them for a budget that can be the whole window.
            false,
        )?;
        // This lane's decode steps are not staged from its prefill ladder: the
        // batch decode path stages each step from `decode_batch`. Cut the plan at
        // the first decode launch so a 512-token budget does not build 511
        // launches that this loop never runs. With prefix reuse off no reader can
        // consume a snapshot row either, so its launch and frame are dropped.
        // Launch order and count up to the first decode are unchanged, which is
        // the shape every rank's gate sees.
        let (names, windows) = batch_prefill_ladder(names, windows, self.prefix_cache);
        let placement = crate::contract_stage::Placement {
            slot: live.slot,
            state_slot: live.state_slot,
            execution_rows: 1,
            page_base: live.resume.page_base,
            pages: live.pages.clone(),
            backed_pages: self.backed_pages(),
            feature_slot: -1,
            audio_feature_slot: -1,
            eos_count: None,
        };
        let refs: Vec<&str> = names.iter().map(|n| n.as_str()).collect();
        let sentinel_staged = self
            .load_plan()
            .buffers
            .iter()
            .any(|b| b.name == "request_pending_token");
        let (frame, reports) = crate::contract_stage::ladder(
            &self.contracts,
            self.load_plan(),
            &refs,
            &live.ids,
            Some(resume),
            budget,
            &live.sampling,
            &[],
            &windows,
            placement,
        )?;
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
            reports,
            next: 0,
            first_rung: None,
            sentinel_staged,
            cohort,
            prearmed: None,
            whole_ladder: true,
            staging: Default::default(),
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
        if kind == crate::contract_stage::kind::RESTORE && live.resume.prefix_len > 0 {
            self.metrics.prefix_refused_restores += 1;
            self.invalidate_prefix_entry(
                live.resume.prefix_slot,
                "refused restore completion record",
            );
        }
        // A refused split snapshot may have rewritten a reuse hit's own row
        // before the package rejected it. The request continues (or ends) with
        // no committed checkpoint, so the entry must not stay advertised at
        // the old span.
        if kind == crate::contract_stage::kind::SNAPSHOT && live.resume.prefix_len > 0 {
            self.invalidate_reused_row(
                live.resume.prefix_slot,
                live.resume.snapshot_slot,
                "a split snapshot writing its reused row was refused",
            );
        }
        if transfer_refusal_action(kind, self.kv_pool.is_none()) == TransferRefusal::Refill {
            serve_err!(
                "[  warn  ] Prefix.  lane {} refused a restore hit: {refusal}; re-planning \
                 the lane as a full prefill (ember_prefix_refused_restores_total={})",
                live.slot,
                self.metrics.prefix_refused_restores
            );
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
            //, so a receipt could not separate the speculative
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
            let step = self.mtp_prefill_step(live);
            if step.is_ok() && live.mtp_prefill.is_none() {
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
        if !stop && state.next < state.reports.len() {
            live.prefill = Some(state);
        } else {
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
        *launched = true;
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
        let refusal = state_transfer_refusal(kind, &live.resume, &row, facts);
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

    /// One stored prefill launch. `Ok(true)` means the lane's prefill ladder is
    /// finished (or ended early); the state is not retained.
    pub(super) fn prefill_launch(
        &mut self,
        live: &mut Live,
        state: &mut PrefillState,
        k: usize,
        launched: &mut bool,
    ) -> Result<bool> {
        // The ladder's tail syncs the stream, so the whole rung completes on
        // the host between two decode rounds; the round trace charges it to
        // the gap, not to the next round's span.
        let launch_began = std::time::Instant::now();
        // One rung of a long prefill ladder: 164k prompt tokens is ~40
        // launches and tens of seconds. The peers' plan board must see each
        // rung as progress, or the boundary's dead-rank bound would fire
        // between two legitimate launches.
        self.note_plan_progress();
        #[cfg(test)]
        if self.scripted.is_some() {
            // A CPU replay has no package or device to launch. Every other
            // part of the ladder decision below is the production one.
            return self.prefill_launch_replay(live, state, k, launched);
        }
        // A prefill rung is device work between two speculative rounds; the
        // next round inherits no device-idle window across it.
        self.spec_ready_at = None;
        let budget = live.budget;
        let graph = state
            .reports
            .get(k)
            .map_or_else(|| "?".to_string(), |r| r.graph.clone());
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
        let mut extra_writes: Vec<ember_core::FrameWrite> = Vec::with_capacity(3);
        if prebuilt.is_none() && words > 0 {
            if let Some(lane) = live.grammar.as_mut() {
                if lane.complete {
                    live.stopped = true;
                    live.done = true;
                    return Ok(true);
                }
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
        // shared `state_*` commands wait for this launch. A rung that was not
        // prebuilt collects and copies the whole block here, exactly as before.
        let mut writes: Vec<&ember_core::frame::FrameWrite> = Vec::new();
        let copy_writes: &[&ember_core::frame::FrameWrite] = match prebuilt.as_ref() {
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
                let skip_staging = std::env::var_os("EMBER_SKIP_STAGING").is_some();
                unskipped_into(
                    launch_index
                        .indices(k)
                        .iter()
                        .map(|&i| &state.frame.writes[i])
                        .chain(extra_writes.iter()),
                    &self.s.dir,
                    skip_staging,
                    &mut writes,
                );
                &writes
            }
        };
        let frame_us = if prebuilt.is_some() {
            0
        } else {
            pref_stage.map_or(0, |start| start.elapsed().as_micros() as u64)
        };
        let pref_copy = profile_prefill.then(std::time::Instant::now);
        // A dense lane's state command is a launch-level override, not a
        // contract input: the contract stages the hybrid dialect, and this
        // run stages the package's actual reset/snapshot/restore command
        // against the lane's own physical slot. A hybrid package is a no-op.
        // Passing row 0 here would reset lane 0's state from every lane.
        //
        // Pack the rung's writes and any state override into the persistent
        // locked `prefill_upload` arena as coalesced stream-ordered HtoD
        // copies with no pre-launch stream sync: `self.stream` FIFO-orders
        // these copies ahead of the graph launch, and `run_prefill_tail`'s
        // drain proves the arena consumed before the next rung resets it
        // (`mtp.rs` and `reply_continue.rs` already use this path).
        let state_override = matches!(
            graph.as_str(),
            g if g.starts_with("init")
                || g.starts_with("restore")
                || g.starts_with("snapshot")
        )
        .then(|| state_word_override(&self.s, &graph))
        .flatten();
        let enqueued_any = !copy_writes.is_empty() || state_override.is_some();
        let mut staged_owner =
            match self.enqueue_prefill_writes(copy_writes, state_override, "batch staging") {
                Ok(owner) => owner,
                Err((mut owner, error)) => {
                    self.settle_abandoned_prefill_upload(&mut owner, enqueued_any);
                    return Err(error);
                }
            };
        let copy_us = pref_copy.map_or(0, |start| start.elapsed().as_micros() as u64);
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
            // The single path selects the package's lane prefill attention for
            // a text-only prefill (`lane_prefill` in `run_contract`). A batched
            // lane stages one prompt per launch just like the single path, so
            // it must make the same selection: keeping the default prefill
            // kernel here while a solo request takes the lane kernel changes
            // row 0's logits by a bf16 ulp, which is enough to flip a genuine
            // near-tie later in a long greedy decode (FIX-EMBER-BATCH-PREFILL-LANE).
            let lane = lane_prefill_selected(self.lane_attn_available, true, &graph);
            let pref_build = profile_prefill.then(std::time::Instant::now);
            let exec = self.ensure_built(&graph, lane, None, None)?;
            let build_us = pref_build.map_or(0, |t| t.elapsed().as_micros() as u64);
            self.submission += 1;
            if self.trace_batch {
                serve_out!("[ batch ] prefill {k}/{} {graph}", state.reports.len());
            }
            let pref_exec = profile_prefill.then(std::time::Instant::now);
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
            // A lookahead armed this rung's frame during the previous chunk. It
            // must name the same graph and sequence; a miss is a staging bug and
            // would otherwise launch a graph against another rung's rows. A rung
            // that stages no Engram rows (init, restore, snapshot) leaves the arm
            // for the first consuming rung it was staged for.
            let prearmed = Self::take_prearmed_engram(
                &mut state.prearmed,
                self.engram_full() && self.engram_consumes(&graph),
                &graph,
                sequence,
            );
            // The always-on device/wall account arms the event pair for this rung;
            // `EMBER_PROFILE_PREFILL` reuses it and reads `pref_exec` for its own
            // phase clock. `Serving::launch` records `begin` once the rank gate
            // releases and `end` behind the graph. A pair that cannot be created
            // leaves the rung unobserved, not failed.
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
            Ok((build_us, pref_exec, perf_started, pref_events, ticket))
        })();
        let (build_us, pref_exec, perf_started, pref_events, _ticket) = match launch_step {
            Ok(parts) => parts,
            Err(error) => {
                self.settle_abandoned_prefill_upload(&mut staged_owner, enqueued_any);
                return Err(error);
            }
        };
        let gate_us = pref_events
            .as_ref()
            .map_or(0, |_| self.timeline_gate_ns.get() / 1_000);
        let pref_events = pref_events.filter(|_| self.timeline_events_ok.get());
        if pref_events.is_none() {
            // A missing or partially recorded pair is not a graph window; the
            // next launch must not measure its wait across it.
            self.retired_timeline_end = None;
        }
        // Only a launch that armed its own ticket may finish one. A rung with
        // no ticket (init, restore, snapshot) must leave the FIFO head for the
        // consuming rung that owns it: admission has already armed window 0,
        // and this rung's tail must not pop that frame. The same rule keeps
        // such a rung from arming its successor.
        let current_armed = _ticket.is_some();
        // From here on the rung is on the device: a later failure in its tail
        // is not a skipped launch. `prefill_step` uses this to keep a refused
        // lane's ladder lockstep instead of leaving rungs its peers run.
        *launched = true;
        if let Some(boundary) = state.reports.get(k).and_then(|report| report.boundary) {
            live.cache_boundary = live.cache_boundary.max(boundary);
        }
        let launch_us = pref_exec.map_or(0, |t| t.elapsed().as_micros() as u64);
        // The two calls below are fallible and run with the launch above
        // still in flight. If either fails, the wave is abandoned and its
        // rows/pages are released while the graph may still be writing
        // them; a later wave reuses the same plan buffers. Drain the
        // stream before returning so an abandoned prefill cannot race the
        // next admission's staging.
        // Build the next rung's executable now, while this launch executes.
        // Graph instantiation is host work; leaving it until the next
        // iteration puts it on the critical path behind this launch (a cold
        // prefill bucket costs 0.2-0.3 s on this package). Both the build and
        // the stream sync are fallible with the launch in flight, so the tail
        // drains and finishes the Engram ticket before any error returns.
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
        let mut drained_ok = false;
        let record = Some((state.reports[k].frame, live.slot));
        let tail_result = run_prefill_tail(
            self,
            |s| {
                let Some((graph, sequence, start, end)) = next_rung.as_ref() else {
                    return Ok(());
                };
                let next_lane = lane_prefill_selected(s.lane_attn_available, true, graph);
                s.ensure_built(graph, next_lane, None, None)?;
                if current_armed {
                    s.prefetch_prefill_lookahead(
                        &live.ids,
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
                sync_start = profile_prefill.then(std::time::Instant::now);
                let synced = s.sync_stream_watched(
                    "prefill drain",
                    super::stall::RoundShape::prefill(record),
                );
                if synced.is_ok() {
                    s.prefill_upload.synced();
                    drained_ok = true;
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
        // If `drained_ok` is false, dropping `staged_owner` with `is_enqueued()`
        // still true automatically leaks all submitted pageable bytes
        // while `prefill_upload.unsynced` stays armed for the pinned path.
        tail_result?;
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
        // A state transfer publishes this lane's request row. The official
        // runtime refuses a row whose generation, submission sequence, consumed
        // endpoint or generated count is not the request's
        //; this ladder never read the row,
        // so a refused or stale restore let the lane decode from state that was
        // never transferred. Read the row from the frame this
        // launch staged, for this lane's physical slot.
        let graph = state
            .reports
            .get(k)
            .map_or_else(String::new, |report| report.graph.clone());
        let (prompt_start, prompt_end) = state
            .reports
            .get(k)
            .map_or((0, 0), |report| (report.prompt_start, report.prompt_end));
        if let Some(report) = state.reports.get(k) {
            if let Some((kind, facts)) = state_transfer_facts(
                &self.contracts.model.graphs,
                report,
                &live.resume,
                live.generated,
            ) {
                let read =
                    || crate::session::read_record_header_at(&self.s, report.frame, live.slot);
                let header = settle_state_transfer_row(kind, &live.resume, facts, read(), read)?;
                let refusal = state_transfer_refusal(kind, &live.resume, &header, facts);
                // A local boot (or a one-device world) keeps the rank-local
                // re-plan; a cross-rank world decides every cache event
                // world-wide in `apply_state_transfer_decision`.
                if self.apply_state_transfer_decision(live, state.cohort, report, kind, refusal)?
                    == TransferDecision::Stop
                {
                    return Ok(true);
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
        self.prefill_publish(live, state, k, &graph, sampling_launch)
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
        let budget = live.budget;
        let before = live.out.len();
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
        live.timing.note(live.out.len(), std::time::Instant::now());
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
        Ok(state.next >= state.reports.len())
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
    /// stream sync.
    fn settle_abandoned_prefill_upload(
        &mut self,
        staged_owner: &mut mtp::wave_upload::PageableUploadOwner,
        enqueued: bool,
    ) {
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
