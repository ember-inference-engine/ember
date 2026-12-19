//! Contract prefill/run, `ContractRun`, `engram_tokens_for` and the prefill tail; moved out of `serve.rs` unchanged (wave 0).
use super::*;
impl Serving {
    /// Stage the dense ladder and pre-launch page state for one single
    /// request, before its stream header is committed.
    ///
    /// This is the host staging `run_contract` used to perform after
    /// `begin_stream`: the context check with the real resume base, the ladder
    /// plan, the page window, `ladder_with_audio` (where `ContextStage` is
    /// raised) and only then the strict clear and page-table write. A refusal
    /// here is a typed status on every path; nothing has been launched and no
    /// response byte is written.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_contract_prefill(
        &mut self,
        ids: &[u32],
        budget: i64,
        sampling: &ember_core::stage::Sampling,
        images: &[ember_core::VisionInputs],
        audio: Option<&ember_core::audio::AudioInputs>,
        feature_slot: i64,
        resume: &crate::contract_stage::Resume,
        pooled_pages: &[i32],
        prof: &mut crate::profile::Profile,
        session_boundary: usize,
        // The request's `--exact-continue` render evidence
        // (`ChatInput::exact_end_ok`): the ladder may checkpoint the prompt's
        // exact end instead of the session split.
        exact_end_ok: bool,
        // True when the request carries a cold shared head below
        // `session_boundary`, so `budget == 1` must still checkpoint
        // `session_boundary` instead of private prompt end.
        cold_shared_head: bool,
        test: TestControls,
    ) -> Result<StagedContract> {
        let budget = budget.max(1) as u32;
        // The declared window and the cache this boot mapped both bound the request:
        // a page id is physical, so a request that needs more would address memory
        // nobody mapped. Checked before the ladder is planned, so a too-long request
        // does no per-graph work first.
        // A pooled window's ids are not a base..base+n range, so only the
        // declared context check applies; the boot already bounded every
        // lease id by the mapped planes (and `validated_page_window` rechecks
        // each id before staging).
        let context_error: Option<anyhow::Error> = if pooled_pages.is_empty() {
            context_refusal(
                ids.len(),
                budget as i64,
                self.context_limit_tokens(),
                self.page_tokens as u32,
                self.backed_pages(),
                resume.page_base,
            )
        } else {
            crate::contract_stage::check_declared_context(
                ids.len(),
                budget as i64,
                self.context_limit_tokens(),
            )
            .err()
        };
        if let Some(e) = context_error {
            return Err(e);
        }
        // A hit continues the cached state: restore, prefill the suffix, then the
        // usual snapshot and decodes. A miss prefills the whole prompt.
        let us = |t: std::time::Instant| t.elapsed().as_micros() as u64;
        let t = std::time::Instant::now();
        // A speculative boot reaches this dense staging only for the dense arm (the
        // measured policy, an ineligible lane, or a package without a
        // speculative graph). It must not stage the publisher's speculative
        // prefill tail: the lane has no sidecar, and the dense ladder is the
        // arm the policy priced.
        // A `session_cache: false` test request takes the cacheless ladder a
        // boot with both caches off takes: no session split rung, while the
        // package's ordinary closing snapshots stay. Its reserved snapshot row
        // is released unused by the finalizer.
        let (names, windows) = self.plan_ladder_cached(
            ids.len(),
            budget,
            resume,
            images,
            audio,
            !self.mtp,
            !self.world,
            session_boundary,
            exact_end_ok,
            cold_shared_head,
            test.bypasses_cache(),
            // This path runs the whole planned ladder, decodes included.
            true,
        )?;
        prof.add("plan_ladder", us(t));
        #[cfg(test)]
        if let Some(script) = self.scripted.as_mut() {
            script.prefill_graphs = names.clone();
        }
        if super::trace_ladder_enabled() {
            serve_err!(
                "[ladder] budget={budget} tokens={} images={} -> {:?}",
                ids.len(),
                images.len(),
                names
            );
        }
        let image_token = self
            .contracts
            .frontend
            .image
            .and_then(|i| i.image_token_id)
            .or(self.contracts.model.frontend.image_token.map(|t| t as u32))
            .unwrap_or(ember_core::stage::IMAGE_TOKEN);
        trace_image_layout(ids, images, image_token);
        // The page table covers the whole request, not the launch: a decode step writes
        // its KV at `position / page_tokens`, and a later prefill chunk writes at the
        // pages that follow the first chunk's. Staging only the pages a launch touches
        // leaves the rest of the row zero, so every page past it aliases page 0 - the
        // cache quietly holds the wrong KV (a 3.1k-token prompt still answered because
        // the needle sat in the first chunk), and once a chunk starts at page 16 the
        // package's own validation rejects the launch with `error 32`, which read as a
        // 4,096-token model limit.
        let t = std::time::Instant::now();
        let window = crate::contract_stage::validated_page_window(
            self.page_tokens as u32,
            ids.len(),
            budget,
            resume.page_base,
            self.backed_pages(),
            pooled_pages,
        )?;
        let refs: Vec<&str> = names.iter().map(|n| n.as_str()).collect();
        let t_ladder = std::time::Instant::now();
        // Build the ladder before touching device state: `ContextStage` is a
        // request refusal and must not depend on a strict clear or page-table
        // write having happened first.
        // `--snapshot-overflow`: translate virtual overflow restore/snapshot
        // slots to valid physical `state_pool` indices (staging through the
        // carved transfer row when `snapshot_slot` is virtual, or preserving
        // `stage_overflow_restore` when physical). The request keeps its
        // logical virtual slots for finalization.
        let mut staged = *resume;
        let virtual_transfers = self.stage_overflow_transfers(&mut staged)?;
        let elide_neutral_hist = !self.deterministic;
        let (frame, reports) = {
            let backed_pages = self.backed_pages();
            let (contracts, plan, _, cache) = self.contract_stage_parts();
            crate::contract_stage::ladder_with_audio_compiled_serving(
                cache,
                contracts,
                plan,
                &refs,
                ids,
                Some(staged),
                budget,
                sampling,
                images,
                audio,
                &windows,
                crate::contract_stage::Placement {
                    page_base: resume.page_base,
                    pages: &window,
                    backed_pages,
                    feature_slot,
                    ..crate::contract_stage::Placement::default()
                },
                elide_neutral_hist,
            )?
        };
        prof.add("ladder_build", us(t_ladder));
        // A scripted replay has no device session; a test that opts into the
        // plan (`ScriptedRun::stage_prefill`) is checking rung selection, not
        // staging. The production path always holds a loaded session.
        #[cfg(test)]
        let scripted = self.scripted.is_some();
        #[cfg(not(test))]
        let scripted = false;
        if !scripted {
            self.strict_clear_window(resume, &window)?;
            crate::session::write_page_table(&mut self.s, &window)?;
        }
        prof.add("page_table", us(t));
        Ok(StagedContract {
            frame,
            reports,
            virtual_transfers,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_contract(
        &mut self,
        request_id: &str,
        ids: &[u32],
        budget: i64,
        policy: EosPolicy,
        token_stops: &[Vec<u32>],
        sampling: &ember_core::stage::Sampling,
        images: &[ember_core::VisionInputs],
        audio: Option<&ember_core::audio::AudioInputs>,
        resume: crate::contract_stage::Resume,
        logprob_request: Option<&ChatLogprobRequest>,
        forced: Option<&ForcedPlan>,
        mut grammar: Option<&mut crate::grammar_serve::GrammarLane>,
        staged: Option<StagedContract>,
        mut on_token: impl FnMut(&[u32], &[TokenLogprob]) -> Result<()>,
        // The `/v1/messages` stream's cached-token count, written to 0 when a
        // refused restore demotes the hit before `message_start` is sent. A
        // buffered reply passes `None`; it adopts the returned resume.
        messages_cached: Option<&std::sync::atomic::AtomicU64>,
        // The last page every replay of this prompt reproduces (OMPCACHE).
        // Re-planning the request after a refused restore stages the same
        // ladder shape, so it needs the same store boundary.
        session_boundary: usize,
        // The same request's `--exact-continue` render evidence, for the same
        // re-plan.
        exact_end_ok: bool,
        // Whether the prompt carries a shared session head (`session_boundary`
        // ahead of private turn content), so a refused-restore full-prefill
        // re-plan still checkpoints `session_boundary` even at `budget == 1`.
        shared_head: bool,
        // The request-level test switches. `forces_dense` suppresses the
        // one-lane arm calibration below: a request forced onto the dense arm
        // for a test must not feed its timing into the next request's choice.
        test: TestControls,
        prof: &mut crate::profile::Profile,
    ) -> Result<ContractRun> {
        // The single-request path has no batch boundary: its whole prefill and
        // decode run inside this call. Publish the entry, then every launch and
        // decode round below, so a peer at the plan board sees a live rank.
        self.note_plan_progress();
        // The one-lane dense sample must come from a request that could
        // actually take either arm. A test-forced dense request and a request
        // whose sampling the catalog's speculative sampler cannot run are both
        // routed dense before the arm decision; feeding their dense step to the
        // arm table would price a choice those requests never make. Computed
        // once: the token loop must not re-read the catalog per launch.
        let dense_calibration = !test.forces_dense() && self.mtp_sampling_supported(sampling);
        #[cfg(test)]
        if let Some(script) = self.scripted.as_mut() {
            script.seen_images = images.len();
            script.seen_audio_tokens = audio.map_or(0, |a| a.num_tokens);
            let mut out = Vec::new();
            let mut stopped = script.stopped;
            let cache_boundary = script.cache_boundary;
            let mut holdback = TokenHoldback::new(token_stops);
            // Logprob replay models the device rows: an EOS is sampled but
            // has no published token or logprob entry.
            let logprob_rows = logprob_request.is_some();
            let mut logprob_entries = Vec::new();
            let mut generated = 0usize;
            for token in script.tokens.clone() {
                self.note_plan_progress();
                generated += 1;
                if logprob_rows && self.eos.contains(&token) {
                    if policy.suppresses(generated - 1) {
                        continue;
                    }
                    stopped = true;
                    break;
                }
                let entry = logprob_rows.then(|| TokenLogprob {
                    token,
                    logprob: 0.0,
                    top: Vec::new(),
                });
                // The scripted ladder stands in for the device sampler, so it
                // applies the same official hold-back the real append path
                // uses. A token stop therefore never reaches the sink, and a
                // cross-step sequence needs no truncation of `out`.
                if holdback.push_into(
                    token,
                    entry,
                    &mut out,
                    logprob_rows.then_some(&mut logprob_entries),
                ) {
                    stopped = true;
                    break;
                }
                on_token(&out, &logprob_entries).map_err(|error| {
                    CutCheckpoint {
                        cache_boundary,
                        resume,
                        hit_refused: false,
                    }
                    .on_write_error(error)
                })?;
            }
            if holdback.finish_into(&mut out, logprob_rows.then_some(&mut logprob_entries)) > 0 {
                on_token(&out, &logprob_entries).map_err(|error| {
                    CutCheckpoint {
                        cache_boundary,
                        resume,
                        hit_refused: false,
                    }
                    .on_write_error(error)
                })?;
            }
            return Ok(ContractRun {
                generated: if logprob_rows { generated } else { out.len() },
                out,
                stopped,
                logprob_entries,
                cache_boundary,
                forced_steps: Vec::new(),
                resume,
                hit_refused: false,
            });
        }
        let budget = budget.max(1) as u32;
        // `sampling` is read only by the refused-hit re-plan below (`audio` and
        // `images` likewise): the handler already staged the first ladder.
        if grammar.as_ref().is_some_and(|lane| lane.complete) {
            return Ok(ContractRun {
                out: Vec::new(),
                stopped: true,
                logprob_entries: Vec::new(),
                generated: 0,
                cache_boundary: resume.prefix_len,
                forced_steps: Vec::new(),
                resume,
                hit_refused: false,
            });
        }
        let us = |t: std::time::Instant| t.elapsed().as_micros() as u64;
        // The handler stages this ladder before committing the stream header,
        // so every refusal it can raise (`ContextStage`, the page window, a
        // graph-plan error) is a typed status. A non-scripted request always
        // reaches here with it; a scripted CPU replay returned above.
        let StagedContract {
            frame: mut fr,
            mut reports,
            mut virtual_transfers,
        } = staged.ok_or_else(|| {
            anyhow::anyhow!("a contract request reached run_contract without its staged prefill")
        })?;
        // The resume the request *ran* under. A restore whose completion row is
        // not this request's endpoint is a refused hit, and the request re-plans
        // as a full prefill with `prefix_len = 0` (see the refusal branch in the
        // launch loop); the caller must use the returned value, not the admitted
        // one, for its finalizer.
        let mut resume = resume;
        // A launch that reports the package's own validation failure is retried once,
        // from the ladder's init: the failure is a device-side read of state a previous
        // process left in the arena (the VAs are fixed, so the same address comes back),
        // and the init resets the request's row, so a second pass starts clean. Without
        // it a long prompt failed on roughly one boot in four, at a chunk boundary that
        // moved every time, while every word ember staged was right.
        let mut attempt = 0usize;
        // Set when a restore's completion row is refused and the request re-plans
        // as a full prefill. Only one refusal per request is honoured: a second
        // refused restore on a miss plan has no hit left to demote.
        let mut hit_refused = false;
        let mut out: Vec<u32> = Vec::new();
        // Client token stops: `out` only receives tokens that cannot be the
        // start of a stop sequence, so no later cut has to retract a token a
        // sink already consumed. `finish` releases an unmatched suffix.
        let mut holdback = TokenHoldback::new(token_stops);
        // Every token this request sampled, including a terminal stop id that
        // the answer vector deliberately omits. Usage and Ollama's `eval_count`
        // count generated tokens, not only published text (`docs/99`).
        let mut generated = 0usize;
        let mut live_cached_credited = false;
        // The last page boundary this request's snapshot row holds. A session
        // ladder writes it at the prefill split and nowhere else; the finalizer
        // may grow an entry only to it.
        let mut cache_boundary = resume.prefix_len;
        let mut logprob_entries: Vec<TokenLogprob> = Vec::new();
        let mut last_sample: i64 = -1;
        let mut stopped = false;
        let mut forced_steps: Vec<ForcedStep> = Vec::new();
        let mut forced_at = 0usize;
        // Media requests carry an image span, and the lane kernel's
        // ImageRightContext argument is int32 where this package stages int64;
        // only the text-only graph variant passes a null span. Audio has no span.
        // The state-transfer row this attempt refused, if any. A refused hit
        // breaks the launch walk (nothing after it may run on that state) and
        // re-plans below.
        let mut refused: Option<StateTransferRefusal> = None;
        let mut launch_index = fr.launch_index();
        let mut extra_writes: Vec<ember_core::FrameWrite> = Vec::with_capacity(4);
        let trace_resume = crate::serve_log::trace_resume_enabled();
        let trace_words = crate::serve_log::trace_words_env();
        'attempts: loop {
            let mut failed = false;
            // A retry re-runs the ladder from init; do not carry forced progress
            // from a launch set the retry abandons.
            if attempt > 0 {
                forced_at = 0;
                forced_steps.clear();
            }
            'launches: for (k, report) in reports.iter().enumerate() {
                // The single-request path stages its whole ladder here, with
                // no batch boundary between rungs. A peer at the next plan
                // board must see this rank's progress, not a dead one.
                self.note_plan_progress();
                // Profiling (`EMBER_PROFILE`): one window per launch, host-side work
                // before the launch call (docs/60).
                let t_stage = std::time::Instant::now();
                let builds_before = self.graph_builds;
                let mut htod = staging::StagedCounts::default();
                let words = self.grammar.as_ref().map_or(0, |boot| boot.mask_words);
                let admission =
                    report.graph.starts_with("init") || report.graph.starts_with("restore");
                let sampling_launch = is_sampling_launch(&self.contracts, &report.graph);
                // Diagnostic forced decode: only a decode launch consumes a
                // forced token. The prefill/chunk launches run normally; the
                // first decode launch consumes forced[0], the next forced[1],
                // and so on. After the list is exhausted the ladder stops.
                let forced_launch = report.graph.starts_with("decode");
                if let Some(forced) = forced {
                    if forced_launch && forced_at >= forced.tokens.len() {
                        break;
                    }
                }
                let forced_input = if forced_launch {
                    forced.and_then(|f| f.tokens.get(forced_at).copied())
                } else {
                    None
                };
                extra_writes.clear();
                if words > 0 {
                    if let Some(lane) = grammar.as_mut() {
                        if lane.complete {
                            stopped = true;
                            break;
                        }
                        if admission {
                            extra_writes.push(crate::grammar_serve::admission_mask_write(
                                k,
                                0,
                                words,
                                lane.launch_mask(),
                            ));
                            extra_writes
                                .push(crate::grammar_serve::admission_enabled_write(k, 0, true));
                        }
                        if sampling_launch {
                            extra_writes.push(crate::grammar_serve::mask_write(
                                k,
                                0,
                                words,
                                lane.launch_mask(),
                            ));
                        }
                    } else {
                        if admission {
                            extra_writes
                                .push(super::prefill::disabled_admission_mask_write(k, 0, words));
                            extra_writes
                                .push(crate::grammar_serve::admission_enabled_write(k, 0, false));
                        }
                        if sampling_launch {
                            extra_writes
                                .push(crate::grammar_serve::disabled_mask_write(k, 0, words));
                        }
                    }
                }
                // A device-page package reads the previous sampler's token from
                // `request_pending_token`; put the forced id in that page after
                // the frame's own sentinel/staging writes so it is the last copy
                // before the launch.
                if let Some(token) = forced_input {
                    if let Some(write) = forced_pending_token_write(&self.s.plan, k, 0, token) {
                        extra_writes.push(write);
                    }
                }
                // Keep every source alive until the stream drains: asynchronous copies
                // retain their host pointers. Same-stream FIFO preserves staging order.
                self.wave_resident.invalidate();
                let base_indices = launch_index.indices(k);
                let stage_writes: Vec<&ember_core::frame::FrameWrite> = base_indices
                    .iter()
                    .map(|&i| &fr.writes[i])
                    .chain(extra_writes.iter())
                    .collect();
                let mut contract_stage = std::mem::take(&mut self.contract_stage);
                let counts = staging::stage_launch_block_pinned(
                    &mut contract_stage,
                    &stage_writes,
                    k,
                    &report.graph,
                    forced_input.map_or(last_sample, i64::from),
                    trace_resume,
                    |w| self.s.staging.staging_va(w),
                    |va, data, label| {
                        self.s
                            .cuda
                            .copy_htod_async(self.stream, va, data)
                            .with_context(|| format!("serve staging {label} at {va:#x}"))
                    },
                    || {
                        self.sync_stream_bounded("serve staging", None)
                            .context("serve staging stream")
                    },
                );
                self.contract_stage = contract_stage;
                let counts = counts?;
                htod += counts;
                if matches!(report.graph.as_str(), g if g.starts_with("init") || g.starts_with("restore") || g.starts_with("snapshot"))
                {
                    stage_state_words(&mut self.s, &report.graph, 0)?;
                }
                // `EMBER_STATE_WRITE` is a per-launch diagnostic: a word a package reads
                // per launch can be reset by the launch before it, so writing it once at
                // startup proves nothing.
                crate::session::apply_state_writes(&mut self.s)?;
                // `EMBER_TRACE_WORDS=buffer[+off],...` prints what the launch will read,
                // per launch: the state machine's arguments are written by the runtime and
                // by earlier launches, so the value at instantiation proves nothing.
                if let Some(spec) = trace_words {
                    let mut line = format!("[ words ] {:<14}", report.graph);
                    for part in spec.split(',').filter(|p| !p.trim().is_empty()) {
                        let part = part.trim();
                        let (buffer, offset) = match part.split_once('+') {
                            Some((b, o)) => (b, o.parse::<usize>().unwrap_or(0)),
                            None => (part, 0),
                        };
                        match read_i64(&self.s, buffer) {
                            Ok(base) => {
                                let _ = base;
                                // Read far enough to reach the requested word: `+off` is a
                                // byte offset, and a buffer like `page_tables` is thousands of
                                // words long - reading only eight made every `+512` look zero.
                                let depth = (offset / 8 + 1).clamp(8, 4096);
                                let words = crate::session::read_i64s(&self.s, buffer, depth).ok();
                                line.push_str(&format!(
                                    " {buffer}+{offset}={:?}",
                                    words.map(|w| w.get(offset / 8).copied().unwrap_or(0))
                                ));
                            }
                            Err(_) => line.push_str(&format!(" {buffer}+{offset}=(no buffer)")),
                        }
                    }
                    serve_err!("{line}");
                }
                let pre_stage_us = t_stage.elapsed().as_micros() as u64;
                let t_build = std::time::Instant::now();
                let lane = lane_prefill_selected(
                    self.lane_attn_available,
                    images.is_empty(),
                    &report.graph,
                );
                // M22: a lone request's decode steps come through here, not
                // through `decode_step`. The split plan is built for this
                // request's last attention position: prompt + budget bounds
                // every position the graph will attend. The launch is dense
                // (one lane, one row), so it takes the same plan as a default
                // boot's.
                let decode = (self.decode_attn.ember() && report.graph.starts_with("decode"))
                    .then(|| self.dense_lone_request(ids.len(), budget));
                let exec = self.ensure_built(&report.graph, lane, decode, None)?;
                let build_us = t_build.elapsed().as_micros() as u64;
                prof.add("graph_build", build_us);
                if sampling_launch {
                    let launch_logprobs = match (forced_input, forced) {
                        (Some(_), Some(forced)) => Some(&forced.logprobs),
                        _ => logprob_request,
                    };
                    let lanes = [RequestedLane {
                        lane: 0,
                        slot: 0,
                        generation: resume.generation,
                        sequence: None,
                        request: launch_logprobs,
                        max_tokens: if forced_input.is_some() {
                            None
                        } else {
                            logprob_request
                                .map(|_| budget.saturating_sub(generated as u32) as usize)
                        },
                    }];
                    crate::logprobs_live::stage_requests(
                        &mut self.s,
                        self.logprob_geometry.as_ref(),
                        &lanes,
                    )?;
                }
                let (engram_tokens, engram_live) =
                    if self.engram_full() && self.engram_consumes(&report.graph) {
                        let tokens = self.engram_rows_for(&report.graph)?;
                        (tokens, Self::engram_live_tokens(report, tokens))
                    } else {
                        (0, 0)
                    };
                let t_launch = std::time::Instant::now();
                // The always-on device/wall account puts a CUDA-event pair
                // around this one launch; `EMBER_PROFILE` reads the same pair.
                // A failed staging/build/engram-lookup above creates none, so
                // a request that fails cannot leak events or leave
                // `timeline_launch` armed; a CPU replay has no session and
                // takes the plain path.
                self.timeline_launch.set(None);
                let events = if self.s.session.is_some() {
                    self.arm_spec_launch_events()
                } else {
                    None
                };
                let (virtual_restore, virtual_snapshot) = virtual_transfers.resolve_for_graph(
                    &self.contracts.model.graphs,
                    &report.graph,
                    report.boundary,
                );
                if let Some((vsrc, xfer)) = virtual_restore {
                    self.enqueue_virtual_overflow_restore(vsrc, xfer)?;
                }
                // The closing event is recorded only when the launch was accepted, and
                // the result is kept so the pair is destroyed before it propagates.
                let (launched, _ticket) = match self.launch_with_engram(
                    exec,
                    &report.graph,
                    report.sequence,
                    engram_tokens,
                    engram_live,
                ) {
                    Ok(ticket) => {
                        let copy_res = match virtual_snapshot {
                            Some((vdst, xfer)) => {
                                self.enqueue_virtual_overflow_snapshot(vdst, xfer)
                            }
                            None => Ok(()),
                        };
                        match (
                            copy_res,
                            self.sync_stream_bounded("serve launch", Some((report.frame, 0))),
                        ) {
                            (Ok(()), Ok(())) => (Ok(()), ticket),
                            (Err(error), _) | (_, Err(error)) => (Err(error), ticket),
                        }
                    }
                    Err(error) => (Err(error), None),
                };
                self.timeline_launch.set(None);
                let exec_sync_us = us(t_launch);
                let events_ok = self.timeline_events_ok.get();
                let gpu_us = match (&events, launched.is_ok(), events_ok) {
                    (Some((begin, end)), true, true) => end
                        .elapsed_since(begin)
                        .map(|ns| (ns / 1_000) as f64)
                        .unwrap_or(-1.0),
                    _ => -1.0,
                };
                let is_prefill = report.prompt_end > report.prompt_start;
                if let Some((begin, end)) = events {
                    if launched.is_ok() && events_ok {
                        if let Some((device_us, wait_us)) = self.read_device_window(&begin, &end) {
                            let wall_us = pre_stage_us
                                .saturating_add(build_us)
                                .saturating_add(exec_sync_us);
                            self.record_round_perf(
                                1,
                                if is_prefill {
                                    Shape::Prefill
                                } else {
                                    Shape::Dense
                                },
                                wall_us,
                                device_us,
                                wait_us,
                            );
                        }
                        if let Some(prev) = self.retired_timeline_end.replace(end) {
                            self.retire_event(prev);
                        }
                        self.retire_event(begin);
                    } else {
                        // The end event was never recorded (a refused launch)
                        // or one of the pair was lost: the next launch must not
                        // measure a gap from an unobserved graph.
                        self.retired_timeline_end = None;
                    }
                }
                self.finish_engram_after(launched)?;
                if report.prompt_end > report.prompt_start {
                    self.metrics.phase.live_tokens().record_prefill(
                        report.prompt_end.saturating_sub(report.prompt_start) as u64,
                    );
                }
                if !live_cached_credited
                    && report.sample
                    && resume.prefix_len > 0
                    && !report.graph.starts_with("decode")
                {
                    live_cached_credited = true;
                    self.metrics
                        .phase
                        .live_tokens()
                        .record_cached_prompt(resume.prefix_len as u64);
                }
                if let Some(log) = self.step_log.as_mut() {
                    if report.prompt_end > report.prompt_start {
                        log.record_contract_prefill(
                            &report.graph,
                            report.prompt_start,
                            report.prompt_end,
                            us(t_stage),
                            exec_sync_us,
                        );
                    }
                }
                if sampling_launch {
                    self.dump_logits()?;
                }
                let t_read = std::time::Instant::now();
                let mut dtoh_calls = 0u32;
                // ABI-4 word 5 is status. Word 1 is the submission sequence;
                // treating a sequence of 3 as a device failure retried good requests.
                //
                // The row is read from the frame this launch staged
                // (`Report::frame`): the live `frame_index` word is mutable and a
                // later launch may already have advanced it, which would read a
                // different frame's row.
                let transfer =
                    state_transfer_facts(&self.contracts.model.graphs, report, &resume, generated);
                let allow_recovery = std::cell::Cell::new(self.stream != 0);
                let read = || {
                    crate::session::readback::read_record_header_on_stream_or_ahead(
                        &self.s,
                        report.frame,
                        0,
                        self.rank,
                        self.stream,
                        &allow_recovery,
                        None,
                    )
                };
                // A state row this request would refuse, or one whose header
                // does not decode, is copied again before the status and the
                // refusal below read it.
                let header = match transfer {
                    Some((kind, facts)) => {
                        settle_state_transfer_row(kind, &resume, facts, read(), read)
                    }
                    None => read(),
                };
                let record_status = header.as_ref().map_or(0, |r| r.status);
                if record_status == 3 {
                    failed = true;
                }
                dtoh_calls += 1;
                // A state transfer publishes the request row's own facts: this
                // request's generation and submission sequence, the endpoint it
                // consumed to, and the `-1` sentinel for the sampled id. The
                // official runtime validates every init/restore/snapshot row this
                // way (`helios/src/scheduler.rs:2381-2397`); Ember checked only
                // `status == 3`, so a restore row left at another endpoint with
                // status 2 passed and the suffix then prefilled at the wrong
                // position (#402 row 27). A refused restore is a refused hit, not
                // a failed request: the request re-plans as a full prefill over
                // its own window (see the `refused` branch after this loop). Any
                // other refused state launch ends the request here - nothing after
                // the launch may run on a state row that is not this request's.
                if let Some((kind, facts)) = transfer {
                    let row = match &header {
                        Ok(row) => row,
                        Err(e) => {
                            return Err(anyhow::anyhow!(
                                "the {} completion row could not be read: {e:#}",
                                report.graph
                            ))
                        }
                    };
                    let refusal = state_transfer_refusal(kind, &resume, row, facts);
                    if let Some(refusal) = refusal {
                        // A static-slice boot owns the request's whole page
                        // window outright. A pooled boot hands this request only
                        // its suffix lease, and the page list the handler staged
                        // begins with the entry's own ids, so a pooled boot is the
                        // one case that cannot take the window over.
                        let action = transfer_refusal_action(kind, self.kv_pool.is_none());
                        // The entry whose state row answered with the wrong facts
                        // must not be restored again: the next turn is a miss even
                        // when this request ends.
                        if kind == crate::contract_stage::kind::RESTORE && resume.prefix_len > 0 {
                            self.metrics.prefix_refused_restores += 1;
                            self.invalidate_prefix_entry(
                                resume.prefix_slot,
                                "refused restore completion record",
                            );
                        }
                        match action {
                            TransferRefusal::Refill => {
                                serve_err!(
                                    "[  warn  ] Prefix.  refused a restore hit: {refusal}; \
                                     re-planning the request as a full prefill"
                                );
                                refused = Some(refusal);
                            }
                            TransferRefusal::End => {
                                return Err(anyhow::Error::new(StateTransferRefused {
                                    graph: report.graph.clone(),
                                    refusal,
                                }));
                            }
                        }
                        break 'launches;
                    }
                }
                let mut publication: Option<LanePublication> = None;
                if failed && out.is_empty() && logprob_request.is_some() {
                    // Leave the retry seam to re-run the ladder; decoding a
                    // failed record would turn the retry into a 500.
                    break;
                }
                // `sampling_launch` classifies the graph's kind, which is true
                // for every prefill bucket; it also drives grammar/logprob row
                // staging. Publication is narrower: only the planner's
                // `report.sample` says this launch wrote a row. An intermediate
                // chunk of a chunked prefill is kind `prefill` but does not
                // sample, and reading its slot there publishes the previous
                // occupant's pending word.
                let toks = if let (true, Some(input_token)) = (report.sample, forced_input) {
                    let forced = forced.expect("forced_input implies a forced plan");
                    let geometry = self.logprob_geometry.as_ref().ok_or_else(|| {
                        LogprobHttpError::internal(
                            "validated forced-decode request lost its package geometry",
                        )
                    })?;
                    let lanes = [RequestedLane {
                        lane: 0,
                        slot: 0,
                        generation: resume.generation,
                        sequence: Some(report.sequence),
                        request: Some(&forced.logprobs),
                        max_tokens: None,
                    }];
                    let mut publications = crate::logprobs_live::read_launch(
                        &self.s,
                        geometry,
                        signed_vocabulary(&self.contracts)?,
                        &[],
                        Some(report.frame),
                        &lanes,
                    )?;
                    let publication = publications.pop().ok_or_else(|| {
                        LogprobHttpError::invalid_output("forced step published no completion row")
                    })?;
                    if publication.recorded.len() != 1 || publication.entries.len() != 1 {
                        return Err(LogprobHttpError::invalid_output(format!(
                            "forced step published {} token(s); forced mode requires one token \
                             per decode launch",
                            publication.recorded.len()
                        ))
                        .into());
                    }
                    forced_steps.push(ForcedStep {
                        step: forced_at,
                        input_token,
                        token: publication.entries[0].clone(),
                    });
                    Vec::new()
                } else if report.sample && logprob_request.is_some() {
                    let geometry = self.logprob_geometry.as_ref().ok_or_else(|| {
                        LogprobHttpError::internal(
                            "validated logprob request lost its package geometry",
                        )
                    })?;
                    let lanes = [RequestedLane {
                        lane: 0,
                        slot: 0,
                        generation: resume.generation,
                        sequence: Some(report.sequence),
                        request: logprob_request,
                        max_tokens: logprob_request
                            .map(|_| budget.saturating_sub(generated as u32) as usize),
                    }];
                    let mut publications = crate::logprobs_live::read_launch(
                        &self.s,
                        geometry,
                        signed_vocabulary(&self.contracts)?,
                        &self.eos,
                        Some(report.frame),
                        &lanes,
                    )?;
                    publication = publications.pop();
                    publication
                        .as_ref()
                        .map(|p| p.recorded.clone())
                        .unwrap_or_default()
                } else if report.sample {
                    // Only a sampling launch publishes. The single path reads
                    // the frame it staged and accepts the row only for this
                    // request's generation; a reused slot's previous row is not
                    // this request's answer.
                    let strict_step = report.graph.starts_with("decode")
                        || report.graph.starts_with("speculative");
                    let publication = if strict_step {
                        crate::session::read_record_publication_at(
                            &self.s,
                            report.frame,
                            0,
                            resume.generation,
                            report.sequence,
                        )
                    } else {
                        crate::session::read_prefill_publication_at(
                            &self.s,
                            report.frame,
                            0,
                            resume.generation,
                        )
                    };
                    let record = publication
                        .ok()
                        .flatten()
                        .map(|(tokens, generation, _status, _sequence)| (tokens, generation));
                    let pending = crate::session::read_pending(&self.s, 0);
                    sampled_prefill_tokens(
                        record,
                        resume.generation,
                        pending,
                        report.sample,
                        report.pending_input,
                    )
                } else {
                    Vec::new()
                };
                dtoh_calls += 1;
                let mut read_us = us(t_read);
                if super::trace_ladder_enabled() {
                    serve_err!("[ tok ] {toks:?} eos={:?}", self.eos);
                }
                if let Some(input) = forced_input {
                    // The step consumed the forced id; the model's own sample
                    // is only the top-k row, not the next input. Advance the
                    // forced cursor and skip answer/stop/grammar handling.
                    forced_at += 1;
                    generated += 1;
                    self.metrics.phase.live_tokens().record_decode(1);
                    last_sample = i64::from(input);
                    continue;
                }
                // The package's own stop id ends the answer: it is a control token, not
                // text, so it is neither added to the answer nor streamed - rendering it
                // is what put `<|im_end|>` at the end of every reply.
                let t_sink = std::time::Instant::now();
                let before = out.len();
                let gen_before = generated;
                let (hit_stop, sampled, terminal_counted) = if let Some(publication) = publication {
                    if publication.entries.len() != publication.tokens.len() {
                        return Err(LogprobHttpError::invalid_output(
                            "published token and logprob prefix lengths differ",
                        )
                        .into());
                    }
                    let terminal = publication.stopped;
                    let mut consumed = 0usize;
                    let mut matched_stop = false;
                    for (token, entry) in publication.tokens.into_iter().zip(publication.entries) {
                        consumed += 1;
                        if holdback.push_into(
                            token,
                            Some(entry),
                            &mut out,
                            Some(&mut logprob_entries),
                        ) {
                            matched_stop = true;
                            break;
                        }
                    }
                    let terminal_before = generated + consumed;
                    let suppressed = terminal && policy.suppresses(terminal_before);
                    // A stop id in the record is a generated token that the
                    // publication deliberately omits from `tokens`.
                    (
                        matched_stop || (terminal && !suppressed),
                        consumed + usize::from(terminal),
                        terminal && !matched_stop,
                    )
                } else {
                    let (hit, sampled, suppressed) = extend_answer_with(
                        &mut out,
                        &toks,
                        &self.eos,
                        &mut holdback,
                        policy,
                        generated,
                    );
                    (hit, sampled, hit || suppressed > 0)
                };
                // One dense single-request round. Its launch's device sample
                // was recorded at the drain above and attaches here by
                // reference; no per-token clock or event is added.
                if report.graph.starts_with("decode") {
                    self.note_round_journal_dense_single(request_id, resume.generation, sampled);
                }
                generated += sampled;
                if out.len() != before {
                    if logprob_request.is_some() && logprob_entries.len() != out.len() {
                        return Err(LogprobHttpError::invalid_output(
                            "a non-sampling launch published a token without a logprob row",
                        )
                        .into());
                    }
                    on_token(&out, &logprob_entries).map_err(|error| {
                        CutCheckpoint {
                            cache_boundary,
                            resume,
                            hit_refused,
                        }
                        .on_write_error(error)
                    })?;
                }
                let sink_us = us(t_sink);
                if hit_stop {
                    stopped = true;
                }
                if let Some(lane) = grammar.as_mut() {
                    let mut consumed = out[before..].to_vec();
                    if hit_stop {
                        if let Some(eos) = toks.iter().find(|token| self.eos.contains(token)) {
                            consumed.push(*eos);
                        }
                    }
                    if !consumed.is_empty() {
                        lane.advance(&consumed).map_err(anyhow::Error::new)?;
                    }
                    if lane.complete {
                        stopped = true;
                    }
                }
                let t_read = std::time::Instant::now();
                if report.sample {
                    last_sample = read_pending(&self.s, 0);
                    dtoh_calls += 1;
                }
                read_us += us(t_read);
                // The measured one-lane policy needs a dense sample from the
                // same runner that serves a dense request. Time the whole step
                // (staging, launch, record and pending read, sink), exactly as
                // the speculative round is timed; `decodeN` launches only. A
                // step that built its graph is a one-time capture, not a rate.
                if self.is_leader()
                    && self.mtp_catalog.is_some()
                    && report.graph.starts_with("decode")
                    && dense_calibration
                {
                    let kind = crate::mtp_serve::RoundKind::from_builds(
                        self.graph_builds.saturating_sub(builds_before),
                    );
                    self.mtp_costs.observe_dense(1, us(t_stage), kind);
                    self.record_mtp_calibration();
                }
                // A sampling launch under a grammar that published no token is
                // grammar completion (the sampler's all-`-inf` fail-closed
                // return), not token 0 and not a reason to keep decoding. A
                // launch that consumes `request_pending_token` as its input has
                // no staged sentinel to observe, so its verdict comes from the
                // completion record/status instead: an empty token vector with
                // a non-terminal status is the fail-closed return. The page
                // still holds the consumed input and must not be mistaken for a
                // publication.
                let pending_buffer = self
                    .s
                    .plan
                    .buffers
                    .iter()
                    .any(|b| b.name == "request_pending_token");
                let no_publication = if report.pending_input {
                    pending_input_published_nothing(report.sample, &toks, record_status, hit_stop)
                } else {
                    grammar_completed_without_token(report.sample, last_sample, grammar.is_some())
                        || (report.sample && last_sample == -1 && pending_buffer)
                };
                if no_publication {
                    if let Some(lane) = grammar.as_mut() {
                        lane.complete = true;
                    }
                    if grammar.is_some() {
                        stopped = true;
                    } else {
                        anyhow::bail!(SamplingNoPublication::prefill(&report.graph, 0));
                    }
                }
                // The record's token vector does not carry the token that ends the answer -
                // the runtime treats it as finished rather than as content - so the pending
                // slot is the other place it appears. Without this the answer continued past
                // its own end marker into a made-up next turn ("...today? Human: ...").
                // Only a launch that actually samples publishes that slot: init, restore,
                // snapshot, vision and intermediate prefill chunks leave the previous
                // request's token in place. Using `report.sample` (rather than "the answer
                // already has text") is what lets a legitimate first-token stop end with
                // empty text while a stale stop from the previous request cannot stop this
                // one before it has sampled.
                // A graph that consumes the pending page holds its *input*
                // there; that token is not this launch's publication and must
                // not end the answer. The batch readback returns -1 for the
                // same mode (`decode_readback`).
                if !report.pending_input
                    && pending_is_terminal(report.sample, last_sample, &self.eos, token_stops)
                {
                    let before_terminal = if terminal_counted {
                        generated.saturating_sub(1)
                    } else {
                        // The terminal id exists only in the pending slot, not in
                        // the record vector: it was sampled and must be counted.
                        generated += 1;
                        generated.saturating_sub(1)
                    };
                    if !policy.suppresses(before_terminal) {
                        stopped = true;
                    }
                }
                self.metrics
                    .phase
                    .live_tokens()
                    .record_decode(generated.saturating_sub(gen_before) as u64);
                if super::trace_ladder_enabled() {
                    serve_out!(
                    "[    OK    ] Serve.  launch {}/{} {:<16} out={} pending={last_sample} rec={:?}",
                    k + 1,
                    reports.len(),
                    report.graph,
                    out.len(),
                    read_record_full(&self.s, 0).map(|r| (r.0, r.1, r.2, r.3, r.5))
                );
                }
                // Only build the record when the profile is on: a disabled profile
                // must not allocate a String per decoded token on the default path.
                if prof.enabled() {
                    prof.push_launch(crate::profile::LaunchRec {
                        graph: report.graph.clone(),
                        pre_us: pre_stage_us + build_us,
                        htod_calls: htod.calls(),
                        htod_bytes: htod.bytes(),
                        exec_sync_us,
                        gpu_us,
                        read_us,
                        dtoh_calls,
                        sink_us,
                    });
                }
                // `EMBER_PROFILE_STEPS`: the single-lane ladder is one launch per
                // token, so its per-launch split is already a step timeline. The
                // launch and its drain are one measurement here (`exec_sync_us`).
                if report.graph.starts_with("decode") {
                    if let Some(log) = self.step_log.as_mut() {
                        log.record(
                            &crate::profile::StepRec {
                                step: 0,
                                lanes: 1,
                                plan_us: 0,
                                stage_us: pre_stage_us,
                                build_us,
                                launch_us: exec_sync_us,
                                sync_us: 0,
                                read_us,
                                commit_us: 0,
                                total_us: 0,
                                ..crate::profile::StepRec::default()
                            }
                            .close(),
                        );
                    }
                }
                // The ladder already carries one launch per token of the budget, so the
                // budget is what ends the loop. The record's sixth word is not a finish
                // flag: on the reference package it reads 1 after a prefill and 3 after a
                // snapshot, so breaking on it answered with a single token.
                if let Some(boundary) = report.boundary {
                    cache_boundary = cache_boundary.max(boundary);
                }
                if stopped || generated >= budget as usize {
                    break;
                }
            }
            // A refused restore hit: the entry is already invalidated, and the
            // request's window is its own (`restore_destination` sized it for the
            // whole prompt), so plan the same request again without the prefix.
            // Nothing has been published yet - a restore is the ladder's first
            // launch - so no token, sink write or boundary survives the re-plan.
            if let Some(refusal) = refused.take() {
                serve_err!(
                    "[  warn  ] Prefix.  full prefill after a refused restore record \
                     ({refusal}); the refused entry will not be restored again"
                );
                hit_refused = true;
                // The Anthropic stream sends `message_start` on its first
                // delta, after this decision: the admitted count was not a
                // restore, so the run caches nothing. The final `message_delta`
                // already uses the returned resume.
                if let Some(cached) = messages_cached {
                    cached.store(0, std::sync::atomic::Ordering::Relaxed);
                }
                // Keep the admitted `prefix_slot`: `prefix_len = 0` is the miss
                // signal, while every abandon/refused finalizer needs the slot
                // to release the source read lease. A `-1` here leaked the pin
                // (and the PX2 ticket) on any later failure of the replacement
                // prefill.
                resume = crate::contract_stage::Resume {
                    prefix_len: 0,
                    ..resume
                };
                let replan_exact_end =
                    self.keeps_exact_end(exact_end_ok, shared_head, session_boundary, 0);
                let replan_cold_shared = self.is_cold_shared_head(shared_head, session_boundary, 0);
                let StagedContract {
                    frame: replanned,
                    reports: replanned_reports,
                    virtual_transfers: replanned_transfers,
                } = self.stage_contract_prefill(
                    ids,
                    i64::from(budget),
                    sampling,
                    images,
                    audio,
                    // A refused hit is a text-only request (a media or audio
                    // request never takes a prefix), and a pooled boot does not
                    // demote: the entry's ids are its lease. Stage the same "no
                    // feature slot / no pooled window" values the single path
                    // stages for a text miss.
                    -1,
                    &resume,
                    &[],
                    prof,
                    session_boundary,
                    replan_exact_end,
                    replan_cold_shared,
                    test,
                )?;
                fr = replanned;
                launch_index = fr.launch_index();
                reports = replanned_reports;
                virtual_transfers = replanned_transfers;
                attempt = 0;
                out.clear();
                generated = 0;
                cache_boundary = 0;
                logprob_entries.clear();
                last_sample = -1;
                stopped = false;
                forced_at = 0;
                forced_steps.clear();
                continue 'attempts;
            }
            if failed && out.is_empty() && attempt < 2 {
                serve_err!(
                    "[  warn  ] Request. retrying once: a launch reported the package's own \
                 validation failure (status 3) before any token"
                );
                attempt += 1;
                out.clear();
                generated = 0;
                holdback = TokenHoldback::new(token_stops);
                // An abandoned attempt may have executed a later snapshot;
                // its boundary is not this attempt's state row.
                cache_boundary = resume.prefix_len;
                logprob_entries.clear();
                last_sample = -1;
                stopped = false;
                continue 'attempts;
            }
            break 'attempts;
        }
        // A held suffix that never completed a client stop is content. Release
        // it before the caller renders the buffered body and before the final
        // SSE flush, keeping `out` and the logprob rows append-only and aligned.
        let rows = logprob_request.is_some().then_some(&mut logprob_entries);
        if holdback.finish_into(&mut out, rows) > 0 {
            on_token(&out, &logprob_entries).map_err(|error| {
                CutCheckpoint {
                    cache_boundary,
                    resume,
                    hit_refused,
                }
                .on_write_error(error)
            })?;
        }
        if let Some(forced) = forced {
            if forced_at != forced.tokens.len() {
                return Err(LogprobHttpError::invalid_output(format!(
                    "forced decode consumed {forced_at} of {} token(s); the ladder ended first",
                    forced.tokens.len()
                ))
                .into());
            }
        }
        Ok(ContractRun {
            out,
            stopped,
            logprob_entries,
            generated,
            cache_boundary,
            forced_steps,
            resume,
            hit_refused,
        })
    }
}

/// One dense request's result.
///
/// `resume` is the resume the request actually ran under: a refused restore hit
/// starts as a hit and finishes as a full prefill, so the caller's finalizer
/// must use this value and not the admitted one. `hit_refused` says the hit's
/// ticket closed as a release rather than as a hit or a miss: a hit ticket may
/// only be reported as a hit (`prefix_hook` I4), and the full prefill that
/// replaced it still offers its own store (docs/405 §1.4).
pub(crate) struct ContractRun {
    pub(crate) out: Vec<u32>,
    pub(crate) stopped: bool,
    pub(crate) logprob_entries: Vec<TokenLogprob>,
    pub(crate) generated: usize,
    pub(crate) cache_boundary: usize,
    pub(crate) forced_steps: Vec<ForcedStep>,
    pub(crate) resume: crate::contract_stage::Resume,
    pub(crate) hit_refused: bool,
}
/// The packed-token positions one consuming graph's `_hash` node writes.
///
/// The signed token buffer's capacity is the authority. A graph that binds no
/// `PACKED_TOKEN` input falls back to the extent its captured kind declares.
/// A `decodeN` graph hashes its launched width: the DSV41 dense decoders take
/// their token from `request_pending_token`, so a padded cover launch
/// (`decode16` with five live lanes) writes a 16-position grid, not five. A
/// speculative graph hashes its packed target-row capacity, which its name
/// declares (`packed-speculative{B}x{W}-drafts{D}-tokens{P}` and split
/// `packed-verify{B}x{W}-drafts{D}-tokens{P}` write `P` rows; phase-1
/// `packed-proposal*` runs no target Engram layers); the serial and
/// packed-wave launch paths take the same `plan.named.graph.packed`. Every
/// other consuming kind must declare the packed input; guessing another
/// capacity would read ids the graph never wrote.
pub(crate) fn engram_tokens_for(
    contracts: &crate::contract_stage::PackageContracts,
    plan: &ember_core::LoadPlan,
    graph: &str,
) -> Result<usize> {
    let contract = contracts
        .model
        .graphs
        .iter()
        .find(|candidate| candidate.name == graph)
        .ok_or_else(|| anyhow::anyhow!("Engram delivery has no contract for graph {graph}"))?;
    ember_core::stage_contract::packed_token_capacity(contract, plan)
        .or_else(|| {
            if contract.kind != crate::contract_stage::kind::SPECULATIVE {
                return None;
            }
            let logical = ember_core::strip_logical_decode_graph_prefix(graph);
            ember_core::mtp::SpecGraph::from_any_name(logical).and_then(|(phase, spec)| {
                matches!(phase, None | Some(ember_core::mtp::SplitPhase::Verify))
                    .then(|| u64::try_from(spec.packed).ok())
                    .flatten()
            })
        })
        .or_else(|| {
            let logical = ember_core::strip_logical_decode_graph_prefix(graph);
            crate::decode_batch::graph_width(logical).map(u64::from)
        })
        .and_then(|rows| usize::try_from(rows).ok())
        .filter(|rows| *rows > 0)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "graph {graph} declares no PACKED_TOKEN contract input and is not a decodeN \
                 graph; Engram full cannot know how many positions its hash node writes"
            )
        })
}

/// Run the fallible host window between a prefill graph launch and its sync.
///
/// `ensure_next` builds the next rung while the current launch runs. If it
/// fails, the launch is still in flight: drain the serving stream and finish
/// the Engram delivery's ticket before returning, so an abandoned graph cannot
/// write into pages a later admission reuses and the ticket FIFO stays in step
/// with the launches. The original error survives a failed best-effort drain or
/// finish; on the success path both run even if the drain fails, so the ticket
/// is never left armed.
pub(crate) fn run_prefill_tail<C>(
    ctx: &mut C,
    ensure_next: impl FnOnce(&mut C) -> Result<()>,
    mut drain: impl FnMut(&mut C) -> Result<()>,
    mut finish: impl FnMut(&mut C) -> Result<()>,
) -> Result<()> {
    match ensure_next(ctx) {
        Ok(()) => {
            let drained = drain(ctx);
            let finished = finish(ctx);
            drained?;
            finished
        }
        Err(error) => {
            if let Err(drain_error) = drain(ctx) {
                serve_err!("[ prefill ] stream drain after a window error failed: {drain_error:#}");
            }
            if let Err(finish_error) = finish(ctx) {
                serve_err!(
                    "[ prefill ] Engram finish after a window error failed: {finish_error:#}"
                );
            }
            Err(error)
        }
    }
}
