//! `finish_lane`/`reply`, the completion group run and the scripted prefill ladder; moved out of `serve.rs` unchanged (wave 0).
use super::*;
use crate::serve_log::FrameFacts;
impl Serving {
    /// Render and release one completed lane while its siblings keep decoding.
    ///
    /// Every exit inside `finish_lane_inner` returns through this wrapper, so a
    /// failure, cancellation or skipped finalizer still clears the lane's owned
    /// KV pages before its lease is dropped. Keeping the release outside the
    /// inner body is what makes a new early return unable to bypass it.
    /// End a completed lane, unless it still carries a rank-local fact the
    /// step plan has not applied.
    ///
    /// A held lane is **not** finished, answered or freed here: it is returned
    /// (and the caller keeps it in the live set) until the plan that carries
    /// the fact releases or retires it. The sink would suppress its bytes
    /// anyway; this guard is what keeps its pages, ticket and socket alive so
    /// the plan can still see the lane and every rank can answer the same
    /// terminal frame.
    #[must_use = "a lane holding a rank-local world fact must stay live until its step plan"]
    pub(crate) fn finish_lane(
        &mut self,
        mut lane: Live,
        first_error: &mut Option<anyhow::Error>,
    ) -> Option<Live> {
        // A successor staged for this lane has no boundary left to launch it.
        self.fence_staged_successor(&lane);
        // A round queued behind the one that ended this lane reads the lane's
        // pages. It is waited out and dropped before they are released. A held
        // lane keeps it: the step its peers commit that round in still runs
        // on this rank, and drops it there.
        if !lane.holds_world_fact()
            && self.spec_queue.round.as_ref().is_some_and(|queued| {
                queued.slots == [usize::try_from(lane.slot).unwrap_or(usize::MAX)]
            })
        {
            self.discard_queued_round("lane_ended");
        }
        if lane.holds_world_fact() {
            return Some(lane);
        }
        self.finish_lane_inner(&mut lane, first_error);
        // After the finalizer: a deferred publication or the final reply can
        // be the first place a disconnect is observed, and retirement flags
        // are set by the same pass. The event keys to the last committed
        // round's own (generation, sequence), never to a dense step count.
        self.note_ledger_lane_end(&lane);
        self.release_lane_pages(&mut lane);
        None
    }

    /// Fence the successor launch a lane that is about to leave the wave still
    /// names.
    ///
    /// The armed Engram ticket is at the delivery FIFO head and the queued
    /// H2D copies still read the lane's input planes, so a lane that is
    /// answered, held for its plan or retired must drop the staged successor
    /// before its pages can return. A held lane never reaches the launch that
    /// would consume it.
    fn fence_staged_successor(&mut self, lane: &Live) {
        if self
            .spec_staged
            .as_ref()
            .is_some_and(|staged| staged.covers(lane))
        {
            self.abandon_prepared_successor();
        }
    }

    /// Whether a lane-local failure must wait for the next step plan on a
    /// multi-rank world.
    ///
    /// The plan is the only rank-independent answer for a failed lane: its
    /// next report names the lane `lost`, `RetireReason::Lost` replaces the
    /// cause with the shared `lane_retired` terminal on every holder (the
    /// faulting rank included), and `RetireReason::Failed` keeps each rank's
    /// own deterministic code when every rank lost it. Answering the local
    /// failure before that plan writes this rank's status (the card's packed
    /// width fault is a generic `internal_error`) while the surviving ranks
    /// write `lane_retired`, and the world front aborts on the difference.
    ///
    /// A single-rank boot answers immediately, exactly as before: there is no
    /// peer to disagree with. A client-gone lane is not this case (`finish_done_lane`
    /// holds it for its own reason); it has no answer to compare.
    pub(crate) fn lane_failure_waits_for_plan(&self, lane: &Live) -> bool {
        !lane.gone
            && lane.failure.is_some()
            && !lane.holds_world_fact()
            && self.world
            && self.rank_world().is_some_and(|world| world.degree() > 1)
    }

    /// Finish a lane a decode step returned as done, unless its client left
    /// or its lane-local failure must wait for the next step plan.
    ///
    /// A `ClientGone` observed on one rank is a world fact only when the next
    /// step plan names it. Reaping the lane here removed its slot from this
    /// rank's report, so the plan could only say `Lost`: the peers answered
    /// with the typed `lane_retired` frame while this rank's socket ended
    /// silently, and the world front compared that as a divergence. Holding
    /// the lane lets the next plan retire it as `RetireReason::Client` on
    /// every rank; no launch names it in between (`done`). Under a pending
    /// window plan the next plan predates the hang-up, so the lane is not
    /// done and keeps launching with its peers until the plan after it
    /// ([`Self::hold_window_hangup`]).
    ///
    /// A lane-local failure on a multi-rank world waits for the same reason
    /// ([`Self::lane_failure_waits_for_plan`]): the plan names the one
    /// terminal every rank writes. The caller must keep it out of the
    /// boundary's remaining decode steps; [`Self::settle_decoded_lanes`]
    /// parks it in the joining set.
    #[must_use = "a client-gone or failed lane waits for the step plan that retires it on every rank"]
    pub(crate) fn finish_done_lane(
        &mut self,
        lane: Live,
        first_error: &mut Option<anyhow::Error>,
    ) -> Option<Live> {
        if lane.gone || self.lane_failure_waits_for_plan(&lane) {
            return Some(lane);
        }
        self.finish_lane(lane, first_error)
    }

    /// Route the lanes a decode step returned as finished.
    ///
    /// A lane-local failure on a multi-rank world is not answered here: the
    /// next step plan is the only rank-independent answer. The lane is parked
    /// in `joining`, which no remaining decode step of this boundary launches
    /// and which the next boundary reports; a wave abort answers it too,
    /// because `decode_or_abandon` folds `joining` into its lane list. The
    /// plan then names `RetireReason::Lost` (the shared terminal replaces the
    /// cause on every holder, the faulting rank included) or
    /// `RetireReason::Failed` (every rank lost it; each keeps its own typed
    /// code).
    pub(crate) fn settle_decoded_lanes(
        &mut self,
        done: Vec<Live>,
        lives: &mut Vec<Live>,
        joining: &mut Vec<Live>,
        first_error: &mut Option<anyhow::Error>,
    ) {
        for lane in done {
            if self.lane_failure_waits_for_plan(&lane) {
                // It leaves the launch set like a finished lane: a prepared
                // successor naming it cannot run. The queued round stays for
                // the boundary plan that retires the lane on every rank (the
                // same hold a world fact takes in `finish_lane`).
                self.fence_staged_successor(&lane);
                joining.push(lane);
            } else if let Some(held) = self.finish_done_lane(lane, first_error) {
                lives.push(held);
            }
        }
    }

    /// Answer a lane that ended on its typed terminal error after its SSE 200
    /// was already committed.
    ///
    /// The 200 is the answer: content deltas and one typed terminal frame
    /// travel inside it, and a client sees the status before any event. Such a
    /// lane still owes one `[ request ]` record and the per-request
    /// histograms, and - when the request asked for it - the `usage` block the
    /// success tail would have carried. A lane that never committed its SSE 200
    /// is answered by the error seam alone (an error status is counted in
    /// `ember_errors_total`, not as an answer), and a completion-choice lane's
    /// group socket owns the one answer, so neither records here. `started` is
    /// any status line, so the gate also requires the SSE framing: a lane that
    /// already carries a JSON error is not a committed stream.
    ///
    /// The usage chunk and the terminal frame are one publication
    /// ([`note_streaming_lane_failure_with_usage`]): the sink writes the usage
    /// bytes inside its exactly-once terminal branch, so a client that takes
    /// the last `usage` it saw cannot miss it and no byte follows the terminal.
    /// Capture a failed native tool turn: its request body and the raw visible
    /// completion, for replay. Bounded and independent of the general capture
    /// cap; a parse failure is the turn a replay is most needed for.
    pub(crate) fn capture_native_failure(
        &self,
        req: &serde_json::Value,
        out: &[u32],
        model: &str,
        max_tokens: u64,
        error_class: &str,
        request_id: &str,
        session: Option<&str>,
        frame_outcome: &str,
    ) -> Option<String> {
        let capture = self.capture.as_ref()?;
        let raw = self.tokenizer.decode_visible(out).unwrap_or_default();
        capture.capture_failure(
            model,
            req,
            max_tokens,
            &raw,
            error_class,
            request_id,
            session,
            Some(frame_outcome),
        )
    }

    /// Keep the raw completion for a native tool terminal error: a forced
    /// `tool_choice` the output did not satisfy, or a malformed frame naming a
    /// declared tool. Called at every seam that can surface one, so the bundle
    /// exists even when the error arrives from the streaming sink rather than
    /// the reply builder.
    pub(crate) fn capture_native_terminal(
        &self,
        req: &serde_json::Value,
        out: &[u32],
        max_tokens: u64,
        err: &anyhow::Error,
        request_id: &str,
        session: Option<&str>,
    ) {
        if err.downcast_ref::<NativeToolRefusal>().is_some() {
            self.capture_native_error(
                req,
                out,
                &self.model_id,
                max_tokens,
                err,
                request_id,
                session,
            );
        }
    }

    /// A native terminal's bundle: the refusal's own visible completion when
    /// it carries one, else the lane's token vector. The seam that refuses a
    /// fed frame has the text but not the tokens.
    fn capture_native_error(
        &self,
        req: &serde_json::Value,
        out: &[u32],
        model: &str,
        max_tokens: u64,
        err: &anyhow::Error,
        request_id: &str,
        session: Option<&str>,
    ) -> Option<String> {
        let capture = self.capture.as_ref()?;
        let raw = err
            .downcast_ref::<NativeToolRefusal>()
            .and_then(|refusal| refusal.raw_completion.as_deref())
            .map(str::to_owned)
            .unwrap_or_else(|| self.tokenizer.decode_visible(out).unwrap_or_default());
        capture.capture_failure(
            model,
            req,
            max_tokens,
            &raw,
            "native_tool_parse",
            request_id,
            session,
            Some("error"),
        )
    }

    pub(crate) fn answer_failed_lane(&mut self, lane: &mut Live, err: &anyhow::Error) {
        // The round the lane last committed reaches the client before its
        // terminal, as it does when publication is inline.
        if let Err(e) = self.settle_owed_publication(lane) {
            crate::serve_log::err(format_args!(
                "[  warn  ] lane {}: its deferred publication failed before its failure \
                 answer: {e:#}",
                lane.slot
            ));
        }
        let answered = lane.streaming
            && !lane.gone
            && lane.completion.is_none()
            && lane.sink.started()
            && lane.sink.is_sse();
        // A native tool terminal is a forced choice the output did not
        // satisfy or a malformed frame naming a declared tool. It leaves a
        // replay bundle with the raw completion; every other terminal error
        // keeps the generic class. The client got the typed error frame and
        // no body, so the frame outcome is `error`.
        let native_class = err
            .downcast_ref::<NativeToolRefusal>()
            .map(NativeToolRefusal::error_class);
        let mut facts = FrameFacts::default();
        let bundle = if native_class.is_some() {
            facts.frame_outcome = Some("error");
            self.capture_native_error(
                &lane.req,
                &lane.out,
                &lane.chunk.model,
                u64::from(lane.budget),
                err,
                lane.chunk.id.as_str(),
                lane.session.as_deref(),
            )
        } else {
            None
        };
        facts.failure_bundle = bundle.as_deref();
        let usage = if answered {
            self.failed_lane_usage_frame(lane)
        } else {
            None
        };
        note_streaming_lane_failure_with_usage(
            lane,
            &mut self.metrics,
            err,
            &mut self.context_dead,
            usage.as_deref(),
        );
        if answered {
            // The status the client saw: a committed SSE 200, or 500 for a
            // lane that never wrote a status line.
            let status = if lane.sink.started() { 200 } else { 500 };
            self.publish_lane_record(
                lane,
                "error",
                0,
                0,
                status,
                Some(native_class.unwrap_or("terminal_error")),
                lane.gone,
                facts,
            );
        }
    }

    /// The `usage` chunk a committed chat stream owes when it ends on a typed
    /// terminal error.
    ///
    /// The counts are the ones the success tail reports (the record's prompt,
    /// cached and completion counts): `completion_tokens` follows the request's
    /// eos policy exactly as `chat_reply` does, so a turn with `ignore_eos`
    /// that generated one suppressed terminal id still reports it. Only a chat lane
    /// that asked for `stream_options.include_usage` gets the chunk; the
    /// Messages lifecycle already carries usage in its `message_start`, and
    /// the Responses terminal event names its status without one.
    pub(crate) fn failed_lane_usage_frame(&self, lane: &Live) -> Option<String> {
        if !lane.include_usage || !matches!(&lane.reply, LaneReply::Chat) {
            return None;
        }
        let completion = if lane.eos == EosPolicy::default() {
            lane.out.len() as u64
        } else {
            lane.usage_generated() as u64
        };
        let reasoning = split_answer(&self.tokenizer, &lane.out)
            .ok()
            .and_then(|(reasoning, _)| reasoning);
        let usage = protocols::chat_usage(
            lane.ids.len() as u64,
            completion,
            lane.resume.prefix_len as u64,
            chat_reasoning_tokens_for_reply(&self.tokenizer, &lane.out, reasoning.as_deref()),
        );
        let chunk = serde_json::json!({
            "id": lane.chunk.id,
            "object": "chat.completion.chunk",
            "created": lane.chunk.created,
            "model": lane.chunk.model,
            "choices": [],
            "usage": usage,
        });
        Some(format!("data: {chunk}\n\n"))
    }

    /// Publish one lane's record: the answer counters, the timing histograms
    /// and the `[ request ]` line built from them.
    ///
    /// Both finalizer exits call this, so a lane answered with a success tail
    /// and a lane answered with a typed terminal error cannot report different
    /// numbers for the same clock. `ttft_us` starts at admission, so
    /// `queue_us + ttft_us` is the client-visible first-token wait, and the
    /// decode rate is `(out - 1) / decode_us` because the first published token
    /// is the TTFT. Every number is already collected here: no clock read, no
    /// device sync.
    pub(crate) fn publish_lane_record(
        &mut self,
        lane: &mut Live,
        finish: &str,
        tool_calls: u32,
        reasoning: u64,
        status: u16,
        error_class: Option<&'static str>,
        stream_cut: bool,
        facts: FrameFacts<'_>,
    ) {
        record_answer(
            &mut self.metrics,
            lane.ids.len(),
            lane.out.len(),
            lane.resume.prefix_len,
            0,
            lane.sink.token(),
        );
        record_timing(&mut self.metrics, &lane.timing, lane.started);
        let record = request_record(
            self.rank,
            lane.chunk.id.as_str(),
            lane.ids.len(),
            lane.resume.prefix_len,
            lane.out.len(),
            &lane.timing,
            lane.started,
            &lane.per_request,
            finish,
            self.lane_extras(
                lane,
                reasoning,
                tool_calls,
                status,
                error_class,
                stream_cut,
                facts,
            ),
            self.self_test
                .as_ref()
                .is_some_and(|state| state.window_active()),
        );
        finish_request(&mut self.metrics, &record);
        self.record_lane_cache_event(lane);
    }

    /// The JSONL log's request-side facts for one lane. No clock read and no
    /// text: everything is already on the lane or on the metrics gauge.
    fn lane_extras<'a>(
        &self,
        lane: &'a Live,
        reasoning: u64,
        tool_calls: u32,
        status: u16,
        error_class: Option<&'static str>,
        stream_cut: bool,
        facts: FrameFacts<'a>,
    ) -> crate::serve_log::RequestExtras<'a> {
        crate::serve_log::RequestExtras {
            model: &lane.chunk.model,
            session: lane.session.as_deref(),
            reasoning,
            lanes_at_admission: lane.lanes_at_admission,
            lanes_at_finish: active_lanes(&self.metrics),
            tool_calls,
            // A rendered body carries the calls its parser published. An error
            // lane passes zero here because it has no body; an answered lane
            // with a passthrough anomaly still has one.
            tool_calls_parsed: tool_calls,
            status,
            error_class,
            stream_cut,
            failure_bundle: facts.failure_bundle,
            frame_outcome: facts.frame_outcome,
            frame_markers: facts.frame_markers,
            // The max_tokens histogram and the JSONL log both read this shape,
            // so every request resolves it once, here.
            shape: crate::serve_log::RequestShape::from_body(lane_api(lane), &lane.req, None),
            // The `Continue` policy is the exact-turn restore; a hit under it
            // is the reply-continue the digest counts. Evidence alone (no hit)
            // is not a hit.
            reply_continue_hit: self.continue_allowed()
                && lane.exact_end_ok
                && lane.resume.prefix_len > 0,
        }
    }

    /// Record a lane whose client disconnected before its tail. The
    /// `[ request ]` line and the HTTP histograms stay silent for this case
    /// (the historical contract); the in-memory digest still counts the cut
    /// turn and the JSONL log writes it when `--request-log` is on.
    pub(crate) fn log_cut_lane(&mut self, lane: &mut Live) {
        let record = request_record(
            self.rank,
            lane.chunk.id.as_str(),
            lane.ids.len(),
            lane.resume.prefix_len,
            lane.out.len(),
            &lane.timing,
            lane.started,
            &lane.per_request,
            "client_gone",
            self.lane_extras(
                lane,
                0,
                0,
                200,
                Some("client_gone"),
                true,
                FrameFacts::default(),
            ),
            self.self_test
                .as_ref()
                .is_some_and(|state| state.window_active()),
        );
        self.metrics
            .digest
            .observe(&record, std::time::Instant::now());
        if let Some(journal) = &self.metrics.journal {
            journal.record_summary(&record);
        }
        if let Some(log) = &self.metrics.request_log {
            log.append_record(&record);
        }
        self.record_lane_cache_event(lane);
    }

    /// Publish the checkpoint a lane's completed prefill leaves behind.
    ///
    /// The seam through which a finished lane settles its prefix ticket: a
    /// confirmed hit grows its entry, a completed miss may store its span, and
    /// either path closes the ticket with the arm the lane's prefill staged.
    pub(crate) fn publish_lane_prefix(&mut self, lane: &mut Live) {
        let cache_owner = lane.per_request.cache_owner;
        if cache_owner != 0 {
            self.cache_events.set_owner(cache_owner);
        }
        let state_arm = lane_state_arm(lane);
        // A multi-lane cohort is dense by construction only while the cohort
        // mask is off. With the mask on, the cohort calibrates and its
        // speculative probe stages a speculative row; the row's own arm, not
        // the cohort width, is what the cache entry may be stamped with.
        let dense_structural = lane.prefill_cohort > 1 && state_arm == StateArm::Dense;
        let store_started = self
            .cache_events
            .enabled()
            .then(|| (std::time::Instant::now(), lane.resume.prefix_len));
        self.cache_events.last_store_suppressed = None;
        let published = if lane.resume.prefix_len > 0 {
            self.prefix_finish_hit_session_with_dense(
                lane.prefix_ticket,
                lane.resume.prefix_len,
                lane.resume.prefix_slot,
                lane.resume.snapshot_slot,
                &lane.ids,
                lane.cache_boundary,
                lane.session_boundary,
                &lane.pages,
                lane.pool_lease.as_mut(),
                lane.reasoning_expected,
                // A batch tower takes the single path (`batch_row_is_tower`),
                // so every lane that reaches this finalizer is text-only.
                false,
                state_arm,
                dense_structural,
            )
        } else {
            let stored = self.prefix_store_with_dense(
                &lane.ids,
                lane.cache_boundary,
                lane.session_boundary,
                lane.reasoning_expected,
                lane.resume.snapshot_slot,
                lane.resume.page_base,
                &lane.pages,
                lane.pool_lease.as_mut(),
                lane.pages.len(),
                state_arm,
                &[],
                false,
                dense_structural,
            );
            if lane.hit_refused {
                // The admitted ticket was a hit and the replacement full
                // prefill is what completed: close it as a release, never as a
                // miss (`prefix_hook` I4), and unpin the admitted source slot
                // the re-plan removed from `resume`.
                self.finish_prefix_refused(
                    lane.prefix_ticket,
                    lane.resume.prefix_slot,
                    lane.resume.snapshot_slot,
                );
            } else {
                self.prefix_finish_miss(lane.prefix_ticket, stored, lane.resume.snapshot_slot);
            }
            stored
        };
        if let Some((started, restored)) = store_started {
            if restored == 0 {
                let reason = if published {
                    None
                } else {
                    self.cache_events
                        .last_store_suppressed
                        .take()
                        .map(|(reason, _)| reason)
                };
                let (span, origin) = self
                    .cached
                    .iter()
                    .find(|entry| entry.slot == lane.resume.snapshot_slot)
                    .map_or((lane.cache_boundary, None), |entry| {
                        (entry.key.span(), entry.host_origin)
                    });
                self.cache_record_store(
                    lane.per_request.cache_owner,
                    published,
                    reason,
                    lane.resume.snapshot_slot,
                    span,
                    origin,
                    u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
                );
            }
        }
        if published {
            self.stamp_snapshot_writer(
                lane.resume.snapshot_slot,
                lane.slot,
                lane.resume.generation,
            );
        }
        if cache_owner != 0 {
            self.cache_events.end_owner(cache_owner);
        }
    }

    pub(super) fn stamp_snapshot_writer(&mut self, row: i64, slot: i64, generation: i64) {
        if let Some(entry) = self.cached.iter_mut().find(|entry| entry.slot == row) {
            // An in-place extension publishes a new endpoint; it must not
            // carry the restored source's old manifest into another vote.
            entry.host_origin = None;
            entry.writer = Some((slot, generation));
        }
    }

    /// Publish the checkpoint a single request's completed prefill leaves
    /// behind.
    ///
    /// The single-request mirror of [`Self::publish_lane_prefix`]: a confirmed
    /// hit grows its entry, a completed miss may store its span, and either path
    /// closes the ticket with the arm this request's prefill staged.
    ///
    /// `handle_request` calls this as soon as its generation run returns, not
    /// after the reply is rendered. The **prefill** is what a checkpoint needs:
    /// by then the prompt-boundary snapshot is accepted and its row is reserved,
    /// so a native tool call cut inside its frame, a failed final flush or a
    /// reply-builder error later in the request must not drop it. Before that
    /// call site, a single-device `--contract --session-cache on` boot published
    /// nothing for such a turn and the conversation's next turn re-prefilled the
    /// whole prompt.
    ///
    /// A request whose `ember_test.session_cache` is `false` never reaches the
    /// store: its cacheless ladder leaves no checkpoint, and publishing one
    /// would hand the next request an entry this request was told not to make.
    /// The ticket still closes as a suppressed miss so the row and its
    /// reservation return.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn publish_request_prefix(
        &mut self,
        ticket: Option<Ticket>,
        resume: &crate::contract_stage::Resume,
        ids: &[u32],
        cache_boundary: usize,
        session_boundary: usize,
        images: &[ember_core::VisionInputs],
        audio: bool,
        pages: &[i32],
        lease: Option<&mut ember_core::PageLease>,
        page_count: usize,
        reasoning_expected: bool,
        arm: StateArm,
        hit_refused: bool,
        test: TestControls,
        cache_owner: u64,
    ) {
        if cache_owner != 0 {
            self.cache_events.set_owner(cache_owner);
        }
        let store_started = self
            .cache_events
            .enabled()
            .then(|| (std::time::Instant::now(), resume.prefix_len));
        self.cache_events.last_store_suppressed = None;
        let published = if resume.prefix_len > 0 {
            self.prefix_finish_hit_session(
                ticket,
                resume.prefix_len,
                resume.prefix_slot,
                resume.snapshot_slot,
                ids,
                cache_boundary,
                session_boundary,
                pages,
                lease,
                reasoning_expected,
                !images.is_empty() || audio,
                arm,
            )
        } else {
            let stored = if test.bypasses_cache() {
                self.suppress_session_store(resume.snapshot_slot, "test_bypass")
            } else {
                self.prefix_store(
                    ids,
                    cache_boundary,
                    session_boundary,
                    reasoning_expected,
                    resume.snapshot_slot,
                    resume.page_base,
                    pages,
                    lease,
                    page_count,
                    arm,
                    images,
                    audio,
                )
            };
            if hit_refused {
                // The admitted ticket was a hit and the replacement full
                // prefill is what completed: close it as a release, never as a
                // miss (`prefix_hook` I4), and unpin the admitted source slot
                // the re-plan removed from `resume`.
                self.finish_prefix_refused(ticket, resume.prefix_slot, resume.snapshot_slot);
            } else {
                self.prefix_finish_miss(ticket, stored, resume.snapshot_slot);
            }
            stored
        };
        if let Some((started, restored)) = store_started {
            if restored == 0 {
                let reason = if published {
                    None
                } else {
                    self.cache_events
                        .last_store_suppressed
                        .take()
                        .map(|(reason, _)| reason)
                };
                let (span, origin) = self
                    .cached
                    .iter()
                    .find(|entry| entry.slot == resume.snapshot_slot)
                    .map_or((cache_boundary, None), |entry| {
                        (entry.key.span(), entry.host_origin)
                    });
                self.cache_record_store(
                    cache_owner,
                    published,
                    reason,
                    resume.snapshot_slot,
                    span,
                    origin,
                    u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
                );
            }
        }
        if published {
            self.stamp_snapshot_writer(resume.snapshot_slot, 0, resume.generation);
        }
        if cache_owner != 0 {
            self.cache_events.end_owner(cache_owner);
        }
    }

    /// The key of the lane's last committed speculative round, when one
    /// exists. Admission sets `last_sequence` too; `ledger_committed` is the
    /// fact that separates it from a committed round.
    fn ledger_event_key(lane: &Live) -> Option<(i64, i64)> {
        let sidecar = lane.mtp.as_ref()?;
        if !sidecar.ledger_committed {
            return None;
        }
        sidecar
            .lane
            .last_sequence
            .map(|sequence| (sidecar.lane.generation, sequence))
    }

    fn note_ledger_lane_end(&mut self, lane: &Live) {
        let Some((generation, sequence)) = Self::ledger_event_key(lane) else {
            return;
        };
        let (end, reason) = if lane.gone {
            ("disconnect", Some("client_gone"))
        } else if let Some(detail) = lane.finish_detail {
            ("retirement", Some(detail))
        } else {
            return;
        };
        let Some(log) = self.step_log.as_mut() else {
            return;
        };
        log.record_ledger_end(lane.slot, generation, sequence, end, reason);
    }

    /// The reply parser knows about actual tool calls and decoded string
    /// matches; neither follows from the presence of tools/stops in the request.
    fn note_ledger_reply_end(&mut self, lane: &Live, finish: &str, stopped_by_string: bool) {
        let (end, reason) = match finish {
            "tool_calls" => ("tool", "tool_calls"),
            "tool_use" => ("tool", "tool_use"),
            _ if stopped_by_string => ("stop_string", "decoded_stop"),
            _ => return,
        };
        let Some((generation, sequence)) = Self::ledger_event_key(lane) else {
            return;
        };
        let Some(log) = self.step_log.as_mut() else {
            return;
        };
        log.record_ledger_end(lane.slot, generation, sequence, end, Some(reason));
    }

    /// A failed fence or shutdown makes device state unsafe to reuse.
    pub(super) fn can_keep_cut_checkpoint(&self) -> bool {
        !self.context_dead && !self.abandoned_launch && !shutdown::requested()
    }

    fn settle_cut_lane(&mut self, lane: &mut Live) {
        if lane.cut_keeps_checkpoint() && self.can_keep_cut_checkpoint() {
            self.publish_lane_prefix(lane);
        } else {
            self.prefix_abandon(
                lane.prefix_ticket,
                lane.resume.prefix_slot,
                lane.resume.snapshot_slot,
            );
        }
    }

    pub(crate) fn finish_lane_inner(
        &mut self,
        lane: &mut Live,
        first_error: &mut Option<anyhow::Error>,
    ) {
        // A lane carrying a deferred host return that never won the all-ready
        // vote owns no published hit: retire the ticket and settle it as the
        // miss admission it never became. No terminal frame may claim a span
        // the world did not consume.
        if lane.host_return_pending() {
            self.host_restore_abort_for(lane.slot);
            lane.host_origin = None;
            lane.resume.prefix_len = 0;
            lane.resume.prefix_slot = 0;
            lane.resume.snapshot_slot = 0;
        }
        // A deferred publication goes out before any other byte this lane
        // writes; a failure to make it is this lane's failure. The ledger end
        // is written by the caller after this whole pass, so a disconnect this
        // publication reveals is attributed to the last committed round.
        if let Err(e) = self.settle_owed_publication(lane) {
            lane.failure.get_or_insert(e);
        }
        // H1: the drain's prefetch is launched before the commit that may finish
        // this lane. If that launch still stages the lane's pages, the device
        // can read or write them after this function returns the lease. Wait
        // for it before the first unpin and before the lease can drop.
        self.fence_prefetch_naming(lane);
        // A speculative commit refused this lane while its siblings kept going.
        // Answer the refusal on this socket only, release both leases, and let
        // the rest of the wave finish. The device state of this lane is ended;
        // its slot is safe to reuse because the next admission runs `init`.
        if let Some(e) = lane.failure.take() {
            // A failed page-tag check is an ownership break, not a client
            // failure: the source entry may name bytes another lease now owns.
            // Remove it so the next turn cannot restore the same poisoned span;
            // `prefix_abandon` below still closes the ticket and the row.
            if e.downcast_ref::<PageTagMismatch>().is_some() && lane.resume.prefix_len > 0 {
                self.invalidate_prefix_entry(lane.resume.prefix_slot, "a page-tag mismatch");
            }
            // The refusal ends this request, not the wave. Abandon its ticket
            // and both leases exactly like a dense per-lane failure; using
            // `release_prefix(prefix_slot)` alone would leave the ticket open
            // and unpin by the wrong key. A native tool mistake no longer
            // reaches this arm: its turn finished normally below.
            self.prefix_abandon(
                lane.prefix_ticket,
                lane.resume.prefix_slot,
                lane.resume.snapshot_slot,
            );
            if lane.gone {
                return;
            }
            // A completion-choice lane answers through its group socket, so it
            // gets no per-lane terminal frame; every other lane's frame is in
            // the shape its own protocol names. A committed 200 is an answer:
            // the record, its histograms and the usage block are published
            // here with the terminal frame, not skipped with the success tail.
            self.answer_failed_lane(lane, &e);
            if first_error.is_none() {
                *first_error = Some(e);
            }
            return;
        }
        // Completion-choice lanes are finalized by their group loop, which owns
        // the one request-level socket and body. A group lane reaching the chat
        // finalizer would write a second response shape on a cloned socket.
        if lane.completion.is_some() {
            self.prefix_abandon(
                lane.prefix_ticket.take(),
                lane.resume.prefix_slot,
                lane.resume.snapshot_slot,
            );
            return;
        }
        // A held token-stop suffix that never completed a sequence is content.
        // The decode commit flushes a normal lane before its final delta; this
        // is the same release for a lane that reached the finalizer without a
        // commit, and it keeps the buffered body and the SSE tail identical.
        let rows = lane.logprobs.is_some().then_some(&mut lane.logprob_entries);
        lane.holdback.finish_into(&mut lane.out, rows);
        if lane.streaming && !lane.gone {
            // A successful answer with no published delta (an immediate stop, or
            // a tool-call-only tail) still needs its committed stream framing.
            if !ensure_lane_stream(lane).unwrap_or(false) {
                // The client left at the header after this lane's prefill. It
                // still owns a prefix ticket and snapshot reservation: settle
                // the completed checkpoint if there is one, else release both
                // so the row is not `503 snapshot_capacity` until restart.
                self.settle_cut_lane(lane);
                return;
            }
        }
        let elapsed = lane.started.elapsed().as_secs_f64();
        if lane.logprobs.is_some() && logprob_flush_enabled(lane.streaming, lane.gone) {
            let stops = stop_strings(&lane.req);
            // The finish frame queues behind every published delta, exactly
            // like the normal deltas: writing the socket directly could
            // overtake queued frames and block the step thread on a slow
            // reader. The `StreamOut` drop joins the writer before the close.
            let usage = lane.chat_stream_usage();
            let mut frame = lane.sink.frame();
            let flushed = flush_logprob_stream(
                &mut frame,
                &self.tokenizer,
                &lane.out,
                &lane.logprob_entries,
                &mut lane.sent,
                &mut lane.sent_role,
                &mut lane.gone,
                &lane.chunk,
                lane.logprobs.as_ref(),
                &mut lane.stream_logprobs,
                lane.reasoning_expected,
                &stops,
                usage,
            );
            // A failed flush can still have emitted a partial frame; publish it
            // before the typed terminal, exactly as the direct writer did.
            if frame.is_empty() {
                lane.sink.recycle_frame(frame);
            } else if lane
                .sink
                .send_frame(LaneReplyRoute::ChatDelta, frame)
                .is_err()
            {
                lane.gone = true;
            } else if let Some(usage) = usage {
                lane.note_chat_usage(usage);
            }
            if let Err(e) = flushed {
                // One lane's flush failure must not strand its siblings. The
                // header is already committed (the flush writes through the
                // lane's writer), so this is one typed terminal frame, never a
                // silent close.
                self.prefix_abandon(
                    lane.prefix_ticket,
                    lane.resume.prefix_slot,
                    lane.resume.snapshot_slot,
                );
                self.answer_failed_lane(lane, &e);
                if first_error.is_none() {
                    *first_error = Some(e);
                }
                return;
            }
        }
        if lane.gone {
            // The client left before this lane's tail. Its decode stopped at
            // that write (`ClientGone`), so there is no answer to render or
            // count. The prompt prefill, however, is not part of the reply: a
            // checkpoint it completed and verified is exactly the state a
            // finished turn would advertise, and keeping it lets the next
            // turn restore the prompt instead of prefilling it again. The
            // finalizer's ordinary checkpoint policy still decides hit
            // extension, store and suppression; a lane with no accepted
            // checkpoint (or a failed/held/partial prefill) stays a release.
            // The generated reply is never published: `publish_lane_reply` is
            // below the gone return, so no decode end becomes an entry.
            self.log_cut_lane(lane);
            self.settle_cut_lane(lane);
            return;
        }
        // MTP holds back a suffix that could still become a host stop string.
        // At finalisation the unmatched suffix is released, exactly like the
        // single-request sink; otherwise a stream would drop its last tokens.
        if lane.mtp.is_some() && lane.streaming {
            if let Err(e) = flush_mtp_stream(lane, &self.tokenizer) {
                if e.downcast_ref::<ClientGone>().is_some() {
                    // The failed write is this lane's cut, after its prefill
                    // completed. Keep the verified prompt checkpoint and count
                    // the offline completion; the reply tail is not written.
                    lane.gone = true;
                    self.settle_cut_lane(lane);
                    note_offline_completion(&mut self.metrics, &lane.chunk.id, lane.out.len());
                    return;
                }
                self.prefix_abandon(
                    lane.prefix_ticket,
                    lane.resume.prefix_slot,
                    lane.resume.snapshot_slot,
                );
                self.answer_failed_lane(lane, &e);
                if first_error.is_none() {
                    *first_error = Some(e);
                }
                return;
            }
        }
        self.note_lane_witness(lane);
        lane.timing.note(lane.out.len(), std::time::Instant::now());
        let LaneFinished {
            body: resp,
            finish,
            tail,
            anomaly,
            stopped_by_string,
            deferred_prompt_token_ids,
        } = match self.finish_reply(lane, elapsed) {
            Ok(finished) => finished,
            Err(e) => {
                if first_error.is_some() {
                    serve_err!("[  warn  ] request: {e:#}");
                }
                self.prefix_abandon(
                    lane.prefix_ticket,
                    lane.resume.prefix_slot,
                    lane.resume.snapshot_slot,
                );
                // A committed stream needs its typed terminal frame here too;
                // `note_lane_failure` alone would only log and leave the client
                // with a silent EOF. A buffered lane has not started, so the
                // same seam still writes its JSON error body.
                self.answer_failed_lane(lane, &e);
                if first_error.is_none() {
                    *first_error = Some(e);
                }
                return;
            }
        };
        self.note_ledger_reply_end(lane, &finish, stopped_by_string);
        // The token trace is the lane's answer, whatever envelope carries it.
        trace_completion(&lane.chunk.id, &lane.out);
        // A completed lane closes its ticket here. A restore is a confirmed hit;
        // a full prefill is a completed miss and may have stored its span. The
        // entry either path leaves carries the arm this lane's prefill staged.
        self.publish_lane_prefix(lane);
        let tool_calls = crate::serve_log::reply_tool_calls(&resp);
        let reasoning = crate::serve_log::reply_reasoning_tokens(&resp);
        // A tool-call mistake the answer passed through is a normal 200 with
        // its own request-log class and a replayable failure bundle. It never
        // changes the body or the transport.
        let anomaly_class = anomaly.map(native_anomaly_class);
        let frame_markers = crate::serve::native::reply_frame_markers(&resp);
        let mut facts = FrameFacts {
            frame_markers,
            ..FrameFacts::default()
        };
        let bundle = if let Some(class) = anomaly_class {
            let outcome = native_frame_outcome(tool_calls, frame_markers);
            facts.frame_outcome = Some(outcome);
            self.capture_native_failure(
                &lane.req,
                &lane.out,
                &lane.chunk.model,
                u64::from(lane.budget),
                class,
                lane.chunk.id.as_str(),
                lane.session.as_deref(),
                outcome,
            )
        } else {
            None
        };
        facts.failure_bundle = bundle.as_deref();
        self.publish_lane_record(
            lane,
            finish.as_str(),
            tool_calls,
            reasoning,
            200,
            anomaly_class,
            false,
            facts,
        );
        // A protocol lane carries its own terminal event pair in `tail`; the
        // chat lane's tail and sentinel are rendered here. Both are one gated
        // publication, queued behind every delta.
        let final_route = match lane.reply {
            LaneReply::Chat => LaneReplyRoute::ChatFinal,
            LaneReply::Messages { .. } | LaneReply::Responses { .. } => {
                LaneReplyRoute::ProtocolFinal
            }
        };
        if !lane.streaming {
            let wire = serialize_chat_reply_body(
                &resp,
                deferred_prompt_token_ids.then_some(lane.ids.as_slice()),
            );
            lane.sink.reply(final_route, "200 OK", &wire);
        } else if !lane.gone {
            let bytes: Vec<u8> = match tail {
                Some(frames) => {
                    let mut bytes = Vec::with_capacity(512);
                    for frame in &frames {
                        frame.render_into(&mut bytes);
                    }
                    bytes
                }
                None => {
                    let tool_streamed = lane.native.as_ref().is_some_and(|native| native.saw_tool);
                    let mut frame = Vec::new();
                    write_sse_tail(
                        &mut frame,
                        &resp,
                        &lane.chunk,
                        lane.sent_role,
                        lane.include_usage,
                        lane.continuous_usage_stats,
                        tool_streamed,
                    );
                    if let Err(e) = write_sse_done(&mut frame) {
                        serve_err!("[  warn  ] client left before the stream ended: {e}");
                    }
                    frame
                }
            };
            if let Err(e) = lane.sink.send(final_route, &bytes) {
                serve_err!("[  warn  ] client left before the stream ended: {e}");
            }
        }
        // `--reply-continue`: keep the decode end under the exact-P entry
        // published above. After the answer is queued, so the snapshot is not
        // on the client's latency, and before `finish_lane` releases the pages
        // and the state row it reads.
        self.publish_lane_reply(lane);
    }

    /// Render one finished lane's answer in its own wire shape.
    ///
    /// Messages and Responses share their single-request projections, including
    /// the protocol terminal events. Only chat carries the `ember` extension.
    pub(crate) fn finish_reply(&mut self, lane: &mut Live, elapsed: f64) -> Result<LaneFinished> {
        // Bound once: the protocol arms below borrow `lane.reply` mutably and
        // may build their stream state from these values.
        let model = lane.chunk.model.clone();
        let ids_len = lane.ids.len() as u64;
        let cached = lane.resume.prefix_len as u64;
        match &mut lane.reply {
            LaneReply::Chat => {
                let crate::serve::chat::ChatReply {
                    body: mut resp,
                    anomaly,
                    stopped_by_string,
                    deferred_prompt_token_ids,
                } = chat_reply_wire(
                    self,
                    &self.tokenizer,
                    &lane.req,
                    &lane.chunk.id,
                    &lane.stamp,
                    &lane.ids,
                    &lane.out,
                    &lane.resume,
                    lane.stopped,
                    lane.eos,
                    lane.usage_generated(),
                    lane.logprobs.as_ref(),
                    &lane.logprob_entries,
                    elapsed,
                    &crate::modality::MediaSpans::default(),
                )?;
                if let Some(detail) = lane.finish_detail {
                    resp["ember"]["finish_detail"] = serde_json::json!(detail);
                }
                // The world front buffers a multi-rank reply, so the client
                // cannot see first-token timing on the wire. Report the rank's
                // own publication clock in the extension block; a streaming
                // single-rank client sees the same numbers beside its SSE
                // timestamps.
                if let Some(ttft_ms) = lane.timing.ttft_ms(lane.started) {
                    resp["ember"]["ttft_ms"] = serde_json::json!(ttft_ms);
                }
                if !lane.timing.itl_ms.is_empty() {
                    resp["ember"]["itl_ms"] = serde_json::json!(lane.timing.itl_ms);
                }
                if let Some(view) = lane.prefix_view {
                    attach_prefix_decision(&mut resp, view);
                }
                let finish = resp["choices"][0]["finish_reason"]
                    .as_str()
                    .unwrap_or("stop")
                    .to_string();
                Ok(LaneFinished {
                    body: resp,
                    finish,
                    tail: None,
                    anomaly,
                    stopped_by_string,
                    deferred_prompt_token_ids,
                })
            }
            LaneReply::Messages { plan, stream } => {
                let (answer, stop_reason, stop_sequence) =
                    messages_answer(&self.tokenizer, &plan.request, &lane.out, lane.stopped)?;
                let usage = protocols::messages_usage(ids_len, lane.out.len() as u64, cached);
                let body = protocols::messages_response(
                    &plan.id,
                    &model,
                    &answer,
                    stop_reason,
                    stop_sequence.as_deref(),
                    &usage,
                );
                // A streamed lane always closes its named lifecycle; the state
                // is created here when no delta was ever published.
                let tail = if lane.streaming {
                    let state = stream.get_or_insert_with(|| {
                        protocols::MessagesStream::new(
                            plan.id.clone(),
                            model.clone(),
                            ids_len,
                            cached,
                        )
                    });
                    Some(state.finish(stop_reason, stop_sequence.as_deref(), &usage))
                } else {
                    None
                };
                Ok(LaneFinished {
                    body,
                    finish: stop_reason.to_string(),
                    tail,
                    anomaly: None,
                    stopped_by_string: stop_sequence.is_some(),
                    deferred_prompt_token_ids: false,
                })
            }
            LaneReply::Responses { plan, stream } => {
                let state = if lane.streaming {
                    Some(stream.get_or_insert_with(|| plan.stream(&model)))
                } else {
                    None
                };
                finish_responses_turn(
                    self,
                    &self.tokenizer,
                    plan,
                    &lane.chunk,
                    &lane.stamp,
                    &lane.req,
                    &lane.ids,
                    &lane.out,
                    cached,
                    lane.stopped,
                    lane.reasoning_expected,
                    lane.tool,
                    lane.native.is_some(),
                    state,
                )
            }
        }
    }

    /// Tokenize and validate every prompt in a completion array once. The
    /// returned vector is indexed by prompt position; duplicate prompt values
    /// share the first occurrence's prepared input.
    pub(crate) fn completion_inputs(
        &self,
        plan: &CompletionPlan,
        check_context: bool,
    ) -> Result<Vec<CompletionInput>, CompletionGroupRefusal> {
        let mut inputs: Vec<CompletionInput> = Vec::with_capacity(plan.prompts.len());
        let mut seen: std::collections::HashMap<&protocols::CompletionPrompt, usize> =
            std::collections::HashMap::with_capacity(plan.prompts.len());
        for (index, prompt) in plan.prompts.iter().enumerate() {
            if let Some(&first) = seen.get(&plan.request.prompts[index]) {
                inputs.push(inputs[first].clone());
                continue;
            }
            let input = match chat_input(self, &self.tokenizer, &prompt.body, "/v1/completions") {
                Ok(input) => input,
                Err(error) => {
                    crate::serve_log::log_request_rejected(format_args!("{error:#}"));
                    return Err(CompletionGroupRefusal::Protocol(
                        protocol_input_refusal(&error).unwrap_or_else(|| {
                            ProtocolError::bad_request(safe_request_message(&error))
                        }),
                    ));
                }
            };
            if check_context {
                if let Some(message) =
                    self.completion_context_message(input.ids.len(), input.budget, 0)
                {
                    return Err(CompletionGroupRefusal::Context(message));
                }
            }
            let prepared = CompletionInput {
                ids: input.ids,
                budget: input.budget,
                eos: input.eos,
                token_stops: input.token_stops,
                sampling: input.sampling,
                reasoning_expected: input.reasoning_expected,
                session_boundary: input.session_boundary,
                test: input.test,
            };
            seen.insert(&plan.request.prompts[index], index);
            inputs.push(prepared);
        }
        Ok(inputs)
    }

    /// The declared-window or page-window refusal for one choice lane. Checked
    /// before an SSE header; the lane's own admission re-checks the same fact
    /// at its final slot.
    pub(crate) fn completion_context_message(
        &self,
        ids_len: usize,
        budget: i64,
        slot: usize,
    ) -> Option<String> {
        if self.kv_pool.is_some() {
            crate::contract_stage::check_declared_context(
                ids_len,
                budget,
                self.context_limit_tokens(),
            )
            .err()
            .map(|error| error.to_string())
        } else {
            context_refusal(
                ids_len,
                budget,
                self.context_limit_tokens(),
                self.page_tokens as u32,
                self.lane_page_ceiling(slot),
                0,
            )
            .map(|error| error.to_string())
        }
    }

    /// Answer a group refusal before an SSE header. Every variant is a typed
    /// status: a context, capacity or protocol error never becomes a generic
    /// 500 and never starts a partial response.
    pub(crate) fn reply_completion_group_refusal(
        &mut self,
        conn: &mut NetConn,
        refusal: CompletionGroupRefusal,
    ) -> Result<()> {
        match refusal {
            CompletionGroupRefusal::Protocol(error) => reply_protocol_error(
                conn,
                &mut self.metrics,
                WireProtocol::Completions,
                error.status,
                status_line(error.status),
                &error.message,
                error.code,
            ),
            CompletionGroupRefusal::Context(message) => reply_protocol_error(
                conn,
                &mut self.metrics,
                WireProtocol::Completions,
                400,
                "400 Bad Request",
                &message,
                Some("context_length_exceeded"),
            ),
            CompletionGroupRefusal::Capacity { message, code } => reply_capacity_error(
                conn,
                &mut self.metrics,
                WireProtocol::Completions,
                &message,
                code,
            ),
            CompletionGroupRefusal::Server(error) => {
                serve_err!("[  warn  ] completion group failed: {error:#}");
                reply_protocol_error(
                    conn,
                    &mut self.metrics,
                    WireProtocol::Completions,
                    500,
                    "500 Internal Server Error",
                    &safe_request_message(&error),
                    None,
                );
            }
        }
        Ok(())
    }

    /// Fence and drain the device work a terminal completion release ends.
    ///
    /// H1/H2: the groups' lanes are dropped right after a release returns, so
    /// the prefetched launch and any other serving-stream work must be drained
    /// before the first lease can return; the cleared prefetch also stops
    /// `finish_lane` from waiting on an event that no survivor will read.
    fn fence_completion_release(&mut self) {
        self.fence_all_inflight();
        if !shutdown::requested() {
            if let Err(error) = self.sync_serving_stream_at(
                "completion release drain",
                super::stall::RoundShape::default(),
            ) {
                serve_err!(
                    "[  warn  ] completion release could not drain the serving stream: {error:#}"
                );
                self.context_dead = true;
            }
        }
        // This release is terminal for the group's lanes. Even when
        // `fence_all_inflight` had nothing to take (a failed completion-group
        // decode can leave an armed ticket with `dense_inflight == None`),
        // clear every ticket whose launch this release abandons. The next
        // request's `finish` must pop its own launch, never this one.
        self.abort_engram();
    }

    /// Return every admitted lane's prefix pin and snapshot reservation. A
    /// lane that already finished is not in the slice; calling this twice for
    /// the same lane is therefore not expected.
    ///
    /// This is the failure (and explicit release) arm: no lane's checkpoint is
    /// published. A group the client cancelled uses
    /// [`Self::release_completion_cut_lanes`], which keeps a lane's completed
    /// prompt checkpoint and releases only the rest.
    pub(crate) fn release_completion_lanes(&mut self, lanes: &mut [Live]) {
        self.fence_completion_release();
        for lane in lanes.iter_mut() {
            self.prefix_abandon(
                lane.prefix_ticket.take(),
                lane.resume.prefix_slot,
                lane.resume.snapshot_slot,
            );
        }
    }

    /// Return a cancelled group's lanes, keeping the prompt checkpoint every
    /// lane that completed and verified one; the others are released.
    ///
    /// A multi-choice group can cancel because one choice's socket failed
    /// while a sibling had already prefilled its own prompt. That sibling's
    /// checkpoint is the same state a finished turn stores, so this cut path
    /// settles it through the ordinary completion finalizer (hit confirmation
    /// or store/miss) and never publishes the cancelled reply. A lane with a
    /// pending ladder, a refused snapshot or a lane-local failure stays a
    /// release.
    pub(crate) fn release_completion_cut_lanes(&mut self, lanes: &mut [Live]) {
        self.fence_completion_release();
        let settle = self.can_keep_cut_checkpoint();
        for lane in lanes.iter_mut() {
            if settle && lane.cut_keeps_checkpoint() {
                self.settle_completion_prefix(lane);
            } else {
                self.prefix_abandon(
                    lane.prefix_ticket.take(),
                    lane.resume.prefix_slot,
                    lane.resume.snapshot_slot,
                );
            }
        }
    }

    /// Admit one `(prompt, choice)` as a real batch lane. The lane owns its own
    /// ids, sampling, prefix ticket, snapshot row, page window and state slot;
    /// the group only aggregates the answer. The body is shared with the CPU
    /// lane regression through [`admit_completion_lane_with`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn admit_completion_lane(
        &mut self,
        conn: NetConn,
        req: serde_json::Value,
        input: CompletionInput,
        slot: usize,
        lives: &mut [Live],
        group: &std::rc::Rc<std::cell::RefCell<CompletionGroupState>>,
        plan: &CompletionPlan,
        index: usize,
        prompt_index: usize,
        distinct_prompt: usize,
        prompt_text: String,
        choice_index: usize,
    ) -> Result<Live, CompletionGroupRefusal> {
        admit_completion_lane_with(
            self,
            conn,
            req,
            input,
            slot,
            lives,
            group,
            plan,
            index,
            prompt_index,
            distinct_prompt,
            prompt_text,
            choice_index,
        )
    }

    /// Run one multi-choice completions request through the real lane path.
    ///
    /// Choices are independent lanes: each is admitted with its own prefix
    /// ticket, state slot, page window and generation, then prefill/decode uses
    /// the same `stage_batch`, `prepare_live` and `decode_step` seams a batch
    /// wave uses. When the request asks for more choices than `--max-batch`
    /// lanes, the remaining choices form later waves, each a fresh admission;
    /// a freed slot never carries a previous choice's state because the
    /// admission advances the row generation and reserves a new snapshot row.
    pub(crate) fn run_completion_group(
        &mut self,
        conn: &mut NetConn,
        plan: CompletionPlan,
    ) -> Result<()> {
        // The group driver owns its keep-alive pacing; hand it this boot's
        // interval before it commits the header.
        conn.keepalive_interval = self.sse_keepalive;
        // The group driver has no step plan: its choices are prepared, decoded
        // and finalized on this rank alone. In a cross-rank world a refused
        // state transfer would be a rank-local fact with no plan to carry it,
        // so one rank could publish the refused state (and count it in usage)
        // while its peers answered a world refusal. Until the driver carries a
        // plan, refuse the group before the header on every rank with the same
        // typed body. A one-prompt, n = 1 request keeps the batch path and its
        // step plan.
        if let Some(refusal) = completion_group_boot_refusal(
            self.rank_world().is_some_and(|world| world.degree() > 1),
            self.speculation(self.mtp_catalog.is_some() || self.mtp),
            self.contract,
        ) {
            return self.reply_completion_group_refusal(conn, refusal);
        }
        let inputs = match self.completion_inputs(&plan, true) {
            Ok(inputs) => inputs,
            Err(refusal) => return self.reply_completion_group_refusal(conn, refusal),
        };
        // A cache bypass or a forced dense arm is a single-request switch: a
        // choice lane stores through the lane finalizer and shares one request
        // with its siblings. Refuse by name before the header instead of
        // dropping a control the client named.
        if inputs.iter().any(|input| input.test.needs_single_path()) {
            return self.reply_completion_group_refusal(
                conn,
                CompletionGroupRefusal::Protocol(ProtocolError::bad_request(
                    "ember_test.session_cache and ember_test.mtp are served on the \
                     single-request path; send one prompt or n = 1 per request",
                )),
            );
        }
        // A package whose decode graph stages one sampling/budget block for the
        // whole launch cannot honor different effective budgets in one group.
        // Refuse before the header rather than decode a sibling's prompt with
        // lane 0's budget.
        if self.decode_shared_sampling
            && inputs.iter().any(|input| input.budget != inputs[0].budget)
        {
            return self.reply_completion_group_refusal(
                conn,
                CompletionGroupRefusal::Protocol(ProtocolError::bad_request(
                    "this package's decode graph stages one budget for the whole batch, so a \
                     prompt array with different remaining output budgets cannot be served; \
                     set one explicit max_tokens or send the prompts separately",
                )),
            );
        }
        // Every slot a later wave can use is checked before the header. The
        // per-lane admission re-checks at the final base; this pass is what
        // keeps a cache-window refusal from becoming a mid-stream close.
        for slot in 1..self.max_batch.max(1).min(plan.choices()) {
            for input in &inputs {
                if let Some(message) =
                    self.completion_context_message(input.ids.len(), input.budget, slot)
                {
                    return self.reply_completion_group_refusal(
                        conn,
                        CompletionGroupRefusal::Context(message),
                    );
                }
            }
        }
        let prompt_lengths: Vec<u64> = inputs.iter().map(|input| input.ids.len() as u64).collect();
        let group = std::rc::Rc::new(std::cell::RefCell::new(CompletionGroupState::new(
            &plan,
            &self.model_id,
            &prompt_lengths,
        )));
        let max_batch = self.max_batch;
        match drive_completion_group(self, conn, &plan, &inputs, &group, max_batch) {
            Ok(()) => Ok(()),
            Err(CompletionGroupFailure::Refusal(refusal)) => {
                self.reply_completion_group_refusal(conn, refusal)
            }
            Err(CompletionGroupFailure::Error(error)) => Err(error),
        }
    }

    /// Render and release one finished completion choice. The choice's text,
    /// finish reason and generated count are independent of every sibling;
    /// only the request-level body/usage waits for the last sibling. The body is
    /// shared with the CPU lane regression through
    /// [`finish_completion_lane_with`].
    pub(crate) fn finish_completion_lane(
        &mut self,
        conn: &mut NetConn,
        lane: Live,
        group: &std::rc::Rc<std::cell::RefCell<CompletionGroupState>>,
    ) -> Result<()> {
        finish_completion_lane_with(self, conn, lane, group)
    }

    /// `max_tokens: 0` over a prompt array: validate/tokenize every prompt,
    /// then answer the whole array without a device launch.
    pub(crate) fn run_completion_zero_group(
        &mut self,
        conn: &mut NetConn,
        plan: CompletionPlan,
        enqueued_at: Option<std::time::Instant>,
    ) -> Result<()> {
        let admitted = std::time::Instant::now();
        let inputs = match self.completion_inputs(&plan, false) {
            Ok(inputs) => inputs,
            Err(refusal) => return self.reply_completion_group_refusal(conn, refusal),
        };
        // A cache bypass or a forced dense arm is a single-request switch; a
        // multi-prompt generate-nothing group must refuse it by name rather
        // than accept and drop it, the same rule the generating group applies.
        if inputs.iter().any(|input| input.test.needs_single_path()) {
            return self.reply_completion_group_refusal(
                conn,
                CompletionGroupRefusal::Protocol(ProtocolError::bad_request(
                    "ember_test.session_cache and ember_test.mtp are served on the \
                     single-request path; send one prompt or n = 1 per request",
                )),
            );
        }
        // Every submitted prompt position is one prompt-usage row, including
        // duplicate values; only the engine work for equal inputs is shared.
        let prompt_tokens = completion_zero_prompt_tokens(&plan, &inputs);
        if plan.request.stream {
            if conn.begin_sse().is_err() {
                note_offline_completion(&mut self.metrics, &plan.id, 0);
                return Ok(());
            }
            if write_zero_completion_stream(conn, &plan, &self.model_id, prompt_tokens).is_err() {
                note_offline_completion(&mut self.metrics, &plan.id, 0);
                return Ok(());
            }
        } else {
            let body = completion_zero_reply(&plan, &self.model_id, prompt_tokens);
            conn.reply("200 OK", &body.to_string());
        }
        record_answer(
            &mut self.metrics,
            prompt_tokens as usize,
            0,
            0,
            0,
            conn.token.as_ref(),
        );
        // One request answered however many prompt rows it carried: one line
        // and one histogram set, with a zero prefill and decode span.
        let record = request_record(
            self.rank,
            &plan.id,
            prompt_tokens as usize,
            0,
            0,
            &LaneTiming::default(),
            admitted,
            &RequestTiming {
                enqueued_at,
                ..RequestTiming::default()
            },
            "length",
            crate::serve_log::RequestExtras {
                // A prompt array with `max_tokens: 0` is still the completions
                // route: its canonical body drops the zero budget, so the
                // requested value is passed explicitly rather than letting the
                // record fall back to the chat defaults.
                shape: crate::serve_log::RequestShape::from_body(
                    "completions",
                    &plan.body,
                    plan.request.max_tokens,
                ),
                ..crate::serve_log::RequestExtras::answered(&self.model_id)
            },
            self.self_test
                .as_ref()
                .is_some_and(|state| state.window_active()),
        );
        finish_request(&mut self.metrics, &record);
        Ok(())
    }

    /// A CPU replay's prepared join has no device ladder to stage. Give it the
    /// one-rung placeholder the replay's scripted prefill path understands, so
    /// the commit classifies it as a joining lane exactly like a production
    /// prepared lane.
    #[cfg(test)]
    pub(crate) fn scripted_prefill_ladder(lane: &Live) -> PrefillState {
        let end = lane.ids.len().max(1);
        PrefillState {
            frame: ember_core::Frame::default(),
            reports: vec![crate::contract_stage::Report {
                graph: "prefill64".to_string(),
                skipped: Vec::new(),
                sample: false,
                pending_input: false,
                prompt_start: 0,
                prompt_end: end,
                frame: 0,
                sequence: 1,
                boundary: None,
            }],
            next: 0,
            first_rung: None,
            sentinel_staged: true,
            cohort: 1,
            // The scripted ladder is one rung launched in one call, so it has
            // the whole-ladder property; a CPU replay owns no lookahead
            // ticket, so nothing is prearmed.
            prearmed: None,
            whole_ladder: true,
            staging: Default::default(),
        }
    }
}
/// The API a lane answers with, for the request log's shape.
///
/// A completion-choice lane keeps `LaneReply::Chat` for its shared chat-shaped
/// machinery, so the choice itself identifies `/v1/completions`. Ollama rows are
/// served on the single path, never as a wave lane, so every `Live` chat lane
/// here is the OpenAI chat route.
fn lane_api(lane: &Live) -> &'static str {
    if lane.completion.is_some() {
        return "completions";
    }
    match &lane.reply {
        LaneReply::Chat => "openai-chat",
        LaneReply::Messages { .. } => "anthropic-messages",
        LaneReply::Responses { .. } => "openai-responses",
    }
}

#[cfg(test)]
mod completion_dedup_tests {
    use super::*;

    #[test]
    fn completion_inputs_hash_dedup_preserves_order_and_duplicate_inputs() {
        let serving = crate::serve::tests::replay_dsv41_serving(&[], false);
        let body = serde_json::json!({
            "model": "test",
            "prompt": ["alpha prompt", "beta prompt", "alpha prompt", "gamma prompt", "beta prompt"],
            "max_tokens": 8
        });
        let plan = completion_plan(&serving.tokenizer, &body).expect("plan");
        let inputs = serving
            .completion_inputs(&plan, false)
            .ok()
            .expect("completion inputs");
        assert_eq!(inputs.len(), 5);
        assert_eq!(inputs[0].ids, inputs[2].ids);
        assert_eq!(inputs[1].ids, inputs[4].ids);
        assert_ne!(inputs[0].ids, inputs[1].ids);
        assert_ne!(inputs[0].ids, inputs[3].ids);
    }
}
