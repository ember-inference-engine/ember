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
        lane.release_vision_resources();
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
    pub(super) fn fence_staged_successor(&mut self, lane: &Live) {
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
            && self
                .rank_world()
                .is_some_and(|world| world.degree() > 1 && !world.parallelism().is_dp_ep())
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
        self.drain_pending_async_reply_if_needed();
        if done.len() <= 1 {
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
            return;
        }

        // Pass 1: flush every finished lane's HTTP/SSE reply and close its
        // response immediately before any GPU reply snapshot runs, so clients
        // on lanes `1..K-1` never wait behind lane `0`'s snapshot sync.
        let mut deferred_replies: Vec<Live> = Vec::with_capacity(done.len());
        for mut lane in done {
            if self.lane_failure_waits_for_plan(&lane) {
                self.fence_staged_successor(&lane);
                joining.push(lane);
                continue;
            }
            if lane.gone {
                lives.push(lane);
                continue;
            }
            self.fence_staged_successor(&lane);
            if !lane.holds_world_fact()
                && self.spec_queue.round.as_ref().is_some_and(|queued| {
                    queued.slots == [usize::try_from(lane.slot).unwrap_or(usize::MAX)]
                })
            {
                self.discard_queued_round("lane_ended");
            }
            if lane.holds_world_fact() {
                lives.push(lane);
                continue;
            }
            let mut defer_reply = false;
            self.finish_lane_inner_with_reply_mode(&mut lane, first_error, Some(&mut defer_reply));
            if defer_reply {
                deferred_replies.push(lane);
            } else {
                self.note_ledger_lane_end(&lane);
                self.release_lane_pages(&mut lane);
            }
        }

        // Pass 2: pipeline all eligible reply snapshots behind one stream sync
        // per conflict-free sub-burst while their state rows and KV pages stay pinned.
        if !deferred_replies.is_empty() {
            self.publish_lane_replies_batch(&mut deferred_replies);
        }

        // Pass 3: record ledger end and release remaining unkept KV pages now
        // that every reply snapshot has settled and stored its tail pages.
        for mut lane in deferred_replies {
            self.note_ledger_lane_end(&lane);
            self.release_lane_pages(&mut lane);
        }
    }

    /// Finalize a batch of finished lanes whose client sockets are owned
    /// rank-locally (DP-EP speculative/dense decode steps and post-step
    /// `sweep_done_lanes`), flushing every lane's HTTP/SSE reply and EOF before
    /// pipelining eligible decode-end reply snapshots in one burst
    /// ([`Self::publish_lane_replies_batch`]).
    ///
    /// Unlike [`Self::settle_decoded_lanes`], disconnected (`lane.gone`) and
    /// failed lanes are finalized immediately rather than held for a multi-rank
    /// TP4 step plan; lanes carrying a world fact stay held in `lives`.
    pub(crate) fn settle_finished_lanes(
        &mut self,
        done: Vec<Live>,
        lives: &mut Vec<Live>,
        first_error: &mut Option<anyhow::Error>,
    ) {
        self.drain_pending_async_reply_if_needed();
        let defer_async = self.can_defer_dp_ep_reply_snapshot();
        if done.len() <= 1 && !defer_async {
            for lane in done {
                if let Some(held) = self.finish_lane(lane, first_error) {
                    lives.push(held);
                }
            }
            return;
        }

        // Pass 1: flush every finished lane's HTTP/SSE reply and close its
        // response immediately before any GPU reply snapshot runs, so clients
        // on lanes `1..K-1` never wait behind lane `0`'s snapshot sync.
        let mut deferred_replies: Vec<Live> = Vec::with_capacity(done.len());
        for mut lane in done {
            self.fence_staged_successor(&lane);
            if !lane.holds_world_fact()
                && self.spec_queue.round.as_ref().is_some_and(|queued| {
                    queued.slots == [usize::try_from(lane.slot).unwrap_or(usize::MAX)]
                })
            {
                self.discard_queued_round("lane_ended");
            }
            if lane.holds_world_fact() {
                lives.push(lane);
                continue;
            }
            let mut defer_reply = false;
            self.finish_lane_inner_with_reply_mode(&mut lane, first_error, Some(&mut defer_reply));
            self.note_ledger_lane_end(&lane);
            if defer_reply {
                deferred_replies.push(lane);
            } else {
                self.release_lane_pages(&mut lane);
            }
        }

        // Pass 2: pipeline all eligible reply snapshots behind one stream sync
        // per conflict-free sub-burst (or event-fenced asynchronously under
        // multi-rank DP-EP) while their state rows and KV pages stay pinned.
        if !deferred_replies.is_empty() {
            if defer_async {
                self.publish_lane_replies_batch_async(&mut deferred_replies);
            } else {
                self.publish_lane_replies_batch(&mut deferred_replies);
            }
        }

        // Pass 3: release remaining unkept KV pages for lanes whose reply
        // snapshot settled synchronously (deferred async lanes release their
        // pages when `poll_async_reply_snapshots` / drain completes).
        for mut lane in deferred_replies {
            self.release_lane_pages(&mut lane);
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
    #[allow(clippy::too_many_arguments)]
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
        self.capture_native_failure_with_provenance(
            req,
            out,
            model,
            max_tokens,
            error_class,
            request_id,
            session,
            frame_outcome,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn capture_native_failure_with_provenance(
        &self,
        req: &serde_json::Value,
        out: &[u32],
        model: &str,
        max_tokens: u64,
        error_class: &str,
        request_id: &str,
        session: Option<&str>,
        frame_outcome: &str,
        token_provenance: Option<&crate::dogfood::TokenProvenanceLog>,
    ) -> Option<String> {
        if self
            .self_test
            .as_ref()
            .is_some_and(|state| state.window_active())
        {
            return None;
        }
        let capture = self.capture.as_ref()?;
        let raw = self.tokenizer.decode_visible(out).unwrap_or_default();
        capture.capture_failure(
            model,
            req,
            max_tokens,
            &raw,
            out,
            error_class,
            request_id,
            session,
            Some(frame_outcome),
            token_provenance,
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
        if let Some(refusal) = err.downcast_ref::<NativeToolRefusal>() {
            self.capture_native_error(
                req,
                out,
                &self.model_id,
                max_tokens,
                refusal,
                request_id,
                session,
                None,
            );
        }
    }

    /// Prefer the refusing publication over the caller's output: a direct
    /// sink can unwind without a vector, and a deferred lane can advance.
    #[allow(clippy::too_many_arguments)]
    fn capture_native_error(
        &self,
        req: &serde_json::Value,
        out: &[u32],
        model: &str,
        max_tokens: u64,
        refusal: &NativeToolRefusal,
        request_id: &str,
        session: Option<&str>,
        token_provenance: Option<&crate::dogfood::TokenProvenanceLog>,
    ) -> Option<String> {
        if self
            .self_test
            .as_ref()
            .is_some_and(|state| state.window_active())
        {
            return None;
        }
        let capture = self.capture.as_ref()?;
        let out = refusal.generated_token_ids.as_deref().unwrap_or(out);
        let decoded;
        let raw = match refusal.raw_completion.as_deref() {
            Some(raw) => raw,
            None => {
                decoded = self.tokenizer.decode_visible(out).unwrap_or_default();
                &decoded
            }
        };
        capture.capture_failure(
            model,
            req,
            max_tokens,
            raw,
            out,
            "native_tool_parse",
            request_id,
            session,
            Some("error"),
            token_provenance,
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
        let refusal = err.downcast_ref::<NativeToolRefusal>();
        let native_class = refusal.map(NativeToolRefusal::error_class);
        let error_class = native_class.unwrap_or("terminal_error");
        // Emit the concrete failure cause immediately at failure time so
        // operators never see silent `[ request ] ... finish error` lines or
        // wait for a long DP-EP epoch to drain (or lose diagnostics on SIGINT).
        serve_err!(
            "{}",
            format_failed_lane_log_line(self.rank, lane, error_class, err)
        );
        let mut facts = FrameFacts::default();
        let bundle = if let Some(refusal) = refusal {
            facts.frame_outcome = Some("error");
            lane.failure_bundle.clone().or_else(|| {
                self.capture_native_error(
                    &lane.req,
                    &lane.out,
                    &lane.chunk.model,
                    u64::from(lane.budget),
                    refusal,
                    lane.public_id(),
                    lane.session.as_deref(),
                    lane.native.as_ref().and_then(|n| n.provenance.as_deref()),
                )
            })
        } else {
            lane.failure_bundle.clone()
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
                Some(error_class),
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
        let mut usage = protocols::chat_usage(
            lane.ids.len() as u64,
            completion,
            lane.reported_cached_tokens() as u64,
            chat_reasoning_tokens_for_reply(&self.tokenizer, &lane.out, reasoning.as_deref()),
        );
        if lane.media.image_tokens > 0 {
            usage["prompt_tokens_details"]["image_tokens"] =
                serde_json::json!(lane.media.image_tokens);
        }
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
        let reported_cached = lane.reported_cached_tokens();
        record_answer(
            &mut self.metrics,
            lane.ids.len(),
            lane.out.len(),
            reported_cached,
            usize::from(lane.had_images),
            lane.sink.token(),
        );
        record_timing(&mut self.metrics, &lane.timing, lane.started);
        let record = request_record(
            self.rank,
            lane.public_id(),
            lane.ids.len(),
            reported_cached,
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
        let reported_cached = lane.reported_cached_tokens();
        let finish_mode = self
            .rank_world_ref()
            .and_then(|w| w.dual_mode())
            .map(|dm| dm.active_mode());
        let exec_mode = format_exec_mode(lane.per_request.admit_exec_mode, finish_mode);
        let (prefix_source, prefix_miss_reason) = resolve_prefix_attribution(
            lane.ids.len(),
            reported_cached,
            lane.host_origin.is_some(),
            lane.per_request.peer_hydrated,
            lane.hit_refused,
            lane.prefix_view,
            lane.per_request.peer_best_tokens,
        );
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
            shape: {
                let mut shape =
                    crate::serve_log::RequestShape::from_body(lane_api(lane), &lane.req, None);
                // When the raw-byte Responses cache elided `"tools"` from the
                // canonical chat body, recover the declared count from the
                // validated `ResponsesPlan.tools` slice.
                if shape.tools_declared == 0 {
                    if let LaneReply::Responses { plan, .. } = &lane.reply {
                        if let Some(tools) = plan.tools.as_deref() {
                            shape.tools_declared = u32::try_from(tools.len()).unwrap_or(u32::MAX);
                        }
                    }
                }
                shape
            },
            // The `Continue` policy is the exact-turn restore; a hit under it
            // is the reply-continue the digest counts. Evidence alone (no hit)
            // is not a hit.
            reply_continue_hit: self.continue_allowed() && lane.exact_end_ok && reported_cached > 0,
            exec_mode,
            prefix_source,
            prefix_miss_reason,
            peer_best_tokens: lane.per_request.peer_best_tokens,
            peer_best_rank: lane.per_request.peer_best_rank,
        }
    }

    /// Record a lane whose client disconnected before its tail. The
    /// `[ request ]` line and the HTTP histograms stay silent for this case
    /// (the historical contract); the in-memory digest still counts the cut
    /// turn and the JSONL log writes it when `--request-log` is on.
    pub(crate) fn log_cut_lane(&mut self, lane: &mut Live) {
        let record = request_record(
            self.rank,
            lane.public_id(),
            lane.ids.len(),
            lane.reported_cached_tokens(),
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
    ///
    /// The **prefill** is what a checkpoint needs, not a clean generated tail.
    /// A lane whose native tool call is cut by the token cap still prefilled
    /// every prompt token and snapshotted the same prompt boundary, so its
    /// checkpoint is as usable as a clean finish's. `finish_lane_inner` calls
    /// this on that failure too; before it did, a `finish error` turn published
    /// nothing and the conversation's next turn re-prefilled the whole prompt
    /// (#603 c30159: 15/25 C1 turns on the default arm, 26.0 % of the phase's
    /// prompt tokens).
    /// Release a lane's prefix pin / ticket on failure, abort, or cut.
    ///
    /// If early post-prefill publication already stored the prompt checkpoint
    /// and closed the admission ticket/reservation, release only the reader pin
    /// on `early_prefix_slot`. Otherwise run the standard `prefix_abandon`.
    pub(crate) fn abandon_lane_prefix(&mut self, lane: &mut Live) {
        self.release_dual_checkpoint(lane);
        if let Some(slot) = lane.early_prefix_slot.take() {
            self.release_prefix(slot);
            if let Some(ticket) = lane.prefix_ticket.take() {
                let _ = self.prefix_hook.release(ticket);
            }
        } else {
            self.prefix_abandon(
                lane.prefix_ticket.take(),
                lane.resume.prefix_slot,
                lane.resume.snapshot_slot,
            );
        }
    }

    /// Publish every world-agreed, post-prefill lane's immutable whole-page
    /// prompt prefix on a pooled boot so concurrent waves can share those KV
    /// pages immediately instead of duplicating them until decode finishes.
    pub(crate) fn publish_early_prefill_prefixes(&mut self, lives: &mut [Live]) {
        if self.kv_pool.is_none()
            || (!self.session_cache && !self.prefix_cache)
            || !self.can_keep_cut_checkpoint()
        {
            return;
        }
        for lane in lives.iter_mut() {
            let _ = self.publish_early_prefill_prefix(lane);
        }
    }

    /// Early post-prefill shared-prefix publication for a single pooled lane.
    ///
    /// Moves whole immutable prefix pages (`0..stored_pages`) out of
    /// `lane.pool_lease` into `CachedPrefix` and immediately pins that entry
    /// via `claim_reader()` (`in_use = true`, `row_reuse_inflight = false`),
    /// leaving any partial tail page and decode suffix pages in
    /// `lane.pool_lease`. Eviction cannot reclaim the pinned entry while `lane`
    /// keeps decoding, while `may_share_reader()` is immediately `true` so
    /// concurrent incoming requests attach as shared readers with zero
    /// duplicate KV pages. `lane.resume.prefix_len` is left untouched so
    /// client `cached_tokens` usage reporting is unchanged.
    fn lane_has_remaining_snapshot(&self, lane: &Live) -> bool {
        let graph_index = self.dp_ep_graph_index();
        let has_snap = |reports: &[crate::contract_stage::Report], next: usize| {
            reports.get(next..).is_some_and(|tail| {
                tail.iter().any(|r| {
                    let info = graph_index.resolve(&r.graph);
                    info.is_state_transfer
                        && !graph_index.is_init_or_restore(&r.graph)
                        && !graph_index.is_resume_rung(&r.graph)
                })
            })
        };
        lane.mtp_prefill
            .as_ref()
            .is_some_and(|st| has_snap(&st.reports, st.next))
            || lane
                .prefill
                .as_ref()
                .is_some_and(|st| has_snap(&st.reports, st.next))
    }

    pub(crate) fn publish_early_prefill_prefix(&mut self, lane: &mut Live) -> bool {
        if lane.sharded_kv_active
            || self.kv_pool.is_none()
            || (!self.session_cache && !self.prefix_cache)
            || !self.can_keep_cut_checkpoint()
        {
            return false;
        }
        if let Some(published) = self.publish_dual_checkpoint_early(lane) {
            return published;
        }
        let page_tokens = self.page_tokens.max(1);
        let prefill_active = lane.prefill.is_some() || lane.mtp_prefill.is_some();
        let effective_boundary = lane
            .cache_boundary
            .max(lane.mtp_prefill.as_ref().map_or(0, |st| st.cache_boundary));
        let mid_prefill_pioneer = prefill_active
            && lane.resume.prefix_len == 0
            && lane.cold_reply_head
            && !lane.exact_end_ok
            && lane
                .shared_head_pioneer
                .is_some_and(|key| effective_boundary >= key.boundary)
            && !self.lane_has_remaining_snapshot(lane);
        if lane.cache_bypass()
            || lane.had_images
            || lane.early_prefix_attempted
            || lane.done
            || lane.gone
            || lane.failure.is_some()
            || lane.completion.is_some()
            || lane.holds_world_fact()
            || lane.host_return_pending()
            || (prefill_active && !mid_prefill_pioneer)
            || lane.hit_refused
            || lane.restore_refused()
            || lane.pool_lease.is_none()
            || !self.snapshot_row_storable(lane.resume.snapshot_slot)
        {
            return false;
        }
        // A completed exact full-prompt hit never runs a prompt-end `snapshot*`
        // rung (`cache_boundary <= prefix_len == ids.len()`), yet chain-hit
        // admission reserved a separate physical hot ring row (`snapshot_slot`)
        // to cover restore-refusal fallback. Once restore + resume finish,
        // release that empty hot row immediately (keeping `prefix_slot` pinned
        // until decode finishes) so C512 exact hits do not hold 128 hot rows
        // empty for the entire decode lifetime.
        if lane.resume.prefix_len > 0
            && lane.resume.prefix_len == lane.ids.len()
            && lane.cache_boundary <= lane.resume.prefix_len
            && lane.resume.prefix_slot != lane.resume.snapshot_slot
            && self.reserved_snapshots.contains(&lane.resume.snapshot_slot)
            && self.cached_slot_covers(lane.resume.prefix_slot, lane.ids.len())
        {
            lane.early_prefix_attempted = true;
            let cache_owner = lane.per_request.cache_owner;
            if cache_owner != 0 {
                self.cache_events.set_owner(cache_owner);
            }
            self.prefix_finish_hit(
                lane.prefix_ticket.take(),
                lane.resume.prefix_len,
                lane.resume.prefix_slot,
                lane.resume.snapshot_slot,
            );
            if self
                .cached
                .mutate_metadata_by_slot_ret(
                    lane.resume.prefix_slot,
                    &mut self.resident_chain_index,
                    CachedPrefix::claim_reader,
                )
                .is_some()
            {
                lane.early_prefix_slot = Some(lane.resume.prefix_slot);
            } else {
                lane.cache_boundary = 0;
                lane.resume.prefix_slot = -1;
                lane.resume.snapshot_slot = -1;
            }
            if cache_owner != 0 {
                self.cache_events.end_owner(cache_owner);
            }
            return false;
        }
        let exact_subpage = self.session_cache
            && self.continue_allowed()
            && effective_boundary > 0
            && (effective_boundary == lane.ids.len()
                || effective_boundary <= lane.session_boundary);
        if (effective_boundary < page_tokens && !exact_subpage)
            || effective_boundary <= lane.resume.prefix_len
        {
            return false;
        }
        // Held world facts, unfinished prefill and pending returns above may
        // become ready later. Once eligible, try only once: a duplicate head
        // must not rebuild the same store keys and touch its LRU every round.
        lane.early_prefix_attempted = true;
        if self.prefix_boot.is_none() {
            return false;
        }
        let state_arm = if lane.mtp_prefill.is_some() {
            StateArm::Speculative
        } else {
            lane_state_arm(lane)
        };
        let dense_structural = lane.prefill_cohort > 1 && state_arm == StateArm::Dense;

        if lane.resume.prefix_len == 0 {
            let usable = if self.session_cache {
                let Some(span) = session_store_span_at(
                    lane.ids.len(),
                    effective_boundary,
                    lane.session_boundary,
                    self.page_tokens,
                    self.prefix_exact(true),
                ) else {
                    return false;
                };
                span
            } else {
                let Some(span) = storable_span(
                    self.prefix_cache,
                    false,
                    false,
                    lane.ids.len(),
                    self.page_tokens,
                ) else {
                    return false;
                };
                if self.mtp && span != effective_boundary {
                    return false;
                }
                span
            };
            let stored_pages = usable / page_tokens;
            let unaligned_subpage = self.session_cache
                && self.continue_allowed()
                && (usable == lane.ids.len() || usable <= lane.session_boundary);
            if (stored_pages == 0 && !unaligned_subpage) || lane.pages.len() < stored_pages {
                return false;
            }
            // Only publish a cold miss early when no chain parent already exists:
            // if a chain parent exists, `insert_checkpoint_releasing_with_victims_and_chain`
            // drops the duplicate `0..parent_pages` from `lane.pool_lease`, which
            // this still-decoding lane's device page table is actively reading.
            // A sub-page entry (`stored_pages == 0`) drops 0 pages and is always safe.
            if self.session_cache
                && stored_pages > 0
                && self
                    .has_chain_parent_for_span(
                        &lane.ids,
                        usable,
                        lane.reasoning_expected,
                        state_arm,
                        lane.cache_salt,
                    )
                    .unwrap_or(true)
            {
                return false;
            }
            let cache_owner = lane.per_request.cache_owner;
            if cache_owner != 0 {
                self.cache_events.set_owner(cache_owner);
            }
            let store_started = self.cache_events.enabled().then(std::time::Instant::now);
            self.cache_events.last_store_suppressed = None;
            let stored = self.prefix_store_with_dense_and_salt_shared(
                &lane.ids,
                effective_boundary,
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
                lane.cache_salt,
            );
            if stored {
                let stored_slot = lane.resume.snapshot_slot;
                self.note_session_slot(lane.session.as_deref(), lane.cache_salt, stored_slot);
                lane.cache_boundary = lane.cache_boundary.max(effective_boundary);
                if let Some((tag, pages)) = self.cached.mutate_metadata_by_slot_ret(
                    stored_slot,
                    &mut self.resident_chain_index,
                    |entry| {
                        entry.claim_reader();
                        (
                            entry.lease.as_ref().map_or(0, PageLease::tag),
                            entry.pages.len(),
                        )
                    },
                ) {
                    lane.prefix_tag = tag;
                    lane.published_prefix_pages = pages;
                    lane.early_prefix_slot = Some(stored_slot);
                }
                self.prefix_finish_miss(lane.prefix_ticket.take(), true, stored_slot);
                self.stamp_snapshot_writer(stored_slot, lane.slot, lane.resume.generation);
                self.note_trailing_anchor_committed(
                    stored_slot,
                    &lane.ids,
                    lane.probed_trailing_anchor.take(),
                    lane.suppressed_trailing_anchor.take(),
                );
                if let Some(started) = store_started {
                    let (span, origin) = self
                        .cached_entry_by_slot(stored_slot)
                        .map_or((lane.cache_boundary, None), |entry| {
                            (entry.key.span(), entry.host_origin)
                        });
                    self.cache_record_store(
                        cache_owner,
                        true,
                        None,
                        stored_slot,
                        span,
                        origin,
                        u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
                    );
                }
                if lane.early_prefix_slot.is_none() {
                    lane.cache_boundary = 0;
                    lane.resume.snapshot_slot = -1;
                }
            }
            if cache_owner != 0 {
                self.cache_events.end_owner(cache_owner);
            }
            return stored;
        }

        // Pooled `--session-cache` chain hit extension: `prefix_slot != snapshot_slot`
        // guarantees `lease_offset == 0` (parent pages stay identical, tail pages
        // adopt the parent's tag).
        if !self.session_cache || lane.resume.prefix_slot == lane.resume.snapshot_slot {
            return false;
        }
        let Some(source_pages) = self
            .cached_entry_by_slot_matching(lane.resume.prefix_slot, |entry| {
                !entry.poisoned && entry.in_chain()
            })
            .map(|entry| entry.pages.len())
        else {
            return false;
        };
        let Some(span) = session_store_span_at(
            lane.ids.len(),
            lane.cache_boundary,
            lane.session_boundary,
            self.page_tokens,
            self.prefix_exact(true),
        ) else {
            return false;
        };
        let exact_unaligned_child = self.continue_allowed()
            && (span == lane.ids.len() || span <= lane.session_boundary)
            && !span.is_multiple_of(page_tokens)
            && span > lane.resume.prefix_len;
        if span / page_tokens <= source_pages && !exact_unaligned_child {
            return false;
        }
        let cache_owner = lane.per_request.cache_owner;
        if cache_owner != 0 {
            self.cache_events.set_owner(cache_owner);
        }
        self.cache_events.last_store_suppressed = None;
        let published = self.prefix_finish_hit_session_with_dense_and_salt_shared(
            lane.prefix_ticket.take(),
            lane.resume.prefix_len,
            lane.resume.prefix_slot,
            lane.resume.snapshot_slot,
            &lane.ids,
            lane.cache_boundary,
            lane.session_boundary,
            &lane.pages,
            lane.pool_lease.as_mut(),
            lane.reasoning_expected,
            false,
            state_arm,
            dense_structural,
            lane.cache_salt,
        );
        if published {
            let stored_slot = lane.resume.snapshot_slot;
            self.note_session_slot(lane.session.as_deref(), lane.cache_salt, stored_slot);
            if let Some((tag, pages)) = self.cached.mutate_metadata_by_slot_ret(
                stored_slot,
                &mut self.resident_chain_index,
                |entry| {
                    entry.claim_reader();
                    (
                        entry.lease.as_ref().map_or(0, PageLease::tag),
                        entry.pages.len(),
                    )
                },
            ) {
                lane.prefix_tag = tag;
                lane.published_prefix_pages = pages;
                lane.early_prefix_slot = Some(stored_slot);
            }
            self.stamp_snapshot_writer(stored_slot, lane.slot, lane.resume.generation);
            self.note_trailing_anchor_committed(
                stored_slot,
                &lane.ids,
                lane.probed_trailing_anchor.take(),
                lane.suppressed_trailing_anchor.take(),
            );
            if lane.early_prefix_slot.is_none() {
                lane.cache_boundary = 0;
                lane.resume.prefix_slot = -1;
                lane.resume.snapshot_slot = -1;
            }
        } else if self
            .cached
            .mutate_metadata_by_slot_ret(
                lane.resume.prefix_slot,
                &mut self.resident_chain_index,
                CachedPrefix::claim_reader,
            )
            .is_some()
        {
            // `prefix_finish_hit_session_with_dense` already closed the ticket
            // and unpinned `prefix_slot`; re-pin it until this lane finishes
            // decoding from its pages.
            lane.early_prefix_slot = Some(lane.resume.prefix_slot);
        } else {
            // `prefix_finish_hit_session_with_dense` already released
            // `lane.resume.snapshot_slot`, unpinned `prefix_slot`, and closed
            // the ticket; if `prefix_slot` is also gone, clear `cache_boundary`
            // and detach both row ids so decode-end `publish_lane_prefix` /
            // `abandon_lane_prefix` never retry into or double-release another
            // lane's reused row.
            lane.cache_boundary = 0;
            lane.resume.prefix_slot = -1;
            lane.resume.snapshot_slot = -1;
        }
        if cache_owner != 0 {
            self.cache_events.end_owner(cache_owner);
        }
        published
    }

    pub(crate) fn publish_lane_prefix(&mut self, lane: &mut Live) {
        if let Some(slot) = lane.early_prefix_slot.take() {
            self.release_dual_checkpoint(lane);
            self.release_prefix(slot);
            if let Some(ticket) = lane.prefix_ticket.take() {
                let _ = self.prefix_hook.release(ticket);
            }
            return;
        }
        if self.publish_dual_checkpoint_final(lane) {
            return;
        }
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
        let published = if lane.cache_bypass() || lane.sharded_kv_active {
            self.suppress_session_store(
                lane.resume.snapshot_slot,
                if lane.sharded_kv_active {
                    "sharded_kv_active"
                } else {
                    "test_bypass"
                },
            );
            if lane.resume.prefix_len > 0 {
                self.prefix_finish_hit(
                    lane.prefix_ticket.take(),
                    lane.resume.prefix_len,
                    lane.resume.prefix_slot,
                    lane.resume.snapshot_slot,
                );
            } else {
                self.prefix_finish_miss(
                    lane.prefix_ticket.take(),
                    false,
                    lane.resume.snapshot_slot,
                );
            }
            false
        } else if lane.had_images {
            // Image turns bypass the text-only prefix cache (`storable_span`
            // rejects `!images.is_empty()`); release any reserved snapshot row
            // without publishing a text-only entry.
            self.prefix_finish_miss(lane.prefix_ticket.take(), false, lane.resume.snapshot_slot);
            false
        } else if lane.resume.prefix_len > 0 {
            self.prefix_finish_hit_session_with_dense_and_salt_shared(
                lane.prefix_ticket.take(),
                lane.resume.prefix_len,
                lane.resume.prefix_slot,
                lane.resume.snapshot_slot,
                &lane.ids,
                lane.cache_boundary,
                lane.session_boundary,
                &lane.pages,
                lane.pool_lease.as_mut(),
                lane.reasoning_expected,
                // Image lanes are already handled in the branch above, so every
                // lane reaching this finalizer is text-only.
                false,
                state_arm,
                dense_structural,
                lane.cache_salt,
            )
        } else {
            let stored = self.prefix_store_with_dense_and_salt_shared(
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
                lane.cache_salt,
            );
            if lane.hit_refused {
                // The admitted ticket was a hit and the replacement full
                // prefill is what completed: close it as a release, never as a
                // miss (`prefix_hook` I4), and unpin the admitted source slot
                // the re-plan removed from `resume`.
                self.finish_prefix_refused(
                    lane.prefix_ticket.take(),
                    lane.resume.prefix_slot,
                    lane.resume.snapshot_slot,
                );
            } else {
                self.prefix_finish_miss(
                    lane.prefix_ticket.take(),
                    stored,
                    lane.resume.snapshot_slot,
                );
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
                    .cached_entry_by_slot(lane.resume.snapshot_slot)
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
            self.note_session_slot(
                lane.session.as_deref(),
                lane.cache_salt,
                lane.resume.snapshot_slot,
            );
            self.stamp_snapshot_writer(
                lane.resume.snapshot_slot,
                lane.slot,
                lane.resume.generation,
            );
            self.note_trailing_anchor_committed(
                lane.resume.snapshot_slot,
                &lane.ids,
                lane.probed_trailing_anchor.take(),
                lane.suppressed_trailing_anchor.take(),
            );
        }
        if cache_owner != 0 {
            self.cache_events.end_owner(cache_owner);
        }
    }

    /// Whether `self.cached` currently holds any chain parent strictly shorter
    /// than `span` for `ids[..span]`, using `ResidentChainIndex::find_chain_parent_slot`
    /// (`O(P)`) and reusing the admission `BlockChain` for `&ids` when present in
    /// `prompt_tokens` so no redundant SHA-256 hashing runs on the prefix.
    ///
    /// Returns `None` if `store_key_with_salt_shared` refuses the store key
    /// (e.g. missing/unknown boot identity or invalid `span`); otherwise `Some(has_parent)`.
    pub(crate) fn has_chain_parent_for_span(
        &mut self,
        ids: &std::sync::Arc<Vec<u32>>,
        span: usize,
        reasoning_expected: bool,
        state_arm: StateArm,
        cache_salt: Option<crate::prefix_cache::CacheSalt>,
    ) -> Option<bool> {
        let boot = self.prefix_boot.as_ref()?;
        let key = store_key_with_salt_shared(
            boot,
            ids,
            reasoning_expected,
            &self.render,
            span,
            cache_salt,
        )?;
        if self.cached.is_empty() {
            return Some(false);
        }
        let page = self.page_tokens.max(1);
        let domain = key.domain_digest();
        let chain = self
            .prompt_tokens
            .try_lock()
            .ok()
            .and_then(|cache| cache.exact_chain(ids, page, domain))
            .unwrap_or_else(|| {
                crate::prompt_token_cache::PromptTokenCache::chain_for_mutex(
                    &self.prompt_tokens,
                    key.prefix.tokens.as_slice(),
                    page,
                    domain,
                )
            });
        Some(
            self.resident_chain_index
                .find_chain_parent_slot(
                    &self.cached,
                    page,
                    &key,
                    &ids[..span],
                    state_arm,
                    Some(chain.as_ref()),
                )
                .is_some(),
        )
    }

    pub(super) fn stamp_snapshot_writer(&mut self, row: i64, slot: i64, generation: i64) {
        self.trailing_anchor_gate.forget_slot(row);
        self.cached
            .mutate_metadata_by_slot(row, &mut self.resident_chain_index, |entry| {
                // An in-place extension publishes a new endpoint; it must not
                // carry the restored source's old manifest into another vote.
                entry.host_origin = None;
                entry.writer = Some((slot, generation));
            });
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
    /// whole prompt (#603 c30159).
    ///
    /// A request whose `ember_test.session_cache` is `false` never reaches the
    /// store: its cacheless ladder leaves no checkpoint, and publishing one
    /// would hand the next request an entry this request was told not to make.
    /// The ticket still closes as a suppressed miss so the row and its
    /// reservation return.
    #[allow(clippy::too_many_arguments, dead_code)]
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
        self.publish_request_prefix_with_salt(
            ticket,
            resume,
            ids,
            cache_boundary,
            session_boundary,
            images,
            audio,
            pages,
            lease,
            page_count,
            reasoning_expected,
            arm,
            hit_refused,
            test,
            cache_owner,
            None,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn publish_request_prefix_with_salt(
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
        cache_salt: Option<crate::prefix_cache::CacheSalt>,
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
            self.prefix_finish_hit_session_with_salt(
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
                cache_salt,
            )
        } else {
            let stored = if test.bypasses_cache() {
                self.suppress_session_store(resume.snapshot_slot, "test_bypass")
            } else {
                self.prefix_store_with_salt(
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
                    cache_salt,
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
                    .cached_entry_by_slot(resume.snapshot_slot)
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

    pub(super) fn settle_cut_lane(&mut self, lane: &mut Live) {
        if let Some(slot) = lane.early_prefix_slot.take() {
            self.release_dual_checkpoint(lane);
            self.release_prefix(slot);
            if let Some(ticket) = lane.prefix_ticket.take() {
                let _ = self.prefix_hook.release(ticket);
            }
        } else if lane.cut_keeps_checkpoint() && self.can_keep_cut_checkpoint() {
            self.publish_lane_prefix(lane);
        } else {
            self.abandon_lane_prefix(lane);
        }
    }

    pub(crate) fn finish_lane_inner(
        &mut self,
        lane: &mut Live,
        first_error: &mut Option<anyhow::Error>,
    ) {
        self.finish_lane_inner_with_reply_mode(lane, first_error, None);
    }

    fn finish_lane_inner_with_reply_mode(
        &mut self,
        lane: &mut Live,
        first_error: &mut Option<anyhow::Error>,
        defer_reply: Option<&mut bool>,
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
            if e.downcast_ref::<PageTagMismatch>().is_some() {
                if let Some(slot) = lane.active_prefix_slot() {
                    self.invalidate_prefix_entry(slot, "a page-tag mismatch");
                }
            }
            // The refusal ends this request, not the wave. Abandon its ticket
            // and both leases exactly like a dense per-lane failure; using
            // `release_prefix(prefix_slot)` alone would leave the ticket open
            // and unpin by the wrong key. A native tool mistake no longer
            // reaches this arm: its turn finished normally below.
            self.abandon_lane_prefix(lane);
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
            self.abandon_lane_prefix(lane);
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
                self.abandon_lane_prefix(lane);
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
                    note_offline_completion(&mut self.metrics, lane.public_id(), lane.out.len());
                    return;
                }
                self.abandon_lane_prefix(lane);
                self.answer_failed_lane(lane, &e);
                if first_error.is_none() {
                    *first_error = Some(e);
                }
                return;
            }
        }
        self.note_lane_witness(lane);
        lane.note_token_output(std::time::Instant::now());
        let LaneFinished {
            body: resp,
            raw_body,
            finish,
            tail,
            tail_bytes,
            anomaly,
            stopped_by_string,
            deferred_prompt_token_ids,
            deferred_logprobs_json,
            tool_calls_override,
            frame_markers_override,
            reasoning_tokens_override,
        } = match self.finish_reply_for_publication(lane, elapsed) {
            Ok(finished) => finished,
            Err(e) => {
                self.abandon_lane_prefix(lane);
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
        trace_completion(lane.public_id(), &lane.out);
        // A completed lane closes its ticket here. A restore is a confirmed hit;
        // a full prefill is a completed miss and may have stored its span. The
        // entry either path leaves carries the arm this lane's prefill staged.
        self.publish_lane_prefix(lane);
        let tool_calls =
            tool_calls_override.unwrap_or_else(|| crate::serve_log::reply_tool_calls(&resp));
        let reasoning = reasoning_tokens_override
            .unwrap_or_else(|| crate::serve_log::reply_reasoning_tokens(&resp));
        // A tool-call mistake the answer passed through is a normal 200 with
        // its own request-log class and a replayable failure bundle. It never
        // changes the body or the transport.
        let anomaly_class = anomaly.map(native_anomaly_class);
        let frame_markers = frame_markers_override
            .unwrap_or_else(|| crate::serve::native::reply_frame_markers(&resp));
        let mut facts = FrameFacts {
            frame_markers,
            ..FrameFacts::default()
        };
        let bundle = if let Some(class) = anomaly_class {
            let outcome = native_frame_outcome(tool_calls, frame_markers);
            facts.frame_outcome = Some(outcome);
            self.capture_native_failure_with_provenance(
                &lane.req,
                &lane.out,
                &lane.chunk.model,
                u64::from(lane.budget),
                class,
                lane.public_id(),
                lane.session.as_deref(),
                outcome,
                lane.native.as_ref().and_then(|n| n.provenance.as_deref()),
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
            if let Some(wire) = raw_body {
                lane.sink.reply(final_route, "200 OK", &wire);
            } else {
                let wire = super::wire::serialize_chat_reply_body_with_logprobs(
                    &resp,
                    deferred_prompt_token_ids.then_some(lane.ids.as_slice()),
                    deferred_logprobs_json.as_deref(),
                );
                lane.sink.reply(final_route, "200 OK", &wire);
            }
        } else if !lane.gone {
            let res = if let Some(bytes) = tail_bytes {
                lane.sink.send(final_route, bytes)
            } else {
                publish_stream_tail(lane, final_route, &resp, tail.as_deref())
            };
            if let Err(e) = res {
                serve_err!("[  warn  ] client left before the stream ended: {e}");
            }
        }
        // Keep the decode end under the prompt checkpoint (P, or the shared
        // head on a cold start). The answer is queued and the lane still owns
        // the state row and pages needed for the snapshot.
        if let Some(deferred) = defer_reply {
            if self.reply_continue_allowed() && lane.mtp.is_some() && !lane.sharded_kv_active {
                // End a close-delimited response immediately before any sibling
                // lane's GPU reply snapshot begins.
                lane.sink.end_response();
                *deferred = true;
            }
        } else if !lane.sharded_kv_active {
            self.publish_lane_reply(lane);
        }
    }

    /// Render one finished lane's answer in its own wire shape.
    ///
    /// Messages and Responses share their single-request projections, including
    /// the protocol terminal events. Only chat carries the `ember` extension.
    #[cfg(test)]
    pub(crate) fn finish_reply(&mut self, lane: &mut Live, elapsed: f64) -> Result<LaneFinished> {
        self.finish_reply_inner(lane, elapsed, false, false)
    }

    fn finish_reply_for_publication(
        &mut self,
        lane: &mut Live,
        elapsed: f64,
    ) -> Result<LaneFinished> {
        let allow_sse_tail =
            lane.streaming && matches!(lane.reply, LaneReply::Chat) && lane.sent_role && !lane.tool;
        self.finish_reply_inner(lane, elapsed, allow_sse_tail, true)
    }

    fn finish_reply_inner(
        &mut self,
        lane: &mut Live,
        elapsed: f64,
        allow_sse_tail: bool,
        direct_wire: bool,
    ) -> Result<LaneFinished> {
        // Bound once: the protocol arms below borrow `lane.reply` mutably and
        // may build their stream state from these values.
        let ids_len = lane.ids.len() as u64;
        let reported_cached = lane.reported_cached_tokens();
        let cached = reported_cached as u64;
        let usage_generated = lane.usage_generated();
        let native_config = lane.native.as_ref().map(|s| s.parser.shared_config());
        let tool_streamed = lane.native.as_ref().is_some_and(|s| s.saw_tool);
        match &mut lane.reply {
            LaneReply::Chat => {
                let stream_tail = allow_sse_tail.then_some(super::chat::StreamTailMode {
                    include_usage: lane.include_usage,
                    tool_streamed,
                });
                let streamed = lane.streaming.then_some(super::chat::StreamedFinish {
                    publication: &lane.publication,
                    native: lane.native.as_mut(),
                    reasoning_expected: lane.reasoning_expected,
                    cached_stops: lane.publication.cached_stops.as_deref(),
                });
                let mut reported_resume = lane.resume;
                reported_resume.prefix_len = reported_cached;
                if direct_wire {
                    if let Some(tail_mode) = stream_tail {
                        let mut tail = super::wire::chat_reply_stream_tail_typed(
                            self,
                            &self.tokenizer,
                            &lane.req,
                            &lane.chunk.id,
                            &lane.stamp,
                            &lane.ids,
                            &lane.out,
                            &reported_resume,
                            lane.stopped,
                            lane.eos,
                            usage_generated,
                            lane.logprobs.as_ref(),
                            &lane.logprob_entries,
                            elapsed,
                            &lane.media,
                            native_config,
                            lane.reasoning_expected,
                            streamed,
                            tail_mode,
                        )?;
                        tail.finish_detail = lane.finish_detail;
                        if let Some(ref mut ember) = tail.ember {
                            // The world front buffers a multi-rank reply, so the client
                            // cannot see first-token timing on the wire. Report the rank's
                            // own publication clock in the extension block; a streaming
                            // single-rank client sees the same numbers beside its SSE
                            // timestamps.
                            ember.ttft_ms = lane.timing.ttft_ms(lane.started);
                            ember.prefix = lane.prefix_view;
                        }
                        let timings = lane.include_timings.then(|| {
                            RequestTimings::from_parts(
                                &lane.per_request,
                                &lane.timing,
                                lane.started,
                                std::time::Instant::now(),
                                ids_len,
                                cached,
                                tail.usage.completion_tokens,
                            )
                        });
                        let tail_bytes = if lane.gone {
                            None
                        } else {
                            let mut bytes = lane.sink.frame();
                            super::wire::write_typed_sse_tail_with_itl_into(
                                &mut bytes,
                                &tail,
                                &lane.media,
                                &lane.chunk,
                                lane.sent_role,
                                lane.include_usage,
                                lane.continuous_usage_stats,
                                tool_streamed,
                                timings.as_ref(),
                                &lane.timing.itl_ms,
                            );
                            write_sse_done(&mut bytes)
                                .expect("writing to the frame buffer cannot fail");
                            Some(bytes)
                        };
                        return Ok(LaneFinished {
                            body: serde_json::Value::Null,
                            raw_body: None,
                            finish: tail.finish_reason.into_owned(),
                            tail: None,
                            tail_bytes,
                            anomaly: tail.anomaly,
                            stopped_by_string: tail.stopped_by_string,
                            deferred_prompt_token_ids: false,
                            deferred_logprobs_json: None,
                            tool_calls_override: Some(tail.tool_calls_count),
                            frame_markers_override: Some(tail.frame_markers),
                            reasoning_tokens_override: Some(tail.usage.reasoning_tokens),
                        });
                    }
                }
                let crate::serve::chat::ChatReply {
                    body: mut resp,
                    anomaly,
                    stopped_by_string,
                    deferred_prompt_token_ids,
                    deferred_logprobs_json,
                    tool_calls_count,
                    frame_markers,
                } = super::chat::chat_reply_wire_streamed(
                    self,
                    &self.tokenizer,
                    &lane.req,
                    &lane.chunk.id,
                    &lane.stamp,
                    &lane.ids,
                    &lane.out,
                    &reported_resume,
                    lane.stopped,
                    lane.eos,
                    usage_generated,
                    lane.logprobs.as_ref(),
                    &lane.logprob_entries,
                    elapsed,
                    &lane.media,
                    native_config,
                    lane.reasoning_expected,
                    streamed,
                    stream_tail,
                )?;
                if let Some(detail) = lane.finish_detail {
                    resp["ember"]["finish_detail"] = serde_json::json!(detail);
                }
                let need_full_ember = stream_tail.is_none_or(|mode| mode.include_usage);
                if need_full_ember {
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
                }
                if lane.include_timings {
                    let completion_tokens = resp["usage"]["completion_tokens"]
                        .as_u64()
                        .unwrap_or(usage_generated as u64);
                    let timings = RequestTimings::from_parts(
                        &lane.per_request,
                        &lane.timing,
                        lane.started,
                        std::time::Instant::now(),
                        ids_len,
                        reported_cached as u64,
                        completion_tokens,
                    );
                    attach_request_timings(&mut resp, &timings);
                }
                let finish = resp["choices"][0]["finish_reason"]
                    .as_str()
                    .unwrap_or("stop")
                    .to_string();
                Ok(LaneFinished {
                    body: resp,
                    raw_body: None,
                    finish,
                    tail: None,
                    tail_bytes: None,
                    anomaly,
                    stopped_by_string,
                    deferred_prompt_token_ids,
                    deferred_logprobs_json,
                    tool_calls_override: Some(tool_calls_count),
                    frame_markers_override: Some(frame_markers),
                    reasoning_tokens_override: None,
                })
            }
            LaneReply::Messages { plan, stream } => {
                let model = &lane.chunk.model;
                let (answer, stop_reason, stop_sequence) = messages_answer(
                    &self.tokenizer,
                    &plan.stop_sequences,
                    &lane.out,
                    lane.stopped,
                )?;
                let out_len = lane.out.len() as u64;
                if direct_wire {
                    if lane.streaming {
                        let state = stream.get_or_insert_with(|| {
                            protocols::MessagesStream::new(
                                plan.id.clone(),
                                model.clone(),
                                ids_len,
                                cached,
                            )
                        });
                        let mut bytes = Vec::with_capacity(512);
                        state.write_finish_into(
                            stop_reason,
                            stop_sequence.as_deref(),
                            ids_len,
                            out_len,
                            cached,
                            &mut bytes,
                        );
                        return Ok(LaneFinished {
                            body: serde_json::Value::Null,
                            raw_body: None,
                            finish: stop_reason.to_string(),
                            tail: None,
                            tail_bytes: Some(bytes),
                            anomaly: None,
                            stopped_by_string: stop_sequence.is_some(),
                            deferred_prompt_token_ids: false,
                            deferred_logprobs_json: None,
                            tool_calls_override: Some(0),
                            frame_markers_override: Some(0),
                            reasoning_tokens_override: Some(0),
                        });
                    }
                    let mut wire = Vec::with_capacity(256 + answer.len());
                    protocols::write_messages_response_into(
                        &mut wire,
                        &plan.id,
                        model,
                        &answer,
                        stop_reason,
                        stop_sequence.as_deref(),
                        ids_len,
                        out_len,
                        cached,
                    );
                    let raw_body =
                        String::from_utf8(wire).expect("direct Messages JSON wire is valid UTF-8");
                    return Ok(LaneFinished {
                        body: serde_json::Value::Null,
                        raw_body: Some(raw_body),
                        finish: stop_reason.to_string(),
                        tail: None,
                        tail_bytes: None,
                        anomaly: None,
                        stopped_by_string: stop_sequence.is_some(),
                        deferred_prompt_token_ids: false,
                        deferred_logprobs_json: None,
                        tool_calls_override: Some(0),
                        frame_markers_override: Some(0),
                        reasoning_tokens_override: Some(0),
                    });
                }
                let usage = protocols::messages_usage(ids_len, out_len, cached);
                let body = protocols::messages_response(
                    &plan.id,
                    model,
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
                    raw_body: None,
                    finish: stop_reason.to_string(),
                    tail,
                    tail_bytes: None,
                    anomaly: None,
                    stopped_by_string: stop_sequence.is_some(),
                    deferred_prompt_token_ids: false,
                    deferred_logprobs_json: None,
                    tool_calls_override: None,
                    frame_markers_override: None,
                    reasoning_tokens_override: None,
                })
            }
            LaneReply::Responses { plan, stream } => {
                let state = if lane.streaming {
                    Some(stream.get_or_insert_with(|| plan.stream(&lane.chunk.model)))
                } else {
                    None
                };
                let streamed = lane.streaming.then_some(super::chat::StreamedFinish {
                    publication: &lane.publication,
                    native: lane.native.as_mut(),
                    reasoning_expected: lane.reasoning_expected,
                    cached_stops: lane.publication.cached_stops.as_deref(),
                });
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
                    native_config,
                    streamed,
                    state,
                    direct_wire,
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
                ids: Arc::unwrap_or_clone(input.ids),
                budget: input.budget,
                eos: input.eos,
                token_stops: input.token_stops,
                sampling: input.sampling,
                reasoning_expected: input.reasoning_expected,
                session_boundary: input.session_boundary,
                test: input.test,
                cache_salt: input.cache_salt,
                prefix_requirement: input.prefix_requirement,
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
            CompletionGroupRefusal::PrefixCacheMiss(miss) => {
                reply_prefix_cache_miss(conn, &mut self.metrics, WireProtocol::Completions, miss)
            }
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
    pub(super) fn fence_completion_release(&mut self) {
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
        mut plan: CompletionPlan,
        headers: &str,
    ) -> Result<()> {
        if parse_timings_header(headers) {
            plan.include_timings = true;
        }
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
        let mut inputs = match self.completion_inputs(&plan, true) {
            Ok(inputs) => inputs,
            Err(refusal) => return self.reply_completion_group_refusal(conn, refusal),
        };
        if let Some(header_salt) = parse_cache_salt_header(headers) {
            for input in &mut inputs {
                input.cache_salt =
                    crate::prefix_cache::CacheSalt::combine(Some(header_salt), input.cache_salt);
            }
        }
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
        headers: &str,
        enqueued_at: Option<std::time::Instant>,
    ) -> Result<()> {
        let admitted = std::time::Instant::now();
        let include_timings = plan.include_timings || parse_timings_header(headers);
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
        let zero_timings = include_timings.then(|| {
            RequestTimings::from_parts(
                &RequestTiming {
                    enqueued_at,
                    ..RequestTiming::default()
                },
                &LaneTiming::default(),
                admitted,
                std::time::Instant::now(),
                prompt_tokens,
                0,
                0,
            )
        });
        if plan.request.stream {
            if conn.begin_sse().is_err() {
                note_offline_completion(&mut self.metrics, &plan.id, 0);
                return Ok(());
            }
            if write_zero_completion_stream_with_timings(
                conn,
                &plan,
                &self.model_id,
                prompt_tokens,
                zero_timings.as_ref(),
            )
            .is_err()
            {
                note_offline_completion(&mut self.metrics, &plan.id, 0);
                return Ok(());
            }
        } else {
            let mut body = completion_zero_reply(&plan, &self.model_id, prompt_tokens);
            if let Some(ref timings) = zero_timings {
                attach_request_timings(&mut body, timings);
            }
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
        // and one histogram set, with zero GPU prefill and decode work.
        let mut record = request_record(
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
        record.prefill = 0;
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
            local_launches: Default::default(),
            reports: vec![crate::contract_stage::Report {
                graph: "prefill64".to_string(),
                bytes: 64,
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
            page_table_window_len: 0,
            virtual_transfers: Default::default(),
        }
    }
}

/// Render and queue the whole terminal publication as one owned frame. With
/// `include_usage`, the chat tail can carry an ITL timing array for the turn.
pub(super) fn publish_stream_tail(
    lane: &mut Live,
    route: LaneReplyRoute,
    resp: &serde_json::Value,
    tail: Option<&[protocols::SseFrame]>,
) -> std::io::Result<()> {
    let mut bytes = lane.sink.frame();
    bytes.reserve(512);
    if let Some(frames) = tail {
        for frame in frames {
            frame.render_into(&mut bytes);
        }
    } else {
        let tool_streamed = lane.native.as_ref().is_some_and(|native| native.saw_tool);
        super::wire::write_sse_tail_into(
            &mut bytes,
            resp,
            &lane.chunk,
            lane.sent_role,
            lane.include_usage,
            lane.continuous_usage_stats,
            tool_streamed,
        );
        write_sse_done(&mut bytes).expect("writing to the frame buffer cannot fail");
    }
    lane.sink.send(route, bytes)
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

const FAILED_LANE_LOG_SESSION_MAX_CHARS: usize = 128;
const FAILED_LANE_LOG_ERR_MAX_CHARS: usize = 512;

fn sanitize_single_line_log_field(raw: &str, max_chars: usize, flatten_newlines: bool) -> String {
    let mut out = String::with_capacity(raw.len().min(max_chars));
    let mut truncated = false;
    for (count, ch) in raw.chars().enumerate() {
        if count >= max_chars {
            truncated = true;
            break;
        }
        let mapped = if flatten_newlines && matches!(ch, '\n' | '\r' | '\t') {
            ' '
        } else if ch.is_control() {
            '?'
        } else {
            ch
        };
        out.push(mapped);
    }
    if truncated {
        out.push_str("...");
    }
    out
}

fn format_failed_lane_log_line(
    rank: usize,
    lane: &Live,
    error_class: &str,
    err: &anyhow::Error,
) -> String {
    // Keep `flatten_newlines = false` for `session` so control characters
    // (`\r`/`\n`/`\t`) become `?` rather than injecting spaces that would split
    // the whitespace-delimited `session=<value>` token; the trailing `: {cause}`
    // flattens them to spaces for readability.
    let session = lane
        .session
        .as_deref()
        .map(|s| sanitize_single_line_log_field(s, FAILED_LANE_LOG_SESSION_MAX_CHARS, false))
        .unwrap_or_else(|| "-".to_string());
    let cause =
        sanitize_single_line_log_field(&format!("{err:#}"), FAILED_LANE_LOG_ERR_MAX_CHARS, true);
    format!(
        "[  warn  ] request failed: rank {rank} id={} slot={} session={session} class={error_class} out={}: {cause}",
        lane.public_id(),
        lane.slot,
        lane.out.len(),
    )
}

pub(in crate::serve) fn format_exec_mode(
    admit: Option<crate::dual_mode::ExecutionMode>,
    finish: Option<crate::dual_mode::ExecutionMode>,
) -> Option<&'static str> {
    use crate::dual_mode::ExecutionMode::{Narrow, Wide};
    match (admit, finish) {
        (Some(Narrow), Some(Narrow)) | (None, Some(Narrow)) | (Some(Narrow), None) => {
            Some("narrow")
        }
        (Some(Wide), Some(Wide)) | (None, Some(Wide)) | (Some(Wide), None) => Some("wide"),
        (Some(Narrow), Some(Wide)) => Some("narrow_to_wide"),
        (Some(Wide), Some(Narrow)) => Some("wide_to_narrow"),
        (None, None) => None,
    }
}

pub(in crate::serve) fn resolve_prefix_attribution(
    prompt_tokens: usize,
    cached_tokens: usize,
    host_origin: bool,
    peer_hydrated: bool,
    hit_refused: bool,
    prefix_view: Option<PrefixDecisionView>,
    peer_best_tokens: Option<u64>,
) -> (&'static str, Option<&'static str>) {
    let source = if cached_tokens == 0 {
        "none"
    } else if host_origin {
        "host_tier"
    } else if peer_hydrated {
        "peer_p2p"
    } else {
        "local"
    };
    let prefilled = prompt_tokens.saturating_sub(cached_tokens);
    if prompt_tokens == 0 || prefilled == 0 {
        return (source, None);
    }
    let peer_best = peer_best_tokens.unwrap_or(0);
    if cached_tokens == 0 {
        if hit_refused {
            return (source, Some("hit_refused"));
        }
        let local_reason = prefix_view
            .filter(|v| v.decision != "hit")
            .map(|v| v.reason);
        if peer_best > 0 && matches!(local_reason, None | Some("no_match")) {
            return (source, Some("peer_held"));
        }
        return (source, Some(local_reason.unwrap_or("no_match")));
    }
    if peer_best > cached_tokens as u64 {
        (source, Some("peer_longer"))
    } else {
        (source, None)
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

    fn finished_mtp_test_lane(slot: i64) -> (Live, std::net::TcpStream) {
        let (conn, client) = crate::serve::tests::pair();
        let (mut lane, _, _) = crate::serve::tests::mtp_advanced_live(8, 2, 8, &[]);
        lane.sink = LaneSink::new(conn);
        lane.slot = slot;
        lane.done = true;
        lane.stopped = true;
        (lane, client)
    }

    fn reply_continue_test_serving() -> Serving {
        let mut serving = crate::serve::tests::continuation_hit_serving(128, 16);
        serving.exact_resume = true;
        serving.exact_continue = true;
        serving.mtp = true;
        serving.reply_continue = true;
        crate::serve::tests::declare_restore_graph(&mut serving);
        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                pending_token: Some("request_pending_token".to_string()),
                name: "resume1".to_string(),
                kind: crate::contract_stage::kind::RESUME,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            });
        assert!(serving.reply_continue_allowed());
        serving
    }

    #[test]
    fn settle_finished_lanes_batches_replies_and_finishes_gone_lanes_immediately() {
        let mut serving = reply_continue_test_serving();

        let (lane0, client0) = finished_mtp_test_lane(0);
        let (mut lane1_gone, _client1) = finished_mtp_test_lane(1);
        lane1_gone.gone = true;
        let (lane2, client2) = finished_mtp_test_lane(2);
        let (mut lane3_held, _client3) = finished_mtp_test_lane(3);
        lane3_held.sink.hold(LaneFact::RestoreRefused);

        let mut lives = Vec::new();
        let mut first_error = None;
        serving.settle_finished_lanes(
            vec![lane0, lane1_gone, lane2, lane3_held],
            &mut lives,
            &mut first_error,
        );

        assert!(first_error.is_none());
        // Disconnected (`gone`) DP-EP lanes are finalized immediately instead of
        // held for a TP4 step plan; only the world-fact lane stays held.
        assert_eq!(
            lives.iter().map(|l| l.slot).collect::<Vec<_>>(),
            vec![3],
            "only the world-fact lane should stay held"
        );
        // Both completed MTP lanes reached `publish_lane_replies_batch` and
        // incremented `turn_clock` once each in exact lane order.
        assert_eq!(serving.turn_clock, 2);

        let reply0 = crate::serve::tests::read_reply(client0);
        let reply2 = crate::serve::tests::read_reply(client2);
        assert!(reply0.starts_with("HTTP/1.1 200 OK\r\n"), "{reply0}");
        assert!(reply2.starts_with("HTTP/1.1 200 OK\r\n"), "{reply2}");
        for lane in &mut lives {
            lane.sink.release_all();
        }
    }

    #[test]
    fn sweep_done_lanes_preserves_held_and_live_order_while_batching_done_lanes() {
        let mut serving = reply_continue_test_serving();

        let (mut live0, _c0) = finished_mtp_test_lane(0);
        live0.done = false;
        let (done1, client1) = finished_mtp_test_lane(1);
        let (mut held2, _c2) = finished_mtp_test_lane(2);
        held2.sink.hold(LaneFact::RestoreRefused);
        let (done3, client3) = finished_mtp_test_lane(3);
        let (mut live4, _c4) = finished_mtp_test_lane(4);
        live4.done = false;

        let mut lives = vec![live0, done1, held2, done3, live4];
        let mut first_error = None;
        serving.sweep_done_lanes(&mut lives, &mut first_error);

        assert!(first_error.is_none());
        assert_eq!(
            lives.iter().map(|l| l.slot).collect::<Vec<_>>(),
            vec![0, 2, 4],
            "non-done and held lanes must keep their original order"
        );
        assert_eq!(serving.turn_clock, 2);
        let reply1 = crate::serve::tests::read_reply(client1);
        let reply3 = crate::serve::tests::read_reply(client3);
        assert!(reply1.starts_with("HTTP/1.1 200 OK\r\n"), "{reply1}");
        assert!(reply3.starts_with("HTTP/1.1 200 OK\r\n"), "{reply3}");
        for lane in &mut lives {
            lane.sink.release_all();
        }
    }

    #[test]
    fn exact_full_prompt_hit_releases_unused_snapshot_slot_early_and_keeps_source_pinned() {
        let mut serving = crate::serve::tests::pooled_hit_serving(16, 16);
        crate::serve::tests::declare_restore_graph(&mut serving);
        serving.exact_resume = true;
        serving.exact_continue = true;
        serving.mtp = true;
        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                pending_token: Some("request_pending_token".to_string()),
                name: "resume1".to_string(),
                kind: crate::contract_stage::kind::RESUME,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            });
        let prompt: Vec<u32> = (100..228).collect();
        let admit = |serving: &mut Serving, lane: usize| {
            serving
                .prefix_admit(
                    PrefixRoute::ChatCompletions,
                    &[],
                    0,
                    &prompt,
                    16,
                    false,
                    false,
                    &[],
                    false,
                    PrefixOwnership::Batch {
                        lane,
                        max_batch: 16,
                        page_rebinding_measured: true,
                    },
                    0,
                    true,
                )
                .expect("prefix admits")
        };

        // Seed turn 1 as a chained exact checkpoint on a hot ring slot.
        let admit0 = admit(&mut serving, 0);
        let lease0 = serving.kv_pool.as_ref().unwrap().lease(8).expect("8 pages");
        let pages0: Vec<i32> = lease0.pages().iter().map(|&p| p as i32).collect();
        let mut seed = crate::serve::tests::test_live(crate::serve::tests::pair().0);
        seed.slot = 0;
        seed.ids = prompt.clone().into();
        seed.resume = admit0.resume;
        seed.prefix_ticket = admit0.ticket;
        seed.cache_boundary = prompt.len();
        seed.session_boundary = prompt.len();
        seed.pages = pages0;
        seed.pool_lease = Some(lease0);
        seed.state_arm = StateArm::Speculative;
        serving.publish_lane_prefix(&mut seed);
        let source_slot = admit0.resume.snapshot_slot;
        assert!(serving
            .cached
            .iter()
            .any(|e| e.slot == source_slot && !e.in_use));

        // Admit an exact full-prompt hit on the same prompt; chain hit reserves a separate hot row.
        let admit1 = admit(&mut serving, 1);
        assert_eq!(admit1.resume.prefix_len, prompt.len());
        assert_eq!(admit1.resume.prefix_slot, source_slot);
        let unused_snap = admit1.resume.snapshot_slot;
        assert_ne!(unused_snap, source_slot);
        assert!(serving.reserved_snapshots.contains(&unused_snap));

        let tail_lease = serving
            .kv_pool
            .as_ref()
            .unwrap()
            .lease(1)
            .expect("tail page");
        let mut hit = crate::serve::tests::test_live(crate::serve::tests::pair().0);
        hit.slot = 1;
        hit.ids = prompt.clone().into();
        hit.resume = admit1.resume;
        hit.prefix_ticket = admit1.ticket;
        hit.cache_boundary = 0; // `restore1` + `resume1` run no `snapshot1`
        hit.pool_lease = Some(tail_lease);
        hit.state_arm = StateArm::Speculative;

        // Post-resume early publication releases `unused_snap` while keeping `source_slot` pinned
        // without falsely flagging a sole reader as `shared_or_forked`.
        assert!(
            !serving.publish_early_prefill_prefix(&mut hit),
            "exact hit publishes no new entry"
        );
        assert!(
            !serving.reserved_snapshots.contains(&unused_snap),
            "unused hot snapshot_slot must be freed immediately after resume1"
        );
        assert_eq!(hit.early_prefix_slot, Some(source_slot));
        assert_eq!(hit.resume.prefix_len, prompt.len());
        assert_eq!(hit.active_prefix_slot(), Some(source_slot));
        let src = serving
            .cached
            .iter()
            .find(|e| e.slot == source_slot)
            .unwrap();
        assert!(src.in_use);
        assert_eq!(src.shared_readers, 0);
        assert!(!src.is_shared_or_forked());
        assert_eq!(serving.prefix_hook.metrics().hits, 1);

        // Normal finish unpins `source_slot` without double-counting the hit or touching `unused_snap`.
        serving.reserved_snapshots.insert(unused_snap);
        serving.publish_lane_prefix(&mut hit);
        assert!(
            serving.reserved_snapshots.contains(&unused_snap),
            "finish must not release a reused snapshot slot"
        );
        serving.reserved_snapshots.remove(&unused_snap);
        assert!(
            !serving
                .cached
                .iter()
                .find(|e| e.slot == source_slot)
                .unwrap()
                .in_use
        );
        assert_eq!(serving.prefix_hook.metrics().hits, 1);

        // A poisoned source entry stays pinned via its original ticket until lane finish so
        // `prefix_finish_hit` cannot drop KV pages under an active decoding lane.
        let admit2 = admit(&mut serving, 2);
        let snap2 = admit2.resume.snapshot_slot;
        serving
            .cached
            .iter_mut()
            .find(|e| e.slot == source_slot)
            .unwrap()
            .poisoned = true;
        let mut poisoned_hit = crate::serve::tests::test_live(crate::serve::tests::pair().0);
        poisoned_hit.slot = 2;
        poisoned_hit.ids = prompt.into();
        poisoned_hit.resume = admit2.resume;
        poisoned_hit.prefix_ticket = admit2.ticket;
        poisoned_hit.pool_lease = Some(serving.kv_pool.as_ref().unwrap().lease(1).unwrap());
        assert!(!serving.publish_early_prefill_prefix(&mut poisoned_hit));
        assert_eq!(poisoned_hit.early_prefix_slot, None);
        assert!(serving.reserved_snapshots.contains(&snap2));
        assert!(serving
            .cached
            .iter()
            .any(|e| e.slot == source_slot && e.in_use));
        serving.abandon_lane_prefix(&mut poisoned_hit);
        assert!(!serving.reserved_snapshots.contains(&snap2));
        assert!(serving.cached.iter().all(|e| e.slot != source_slot));
    }

    #[test]
    fn reported_cached_tokens_reflects_cross_rank_hydration_without_mutating_resume() {
        let mut lane = crate::serve::tests::test_live(crate::serve::tests::pair().0);
        lane.ids = vec![7u32; 256].into();
        lane.resume.prefix_len = 0;
        lane.per_request.hydrated_cached_tokens = 128;
        assert_eq!(lane.resume.prefix_len, 0);
        assert_eq!(lane.reported_cached_tokens(), 128);

        lane.resume.prefix_len = 192;
        assert_eq!(lane.reported_cached_tokens(), 192);

        lane.per_request.hydrated_cached_tokens = 512;
        assert_eq!(lane.reported_cached_tokens(), 256);
    }

    #[test]
    fn prefix_attribution_and_exec_mode_cover_local_peer_host_and_transitions() {
        use crate::dual_mode::ExecutionMode::{Narrow, Wide};
        assert_eq!(format_exec_mode(None, None), None);
        assert_eq!(format_exec_mode(Some(Narrow), Some(Narrow)), Some("narrow"));
        assert_eq!(format_exec_mode(Some(Wide), Some(Wide)), Some("wide"));
        assert_eq!(
            format_exec_mode(Some(Narrow), Some(Wide)),
            Some("narrow_to_wide")
        );
        assert_eq!(
            format_exec_mode(Some(Wide), Some(Narrow)),
            Some("wide_to_narrow")
        );

        let no_match = Some(PrefixDecisionView {
            decision: "miss",
            reason: "no_match",
        });
        let overlap = Some(PrefixDecisionView {
            decision: "miss",
            reason: "window_overlap",
        });
        // True cold miss: no sibling match.
        assert_eq!(
            resolve_prefix_attribution(512, 0, false, false, false, no_match, Some(0)),
            ("none", Some("no_match"))
        );
        // Cross-rank miss: local rank had no_match while a sibling held 384 tok.
        assert_eq!(
            resolve_prefix_attribution(512, 0, false, false, false, no_match, Some(384)),
            ("none", Some("peer_held"))
        );
        // Structural local refusal stays specific even if a sibling held a prefix.
        assert_eq!(
            resolve_prefix_attribution(512, 0, false, false, false, overlap, Some(384)),
            ("none", Some("window_overlap"))
        );
        // Refused hit after admission.
        assert_eq!(
            resolve_prefix_attribution(512, 0, false, false, true, no_match, Some(384)),
            ("none", Some("hit_refused"))
        );
        // Partial local hit with normal new suffix (no sibling held longer).
        assert_eq!(
            resolve_prefix_attribution(
                512,
                384,
                false,
                false,
                false,
                Some(PrefixDecisionView::hit()),
                Some(384)
            ),
            ("local", None)
        );
        // Partial local hit when a sibling held a longer prefix.
        assert_eq!(
            resolve_prefix_attribution(
                512,
                128,
                false,
                false,
                false,
                Some(PrefixDecisionView::hit()),
                Some(384)
            ),
            ("local", Some("peer_longer"))
        );
        // Full hit and peer/host origins.
        assert_eq!(
            resolve_prefix_attribution(
                512,
                512,
                false,
                true,
                false,
                Some(PrefixDecisionView::hit()),
                None
            ),
            ("peer_p2p", None)
        );
        assert_eq!(
            resolve_prefix_attribution(
                512,
                256,
                true,
                false,
                false,
                Some(PrefixDecisionView::hit()),
                Some(128)
            ),
            ("host_tier", None)
        );
    }

    #[test]
    fn observe_admission_diagnostics_writes_peer_attribution_to_request_log() {
        let dir = std::env::temp_dir().join(format!(
            "ember-pub-peer-attr-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let log_path = dir.join("requests.jsonl");

        let world = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1, 2, 3],
            std::time::Duration::from_secs(5),
        )
        .expect("4-rank world");
        let contract = ember_core::ParallelismContract::dp_ep(
            4,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .expect("DP4-EP4 contract")
        .with_dp_ep_narrow_lanes(8)
        .expect("dual-mode cap");
        world
            .install_parallelism(contract)
            .expect("install DP4-EP4 dual-mode");
        let dm = world.dual_mode_arc().expect("dual-mode world");
        let _ = dm.observe_wave(crate::dual_mode::DualModeObservation {
            active_lanes: 32,
            active_fleet_pages: 0,
            pages_per_rank: 64,
            min_peer_free_pages: 64,
            pending_mirror_pages: 0,
        });
        assert_eq!(dm.active_mode(), crate::dual_mode::ExecutionMode::Wide);

        let mut serving = crate::serve::tests::pooled_hit_serving(16, 16);
        serving.rank = 0;
        serving.test_world = Some(std::sync::Arc::clone(&world));

        let prompt: Vec<u32> = (100..148u32).collect(); // 48 tokens (3 blocks of 16)
        let dm_chain = crate::session_cache::BlockChain::new(
            16,
            crate::prefix_cache::CacheSalt::dual_mode_domain(None),
            &prompt[..32],
        );
        // Register a 32-token non-snapshot checkpoint on sibling Rank 2.
        dm.register_parked_checkpoint(
            2,
            32,
            dm_chain.hashes().to_vec(),
            Vec::new(),
            vec![10, 11],
            None,
        );

        // With `--request-log` OFF, admission records exec_mode only and pays
        // zero peer-lookup cost.
        assert_eq!(
            serving.observe_admission_diagnostics(&prompt, 0, None, false),
            (Some(crate::dual_mode::ExecutionMode::Wide), None, None)
        );

        // Enable `--request-log`: Rank 0 discovers Rank 2's 32-token prefix.
        serving.metrics.request_log = Some(std::sync::Arc::new(
            crate::dogfood::RequestLog::for_test(
                &log_path,
                crate::dogfood::REQUEST_LOG_ROTATE_BYTES,
                "super-test",
            )
            .expect("open log"),
        ));
        let (admit_mode, peer_best, peer_rank) =
            serving.observe_admission_diagnostics(&prompt, 0, None, false);
        assert_eq!(admit_mode, Some(crate::dual_mode::ExecutionMode::Wide));
        assert_eq!(peer_best, Some(32));
        assert_eq!(peer_rank, Some(2));

        // Publish 3 turns: (1) cold miss -> peer_held, (2) 16-tok local hit ->
        // peer_longer, (3) 32-tok peer_p2p hit -> no miss reason.
        for (idx, (cached, peer_hydrated)) in [(0usize, false), (16usize, false), (32usize, true)]
            .into_iter()
            .enumerate()
        {
            let mut lane = crate::serve::tests::test_live(crate::serve::tests::pair().0);
            lane.ids = prompt.clone().into();
            lane.resume.prefix_len = cached;
            lane.prefix_view = Some(if cached > 0 {
                PrefixDecisionView::hit()
            } else {
                PrefixDecisionView {
                    decision: "miss",
                    reason: "no_match",
                }
            });
            lane.per_request.admit_exec_mode = admit_mode;
            lane.per_request.peer_hydrated = peer_hydrated;
            lane.per_request.peer_best_tokens = peer_best;
            lane.per_request.peer_best_rank = peer_rank;
            lane.chunk.id = format!("chatcmpl-e2e-{idx}");
            serving.publish_lane_record(
                &mut lane,
                "stop",
                0,
                0,
                200,
                None,
                false,
                FrameFacts::default(),
            );
        }

        let lines: Vec<serde_json::Value> = std::fs::read_to_string(&log_path)
            .expect("read log")
            .lines()
            .map(|l| serde_json::from_str(l).expect("json"))
            .collect();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0]["rank"], 0);
        assert_eq!(lines[0]["exec_mode"], "wide");
        assert_eq!(lines[0]["prefix_source"], "none");
        assert_eq!(lines[0]["prefix_miss_reason"], "peer_held");
        assert_eq!(lines[0]["peer_best_tokens"], 32);
        assert_eq!(lines[0]["peer_best_rank"], 2);

        assert_eq!(lines[1]["prefix_source"], "local");
        assert_eq!(lines[1]["prefix_miss_reason"], "peer_longer");
        assert_eq!(lines[1]["peer_best_tokens"], 32);
        assert_eq!(lines[1]["peer_best_rank"], 2);

        assert_eq!(lines[2]["prefix_source"], "peer_p2p");
        assert!(lines[2]["prefix_miss_reason"].is_null());
        assert_eq!(lines[2]["peer_best_tokens"], 32);
        assert_eq!(lines[2]["peer_best_rank"], 2);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn log_cut_lane_preserves_migrated_lane_cached_tokens_and_reply_continue_hit() {
        let mut serving = crate::serve::tests::pooled_hit_serving(16, 16);
        crate::serve::tests::declare_restore_graph(&mut serving);
        serving.exact_resume = true;
        serving.exact_continue = true;
        serving.mtp = true;
        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                pending_token: Some("request_pending_token".to_string()),
                name: "resume1".to_string(),
                kind: crate::contract_stage::kind::RESUME,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            });
        let mut lane = crate::serve::tests::test_live(crate::serve::tests::pair().0);
        lane.ids = vec![7u32; 512].into();
        lane.resume.prefix_len = 0; // Cleared on Wide Stage 3 migration
        lane.per_request.hydrated_cached_tokens = 384;
        lane.exact_end_ok = true;
        let extras = serving.lane_extras(
            &lane,
            0,
            0,
            200,
            Some("client_gone"),
            true,
            FrameFacts::default(),
        );
        assert!(
            extras.reply_continue_hit,
            "migrated exact-continue lane must preserve reply_continue_hit"
        );
        serving.metrics.digest.set_boot(crate::serve::DigestBoot {
            model: "test".to_string(),
            rank: 0,
            degree: 1,
            build_commit: Some("test".to_string()),
            flags: serde_json::json!({ "exact_continue": true }),
        });
        serving.log_cut_lane(&mut lane);
        let snap = serving
            .metrics
            .digest
            .render_json(std::time::Instant::now());
        assert_eq!(snap["since_boot"]["cached_tokens"].as_u64(), Some(384));
        assert_eq!(snap["since_boot"]["reply_continue_hits"].as_u64(), Some(1));
    }

    #[test]
    fn publish_early_prefill_prefix_publishes_subpage_exact_end_and_zero_page_chain_child() {
        let mut serving = crate::serve::tests::pooled_hit_serving(16, 16);
        crate::serve::tests::declare_restore_graph(&mut serving);
        serving.exact_resume = true;
        serving.exact_continue = true;
        serving.mtp = true;
        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                pending_token: Some("request_pending_token".to_string()),
                name: "resume1".to_string(),
                kind: crate::contract_stage::kind::RESUME,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            });
        let admit_prompt = |serving: &mut Serving, lane: usize, ids: &[u32]| {
            serving
                .prefix_admit(
                    PrefixRoute::ChatCompletions,
                    &[],
                    0,
                    ids,
                    16,
                    false,
                    false,
                    &[],
                    false,
                    PrefixOwnership::Batch {
                        lane,
                        max_batch: 16,
                        page_rebinding_measured: true,
                    },
                    0,
                    true,
                )
                .expect("prefix admits")
        };

        // 1. Cold sub-page prompt (`11 < page_tokens = 16`, `stored_pages == 0`):
        // early publication must publish immediately after prefill and allow a
        // concurrent shared reader while the pioneer is still decoding.
        let subpage: Vec<u32> = (10..21).collect();
        let admit_sub = admit_prompt(&mut serving, 0, &subpage);
        let sub_lease = serving.kv_pool.as_ref().unwrap().lease(2).expect("2 pages");
        let sub_pages: Vec<i32> = sub_lease.pages().iter().map(|&p| p as i32).collect();
        let mut sub_lane = crate::serve::tests::test_live(crate::serve::tests::pair().0);
        sub_lane.slot = 0;
        sub_lane.ids = subpage.clone().into();
        sub_lane.resume = admit_sub.resume;
        sub_lane.prefix_ticket = admit_sub.ticket;
        sub_lane.cache_boundary = subpage.len();
        sub_lane.session_boundary = 0;
        sub_lane.pages = sub_pages;
        sub_lane.pool_lease = Some(sub_lease);
        sub_lane.state_arm = StateArm::Speculative;

        assert!(
            serving.publish_early_prefill_prefix(&mut sub_lane),
            "cold sub-page exact end must publish early"
        );
        let sub_slot = sub_lane.resume.snapshot_slot;
        assert_eq!(sub_lane.early_prefix_slot, Some(sub_slot));
        assert_eq!(sub_lane.published_prefix_pages, 0);
        let sub_sibling = admit_prompt(&mut serving, 1, &subpage);
        assert_eq!(sub_sibling.resume.prefix_len, subpage.len());
        assert_eq!(sub_sibling.resume.prefix_slot, sub_slot);
        serving.prefix_finish_hit(
            sub_sibling.ticket,
            sub_sibling.resume.prefix_len,
            sub_sibling.resume.prefix_slot,
            sub_sibling.resume.snapshot_slot,
        );
        serving.publish_lane_prefix(&mut sub_lane);

        // 2. Zero-new-page exact unaligned chain child (`32 -> 43`, both `stored_pages == 2`):
        // early publication after the 11-token suffix prefill must publish the
        // child immediately so siblings exact-resume `43` without waiting for decode end.
        let long: Vec<u32> = (100..143).collect();
        let floor = 32usize;
        let admit_floor = admit_prompt(&mut serving, 2, &long);
        let floor_lease = serving.kv_pool.as_ref().unwrap().lease(4).expect("4 pages");
        let floor_pages: Vec<i32> = floor_lease.pages().iter().map(|&p| p as i32).collect();
        let mut floor_lane = crate::serve::tests::test_live(crate::serve::tests::pair().0);
        floor_lane.slot = 2;
        floor_lane.ids = long.clone().into();
        floor_lane.resume = admit_floor.resume;
        floor_lane.prefix_ticket = admit_floor.ticket;
        floor_lane.cache_boundary = floor;
        floor_lane.session_boundary = floor;
        floor_lane.pages = floor_pages;
        floor_lane.pool_lease = Some(floor_lease);
        floor_lane.state_arm = StateArm::Speculative;
        serving.publish_lane_prefix(&mut floor_lane);

        let admit_child = admit_prompt(&mut serving, 3, &long);
        assert_eq!(admit_child.resume.prefix_len, floor);
        let parent_pages = serving
            .cached
            .iter()
            .find(|e| e.slot == admit_child.resume.prefix_slot)
            .unwrap()
            .pages
            .clone();
        let tail_lease = serving.kv_pool.as_ref().unwrap().lease(2).expect("2 tail");
        let mut child_pages = parent_pages;
        child_pages.extend(tail_lease.pages().iter().map(|&p| p as i32));
        let mut child_lane = crate::serve::tests::test_live(crate::serve::tests::pair().0);
        child_lane.slot = 3;
        child_lane.ids = long.clone().into();
        child_lane.resume = admit_child.resume;
        child_lane.prefix_ticket = admit_child.ticket;
        child_lane.cache_boundary = long.len();
        child_lane.session_boundary = floor;
        child_lane.pages = child_pages;
        child_lane.pool_lease = Some(tail_lease);
        child_lane.state_arm = StateArm::Speculative;

        assert!(
            serving.publish_early_prefill_prefix(&mut child_lane),
            "zero-new-page exact unaligned chain child must publish early"
        );
        let child_slot = child_lane.resume.snapshot_slot;
        assert_eq!(child_lane.early_prefix_slot, Some(child_slot));
        assert_eq!(child_lane.published_prefix_pages, 2);

        let long_sibling = admit_prompt(&mut serving, 4, &long);
        assert_eq!(long_sibling.resume.prefix_len, long.len());
        assert_eq!(long_sibling.resume.prefix_slot, child_slot);
        serving.prefix_finish_hit(
            long_sibling.ticket,
            long_sibling.resume.prefix_len,
            long_sibling.resume.prefix_slot,
            long_sibling.resume.snapshot_slot,
        );
        serving.publish_lane_prefix(&mut child_lane);
    }

    #[test]
    fn format_failed_lane_log_line_includes_rank_id_slot_session_class_and_cause_chain() {
        let mut lane = crate::serve::tests::test_live(crate::serve::tests::pair().0);
        lane.slot = 9;
        lane.session = Some("agent-dev-01/s1".to_string());
        lane.out = vec![10, 20, 30];
        let err = anyhow::anyhow!(ember_core::mtp::RoundFault::Device { code: 32 })
            .context("wave lane 0 physical slot (0, 9)");
        let line = super::format_failed_lane_log_line(2, &lane, "terminal_error", &err);
        assert!(
            line.starts_with("[  warn  ] request failed: rank 2 "),
            "{line}"
        );
        assert!(line.contains(&format!("id={}", lane.public_id())), "{line}");
        assert!(line.contains("slot=9"), "{line}");
        assert!(line.contains("session=agent-dev-01/s1"), "{line}");
        assert!(line.contains("class=terminal_error"), "{line}");
        assert!(line.contains("out=3"), "{line}");
        assert!(line.contains("wave lane 0 physical slot (0, 9)"), "{line}");
        assert!(line.contains("32"), "{line}");

        lane.session = None;
        let line_no_sess = super::format_failed_lane_log_line(0, &lane, "tool_call_parse", &err);
        assert!(line_no_sess.contains("session=-"), "{line_no_sess}");
        assert!(
            line_no_sess.contains("class=tool_call_parse"),
            "{line_no_sess}"
        );
    }

    #[test]
    fn format_failed_lane_log_line_scrubs_control_chars_and_bounds_length() {
        let mut lane = crate::serve::tests::test_live(crate::serve::tests::pair().0);
        lane.slot = 4;
        let hostile_session = format!("sess\r\n\x1b[31m\0{}", "a".repeat(200));
        lane.session = Some(hostile_session);
        let huge_err = anyhow::anyhow!("line1\nline2\r\t\x1b[0m{}", "x".repeat(700));

        let line = super::format_failed_lane_log_line(1, &lane, "terminal_error", &huge_err);
        assert!(!line.contains('\n'), "must remain single-line: {line:?}");
        assert!(!line.contains('\r'), "must scrub CR: {line:?}");
        assert!(!line.contains('\x1b'), "must scrub ANSI ESC: {line:?}");
        assert!(!line.contains('\0'), "must scrub NUL: {line:?}");
        assert!(line.contains("session=sess???[31m?"), "{line}");
        assert!(line.contains("... class=terminal_error"), "{line}");
        assert!(line.ends_with("..."), "{line}");
        assert!(line.contains("line1 line2  ?[0m"), "{line}");
    }

    #[test]
    fn answer_failed_lane_publishes_terminal_error_and_increments_metrics() {
        let mut serving = crate::serve::tests::replay_dsv41_serving(&[], false);
        serving.rank = 2;
        let (conn, mut client) = crate::serve::tests::pair();
        let mut lane = crate::serve::tests::test_live(conn);
        lane.slot = 6;
        lane.streaming = true;
        lane.session = Some("agent-dev-03/r1".to_string());
        lane.out = vec![11, 22];
        assert!(ensure_lane_stream(&mut lane).expect("start sse stream"));
        let err = anyhow::anyhow!(ember_core::mtp::RoundFault::Device { code: 32 })
            .context("wave lane 0 physical slot (0, 6)");
        let before_errors = serving.metrics.errors;
        serving.answer_failed_lane(&mut lane, &err);
        assert_eq!(serving.metrics.errors, before_errors + 1);
        drop(lane);
        let mut buf = Vec::new();
        let _ = std::io::Read::read_to_end(&mut client, &mut buf);
        let text = String::from_utf8_lossy(&buf);
        assert!(
            text.contains("error"),
            "expected SSE terminal error frame: {text}"
        );
    }

    #[test]
    fn answer_failed_lane_reuses_existing_failure_bundle_on_native_tool_refusal() {
        let mut serving = crate::serve::tests::replay_dsv41_serving(&[], false);
        let unique = format!(
            "ember-pub-bundle-reuse-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        );
        let dir = std::env::temp_dir().join(unique);
        let cap_dir = dir.join("capture");
        let log_path = dir.join("request-log.jsonl");
        serving.capture = Some(std::sync::Arc::new(
            crate::dogfood::RequestCapture::failures_only(&cap_dir)
                .expect("failures_only capture dir"),
        ));
        serving.metrics.request_log = Some(std::sync::Arc::new(
            crate::dogfood::RequestLog::for_test(
                &log_path,
                crate::dogfood::REQUEST_LOG_ROTATE_BYTES,
                "test-bundle-reuse",
            )
            .expect("open request log"),
        ));

        let (conn, _client) = crate::serve::tests::pair();
        let mut lane = crate::serve::tests::test_live(conn);
        lane.slot = 2;
        lane.streaming = true;
        lane.req = std::sync::Arc::new(serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true,
        }));
        lane.out = vec![10, 11];
        lane.failure_bundle = Some("failure-000099.json.gz".to_string());
        assert!(ensure_lane_stream(&mut lane).expect("start sse stream"));

        let err = anyhow::Error::new(NativeToolRefusal::unsatisfied());
        serving.answer_failed_lane(&mut lane, &err);
        drop(lane);

        assert!(
            !cap_dir.join("failure-000001.json.gz").exists(),
            "answer_failed_lane must reuse existing lane.failure_bundle instead of capturing a duplicate"
        );
        let log_body = std::fs::read_to_string(&log_path).expect("read request-log.jsonl");
        let row: serde_json::Value =
            serde_json::from_str(log_body.trim()).expect("valid JSONL row");
        assert_eq!(
            row["failure_bundle"].as_str(),
            Some("failure-000099.json.gz")
        );
        assert_eq!(row["frame_outcome"].as_str(), Some("error"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn finish_reply_for_publication_streaming_chat_matches_dom_path_byte_for_byte() {
        let mut serving = crate::serve::tests::replay_dsv41_serving(&[], false);
        serving.contract = true;
        serving.session_cache = true;
        serving.page_tokens = 64;

        let make_lane = |include_usage: bool,
                         continuous_usage_stats: bool,
                         finish_detail: Option<&'static str>,
                         prefix_view: Option<PrefixDecisionView>,
                         gone: bool| {
            let (conn, _client) = crate::serve::tests::pair();
            let mut lane = crate::serve::tests::test_live(conn);
            lane.streaming = true;
            lane.sent_role = true;
            lane.tool = false;
            lane.include_usage = include_usage;
            lane.continuous_usage_stats = continuous_usage_stats;
            lane.include_timings = false;
            lane.finish_detail = finish_detail;
            lane.prefix_view = prefix_view;
            lane.gone = gone;
            lane.ids = std::sync::Arc::new(vec![1; 128]);
            lane.out = vec![10, 11, 12, 13];
            lane.stopped = true;
            lane.publication.cached_stops = Some(Vec::new());
            lane.resume.prefix_len = 64;
            lane.resume.snapshot_slot = 5;
            lane.timing.first = Some(lane.started + std::time::Duration::from_millis(12));
            lane.timing.itl_ms = vec![0.0, 2.5, 11.75, 0.125];
            lane
        };

        for include_usage in [false, true] {
            for continuous_usage in [false, true] {
                for finish_detail in [None, Some("pool_context_limit")] {
                    for prefix_view in [None, Some(PrefixDecisionView::hit())] {
                        let mut lane_dom = make_lane(
                            include_usage,
                            continuous_usage,
                            finish_detail,
                            prefix_view,
                            false,
                        );
                        let mut lane_fast = make_lane(
                            include_usage,
                            continuous_usage,
                            finish_detail,
                            prefix_view,
                            false,
                        );
                        lane_fast.chunk = lane_dom.chunk.clone();
                        lane_fast.started = lane_dom.started;
                        lane_fast.timing.first = lane_dom.timing.first;

                        let dom = serving
                            .finish_reply(&mut lane_dom, 0.42)
                            .expect("dom finish_reply");
                        let fast = serving
                            .finish_reply_for_publication(&mut lane_fast, 0.42)
                            .expect("fast finish_reply_for_publication");

                        let mut dom_bytes = Vec::new();
                        crate::serve::wire::write_sse_tail_into(
                            &mut dom_bytes,
                            &dom.body,
                            &lane_dom.chunk,
                            lane_dom.sent_role,
                            lane_dom.include_usage,
                            lane_dom.continuous_usage_stats,
                            false,
                        );
                        write_sse_done(&mut dom_bytes).unwrap();

                        assert!(fast.body.is_null(), "direct_wire path must skip DOM body");
                        let fast_bytes = fast
                            .tail_bytes
                            .as_ref()
                            .expect("direct_wire streaming chat must populate tail_bytes");
                        assert_eq!(
                            String::from_utf8_lossy(fast_bytes),
                            String::from_utf8_lossy(&dom_bytes),
                            "SSE tail mismatch for include_usage={include_usage} cont={continuous_usage} detail={finish_detail:?} prefix={prefix_view:?}"
                        );
                        assert_eq!(fast.finish, dom.finish);
                        assert_eq!(fast.stopped_by_string, dom.stopped_by_string);
                        assert_eq!(fast.anomaly, dom.anomaly);
                        assert_eq!(fast.tool_calls_override, dom.tool_calls_override);
                        assert_eq!(fast.frame_markers_override, dom.frame_markers_override);
                        assert_eq!(
                            fast.reasoning_tokens_override,
                            Some(crate::serve_log::reply_reasoning_tokens(&dom.body))
                        );
                    }
                }
            }
        }

        // Disconnected streaming client (`lane.gone == true`) skips SSE byte formatting.
        let mut gone_lane = make_lane(true, false, None, Some(PrefixDecisionView::hit()), true);
        let gone_done = serving
            .finish_reply_for_publication(&mut gone_lane, 0.42)
            .expect("gone finish_reply_for_publication");
        assert!(gone_done.body.is_null());
        assert!(gone_done.tail_bytes.is_none());
    }

    #[test]
    fn abandon_publish_and_cut_detach_residual_ticket_alongside_early_prefix_slot() {
        let make_serving = || {
            let mut s = crate::serve::tests::join_restore_serving(128);
            s.max_batch = 4;
            s.prefix_cache = true;
            s.session_cache = true;
            s.exact_resume = true;
            s.exact_continue = true;
            s.mtp = true;
            crate::serve::tests::declare_restore_graph(&mut s);
            s.contracts.model.graphs.push(ember_core::GraphContract {
                pending_token: Some("request_pending_token".to_string()),
                name: "resume1".to_string(),
                kind: crate::contract_stage::kind::RESUME,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            });
            s.kv_pool = Some(ember_core::PagePool::new(32));
            if let Some(boot) = s.prefix_boot.as_mut() {
                boot.capacity_pages = Some(32);
            }
            s.slot_lo = 5;
            s.slot_hi = 15;
            s.snapshot_row_lo = 5;
            s.next_slot = 5;
            s.snapshot_pages = vec![0..0; 16];
            let prefix: Vec<u32> = (0..128u32).map(|i| 500 + i).collect();
            let mut lease = Some(s.kv_pool.as_ref().unwrap().lease(1).expect("lease"));
            let pages: Vec<i32> = lease
                .as_ref()
                .unwrap()
                .pages()
                .iter()
                .map(|&p| p as i32)
                .collect();
            assert!(s.prefix_store_with_dense(
                &prefix,
                prefix.len(),
                prefix.len(),
                false,
                6,
                i64::from(pages[0]),
                &pages,
                lease.as_mut(),
                1,
                crate::prefix_cache::StateArm::Speculative,
                &[],
                false,
                false,
            ));
            s
        };

        // 1. `abandon_lane_prefix` (invoked by `wide_rebalance` Stage 3 before
        //    `MigratedLive::from_live`) must close any residual `prefix_ticket`
        //    even when `early_prefix_slot` is set, keeping `MigratedLive::from_live`
        //    infallible while NOT touching a `reserved_snapshots` entry that
        //    another lane may have already reused after early publication.
        let mut s = make_serving();
        let ticket = s.prefix_hook.grant_fresh();
        s.cached
            .iter_mut()
            .find(|e| e.slot == 6)
            .expect("slot 6")
            .in_use = true;
        s.reserved_snapshots.insert(7);
        let mut lane = crate::serve::tests::test_live(crate::serve::tests::pair().0);
        lane.early_prefix_slot = Some(6);
        lane.prefix_ticket = Some(ticket);
        lane.resume.snapshot_slot = 7;

        s.abandon_lane_prefix(&mut lane);
        assert!(lane.early_prefix_slot.is_none());
        assert!(lane.prefix_ticket.is_none());
        assert!(
            s.reserved_snapshots.contains(&7),
            "early_prefix_slot abandon must not evict another lane's reused snapshot_slot"
        );
        assert_eq!(s.prefix_hook.metrics().open_tickets, 0);
        assert!(
            crate::serve::lanes::MigratedLive::from_live(lane).is_ok(),
            "abandon_lane_prefix must leave lane fully detached for MigratedLive::from_live"
        );

        // 2. `publish_lane_prefix` and `settle_cut_lane` also release residual
        //    `prefix_ticket` alongside `early_prefix_slot` with zero leaked tickets.
        for use_cut in [false, true] {
            let mut s = make_serving();
            let ticket = s.prefix_hook.grant_fresh();
            s.cached
                .iter_mut()
                .find(|e| e.slot == 6)
                .expect("slot 6")
                .in_use = true;
            let mut lane = crate::serve::tests::test_live(crate::serve::tests::pair().0);
            lane.early_prefix_slot = Some(6);
            lane.prefix_ticket = Some(ticket);
            if use_cut {
                s.settle_cut_lane(&mut lane);
            } else {
                s.publish_lane_prefix(&mut lane);
            }
            assert!(lane.early_prefix_slot.is_none());
            assert!(lane.prefix_ticket.is_none());
            assert_eq!(s.prefix_hook.metrics().open_tickets, 0);
        }
    }

    #[test]
    fn capture_native_failure_skips_boot_self_test_and_persists_token_provenance() {
        let dir = std::env::temp_dir().join(format!(
            "ember-pub-prov-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let capture = std::sync::Arc::new(
            crate::dogfood::RequestCapture::failures_only(&dir).expect("failure collector"),
        );
        let mut s = crate::serve::tests::replay_serving(false, &[], false);
        s.capture = Some(capture);
        let st = crate::serve::self_test::SelfTest::test_running();
        s.self_test = Some(std::sync::Arc::clone(&st));

        let req = serde_json::json!({"messages": [{"role": "user", "content": "hi"}]});
        let mut prov = crate::dogfood::TokenProvenanceLog::new(true);
        prov.record_non_spec(crate::dogfood::ProvenanceMode::Prefill, 0, 1, Some(true));
        prov.record_mtp(crate::dogfood::MtpStepProvenance {
            mode: crate::dogfood::ProvenanceMode::WideSplit,
            start_offset: 1,
            published_len: 3,
            published_usage: &[],
            offered: 2,
            accepted: 2,
            sa_offers: Some((1, 1)),
            mask_active: Some(true),
        });

        // While the boot self-test window is active, neither anomaly nor terminal
        // native failures write a spurious `failure-000001.json.gz`.
        assert!(
            s.capture_native_failure_with_provenance(
                &req,
                &[1, 2, 3, 4],
                "m",
                32,
                "native_tool_capped",
                "chatcmpl-selftest",
                None,
                "text_with_markers",
                Some(&prov),
            )
            .is_none(),
            "active boot self-test must not write a dogfood failure bundle"
        );
        let mut refusal = NativeToolRefusal::parse("malformed");
        refusal.raw_completion = Some("bad".to_string());
        refusal.generated_token_ids = Some(vec![1, 2, 3, 4].into_boxed_slice());
        assert!(
            s.capture_native_error(
                &req,
                &[1, 2, 3, 4],
                "m",
                32,
                &refusal,
                "chatcmpl-selftest-err",
                None,
                Some(&prov),
            )
            .is_none(),
            "active boot self-test refusal must not write a dogfood failure bundle"
        );
        assert_eq!(std::fs::read_dir(&dir).expect("dir").count(), 0);

        // Once the self-test settles, real client failures are captured with
        // their full `source.token_provenance` attribution.
        st.test_settle(true);
        let name = s
            .capture_native_failure_with_provenance(
                &req,
                &[1, 2, 3, 4],
                "m",
                256,
                "tool_frame_undeclared_as_text",
                "chatcmpl-real",
                Some("real-11~r7"),
                "text_with_markers",
                Some(&prov),
            )
            .expect("real client failure must write a bundle");
        assert_eq!(name, "failure-000001.json.gz");

        let file = std::fs::File::open(dir.join(&name)).expect("bundle file");
        let mut decoder = flate2::read::GzDecoder::new(file);
        let trace: serde_json::Value = serde_json::from_reader(&mut decoder).expect("trace json");
        assert_eq!(
            trace["source"]["failure_class"],
            "tool_frame_undeclared_as_text"
        );
        assert_eq!(
            trace["source"]["token_provenance"]["summary"]["total_tokens"],
            4
        );
        assert_eq!(
            trace["source"]["token_provenance"]["summary"]["sa_tail_tokens"],
            1
        );
        assert_eq!(
            trace["source"]["token_provenance"]["summary"]["dspark_tokens"],
            1
        );
        assert_eq!(
            trace["source"]["token_provenance"]["summary"]["dsml_mask_present"],
            true
        );
        assert!(
            trace["source"]["token_provenance"]["summary"]["dsml_mask_retired_at_token"].is_null()
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn has_chain_parent_for_span_uses_indexed_probe_and_reuses_prompt_chain() {
        use std::sync::Arc;

        let mut serving = crate::serve::tests::pooled_hit_serving(4, 32);
        serving.session_cache = true;
        let pool = serving.kv_pool.as_ref().expect("kv pool").clone();
        let boot = serving.prefix_boot.as_ref().expect("boot").clone();
        let render = prefix_render(false, &serving.render);
        let domain = boot.key_with_salt(Vec::new(), render, None).domain_digest();

        // 1. Empty cache: fails closed on invalid spans (`0` / `> len`), returns
        //    `Some(false)` on valid span without touching `resident_chain_index`.
        let ids16 = crate::prompt_token_cache::PromptTokenCache::encode_plain_shared(
            &serving.prompt_tokens,
            &serving.tokenizer,
            "abcdefghijklmnop".to_string(),
        )
        .expect("encode 16 tokens");
        assert_eq!(ids16.len(), 16);
        assert_eq!(
            serving.has_chain_parent_for_span(&ids16, 0, false, StateArm::Dense, None),
            None
        );
        assert_eq!(
            serving.has_chain_parent_for_span(&ids16, 20, false, StateArm::Dense, None),
            None
        );
        assert_eq!(
            serving.has_chain_parent_for_span(&ids16, 12, false, StateArm::Dense, None),
            Some(false)
        );

        // 2. Seed a root checkpoint at span 8 (slot 1) and pre-seed `exact_chain`
        //    for the full 16-token prompt (mirroring admission).
        let _full_chain = serving
            .prompt_tokens
            .lock()
            .unwrap()
            .chain_for(&ids16, 4, domain);
        let mut lease1 = pool.lease(3).expect("lease 3");
        let pages1: Vec<i32> = lease1.pages().iter().map(|&p| p as i32).collect();
        assert!(serving.prefix_store_with_dense_and_salt_shared(
            &ids16,
            8,
            8,
            false,
            1,
            0,
            &pages1,
            Some(&mut lease1),
            pages1.len(),
            StateArm::Dense,
            &[],
            false,
            false,
            None,
        ));

        // Longer span (12 > 8) finds the resident parent in O(P) and syncs the index.
        assert_eq!(
            serving.has_chain_parent_for_span(&ids16, 12, false, StateArm::Dense, None),
            Some(true)
        );
        assert!(serving
            .resident_chain_index
            .is_synced_to_ring_for_page(&serving.cached, 4));
        // Speculative arm cannot continue a Dense parent.
        assert_eq!(
            serving.has_chain_parent_for_span(&ids16, 12, false, StateArm::Speculative, None),
            Some(false)
        );
        // Equal span (8 == 8) is not strictly shorter -> no parent.
        assert_eq!(
            serving.has_chain_parent_for_span(&ids16, 8, false, StateArm::Dense, None),
            Some(false)
        );
        // Unrelated prompt without cached `prompt_tokens` entry falls back cleanly.
        let other = Arc::new((500u32..516).collect::<Vec<u32>>());
        assert_eq!(
            serving.has_chain_parent_for_span(&other, 12, false, StateArm::Dense, None),
            Some(false)
        );
    }
}
