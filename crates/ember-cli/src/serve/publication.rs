//! `finish_lane`/`reply`, the completion group run and the scripted prefill ladder; moved out of `serve.rs` unchanged (wave 0).
use super::*;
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
        // Fence it before the lane is answered: the armed Engram ticket is at
        // the delivery FIFO head and the queued H2D copies still read the
        // lane's input planes. A held lane is a retiring lane too, so this
        // runs before the world-fact return.
        if self
            .spec_staged
            .as_ref()
            .is_some_and(|staged| staged.covers(&lane))
        {
            self.abandon_prepared_successor();
        }
        // A round queued behind the one that ended this lane reads the lane's
        // pages. It is waited out and dropped before they are released. A held
        // lane keeps it: the step its peers commit that round in still runs
        // on this rank, and drops it there.
        if !lane.holds_world_fact()
            && self.spec_queue.round.as_ref().is_some_and(|queued| {
                queued.slots == [usize::try_from(lane.slot).unwrap_or(usize::MAX)]
            })
        {
            self.discard_queued_round();
        }
        if lane.holds_world_fact() {
            return Some(lane);
        }
        self.finish_lane_inner(&mut lane, first_error);
        self.release_lane_pages(&mut lane);
        None
    }

    /// Finish a lane a decode step returned as done, unless its client left.
    ///
    /// A `ClientGone` observed on one rank is a world fact only when the next
    /// step plan names it. Reaping the lane here removed its slot from this
    /// rank's report, so the plan could only say `Lost`: the peers answered
    /// with the typed `lane_retired` frame while this rank's socket ended
    /// silently, and the world front compared that as a divergence. Holding
    /// the lane lets the next plan retire it as `RetireReason::Client` on
    /// every rank; no launch names it in between (`done`).
    #[must_use = "a client-gone lane waits for the step plan that retires it on every rank"]
    pub(crate) fn finish_done_lane(
        &mut self,
        lane: Live,
        first_error: &mut Option<anyhow::Error>,
    ) -> Option<Live> {
        if lane.gone {
            return Some(lane);
        }
        self.finish_lane(lane, first_error)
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
    pub(crate) fn answer_failed_lane(&mut self, lane: &mut Live, err: &anyhow::Error) {
        let answered = lane.streaming
            && !lane.gone
            && lane.completion.is_none()
            && lane.sink.started()
            && lane.sink.is_sse();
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
            self.publish_lane_record(lane, "error");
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
    pub(crate) fn publish_lane_record(&mut self, lane: &Live, finish: &str) {
        record_answer(
            &mut self.metrics,
            lane.ids.len(),
            lane.out.len(),
            lane.resume.prefix_len,
            0,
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
        );
        finish_request(&mut self.metrics, &record);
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
    ///  15/25 C1 turns on the default arm, 26.0 % of the phase's
    /// prompt tokens).
    pub(crate) fn publish_lane_prefix(&mut self, lane: &mut Live) {
        let state_arm = lane_state_arm(lane);
        // A multi-lane cohort is dense by construction only while the cohort
        // mask is off. With the mask on, the cohort calibrates and its
        // speculative probe stages a speculative row; the row's own arm, not
        // the cohort width, is what the cache entry may be stamped with.
        let dense_structural = lane.prefill_cohort > 1 && state_arm == StateArm::Dense;
        if lane.resume.prefix_len > 0 {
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
            );
        } else {
            let lane_pages = lane.pages.clone();
            let stored = self.prefix_store_with_dense(
                &lane.ids,
                lane.cache_boundary,
                lane.session_boundary,
                lane.reasoning_expected,
                lane.resume.snapshot_slot,
                lane.resume.page_base,
                &lane_pages,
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
    ) {
        if resume.prefix_len > 0 {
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
            );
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
        }
    }

    pub(crate) fn finish_lane_inner(
        &mut self,
        lane: &mut Live,
        first_error: &mut Option<anyhow::Error>,
    ) {
        // H1: the drain's prefetch is launched before the commit that may finish
        // this lane. If that launch still stages the lane's pages, the device
        // can read or write them after this function returns the lease. Wait
        // for it before the first unpin and before the lease can drop.
        self.fence_prefetch_naming(lane);
        // A streamed native frame that never closed at a stop/EOS already
        // published a ToolBegin and argument fragments. Presenting those as a
        // success would fabricate a call the model never finished, so the lane
        // answers with the typed incomplete-call error. A token cap is not a
        // failure: the references return the partial call with
        // `finish_reason: length`, and the success tail below does exactly
        // that. No sibling is affected.
        if lane.streaming
            && lane.failure.is_none()
            && native_stop_inside_emitted_call(
                lane.native.as_ref(),
                lane.stopped,
                &self.tokenizer,
                &lane.out,
                &lane.req,
            )
        {
            lane.failure = Some(anyhow::Error::new(NativeStreamFailure(
                "incomplete emitted tool call".to_owned(),
            )));
        }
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
            // and unpin by the wrong key. A capped native tool call is the
            // exception: its prefill completed and snapshotted the prompt
            // boundary, so publishing that checkpoint first is what lets the
            // conversation's next turn restore instead of re-prefilling the
            // whole prompt.
            if e.downcast_ref::<NativeStreamFailure>()
                .is_some_and(NativeStreamFailure::is_incomplete_tool_call)
            {
                self.publish_lane_prefix(lane);
            } else {
                self.prefix_abandon(
                    lane.prefix_ticket,
                    lane.resume.prefix_slot,
                    lane.resume.snapshot_slot,
                );
            }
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
        let released = lane.holdback.finish();
        if !released.is_empty() {
            if lane.logprobs.is_some() {
                append_answer_tokens(&mut lane.out, Some(&mut lane.logprob_entries), released);
            } else {
                append_answer_tokens(&mut lane.out, None, released);
            }
        }
        if lane.streaming && !lane.gone {
            // A successful answer with no published delta (an immediate stop, or
            // a tool-call-only tail) still needs its committed stream framing.
            if !ensure_lane_stream(lane).unwrap_or(false) {
                // The client left at the header. This lane still owns its prefix
                // ticket and its snapshot reservation; an early return here must
                // release both, or the row is `503 snapshot_capacity` until
                // restart.
                self.prefix_abandon(
                    lane.prefix_ticket.take(),
                    lane.resume.prefix_slot,
                    lane.resume.snapshot_slot,
                );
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
            // count; only the two leases it still holds need returning.
            self.prefix_abandon(
                lane.prefix_ticket,
                lane.resume.prefix_slot,
                lane.resume.snapshot_slot,
            );
            return;
        }
        // MTP holds back a suffix that could still become a host stop string.
        // At finalisation the unmatched suffix is released, exactly like the
        // single-request sink; otherwise a stream would drop its last tokens.
        if lane.mtp.is_some() && lane.streaming {
            if let Err(e) = flush_mtp_stream(lane, &self.tokenizer) {
                self.prefix_abandon(
                    lane.prefix_ticket,
                    lane.resume.prefix_slot,
                    lane.resume.snapshot_slot,
                );
                if e.downcast_ref::<ClientGone>().is_some() {
                    note_offline_completion(&mut self.metrics, &lane.chunk.id, lane.out.len());
                    return;
                }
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
        // The token trace is the lane's answer, whatever envelope carries it.
        trace_completion(&lane.chunk.id, &lane.out);
        // A completed lane closes its ticket here. A restore is a confirmed hit;
        // a full prefill is a completed miss and may have stored its span. The
        // entry either path leaves carries the arm this lane's prefill staged.
        self.publish_lane_prefix(lane);
        self.publish_lane_record(lane, finish.as_str());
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
            lane.sink.reply(final_route, "200 OK", &resp.to_string());
        } else if !lane.gone {
            let bytes: Vec<u8> = match tail {
                Some(frames) => {
                    let mut bytes = Vec::new();
                    for frame in &frames {
                        bytes.extend_from_slice(frame.render().as_bytes());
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
    }

    /// Render one finished lane's answer in its own wire shape.
    ///
    /// The chat shape is the pre-existing reply, extension block included. The
    /// Messages and Responses shapes use the same builders their single path
    /// uses (`messages_reply`'s answer/usage pair, `responses_answer` +
    /// `responses_reply`), and a streamed lane also renders the protocol's
    /// terminal event pair. The Anthropic and Responses envelopes have no
    /// extension block, so `ember.*` timing and the prefix decision stay off
    /// them: a client of those surfaces receives the bytes its protocol names.
    pub(crate) fn finish_reply(&mut self, lane: &mut Live, elapsed: f64) -> Result<LaneFinished> {
        // Bound once: the protocol arms below borrow `lane.reply` mutably and
        // may build their stream state from these values.
        let model = lane.chunk.model.clone();
        let ids_len = lane.ids.len() as u64;
        let cached = lane.resume.prefix_len as u64;
        match &mut lane.reply {
            LaneReply::Chat => {
                let mut resp = chat_reply(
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
                })
            }
            LaneReply::Responses { plan, stream } => {
                let (answer, incomplete) = responses_answer(
                    &self.tokenizer,
                    &lane.req,
                    &lane.out,
                    lane.stopped,
                    lane.reasoning_expected,
                )?;
                let usage = responses_usage_for(
                    &self.tokenizer,
                    &lane.ids,
                    &lane.out,
                    cached,
                    lane.reasoning_expected,
                );
                let status = if incomplete {
                    ResponsesStatus::Incomplete
                } else {
                    ResponsesStatus::Completed
                };
                let body = responses_reply(plan, &model, &answer, incomplete, &usage);
                let tail = if lane.streaming {
                    let state = stream.get_or_insert_with(|| plan.stream(&model));
                    // The terminal item is the buffered answer, not whatever
                    // the deltas happened to accumulate.
                    state.set_text(answer.clone());
                    Some(state.finish(status, Some(&usage), None))
                } else {
                    None
                };
                // The `[ request ]` line's word is the single path's
                // (`reply_finish`): a Responses status maps to `stop` or
                // `length`, so one turn cannot log two different finishes.
                let finish = reply_finish(&body).to_string();
                Ok(LaneFinished { body, finish, tail })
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
        let mut inputs = Vec::with_capacity(plan.prompts.len());
        let mut distinct: Vec<(usize, CompletionInput)> = Vec::new();
        for (index, prompt) in plan.prompts.iter().enumerate() {
            if let Some((_, cached)) = distinct
                .iter()
                .find(|(first, _)| plan.request.prompts[*first] == plan.request.prompts[index])
            {
                inputs.push(cached.clone());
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
            distinct.push((index, prepared.clone()));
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

    /// Return every admitted lane's prefix pin and snapshot reservation. A
    /// lane that already finished is not in the slice; calling this twice for
    /// the same lane is therefore not expected.
    pub(crate) fn release_completion_lanes(&mut self, lanes: &mut [Live]) {
        // H1/H2: this is a terminal release (cancel or a wave failure), so the
        // groups' lanes are dropped right after this returns. Drain the
        // prefetched launch and any other serving-stream work before the first
        // lease can return; the cleared prefetch also stops `finish_lane` from
        // waiting on an event that no survivor will read.
        self.fence_all_inflight();
        if !shutdown::requested() {
            if let Err(error) = self.sync_serving_stream() {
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
        for lane in lanes.iter_mut() {
            self.prefix_abandon(
                lane.prefix_ticket.take(),
                lane.resume.prefix_slot,
                lane.resume.snapshot_slot,
            );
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
            self.mtp_catalog.is_some() || self.mtp,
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
            if write_zero_completion_stream(&mut conn.stream, &plan, &self.model_id, prompt_tokens)
                .is_err()
            {
                note_offline_completion(&mut self.metrics, &plan.id, 0);
                return Ok(());
            }
        } else {
            let body = completion_zero_reply(&plan, &self.model_id, prompt_tokens);
            conn.reply("200 OK", &body.to_string());
        }
        record_answer(&mut self.metrics, prompt_tokens as usize, 0, 0, 0);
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
        }
    }
}
