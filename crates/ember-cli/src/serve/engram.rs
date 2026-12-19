//! The Engram arm/delivery/prefetch and the frame helpers; moved out of `serve.rs` unchanged (wave 0).
use super::*;
impl Serving {
    /// Whether this boot runs the captured Engram mailbox handshake.
    pub(crate) fn engram_full(&self) -> bool {
        self.engram_mode.full()
    }

    /// Whether a stop-form Engram abort ran without syncing transfer streams,
    /// meaning queued H2D copies may still read pinned host planes.
    pub(crate) fn engram_staging_unproven(&self) -> bool {
        self.engram_delivery
            .as_ref()
            .is_some_and(crate::engram_delivery::MailboxDelivery::staging_unproven)
    }

    /// Whether this graph is one of the official runtime's Engram-consuming
    /// kinds (prefill, scored prefill, decode, speculative, mixed).
    pub(crate) fn engram_consumes(&self, graph: &str) -> bool {
        self.s
            .session
            .as_ref()
            .is_some_and(|s| s.engram_ready_graphs.contains(graph))
    }

    /// The packed-token rows a graph's `_hash` node writes. The signed token
    /// buffer capacity is the authority; a decode graph whose contract omits
    /// the packed input falls back to its launched width (the padded cover's
    /// covering width), not the live lane count, and a speculative graph to
    /// the packed extent its name declares (the serial path's
    /// `plan.named.graph.packed`). Every other consuming kind must declare the
    /// packed input: staging its mailbox needs the count its hash grid writes,
    /// and guessing another capacity would read ids the graph never wrote.
    pub(crate) fn engram_rows_for(&self, graph: &str) -> Result<usize> {
        if let Some(delivery) = self.engram_delivery.as_ref() {
            if let Some(rows) = delivery.cached_graph_rows(graph) {
                return Ok(rows);
            }
            let rows = engram_tokens_for(&self.contracts, &self.s.plan, graph)?;
            delivery.cache_graph_rows(graph, rows);
            return Ok(rows);
        }
        engram_tokens_for(&self.contracts, &self.s.plan, graph)
    }

    /// The live prefix a launch consumes. A prefill report names its prompt
    /// window; every other consuming launch consumes its whole packed width.
    pub(crate) fn engram_live_tokens(
        report: &crate::contract_stage::Report,
        tokens: usize,
    ) -> usize {
        if report.prompt_end > report.prompt_start {
            report
                .prompt_end
                .saturating_sub(report.prompt_start)
                .min(tokens)
        } else {
            tokens
        }
    }

    /// Enqueue the mailbox delivery for one consuming launch before the graph
    /// is launched. `tokens` is the graph's packed-token capacity (the count
    /// its `_hash` grid writes) and `live_tokens` is the prefix this launch
    /// consumes; only the latter's rows are gathered and uploaded.
    pub(crate) fn begin_engram_delivery(
        &mut self,
        graph: &str,
        sequence: i64,
        tokens: usize,
        live_tokens: usize,
    ) -> Result<Option<u32>> {
        if !self.engram_full() {
            return Ok(None);
        }
        let Some(delivery) = self.engram_delivery.as_mut() else {
            return Ok(None);
        };
        delivery.begin(&self.s, graph, sequence, tokens, live_tokens)
    }

    /// Launch a graph after arming its Engram delivery, returning the guard
    /// that owns the armed ticket.
    ///
    /// The caller must keep the guard for as long as the launch record lives.
    /// A normal drain consumes the ticket with `finish_engram_after`; any exit
    /// path that drops this launch without that finish makes the guard abort
    /// the delivery, so the FIFO never holds a ticket for an abandoned launch.
    /// On a launch failure the transfer streams are unblocked here, before the
    /// error returns and no guard exists.
    pub(crate) fn launch_with_engram(
        &mut self,
        exec: u64,
        graph: &str,
        sequence: i64,
        tokens: usize,
        live_tokens: usize,
    ) -> Result<Option<crate::engram_delivery::EngramTicketGuard>> {
        let generation = match self.begin_engram_delivery(graph, sequence, tokens, live_tokens) {
            Ok(generation) => generation,
            Err(error) => {
                if let Some(delivery) = self.engram_delivery.as_mut() {
                    delivery.abort();
                }
                return Err(error);
            }
        };
        let span = self.acct(RoundSpan::Launch);
        let launched = self.launch(exec, graph);
        self.acct(span);
        match launched {
            Ok(()) => {
                // Only the launch that armed a frame records its consumer
                // event. A launch with no rows (`begin` returned `None`) must
                // not take the frame an earlier arm queued: it would record
                // the consumer edge before the graph that reads the plane has
                // even launched.
                if generation.is_some() {
                    self.record_engram_consumer()?;
                }
                Ok(generation.map(|generation| {
                    self.engram_delivery
                        .as_ref()
                        .expect("a guarded launch owns a delivery")
                        .guard(generation)
                }))
            }
            Err(error) => {
                if let Some(delivery) = self.engram_delivery.as_mut() {
                    delivery.abort();
                }
                Err(error)
            }
        }
    }

    /// Launch a graph whose Engram frame was armed by a prefill lookahead.
    ///
    /// The ticket was posted, its HtoD queued after the previous chunk's
    /// consumer event, and its `Job` sent while the previous graph ran. This
    /// function only launches, records the consumer event and hands the
    /// existing guard to the launch record; it must not call `begin` again or
    /// the frame would be staged twice.
    pub(crate) fn launch_with_engram_armed(
        &mut self,
        exec: u64,
        graph: &str,
        guard: crate::engram_delivery::EngramTicketGuard,
    ) -> Result<Option<crate::engram_delivery::EngramTicketGuard>> {
        match self.launch(exec, graph) {
            Ok(()) => {
                self.record_engram_consumer()?;
                Ok(Some(guard))
            }
            Err(error) => {
                if let Some(delivery) = self.engram_delivery.as_mut() {
                    delivery.abort();
                }
                Err(error)
            }
        }
    }

    /// Launch a graph whose Engram frame a lookahead armed, in either form.
    ///
    /// A `Staged` prefetch already queued its HtoD and only needs the launch.
    /// A `Gathered` prefetch holds host bytes: this copies them into a staging
    /// frame and queues the HtoD against the previous consumer event *now*,
    /// then launches. The copy is the deferred lookahead's only cost at the
    /// rung; the 0.2 s gather it replaces already ran under the previous rung.
    pub(crate) fn launch_with_engram_prearmed(
        &mut self,
        exec: u64,
        graph: &str,
        prearmed: PrearmedEngram,
    ) -> Result<Option<crate::engram_delivery::EngramTicketGuard>> {
        match prearmed {
            PrearmedEngram::Staged { guard, .. } => {
                self.launch_with_engram_armed(exec, graph, guard)
            }
            PrearmedEngram::Gathered {
                graph: _,
                sequence,
                pending,
            } => {
                let tokens = if pending.has_consumed_prefix() {
                    self.engram_rows_for(graph)?
                } else {
                    pending.tokens_capacity()
                };
                let guard = {
                    let Some(delivery) = self.engram_delivery.as_mut() else {
                        return Err(anyhow::anyhow!(
                            "an Engram lookahead has no delivery to complete"
                        ));
                    };
                    match delivery
                        .complete_prefetch_for_tokens(&self.s, graph, sequence, tokens, pending)
                    {
                        Ok(generation) => delivery.guard(generation),
                        Err(error) => {
                            delivery.abort();
                            return Err(error);
                        }
                    }
                };
                self.launch_with_engram_armed(exec, graph, guard)
            }
        }
    }

    /// Launch a graph using a strict contiguous prefix slice (`slice_tokens`)
    /// from an already-gathered non-CP [`crate::engram_delivery::PendingPrefetch`],
    /// advancing `pending`'s consumed offset without releasing its prefetch slot.
    ///
    /// The caller MUST keep `pending` alive until after the returned
    /// [`crate::engram_delivery::EngramTicketGuard`] finishes or aborts.
    pub(crate) fn launch_with_engram_prefix_prearmed(
        &mut self,
        exec: u64,
        graph: &str,
        sequence: i64,
        tokens: usize,
        pending: &mut crate::engram_delivery::PendingPrefetch,
        slice_tokens: usize,
    ) -> Result<Option<crate::engram_delivery::EngramTicketGuard>> {
        let guard = {
            let Some(delivery) = self.engram_delivery.as_mut() else {
                return Err(anyhow::anyhow!(
                    "an Engram prefix sub-slice has no delivery to complete"
                ));
            };
            match delivery.complete_prefetch_prefix_slice(
                &self.s,
                graph,
                sequence,
                tokens,
                pending,
                slice_tokens,
            ) {
                Ok(generation) => delivery.guard(generation),
                Err(error) => {
                    delivery.abort();
                    return Err(error);
                }
            }
        };
        self.launch_with_engram_armed(exec, graph, guard)
    }

    /// Launch a multi-lane packed prefill graph whose Engram frame was
    /// prefetched as one cohort on the host while the previous launch ran.
    pub(crate) fn launch_with_engram_packed_prearmed(
        &mut self,
        exec: u64,
        graph: &str,
        sequence: i64,
        tokens: usize,
        pending: crate::engram_delivery::PendingPrefetch,
    ) -> Result<Option<crate::engram_delivery::EngramTicketGuard>> {
        let guard = {
            let Some(delivery) = self.engram_delivery.as_mut() else {
                return Err(anyhow::anyhow!(
                    "a packed Engram lookahead has no delivery to complete"
                ));
            };
            match delivery.complete_prefetch_for_tokens(&self.s, graph, sequence, tokens, pending) {
                Ok(generation) => delivery.guard(generation),
                Err(error) => {
                    delivery.abort();
                    return Err(error);
                }
            }
        };
        self.launch_with_engram_armed(exec, graph, guard)
    }

    /// Launch a multi-lane packed prefill graph by stitching already-gathered
    /// per-lane admission prefetches into one Engram upload.
    pub(crate) fn launch_with_engram_prearmed_concat(
        &mut self,
        exec: u64,
        graph: &str,
        sequence: i64,
        tokens: usize,
        pendings: Vec<crate::engram_delivery::PendingPrefetch>,
    ) -> Result<Option<crate::engram_delivery::EngramTicketGuard>> {
        let guard = {
            let Some(delivery) = self.engram_delivery.as_mut() else {
                return Err(anyhow::anyhow!(
                    "a concatenated Engram lookahead has no delivery to complete"
                ));
            };
            match delivery.complete_prefetch_concat(&self.s, graph, sequence, tokens, pendings) {
                Ok(generation) => delivery.guard(generation),
                Err(error) => {
                    delivery.abort();
                    return Err(error);
                }
            }
        };
        self.launch_with_engram_armed(exec, graph, guard)
    }

    /// Arm a deferred multi-lane host lookahead for the next predicted packed
    /// prefill cohort while the current packed cohort executes on the device.
    pub(crate) fn prefetch_packed_prefill_lookahead(
        &mut self,
        graph: &str,
        key: crate::engram_delivery::PackedLookaheadKey,
        windows: &[crate::engram_delivery::PackedPromptWindow<'_>],
    ) -> Result<bool> {
        if !self.engram_full() || !self.engram_consumes(graph) || windows.is_empty() {
            return Ok(false);
        }
        let tokens = self.engram_rows_for(graph)?;
        let Some(delivery) = self.engram_delivery.as_mut() else {
            return Ok(false);
        };
        delivery.arm_packed_prefill_lookahead(graph, key, tokens, windows)
    }

    /// Drop any armed packed-prefill lookahead so its prefetch slot is freed
    /// once a drained cohort burst finishes.
    pub(crate) fn clear_packed_engram_lookahead(&mut self) {
        if let Some(delivery) = self.engram_delivery.as_mut() {
            delivery.clear_packed_lookahead();
        }
    }

    /// Resolve the rank-local Zig-Zag CP Engram shard plan expected for
    /// `(graph, tokens, live_tokens)`, or `None` when CP shard-only delivery
    /// does not apply.
    pub(crate) fn expected_cp_engram_shard(
        &self,
        graph: &str,
        tokens: usize,
        live_tokens: usize,
    ) -> Option<crate::engram_delivery::CpShardPlan> {
        self.engram_delivery
            .as_ref()
            .and_then(|delivery| delivery.cp_shard_for_launch(graph, tokens, live_tokens))
    }

    /// Record the just-launched graph as the consumer of its Engram frame.
    pub(crate) fn record_engram_consumer(&mut self) -> Result<()> {
        // The graph is on the serving stream now. Its completion is the
        // consumer edge the next launch's HtoD waits on; a failure to record
        // it leaves the device plane unguarded, so fail closed.
        let stream = self.stream;
        let consumer = match self.engram_delivery.as_mut() {
            Some(delivery) => delivery.record_consumer(&self.s, stream).err(),
            None => None,
        };
        if let Some(error) = consumer {
            // No consumer event names this graph, so the next copy would
            // not be ordered after it. Drain the serving stream before
            // aborting: even if serving continues on a dead context, the
            // graph has finished reading the plane before any later HtoD
            // can run.
            let _ = self
                .sync_stream_watched("engram consumer fence", super::stall::RoundShape::default());
            if let Some(delivery) = self.engram_delivery.as_mut() {
                delivery.abort();
            }
            self.context_dead = true;
            return Err(error);
        }
        Ok(())
    }

    /// Arm the next rung's Engram rows while the current graph executes.
    ///
    /// The prompt is immutable, so the next chunk's row ids are a pure
    /// function of `ids[..]` and the signed catalog. Hashing and staging
    /// them here moves the 25–40 ms mailbox gather off the next rung's
    /// critical path; the transfer stream still waits on this graph's consumer
    /// event before it overwrites the one device compact plane.
    ///
    /// This is the default prefill Engram arm (`docs/564`) on both prefill
    /// ladders: the dense one and the publisher's MTP one. It leaves every
    /// launch and graph untouched and only fills the same compact planes
    /// earlier. A whole ladder queues the next rung's HtoD behind this graph's
    /// consumer event. A chunk-stepped continuous join (`whole_ladder == false`)
    /// interleaves decode launches, so it gathers into a host lookahead buffer
    /// instead and copies it into a frame at the rung's own launch
    /// (`docs/492` §7). Ineligible rungs retain the captured mailbox handshake.
    pub(crate) fn prefetch_prefill_lookahead(
        &mut self,
        ids: &[u32],
        graph: &str,
        sequence: i64,
        start: usize,
        end: usize,
        whole_ladder: bool,
        prearmed: &mut Option<PrearmedEngram>,
    ) -> Result<()> {
        let arm = crate::engram_delivery::prefill_lookahead_arm(whole_ladder);
        if prearmed.is_some()
            || !self.engram_full()
            || !self.engram_consumes(graph)
            || start >= end
            || end > ids.len()
        {
            return Ok(());
        }
        let tokens = self.engram_rows_for(graph)?;
        let window = end - start;
        if window == 0 || window > tokens {
            return Ok(());
        }
        let live_tokens = window;
        let Some(delivery) = self.engram_delivery.as_mut() else {
            return Ok(());
        };
        match arm {
            crate::engram_delivery::PrefillLookahead::Staged => {
                let Some((_generation, guard)) = delivery.prefetch_prefill_rows(
                    &self.s,
                    graph,
                    sequence,
                    tokens,
                    live_tokens,
                    ids,
                    start,
                    end,
                )?
                else {
                    return Ok(());
                };
                *prearmed = Some(PrearmedEngram::Staged {
                    graph: graph.to_string(),
                    sequence,
                    guard,
                });
            }
            crate::engram_delivery::PrefillLookahead::Deferred => {
                let Some(pending) = delivery.prefetch_prefill_rows_deferred_for_graph(
                    graph,
                    tokens,
                    live_tokens,
                    ids,
                    start,
                    end,
                )?
                else {
                    return Ok(());
                };
                *prearmed = Some(PrearmedEngram::Gathered {
                    graph: graph.to_string(),
                    sequence,
                    pending,
                });
            }
        }
        Ok(())
    }

    /// The first report whose launch consumes Engram rows, in launch order.
    ///
    /// Both ladders open with `init` (or `restore` on a hit), which consumes
    /// no Engram rows. Window 0 is therefore the first *prefill* rung, not
    /// report 0; a prefetch that named report 0 would hash nothing and leave
    /// the first window on the captured mailbox handshake.
    pub(crate) fn first_engram_rung(
        reports: &[crate::contract_stage::Report],
        consumes: impl Fn(&str) -> bool,
    ) -> Option<usize> {
        reports.iter().position(|report| {
            report.prompt_end > report.prompt_start
                && report.sequence > 0
                && consumes(&report.graph)
        })
    }

    /// Hash and gather the first Engram-consuming rung's rows at admission.
    ///
    /// The per-rung lookahead is armed by a rung that has already launched, so
    /// window 0 has no predecessor and arrives through the captured mailbox
    /// handshake: the graph must hash and publish its ids before the worker can
    /// gather (25–40 ms per rung, 94.6 ms on the first piped window). This arm
    /// starts the same worker on the same `host_prefill_rows` before the
    /// ladder's `init`/`restore` launch. That rung consumes no rows and leaves
    /// the arm through [`Self::take_prearmed_engram`]; the first prefill launch
    /// then takes it without re-hashing.
    ///
    /// A whole ladder stages window 0's frame and queues its HtoD immediately.
    /// A chunk-stepped continuous join interleaves decode launches before its
    /// first rung, so `whole_ladder == false` selects the deferred arm: the
    /// rows stay in the host lookahead buffer until the rung's own launch
    /// (`docs/492` §7). The callers are `prefill_begin`,
    /// `prefill_begin_with_cap` and `mtp_prefill_lane`.
    pub(crate) fn prefetch_first_engram_rung(
        &mut self,
        ids: &[u32],
        reports: &[crate::contract_stage::Report],
        whole_ladder: bool,
        prearmed: &mut Option<PrearmedEngram>,
    ) -> Result<()> {
        // The readiness set lives on the session. A scripted CPU replay has
        // none (`Serving::s` is empty) and no delivery to arm; a boot without
        // the mailbox has nothing to prefetch. Returning here keeps this path
        // off every CPU replay, exactly like the per-rung lookahead, which is
        // only reached after a production launch.
        if self.engram_delivery.is_none() {
            return Ok(());
        }
        let Some(index) = Self::first_engram_rung(reports, |graph| self.engram_consumes(graph))
        else {
            return Ok(());
        };
        let report = &reports[index];
        let graph = report.graph.clone();
        let sequence = report.sequence;
        let (start, end) = (report.prompt_start, report.prompt_end);
        self.prefetch_prefill_lookahead(ids, &graph, sequence, start, end, whole_ladder, prearmed)
    }

    /// Take the staged next-rung frame for this launch.
    ///
    /// A staged admission arm names the first consuming rung, which follows an
    /// `init`/`restore` rung that consumes no rows. That rung must leave the
    /// guard for the launch it was armed for: taking it would drop the guard
    /// and abort the delivery. A consuming launch takes the arm even on a
    /// graph/sequence mismatch, so a stale frame is released instead of
    /// staying at the FIFO head.
    pub(crate) fn take_prearmed_engram(
        prearmed: &mut Option<PrearmedEngram>,
        consumes: bool,
        graph: &str,
        sequence: i64,
    ) -> Option<PrearmedEngram> {
        if !consumes {
            return None;
        }
        prearmed
            .take()
            .filter(|prearmed| prearmed.names(graph, sequence))
    }

    /// Report the mailbox workers' outcome after the model stream has synced.
    pub(crate) fn finish_engram_delivery(&mut self) -> Result<()> {
        let Some(delivery) = self.engram_delivery.as_mut() else {
            return Ok(());
        };
        delivery.finish()
    }

    /// Consume the oldest Engram ticket after the model-stream wait, even when
    /// that wait failed.
    ///
    /// A launch whose completion wait failed still owns its ticket; leaving it
    /// armed makes the next request's `finish` report this launch. The wait
    /// error wins; a worker failure found while consuming the ticket is logged
    /// instead of replacing it.
    pub(crate) fn finish_engram_after(&mut self, waited: Result<()>) -> Result<()> {
        let finished = self.finish_engram_delivery();
        match (waited, finished) {
            (Ok(()), finished) => finished,
            (Err(error), Ok(())) => Err(error),
            (Err(error), Err(worker)) => {
                serve_err!("[  warn  ] Engram finish after a failed wait: {worker:#}");
                Err(error)
            }
        }
    }

    /// Stage one frame and launch it block by block, then keep decoding until
    /// the budget is spent or the record reports the request finished.
    pub(crate) fn run_frame(
        &mut self,
        fr: &ember_core::Frame,
        names: &[String],
        budget: i64,
        policy: EosPolicy,
        token_stops: &[Vec<u32>],
        generation: i64,
        logprob_request: Option<&ChatLogprobRequest>,
        mut on_token: impl FnMut(&[u32], &[TokenLogprob]) -> Result<()>,
    ) -> Result<(Vec<u32>, bool, Vec<TokenLogprob>, usize)> {
        // A CPU replay has no package or CUDA session to stage or launch. The
        // script supplies one publication per token; the request path around
        // this call (the synthesized frame, the sink, the reply renderer and
        // the request record) is the production one.
        #[cfg(test)]
        if let Some(script) = self.scripted.as_ref() {
            let mut out = Vec::new();
            for token in &script.tokens {
                out.push(*token);
                on_token(&out, &[])?;
            }
            let generated = out.len();
            return Ok((out, script.stopped, Vec::new(), generated));
        }
        let launches = fr.launches.min(names.len());
        let mut out: Vec<u32> = Vec::new();
        let mut logprob_entries: Vec<TokenLogprob> = Vec::new();
        let mut holdback = TokenHoldback::new(token_stops);
        let mut stopped = false;
        let mut generated = 0usize;
        // A suppressed terminal whose value is republished unchanged does not
        // advance `generated`; the budget still bounds how many launches a
        // request may take, so a stuck sampler ends as `length` rather than
        // looping forever.
        let mut decode_launches = 0usize;
        let trace = crate::serve_log::trace_resume_enabled();
        // `run_frame_with_engram` writes staging buffers directly; invalidate
        // the grouped-wave shadow so later waves cannot trust stale entries.
        self.wave_resident.invalidate();
        let allow_static_elision = self.dense_resident.is_enabled();
        let launch_index = fr.launch_index();
        let mut zero_buf: Vec<u8> = Vec::new();
        let mut block_writes: Vec<&ember_core::FrameWrite> = Vec::new();
        let mut arena_copies: Vec<(u64, usize, usize)> = Vec::new();

        for (k, name) in names[..launches].iter().enumerate() {
            block_writes.clear();
            block_writes.extend(launch_index.indices(k).iter().map(|&i| &fr.writes[i]));
            let mut max_zero = 0usize;
            for w in &block_writes {
                if w.data.is_none() {
                    max_zero = max_zero.max(w.len);
                }
            }
            if zero_buf.len() < max_zero {
                zero_buf.resize(max_zero, 0);
            }
            let mut stage_items: Vec<(u64, usize, usize, (&[u8], &str))> =
                Vec::with_capacity(block_writes.len());
            let mut total_bytes = 0usize;
            for (idx, w) in block_writes.iter().enumerate() {
                let va = self.s.staging.staging_va(w)?;
                let data: &[u8] = match w.data.as_deref() {
                    Some(d) => d,
                    None => &zero_buf[..w.len],
                };
                // The probe the packager asked for: on the launch that restores a
                // prefix, the rows it reads, the row it writes into, and the
                // consumption it expects. A restore that looks right here and answers
                // wrongly is the state, not the staging; one with a wrong row is this
                // code. Both are worth the two lines.
                if trace
                    && matches!(
                        w.buffer.as_str(),
                        "state_source_slots"
                            | "state_destination_slots"
                            | "state_expected_consumed"
                            | "state_operation"
                            | "request_state_rows"
                    )
                {
                    let words: Vec<i64> = data
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|c| i64::from_le_bytes(*c))
                        .collect();
                    serve_err!("[ resume ] launch {k} {name} {} = {words:?}", w.buffer);
                }
                if data.is_empty() {
                    continue;
                }
                total_bytes = total_bytes
                    .checked_add(data.len())
                    .ok_or_else(|| anyhow::anyhow!("engram staging bytes overflow usize"))?;
                stage_items.push((va, data.len(), idx, (data, w.buffer.as_str())));
            }
            super::mtp::wave_upload::sort_disjoint_va_ops(&mut stage_items);
            if !stage_items.is_empty()
                && self.mtp_upload_arena.is_none()
                && !self.mtp_upload_arena_failed
            {
                match crate::session::RoundUploadArena::new(total_bytes.max(128 << 10)) {
                    Ok(arena) => self.mtp_upload_arena = Some(arena),
                    Err(_) => self.mtp_upload_arena_failed = true,
                }
            }
            let mut async_in_flight = false;
            if !stage_items.is_empty() && self.mtp_upload_arena.is_some() {
                {
                    let arena = self
                        .mtp_upload_arena
                        .as_mut()
                        .expect("arena checked Some above");
                    arena.begin_round(total_bytes)?;
                    arena_copies.clear();
                    for &(va, len, _, (data, _)) in &stage_items {
                        let offset = arena.put(data)?;
                        super::mtp::wave_upload::push_coalesced_copy(
                            &mut arena_copies,
                            va,
                            offset,
                            len,
                        );
                    }
                }
                for &(va, offset, len) in &arena_copies {
                    let copy_res = {
                        let arena = self
                            .mtp_upload_arena
                            .as_ref()
                            .expect("arena present during enqueue");
                        self.s
                            .cuda
                            .copy_htod_async(self.stream, va, arena.get(offset, len))
                            .with_context(|| format!("serve staging at {va:#x}"))
                    };
                    async_in_flight = true;
                    if let Err(error) = copy_res {
                        if self
                            .sync_stream_watched(
                                "engram run-frame staging abort",
                                super::stall::RoundShape::default(),
                            )
                            .is_err()
                        {
                            std::mem::forget(self.mtp_upload_arena.take());
                        }
                        return Err(error);
                    }
                }
            } else {
                for &(va, _, _, (data, label)) in &stage_items {
                    self.s
                        .cuda
                        .copy_htod(va, data)
                        .with_context(|| format!("serve staging {label} at {va:#x}"))?;
                }
            }
            let sampling_launch = is_sampling_launch(&self.contracts, name);
            let launch_res: Result<()> = (|| {
                if sampling_launch {
                    let left = budget.saturating_sub(generated as i64).max(0) as usize;
                    let lanes = [RequestedLane {
                        lane: 0,
                        slot: 0,
                        generation,
                        sequence: None,
                        request: logprob_request,
                        max_tokens: logprob_request.map(|_| left),
                    }];
                    crate::logprobs_live::stage_requests(
                        &mut self.s,
                        self.logprob_geometry.as_ref(),
                        &lanes,
                    )?;
                }
                let exec = *self
                    .built
                    .get(name)
                    .ok_or_else(|| anyhow::anyhow!("graph {name} was never instantiated"))?;
                self.launch(exec, name)
            })();
            if let Err(error) = launch_res {
                if async_in_flight
                    && self
                        .sync_stream_watched(
                            "engram run-frame launch abort",
                            super::stall::RoundShape::default(),
                        )
                        .is_err()
                {
                    std::mem::forget(self.mtp_upload_arena.take());
                }
                return Err(error);
            }
            if let Err(error) = self.sync_stream_watched(
                "engram run-frame launch",
                super::stall::RoundShape::default(),
            ) {
                if async_in_flight {
                    std::mem::forget(self.mtp_upload_arena.take());
                }
                return Err(error);
            }
            if sampling_launch {
                self.dump_logits()?;
            }
            if sampling_launch && logprob_request.is_some() {
                let geometry = self.logprob_geometry.as_ref().ok_or_else(|| {
                    LogprobHttpError::internal(
                        "validated logprob request lost its package geometry",
                    )
                })?;
                let left = budget.saturating_sub(generated as i64).max(0) as usize;
                let lanes = [RequestedLane {
                    lane: 0,
                    slot: 0,
                    generation,
                    sequence: None,
                    request: logprob_request,
                    max_tokens: Some(left),
                }];
                let publication = crate::logprobs_live::read_launch(
                    &self.s,
                    geometry,
                    signed_vocabulary(&self.contracts)?,
                    &self.eos,
                    None,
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
                // The record does not carry the token that ends the answer; the
                // pending slot is where the stop id appears. `published_record_tokens`
                // only sets `stopped` for an id present in the record vector, so a
                // status-2 row with an empty vector carries its terminal here and
                // nowhere else. Treat that read as the terminal, and count it once.
                let pending = read_i64(&self.s, "request_pending_token").unwrap_or(-1);
                let pending_terminal =
                    !publication.stopped && pending >= 0 && self.eos.contains(&(pending as u32));
                let terminal = publication.stopped || pending_terminal;
                let mut consumed = 0usize;
                let mut matched_stop = false;
                for (token, entry) in publication.tokens.into_iter().zip(publication.entries) {
                    consumed += 1;
                    if holdback.push_into(token, Some(entry), &mut out, Some(&mut logprob_entries))
                    {
                        matched_stop = true;
                        break;
                    }
                }
                let suppressed =
                    !matched_stop && terminal && policy.suppresses(generated + consumed);
                generated += consumed + usize::from(terminal);
                if consumed > 0 {
                    on_token(&out, &logprob_entries)?;
                }
                if matched_stop || (terminal && !suppressed) {
                    stopped = true;
                    break;
                }
                // A suppressed terminal is counted above and stays pending as
                // the next input.
                continue;
            }
            // The last prefill publishes the first token, every decode launch the
            // next one; both land in request_pending_token. A snapshot launch
            // republishes the same token, so the launch kind decides whether the
            // slot is a new sample. The value alone cannot: the model may sample
            // the same id twice, and a token stop may need that second id.
            let pending = read_i64(&self.s, "request_pending_token").unwrap_or(-1);
            let before = out.len();
            if apply_template_pending(
                pending,
                sampling_launch,
                &self.eos,
                policy,
                &mut holdback,
                &mut out,
                &mut generated,
            ) == TemplatePending::Stop
            {
                stopped = true;
                break;
            }
            if out.len() != before {
                on_token(&out, &logprob_entries)?;
            }
        }
        // Continue with the decode block, one token per launch, the way the
        // CLI's loops do.
        let last = names[launches.saturating_sub(1)].clone();
        let mut sub = read_record_full(&self.s, 0).map(|r| r.1).unwrap_or(0);
        #[derive(Clone, Copy)]
        enum DecodeOverride {
            Static,
            SubmissionSequence,
            PleWeights,
            PleScales,
        }
        let mut decode_template: Vec<(u64, &ember_core::FrameWrite, DecodeOverride)> = Vec::new();
        let mut decode_elidable: Vec<bool> = Vec::new();
        let mut decode_ops: Vec<(u64, usize, usize, usize)> = Vec::new();
        let mut decode_template_built = false;
        let mut static_resident = false;
        let mut weights = Vec::new();
        let mut scales = Vec::new();
        let sampling_decode = is_sampling_launch(&self.contracts, &last);
        while generated < budget as usize {
            // A single-request decode round is one more step the world's plan
            // board can be waiting behind.
            self.note_plan_progress();
            decode_launches += 1;
            if decode_launches > budget as usize {
                break;
            }
            if let Ok(rec) = read_record_full(&self.s, 0) {
                if template_status_ends(rec.5, generated, policy) {
                    break;
                }
            }
            let Some(hash_va) = self.hash_va else { break };
            let mut hb = [0u8; 16 * 8];
            self.s.readback().read(
                crate::session::readback::Site::EngramHashes,
                &mut hb,
                hash_va,
            )?;
            let mut ids = [0u64; 16];
            for (dst, chunk) in ids.iter_mut().zip(hb.chunks_exact(8)) {
                *dst = u64::from_le_bytes(chunk.try_into().unwrap());
            }
            if ids.iter().all(|&x| x == 0) {
                break;
            }
            let table = self.table.as_mut().ok_or_else(|| {
                anyhow::anyhow!("this frame stages PLE rows but the package has no Engram table")
            })?;
            table.fetch_rows_into(&mut self.s.pkg, &ids, &mut weights, &mut scales)?;
            sub += 1;
            let sub_bytes = sub.to_le_bytes();
            if !decode_template_built {
                block_writes.clear();
                block_writes.extend(
                    launch_index
                        .indices(fr.launches - 1)
                        .iter()
                        .map(|&i| &fr.writes[i]),
                );
                let mut max_zero = zero_buf.len();
                decode_template.reserve(block_writes.len());
                let mut meta: Vec<(u64, usize, &str, bool)> =
                    Vec::with_capacity(block_writes.len());
                for &w in &block_writes {
                    let va = self.s.staging.staging_va(w)?;
                    let kind = match w.buffer.as_str() {
                        "submission_sequence" => DecodeOverride::SubmissionSequence,
                        "ple_weights" => DecodeOverride::PleWeights,
                        "ple_scales" => DecodeOverride::PleScales,
                        _ => {
                            if w.data.is_none() {
                                max_zero = max_zero.max(w.len);
                            }
                            DecodeOverride::Static
                        }
                    };
                    let len = match kind {
                        DecodeOverride::SubmissionSequence => sub_bytes.len(),
                        DecodeOverride::PleWeights => weights.len(),
                        DecodeOverride::PleScales => scales.len(),
                        DecodeOverride::Static => w.data.as_ref().map_or(w.len, Vec::len),
                    };
                    meta.push((
                        va,
                        len,
                        w.buffer.as_str(),
                        matches!(kind, DecodeOverride::Static),
                    ));
                    decode_template.push((va, w, kind));
                }
                if zero_buf.len() < max_zero {
                    zero_buf.resize(max_zero, 0);
                }
                decode_elidable = compute_decode_static_elidable(&meta);
                decode_template_built = true;
            }
            decode_ops.clear();
            let mut total_bytes = 0usize;
            for (idx, &(va, w, kind)) in decode_template.iter().enumerate() {
                if static_resident && allow_static_elision && decode_elidable[idx] {
                    continue;
                }
                let len = match kind {
                    DecodeOverride::SubmissionSequence => sub_bytes.len(),
                    DecodeOverride::PleWeights => weights.len(),
                    DecodeOverride::PleScales => scales.len(),
                    DecodeOverride::Static => w.data.as_ref().map_or(w.len, Vec::len),
                };
                if len == 0 {
                    continue;
                }
                total_bytes = total_bytes
                    .checked_add(len)
                    .ok_or_else(|| anyhow::anyhow!("engram decode staging bytes overflow usize"))?;
                decode_ops.push((va, len, idx, idx));
            }
            super::mtp::wave_upload::sort_disjoint_va_ops(&mut decode_ops);
            if !decode_ops.is_empty()
                && self.mtp_upload_arena.is_none()
                && !self.mtp_upload_arena_failed
            {
                match crate::session::RoundUploadArena::new(total_bytes.max(128 << 10)) {
                    Ok(arena) => self.mtp_upload_arena = Some(arena),
                    Err(_) => self.mtp_upload_arena_failed = true,
                }
            }
            let mut async_in_flight = false;
            if !decode_ops.is_empty() && self.mtp_upload_arena.is_some() {
                {
                    let arena = self
                        .mtp_upload_arena
                        .as_mut()
                        .expect("arena checked Some above");
                    arena.begin_round(total_bytes)?;
                    arena_copies.clear();
                    for &(va, len, _, idx) in &decode_ops {
                        let (_, w, kind) = decode_template[idx];
                        let data: &[u8] = match kind {
                            DecodeOverride::SubmissionSequence => &sub_bytes,
                            DecodeOverride::PleWeights => &weights,
                            DecodeOverride::PleScales => &scales,
                            DecodeOverride::Static => match w.data.as_deref() {
                                Some(d) => d,
                                None => &zero_buf[..w.len],
                            },
                        };
                        let offset = arena.put(data)?;
                        super::mtp::wave_upload::push_coalesced_copy(
                            &mut arena_copies,
                            va,
                            offset,
                            len,
                        );
                    }
                }
                for &(va, offset, len) in &arena_copies {
                    let copy_res = {
                        let arena = self
                            .mtp_upload_arena
                            .as_ref()
                            .expect("arena present during enqueue");
                        self.s
                            .cuda
                            .copy_htod_async(self.stream, va, arena.get(offset, len))
                            .with_context(|| format!("decode staging at {va:#x}"))
                    };
                    async_in_flight = true;
                    if let Err(error) = copy_res {
                        if self
                            .sync_stream_watched(
                                "engram run-frame decode abort",
                                super::stall::RoundShape::default(),
                            )
                            .is_err()
                        {
                            std::mem::forget(self.mtp_upload_arena.take());
                        }
                        return Err(error);
                    }
                }
            } else {
                for &(_, _, _, idx) in &decode_ops {
                    let (va, w, kind) = decode_template[idx];
                    let data: &[u8] = match kind {
                        DecodeOverride::SubmissionSequence => &sub_bytes,
                        DecodeOverride::PleWeights => &weights,
                        DecodeOverride::PleScales => &scales,
                        DecodeOverride::Static => match w.data.as_deref() {
                            Some(d) => d,
                            None => &zero_buf[..w.len],
                        },
                    };
                    self.s.cuda.copy_htod(va, data)?;
                }
            }
            let sampling_launch = sampling_decode;
            let launch_res: Result<()> = (|| {
                if sampling_launch {
                    let left = budget.saturating_sub(generated as i64).max(0) as usize;
                    let lanes = [RequestedLane {
                        lane: 0,
                        slot: 0,
                        generation,
                        sequence: None,
                        request: logprob_request,
                        max_tokens: logprob_request.map(|_| left),
                    }];
                    crate::logprobs_live::stage_requests(
                        &mut self.s,
                        self.logprob_geometry.as_ref(),
                        &lanes,
                    )?;
                }
                let exec = *self
                    .built
                    .get(&last)
                    .ok_or_else(|| anyhow::anyhow!("graph {last} was never instantiated"))?;
                self.launch(exec, &last)
            })();
            if let Err(error) = launch_res {
                if async_in_flight
                    && self
                        .sync_stream_watched(
                            "engram run-frame decode launch abort",
                            super::stall::RoundShape::default(),
                        )
                        .is_err()
                {
                    std::mem::forget(self.mtp_upload_arena.take());
                }
                return Err(error);
            }
            if let Err(error) = self.sync_stream_watched(
                "engram run-frame decode",
                super::stall::RoundShape::default(),
            ) {
                if async_in_flight {
                    std::mem::forget(self.mtp_upload_arena.take());
                }
                return Err(error);
            }
            static_resident = true;
            if sampling_launch {
                self.dump_logits()?;
            }
            if logprob_request.is_some() && !sampling_launch {
                continue;
            }
            if logprob_request.is_some() {
                let geometry = self.logprob_geometry.as_ref().ok_or_else(|| {
                    LogprobHttpError::internal(
                        "validated logprob request lost its package geometry",
                    )
                })?;
                let left = budget.saturating_sub(generated as i64).max(0) as usize;
                let lanes = [RequestedLane {
                    lane: 0,
                    slot: 0,
                    generation,
                    sequence: None,
                    request: logprob_request,
                    max_tokens: Some(left),
                }];
                let publication = crate::logprobs_live::read_launch(
                    &self.s,
                    geometry,
                    signed_vocabulary(&self.contracts)?,
                    &self.eos,
                    None,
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
                // Same pending-only terminal as the prefill loop: a status-2
                // record with an empty vector carries the stop id only here.
                let pending = read_i64(&self.s, "request_pending_token").unwrap_or(-1);
                let pending_terminal =
                    !publication.stopped && pending >= 0 && self.eos.contains(&(pending as u32));
                let terminal = publication.stopped || pending_terminal;
                let mut consumed = 0usize;
                let mut matched_stop = false;
                for (token, entry) in publication.tokens.into_iter().zip(publication.entries) {
                    consumed += 1;
                    if holdback.push_into(token, Some(entry), &mut out, Some(&mut logprob_entries))
                    {
                        matched_stop = true;
                        break;
                    }
                }
                let suppressed =
                    !matched_stop && terminal && policy.suppresses(generated + consumed);
                generated += consumed + usize::from(terminal);
                if consumed > 0 {
                    on_token(&out, &logprob_entries)?;
                }
                if matched_stop || (terminal && !suppressed) {
                    stopped = true;
                    break;
                }
                continue;
            }
            let pending = read_i64(&self.s, "request_pending_token").unwrap_or(-1);
            let before = out.len();
            if apply_template_pending(
                pending,
                sampling_launch,
                &self.eos,
                policy,
                &mut holdback,
                &mut out,
                &mut generated,
            ) == TemplatePending::Stop
            {
                stopped = true;
                break;
            }
            if out.len() != before {
                on_token(&out, &logprob_entries)?;
            }
        }
        // A held token-stop suffix that never completed a sequence is content;
        // release it so the buffered body and the final SSE flush agree.
        let rows = logprob_request.is_some().then_some(&mut logprob_entries);
        if holdback.finish_into(&mut out, rows) > 0 {
            on_token(&out, &logprob_entries)?;
        }
        // Return the raw sample count: every token this request generated,
        // including a terminal the gate suppressed and fed back. The request
        // boundary applies the EOS policy (`chat_completion_tokens`) to choose
        // between `out.len()` and this count for published usage.
        Ok((out, stopped, logprob_entries, generated))
    }

    /// Build the frame for one prompt: a full request the first time, and a
    /// resume of the cached prefix afterwards.
    pub(crate) fn frame_for(
        &self,
        ids: &[u32],
        budget: i64,
        sampling: &ember_core::stage::Sampling,
    ) -> Result<(ember_core::Frame, Vec<String>, bool, i64)> {
        // A CPU replay has no session to synthesize against; its scripted
        // `run_frame` publishes the tokens without a frame.
        #[cfg(test)]
        if self.scripted.is_some() {
            return Ok((ember_core::Frame::default(), Vec::new(), false, 1));
        }
        // Resuming is only valid when this prompt starts with the very tokens
        // the cached state holds. Anything else is a different conversation and
        // gets a full prefill.
        // A hit is reused only where it is *whole* (b12x's upstream candidate
        // 0004): a checkpoint's page chain is `consumed / page_tokens` complete
        // pages, so one whose endpoint falls inside a page owns no storage for
        // that page, and a hit that consumes the whole prompt would resume into a
        // lane with nothing to prefill. Either way the reused state is not the
        // state the checkpoint describes, and a resumed request reads keys that
        // were never kept. The publisher can do better because its snapshot row
        // carries the prefix's partial tail page and a continuation vector
        // (`partial_prefix_state`); this package cannot, so a hit that is not
        // page-aligned and does not leave a token is refused and re-prefilled.
        let resumed = match self.cache {
            Some((_, consumed, _, _)) => {
                let whole = ember_core::stage::hit_is_whole(
                    consumed as u64,
                    ids.len(),
                    ember_core::stage::PAGE_TOKENS,
                    false,
                );
                whole
                    && ids.len() >= consumed
                    && self.prefix.len() >= consumed
                    && ids[..consumed] == self.prefix[..consumed]
            }
            None => false,
        };
        // A refused hit is not the same thing as "no cache": a plain full
        // prefill after the first request cannot publish a completion record
        // (the row generation advances but nothing admits at the new epoch, so
        // the previous request's finished record stands and the request answers
        // nothing). The resume path does advance it, and a resume at **zero**
        // tokens is a full prefill that works: measured, three repeats at
        // `--prefix-tokens 0` answered identically. So a refused hit resumes at
        // 0 rather than falling out of the resume path entirely.
        let resume =
            self.cache.map(
                |(slot, consumed, dest, generation)| ember_core::stage::ResumeSpec {
                    slot,
                    consumed: if resumed { consumed } else { 0 },
                    dest,
                    generation,
                },
            );
        let spec = ember_core::SynthSpec {
            // Only the process's first request takes this path: once a cache
            // exists, `frame_for` always builds a `ResumeSpec` (a refused hit
            // resumes at zero), and a resume carries its own generation.
            generation: 1,
            page_slot: 0,
            tokens: ids,
            max_new_tokens: budget.max(1) as u32,
            sampling: sampling.clone(),
            eos_ids: Vec::new(),
            image: None,
            capacities: self
                .names
                .iter()
                .filter_map(|g| {
                    crate::prefill_policy::prefill_rung_tail(g)
                        .and_then(|n| n.parse::<usize>().ok())
                })
                .fold(None::<(usize, usize)>, |acc, n| match acc {
                    None => Some((n, n)),
                    Some((a, _)) => Some((a, n)),
                }),
            prefix_tokens: self.prefix_tokens,
            resume,
            start_seq: 0,
            page_tokens: 0,
        };
        let fr = ember_core::synthesize(&self.template, &self.s.dir, &self.s.plan, &spec)?;
        // A resume frame is: admission preamble, the suffix prefill, the state
        // snapshot it publishes, then the template's tail. The full frame keeps
        // the caller's sequence.
        let names = if resume.is_some() {
            let prefill = self
                .names
                .iter()
                .find(|n| crate::prefill_policy::prefill_rung_tail(n).is_some())
                .cloned()
                .unwrap_or_else(|| "prefill128".to_string());
            let mut list = vec!["init1".to_string(), prefill, "snapshot1".to_string()];
            list.extend(
                self.names
                    .iter()
                    .skip_while(|n| !n.starts_with("speculative"))
                    .cloned(),
            );
            while list.len() < fr.launches {
                list.push(
                    self.names
                        .last()
                        .cloned()
                        .unwrap_or_else(|| "decode1".into()),
                );
            }
            list
        } else {
            self.names.clone()
        };
        // The generation every launch in this frame writes into its
        // completion row. The logprob reader attributes a row by it.
        Ok((
            fr,
            names,
            resumed,
            resume.map_or(1, |resume| resume.generation),
        ))
    }
}

/// Compute which entries of a single-request Engram decode template may be
/// elided on decode steps `2..N` after step 1 synced cleanly: only `is_static`
/// entries whose buffer is in `wave_upload::is_resident_eligible`, whose
/// `[va, va + len)` does not wrap `u64`, and whose byte span does not overlap
/// any always-uploaded (dynamic or non-eligible or wrapping) write in the same
/// template.
pub(crate) fn compute_decode_static_elidable(entries: &[(u64, usize, &str, bool)]) -> Vec<bool> {
    let mut out = vec![false; entries.len()];
    for (i, &(va_i, len_i, buf_i, is_static_i)) in entries.iter().enumerate() {
        if !is_static_i || len_i == 0 || !super::mtp::wave_upload::is_resident_eligible(buf_i) {
            continue;
        }
        let Some(end_i) = va_i.checked_add(len_i as u64) else {
            continue;
        };
        let overlaps_dynamic =
            entries
                .iter()
                .enumerate()
                .any(|(j, &(va_j, len_j, buf_j, is_static_j))| {
                    if i == j || len_j == 0 {
                        return false;
                    }
                    let Some(end_j) = va_j.checked_add(len_j as u64) else {
                        return true;
                    };
                    let always_uploaded =
                        !is_static_j || !super::mtp::wave_upload::is_resident_eligible(buf_j);
                    always_uploaded && va_i < end_j && va_j < end_i
                });
        out[i] = !overlaps_dynamic;
    }
    out
}

#[cfg(test)]
mod decode_elision_tests {
    use super::compute_decode_static_elidable;

    #[test]
    fn compute_decode_static_elidable_elides_only_disjoint_resident_eligible_static_writes() {
        let entries = [
            // 0: dynamic submission_sequence -> never elided
            (0x1000u64, 8usize, "submission_sequence", false),
            // 1: static non-eligible query_lengths -> never elided (device-mutated)
            (0x1008, 8, "query_lengths", true),
            // 2: static resident-eligible disjoint -> elidable
            (0x2000, 16384, "page_tables", true),
            // 3: static resident-eligible disjoint -> elidable
            (0x10000, 131_072, "sampling_grammar_mask", true),
            // 4: static resident-eligible overlapping dynamic ple_weights -> NOT elidable
            (0x30000, 128, "draft_page_tables", true),
            // 5: dynamic ple_weights overlapping entry 4
            (0x30040, 4096, "ple_weights", false),
        ];
        assert_eq!(
            compute_decode_static_elidable(&entries),
            vec![false, false, true, true, false, false]
        );

        // Any wrapping u64::MAX interval in the template fails closed (elides nothing).
        let with_wrap = [
            (0x2000u64, 16384usize, "page_tables", true),
            (u64::MAX - 4, 16, "row_slot_ids", true),
        ];
        assert_eq!(
            compute_decode_static_elidable(&with_wrap),
            vec![false, false]
        );
    }
}
