//! `launch_dense_step`, prefetch/drain and `commit_dense_publications`; moved out of `serve.rs` unchanged (wave 0).
use super::*;

/// The round trace keeps one metadata entry per dense launch until its drain.
/// A failed sequence can leave an entry behind, so cap the map; normal traffic
/// holds at most the current step's launches and their predecessor.
const MAX_DENSE_LAUNCH_TRACE: usize = 64;

impl Live {
    pub(super) fn dense_input_row(
        &self,
        committed_steps: u32,
        extra_steps: u32,
    ) -> crate::contract_stage::BatchLane {
        crate::contract_stage::BatchLane {
            slot: self.slot,
            state_slot: self.state_slot,
            generation: self.resume.generation,
            consumed: self.ids.len() as i64 + i64::from(committed_steps) + i64::from(extra_steps),
            pending: self.pending,
            tokens: vec![self.pending.max(0) as u32],
            pages: self.pages.clone(),
            sampling: self.sampling.clone(),
            budget: self.budget,
        }
    }
}

impl Serving {
    /// Whether a split dense step may enqueue every group before the first
    /// drain.
    ///
    /// The pipeline needs one completion frame per group: group N+1 writes the
    /// next frame, and a later group that reused an earlier group's frame would
    /// overwrite rows that have not been read yet. A logits dump reads the
    /// serving stream and a logprob lane's request arrays are rewritten by
    /// every `decode_batch` staging, so both keep the sequential order.
    /// This path is opt-in: without `EMBER_DENSE_PREFETCH` the default boot
    /// keeps the base order, and `EMBER_NO_DENSE_PREFETCH` still wins.
    pub(crate) fn dense_groups_pipeline(&self, live: &[Live], groups: usize) -> bool {
        // OMPCACHE (`77c8a175`) removed the post-decode session checkpoint, so
        // there is no snapshot between two groups' launches for a pipelined
        // group to overtake. Keep the package facts and the opt-in below.
        self.s.session.is_some()
            && self.logits_dump.is_none()
            && !live.iter().any(|lane| lane.logprobs.is_some())
            && !self.deterministic
            && crate::session::record_layout(&self.s.plan).is_some_and(|layout| {
                dense_group_pipeline_choice(
                    dense_prefetch_opt_in(),
                    groups,
                    Some(dense_group_pipeline_frames(
                        layout.frames(),
                        self.engram_delivery.is_some(),
                    )),
                )
            })
    }

    /// Whether the dense path can launch the next step before committing this
    /// one. It requires a package whose decode graph takes its next token from
    /// the device's pending page (so the host does not stage the token), a
    /// double-buffered completion table (so the prefetched launch cannot
    /// overwrite the rows being committed), and lanes whose state is wholly
    /// host-independent between steps (no logprob, grammar or speculative
    /// sidecar).
    pub(crate) fn dense_lookahead_possible(&self, live: &[&Live], graph: &str) -> bool {
        // Deterministic run: a prefetched step overlaps staging with the
        // previous launch. That is timing, not arithmetic, but the diagnostic
        // mode removes every overlap so a divergence is the graph's.
        if self.deterministic {
            return false;
        }
        // Width-8/16 A/B probe: force the no-prefetch arm.
        if std::env::var_os("EMBER_NO_DENSE_PREFETCH").is_some() {
            return false;
        }
        let Some(reason) = self.dense_lookahead_refusal(live, graph) else {
            return true;
        };
        if std::env::var("EMBER_TRACE_OVERLAP").is_ok() {
            static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                serve_out!(
                    "[overlap] no prefetch: {reason} (graph {graph}, {} lanes)",
                    live.len()
                );
            }
        }
        false
    }

    /// The session facts the dense-lookahead verdict reads: whether this boot
    /// has a CUDA session and, when it does, the completion table's frame
    /// count and whether the plan exposes `frame_index`.
    ///
    /// A CPU replay has no device, so the four-rank agreement tests substitute
    /// the two package facts a device would publish (`test_lookahead_session`).
    /// Production reads the loaded plan and has no override.
    pub(crate) fn lookahead_completion_facts(&self) -> (bool, Option<usize>, bool) {
        #[cfg(test)]
        if let Some((frames, frame_index)) = self.test_lookahead_session {
            return (true, Some(frames), frame_index);
        }
        if self.s.session.is_none() {
            return (false, None, false);
        }
        (
            true,
            crate::session::record_layout(&self.s.plan).map(|layout| layout.frames()),
            crate::session::plan_buffer_address(&self.s.plan, "frame_index").is_some(),
        )
    }

    /// The first fact that rules out a prefetched dense step, or `None` when it
    /// is allowed. Kept separate so `EMBER_TRACE_OVERLAP` can name the refusal
    /// without changing the hot predicate.
    ///
    /// One lane is a valid wave: the successor's row fits the other completion
    /// frame and its input token is the device pending page, so the predicate
    /// must not require a companion lane. Requiring one made a lone active
    /// sequence run `stage -> launch -> sync -> readback -> commit -> next
    /// plan` with no overlap at all.
    pub(crate) fn dense_lookahead_refusal(
        &self,
        live: &[&Live],
        graph: &str,
    ) -> Option<&'static str> {
        // A pooled lane grows its page table at a boundary whose next token
        // crosses a page the lane does not own yet. A prefetched successor is
        // launched before that boundary grows the table, so it would launch a
        // shorter page row than the lane needs — and the successor writes one
        // token further than this step, so the rule reads its token. The
        // growth is a host-known fact about this lane set (the same
        // `pages_through` rule `grow_planned_decode_pages` applies), so only
        // the boundaries that actually grow are refused: a lane crosses its
        // page boundary once per `page_tokens` steps, and refusing every step
        // cost the whole successor overlap under the session cache's auto-paged
        // pool — continuous admission's steady state after the flip
        // .
        if self.kv_pool.is_some() && pooled_lane_grows_page(live, self.page_tokens) {
            return Some("a pooled lane grows its page table at this boundary");
        }
        // The session cache used to launch a checkpoint from the drain at the
        // exact consumed count of the committed step, which a prefetched
        // successor would overtake (`8043ab64`). OMPCACHE (`77c8a175`) removed
        // every post-decode checkpoint: the only checkpoint left is the
        // page-whole boundary strictly inside the prompt, taken by the prefill
        // ladder before the first decode launch (`plan_ladder` ->
        // `default_ladder_session`, `session_prompt_span`). No decode step
        // stages a snapshot graph, so a prefetched successor cannot overtake
        // one. The finalizer still fences any prefetch naming the lane before
        // it extends the entry (`finish_lane` -> `fence_prefetch_naming`), and
        // the extension's span is the prompt boundary the prefill row holds.
        // Keeping the old refusal here disabled the one-step prefetch for every
        // `--session-cache on` boot: the acceptance replay's 181 s of exposed
        // step overhead. Do not restore it without a decode-path snapshot.
        let (has_session, frames, frame_index) = self.lookahead_completion_facts();
        let contract = self
            .contracts
            .model
            .graphs
            .iter()
            .find(|contract| contract.name == graph);
        let facts = DenseLookaheadFacts {
            lanes: live.len(),
            // No boot-level `mtp` fact: the arm policy made it dead weight
            // (see `dense_lookahead_verdict`); `mtp_lane` below is the gate.
            has_session,
            logits_dump: self.logits_dump.is_some(),
            // A lookahead launch is one graph. A lane count that the configured
            // policy stages as several launches must keep that ladder:
            // prefetching one wider graph would change the per-token launch
            // count. This is the policy's launch count, not the
            // exact-width ladder's: a `cover` boot stages one padded launch for
            // 31 rows, and the prefetched successor stages the same graph.
            groups: planned_decode_launches(
                self.decode_wave,
                &self.contracts.model,
                live.len(),
                &self.decode_exclude,
                &self.decode_costs,
            ),
            logprob_lane: live.iter().any(|lane| lane.logprobs.is_some()),
            grammar_lane: live.iter().any(|lane| lane.grammar.is_some()),
            // Only the step that runs the speculative arm refuses the
            // successor: a sidecar lane inside a dense wave is staged by the
            // dense step like any other lane, so the prefetch is still its
            // successor: the 15-lane mixed round's
            // prefetch share fell 482/517 → 294/516 and it cost 22.12 ms
            // against 17.34 ms).
            mtp_lane: wave_runs_spec(live),
            graph_contract: contract.is_some(),
            frames,
            frame_index,
            pending_state_view: contract.and_then(|contract| contract.pending_token.as_deref())
                == Some("request_pending_token"),
            consumes_pending_page: contract
                .is_some_and(crate::contract_stage::consumes_pending_page),
            hosts_pending_input: contract.is_some_and(|contract| {
                contract
                    .inputs
                    .iter()
                    .any(|input| input.source == 8 || input.source == 9)
            }),
            join_active: self.admission_join_active,
        };
        dense_lookahead_verdict(&facts)
    }

    /// The two ownership tags a dense row must still see when it is committed:
    /// the pinned cache entry's lease tag for the restored prefix half, and the
    /// lane's own suffix lease tag. A miss has no prefix half (0). Captured at
    /// launch, before the device reads a page; a later re-lease changes the
    /// pool's tag and makes the row fail the read-time check.
    pub(crate) fn dense_row_tags(&self, lane: &Live) -> (u64, u64) {
        // Both tags are lane-local: `stage_batch` captured the entry's epoch
        // when it verified the staged list, and the suffix lease carries its
        // own. Looking the entry up here would fail during a wave decode,
        // whose driver momentarily moves `cached` into `decode_or_abandon`:
        // every hit would then capture tag 0 for its prefix half and fail its
        // own commit. The pinned entry cannot be re-leased or extended while
        // this lane reads it, so the captured tag is the launch's tag.
        let lease = lane.pool_lease.as_ref().map(PageLease::tag).unwrap_or(0);
        (lane.prefix_tag, lease)
    }

    /// Diagnostic seam for `EMBER_DUMP_STAGE`: record this launch's writes in
    /// the cumulative host image and, on the selected multi-row launch, write
    /// the full contract-input dump. Off by default; a failed write is logged
    /// and never fails the request.
    pub(crate) fn dump_stage_sample(
        &self,
        graph: &str,
        sequence: i64,
        lanes: &[crate::contract_stage::BatchLane],
        writes: &[&ember_core::FrameWrite],
    ) {
        if !crate::stage_dump::enabled() {
            return;
        }
        let Some(contract) = self.contracts.model.graphs.iter().find(|c| c.name == graph) else {
            return;
        };
        crate::stage_dump::record(&self.s.plan, writes);
        if let Err(e) =
            crate::stage_dump::dump_launch(graph, sequence, lanes, contract, &self.s.plan, writes)
        {
            serve_err!("[  warn  ] stage dump: {e}");
        }
    }

    /// The per-row state for the owned step, or `None` when this group must
    /// keep the signed graph's kernels.
    ///
    /// A `decodeN` graph's declared width is a hard bound and the step never
    /// widens it: a lone `decode4` serving three lanes stays on the package's
    /// kernels. The rows themselves are the stager's own inputs (physical
    /// slot + consumed position); a negative or repeated slot is a staging
    /// invariant violation and refuses the step rather than launching a frame
    /// the stager could not have meant.
    pub(crate) fn owned_decode_rows(
        &mut self,
        graph: &str,
        lanes: &[crate::contract_stage::BatchLane],
    ) -> Result<Option<Vec<crate::decode_batch::Row>>> {
        if !self.decode_step.ember() {
            return Ok(None);
        }
        let refusal = match crate::decode_batch::graph_width(graph) {
            None => format!("{graph} is not a decodeN graph"),
            Some(width) if width as usize != lanes.len() => format!(
                "{graph} declares {width} row(s) but this group has {}",
                lanes.len()
            ),
            Some(_) => {
                let rows = crate::decode_batch::rows_for_lanes(lanes)
                    .map_err(|refusal| anyhow::anyhow!("decode step rows: {}", refusal.reason()))?;
                return Ok(Some(rows));
            }
        };
        if self.decode_step_refusals.insert(graph.to_string()) {
            serve_err!("[  warn  ] Decode step.  {graph} keeps the package's kernels: {refusal}");
        }
        Ok(None)
    }

    /// Stage one decode launch for `live` (whose rows are its physical slots)
    /// and enqueue it on the serving stream. The caller owns the sync and the
    /// commit; this function returns the per-step identity the readback needs.
    ///
    /// `extra_steps` is 0 for the step whose lane state is current and 1 for a
    /// prefetched step: that lane will have committed one more token by the
    /// time the launch runs. `frame` writes the completion table's live frame
    /// before the launch; alternating it is what keeps a prefetched step's rows
    /// from overwriting the rows still being committed. `completion_event`
    /// records the event a later drain waits on; the synchronous path waits on
    /// the stream instead and skips the event entirely.
    pub(crate) fn launch_dense_step(
        &mut self,
        live: &[&Live],
        graph: &str,
        trace_step: i64,
        extra_steps: u32,
        sequence: i64,
        asynchronous: bool,
        completion_event: bool,
    ) -> Result<(DenseInflight, bool)> {
        debug_assert!(!live.is_empty(), "a dense launch needs at least one lane");
        // Capture the ownership tag of every row's pages now, on the host,
        // before the launch can read them. A hit has two owners: the pinned
        // cache entry for its restored prefix half and the lane's own suffix
        // lease. A miss has only the lane lease (the prefix tag stays 0). The
        // drain compares these against the pool before committing a row, so a
        // page re-leased after this launch is a typed mismatch, never a
        // coherent-looking token read from another request's KV.
        let (prefix_tags, lease_tags): (Vec<u64>, Vec<u64>) =
            live.iter().map(|lane| self.dense_row_tags(lane)).unzip();
        // `EMBER_PROFILE_STEPS`: one clock per phase, taken only when a timeline
        // was requested. The default path reads no clock here (profile.rs).
        let timed = self.step_log.is_some();
        let clock = move || {
            if timed {
                Some(std::time::Instant::now())
            } else {
                None
            }
        };
        let since =
            |t: Option<std::time::Instant>| t.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        let t_plan = clock();
        let lanes: Vec<crate::contract_stage::BatchLane> = live
            .iter()
            .map(|lane| lane.dense_input_row(lane.steps, extra_steps))
            .collect();
        // A per-lane `decode1` has one compact submission row, so the staged
        // `request_state_rows[0]` value is the only thing that can select the
        // lane's live state: the producer's rows are one-based
        // (`_save_hidden` refuses slot 0). Refuse a launch that would stage a
        // zero-based or otherwise mis-assigned row instead of reading the
        // null row.
        if self.decode_wave.per_lane() && lanes.len() == 1 {
            let lane = &lanes[0];
            let expected = self.live_state_slot(lane.slot);
            anyhow::ensure!(
                lane.state_slot == expected,
                "per-lane decode at slot {} stages state row {}; the producer contract is {}",
                lane.slot,
                lane.state_slot,
                expected
            );
        }
        // One shared sampling/budget pair per launch. That is correct on both
        // package shapes ember serves: a decode graph that binds no sampling
        // input stages nothing here (each lane's init admission carries its own
        // settings), and one that does bind them was refused at admission - and
        // again by `decode_batch` - unless every lane agreed.
        let sampling = live[0].sampling.clone();
        let budget = live[0].budget;
        // A per-lane `decode1` launch is one compact submission row, but the
        // signed graph selects every per-request block through `row_slot_ids`
        // and indexes `request_state_rows`, `page_tables` and the grammar mask
        // by that physical slot. Official Flare stages lane 1 at row 1 (offset
        // 64 / 32768 / 16160) and lane 0 at row 0, so match that layout in both
        // wave modes. `CompactRow0` is retained only for the contrast test.
        let staging = crate::contract_stage::DecodeStaging::PhysicalSlot;
        // A padded launch stages the capture's whole request capacity and fills
        // the dead tail with the package's binding padding. `padded` always did;
        // the cover does it exactly when its launch is wider than this group, so
        // an exact-width launch keeps the batched arm's live-only staging. The
        // dead rows are masked by `row_slot_ids = -1`, `sample_enabled = 0` and
        // the scalar `live_rows = live.len()`; see `contract_stage::decode_batch`.
        let graph_width = crate::decode_batch::graph_width(graph).map_or(0, |width| width as usize);
        let padded_rows =
            self.decode_wave.padded() || (self.decode_wave.cover() && graph_width > live.len());
        let (mut fr, report) = crate::contract_stage::decode_batch(
            &self.contracts,
            &self.s.plan,
            graph,
            &lanes,
            &sampling,
            budget,
            &self.eos,
            sequence,
            staging,
            padded_rows,
        )?;
        let plan_us = since(t_plan);
        let t_stage = clock();
        // A grammar lane's mask is RequestRow-indexed, like its token and
        // pages: stage it at the lane's physical slot, not its position in
        // this launch, so a sub-wave (8,9) or a hole (0,2) cannot overwrite
        // or leave stale the first group's rows. An unconstrained lane gets
        // the all-ones disabled row.
        let words = self.grammar.as_ref().map_or(0, |boot| boot.mask_words);
        if words > 0 {
            stage_batch_grammar_refs(&mut fr, live, words);
        }
        let requested: Vec<RequestedLane<'_>> = live
            .iter()
            .enumerate()
            .map(|(row, l)| RequestedLane {
                lane: row,
                slot: l.slot as usize,
                generation: l.resume.generation,
                sequence: None,
                request: l.logprobs.as_ref(),
                max_tokens: l
                    .logprobs
                    .as_ref()
                    .map(|_| (l.budget as usize).saturating_sub(l.out.len())),
            })
            .collect();
        crate::logprobs_live::stage_requests(
            &mut self.s,
            self.logprob_geometry.as_ref(),
            &requested,
        )?;
        let stage_us = since(t_stage);
        let t_build = clock();
        // The phase-5 owned step takes the same per-row slots and absolute
        // positions the stager just wrote: `row_slot_ids` is compact (one
        // physical slot per row) and `page_tables` is addressed by that slot.
        // A graph whose declared width differs from this group keeps the
        // package's kernels; the seam never widens a graph.
        let owned_rows = self.owned_decode_rows(graph, &lanes)?;
        // M22: the split plan is built for the wave's last attention position.
        // A live lane's consumed = prompt + accepted tokens, and it may still
        // accept `budget` more, so prompt + budget bounds every position this
        // graph will ever attend. The position is bucketed and the actual live
        // row count is in the key, so the cache is bounded while a short request
        // keeps the few-split plan measured fastest for it. A dense launch puts
        // one lane on each row, so it plans the same request on an `--mtp` boot
        // as on a default one. The owned step owns the same split/fold nodes,
        // so M22 stays off when it runs.
        let decode = (owned_rows.is_none() && self.decode_attn.ember())
            .then(|| self.dense_wave_request(live));
        let exec = self.ensure_built(graph, false, decode, owned_rows.as_deref())?;
        let build_us = since(t_build);
        // An asynchronous pass is enqueued on the serving stream behind the
        // launch already in flight: the copies execute after that graph, so
        // they cannot overwrite the staging buffers it is still reading. A
        // synchronous pass runs only when the stream is already idle.
        let mut staged = None;
        if asynchronous {
            for write in &mut fr.writes {
                if write.data.is_none() {
                    write.data = Some(vec![0u8; write.len]);
                }
            }
            for w in unskipped(fr.block(0), &self.s.dir) {
                let va = staging_va(w, &self.s.plan, &self.s.dir)?;
                let data = w
                    .data
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("staging write {} lost its data", w.buffer))?;
                self.s
                    .cuda
                    .copy_htod_async(self.stream, va, data)
                    .with_context(|| format!("batch staging {} at {va:#x}", w.buffer))?;
            }
            staged = Some(fr);
        } else {
            let writes = unskipped(fr.block(0), &self.s.dir);
            self.dump_stage_sample(graph, sequence, &lanes, &writes);
            for w in writes {
                let va = staging_va(w, &self.s.plan, &self.s.dir)?;
                let data = w.data.clone().unwrap_or_else(|| vec![0u8; w.len]);
                self.s
                    .cuda
                    .copy_htod(va, &data)
                    .with_context(|| format!("batch staging {} at {va:#x}", w.buffer))?;
            }
        }
        self.submission = sequence;
        if std::env::var("EMBER_TRACE_BATCH").is_ok() {
            serve_out!(
                "[ batch ] step {trace_step} graph {graph} id {} lanes {} slots {:?} state {:?} \
                 consumed {:?} pending {:?} frame {:?}{}",
                self.contracts
                    .model
                    .graphs
                    .iter()
                    .position(|candidate| candidate.name == graph)
                    .unwrap_or(usize::MAX),
                live.len(),
                lanes.iter().map(|l| l.slot).collect::<Vec<_>>(),
                lanes.iter().map(|l| l.state_slot).collect::<Vec<_>>(),
                lanes.iter().map(|l| l.consumed).collect::<Vec<_>>(),
                lanes.iter().map(|l| l.pending).collect::<Vec<_>>(),
                report.frame,
                if extra_steps == 0 { "" } else { " (prefetch)" }
            );
        }
        let t_launch = clock();
        let engram_tokens = if self.engram_full() && self.engram_consumes(graph) {
            self.engram_rows_for(graph)?
        } else {
            0
        };
        let engram_live = if engram_tokens == 0 {
            0
        } else {
            live.len().min(engram_tokens)
        };
        // The sampled step timeline arms two events around this launch only
        // when the switch is on. Creation/recording failures never fail the
        // step: an observation that cannot be taken is skipped, not served.
        let mut timeline = None;
        if self.step_timeline.is_some() {
            self.timeline_launch.set(None);
            match (
                DenseEvent::new(self.s.cuda.clone()),
                DenseEvent::new(self.s.cuda.clone()),
            ) {
                (Ok(begin), Ok(end)) => {
                    self.timeline_launch
                        .set(Some((begin.handle(), end.handle())));
                    self.timeline_events_ok.set(true);
                    self.timeline_gate_ns.set(0);
                    timeline = Some((begin, end));
                }
                (begin, end) => {
                    drop((begin, end));
                    if let Some(switch) = self.step_timeline.as_mut() {
                        switch.note_event_error();
                    }
                }
            }
        }
        let engram =
            match self.launch_with_engram(exec, graph, sequence, engram_tokens, engram_live) {
                Ok(ticket) => {
                    self.timeline_launch.set(None);
                    ticket
                }
                Err(error) => {
                    self.timeline_launch.set(None);
                    // The launch may have faulted after the graph was
                    // enqueued (a failed Engram consumer record); the next
                    // idle gap must not span that unobserved graph.
                    if let Some(switch) = self.step_timeline.as_ref() {
                        switch
                            .gap_flag()
                            .store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                    return Err(error);
                }
            };
        let timeline = timeline.map(|(begin, end)| DenseTimelineStep {
            begin: Some(begin),
            end: Some(end),
            gate_ns: self.timeline_gate_ns.get(),
            events_ok: self.timeline_events_ok.get(),
            gap: self
                .step_timeline
                .as_ref()
                .map(|switch| switch.gap_flag())
                .expect("a timeline step is armed only with the switch on"),
        });
        let launch_us = since(t_launch);
        // The event is the boundary the readback drains on. Recording it after
        // the launch is what lets the next prefetch sit behind this step on the
        // same stream without the drain waiting for it too.
        let event = if completion_event {
            // A failure after the launch is armed must not leave its ticket:
            // `engram` is a local here, so `?` drops it and its guard aborts
            // the delivery.
            let event = DenseEvent::new(self.s.cuda.clone())?;
            // A failed record returns here; `event` drops and destroys the
            // handle that was just created.
            event.record(self.stream)?;
            Some(event)
        } else {
            None
        };
        if self
            .round_trace
            .as_ref()
            .is_some_and(WorldRoundTrace::active)
        {
            // The graph is enqueued and its drain boundary is armed. Name the
            // launch by the sequence the drain will report; `pad` is the
            // graph's declared width minus its real rows (a dead row whether
            // or not the host staged a padded tail), 0 when the name declares
            // no width. A failure above returns before this, so a launch that
            // cannot be drained leaves no map entry.
            let rows = live.len();
            let pad = graph_width.saturating_sub(rows);
            self.dense_launch_graphs.insert(
                sequence,
                DenseLaunchTrace {
                    graph: graph.to_string(),
                    rows,
                    pad,
                },
            );
            while self.dense_launch_graphs.len() > MAX_DENSE_LAUNCH_TRACE {
                let Some(oldest) = self.dense_launch_graphs.keys().next().copied() else {
                    break;
                };
                if oldest == sequence {
                    break;
                }
                self.dense_launch_graphs.remove(&oldest);
            }
            self.note_round_launch(sequence, graph, rows, pad);
        }
        let inflight = DenseInflight {
            sequence,
            frame: report.frame,
            slots: live.iter().map(|lane| lane.slot).collect(),
            generations: live.iter().map(|lane| lane.resume.generation).collect(),
            prefix_tags,
            lease_tags,
            event,
            timeline,
            engram,
            staged,
            plan_us,
            stage_us,
            build_us,
            launch_us,
        };
        Ok((inflight, report.pending_input))
    }

    /// Enqueue the successor dense step for the lanes predicted to survive
    /// this one, *before* this step's readback and commit.
    ///
    /// The launch is staged asynchronously behind the current step on the
    /// serving stream, so it executes while the host reads and commits the
    /// current step. That is the whole low-load fix: a lone active lane now
    /// has its next launch enqueued at the same point as the current launch,
    /// with no readback between them. `dense_lane_survives_next` excludes a
    /// lane that may finish here; H1 still fences the prefetch if a lane
    /// finishes anyway.
    pub(crate) fn prefetch_dense_successors(
        &mut self,
        live: &[Live],
        trace_step: i64,
    ) -> Result<()> {
        #[cfg(test)]
        if FAIL_DENSE_PREFETCH.with(std::cell::Cell::get) {
            anyhow::bail!("injected dense prefetch failure");
        }
        let Some(plan) = self.current_plan.as_ref().map(std::sync::Arc::clone) else {
            return self.prefetch_dense_successors_local(live, trace_step);
        };
        // The plan's successor is the only decision here. Both the package
        // verdict and every lane's survival were reported by every rank and
        // ANDed by the plan; a rank that cannot stage the same graph and rows
        // removes the launch for all of them.
        let Some(prefetch) = plan.prefetch.clone() else {
            return Ok(());
        };
        let eligible: Vec<&Live> = live
            .iter()
            .filter(|lane| prefetch.slots.contains(&lane.slot))
            .collect();
        if eligible.is_empty() || eligible.len() != prefetch.slots.len() {
            return Ok(());
        }
        let graph = prefetch.graph;
        // The plan's graph was chosen from the world lane count. The exact
        // graph fact is still asserted before staging: a launch that does not
        // consume the pending page advances device state and would be
        // discarded after the fact.
        let consumes_pending = self
            .contracts
            .model
            .graphs
            .iter()
            .find(|contract| contract.name == graph)
            .is_some_and(crate::contract_stage::consumes_pending_page);
        anyhow::ensure!(
            consumes_pending,
            "prefetch graph {graph} does not consume the pending page"
        );
        let (inflight, pending_input) = self.launch_dense_step(
            &eligible,
            &graph,
            trace_step,
            1,
            self.submission + 1,
            true,
            true,
        )?;
        anyhow::ensure!(
            pending_input,
            "prefetch launch for {graph} staged without the pending page"
        );
        if std::env::var("EMBER_TRACE_OVERLAP").is_ok() {
            serve_out!(
                "[overlap] prefetch seq {} frame {} lanes {}",
                inflight.sequence,
                inflight.frame,
                inflight.slots.len()
            );
        }
        self.dense_inflight = Some(inflight);
        Ok(())
    }

    /// The pre-plan prefetch rule for a direct request. Kept for the single
    /// path, which has no world and therefore no plan to agree with.
    pub(crate) fn prefetch_dense_successors_local(
        &mut self,
        live: &[Live],
        trace_step: i64,
    ) -> Result<()> {
        let eligible: Vec<&Live> = live
            .iter()
            .filter(|lane| dense_lane_survives_next(lane))
            .collect();
        if eligible.is_empty() {
            return Ok(());
        }
        let Some(graph) = self.dense_prelaunch_graph(eligible.len()) else {
            return Ok(());
        };
        if !self.dense_lookahead_possible(&eligible, &graph) {
            return Ok(());
        }
        // The verdict already requires `consumes_pending_page`, but assert the
        // exact graph fact before staging: a launch that does not consume the
        // page advances device state and would be discarded after the fact.
        let consumes_pending = self
            .contracts
            .model
            .graphs
            .iter()
            .find(|contract| contract.name == graph)
            .is_some_and(crate::contract_stage::consumes_pending_page);
        anyhow::ensure!(
            consumes_pending,
            "prefetch graph {graph} does not consume the pending page"
        );
        let (inflight, pending_input) = self.launch_dense_step(
            &eligible,
            &graph,
            trace_step,
            1,
            self.submission + 1,
            true,
            true,
        )?;
        anyhow::ensure!(
            pending_input,
            "prefetch launch for {graph} staged without the pending page"
        );
        if std::env::var("EMBER_TRACE_OVERLAP").is_ok() {
            serve_out!(
                "[overlap] prefetch seq {} frame {} lanes {}",
                inflight.sequence,
                inflight.frame,
                inflight.slots.len()
            );
        }
        self.dense_inflight = Some(inflight);
        Ok(())
    }

    /// Read the completion rows of an inflight launch from the frame it was
    /// staged with. The frame selector has already advanced (the prefetched
    /// launch wrote the other frame), so this cannot use the device's current
    /// `frame_index`; the row is matched by the launch's `submission_sequence`
    /// as well, which rejects a later launch's row on the same slot. A copy
    /// with a row that fails that match is copied again
    /// ([`crate::session::settle_read`]) before the row is refused.
    pub(crate) fn read_inflight_rows(
        &mut self,
        inflight: &DenseInflight,
        live: &[Live],
    ) -> Result<Vec<Option<(Vec<u32>, i64)>>> {
        let Some(event) = inflight.event.as_ref() else {
            anyhow::bail!("an inflight dense step has no completion event");
        };
        let copy = || {
            crate::session::read_completion_table_async(
                &self.s,
                self.readback_stream,
                event.handle(),
            )
        };
        let stale = |(layout, raw): &(ember_core::completion::RecordLayout, Vec<u8>)| {
            if inflight.frame >= layout.frames() {
                return 0;
            }
            live.iter()
                .filter_map(|lane| inflight.row_for(lane))
                .filter(|&row| {
                    usize::try_from(inflight.slots[row]).is_ok_and(|slot| {
                        !crate::session::step_row_is(
                            raw,
                            layout,
                            inflight.frame,
                            slot,
                            inflight.generations[row],
                            inflight.sequence,
                        )
                    })
                })
                .count()
        };
        let (layout, raw) = crate::session::settle_read("dense-inflight", copy()?, stale, copy)?;
        if inflight.frame >= layout.frames() {
            anyhow::bail!(
                "completion table has {} frame(s); inflight row names frame {}",
                layout.frames(),
                inflight.frame
            );
        }
        let mut rows = Vec::with_capacity(live.len());
        for lane in live {
            let Some(row) = inflight.row_for(lane) else {
                rows.push(None);
                continue;
            };
            let slot = usize::try_from(inflight.slots[row]).map_err(|_| {
                anyhow::anyhow!(
                    "inflight decode row for slot {} is not a table index",
                    inflight.slots[row]
                )
            })?;
            let header = ember_core::completion::read_header(&raw, &layout, inflight.frame, slot)
                .map_err(|e| {
                anyhow::anyhow!(
                    "inflight decode row for slot {} (frame {}) is unreadable: {e}",
                    inflight.slots[row],
                    inflight.frame
                )
            })?;
            if header.sequence != inflight.sequence {
                anyhow::bail!(
                    "decode row for slot {} names submission_sequence {}, expected {}: \
                     a later launch overwrote this step's row",
                    inflight.slots[row],
                    header.sequence,
                    inflight.sequence
                );
            }
            // The slot is stable across a reuse; the generation is not. A row
            // whose generation is another request's belongs to the previous
            // tenant of this physical slot and must never be committed here.
            if header.generation != inflight.generations[row] {
                anyhow::bail!(
                    "decode row for slot {} names generation {}, expected {}: \
                     the slot was reused by another request",
                    inflight.slots[row],
                    header.generation,
                    inflight.generations[row]
                );
            }
            let (tokens, status) =
                crate::session::bulk_row_tokens(&raw, &layout, inflight.frame, slot);
            rows.push(Some((tokens, status)));
        }
        Ok(rows)
    }

    /// Fail every live row whose staged pages no longer carry the tag captured
    /// at launch, and refuse to commit that row.
    ///
    /// The check runs after the launch is known complete (the drain waits on
    /// its event, `decode_dense_step` syncs the stream) and before
    /// `commit_dense_publications`. A row that fails gets
    /// [`PageTagMismatch`] in `Live::failure`, is marked done, and its
    /// `commit` flag is cleared: its client receives the typed error and no
    /// token is published. Siblings whose tags still match commit normally.
    ///
    /// A static-window boot has no pool lease and no page tags; the check is
    /// inactive there by construction (`PagePool` is the only tag issuer).
    pub(crate) fn fail_tag_mismatched_rows(
        &self,
        inflight: &DenseInflight,
        live: &mut [Live],
        commit: &mut [bool],
    ) -> Result<()> {
        let Some(pool) = self.kv_pool.as_ref() else {
            return Ok(());
        };
        let (checks, row_to_live) = collect_page_tag_checks(self.page_tokens, inflight, live)?;
        let mut reported = std::collections::BTreeSet::new();
        for mismatch in pool.verify_all(&checks) {
            if !reported.insert(mismatch.row) {
                continue;
            }
            serve_err!("[  page  ] {mismatch}");
            let Some(index) = row_to_live.get(mismatch.row).copied().flatten() else {
                continue;
            };
            if let Some(flag) = commit.get_mut(index) {
                *flag = false;
            }
            live[index].failure = Some(anyhow::Error::new(mismatch));
            live[index].done = true;
        }
        Ok(())
    }

    /// Wait for the serving stream. A test-only boot has no CUDA context and
    /// therefore no launch to wait for.
    pub(crate) fn sync_serving_stream(&self) -> Result<()> {
        if self.s.session.is_none() {
            return Ok(());
        }
        self.s.cuda.stream_sync(self.stream)
    }

    /// Clear the Engram delivery's ledger, choosing the stop form when the rank
    /// is stopping.
    ///
    /// [`crate::engram_delivery::MailboxDelivery::abort`] waits on every
    /// transfer stream; its workers publish on cancellation, but a worker
    /// parked in row-gather I/O can outlast the drain bound, and the stop flag
    /// cannot wake a `cuStreamSynchronize`. The stop form sets the same
    /// cancellation words and clears the same ticket FIFO without the wait.
    pub(crate) fn abort_engram(&mut self) {
        if let Some(delivery) = self.engram_delivery.as_mut() {
            if shutdown::requested() {
                delivery.abort_at_stop();
            } else {
                delivery.abort();
            }
        }
    }

    /// Abandon a launch that could not be proven complete — a stop released the
    /// wait, or the launch's event query failed.
    ///
    /// the rule has two halves and this is both: a rank may not block in a
    /// device wait the stop cannot wake, and nothing a pending copy or launch
    /// can still touch may be freed. The caller polled `cuEventQuery` and the
    /// stop flag together, so the launch is *not* known to have finished:
    ///
    /// * its `DenseInflight.staged` frame is the host source of H2D copies that
    ///   may still be queued on the serving stream
    ///   (`copy_htod_async(self.stream, va, data)`), so the record is retained
    ///   and [`Drop for Serving`] leaks it rather than letting the `Frame` go;
    /// * its rows' pages may still be written by the graph, so the KV pool is
    ///   frozen: a dropped lease returns nothing, and the clear/release paths
    ///   that fence the serving stream are skipped (`abandoned_launch`);
    /// * its Engram ticket ledger is cleared without the per-table
    ///   `cuStreamSynchronize` that `EngramTicketGuard::drop` would run.
    ///
    /// The rank is exiting, so a leak is the only disposition that cannot be a
    /// use-after-free; a failed query leaves the context dead, where the same
    /// disposition costs nothing. Returns `true`, the same answer
    /// `fence_all_inflight` gives for "this fence owned the launch".
    pub(crate) fn abandon_unproven_launch(&mut self, next: DenseInflight, why: &str) -> bool {
        // The launch can never be drained now; drop its round-trace metadata
        // with it instead of letting the map grow across a long wave.
        self.dense_launch_graphs.remove(&next.sequence);
        let rows = next.slots.len();
        let writes = next.staged.as_ref().map_or(0, |frame| frame.writes.len());
        if let Some(delivery) = self.engram_delivery.as_mut() {
            delivery.abort_at_stop();
        }
        if let Some(pool) = self.kv_pool.as_ref() {
            pool.freeze();
        }
        self.abandoned_launch = true;
        // A stop is the expected trigger; a failed query is not a stop and must
        // not be logged as one.
        let tag = if shutdown::requested() {
            "[  STOP  ]"
        } else {
            "[  warn  ]"
        };
        serve_err!(
            "{tag} Fence.  abandoning an armed decode launch ({why}): its {rows} row(s), \
             {writes} staging write(s) and page leases are leaked until exit"
        );
        self.retired_launches.push(next);
        true
    }

    /// H1 fence: if the prefetched step still stages `lane`, wait for it and
    /// clear it before the caller unpins the prefix or drops the lane's lease.
    ///
    /// The drain launches `N+1` over a pre-commit lane set, so a lane that
    /// finishes at `N` may still be named by the prefetched graph. Returning
    /// its pages then lets the next admission take them while the device may
    /// still read or write. Waiting on the prefetch event is the ownership
    /// boundary; the overlap is lost only for the step on which a lane
    /// finishes.
    ///
    /// The wait polls (`DenseEvent::wait_until_stop`), so a SIGINT that arrives
    /// after this call still ends it: a single entry check left the thread in
    /// `cuEventSynchronize`, which is the hang.
    /// A launch that does not stage this lane is never abandoned from here: a
    /// stop gives up the whole launch as a unit at the wave seam, and dropping
    /// one successor while decoding continues would advance the device state
    /// behind the host's back.
    pub(crate) fn fence_prefetch_naming(&mut self, lane: &Live) -> bool {
        self.fence_dense_prefetch_naming(lane)
    }

    /// The dense half of [`Self::fence_prefetch_naming`].
    pub(crate) fn fence_dense_prefetch_naming(&mut self, lane: &Live) -> bool {
        let Some(next) = self.dense_inflight.as_ref() else {
            return false;
        };
        // The row test comes first: a successor that does not stage this lane
        // names none of its pages, so it must not be abandoned from here (a
        // stop gives up the whole launch at the wave seam,.
        if next.row_for(lane).is_none() {
            return false;
        }
        let sequence = next.sequence;
        // Keep the inflight after a successful wait when it has an event: its
        // rows still belong to the surviving lanes, and the next drain commits
        // them. The finished lane is no longer in `live`, so its row is simply
        // not read. Clearing here would lose the survivors' prefetched step and
        // advance the device state behind the host's back.
        let (waited, clear) = match self
            .dense_inflight
            .as_ref()
            .and_then(|next| next.event.as_ref())
        {
            Some(event) => (event.wait_until_stop(), false),
            // A synchronous launch records no event, so the only proof left is
            // a stream sync — which a stop cannot wake. Poll the flag instead
            // and take the same unproven disposition as H2: the graph may still
            // be writing this lane's pages, so the record is retained and the
            // pool frozen rather than cleared and released.
            None if shutdown::requested() => (Ok(false), true),
            None => (self.sync_serving_stream().map(|()| true), true),
        };
        match waited {
            Ok(true) => {
                if clear {
                    self.dense_inflight = None;
                    self.dense_launch_graphs.remove(&sequence);
                }
                true
            }
            Ok(false) => {
                // The stop won the poll: the launch may still be inside the
                // device, so its staging frame and this lane's pages are not
                // freed.
                let next = self
                    .dense_inflight
                    .take()
                    .expect("checked with `as_ref` above");
                self.abandon_unproven_launch(next, "the prefetch did not complete before the stop");
                false
            }
            Err(error) => {
                serve_err!(
                    "[  warn  ] could not drain the prefetch naming slot {} generation {}: \
                     {error:#}",
                    lane.slot,
                    lane.resume.generation
                );
                self.context_dead = true;
                // A failed query is no more proof of completion than a stop is
                // keep the record and withhold every page, exactly as
                // the stop branch does, instead of returning this lane's lease
                // to a launch that may still write it.
                let next = self
                    .dense_inflight
                    .take()
                    .expect("checked with `as_ref` above");
                self.abandon_unproven_launch(
                    next,
                    "the prefetch naming fence could not query the launch's event",
                );
                false
            }
        }
    }

    /// Drain any prefetched launch before a wave abort releases every lease.
    /// H2: every `?` after the prefetch launch skips the drain's cleanup, so
    /// the abort seam owns this fence. A queued speculative round is the same
    /// kind of launch and is fenced with the round it was queued behind.
    pub(crate) fn fence_all_inflight(&mut self) -> bool {
        let dense = self.fence_dense_all_inflight();
        let spec = self.fence_queued_spec();
        dense || spec
    }

    /// The dense half of [`Self::fence_all_inflight`].
    pub(crate) fn fence_dense_all_inflight(&mut self) -> bool {
        let Some(next) = self.dense_inflight.take() else {
            return false;
        };
        // This fence never commits the launch's rows; its trace metadata ends
        // here so a long wave cannot accumulate one entry per fenced step.
        self.dense_launch_graphs.remove(&next.sequence);
        // A fence is not a request boundary: a stop must be able to abandon a
        // prefetched successor whose event cannot complete (a device-side wait
        // the stop cannot interrupt). Poll so the rank reaches its drain.
        let completed = match next.event.as_ref() {
            Some(event) => match event.wait_until_stop() {
                Ok(completed) => completed,
                Err(error) => {
                    serve_err!("[  warn  ] could not drain a prefetched decode launch: {error:#}");
                    self.context_dead = true;
                    false
                }
            },
            None if crate::serve::shutdown::requested() => false,
            None => match self.sync_serving_stream() {
                Ok(()) => true,
                Err(error) => {
                    serve_err!("[  warn  ] could not drain a prefetched decode launch: {error:#}");
                    self.context_dead = true;
                    false
                }
            },
        };
        if !completed {
            // No proof of completion — a stop, or a failed query — so the
            // record is kept, not dropped.
            self.abandon_unproven_launch(next, "the fence could not prove the launch complete");
            return true;
        }
        // The fenced launch's delivery ticket must be consumed with it. Without
        // this, the next request's `finish` pops the abandoned launch's ticket:
        // it reports the wrong launch and can miss the new launch's gather
        // failure. `abort` clears every armed ticket and blocks the next copy
        // on the last consumer event, so no unread row is overwritten.
        if let Some(delivery) = self.engram_delivery.as_mut() {
            delivery.abort();
        }
        true
    }

    /// Map inflight completion rows to the per-lane sample and terminal flags.
    ///
    /// A status-2 row's token vector is empty when the device reported its stop
    /// without publishing it; the terminal id lives in `request_pending_token`.
    /// The drain snapshots that page before the prefetch launch, so this is the
    /// only place a non-default EOS policy can recover the id it must feed back.
    /// A default policy keeps the old `-1` fallback: it never suppresses a
    /// terminal, so the value is not needed and its counters stay unchanged.
    pub(crate) fn dense_sampled_rows(
        rows: &[Option<(Vec<u32>, i64)>],
        slots: &[i64],
        pending: &[i64],
        live: &[Live],
        eos: &[u32],
    ) -> (Vec<i64>, Vec<bool>) {
        let mut sampled = vec![-1i64; rows.len()];
        let mut terminal = vec![false; rows.len()];
        for (row, published) in rows.iter().enumerate() {
            let Some((tokens, status)) = published else {
                continue;
            };
            let mut token = tokens.last().copied().map(i64::from).unwrap_or(-1);
            let is_terminal = *status == 2;
            if token < 0
                && is_terminal
                && live
                    .get(row)
                    .is_some_and(|lane| lane.eos != EosPolicy::default())
            {
                let slot = slots.get(row).copied().unwrap_or(-1);
                if let Ok(at) = usize::try_from(slot) {
                    let candidate = pending.get(at).copied().unwrap_or(-1);
                    if candidate >= 0 && eos.contains(&(candidate as u32)) {
                        token = candidate;
                    }
                }
            }
            sampled[row] = token;
            terminal[row] = is_terminal;
        }
        (sampled, terminal)
    }

    /// Whether this drain may issue the successor launch before waiting on the
    /// current step.
    ///
    /// The successor's staged bytes are a pure function of the live lanes'
    /// host state (`launch_dense_step` re-reads only their tokens and pages),
    /// so the order changes when a launch is enqueued, not what it stages or
    /// what the current step commits. The facts that still require the wait
    /// first are [`DenseDrainFacts`]: a non-default EOS policy reads the
    /// device `request_pending_token` page after the wait, `EMBER_LOGITS_VERIFY`
    /// reads the gather comparison there, and a live set the current launch
    /// does not cover must never cross a new admission or group split. Full
    /// Engram delivery is not one of them: the consumer event orders the
    /// successor's copy and the launch guard owns its ticket.
    pub(crate) fn prefetch_before_drain(
        &self,
        live: &[Live],
        refs: &[&Live],
        inflight: &DenseInflight,
    ) -> bool {
        dense_prefetch_first(&DenseDrainFacts {
            lanes: live.len(),
            pending_page_lane: live.iter().any(|lane| lane.eos != EosPolicy::default()),
            verify: crate::logits_gather::verify_enabled(),
            covers: inflight.covers(refs),
        })
    }

    /// Drain the launch enqueued by the previous step: prefetch the next step
    /// for the lanes that are still live, wait for the current step, then read
    /// and commit its rows. The prefetch is issued before the wait on the
    /// default path, so its staging is queued behind the current launch and the
    /// device runs step N+1 while the host reads and commits step N. A
    /// pending-page read or the logits verifier keeps the wait-first order;
    /// [`dense_drain_schedule`] names both. Full Engram delivery keeps the
    /// default order, and an error from either branch drops this launch record,
    /// whose guard aborts the armed ticket.
    ///
    /// `fence` marks the wave-end/abort drain: no request will read the rows,
    /// so a SIGINT must be able to abandon a launch whose event cannot complete
    /// instead of holding the rank past the drain bound. The step path passes
    /// `false` and keeps the blocking wait.
    pub(crate) fn drain_dense_inflight(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
        fence: bool,
    ) -> Result<Vec<Live>> {
        let mut inflight = self
            .dense_inflight
            .take()
            .expect("drain_dense_inflight is called only with an inflight step");
        // The round that commits here is the launch this drain waited on, not
        // a graph the current step may launch next. The launch's sequence is
        // its identity: a prefetched successor was launched by the previous
        // step and its graph was recorded then.
        let launch = self.dense_launch_graphs.remove(&inflight.sequence);
        if let Some(launch) = &launch {
            self.note_round_graph(&launch.graph);
        }
        // A prefetched step can include a lane that finishes here: its rows are
        // discarded by `row_for`, and a slot that a later admission reuses is
        // rejected by the staged generation. Never prefetch across a boundary
        // that already changed the live set (a new admission or a group split).
        let refs: Vec<&Live> = live.iter().collect();
        let prefetch_first = self.prefetch_before_drain(live, &refs, &inflight);
        let order = dense_drain_schedule(prefetch_first);
        if order[0] == DenseDrainAction::Prefetch {
            if std::env::var("EMBER_TRACE_OVERLAP").is_ok() {
                serve_out!("[overlap] drain prefetch before wait");
            }
            self.prefetch_dense_successors(live, trace_step + 1)?;
        }
        let timed = self.step_log.is_some();
        let t_sync = timed.then(std::time::Instant::now);
        let completed = if let Some(event) = inflight.event.as_ref() {
            // Wait through the event's owner: the production event forwards to
            // `cuda.event_sync`, and the test probe counts the wait without a
            // context. A fence polls so a SIGINT can abandon a successor whose
            // device-side wait will never complete.
            if fence {
                event.wait_until_stop()
            } else {
                event.wait().map(|()| true)
            }
        } else if fence && crate::serve::shutdown::requested() {
            Ok(false)
        } else {
            self.s.cuda.stream_sync(self.stream).map(|()| true)
        };
        match completed {
            Ok(true) => {}
            Ok(false) => {
                // The stop wins: no step will read this launch. The record is
                // kept and its delivery ledger cleared without the transfer
                // stream waits, because a launch the stop could not prove
                // complete may still read its staging frames and write its
                // rows' pages.
                self.abandon_unproven_launch(
                    inflight,
                    "the wave-end drain was released by the stop",
                );
                return Ok(Vec::new());
            }
            Err(error) => {
                // A failed query is not proof of completion either: keep the
                // record, clear the delivery, and report the failure.
                self.context_dead = true;
                self.abandon_unproven_launch(
                    inflight,
                    "the drain could not query the launch's event",
                );
                return Err(error);
            }
        }
        // The launch is complete: consume its Engram ticket.
        self.finish_engram_after(Ok(()))?;
        let sync_us = t_sync.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        self.finish_step_timeline(&mut inflight);
        if crate::logits_gather::verify_enabled() {
            if let Some(mismatches) = crate::logits_gather::verify_mismatches(&self.s) {
                serve_err!("[ verify ] logits gather mismatches {mismatches}");
            }
        }
        // A prefetched step may name only lanes that have since finished or
        // whose slots were reused. There is then no row to commit: the event
        // wait above already proved the launch complete, so skip the
        // completion readback and keep the next request off the stale frame.
        if !inflight.has_live_row(live) {
            // The launch completed but no current lane has a row in it: the
            // drain still paid the wait, and the line records zero progress
            // rather than dropping the launch.
            if let Some(launch) = &launch {
                self.note_round_drain(inflight.sequence, launch, 0);
            }
            self.dump_logits()?;
            return Ok(Vec::new());
        }
        // Read the pending page after this step is complete and before the
        // prefetch can overwrite it. A status-2 completion row has no token
        // vector: its terminal id exists only in this page. Only a gated lane
        // can need it, so the default path pays no copy.
        let pending_page = if live.iter().any(|lane| lane.eos != EosPolicy::default()) {
            crate::session::read_pending_page(&self.s)
        } else {
            Vec::new()
        };
        if order[1] == DenseDrainAction::Prefetch && !live.is_empty() && inflight.covers(&refs) {
            self.prefetch_dense_successors(live, trace_step + 1)?;
        }
        self.dump_logits()?;
        let t_read = timed.then(std::time::Instant::now);
        let rows = self.read_inflight_rows(&inflight, live)?;
        // `inflight` owns the completion event; its Drop destroys it on this
        // path and on every earlier `?`.
        let read_us = t_read.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        let lanes = live.len();
        let (sampled, terminal) =
            Self::dense_sampled_rows(&rows, &inflight.slots, &pending_page, live, &self.eos);
        let mut commit: Vec<bool> = rows.iter().map(Option::is_some).collect();
        // The launch this drain waited on may read pages that were re-leased
        // after it was staged (the finished lane's prefetch is the H1 case,
        // caught at finish). Verify every row that is still live before any
        // token is published; a mismatch fails that row and clears its commit.
        self.fail_tag_mismatched_rows(&inflight, live, &mut commit)?;
        host_trace::begin_publication();
        let t_commit = host_trace::armed().then(std::time::Instant::now);
        let progress_before = self.round_progress_rows();
        let done = self.commit_dense_publications(live, &sampled, &terminal, None, &commit);
        let progress = self.round_progress_rows().saturating_sub(progress_before);
        if let Some(launch) = &launch {
            self.note_round_drain(inflight.sequence, launch, progress);
        }
        let commit_us = t_commit.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        let (publication_us, sink_us) = host_trace::publication_totals();
        host_trace::record(RoundSample {
            rank: self.rank,
            lanes,
            plan_us: inflight.plan_us,
            stage_us: inflight.stage_us,
            build_us: inflight.build_us,
            gate_us: inflight.launch_us,
            sync_us,
            read_us,
            commit_us,
            publication_us,
            sink_us,
            cpu_us: 0,
        });
        if let Some(log) = self.step_log.as_mut() {
            log.record(
                &crate::profile::StepRec {
                    step: 0,
                    lanes,
                    plan_us: inflight.plan_us,
                    stage_us: inflight.stage_us,
                    build_us: inflight.build_us,
                    launch_us: inflight.launch_us,
                    sync_us,
                    read_us,
                    commit_us,
                    total_us: 0,
                }
                .close(),
            );
        }
        // A commit failure still leaves this round in the step profile; the
        // record above was taken before the error is propagated.
        let done = done?;
        // A prefetched step whose lanes all finished here has no live reader.
        // Fence it through the wave-abort path: the event wait proves the
        // launch complete, and `abort` consumes its Engram ticket. A plain
        // stream sync would leave that ticket at the FIFO head, so the next
        // request's `finish` would report this abandoned launch instead of its
        // own.
        if self.dense_inflight.is_some()
            && (live.is_empty()
                || !self
                    .dense_inflight
                    .as_ref()
                    .is_some_and(|next| live.iter().any(|lane| next.row_for(lane).is_some())))
        {
            self.fence_all_inflight();
        }
        Ok(done)
    }

    /// Select and announce the package's decode graph for this many lanes.
    ///
    /// The graph choice is unchanged: the smallest declared `decodeN` covering
    /// the group, announced once when the selected graph changes. A padded
    /// launch names its covering width explicitly: 8 live rows can run the
    /// 16-row capture when 8 is excluded, and reselecting by live count would
    /// launch the excluded graph again.
    pub(crate) fn dense_step_graph(
        &mut self,
        lanes: usize,
        covering_width: Option<usize>,
    ) -> Result<String> {
        let graph = match covering_width {
            Some(width) => decode_graph_for(&self.contracts.model, width),
            None => self.decode_graph_for(lanes),
        };
        let Some(graph) = graph else {
            anyhow::bail!("{}", decode_refusal(&self.contracts.model, lanes));
        };
        if self.decode_graph.as_deref() != Some(graph.as_str()) {
            serve_out!("[    OK    ] Batch.  decode graph {graph} ({lanes} lanes)");
            self.decode_graph = Some(graph.clone());
        }
        Ok(graph)
    }

    /// Wait for one dense group's launch and commit its rows.
    ///
    /// The caller owns the launch, so a pipelined caller can have later groups
    /// in flight while this group's rows are read and committed. `pending_input`
    /// is the launch's staged next-token mode, returned by `launch_dense_step`.
    ///
    /// The wait polls too (`DenseEvent::wait_until_stop`): a pipelined MTP group
    /// can be parked on the same unretiring launch the wave-end fence can, and
    /// a stop that arrives during a blocking `cuEventSynchronize` holds the rank
    /// to the 10 s watchdog. A stop wins here by abandoning the launch and the
    /// whole wave — the group's rows cannot be committed without proof the
    /// graph ran, and decoding must not continue over a state it advanced.
    pub(crate) fn drain_dense_group(
        &mut self,
        mut inflight: DenseInflight,
        pending_input: bool,
        live: &mut Vec<Live>,
        trace_step: i64,
    ) -> Result<Vec<Live>> {
        // The launch this group commits was recorded by its sequence when it
        // was staged; the round line names it here.
        let launch = self.dense_launch_graphs.remove(&inflight.sequence);
        if let Some(launch) = &launch {
            self.note_round_graph(&launch.graph);
        }
        let timed = self.step_log.is_some();
        let t_sync = timed.then(std::time::Instant::now);
        let completed = if let Some(event) = inflight.event.as_ref() {
            // Wait through the event's owner, so the test probe counts the wait
            // without a context.
            event.wait_until_stop()
        } else if crate::serve::shutdown::requested() {
            Ok(false)
        } else {
            self.s.cuda.stream_sync(self.stream).map(|()| true)
        };
        match completed {
            Ok(true) => {}
            Ok(false) => {
                self.abandon_unproven_launch(
                    inflight,
                    "a pipelined group was released by the stop",
                );
                return Err(shutdown::error());
            }
            Err(error) => {
                self.context_dead = true;
                self.abandon_unproven_launch(inflight, "the group drain's event query failed");
                return Err(error);
            }
        }
        self.finish_engram_after(Ok(()))?;
        let sync_us = t_sync.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        self.finish_step_timeline(&mut inflight);
        if crate::logits_gather::verify_enabled() {
            if let Some(mismatches) = crate::logits_gather::verify_mismatches(&self.s) {
                serve_err!("[ verify ] logits gather mismatches {mismatches}");
            }
        }
        self.dump_logits()?;
        let t_read = timed.then(std::time::Instant::now);
        // The record, status and legacy pending fallback are all RequestRow
        // (physical request slot) indexed, so this readback keys on
        // `Live::slot`: a sub-wave's slots 8,9 or a hole's 0,2 are not the
        // compact rows 0,1 of this launch.
        //
        // Only a logprob or grammar lane needs the typed per-lane read. Every
        // other lane consumes the same three words as the rest of the wave, so
        // one copy of the completion table and one of the pending page replace
        // two or three device round trips per lane. A failed bulk copy falls
        // back to the per-lane readers, the same degraded answer the closures
        // below already give a row they cannot read.
        let mut rich: Vec<bool> = live
            .iter()
            .map(|lane| lane.logprobs.is_some() || lane.grammar.is_some())
            .collect();
        let mut bulk = Vec::new();
        // Width-8/16 A/B probe: force the per-lane readback arm.
        if std::env::var_os("EMBER_NO_BULK_READBACK").is_none() && rich.iter().any(|rich| !*rich) {
            let slots: Vec<i64> = live
                .iter()
                .zip(&rich)
                .filter(|(_, rich)| !**rich)
                .map(|(lane, _)| lane.slot)
                .collect();
            let expected: Vec<(i64, i64)> = live
                .iter()
                .zip(&rich)
                .filter(|(_, rich)| !**rich)
                .map(|(lane, _)| (lane.resume.generation, inflight.sequence))
                .collect();
            match crate::session::read_bulk_records(
                &self.s,
                Some(inflight.frame),
                &slots,
                &expected,
            ) {
                Ok(rows) => bulk = rows,
                Err(_) => rich.iter_mut().for_each(|rich| *rich = true),
            }
        }
        let (sampled, terminal) = decode_readback(
            live,
            pending_input,
            &rich,
            &bulk,
            inflight.sequence,
            |row| {
                let generation = live
                    .iter()
                    .find(|lane| lane.slot == row)
                    .map_or(0, |lane| lane.resume.generation);
                match crate::session::read_record_publication_at(
                    &self.s,
                    inflight.frame,
                    row,
                    generation,
                    inflight.sequence,
                ) {
                    Ok(Some((tokens, generation, status, sequence))) => {
                        (tokens, status, generation, sequence)
                    }
                    _ => (Vec::new(), 1, 0, 0),
                }
            },
            |row| crate::session::read_pending(&self.s, row),
        );
        let read_us = t_read.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        if let Some(log) = self.step_log.as_mut() {
            log.record(
                &crate::profile::StepRec {
                    step: 0,
                    lanes: live.len(),
                    plan_us: inflight.plan_us,
                    stage_us: inflight.stage_us,
                    build_us: inflight.build_us,
                    launch_us: inflight.launch_us,
                    sync_us,
                    read_us,
                    commit_us: 0,
                    total_us: 0,
                }
                .close(),
            );
        }
        if std::env::var("EMBER_TRACE_BATCH").is_ok() {
            let pids = crate::session::read_i64s(&self.s, "pending_token_ids", live.len()).ok();
            serve_out!("[ batch ] step {trace_step} sampled {sampled:?} inputs {pids:?}");
        }
        if std::env::var("EMBER_TRACE_RECORD").is_ok() {
            let slots = crate::session::read_i64s(&self.s, "row_slot_ids", 8).ok();
            let gens = crate::session::read_i64s(&self.s, "row_generations", 8).ok();
            let consumed = crate::session::read_i64s(&self.s, "consumed_tokens", 8).ok();
            let live_rows = crate::session::read_bytes(&self.s, "live_rows", 4)
                .map(|b| i32::from_le_bytes(b.try_into().unwrap()));
            serve_out!(
                "[ batch ] step {trace_step} staged live_rows={live_rows:?} row_slot_ids={slots:?} \
                 row_generations={gens:?} consumed={consumed:?}"
            );
            crate::session::dump_records(&self.s, &format!("after decode step {trace_step}"))?;
        }
        let requested: Vec<RequestedLane<'_>> = live
            .iter()
            .enumerate()
            .map(|(row, l)| RequestedLane {
                lane: row,
                slot: l.slot as usize,
                generation: l.resume.generation,
                sequence: Some(inflight.sequence),
                request: l.logprobs.as_ref(),
                max_tokens: l
                    .logprobs
                    .as_ref()
                    .map(|_| (l.budget as usize).saturating_sub(l.out.len())),
            })
            .collect();
        let publications = if requested.iter().any(|lane| lane.request.is_some()) {
            let geometry = self.logprob_geometry.as_ref().ok_or_else(|| {
                LogprobHttpError::internal("validated logprob request lost its package geometry")
            })?;
            Some(crate::logprobs_live::read_launch(
                &self.s,
                geometry,
                signed_vocabulary(&self.contracts)?,
                &self.eos,
                Some(inflight.frame),
                &requested,
            )?)
        } else {
            None
        };
        let lanes = live.len();
        let mut commit = vec![true; live.len()];
        // The stream is synced, so this launch's pages have been read. Check
        // every row's captured tag before committing any token.
        self.fail_tag_mismatched_rows(&inflight, live, &mut commit)?;
        host_trace::begin_publication();
        let t_commit = host_trace::armed().then(std::time::Instant::now);
        let progress_before = self.round_progress_rows();
        let done = self.commit_dense_publications(
            live,
            &sampled,
            &terminal,
            publications.as_deref(),
            &commit,
        );
        let progress = self.round_progress_rows().saturating_sub(progress_before);
        if let Some(launch) = &launch {
            self.note_round_drain(inflight.sequence, launch, progress);
        }
        let commit_us = t_commit.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        let (publication_us, sink_us) = host_trace::publication_totals();
        host_trace::record(RoundSample {
            rank: self.rank,
            lanes,
            plan_us: inflight.plan_us,
            stage_us: inflight.stage_us,
            build_us: inflight.build_us,
            gate_us: inflight.launch_us,
            sync_us,
            read_us,
            commit_us,
            publication_us,
            sink_us,
            cpu_us: 0,
        });
        done
    }

    /// Run one decode step for the dense lanes. Physical request slots are
    /// stable across the whole wave; a lane's position in this vector is not
    /// its slot, so the staged sampler and grammar rows and the batch-row
    /// readback all key on `Live::slot`.
    ///
    /// `lookahead` is the wave-level permission to enqueue the next step before
    /// this one is committed. The execution order is
    /// [`dense_step_schedule`]: the launch, then the successor's prefetch (when
    /// permitted), then this step's drain. A one-lane wave therefore issues the
    /// successor's launch at the same point as this launch, with no readback
    /// between them; the only wait is the drain, which the successor's device
    /// work overlaps.
    ///
    /// `covering_width` is the padded policy's chosen capture; the exact-width
    /// ladder passes `None` and selects by lane count.
    pub(crate) fn decode_dense_step(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
        lookahead: bool,
        covering_width: Option<usize>,
    ) -> Result<Vec<Live>> {
        let graph = self.dense_step_graph(live.len(), covering_width)?;
        let refs: Vec<&Live> = live.iter().collect();
        // The step plan already decided whether the successor runs: it ANDed
        // every rank's package verdict. The local predicate is only the
        // single-path fallback; re-evaluating it here would let one rank's
        // join/live state veto a planned launch.
        let planned_prefetch = self
            .current_plan
            .as_ref()
            .map(|plan| plan.prefetch.is_some());
        let allow_lookahead = lookahead
            && match planned_prefetch {
                Some(planned) => planned,
                None => self.dense_lookahead_possible(&refs, &graph),
            };
        drop(refs);
        let mut runner = DenseStepRunner {
            serving: self,
            live,
            graph,
            trace_step,
            completion_event: allow_lookahead,
            done: Vec::new(),
        };
        run_dense_schedule(&mut runner, 1, allow_lookahead, false)?;
        Ok(runner.done)
    }

    /// Apply one committed dense publication per live lane. `commit[i]` false
    /// leaves that lane untouched: a prefetched step covers only the lanes that
    /// existed when it was launched, and a lane admitted or replaced afterwards
    /// has no row in it.
    pub(crate) fn commit_dense_publications(
        &mut self,
        live: &mut Vec<Live>,
        sampled: &[i64],
        terminal: &[bool],
        publications: Option<&[crate::logprobs_live::LanePublication]>,
        commit: &[bool],
    ) -> Result<Vec<Live>> {
        // Every lane in this group runs in a launch of this width; the
        // per-request line reports the narrowest and widest step it ran in.
        // One u16 compare per lane per step, no clock read.
        let width = u16::try_from(live.len()).unwrap_or(u16::MAX);
        for (row, l) in live.iter_mut().enumerate() {
            if !commit.get(row).copied().unwrap_or(false) {
                continue;
            }
            l.per_request.note_width(width);
            let t = sampled.get(row).copied().unwrap_or(-1);
            let is_terminal = terminal.get(row).copied().unwrap_or(false);
            let before = l.out.len();
            let generated_before = l.generated;
            l.steps += 1;
            if let Some(publication) =
                publications.and_then(|all| all.iter().find(|publication| publication.lane == row))
            {
                if publication.tokens.len() != publication.entries.len() {
                    return Err(LogprobHttpError::invalid_output(
                        "published token and logprob prefix lengths differ",
                    )
                    .into());
                }
                let generated_before = l.generated;
                let eos_sampled = t >= 0 && self.eos.contains(&(t as u32));
                let mut consumed = 0usize;
                let mut matched_stop = false;
                for (token, entry) in publication
                    .tokens
                    .iter()
                    .copied()
                    .zip(publication.entries.iter().cloned())
                {
                    consumed += 1;
                    let (visible, matched) = l.holdback.push(token, Some(entry));
                    append_answer_tokens(&mut l.out, Some(&mut l.logprob_entries), visible);
                    if matched {
                        matched_stop = true;
                        break;
                    }
                }
                let published_last = consumed
                    .checked_sub(1)
                    .and_then(|at| publication.tokens.get(at).copied());
                // The terminal this record published is the next generated
                // token; it is suppressed when the request policy says so. The
                // status word is authoritative even when the pending page did
                // not yield the id, so the policy still applies at the token
                // position rather than at a missing vector. A status-2 row at
                // the spent budget is the cap, not a stop: its id was published
                // as content, exactly like the non-publication arm below.
                let capped = t >= 0
                    && is_terminal
                    && !publication.stopped
                    && !eos_sampled
                    && !matched_stop
                    && generated_before + consumed >= l.budget as usize;
                let terminal =
                    matched_stop || publication.stopped || (is_terminal && !capped) || eos_sampled;
                let suppressed =
                    !matched_stop && terminal && l.eos.suppresses(generated_before + consumed);
                // The last published token is the next step's input; the
                // per-slot pending row remains the fallback when the record
                // carried no new token. A suppressed terminal is not in the
                // publication, so its id comes from the pending read. Never
                // overwrite the pending slot with `-1` when the id is missing:
                // the lane is continuing.
                if suppressed {
                    if t >= 0 {
                        l.pending = t;
                    }
                } else {
                    l.pending = published_last.map(i64::from).unwrap_or(t);
                }
                // The record does not carry the token that ends the answer;
                // the pending slot is where the stop id appears. Count the
                // published tokens and the terminal id exactly once, including
                // a status-2 launch whose record was empty. A cap published its
                // id, so it has no unpublished terminal to count.
                let terminal_unpublished = !matched_stop
                    && !publication.stopped
                    && !capped
                    && (is_terminal || eos_sampled)
                    && (t < 0 || published_last != Some(t as u32));
                l.generated +=
                    consumed + usize::from(publication.stopped) + usize::from(terminal_unpublished);
                if terminal && !suppressed {
                    l.stopped = true;
                    l.done = true;
                }
            } else if is_terminal {
                // Completion status 2 is "finished", not necessarily "the model
                // stopped": the graph writes it for a sampled terminal id and
                // again when it reaches `max_new_tokens`: with
                // `--max-new-tokens 8` the loop stops at the eighth token with
                // status 2). The budget tells the two apart.
                // - A row with no id is a terminal whose id lives only in the
                //   pending page (`drain_dense_inflight` recovers it): a stop,
                //   unless the EOS policy suppresses it.
                // - A row that carries a content id and spends the request's
                //   budget at that id is the cap: the id is content and the
                //   lane ends at `length`, exactly as a speculative round's
                //   `End::Length`. Leaving it unpublished and
                //   reporting a stop failed every capped native tool call with
                //   `incomplete_tool_call`.
                // A sampled stop id under an EOS policy stays pending as the
                // next input and never finishes the lane. Even a caller that
                // could not recover the id must not retire the lane: the policy
                // applies at the terminal's generated position, not at the
                // missing vector.
                let eos_sampled = t >= 0 && self.eos.contains(&(t as u32));
                let terminal = eos_sampled || (t < 0 && l.eos != EosPolicy::default());
                let suppressed = terminal && l.eos.suppresses(l.generated);
                let capped = t >= 0 && !eos_sampled && l.generated + 1 >= l.budget as usize;
                if t >= 0 {
                    if capped {
                        let (visible, matched) = l.holdback.push(t as u32, None);
                        append_answer_tokens(&mut l.out, None, visible);
                        if matched {
                            l.stopped = true;
                        }
                    }
                    l.pending = t;
                    l.generated += 1;
                } else if suppressed {
                    // Counted, like every suppressed terminal, even when the
                    // pending page did not yield its id.
                    l.generated += 1;
                }
                if !suppressed && !capped {
                    l.stopped = true;
                    l.done = true;
                }
            } else {
                // The token this step sampled is the next step's input. Without this the
                // batch resubmits the prefill's last token forever: nothing grows, the
                // budget is never reached, and the request hangs.
                l.pending = t;
                l.generated += usize::from(t >= 0);
                if t >= 0 {
                    let token = t as u32;
                    if self.eos.contains(&token) {
                        if l.eos.suppresses(l.generated - 1) {
                            // Sampled, counted and kept as the next input, but
                            // not content and not an end.
                        } else {
                            l.stopped = true;
                            l.done = true;
                        }
                    } else {
                        let (visible, matched) = l.holdback.push(token, None);
                        append_answer_tokens(&mut l.out, None, visible);
                        if matched {
                            l.stopped = true;
                            l.done = true;
                        }
                    }
                }
            }
            // A decode step that published no token under a grammar completed it:
            // the sampler's all-`-inf` guard left the staged `-1` sentinel. Finish
            // with stop and count nothing; never feed the sentinel back as token 0.
            if t < 0 && !is_terminal {
                if grammar_completed_without_token(true, t, l.grammar.is_some()) {
                    if let Some(lane) = l.grammar.as_mut() {
                        lane.complete = true;
                    }
                    l.stopped = true;
                    l.done = true;
                } else if pending_sentinel_enabled()
                    || self
                        .load_plan()
                        .buffers
                        .iter()
                        .any(|b| b.name == "request_pending_token")
                {
                    // A row whose sampler returned nothing is this lane's
                    // failure, not the cohort's: answer it with the typed error
                    // and let its siblings' publications commit. Before this,
                    // the error aborted the whole wave - closing every sibling
                    // and failing the world - for one request's fail-closed
                    // sample.
                    l.failure = Some(anyhow::Error::new(SamplingNoPublication::decode(l.slot)));
                    l.done = true;
                    continue;
                }
            }
            // Advance exactly the tokens this step accepted. Prose that ends the
            // grammar's language completes the lane with stop, before the budget
            // check can instead report length.
            if let Some(lane) = l.grammar.as_mut() {
                let consumed = l.out[before..].to_vec();
                if !consumed.is_empty() {
                    lane.advance(&consumed).map_err(anyhow::Error::new)?;
                }
                if lane.complete {
                    l.stopped = true;
                    l.done = true;
                }
            }
            // The batched prefill plan is cut at its first decode. The lane's
            // session checkpoint row stays at the prompt split, written by the
            // prefill ladder; a post-decode snapshot would move the row past
            // the only span the next turn is guaranteed to repeat
            // (`serve::session_prompt_span`).
            if l.out.len() as u32 >= l.budget
                || l.generated >= l.budget as usize
                || l.steps >= l.budget
            {
                l.done = true;
            }
            if l.done || l.stopped {
                let released = l.holdback.finish();
                if !released.is_empty() {
                    if l.logprobs.is_some() {
                        append_answer_tokens(&mut l.out, Some(&mut l.logprob_entries), released);
                    } else {
                        append_answer_tokens(&mut l.out, None, released);
                    }
                }
            }
            l.timing.note(l.out.len(), std::time::Instant::now());
            let t_publication = host_trace::armed().then(std::time::Instant::now);
            let publication = stream_delta(l, &self.tokenizer, l.done || l.stopped);
            if let Some(t) = t_publication {
                host_trace::note_publication(t.elapsed().as_micros() as u64);
            }
            if let Err(e) = publication {
                if !cancel_gone_lane(l, &e, &mut self.metrics) {
                    return Err(e);
                }
            }
            // A dense step offers and accepts the lane's one token; the
            // generated delta is what it actually committed (a settled row is
            // not committed and never reaches this loop).
            let emitted = l.generated.saturating_sub(generated_before);
            if emitted > 0 {
                self.note_round_lane(l.slot, 1, 1, emitted);
            }
        }
        let mut keep = Vec::with_capacity(live.len());
        let mut done = Vec::new();
        for lane in std::mem::take(live) {
            if lane.done {
                done.push(lane);
            } else {
                keep.push(lane);
            }
        }
        *live = keep;
        Ok(done)
    }

    /// Record a finished lane's committed token ids for the world front.
    ///
    /// Only a front-stamped lane is worth recording: a direct client has no
    /// front to read it. The call sits after the hold-back and MTP flushes, so
    /// `out` is final, and before `chat_reply`, so the record exists before the
    /// response the front compares arrives.
    pub(crate) fn note_lane_witness(&mut self, lane: &Live) {
        let Some(key) = lane.stamp.witness_key() else {
            return;
        };
        let usage = lane.usage_generated();
        // A dense lane can suppress a terminal id between published tokens
        // (`ignore_eos`/`min_tokens`); that id is in neither `out` nor
        // `pending`, so the digest is not the whole sampled sequence. A
        // speculative lane's `text` already carries every suppressed terminal
        // through its honored stop.
        let exact = lane.mtp.is_some() || lane.eos == EosPolicy::default();
        let digest = lane_witness_digest(&lane.out, lane.pending, usage);
        self.lane_witness.record(
            key,
            LaneWitnessRecord {
                digest,
                tokens: lane.out.len(),
                usage,
                exact,
                ambiguous: false,
            },
        );
    }
}
