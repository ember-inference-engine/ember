//! Grouped speculative staging/launch: moved from `serve/mtp.rs` so the
//! executor-only ledger capture does not push that file past its size guard.
use super::*;

impl Serving {
    /// Stage and launch one speculative wave, then read its completion table
    /// and per-lane pending words. `plan.submitted` names the mask in compact
    /// submission-row order; row `r` is that lane's slice of the frame.
    ///
    /// `prepare_next` overlaps the leader's next candidate search with this
    /// device launch, not a successor H2D copy. It runs the next boundary's
    /// whole world plan board instead ([`Self::prepare_wide_window`]) and
    /// builds its host frame.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_spec_wave(
        &mut self,
        plan: &crate::mtp_serve::RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        group: &mut [Live],
        trace_step: i64,
        execution_rows: u64,
        prepare_next: bool,
        want_feedback: bool,
        table: &mut Vec<u8>,
        pending: &mut Vec<i64>,
    ) -> Result<(ember_core::completion::RecordLayout, usize)> {
        if lanes.len() != group.len() {
            anyhow::bail!(
                "{} speculative lane(s) for {} serving lane(s)",
                lanes.len(),
                group.len()
            );
        }
        let timed = self.step_timeline.is_some() || self.step_log.is_some();
        let observe_timing = timed
            || self.trace_batch
            || (lanes.len() == 1 && self.rank == 0 && self.round_trace.is_some())
            || crate::planner_ledger::enabled();
        let t_round = observe_timing.then(std::time::Instant::now);
        // The frame counter is noted by `wave_frame`: a fresh build here is
        // "after sync", a window frame was noted when the window staged it.
        self.acct(RoundSpan::Ple);
        // The PLE mailbox is read by packed verification row, not by graph
        // width: a host-allocated wave with different per-lane lengths consumes
        // the sum. A device-prefix graph allocates inside its captured `P`, so
        // `P` is the mailbox bound; `ple_rows` makes that choice.
        self.mtp_fetch_ple(plan.ple_rows().max(1))?;
        self.acct(RoundSpan::Frame);
        // Every launch stages `submission_sequence`; the device requires it
        // to advance past the lane's last committed record. The prefill
        // ladder's sequence is not part of `Serving::submission` (MTP
        // prefills do not use the dense counter), so take the maximum of
        // that counter and every live lane's last record. A new lane that
        // joined later can have a lower admission sequence than an older
        // lane's last round; one shared sequence must exceed both.
        let seq = self.wave_sequence(lanes);
        let (staged, report, packed, packed_epoch) =
            self.wave_frame(plan, lanes, group, execution_rows, seq)?;
        self.acct(RoundSpan::H2d);
        // A token-mapped Engram consumer reads the rows its captured program
        // hashes, compactly in packed-token order. The host can place a pending
        // row exactly only when that order is one position per lane (a
        // width-one continuation) or there is one lane (packed position 0);
        // the draft positions of a wide round are device-owned, and the
        // reference fills them from its mailbox. Stage
        // the pending rows before the launch, like the single-round path; the
        // old request-window read-ahead wrote prompt rows into these positions
        // and rebuilt an O(context) staging on every round.
        // Stage the frame with asynchronous copies on the serving stream. A
        // synchronous `copy_htod` per write is one host round trip per buffer;
        // the launch is enqueued on the same stream behind these copies, so a
        // single sync after the launch is enough. The source bytes stay alive
        // (frame data and the zero fallbacks) until that sync.
        // `enqueue_wave_frame` returns the zero-fallback buffers its async
        // copies read; keep them (with the frame) bound until after the
        // `stream_sync` below — `cuMemcpyHtoDAsync` may read a source until
        // the stream is synchronised. The pinned arena path returns no zeros:
        // its zero bytes stay in the arena until the next round begins.
        let staged_zeros = self.enqueue_wave_frame(&staged, packed, packed_epoch)?;
        self.acct(RoundSpan::Build);
        let builds_before = self.graph_builds;
        let t_build = timed.then(std::time::Instant::now);
        let exec = match self.ensure_built(&plan.named.name, false, None, None) {
            Ok(exec) => exec,
            Err(err) => {
                self.wave_resident.invalidate();
                return Err(err);
            }
        };
        let build_us = t_build.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        self.submission = seq;
        if self.trace_batch {
            serve_out!(
                "[ batch ] spec step {trace_step} graph {} lanes {} submitted {:?} lengths {:?} slots {:?}",
                plan.named.name,
                plan.submitted.len(),
                plan.submitted
                    .iter()
                    .map(|&index| group[index].slot)
                    .collect::<Vec<_>>(),
                plan.lengths,
                group.iter().map(|lane| lane.slot).collect::<Vec<_>>()
            );
        }
        let stage_us = t_round.map_or(0u64, |t| {
            u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX)
        });
        let t_launch = observe_timing.then(std::time::Instant::now);
        self.acct(RoundSpan::EngramArm);
        let engram_tokens = if self.engram_full() && self.engram_consumes(&plan.named.name) {
            plan.named.graph.packed
        } else {
            0
        };
        // The profile arms a pair around this launch only when a timeline or
        // the step log asked for one; the default boot passes `None` and
        // `Serving::launch` takes the plain driver call.
        let launch_events = self.arm_spec_launch_events();
        let t_submit = timed.then(std::time::Instant::now);
        let launched =
            self.launch_with_engram(exec, &plan.named.name, seq, engram_tokens, engram_tokens);
        self.timeline_launch.set(None);
        let launch_us = t_submit.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        let gate_ns = self.timeline_gate_ns.get();
        let events_ok = self.timeline_events_ok.get();
        let _ticket = match launched {
            Ok(ticket) => ticket,
            Err(err) => {
                self.wave_resident.invalidate();
                return Err(err);
            }
        };
        if crate::planner_ledger::enabled() {
            let group_refs: Vec<&Live> = group.iter().collect();
            let ledger_decision = executor_ledger::decision_for(Some(plan));
            let _ = executor_ledger::launch(
                "spec",
                plan,
                &plan.named.name,
                seq,
                None,
                ledger_decision,
                ledger_decision.map(|_| "primary"),
                executor_ledger::group(),
                u64::try_from(trace_step).ok(),
                executor_ledger::next_round(),
                &group_refs,
                self.graph_builds > builds_before,
                build_us,
                stage_us,
                false,
            );
        }
        // The idle window this round inherited: from the previous round's
        // observed end to this launch. It is read before the sync below moves
        // `spec_ready_at` to this round's own end.
        if let Some(t_round) = t_round {
            let launched_at = std::time::Instant::now();
            self.spec_idle = idle_window(self.spec_ready_at, t_round, launched_at);
        } else {
            self.spec_idle = IdleWindow::default();
        }
        // The previous round's stream writes are rendered here, under the
        // device's compute, and handed to the publication thread in one send.
        // An error is held until the sync below, so no failure path returns a
        // page this launch can still write.
        let handoff = self.hand_off_publications(group);
        self.acct(RoundSpan::Successor);
        let successor = if prepare_next {
            self.prepare_wide_window(group, lanes)
        } else {
            Ok(())
        };
        // The first D2H submission on the serving stream waited for the
        // graph in the driver. Run the CPU window first, then queue the copies
        // on the readback stream behind an event recorded after the launch, so
        // their submission does not queue behind the graph; drain both streams
        // before propagating *any* post-launch error. A feedback frame in
        // mapped host memory (`proposal_confidence`) is not queued: a D2H copy
        // from registered host memory runs on this thread once the stream
        // drains, which held rank 0's enqueue until the graph ended. Its
        // reader reads the host VA after the waits below.
        self.acct(RoundSpan::ReadEnqueue);
        if events_ok && read_enqueue_spin() {
            if let Some((_, end)) = &launch_events {
                spin_until_retired(end);
            }
        }
        let ahead = self.enqueue_wave_reads_behind(plan, report.frame, want_feedback);
        self.acct(RoundSpan::Sync);
        // The shape names the round the stall dump reports: the tokens each
        // staged (submitted) lane advances, and the frame this launch writes
        // with its first staged row.
        const INLINE_LANES: usize = 32;
        let mut widths_stack = [0i64; INLINE_LANES];
        let widths_heap: Vec<i64>;
        let wave_widths: &[i64] = if plan.submitted.len() <= INLINE_LANES {
            for (dst, &index) in widths_stack.iter_mut().zip(&plan.submitted) {
                *dst = i64::try_from(plan.lengths.get(index).copied().flatten().unwrap_or(1))
                    .unwrap_or(i64::MAX);
            }
            &widths_stack[..plan.submitted.len()]
        } else {
            widths_heap = plan
                .submitted
                .iter()
                .map(|&index| {
                    i64::try_from(plan.lengths.get(index).copied().flatten().unwrap_or(1))
                        .unwrap_or(i64::MAX)
                })
                .collect();
            &widths_heap
        };
        let wave_record = plan
            .submitted
            .first()
            .and_then(|&index| group.get(index))
            .map(|lane| (report.frame, lane.slot));
        // When `enqueue_wave_reads_behind` succeeded on a distinct readback
        // stream with copies in flight (and `EMBER_CAPTURE` is not armed, since
        // `CaptureSink::after_sync` requires the serving stream), waiting on
        // `readback_stream` alone proves both the serving-stream launch (via
        // `cuStreamWaitEvent(readback, launched)`) and all D2H readbacks in one
        // `cuStreamSynchronize` + one watchdog arm/disarm instead of two.
        let single_stream =
            ahead.is_ok() && self.readback_stream != self.stream && self.s.capture.is_none();
        let waited = self.wave_ahead.wait_behind(
            single_stream,
            || {
                self.sync_stream_watched(
                    "mtp spec wave",
                    super::stall::RoundShape::spec(wave_widths, wave_record),
                )
            },
            || {
                self.sync_stream_watched_on(
                    if single_stream {
                        "mtp spec wave"
                    } else {
                        "mtp spec wave readback"
                    },
                    self.readback_stream,
                    super::stall::RoundShape::spec(wave_widths, wave_record),
                )
            },
        );
        self.acct_cut(RoundSpan::EngramFinish);
        self.wave_ahead.passed(waited.is_ok());
        self.spec_boundary_waits.serving_syncs =
            self.spec_boundary_waits.serving_syncs.saturating_add(1);
        // The graph's last write retires at the sync's return: the readbacks,
        // the commit and every later boundary cost sit inside the next
        // round's `idle_us` (and C=1 queued transitions read `spec_ready_at`).
        self.spec_ready_at = if observe_timing || lanes.len() == 1 {
            Some(std::time::Instant::now())
        } else {
            None
        };
        if waited.is_err() {
            self.wave_resident.invalidate();
        }
        self.finish_engram_after(waited)?;
        // The sync proved the staging copies consumed; the zero fallbacks
        // (and the frame) may retire now, and the pinned arena may be reset
        // by the next round.
        drop(staged_zeros);
        self.wave_upload.synced();
        self.wave_resident.commit_synced();
        ahead?;
        handoff?;
        successor?;
        let sync_us = t_launch.map_or(0u64, |t| {
            u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX)
        });
        self.acct(RoundSpan::WakeProbe);
        self.spec_wake_us = if self.wants_wake_probe() {
            self.wake_after_wait(launch_events.as_ref(), events_ok, false)
        } else {
            None
        };
        if let Some((begin, end)) = launch_events {
            let graph = plan.named.graph;
            self.close_spec_timeline(
                begin,
                end,
                gate_ns,
                events_ok,
                self.round_lanes.max(1),
                Shape::spec(graph.batch, graph.width, graph.packed),
            );
        }
        self.spec_build_us = build_us;
        self.spec_launch_us = launch_us;
        self.spec_gate_us = gate_ns / 1_000;
        self.acct(RoundSpan::Read);
        // Exactly one dump per speculative launch, taken from this launch's
        // bytes after its sync and before the PLE read-ahead can touch the
        // plane. A packed round therefore adds one `LDump[n]` line, so the
        // builder can pair the verified-position window with the round by
        // launch order next to a dense step's dump. Disabled costs a branch.
        if self.logits_dump.is_some() {
            self.dump_logits()?;
        }
        // One copy of the completion table for the whole wave, read from the
        // frame the launch staged (`report.frame`), never the device's live
        // `frame_index` word; see `read_spec_wave`. The row key inside the
        // frame is the physical request slot staged into `row_slot_ids`.
        let t_read = observe_timing.then(std::time::Instant::now);
        self.spec_boundary_waits.readbacks = self.spec_boundary_waits.readbacks.saturating_add(1);
        let frame = report.frame;
        let mut slots_stack = [0i64; INLINE_LANES];
        let slots_heap: Vec<i64>;
        let slots: &[i64] = if group.len() <= INLINE_LANES {
            for (dst, lane) in slots_stack.iter_mut().zip(group.iter()) {
                *dst = lane.slot;
            }
            &slots_stack[..group.len()]
        } else {
            slots_heap = group.iter().map(|lane| lane.slot).collect();
            &slots_heap
        };
        let copy = |table_buf: &mut Vec<u8>, pending_buf: &mut Vec<i64>| -> Result<_> {
            let ahead = self.wave_ahead.table();
            let (layout, _live) =
                crate::session::read_completion_frame_into(&self.s, frame, ahead, table_buf)?;
            let (page, ahead) = (&mut self.pending_page, self.wave_ahead.pending());
            crate::session::read_pending_words_into(&self.s, page, slots, ahead, pending_buf)?;
            Ok((layout, frame))
        };
        let mut rows_stack = [0usize; INLINE_LANES];
        let rows_heap: Vec<usize>;
        let rows: &[usize] = if group.len() <= INLINE_LANES {
            for (dst, lane) in rows_stack.iter_mut().zip(group.iter()) {
                *dst = usize::try_from(lane.slot).unwrap_or(usize::MAX);
            }
            &rows_stack[..group.len()]
        } else {
            rows_heap = group
                .iter()
                .map(|lane| usize::try_from(lane.slot).unwrap_or(usize::MAX))
                .collect();
            &rows_heap
        };
        let (layout, frame) = read_spec_wave_into(frame, plan, lanes, rows, table, pending, copy)?;
        for word in pending.iter_mut() {
            *word = crate::session::landed_or_unsampled(*word);
        }
        self.spec_boundary_waits.readbacks = self.spec_boundary_waits.readbacks.saturating_add(1);
        self.spec_stage_us = stage_us;
        self.spec_sync_us = sync_us;
        self.spec_read_us = t_read.map_or(0u64, |t| {
            u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX)
        });
        Ok((layout, frame))
    }
}

impl Serving {
    /// Record one committed serial group round in the arm and width tables.
    ///
    /// The serial group round is the path that serves a one-lane C1 cell (the
    /// `[ batch ] spec round ... plan_us ... apply_us` site). It used to price
    /// the round table without feeding acceptance, which left the width
    /// controller in `CostCalibration` on exactly the cell the controller was
    /// written for. The shared commit helper
    /// ([`crate::mtp_serve::RoundCosts::observe_committed`]) owns the one-lane
    /// steady gate, so this path cannot drift from the per-request loop.
    ///
    /// The sample lands in the leader's **live** table
    /// ([`Serving::measured_round_costs`]), never in the installed world table:
    /// the next step report carries it and the plan installs it on every rank.
    /// A launch decision that read this table directly would be rank-local
    /// (only rank 0 observes at all), which is the identity mismatch.
    pub(crate) fn record_serial_spec_round(
        &mut self,
        graph: &str,
        lanes: usize,
        emitted: usize,
        committed: usize,
        offered: usize,
        accepted: usize,
        round_micros: u64,
        kind: crate::mtp_serve::RoundKind,
    ) {
        record_decode_round(&mut self.metrics, lanes, emitted, round_micros);
        executor_ledger::cost_sample(
            "spec",
            (!graph.is_empty()).then_some(graph),
            None,
            lanes,
            emitted,
            offered,
            accepted,
            round_micros,
            kind,
            self.is_leader() && committed > 0,
        );
        if !self.is_leader() || committed == 0 {
            return;
        }
        self.mtp_costs
            .observe_spec(lanes, emitted, round_micros, kind);
        if !graph.is_empty() {
            self.measured_round_costs.observe_committed(
                graph,
                round_micros,
                emitted,
                offered,
                accepted,
                kind,
                lanes,
            );
        }
    }
}

impl Serving {
    /// Whether a staged successor still fits the lane's current legal ceiling.
    /// The frame is outcome-independent, but the budget/context ceiling is not:
    /// a successor staged for a longer remaining budget must not verify rows
    /// past the request's cap.
    pub(super) fn staged_spec_still_legal(&self, staged: &StagedSpecRound, lane: &Live) -> bool {
        let Some(sidecar) = lane.mtp.as_ref() else {
            return false;
        };
        let Some(length) = staged.lengths.first().copied().flatten() else {
            return false;
        };
        let ceiling =
            ember_core::mtp::lane_ceiling(&sidecar.lane, &sidecar.limits, &staged.plan.named.graph);
        length >= 1 && length <= ceiling.max(1)
    }

    /// Whether this boundary's plan names the round `staged` carries.
    ///
    /// The prepared plan is the authority when the boundary installed it. A
    /// boundary that took a fresh plan (a changed page set, a joiner's plan, a
    /// new wave tag) names its round in `spec_round`; the staged successor is
    /// still this boundary's round when that planned round equals the one the
    /// staged frame was built from, because the frame was built from the same
    /// post-commit lane state the fresh plan priced. Only a genuine difference
    /// is a fence.
    pub(crate) fn staged_boundary_of(
        &self,
        staged: &StagedSpecRound,
        lane: &Live,
    ) -> StagedBoundary {
        if self.staged_fence_reason(staged, lane).is_none() {
            StagedBoundary::Launch
        } else {
            StagedBoundary::Fence
        }
    }

    /// Why this boundary may not launch `staged`, or `None` when it may.
    ///
    /// The distinctions are the census's serial reasons: a page-row mismatch
    /// is the page-funding rule, a length past the lane ceiling is the budget
    /// rule, an outcome-dependent graph is its own read, and a reused
    /// slot/generation or another planned round is a plan change. Folding them
    /// into one `plan_changed` would lose exactly the causes the one-request
    /// work can relax.
    fn staged_fence_reason(&self, staged: &StagedSpecRound, lane: &Live) -> Option<QueueRefusal> {
        if !staged.covers(lane) {
            return Some(QueueRefusal::PlanChanged);
        }
        if !staged.page_row_fits(lane) {
            return Some(QueueRefusal::PooledPage);
        }
        if !self.staged_spec_still_legal(staged, lane) {
            return Some(QueueRefusal::LengthOverCeiling);
        }
        if !self.spec_frame_is_outcome_independent(&staged.graph)
            || staged.split.as_ref().is_some_and(|split| {
                !split
                    .verifiers
                    .iter()
                    .all(|v| self.spec_frame_is_outcome_independent(&v.name))
            })
        {
            return Some(QueueRefusal::OutcomeDependent);
        }
        if self.spec_prepared_step_used {
            return None;
        }
        match self.spec_round.as_ref() {
            Some(round) if round == &staged.plan => None,
            Some(round) if staged.split.is_some() => {
                let Some(catalog) = self.mtp_catalog.as_ref() else {
                    return Some(QueueRefusal::PlanChanged);
                };
                let Some(sidecar) = lane.mtp.as_ref() else {
                    return Some(QueueRefusal::PlanChanged);
                };
                match self.split_round_graphs(catalog, round) {
                    Some((proposal, _)) => {
                        let expected = Self::split_proposal_plan(
                            &proposal,
                            round,
                            std::slice::from_ref(sidecar),
                        );
                        if expected.named.name == staged.plan.named.name
                            && expected.lengths == staged.plan.lengths
                        {
                            None
                        } else {
                            Some(QueueRefusal::PlanChanged)
                        }
                    }
                    None => Some(QueueRefusal::PlanChanged),
                }
            }
            _ => Some(QueueRefusal::PlanChanged),
        }
    }

    /// [`Self::staged_boundary_of`] for the staged successor, if any.
    pub(crate) fn staged_boundary(&self, lane: &Live) -> StagedBoundary {
        match self.spec_staged.as_ref() {
            Some(staged) => self.staged_boundary_of(staged, lane),
            None => StagedBoundary::Fence,
        }
    }

    /// Take the successor when it is this boundary's round; otherwise fence it.
    ///
    /// This is the one place a boundary abandons a staged successor, so the
    /// gate and the pipeline cannot disagree about it. A fence enqueues the
    /// serving-stream wait and retains the host bytes; it never calls
    /// `cuEventSynchronize` on the staging event.
    pub(crate) fn take_staged_boundary(&mut self, lane: &Live) -> Result<Option<StagedSpecRound>> {
        // The fence reason describes this boundary's call only.
        self.spec_queue.staged_fence = None;
        let Some(staged) = self.spec_staged.take() else {
            return Ok(None);
        };
        let fence = self.staged_fence_reason(&staged, lane);
        let Some(fence) = fence else {
            return Ok(Some(staged));
        };
        self.spec_queue.staged_fence = Some(fence);
        if self.trace_batch {
            serve_out!(
                "[ batch ] spec fence staged {} lengths {:?} plan_round {} prepared_used={} slot {}",
                staged.graph,
                staged.lengths,
                self.spec_round
                    .as_ref()
                    .map_or("<none>", |round| round.named.name.as_str()),
                self.spec_prepared_step_used,
                lane.slot
            );
        }
        self.fence_staged_round(staged, "plan_changed")?;
        Ok(None)
    }
}

/// `EMBER_READ_ENQUEUE_SPIN` (`1`/`on`/`true`, off by default): before the
/// first read-ahead D2H, poll the round's end event on this thread instead of
/// letting the driver block the submission behind the graph (a small
/// PCIe op after a host sleep pays the wake). Read once per process.
fn read_enqueue_spin() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        switch_on(std::env::var("EMBER_READ_ENQUEUE_SPIN").ok().as_deref())
    });
    *ON
}

/// `1`, `on` or `true` (any case, trimmed) turns a switch on; anything else,
/// or no value, leaves it off.
fn switch_on(value: Option<&str>) -> bool {
    value.is_some_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true"
        )
    })
}

/// Spin until `end` retires, a shutdown is requested, a query fails, or the
/// serving stream bound passes. Every outcome falls through to the ordinary
/// enqueue and its watched sync, which own the error and stall reporting.
fn spin_until_retired(end: &DenseEvent) {
    let deadline = std::time::Instant::now() + super::stall::SERVING_STREAM_BOUND;
    while matches!(end.query(), Ok(false))
        && !crate::serve::shutdown::requested()
        && std::time::Instant::now() < deadline
    {
        std::hint::spin_loop();
    }
}

#[cfg(test)]
mod read_enqueue_spin_tests {
    use super::switch_on;

    #[test]
    fn the_read_enqueue_spin_is_on_only_when_asked() {
        for on in ["1", "on", "true", " TRUE ", "On"] {
            assert!(switch_on(Some(on)), "{on:?}");
        }
        for off in ["", "0", "off", "false", "yes", "2"] {
            assert!(!switch_on(Some(off)), "{off:?}");
        }
        assert!(!switch_on(None));
    }
}
