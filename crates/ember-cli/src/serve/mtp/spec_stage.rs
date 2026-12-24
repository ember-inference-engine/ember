//! Grouped speculative staging/launch: moved from `serve/mtp.rs` so the
//! executor-only ledger capture does not push that file past its size guard.
use super::split_stage::{
    drain_or_leak_staged_wave_upload, settle_staged_wave_upload, StagedWaveUpload,
};
use super::*;

/// Driver seam for [`run_fused_spec_wave`], implemented by production
/// [`Serving::stage_spec_wave`] and by deterministic CPU `#563` fault-injection
/// tests verifying that both direct `Frame` payloads and zero/packed buffers
/// stay alive across every error exit until `self.stream` drains.
trait FusedSpecWaveOps {
    type StagedUpload;
    type EngramTicket;
    type LaunchEvents;

    fn enqueue_wave_frame(&mut self) -> Result<Self::StagedUpload>;
    fn ensure_built(&mut self) -> Result<u64>;
    fn invalidate_resident(&mut self);
    fn drain_or_leak_staged_upload(&mut self, upload: Self::StagedUpload);
    fn arm_and_launch(
        &mut self,
        exec: u64,
    ) -> (Option<Self::LaunchEvents>, Result<Self::EngramTicket>);
    fn post_launch_overlap_and_reads(&mut self) -> (Result<()>, Result<()>, Result<()>, bool);
    fn sync_and_settle(
        &mut self,
        upload: Self::StagedUpload,
        ahead_ok: bool,
        host_return_shadow: bool,
    ) -> Result<()>;
}

/// Execute one fused speculative wave's H2D staging, graph build, launch,
/// readback enqueue, and stream settle while retaining every async H2D source
/// until a proven stream sync (`#563`).
fn run_fused_spec_wave<O: FusedSpecWaveOps>(ops: &mut O) -> Result<Option<O::LaunchEvents>> {
    let upload = ops.enqueue_wave_frame()?;
    let exec = match ops.ensure_built() {
        Ok(exec) => exec,
        Err(err) => {
            ops.invalidate_resident();
            ops.drain_or_leak_staged_upload(upload);
            return Err(err);
        }
    };
    let (launch_events, launched) = ops.arm_and_launch(exec);
    let _ticket = match launched {
        Ok(ticket) => ticket,
        Err(err) => {
            ops.invalidate_resident();
            ops.drain_or_leak_staged_upload(upload);
            return Err(err);
        }
    };
    let (handoff, successor, ahead, host_return_shadow) = ops.post_launch_overlap_and_reads();
    ops.sync_and_settle(upload, ahead.is_ok(), host_return_shadow)?;
    ahead?;
    handoff?;
    successor?;
    Ok(launch_events)
}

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
        slots: &[usize],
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
        let has_masked = plan
            .submitted
            .iter()
            .any(|&idx| group.get(idx).is_some_and(Live::needs_packed_mask));
        let (staged, report, packed, packed_epoch) = if has_masked {
            anyhow::ensure!(
                plan.named.graph.width == 1,
                "fused speculative graph {} cannot cover DSML-masked lanes",
                plan.named.name
            );
            let width_one_scratch = {
                let packed_masks = self
                    .packed_masks
                    .as_mut()
                    .context("DSML-masked width-1 wave requires attested packed masks")?;
                let mut scratch = packed_masks.take_width_one_scratch();
                if let Err(err) =
                    packed_masks.fill_width_one_masks(&plan.submitted, lanes, group, &mut scratch)
                {
                    packed_masks.put_width_one_scratch(scratch);
                    return Err(err);
                }
                scratch
            };
            let staged_res = if width_one_scratch.is_empty() {
                self.wave_frame(plan, lanes, group, execution_rows, seq)
            } else {
                width_one_scratch.with_slot_mask_slices(|words, slot_masks| {
                    self.wave_frame_with_slot_mask_rows(
                        plan,
                        lanes,
                        group,
                        execution_rows,
                        seq,
                        words,
                        slot_masks,
                    )
                })
            };
            if let Some(packed_masks) = self.packed_masks.as_mut() {
                packed_masks.put_width_one_scratch(width_one_scratch);
            }
            staged_res?
        } else {
            self.wave_frame(plan, lanes, group, execution_rows, seq)?
        };
        let completion_rows = crate::session::CompletionRows::submitted(&plan.submitted, slots);
        let feedback_confidence_rows = plan.named.graph.batch.max(1);
        let feedback_survival_rows = crate::session::feedback_row_bound_for_slots(slots);
        let builds_before = self.graph_builds;
        let engram_tokens = if self.engram_full() && self.engram_consumes(&plan.named.name) {
            plan.named.graph.packed
        } else {
            0
        };

        struct LiveFusedSpecWaveOps<'a> {
            serving: &'a mut Serving,
            plan: &'a crate::mtp_serve::RoundPlan,
            lanes: &'a [crate::mtp_serve::ServingLane],
            group: &'a mut [Live],
            staged: Option<ember_core::Frame>,
            packed: super::wave_upload::PackedSlot,
            packed_epoch: u64,
            report_frame: usize,
            completion_rows: crate::session::CompletionRows,
            feedback_confidence_rows: usize,
            feedback_survival_rows: usize,
            seq: i64,
            trace_step: i64,
            prepare_next: bool,
            want_feedback: bool,
            engram_tokens: usize,
            builds_before: u64,
            timed: bool,
            observe_timing: bool,
            t_round: Option<std::time::Instant>,
            t_launch: Option<std::time::Instant>,
            build_us: u64,
            stage_us: u64,
            launch_us: u64,
            gate_ns: u64,
            events_ok: bool,
        }

        impl FusedSpecWaveOps for LiveFusedSpecWaveOps<'_> {
            type StagedUpload = StagedWaveUpload<ember_core::Frame>;
            type EngramTicket = Option<crate::engram_delivery::EngramTicketGuard>;
            type LaunchEvents = (DenseEvent, DenseEvent);

            fn enqueue_wave_frame(&mut self) -> Result<Self::StagedUpload> {
                self.serving.acct(RoundSpan::H2d);
                // Stage the frame with asynchronous copies on the serving stream.
                // Both `Frame` (whose isolated `Some(data)` writes may be read
                // directly on the pageable fallback path) and any returned zero
                // buffers move into `StagedWaveUpload` so every error exit drains
                // `self.stream` or retains them under `#563`.
                let frame = self.staged.take().expect("fused wave frame consumed once");
                match self
                    .serving
                    .enqueue_wave_frame(&frame, self.packed, self.packed_epoch)
                {
                    Ok(zeros) => Ok(StagedWaveUpload::armed(frame, zeros)),
                    Err(err) => {
                        self.serving.wave_resident.invalidate();
                        let stream = self.serving.stream;
                        if drain_or_leak_staged_wave_upload(
                            StagedWaveUpload::armed(frame, Vec::new()),
                            shutdown::requested(),
                            || self.serving.s.cuda.stream_sync(stream).is_ok(),
                        ) {
                            self.serving.wave_upload.synced();
                        }
                        Err(err)
                    }
                }
            }

            fn ensure_built(&mut self) -> Result<u64> {
                self.serving.acct(RoundSpan::Build);
                let t_build = self.timed.then(std::time::Instant::now);
                let exec = self
                    .serving
                    .ensure_built(&self.plan.named.name, false, None, None)?;
                self.build_us = t_build.map_or(0u64, |t| t.elapsed().as_micros() as u64);
                self.serving.submission = self.seq;
                if self.serving.trace_batch {
                    serve_out!(
                        "[ batch ] spec step {} graph {} lanes {} submitted {:?} lengths {:?} slots {:?}",
                        self.trace_step,
                        self.plan.named.name,
                        self.plan.submitted.len(),
                        self.plan
                            .submitted
                            .iter()
                            .map(|&index| self.group[index].slot)
                            .collect::<Vec<_>>(),
                        self.plan.lengths,
                        self.group.iter().map(|lane| lane.slot).collect::<Vec<_>>()
                    );
                }
                self.stage_us = self.t_round.map_or(0u64, |t| {
                    u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX)
                });
                Ok(exec)
            }

            fn invalidate_resident(&mut self) {
                self.serving.wave_resident.invalidate();
            }

            fn drain_or_leak_staged_upload(&mut self, upload: Self::StagedUpload) {
                let stream = self.serving.stream;
                if drain_or_leak_staged_wave_upload(upload, shutdown::requested(), || {
                    self.serving.s.cuda.stream_sync(stream).is_ok()
                }) {
                    self.serving.wave_upload.synced();
                }
            }

            fn arm_and_launch(
                &mut self,
                exec: u64,
            ) -> (Option<Self::LaunchEvents>, Result<Self::EngramTicket>) {
                self.t_launch = self.observe_timing.then(std::time::Instant::now);
                self.serving.acct(RoundSpan::EngramArm);
                // The profile arms a pair around this launch only when a timeline or
                // the step log asked for one; the default boot passes `None` and
                // `Serving::launch` takes the plain driver call.
                let launch_events = self.serving.arm_spec_launch_events();
                let t_submit = self.timed.then(std::time::Instant::now);
                let launched = self.serving.launch_with_engram(
                    exec,
                    &self.plan.named.name,
                    self.seq,
                    self.engram_tokens,
                    self.engram_tokens,
                );
                self.serving.timeline_launch.set(None);
                self.launch_us = t_submit.map_or(0u64, |t| t.elapsed().as_micros() as u64);
                self.gate_ns = self.serving.timeline_gate_ns.get();
                self.events_ok = self.serving.timeline_events_ok.get();
                (launch_events, launched)
            }

            fn post_launch_overlap_and_reads(
                &mut self,
            ) -> (Result<()>, Result<()>, Result<()>, bool) {
                if crate::planner_ledger::enabled() {
                    let group_refs: Vec<&Live> = self.group.iter().collect();
                    let ledger_decision = executor_ledger::decision_for(Some(self.plan));
                    let _ = executor_ledger::launch(
                        "spec",
                        self.plan,
                        &self.plan.named.name,
                        self.seq,
                        None,
                        ledger_decision,
                        ledger_decision.map(|_| "primary"),
                        executor_ledger::group(),
                        u64::try_from(self.trace_step).ok(),
                        executor_ledger::next_round(),
                        &group_refs,
                        self.serving.graph_builds > self.builds_before,
                        self.build_us,
                        self.stage_us,
                        false,
                    );
                }
                // The idle window this round inherited: from the previous round's
                // observed end to this launch. It is read before the sync below moves
                // `spec_ready_at` to this round's own end.
                if let Some(t_round) = self.t_round {
                    let launched_at = std::time::Instant::now();
                    self.serving.spec_idle =
                        idle_window(self.serving.spec_ready_at, t_round, launched_at);
                } else {
                    self.serving.spec_idle = IdleWindow::default();
                }
                // The previous round's stream writes are rendered here, under the
                // device's compute, and handed to the publication thread in one send.
                // An error is held until the sync below, so no failure path returns a
                // page this launch can still write.
                let handoff = self.serving.hand_off_publications(self.group);
                self.serving.acct(RoundSpan::Successor);
                let successor = self.serving.prepare_wave_successor(
                    self.prepare_next,
                    self.group,
                    self.lanes,
                    self.plan,
                    &self.plan.named,
                );
                // #1080's first D2H submission on the serving stream waited for the
                // graph in the driver. Run the CPU window first, then queue the copies
                // on the readback stream behind an event recorded after the launch, so
                // their submission does not queue behind the graph; drain both streams
                // before propagating *any* post-launch error. A feedback frame in
                // mapped host memory (`proposal_confidence`) is not queued: a D2H copy
                // from registered host memory runs on this thread once the stream
                // drains, which held rank 0's enqueue until the graph ended. Its
                // reader reads the host VA after the waits below.
                self.serving.acct(RoundSpan::ReadEnqueue);
                let ahead = self.serving.enqueue_wave_reads_behind_bounded(
                    self.plan,
                    self.report_frame,
                    self.completion_rows,
                    self.want_feedback,
                    self.feedback_confidence_rows,
                    self.feedback_survival_rows,
                );
                // Overlap one bounded host-tier KV restore slice (CPU copy_and_hash +
                // async PCIe H2D DMA on `HostTransfer::write_stream`) behind the
                // running decode graph. Fenced unconditionally right after the sync
                // below so staging is always idle before returning.
                let host_return_shadow = self.serving.enqueue_host_return_shadow(
                    u64::try_from(self.trace_step.saturating_add(1)).unwrap_or(0),
                );
                (handoff, successor, ahead, host_return_shadow)
            }

            fn sync_and_settle(
                &mut self,
                upload: Self::StagedUpload,
                ahead_ok: bool,
                host_return_shadow: bool,
            ) -> Result<()> {
                self.serving.acct(RoundSpan::Sync);
                // The shape names the round the stall dump reports: the tokens each
                // staged (submitted) lane advances, and the frame this launch writes
                // with its first staged row.
                const INLINE_LANES: usize = 512;
                let mut widths_stack = [0i64; INLINE_LANES];
                let widths_heap: Vec<i64>;
                let wave_widths: &[i64] = if self.plan.submitted.len() <= INLINE_LANES {
                    for (dst, &index) in widths_stack.iter_mut().zip(&self.plan.submitted) {
                        *dst = i64::try_from(
                            self.plan.lengths.get(index).copied().flatten().unwrap_or(1),
                        )
                        .unwrap_or(i64::MAX);
                    }
                    &widths_stack[..self.plan.submitted.len()]
                } else {
                    widths_heap = self
                        .plan
                        .submitted
                        .iter()
                        .map(|&index| {
                            i64::try_from(
                                self.plan.lengths.get(index).copied().flatten().unwrap_or(1),
                            )
                            .unwrap_or(i64::MAX)
                        })
                        .collect();
                    &widths_heap
                };
                let wave_record = self
                    .plan
                    .submitted
                    .first()
                    .and_then(|&index| self.group.get(index))
                    .map(|lane| (self.report_frame, lane.slot));
                // When `enqueue_wave_reads_behind` succeeded on a distinct readback
                // stream with copies in flight (and `EMBER_CAPTURE` is not armed, since
                // `CaptureSink::after_sync` requires the serving stream), waiting on
                // `readback_stream` alone proves both the serving-stream launch (via
                // `cuStreamWaitEvent(readback, launched)`) and all D2H readbacks in one
                // `cuStreamSynchronize` + one watchdog arm/disarm instead of two.
                let single_stream = ahead_ok
                    && self.serving.readback_stream != self.serving.stream
                    && self.serving.s.capture.is_none();
                let t_sync = crate::serve::host_trace::armed().then(std::time::Instant::now);
                let waited = self.serving.wave_ahead.wait_behind(
                    single_stream,
                    || {
                        self.serving.sync_stream_watched(
                            "mtp spec wave",
                            super::stall::RoundShape::spec(wave_widths, wave_record),
                        )
                    },
                    || {
                        self.serving.sync_stream_watched_on(
                            if single_stream {
                                "mtp spec wave"
                            } else {
                                "mtp spec wave readback"
                            },
                            self.serving.readback_stream,
                            super::stall::RoundShape::spec(wave_widths, wave_record),
                        )
                    },
                );
                if let Some(t) = t_sync {
                    crate::serve::host_trace::note_sync(
                        u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX),
                    );
                }
                self.serving.acct_cut(RoundSpan::EngramFinish);
                self.serving.wave_ahead.passed(waited.is_ok());
                self.serving.spec_boundary_waits.serving_syncs = self
                    .serving
                    .spec_boundary_waits
                    .serving_syncs
                    .saturating_add(1);
                // The graph's last write retires at the sync's return: the readbacks,
                // the commit and every later boundary cost sit inside the next
                // round's `idle_us` (and C=1 queued transitions read `spec_ready_at`).
                self.serving.spec_ready_at = if self.observe_timing || self.lanes.len() == 1 {
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                if waited.is_err() {
                    self.serving.wave_resident.invalidate();
                    self.serving.wave_ahead.leak_if_inflight();
                    settle_staged_wave_upload(upload, false);
                } else {
                    settle_staged_wave_upload(upload, true);
                    self.serving.wave_upload.synced();
                    self.serving.wave_resident.commit_synced();
                }
                if host_return_shadow {
                    self.serving.finish_host_return_shadow();
                }
                self.serving.finish_engram_after(waited)?;
                Ok(())
            }
        }

        let mut ops = LiveFusedSpecWaveOps {
            serving: self,
            plan,
            lanes,
            group,
            staged: Some(staged),
            packed,
            packed_epoch,
            report_frame: report.frame,
            completion_rows,
            feedback_confidence_rows,
            feedback_survival_rows,
            seq,
            trace_step,
            prepare_next,
            want_feedback,
            engram_tokens,
            builds_before,
            timed,
            observe_timing,
            t_round,
            t_launch: None,
            build_us: 0,
            stage_us: 0,
            launch_us: 0,
            gate_ns: 0,
            events_ok: false,
        };
        let launch_events = run_fused_spec_wave(&mut ops)?;
        let build_us = ops.build_us;
        let stage_us = ops.stage_us;
        let launch_us = ops.launch_us;
        let gate_ns = ops.gate_ns;
        let events_ok = ops.events_ok;
        let sync_us = ops.t_launch.map_or(0u64, |t| {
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
                // This stage runs the fused wave only; a split round closes
                // its own timeline in `split_stage`.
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
        let (layout, frame) =
            self.read_staged_spec_wave(frame, completion_rows, plan, lanes, slots, table, pending)?;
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
    /// written for (#675 GPU, ember#603 c31281). The shared commit helper
    /// ([`crate::mtp_serve::RoundCosts::observe_committed`]) owns the one-lane
    /// steady gate, so this path cannot drift from the per-request loop.
    ///
    /// The sample lands in the leader's **live** table
    /// ([`Serving::measured_round_costs`]), never in the installed world table:
    /// the next step report carries it and the plan installs it on every rank.
    /// A launch decision that read this table directly would be rank-local
    /// (only rank 0 observes at all), which is the #739 identity mismatch.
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

#[cfg(test)]
mod spec_stage_tests {
    use super::*;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    };

    #[test]
    fn fused_spec_wave_error_exits_drain_or_retain_direct_frame_sources_without_zeros() {
        struct DropTrackedFrame {
            drops: Arc<AtomicUsize>,
            events: Arc<Mutex<Vec<String>>>,
        }

        impl Drop for DropTrackedFrame {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
                self.events.lock().unwrap().push("frame_drop".into());
            }
        }

        struct FrameOwnershipFusedOps {
            frame: Option<DropTrackedFrame>,
            events: Arc<Mutex<Vec<String>>>,
            fail_enqueue: bool,
            fail_build: bool,
            fail_launch: bool,
            fail_sync: bool,
            drain_ok: bool,
            shutdown: bool,
        }

        impl FusedSpecWaveOps for FrameOwnershipFusedOps {
            type StagedUpload = StagedWaveUpload<DropTrackedFrame>;
            type EngramTicket = ();
            type LaunchEvents = ();

            fn enqueue_wave_frame(&mut self) -> Result<Self::StagedUpload> {
                self.events
                    .lock()
                    .unwrap()
                    .push("enqueue_direct_frame".into());
                let frame = self.frame.take().expect("frame present");
                if self.fail_enqueue {
                    self.events
                        .lock()
                        .unwrap()
                        .push("invalidate_resident".into());
                    let events = Arc::clone(&self.events);
                    let drain_ok = self.drain_ok;
                    let _ = drain_or_leak_staged_wave_upload(
                        StagedWaveUpload::armed(frame, Vec::new()),
                        self.shutdown,
                        || {
                            events.lock().unwrap().push("enqueue_drain_sync".into());
                            drain_ok
                        },
                    );
                    anyhow::bail!("injected mid-enqueue direct copy failure");
                }
                // Empty `zeros`: models pageable direct-copy `Some(data)` writes
                // reading from `Frame` storage with no zero/coalesced buffers.
                Ok(StagedWaveUpload::armed(frame, Vec::new()))
            }

            fn ensure_built(&mut self) -> Result<u64> {
                self.events.lock().unwrap().push("ensure_built".into());
                if self.fail_build {
                    anyhow::bail!("injected fused build failure");
                }
                Ok(1)
            }

            fn invalidate_resident(&mut self) {
                self.events
                    .lock()
                    .unwrap()
                    .push("invalidate_resident".into());
            }

            fn drain_or_leak_staged_upload(&mut self, upload: Self::StagedUpload) {
                let events = Arc::clone(&self.events);
                let drain_ok = self.drain_ok;
                let _ = drain_or_leak_staged_wave_upload(upload, self.shutdown, || {
                    events.lock().unwrap().push("drain_sync".into());
                    drain_ok
                });
            }

            fn arm_and_launch(
                &mut self,
                _exec: u64,
            ) -> (Option<Self::LaunchEvents>, Result<Self::EngramTicket>) {
                self.events.lock().unwrap().push("launch".into());
                if self.fail_launch {
                    return (None, Err(anyhow::anyhow!("injected fused launch failure")));
                }
                (Some(()), Ok(()))
            }

            fn post_launch_overlap_and_reads(
                &mut self,
            ) -> (Result<()>, Result<()>, Result<()>, bool) {
                (Ok(()), Ok(()), Ok(()), false)
            }

            fn sync_and_settle(
                &mut self,
                upload: Self::StagedUpload,
                _ahead_ok: bool,
                _host_return_shadow: bool,
            ) -> Result<()> {
                self.events.lock().unwrap().push("wave_sync".into());
                let ok = !self.fail_sync;
                settle_staged_wave_upload(upload, ok);
                if !ok {
                    self.events.lock().unwrap().push("leak_wave_ahead".into());
                    anyhow::bail!("injected fused sync failure");
                }
                Ok(())
            }
        }

        let run = |fail_enqueue, fail_build, fail_launch, fail_sync, drain_ok, shutdown| {
            let drops = Arc::new(AtomicUsize::new(0));
            let events = Arc::new(Mutex::new(Vec::new()));
            let mut ops = FrameOwnershipFusedOps {
                frame: Some(DropTrackedFrame {
                    drops: Arc::clone(&drops),
                    events: Arc::clone(&events),
                }),
                events: Arc::clone(&events),
                fail_enqueue,
                fail_build,
                fail_launch,
                fail_sync,
                drain_ok,
                shutdown,
            };
            let res = run_fused_spec_wave(&mut ops);
            let log = events.lock().unwrap().clone();
            (res.is_ok(), drops.load(Ordering::SeqCst), log)
        };

        // 1. Mid-enqueue error with empty `zeros`: stream sync MUST precede drop
        //    when drain succeeds, and Frame MUST remain retained on failed/skipped drain.
        let (ok, drops, log) = run(true, false, false, false, true, false);
        assert!(!ok);
        assert_eq!(drops, 1);
        assert!(
            log.iter().position(|e| e == "enqueue_drain_sync").unwrap()
                < log.iter().position(|e| e == "frame_drop").unwrap(),
            "frame dropped before mid-enqueue drain: {log:?}"
        );
        for (drain_ok, shutdown) in [(false, false), (true, true)] {
            let (ok, drops, log) = run(true, false, false, false, drain_ok, shutdown);
            assert!(!ok);
            assert_eq!(
                drops, 0,
                "frame must stay retained on unproven mid-enqueue drain: {log:?}"
            );
        }

        // 2. Build and launch failures (e.g. DP-EP LaunchGate abort): stream sync
        //    MUST precede drop on healthy drain; unproven drain or shutdown retains Frame.
        for (fb, fl) in [(true, false), (false, true)] {
            let (ok, drops, log) = run(false, fb, fl, false, true, false);
            assert!(!ok);
            assert_eq!(drops, 1);
            assert!(
                log.iter().position(|e| e == "drain_sync").unwrap()
                    < log.iter().position(|e| e == "frame_drop").unwrap(),
                "frame dropped before error drain: {log:?}"
            );
            for (drain_ok, shutdown) in [(false, false), (true, true)] {
                let (ok, drops, log) = run(false, fb, fl, false, drain_ok, shutdown);
                assert!(!ok);
                assert_eq!(
                    drops, 0,
                    "frame must stay retained on unproven build/launch drain: {log:?}"
                );
            }
        }

        // 3. Failed final sync retains direct `Frame` payload (and leaks read-ahead).
        let (ok, drops, log) = run(false, false, false, true, true, false);
        assert!(!ok);
        assert_eq!(
            drops, 0,
            "frame must stay retained on failed wave sync: {log:?}"
        );
        assert!(log.iter().any(|e| e == "leak_wave_ahead"));

        // 4. Normal success drops `Frame` strictly after `wave_sync`.
        let (ok, drops, log) = run(false, false, false, false, true, false);
        assert!(ok);
        assert_eq!(drops, 1);
        assert!(
            log.iter().position(|e| e == "wave_sync").unwrap()
                < log.iter().position(|e| e == "frame_drop").unwrap(),
            "frame dropped before wave sync: {log:?}"
        );
    }
}
