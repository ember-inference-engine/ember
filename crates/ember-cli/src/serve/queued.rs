//! The next speculative launch, queued on the device behind the running one.
//!
//! The one-lane pipeline prepares round N+1 (board, frame, H2D, Engram arm)
//! while round N runs, then launched it only after N's sync, read and commit:
//! the device idled through that host window every round. Here N+1 is launched
//! as soon as it is prepared, so the device starts it the moment N ends.
//!
//! Two things make that legal.
//!
//! **A different executable.** launched the successor on the
//! `cuGraphExec` the device was still running, and that `cuGraphLaunch` took
//! one whole round to return. Boot instantiates every speculative graph a
//! second time (its *twin*), and a round queues only on an executable the
//! running round does not hold ([`exec_behind`]).
//!
//! **Nothing of N is read after N+1 can write it.** N+1 writes the other
//! completion frame and the other feedback frame; the one word both rounds
//! write, the lane's pending token, is copied to pinned host memory by a copy
//! the serving stream is ordered behind. N's completion is then read on the
//! readback stream while N+1 runs.
//!
//! A queued round is a device fact before N's outcome is known, so it is
//! committed only into a lane that N left open. Every other end of N (a stop
//! string, the stop id, a client that left, a refused row, an abort) waits
//! the queued round out and drops its record unread: the committed prefix is
//! N's. A rank that is stopping cannot wait and leaks the record instead.
//!
//! It is also a device fact before the next boundary's plan exists, and it
//! cannot be withdrawn: the graph advances the lane's device state. So a
//! boundary that finds one admits no join ([`Serving::queued_round_holds_joins`]):
//! the join waits for the next boundary, whose fallback board then prices the
//! lanes with nothing on the stream, as it does without a queue. A plan that
//! asks for that board while a round is queued is refused, not drained.
//!
//! The record owns host bytes that copies queued on the staging stream still
//! read. It is freed only after a wait proved those copies complete; a wait
//! that failed keeps the bytes.
use super::*;
use crate::rank_group::{StageIntent, StageWork};
use ember_core::completion::RecordLayout;
use std::collections::BTreeMap;

/// What the host reads back for one pipelined round.
pub(crate) struct SpecRoundRead {
    pub(crate) layout: RecordLayout,
    pub(crate) table: Vec<u8>,
    pub(crate) pending: i64,
    pub(crate) confidence: Option<Vec<Vec<f32>>>,
    pub(crate) survival: Option<Vec<Vec<f32>>>,
    pub(crate) read_us: u64,
}

/// The queued-launch state of one rank.
#[derive(Default)]
pub(crate) struct QueuedSpec {
    /// The round launched behind the one in flight, until the step that makes
    /// it the round in flight. At most one exists.
    pub(crate) round: Option<StagedSpecRound>,
    /// `round` was waited out because its lane ended. The record is kept only
    /// so this rank still enters the step its peers commit the round in.
    pub(crate) drained: bool,
    /// The second executable of each speculative graph, by graph name.
    pub(crate) twins: BTreeMap<String, u64>,
    /// Boot built a twin for every graph of the speculative ladder.
    pub(crate) twins_complete: bool,
    /// Recorded on the readback stream after the pending-word copy; the
    /// serving stream waits on it before the queued launch.
    copied_event: Option<u64>,
    /// Where that copy lands: the running round's pending word, taken before
    /// the queued round can overwrite it.
    pending_word: Option<ember_cuda::Pinned>,
    /// Rounds launched behind a running one since boot.
    pub(crate) launches: u64,
    /// The last refusal traced, so `EMBER_TRACE_BATCH` prints a change once.
    last_refusal: Option<&'static str>,
    /// A CPU replay has no device: the reads a test scripts, in round order.
    #[cfg(test)]
    pub(crate) test_reads: std::collections::VecDeque<SpecRoundRead>,
}

/// What the pinned pending word holds before its copy lands. No sampler
/// writes it: a token id is non-negative and the staged sentinel is -1.
pub(crate) const PENDING_UNLANDED: i64 = i64::MIN;

/// The executable a round may launch on behind `running`: its graph's primary
/// unless that is the one running, then the twin. `None` when only the running
/// executable exists, which is the launch that waits a whole round.
pub(crate) fn exec_behind(running: u64, primary: u64, twin: Option<u64>) -> Option<u64> {
    if running != primary {
        Some(primary)
    } else {
        twin
    }
}

impl Serving {
    /// Whether a launch the next decode step must consume is already on the
    /// serving stream: a prefetched dense step or a queued speculative round.
    pub(crate) fn step_prefetched(&self) -> bool {
        self.dense_inflight.is_some() || self.spec_queue.round.is_some()
    }

    /// Whether this boundary must admit no join: a round is queued for a lane
    /// that is still live. The round was priced for that lane alone and is
    /// already launched, so the board a join asks for could only be overridden
    /// by it. With no live lane the round is dropped unread and nothing holds.
    pub(crate) fn queued_round_holds_joins(&self, lives: usize) -> bool {
        lives > 0 && self.spec_queue.round.is_some()
    }

    /// Whether the host fetches this package's Engram rows after each round
    /// ([`Self::mtp_fetch_ple`]). Those rows are named by the mailbox the
    /// previous round writes, so the next launch cannot precede that read.
    fn host_serves_ple(&self) -> bool {
        self.ple.is_some()
            && ["ple_hashes", "ple_weights", "ple_scales"]
                .iter()
                .all(|name| crate::session::buffer_va(&self.s, name).is_some())
    }

    /// Why this rank cannot launch a successor behind the round in flight, or
    /// `None` when it can. Rank-local: the decision is [`Self::queue_vote`]'s.
    pub(crate) fn queue_refusal(&self, lane: &Live) -> Option<&'static str> {
        if lane.done || lane.stopped || lane.gone || lane.mtp.is_none() {
            return Some("the lane ended");
        }
        if self.admission_join_active || !self.prepared_joins.is_empty() {
            return Some("a joining lane needs the boundary's plan");
        }
        if self.host_serves_ple() {
            return Some("the host serves this package's Engram rows after each round");
        }
        if !self.spec_queue.twins_complete {
            return Some("this boot did not build every speculative twin");
        }
        if self.spec_next_step.is_none() {
            return Some("no next boundary step was announced");
        }
        if self.gathers_repeat_logits() {
            return Some("the repeat receipt reads the round's snapshot after its commit");
        }
        if shutdown::requested() {
            return Some("the rank is stopping");
        }
        None
    }

    /// Agree with every rank whether a successor is launched behind `round`.
    ///
    /// One rank alone decides nothing: a rank that queued while a peer did not
    /// would wait in the launch gate for a launch the peer never makes. A
    /// single rank (or no world) decides for itself.
    fn queue_vote(&self, round: &StagedSpecRound, trace_step: i64, can: bool) -> Result<bool> {
        let Some(world) = self.rank_world().filter(|world| world.degree() > 1) else {
            return Ok(can);
        };
        let rows = round
            .slots
            .iter()
            .zip(&round.generations)
            .map(|(&slot, &generation)| (i64::try_from(slot).unwrap_or(i64::MAX), generation))
            .collect();
        let work = if can {
            StageWork::Single {
                plan: round.plan.clone(),
                pipeline: true,
            }
        } else {
            StageWork::Unavailable
        };
        let intent = StageIntent {
            wave: self.generation,
            step: trace_step,
            ordinal: self.next_gate_ordinal(),
            rows,
            dense_fingerprint: self
                .launch_fingerprint
                .unwrap_or_else(BatchFingerprint::unshaped),
            work,
        };
        world.agree_queued_launch(self.rank, intent)
    }

    /// Whether `successor` may be launched behind `inflight` for `lane`.
    ///
    /// Every input is the same on every rank: the boot's twins, the two
    /// records the world's plans produced, and the lane's committed state.
    pub(crate) fn queued_launch_legal(
        &self,
        lane: &Live,
        inflight: &StagedSpecRound,
        successor: &StagedSpecRound,
    ) -> bool {
        let Some(sidecar) = lane.mtp.as_ref() else {
            return false;
        };
        let twin = self.spec_queue.twins.get(&successor.graph).copied();
        if exec_behind(inflight.exec, successor.exec, twin).is_none() {
            return false;
        }
        // The running round's rows are read while the successor runs, so the
        // successor must write the other frame.
        if successor.frame == inflight.frame {
            return false;
        }
        let (Some(reserved), Some(length)) = (
            inflight.lengths.first().copied().flatten(),
            successor.lengths.first().copied().flatten(),
        ) else {
            return false;
        };
        // The budget and the context tail are ends the host can rule out
        // before it queues: the successor must fit what the running round's
        // widest outcome leaves.
        let ceiling = ember_core::mtp::lane_ceiling_after(
            &sidecar.lane,
            &sidecar.limits,
            &successor.plan.named.graph,
            reserved,
        );
        (1..=ceiling).contains(&length)
    }

    /// Launch `successor` behind the round in flight.
    ///
    /// The running round's pending word is copied first, on the readback
    /// stream behind that round's consumer event, and the serving stream waits
    /// for the copy: the successor is the only other writer of the word.
    ///
    /// The successor's host frames are already the source of copies queued on
    /// the staging stream, so the rank owns the record before the first call
    /// that can fail. An error leaves it in `spec_queue.round` with `queued`
    /// unset, for [`Self::fence_queued_spec`] to prove complete.
    pub(crate) fn launch_queued_round(
        &mut self,
        successor: StagedSpecRound,
        lane: &Live,
    ) -> Result<()> {
        assert!(
            self.spec_inflight && self.spec_queue.round.is_none(),
            "a round queues only behind a running one"
        );
        let held = self.spec_queue.round.insert(successor);
        let running = self
            .spec_inflight_round
            .as_ref()
            .map(|round| round.exec)
            .ok_or_else(|| anyhow::anyhow!("the in-flight round lost its staged record"))?;
        let twin = self.spec_queue.twins.get(&held.graph).copied();
        let Some(exec) = exec_behind(running, held.exec, twin) else {
            anyhow::bail!("{} has no executable free to queue on", held.graph);
        };
        held.exec = exec;
        if self.s.session.is_some() {
            let (Some(copied), Some(word)) = (
                self.spec_queue.copied_event,
                self.spec_queue.pending_word.as_mut(),
            ) else {
                anyhow::bail!("a queued launch needs the boot's pending-word copy");
            };
            // A package with no pending row reads as -1, like `read_pending`.
            // A copied word starts as `PENDING_UNLANDED`, so a read that
            // finds it there knows the copy's data has not landed yet.
            let address = crate::session::pending_word_address(&self.s, lane.slot);
            let staged = if address.is_some() {
                PENDING_UNLANDED
            } else {
                -1
            };
            word.as_mut_slice().copy_from_slice(&staged.to_le_bytes());
            let consumer = self
                .spec_consumer_event
                .ok_or_else(|| anyhow::anyhow!("the running round recorded no consumer event"))?;
            let readback = self.readback_stream;
            self.s.cuda.stream_wait_event(readback, consumer)?;
            if let Some(at) = address {
                self.s
                    .cuda
                    .copy_dtoh_async(readback, word.as_mut_slice(), at)?;
            }
            self.s.cuda.event_record(copied, readback)?;
            self.s.cuda.stream_wait_event(self.stream, copied)?;
        }
        let Some(mut successor) = self.spec_queue.round.take() else {
            anyhow::bail!("the queued round lost its record");
        };
        let submitted = self.submit_spec_round(&mut successor);
        successor.queued = submitted.is_ok();
        self.spec_queue.round = Some(successor);
        submitted?;
        self.spec_queue.launches = self.spec_queue.launches.saturating_add(1);
        Ok(())
    }

    /// Decide and launch the successor of the round in flight, then settle
    /// that round.
    ///
    /// The successor is prepared exactly as before; what is new is that it is
    /// launched now, behind the running round, when every rank can and the
    /// round is legal ([`Self::queued_launch_legal`]). Otherwise it stays
    /// staged for the next step's launch. A step that entered with a queued
    /// round (`queued_step`) prepares a successor only on a yes vote: a rank
    /// whose lane ended takes no part in the board, so no rank may wait there.
    pub(super) fn finish_spec_round(
        &mut self,
        lane: Live,
        live: &mut Vec<Live>,
        catalog: Option<&crate::mtp_serve::SpeculativeCatalog>,
        trace_step: i64,
        queued_step: bool,
    ) -> Result<Vec<Live>> {
        let refusal = self.queue_refusal(&lane);
        self.trace_queue_refusal(refusal);
        let voted = match self.spec_inflight_round.as_ref() {
            Some(inflight) => self.queue_vote(inflight, trace_step, refusal.is_none()),
            None => Err(anyhow::anyhow!(
                "the in-flight round lost its staged record"
            )),
        };
        // The successor's plan/frame/Engram are prepared now, while this
        // round is on the device. The board rendezvous is the world's; the
        // frame's copies wait on this launch's completion event, so they
        // can overlap the post-sync readback without racing the graph.
        let queued = voted.and_then(|agreed| {
            let successor = if agreed || !queued_step {
                let catalog = catalog.ok_or_else(|| {
                    anyhow::anyhow!("a speculative lane reached the batch without a catalog")
                })?;
                self.prepare_spec_successor(&lane, catalog)?
            } else {
                None
            };
            let legal = agreed
                && match (self.spec_inflight_round.as_ref(), successor.as_ref()) {
                    (Some(inflight), Some(successor)) => {
                        self.queued_launch_legal(&lane, inflight, successor)
                    }
                    _ => false,
                };
            match successor {
                Some(successor) if legal => {
                    self.launch_queued_round(successor, &lane)?;
                    Ok(true)
                }
                successor => {
                    self.spec_staged = successor;
                    Ok(false)
                }
            }
        });
        let behind = match queued {
            Ok(behind) => behind,
            Err(error) => {
                // The vote, the board or the queued launch failed after a
                // launch; drain that launch before returning so its Engram
                // ticket and staged sources retire. A queued launch that
                // failed left its record held: it is fenced here with the
                // round it was to follow, and neither is freed unproven.
                if !self.fence_queued_spec() {
                    let _ = self.sync_serving_stream();
                    let _ = self.finish_engram_after(Ok(()));
                    self.spec_inflight = false;
                    self.spec_inflight_round = None;
                    self.spec_staged = None;
                }
                return Err(error);
            }
        };
        self.settle_spec_round(lane, live, trace_step, behind)
    }

    /// Print the reason this rank stopped (or resumed) queueing, once per
    /// change, under `EMBER_TRACE_BATCH`.
    fn trace_queue_refusal(&mut self, refusal: Option<&'static str>) {
        if refusal == self.spec_queue.last_refusal {
            return;
        }
        self.spec_queue.last_refusal = refusal;
        if std::env::var("EMBER_TRACE_BATCH").is_ok() {
            match refusal {
                Some(reason) => serve_out!("[ batch ] spec queue refused reason={reason}"),
                None => serve_out!("[ batch ] spec queue open"),
            }
        }
    }

    /// Wait for the round in flight. With a successor launched `behind` it,
    /// the wait is the round's completion-table copy on the readback stream,
    /// which is ordered behind the round and not behind its successor; the
    /// copied table is returned. Otherwise the serving stream is waited on and
    /// the caller reads the table.
    pub(super) fn wait_spec_round(
        &mut self,
        behind: bool,
    ) -> Result<Option<(RecordLayout, Vec<u8>)>> {
        if !behind || self.s.session.is_none() {
            return self.sync_serving_stream().map(|()| None);
        }
        let copied = self
            .spec_queue
            .copied_event
            .ok_or_else(|| anyhow::anyhow!("a queued launch recorded no pending-word copy"))?;
        crate::session::read_completion_table_async(&self.s, self.readback_stream, copied).map(Some)
    }

    /// Read what the round that just ended wrote. `table` is the copy
    /// [`Self::wait_spec_round`] took when a successor is already running:
    /// the pending word then comes from the pinned copy made before that
    /// successor, and the feedback rows are read on the readback stream.
    ///
    /// `generation` and `after` are the lane's request generation and last
    /// committed sequence. A copy whose row is not a later publication for
    /// that generation, or whose pinned pending word has not landed, is copied
    /// again ([`crate::session::settle_read`]) before the commit refuses it.
    pub(super) fn read_spec_round(
        &mut self,
        inflight: &StagedSpecRound,
        slot: i64,
        table: Option<(RecordLayout, Vec<u8>)>,
        generation: i64,
        after: Option<i64>,
    ) -> Result<SpecRoundRead> {
        let t_read = std::time::Instant::now();
        let behind = table.is_some();
        let side = behind.then_some(self.readback_stream);
        let first = self.copy_spec_round(slot, table)?;
        let row = usize::try_from(slot).unwrap_or(usize::MAX);
        let stale = |read: &SpecRoundRead| {
            usize::from(
                read.pending == PENDING_UNLANDED
                    || !crate::session::round_row_follows(
                        &read.table,
                        &read.layout,
                        inflight.frame,
                        row,
                        generation,
                        after,
                    ),
            )
        };
        let mut read = crate::session::settle_read("spec-round", first, stale, || {
            let table = if behind {
                self.wait_spec_round(true)?
            } else {
                None
            };
            self.copy_spec_round(slot, table)
        })?;
        if read.pending == PENDING_UNLANDED {
            read.pending = -1;
        }
        #[cfg(test)]
        if self.s.session.is_none() {
            return Ok(read);
        }
        read.read_us = super::mtp::micros(t_read);
        read.confidence = if inflight.plan.named.device_prefix && self.mtp_confidence {
            self.spec_boundary_waits.readbacks =
                self.spec_boundary_waits.readbacks.saturating_add(1);
            crate::session::read_proposal_confidence_rows(
                &self.s,
                inflight.frame,
                inflight.plan.named.graph.drafts,
                side,
            )
            .ok()
        } else {
            None
        };
        read.survival = if inflight.plan.named.graph.width > 1 {
            self.spec_boundary_waits.readbacks =
                self.spec_boundary_waits.readbacks.saturating_add(1);
            crate::session::read_speculative_survival_rows(&self.s, inflight.frame, side).ok()
        } else {
            None
        };
        Ok(read)
    }

    /// One copy of the round's completion table and pending word, without the
    /// feedback rows. `table` is a copy the readback stream already took; the
    /// pending word is then the pinned one. A CPU replay pops its scripted
    /// reads here, one per copy.
    fn copy_spec_round(
        &mut self,
        slot: i64,
        table: Option<(RecordLayout, Vec<u8>)>,
    ) -> Result<SpecRoundRead> {
        #[cfg(test)]
        if self.s.session.is_none() {
            return self.spec_queue.test_reads.pop_front().ok_or_else(|| {
                anyhow::anyhow!("a CPU replay scripted no completion for this round")
            });
        }
        self.spec_boundary_waits.readbacks = self.spec_boundary_waits.readbacks.saturating_add(1);
        let (layout, table, pending) = match table {
            Some((layout, table)) => {
                let word =
                    self.spec_queue.pending_word.as_ref().ok_or_else(|| {
                        anyhow::anyhow!("a queued launch left no pending-word copy")
                    })?;
                let mut raw = [0u8; 8];
                raw.copy_from_slice(word.as_slice());
                (layout, table, i64::from_le_bytes(raw))
            }
            None => {
                let (layout, _frame_index, table) = crate::session::read_completion_table(&self.s)?;
                self.spec_boundary_waits.readbacks =
                    self.spec_boundary_waits.readbacks.saturating_add(1);
                (layout, table, crate::session::read_pending(&self.s, slot))
            }
        };
        Ok(SpecRoundRead {
            layout,
            table,
            pending,
            confidence: None,
            survival: None,
            read_us: 0,
        })
    }

    /// The lane ended at the round just committed: nothing launches after it.
    /// The staged successor is fenced, and a round already queued behind it
    /// is waited out here, before the lane is answered or its pages go. Its
    /// completion is never read and its record is never committed.
    pub(super) fn end_spec_pipeline(&mut self) -> Result<()> {
        self.abandon_prepared_successor();
        self.spec_post_sync_tail.finish_without_successor()?;
        if self.spec_queue.round.is_some() && !self.spec_queue.drained {
            let waited = self.sync_serving_stream();
            self.finish_engram_after(waited)?;
            self.spec_queue.drained = true;
        }
        Ok(())
    }

    /// Drop the queued round unread. The device is waited on first unless the
    /// lane's end already did; a stop, which cannot wait, leaks the record
    /// like every other launch a stop leaves unproven.
    pub(crate) fn discard_queued_round(&mut self) {
        let Some(round) = self.spec_queue.round.take() else {
            return;
        };
        let drained = std::mem::take(&mut self.spec_queue.drained);
        if drained {
            return;
        }
        if shutdown::requested() {
            std::mem::forget(round);
            return;
        }
        let waited = self.sync_serving_stream();
        if let Err(error) = self.finish_engram_after(waited) {
            serve_err!("[  warn  ] could not drain a queued speculative launch: {error:#}");
            self.context_dead = true;
            std::mem::forget(round);
        }
    }

    /// The decode step of a boundary that found a round already queued: that
    /// round is the lane's next round, so it becomes the round in flight and
    /// is settled like any other. A lane the previous round ended drops it
    /// instead and still answers the step's vote, so its peers do not wait.
    pub(super) fn decode_queued_step(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
    ) -> Result<Vec<Live>> {
        self.spec_boundary_waits = SpecBoundaryWaits::default();
        self.reap_fenced_specs();
        self.spec_round = None;
        let lane = live
            .pop()
            .ok_or_else(|| anyhow::anyhow!("the queued round lost its lane"))?;
        let open = !lane.done && !lane.stopped && !lane.gone;
        let covered = self
            .spec_queue
            .round
            .as_ref()
            .is_some_and(|round| round.covers(&lane));
        if !open || !covered {
            let vote = match self.spec_queue.round.as_ref() {
                Some(round) => self.queue_vote(round, trace_step, false),
                None => Ok(false),
            };
            self.discard_queued_round();
            vote?;
            return Ok(vec![lane]);
        }
        let Some(mut queued) = self.spec_queue.round.take() else {
            anyhow::bail!("the queued round lost its record");
        };
        // This step commits a speculative round, so the round line names that
        // arm. A dropped round above commits nothing and keeps the default.
        if let Some(trace) = self.round_trace.as_mut() {
            trace.mark_spec();
        }
        let catalog = self.mtp_catalog.clone();
        // The queued launch was the previous round's one successor launch.
        if self.spec_post_sync_tail.has_read() {
            self.spec_post_sync_tail.launch()?;
            self.spec_post_sync_tail.reset()?;
        }
        self.spec_post_sync_launches = self.spec_post_sync_launches.saturating_add(1);
        // The device started this round when the previous one ended, so its
        // served span starts there and the host window before it is zero.
        queued.launched_at = self.spec_ready_at.unwrap_or(queued.launched_at);
        self.spec_idle = IdleWindow {
            idle_us: Some(0),
            pre_us: 0,
            arm_us: 0,
        };
        self.spec_inflight = true;
        self.spec_inflight_round = Some(queued);
        self.finish_spec_round(lane, live, catalog.as_ref(), trace_step, true)
    }

    /// The speculative half of [`Self::fence_all_inflight`]: a failed step
    /// after a queued launch leaves two launched rounds. Wait both streams,
    /// clear both Engram tickets and drop both records before the abort
    /// releases a lane's pages. Returns whether a queued round was fenced.
    ///
    /// The two waits prove a launched round's copies: the serving stream ran
    /// behind its upload event. A record whose launch failed (`queued` unset)
    /// is not behind either stream, so it takes the staged fence, which keeps
    /// the bytes until the upload event itself is proved.
    pub(crate) fn fence_queued_spec(&mut self) -> bool {
        let Some(queued) = self.spec_queue.round.take() else {
            return false;
        };
        let running = self.spec_inflight_round.take();
        self.spec_inflight = false;
        self.spec_queue.drained = false;
        let proven = !shutdown::requested()
            && match self.sync_serving_stream().and_then(|()| {
                if self.s.session.is_some() {
                    self.s.cuda.stream_sync(self.readback_stream)
                } else {
                    Ok(())
                }
            }) {
                Ok(()) => true,
                Err(error) => {
                    serve_err!("[  warn  ] could not drain a queued speculative launch: {error:#}");
                    self.context_dead = true;
                    false
                }
            };
        self.abort_engram();
        if !proven {
            // No proof the device is done with the frames: keep the bytes.
            std::mem::forget(queued);
            std::mem::forget(running);
        } else if !queued.queued {
            if let Err(error) = self.fence_staged_round(queued) {
                serve_err!("[  warn  ] could not fence an unlaunched queued round: {error:#}");
            }
        }
        true
    }

    /// The queued round's share of `Drop`: at a stop the record and the
    /// pinned word are leaked with every other unproven owner; otherwise both
    /// streams are waited on before the bytes are freed, and a wait that
    /// failed leaks them the same way.
    pub(super) fn release_queued_at_drop(&mut self, stopping: bool) {
        let Some(round) = self.spec_queue.round.take() else {
            if stopping {
                std::mem::forget(self.spec_queue.pending_word.take());
            }
            return;
        };
        let proven = !stopping
            && (self.s.session.is_none()
                || (self.s.cuda.stream_sync(self.stream).is_ok()
                    && self.s.cuda.stream_sync(self.readback_stream).is_ok()));
        if !proven {
            std::mem::forget(round);
            std::mem::forget(self.spec_queue.pending_word.take());
        }
    }

    /// Instantiate every speculative graph a second time, so a round can be
    /// launched while its graph's other executable is still running.
    ///
    /// All or nothing: a boot that cannot hold every twin inside the
    /// allocator margin keeps none and launches one round at a time. The fit
    /// gates are the speculative ladder's. A deterministic or pooled boot never
    /// runs the one-lane pipeline and builds none.
    pub(crate) fn preinstantiate_speculative_twins(&mut self) {
        let graphs = self.speculative_ladder();
        if graphs.is_empty() || self.deterministic || self.kv_pool.is_some() {
            serve_out!(
                "[    OK    ] Speculative twins.  no one-lane pipeline on this boot; one launch \
                 per round"
            );
            return;
        }
        self.resolve_ple();
        if self.host_serves_ple() {
            serve_out!(
                "[    OK    ] Speculative twins.  the host serves this package's Engram rows \
                 after each round; one launch per round"
            );
            return;
        }
        let started = std::time::Instant::now();
        let mut execs: Vec<u64> = Vec::new();
        let (free_before, free_after) = match self.build_speculative_twins(&graphs, &mut execs) {
            Ok(free) => free,
            Err(error) => {
                for &exec in &execs {
                    if let Err(destroy) = self.s.cuda.graph_exec_destroy(exec) {
                        serve_err!(
                            "[  warn  ] Speculative twins.  could not release a twin: \
                             {destroy:#}"
                        );
                    }
                }
                self.spec_queue.pending_word = None;
                serve_err!(
                    "[  warn  ] Speculative twins.  {error:#}; released {} twin(s), one launch \
                     per round",
                    execs.len()
                );
                return;
            }
        };
        self.spec_queue.twins = graphs.into_iter().zip(execs).collect();
        self.spec_queue.twins_complete = true;
        serve_out!(
            "[    OK    ] Speculative twins.  {} graph(s) in {:.1}s; {:.1} MiB resident (free \
             {:.2} -> {:.2} GiB)",
            self.spec_queue.twins.len(),
            started.elapsed().as_secs_f32(),
            free_before.saturating_sub(free_after) as f64 / (1024.0 * 1024.0),
            free_before as f64 / (1024.0 * 1024.0 * 1024.0),
            free_after as f64 / (1024.0 * 1024.0 * 1024.0),
        );
    }

    /// Build one twin per graph into `execs` (the caller releases them on an
    /// error) and the queued launch's copy event and pinned word. Returns the
    /// device's free bytes before and after.
    fn build_speculative_twins(
        &mut self,
        graphs: &[String],
        execs: &mut Vec<u64>,
    ) -> Result<(u64, u64)> {
        let margin = crate::session::PLANE_FREE_MARGIN;
        let free_before = self.s.cuda.mem_info()?.0;
        let mut free_after = free_before;
        let mut per_graph = crate::decode_ladder::FIRST_GRAPH_FLOOR;
        for (index, name) in graphs.iter().enumerate() {
            if !self.built.contains_key(&self.speculative_launch_key(name)) {
                anyhow::bail!("{name} has no pre-instantiated executable to pair");
            }
            let free = self.s.cuda.mem_info()?.0;
            crate::decode_ladder::fits(free, margin, per_graph, index + 1, graphs.len() - index)
                .map_err(|refusal| anyhow::anyhow!("{}", refusal.reason(margin)))?;
            let exec = build_graphs(&mut self.s, &[name.as_str()], self.namespace)?
                .get(name)
                .copied()
                .ok_or_else(|| anyhow::anyhow!("graph {name} was not instantiated"))?;
            execs.push(exec);
            free_after = self.s.cuda.mem_info()?.0;
            crate::decode_ladder::fits_after(free_after, margin, index + 1)
                .map_err(|refusal| anyhow::anyhow!("{}", refusal.reason(margin)))?;
            per_graph = crate::decode_ladder::per_graph(
                free_before.saturating_sub(free_after),
                execs.len(),
            );
        }
        self.spec_queue.copied_event = Some(self.s.cuda.event_create_disable_timing()?);
        self.spec_queue.pending_word = Some(ember_cuda::Pinned::new(8)?);
        Ok((free_before, free_after))
    }
}
