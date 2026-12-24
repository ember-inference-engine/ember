//! The next speculative launch, queued on the device behind the running one.
//!
//! The one-lane pipeline prepares round N+1 (board, frame, H2D, Engram arm)
//! while round N runs, then launched it only after N's sync, read and commit:
//! the device idled through that host window every round. Here N+1 is launched
//! as soon as it is prepared, so the device starts it the moment N ends.
//!
//! Two things make that legal.
//!
//! **A different executable.** #613 launched the successor on the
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
use crate::session::PENDING_UNLANDED;
use ember_core::completion::RecordLayout;
use std::collections::BTreeMap;

/// Upper bound on recycled C=1 completion-table buffers retained per rank
/// thread (ABI-4 DSV41 is 24 KiB; ABI-6 max-lane tables stay <= 144 KiB).
const MAX_RECYCLED_SPEC_TABLE_BYTES: usize = 512 * 1024;

std::thread_local! {
    static SPEC_TABLE_RECYCLE: std::cell::RefCell<Vec<u8>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[inline]
fn take_recycled_spec_table() -> Vec<u8> {
    SPEC_TABLE_RECYCLE.with(|slot| std::mem::take(&mut *slot.borrow_mut()))
}

#[inline]
fn return_recycled_spec_table(mut buf: Vec<u8>) {
    if buf.capacity() == 0 || buf.capacity() > MAX_RECYCLED_SPEC_TABLE_BYTES {
        return;
    }
    let _ = SPEC_TABLE_RECYCLE.try_with(|slot| {
        if let Ok(mut cached) = slot.try_borrow_mut() {
            if cached.is_empty() || cached.capacity() < buf.capacity() {
                *cached = std::mem::take(&mut buf);
            }
        }
    });
}

/// Owned C=1 completion-table buffer that returns its backing `Vec<u8>` to the
/// rank thread's 1-slot TLS cache on drop. Wrapping only the table field (not
/// `SpecRoundRead` itself) preserves partial moves of `confidence`/`survival`
/// while eliminating per-round 24–144 KiB heap allocations and sibling-frame
/// zeroing across steady C=1 rounds.
#[derive(Debug, Default)]
pub(crate) struct RecycledSpecTable(Vec<u8>);

impl RecycledSpecTable {
    #[inline]
    pub(crate) fn take_or_new() -> Self {
        Self(take_recycled_spec_table())
    }

    #[inline]
    pub(crate) fn as_vec_mut(&mut self) -> &mut Vec<u8> {
        &mut self.0
    }
}

impl Clone for RecycledSpecTable {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl From<Vec<u8>> for RecycledSpecTable {
    #[inline]
    fn from(buf: Vec<u8>) -> Self {
        Self(buf)
    }
}

impl std::ops::Deref for RecycledSpecTable {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        &self.0
    }
}

impl std::ops::DerefMut for RecycledSpecTable {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
}

impl Drop for RecycledSpecTable {
    fn drop(&mut self) {
        return_recycled_spec_table(std::mem::take(&mut self.0));
    }
}

/// What the host reads back for one pipelined round.
pub(crate) struct SpecRoundRead {
    pub(crate) layout: RecordLayout,
    pub(crate) table: RecycledSpecTable,
    pub(crate) pending: i64,
    pub(crate) confidence: Option<crate::session::FeedbackMatrix>,
    pub(crate) survival: Option<crate::session::FeedbackMatrix>,
    pub(crate) read_us: u64,
}

/// The round a queued-launch wait is draining, in the stall dump's form: each
/// planned lane's reserved width and the completion row the launch writes.
fn queued_round_shape(round: Option<&StagedSpecRound>) -> super::stall::RoundShape {
    let Some(round) = round else {
        return super::stall::RoundShape::default();
    };
    let record = round.slots.first().map(|&slot| (round.frame, slot as i64));
    const INLINE_WIDTHS: usize = 32;
    let lengths = &round.plan.lengths;
    if lengths.len() <= INLINE_WIDTHS {
        let mut widths = [0i64; INLINE_WIDTHS];
        for (dst, len) in widths.iter_mut().zip(lengths.iter()) {
            *dst = len.map_or(0, |len| i64::try_from(len).unwrap_or(i64::MAX));
        }
        return super::stall::RoundShape::spec(&widths[..lengths.len()], record);
    }
    let widths: Vec<i64> = lengths
        .iter()
        .map(|len| len.map_or(0, |len| i64::try_from(len).unwrap_or(i64::MAX)))
        .collect();
    super::stall::RoundShape::spec(&widths, record)
}

/// Transient `CUgraph` templates retained between
/// `preinstantiate_speculative_ladder` and `preinstantiate_speculative_twins`
/// so each twin instantiates directly from the primary graph template without
/// re-reading, re-lowering, or rebuilding the CUDA graph.
///
/// Any template not consumed before drop is destroyed via `cuGraphDestroy` so
/// early returns, rollbacks, or panics never leak driver template memory.
#[derive(Default)]
pub(in crate::serve) struct SpecSeedTemplates {
    cuda: Option<std::rc::Rc<ember_cuda::Cuda>>,
    templates: std::collections::HashMap<String, crate::session::BuiltCudaGraph>,
}

impl SpecSeedTemplates {
    pub(in crate::serve) fn insert(
        &mut self,
        cuda: &std::rc::Rc<ember_cuda::Cuda>,
        name: String,
        built: crate::session::BuiltCudaGraph,
    ) {
        if self.cuda.is_none() {
            self.cuda = Some(std::rc::Rc::clone(cuda));
        }
        if let Some(old) = self.templates.insert(name, built) {
            crate::session::destroy_built_graph(cuda, old);
        }
    }

    pub(in crate::serve) fn contains(&self, name: &str) -> bool {
        self.templates.contains_key(name)
    }

    pub(in crate::serve) fn take(&mut self, name: &str) -> Option<crate::session::BuiltCudaGraph> {
        self.templates.remove(name)
    }

    pub(in crate::serve) fn clear(&mut self) {
        if let Some(cuda) = self.cuda.as_ref() {
            for (_, built) in self.templates.drain() {
                crate::session::destroy_built_graph(cuda, built);
            }
        } else {
            self.templates.clear();
        }
    }

    #[cfg(test)]
    fn insert_for_test(&mut self, name: &str, built: crate::session::BuiltCudaGraph) {
        self.templates.insert(name.to_string(), built);
    }

    #[cfg(test)]
    fn drain_destroy_ids(&mut self) -> Vec<u64> {
        let mut destroyed = Vec::new();
        for (_, built) in self.templates.drain() {
            if !built.keep_graph {
                destroyed.push(built.graph);
            }
        }
        destroyed.sort_unstable();
        destroyed
    }
}

impl Drop for SpecSeedTemplates {
    fn drop(&mut self) {
        self.clear();
    }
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
    /// Transient `CUgraph` templates handed from
    /// `preinstantiate_speculative_ladder` to `preinstantiate_speculative_twins`.
    pub(in crate::serve) seed_templates: SpecSeedTemplates,
    /// Recorded on the readback stream after the pending-word copy; the
    /// serving stream waits on it before the queued launch.
    copied_event: Option<u64>,
    /// Recorded on the serving stream immediately after phase 1
    /// (`packed-proposal`) of a pipelined split C1 round so the midpoint can
    /// sync phase 1 with zero poll quantum before reading `proposal_confidence`.
    pub(crate) proposal_done_event: Option<u64>,
    /// Where that copy lands: the running round's pending word, taken before
    /// the queued round can overwrite it.
    pending_word: Option<ember_cuda::Pinned>,
    /// Rounds launched behind a running one since boot.
    pub(crate) launches: u64,
    /// The last refusal traced, so `EMBER_TRACE_BATCH` prints a change once.
    last_refusal: Option<QueueRefusal>,
    /// Why the last successor decision prepared no round ahead, carried to
    /// the next round's boundary: it is that round's serial reason. Cleared
    /// by a staged or launched successor.
    pub(crate) next_serial: Option<QueueRefusal>,
    /// Why the boundary fenced a staged successor (page funding, the length
    /// ceiling, an outcome-dependent graph, or a changed plan), so this
    /// boundary stages its replacement itself. `None` when it fenced none.
    pub(crate) staged_fence: Option<QueueRefusal>,
    /// Why the last successor preparation produced no round: read by the same
    /// round whose decision it was, and reset at the next preparation.
    pub(crate) prepare_refusal: Option<QueueRefusal>,
    /// Why this boundary did not enter the one-lane pipeline. A grouped
    /// one-lane round reads it; a step that entered the pipeline clears it.
    pub(crate) pipeline_refusal: Option<QueueRefusal>,
    /// A CPU replay has no device: the reads a test scripts, in round order.
    #[cfg(test)]
    pub(crate) test_reads: std::collections::VecDeque<SpecRoundRead>,
    /// A CPU replay stages no frame: the successor a test scripts for
    /// [`Serving::prepare_spec_successor`] to return in place of the board
    /// and the staging pass.
    #[cfg(test)]
    pub(crate) test_successor: Option<StagedSpecRound>,
    /// A CPU replay scripts per-round phase-1 `proposal_confidence` rows for
    /// pipelined split C1 midpoint tests (drained in round order).
    #[cfg(test)]
    pub(crate) test_split_confidences: std::collections::VecDeque<Vec<f32>>,
}

/// Why a one-lane speculative round did not get a successor launched behind it.
///
/// One code per decision, rendered as a stable token on the rank-0 world round
/// line (`queue_reason=`). The prose is the message the refusal paths already
/// explain; the token is what a receipt can count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum QueueRefusal {
    // The per-lane refusal (`queue_refusal`): the round may not queue at all.
    LaneEnded,
    JoinPending,
    HostPle,
    PooledNoLease,
    PooledPage,
    TwinsIncomplete,
    NoNextStep,
    RepeatLogits,
    Stopping,
    // The world vote, the prepared successor, or its launch record refused it.
    WorldVoteNo,
    BudgetTail,
    NoPlanRound,
    OutcomeDependent,
    ExecBusy,
    FrameReused,
    LengthsMissing,
    LengthOverCeiling,
    // The pipeline itself was not entered (the grouped serial C1 round).
    NotSingle,
    Deterministic,
    CpuReplay,
    LogitsDump,
    LaneFinished,
    DenseLane,
    WidthOnePinned,
    HostReadsRecord,
    Inflight,
    GroupedSerial,
    // Round-level reasons: this round had to stage its own frame.
    First,
    PlanChanged,
}

impl QueueRefusal {
    /// Every reason, in discriminant order (`ALL[i] as usize == i`). The
    /// array is the index space of the census and `/metrics` counters.
    pub(crate) const ALL: [Self; 29] = [
        Self::LaneEnded,
        Self::JoinPending,
        Self::HostPle,
        Self::PooledNoLease,
        Self::PooledPage,
        Self::TwinsIncomplete,
        Self::NoNextStep,
        Self::RepeatLogits,
        Self::Stopping,
        Self::WorldVoteNo,
        Self::BudgetTail,
        Self::NoPlanRound,
        Self::OutcomeDependent,
        Self::ExecBusy,
        Self::FrameReused,
        Self::LengthsMissing,
        Self::LengthOverCeiling,
        Self::NotSingle,
        Self::Deterministic,
        Self::CpuReplay,
        Self::LogitsDump,
        Self::LaneFinished,
        Self::DenseLane,
        Self::WidthOnePinned,
        Self::HostReadsRecord,
        Self::Inflight,
        Self::GroupedSerial,
        Self::First,
        Self::PlanChanged,
    ];

    /// The number of counters one lane class keeps.
    pub(crate) const COUNT: usize = Self::ALL.len();

    /// The counter index. The enum is `repr(usize)` with no explicit
    /// discriminants, so this is one cast, not a search.
    pub(crate) fn index(self) -> usize {
        self as usize
    }

    /// The stable, whitespace-free token the round trace prints.
    pub(crate) fn token(self) -> &'static str {
        match self {
            Self::LaneEnded => "lane_ended",
            Self::JoinPending => "join_pending",
            Self::HostPle => "host_ple",
            Self::PooledNoLease => "pooled_no_lease",
            Self::PooledPage => "pooled_page",
            Self::TwinsIncomplete => "twins_incomplete",
            Self::NoNextStep => "no_next_step",
            Self::RepeatLogits => "repeat_logits",
            Self::Stopping => "stopping",
            Self::WorldVoteNo => "world_vote_no",
            Self::BudgetTail => "budget_tail",
            Self::NoPlanRound => "no_plan_round",
            Self::OutcomeDependent => "outcome_dependent",
            Self::ExecBusy => "exec_busy",
            Self::FrameReused => "frame_reused",
            Self::LengthsMissing => "lengths_missing",
            Self::LengthOverCeiling => "length_over_ceiling",
            Self::NotSingle => "not_single",
            Self::Deterministic => "deterministic",
            Self::CpuReplay => "cpu_replay",
            Self::LogitsDump => "logits_dump",
            Self::LaneFinished => "lane_finished",
            Self::DenseLane => "dense_lane",
            Self::WidthOnePinned => "width_one_pinned",
            Self::HostReadsRecord => "host_reads_record",
            Self::Inflight => "inflight",
            Self::GroupedSerial => "grouped_serial",
            Self::First => "first",
            Self::PlanChanged => "plan_changed",
        }
    }

    /// The prose an existing `[ batch ] spec queue refused` line printed for
    /// the per-lane refusal. The post-vote and pipeline-entry codes are only
    /// counted on the round line, so they have no second text spelling.
    pub(crate) fn message(self) -> Option<&'static str> {
        Some(match self {
            Self::LaneEnded => "the lane ended",
            Self::JoinPending => "a joining lane needs the boundary's plan",
            Self::HostPle => "the host serves this package's Engram rows after each round",
            Self::PooledNoLease => "a pooled boot has no lease for the successor",
            Self::PooledPage => "the successor would need a page the lane does not own",
            Self::TwinsIncomplete => "this boot did not build every speculative twin",
            Self::NoNextStep => "no next boundary step was announced",
            Self::RepeatLogits => "the repeat receipt reads the round's snapshot after its commit",
            Self::Stopping => "the rank is stopping",
            _ => return None,
        })
    }
}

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
        self.table.is_some()
            && ["ple_hashes", "ple_weights", "ple_scales"]
                .iter()
                .all(|name| crate::session::buffer_va(&self.s, name).is_some())
    }

    /// Why this rank cannot launch a successor behind the round in flight, or
    /// `None` when it can. Rank-local: the decision is [`Self::queue_vote`]'s.
    pub(crate) fn queue_refusal(&self, lane: &Live) -> Option<QueueRefusal> {
        if lane.done || lane.stopped || lane.gone || lane.mtp.is_none() {
            return Some(QueueRefusal::LaneEnded);
        }
        if self.admission_join_active || !self.prepared_joins.is_empty() {
            return Some(QueueRefusal::JoinPending);
        }
        if self.host_serves_ple() {
            return Some(QueueRefusal::HostPle);
        }
        if let Some(reason) = self.pooled_window_refusal(lane) {
            return Some(reason);
        }
        if !self.spec_queue.twins_complete {
            return Some(QueueRefusal::TwinsIncomplete);
        }
        if self.spec_next_step.is_none() {
            return Some(QueueRefusal::NoNextStep);
        }
        if self.gathers_repeat_logits() {
            return Some(QueueRefusal::RepeatLogits);
        }
        if shutdown::requested() {
            return Some(QueueRefusal::Stopping);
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
            pipeline_refusal: None,
        };
        world.agree_queued_launch(self.rank, intent)
    }

    /// Why `successor` may not be launched behind `inflight` for `lane`.
    ///
    /// Every input is the same on every rank: the boot's twins, the two
    /// records the world's plans produced, and the lane's committed state.
    pub(crate) fn queued_launch_refusal(
        &self,
        lane: &Live,
        inflight: &StagedSpecRound,
        successor: &StagedSpecRound,
    ) -> Option<QueueRefusal> {
        let Some(sidecar) = lane.mtp.as_ref() else {
            return Some(QueueRefusal::DenseLane);
        };
        let twin = self.spec_queue.twins.get(&successor.graph).copied();
        if exec_behind(inflight.exec, successor.exec, twin).is_none() {
            return Some(QueueRefusal::ExecBusy);
        }
        // The running round's rows are read while the successor runs, so the
        // successor must write the other frame.
        if successor.frame == inflight.frame {
            return Some(QueueRefusal::FrameReused);
        }
        let (Some(reserved), Some(length)) = (
            inflight.lengths.first().copied().flatten(),
            successor.lengths.first().copied().flatten(),
        ) else {
            return Some(QueueRefusal::LengthsMissing);
        };
        // The successor runs before the running round commits, so its row
        // must hold that round's widest outcome and its own reservation. The
        // window funds the page when the world can (`fund_window_pages`); a
        // row it could not fund stays staged for the boundary.
        if lane.pool_lease.is_some() && successor.pages_len < self.lane_pages_needed_for(lane, 2) {
            return Some(QueueRefusal::PooledPage);
        }
        // The budget and the context tail are ends the host can rule out
        // before it queues: the successor must fit what the running round's
        // widest outcome leaves.
        let ceiling = ember_core::mtp::lane_ceiling_after(
            &sidecar.lane,
            &sidecar.limits,
            &successor.plan.named.graph,
            reserved,
        );
        (!(1..=ceiling).contains(&length)).then_some(QueueRefusal::LengthOverCeiling)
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
                    .readback()
                    .enqueue_async(readback, word.as_mut_slice(), at)?;
            }
            self.s.cuda.event_record(copied, readback)?;
            self.s.cuda.stream_wait_event(self.stream, copied)?;
        }
        let Some(mut successor) = self.spec_queue.round.take() else {
            anyhow::bail!("the queued round lost its record");
        };
        let submitted = self.submit_spec_round(&mut successor, true);
        successor.queued = submitted.is_ok();
        self.spec_queue.round = Some(successor);
        if let Err(error) = submitted {
            self.wide_stage.clear_c1_resident_tracking();
            self.wave_resident.invalidate();
            return Err(error);
        }
        self.spec_queue.launches = self.spec_queue.launches.saturating_add(1);
        // Enqueue the running round's single completion frame and feedback
        // sidecars on `readback_stream`, strictly after `copied_event` so the
        // successor on `self.stream` incurs zero added wait while all D2H
        // copies land in one `stream_sync(readback_stream)` inside
        // `wait_spec_round(true)`.
        if self.s.session.is_some() {
            if let Some(inflight) = self.spec_inflight_round.as_ref() {
                let want_feedback = self.needs_spec_feedback();
                let reads = super::mtp::AheadReads {
                    frame: inflight.frame,
                    rows: crate::session::CompletionRows::one(lane.slot),
                    confidence: inflight.split.is_none()
                        && want_feedback
                        && inflight.plan.named.device_prefix
                        && self.mtp_confidence,
                    survival: want_feedback && inflight.plan.named.graph.width > 1,
                    confidence_rows: 1,
                    survival_rows: crate::session::feedback_row_bound_for_slot(lane.slot),
                };
                let _ = self
                    .wave_ahead
                    .enqueue_side(&self.s, self.readback_stream, reads);
            }
        }
        Ok(())
    }

    /// Decide and launch the successor of the round in flight, then settle
    /// that round.
    ///
    /// The successor is prepared exactly as before; what is new is that it is
    /// launched now, behind the running round, when every rank can and the
    /// round is legal ([`Self::queued_launch_refusal`]). Otherwise it stays
    /// staged for the next step's launch. A step that entered with a queued
    /// round (`queued_step`) prepares a successor only on a yes vote: a rank
    /// whose lane ended takes no part in the board, so no rank may wait there.
    pub(super) fn finish_spec_round(
        &mut self,
        live: &mut Vec<Live>,
        catalog: Option<&crate::mtp_serve::SpeculativeCatalog>,
        trace_step: i64,
        queued_step: bool,
    ) -> Result<Vec<Live>> {
        let [lane] = live.as_mut_slice() else {
            anyhow::bail!("finishing a speculative round needs one lane");
        };
        let mut reason = self.queue_refusal(lane);
        self.trace_queue_refusal(reason);
        // The successor decision: the queue vote, the board, the staged frame
        // and the queued launch. Its board and frame carry their own spans, so
        // what stays here is the vote and the checks around it.
        self.acct(RoundSpan::Successor);
        let voted = match self.spec_inflight_round.as_ref() {
            Some(inflight) => self.queue_vote(inflight, trace_step, reason.is_none()),
            None => Err(anyhow::anyhow!(
                "the in-flight round lost its staged record"
            )),
        };
        // The successor's plan and frame are prepared now, while this round
        // is on the device. The board rendezvous is the world's; the frame's
        // copies wait on this launch's completion event, so they can overlap
        // the post-sync readback without racing the graph. A page the
        // successor's row lacks is leased here from the board's world free
        // count (`fund_window_pages`), so a page edge no longer breaks the
        // queue. Its Engram ticket is armed only by the launch that runs it
        // (`submit_spec_round`): behind this round below, or at the next
        // boundary when a refusal leaves it staged (#998).
        let queued = voted.and_then(|agreed| {
            if !agreed {
                reason.get_or_insert(QueueRefusal::WorldVoteNo);
            }
            let successor = if agreed || !queued_step {
                if catalog.is_none() && self.mtp_catalog.is_none() {
                    anyhow::bail!("a speculative lane reached the batch without a catalog");
                }
                let successor = self.prepare_spec_successor(lane, catalog)?;
                if successor.is_none() {
                    let prepared = self.spec_queue.prepare_refusal;
                    reason.get_or_insert(prepared.unwrap_or(QueueRefusal::NoPlanRound));
                }
                successor
            } else {
                None
            };
            let legal = agreed
                && match (self.spec_inflight_round.as_ref(), successor.as_ref()) {
                    (Some(inflight), Some(successor)) => {
                        match self.queued_launch_refusal(lane, inflight, successor) {
                            None => true,
                            Some(refusal) => {
                                reason.get_or_insert(refusal);
                                false
                            }
                        }
                    }
                    _ => false,
                };
            match successor {
                Some(successor) if legal => {
                    self.launch_queued_round(successor, lane)?;
                    Ok(true)
                }
                successor => {
                    self.spec_staged = successor;
                    Ok(false)
                }
            }
        });
        // The next round's own status: a successor that was launched behind
        // this round or staged during its device window prepared that round
        // ahead, so the next boundary takes it without staging. No successor
        // names the next round's serial reason until a later round stages one.
        self.spec_queue.next_serial = match &queued {
            Ok(false) if self.spec_staged.is_none() => {
                Some(reason.unwrap_or(QueueRefusal::GroupedSerial))
            }
            _ => None,
        };
        // The round line's decision: `none` when the successor is already on
        // the stream, otherwise the one reason it is not. This is recorded
        // before settlement so a commit refusal still names the decision.
        self.note_queue_reason(if matches!(&queued, Ok(true)) {
            "none"
        } else {
            reason.unwrap_or(QueueRefusal::GroupedSerial).token()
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
                    let drained = self.sync_serving_stream_at(
                        "queued launch failure drain",
                        queued_round_shape(self.spec_inflight_round.as_ref()),
                    );
                    self.wide_stage.clear_c1_resident_tracking();
                    self.wave_resident.invalidate();
                    if drained.is_ok() {
                        self.wave_upload.synced();
                        if self.s.session.is_some() {
                            self.wide_stage.reap_c1_uploads(&self.s.cuda);
                        }
                    }
                    let _ = self.finish_engram_after(Ok(()));
                    self.spec_inflight = false;
                    self.spec_inflight_round = None;
                    self.spec_staged = None;
                }
                return Err(error);
            }
        };
        // Overlap one bounded host-tier KV restore slice on `write_stream`
        // behind the running single-lane speculative round; `wait_spec_round`
        // fences it right after the stream/readback sync, and the fallback
        // below guarantees teardown even if `settle_spec_round` errors early.
        let host_return_shadow = self
            .enqueue_host_return_shadow(u64::try_from(trace_step.saturating_add(1)).unwrap_or(0));
        let settled = self.settle_spec_round(live, trace_step, behind);
        if host_return_shadow {
            self.finish_host_return_shadow();
        }
        settled
    }

    /// Print the reason this rank stopped (or resumed) queueing, once per
    /// change, under `EMBER_TRACE_BATCH`.
    fn trace_queue_refusal(&mut self, refusal: Option<QueueRefusal>) {
        if refusal == self.spec_queue.last_refusal {
            return;
        }
        self.spec_queue.last_refusal = refusal;
        if self.trace_batch {
            match refusal {
                Some(reason) => serve_out!(
                    "[ batch ] spec queue refused reason={}",
                    reason.message().unwrap_or_else(|| reason.token())
                ),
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
        slot: i64,
    ) -> Result<Option<(RecordLayout, RecycledSpecTable)>> {
        if !behind || self.s.session.is_none() {
            if self.s.session.is_some() {
                if let Some(inflight) = self.spec_inflight_round.as_ref() {
                    let want_feedback = self.needs_spec_feedback();
                    let reads = super::mtp::AheadReads {
                        frame: inflight.frame,
                        rows: crate::session::CompletionRows::one(slot),
                        confidence: inflight.split.is_none()
                            && want_feedback
                            && inflight.plan.named.device_prefix
                            && self.mtp_confidence,
                        survival: want_feedback && inflight.plan.named.graph.width > 1,
                        confidence_rows: 1,
                        survival_rows: crate::session::feedback_row_bound_for_slot(slot),
                    };
                    let _ = self.wave_ahead.enqueue(&self.s, self.stream, reads);
                }
            }
            let waited = self.sync_serving_stream_at(
                "queued round drain",
                queued_round_shape(self.spec_inflight_round.as_ref()),
            );
            self.wave_ahead.passed(waited.is_ok());
            if waited.is_err() {
                self.wave_ahead.leak_if_inflight();
            }
            self.finish_host_return_shadow();
            return waited.map(|()| None);
        }
        if self.wave_ahead.is_in_flight() {
            let waited = self.sync_stream_watched_on(
                "queued readback",
                self.readback_stream,
                queued_round_shape(self.spec_inflight_round.as_ref()),
            );
            self.wave_ahead.passed(waited.is_ok());
            if waited.is_err() {
                self.wave_ahead.leak_if_inflight();
            }
            self.finish_host_return_shadow();
            waited?;
        }
        let frame = self.spec_inflight_round.as_ref().map(|r| r.frame);
        let copied = self.copy_queued_table(frame, slot);
        self.finish_host_return_shadow();
        copied.map(Some)
    }

    fn copy_queued_table(
        &mut self,
        frame: Option<usize>,
        slot: i64,
    ) -> Result<(RecordLayout, RecycledSpecTable)> {
        let copied = self
            .spec_queue
            .copied_event
            .ok_or_else(|| anyhow::anyhow!("a queued launch recorded no pending-word copy"))?;
        let ahead = self.wave_ahead.table();
        let mut raw = RecycledSpecTable::take_or_new();
        let layout = crate::session::read_completion_table_async_from_into(
            &self.s,
            self.readback_stream,
            copied,
            frame.map(|f| (f, crate::session::CompletionRows::one(slot))),
            ahead,
            raw.as_vec_mut(),
        )?;
        Ok((layout, raw))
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
        table: Option<(RecordLayout, RecycledSpecTable)>,
        generation: i64,
        after: Option<i64>,
    ) -> Result<SpecRoundRead> {
        let t_read = std::time::Instant::now();
        let behind = table.is_some();
        let side = behind.then_some(self.readback_stream);
        let first = self.copy_spec_round(slot, inflight.frame, table)?;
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
                Some(self.copy_queued_table(Some(inflight.frame), slot)?)
            } else {
                None
            };
            self.copy_spec_round(slot, inflight.frame, table)
        })?;
        read.pending = crate::session::landed_or_unsampled(read.pending);
        #[cfg(test)]
        if self.s.session.is_none() {
            return Ok(read);
        }
        read.read_us = super::mtp::micros(t_read);
        let want_feedback = self.needs_spec_feedback();
        read.confidence = if inflight.split.is_none()
            && want_feedback
            && inflight.plan.named.device_prefix
            && self.mtp_confidence
        {
            self.spec_boundary_waits.readbacks =
                self.spec_boundary_waits.readbacks.saturating_add(1);
            match self.wave_ahead.read_confidence_on_into_buf_rows(
                &self.s,
                side,
                inflight.frame,
                inflight.plan.named.graph.drafts,
                1,
            ) {
                Ok(true) => Some(self.wave_ahead.take_confidence_matrix()),
                Ok(false) | Err(_) => None,
            }
        } else {
            None
        };
        read.survival = if want_feedback && inflight.plan.named.graph.width > 1 {
            self.spec_boundary_waits.readbacks =
                self.spec_boundary_waits.readbacks.saturating_add(1);
            match self.wave_ahead.read_survival_on_into_buf_rows(
                &self.s,
                side,
                inflight.frame,
                crate::session::feedback_row_bound_for_slot(slot),
            ) {
                Ok(true) => Some(self.wave_ahead.take_survival_matrix()),
                Ok(false) | Err(_) => None,
            }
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
        frame: usize,
        table: Option<(RecordLayout, RecycledSpecTable)>,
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
                crate::session::readback::observe_async(
                    crate::session::readback::Site::QueuedPendingWord,
                    &mut raw,
                    &PENDING_UNLANDED.to_le_bytes(),
                );
                (layout, table, i64::from_le_bytes(raw))
            }
            None => {
                let ahead = self.wave_ahead.table();
                let mut table = RecycledSpecTable::take_or_new();
                let (layout, _frame_index) = crate::session::read_completion_frame_into(
                    &self.s,
                    frame,
                    crate::session::CompletionRows::one(slot),
                    ahead,
                    table.as_vec_mut(),
                )?;
                self.spec_boundary_waits.readbacks =
                    self.spec_boundary_waits.readbacks.saturating_add(1);
                let ahead = self.wave_ahead.pending();
                let word = crate::session::read_pending_word_from(
                    &self.s,
                    &mut self.pending_page,
                    slot,
                    ahead,
                )?;
                (layout, table, word)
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
        // The lane ends before this queued round is read. Its launched attempt
        // has no outcome and never will; record the factual retirement on the
        // rank that submitted it. The default-off trace path pays only the
        // TLS bit.
        self.retire_queued_for_ledger("pipeline_end");
        if self.spec_queue.round.is_some() && !self.spec_queue.drained {
            let waited = self.sync_serving_stream_at(
                "queued pipeline end drain",
                queued_round_shape(self.spec_queue.round.as_ref()),
            );
            self.wide_stage.clear_c1_resident_tracking();
            self.wave_resident.invalidate();
            if waited.is_ok() {
                self.wave_upload.synced();
                if self.s.session.is_some() {
                    self.wide_stage.reap_c1_uploads(&self.s.cuda);
                }
            }
            self.finish_engram_after(waited)?;
            self.spec_queue.drained = true;
        }
        Ok(())
    }

    /// Drop the queued round unread. The device is waited on first unless the
    /// lane's end already did; a stop, which cannot wait, leaks the record
    /// like every other launch a stop leaves unproven.
    pub(crate) fn discard_queued_round(&mut self, reason: &'static str) {
        let Some(round) = self.spec_queue.round.take() else {
            return;
        };
        if crate::planner_ledger::enabled() && round.queued {
            // The record is leaving custody unread: launched, but no completion
            // was observed and no row can be committed.
            crate::serve::mtp::executor_ledger::retire(round.sequence, reason);
        }
        if let Some(note) = crate::serve::mtp::executor_ledger::take_stage(round.sequence) {
            crate::serve::mtp::executor_ledger::fence(
                note,
                &round.plan,
                "queued_discarded",
                None,
                false,
                None,
                None,
                None,
                None,
            );
        }
        let drained = std::mem::take(&mut self.spec_queue.drained);
        self.wide_stage.clear_c1_resident_tracking();
        self.wave_resident.invalidate();
        if drained {
            return;
        }
        if shutdown::requested() {
            std::mem::forget(round);
            return;
        }
        let waited =
            self.sync_serving_stream_at("queued discard drain", queued_round_shape(Some(&round)));
        if waited.is_ok() {
            self.wave_upload.synced();
            if self.s.session.is_some() {
                self.wide_stage.reap_c1_uploads(&self.s.cuda);
            }
        }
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
    ///
    /// This is the steady one-lane shape: the round was launched during the
    /// previous round's device run, and its own completion wait
    /// ([`Self::settle_spec_round`]) is the cycle's cut, so the step does not
    /// taint the round account. Only the drop above does, because it cuts
    /// nothing.
    pub(super) fn decode_queued_step(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
    ) -> Result<Vec<Live>> {
        self.spec_boundary_waits = SpecBoundaryWaits::default();
        self.reap_fenced_specs();
        self.spec_round = None;
        let [lane] = live.as_slice() else {
            anyhow::bail!("the queued speculative round needs one lane");
        };
        let open = !lane.done && !lane.stopped && !lane.gone;
        let covered = self
            .spec_queue
            .round
            .as_ref()
            .is_some_and(|round| round.covers(lane));
        // `queue_refusal` funds the queued round's whole page horizon, so a
        // mismatch here means the table grew after the device launch. The
        // frame on the stream carries the old row; committing it would name KV
        // pages the lane does not own. Fail closed, but fence the launch before
        // the abort releases any page or cache checkpoint: the lane stays in
        // `live` for the abort authority.
        if open && covered {
            let page_short = self
                .spec_queue
                .round
                .as_ref()
                .is_some_and(|round| !round.page_row_fits(lane));
            if page_short {
                self.fence_all_inflight();
                anyhow::bail!(
                    "the queued speculative round's page row is shorter than the lane's; \
                     the frame cannot name the pages the boundary now owns"
                );
            }
        }
        if self
            .spec_queue
            .round
            .as_ref()
            .is_some_and(|round| round.split.is_some())
        {
            if let Some(done) = self.complete_queued_split_step(live, open && covered)? {
                return Ok(done);
            }
            return self.finish_spec_round(live, None, trace_step, true);
        }
        if !open || !covered {
            // This round is waited out unread, so it closes no cycle: the next
            // completion wait would span two boundaries' host work. Taint, and
            // the next cut's record is not steady (round_account.rs).
            self.acct_taint();
            self.note_queue_reason(QueueRefusal::LaneEnded.token());
            let vote = match self.spec_queue.round.as_ref() {
                Some(round) => self.queue_vote(round, trace_step, false),
                None => Ok(false),
            };
            self.discard_queued_round("lane_ended");
            vote?;
            return Ok(std::mem::take(live));
        }
        // The round was prepared during the previous round's device window,
        // so it paid no staging host time.
        self.spec_queue.next_serial = None;
        self.note_round_prepared(true, None);
        self.acct_queue(true, "none");
        // This step commits a speculative round, so the round line names that
        // arm. A dropped round above commits nothing and keeps the default.
        if let Some(trace) = self.round_trace.as_mut() {
            trace.mark_spec();
        }
        // The queued launch was the previous round's one successor launch.
        if self.spec_post_sync_tail.has_read() {
            self.spec_post_sync_tail.launch()?;
            self.spec_post_sync_tail.reset()?;
        }
        let Some(mut queued) = self.spec_queue.round.take() else {
            anyhow::bail!("the queued round lost its record");
        };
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
        self.finish_spec_round(live, None, trace_step, true)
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
        if crate::planner_ledger::enabled() && queued.queued {
            // A launched queued round the abort abandons is retired: its
            // completion is never read and no row is committed.
            let reason = if shutdown::requested() {
                "stop"
            } else {
                "error_fence"
            };
            crate::serve::mtp::executor_ledger::retire(queued.sequence, reason);
        }
        if let Some(note) = crate::serve::mtp::executor_ledger::take_stage(queued.sequence) {
            crate::serve::mtp::executor_ledger::fence(
                note,
                &queued.plan,
                "queued_fenced",
                None,
                false,
                None,
                None,
                None,
                None,
            );
        }
        let running = self.spec_inflight_round.take();
        self.spec_inflight = false;
        self.spec_queue.drained = false;
        let proven = !shutdown::requested()
            && match self
                .sync_serving_stream_at("queued fence drain", queued_round_shape(Some(&queued)))
                .and_then(|()| {
                    if self.s.session.is_some() {
                        self.sync_stream_watched_on(
                            "queued fence readback",
                            self.readback_stream,
                            queued_round_shape(running.as_ref()),
                        )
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
        self.wide_stage.clear_c1_resident_tracking();
        self.wave_resident.invalidate();
        if !proven {
            // No proof the device is done with the frames: keep the bytes.
            self.wave_ahead.leak_if_inflight();
            std::mem::forget(queued);
            std::mem::forget(running);
        } else {
            self.wave_upload.synced();
            if self.s.session.is_some() {
                self.wide_stage.reap_c1_uploads(&self.s.cuda);
            }
            self.wave_ahead.passed(true);
            if !queued.queued {
                if let Err(error) = self.fence_staged_round(queued, "queued_fence") {
                    serve_err!("[  warn  ] could not fence an unlaunched queued round: {error:#}");
                }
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
            // Leak any read-ahead arenas still unproven even on a non-stop
            // teardown so a failed wait never frees active DMA targets (#563).
            self.wave_ahead.leak_if_inflight();
            if stopping {
                std::mem::forget(self.spec_queue.pending_word.take());
            }
            return;
        };
        if crate::planner_ledger::enabled() && round.queued {
            crate::serve::mtp::executor_ledger::retire(
                round.sequence,
                if stopping { "stop" } else { "drop" },
            );
        }
        if let Some(note) = crate::serve::mtp::executor_ledger::take_stage(round.sequence) {
            crate::serve::mtp::executor_ledger::fence(
                note,
                &round.plan,
                if stopping {
                    "queued_stop"
                } else {
                    "queued_drop"
                },
                None,
                false,
                None,
                None,
                None,
                None,
            );
        }
        let proven = !stopping
            && (self.s.session.is_none()
                || (self
                    .sync_stream_watched("queued drop drain", queued_round_shape(Some(&round)))
                    .is_ok()
                    && self
                        .sync_stream_watched_on(
                            "queued drop readback",
                            self.readback_stream,
                            queued_round_shape(Some(&round)),
                        )
                        .is_ok()));
        if !proven {
            self.wave_ahead.leak_if_inflight();
            std::mem::forget(round);
            std::mem::forget(self.spec_queue.pending_word.take());
        } else {
            self.wave_upload.synced();
            if self.s.session.is_some() {
                self.wide_stage.reap_c1_uploads(&self.s.cuda);
            }
            self.wave_ahead.passed(true);
        }
    }

    /// Close a still-retained queued launch before the ledger is sealed. This
    /// writes only the factual retirement row; the device owner keeps its own
    /// stop/drop disposition and no wait is added to either path.
    pub(crate) fn retire_queued_for_ledger(&mut self, reason: &'static str) {
        if !crate::planner_ledger::enabled() {
            return;
        }
        if let Some(sequence) = self
            .spec_queue
            .round
            .as_ref()
            .filter(|round| round.queued)
            .map(|round| round.sequence)
        {
            crate::serve::mtp::executor_ledger::retire(sequence, reason);
        }
    }

    /// Instantiate every speculative graph a second time, so a round can be
    /// launched while its graph's other executable is still running.
    ///
    /// All or nothing: a boot that cannot hold every twin inside the
    /// allocator margin keeps none and launches one round at a time. The fit
    /// gates are the speculative ladder's. Deterministic boots and DP-EP worlds
    /// never run the one-lane pipeline and build none.
    pub(crate) fn preinstantiate_speculative_twins(&mut self) {
        let _ = self
            .preinstantiate_speculative_twins_with_margin(crate::session::PLANE_FREE_MARGIN, true);
    }

    /// [`Self::preinstantiate_speculative_twins`] with an explicit free-memory
    /// margin (`margin`). Returns `true` iff no eligible twin was left unbuilt.
    pub(crate) fn preinstantiate_speculative_twins_with_margin(
        &mut self,
        margin: u64,
        allow_clamped_floor: bool,
    ) -> bool {
        // Move any retained `CUgraph` templates out up front so every early
        // exit or error path destroys them immediately on drop.
        let mut templates = std::mem::take(&mut self.spec_queue.seed_templates);
        let graphs = self.speculative_ladder();
        if !should_build_speculative_twins(
            !graphs.is_empty(),
            self.deterministic,
            self.is_dp_ep_world(),
        ) {
            serve_out!(
                "[    OK    ] Speculative twins.  no one-lane pipeline on this boot; one launch \
                 per round"
            );
            return true;
        }
        if self.host_serves_ple() {
            serve_out!(
                "[    OK    ] Speculative twins.  the host serves this package's Engram rows \
                 after each round; one launch per round"
            );
            return true;
        }
        let started = std::time::Instant::now();
        let mut execs: Vec<u64> = Vec::new();
        let mut uploads = super::ladder::LadderUploadBatch::new();
        let (free_before, free_after) = match self.build_speculative_twins(
            &graphs,
            &mut templates,
            &mut execs,
            &mut uploads,
            margin,
            allow_clamped_floor,
        ) {
            Ok(free) => free,
            Err(error) => {
                uploads.rollback(|| self.s.cuda.stream_sync(self.stream));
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
                return false;
            }
        };
        let uploaded = uploads.commit(
            || self.s.cuda.stream_sync(self.stream),
            &mut self.graph_uploads,
        );
        self.spec_queue.twins = graphs.into_iter().zip(execs).collect();
        self.spec_queue.twins_complete = true;
        serve_out!(
            "[    OK    ] Speculative twins.  {} graph(s) ({} uploaded) in {:.1}s; {:.1} MiB \
             resident (free {:.2} -> {:.2} GiB)",
            self.spec_queue.twins.len(),
            uploaded,
            started.elapsed().as_secs_f32(),
            free_before.saturating_sub(free_after) as f64 / (1024.0 * 1024.0),
            free_before as f64 / (1024.0 * 1024.0 * 1024.0),
            free_after as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        true
    }

    /// Build one twin per graph into `execs` (the caller releases them on an
    /// error) and the queued launch's copy event and pinned word. Returns the
    /// device's free bytes before and after.
    fn build_speculative_twins(
        &mut self,
        graphs: &[String],
        templates: &mut SpecSeedTemplates,
        execs: &mut Vec<u64>,
        uploads: &mut super::ladder::LadderUploadBatch,
        margin: u64,
        allow_clamped_floor: bool,
    ) -> Result<(u64, u64)> {
        let free_before = self.s.cuda.mem_info()?.0;
        let margin =
            super::ladder::effective_boot_seed_margin(free_before, margin, allow_clamped_floor);
        let mut budget = super::ladder::LadderBudget::new(free_before, margin);

        // Pre-load only graphs lacking a retained `CUgraph` template (empty on
        // the normal serving boot; used under `EMBER_CAPTURE`/`EMBER_PROFILER_SAFE`
        // or direct test invocation), batching them in parallel instead of 1-by-1.
        let mut fallback_loaded: std::collections::HashMap<
            String,
            Result<crate::session::graph_batch::LoadedGraph>,
        > = std::collections::HashMap::new();
        let missing: Vec<&str> = graphs
            .iter()
            .filter(|name| !templates.contains(name.as_str()))
            .map(String::as_str)
            .collect();
        if !missing.is_empty() {
            for chunk in missing.chunks(crate::session::graph_batch::SEED_PREFETCH_WINDOW) {
                let loaded = crate::session::graph_batch::load_graphs_for_launch_batch(
                    &mut self.s,
                    chunk,
                    self.namespace,
                );
                for (&name, res) in chunk.iter().zip(loaded) {
                    fallback_loaded.insert(name.to_string(), res);
                }
            }
        }

        for (index, name) in graphs.iter().enumerate() {
            if !self.built.contains_key(&self.speculative_launch_key(name)) {
                anyhow::bail!("{name} has no pre-instantiated executable to pair");
            }
            budget
                .check_before(execs.len(), index + 1, graphs.len() - index, || {
                    uploads.sync_pending(|| self.s.cuda.stream_sync(self.stream));
                    self.s.cuda.mem_info().map(|(free, _total)| free)
                })
                .map_err(|err| match err {
                    super::ladder::LadderProbeErr::Probe(error) => error,
                    super::ladder::LadderProbeErr::Refusal(refusal) => {
                        anyhow::anyhow!("{}", refusal.reason(margin))
                    }
                })?;
            let exec = if let Some(built) = templates.take(name.as_str()) {
                let res = crate::session::instantiate_built_graph(&mut self.s, &built);
                crate::session::destroy_built_graph(&self.s.cuda, built);
                res?
            } else {
                let loaded = fallback_loaded
                    .remove(name.as_str())
                    .ok_or_else(|| anyhow::anyhow!("graph {name} was not loaded"))??;
                crate::session::graph_batch::record_session_audit(
                    &mut self.s,
                    name,
                    loaded.audit.as_ref(),
                );
                crate::build_loaded_graph_named(
                    &mut self.s,
                    &loaded.graph,
                    name,
                    false,
                    None,
                    false,
                    None,
                )?
            };
            uploads.enqueue(name, exec, |e| {
                self.s.cuda.graph_upload_async(e, self.stream)
            });
            execs.push(exec);
            budget
                .record_and_maybe_probe(execs.len(), index + 1, || {
                    uploads.sync_pending(|| self.s.cuda.stream_sync(self.stream));
                    self.s.cuda.mem_info().map(|(free, _total)| free)
                })
                .map_err(|err| match err {
                    super::ladder::LadderProbeErr::Probe(error) => error,
                    super::ladder::LadderProbeErr::Refusal(refusal) => {
                        anyhow::anyhow!("{}", refusal.reason(margin))
                    }
                })?;
        }
        let free_after = budget
            .finish_probe(graphs.len(), || {
                uploads.sync_pending(|| self.s.cuda.stream_sync(self.stream));
                self.s.cuda.mem_info().map(|(free, _total)| free)
            })
            .map_err(|err| match err {
                super::ladder::LadderProbeErr::Probe(error) => error,
                super::ladder::LadderProbeErr::Refusal(refusal) => {
                    anyhow::anyhow!("{}", refusal.reason(margin))
                }
            })?;
        self.spec_queue.copied_event = Some(self.s.cuda.event_create_disable_timing()?);
        self.spec_queue.pending_word = Some(ember_cuda::Pinned::new(8)?);
        Ok((free_before, free_after))
    }

    /// Whether a lone lane is the shape the queued C1 path could run.
    ///
    /// This is the pipeline's static eligibility, without the per-boundary
    /// plan and join facts. It answers only whether a successor's second page
    /// would ever be used; `pooled_spec_refusal` remains the exact gate.
    pub(in crate::serve) fn c1_successor_pages_useful(&self, lane: &Live) -> bool {
        if self.deterministic
            || self.kv_pool.is_none()
            || !self.spec_queue.twins_complete
            || self.logits_dump.is_some()
            || self.host_serves_ple()
            || self.gathers_repeat_logits()
            || lane.logprobs.is_some()
            || lane.grammar.is_some()
        {
            return false;
        }
        lane.mtp
            .as_ref()
            .is_some_and(|sidecar| !sidecar.force_width_one && !sidecar.width_one())
    }

    /// Fund the page a lone C1 lane's queued successor would write, before the
    /// pipeline asks to queue it.
    ///
    /// The ordinary boundary growth funds only the step the plan names.
    /// `pooled_spec_refusal` instead requires the
    /// allocator's two-step horizon before a successor may be staged. A lane
    /// that is within the catalogue width of a page boundary therefore refuses
    /// for up to that many committed tokens (six rounds on the recorded c48334
    /// edge) even though the pool has the page free. This seam funds the second
    /// step at a safe boundary:
    ///
    /// * one live lane and no join;
    /// * no round queued, drained, staged or in flight for it — growing the
    ///   table would invalidate a page row already on/for the stream;
    /// * the lane is speculative, pooled, not width-one-pinned and not a host
    ///   reader (the static pipeline shape);
    /// * the pages are free on **every** rank after the ordinary growth:
    ///   `world_free` is the step plan's minimum of the ranks' reported free
    ///   counts ([`crate::launch_plan::StepPlan::free_pages`]). No idle prefix
    ///   is evicted and a short pool is skipped, leaving the serial boundary;
    ///   the lane is never marked exhausted here.
    ///
    /// Every input is a world fact, so every rank grows the same page suffix
    /// or none. A rank that funded alone left its peers refusing the
    /// pipelined round with `PooledPage`, and the decode-stage vote then
    /// compared different page rows (#998).
    pub(crate) fn prefund_lone_c1_successor(
        &mut self,
        live: &mut [Live],
        joining: usize,
        exhausted: &std::collections::BTreeSet<i64>,
        world_free: Option<usize>,
    ) {
        if joining != 0 || live.len() != 1 {
            return;
        }
        // Exclude the regular C1 hot path and any announced join first: a
        // queued, drained, staged or in-flight round already owns its page
        // row, and a waiting join may need the free page this boundary. The
        // join fact is the world's (`world_join_pending`); pre-admission, the
        // other rank-local join source, is off on a speculative boot.
        if self.spec_inflight
            || self.step_prefetched()
            || self.spec_queue.drained
            || self.spec_staged.is_some()
            || self.world_join_pending
        {
            return;
        }
        let lane = &mut live[0];
        if lane.pool_lease.is_none() || lane.mtp.is_none() {
            return;
        }
        let target = self.lane_pages_needed_for(lane, 2);
        let missing = target.saturating_sub(lane.pages.len());
        if missing == 0
            || (self.page_table_reach != 0 && target as u64 > self.page_table_reach)
            || exhausted.contains(&lane.slot)
            || !self.c1_successor_pages_useful(lane)
            || !Self::decode_lane_fundable(lane, self.pending_sentinel_declared())
        {
            return;
        }
        // Don't charge an optional miss to the allocator's exhaustion counter.
        // This rank's own count is at least the world minimum (pages are only
        // returned since the report), so the lease cannot refuse here.
        if world_free.is_some_and(|free| free >= missing) {
            self.grow_pooled_lane_lease(lane, missing);
        }
    }

    /// The boundary's successor pre-fund, after the step plan is installed
    /// and its retirements applied. A prepared plan reused from the previous
    /// round (`spec_prepared_step_used`) carries free counts its reports took
    /// before this boundary's growth, so it funds nothing; the next fresh
    /// plan does.
    pub(crate) fn prefund_planned_c1_successor(
        &mut self,
        live: &mut [Live],
        joining: usize,
        plan: &crate::launch_plan::StepPlan,
        exhausted: &std::collections::BTreeSet<i64>,
    ) {
        if self.spec_prepared_step_used {
            return;
        }
        self.prefund_lone_c1_successor(live, joining, exhausted, plan.free_pages);
    }

    /// Lease the pages the successor staged in this device window needs, from
    /// the window board's world free count (#998).
    ///
    /// The boundary pre-fund ([`Self::prefund_lone_c1_successor`]) cannot run
    /// while a round is queued, which is every steady round, so a lane at a
    /// page edge used to refuse `PooledPage` until the ordinary one-step
    /// growth crossed the page, each such boundary staged serially. This
    /// seam funds it here instead, between the successor's board and its
    /// frame, so the frame's row is the grown one:
    ///
    /// * the deficit is [`Self::window_page_deficit`]'s, a world fact;
    /// * `world_free` is that board's minimum of the ranks' reported free
    ///   counts ([`crate::launch_plan::StepPlan::free_pages`]), so every rank
    ///   leases the same suffix or none. No prefix is evicted and no lane is
    ///   marked exhausted: a short world leaves the row short, and
    ///   [`Self::queued_launch_refusal`] keeps the successor off the stream;
    /// * the round in flight is unaffected: its frame already holds its row,
    ///   the new pages are past it, and the successor's copies wait on that
    ///   round's consumer event.
    ///
    /// One lane and no join is the pipeline's shape, so this rank's pool has
    /// lost no page since its report; its count is at least the world
    /// minimum. A lease that still refuses is a rank-local split the world
    /// would wait on in the launch gate, so it fails the step typed.
    pub(crate) fn fund_window_pages(
        &mut self,
        lane: &mut Live,
        world_free: Option<usize>,
    ) -> Result<()> {
        let Some(missing) = self.window_page_deficit(lane) else {
            return Ok(());
        };
        if world_free.is_none_or(|free| free < missing) {
            return Ok(());
        }
        if !self.grow_pooled_lane_lease(lane, missing) {
            anyhow::bail!(
                "slot {}: the world funded {missing} successor page(s) but this rank's lease \
                 refused them",
                lane.slot
            );
        }
        Ok(())
    }

    /// Record one committed pipelined round in the arm and width tables.
    ///
    /// The sample's span starts at this round's launch, not at
    /// `inflight.stage_began`: a successor's frame is staged during the
    /// previous round's device window, so the staging clock reaches one round
    /// back and priced the steered arm near half its served rate. The launch
    /// instant is the start of the round the device actually ran.
    ///
    /// `EMBER_PROFILE_STEPS`: this is the record of one pipelined cycle. Its
    /// account is the cycle [`Self::settle_spec_round`] closed at this round's
    /// completion wait: the previous round's readback, commit, publication and
    /// record, the boundary, and the successor's board, frame and launch
    /// (round_account.rs, "The one-lane pipeline"). The phase columns still
    /// span two rounds by design — `plan_us`/`stage_us` belong to the round
    /// whose launch they preceded — while the account is the host wall between
    /// two waits and sums to it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_pipeline_round(
        &mut self,
        inflight: &StagedSpecRound,
        offered: usize,
        accepted: usize,
        emitted: usize,
        read_us: u64,
        sync_us: u64,
        commit_us: u64,
        ledger: Option<crate::profile::RoundLedgerRow>,
    ) -> Result<()> {
        let finished = std::time::Instant::now();
        #[cfg(test)]
        let finished = sample_clock::stamp(finished);
        let started = inflight
            .split
            .as_ref()
            .map_or(inflight.launched_at, |split| split.round_started_at);
        let round_micros = finished.saturating_duration_since(started).as_micros();
        let kind = crate::mtp_serve::RoundKind::from_builds(
            self.graph_builds.saturating_sub(inflight.builds_before),
        );
        self.record_serial_spec_round(
            &inflight.graph,
            1,
            emitted,
            1,
            offered,
            accepted,
            u64::try_from(round_micros).unwrap_or(u64::MAX),
            kind,
        );
        if self.step_log.is_some() {
            let (fence_waits, fence_sleep_us) = fence_totals();
            let step_rec = crate::profile::StepRec {
                step: 0,
                lanes: 1,
                plan_us: inflight.plan_us,
                stage_us: inflight.stage_us,
                upload_us: 0,
                build_us: inflight.build_us,
                launch_us: inflight.launch_us,
                sync_us,
                read_us,
                commit_us,
                gate_us: inflight.gate_us,
                board_us: inflight.board_wait_us,
                board_wake_us: inflight.board_wake_us,
                // The plan and stage of a queued successor ran during the
                // previous round's device window, so neither is this
                // round's boundary or window record.
                boundary_plan_us: 0,
                window_plan_us: 0,
                window_stage_us: 0,
                wake_us: inflight.wake_us,
                fence_waits: fence_waits.saturating_sub(inflight.fence_before.0),
                fence_sleep_us: fence_sleep_us.saturating_sub(inflight.fence_before.1),
                tokens: emitted,
                ledger: ledger.into_iter().collect(),
                width_reason: inflight.plan.width_reason_name(),
                total_us: 0,
                account: self.acct_cycle(),
            }
            .close();
            if let Some(log) = self.step_log.as_mut() {
                log.record(&step_rec);
            }
        }
        if self.trace_batch {
            let apply_us = u64::try_from(round_micros)
                .unwrap_or(u64::MAX)
                .saturating_sub(read_us);
            let idle = self.spec_idle;
            serve_out!(
                "[ batch ] spec round graph {} lanes 1 emitted {} committed=1 us={} plan_us={} \
                 stage_us={} sync_us={} read_us={} commit_us={} apply_us={} idle_us={:?} \
                 pre_us={} arm_us={} tok_per_s={:.2} queued={} launch_us={} uploads={} \
                 skipped={} staged_bytes={}",
                inflight.graph,
                emitted,
                u64::try_from(round_micros).unwrap_or(u64::MAX),
                inflight.plan_us,
                inflight.stage_us,
                0,
                read_us,
                0,
                apply_us,
                idle.idle_us,
                idle.pre_us,
                idle.arm_us,
                emitted as f64 * 1_000_000.0 / round_micros.max(1) as f64,
                u8::from(inflight.queued),
                inflight.launch_us,
                inflight.upload_counts.uploads,
                inflight.upload_counts.skipped,
                inflight.upload_counts.staged_bytes
            );
        }
        Ok(())
    }
}

/// Whether this boot should retain `CUgraph` templates and pre-instantiate
/// twin speculative executables for the one-lane queued pipeline.
///
/// Deterministic boots and DP-EP worlds (`dp_ep_wave.rs`) never enter the
/// one-lane queued pipeline (`spec_queue.twins`), so skipping twin templates
/// and executables saves both pre-`/health` boot time and per-GPU VRAM on
/// DP4-EP4 without changing TP4 or single-rank one-lane pipelining.
#[inline]
pub(super) fn should_build_speculative_twins(
    has_graphs: bool,
    deterministic: bool,
    dp_ep_world: bool,
) -> bool {
    has_graphs && !deterministic && !dp_ep_world
}

#[cfg(test)]
mod template_tests {
    use super::*;

    fn dummy_built(graph: u64, name: &str, keep_graph: bool) -> crate::session::BuiltCudaGraph {
        crate::session::BuiltCudaGraph {
            graph,
            name: name.to_string(),
            peer_bind: false,
            all_binds_built: true,
            flags: Some(0x1),
            keep_graph,
        }
    }

    #[test]
    fn spec_seed_templates_take_and_respect_keep_graph_on_drain() {
        let mut store = SpecSeedTemplates::default();
        store.insert_for_test("spec_1", dummy_built(101, "spec_1", false));
        store.insert_for_test("spec_2", dummy_built(102, "spec_2", false));
        store.insert_for_test("spec_keep", dummy_built(103, "spec_keep", true));
        assert!(store.contains("spec_1"));
        assert!(store.contains("spec_2"));
        assert!(!store.contains("spec_missing"));

        let taken = store.take("spec_1").expect("spec_1 present");
        assert_eq!(taken.graph, 101);
        assert!(!store.contains("spec_1"));

        let mut moved = std::mem::take(&mut store);
        assert!(!store.contains("spec_2"));
        assert_eq!(moved.drain_destroy_ids(), vec![102]);
        assert!(!moved.contains("spec_2"));
        assert!(!moved.contains("spec_keep"));
    }

    #[test]
    fn spec_round_read_recycles_table_buffer_across_rounds_and_respects_cap() {
        // Clear any leftover TLS buffer from earlier tests on this thread.
        let _ = take_recycled_spec_table();
        let layout = RecordLayout::from_shape(&[2, 64, 24]).expect("layout");
        let table = vec![0x5au8; layout.table_bytes()];
        let orig_ptr = table.as_ptr();
        let orig_cap = table.capacity();

        {
            let read = SpecRoundRead {
                layout,
                table: table.into(),
                pending: 42,
                confidence: None,
                survival: None,
                read_us: 1,
            };
            assert_eq!(read.table.len(), layout.table_bytes());
        }

        // Dropping `SpecRoundRead` returns the exact allocation to TLS.
        let reused = take_recycled_spec_table();
        assert_eq!(reused.as_ptr(), orig_ptr);
        assert_eq!(reused.capacity(), orig_cap);
        assert_eq!(reused.len(), layout.table_bytes());
        // Second take sees an empty slot.
        assert!(take_recycled_spec_table().is_empty());

        // Oversized buffers are dropped instead of cached in TLS.
        let huge = vec![0u8; MAX_RECYCLED_SPEC_TABLE_BYTES + 4096];
        {
            let _read = SpecRoundRead {
                layout,
                table: huge.into(),
                pending: 7,
                confidence: None,
                survival: None,
                read_us: 0,
            };
        }
        assert!(take_recycled_spec_table().is_empty());
    }

    #[test]
    fn speculative_twins_skip_dp_ep_and_deterministic_boots() {
        // Single-rank and TP4 non-deterministic boots with speculative graphs
        // retain templates and build one-lane pipeline twins.
        assert!(should_build_speculative_twins(true, false, false));
        // DP-EP worlds, deterministic boots, and empty ladders skip dead twins.
        assert!(!should_build_speculative_twins(true, false, true));
        assert!(!should_build_speculative_twins(true, true, false));
        assert!(!should_build_speculative_twins(true, true, true));
        assert!(!should_build_speculative_twins(false, false, false));
    }
}
