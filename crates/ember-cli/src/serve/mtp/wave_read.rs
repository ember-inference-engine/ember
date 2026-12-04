//! The speculative wave's completion readback, bound to the frame its launch
//! staged.
use crate::session::readback::{Ahead, Site};
use anyhow::Result;
use ember_core::completion::RecordLayout;
use ember_cuda::Pinned;

/// One copy of the completion table: the layout, the frame the rows are read
/// from, the table bytes and the submitted lanes' pending words.
#[cfg(test)]
pub(crate) type WaveRead = (RecordLayout, usize, Vec<u8>, Vec<i64>);

/// The completion rows (and pending words) one speculative wave commits, read
/// from the frame its launch **staged**.
///
/// `staged` is `Report::frame`: `plan_graph` writes `completion_frame(plan, seq)`
/// into the executor-reserved `frame_index` input with every launch, so the
/// value names the frame this launch wrote. The device's own `frame_index` word
/// must not be read for this decision. It is mutable — a later launch advances
/// it — and its 4-byte pageable D2H copy is unwitnessed: on a host with relaxed
/// PCIe ordering the copy's completion can be observed while the destination
/// still holds the previous copy's value (`session/settle.rs`), i.e. the other
/// frame. A wave that bound the word read a row the round never wrote.
///
/// With `--exact-resume` the other frame holds the prompt-end **snapshot** the
/// prefill ladder left there: a width-1 state row carrying this request's
/// generation and a sequence above the admission record's, so the row witness
/// accepted it as a later publication and `commit_round` refused its width
/// (`RoundFault::Width { record: 1, graph: 8 }`). Reading the
/// staged frame removes that input; the witness below rejects any state row
/// left in it instead of treating it as the round's own.
///
/// `copy` returns one table copy, the frame it claims and the pending words
/// (the pinned page, [`crate::session::read_pending_words`]). The frame is a
/// property of the launch, never of the copy, so the returned frame is
/// `staged` whatever the copy claims. A copy in which a submitted lane's row is
/// not this launch's later publication, or its pending word is still
/// [`crate::session::PENDING_UNLANDED`], is copied again, up to
/// [`crate::session::RECOPY_LIMIT`]; the last copy is handed on unchanged, so
/// the commit's own refusal decides it exactly as it decided the first.
#[cfg(test)]
pub(crate) fn read_spec_wave(
    staged: usize,
    plan: &crate::mtp_serve::RoundPlan,
    lanes: &[crate::mtp_serve::ServingLane],
    slots: &[usize],
    mut copy: impl FnMut() -> Result<WaveRead>,
) -> Result<WaveRead> {
    let stale = |(layout, _frame, table, pending): &WaveRead| {
        plan.lengths
            .iter()
            .zip(lanes.iter().zip(slots).zip(pending))
            .filter(|(length, ((lane, slot), word))| {
                length.is_some()
                    && (**word == crate::session::PENDING_UNLANDED
                        || !crate::session::round_row_follows(
                            table,
                            layout,
                            staged,
                            **slot,
                            lane.lane.generation,
                            lane.lane.last_sequence,
                        ))
            })
            .count()
    };
    let (layout, _copied, table, pending) =
        crate::session::settle_read("spec-wave", copy()?, stale, &mut copy)?;
    Ok((layout, staged, table, pending))
}

/// In-place variant of [`read_spec_wave`] reusing caller-owned `table` and
/// `pending` buffers across rounds and across any recopy retries.
pub(crate) fn read_spec_wave_into(
    staged: usize,
    plan: &crate::mtp_serve::RoundPlan,
    lanes: &[crate::mtp_serve::ServingLane],
    slots: &[usize],
    table: &mut Vec<u8>,
    pending: &mut Vec<i64>,
    mut copy: impl FnMut(&mut Vec<u8>, &mut Vec<i64>) -> Result<(RecordLayout, usize)>,
) -> Result<(RecordLayout, usize)> {
    struct State<'a> {
        layout: Option<RecordLayout>,
        table: &'a mut Vec<u8>,
        pending: &'a mut Vec<i64>,
    }
    let mut state = State {
        layout: None,
        table,
        pending,
    };
    crate::session::settle_read_in_place(
        "spec-wave",
        &mut state,
        |state| {
            let (layout, _copied) = copy(state.table, state.pending)?;
            state.layout = Some(layout);
            Ok(())
        },
        |state| {
            let Some(layout) = state.layout.as_ref() else {
                return lanes.len();
            };
            plan.lengths
                .iter()
                .zip(lanes.iter().zip(slots).zip(state.pending.iter()))
                .filter(|(length, ((lane, slot), word))| {
                    length.is_some()
                        && (**word == crate::session::PENDING_UNLANDED
                            || !crate::session::round_row_follows(
                                state.table,
                                layout,
                                staged,
                                **slot,
                                lane.lane.generation,
                                lane.lane.last_sequence,
                            ))
                })
                .count()
        },
    )?;
    let layout = state
        .layout
        .ok_or_else(|| anyhow::anyhow!("spec-wave copy produced no record layout"))?;
    Ok((layout, staged))
}

/// A speculative wave's readbacks, enqueued behind its launch and before the
/// host waits on it, as the reference's transport queues its completion,
/// confidence and survival copies behind the graph. The copies go either on the
/// stream the launch is on ([`AheadRoute::On`]) or on the readback stream
/// behind an event recorded after the launch ([`AheadRoute::Behind`]). The
/// wait then covers the copies too, and the reads after it only judge them
/// ([`crate::session::readback::Device::read_or_ahead`]); a copy that did not
/// land or agree is taken again synchronously, as before.
///
/// Only device memory is copied ahead. A frame inside a mapped-host
/// allocation (the package's `host_allocate`, e.g. `proposal_confidence`) has
/// a device alias equal to its host VA, so a `cuMemcpyDtoHAsync` from it is a
/// host-to-host copy the driver runs on the calling thread once the stream
/// drains: the enqueue itself blocked until the graph ended. Such a frame is
/// read on the host after the wait instead
/// (`crate::session::read_feedback_frame_with`).
pub(crate) type WaveAhead = AheadSet<Ahead>;

/// [`WaveAhead`] over the token its copies hand back, so the enqueue order
/// can be driven by a recording [`AheadOps`] off the device.
pub(crate) struct AheadSet<A> {
    table: AheadSlot<A>,
    pending: AheadSlot<A>,
    confidence: AheadSlot<A>,
    survival: AheadSlot<A>,
    /// Reusable flat feedback buffers avoiding per-round nested `Vec<Vec<f32>>`
    /// allocation storms across 16–64 slots in `decode_spec_group`.
    confidence_buf: crate::session::FeedbackMatrix,
    survival_buf: crate::session::FeedbackMatrix,
    /// Reusable completion-table and pending-word readback buffers for
    /// `decode_spec_group` (`stage_spec_wave`).
    table_buf: Vec<u8>,
    pending_buf: Vec<i64>,
    /// Copies are on the stream and no completed wait has passed them. Until
    /// one does, their arenas may still be DMA targets: nothing is enqueued
    /// into them again and nothing is read from them.
    in_flight: bool,
    /// The most recent [`Self::enqueue_spans`] call completed
    /// `AheadRoute::Behind` (`event_record` on serving + `stream_wait_event` on
    /// readback + at least one copy queued on readback). Cleared on every
    /// `enqueue_spans` entry, `passed`, and `leak_if_inflight`, so a stale
    /// `in_flight` from an earlier failed round can never fool `wait_behind`
    /// into skipping the serving-stream sync for a new launch.
    ordered_behind: bool,
    /// The launch's completion as the readback stream sees it: recorded on
    /// the serving stream after the launch, waited by the readback stream
    /// before [`AheadRoute::Behind`]'s copies. Created once, reused; the
    /// context frees it.
    launched: Option<u64>,
}

impl<A> Default for AheadSet<A> {
    fn default() -> Self {
        AheadSet {
            table: AheadSlot::default(),
            pending: AheadSlot::default(),
            confidence: AheadSlot::default(),
            survival: AheadSlot::default(),
            confidence_buf: Default::default(),
            survival_buf: Default::default(),
            table_buf: Vec::new(),
            pending_buf: Vec::new(),
            in_flight: false,
            ordered_behind: false,
            launched: None,
        }
    }
}

struct AheadSlot<A> {
    arena: Option<Pinned>,
    ahead: Option<A>,
}

impl<A> Default for AheadSlot<A> {
    fn default() -> Self {
        AheadSlot {
            arena: None,
            ahead: None,
        }
    }
}

impl<A> AheadSlot<A> {
    fn take(&mut self) -> Option<(A, &mut Option<Pinned>)> {
        let ahead = self.ahead.take()?;
        self.arena.as_ref()?;
        Some((ahead, &mut self.arena))
    }
}

impl<A> Drop for AheadSet<A> {
    fn drop(&mut self) {
        self.leak_if_inflight();
    }
}

/// Which of the wave's reads [`WaveAhead::enqueue`] copies.
pub(crate) struct AheadReads {
    /// The launch's completion frame (`Report::frame`).
    pub(crate) frame: usize,
    /// The round reads `proposal_confidence`.
    pub(crate) confidence: bool,
    /// The round reads `completion_speculative_survival`.
    pub(crate) survival: bool,
}

/// One read-ahead copy's site, device source and length.
pub(crate) type AheadSpan = (Site, u64, usize);

/// The spans one enqueue copies, one per [`AheadSet`] slot; `None` is read
/// after the wait, where its reader reports why. A span inside a mapped-host
/// allocation is always `None` ([`AheadSpans::device_only`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AheadSpans {
    pub(crate) table: Option<AheadSpan>,
    pub(crate) pending: Option<AheadSpan>,
    pub(crate) confidence: Option<AheadSpan>,
    pub(crate) survival: Option<AheadSpan>,
}

impl AheadSpans {
    /// The wave's spans in `s`: the staged frame of the completion table at
    /// `table`, the pending page when `pending`, and the feedback frames
    /// `reads` names, less any in mapped host memory (all cached in
    /// `s.staging` at boot so steady-state rounds perform zero hash lookups
    /// and zero allocation-table scans).
    fn of(s: &crate::Session, reads: &AheadReads, table: Site, pending: bool) -> Self {
        let mut spans = AheadSpans::default();
        if let Ok((layout, src, mapped)) = crate::session::completion_table_span_and_mapped(s) {
            if !mapped && reads.frame < layout.frames() {
                let frame_bytes = layout.frame_bytes();
                let frame_src = src + (reads.frame * frame_bytes) as u64;
                spans.table = Some((table, frame_src, frame_bytes));
            }
        }
        if pending {
            if let Some((src, len, mapped)) = crate::session::pending_page_span_and_mapped(s) {
                if !mapped {
                    spans.pending = Some((Site::PendingWords, src, len));
                }
            }
        }
        if reads.confidence {
            if let Ok(Some((_, src, len, mapped))) = crate::session::feedback_frame_span_and_mapped(
                s,
                "proposal_confidence",
                reads.frame,
            ) {
                if !mapped {
                    spans.confidence = Some((Site::FeedbackFrame, src, len));
                }
            }
        }
        if reads.survival {
            if let Ok(Some((_, src, len, mapped))) = crate::session::feedback_frame_span_and_mapped(
                s,
                "completion_speculative_survival",
                reads.frame,
            ) {
                if !mapped {
                    spans.survival = Some((Site::FeedbackFrame, src, len));
                }
            }
        }
        spans
    }

    /// These spans less every one `mapped` reports inside a mapped-host
    /// allocation: a `cuMemcpyDtoHAsync` from registered host memory is a
    /// host-to-host copy the driver runs on the enqueuing thread once the
    /// stream drains, so it would block the enqueue until the graph ends. Its
    /// reader reads the host VA after the wait instead.
    #[cfg(test)]
    pub(crate) fn device_only(self, mapped: impl Fn(u64, usize) -> bool) -> Self {
        let device = |span: Option<AheadSpan>| span.filter(|&(_, src, len)| !mapped(src, len));
        AheadSpans {
            table: device(self.table),
            pending: device(self.pending),
            confidence: device(self.confidence),
            survival: device(self.survival),
        }
    }
}

/// The stream a wave's read-ahead copies are enqueued on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AheadRoute {
    /// On this stream, in order behind the work already on it: the launch's
    /// own stream, or a side stream the caller has ordered behind it.
    On(u64),
    /// On `readback`, behind [`AheadSet`]'s event recorded on `serving` after
    /// the launch, so the copies' submission does not queue behind the graph
    /// on the serving stream.
    Behind { serving: u64, readback: u64 },
}

/// The device operations a read-ahead enqueue takes, in the order it takes
/// them; [`LiveAheadOps`] on a session, a recording fake in the tests.
pub(crate) trait AheadOps {
    /// What one enqueued read hands back for its reader to judge.
    type Token;
    fn event_create(&mut self) -> Result<u64>;
    fn event_record(&mut self, event: u64, stream: u64) -> Result<()>;
    fn stream_wait_event(&mut self, stream: u64, event: u64) -> Result<()>;
    /// [`crate::session::readback::Device::enqueue_ahead`]: `site`'s witness
    /// copies of `len` bytes from `src` into `arena`, on `stream`.
    fn enqueue_ahead(
        &mut self,
        site: Site,
        stream: u64,
        arena: &mut Option<Pinned>,
        src: u64,
        len: usize,
    ) -> Result<Option<Self::Token>>;
}

/// [`AheadOps`] on a session's device.
struct LiveAheadOps<'a>(&'a crate::Session);

impl AheadOps for LiveAheadOps<'_> {
    type Token = Ahead;

    fn event_create(&mut self) -> Result<u64> {
        self.0.cuda.event_create_disable_timing()
    }

    fn event_record(&mut self, event: u64, stream: u64) -> Result<()> {
        self.0.cuda.event_record(event, stream)
    }

    fn stream_wait_event(&mut self, stream: u64, event: u64) -> Result<()> {
        self.0.cuda.stream_wait_event(stream, event)
    }

    fn enqueue_ahead(
        &mut self,
        site: Site,
        stream: u64,
        arena: &mut Option<Pinned>,
        src: u64,
        len: usize,
    ) -> Result<Option<Ahead>> {
        self.0
            .readback()
            .enqueue_ahead(site, stream, arena, src, len)
    }
}

impl WaveAhead {
    /// Enqueue the wave's reads on `stream`, behind the launch just made on
    /// it. Every earlier read-ahead is dropped first, so a read only ever
    /// judges this launch's copies.
    pub(crate) fn enqueue(
        &mut self,
        s: &crate::Session,
        stream: u64,
        reads: AheadReads,
    ) -> Result<()> {
        let spans = AheadSpans::of(s, &reads, Site::CompletionTable, true);
        self.enqueue_spans(&mut LiveAheadOps(s), AheadRoute::On(stream), spans)
    }

    /// [`Self::enqueue`]'s reads on `readback`, ordered behind the launch on
    /// `serving` by this set's event rather than by the serving stream itself.
    /// The host waits `serving` and then `readback`
    /// ([`Self::readback_wait`]) before [`Self::passed`]. A feedback frame in
    /// mapped host memory is not copied ahead ([`AheadSpans::device_only`]):
    /// its copy would run on this thread after the graph, not on `readback`.
    pub(crate) fn enqueue_behind(
        &mut self,
        s: &crate::Session,
        serving: u64,
        readback: u64,
        reads: AheadReads,
    ) -> Result<()> {
        let spans = AheadSpans::of(s, &reads, Site::CompletionTable, true);
        let route = AheadRoute::Behind { serving, readback };
        self.enqueue_spans(&mut LiveAheadOps(s), route, spans)
    }

    /// Enqueue a pipelined C1 round's completion frame and feedback sidecars on
    /// the readback stream, ordered behind `copied_event` (the 8-byte pending
    /// word copy) so the successor on the serving stream incurs zero added wait
    /// while all readbacks land in one single `stream_sync(readback_stream)`.
    pub(crate) fn enqueue_side(
        &mut self,
        s: &crate::Session,
        stream: u64,
        reads: AheadReads,
    ) -> Result<()> {
        let spans = AheadSpans::of(s, &reads, Site::CompletionTableAsync, false);
        self.enqueue_spans(&mut LiveAheadOps(s), AheadRoute::On(stream), spans)
    }

    /// Enqueue only the `proposal_confidence` DMA behind phase 1
    /// (`packed-proposal`) of a two-phase split speculative round.
    pub(crate) fn enqueue_confidence_only(
        &mut self,
        s: &crate::Session,
        stream: u64,
        frame: usize,
    ) -> Result<()> {
        self.confidence.ahead = None;
        if self.in_flight {
            return Ok(());
        }
        if let Ok(Some((_, src, len, mapped))) =
            crate::session::feedback_frame_span_and_mapped(s, "proposal_confidence", frame)
        {
            // A mapped-host `proposal_confidence` frame (`mmap` +
            // `cuMemHostRegister`) would run `cuMemcpyDtoHAsync` as a blocking
            // host-to-host copy on the calling thread; skip queuing it and let
            // the post-sync reader read straight from the host VA instead.
            if mapped {
                return Ok(());
            }
            self.in_flight = true;
            self.confidence.ahead = s.readback().enqueue_ahead(
                Site::FeedbackFrame,
                stream,
                &mut self.confidence.arena,
                src,
                len,
            )?;
        }
        Ok(())
    }

    /// Read `proposal_confidence` into `WaveAhead`'s reusable flat matrix
    /// (zero steady-state per-slot allocations). Returns `Ok(true)` when a
    /// buffer is declared and populated, `Ok(false)` when absent.
    pub(crate) fn read_confidence_into_buf(
        &mut self,
        s: &crate::Session,
        frame: usize,
        drafts: usize,
    ) -> Result<bool> {
        self.read_confidence_on_into_buf(s, None, frame, drafts)
    }

    /// [`Self::read_confidence_into_buf`] whose fallback/recopy path uses
    /// `side` (`Some(readback_stream)` for a pipelined C1 round).
    pub(crate) fn read_confidence_on_into_buf(
        &mut self,
        s: &crate::Session,
        side: Option<u64>,
        frame: usize,
        drafts: usize,
    ) -> Result<bool> {
        let source = crate::session::FeedbackSource::SideAhead {
            side,
            ahead: (!self.in_flight).then(|| self.confidence.take()).flatten(),
        };
        crate::session::read_proposal_confidence_into(
            s,
            frame,
            drafts,
            source,
            &mut self.confidence_buf,
        )
    }

    /// Read `completion_speculative_survival` into `WaveAhead`'s reusable flat
    /// matrix. Returns `Ok(true)` when declared and populated.
    pub(crate) fn read_survival_into_buf(
        &mut self,
        s: &crate::Session,
        frame: usize,
    ) -> Result<bool> {
        self.read_survival_on_into_buf(s, None, frame)
    }

    /// [`Self::read_survival_into_buf`] whose fallback/recopy path uses `side`.
    pub(crate) fn read_survival_on_into_buf(
        &mut self,
        s: &crate::Session,
        side: Option<u64>,
        frame: usize,
    ) -> Result<bool> {
        let source = crate::session::FeedbackSource::SideAhead {
            side,
            ahead: (!self.in_flight).then(|| self.survival.take()).flatten(),
        };
        crate::session::read_speculative_survival_into(s, frame, source, &mut self.survival_buf)
    }
}

impl<A> AheadSet<A> {
    /// Enqueue `spans` by `route`. Every earlier read-ahead is dropped first,
    /// so a read only ever judges this launch's copies; nothing is enqueued
    /// while an earlier copy is unproven.
    pub(crate) fn enqueue_spans<O: AheadOps<Token = A>>(
        &mut self,
        ops: &mut O,
        route: AheadRoute,
        spans: AheadSpans,
    ) -> Result<()> {
        let AheadSet {
            table,
            pending,
            confidence,
            survival,
            in_flight,
            ordered_behind,
            launched,
            ..
        } = self;
        *ordered_behind = false;
        let mut slots = [
            (table, spans.table),
            (pending, spans.pending),
            (confidence, spans.confidence),
            (survival, spans.survival),
        ];
        for (slot, _) in &mut slots {
            slot.ahead = None;
        }
        if *in_flight || slots.iter().all(|(_, span)| span.is_none()) {
            return Ok(());
        }
        let (stream, is_behind) = match route {
            AheadRoute::On(stream) => (stream, false),
            AheadRoute::Behind { serving, readback } => {
                let event = match *launched {
                    Some(event) => event,
                    None => *launched.insert(ops.event_create()?),
                };
                ops.event_record(event, serving)?;
                ops.stream_wait_event(readback, event)?;
                (readback, true)
            }
        };
        for (slot, span) in slots {
            let Some((site, src, len)) = span else {
                continue;
            };
            *in_flight = true;
            slot.ahead = ops.enqueue_ahead(site, stream, &mut slot.arena, src, len)?;
        }
        *ordered_behind = is_behind && *in_flight;
        Ok(())
    }

    /// Whether any read-ahead DMA copies are currently queued on a stream
    /// without a completed wait proving them landed.
    pub(crate) fn is_in_flight(&self) -> bool {
        self.in_flight
    }

    /// The wait an [`AheadRoute::Behind`] wave takes after its serving-stream
    /// wait returned `serving`: `readback` (the readback stream's wait) when
    /// that passed and copies are in flight, else `serving` itself. Its result
    /// is what [`Self::passed`] is given.
    pub(crate) fn readback_wait(
        &self,
        serving: Result<()>,
        readback: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        match serving {
            Ok(()) if self.in_flight => readback(),
            serving => serving,
        }
    }

    /// Wait for an [`AheadRoute::Behind`] wave's completion and readbacks.
    ///
    /// When `single_stream` is true and this launch's copies are `in_flight`
    /// and `ordered_behind` on the readback stream — which just executed
    /// `cuStreamWaitEvent(readback, launched)` after the graph and its
    /// post-launch events on the serving stream — synchronizing only `readback`
    /// proves both the serving-stream work and all read-ahead D2H copies in one
    /// `cuStreamSynchronize` and one watchdog arm/disarm instead of two.
    /// Otherwise falls back to synchronizing the serving stream first and then
    /// `readback` via [`Self::readback_wait`].
    pub(crate) fn wait_behind(
        &self,
        single_stream: bool,
        wait_serving: impl FnOnce() -> Result<()>,
        wait_readback: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        if single_stream && self.in_flight && self.ordered_behind {
            return wait_readback();
        }
        let serving = wait_serving();
        self.readback_wait(serving, wait_readback)
    }

    /// The wait on the stream returned; `ok` when it succeeded, so every
    /// enqueued copy has landed or never will. A failed wait leaves them in
    /// flight, and the read-ahead stays off.
    pub(crate) fn passed(&mut self, ok: bool) {
        self.in_flight &= !ok;
        self.ordered_behind = false;
    }

    /// Leak any pinned read-ahead arenas when a stop or failed stream wait
    /// leaves DMA copies unproven, so `cuMemFreeHost` never frees active DMA
    /// targets.
    pub(crate) fn leak_if_inflight(&mut self) {
        self.ordered_behind = false;
        if !self.in_flight {
            return;
        }
        for slot in [
            &mut self.table,
            &mut self.pending,
            &mut self.confidence,
            &mut self.survival,
        ] {
            slot.ahead = None;
            if let Some(arena) = slot.arena.take() {
                std::mem::forget(arena);
            }
        }
        self.in_flight = false;
    }

    /// The completion table's enqueued copy, taken once; `None` while a copy
    /// may still be in flight.
    pub(crate) fn table(&mut self) -> Option<(A, &mut Option<Pinned>)> {
        (!self.in_flight).then(|| self.table.take()).flatten()
    }

    /// The pending page's enqueued copies, taken once.
    pub(crate) fn pending(&mut self) -> Option<(A, &mut Option<Pinned>)> {
        (!self.in_flight).then(|| self.pending.take()).flatten()
    }

    /// The `proposal_confidence` frame's enqueued copies, taken once.
    pub(crate) fn confidence_ahead(&mut self) -> Option<(A, &mut Option<Pinned>)> {
        (!self.in_flight).then(|| self.confidence.take()).flatten()
    }

    /// The `completion_speculative_survival` frame's enqueued copies, taken once.
    pub(crate) fn survival_ahead(&mut self) -> Option<(A, &mut Option<Pinned>)> {
        (!self.in_flight).then(|| self.survival.take()).flatten()
    }

    pub(crate) fn take_confidence_matrix(&mut self) -> crate::session::FeedbackMatrix {
        std::mem::take(&mut self.confidence_buf)
    }

    pub(crate) fn confidence_buf_ref(&self) -> &crate::session::FeedbackMatrix {
        &self.confidence_buf
    }

    #[cfg(test)]
    pub(crate) fn set_test_confidence_row(&mut self, row: &[f32]) {
        self.confidence_buf.set_single_row(row);
    }

    pub(crate) fn take_survival_matrix(&mut self) -> crate::session::FeedbackMatrix {
        std::mem::take(&mut self.survival_buf)
    }

    pub(crate) fn restore_matrices(
        &mut self,
        confidence: Option<crate::session::FeedbackMatrix>,
        survival: Option<crate::session::FeedbackMatrix>,
    ) {
        if let Some(buf) = confidence {
            self.confidence_buf = buf;
        }
        if let Some(buf) = survival {
            self.survival_buf = buf;
        }
    }

    pub(crate) fn take_read_bufs(&mut self) -> (Vec<u8>, Vec<i64>) {
        (
            std::mem::take(&mut self.table_buf),
            std::mem::take(&mut self.pending_buf),
        )
    }

    pub(crate) fn restore_read_bufs(&mut self, table: Vec<u8>, pending: Vec<i64>) {
        self.table_buf = table;
        self.pending_buf = pending;
    }
}

impl crate::serve::Serving {
    /// Whether this rank consumes speculative feedback (`proposal_confidence`
    /// and `completion_speculative_survival`) for planning or diagnostics.
    ///
    /// In a multi-rank masked-decode world (`current_plan.masked_decode`), only
    /// rank 0 (the leader) plans `wide_round`, `legacy_round`, and `spec_round`;
    /// followers execute the carried world plan verbatim and fail closed if no
    /// exact plan was broadcast (`serve/launch.rs`). Skipping the two
    /// `Witness::Agree` feedback D2H transfers (2 copies each) and their
    /// per-lane EWMA updates on quiet masked followers saves 12 D2H DMAs/round
    /// across TP4 (43% of round D2H traffic) and cuts feedback PCIe
    /// relaxed-ordering recopy tail risk 4x with zero effect on any planned
    /// decision, staged byte, response token, or trace output.
    pub(crate) fn needs_spec_feedback(&self) -> bool {
        if self.is_leader() || !self.world {
            return true;
        }
        if self.trace_batch
            || self.trace_tokens
            || self.round_trace.is_some()
            || crate::planner_ledger::enabled()
        {
            return true;
        }
        !self
            .current_plan
            .as_ref()
            .is_some_and(|plan| plan.masked_decode)
    }

    /// The reads `decode_spec_group` takes for this plan: the completion
    /// table, the pending page, and the sidecars (confidence for a
    /// device-prefix round with confidence on, survival for a width above
    /// one). `want_feedback` false omits both sidecars, so quiet masked TP
    /// followers skip the `proposal_confidence` and
    /// `completion_speculative_survival` D2H copies they never consume.
    fn wave_reads(
        &self,
        plan: &crate::mtp_serve::RoundPlan,
        frame: usize,
        want_feedback: bool,
    ) -> AheadReads {
        AheadReads {
            frame,
            confidence: want_feedback && plan.named.device_prefix && self.mtp_confidence,
            survival: want_feedback && plan.named.graph.width > 1,
        }
    }

    /// Put this wave's readbacks, sidecars included, on the serving stream
    /// behind the launch just made.
    pub(crate) fn enqueue_wave_reads(
        &mut self,
        plan: &crate::mtp_serve::RoundPlan,
        frame: usize,
    ) -> Result<()> {
        let reads = self.wave_reads(plan, frame, true);
        self.wave_ahead.enqueue(&self.s, self.stream, reads)
    }

    /// Put this wave's readbacks on the readback stream, behind an event
    /// recorded on the serving stream after the launch just made. The caller
    /// waits the serving stream, then the readback stream
    /// ([`WaveAhead::readback_wait`]).
    pub(crate) fn enqueue_wave_reads_behind(
        &mut self,
        plan: &crate::mtp_serve::RoundPlan,
        frame: usize,
        want_feedback: bool,
    ) -> Result<()> {
        let reads = self.wave_reads(plan, frame, want_feedback);
        let (serving, readback) = (self.stream, self.readback_stream);
        self.wave_ahead
            .enqueue_behind(&self.s, serving, readback, reads)
    }

    /// Queue phase-2 readbacks (`completion_records`, `pending_words`, and
    /// optional `survival`) behind a split `packed-verify` launch without
    /// touching `proposal_confidence` (which phase 1 already read).
    pub(crate) fn enqueue_split_verify_reads(
        &mut self,
        frame: usize,
        survival: bool,
    ) -> Result<()> {
        let reads = AheadReads {
            frame,
            confidence: false,
            survival,
        };
        self.wave_ahead.enqueue(&self.s, self.stream, reads)
    }
}

#[cfg(test)]
mod feedback_skip_tests {
    use std::sync::Arc;

    #[test]
    fn needs_spec_feedback_skips_only_quiet_masked_followers() {
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);

        // Single-rank boot always needs feedback.
        serving.world = false;
        serving.rank = 1;
        serving.current_plan = Some(Arc::new(crate::launch_plan::StepPlan {
            masked_decode: true,
            ..crate::launch_plan::StepPlan::default()
        }));
        assert!(serving.needs_spec_feedback());

        // Multi-rank leader (rank 0) always needs feedback.
        serving.world = true;
        serving.rank = 0;
        assert!(serving.needs_spec_feedback());

        // Multi-rank quiet follower under masked_decode skips feedback.
        serving.rank = 2;
        assert!(!serving.needs_spec_feedback());

        // Without masked_decode (or with no installed plan), follower keeps feedback.
        serving.current_plan = Some(Arc::new(crate::launch_plan::StepPlan {
            masked_decode: false,
            ..crate::launch_plan::StepPlan::default()
        }));
        assert!(serving.needs_spec_feedback());
        serving.current_plan = None;
        assert!(serving.needs_spec_feedback());

        // Any diagnostic trace flag re-enables follower feedback.
        serving.current_plan = Some(Arc::new(crate::launch_plan::StepPlan {
            masked_decode: true,
            ..crate::launch_plan::StepPlan::default()
        }));
        assert!(!serving.needs_spec_feedback());
        serving.trace_batch = true;
        assert!(serving.needs_spec_feedback());
        serving.trace_batch = false;
        serving.trace_tokens = true;
        assert!(serving.needs_spec_feedback());
        serving.trace_tokens = false;
        assert!(!serving.needs_spec_feedback());
    }

    #[test]
    fn simd_feedback_decoders_preserve_values_and_exact_error_coordinates() {
        // drafts == capacity (full-width fast path)
        let vals: Vec<f32> = (0..(4 * 7)).map(|i| ((i % 10) as f32) / 10.0).collect();
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in &vals {
            raw.extend_from_slice(&v.to_ne_bytes());
        }
        let mut mat = crate::session::FeedbackMatrix::default();
        crate::session::decode_proposal_confidence_into(7, 7, &raw, &mut mat).unwrap();
        for slot in 0..4 {
            assert_eq!(mat.row(slot), Some(&vals[slot * 7..(slot + 1) * 7]));
        }

        // drafts < capacity (prefix slice path)
        crate::session::decode_proposal_confidence_into(7, 3, &raw, &mut mat).unwrap();
        for slot in 0..4 {
            assert_eq!(mat.row(slot), Some(&vals[slot * 7..slot * 7 + 3]));
        }

        // Invalid NaN / >1.0 value reports exact (slot, depth) and clears `mat`.
        for bad in [f32::NAN, f32::INFINITY, -0.01f32, 1.01f32] {
            let mut bad_raw = raw.clone();
            let off = (2 * 7 + 5) * 4;
            bad_raw[off..off + 4].copy_from_slice(&bad.to_ne_bytes());
            let err = crate::session::decode_proposal_confidence_into(7, 7, &bad_raw, &mut mat)
                .unwrap_err();
            let msg = format!("{err:#}");
            assert!(
                msg.contains("slot 2 depth 5"),
                "expected exact coordinates for {bad}, got: {msg}"
            );
            assert!(mat.row(0).is_none());
        }

        // Survival decoder preserves every word including negative sentinels.
        let surv_vals: Vec<f32> = (0..(4 * 7))
            .map(|i| if i % 7 >= 4 { -1.0 } else { 0.75 })
            .collect();
        let mut surv_raw = Vec::with_capacity(surv_vals.len() * 4);
        for &v in &surv_vals {
            surv_raw.extend_from_slice(&v.to_ne_bytes());
        }
        crate::session::decode_speculative_survival_into(7, &surv_raw, &mut mat);
        for slot in 0..4 {
            assert_eq!(mat.row(slot), Some(&surv_vals[slot * 7..(slot + 1) * 7]));
        }
    }
}

#[cfg(test)]
#[path = "wave_read_tests.rs"]
mod tests;
