//! The lane state types and their lifecycle helpers; moved out of `serve.rs` unchanged (wave 2).
use super::*;

/// When this lane's tokens became visible, independent of whether the client
/// is streaming. The buffered multi-rank front cannot expose client-side
/// first-token timing, so the rank measures it at the publication seam and
/// reports it in the reply's `ember` block.
#[derive(Debug, Default)]
pub(crate) struct LaneTiming {
    /// Tokens already accounted for, so a publication call that added none
    /// does not record a zero interval.
    pub(crate) seen: usize,
    pub(crate) first: Option<std::time::Instant>,
    pub(crate) last: Option<std::time::Instant>,
    /// Milliseconds between consecutive published tokens (excluding the first).
    pub(crate) itl_ms: Vec<f64>,
}

impl LaneTiming {
    /// Account for every token in `out` that was not visible at the previous
    /// call. A launch can publish more than one token (an accepted draft), so
    /// the count, not the call, is the clock's unit.
    pub(crate) fn note(&mut self, out_len: usize, now: std::time::Instant) {
        if out_len <= self.seen {
            return;
        }
        if self.first.is_none() {
            self.first = Some(now);
        }
        if let Some(last) = self.last {
            self.itl_ms
                .push(now.duration_since(last).as_secs_f64() * 1000.0);
        }
        self.last = Some(now);
        self.seen = out_len;
    }

    pub(crate) fn ttft_ms(&self, started: std::time::Instant) -> Option<f64> {
        self.first
            .map(|first| first.duration_since(started).as_secs_f64() * 1000.0)
    }
}

/// The host work of one prefill rung that is safe to issue before its launch:
/// the frame block the captured graph reads, and the H2D copies that fill it.
/// The graph launch itself stays at the boundary/plan.
pub(crate) struct PrefillRung {
    /// The unskipped writes for the launch, exactly the list the launch
    /// reports to the stage dump. The lane-scoped entries were copied at
    /// prebuild; every launch-wide entry also appears in `deferred`.
    pub(crate) writes: Vec<ember_core::frame::FrameWrite>,
    /// Writes another launch can replace between the proposal and this launch:
    /// the shared `state_*`/grammar rows, the executor-reserved
    /// `frame_index`/`submission_sequence`, and every whole-buffer scalar.
    /// Copied immediately before the launch.
    pub(crate) deferred: Vec<ember_core::frame::FrameWrite>,
}

/// A lane's staged prefill ladder, kept between decode boundaries.
///
/// The wave and serial paths build and drain it in one `prepare_live` call. A
/// continuous-admission join builds it at admission and executes exactly one
/// launch per boundary, so the running lanes stall by at most one prefill
/// chunk. The ladder itself is unchanged: same names, same windows, same
/// ordering, same per-launch staging.
pub(crate) struct PrefillState {
    pub(crate) frame: ember_core::Frame,
    pub(crate) reports: Vec<crate::contract_stage::Report>,
    pub(crate) next: usize,
    /// The first rung's frame block and H2D copies, issued while the previous
    /// step ran. `prefill_launch` consumes it instead of building and copying
    /// the same bytes on the boundary. `None` when the boot has no device, a
    /// CPU replay owns the ladder, or the prebuild failed.
    pub(crate) first_rung: Option<PrefillRung>,
    /// Whether this prefill stages no Engram rows (see `prepare_live`). The
    /// per-lane wave always sets it; the batched family sets it under the
    /// default `skip` and clears it only for the explicit
    /// pre- host-staging experiment. The serial wave
    /// stages no rows either: it runs `run_contract`, not this ladder
    /// .
    pub(crate) sentinel_staged: bool,
    /// The cohort size this lane's ladder was staged under. A refused restore
    /// hit re-stages the lane (`refuse_batch_state_transfer`) and must use the
    /// same number the first staging saw: it selects the lane's speculation arm
    /// and labels the trace, so a second staging with a different value could
    /// choose a different arm for the same lane.
    pub(crate) cohort: usize,
    /// The next rung's Engram frame, hashed and queued on the host while the
    /// current rung executes. The guard owns
    /// the mailbox ticket until the next launch takes it; dropping the state
    /// without a launch aborts the ticket.
    pub(crate) prearmed: Option<PrearmedEngram>,
    /// Whether this stored ladder runs to completion in one call.
    ///
    /// The lookahead's ticket ledger, staging frames and compact plane are one
    /// per package, not one per lane, so it may arm a successor only when that
    /// successor is the immediately following launch. A whole ladder (wave,
    /// completion, drained continuous run) has that property; the
    /// chunk-stepped continuous join (`prefill_joiner_turns`) interleaves a
    /// decode step between rungs, so it clears this to select the deferred
    /// arm (host gather, frame copy at the rung's own launch); the captured
    /// mailbox is now only the opt-out and the busy-slot fallback
    /// .
    pub(crate) whole_ladder: bool,
    /// This ladder's locked arena for its rungs' H2D copies. It is allocated
    /// on the first rung and dropped with the ladder, so one request's bytes
    /// never outlive its prefill.
    pub(crate) staging: staging::PrefillStage,
}

/// One next-rung Engram delivery armed by the prefill lookahead.
pub(crate) enum PrearmedEngram {
    /// A whole ladder's arm: the frame is staged and its HtoD is queued.
    Staged {
        graph: String,
        sequence: i64,
        guard: crate::engram_delivery::EngramTicketGuard,
    },
    /// A chunk-stepped join's arm: the rows are gathered on the host, and the
    /// frame's HtoD is queued at the rung's own launch.
    Gathered {
        graph: String,
        sequence: i64,
        pending: crate::engram_delivery::PendingPrefetch,
    },
}

impl PrearmedEngram {
    /// Whether this arm was made for `graph` at `sequence`.
    pub(crate) fn names(&self, graph: &str, sequence: i64) -> bool {
        match self {
            Self::Staged {
                graph: armed_graph,
                sequence: armed_sequence,
                ..
            }
            | Self::Gathered {
                graph: armed_graph,
                sequence: armed_sequence,
                ..
            } => armed_graph == graph && *armed_sequence == sequence,
        }
    }
}

/// One MTP lane's completed prefill and the checkpoint it left.
///
/// `cache_boundary` is the page boundary the finalizer may advertise for a
/// fresh store: the admitted prefix for a hit, or the snapshot row's endpoint
/// for a request that took the store ladder. Zero means no row holds a
/// restorable endpoint.
pub(crate) struct MtpPrefill {
    pub(crate) lane: crate::mtp_serve::ServingLane,
    pub(crate) launches: usize,
    pub(crate) cache_boundary: usize,
    /// The resume the ladder actually ran under. A refused restore on a boot
    /// that owns its whole page window re-stages as a full prefill, so the
    /// caller must report `prefix_len = 0` and close the hit ticket as a
    /// refusal.
    pub(crate) resume: crate::contract_stage::Resume,
    /// Whether the admitted hit's restore row was refused and the ladder
    /// re-ran as a full prefill.
    pub(crate) hit_refused: bool,
}

/// One MTP rung's state-transfer row was not this request's.
pub(crate) struct MtpStateRefusal {
    pub(crate) kind: u64,
    pub(crate) refusal: StateTransferRefusal,
    pub(crate) graph: String,
}

/// One MTP lane's publisher ladder, staged but not launched.
///
/// A continuous-admission join must report its restore state before any rung
/// runs: the step plan is the world's only agreement point, and a rank whose
/// cache missed has to be demoted before the first suffix prefill (the dense
/// two-boundary handshake. The frame and reports are the same
/// ones `mtp_prefill_lane` launches; keeping them here lets the plan price the
/// ladder and lets `demote_join_hit` drop it without a device launch.
pub(crate) struct MtpPrefillState {
    pub(crate) frame: ember_core::Frame,
    pub(crate) reports: Vec<crate::contract_stage::Report>,
    pub(crate) next: usize,
    /// Index of the last suffix prefill; its record is the lane's admission.
    pub(crate) last_prefill: usize,
    pub(crate) resume: crate::contract_stage::Resume,
    pub(crate) slot: i64,
    pub(crate) state_slot: i64,
    pub(crate) execution_rows: u64,
    pub(crate) prompt_len: usize,
    pub(crate) budget: u32,
    pub(crate) eos: EosPolicy,
    pub(crate) host_stop: bool,
    pub(crate) cache_boundary: usize,
    pub(crate) admission: Option<ember_core::mtp::Record>,
    pub(crate) first_token: i64,
    /// The compact Engram rows each report's launch stages. The plan needs the
    /// count to agree, and a staged rung cannot recompute it from a graph the
    /// snapshot rungs do not consume.
    pub(crate) engram_rows: Vec<usize>,
    /// The next rung's Engram frame, hashed and queued on the host while the
    /// current rung executes — the same lookahead the dense ladder takes
    /// . The guard owns the mailbox ticket until the next launch
    /// takes it; dropping the state without a launch aborts the ticket.
    pub(crate) prearmed: Option<PrearmedEngram>,
    /// Whether this stored ladder runs to completion in one call.
    ///
    /// The lookahead's ticket ledger, staging frames and compact plane are one
    /// per package, not one per lane, so it may arm a successor only when that
    /// successor is the immediately following launch. A whole ladder (the
    /// serial `run_mtp` prefill, the wave and drained-join paths) has that
    /// property; the chunk-stepped continuous join (`prefill_joiner_turns`)
    /// interleaves decode steps between rungs, so it clears this to select the
    /// deferred arm (host gather, frame copy at the rung's own launch); the
    /// captured mailbox is now only the opt-out and the busy-slot fallback
    /// .
    pub(crate) whole_ladder: bool,
    /// The cohort the ladder was staged under, for the same refusal decisions
    /// the dense `PrefillState` makes.
    pub(crate) cohort: usize,
    /// Whether this ladder is the replacement full prefill of a refused hit.
    pub(crate) hit_refused: bool,
    /// The state-transfer row the last launched rung read back as not this
    /// request's. The caller stops the ladder and applies the dense refusal
    /// rule (`refuse_batch_state_transfer` / the single-path re-plan).
    pub(crate) refusal: Option<MtpStateRefusal>,
}
/// The per-request numbers a lane accumulates for the `[ request ]` line and
/// the per-request histograms.
///
/// Zero until the stage that measures it runs, so a lane that never prefilled or
/// never decoded still reports a well-formed record (`prefill_us 0`,
/// `widths 0-0`). Every value is rank-local; the line names the rank and the
/// four ranks agree on the counts, not on the clocks.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct RequestTiming {
    /// When the front queued this request. `None` for a row admitted without a
    /// queue stamp (a test, or a path that never queued), which reports a zero
    /// queue wait.
    pub(crate) enqueued_at: Option<std::time::Instant>,
    /// The first prefill rung's start; the ladder's wall time runs to the rung
    /// that empties it.
    pub(crate) prefill_started: Option<std::time::Instant>,
    pub(crate) prefill_us: u64,
    /// Dense step widths this lane ran in; `0` means it never decoded.
    pub(crate) width_min: u16,
    pub(crate) width_max: u16,
}

impl RequestTiming {
    /// Account for one dense step of `width` lanes that this lane ran in.
    pub(crate) fn note_width(&mut self, width: u16) {
        if width == 0 {
            return;
        }
        self.width_min = if self.width_min == 0 {
            width
        } else {
            self.width_min.min(width)
        };
        self.width_max = self.width_max.max(width);
    }
}

/// One finished lane's rendered answer.
pub(crate) struct LaneFinished {
    /// The buffered reply body. A non-streaming lane writes it whole; a
    /// streaming lane's terminal frames are built from the same values.
    pub(crate) body: serde_json::Value,
    /// The `[ request ]` line's finish label: the chat `finish_reason`, the
    /// Anthropic `stop_reason`, or the Responses status mapped by
    /// [`reply_finish`] (`completed` → `stop`, `incomplete` → `length`), the
    /// same word the single path logs.
    pub(crate) finish: String,
    /// A protocol stream's terminal event pair. `None` is the chat shape, whose
    /// tail (`write_sse_tail`) and `[DONE]` sentinel are rendered at the
    /// publication seam.
    pub(crate) tail: Option<Vec<protocols::SseFrame>>,
}

/// The wire shape one batch lane answers with.
///
/// The wave admits one internal chat request per lane for all three shapes; the
/// shape decides only how the lane's bytes are rendered and which error
/// envelope a terminal frame or body uses. A lane never mixes shapes: its
/// stream state is created once, on first publication, from the admitted
/// restore (so an Anthropic `message_start` reports the count the wave kept).
pub(crate) enum LaneReply {
    /// `/v1/chat/completions`: chat chunks, the buffered chat body.
    Chat,
    Messages {
        plan: MessagesPlan,
        /// The SSE lifecycle, built on first publication so the start frame
        /// reads the post-plan restore.
        stream: Option<protocols::MessagesStream>,
    },
    Responses {
        plan: ResponsesPlan,
        stream: Option<protocols::ResponsesStream>,
    },
}

impl LaneReply {
    /// The error envelope and stream framing this lane's failures use.
    pub(crate) fn protocol(&self) -> WireProtocol {
        match self {
            Self::Chat => WireProtocol::Chat,
            Self::Messages { .. } => WireProtocol::Messages,
            Self::Responses { .. } => WireProtocol::Responses,
        }
    }

    /// The PX3 route this lane's prefix decision names.
    pub(crate) fn prefix_route(&self) -> PrefixRoute {
        match self {
            Self::Chat => PrefixRoute::ChatCompletions,
            Self::Messages { .. } => PrefixRoute::Messages,
            Self::Responses { .. } => PrefixRoute::Responses,
        }
    }
}

/// One request living across the prefill and the decode batch: everything a decode
/// step needs, plus the socket its answer goes to.
pub(crate) struct Live {
    /// **The lane's only client writer.** Every client-visible byte goes through
    /// this sink's choke point; its internals are private to `lane_sink`, so no
    /// reply route in this module can reach the socket directly.
    pub(crate) sink: LaneSink,
    /// The request the lane's render and reply transforms read. For a chat lane
    /// it is the client's body; for `/v1/messages` and `/v1/responses` it is the
    /// canonical chat body the seam normalized the request into, so `stop`,
    /// sampling and tool replay have one spelling on the wave path.
    pub(crate) req: serde_json::Value,
    /// The wire shape this lane answers with.
    pub(crate) reply: LaneReply,
    pub(crate) ids: Vec<u32>,
    pub(crate) budget: u32,
    /// Whether a sampled terminal id ends this lane (`ignore_eos`/`min_tokens`).
    pub(crate) eos: EosPolicy,
    /// Validated token-stop sequences (`stop_token_ids` and
    /// `stop_token_sequences`). A one-id sequence is terminal; a longer one is
    /// matched against the published tail.
    pub(crate) token_stops: Vec<Vec<u32>>,
    /// The append-only hold-back for `token_stops`: only tokens that cannot
    /// start a stop sequence have been appended to `out`.
    pub(crate) holdback: TokenHoldback,
    pub(crate) sampling: ember_core::stage::Sampling,
    pub(crate) out: Vec<u32>,
    /// First token and inter-token timing, reported in `ember` so a buffered
    /// multi-rank reply still carries the prefill/decode split.
    pub(crate) timing: LaneTiming,
    pub(crate) logprobs: Option<ChatLogprobRequest>,
    pub(crate) logprob_entries: Vec<TokenLogprob>,
    pub(crate) stream_logprobs: StreamLogprobs,
    pub(crate) grammar: Option<crate::grammar_serve::GrammarLane>,
    /// Whether the answer is a grammar-constrained tool call. Its JSON is the
    /// protocol payload, not prose, so no content delta is streamed.
    pub(crate) tool: bool,
    /// The native-family parser lane, when this request declared tools on a
    /// package whose own template owns the tool syntax. Lane-local state: no
    /// sibling can see or advance it.
    pub(crate) native: Option<NativeStream>,
    /// Whether reasoning is expected, and whether its close marker was seen.
    pub(crate) reasoning_expected: bool,
    pub(crate) logprob_answer_started: bool,
    pub(crate) streaming: bool,
    pub(crate) sent: usize,
    /// The append-only text pipeline: decoded visible text, answer boundary,
    /// stop and close-marker cursors. Publication costs new token bytes, not
    /// the whole prefix, on every streaming route.
    pub(crate) publication: PublicationState,
    /// Bytes of `delta.reasoning_content` already published for this lane. The
    /// reasoning region is the visible prefix before the close marker; its
    /// cursor is independent of `sent`, which counts answer bytes.
    pub(crate) reasoning_sent: usize,
    /// The pre-token keep-alive interval for this lane's writer, captured when
    /// the wave commits the header (`--sse-keepalive`; zero disables it). It is
    /// read only when the writer must be attached at release or at the first
    /// byte, so a lane that misses both seams still writes keep-alives.
    pub(crate) stream_keepalive: std::time::Duration,
    pub(crate) gone: bool,
    pub(crate) resume: crate::contract_stage::Resume,
    /// The last page boundary whose state this request's snapshot row holds,
    /// or `0` when the turn has none. It starts at the restored prefix, a
    /// session-ladder snapshot after a decode advances it, and a refused
    /// snapshot clears it: the launch may have advanced the row, so keeping an
    /// earlier boundary would let the finalizer key an entry to a row holding
    /// a later state. At completion the entry may grow only to this boundary;
    /// every token after it has no exact state row.
    pub(crate) cache_boundary: usize,
    /// The last whole page at or before the last token a replay of this
    /// conversation reproduces ([`session_prompt_span`]). The finalizer refuses
    /// a boundary past it; it is fixed by the prompt, so it never moves during
    /// the lane.
    pub(crate) session_boundary: usize,
    /// The PX2 ticket this lane's admission issued. It closes on the lane's
    /// confirmed completion or on its release; a failed wave releases it.
    pub(crate) prefix_ticket: Option<Ticket>,
    /// The admitted hit this lane refused because the restore's completion row
    /// was not this request's. The replacement full prefill completed, so the
    /// hit ticket closes as a `release` and the replacement store is offered
    /// without a miss claim (`finish_prefix_refused`). A hit ticket may only be
    /// reported as a hit (`prefix_hook` I4), and the batch finalizer otherwise
    /// keys on `resume.prefix_len`, which a re-plan has already zeroed.
    pub(crate) hit_refused: bool,
    /// The decision the lane's reply reports.
    pub(crate) prefix_view: Option<PrefixDecisionView>,
    pub(crate) pages: Vec<i32>,
    /// The pool lease behind `pages`. Dropping the lane returns the pages; the
    /// legacy path has no lease and keeps its static slice. Its tag is read at
    /// every launch; otherwise it is held for its `Drop`.
    pub(crate) pool_lease: Option<PageLease>,
    /// The ownership tag of the restored prefix half, captured by
    /// [`Serving::stage_batch`] from the pinned source entry (zero on a miss or
    /// a static window). A launch must not look this up in `cached`: the wave
    /// driver moves `cached` out for the duration of `decode_or_abandon`, so a
    /// launch-time lookup would see an empty ring and capture zero for a hit.
    pub(crate) prefix_tag: u64,
    /// The request slot this lane owns: the runtime keys its per-slot state (pending
    /// token, completion record, page-table row) by it, and a batch row carries it as
    /// a value.
    pub(crate) slot: i64,
    pub(crate) state_slot: i64,
    pub(crate) pending: i64,
    pub(crate) stopped: bool,
    pub(crate) done: bool,
    /// Why this lane ended at length although its `max_tokens` budget did not
    /// run out: the pooled page window could not grow (an exhausted KV pool).
    /// Reported as `ember.finish_detail` on the buffered body and the SSE tail.
    pub(crate) finish_detail: Option<&'static str>,
    /// Decode steps this lane has taken. The budget bounds steps, not just the tokens
    /// kept: a greedy sampler that repeats a token produces no new text, so a
    /// token-count check alone never ends the lane.
    pub(crate) steps: u32,
    pub(crate) started: std::time::Instant,
    /// The front's identity for this lane. It is the source for the ids and
    /// timestamps every renderer mints, including the tool-call id
    /// `chat_reply` adds after the answer is parsed.
    pub(crate) stamp: RequestStamp,
    /// The chunk fields this lane's stream carries (`id`/`created`/`model`),
    /// built once at admission so every chunk - and the tail - shares them.
    pub(crate) chunk: ChunkMeta,
    /// Whether the first content delta (with `role`) has been sent yet.
    pub(crate) sent_role: bool,
    /// Whether this lane's stream asked for a usage chunk before `[DONE]`.
    pub(crate) include_usage: bool,
    /// The ABI-4 host lane when this request is served by captured speculative
    /// rounds. `None` means the dense decode ladder; the batch decode step
    /// partitions the two and runs each lane's own state machine.
    pub(crate) mtp: Option<crate::mtp_serve::ServingLane>,
    /// Publisher-ladder launches this lane's MTP prefill took. The step plan's
    /// `PrefillReport.launched` carries it: an MTP join is *already launched*
    /// when its first boundary report is submitted, so a world prefix
    /// disagreement must fail the step typed rather than re-stage a ladder
    /// whose suffix prefill has run.
    pub(crate) mtp_launches: usize,
    /// A per-lane failure discovered during a concurrent speculative wave.
    /// Unlike a wave-wide error it is answered for this lane only, so siblings
    /// keep decoding and keep their committed prefixes.
    pub(crate) failure: Option<anyhow::Error>,
    /// A `/v1/completions` choice lane: its shared request-level answer and
    /// the index/text this lane owns. `None` is the existing chat lane.
    pub(crate) completion: Option<CompletionLane>,
    /// Tokens this lane sampled, including a terminal stop id the answer does
    /// not publish. A speculative lane's device counter also includes the tail
    /// it committed after an honored stop, so usage reads
    /// [`Live::usage_generated`], which prefers the sidecar's logical count.
    pub(crate) generated: usize,
    /// A staged prefill ladder a continuous-admission join has not finished.
    /// `None` on every other lane and after the ladder's last launch.
    pub(crate) prefill: Option<Box<PrefillState>>,
    /// Queue wait, prefill span and dense step widths for the per-request line
    /// and histograms. Zero until each stage runs; costs no clock read of its
    /// own (the two prefill stamps and the width compares ride stages that
    /// already run).
    pub(crate) per_request: RequestTiming,
    /// A staged MTP publisher ladder a continuous-admission join has not
    /// launched. The steady-state plan advances one rung per boundary (it
    /// slices only a dense ladder); `None` when the lane is not an MTP join
    /// or after its last rung. A demotion drops it before any launch.
    pub(crate) mtp_prefill: Option<Box<MtpPrefillState>>,
    /// The arm this lane's **prefill** staged. It is a request fact, not the
    /// decode step's arm: a lane that admitted alone and later joins a dense
    /// wave keeps the row its speculative prefill wrote even after it drops
    /// the sidecar for the rest of the request ([`demote_dense_wave`]). The
    /// session finalizer stamps the entry with this arm, so the row it
    /// advertises stays the arm the transfer actually wrote.
    pub(crate) state_arm: StateArm,
    /// The arm whose prefill wrote the checkpoint this lane's admitted hit
    /// reads (`None` on a miss). A dense-staged row is only safe for a lane
    /// whose own prefill will run dense; [`Serving::prefill_stage_ladder`]
    /// keeps that promise when the cohort later shrinks.
    pub(crate) checkpoint_arm: Option<StateArm>,
    /// The prefill cohort size this lane was staged with. With the cohort mask
    /// off, `> 1` means the arm policy chose dense by construction
    /// (`ArmReason::MultiLane`); with the mask on, the staged arm
    /// (`state_arm`) determines which checkpoint can be stored.
    pub(crate) prefill_cohort: usize,
    /// Lowers `ember_active_requests` when the lane finishes, is cancelled or
    /// the wave aborts. Held for its `Drop`.
    #[allow(dead_code)]
    pub(crate) active: Option<ActiveRequests>,
}

impl Live {
    /// Whether a rank-local world fact is still waiting for its step plan. A
    /// lane in this state is not finished, answered or freed: the plan that
    /// carries the fact releases or retires it.
    pub(crate) fn holds_world_fact(&self) -> bool {
        self.sink.is_held()
    }

    /// Whether this rank read the lane's restore/init completion row back as
    /// not this request's.
    pub(crate) fn restore_refused(&self) -> bool {
        self.sink.holds(LaneFact::RestoreRefused)
    }

    /// The tokens this lane's gated usage counts: everything it sampled up to
    /// and including its honored stop.
    ///
    /// A speculative lane stages `admission_eos_count = 0`, so the device keeps
    /// emitting after a stop the host honors; [`Live::generated`] is that device
    /// counter and includes the tail. The sidecar's [`ember_core::mtp::Lane::usage`]
    /// is the logical count the client can see. A dense lane has no sidecar and
    /// its counter is already logical.
    pub(crate) fn usage_generated(&self) -> usize {
        self.mtp
            .as_ref()
            .map_or(self.generated, |lane| lane.lane.usage)
    }
}

/// A CUDA event owned by the launch that recorded it.
///
/// The drain waits on this event and orders the readback stream behind it. The
/// event is destroyed exactly once, when the [`DenseInflight`] that owns it is
/// dropped, on every path: a committed step, a refused prefetch, the
/// `dense_inflight = None` clear, and every `?` exit from the drain. Owning an
/// `Rc<Cuda>` rather than borrowing `Serving` is what lets `Drop` run after a
/// `&mut self` method has returned; it also keeps the context alive if a stored
/// inflight outlives the session field's drop order.
pub(crate) struct DenseEvent {
    /// Taken by `destroy`, so the event is released once and only once.
    pub(crate) event: Option<u64>,
    pub(crate) owner: DenseEventOwner,
}

pub(crate) enum DenseEventOwner {
    Cuda(Rc<ember_cuda::Cuda>),
    /// Test-only probe: counts destroys instead of calling the driver, so the
    /// drop contract is covered on a host without a CUDA context. `record_fails`
    /// models a failed `event_record` without a GPU.
    #[cfg(test)]
    Probe {
        counter: Arc<std::sync::atomic::AtomicUsize>,
        waits: Arc<std::sync::atomic::AtomicUsize>,
        record_fails: bool,
    },
    /// Test-only probe for a device event the stop cannot complete: `query`
    /// reports "not ready" until the process is stopped and `wait` never
    /// returns. The four-rank idle-stop test uses it to model a prefetched
    /// successor blocked behind a device-side wait.
    #[cfg(test)]
    Blocking {
        entered: Arc<std::sync::atomic::AtomicBool>,
    },
}

impl DenseEventOwner {
    pub(crate) fn record(&self, event: u64, stream: u64) -> Result<()> {
        match self {
            DenseEventOwner::Cuda(cuda) => cuda.event_record(event, stream),
            #[cfg(test)]
            DenseEventOwner::Probe { record_fails, .. } => {
                if *record_fails {
                    anyhow::bail!("injected event_record failure");
                }
                Ok(())
            }
            #[cfg(test)]
            DenseEventOwner::Blocking { .. } => Ok(()),
        }
    }

    pub(crate) fn destroy(&self, event: u64) {
        match self {
            DenseEventOwner::Cuda(cuda) => {
                let _ = cuda.event_destroy(event);
            }
            #[cfg(test)]
            DenseEventOwner::Probe { counter, .. } => {
                counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
            #[cfg(test)]
            DenseEventOwner::Blocking { .. } => {}
        }
    }

    /// Wait for this event's launch to finish. A probe counts the wait so the
    /// ownership fence is testable without a CUDA context.
    pub(crate) fn wait(&self, event: u64) -> Result<()> {
        match self {
            DenseEventOwner::Cuda(cuda) => cuda.event_sync(event),
            #[cfg(test)]
            DenseEventOwner::Probe { waits, .. } => {
                waits.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(())
            }
            #[cfg(test)]
            DenseEventOwner::Blocking { entered } => {
                if !entered.swap(true, std::sync::atomic::Ordering::SeqCst) {
                    println!("FENCE-READY");
                    use std::io::Write;
                    let _ = std::io::stdout().flush();
                }
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
        }
    }

    /// Whether the event's launch has completed, without waiting.
    pub(crate) fn query(&self, event: u64) -> Result<bool> {
        match self {
            DenseEventOwner::Cuda(cuda) => cuda.event_query(event),
            #[cfg(test)]
            DenseEventOwner::Probe { waits, .. } => {
                // The fence observes a probe's completion by polling; count it
                // as the one wait the ownership fence promises.
                waits.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(true)
            }
            #[cfg(test)]
            DenseEventOwner::Blocking { entered } => {
                if !entered.swap(true, std::sync::atomic::Ordering::SeqCst) {
                    println!("FENCE-READY");
                    use std::io::Write;
                    let _ = std::io::stdout().flush();
                }
                Ok(false)
            }
        }
    }

    /// Device nanoseconds between two recorded events, or `None` when the pair
    /// cannot be read. A probe has no device clock, so it answers `None` and
    /// the sampler's arithmetic is covered by the pure module tests instead.
    pub(crate) fn elapsed_ns(&self, start: u64, end: u64) -> Option<u64> {
        match self {
            DenseEventOwner::Cuda(cuda) => cuda
                .event_elapsed_ms(start, end)
                .ok()
                .map(|ms| (f64::from(ms) * 1_000_000.0).round() as u64),
            #[cfg(test)]
            DenseEventOwner::Probe { .. } => None,
            // A blocking probe has no device clock either; it models a launch
            // whose query never reports ready (the four-rank stop test).
            #[cfg(test)]
            DenseEventOwner::Blocking { .. } => None,
        }
    }
}

impl DenseEvent {
    /// Create an event for a launch on `cuda`. A failed create returns no guard
    /// and therefore nothing to destroy.
    pub(crate) fn new(cuda: Rc<ember_cuda::Cuda>) -> Result<Self> {
        let event = cuda.event_create()?;
        Ok(Self {
            event: Some(event),
            owner: DenseEventOwner::Cuda(cuda),
        })
    }

    /// Record the event after the launch. A failed record still leaves the
    /// event owned by this guard, so its `Drop` destroys it.
    pub(crate) fn record(&self, stream: u64) -> Result<()> {
        self.owner.record(self.handle(), stream)
    }

    /// Wait for the launch this event was recorded behind. The event is owned
    /// by the [`DenseInflight`] so the context outlives the wait.
    pub(crate) fn wait(&self) -> Result<()> {
        self.owner.wait(self.handle())
    }

    /// Device nanoseconds from `start` to this event, or `None` when the pair
    /// is not readable (a CPU probe, or a driver that refused the query).
    ///
    /// Both events must be recorded on streams of the same context; the step
    /// timeline records its pair on the serving stream around one launch and
    /// keeps the previous step's end event alive for exactly this call.
    pub(crate) fn elapsed_since(&self, start: &DenseEvent) -> Option<u64> {
        self.owner.elapsed_ns(start.handle(), self.handle())
    }

    /// Wait for the launch, or return `false` as soon as a SIGINT stop is
    /// requested.
    ///
    /// The fences use this instead of [`Self::wait`]: a prefetched successor
    /// can be blocked behind a device-side wait (an Engram mailbox, a graph
    /// that never retires), and `cuEventSynchronize` cannot be woken by the
    /// stop. The poll starts at 50 µs and backs off to 1 ms, so a launch that
    /// is about to complete costs one query and the steady state wakes the
    /// thread 1000 times/s, not in a spin. `false` means *no proof of
    /// completion*: the caller must not free the launch's staging frames or
    /// recycle its rows' pages.
    pub(crate) fn wait_until_stop(&self) -> Result<bool> {
        let mut pause = std::time::Duration::from_micros(50);
        loop {
            // Query first: a launch that has demonstrably completed is safe to
            // release even while the rank is stopping, and leaking it would
            // freeze the pool for no reason. Only a launch that is still
            // running when the flag is seen is abandoned.
            if self.query()? {
                return Ok(true);
            }
            if crate::serve::shutdown::requested() {
                return Ok(false);
            }
            std::thread::sleep(pause);
            pause = (pause * 2).min(std::time::Duration::from_millis(1));
        }
    }

    /// Whether the launch has completed, without waiting.
    pub(crate) fn query(&self) -> Result<bool> {
        self.owner.query(self.handle())
    }

    pub(crate) fn handle(&self) -> u64 {
        self.event.expect("a live dense event has a handle")
    }

    /// Release the event before `Drop` runs. Idempotent.
    pub(crate) fn destroy(&mut self) {
        if let Some(event) = self.event.take() {
            self.owner.destroy(event);
        }
    }

    #[cfg(test)]
    pub(crate) fn probe(counter: Arc<std::sync::atomic::AtomicUsize>) -> Self {
        Self::probe_with(counter, false)
    }

    #[cfg(test)]
    pub(crate) fn probe_failing(counter: Arc<std::sync::atomic::AtomicUsize>) -> Self {
        Self::probe_with(counter, true)
    }

    #[cfg(test)]
    pub(crate) fn probe_with(
        counter: Arc<std::sync::atomic::AtomicUsize>,
        record_fails: bool,
    ) -> Self {
        Self {
            event: Some(1),
            owner: DenseEventOwner::Probe {
                counter,
                waits: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                record_fails,
            },
        }
    }

    #[cfg(test)]
    pub(crate) fn probe_counting(
        counter: Arc<std::sync::atomic::AtomicUsize>,
        waits: Arc<std::sync::atomic::AtomicUsize>,
    ) -> Self {
        Self {
            event: Some(1),
            owner: DenseEventOwner::Probe {
                counter,
                waits,
                record_fails: false,
            },
        }
    }

    /// A never-completing event for the idle-stop fence regression. `query`
    /// prints `FENCE-READY` once, so the test parent can prove the rank is
    /// inside the fence before it sends SIGINT.
    #[cfg(test)]
    pub(crate) fn blocking_probe(entered: Arc<std::sync::atomic::AtomicBool>) -> Self {
        Self {
            event: Some(1),
            owner: DenseEventOwner::Blocking { entered },
        }
    }
}

impl Drop for DenseEvent {
    fn drop(&mut self) {
        self.destroy();
    }
}

/// The event pair one dense launch recorded for the sampled step timeline.
///
/// The pair is owned by the launch record so a prefetched successor can record
/// its own pair without overwriting this step's begin event (the reason the
/// events are per launch and not a pair of serving-wide handles). If the launch
/// record is dropped without [`Self::finish`] taking the events — a fenced
/// prefetch, a failed successor, a `dense_inflight = None` clear — the shared
/// gap flag tells the next sample that the idle gap spans a step whose end is
/// unknown, and the sample reports `idle_ns: None` instead of a wrong number.
pub(crate) struct DenseTimelineStep {
    pub(crate) begin: Option<DenseEvent>,
    pub(crate) end: Option<DenseEvent>,
    pub(crate) gate_ns: u64,
    pub(crate) events_ok: bool,
    pub(crate) gap: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl DenseTimelineStep {
    /// Take the pair for one sample. `None` when the events were never armed;
    /// `Some((begin, end, gate_ns, events_ok))` otherwise. Both events are
    /// moved out, so this record's `Drop` does not mark a gap.
    pub(crate) fn finish(mut self) -> Option<(DenseEvent, DenseEvent, u64, bool)> {
        let begin = self.begin.take()?;
        let end = self.end.take()?;
        Some((begin, end, self.gate_ns, self.events_ok))
    }
}

impl Drop for DenseTimelineStep {
    fn drop(&mut self) {
        // An armed launch whose end event is still owned was never drained:
        // the next idle gap cannot be measured from its completion.
        if self.end.is_some() {
            self.gap.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// One dense decode launch that has been enqueued but not yet committed.
///
/// The next step is launched before this step's completion rows are read and
/// committed, so the device computes it while the host does the previous
/// step's readback and token sink. `sequence` is the launch's
/// `submission_sequence`, the per-step generation the graph writes into every
/// record header: a row whose header names another sequence is a later launch's
/// row and must not be committed for this one. `frame` is the completion-table
/// frame this launch was staged with, so the readback never depends on the
/// device's current `frame_index` (the prefetched launch already advanced it).
pub(crate) struct DenseInflight {
    pub(crate) sequence: i64,
    pub(crate) frame: usize,
    /// Physical request slots, in launch row order.
    pub(crate) slots: Vec<i64>,
    /// The request generation staged for each row. A reused slot answers a
    /// different request, so its late row must be dropped by identity, not
    /// committed to the replacement.
    pub(crate) generations: Vec<i64>,
    /// The expected page tag of each row's restored prefix half, parallel to
    /// `slots`. Zero for a miss or a legacy static window. The source cache
    /// entry's lease owns these pages.
    pub(crate) prefix_tags: Vec<u64>,
    /// The expected page tag of each row's own suffix lease, parallel to
    /// `slots`. A page re-leased after this launch carries a different tag, so
    /// committing the row would publish a token read from another owner.
    pub(crate) lease_tags: Vec<u64>,
    /// The serving-stream event recorded just after this launch. The drain waits
    /// on this rather than the stream, so a later prefetched launch is not part
    /// of the wait. The guard destroys the event when this inflight is dropped.
    pub(crate) event: Option<DenseEvent>,
    /// The sampled step timeline's event pair for this launch, `None` unless
    /// `EMBER_STEP_TIMELINE` is on. Kept separate from `event` so the wait path
    /// (and its exact lifecycle) is unchanged; the drain reads it after the
    /// wait and retires its end event for the next idle gap.
    pub(crate) timeline: Option<DenseTimelineStep>,
    /// Owns this launch's Engram ticket. `finish_engram_after` consumes the
    /// ticket on a normal drain; dropping this record without that finish (a
    /// failed lookahead prefetch, a fence, a pipelined group returned by
    /// `restore_dense_groups`) aborts it, so the next request's `finish` never
    /// pops another launch's ticket.
    #[allow(dead_code)]
    pub(crate) engram: Option<crate::engram_delivery::EngramTicketGuard>,
    /// Host source buffers for an asynchronous staging pass. The H2D copies are
    /// queued behind the committed launch, so these must outlive this struct's
    /// first drain; dropping them earlier would let CUDA read freed memory.
    #[allow(dead_code)]
    pub(crate) staged: Option<ember_core::Frame>,
    pub(crate) plan_us: u64,
    pub(crate) stage_us: u64,
    pub(crate) build_us: u64,
    pub(crate) launch_us: u64,
}

impl DenseInflight {
    /// The launch row for `lane`, or `None` when this launch did not stage it
    /// (it finished at the previous commit, or its slot was reused).
    pub(crate) fn row_for(&self, lane: &Live) -> Option<usize> {
        self.slots
            .iter()
            .zip(&self.generations)
            .position(|(&slot, &generation)| {
                slot == lane.slot && generation == lane.resume.generation
            })
    }

    /// Whether every lane in `lanes` has a row in this launch. A new admission
    /// or a reused slot fails this, and the drain must not prefetch another
    /// step across that boundary.
    pub(crate) fn covers(&self, lanes: &[&Live]) -> bool {
        lanes.iter().all(|lane| self.row_for(lane).is_some())
    }

    /// Whether any current lane still reads this launch. A prefetched step
    /// whose only lanes finished (or whose slots were reused) has no reader;
    /// its completion frame must not be read or committed into the new cohort.
    pub(crate) fn has_live_row(&self, live: &[Live]) -> bool {
        live.iter().any(|lane| self.row_for(lane).is_some())
    }
}

/// One speculative round whose frame and Engram ticket were staged while the
/// previous round was on the device.
///
/// This is the host-boundary successor. `plan` and `frame` were decided from
/// the lane's pre-round state; the boot's three-build probe proved that state
/// does not reach a staged byte for a graph that binds neither the committed
/// position nor the pending token. The device reads its own state row and
/// clips to it, so the same frame is the successor's for every acceptance
/// outcome (an unlaunched round's guard is aborted as soon as it is fenced).
/// `staged` and `zeros` are the host source bytes the asynchronous H2D copies
/// read; they must outlive the staging event. A round that is launched keeps
/// them until its own sync; a round the dense path fences keeps them in
/// `Serving::spec_fenced` until `spec_upload_event` proves the copies complete,
/// while the serving stream waits for that event, so the host never blocks on
/// it.
pub(crate) struct StagedSpecRound {
    pub(crate) plan: crate::mtp_serve::RoundPlan,
    pub(crate) graph: String,
    pub(crate) sequence: i64,
    /// Completion-table frame this launch writes.
    pub(crate) frame: usize,
    /// Reserved verification length per lane, in plan order.
    pub(crate) lengths: Vec<Option<usize>>,
    /// Physical request slots, in plan order.
    pub(crate) slots: Vec<usize>,
    /// Request generations, parallel to `slots`.
    pub(crate) generations: Vec<i64>,
    /// Device executable the staged frame launches.
    pub(crate) exec: u64,
    /// Host source buffers for the asynchronous staging pass. They are held
    /// for lifetime, not read: the queued `copy_htod_async` calls may read
    /// them until the staging event fires.
    #[allow(dead_code)]
    pub(crate) staged: Option<ember_core::Frame>,
    #[allow(dead_code)]
    pub(crate) zeros: Vec<Vec<u8>>,
    /// The Engram ticket armed for this launch while the previous round ran.
    /// Taken by `launch_with_engram_armed`; dropping it before that aborts the
    /// delivery so the FIFO never keeps another launch's ticket.
    pub(crate) engram: Option<crate::engram_delivery::EngramTicketGuard>,
    /// The ticket this launch returned. It must outlive the launch record; the
    /// drain consumes the delivery's ticket with `finish_engram_after`.
    pub(crate) ticket: Option<crate::engram_delivery::EngramTicketGuard>,
    /// Staging-stream event the launch waits on. `None` for a round staged on
    /// the serving stream (the wave's first round), where today's order is
    /// already the only order.
    pub(crate) upload_event: Option<u64>,
    /// The previous round's observed end when staging started, so the trace
    /// prices the inherited idle window the same way the sequential path does.
    pub(crate) stage_began: std::time::Instant,
    /// When this round's own launch was submitted. A successor is staged
    /// during the previous round's device window, so `stage_began` reaches one
    /// round back; the round's served span starts here and is what its cost
    /// sample must price.
    pub(crate) launched_at: std::time::Instant,
    /// Host microseconds spent building the plan, the frame and the copies.
    pub(crate) plan_us: u64,
    pub(crate) stage_us: u64,
    /// `Serving::graph_builds` when the round began, so a first build is not
    /// priced as a steady sample.
    pub(crate) builds_before: u64,
    /// Launched behind a round that was still on the device.
    pub(crate) queued: bool,
    /// Host microseconds inside this round's launch call.
    pub(crate) launch_us: u64,
}

/// The host-blocking device calls one speculative boundary made.
///
/// The host-boundary redesign's claim is that the steady staged round never
/// waits for the staging stream. That is an executable assertion, not a
/// comment: every blocking call a boundary can issue is counted here, and
/// `serve::tests::world_boundary` requires [`Self::staging_event_syncs`] to be
/// zero for every boundary that launches the staged successor and for a fence
/// (which orders the device instead of blocking the host).
///
/// The serial grouped round has the same serving-stream sync and completion
/// readbacks as the staged round; the redesign removes the staging-stream
/// event sync from the steady path, not the round's own device wait.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SpecBoundaryWaits {
    /// `cuEventSynchronize` calls on the staging stream's upload event. A
    /// host blocks until the successor's H2D copies complete. The steady path
    /// and a fence both leave this at zero; only a stop/drop may take it.
    pub(crate) staging_event_syncs: u32,
    /// Device-order waits enqueued on the serving stream for the staging
    /// event. The fence's form: the host returns immediately and the next
    /// launch cannot read the planes before the copies complete.
    pub(crate) staging_stream_waits: u32,
    /// `cuStreamSynchronize` calls on the serving stream (the round's own
    /// device wait).
    pub(crate) serving_syncs: u32,
    /// Synchronous device-to-host reads of the round's completion state.
    pub(crate) readbacks: u32,
}

/// The post-sync half of one speculative round: exactly one completion
/// readback, one commit and one launch.
///
/// The host-boundary redesign's whole claim is that the board, the round plan
/// and the arm are not in this window. Keeping the window as a typed guard
/// makes that an executable invariant: a second read or a second launch is a
/// typed failure, and the guard must be complete before the next round's sync
/// retires it. Nothing in the type names a board or a frame, so a later edit
/// cannot put one here by accident without changing the type.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PostSyncTail {
    reads: u8,
    commits: u8,
    launches: u8,
}

impl PostSyncTail {
    pub(crate) fn read(&mut self) -> Result<()> {
        if self.reads != 0 {
            anyhow::bail!("the post-sync path already read this round's completion table");
        }
        self.reads = 1;
        Ok(())
    }

    pub(crate) fn commit(&mut self) -> Result<()> {
        if self.reads != 1 {
            anyhow::bail!("a speculative commit has no completion read before it");
        }
        if self.commits != 0 {
            anyhow::bail!("the post-sync path already committed this round");
        }
        self.commits = 1;
        Ok(())
    }

    pub(crate) fn launch(&mut self) -> Result<()> {
        if self.reads != 1 || self.commits != 1 {
            anyhow::bail!(
                "the next speculative launch must follow exactly one read and one commit"
            );
        }
        if self.launches != 0 {
            anyhow::bail!("the post-sync path already launched this round's successor");
        }
        self.launches = 1;
        Ok(())
    }

    /// Whether the round's whole post-sync tail happened.
    pub(crate) fn is_complete(&self) -> bool {
        self.reads == 1 && self.commits == 1 && self.launches == 1
    }

    pub(crate) fn has_read(&self) -> bool {
        self.reads != 0
    }

    /// The final round of a lane has a read and a commit but no successor
    /// launch. Clear the guard only from that exact state.
    pub(crate) fn finish_without_successor(&mut self) -> Result<()> {
        if self.reads != 1 || self.commits != 1 || self.launches != 0 {
            anyhow::bail!("a completed lane's post-sync tail is not read+commit: {self:?}");
        }
        *self = Self::default();
        Ok(())
    }

    /// Start the next round's tail after the previous one proved complete.
    pub(crate) fn reset(&mut self) -> Result<()> {
        if !self.is_complete() {
            anyhow::bail!("a speculative round's post-sync tail is incomplete: {self:?}");
        }
        *self = Self::default();
        Ok(())
    }
}

impl StagedSpecRound {
    /// Whether this staged round still describes `lane`: same physical slot,
    /// same request generation, and the same sidecar graph. A reused slot or a
    /// re-admitted request must never launch another request's frame.
    pub(crate) fn covers(&self, lane: &Live) -> bool {
        let Some(sidecar) = lane.mtp.as_ref() else {
            return false;
        };
        self.slots == [usize::try_from(lane.slot).unwrap_or(usize::MAX)]
            && self.generations == [sidecar.lane.generation]
    }
}

/// Lanes whose pinned prefix source a tower's base-0 write would overwrite,
/// as `(lane index, source slot)`.
///
/// This is the static-slice rule. On a paged boot every request, the tower
/// included, writes only the ids its own pool lease names. A hit's source entry
/// holds its prefix ids through the entry's lease, its suffix ids are leased by
/// the lane, and the tower's dedicated snapshot row has no KV alias. The pool
/// therefore cannot grant the tower any page a hit will read or write, and the
/// legacy base-0 hull test must not be applied to a composed id list (it would
/// invent a conflict and repair a lane that is not stale).
#[cfg(test)]
pub(crate) fn tower_repair_plan(
    pooled: bool,
    cached: &std::collections::VecDeque<CachedPrefix>,
    lanes: &[Live],
    tower_pages: usize,
) -> Vec<(usize, i64)> {
    if pooled {
        return Vec::new();
    }
    lanes
        .iter()
        .enumerate()
        .filter(|(_, lane)| lane.resume.prefix_len > 0)
        .filter(|(_, lane)| {
            cached.iter().any(|entry| {
                entry.slot == lane.resume.prefix_slot
                    && entry_conflicts_with_write(entry, 0, tower_pages)
            })
        })
        .map(|(index, lane)| (index, lane.resume.prefix_slot))
        .collect()
}

/// An image/audio tower handled inline rewrites its own KV window before the
/// queued text lanes run. Only a lane whose source entry that window actually
/// overwrites is stale; its hit is replaced with a fresh admission without
/// resuming. `repair` names those lanes. A disjoint hit keeps its entry and
/// ticket: the tower was placed around the stored pages and state aliases, so
/// an unrelated request cannot destroy it. A miss keeps its already allocated
/// snapshot row.
///
/// `fresh` receives the stale resume, releases its source lease and returns the
/// replacement. `None` means no row is available: the caller must refuse that
/// lane rather than keep a hit whose KV the tower overwrote. The returned vector
/// names those lanes.
#[cfg(test)]
pub(crate) fn clear_resume_hits_after_tower(
    resumes: &mut [crate::contract_stage::Resume],
    repair: &[bool],
    mut fresh: impl FnMut(&crate::contract_stage::Resume) -> Option<crate::contract_stage::Resume>,
) -> Vec<usize> {
    let mut failed = Vec::new();
    for (index, resume) in resumes.iter_mut().enumerate() {
        if repair.get(index).copied().unwrap_or(false) && resume.prefix_len > 0 {
            match fresh(resume) {
                Some(replacement) => *resume = replacement,
                None => failed.push(index),
            }
        }
    }
    failed
}

/// Read one decode publication per live lane at its physical slot. Device
/// access is injected so a hole-bearing wave's row policy is testable without
/// CUDA. A group launch stages `row_slot_ids` from `Live::slot`, so the record
/// row is the physical slot, not the lane's position in this group.
///
/// `rich` names the lanes that need the typed per-lane read (a logprob or a
/// grammar request); those lanes call `record`/`pending` exactly as before.
/// Every other lane reads its row from `bulk`, the slot-indexed table
/// [`crate::session::read_bulk_records`] copied once for the whole wave. The
/// bulk entry carries the same three values the closures would return: tokens,
/// status and the pending-token fallback.
pub(crate) fn decode_readback(
    lives: &[Live],
    pending_is_input: bool,
    rich: &[bool],
    bulk: &[crate::session::BulkRow],
    sequence: i64,
    mut record: impl FnMut(i64) -> (Vec<u32>, i64, i64, i64),
    mut pending: impl FnMut(i64) -> i64,
) -> (Vec<i64>, Vec<bool>) {
    let mut sampled = Vec::with_capacity(lives.len());
    let mut terminal = Vec::with_capacity(lives.len());
    for (index, lane) in lives.iter().enumerate() {
        let slot = lane.slot;
        let rich_row = rich.get(index).copied().unwrap_or(false);
        let bulk_row = usize::try_from(slot).ok().and_then(|at| bulk.get(at));
        // The rich read owns its token vector, so keep it alive for this
        // iteration rather than cloning the bulk row's.
        let owned;
        let (tokens, status, generation, row_sequence): (&[u32], i64, i64, i64) = if rich_row {
            let (tokens, status, generation, row_sequence) = record(slot);
            owned = tokens;
            (&owned, status, generation, row_sequence)
        } else if let Some(row) = bulk_row {
            (&row.tokens, row.status, row.generation, row.sequence)
        } else {
            (&[], 1, 0, 0)
        };
        // Attribute the row to this lane by its physical slot AND its request
        // generation AND this launch's submission sequence. A row left by a
        // previous request in the same slot, or written by another launch into
        // the other completion frame, is not a publication for this lane.
        // A package that does not publish a submission sequence leaves the
        // header word zero; the generation still attributes the row. A nonzero
        // sequence must be this launch's, or the row belongs to another step.
        let sequence_matches = row_sequence == 0 || row_sequence == sequence;
        let attributed = generation == lane.resume.generation && sequence_matches;
        let token = if attributed {
            tokens.last().copied().map(i64::from).unwrap_or_else(|| {
                if pending_is_input {
                    -1
                } else if rich_row {
                    pending(slot)
                } else {
                    bulk_row.map_or(-1, |row| row.pending)
                }
            })
        } else if pending_is_input {
            // The page holds the consumed input, never this launch's
            // publication, so a stale row has no fallback.
            -1
        } else {
            // The sampler writes the pending page before the record is copied;
            // a staged sentinel is -1, so a non-negative value is this launch's
            // sample and can recover a row whose frame was not the one read.
            if rich_row {
                pending(slot).max(-1)
            } else {
                bulk_row.map_or(-1, |row| row.pending).max(-1)
            }
        };
        sampled.push(token);
        terminal.push(attributed && status == 2);
    }
    (sampled, terminal)
}

/// Apply one committed speculative outcome to its serving lane.
///
/// This is the part of the batch wave that is host-only: it advances the
/// published text, the pending/budget/terminal state and the step count, then
/// streams the new delta through the normal transform. Keeping it as
/// a free function lets the deterministic seam harness exercise the exact code
/// `decode_spec_group` runs without constructing a CUDA-backed `Serving`.
pub(crate) fn apply_mtp_outcome(
    live: &mut Live,
    outcome: &crate::mtp_serve::CommitOutcome,
    tokenizer: &ember_core::Tokenizer,
    metrics: &mut Metrics,
    trace_step: i64,
    graph: &str,
) -> Result<()> {
    let lane = live
        .mtp
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("a committed speculative lane lost its sidecar"))?;
    // The lane's committed text is the prefix this publication already holds
    // plus the round's accepted tokens, so append them instead of copying the
    // whole answer every round. A lane assembled without that prefix (a test
    // fixture, or a future install path) falls back to the copy.
    if live.out.len() + outcome.publish.published.len() == lane.lane.text.len() {
        live.out.extend_from_slice(&outcome.publish.published);
    } else {
        live.out.clear();
        live.out.extend_from_slice(&lane.lane.text);
    }
    live.pending = lane.lane.pending.map(i64::from).unwrap_or(-1);
    live.generated = lane.lane.generated;
    live.stopped = mtp_end_is_stop(lane.lane.end);
    live.done = lane.lane.end.is_some()
        || live.out.len() as u32 >= live.budget
        || live.generated as u32 >= live.budget;
    live.steps = live.steps.saturating_add(1);
    if std::env::var("EMBER_TRACE_TOKENS").is_ok() {
        serve_out!(
            "[mtp] round={trace_step} graph={graph} slot={} consumed={} generated={} \
             width={} offered={} accepted={} rejected={} published={:?} end={:?} out={}",
            live.slot,
            lane.lane.consumed,
            lane.lane.generated,
            outcome.width,
            outcome.publish.offered,
            outcome.publish.accepted,
            outcome
                .publish
                .offered
                .saturating_sub(outcome.publish.accepted),
            outcome.publish.published,
            lane.lane.end,
            live.out.len()
        );
    }
    // The speculative publication is this lane's first visible content, so the
    // clock starts here, not at `finish_lane`. `note` ignores a round that
    // republishes no new token.
    live.timing.note(live.out.len(), std::time::Instant::now());
    if let Err(e) = stream_mtp_delta(live, tokenizer) {
        if !cancel_gone_lane(live, &e, metrics) {
            return Err(e);
        }
    }
    Ok(())
}
