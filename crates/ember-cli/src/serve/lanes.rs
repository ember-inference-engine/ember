//! The lane state types and their lifecycle helpers; moved out of `serve.rs` unchanged (wave 2).
use super::*;

/// When this lane's tokens became visible, independent of whether the client
/// is streaming. The buffered multi-rank front cannot expose client-side
/// first-token timing, so the rank measures it at the publication seam and
/// reports it in the reply's `ember` block.
///
/// `first` is the first published token of any kind, reasoning included.
/// `first_content` is the first answer-content publication, which can arrive
/// later when a reasoning preamble publishes tokens first.
#[derive(Debug, Default)]
pub(crate) struct LaneTiming {
    /// Tokens already accounted for, so a publication call that added none
    /// does not record a zero interval.
    pub(crate) seen: usize,
    pub(crate) first: Option<std::time::Instant>,
    /// The first published answer-content byte, excluding a reasoning
    /// preamble and answer-channel framing.
    pub(crate) first_content: Option<std::time::Instant>,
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
        #[cfg(test)]
        let now = sample_clock::stamp(now);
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

    /// Clock the first answer-content publication of this lane. Content
    /// publication is not the token clock: `note` may have already recorded a
    /// reasoning token, so this is a separate first-wins timestamp.
    pub(crate) fn note_content(&mut self, now: std::time::Instant) {
        if self.first_content.is_none() {
            self.first_content = Some(now);
        }
    }

    /// Clock the first answer-content publication lazily, avoiding a vDSO
    /// `Instant::now()` call on every token after the first content byte.
    #[inline]
    pub(crate) fn note_content_now(&mut self) {
        if self.first_content.is_none() {
            self.first_content = Some(std::time::Instant::now());
        }
    }

    pub(crate) fn ttft_ms(&self, started: std::time::Instant) -> Option<f64> {
        self.first
            .map(|first| first.duration_since(started).as_secs_f64() * 1000.0)
    }
}

/// The host work of one prefill rung that is safe to issue before its launch:
/// the lane-scoped H2D copies are already uploaded at prebuild, and only the
/// launch-wide deferred writes wait for the boundary launch.
pub(crate) struct PrefillRung {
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
    /// Zero-materialization `LocalStageWrite` entries for local-state ladder
    /// rungs (`init*`, `restore*`, `snapshot*`, `resume*`) keyed by launch
    /// index `k`.
    pub(crate) local_launches: crate::contract_stage::DeferredLocalLaunches,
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
    /// pre-#434 host-staging experiment. The serial wave
    /// stages no rows either: it runs `run_contract`, not this ladder
    /// (`docs/397-engram-prefill.md` §3).
    pub(crate) sentinel_staged: bool,
    /// The cohort size this lane's ladder was staged under. A refused restore
    /// hit re-stages the lane (`refuse_batch_state_transfer`) and must use the
    /// same number the first staging saw: it selects the lane's speculation arm
    /// and labels the trace, so a second staging with a different value could
    /// choose a different arm for the same lane.
    pub(crate) cohort: usize,
    /// The next rung's Engram frame, hashed and queued on the host while the
    /// current rung executes (the default arm, `docs/564`). The guard owns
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
    /// (`docs/492` §7).
    pub(crate) whole_ladder: bool,
    /// This ladder's locked arena for its rungs' H2D copies. It is allocated
    /// on the first rung and dropped with the ladder, so one request's bytes
    /// never outlive its prefill.
    pub(crate) staging: staging::PrefillStage,
    /// Prefix of the caller's page lease to upload at the first rung when the
    /// launch contract (`init*`/`restore*` on DSV4.1 / ABI-6) does not bind
    /// `page_tables`. Growth only appends pages; rebinding the lease requires
    /// restaging the ladder. Zero after enqueue (or when staging had no page
    /// row).
    pub(crate) page_table_window_len: usize,
    /// Deferred launch-time `HtoD`/`DtoH` copies through the carved physical
    /// transfer row when restore/snapshot slots live in virtual overflow rows.
    pub(crate) virtual_transfers: crate::serve::snapshot_overflow::VirtualTransferPlan,
}

impl PrefillState {
    pub(super) fn pending_page_table<'a>(
        &self,
        slot: i64,
        pages: &'a [i32],
    ) -> Result<Option<(usize, &'a [i32])>> {
        if self.page_table_window_len == 0 {
            return Ok(None);
        }
        let window = pages
            .get(..self.page_table_window_len)
            .context("dense prefill page lease shorter than its staged window")?;
        Ok(Some((slot.max(0) as usize, window)))
    }

    pub(crate) fn bump_trailing_sequences(
        &mut self,
        from: usize,
        next_seq: i64,
        completion_frames: i64,
    ) {
        crate::serve::packed_prefill::bump_trailing_ladder_sequences_with_local(
            &mut self.frame,
            &mut self.local_launches,
            &mut self.reports,
            from,
            next_seq,
            completion_frames,
        );
    }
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
    /// refusal (`docs/405` §1.4).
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
/// two-boundary handshake of `docs/458`). The frame and reports are the same
/// ones `mtp_prefill_lane` launches; keeping them here lets the plan price the
/// ladder and lets `demote_join_hit` drop it without a device launch.
pub(crate) struct MtpPrefillState {
    pub(crate) frame: ember_core::Frame,
    /// Zero-materialization `LocalStageWrite` entries for local-state ladder
    /// rungs (`init*`, `restore*`, `snapshot*`, `resume*`) keyed by launch
    /// index `k`.
    pub(crate) local_launches: crate::contract_stage::DeferredLocalLaunches,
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
    /// (`docs/564`). The guard owns the mailbox ticket until the next launch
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
    /// (`docs/492` §7).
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
    /// Whether the ladder stages images (a one-request media lane): its
    /// prefill rungs then never take the text-only lane kernel.
    pub(crate) media: bool,
    /// Admission sidecar already published after `last_prefill` while a
    /// trailing `snapshot1` rung remained. Installed onto `Live` when the
    /// ladder finishes without double-publishing the first token.
    pub(crate) published: Option<MtpPrefill>,
    /// Prefix of the caller's page lease to upload at the first rung. Growth
    /// only appends pages; rebinding the lease requires restaging the ladder.
    /// Zero after enqueue (or when staging had no page row).
    pub(crate) page_table_window_len: usize,
    /// Deferred launch-time `HtoD`/`DtoH` copies through the carved physical
    /// transfer row when restore/snapshot slots live in virtual overflow rows.
    pub(crate) virtual_transfers: crate::serve::snapshot_overflow::VirtualTransferPlan,
}

impl MtpPrefillState {
    pub(super) fn pending_page_table<'a>(
        &self,
        pages: &'a [i32],
    ) -> Result<Option<(usize, &'a [i32])>> {
        if self.page_table_window_len == 0 {
            return Ok(None);
        }
        let window = pages
            .get(..self.page_table_window_len)
            .context("MTP prefill page lease shorter than its staged window")?;
        Ok(Some((self.slot.max(0) as usize, window)))
    }

    pub(crate) fn bump_trailing_sequences(
        &mut self,
        from: usize,
        next_seq: i64,
        completion_frames: i64,
    ) {
        crate::serve::packed_prefill::bump_trailing_ladder_sequences_with_local(
            &mut self.frame,
            &mut self.local_launches,
            &mut self.reports,
            from,
            next_seq,
            completion_frames,
        );
    }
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
    /// Whether the prefill span was actually measured. A zero `prefill_us` is
    /// indistinguishable from an unmeasured path without this: the standalone
    /// ladder and the batch/MTP ladder both stamp it when the first rung
    /// starts, and a fully cached turn leaves it false.
    pub(crate) prefill_measured: bool,
    /// Runnable joiners at this request's first serviced live boundary (including itself).
    pub(crate) join_runnable: usize,
    /// Dense step widths this lane ran in; `0` means it never decoded.
    pub(crate) width_min: u16,
    pub(crate) width_max: u16,
    /// Decode steps this lane ran degraded by the world's decode-stage vote,
    /// and the last such step's reason. A world verdict, so every rank's copy
    /// of the lane carries the same pair (#998).
    pub(crate) gate_degrades: u32,
    pub(crate) gate_degrade_reason: Option<crate::rank_group::DegradeReason>,
    /// The residency-ledger owner this lane's admission and finalizer record
    /// under. `0` when no ledger exists (fixtures/followers). Kept here rather
    /// than on `Live` so every fixture's `..RequestTiming::default()` stays
    /// complete.
    pub(crate) cache_owner: u64,
    /// Prompt prefix tokens supplied via cross-rank Narrow checkpoint hydration
    /// while `Live::resume.prefix_len` stays pinned to the owner rank's local
    /// `SessionCache` hit length. Reported in usage, metrics, and request logs
    /// without altering local prefix-slot parentage.
    pub(crate) hydrated_cached_tokens: usize,
    /// Ensures live `ember_prefill_cached_tokens_total` credits a settled
    /// lane's reused KV prefix at most once across multi-rung / trailing
    /// snapshot ladders.
    pub(crate) live_cached_credited: bool,
    /// Dual-mode execution mode observed at admission (`None` when dual-mode
    /// is not installed on this boot).
    pub(crate) admit_exec_mode: Option<crate::dual_mode::ExecutionMode>,
    /// True when this request's cached prefix was supplied via cross-rank P2P
    /// hydration (either Wide BAR1 P2P hydration or Narrow owner hydration).
    pub(crate) peer_hydrated: bool,
    /// Longest matching prefix checkpoint (in tokens) held on any sibling DP
    /// rank at admission when `--request-log` is enabled and the turn had
    /// uncached prompt tokens (`Some(0)` when checked and no sibling matched).
    pub(crate) peer_best_tokens: Option<u64>,
    /// Sibling DP rank holding `peer_best_tokens`, when `peer_best_tokens > 0`.
    pub(crate) peer_best_rank: Option<usize>,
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

    /// Account for one degraded decode step this lane ran in.
    pub(crate) fn note_gate_degrade(&mut self, reason: crate::rank_group::DegradeReason) {
        self.gate_degrades = self.gate_degrades.saturating_add(1);
        self.gate_degrade_reason = Some(reason);
    }
}

/// One finished lane's rendered answer.
pub(crate) struct LaneFinished {
    /// The buffered reply body. A non-streaming lane writes it whole; a
    /// streaming lane's terminal frames are built from the same values.
    pub(crate) body: serde_json::Value,
    /// Pre-serialized compact JSON body for buffered `/v1/responses` and
    /// `/v1/messages` replies on production paths, avoiding `Value` DOM
    /// construction and tool-schema cloning.
    pub(crate) raw_body: Option<String>,
    /// The `[ request ]` line's finish label: the chat `finish_reason`, the
    /// Anthropic `stop_reason`, or the Responses status mapped by
    /// [`reply_finish`] (`completed` → `stop`, `incomplete` → `length`), the
    /// same word the single path logs.
    pub(crate) finish: String,
    /// The final answer renderer matched a decoded stop string, even if
    /// the device had already ended for another reason.
    pub(crate) stopped_by_string: bool,
    /// A protocol stream's terminal event pair. `None` is the chat shape, whose
    /// tail (`write_sse_tail`) and `[DONE]` sentinel are rendered at the
    /// publication seam.
    pub(crate) tail: Option<Vec<protocols::SseFrame>>,
    /// Pre-serialized SSE tail bytes for streaming `/v1/responses` and
    /// `/v1/messages` lanes on production paths.
    pub(crate) tail_bytes: Option<Vec<u8>>,
    /// A native tool-call mistake the answer passed through. `None` for every
    /// other shape; the request log names it without changing the body.
    pub(crate) anomaly: Option<ember_core::tool_parser::NativeAnomaly>,
    /// True when `body` omitted `prompt_token_ids` so the buffered HTTP reply
    /// streams `&lane.ids` directly via `serialize_chat_reply_body_with_logprobs`.
    pub(crate) deferred_prompt_token_ids: bool,
    /// Pre-serialized compact JSON for `choices[0].logprobs`, spliced directly
    /// onto the buffered HTTP wire without building a `serde_json::Value` DOM.
    pub(crate) deferred_logprobs_json: Option<Vec<u8>>,
    /// Direct metric overrides populated when `raw_body`/`tail_bytes` elides
    /// the `serde_json::Value` response DOM.
    pub(crate) tool_calls_override: Option<u32>,
    pub(crate) frame_markers_override: Option<u32>,
    pub(crate) reasoning_tokens_override: Option<u64>,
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
    pub(super) fn envelope_id<'a>(&'a self, chunk: &'a ChunkMeta) -> &'a str {
        match self {
            Self::Chat => &chunk.id,
            Self::Messages { plan, .. } => &plan.id,
            Self::Responses { plan, .. } => &plan.id,
        }
    }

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

/// The `resume.prefix_slot` sentinel of a lane owning the rank's one deferred
/// host return. It is not a row or an entry id: the host tier owns the real
/// snapshot row until `host_restore_finish` publishes the entry, and the
/// sentinel is what routes cancellation/demotion through the ticket abort and
/// keeps every ordinary prefix path from naming a row that does not exist yet.
/// No package row index is ever this value.
pub(crate) const HOST_RETURN_PENDING_SLOT: i64 = i64::MIN;

/// Sentinel `resume.snapshot_slot` while a deferred DP-EP host-tier return has
/// already fenced and published its restored prefix into `self.cached` and is
/// waiting for a free destination snapshot row on a later step.
/// `resume.prefix_slot` stays `HOST_RETURN_PENDING_SLOT` so every scheduling
/// and abandonment check still treats the lane as a pending host return, while
/// this strictly negative sentinel never collides with any snapshot ring row.
pub(crate) const HOST_RETURN_PUBLISHED_SNAPSHOT_SLOT: i64 = i64::MIN + 1;

/// Identifies an aligned shared system-preamble head for rank-local cold-start
/// pioneer gating on continuous DP-EP waves.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct SharedHeadKey {
    pub(crate) boundary: usize,
    pub(crate) digest: u64,
    pub(crate) arm: StateArm,
    pub(crate) reasoning_expected: bool,
}

impl SharedHeadKey {
    #[inline]
    pub(crate) fn as_narrow_key(self) -> crate::dual_mode::runtime::NarrowHeadKey {
        (
            self.boundary,
            self.digest,
            self.arm == StateArm::Speculative,
            self.reasoning_expected,
        )
    }
}

/// Deterministic 64-bit FNV-1a digest over a shared-head token prefix.
pub(crate) fn digest_shared_head_tokens(tokens: &[u32]) -> u64 {
    digest_shared_head_tokens_with_salt(tokens, None)
}

/// FNV-1a digest of a cold shared-head token span, mixed with an optional
/// request [`crate::prefix_cache::CacheSalt`] so pioneers from different salt
/// namespaces never coalesce onto each other. Unsalted (`None`) is
/// bit-identical to [`digest_shared_head_tokens`].
pub(crate) fn digest_shared_head_tokens_with_salt(
    tokens: &[u32],
    cache_salt: Option<crate::prefix_cache::CacheSalt>,
) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    if let Some(salt) = cache_salt {
        for &byte in b"ember-head-salt-v1" {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        for &byte in salt.as_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    for &tok in tokens {
        hash ^= u64::from(tok);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// One request living across the prefill and the decode batch: everything a decode
/// step needs, plus the socket its answer goes to.
pub(crate) struct Live {
    /// **The lane's only client writer.** Every client-visible byte goes through
    /// this sink's choke point; its internals are private to `lane_sink`, so no
    /// reply route in this module can reach the socket directly.
    pub(crate) sink: LaneSink,
    /// Immutable process-unique monotonic lane identifier used by dual-mode
    /// coordination (`dual_mode_lane_id(owner_rank, lane_uid)`). Unlike
    /// `resume.generation` (which is per-physical-slot and advances on
    /// `restore*`) or `slot` (which changes on `LocalSlotMove`/`NarrowJoin`),
    /// `lane_uid` never collides across sibling slots or mutates mid-request.
    pub(crate) lane_uid: u64,
    /// The request the lane's render and reply transforms read. For a chat lane
    /// it is the client's body; for `/v1/messages` and `/v1/responses` it is the
    /// canonical chat body the seam normalized the request into, so `stop`,
    /// sampling and tool replay have one spelling on the wave path.
    pub(crate) req: std::sync::Arc<serde_json::Value>,
    /// The wire shape this lane answers with.
    pub(crate) reply: LaneReply,
    pub(crate) ids: Arc<Vec<u32>>,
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
    /// Standalone speculative packed-mask lane for structured-output requests
    /// (`response_format`) without `tools`. When `tools` are also present, the
    /// unified mask lane lives in `native.mask`; callers should use
    /// [`Live::packed_mask`] / [`Live::packed_mask_mut`].
    pub(crate) packed_mask: Option<Box<mtp::packed_mask::MaskLane>>,
    /// Whether reasoning is expected, and whether its close marker was seen.
    pub(crate) reasoning_expected: bool,
    /// Optional request-level prefix-cache namespace salt (`"cache_salt"` and/or
    /// `X-Ember-Cache-Salt`). `None` uses the boot's unsalted namespace.
    pub(crate) cache_salt: Option<crate::prefix_cache::CacheSalt>,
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
    /// Conversation's own whole-page pre-reasoning boundary (`ChatInput::own_session_boundary`)
    /// retained so cross-rank Narrow hydration past a cold shared head can promote
    /// `session_boundary` cleanly without re-tokenizing.
    pub(crate) own_session_boundary: usize,
    /// Exact pre-reasoning / pre-forced-prefix interior token count
    /// (`ChatInput::replay_anchor`, `0` when absent).
    pub(crate) replay_anchor: usize,
    /// Whole-page structural anchor (`ChatInput::structural_shared_boundary`,
    /// `0` when absent) eligible as a single-pass dual-checkpoint primary.
    pub(crate) structural_shared_boundary: usize,
    /// Active single-pass dual-checkpoint plan (`primary_slot` + opportunistically
    /// reserved `secondary_slot`), cleared once published or released.
    pub(crate) dual_checkpoint: Option<crate::contract_stage::dual_checkpoint::DualCheckpointSpec>,
    /// When `Some(anchor)`, this lane is probing a sub-page trailing
    /// open-reasoning interior anchor at `anchor` for `TrailingAnchorGate`.
    pub(crate) probed_trailing_anchor: Option<usize>,
    /// When `Some(anchor)`, this lane suppressed a sub-page trailing
    /// open-reasoning interior anchor at `anchor` under `TrailingAnchorGate`
    /// backoff and is checkpointing `ids.len()` directly.
    pub(crate) suppressed_trailing_anchor: Option<usize>,
    /// Whether prefill should checkpoint the prompt end. Requires render
    /// evidence (`ChatInput::exact_end_ok`) and is false when this cold
    /// admission should publish the shared system head instead.
    pub(crate) exact_end_ok: bool,
    /// The render proved the prompt end, but this cold admission kept the
    /// shared system head instead. A reply may extend that head, not an
    /// arbitrary shorter checkpoint.
    pub(crate) cold_reply_head: bool,
    /// This admission carried `shared_head == true` with `resume.prefix_len <
    /// session_boundary`, regardless of whether `exact_end_ok` was set. Keeps
    /// `budget == 1` cold shared-head pioneers on `session_boundary` instead
    /// of skipping straight to a private prompt-end checkpoint.
    pub(crate) cold_shared_head: bool,
    /// Set while this lane is the rank-local cold shared-head pioneer whose
    /// prefill will publish `session_boundary` for deferred siblings.
    pub(crate) shared_head_pioneer: Option<SharedHeadKey>,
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
    /// Whole prefix pages moved out of `pool_lease` into a pinned `CachedPrefix`
    /// entry right after prefill (`publish_early_prefill_prefix`), while `lane`
    /// continues decoding. Kept separate from `resume.prefix_len` so client
    /// `cached_tokens` usage reporting stays unchanged.
    pub(crate) published_prefix_pages: usize,
    /// Early publication is a post-prefill opportunity, not a decode step.
    /// A refusal leaves the ordinary finish-time store and its ownership intact.
    pub(crate) early_prefix_attempted: bool,
    /// Snapshot slot of the `CachedPrefix` entry pinned by early post-prefill
    /// publication (`claim_reader()`). When `Some(slot)`, the lane's admission
    /// `prefix_ticket` and `reserved_snapshots` entry have already been closed;
    /// finalization/abort releases only this reader pin.
    pub(crate) early_prefix_slot: Option<i64>,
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
    /// Whether this lane opted into per-request server-side `timings`.
    pub(crate) include_timings: bool,
    /// Whether this lane's stream reports cumulative usage advances
    /// (`stream_options.continuous_usage_stats`).
    pub(crate) continuous_usage_stats: bool,
    /// The cumulative completion count already published on this stream. A
    /// later frame carries usage only after this advances; an unchanged count
    /// is not repeated as a standalone progress write.
    pub(crate) stream_usage_sent: u64,
    /// The ABI-4 host lane when this request is served by captured speculative
    /// rounds. `None` means the dense decode ladder; the batch decode step
    /// partitions the two and runs each lane's own state machine.
    pub(crate) mtp: Option<crate::mtp_serve::ServingLane>,
    /// Publisher-ladder launches this lane's MTP prefill took. The step plan's
    /// `PrefillReport.launched` carries it: an MTP join is *already launched*
    /// when its first boundary report is submitted, so a world prefix
    /// disagreement must fail the step typed rather than re-stage a ladder
    /// whose suffix prefill has run (`docs/442`, `docs/456` §3.1).
    pub(crate) mtp_launches: usize,
    /// A per-lane failure discovered during a concurrent speculative wave.
    /// Unlike a wave-wide error it is answered for this lane only, so siblings
    /// keep decoding and keep their committed prefixes.
    pub(crate) failure: Option<anyhow::Error>,
    /// Basename of a replayable `dogfood` failure bundle already written when
    /// this lane faulted (e.g. `wide_round_fault` / `narrow_round_fault`),
    /// preserved into `request-log.jsonl` by [`Serving::answer_failed_lane`].
    pub(crate) failure_bundle: Option<String>,
    /// A `/v1/completions` choice lane: its shared request-level answer and
    /// the index/text this lane owns. `None` is the existing chat lane.
    pub(crate) completion: Option<CompletionLane>,
    /// A `/v1/chat/completions` multi-choice (`n > 1`) fan-out lane. `None`
    /// for all `n == 1` requests and non-chat routes.
    pub(crate) chat_group: Option<ChatChoiceLane>,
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
    /// launched. The plan may run a slice of its rungs in one boundary; `None`
    /// when the lane is not an MTP join or after its last rung. A demotion
    /// drops it before any launch.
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
    /// Copied from the pinned source at admission, before any row can move.
    pub(crate) host_origin: Option<[u8; 32]>,
    /// The prefill cohort size this lane was staged with. With the cohort mask
    /// off, `> 1` means the arm policy chose dense by construction
    /// (`ArmReason::MultiLane`); with the mask on, the staged arm
    /// (`state_arm`) determines which checkpoint can be stored.
    pub(crate) prefill_cohort: usize,
    /// Lowers `ember_active_requests` when the lane finishes, is cancelled or
    /// the wave aborts. Held for its `Drop`.
    #[allow(dead_code)]
    pub(crate) active: Option<ActiveRequests>,
    /// Generation requests active on this rank when this lane was admitted,
    /// read before this lane's own `active` guard. The JSONL log's lane
    /// column; no request decision reads it.
    pub(crate) lanes_at_admission: u16,
    /// The client's agent-session header (`X-Agent-Replay-Session` or
    /// `X-Session-Id`), only a grouping key for the digest.
    pub(crate) session: Option<String>,
    /// Preprocessed vision inputs staged by this lane's `vision*` and prefill
    /// rungs on DP-EP. Empty for text lanes and cleared once prefill completes.
    pub(crate) images: Vec<ember_core::VisionInputs>,
    /// Per-modality token counts and span geometry for wire usage and `ember`
    /// metadata (`usage.prompt_tokens_details.image_tokens`, `ember.spans`).
    pub(crate) media: crate::modality::MediaSpans,
    /// Whether this lane was admitted with one or more images. Survives
    /// post-prefill pixel cleanup so `ember_image_requests_total`, prefix-store
    /// suppression, and dual-mode Wide pinning stay accurate until retirement.
    pub(crate) had_images: bool,
    /// RAII vision feature slot leased while this lane's `vision*` + `prefill*`
    /// rungs execute. Dropped immediately when prefill finishes (and on every
    /// error/cancel/abort exit via `Drop`) so waiting image joins reuse the slot.
    pub(crate) vision_feature_lease: Option<crate::feature_slots::FeatureSlotLease>,
    /// True while this lane holds only `1 / W` page-striped KV pages under Row 8
    /// CP sharded-KV decode (`owner(g) = g % W`, `Refs #2479`). Suppresses
    /// full-page `grow_decode_pages`, incomplete single-rank `SessionCache`
    /// publication, and Wide live migration until BAR1 P2P reassembly restores
    /// canonical `[0..P)` pages.
    pub(crate) sharded_kv_active: bool,
    /// Resolved scheduling priority tier (`Interactive` / `Normal` / `Background`)
    /// cached once at admission so hot-path prefill selection and `qos_flags`
    /// scans read 1 byte instead of re-parsing `self.req` JSON on every wave.
    pub(crate) priority: RequestPriority,
}

/// `Send`-verified transfer envelope carrying a live decoding [`Live`] lane
/// (including its intact client `LaneSink` TCP stream, `NativeStream`,
/// `GrammarLane`, `mtp` sidecar, and incremental publication cursors) across
/// in-process DP-EP rank threads during sub-millisecond live Wide P2P lane
/// migration (`david/ember#2334`).
///
/// Omits the rank-local / non-`Send` prefill & multi-choice completion fields
/// (`prefill`, `mtp_prefill`, `completion`, `vision_feature_lease`,
/// `pool_lease`, `prefix_ticket`), which [`Self::from_live`] requires to be
/// `None` before transfer.
pub(crate) struct MigratedLive {
    sink: LaneSink,
    lane_uid: u64,
    req: std::sync::Arc<serde_json::Value>,
    reply: LaneReply,
    ids: Arc<Vec<u32>>,
    budget: u32,
    eos: EosPolicy,
    token_stops: Vec<Vec<u32>>,
    holdback: TokenHoldback,
    sampling: ember_core::stage::Sampling,
    out: Vec<u32>,
    timing: LaneTiming,
    logprobs: Option<ChatLogprobRequest>,
    logprob_entries: Vec<TokenLogprob>,
    stream_logprobs: StreamLogprobs,
    grammar: Option<crate::grammar_serve::GrammarLane>,
    tool: bool,
    native: Option<NativeStream>,
    packed_mask: Option<Box<mtp::packed_mask::MaskLane>>,
    reasoning_expected: bool,
    cache_salt: Option<crate::prefix_cache::CacheSalt>,
    logprob_answer_started: bool,
    streaming: bool,
    sent: usize,
    publication: PublicationState,
    reasoning_sent: usize,
    stream_keepalive: std::time::Duration,
    gone: bool,
    resume: crate::contract_stage::Resume,
    cache_boundary: usize,
    session_boundary: usize,
    own_session_boundary: usize,
    replay_anchor: usize,
    probed_trailing_anchor: Option<usize>,
    suppressed_trailing_anchor: Option<usize>,
    exact_end_ok: bool,
    cold_reply_head: bool,
    cold_shared_head: bool,
    hit_refused: bool,
    prefix_view: Option<PrefixDecisionView>,
    early_prefix_attempted: bool,
    slot: i64,
    state_slot: i64,
    pending: i64,
    stopped: bool,
    done: bool,
    finish_detail: Option<&'static str>,
    steps: u32,
    started: std::time::Instant,
    stamp: RequestStamp,
    chunk: ChunkMeta,
    sent_role: bool,
    include_usage: bool,
    include_timings: bool,
    continuous_usage_stats: bool,
    stream_usage_sent: u64,
    mtp: Option<crate::mtp_serve::ServingLane>,
    mtp_launches: usize,
    failure: Option<anyhow::Error>,
    failure_bundle: Option<String>,
    generated: usize,
    per_request: RequestTiming,
    state_arm: StateArm,
    checkpoint_arm: Option<StateArm>,
    host_origin: Option<[u8; 32]>,
    prefill_cohort: usize,
    active: Option<ActiveRequests>,
    lanes_at_admission: u16,
    session: Option<String>,
    media: crate::modality::MediaSpans,
    had_images: bool,
    priority: RequestPriority,
}

const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<MigratedLive>();
};

impl MigratedLive {
    /// Convert a detached decode-ready [`Live`] into a `Send` transfer
    /// envelope, failing closed if any rank-local or non-`Send` field is still
    /// populated.
    pub(crate) fn from_live(live: Live) -> anyhow::Result<Self> {
        let Live {
            sink,
            lane_uid,
            req,
            reply,
            ids,
            budget,
            eos,
            token_stops,
            holdback,
            sampling,
            out,
            timing,
            logprobs,
            logprob_entries,
            stream_logprobs,
            grammar,
            tool,
            native,
            packed_mask,
            reasoning_expected,
            cache_salt,
            logprob_answer_started,
            streaming,
            sent,
            publication,
            reasoning_sent,
            stream_keepalive,
            gone,
            resume,
            cache_boundary,
            session_boundary,
            own_session_boundary,
            replay_anchor,
            structural_shared_boundary: _,
            dual_checkpoint,
            probed_trailing_anchor,
            suppressed_trailing_anchor,
            exact_end_ok,
            cold_reply_head,
            cold_shared_head,
            shared_head_pioneer,
            prefix_ticket,
            hit_refused,
            prefix_view,
            pages: _,
            pool_lease,
            prefix_tag: _,
            published_prefix_pages: _,
            early_prefix_attempted,
            early_prefix_slot,
            slot,
            state_slot,
            pending,
            stopped,
            done,
            finish_detail,
            steps,
            started,
            stamp,
            chunk,
            sent_role,
            include_usage,
            include_timings,
            continuous_usage_stats,
            stream_usage_sent,
            mtp,
            mtp_launches,
            failure,
            failure_bundle,
            completion,
            chat_group,
            generated,
            prefill,
            per_request,
            mtp_prefill,
            state_arm,
            checkpoint_arm,
            host_origin,
            prefill_cohort,
            active,
            lanes_at_admission,
            session,
            images,
            media,
            had_images,
            vision_feature_lease,
            sharded_kv_active,
            priority,
        } = live;
        anyhow::ensure!(
            completion.is_none()
                && chat_group.is_none()
                && prefill.is_none()
                && mtp_prefill.is_none()
                && dual_checkpoint.is_none()
                && shared_head_pioneer.is_none()
                && prefix_ticket.is_none()
                && early_prefix_slot.is_none()
                && pool_lease.is_none()
                && images.is_empty()
                && vision_feature_lease.is_none()
                && !sharded_kv_active,
            "MigratedLive::from_live requires all rank-local prefill/completion/lease fields detached"
        );
        Ok(Self {
            sink,
            lane_uid,
            req,
            reply,
            ids,
            budget,
            eos,
            token_stops,
            holdback,
            sampling,
            out,
            timing,
            logprobs,
            logprob_entries,
            stream_logprobs,
            grammar,
            tool,
            native,
            packed_mask,
            reasoning_expected,
            cache_salt,
            logprob_answer_started,
            streaming,
            sent,
            publication,
            reasoning_sent,
            stream_keepalive,
            gone,
            resume,
            cache_boundary,
            session_boundary,
            own_session_boundary,
            replay_anchor,
            probed_trailing_anchor,
            suppressed_trailing_anchor,
            exact_end_ok,
            cold_reply_head,
            cold_shared_head,
            hit_refused,
            prefix_view,
            early_prefix_attempted,
            slot,
            state_slot,
            pending,
            stopped,
            done,
            finish_detail,
            steps,
            started,
            stamp,
            chunk,
            sent_role,
            include_usage,
            include_timings,
            continuous_usage_stats,
            stream_usage_sent,
            mtp,
            mtp_launches,
            failure,
            failure_bundle,
            generated,
            per_request,
            state_arm,
            checkpoint_arm,
            host_origin,
            prefill_cohort,
            active,
            lanes_at_admission,
            session,
            media,
            had_images,
            priority,
        })
    }

    /// Reconstruct [`Live`] on the destination rank before binding the
    /// destination's fresh `slot`, `state_slot`, `pages`, and `pool_lease`.
    pub(crate) fn into_live(self) -> Live {
        Live {
            sink: self.sink,
            lane_uid: self.lane_uid,
            req: self.req,
            reply: self.reply,
            ids: self.ids,
            budget: self.budget,
            eos: self.eos,
            token_stops: self.token_stops,
            holdback: self.holdback,
            sampling: self.sampling,
            out: self.out,
            timing: self.timing,
            logprobs: self.logprobs,
            logprob_entries: self.logprob_entries,
            stream_logprobs: self.stream_logprobs,
            grammar: self.grammar,
            tool: self.tool,
            native: self.native,
            packed_mask: self.packed_mask,
            reasoning_expected: self.reasoning_expected,
            cache_salt: self.cache_salt,
            logprob_answer_started: self.logprob_answer_started,
            streaming: self.streaming,
            sent: self.sent,
            publication: self.publication,
            reasoning_sent: self.reasoning_sent,
            stream_keepalive: self.stream_keepalive,
            gone: self.gone,
            resume: self.resume,
            cache_boundary: self.cache_boundary,
            session_boundary: self.session_boundary,
            own_session_boundary: self.own_session_boundary,
            replay_anchor: self.replay_anchor,
            structural_shared_boundary: 0,
            dual_checkpoint: None,
            probed_trailing_anchor: self.probed_trailing_anchor,
            suppressed_trailing_anchor: self.suppressed_trailing_anchor,
            exact_end_ok: self.exact_end_ok,
            cold_reply_head: self.cold_reply_head,
            cold_shared_head: self.cold_shared_head,
            shared_head_pioneer: None,
            prefix_ticket: None,
            hit_refused: self.hit_refused,
            prefix_view: self.prefix_view,
            pages: Vec::new(),
            pool_lease: None,
            prefix_tag: 0,
            published_prefix_pages: 0,
            early_prefix_attempted: self.early_prefix_attempted,
            early_prefix_slot: None,
            slot: self.slot,
            state_slot: self.state_slot,
            pending: self.pending,
            stopped: self.stopped,
            done: self.done,
            finish_detail: self.finish_detail,
            steps: self.steps,
            started: self.started,
            stamp: self.stamp,
            chunk: self.chunk,
            sent_role: self.sent_role,
            include_usage: self.include_usage,
            include_timings: self.include_timings,
            continuous_usage_stats: self.continuous_usage_stats,
            stream_usage_sent: self.stream_usage_sent,
            mtp: self.mtp,
            mtp_launches: self.mtp_launches,
            failure: self.failure,
            failure_bundle: self.failure_bundle,
            completion: None,
            chat_group: None,
            generated: self.generated,
            prefill: None,
            per_request: self.per_request,
            mtp_prefill: None,
            state_arm: self.state_arm,
            checkpoint_arm: self.checkpoint_arm,
            host_origin: self.host_origin,
            prefill_cohort: self.prefill_cohort,
            active: self.active,
            lanes_at_admission: self.lanes_at_admission,
            session: self.session,
            images: Vec::new(),
            media: self.media,
            had_images: self.had_images,
            vision_feature_lease: None,
            sharded_kv_active: false,
            priority: self.priority,
        }
    }
}

impl Live {
    /// Effective scheduling priority tier (`Interactive` / `Normal` / `Background`)
    /// cached at admission from this lane's validated request body +
    /// `X-Ember-Priority` header.
    #[inline]
    pub(crate) const fn request_priority(&self) -> RequestPriority {
        self.priority
    }

    /// Receipts use the outer envelope ID. The inner chat ID also seeds tool
    /// call IDs, so changing that ID would change the wire response.
    pub(super) fn public_id(&self) -> &str {
        self.reply.envelope_id(&self.chunk)
    }

    /// Record token output timing and transition the lane's active-phase gauge
    /// from prefill into active decode once its first token is generated.
    pub(crate) fn note_token_output(&mut self, now: std::time::Instant) {
        self.timing.note(self.out.len(), now);
        if self.timing.first.is_some() || self.generated > 0 {
            if let Some(active) = self.active.as_mut() {
                active.enter_decode();
            }
        }
    }

    /// Number of leading pages in `self.pages` currently owned by a pinned
    /// `CachedPrefix` entry (either restored at admission or published early
    /// right after prefill), rather than by `self.pool_lease`.
    pub(crate) fn prefix_page_count(&self, page_tokens: usize) -> usize {
        self.published_prefix_pages
            .max(self.resume.prefix_len / page_tokens.max(1))
    }

    /// Returns this lane's [`SharedHeadKey`] while it is still the active
    /// rank-local pioneer for that uncached shared system preamble (until
    /// post-prefill early publication has run or the lane ends/fails).
    #[inline]
    pub(crate) fn active_shared_head_pioneer(&self) -> Option<SharedHeadKey> {
        let key = self.shared_head_pioneer?;
        if !self.done && !self.gone && self.failure.is_none() {
            Some(key)
        } else {
            None
        }
    }

    /// Snapshot slot of the `CachedPrefix` entry whose pages this lane is
    /// currently reading, if any.
    pub(crate) fn active_prefix_slot(&self) -> Option<i64> {
        self.early_prefix_slot
            .or((self.resume.prefix_len > 0).then_some(self.resume.prefix_slot))
    }

    /// The leased zero-based vision feature slot for this lane's `vision*` and
    /// `prefill*` rungs, or `-1` when this lane carries no active image lease.
    #[inline]
    pub(crate) fn vision_feature_slot(&self) -> i64 {
        self.vision_feature_lease
            .as_ref()
            .map_or(-1, crate::feature_slots::FeatureSlotLease::slot)
    }

    /// Release this lane's vision feature slot and drop its preprocessed pixel
    /// tensors once prefill has finished reading `VisionState.arena[slot]`.
    /// Keeps `self.had_images` intact for completion metrics, prefix-store
    /// suppression, and dual-mode Wide pinning.
    #[inline]
    pub(crate) fn release_vision_resources(&mut self) {
        self.vision_feature_lease = None;
        self.images.clear();
        self.images.shrink_to_fit();
    }

    /// Whether this lane owns the rank's one deferred host-tier return. Such a
    /// lane has a reserved image, page lease and snapshot row inside the host
    /// tier but no resident source entry and no PX2 ticket yet: promotion is
    /// the all-rank plan vote's decision, never this rank's. Cancellation and
    /// demotion abort the ticket through `prefix_abandon`'s sentinel arm.
    pub(crate) fn host_return_pending(&self) -> bool {
        self.resume.prefix_slot == HOST_RETURN_PENDING_SLOT
    }

    /// Whether this pending host-tier return already fenced and published its
    /// restored prefix into `self.cached` and only needs a free destination
    /// snapshot row to finish promotion.
    pub(crate) fn host_return_published(&self) -> bool {
        self.host_return_pending()
            && self.resume.snapshot_slot == HOST_RETURN_PUBLISHED_SNAPSHOT_SLOT
    }

    /// Whether this batch lane carries the internal boot self-test's persistent
    /// cache bypass. Prefix admission records it as `user_opt_out`; keeping the
    /// decision on the lane makes narrow restaging and finalization cacheless
    /// after the boot-wide self-test window has moved on.
    pub(crate) fn cache_bypass(&self) -> bool {
        self.prefix_view
            .is_some_and(|view| view.decision == "bypass" && view.reason == "user_opt_out")
    }

    /// Whether a rank-local world fact is still waiting for its step plan. A
    /// lane in this state is not finished, answered or freed: the plan that
    /// carries the fact releases or retires it.
    ///
    /// A plain lane-local failure waits for the plan too, but only on a
    /// multi-rank world; that decision needs the boot's world degree, so it
    /// lives on [`Serving::lane_failure_waits_for_plan`] instead of here.
    pub(crate) fn holds_world_fact(&self) -> bool {
        self.sink.is_held()
    }

    /// Whether this rank read the lane's restore/init completion row back as
    /// not this request's.
    pub(crate) fn restore_refused(&self) -> bool {
        self.sink.holds(LaneFact::RestoreRefused)
    }

    /// The local finalizer and the world vote use the same eligibility rule.
    pub(crate) fn cut_keeps_checkpoint(&self) -> bool {
        self.cut_checkpoint_span() > 0
    }

    /// Zero until this lane has a usable prompt checkpoint. Admission alone
    /// sets `cache_boundary` to the proposed hit span: don't confirm a restore
    /// that never ran. A larger accepted span already proves the prefill ran.
    pub(crate) fn cut_checkpoint_span(&self) -> usize {
        if self.failure.is_some()
            || self.holds_world_fact()
            || self.prefill.is_some()
            || self.mtp_prefill.is_some()
            || self.cache_boundary == 0
            || (self.resume.prefix_len > 0
                && self.cache_boundary == self.resume.prefix_len
                && self.per_request.prefill_started.is_none())
        {
            return 0;
        }
        self.cache_boundary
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

    /// The cumulative Chat usage a `continuous_usage_stats` stream carries on
    /// its next frame, or `None` when the count has not advanced. The completion
    /// count follows the reply trailer exactly: a default-EOS lane counts the
    /// published answer (`out.len()`); a lane with EOS suppression counts every
    /// sampled token, including a terminal stop id the answer omits.
    pub(crate) fn chat_stream_usage(&self) -> Option<super::wire::ChatUsage> {
        if !self.continuous_usage_stats {
            return None;
        }
        let completion = if self.eos == EosPolicy::default() {
            self.out.len()
        } else {
            self.usage_generated()
        } as u64;
        (completion > self.stream_usage_sent)
            .then(|| super::wire::ChatUsage::new(self.ids.len() as u64, completion))
    }

    /// Prompt prefix tokens reused for this request, covering both rank-local
    /// `SessionCache` hits and cross-rank Narrow checkpoint hydrations whose
    /// `resume.prefix_len` remains pinned to the local cache match.
    pub(crate) fn reported_cached_tokens(&self) -> usize {
        self.resume
            .prefix_len
            .max(self.per_request.hydrated_cached_tokens)
            .min(self.ids.len())
    }

    /// Record the cumulative count a published frame carried, so the next
    /// frame does not repeat an unchanged snapshot.
    pub(crate) fn note_chat_usage(&mut self, usage: super::wire::ChatUsage) {
        self.stream_usage_sent = usage.completion_tokens;
    }
}

/// The fence ledger: the `wait_until_stop` polls this boot has made and the
/// host time their sleep back-off accumulated. A step record reports the delta
/// across one round; the process ledger is static because the fence is reached
/// from the lane sink without a `Serving` borrow. Two relaxed adds per fence,
/// and a poll only happens on a fence.
pub(crate) struct FenceLedger {
    waits: std::sync::atomic::AtomicU64,
    sleep_us: std::sync::atomic::AtomicU64,
    #[cfg(test)]
    virtual_time: bool,
}

impl FenceLedger {
    pub(crate) const fn new() -> Self {
        Self {
            waits: std::sync::atomic::AtomicU64::new(0),
            sleep_us: std::sync::atomic::AtomicU64::new(0),
            #[cfg(test)]
            virtual_time: false,
        }
    }

    /// For fence policy tests, let each back-off advance the wait clock
    /// instead of parking the thread. Measurement harnesses use `new`.
    #[cfg(test)]
    pub(crate) fn with_virtual_time() -> Self {
        Self {
            virtual_time: true,
            ..Self::new()
        }
    }

    fn note_wait(&self) {
        self.waits
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    fn note_sleep(&self, pause: std::time::Duration) {
        // The back-off, not the device wait: the step record reports it as
        // `fence_sleep_us` and leaves the launch's own span to the sync.
        self.sleep_us.fetch_add(
            u64::try_from(pause.as_micros()).unwrap_or(u64::MAX),
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    /// `(polls, sleep microseconds)` recorded through this ledger.
    pub(crate) fn totals(&self) -> (u64, u64) {
        (
            self.waits.load(std::sync::atomic::Ordering::Relaxed),
            self.sleep_us.load(std::sync::atomic::Ordering::Relaxed),
        )
    }
}

static FENCE_LEDGER: FenceLedger = FenceLedger::new();

/// Spin through a normal outstanding dense launch (a C32 round is ~34 ms).
/// A stuck launch must not pin its rank core indefinitely.
pub(super) const DENSE_FENCE_SPIN: std::time::Duration = std::time::Duration::from_millis(50);

/// The process fence ledger `(polls, sleep microseconds)` since boot.
pub(crate) fn fence_totals() -> (u64, u64) {
    FENCE_LEDGER.totals()
}

/// Wait for `query` to report completion, for `stop` to request a stop, or for
/// `bound` to expire.
///
/// The first phase polls with `std::hint::spin_loop` for at most `spin`.
/// The second phase sleeps 50 µs doubling to 1 ms. The ledger records those
/// requested sleeps, not elapsed wall time. `query` runs first in both
/// phases, and `stop` is checked on every
/// iteration, so a launch that completed before the stop was observed is still
/// released. The deadline is checked on the same iterations: an event whose
/// launch never retires is a typed [`ember_cuda::PollEnd::Expired`] instead of
/// a wait with no outcome (#998, the decode path).
pub(crate) fn poll_until_stop(
    mut query: impl FnMut() -> Result<bool>,
    stop: impl Fn() -> bool,
    spin: std::time::Duration,
    ledger: &FenceLedger,
    bound: std::time::Duration,
) -> Result<ember_cuda::PollEnd> {
    ledger.note_wait();
    let started = std::time::Instant::now();
    #[cfg(test)]
    let mut virtual_elapsed = std::time::Duration::ZERO;
    let mut spinning = spin > std::time::Duration::ZERO;
    let mut pause = std::time::Duration::from_micros(50);
    loop {
        if query()? {
            return Ok(ember_cuda::PollEnd::Done);
        }
        let waited = started.elapsed();
        #[cfg(test)]
        let waited = if ledger.virtual_time {
            virtual_elapsed
        } else {
            waited
        };
        if stop() {
            return Ok(ember_cuda::PollEnd::Stopped(waited));
        }
        if waited >= bound {
            return Ok(ember_cuda::PollEnd::Expired(waited));
        }
        if spinning && waited < spin {
            std::hint::spin_loop();
            continue;
        }
        // The low-CPU fallback begins only after the spin window expires.
        spinning = false;
        #[cfg(test)]
        if ledger.virtual_time {
            virtual_elapsed += pause;
        } else {
            std::thread::sleep(pause);
        }
        #[cfg(not(test))]
        std::thread::sleep(pause);
        ledger.note_sleep(pause);
        pause = (pause * 2).min(std::time::Duration::from_millis(1));
    }
}

/// A CUDA event owned by the launch that recorded it.
///
/// A drain waits on this event and orders the readback stream behind it. A
/// dense completion event is destroyed exactly once, when the
/// [`DenseInflight`] that owns it is dropped, on every path: a committed step,
/// a refused prefetch, the `dense_inflight = None` clear, and every `?` exit
/// from the drain. An always-on speculative timing event may instead be leased
/// from a [`TimelineEventPool`]; its close calls `recycle`, which returns the
/// completed handle to the pool. Every failed, skipped or dropped path still
/// destroys it, exactly once. Owning an `Rc<Cuda>` rather than borrowing
/// `Serving` is what lets `Drop` run after a `&mut self` method has returned;
/// it also keeps the context alive if a stored inflight outlives the session
/// field's drop order.
pub(crate) struct DenseEvent {
    /// Taken by `destroy`, so the event is released once and only once.
    pub(crate) event: Option<u64>,
    pub(crate) owner: DenseEventOwner,
    /// Set only on an always-on speculative launch-bracket event leased from
    /// the pool. `recycle` returns its completed handle; `Drop` destroys it.
    pool: Option<Rc<TimelineEventPool>>,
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
        /// A fixed elapsed interval for tests that must reach a branch after
        /// the device-clock read; `None` models a probe with no device clock.
        elapsed_ns: Option<u64>,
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
            DenseEventOwner::Probe { elapsed_ns, .. } => *elapsed_ns,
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
            pool: None,
        })
    }

    /// Lease one always-on launch-bracket event from `pool`. A completed
    /// handle from an earlier round is re-recorded here; only the first two
    /// completed rounds create a timing event.
    pub(crate) fn new_pooled(
        cuda: Rc<ember_cuda::Cuda>,
        pool: Rc<TimelineEventPool>,
    ) -> Result<Self> {
        let event = match pool.take() {
            Some(event) => event,
            None => pool.create()?,
        };
        Ok(Self {
            event: Some(event),
            owner: DenseEventOwner::Cuda(cuda),
            pool: Some(pool),
        })
    }

    /// Return a completed launch-bracket handle to its pool, or destroy an
    /// unpooled event. Only a caller that has proved the round's completion
    /// wait returned and issued every elapsed read on this event may call
    /// this: once returned, no other reference to the handle may exist.
    pub(crate) fn recycle(&mut self) {
        let Some(event) = self.event.take() else {
            return;
        };
        let Some(pool) = self.pool.take() else {
            self.owner.destroy(event);
            return;
        };
        if !pool.release(event) {
            pool.destroy(event);
        }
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
    /// stop. Query first, spin on a pending event for at most 50 ms, then
    /// sleep 50 µs doubling to 1 ms between queries. A short pending fence
    /// avoids the sleep overshoot at the cost of the waiting rank's CPU; a
    /// stuck launch backs off. A stop is checked on every iteration.
    /// [`ember_cuda::PollEnd::Stopped`] or `Expired` means *no proof of
    /// completion*: the caller must not free the launch's staging frames
    /// or recycle its rows' pages (#563).
    ///
    /// `bound` is the wait's deadline ([`crate::serve::stall::DECODE_STREAM_BOUND`]).
    /// A fence's launch can never retire — the same device-side wait the
    /// restore hang sat behind — and an event query with no deadline is the
    /// decode path's last unbounded wait (#998).
    pub(crate) fn wait_until_stop(
        &self,
        bound: std::time::Duration,
    ) -> Result<ember_cuda::PollEnd> {
        poll_until_stop(
            || self.query(),
            crate::serve::shutdown::requested,
            DENSE_FENCE_SPIN,
            &FENCE_LEDGER,
            bound,
        )
    }

    /// Whether this event wraps a live CUDA driver handle that can be
    /// recycled into `Serving::event_pool`.
    pub(crate) fn is_cuda_reusable(&self) -> bool {
        self.event.is_some() && matches!(self.owner, DenseEventOwner::Cuda(_))
    }

    /// Whether the launch has completed, without waiting.
    pub(crate) fn query(&self) -> Result<bool> {
        self.owner.query(self.handle())
    }

    pub(crate) fn handle(&self) -> u64 {
        self.event.expect("a live dense event has a handle")
    }

    /// Release the event before `Drop` runs. Idempotent. A pooled handle is
    /// destroyed, never returned: this is the fail-closed path.
    pub(crate) fn destroy(&mut self) {
        self.pool = None;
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
                elapsed_ns: None,
            },
            pool: None,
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
                elapsed_ns: None,
            },
            pool: None,
        }
    }

    /// A pooled launch-bracket probe. `destroy` counts `counter` when the
    /// handle is dropped without recycle; `elapsed_ns` supplies the device
    /// interval a test needs to reach the sampled branch. The pool's handles
    /// are test values, so no driver call is made.
    #[cfg(test)]
    pub(crate) fn probe_pooled(
        handle: u64,
        counter: Arc<std::sync::atomic::AtomicUsize>,
        pool: Rc<TimelineEventPool>,
        elapsed_ns: Option<u64>,
    ) -> Self {
        Self {
            event: Some(handle),
            owner: DenseEventOwner::Probe {
                counter,
                waits: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                record_fails: false,
                elapsed_ns,
            },
            pool: Some(pool),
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
            pool: None,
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
    /// The sampled timeline's gap flag. `None` when only the always-on
    /// device/wall account armed this pair (`EMBER_STEP_TIMELINE` off).
    pub(crate) gap: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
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
        if let (Some(_), Some(gap)) = (self.end.as_ref(), self.gap.as_ref()) {
            gap.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Stable device-side copy of the session's pending page, plus its copy fence.
pub(crate) struct PendingPageScratch {
    pub(crate) source: u64,
    pub(crate) buf: ember_cuda::DeviceBuffer,
    /// Recorded on the serving stream after the device copy.
    pub(crate) event: DenseEvent,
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
/// Host source storage kept alive until a dense launch's H2D staging copies
/// are proven complete (#563).
/// Ownership wrapper for a host source backing asynchronous CUDA H2D copies
/// (#563). Dropping an armed guard without calling [`Self::disarm`] after a
/// proven stream sync leaks the inner value via `std::mem::forget` rather than
/// freeing host memory while DMA may still read it.
pub(crate) struct UnprovenGuard<T>(Option<T>);

impl<T> UnprovenGuard<T> {
    pub(crate) fn new(value: T) -> Self {
        Self(Some(value))
    }

    pub(crate) fn disarm(mut self) -> Option<T> {
        self.0.take()
    }

    pub(crate) fn as_ref(&self) -> Option<&T> {
        self.0.as_ref()
    }
}

impl<T> Drop for UnprovenGuard<T> {
    fn drop(&mut self) {
        if let Some(unproven) = self.0.take() {
            std::mem::forget(unproven);
        }
    }
}

/// Host staging backing an in-flight asynchronous dense decode launch.
///
/// Both variants hold their host source behind [`UnprovenGuard`] so any
/// unproven drop (lookahead prefetch error before `Drain(0)`, shutdown-skipped
/// cleanup, or failed stream sync) leaks the backing allocation rather than
/// freeing memory while `copy_htod_async` may still read it (#563). Call
/// [`Self::release_proven`] only after a stream sync proves the copies complete.
pub(crate) enum DenseStaged<A = crate::session::RoundUploadArena, F = ember_core::Frame> {
    /// Pageable fallback frame whose slices were passed to `copy_htod_async`.
    Frame {
        frame: UnprovenGuard<F>,
        writes: usize,
    },
    /// Locked pinned staging arena leased from `Serving::dense_upload_arenas`
    /// and returned to the pool only via [`Self::release_proven`].
    Arena {
        arena: UnprovenGuard<A>,
        writes: usize,
    },
}

impl<A, F> DenseStaged<A, F> {
    pub(crate) fn arena(arena: A, writes: usize) -> Self {
        Self::Arena {
            arena: UnprovenGuard::new(arena),
            writes,
        }
    }

    pub(crate) fn arena_ref(&self) -> Option<&A> {
        match self {
            Self::Arena { arena, .. } => arena.as_ref(),
            Self::Frame { .. } => None,
        }
    }

    pub(crate) fn frame_raw(frame: F, writes: usize) -> Self {
        Self::Frame {
            frame: UnprovenGuard::new(frame),
            writes,
        }
    }

    /// Disarm the unproven-drop guard after a proven stream sync: returns the
    /// pooled pinned arena for reuse or drops the pageable frame cleanly.
    pub(crate) fn release_proven(self) -> Option<A> {
        match self {
            Self::Frame { frame, .. } => {
                drop(frame.disarm());
                None
            }
            Self::Arena { arena, .. } => arena.disarm(),
        }
    }

    pub(crate) fn writes(&self) -> usize {
        match self {
            Self::Frame { writes, .. } | Self::Arena { writes, .. } => *writes,
        }
    }
}

impl DenseStaged {
    pub(crate) fn frame(frame: ember_core::Frame) -> Self {
        let writes = frame.writes.len();
        Self::frame_raw(frame, writes)
    }
}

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
    pub(crate) staged: Option<DenseStaged>,
    pub(crate) plan_us: u64,
    pub(crate) stage_us: u64,
    pub(crate) build_us: u64,
    pub(crate) launch_us: u64,
}

/// Inline row-map capacity matching dense's `INLINE_DRAIN` (`512`) cap so normal
/// dense cohorts build and rebuild [`DenseRowMap`] with zero heap allocation.
const INLINE_DENSE_ROWS: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DenseRowEntry {
    slot: i64,
    generation: i64,
    row: usize,
}

impl DenseRowEntry {
    const EMPTY: Self = Self {
        slot: 0,
        generation: 0,
        row: 0,
    };
}

#[allow(clippy::large_enum_variant)]
enum DenseRowStorage {
    /// Zero-work empty map used when `live.is_empty()` at drain entry.
    Empty,
    Inline {
        entries: [DenseRowEntry; INLINE_DENSE_ROWS],
        len: usize,
    },
    Heap(Vec<DenseRowEntry>),
}

/// Sorted `(slot, generation, row)` index over a [`DenseInflight`] launch,
/// replacing repeated `O(L²)` linear [`DenseInflight::row_for`] scans across
/// `drain_dense_inflight`, `read_inflight_rows`, `collect_page_tag_checks`, and
/// the end-of-drain successor fence with `O(L log L)` binary search and zero
/// heap allocation for cohorts up to `INLINE_DENSE_ROWS` (`512`).
pub(crate) struct DenseRowMap {
    storage: DenseRowStorage,
}

impl DenseRowMap {
    /// Construct an empty map without initializing inline storage or allocating.
    #[inline]
    pub(crate) fn empty() -> Self {
        Self {
            storage: DenseRowStorage::Empty,
        }
    }

    /// Build a sorted row index from `min(inflight.slots.len(), inflight.generations.len())`,
    /// preserving exact `.zip` truncation and first-wins duplicate-key parity.
    pub(crate) fn new(inflight: &DenseInflight) -> Self {
        let mut map = Self::empty();
        map.rebuild(inflight);
        map
    }

    /// Refill and re-sort this map in place for `inflight`, reusing existing
    /// inline storage or `Vec` capacity with zero additional heap allocation.
    pub(crate) fn rebuild(&mut self, inflight: &DenseInflight) {
        let n = inflight.slots.len().min(inflight.generations.len());
        if n == 0 {
            match &mut self.storage {
                DenseRowStorage::Empty => {}
                DenseRowStorage::Inline { len, .. } => *len = 0,
                DenseRowStorage::Heap(vec) => vec.clear(),
            }
            return;
        }
        if n <= INLINE_DENSE_ROWS {
            match &mut self.storage {
                DenseRowStorage::Empty => {
                    let mut entries = [DenseRowEntry::EMPTY; INLINE_DENSE_ROWS];
                    fill_and_sort_dense_entries(&mut entries[..n], inflight, n);
                    self.storage = DenseRowStorage::Inline { entries, len: n };
                }
                DenseRowStorage::Inline { entries, len } => {
                    fill_and_sort_dense_entries(&mut entries[..n], inflight, n);
                    *len = n;
                }
                DenseRowStorage::Heap(vec) => {
                    refill_and_sort_dense_vec(vec, inflight, n);
                }
            }
        } else {
            match &mut self.storage {
                DenseRowStorage::Heap(vec) => {
                    refill_and_sort_dense_vec(vec, inflight, n);
                }
                DenseRowStorage::Empty | DenseRowStorage::Inline { .. } => {
                    let mut vec = Vec::with_capacity(n);
                    refill_and_sort_dense_vec(&mut vec, inflight, n);
                    self.storage = DenseRowStorage::Heap(vec);
                }
            }
        }
    }

    #[inline]
    fn as_slice(&self) -> &[DenseRowEntry] {
        match &self.storage {
            DenseRowStorage::Empty => &[],
            DenseRowStorage::Inline { entries, len } => &entries[..*len],
            DenseRowStorage::Heap(vec) => vec.as_slice(),
        }
    }

    /// Exact first-wins `O(log N)` counterpart to [`DenseInflight::row_for`]:
    /// entries are sorted ascending by `(slot, generation, row)`, so strict `<`
    /// `partition_point` on `(slot, generation)` lands on the lowest `row` for
    /// any duplicate key.
    #[inline]
    pub(crate) fn row_for(&self, lane: &Live) -> Option<usize> {
        let rows = self.as_slice();
        if rows.is_empty() {
            return None;
        }
        let key = (lane.slot, lane.resume.generation);
        let index = rows.partition_point(|e| (e.slot, e.generation) < key);
        match rows.get(index) {
            Some(e) if (e.slot, e.generation) == key => Some(e.row),
            _ => None,
        }
    }

    /// Whether every lane in `lanes` has a row in this launch (`true` for empty `lanes`).
    #[inline]
    pub(crate) fn covers_slice(&self, lanes: &[Live]) -> bool {
        lanes.is_empty() || lanes.iter().all(|lane| self.row_for(lane).is_some())
    }

    /// Whether any lane in `live` still reads this launch (`false` for empty `live`).
    #[inline]
    pub(crate) fn has_live_row(&self, live: &[Live]) -> bool {
        !live.is_empty() && live.iter().any(|lane| self.row_for(lane).is_some())
    }
}

#[inline]
fn fill_and_sort_dense_entries(dst: &mut [DenseRowEntry], inflight: &DenseInflight, n: usize) {
    for (row, (dst_entry, (&slot, &generation))) in dst
        .iter_mut()
        .zip(inflight.slots[..n].iter().zip(&inflight.generations[..n]))
        .enumerate()
    {
        *dst_entry = DenseRowEntry {
            slot,
            generation,
            row,
        };
    }
    dst.sort_unstable_by_key(|e| (e.slot, e.generation, e.row));
}

#[inline]
fn refill_and_sort_dense_vec(vec: &mut Vec<DenseRowEntry>, inflight: &DenseInflight, n: usize) {
    vec.clear();
    vec.reserve(n);
    for (row, (&slot, &generation)) in inflight.slots[..n]
        .iter()
        .zip(&inflight.generations[..n])
        .enumerate()
    {
        vec.push(DenseRowEntry {
            slot,
            generation,
            row,
        });
    }
    vec.sort_unstable_by_key(|e| (e.slot, e.generation, e.row));
}

#[cfg(test)]
thread_local! {
    static ROW_FOR_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_row_for_lookups() {
    ROW_FOR_LOOKUPS.with(|c| c.set(0));
}

#[cfg(test)]
pub(crate) fn row_for_lookup_count() -> usize {
    ROW_FOR_LOOKUPS.with(std::cell::Cell::get)
}

impl DenseInflight {
    /// Build a sorted [`DenseRowMap`] index for bulk lookups across this launch.
    pub(crate) fn row_map(&self) -> DenseRowMap {
        DenseRowMap::new(self)
    }

    /// The launch row for `lane`, or `None` when this launch did not stage it
    /// (it finished at the previous commit, or its slot was reused).
    pub(crate) fn row_for(&self, lane: &Live) -> Option<usize> {
        #[cfg(test)]
        ROW_FOR_LOOKUPS.with(|c| c.set(c.get().saturating_add(1)));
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
    #[cfg(test)]
    pub(crate) fn covers(&self, lanes: &[&Live]) -> bool {
        if lanes.is_empty() {
            return true;
        }
        let map = self.row_map();
        lanes.iter().all(|lane| map.row_for(lane).is_some())
    }

    /// Slice counterpart to [`Self::covers`] avoiding a temporary `Vec<&Live>`.
    #[cfg(test)]
    pub(crate) fn covers_slice(&self, lanes: &[Live]) -> bool {
        if lanes.is_empty() {
            return true;
        }
        self.row_map().covers_slice(lanes)
    }

    /// Whether any current lane still reads this launch. A prefetched step
    /// whose only lanes finished (or whose slots were reused) has no reader;
    /// its completion frame must not be read or committed into the new cohort.
    #[cfg(test)]
    pub(crate) fn has_live_row(&self, live: &[Live]) -> bool {
        if live.is_empty() {
            return false;
        }
        self.row_map().has_live_row(live)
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
/// outcome. A staged round holds no Engram ticket: its launch arms one.
/// `staged` and `zeros` are the host source bytes the asynchronous H2D copies
/// read; they must outlive the staging event. A round that is launched keeps
/// them until its own sync; a round the dense path fences keeps them in
/// `Serving::spec_fenced` until `spec_upload_event` proves the copies complete,
/// while the serving stream waits for that event, so the host never blocks on
/// it.
/// Two-phase split state carried on a pipelined C1 [`StagedSpecRound`].
///
/// Phase 1 (`packed-proposal`) is staged and queued behind the previous
/// round's `packed-verify` on the serving stream with zero Engram tickets.
/// Once `packed-proposal` completes, the midpoint reads `proposal_confidence`,
/// selects the optimal `packed-verify` rung `P_t` across all TP ranks, and
/// launches phase 2 reusing the already-staged ABI-6 device inputs.
pub(crate) struct StagedSplitRound {
    /// Phase-1 `packed-proposal` graph that produced `proposal_confidence`.
    pub(crate) proposal: crate::mtp_serve::NamedSpecGraph,
    /// Legal phase-2 `packed-verify` candidates sorted ascending by `packed`.
    pub(crate) verifiers: Vec<crate::mtp_serve::NamedSpecGraph>,
    /// Wall instant when phase 1 (`packed-proposal`) began executing on the
    /// GPU (previous round's `verify_done_at` when queued, or phase-1 launch
    /// when serial/first).
    pub(crate) round_started_at: std::time::Instant,
    /// Measured phase-1 (`packed-proposal`) duration in microseconds.
    pub(crate) draft_us: u64,
    /// Measured midpoint (`proposal_confidence` read + Dinkelbach + TP
    /// agreement + phase-2 launch) duration in microseconds.
    pub(crate) mid_us: u64,
    /// Why [`SplitDepthController`] picked phase 2's `packed-verify` rung.
    pub(crate) reason: crate::mtp_serve::split_depth::SplitVerifyReason,
    /// `true` once phase 2 (`packed-verify`) has been launched on `self.stream`
    /// and the enclosing [`StagedSpecRound`] reflects the verify graph.
    pub(crate) verify_launched: bool,
    /// Phase-1 `proposal_confidence` matrix read at the midpoint, carried into
    /// `settle_spec_round` so phase 2 never re-reads `proposal_confidence`.
    pub(crate) confidence: Option<crate::session::FeedbackMatrix>,
}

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
    /// The lane's page count when its page-table row was staged. The next
    /// boundary may grow a pooled lane after this stage, and the frame cannot
    /// be patched then; a different count means this successor's page row is
    /// short and it must be fenced, not launched.
    pub(crate) pages_len: usize,
    /// Device executable the staged frame launches.
    pub(crate) exec: u64,
    /// Host source buffers for the asynchronous staging pass. They are held
    /// for lifetime, not read: the queued `copy_htod_async` calls may read
    /// them until the staging event fires.
    #[allow(dead_code)]
    pub(crate) staged: Option<ember_core::Frame>,
    #[allow(dead_code)]
    pub(crate) zeros: Vec<Vec<u8>>,
    /// The ticket this launch armed. It must outlive the launch record; the
    /// drain consumes the delivery's ticket with `finish_engram_after`.
    pub(crate) ticket: Option<crate::engram_delivery::EngramTicketGuard>,
    /// Staging-stream event the launch waits on. `None` for a round staged on
    /// the serving stream (the wave's first round), where today's order is
    /// already the only order.
    pub(crate) upload_event: Option<u64>,
    /// The pageable H2D copies this round's frame staging enqueued (the
    /// `[ batch ] spec round` line's `uploads`/`skipped`/`staged_bytes`).
    pub(crate) upload_counts: super::mtp::wave_upload::UploadCounts,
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
    /// Host microseconds the graph build inside `stage_us` took.
    pub(crate) build_us: u64,
    /// Host microseconds this round's launch waited at the world launch gate.
    pub(crate) gate_us: u64,
    /// The gate wait in nanoseconds, the step timeline's unit.
    pub(crate) gate_ns: u64,
    /// The armed event pair and whether both events recorded. `None` unless
    /// `EMBER_PROFILE_STEPS` or `EMBER_STEP_TIMELINE` asked for a window.
    pub(crate) events: Option<(DenseEvent, DenseEvent)>,
    pub(crate) events_ok: bool,
    /// The host's reaction lag from this round's `end` event to a wake event
    /// the host recorded on the stream its completion wait drained, in device
    /// microseconds. `None` when the pair was not armed or not recorded, or
    /// the probe could not be read.
    pub(crate) wake_us: Option<u64>,
    /// The world plan-board rendezvous that decided this round's plan:
    /// submission to the last rank's arrival, and that arrival to the wake.
    pub(crate) board_wait_us: u64,
    pub(crate) board_wake_us: u64,
    /// The fence ledger when this round's launch was submitted, so its step
    /// record reports the polls this round made, not the boot's.
    pub(crate) fence_before: (u64, u64),
    /// Two-phase split proposal/verify metadata when this C1 pipeline round
    /// runs `packed-proposal` -> `proposal_confidence` -> `packed-verify`.
    pub(crate) split: Option<StagedSplitRound>,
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

    /// Whether the page-table row this round staged still covers the lane.
    ///
    /// A pooled lane can grow between the stage and the launch. The staged
    /// frame carries the old row, so a length change retires the round rather
    /// than launching a graph whose KV writes the table cannot name.
    pub(crate) fn page_row_fits(&self, lane: &Live) -> bool {
        self.pages_len == lane.pages.len()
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

impl Serving {
    /// Publish only the ABI-validated lane transaction. The stream writer
    /// handoff, if enabled, is a subset of this host span.
    ///
    /// A grouped wave passes `defer`: it applies the state now and leaves a
    /// lane that may defer owing its stream write; [`Self::hand_off_publications`]
    /// renders it after the next launch. The inline callers (a lane that must
    /// publish now) pass `false`. A publication still owed from an earlier
    /// round is settled first, and an inline one waits for the lane's batched
    /// frames, so the lane's frames stay in round order.
    pub(crate) fn apply_mtp_commit(
        &mut self,
        live: &mut Live,
        outcome: &crate::mtp_serve::CommitOutcome,
        trace_step: i64,
        graph: &str,
        defer: bool,
    ) -> Result<()> {
        if live.sink.owes_publication() {
            self.settle_owed_publication(live)?;
        }
        let clock = self.spec_publish_clock();
        if clock.is_some() {
            host_trace::begin_publication();
        }
        let prev_len = live.out.len();
        let prev_gen = live.generated;
        commit_mtp_outcome(live, outcome, trace_step, graph, self.trace_tokens)?;
        self.metrics
            .phase
            .live_tokens()
            .record_decode(live.generated.saturating_sub(prev_gen) as u64);
        super::host_stop::apply_mtp_host_stop(
            live,
            &self.tokenizer,
            prev_len,
            Some(&outcome.publish),
        )?;
        // A lane the window plan saw hang up stays held/ended here, before the
        // defer decision: it publishes nothing, so it must never leave a
        // publication owed.
        self.hold_window_hangup(live);
        if defer && publication_may_defer(live) {
            live.sink.owe_publication();
        } else {
            self.drain_lane_batches(live);
            publish_mtp_round(live, &self.tokenizer, &mut self.metrics)?;
        }
        self.note_spec_publish(clock);
        Ok(())
    }

    /// Wait until no handed-off batch still holds this lane's frames, so a
    /// direct write cannot overtake them.
    fn drain_lane_batches(&mut self, live: &mut Live) {
        if live.sink.take_in_flight() {
            self.round_publisher.drain();
        }
    }

    /// After a round's launch: render every lane's owed publication into one
    /// batch (`RoundSpan::Render`) and give the batch to the publication
    /// thread in one send (`RoundSpan::Handoff`), which fans it out to the
    /// lanes' writers off this thread. Every lane is rendered even after an
    /// error; the first error is returned.
    pub(crate) fn hand_off_publications(&mut self, lives: &mut [Live]) -> Result<()> {
        self.acct(super::RoundSpan::Render);
        let mut first = Ok(());
        for live in lives.iter_mut() {
            if !live.sink.take_owed() {
                continue;
            }
            live.sink.begin_staging();
            let rendered = publish_mtp_round(live, &self.tokenizer, &mut self.metrics);
            live.sink.end_staging(&mut self.round_publisher);
            if first.is_ok() {
                first = rendered;
            }
        }
        self.acct(super::RoundSpan::Handoff);
        self.round_publisher.hand_off();
        first
    }

    /// Make the stream write a deferred commit left owing, if any, after the
    /// lane's batched frames are delivered. Every seam that could write
    /// anything else to the lane (a dense round, a finish, a failure answer,
    /// a wave abort) calls this first.
    pub(crate) fn settle_owed_publication(&mut self, live: &mut Live) -> Result<()> {
        self.drain_lane_batches(live);
        if !live.sink.take_owed() {
            return Ok(());
        }
        publish_mtp_round(live, &self.tokenizer, &mut self.metrics)
    }

    /// [`Self::settle_owed_publication`] for every lane, in lane order. Every
    /// lane is settled even after an error; the first error is returned.
    pub(crate) fn settle_owed_publications(&mut self, lives: &mut [Live]) -> Result<()> {
        let mut first = Ok(());
        for live in lives {
            let settled = self.settle_owed_publication(live);
            if first.is_ok() {
                first = settled;
            }
        }
        first
    }
}

/// Whether a committed lane's stream write may wait for the next launch.
///
/// Only a plain streaming lane that keeps decoding: a finishing or stopped
/// lane publishes its finalisation inline (the boundary finishes it next), a
/// held lane publishes nothing anyway, and a completion choice or a logprob
/// stream keeps its shared-socket and entry bookkeeping on today's path.
pub(crate) fn publication_may_defer(live: &Live) -> bool {
    live.streaming
        && !live.done
        && !live.stopped
        && !live.gone
        && !live.sink.is_held()
        && live.completion.is_none()
        && live.logprobs.is_none()
}

/// Apply one committed speculative outcome to its serving lane: the inline
/// publication [`Serving::apply_mtp_commit`] makes when the round does not
/// defer its frames.
///
/// It advances the published text, the pending/budget/terminal state and the
/// step count, then streams the new delta through the normal transform.
/// Keeping it as a free function lets the deterministic seam harness exercise
/// the exact code `decode_spec_group` runs without a CUDA-backed `Serving`.
#[cfg(test)]
pub(crate) fn apply_mtp_outcome(
    live: &mut Live,
    outcome: &crate::mtp_serve::CommitOutcome,
    tokenizer: &ember_core::Tokenizer,
    metrics: &mut Metrics,
    trace_step: i64,
    graph: &str,
) -> Result<()> {
    let prev_len = live.out.len();
    let prev_gen = live.generated;
    commit_mtp_outcome(
        live,
        outcome,
        trace_step,
        graph,
        crate::session::trace_tokens_enabled(),
    )?;
    metrics
        .phase
        .live_tokens()
        .record_decode(live.generated.saturating_sub(prev_gen) as u64);
    super::host_stop::apply_mtp_host_stop(live, tokenizer, prev_len, Some(&outcome.publish))?;
    publish_mtp_round(live, tokenizer, metrics)
}

impl crate::profile::RoundLedgerRow {
    /// Assemble one full ledger row from the plan/length, the committed
    /// [`ember_core::mtp::Publish`] and the committed lane sidecar.
    ///
    /// Called only inside an `EMBER_PROFILE_STEPS` gate. `p`/`drafts` come from
    /// the executed signed graph, `planned` is the lane's staged length, and
    /// the sidecar supplies the counters the publish projection does not keep.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_commit(
        slot: i64,
        p: usize,
        drafts: usize,
        planned: usize,
        publish: &ember_core::mtp::Publish,
        limits: &ember_core::mtp::Limits,
        lane: &ember_core::mtp::Lane,
    ) -> crate::profile::RoundLedgerRow {
        use ember_core::mtp::CommitCause;
        let end = match publish.cause {
            CommitCause::Continuing => crate::profile::RoundEnd::Continuing,
            CommitCause::Eos => crate::profile::RoundEnd::Eos,
            CommitCause::StopString => crate::profile::RoundEnd::StopString,
            CommitCause::Grammar => crate::profile::RoundEnd::Grammar,
            CommitCause::Budget => crate::profile::RoundEnd::Budget,
            CommitCause::Context => crate::profile::RoundEnd::Context,
            CommitCause::Device => crate::profile::RoundEnd::Device,
        };
        Self::new(
            slot,
            crate::profile::RoundLedger {
                generation: lane.generation,
                sequence: lane.last_sequence.unwrap_or(-1),
                p,
                legal: drafts.min(planned.saturating_sub(1)),
                offered: publish.offered,
                accepted: publish.accepted,
                emitted: publish.published.len(),
                device_emitted: publish.device_emitted,
                remaining_output: limits.max_new_tokens.saturating_sub(lane.generated),
                remaining_context: limits.context_tokens.saturating_sub(lane.consumed),
                end,
            },
        )
    }

    /// Add only the causes the serving lane owns. The core commit already
    /// separated EOS from a host stop string and the budget from the context
    /// tail; this never re-derives those from `End`. Grammar completion stays
    /// `Grammar` here: whether the final answer is a tool call is the request
    /// parser's decision at finalisation, not a property of the declared
    /// tools.
    pub(crate) fn observe_live(&mut self, live: &Live) {
        use crate::profile::RoundEnd;
        if live.gone {
            // The request has no reader left; this is the observed delivery
            // end even when the round also sampled a terminal.
            self.round.end = RoundEnd::Disconnect;
        } else if live.finish_detail.is_some() {
            // A plan-level retirement (today the exhausted KV pool) ended the
            // lane without another committed round to carry it.
            self.round.end = RoundEnd::Retirement;
        } else if live
            .mtp
            .as_ref()
            .is_some_and(|sidecar| sidecar.host_stopped)
        {
            self.round.end = RoundEnd::StopString;
        }
    }
}

/// The state half of [`apply_mtp_outcome`]: the published text, the
/// pending/budget/terminal state and the step count. Writes no byte.
pub(crate) fn commit_mtp_outcome(
    live: &mut Live,
    outcome: &crate::mtp_serve::CommitOutcome,
    trace_step: i64,
    graph: &str,
    trace_tokens: bool,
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
    // Keep `live.generated` cumulative across dual-mode Phase-2c `restore*`
    // rebases (which reset device `sidecar.lane.generated` to `0` while
    // preserving cumulative `usage` and `consumed - prompt_tokens`), so page
    // growth (`lane_committed` -> `grow_decode_pages`) and cumulative budget
    // checks never collapse back to the post-restore counter.
    live.generated = lane
        .lane
        .generated
        .max(lane.lane.usage)
        .max(lane.lane.consumed.saturating_sub(lane.lane.prompt_tokens));
    // A client that left stays stopped and done; only a pending window plan
    // holds it in the launch set (`Serving::hold_window_hangup`), and that
    // hold is re-applied at every commit it covers. Inline, a hang-up is seen
    // at this round's own publication, after which the lane takes no commit; a
    // deferred publication sees it after the next launch, so that round's
    // commit still lands here and must not revive the lane. `gone` alone
    // decides the hold; the committed tokens decide the finish
    // (`mtp_lane_done`).
    live.stopped = live.gone || mtp_end_is_stop(lane.lane.end);
    live.done = live.gone || mtp_lane_done(live, lane.lane.end);
    live.steps = live.steps.saturating_add(1);
    if trace_tokens {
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
    Ok(())
}

/// The stream half of [`apply_mtp_outcome`]: the lane's new delta through the
/// normal transform. A client that left cancels this lane only.
pub(crate) fn publish_mtp_round(
    live: &mut Live,
    tokenizer: &ember_core::Tokenizer,
    metrics: &mut Metrics,
) -> Result<()> {
    // A client that already left reads nothing more. Inline this never
    // happens (the round that saw the hang-up was the lane's last commit); a
    // deferred publication can see it after a later round committed.
    if live.gone {
        return Ok(());
    }
    // The speculative publication is this lane's first visible content, so the
    // clock starts here, not at `finish_lane`. `note` ignores a round that
    // republishes no new token.
    live.note_token_output(std::time::Instant::now());
    // The narrow and speculative rounds that publish in their own tail account
    // this span in their `[ host ] round` sample; a deferred handoff charges it
    // to no round, which is why the sampler is read only by the round that
    // opened the counters.
    let t_publication = host_trace::armed().then(std::time::Instant::now);
    // Deferred speculative publication (`hand_off_publications`) can run while
    // `decode_spec_group` temporarily took ownership of `live.mtp` (`take_lanes`)
    // for lanes whose stream delta does not consult `live.mtp` (no `chat_group`,
    // no `/v1/completions` lane, and no non-default-EOS `continuous_usage_stats`).
    // Assert that exact invariant in debug builds before delegating to `stream_delta`.
    debug_assert!(
        live.mtp.is_some()
            || (live.chat_group.is_none()
                && live.completion.is_none()
                && !(live.continuous_usage_stats && live.eos != EosPolicy::default())),
        "MTP streaming without a sidecar on a lane whose delta reads live.mtp"
    );
    let published = super::stream::stream_delta(live, tokenizer, live.done || live.stopped);
    if let Some(t) = t_publication {
        host_trace::note_publication(u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX));
    }
    if let Err(e) = published {
        if !cancel_gone_lane(live, &e, metrics) {
            return Err(e);
        }
    }
    Ok(())
}
