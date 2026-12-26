//! The untagged cohort, wave/job/admission types, queue statics, ingest and the idle wait; moved out of `serve.rs` unchanged (wave 0).
use super::*;

/// The generation an untagged dispatch carries.
///
/// The world front tags every wave it forms (`X-Ember-Wave-Id`), so a world
/// launch almost always names a real wave id. An untagged job reaches a rank's
/// own port: a direct client in a single-rank boot, or a diagnostic probe. It
/// has no wave to name, so it carries this reserved generation; every rank
/// serving the same request carries it too, and the per-rank ordinal still
/// separates the launches.
pub(crate) const UNTAGGED_WAVE: u64 = u64::MAX;

/// Whether a cohort at `generation` may enter a rank world's ordered launch
/// stream.
///
/// A multi-rank world has one ordered stream of tagged cohorts: the world front
/// stamps every wave it forms (`X-Ember-Wave-Id`) and every rank enters that
/// wave's launches in the same order. A cohort that reached one rank's own port
/// without a tag carries [`UNTAGGED_WAVE`]; its launch identities can never pair
/// with a tagged wave's, so its gate entry parks until the deadline, poisons the
/// gate for every rank and stops the world. Replay 6 died exactly there: two
/// ranks left wave 30 and voted an untagged cohort at generation `u64::MAX`,
/// entry 5203, while their peers were still in the wave at entry 5202
/// (`docs/464-untagged-cohort-and-the-gate.md`).
///
/// A one-rank world is the exception: its gate has no peer to pair with, so
/// `degree == 1` releases on arrival and an untagged cohort is just a direct
/// client. A boot with no world has no gate at all.
pub(crate) fn untagged_cohort_in_world(degree: usize, generation: u64) -> bool {
    degree > 1 && generation == UNTAGGED_WAVE
}

/// The public answer for a cohort the world front did not tag.
pub(crate) const UNTAGGED_COHORT_MESSAGE: &str =
    "this rank is one rank of a multi-rank world: use the \
                                       world front's public port. A request that reaches a rank \
                                       directly carries no wave tag, so its launches cannot be \
                                       agreed with the other ranks";

/// A cohort one rank served without the world front's wave tag.
///
/// It is a refusal, not a desync: the cohort never entered the gate or the plan
/// board, so no rank is waiting on it. The dispatch seam refuses the whole
/// cohort before admission and answers every row typed; the rendezvous guards
/// keep any other path from entering the world's launch stream untagged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct UntaggedCohort {
    pub(crate) degree: usize,
}

impl std::fmt::Display for UntaggedCohort {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "untagged cohort in a {}-rank world: {}",
            self.degree, UNTAGGED_COHORT_MESSAGE
        )
    }
}

impl std::error::Error for UntaggedCohort {}

/// The refusal a rendezvous raises for an untagged cohort, or `None` when the
/// cohort may enter the world's launch stream.
pub(crate) fn untagged_cohort_refusal(
    world: Option<&crate::rank_group::RankWorld>,
    generation: u64,
) -> Option<UntaggedCohort> {
    let degree = world.map_or(1, crate::rank_group::RankWorld::degree);
    untagged_cohort_in_world(degree, generation).then_some(UntaggedCohort { degree })
}

/// Serve one untagged dispatch's rows on this rank.
///
/// A multi-rank world refuses the generation routes with a typed 400 before
/// admission and before any launch, and serves the diagnostic routes
/// (`/health`, `/metrics`, `/v1/models`, `/internal/record`, `/`) rank-locally.
/// The production dispatch loop and the SIM4 replay both call this, so the
/// replay exercises the same refusal a direct client reaches at a rank port.
///
/// Returns `false` when no multi-rank world is installed: the caller's normal
/// untagged dispatch must run.
pub(crate) fn serve_untagged_dispatch(serving: &mut Serving, jobs: &mut Vec<BatchRow>) -> bool {
    let Some(world) = serving.rank_world().filter(|world| world.degree() > 1) else {
        return false;
    };
    let refusal = UntaggedCohort {
        degree: world.degree(),
    };
    let mut rank_reads = Vec::with_capacity(jobs.len());
    for row in jobs.drain(..) {
        if !refuses_untagged(world.degree(), &row.method, &row.path) {
            rank_reads.push(row);
            continue;
        }
        // The producer is the diagnosis: the world front tags every generation
        // cohort it forms, so this generation row reached the rank's own port
        // (a direct client or a diagnostic probe).
        serve_err!(
            "[  warn  ] World.  refusing an untagged {} {}: {refusal}",
            row.method,
            row.path
        );
        let mut conn = NetConn::new(row.stream);
        // This refusal is written on a connection built from the row, so it
        // carries the grant itself; the read rows below re-enter dispatch,
        // which records it there.
        grant_origin(&mut conn, &serving.cors_origins, &row.headers);
        reply_error(
            &mut conn,
            &mut serving.metrics,
            "400 Bad Request",
            &refusal.to_string(),
            "invalid_request_error",
            "untagged_cohort",
        );
    }
    // These rows take no gate entry and no plan key: serve them on the rank's
    // single path, never through `handle_batch`. An empty-candidate cohort
    // votes at the gate (`handle_batch_inner`'s `candidates.is_empty` arm), and
    // that vote at `UNTAGGED_WAVE` is exactly the entry the refusal above keeps
    // out of the world.
    for row in rank_reads {
        if let Err(e) = serving.handle(
            row.stream,
            row.method,
            row.path,
            row.body,
            row.headers,
            Some(row.enqueued_at),
        ) {
            serve_err!("[  warn  ] request: {e:#}");
            let mut dead = serving.context_dead;
            note_cuda_error(&mut dead, &e);
            serving.context_dead = dead;
        }
    }
    true
}

/// One request's place in a wave the world front formed.
///
/// The front writes the same `(id, lanes)` on every request of one wave and a
/// distinct `lane` per request. The rank server holds the wave's jobs until all
/// `lanes` are queued and dispatches them in `lane` order, so every rank stages
/// the same lane set in the same order. Without this, two ranks can admit the
/// same requests in different orders, stage different prefill graphs, and wait
/// on each other at the world launch gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WaveTag {
    pub(crate) id: u64,
    pub(crate) lane: usize,
    pub(crate) lanes: usize,
}

impl WaveTag {
    /// Parse `X-Ember-Wave-Id`, `-Lane` and `-Lanes` from a request's header
    /// block. All three must be well formed and `lane < lanes`; a partial or
    /// impossible tag is ignored, and the job takes the ordinary admission
    /// path rather than joining a wave it cannot describe.
    pub(crate) fn parse(headers: &str) -> Option<Self> {
        let id = header_value(headers, "x-ember-wave-id")?.parse().ok()?;
        let lane = header_value(headers, "x-ember-wave-lane")?.parse().ok()?;
        let lanes: usize = header_value(headers, "x-ember-wave-lanes")?.parse().ok()?;
        (lanes > 0 && lane < lanes).then_some(WaveTag { id, lane, lanes })
    }

    /// Parse the tag from bytes that may end mid-header (a connection refused
    /// at accept, a malformed read, a read-deadline close). The header block is
    /// used when its terminator is present; otherwise only CRLF-terminated
    /// header lines received so far are scanned. A missing or partial tag stays
    /// `None`: a line cut off mid-value must not name a truncated wave id, lane
    /// or lane count.
    pub(crate) fn parse_bytes(bytes: &[u8]) -> Option<Self> {
        let end = match memchr::memmem::find(bytes, b"\r\n\r\n") {
            Some(offset) => offset + 2,
            None => memchr::memmem::rfind(bytes, b"\r\n")? + 2,
        };
        Self::parse(&String::from_utf8_lossy(&bytes[..end]))
    }
}

/// How many lane requests of one world wave this rank's front has handled.
///
/// The world front writes every lane of a wave to every rank before it reads
/// any response (`world_proxy::send_wave`), but the writes are separate
/// connections and the rank's poll front takes them as they become readable.
/// The admission hold is a *batching* window, not a lane-delivery deadline: a
/// rank that treated `oldest + hold` as proof a lane was lost aborted the
/// world on a handoff spread of a few milliseconds (`wave 41 delivered 23 of
/// 27 lanes`, #360 §4).
///
/// The front records every lane it disposes of, whether or not the request
/// reaches the admission channel. A handoff is counted under the same lock as
/// the `try_send`; a lane dropped before handoff is recorded by the seam that
/// dropped it, using the tag in the header bytes it received:
///
/// * an over-limit connection is refused at accept, so the reject worker reads
///   only the request header block to attribute the 429 to its wave;
/// * a malformed request, a read-deadline close, and an EOF before a complete
///   request keep their partial header block, and that block is scanned for the
///   tag.
///
/// A wave is complete at the announced lane count; from that point no lane of
/// it is still on its way, so a short queue is a real loss rather than a slow
/// write.
#[derive(Default)]
pub(crate) struct WaveDelivery {
    pub(crate) waves: std::sync::Mutex<
        std::collections::HashMap<u64, std::sync::Arc<WaveArrival>, crate::serve::SlotBuildHasher>,
    >,
}

/// One wave's delivery and byte-progress counters.
///
/// The counters are atomics, so a front that is inside a handoff never makes
/// the dispatch loop wait behind it. The map lock only guards the lookup, and
/// `forget` cannot make a late observation re-create the entry: the handoff
/// captures its `Arc` before running the handoff closure, and `progress`
/// updates an existing entry only.
#[derive(Debug)]
pub(crate) struct WaveArrival {
    pub(crate) lanes: usize,
    /// Lanes this rank's front has disposed of (handed off or dropped).
    pub(crate) seen: std::sync::atomic::AtomicUsize,
    pub(crate) complete: std::sync::atomic::AtomicBool,
    /// Bytes the front has read for this wave. A change means the front is
    /// still draining a lane body; a `Failing` wait resets its bound when this
    /// moves and fires when it does not.
    pub(crate) bytes: std::sync::atomic::AtomicU64,
    /// Monotonic milliseconds since the process's first delivery observation.
    pub(crate) last_progress_ms: std::sync::atomic::AtomicU64,
}

impl WaveArrival {
    pub(crate) fn new(tag: WaveTag) -> Self {
        let now = wave_now_ms();
        Self {
            lanes: tag.lanes,
            seen: std::sync::atomic::AtomicUsize::new(0),
            complete: std::sync::atomic::AtomicBool::new(false),
            bytes: std::sync::atomic::AtomicU64::new(0),
            last_progress_ms: std::sync::atomic::AtomicU64::new(now),
        }
    }

    pub(crate) fn observe(&self) {
        let seen = self
            .seen
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
            .saturating_add(1);
        if seen >= self.lanes {
            self.complete
                .store(true, std::sync::atomic::Ordering::Release);
        }
    }

    pub(crate) fn progress(&self, bytes: usize) {
        self.bytes
            .fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed);
        self.last_progress_ms
            .store(wave_now_ms(), std::sync::atomic::Ordering::Release);
    }

    pub(crate) fn seen(&self) -> usize {
        self.seen.load(std::sync::atomic::Ordering::Acquire)
    }

    pub(crate) fn complete(&self) -> bool {
        self.complete.load(std::sync::atomic::Ordering::Acquire)
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.bytes.load(std::sync::atomic::Ordering::Acquire)
    }
}

/// A monotonic millisecond clock shared by every rank in the process.
pub(crate) fn wave_now_ms() -> u64 {
    static EPOCH: std::sync::LazyLock<std::time::Instant> =
        std::sync::LazyLock::new(std::time::Instant::now);
    EPOCH.elapsed().as_millis() as u64
}

/// A wave whose announced lanes have stopped making progress.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct WaveStall {
    pub(crate) wave: u64,
    pub(crate) lanes: usize,
    pub(crate) seen: usize,
    pub(crate) idle_ms: u64,
}

impl WaveDelivery {
    /// Record the announcement as soon as the rank front parses a lane's
    /// header block, before the body has arrived.
    ///
    /// A wave whose first body never completes must still be visible to the
    /// dispatch loop, or the only wait it has is an unbounded channel read.
    /// This call is front-only and cannot create a job.
    pub(crate) fn announce(&self, tag: WaveTag) {
        let mut waves = self
            .waves
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        waves
            .entry(tag.id)
            .or_insert_with(|| std::sync::Arc::new(WaveArrival::new(tag)));
    }

    /// Count bytes the front read for a lane of `tag`.
    ///
    /// Looks up only: a lane that arrives after the dispatch loop took (and
    /// forgot) its wave must not resurrect the entry.
    pub(crate) fn progress(&self, tag: WaveTag, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let waves = self
            .waves
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(arrival) = waves.get(&tag.id) {
            arrival.progress(bytes);
        }
    }

    /// Run one tagged lane's handoff and record it afterwards.
    ///
    /// The dispatch loop can take the completed wave as soon as the last
    /// `try_send` lands. The handoff closure runs without the map lock, so a
    /// front parked in the handoff (a log line, a socket, the reject pool)
    /// cannot block the dispatch loop's completion check. The `Arc` is
    /// captured first, so a concurrent `forget` removes the map entry but the
    /// late observation cannot re-create it.
    pub(crate) fn handoff<F: FnOnce() -> bool>(&self, tag: WaveTag, handoff: F) -> bool {
        let arrival = {
            let mut waves = self
                .waves
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::sync::Arc::clone(
                waves
                    .entry(tag.id)
                    .or_insert_with(|| std::sync::Arc::new(WaveArrival::new(tag))),
            )
        };
        let handed = handoff();
        arrival.observe();
        handed
    }

    /// Record a lane the front dropped before it could end in a handoff: an
    /// accept refusal, a malformed request, a read-deadline close, or an EOF
    /// before the request was complete. The dropped lane is no longer on its
    /// way, so it must count toward the wave's announced set exactly like a
    /// refused handoff.
    pub(crate) fn lost(&self, tag: WaveTag) {
        let arrival = {
            let mut waves = self
                .waves
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::sync::Arc::clone(
                waves
                    .entry(tag.id)
                    .or_insert_with(|| std::sync::Arc::new(WaveArrival::new(tag))),
            )
        };
        arrival.observe();
    }

    /// Record one lane request the front finished handling. Used directly by
    /// tests and by seams that do not need the handoff atomicity.
    #[cfg(test)]
    pub(crate) fn observe(&self, tag: WaveTag) {
        self.lost(tag);
    }

    pub(crate) fn is_complete(&self, wave: u64) -> bool {
        // `try_lock`: a front that is (pathologically) parked while holding the
        // map must not make the dispatch loop's completion check — or the
        // deadline test that precedes it — unreachable. A contended check is
        // "not complete"; the next poll retries.
        self.waves
            .try_lock()
            .ok()
            .and_then(|waves| waves.get(&wave).map(|arrival| arrival.complete()))
            .unwrap_or(false)
    }

    /// How many bytes the front has read for `wave`; a change proves the front
    /// is still draining a lane body. `None` when the map is momentarily
    /// contended, so the caller keeps its previous value instead of extending
    /// the bound on a failed lookup.
    pub(crate) fn activity(&self, wave: u64) -> Option<u64> {
        self.waves
            .try_lock()
            .ok()
            .and_then(|waves| waves.get(&wave).map(|arrival| arrival.bytes()))
    }

    /// The first announced wave whose lanes are still incomplete and whose
    /// front has read no byte for `limit`.
    pub(crate) fn stalled(&self, limit: std::time::Duration) -> Option<WaveStall> {
        let waves = self.waves.try_lock().ok()?;
        let now = wave_now_ms();
        let limit_ms = limit.as_millis().min(u128::from(u64::MAX)) as u64;
        waves.iter().find_map(|(wave, arrival)| {
            if arrival.complete() || arrival.seen() >= arrival.lanes {
                return None;
            }
            let idle_ms = now.saturating_sub(
                arrival
                    .last_progress_ms
                    .load(std::sync::atomic::Ordering::Acquire),
            );
            (idle_ms >= limit_ms).then(|| WaveStall {
                wave: *wave,
                lanes: arrival.lanes,
                seen: arrival.seen(),
                idle_ms,
            })
        })
    }

    /// Test seam: the announced lane count and how many lanes this rank's front
    /// has disposed of, without waiting for a handoff.
    #[cfg(test)]
    pub(crate) fn announced(&self, wave: u64) -> Option<(usize, usize)> {
        self.waves
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&wave)
            .map(|arrival| (arrival.lanes, arrival.seen()))
    }

    /// Drop a wave that has left the dispatch loop. A running server forms one
    /// entry per wave; forgetting a taken wave keeps the map bounded.
    pub(crate) fn forget(&self, wave: u64) {
        self.waves
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&wave);
    }
}

/// How often a short wave re-checks the front's delivery count while blocked
/// on the reader channel. Completion can arrive without a job (the last lane
/// was refused), so a channel-only wait would never see it.
pub(crate) const WAVE_LANE_POLL: std::time::Duration = std::time::Duration::from_millis(5);
/// How often an idle dispatch loop re-checks an announced wave for progress.
/// Twenty wakeups a second is enough for a bound measured in seconds and adds
/// no latency to a real job (the channel wakes it immediately).
pub(crate) const WAVE_IDLE_POLL: std::time::Duration = std::time::Duration::from_millis(50);
/// Liveness bound for an announced wave. This is a **no-byte-progress**
/// bound, not a wall-clock deadline: a front writing a large lane body keeps
/// resetting it, and it fires only when the front has read nothing for this
/// long (a dead front, a front parked on a socket/log write, or a writer that
/// stopped mid-body). It is orders of magnitude above the measured 0.35-2.1 ms
/// handoff spread and two orders below the world front's 1 h response timeout.
/// A rank that fires it fails the world closed with a typed reason.
pub(crate) const WAVE_LANE_DEADLINE: std::time::Duration = std::time::Duration::from_secs(30);

/// Why a short wave stopped waiting.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum WaveWait {
    /// The announced set is queued; the caller re-takes it in lane order.
    Ready,
    /// The front read every announced lane and the set is still short: a
    /// lane was dropped before admission. Launching the subset would deadlock
    /// the peers at the gate, so the caller fails the world closed.
    Lost { present: usize },
    /// The front never finished writing the announced set within the bound.
    Deadline { present: usize },
    /// More lanes than announced are queued (duplicate lane ids or two fronts
    /// sharing an id). No slicing rule can make that set safe.
    Overfull { present: usize },
    /// A full-count group repeats a lane (or names a lane outside
    /// `0..tag.lanes`), so it is not the announced wave either. No slicing rule
    /// can make that set safe.
    InvalidLanes { present: usize },
    /// The rank's reader channel closed; the front stopped.
    Disconnected,
    /// The rank world aborted while the wave was short.
    Aborted(String),
}

impl WaveWait {
    /// Human-readable refusal reason for a wave wait failure that must abort
    /// the rank world (returns `None` for `Ready`, `Disconnected`, `Aborted`).
    pub(crate) fn abort_reason(&self, tag: WaveTag) -> Option<String> {
        match *self {
            Self::Ready | Self::Disconnected | Self::Aborted(_) => None,
            Self::Lost { present } => Some(format!(
                "wave {} lost {} of {} lanes after the world front wrote them to \
                 this rank; refusing to launch a lane set the world front did not form",
                tag.id,
                tag.lanes.saturating_sub(present),
                tag.lanes
            )),
            Self::Deadline { present } => Some(format!(
                "wave {} delivered {present} of {} lanes and this rank's front has \
                 read no byte for {}s; refusing to wait on a front that is not \
                 writing the announced set",
                tag.id,
                tag.lanes,
                WAVE_LANE_DEADLINE.as_secs()
            )),
            Self::Overfull { present } => Some(format!(
                "wave {} queued {present} lanes but announced {}; refusing to \
                 launch a set the world front did not form",
                tag.id, tag.lanes
            )),
            Self::InvalidLanes { present } => Some(format!(
                "wave {} queued {present} lanes with a duplicate or out-of-range \
                 lane id for its announced {}; refusing to launch a set the \
                 world front did not form",
                tag.id, tag.lanes
            )),
        }
    }
}

/// One parsed request handed from the poll front to the owning dispatch thread.
/// `enqueued_at` is stamped at `try_send`, not at pull time: a request that waits
/// through a decode wave must keep its true arrival for the hold bound and the
/// `waited_us` witness.
#[derive(Debug)]
pub(crate) struct Job {
    pub(crate) stream: std::net::TcpStream,
    pub(crate) request: Option<(String, String, Vec<u8>, String)>,
    pub(crate) enqueued_at: std::time::Instant,
    /// The world front's wave membership, or `None` for a direct client. The
    /// dispatch loop uses it to wait for the whole wave before launching.
    pub(crate) wave: Option<WaveTag>,
    /// Whether the producing seam already parsed the wave headers. The poll
    /// front parses every generation request once (including an absent tag) and
    /// sets this; `tag_wave` parses only when it is false, so an untagged
    /// request is not scanned twice. A test or another seam that builds a `Job`
    /// from request headers leaves it false and lets `tag_wave` decide.
    pub(crate) wave_checked: bool,
    /// The pending-bound slot this job holds until it is launched or abandoned.
    /// Owned by the job rather than released by hand at each call site: an
    /// aborted wave drops its jobs, and the permit returns its slot on `Drop`.
    pub(crate) permit: Option<PendingPermit>,
}

/// Why `Serving::handle_batch` returned an error.
///
/// The two cases need different callers. A **lane** failure is answered on its
/// own socket and every sibling finished the same launches, so the rank world
/// is still consistent and the server keeps serving. A **wave** failure
/// (admission, staging, preparation, decode) can leave the wave unfinished or
/// two ranks on different lane sets; the world must fail closed. Collapsing
/// both into one `Err` made a single prompt's prefill failure abort every rank:
/// the world front then read `/internal/record` from fronts that had already
/// returned and published `502 rank_world_aborted` for every later request.
#[derive(Debug)]
pub(crate) enum BatchFailure {
    Lane(anyhow::Error),
    Wave(anyhow::Error),
}

/// Whether a batched-wave error must fail the rank world closed. A lane failure
/// was answered on its own socket and the wave's launches completed, so it is
/// not a world failure; only a wave that could not launch or complete is.
///
/// A [`crate::launch_plan::PlanTimeout`] is one wave failure that is not a
/// desync: the board drops the undecided round, records the key, and every
/// rank fails that same wave typed while the next key is a fresh round. The
/// continuous front must keep serving; aborting the world here is what turned
/// one late rank into `continuous front stopped`. A consume-phase timeout
/// still aborts through `PlanBoard::aborted` (some rank already read the plan),
/// so this exception cannot paper over a real divergence.
///
/// A wave-scoped [`ember_cuda::LaunchGateError`] is the other: a shape or
/// graph disagreement found at one shared barrier before any rank launched
/// that entry. The gate keeps that generation open until every rank took the
/// same error and then skips it, so every rank abandons the same wave at the
/// same ordinal and the next wave opens a fresh barrier. A gate timeout, an
/// abort, and an entry at another wave or ordinal stay world aborts.
///
/// A wave-scoped [`crate::launch_plan::StepFailure`] is the third: the one
/// shared plan refused the step (no agreed cover, prefill turn or wide
/// partition). Every rank consumed the same plan and fails the same step
/// before any launch of it, so the wave ends on every rank at the same point
/// and the next wave plans from fresh reports. Ending the world for it turned
/// one unplannable boundary into a fleet restart (#998, wide partition). A
/// report-mode disagreement is a desync and still aborts.
///
/// A completion-header read fault on a planner-backed MTP restore is not a
/// fourth exception here: the batch validates the restore with the world's
/// shared boolean AND before any suffix, and a false result retires only that
/// lane through the existing `RestoreRefused` fact. A board timeout is a
/// [`PlanTimeout`](crate::launch_plan::PlanTimeout), already covered above. A
/// caller outside that batch keeps the read fault terminal and never reaches
/// this function with it.
pub(crate) fn wave_failure_aborts_world(failure: &BatchFailure) -> bool {
    match failure {
        BatchFailure::Lane(_) => false,
        BatchFailure::Wave(error) => wave_error_aborts_world(error),
    }
}

/// The reason a symmetric pre-launch wave failure records for the front.
///
/// This is the exact complement of the wave-scoped exceptions in
/// [`wave_failure_aborts_world`]: a [`PlanTimeout`](crate::launch_plan::PlanTimeout),
/// a wave-scoped [`ember_cuda::LaunchGateError`](ember_cuda::LaunchGateError)
/// and a wave-scoped [`StepFailure`](crate::launch_plan::StepFailure) were
/// detected at a shared lockstep point, so every rank failed this wave
/// without launching a lane its peers did not. The front may answer that
/// wave typed instead of aborting on rank-local body text. Every other wave
/// failure (a gate timeout, an abort, an untagged cohort, a report-mode
/// disagreement, a generic staging fault) returns `None` and keeps the
/// terminal abort path.
pub(crate) fn wave_failure_record(failure: &BatchFailure) -> Option<String> {
    let BatchFailure::Wave(error) = failure else {
        return None;
    };
    if error
        .downcast_ref::<crate::launch_plan::PlanTimeout>()
        .is_some()
        || error
            .downcast_ref::<ember_cuda::LaunchGateError>()
            .is_some_and(ember_cuda::LaunchGateError::wave_scoped)
        || error
            .downcast_ref::<crate::launch_plan::StepFailure>()
            .is_some_and(crate::launch_plan::StepFailure::wave_scoped)
    {
        Some(format!("{error:#}"))
    } else {
        None
    }
}

/// The error-level half of [`wave_failure_aborts_world`]. The decode seam
/// holds an `anyhow::Error` after the `BatchFailure` was unwrapped; it must
/// make the same decision, so both share one implementation.
pub(crate) fn wave_error_aborts_world(error: &anyhow::Error) -> bool {
    error
        .downcast_ref::<crate::launch_plan::PlanTimeout>()
        .is_none()
        && !error
            .downcast_ref::<ember_cuda::LaunchGateError>()
            .is_some_and(ember_cuda::LaunchGateError::wave_scoped)
        && !error
            .downcast_ref::<crate::launch_plan::StepFailure>()
            .is_some_and(crate::launch_plan::StepFailure::wave_scoped)
        // An untagged cohort never entered the world's gate or plan board, so
        // no rank is waiting on it: it is a refused request, not a desync. The
        // dispatch seam answers it before this point; the rendezvous guards
        // are the defence in depth.
        && error.downcast_ref::<UntaggedCohort>().is_none()
}

/// The typed refusal a failed continuous wave records for an announced join
/// cohort it could not promote (a lane was already adopted, canceled or
/// stale-refused) and the reason a rank gives when it promotes a wholly
/// unadopted one. The front answers the former; the latter is never written
/// to a client.
pub(crate) const WAVE_ENDED_JOIN_REASON: &str =
    "the running wave ended before this join could be admitted";

/// Whether a rank's own boundary view says its continuous wave may end.
///
/// `world_idle` is the step plan's decision that **every** rank reported no
/// lane; `local_empty` is only this rank's own view. Both are required: a rank
/// that leaves while a peer still holds a lane starts wave N+1 alone and the
/// peers wait out the plan board (the acceptance replay's stop).
///
/// The promised join is **not** in this predicate: it is tested by
/// `WorldAdmission::finish_wave`, which withdraws this rank's live count and
/// reads the join list in one critical section. That atomicity is the point:
/// the front classifies a cohort as a join from the live counts it reads under
/// the same lock, so a join announced after `finish_wave` sees zero live lanes
/// and is the next initial wave; a join already pending makes `finish_wave`
/// return `false` and keeps this rank in its boundary loop to adopt it.
pub(crate) fn wave_is_idle(world: bool, local_empty: bool, world_idle: bool) -> bool {
    world && local_empty && world_idle
}

/// One batchable chat row that passed request validation and is waiting for the
/// wave's single resource-admission decision.
///
/// No page lease, snapshot row or prefix pin exists until the whole cohort
/// commits: an admission failure must answer every row and launch none.
/// Continuous-admission context for one dispatched wave. `None` is wave mode
/// (and every non-world boot); the rank boundary then takes its pre-change
/// path unchanged.
pub(crate) struct WaveAdmissionContext<'a> {
    pub(crate) admission: &'a crate::continuous::WorldAdmission,
    pub(crate) rank: usize,
    pub(crate) wave: u64,
}

/// One lane a continuous boundary attempted, held until the world's
/// confirmation says whether it is live, refused or retried.
pub(crate) struct PendingAdmission {
    pub(super) continuation: Option<Arc<super::continuations::dispatch::Read>>,
    pub(crate) key: crate::continuous::LaneKey,
    pub(crate) enqueued_at: std::time::Instant,
    pub(crate) wave: Option<WaveTag>,
    pub(crate) request: (String, String, Vec<u8>, String),
    pub(crate) outcome: PendingOutcome,
}

pub(crate) enum PendingOutcome {
    /// Admitted locally, or failed after admission; the lane owns its
    /// resources until the world decides.
    Lane(Live),
    /// Admitted and staged successfully. The lane already sits in the
    /// boundary's `lives`, so every later admission in the same decision sees
    /// its physical slot, page window and snapshot row when it picks its own.
    /// `slot` locates it if the world retries or refuses the lane.
    Resident { slot: i64 },
    /// A buffered typed refusal on the connection.
    Refused { conn: NetConn },
    /// No slot or page window: only the stream was taken.
    Wait(std::net::TcpStream),
    /// A media/non-batchable row for the wave's deferred seam.
    Deferred(WaveRow),
}

/// One joining lane whose admission work was done ahead of the boundary.
///
/// The prepared state is a *proposal*: the world admission board still decides
/// membership at the next boundary, and the commit path only uses this entry
/// when the board names its key. The request is removed from `held` while it is
/// prepared, so the boundary sees the key through the prepared set instead of
/// the held queue. Every rank still reports the same lane set; a rank without
/// a prepared entry does the synchronous admission at its boundary.
pub(crate) struct PreparedJoin {
    pub(super) continuation: Option<Arc<super::continuations::dispatch::Read>>,
    pub(crate) key: crate::continuous::LaneKey,
    pub(crate) enqueued_at: std::time::Instant,
    pub(crate) wave: Option<WaveTag>,
    /// The original request, kept so a retry can requeue it without a copy.
    pub(crate) request: (String, String, Vec<u8>, String),
    pub(crate) outcome: PreparedOutcome,
    /// The boundary step this entry was prepared for, so an entry the world
    /// never names can be returned to the held queue instead of pinning pages.
    pub(crate) prepared_at: u64,
}

impl PreparedJoin {
    /// The physical slot this proposal reserved, when it got a lane.
    #[cfg(test)]
    pub(crate) fn slot(&self) -> Option<i64> {
        match &self.outcome {
            PreparedOutcome::Lane(lane) => Some(lane.slot),
            _ => None,
        }
    }
}

/// The result of the off-boundary admission attempt.
pub(crate) enum PreparedOutcome {
    /// A complete lane whose page lease, prefix ticket, staging and first
    /// rung were prepared. The sink is a deferred connection.
    Lane(Live),
    /// The typed refusal was buffered; it is sent when the world decides.
    Refused { conn: NetConn },
    /// No slot or page window: the stream is all this attempt took.
    Wait(std::net::TcpStream),
    /// A media/non-batchable row for the wave's deferred seam.
    Deferred(WaveRow),
}

/// Take a successfully admitted lane back out of the boundary's live set when
/// the world retries or refuses it. The slot is unique inside one boundary.
pub(crate) fn take_admitted_lane(lives: &mut Vec<Live>, slot: i64) -> anyhow::Result<Live> {
    let index = lives
        .iter()
        .position(|lane| lane.slot == slot)
        .ok_or_else(|| {
            anyhow::anyhow!("admitted lane at slot {slot} is missing from the live set")
        })?;
    Ok(lives.remove(index))
}

pub(crate) struct WaveCandidate {
    /// The front's identity for this lane; ids and timestamps are minted from
    /// it when the lane is admitted.
    pub(crate) stamp: RequestStamp,
    /// The client's agent-session header, read by the wave planner from the
    /// row's own headers. A candidate that does not carry it (a test, or a
    /// deferred row served by `handle`) logs `session: null`.
    pub(crate) session: Option<String>,
    pub(crate) conn: NetConn,
    pub(crate) req: std::sync::Arc<serde_json::Value>,
    /// The wire shape this lane answers with (and the PX3 route its admission
    /// names).
    pub(crate) reply: LaneReply,
    pub(crate) input: ChatInput,
    pub(crate) ownership: PrefixOwnership,
    pub(crate) page_base: i64,
    /// The front's arrival stamp for this row: the lane reports the wait from
    /// here to admission as its queue wait.
    pub(crate) enqueued_at: std::time::Instant,
}

/// Why `Serving::admit_wave` refused a cohort.
///
/// `lives` are rows whose prefix snapshot/ticket was already taken (the pooled
/// path also holds their page leases); `unadmitted` are rows the failed decision
/// never reached. Both are answered with `error`, and every reservation is
/// released. The error is the typed cause: `KvPoolExhausted`, `ContextLimit`,
/// `SnapshotCapacity` or `PageLeaseBusy`.
pub(crate) struct WaveAdmissionFailure {
    pub(crate) error: anyhow::Error,
    pub(crate) unadmitted: Vec<WaveCandidate>,
    pub(crate) lives: Vec<Live>,
}

/// Test-only cause for a rank's next cohort admission refusal.
///
/// The two ranks of the `survive_wave` admission test refuse the same wave for
/// different local reasons (`PageLeaseBusy` on one rank, `SnapshotCapacity` on
/// another). The real paths depend on a package's mapped window and snapshot
/// ring, which a CPU replay does not have; the seam stops at the same typed
/// error `admit_wave` returns and touches no resource, so the world-state
/// digest after the failed wave must equal the one before it.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ForcedAdmissionRefusal {
    PageLeaseBusy,
    SnapshotCapacity,
}

/// The snapshot ring had no row for a wave lane. The whole cohort is answered
/// `503 snapshot_capacity`; a sibling never launches without it.
#[derive(Debug)]
pub(crate) struct SnapshotCapacity;

impl std::fmt::Display for SnapshotCapacity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("no snapshot row is currently available; retry after active requests finish")
    }
}

impl std::error::Error for SnapshotCapacity {}

/// The static page window had no room beside the lanes the same wave already
/// planned. The whole cohort is answered `503 page_lease_busy`; parking a single
/// row would launch a partial batch.
#[derive(Debug)]
pub(crate) struct PageLeaseBusy;

impl std::fmt::Display for PageLeaseBusy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the requested KV pages are still in use; retry after active requests finish")
    }
}

impl std::error::Error for PageLeaseBusy {}

/// Every declared vision feature slot on this rank is currently leased by an
/// active image prefill. Answered `503 feature_slot_capacity` when a wave
/// cannot defer the admission.
#[derive(Debug)]
pub(crate) struct FeatureSlotCapacity;

impl std::fmt::Display for FeatureSlotCapacity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("no vision feature slot is available; retry after active image requests finish")
    }
}

impl std::error::Error for FeatureSlotCapacity {}

/// Why a lane has no token to decode: the sampler's fail-closed return left the
/// staged `-1` sentinel in `request_pending_token` (or, for a graph that
/// publishes into the completion record, an empty non-terminal record).
///
/// The lane is failed alone - never the world and never the cohort - because a
/// fail-closed sample is request data, not a launch fault. A grammar lane
/// finishes with `stop` instead (the sampler's all-`-inf` mask is completion);
/// every other lane is answered with this error, before decode where the
/// publication is observable, or as a typed SSE frame when its headers are
/// already out.
#[derive(Debug)]
pub(crate) struct SamplingNoPublication {
    /// The launch the lane was in when the absence was observed.
    pub(crate) stage: NoPublicationStage,
    /// The graph that published nothing. Never a lane id: the frame is compared
    /// byte for byte across ranks, and an id a rank minted itself would make the
    /// same failure disagree on every rank. Empty for the stages that have no
    /// graph name.
    pub(crate) launch: String,
    /// The request slot the launch was staged for. Slots are allocated by the
    /// coordinated boundary, so every rank holds the same value for a lane; a
    /// rank-local value here would abort the world on a typed frame.
    pub(crate) slot: i64,
}

#[derive(Debug)]
pub(crate) enum NoPublicationStage {
    PrefillLaunch,
    DecodeStep,
    /// The stored prefill ladder had no launch that samples at all; the lane
    /// would decode from a token it never produced.
    Ladder,
}

impl SamplingNoPublication {
    pub(crate) fn prefill(graph: &str, slot: i64) -> Self {
        Self {
            stage: NoPublicationStage::PrefillLaunch,
            launch: graph.to_string(),
            slot,
        }
    }

    pub(crate) fn decode(slot: i64) -> Self {
        Self {
            stage: NoPublicationStage::DecodeStep,
            launch: String::new(),
            slot,
        }
    }

    pub(crate) fn ladder(slot: i64) -> Self {
        Self {
            stage: NoPublicationStage::Ladder,
            launch: String::new(),
            slot,
        }
    }
}

impl std::fmt::Display for SamplingNoPublication {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.stage {
            NoPublicationStage::PrefillLaunch => write!(
                f,
                "prefill launch {} published no token (the sampler's fail-closed return) for \
                 slot {}; the lane has no grammar to complete and is failed without a decode",
                self.launch, self.slot
            ),
            // The lane id is deliberately absent: a streamed lane's chunk id is
            // a value the rank mints, and this text is part of the response body
            // the front compares across ranks. Any typed frame that embeds a
            // per-rank id aborts the world on a request-local failure.
            NoPublicationStage::DecodeStep => write!(
                f,
                "decode step published no token (the sampler's fail-closed return) for slot \
                 {}; the lane has no grammar to complete",
                self.slot
            ),
            NoPublicationStage::Ladder => write!(
                f,
                "the stored prefill ladder at slot {} has no sampling launch, so the lane \
                 would reach decode with no published token (pending -1)",
                self.slot
            ),
        }
    }
}

impl std::error::Error for SamplingNoPublication {}

/// One reserved slot in the total pending bound (`PENDING_JOBS`).
///
/// The reader reserves before `try_send`, and the owning thread holds the job
/// until it either launches or abandons it. Tying the release to `Drop` means
/// every path that can return early — a full channel, an aborted wave, a
/// malformed request pulled mid-wave — gives its slot back without a manual
/// release that a later `?` or `return` can forget (docs/76 §5, BLOCKER-A1).
#[derive(Debug)]
pub(crate) struct PendingPermit {
    counter: Option<&'static std::sync::atomic::AtomicUsize>,
    pub(super) continuation: Option<std::sync::Arc<super::continuations::dispatch::Read>>,
}

impl PendingPermit {
    /// A retry keeps the immutable read but must not charge the queue again.
    pub(super) fn retry(read: Arc<super::continuations::dispatch::Read>) -> Self {
        Self {
            counter: None,
            continuation: Some(read),
        }
    }

    pub(super) fn into_read(mut self) -> Option<Arc<super::continuations::dispatch::Read>> {
        self.continuation.take()
    }

    /// Reserve one slot, or `None` when the bound is full.
    pub(crate) fn acquire(
        counter: &'static std::sync::atomic::AtomicUsize,
        max: usize,
    ) -> Option<Self> {
        counter
            .fetch_update(
                std::sync::atomic::Ordering::SeqCst,
                std::sync::atomic::Ordering::SeqCst,
                |n| (n < max).then_some(n + 1),
            )
            .ok()
            .map(|_| Self {
                counter: Some(counter),
                continuation: None,
            })
    }
}

impl Drop for PendingPermit {
    fn drop(&mut self) {
        // Saturate instead of wrapping: a bug that releases twice must not send
        // the bound below zero and admit twice the queue it promised.
        let Some(counter) = self.counter else { return };
        let _ = counter.fetch_update(
            std::sync::atomic::Ordering::SeqCst,
            std::sync::atomic::Ordering::SeqCst,
            |n| Some(n.saturating_sub(1)),
        );
    }
}

/// Admission-queue overflow counter (docs/57 A0, docs/62). Process-wide because a
/// process serves one package; the front (or its rejection worker, on the
/// dropped-frame fallback) increments it before the owning thread has seen the
/// request.
pub(crate) static QUEUE_REJECTIONS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Total queued requests: the bounded channel plus the dispatch loop's
/// `VecDeque`. Bounding only the channel let pending reach twice `max_queue`.
pub(crate) static PENDING_JOBS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Admission waves dispatched, and what they carried. Process-wide for the same
/// reason as the queue counters: `/metrics` is answered on any thread, while the
/// dispatch loop that counts a wave is the one owning loop.
pub(crate) static ADMISSION_WAVES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(crate) static ADMISSION_WAVE_LANES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(crate) static ADMISSION_WAITED_US_TOTAL: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(crate) static ADMISSION_WAITED_US_MAX: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Count one dispatched wave: its lanes and the oldest job's wait at launch.
pub(crate) fn record_admission_wave(internal: bool, lanes: usize, waited: std::time::Duration) {
    // The boot self-test's internal waves are boot work: they warm the
    // dispatch path but must not move the process-wide admission gauges a
    // client reads at /metrics.
    if internal {
        return;
    }
    use std::sync::atomic::Ordering::Relaxed;
    let micros = waited.as_micros() as u64;
    ADMISSION_WAVES.fetch_add(1, Relaxed);
    ADMISSION_WAVE_LANES.fetch_add(lanes as u64, Relaxed);
    ADMISSION_WAITED_US_TOTAL.fetch_add(micros, Relaxed);
    ADMISSION_WAITED_US_MAX.fetch_max(micros, Relaxed);
}

/// Trace and count the lanes admitted together at one decode boundary.
///
/// These are not the outer queue's launch decisions: `[ batch ] wave` is the
/// outer launch, and its `waited_us` is bounded by `hold`. A cohort is the
/// admission of waiting jobs into physical slots freed by finishing lanes at a
/// decode boundary. `lanes` is the live cohort the next decode step runs
/// (survivors plus admissions) and `admitted` is the new lanes, so a barrier
/// burst that filled the first wave and left the rest queued is observed as a
/// second cohort of four. The cohort's wait includes the preceding decode time
/// and is informational; the hold bound is not applied to it. Returns the
/// oldest admitted job's wait.
pub(crate) fn trace_continuous_cohort(
    internal: bool,
    lanes: usize,
    admitted: usize,
    queued: usize,
    oldest: Option<std::time::Instant>,
    now: std::time::Instant,
) -> std::time::Duration {
    let waited = oldest.map_or(std::time::Duration::ZERO, |at| {
        now.saturating_duration_since(at)
    });
    if admitted == 0 {
        return waited;
    }
    if crate::serve_log::trace_batch_enabled() {
        serve_out!(
            "[ batch ] cohort lanes {} admitted {} queued {} waited_us {}",
            lanes,
            admitted,
            queued,
            waited.as_micros()
        );
    }
    // Count only the new lanes: the survivors are already in the outer launch's
    // count, and a metric that counted them twice would overstate admissions.
    record_admission_wave(internal, admitted, waited);
    waited
}

/// A transport read failure whose request line was already parsed, so the
/// reader can answer in the route's own envelope (an oversized Ollama body is
/// `{"error": ...}` rather than OpenAI-shaped).
#[derive(Debug)]
pub(crate) struct MalformedRead {
    pub(crate) path: String,
    pub(crate) detail: String,
    pub(crate) too_large: bool,
    /// The framing (chunk size or trailer line/block) crossed a header-like
    /// bound, which the official router answers with a 431.
    pub(crate) too_many_headers: bool,
}

impl std::fmt::Display for MalformedRead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.detail)
    }
}

impl std::error::Error for MalformedRead {}

/// Answer a malformed read once and **do not enqueue**: a `request: None` job
/// would hold a channel slot, and a full channel would then write a second 429
/// on a socket that already got the 400.
pub(crate) fn reject_malformed(
    stream: &mut std::net::TcpStream,
    err: &anyhow::Error,
    counter: &std::sync::atomic::AtomicU64,
) {
    counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let detail = format!("{err:#}");
    let malformed = err.downcast_ref::<MalformedRead>();
    let (status, status_code, code) = malformed_status(malformed, &detail);
    let protocol = malformed
        .map(|m| WireProtocol::from_path(&m.path))
        .unwrap_or(WireProtocol::Chat);
    let body = protocol
        .failure(
            status_code,
            code,
            format!("malformed HTTP request: {detail}"),
        )
        .to_string();
    let _ = write_http(stream, status, &body, false);
}

/// The status a malformed read gets. A framing line over a header-like bound is
/// a 431, a body over the read cap is a 413 (the client sent a well-formed
/// request the server refuses to allocate), and everything else is a 400.
pub(crate) fn malformed_status(
    malformed: Option<&MalformedRead>,
    detail: &str,
) -> (&'static str, u16, &'static str) {
    if malformed.is_some_and(|m| m.too_many_headers) {
        (
            "431 Request Header Fields Too Large",
            431,
            "request_headers_too_large",
        )
    } else if malformed.is_some_and(|m| m.too_large) || detail.contains("too large") {
        ("413 Payload Too Large", 413, "request_too_large")
    } else {
        ("400 Bad Request", 400, "invalid_http")
    }
}

/// Write the queue-full 429. A rejection-pool worker owns the socket here, so it
/// writes the status itself and the owning thread never counts the request
/// twice; on double saturation the front counts and drops the frame instead.
pub(crate) fn reject_queue_full(stream: &mut std::net::TcpStream, protocol: WireProtocol) {
    use std::io::Write;
    QUEUE_REJECTIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let body = protocol
        .failure(
            429,
            "queue_full",
            "the admission queue is full; retry after the in-flight requests finish",
        )
        .to_string();
    let response = format!(
        "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 1\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\
         Connection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(response.as_bytes());
    let _ = stream.flush();
}

/// Copy a request's wave tag onto a job when the handing-off seam did not
/// already decide it. The poll front parses once at handoff (and records the
/// lane in `WaveDelivery`); a job ingested from a test or another seam still
/// gets the same tag here, so the dispatch loop sees one representation.
pub(crate) fn tag_wave(job: &mut Job) {
    if !job.wave_checked {
        job.wave = job
            .request
            .as_ref()
            .and_then(|(_, _, _, headers)| WaveTag::parse(headers));
        job.wave_checked = true;
    }
}

/// Pull every job already waiting into `held`: first the admission queue (jobs
/// admitted before this wave), then the reader channel (later arrivals). The
/// reader-channel jobs never passed through `ingest_job`, so they must be
/// tagged here or the boundary sees an empty wave and never joins them.
///
/// `keep_initial` is every wave the front announced as an **initial wave** and
/// no rank has started. None is this wave's membership: its lanes were written
/// while this wave was still running, and only `enter_wave` may adopt them.
/// Pulling them into `held` made a failed wave answer them (its abort owns
/// every held job) and left the front's `await_initial_started` waiting for a
/// wave no rank could enter — a 600 s stall with no abort reason. They stay in
/// the admission queue, in arrival order, for `take_queued_wave` after this
/// wave ends. The set has more than one member when a failed wave promoted
/// announced join cohorts behind an explicit next initial.
///
/// A continuous world can admit only tagged lanes. Divert untagged
/// non-generation control/metadata jobs in this same FIFO pass: waiting for
/// world idle would stall continuation CRUD, session deletes, files, token
/// counting, and digests behind a busy continuous wave.
pub(crate) fn pull_held_jobs(
    held: &mut std::collections::VecDeque<Job>,
    queue: &mut crate::admission::Queue<Job>,
    work: &std::sync::mpsc::Receiver<Job>,
    keep_initial: &std::collections::BTreeSet<u64>,
    mut controls: Option<&mut Vec<Job>>,
) {
    let mut kept = Vec::new();
    let mut route = |mut job: Job| {
        tag_wave(&mut job);
        if job.wave.is_some_and(|tag| keep_initial.contains(&tag.id)) {
            kept.push(job);
        } else if let Some(out) = controls
            .as_mut()
            .filter(|_| super::session_reclaim::is_mid_epoch_control_job(&job))
        {
            out.push(job);
        } else {
            held.push_back(job);
        }
    };
    while let Some((_, job)) = queue.pop_front() {
        route(job);
    }
    for job in work.try_iter() {
        route(job);
    }
    for job in kept {
        queue.push(job.enqueued_at, job);
    }
}

/// Ingest one front job. Production always hands off `request: Some(..)`; the
/// defensive `request: None` branch remains for tests and keeps the old
/// contract that a malformed-read job would already have been answered. It
/// only counts such a job once, drops the stream, and never lets it occupy a
/// wave slot, raise `queued`, or reach the dispatch loop. A valid job keeps the
/// instant it reached the channel (`enqueued_at`), which is what the
/// settle/hold deadlines and `waited_us` must use.
pub(crate) fn ingest_job(
    queue: &mut crate::admission::Queue<Job>,
    metrics: &mut Metrics,
    mut job: Job,
) -> bool {
    tag_wave(&mut job);
    match job.request {
        Some(_) => {
            queue.push(job.enqueued_at, job);
            true
        }
        None => {
            metrics.errors += 1;
            drop(job.stream);
            false
        }
    }
}

/// What the dispatch loop should do with the oldest queued wave, if any.
#[derive(Debug)]
pub(crate) enum QueuedWave {
    /// Every lane of the wave is queued; the jobs are already in lane order.
    Complete {
        tag: WaveTag,
        arrived: std::time::Instant,
        jobs: Vec<Job>,
    },
    /// The wave is missing lanes; `present` is how many this rank has.
    Short {
        tag: WaveTag,
        arrived: std::time::Instant,
        present: usize,
    },
}

/// Remove the oldest tagged wave, looking past untagged jobs. An untagged
/// route (a direct client, or a probe path the front does not answer) may be
/// queued in front of a wave; taking the ordinary path there would admit
/// tagged lanes out of lane order, or only part of the group, and every rank
/// must launch the same set in the same order. `None` means no tagged job is
/// queued, the only state in which ordinary admission may run.
#[cfg(test)]
pub(crate) fn take_queued_wave(queue: &mut crate::admission::Queue<Job>) -> Option<QueuedWave> {
    take_queued_wave_skipping(queue, false)
}

fn take_queued_wave_skipping(
    queue: &mut crate::admission::Queue<Job>,
    skip_dp_ep_joins: bool,
) -> Option<QueuedWave> {
    let (arrived, tag) = queue.oldest_matching(|job| {
        job.wave
            .filter(|_| !skip_dp_ep_joins || !crate::serve::dp_ep_wave::job_is_dp_ep_join(job))
    })?;
    let Some(mut group) = queue.take_group(tag.id, tag.lanes, |job| {
        job.wave.map(|wave| (wave.id, wave.lane))
    }) else {
        return Some(QueuedWave::Short {
            tag,
            arrived,
            present: queue.group_len(tag.id, |job| job.wave.map(|wave| wave.id)),
        });
    };
    group.sort_by_key(|(_, job)| job.wave.map_or(0, |wave| wave.lane));
    Some(QueuedWave::Complete {
        tag,
        arrived,
        jobs: group.into_iter().map(|(_, job)| job).collect(),
    })
}

/// Take the wave this rank must start next, preferring the coordinator's
/// announced initial wave over the oldest tagged group.
///
/// A failed continuous wave promotes its unadopted join cohorts to the next
/// initial waves. Every rank must start that exact wave next — never an older
/// joined cohort that happens to be queued first — or `enter_wave` sees two
/// initial waves and poisons the world. The preferred wave is therefore taken
/// even when another tagged group has been queued longer; while its lanes are
/// missing, this returns `Short` so the caller waits for the front's announced
/// set exactly as it does for any wave.
///
/// `None` (no initial announced) keeps the pre-change oldest-wave order.
#[cfg(test)]
pub(crate) fn take_queued_wave_preferred(
    queue: &mut crate::admission::Queue<Job>,
    preferred: Option<(u64, usize)>,
) -> Option<QueuedWave> {
    take_queued_wave_for(queue, preferred, false)
}

/// Same as [`take_queued_wave_preferred`], skipping queued DP-EP mid-wave
/// join jobs only when `skip_dp_ep_joins` is true (i.e. inside a DP-EP world).
pub(crate) fn take_queued_wave_for(
    queue: &mut crate::admission::Queue<Job>,
    preferred: Option<(u64, usize)>,
    skip_dp_ep_joins: bool,
) -> Option<QueuedWave> {
    let Some((id, lanes)) = preferred else {
        return take_queued_wave_skipping(queue, skip_dp_ep_joins);
    };
    let tag = WaveTag { id, lane: 0, lanes };
    let arrived = queue
        .oldest_matching(|job| job.wave.filter(|wave| wave.id == id))
        .map(|(arrived, _)| arrived)
        .unwrap_or_else(std::time::Instant::now);
    let Some(mut group) =
        queue.take_group(id, lanes, |job| job.wave.map(|wave| (wave.id, wave.lane)))
    else {
        return Some(QueuedWave::Short {
            tag,
            arrived,
            present: queue.group_len(id, |job| job.wave.map(|wave| wave.id)),
        });
    };
    group.sort_by_key(|(_, job)| job.wave.map_or(0, |wave| wave.lane));
    Some(QueuedWave::Complete {
        tag,
        arrived,
        jobs: group.into_iter().map(|(_, job)| job).collect(),
    })
}

/// Wait for the rest of a wave the world front announced.
///
/// The caller has just found `tag` short in `queue`. Every lane of a front
/// wave is written to every rank before any response is read, so the admission
/// hold is a batching window, not a lane-delivery deadline. Wait until:
///
/// * the announced set is queued — [`WaveWait::Ready`];
/// * this rank's front has handled every announced lane and the set is still
///   short — [`WaveWait::Lost`], a genuine loss; or
/// * the bounded liveness backstop expires — [`WaveWait::Deadline`].
///
/// Jobs that arrive are ingested with their original arrival stamps. The
/// polling interval only exists because completion can arrive without a job
/// (the lane was refused at the front); a lane arrival wakes the channel wait
/// immediately.
pub(crate) fn await_announced_wave(
    queue: &mut crate::admission::Queue<Job>,
    work: &std::sync::mpsc::Receiver<Job>,
    metrics: &mut Metrics,
    delivery: &WaveDelivery,
    tag: WaveTag,
    stall: std::time::Duration,
) -> WaveWait {
    // `stall` is a *progress* bound, not a wall-clock deadline. The world front
    // is allowed to take as long as it needs to write a large body; the wait
    // only fails when its bytes stop arriving. `activity` is monotonic, so a
    // change extends the bound without any extra wakeup.
    let lane_key = |job: &Job| job.wave.map(|wave| (wave.id, wave.lane));
    let mut activity = delivery.activity(tag.id);
    let start = std::time::Instant::now();
    #[cfg(test)]
    let start = sample_clock::stamp(start);
    let mut deadline = start + stall;
    loop {
        for job in work.try_iter() {
            ingest_job(queue, metrics, job);
        }
        let present = queue.group_len(tag.id, |job| job.wave.map(|wave| wave.id));
        if present > tag.lanes {
            return WaveWait::Overfull { present };
        }
        if present >= tag.lanes {
            if !queue.group_lanes_valid(tag.id, tag.lanes, lane_key) {
                return WaveWait::InvalidLanes { present };
            }
            return WaveWait::Ready;
        }
        // The bound is checked before the completion witness and the world
        // abort check. Both take a mutex; a front parked while holding one
        // must not make this loop unreachable.
        let now = std::time::Instant::now();
        #[cfg(test)]
        let now = sample_clock::stamp(now);
        if let Some(latest) = delivery.activity(tag.id) {
            if Some(latest) != activity {
                activity = Some(latest);
                deadline = now + stall;
            }
        }
        if now >= deadline {
            return WaveWait::Deadline { present };
        }
        if let Some(world) = crate::rank_group::installed() {
            if let Some(reason) = world.abort_reason() {
                return WaveWait::Aborted(reason);
            }
        }
        if delivery.is_complete(tag.id) {
            // The front has handled every announced lane. Observe happens
            // after each handoff attempt, so one last drain closes the window
            // between the last accepted lane reaching the channel and this
            // check; nothing further can arrive after that.
            for job in work.try_iter() {
                ingest_job(queue, metrics, job);
            }
            let present = queue.group_len(tag.id, |job| job.wave.map(|wave| wave.id));
            return if present > tag.lanes {
                WaveWait::Overfull { present }
            } else if present >= tag.lanes {
                if queue.group_lanes_valid(tag.id, tag.lanes, lane_key) {
                    WaveWait::Ready
                } else {
                    WaveWait::InvalidLanes { present }
                }
            } else {
                WaveWait::Lost { present }
            };
        }
        match work.recv_timeout((deadline - now).min(WAVE_LANE_POLL)) {
            Ok(job) => {
                ingest_job(queue, metrics, job);
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                return WaveWait::Disconnected;
            }
        }
    }
}

/// What the dispatch loop should do when no tagged wave is queued.
#[derive(Debug)]
pub(crate) enum IdleWake {
    /// One request reached the rank's reader channel.
    Job(Job),
    /// The boot self-test's state moved; the caller re-runs its loop top.
    Poll,
    /// An announced wave stopped delivering bytes; `reason` names it.
    Stalled(String),
    /// SIGINT was requested: drain the queue and return `Ok`.
    ///
    /// A pipelined connection's reader thread can hold a `Job` sender across a
    /// socket read for `--http-read-timeout`, so channel disconnect is not a
    /// bound on this wait. The flag is.
    Shutdown,
    /// The front closed the channel.
    Disconnected,
}

/// Wait for the next job, or for an announced wave to stop making progress.
///
/// The reader channel alone cannot see a wave whose *first* lane body never
/// completes: no job exists yet, so a plain `recv()` parks the dispatch loop
/// with no bound and the rank waits forever (`/health` included). Poll while a
/// wave is announced so the no-byte bound can be evaluated, exactly as
/// [`await_announced_wave`] does for a wave that already has one queued lane.
/// The same poll observes [`shutdown::requested`]: neither a wave nor an idle
/// front is a reason to ignore a SIGINT, and the channel can stay connected
/// behind a pipelined reader until its `--http-read-timeout` expires.
#[cfg(test)]
pub(crate) fn wait_for_idle_job(
    work: &std::sync::mpsc::Receiver<Job>,
    delivery: &WaveDelivery,
    stall: std::time::Duration,
) -> IdleWake {
    wait_for_idle_job_wake(work, delivery, stall, &|| false)
}

/// [`wait_for_idle_job`] with a predicate checked on every idle poll. The
/// boot self-test uses it so a rank that is idling in `recv_timeout` still
/// reaches its dispatch-loop top when the window opens, closes or fails.
pub(crate) fn wait_for_idle_job_wake(
    work: &std::sync::mpsc::Receiver<Job>,
    delivery: &WaveDelivery,
    stall: std::time::Duration,
    wake: &dyn Fn() -> bool,
) -> IdleWake {
    let poll = stall.min(WAVE_IDLE_POLL);
    loop {
        match work.recv_timeout(poll) {
            Ok(job) => return IdleWake::Job(job),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if wake() {
                    return IdleWake::Poll;
                }
                // SIGINT is checked on every timeout, before the wave-stall
                // witness: a stop is not a stalled front, and the sender a
                // pipelined reader holds may keep the channel connected for up
                // to `--http-read-timeout`.
                if shutdown::requested() {
                    return IdleWake::Shutdown;
                }
                if let Some(stall) = delivery.stalled(stall) {
                    return IdleWake::Stalled(format!(
                        "wave {} announced {} lanes and this rank's front has read no byte for \
                         {} ms ({} lane(s) handled); refusing to wait on a front that is not \
                         writing",
                        stall.wave, stall.lanes, stall.idle_ms, stall.seen
                    ));
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                return IdleWake::Disconnected;
            }
        }
    }
}

#[cfg(test)]
mod wave_tag_parse_tests {
    use super::*;

    fn legacy_parse_bytes(bytes: &[u8]) -> Option<WaveTag> {
        let end = match bytes.windows(4).position(|window| window == b"\r\n\r\n") {
            Some(offset) => offset + 2,
            None => bytes.windows(2).rposition(|window| window == b"\r\n")? + 2,
        };
        WaveTag::parse(&String::from_utf8_lossy(&bytes[..end]))
    }

    #[test]
    fn wave_tag_parse_bytes_matches_legacy_window_scan_across_boundaries() {
        let cases: [&[u8]; 7] = [
            b"",
            b"POST /v1/chat/completions HTTP/1.1",
            b"POST /v1/chat HTTP/1.1\r\nx-ember-wave-id: 7\r\nx-ember-wave-lane: 1\r\nx-ember-wave-lanes: 4\r\n\r\n{\"x\":1}",
            b"POST /v1/chat HTTP/1.1\r\nx-ember-wave-id: 7\r\nx-ember-wave-lane: 1\r\nx-ember-wave-lanes: 4\r\n",
            b"POST /v1/chat HTTP/1.1\r\nx-ember-wave-id: 7\r\nx-ember-wave-lane: 1\r\nx-ember-wave-lanes: 4",
            b"POST /v1/chat HTTP/1.1\r\nx-ember-wave-id: 7\r\n\r\nx-ember-wave-lane: 1\r\nx-ember-wave-lanes: 4\r\n",
            b"\r\n\r\n",
        ];
        for raw in cases {
            assert_eq!(
                WaveTag::parse_bytes(raw),
                legacy_parse_bytes(raw),
                "mismatch for raw={:?}",
                String::from_utf8_lossy(raw)
            );
        }
        assert_eq!(
            WaveTag::parse_bytes(cases[2]),
            Some(WaveTag {
                id: 7,
                lane: 1,
                lanes: 4
            })
        );
        assert_eq!(WaveTag::parse_bytes(cases[4]), None);
    }
}
