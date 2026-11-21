//! Admission: the gather policy, the wave and continuous collectors, the
//! accept loop, and the client streams it fills.

use super::*;
/// The wave front's cohort window.
///
/// `Adaptive` follows the arrivals: after the first post the front keeps
/// collecting while the gap since the last head is below `quiet_gap`, up to
/// `cap` from the first arrival and up to the wave width. That is the whole
/// default: a lone request pays one quiet gap (700 us, less than the 2 ms idle
/// gather it replaces), and a closed-loop burst of 32 posts 280 us apart forms
/// one cohort 9.4 ms after the first. `Fixed` is the pre-adaptive control arm
/// and ignores the gap and the cap: it waits out `settle` from the first
/// arrival on every wave.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GatherPolicy {
    /// `Fixed`'s window from the first arrival, and the switch: a zero settle
    /// takes what is already queued in either mode (the diagnostic arm).
    pub settle: Duration,
    pub mode: SettleMode,
    /// The adaptive quiet gap after the last head arrival.
    pub quiet_gap: Duration,
    /// The adaptive cap from the first arrival of the cohort.
    pub cap: Duration,
}

impl GatherPolicy {
    /// The receipt line for the boot: the mode, the values that decide a
    /// cohort, and which flag moves them. Stated once by the world front
    /// because that is the only place that applies it.
    pub(crate) fn receipt(&self, width: usize) -> String {
        if self.settle.is_zero() {
            return "off: --wave-settle-us 0 takes what is already queued, with \
                    no quiet gap and no cap"
                .to_string();
        }
        match self.mode {
            SettleMode::Fixed => format!(
                "fixed: --wave-settle-us {} us from the first arrival, no quiet gap \
                 or cap (the pre-adaptive control arm; up to {width} lane(s))",
                self.settle.as_micros()
            ),
            SettleMode::Adaptive => format!(
                "adaptive: quiet gap {} us (--wave-quiet-gap-us) · cap {} us \
                 (--wave-gather-cap-us) from the first arrival · up to {width} lane(s) \
                 (--max-batch)",
                self.quiet_gap.as_micros(),
                self.cap.as_micros()
            ),
        }
    }
}

/// Heads the accept threads have seen and not yet handed to the collector.
///
/// The adaptive gather measures its quiet gap on connection/head arrival, not
/// on the completed request: a 160k-token prompt's body is hundreds of kB, and
/// the per-connection reader threads finish those bodies at spread times, so a
/// cohort that posts together would otherwise split at whatever gap the body
/// reads left. A head announced here keeps the gather open until its request is
/// handed over, bounded by the gather's cap.
#[derive(Default)]
pub(super) struct HeadArrivals {
    pub(super) outstanding: AtomicUsize,
}

impl HeadArrivals {
    /// Count a head the front has just parsed. The guard is dropped once the
    /// request is queued for the collector (or the read failed), so the count
    /// never outlives the handoff. Only generation routes are announced:
    /// `/health` and `/metrics` never join a wave.
    pub(super) fn announce(&self, generation: bool) -> Option<HeadGuard<'_>> {
        if !generation {
            return None;
        }
        self.outstanding.fetch_add(1, Ordering::SeqCst);
        Some(HeadGuard(self))
    }

    pub(super) fn outstanding(&self) -> usize {
        self.outstanding.load(Ordering::SeqCst)
    }
}

/// Releases one [`HeadArrivals`] announcement, including on a read error or
/// unwind: a stuck count would hold every later gather open to its cap.
pub(super) struct HeadGuard<'a>(&'a HeadArrivals);

impl Drop for HeadGuard<'_> {
    fn drop(&mut self) {
        self.0.outstanding.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Drops one wave from the front's pending count when a dispatch ends,
/// including on unwind: a stuck count would leave the collector waiting for a
/// boundary that already passed.
pub(super) struct PendingGuard<'a>(&'a AtomicUsize);

impl Drop for PendingGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

pub(crate) fn run(
    bind: &str,
    port: u16,
    internal_ports: &[u16],
    world: Arc<RankWorld>,
    max_batch: usize,
    wave_width: usize,
    gather: GatherPolicy,
    admission: crate::continuous::AdmissionMode,
    max_queue: usize,
) -> anyhow::Result<()> {
    if internal_ports.len() != world.degree() {
        anyhow::bail!(
            "the world proxy has {} port(s) for {} ranks",
            internal_ports.len(),
            world.degree()
        );
    }
    wait_ready(internal_ports, &world)?;
    let listener = TcpListener::bind((bind, port))
        .map_err(|e| anyhow::anyhow!("binding world front on {bind}:{port}: {e}"))?;
    serve_out!(
        "[    OK    ] Serve.  listening on http://{bind}:{port} · {} ranks on ports {:?}",
        internal_ports.len(),
        internal_ports
    );
    serve_out!(
        "[    OK    ] Gather.  {}",
        if admission.is_continuous() {
            format!(
                "continuous: the join gather waits {} us (min(--wave-settle-us, {} us)); \
                 the wave gather ({}) does not run",
                gather.settle.min(IDLE_GATHER).as_micros(),
                IDLE_GATHER.as_micros(),
                gather.receipt(wave_width.max(1))
            )
        } else {
            gather.receipt(wave_width.max(1))
        }
    );
    if admission.is_continuous() {
        return run_continuous(
            listener,
            internal_ports.to_vec(),
            world,
            max_batch,
            wave_width,
            gather.settle,
            max_queue,
        );
    }
    run_wave(
        listener,
        internal_ports.to_vec(),
        world,
        max_batch,
        wave_width,
        gather,
    )
}

/// The pre-continuous wave collector: one wave in flight, one dispatcher.
/// Every line here is the pre-`--admission` path; continuous admission has its
/// own loop so this one stays byte-for-byte the control arm.
pub(super) fn run_wave(
    listener: TcpListener,
    internal_ports: Vec<u16>,
    world: Arc<RankWorld>,
    max_batch: usize,
    wave_width: usize,
    gather: GatherPolicy,
) -> anyhow::Result<()> {
    // Readers parse concurrently, but only one wave is in flight: the launch
    // gate is world-wide, so the next wave must not step between a rank's
    // launches. The collector below waits for up to the computed wave width
    // with the same path, then hands that exact set to every rank in one order.
    let (tx, rx) = std::sync::mpsc::channel::<Incoming>();
    // Heads the reader threads have parsed but not yet queued. The adaptive
    // gather bridges that body read instead of closing the cohort on it.
    let heads = Arc::new(HeadArrivals::default());
    let connections = Arc::new(AcceptedConnections::default());
    let accept = {
        let ports = internal_ports.clone();
        let world = Arc::clone(&world);
        let sink = IncomingSink::Unbounded(tx);
        let heads = Arc::clone(&heads);
        let connections = Arc::clone(&connections);
        std::thread::spawn(move || {
            accept_loop(
                listener,
                ports,
                world,
                sink,
                Some(heads),
                WAVE_ACCEPT_POLL,
                connections,
            )
        })
    };
    let mut accept = Some(accept);
    // Waves are dispatched on their own thread so the next cohort can form
    // while the current decode is still in flight. The queue holds one wave:
    // dispatching is still one wave at a time, because the launch gate is
    // world-wide. `pending` counts waves the collector has handed off and the
    // dispatcher has not finished; it is the collector's view of a busy GPU and
    // what `Fixed` waits on before it opens its window.
    let (wave_tx, wave_rx) = std::sync::mpsc::sync_channel::<Vec<Incoming>>(1);
    let pending = Arc::new(AtomicUsize::new(0));
    // The trace line pairs the collector's and dispatcher's measurements, which
    // now live on different threads; hand each wave's collect time across in
    // the same order the waves are sent.
    let collect_times = std::sync::Mutex::new(std::collections::VecDeque::<u128>::new());
    let ports = internal_ports.clone();
    std::thread::scope(|scope| -> anyhow::Result<()> {
        {
            let pending = Arc::clone(&pending);
            let world = Arc::clone(&world);
            let ports = ports.clone();
            let collect_times = &collect_times;
            scope.spawn(move || {
                while let Ok(wave) = wave_rx.recv() {
                    let _pending = PendingGuard(pending.as_ref());
                    let lanes = wave.len();
                    let dispatch_start = Instant::now();
                    let result = dispatch_wave(wave, &ports, &world);
                    let collect_us = collect_times
                        .lock()
                        .expect("collect times lock")
                        .pop_front()
                        .unwrap_or(0);
                    if std::env::var("EMBER_TRACE_WAVE").is_ok() {
                        serve_err!(
                            "[ world ] lanes {} collect_us {collect_us} dispatch_us {}",
                            lanes,
                            dispatch_start.elapsed().as_micros()
                        );
                    }
                    if let Err(e) = result {
                        serve_err!("[  warn  ] World front: {e:#}");
                    }
                }
            });
        }
        let mut deferred: std::collections::VecDeque<Incoming> = std::collections::VecDeque::new();
        loop {
            let collect_start = Instant::now();
            // Default width: one client request per wave. `--batched-decode`
            // raises it to `--max-batch`; the rank still forms its own cohort.
            // The package's multi-row decode graph publishes a degenerate first
            // row, so a wider wave is an experiment, not a serving
            // mode.
            //
            // `EMBER_WAVE_MAX` overrides the width for the staged-input probe
            // only; it is bounded by `--max-batch` and unset in production
            // boots.
            let probe_width = std::env::var("EMBER_WAVE_MAX")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(wave_width.max(1))
                .clamp(1, max_batch.max(1));
            let mut io = LiveWaveIo {
                rx: &rx,
                pending: pending.as_ref(),
                heads: heads.as_ref(),
            };
            let Some(wave) = collect_wave(&mut io, &mut deferred, probe_width, gather) else {
                break;
            };
            let collect_us = collect_start.elapsed().as_micros();
            collect_times
                .lock()
                .expect("collect times lock")
                .push_back(collect_us);
            pending.fetch_add(1, Ordering::SeqCst);
            if wave_tx.send(wave).is_err() {
                pending.fetch_sub(1, Ordering::SeqCst);
                break;
            }
        }
        drop(wave_tx);
        if crate::serve::shutdown::requested() {
            // The accept thread polls the same flag; join it, then stop and
            // join its workers. A worker parked in a head or body read holds a
            // sink clone, so the channel is complete only after that join —
            // otherwise `rx.try_recv` below sees an empty queue while the
            // client's own 503 is still unwritten.
            if let Some(handle) = accept.take() {
                let _ = handle.join();
            }
            connections.stop();
            let answered = drain_shutdown_lanes(&mut deferred, &rx);
            serve_err!(
                "[  STOP  ] World front.  SIGINT: answered {answered} queued lane(s); \
                 dispatched lanes were ended by the world abort"
            );
            return Ok(());
        }
        // A wave front stops only because its world stopped, not because the
        // workload finished. Returning Ok here made the process exit 0 after
        // every rank had failed.
        // Keep the cause and fail the front so `main` exits non-zero. The
        // caller in `serve.rs` owns the one loud `[ FAIL ] Serve.` line for
        // the returned error; each rank side logs its own `[ FAIL ] Rank.`
        // line.
        if let Some(reason) = world.abort_reason() {
            return Err(anyhow::anyhow!("world aborted: {reason}"));
        }
        Ok(())
    })
}

/// Releases a cohort's in-flight lane count even when its dispatch thread
/// panics. The explicit decrement after `dispatch_wave_continuous` was skipped
/// on a panic, and the front then refused every later cohort once
/// `inflight >= max_queue`.
pub(super) struct InflightRelease<'a>(&'a AtomicUsize, usize);

impl Drop for InflightRelease<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(self.1, Ordering::SeqCst);
    }
}

/// Continuous admission at the front: form a cohort, announce it, and dispatch
/// it without waiting for the previous cohort to finish.
///
/// The launch gate is still world-wide, so a *decoder launch* is serialised on
/// the ranks. What this loop removes is the front's serialisation of the
/// **request**: the next cohort's HTTP bytes reach every rank while the running
/// cohort decodes, and the rank's boundary adopts the membership delta at the
/// next step. The accept channel is bounded by `--max-queue`; a full front
/// answers 429 instead of buffering without bound.
pub(super) fn run_continuous(
    listener: TcpListener,
    internal_ports: Vec<u16>,
    world: Arc<RankWorld>,
    max_batch: usize,
    wave_width: usize,
    settle: Duration,
    max_queue: usize,
) -> anyhow::Result<()> {
    let max_queue = max_queue.max(1);
    let (tx, rx) = std::sync::mpsc::sync_channel::<Incoming>(max_queue);
    let connections = Arc::new(AcceptedConnections::default());
    let accept = {
        let ports = internal_ports.clone();
        let world = Arc::clone(&world);
        let sink = IncomingSink::Bounded(tx);
        let connections = Arc::clone(&connections);
        // A join cohort is a batching window, not a decode-time hold; it does
        // not follow head arrivals, so no head announcements are needed.
        std::thread::spawn(move || {
            accept_loop(
                listener,
                ports,
                world,
                sink,
                None,
                CONTINUOUS_ACCEPT_POLL,
                connections,
            )
        })
    };
    let mut accept = Some(accept);
    let admission = world.admission();
    // Live lanes handed to a dispatch and not yet answered. The front's bound
    // is the rank job queue's bound: at most `--max-queue` outstanding lanes,
    // not an unbounded count of cohorts.
    let inflight = Arc::new(AtomicUsize::new(0));
    // A continuous cohort is never collected for a decode time: it waits only
    // long enough to batch simultaneous arrivals. The benchmark's one-second
    // wave settle is an explicit *fixed* control arm and stays there.
    let join_gather = if settle.is_zero() {
        Duration::ZERO
    } else {
        settle.min(IDLE_GATHER)
    };
    // No accept thread announces heads in this mode.
    let no_heads = HeadArrivals::default();
    let width = wave_width.max(1).min(max_batch.max(1));
    // Lives outside the scoped threads: a dispatch error must be readable
    // after every dispatch joins, and the scoped borrows outlive the loop.
    let dispatch_error = std::sync::Mutex::new(None::<String>);
    std::thread::scope(|scope| -> anyhow::Result<()> {
        let mut deferred: std::collections::VecDeque<Incoming> = std::collections::VecDeque::new();
        let mut dispatches: Vec<std::thread::ScopedJoinHandle<'_, ()>> = Vec::new();
        // A continuous front that stops stops the server. Keep the cause and
        // return it instead of letting the process exit 0 as if the swarm had
        // finished. A dispatch error is the same: one cohort failing to reach
        // the ranks is not a normal shutdown.
        let mut exit_error: Option<anyhow::Error>;
        loop {
            if crate::serve::shutdown::requested() {
                // The accept loop returns at the same flag and drops the
                // sender; drain below is the bounded, typed tail.
                exit_error = None;
                break;
            }
            if let Some(reason) = world.abort_reason() {
                serve_err!("[  FAIL  ] World front: {reason}");
                exit_error = Some(anyhow::anyhow!("world aborted: {reason}"));
                break;
            }
            // Keep the number of formed-but-unfinished cohorts bounded. The
            // accept channel is already bounded; this bounds in-flight
            // dispatches that have drained it.
            if inflight.load(Ordering::SeqCst) >= max_queue {
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
            // The world is draining for a parked media/non-chat row, so the
            // ranks adopt no join cohort: every rank reports the park and the
            // boundary offers no free lanes until the row has run. Forming a
            // cohort now would only park it behind that drain, so hold the
            // collector. The accept channel's bound is the client-side
            // backpressure; no cohort is announced into a stalled wave.
            if admission.drain_waiting() {
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
            let mut io = LiveWaveIo {
                rx: &rx,
                pending: inflight.as_ref(),
                // The join gather does not follow heads; nothing announces.
                heads: &no_heads,
            };
            let Some(mut wave) = collect_join_wave(&mut io, &mut deferred, width, join_gather)
            else {
                if crate::serve::shutdown::requested() {
                    exit_error = None;
                    break;
                }
                exit_error = Some(match world.abort_reason() {
                    Some(reason) => anyhow::anyhow!("world aborted: {reason}"),
                    None => anyhow::anyhow!(
                        "the continuous front's accept queue closed without a shutdown request"
                    ),
                });
                break;
            };
            if crate::serve::shutdown::requested() {
                // The cohort formed before the stop is still a client answer:
                // it never reached a rank, so every lane gets the typed 503.
                publish_wave_error(
                    &mut wave,
                    crate::serve::shutdown::CODE,
                    crate::serve::shutdown::MESSAGE,
                );
                exit_error = None;
                break;
            }
            let wave_id = NEXT_WAVE.fetch_add(1, Ordering::Relaxed);
            let canceled = vec![false; wave.len()];
            let kind = match admission.announce_cohort(wave_id, wave.len(), &canceled) {
                Ok(kind) => kind,
                Err(error) => {
                    if crate::serve::shutdown::requested() {
                        publish_wave_error(
                            &mut wave,
                            crate::serve::shutdown::CODE,
                            crate::serve::shutdown::MESSAGE,
                        );
                        exit_error = None;
                        break;
                    }
                    let reason = format!("cohort announcement failed: {error}");
                    world.abort(0, reason.clone());
                    exit_error = Some(anyhow::anyhow!(reason));
                    break;
                }
            };
            let lane_count = wave.len();
            inflight.fetch_add(lane_count, Ordering::SeqCst);
            let ports = internal_ports.clone();
            let dispatch_world = Arc::clone(&world);
            let dispatch_admission = Arc::clone(&admission);
            let dispatch_inflight = Arc::clone(&inflight);
            let dispatch_error = &dispatch_error;
            let start = Instant::now();
            dispatches.push(scope.spawn(move || {
                let _inflight = InflightRelease(&dispatch_inflight, lane_count);
                let result = dispatch_wave_continuous(
                    wave,
                    &ports,
                    &dispatch_world,
                    &dispatch_admission,
                    wave_id,
                    kind,
                );
                if std::env::var("EMBER_TRACE_WAVE").is_ok() {
                    serve_err!(
                        "[ world ] join id {wave_id} lanes {} dispatch_us {}",
                        result.as_ref().map_or(0, |lanes| *lanes),
                        start.elapsed().as_micros()
                    );
                }
                if let Err(error) = result {
                    serve_err!("[  FAIL  ] World front: {error:#}");
                    let mut slot = dispatch_error
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if slot.is_none() {
                        *slot = Some(format!("{error:#}"));
                    }
                }
            }));
            if kind == crate::continuous::CohortKind::Initial {
                // Serialise the initial wave: the next cohort must not be
                // classified while these lanes are still on their way to the
                // ranks that have not entered yet.
                if let Err(error) = admission.await_initial_started(wave_id) {
                    if crate::serve::shutdown::requested() {
                        // The world abort from SIGINT released the wait; the
                        // dispatch thread answers the cohort it already sent.
                        exit_error = None;
                        break;
                    }
                    let reason = format!("initial wave {wave_id} did not start: {error}");
                    world.abort(0, reason.clone());
                    exit_error = Some(anyhow::anyhow!(reason));
                    break;
                }
            }
            let mut index = 0;
            while index < dispatches.len() {
                if dispatches[index].is_finished() {
                    let handle = dispatches.remove(index);
                    let _ = handle.join();
                } else {
                    index += 1;
                }
            }
        }
        for handle in dispatches {
            let _ = handle.join();
        }
        if crate::serve::shutdown::requested() {
            // Join the accept thread, then stop and join its workers. A worker
            // parked in a head or body read holds a sink clone, so the channel
            // can disconnect only after that join. Stopping also answers the
            // accepted-but-incomplete connection with the typed 503: the
            // shutdown of its read side makes the parked read return EOF, and
            // the worker's error branch is the client's response.
            if let Some(handle) = accept.take() {
                let _ = handle.join();
            }
            connections.stop();
            let answered = drain_shutdown_lanes(&mut deferred, &rx);
            serve_err!(
                "[  STOP  ] World front.  SIGINT: answered {answered} queued join lane(s); \
                 dispatched lanes were ended by the world abort"
            );
            return Ok(());
        }
        if exit_error.is_none() {
            if let Some(error) = dispatch_error
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
            {
                exit_error = Some(anyhow::anyhow!(error));
            }
        }
        if let Some(error) = exit_error {
            serve_err!("[  FAIL  ] Serve.  continuous front stopped: {error:#}");
            return Err(error);
        }
        Ok(())
    })
}

/// The front's pre-stamp hold for one cohort: per lane, the wait from the
/// instant the front finished reading its header block ([`Incoming::head_at`])
/// to the front's dispatch of that cohort. `oldest_us` is the lane that waited
/// longest; `newest_us` the last arrival.
///
/// The client−server TTFT gap is time no rank clock names. Its three legs are
/// client send → head, head → rank `enqueued_at`, and first rank stamp →
/// client. This value splits the middle leg at the dispatch: it starts after
/// the accept and the header read, and it stops before the fan-out write and
/// the rank's body read, which stay in the residue. The window also includes
/// front-side waits on the world — `announce_cohort` can block until a live
/// lane exists, and the collector holds while `admission.drain_waiting()` is
/// true — so a large `oldest_hold_us` is not necessarily front CPU.
///
/// A receipt subtracts it as follows: a client TTFT that exceeds
/// `queue_us + ttft_us` by about `oldest_hold_us` is the front's wait, and
/// anything beyond that is the client's upload, the fan-out write, the rank's
/// body read, or the relay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FrontHold {
    pub(super) oldest_us: u64,
    pub(super) newest_us: u64,
}

/// Measure [`FrontHold`] for the lanes of one cohort at its dispatch instant.
/// `None` for an empty cohort, which has no head to wait on.
pub(super) fn front_hold(heads: impl IntoIterator<Item = Instant>, dispatch_at: Instant) -> Option<FrontHold> {
    let mut hold: Option<FrontHold> = None;
    for head in heads {
        let us = u64::try_from(dispatch_at.saturating_duration_since(head).as_micros())
            .unwrap_or(u64::MAX);
        hold = Some(match hold {
            Some(current) => FrontHold {
                oldest_us: current.oldest_us.max(us),
                newest_us: current.newest_us.min(us),
            },
            None => FrontHold {
                oldest_us: us,
                newest_us: us,
            },
        });
    }
    hold
}

/// Log one continuous cohort's [`FrontHold`] under `EMBER_TRACE_WAVE`.
///
/// The gate is repeated here so a child-process test can drive the production
/// format string with the switch absent and observe no line. Dispatch already
/// checks the switch before it measures the hold, so the default boot pays
/// neither the clock nor this lookup.
pub(super) fn trace_front_hold(wave_id: u64, hold: FrontHold, lanes: usize, kind: &str) {
    if std::env::var("EMBER_TRACE_WAVE").is_ok() {
        serve_err!(
            "[ front ] wave {wave_id} lanes {lanes} mode {kind} oldest_hold_us {} \
             newest_hold_us {}",
            hold.oldest_us,
            hold.newest_us
        );
    }
}

/// Take the next continuous cohort: a first arrival, every same-route request
/// already queued, and at most `gather` for companions. Unlike the wave
/// collector this never waits for a busy GPU to finish; the gather is a short
/// batching window, not a decode-time hold.
pub(super) fn collect_join_wave<I: WaveIo>(
    io: &mut I,
    deferred: &mut std::collections::VecDeque<Incoming>,
    width: usize,
    gather: Duration,
) -> Option<Vec<Incoming>> {
    let first = match deferred.pop_front() {
        Some(first) => first,
        None => match io.recv() {
            WaveWake::Item(first) => first,
            WaveWake::Timeout | WaveWake::Disconnected => return None,
        },
    };
    let path = first.request.path.clone();
    let mut wave = vec![first];
    drain_ready(io, deferred, &mut wave, width, &path);
    if wave.len() < width && !gather.is_zero() {
        let deadline = io.now() + gather;
        wait_companions(io, deferred, &mut wave, width, &path, deadline);
    }
    Some(wave)
}

/// The accept loop's sink. `wave` mode keeps the unbounded channel exactly as
/// before; `continuous` mode uses a bounded channel whose `try_send` is the
/// front's queue bound.
#[derive(Clone)]
pub(super) enum IncomingSink {
    Unbounded(std::sync::mpsc::Sender<Incoming>),
    Bounded(std::sync::mpsc::SyncSender<Incoming>),
}

impl IncomingSink {
    /// The refused request is boxed: `Incoming` carries the whole parsed
    /// request and its head instant (>128 B), and only the continuous front's
    /// queue-full path ever inspects it. The hot path moves it unboxed.
    pub(super) fn send(&self, item: Incoming) -> std::result::Result<(), Box<Incoming>> {
        match self {
            Self::Unbounded(tx) => tx.send(item).map_err(|error| Box::new(error.0)),
            Self::Bounded(tx) => tx.try_send(item).map_err(|error| match error {
                std::sync::mpsc::TrySendError::Full(item) => Box::new(item),
                std::sync::mpsc::TrySendError::Disconnected(item) => Box::new(item),
            }),
        }
    }
}

/// The client end a wave lane publishes to.
///
/// Production holds the accepted socket. The collector tests use a sink so a
/// deterministic timeline needs no real TCP pair; no production allocation is
/// added by the test-only variant.
pub(super) enum ClientStream {
    Tcp(TcpStream),
    #[cfg(test)]
    Sink(TestSink),
}

impl ClientStream {
    /// A dup of the client socket for the cancellation watcher. `None` for the
    /// test sink.
    pub(super) fn try_clone_tcp(&self) -> Option<TcpStream> {
        match self {
            Self::Tcp(stream) => stream.try_clone().ok(),
            #[cfg(test)]
            Self::Sink(_) => None,
        }
    }

    /// Finish this lane's client at its own commit: the write side closes so a
    /// streaming client's reader reaches EOF now, not when the cohort's slowest
    /// lane finishes. The read side is untouched.
    pub(super) fn shutdown_write(&mut self) {
        match self {
            Self::Tcp(stream) => {
                let _ = stream.shutdown(std::net::Shutdown::Write);
            }
            #[cfg(test)]
            Self::Sink(_) => {}
        }
    }
}

impl Write for ClientStream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::Tcp(stream) => stream.write(buf),
            #[cfg(test)]
            Self::Sink(sink) => sink.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Tcp(stream) => stream.flush(),
            #[cfg(test)]
            Self::Sink(sink) => sink.flush(),
        }
    }
}

/// One client request that is ready to join a wave.
pub(super) struct Incoming {
    pub(super) stream: ClientStream,
    pub(super) request: Request,
    /// When the front saw this request's head (its complete header block),
    /// not when its body finished. The adaptive gather's quiet gap is measured
    /// between these instants, so a cohort of 160k-token prompts whose bodies
    /// complete at spread times still forms one cohort.
    pub(super) head_at: Instant,
}

/// Accepted connections whose request has not reached a collector yet.
///
/// Every accept worker owns a clone of the sink, so the collector's channel
/// cannot disconnect while one is parked in `read_client_head` or
/// `read_client_body` (up to the 60 s client read timeout). A SIGINT must not
/// wait for that read: [`stop`](Self::stop) shuts down each tracked socket's
/// read side, which makes the blocked read return EOF and lets the worker's
/// existing error branch answer the typed `503 server_shutdown`. It then joins
/// the workers, so the sink has no live clones and the drain sees every lane.
#[derive(Default)]
pub(super) struct AcceptedConnections {
    pub(super) next: AtomicU64,
    /// Duplicates of the accepted sockets, keyed by an accept id. A duplicate
    /// keeps the socket addressable after the worker's own fd is gone; the
    /// guard removes it when the worker returns.
    pub(super) open: Mutex<std::collections::HashMap<u64, TcpStream>>,
    pub(super) workers: Mutex<Vec<std::thread::JoinHandle<()>>>,
}

impl AcceptedConnections {
    /// Track a duplicate of `stream` for this connection. `None` means the
    /// duplicate failed; the connection is still served, but the stop cannot
    /// wake its read.
    pub(super) fn track(self: &Arc<Self>, stream: &TcpStream) -> Option<ConnectionGuard> {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let probe = match stream.try_clone() {
            Ok(probe) => probe,
            Err(error) => {
                // The worker is still served, but `stop` cannot wake its read:
                // the drain will wait out the client read timeout and reach the
                // watchdog. Name the cause so an operator can tell this apart
                // from a rank stuck in a device launch.
                serve_err!(
                    "[  warn  ] World front accept: cannot duplicate the connection for the \
                     stop drain: {error}"
                );
                return None;
            }
        };
        self.open
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(id, probe);
        Some(ConnectionGuard {
            id,
            connections: Arc::clone(self),
        })
    }

    pub(super) fn spawn(&self, worker: impl FnOnce() + Send + 'static) {
        let handle = std::thread::spawn(worker);
        let mut workers = self
            .workers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // A finished but unjoined handle keeps its thread stack and TCB mapped
        // until the process exits (glibc frees them at join/detach). This
        // registry is process-lifetime, so reaping here is what keeps a
        // long-lived front's bookkeeping bounded by the **live** workers; a
        // dropped finished handle detaches the exited thread and releases its
        // stack, while every live handle stays joinable for `stop`.
        workers.retain(|worker| !worker.is_finished());
        workers.push(handle);
    }

    /// Test seam: `(tracked, live)` worker handles.
    #[cfg(test)]
    pub(super) fn worker_counts(&self) -> (usize, usize) {
        let workers = self
            .workers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (
            workers.len(),
            workers
                .iter()
                .filter(|worker| !worker.is_finished())
                .count(),
        )
    }

    /// Unblock every parked worker, then join all of them.
    ///
    /// Called after the accept loop returned, so no worker can be spawned
    /// concurrently. Waking reads with `SHUT_RD` is what makes the drain
    /// exhaustive: every worker either handed its lane to the sink or answered
    /// its own socket, and no sink clone survives this call.
    pub(super) fn stop(&self) {
        {
            let open = self
                .open
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for stream in open.values() {
                let _ = stream.shutdown(std::net::Shutdown::Read);
            }
        }
        let workers: Vec<_> = self
            .workers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .drain(..)
            .collect();
        for worker in workers {
            let _ = worker.join();
        }
    }
}

/// Removes an accepted connection from [`AcceptedConnections::open`] when its
/// worker returns, including on a panic.
pub(super) struct ConnectionGuard {
    pub(super) id: u64,
    pub(super) connections: Arc<AcceptedConnections>,
}

impl Drop for ConnectionGuard {
    fn drop(&mut self) {
        let _ = self
            .connections
            .open
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&self.id);
    }
}

/// Parse client requests off the accept loop. A generation request, streaming
/// or not, is sent to the wave collector; every other route keeps the
/// one-request path, including `/metrics` and `/internal/*`.
///
/// Every admission mode keeps `stream: true` and its `stream_options` at this
/// seam, because the dispatcher decides what can relay: a chat-completion lane
/// streams in both wave and continuous mode, while a named-event or NDJSON
/// stream is rewritten with [`force_buffered`] when the cohort is dispatched.
pub(super) fn accept_loop(
    listener: TcpListener,
    ports: Vec<u16>,
    world: Arc<RankWorld>,
    sink: IncomingSink,
    heads: Option<Arc<HeadArrivals>>,
    poll: Duration,
    connections: Arc<AcceptedConnections>,
) {
    // A world abort must not leave this thread blocked in `accept` after every
    // rank front has returned: the process would never join. Poll instead; the
    // listener's backlog absorbs a burst. `poll` is the boot's admission-mode
    // choice: 50 ms preserves the pre-continuous wave control, 1 ms removes the
    // idle first-token gap for a continuous join.
    if listener.set_nonblocking(true).is_err() {
        serve_err!("[  warn  ] World front accept: cannot set nonblocking");
        return;
    }
    loop {
        if crate::serve::shutdown::requested() || world.abort_reason().is_some() {
            break;
        }
        let stream = match listener.accept() {
            Ok((stream, _)) => stream,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(poll);
                continue;
            }
            Err(e) => {
                serve_err!("[  warn  ] World front accept: {e}");
                std::thread::sleep(poll);
                continue;
            }
        };
        #[cfg(test)]
        ACCEPTED_CONNECTIONS.fetch_add(1, Ordering::SeqCst);
        let sink = sink.clone();
        let heads = heads.clone();
        let ports = ports.clone();
        let world = Arc::clone(&world);
        let guard = connections.track(&stream);
        let connections = Arc::clone(&connections);
        connections.spawn(move || {
            // Removes the stop-time duplicate when this worker returns; the
            // stop only needs it while the worker is parked in a read.
            let _guard = guard;
            let mut stream = stream;
            let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
            // A stalled reader must not pin the relay thread forever: the
            // streamed frames share the kernel send buffer, and a write that
            // makes no progress for `STREAM_WRITE_TIMEOUT` turns into a
            // client-gone cancellation instead of an unbounded stall.
            let _ = stream.set_write_timeout(Some(STREAM_WRITE_TIMEOUT));
            let head = match read_client_head(&mut stream) {
                Ok(head) => head,
                Err(e) => {
                    if crate::serve::shutdown::requested() {
                        // The stop truncated this read; the request was never
                        // admitted, so the typed shutdown is the answer.
                        write_json_error(
                            &mut stream,
                            503,
                            crate::serve::shutdown::CODE,
                            crate::serve::shutdown::MESSAGE,
                        );
                        return;
                    }
                    // A head carries the declared length, so the same typed
                    // bound answers here as on the body read: one refusal
                    // contract whatever byte the front stopped at.
                    let (code, kind) = read_failure_status(&e);
                    write_json_error(&mut stream, code, kind, &e.to_string());
                    return;
                }
            };
            // An arrival counts here, at the head, not when the body is
            // complete: the gather must bridge a body read rather than close
            // the cohort on it. `/health` and other non-generation routes are
            // never announced; they do not join a wave.
            let announced = heads
                .as_ref()
                .and_then(|heads| heads.announce(head.request.is_generation()));
            let (mut request, head_at) = match read_client_body(&mut stream, head) {
                Ok(parsed) => parsed,
                Err(e) => {
                    if crate::serve::shutdown::requested() {
                        write_json_error(
                            &mut stream,
                            503,
                            crate::serve::shutdown::CODE,
                            crate::serve::shutdown::MESSAGE,
                        );
                        return;
                    }
                    let (code, kind) = read_failure_status(&e);
                    write_json_error(&mut stream, code, kind, &e.to_string());
                    return;
                }
            };
            // Wave membership is the front's to mint. A client header with the
            // same name must never reach a rank: it could make that rank hold a
            // phantom wave or abort the world at the gate.
            request.headers.retain(|(name, _)| {
                !name.eq_ignore_ascii_case(WAVE_ID_HEADER)
                    && !name.eq_ignore_ascii_case(WAVE_LANE_HEADER)
                    && !name.eq_ignore_ascii_case(WAVE_LANES_HEADER)
                    && !name.eq_ignore_ascii_case(STAMP_HEADER)
            });
            if !request.is_generation() {
                if let Err(e) = handle_parsed(&mut stream, request, &ports, &world) {
                    serve_err!("[  warn  ] World front: {e}");
                }
                return;
            }
            // Both admission modes share the same seam: the request enters the
            // cohort queue exactly as the client sent it. The dispatcher relays
            // a chat-completion or Anthropic Messages lane's SSE frames live and
            // withholds only its commit block until every rank agrees; a
            // streamed Responses or NDJSON body is buffered there.
            let sent = sink.send(Incoming {
                stream: ClientStream::Tcp(stream),
                request,
                head_at,
            });
            // The announcement bridges only the body read: retire it after the
            // handoff so a queued lane is never counted as still on its way.
            drop(announced);
            if let Err(item) = sent {
                // The continuous front's queue bound is full, or the front is
                // stopping. A shutdown is one typed refusal; a live front
                // answers 429 instead of growing the accept-side queue.
                let shutdown = crate::serve::shutdown::requested();
                match item.stream {
                    ClientStream::Tcp(mut stream) if shutdown => write_json_error(
                        &mut stream,
                        503,
                        crate::serve::shutdown::CODE,
                        crate::serve::shutdown::MESSAGE,
                    ),
                    ClientStream::Tcp(mut stream) => write_json_error(
                        &mut stream,
                        429,
                        "queue_full",
                        "the world front's admission queue is full; retry after \
                         in-flight requests finish",
                    ),
                    #[cfg(test)]
                    ClientStream::Sink(_) => {}
                }
            }
        });
    }
    if !crate::serve::shutdown::requested() {
        return;
    }
    // A connection can complete the TCP handshake between the last `accept`
    // and the stop. It was never admitted, but the front still owes it the one
    // typed refusal instead of a reset from the dropped listener. The listener
    // is nonblocking, so this drain ends at the first `WouldBlock`; a write
    // that cannot fit is bounded by the per-socket timeout.
    loop {
        match listener.accept() {
            Ok((mut stream, _)) => {
                let _ = stream.set_write_timeout(Some(STREAM_WRITE_TIMEOUT));
                write_json_error(
                    &mut stream,
                    503,
                    crate::serve::shutdown::CODE,
                    crate::serve::shutdown::MESSAGE,
                );
            }
            Err(_) => return,
        }
    }
}
