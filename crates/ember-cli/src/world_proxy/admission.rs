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
    #[cfg(not(target_os = "linux"))]
    pub(super) fn announce(&self, generation: bool) -> Option<HeadGuard<'_>> {
        if !generation {
            return None;
        }
        self.outstanding.fetch_add(1, Ordering::SeqCst);
        Some(HeadGuard(self))
    }

    #[cfg(target_os = "linux")]
    pub(super) fn announce_owned(self: &Arc<Self>, generation: bool) -> Option<HeadArcGuard> {
        if !generation {
            return None;
        }
        self.outstanding.fetch_add(1, Ordering::SeqCst);
        Some(HeadArcGuard(Arc::clone(self)))
    }

    pub(super) fn outstanding(&self) -> usize {
        self.outstanding.load(Ordering::SeqCst)
    }
}

/// Releases one [`HeadArrivals`] announcement, including on a read error or
/// unwind: a stuck count would hold every later gather open to its cap.
#[cfg(not(target_os = "linux"))]
pub(super) struct HeadGuard<'a>(&'a HeadArrivals);

#[cfg(not(target_os = "linux"))]
impl Drop for HeadGuard<'_> {
    fn drop(&mut self) {
        self.0.outstanding.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Owned counterpart of [`HeadGuard`] for the Linux non-blocking accept reader.
#[cfg(target_os = "linux")]
pub(super) struct HeadArcGuard(Arc<HeadArrivals>);

#[cfg(target_os = "linux")]
impl Drop for HeadArcGuard {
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
    overlay: Option<&crate::overlay::Overlay>,
) -> anyhow::Result<()> {
    if internal_ports.len() != world.degree() {
        anyhow::bail!(
            "the world proxy has {} port(s) for {} ranks",
            internal_ports.len(),
            world.degree()
        );
    }
    // The drain's in-flight total is this front's admitted lanes, not any
    // rank's own gauge (`serve/drain.rs`).
    world.drain().set_world_front();
    wait_ready(internal_ports, &world)?;
    let listener = crate::serve::bind_serving_listener(bind, port)?;
    run_bound(
        listener,
        bind,
        port,
        internal_ports,
        world,
        max_batch,
        wave_width,
        gather,
        admission,
        max_queue,
        overlay,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_listener(
    listener: TcpListener,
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
    let addr = listener
        .local_addr()
        .map_err(|error| anyhow::anyhow!("reading the serving listener's address: {error}"))?;
    world.drain().set_world_front();
    wait_ready(internal_ports, &world)?;
    run_bound(
        listener,
        &addr.ip().to_string(),
        addr.port(),
        internal_ports,
        world,
        max_batch,
        wave_width,
        gather,
        admission,
        max_queue,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_bound(
    listener: TcpListener,
    bind: &str,
    port: u16,
    internal_ports: &[u16],
    world: Arc<RankWorld>,
    max_batch: usize,
    wave_width: usize,
    gather: GatherPolicy,
    admission: crate::continuous::AdmissionMode,
    max_queue: usize,
    overlay: Option<&crate::overlay::Overlay>,
) -> anyhow::Result<()> {
    let self_test_bound = listener
        .local_addr()
        .map_err(|error| anyhow::anyhow!("reading the serving listener's address: {error}"))?;
    serve_out!(
        "[    OK    ] Serve.  listening on http://{bind}:{port} · {} ranks on ports {:?}",
        internal_ports.len(),
        internal_ports
    );
    // The world front owns the process's one driver: each rank fronts only its
    // own loopback port, so the public listener is the only surface that can
    // run the whole path. Arm before the accept loop starts.
    if let Some(state) = world.self_test() {
        crate::serve::self_test::start_driver(state, self_test_bound, world.degree());
    }
    // Every rank's overlay preflight succeeded before `wait_ready` returned and
    // this listener bound; print the one world-wide line a served experimental
    // overlay must leave in the boot log.
    if let Some(overlay) = overlay {
        crate::overlay_boot::log_boot_line(overlay);
    }
    if world.parallelism().is_dp_ep() {
        serve_out!(
            "[    OK    ] Parallelism.  {} · {} independent KV pools · lockstep DP-EP {} router",
            world.parallelism().summary(),
            internal_ports.len(),
            if admission.is_continuous() {
                "continuous-refill"
            } else {
                "wave"
            },
        );
        return super::dp_ep::run_dp_ep(
            listener,
            internal_ports.to_vec(),
            world,
            max_batch,
            max_queue,
            gather,
            admission,
        );
    }
    serve_out!(
        "[    OK    ] Gather.  {}",
        if admission.is_continuous() {
            format!(
                "continuous: the join gather waits {} us (min(--wave-settle-us, {} us)); \
                 the wave gather ({}) does not run",
                gather.settle.min(idle_gather()).as_micros(),
                idle_gather().as_micros(),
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
    #[cfg(test)]
    let initial_cohort = super::cohort_gate::for_listener(&listener);
    let accept = {
        let ports = internal_ports.clone();
        let world = Arc::clone(&world);
        let sink = IncomingSink::Unbounded(tx);
        let heads = Arc::clone(&heads);
        let connections = Arc::clone(&connections);
        std::thread::spawn(move || {
            accept_loop(listener, ports, world, sink, Some(heads), connections)
        })
    };
    #[cfg(test)]
    if let Some(gate) = &initial_cohort {
        gate.wait_for_initial_cohort();
    }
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
                    if trace_wave_enabled() {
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
            // Respect the selected wave policy without exceeding the admission
            // ceiling; the rank still forms its own cohort.
            let probe_width = wave_width.max(1).clamp(1, max_batch.max(1));
            let mut io = LiveWaveIo {
                rx: &rx,
                pending: pending.as_ref(),
                heads: heads.as_ref(),
            };
            let Some(wave) = collect_wave(&mut io, &mut deferred, probe_width, gather) else {
                break;
            };
            #[cfg(test)]
            if let Some(gate) = &initial_cohort {
                gate.close_collected_clients(&wave);
            }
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
        // every rank had failed (`wave 41 delivered 23 of 27 lanes`, #360 §4).
        // Keep the cause and fail the front so `main` exits non-zero. The
        // caller in `serve.rs` owns the one loud `[  FAIL  ] Serve.` line for
        // the returned error; each rank side logs its own `[  FAIL  ] Rank.`
        // line.
        if let Some(reason) = world.abort_reason() {
            // The accept loop served its bounded failed-health window and
            // returned; join it, then wake and join every parked worker so no
            // sink clone can hand over another lane during the drain. Only
            // then is `rx` complete and W43's retryable 503 the answer for
            // every queued lane (a bare FIN before this change).
            if let Some(handle) = accept.take() {
                let _ = handle.join();
            }
            connections.stop();
            let answered = drain_aborted_lanes(&mut deferred, &rx, &reason);
            serve_err!(
                "[  FAIL  ] World front.  world aborted: answered {answered} queued lane(s); \
                 dispatched lanes were ended by the world abort"
            );
            return Err(anyhow::anyhow!("world aborted: {reason}"));
        }
        Ok(())
    })
}

/// Cached check for `EMBER_TRACE_WAVE` so wave/cohort hot paths avoid
/// per-dispatch `getenv` + UTF-8 `String` allocation.
pub(super) fn trace_wave_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("EMBER_TRACE_WAVE").is_some())
}

#[cfg(test)]
thread_local! {
    /// One-shot observation of this collector registering a capacity waiter.
    pub(super) static BUDGET_PARKED: std::cell::Cell<Option<std::sync::mpsc::Sender<usize>>> =
        const { std::cell::Cell::new(None) };
}

/// Tracks continuous-admission in-flight lanes with an uncontended lock-free
/// fast path and immediate condition-variable wakeup when the collector waits
/// at `--max-queue`.
pub(super) struct InflightBudget {
    count: AtomicUsize,
    waiters: AtomicUsize,
    mu: std::sync::Mutex<()>,
    cv: std::sync::Condvar,
}

impl InflightBudget {
    pub(super) fn new() -> Self {
        Self {
            count: AtomicUsize::new(0),
            waiters: AtomicUsize::new(0),
            mu: std::sync::Mutex::new(()),
            cv: std::sync::Condvar::new(),
        }
    }

    pub(super) fn load(&self) -> usize {
        self.count.load(Ordering::SeqCst)
    }

    pub(super) fn count_ref(&self) -> &AtomicUsize {
        &self.count
    }

    pub(super) fn add(&self, lanes: usize) {
        self.count.fetch_add(lanes, Ordering::SeqCst);
    }

    pub(super) fn release(&self, lanes: usize) {
        self.count.fetch_sub(lanes, Ordering::SeqCst);
        if self.waiters.load(Ordering::SeqCst) > 0 {
            let _guard = self
                .mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.cv.notify_all();
        }
    }

    /// Park until `count < limit` or `timeout` elapses so SIGINT/abort checks
    /// stay bounded without a 1 ms polling sleep on normal slot release.
    pub(super) fn wait_below(&self, limit: usize, timeout: Duration) -> bool {
        if self.count.load(Ordering::SeqCst) < limit {
            return true;
        }
        let guard = self
            .mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.waiters.fetch_add(1, Ordering::SeqCst);
        if self.count.load(Ordering::SeqCst) < limit {
            self.waiters.fetch_sub(1, Ordering::SeqCst);
            return true;
        }
        #[cfg(test)]
        if let Some(parked) = BUDGET_PARKED.take() {
            let _ = parked.send(self.load());
        }
        let (_guard, _) = self
            .cv
            .wait_timeout(guard, timeout)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.waiters.fetch_sub(1, Ordering::SeqCst);
        self.count.load(Ordering::SeqCst) < limit
    }
}

/// Releases a cohort's in-flight lane count even when its dispatch thread
/// panics. The explicit decrement after `dispatch_wave_continuous` was skipped
/// on a panic, and the front then refused every later cohort once
/// `inflight >= max_queue`.
pub(super) struct InflightRelease<'a>(&'a InflightBudget, usize);

impl Drop for InflightRelease<'_> {
    fn drop(&mut self) {
        self.0.release(self.1);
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
/// answers 429 instead of buffering without bound. The cohort width is also
/// capped by the remaining in-flight lane budget, so the front never writes
/// more than `--max-queue` lanes to a rank at once.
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
    let heads = Arc::new(HeadArrivals::default());
    #[cfg(test)]
    let initial_cohort = super::cohort_gate::for_listener(&listener);
    let accept = {
        let ports = internal_ports.clone();
        let world = Arc::clone(&world);
        let sink = IncomingSink::Bounded(tx);
        let heads = Arc::clone(&heads);
        let connections = Arc::clone(&connections);
        // Announce incoming generation heads so the idle-server adaptive join
        // gather can bridge concurrent large-prompt body reads without adding
        // a fixed 2 ms hold to lone arrivals.
        std::thread::spawn(move || {
            accept_loop(listener, ports, world, sink, Some(heads), connections)
        })
    };
    #[cfg(test)]
    if let Some(gate) = &initial_cohort {
        gate.wait_for_initial_cohort();
    }
    let mut accept = Some(accept);
    let admission = world.admission();
    // Live lanes handed to a dispatch and not yet answered. The front's bound
    // is the rank job queue's bound: at most `--max-queue` outstanding lanes,
    // not an unbounded count of cohorts.
    let inflight = Arc::new(InflightBudget::new());
    // A continuous cohort is never collected for a decode time: it waits only
    // long enough to batch simultaneous arrivals. The benchmark's one-second
    // wave settle is an explicit *fixed* control arm and stays there.
    let join_gather = if settle.is_zero() {
        Duration::ZERO
    } else {
        settle.min(idle_gather())
    };
    #[cfg(test)]
    let fixed_join_gather = std::env::var_os("SIM4_REHEARSE_F1").is_some();
    #[cfg(not(test))]
    let fixed_join_gather = false;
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
            // Keep the number of lanes dispatched and not yet answered at or
            // below the rank's job-queue bound. The accept channel's bound is
            // not enough: the collector below drains it into a cohort as wide
            // as `width`, so testing only the pre-collect count admitted a
            // full cohort on top of a nearly full budget
            // (`max_queue - 1 + width`). The same budget caps one cohort when
            // `max_queue < width`.
            let active = inflight.load();
            let budget = max_queue.saturating_sub(active);
            if budget == 0 {
                inflight.wait_below(max_queue, Duration::from_millis(5));
                continue;
            }
            // The world is draining for a parked media/non-chat row, so the
            // ranks adopt no join cohort: every rank reports the park and the
            // boundary offers no free lanes until the row has run. Forming a
            // cohort now would only park it behind that drain, so hold the
            // collector. The accept channel's bound is the client-side
            // backpressure; no cohort is announced into a stalled wave.
            if admission.drain_waiting() {
                admission.wait_drain_clear(Duration::from_millis(5));
                continue;
            }
            let mut io = LiveWaveIo {
                rx: &rx,
                pending: &inflight.count,
                heads: heads.as_ref(),
            };
            // When lanes are already active on the GPU, holding a newly arrived
            // joiner for 2 ms only delays its loopback fan-out and risks
            // missing the current decode boundary. Dispatch already-queued
            // arrivals immediately; when the server is idle, use an adaptive
            // quiet gap (700 us, capped at `join_gather`) so simultaneous
            // bursts still coalesce while lone turns avoid a fixed 2 ms sleep.
            let (gather_cap, quiet_gap) = if active > 0 && !fixed_join_gather {
                (Duration::ZERO, None)
            } else if fixed_join_gather {
                (join_gather, None)
            } else {
                (join_gather, Some(WAVE_QUIET_GAP.min(join_gather)))
            };
            let Some(mut wave) = collect_join_wave(
                &mut io,
                &mut deferred,
                width.min(budget),
                quiet_gap,
                gather_cap,
            ) else {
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
                    // The cohort never reached a rank: its lanes are queued at
                    // the front, so the abort answers each typed instead of
                    // dropping them (W43).
                    publish_queued_abort(&mut wave, &reason);
                    exit_error = Some(anyhow::anyhow!(reason));
                    break;
                }
            };
            #[cfg(test)]
            if let Some(gate) = &initial_cohort {
                gate.close_collected_clients(&wave);
            }
            let lane_count = wave.len();
            inflight.add(lane_count);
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
                if trace_wave_enabled() {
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
                    let handle = dispatches.swap_remove(index);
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
        if let Some(reason) = world.abort_reason() {
            // A non-shutdown world abort: the accept loop is serving its
            // bounded failed-health window and every dispatch has joined.
            // Wait for that window, wake and join the parked workers (so no
            // sink clone survives), then answer every lane that never reached
            // a cohort with W43's retryable 503 in its own envelope.
            if let Some(handle) = accept.take() {
                let _ = handle.join();
            }
            connections.stop();
            let answered = drain_aborted_lanes(&mut deferred, &rx, &reason);
            serve_err!(
                "[  FAIL  ] World front.  world aborted: answered {answered} queued join lane(s); \
                 dispatched lanes were ended by the world abort"
            );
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
pub(super) fn front_hold(
    heads: impl IntoIterator<Item = Instant>,
    dispatch_at: Instant,
) -> Option<FrontHold> {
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
    if trace_wave_enabled() {
        serve_err!(
            "[ front ] wave {wave_id} lanes {lanes} mode {kind} oldest_hold_us {} \
             newest_hold_us {}",
            hold.oldest_us,
            hold.newest_us
        );
    }
}

/// Take the next continuous cohort: a first arrival, every same-route request
/// already queued, and at most `gather` for companions. When `quiet_gap` is
/// `Some(gap)`, an idle-server cohort closes once `gap` elapses since the last
/// announced head (capped at `gather`) instead of unconditionally sleeping the
/// full `gather`. Unlike the wave collector this never waits for a busy GPU to
/// finish; when lanes are already active the caller passes `gather = ZERO` so
/// joiners reach the ranks immediately.
pub(super) fn collect_join_wave<I: WaveIo>(
    io: &mut I,
    deferred: &mut std::collections::VecDeque<Incoming>,
    width: usize,
    quiet_gap: Option<Duration>,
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
        match quiet_gap {
            Some(gap) => {
                gather_following_arrivals(io, deferred, &mut wave, width, &path, gap, gather);
            }
            None => {
                let deadline = io.now() + gather;
                wait_companions(io, deferred, &mut wave, width, &path, deadline);
            }
        }
    }
    Some(wave)
}

/// The accept loop's sink. `wave` mode keeps the unbounded channel exactly as
/// before; TP4 `continuous` mode uses a bounded channel; DP-EP `continuous`
/// mode uses [`super::dp_ep_queue::DpEpAdmissionSender`] for contested
/// warm-continuation prioritization and dead-client pruning under saturation.
#[derive(Clone)]
pub(super) enum IncomingSink {
    Unbounded(std::sync::mpsc::Sender<Incoming>),
    Bounded(std::sync::mpsc::SyncSender<Incoming>),
    DpEp(super::dp_ep_queue::DpEpAdmissionSender),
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
            Self::DpEp(tx) => tx.try_push(item),
        }
    }
}

/// The client end a wave lane publishes to.
///
/// Production holds the accepted socket. The collector tests use a sink so a
/// deterministic timeline needs no real TCP pair; no production allocation is
/// added by the test-only variant.
pub(super) enum ClientStream {
    Tcp(
        TcpStream,
        super::client_capture::WireBytes,
        #[cfg(target_os = "linux")] Option<super::keep_alive::KeepAliveRecycler>,
    ),
    #[cfg(target_os = "linux")]
    Recycled,
    #[cfg(test)]
    Sink(TestSink),
}

impl ClientStream {
    /// A production client socket. `capture` is set only when this request's
    /// public body and reply are journaled; a disabled capture writes one bool
    /// and allocates no buffer.
    #[cfg_attr(target_os = "linux", allow(dead_code))]
    pub(super) fn tcp(stream: TcpStream, capture: bool) -> Self {
        Self::Tcp(
            stream,
            super::client_capture::WireBytes::new(capture),
            #[cfg(target_os = "linux")]
            None,
        )
    }

    #[cfg(target_os = "linux")]
    pub(super) fn tcp_reusable(
        stream: TcpStream,
        capture: bool,
        recycler: Option<super::keep_alive::KeepAliveRecycler>,
    ) -> Self {
        Self::Tcp(
            stream,
            super::client_capture::WireBytes::new(capture),
            recycler,
        )
    }

    #[cfg(target_os = "linux")]
    pub(super) fn wants_keep_alive(&self) -> bool {
        matches!(self, Self::Tcp(_, _, Some(_)))
    }

    #[cfg(target_os = "linux")]
    pub(super) fn record_capture(&mut self, buf: &[u8]) {
        if let Self::Tcp(_, capture, _) = self {
            capture.written(buf, buf.len());
        }
    }

    #[cfg(target_os = "linux")]
    pub(super) fn write_nonblocking_wire_only(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::Tcp(stream, capture, _) => {
                use std::os::fd::AsRawFd;
                let flags = libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL;
                // SAFETY: `stream` is an open socket fd and `buf` is valid for `buf.len()` bytes.
                let n = unsafe {
                    libc::send(
                        stream.as_raw_fd(),
                        buf.as_ptr().cast::<libc::c_void>(),
                        buf.len(),
                        flags,
                    )
                };
                if n >= 0 {
                    Ok(n as usize)
                } else {
                    let error = std::io::Error::last_os_error();
                    if !matches!(
                        error.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
                    ) {
                        capture.failed();
                    }
                    Err(error)
                }
            }
            Self::Recycled => Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "client stream already recycled",
            )),
            #[cfg(test)]
            Self::Sink(sink) => sink.write(buf),
        }
    }

    #[cfg(target_os = "linux")]
    pub(super) fn write_all_wire_only(&mut self, buf: &[u8]) -> std::io::Result<()> {
        match self {
            Self::Tcp(stream, capture, _) => match stream.write_all(buf) {
                Ok(()) => Ok(()),
                Err(error) => {
                    capture.failed();
                    Err(error)
                }
            },
            Self::Recycled => Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "client stream already recycled",
            )),
            #[cfg(test)]
            Self::Sink(sink) => sink.write_all(buf),
        }
    }

    #[cfg(target_os = "linux")]
    pub(super) fn take_keep_alive_recycle(
        &mut self,
    ) -> Option<(TcpStream, super::keep_alive::KeepAliveRecycler)> {
        if !matches!(self, Self::Tcp(_, _, Some(_))) {
            return None;
        }
        match std::mem::replace(self, Self::Recycled) {
            Self::Tcp(stream, _, Some(recycler)) => Some((stream, recycler)),
            other => {
                *self = other;
                None
            }
        }
    }

    /// The bytes this client received, and whether a write failed. Empty for
    /// the test sink.
    pub(super) fn take_captured(&mut self) -> (Vec<u8>, bool) {
        match self {
            Self::Tcp(_, capture, ..) => capture.take(),
            #[cfg(target_os = "linux")]
            Self::Recycled => (Vec::new(), false),
            #[cfg(test)]
            Self::Sink(_) => (Vec::new(), false),
        }
    }

    /// A dup of the client socket for the cancellation watcher. `None` for the
    /// test sink.
    pub(super) fn try_clone_tcp(&self) -> Option<TcpStream> {
        match self {
            Self::Tcp(stream, ..) => stream.try_clone().ok(),
            #[cfg(target_os = "linux")]
            Self::Recycled => None,
            #[cfg(test)]
            Self::Sink(_) => None,
        }
    }

    /// Raw socket descriptor for `poll(2)` disconnect watching while relaying
    /// a rank response. `None` for the test sink.
    #[cfg(unix)]
    pub(super) fn raw_tcp_fd(&self) -> Option<std::os::fd::RawFd> {
        match self {
            Self::Tcp(stream, ..) => Some(std::os::fd::AsRawFd::as_raw_fd(stream)),
            #[cfg(target_os = "linux")]
            Self::Recycled => None,
            #[cfg(test)]
            Self::Sink(_) => None,
        }
    }

    /// Whether the client TCP socket has already closed or reset. Always
    /// `false` for the in-memory test sink (whose cancellation is observed on
    /// write).
    pub(super) fn peer_closed(&self) -> bool {
        match self {
            Self::Tcp(stream, ..) => super::wave::peer_closed(stream),
            #[cfg(target_os = "linux")]
            Self::Recycled => true,
            #[cfg(test)]
            Self::Sink(_) => false,
        }
    }

    /// Bound slow/stalled client socket writes so one stalled reader cannot pin
    /// a relay thread or its DP-EP lane lease indefinitely.
    pub(super) fn set_write_timeout(&self, timeout: Option<Duration>) {
        match self {
            Self::Tcp(stream, ..) => {
                let _ = stream.set_write_timeout(timeout);
            }
            #[cfg(target_os = "linux")]
            Self::Recycled => {}
            #[cfg(test)]
            Self::Sink(_) => {}
        }
    }

    /// Non-blocking write that preserves socket blocking flags (`MSG_DONTWAIT |
    /// MSG_NOSIGNAL` on Unix) and accounts for accepted bytes in `WireBytes`.
    /// `WouldBlock` and `Interrupted` are NOT marked as capture failures.
    pub(super) fn write_nonblocking(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::Tcp(stream, capture, ..) => {
                #[cfg(unix)]
                {
                    use std::os::fd::AsRawFd;
                    #[cfg(target_os = "linux")]
                    let flags = libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL;
                    #[cfg(not(target_os = "linux"))]
                    let flags = libc::MSG_DONTWAIT;
                    // SAFETY: `stream` is an open socket fd and `buf` is valid for `buf.len()` bytes.
                    let n = unsafe {
                        libc::send(
                            stream.as_raw_fd(),
                            buf.as_ptr().cast::<libc::c_void>(),
                            buf.len(),
                            flags,
                        )
                    };
                    if n >= 0 {
                        let written = n as usize;
                        capture.written(buf, written);
                        Ok(written)
                    } else {
                        let error = std::io::Error::last_os_error();
                        if !matches!(
                            error.kind(),
                            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
                        ) {
                            capture.failed();
                        }
                        Err(error)
                    }
                }
                #[cfg(not(unix))]
                {
                    match stream.write(buf) {
                        Ok(n) => {
                            capture.written(buf, n);
                            Ok(n)
                        }
                        Err(error) => {
                            if !matches!(
                                error.kind(),
                                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
                            ) {
                                capture.failed();
                            }
                            Err(error)
                        }
                    }
                }
            }
            #[cfg(target_os = "linux")]
            Self::Recycled => Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "client stream already recycled",
            )),
            #[cfg(test)]
            Self::Sink(sink) => sink.write(buf),
        }
    }

    /// Record a write/stall failure in the capture buffer (for timeout or zero-byte writes).
    pub(super) fn mark_capture_failed(&mut self) {
        match self {
            Self::Tcp(_, capture, ..) => capture.failed(),
            #[cfg(target_os = "linux")]
            Self::Recycled => {}
            #[cfg(test)]
            Self::Sink(_) => {}
        }
    }

    /// Finish this lane's client at its own commit: the write side closes so a
    /// streaming client's reader reaches EOF now, not when the cohort's slowest
    /// lane finishes. The read side is untouched.
    pub(super) fn shutdown_write(&mut self) {
        match self {
            Self::Tcp(stream, ..) => {
                let _ = stream.shutdown(std::net::Shutdown::Write);
            }
            #[cfg(target_os = "linux")]
            Self::Recycled => {}
            #[cfg(test)]
            Self::Sink(_) => {}
        }
    }
}

impl Write for ClientStream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::Tcp(stream, capture, ..) => match stream.write(buf) {
                Ok(n) => {
                    capture.written(buf, n);
                    Ok(n)
                }
                Err(error) => {
                    capture.failed();
                    Err(error)
                }
            },
            #[cfg(target_os = "linux")]
            Self::Recycled => Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "client stream already recycled",
            )),
            #[cfg(test)]
            Self::Sink(sink) => sink.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Tcp(stream, capture, ..) => match stream.flush() {
                Ok(()) => Ok(()),
                Err(error) => {
                    capture.failed();
                    Err(error)
                }
            },
            #[cfg(target_os = "linux")]
            Self::Recycled => Ok(()),
            #[cfg(test)]
            Self::Sink(sink) => sink.flush(),
        }
    }
}

/// One client request that is ready to join a wave.
/// Whether the boot self-test currently owns the generation surface. Its
/// warm-up requests are internal traffic and must not enter the cell journal.
fn self_test_window(world: &RankWorld) -> bool {
    crate::serve::self_test::window_active(world.self_test().map(AsRef::as_ref))
}

pub(super) struct Incoming {
    pub(super) stream: ClientStream,
    pub(super) request: Request,
    /// When the front saw this request's head (its complete header block),
    /// not when its body finished. The adaptive gather's quiet gap is measured
    /// between these instants, so a cohort of 160k-token prompts whose bodies
    /// complete at spread times still forms one cohort.
    pub(super) head_at: Instant,
    /// This lane's count in the drain's in-flight total, from admission until
    /// the lane is answered and dropped (`serve/drain.rs`).
    pub(super) _lane: crate::serve::drain::Lane,
    /// The leader's public-wire journal, held for exactly this request's
    /// transport lifetime. `None` on a boot without a journal, during the
    /// boot self-test window, and in fixtures.
    pub(super) capture: Option<super::client_capture::IncomingCapture>,
}

impl Drop for Incoming {
    fn drop(&mut self) {
        let Some(capture) = self.capture.take() else {
            return;
        };
        let captured = self.stream.take_captured();
        self.write_capture(capture, captured);
    }
}

impl Incoming {
    pub(super) fn write_capture(
        &mut self,
        capture: super::client_capture::IncomingCapture,
        captured: (Vec<u8>, bool),
    ) {
        super::client_capture::finish(
            &capture.journal,
            &capture.capture_id,
            &mut self.request,
            capture.rewritten,
            capture.request_id.as_deref(),
            capture.lane_id.as_deref(),
            capture.stamp.as_deref(),
            capture.authenticated,
            capture.end.unwrap_or("incomplete"),
            capture.complete,
            captured,
        );
    }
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
/// Upper bound on concurrent HTTP-accept reader worker threads in the world
/// proxy. Bounds thread count to O(1) across C1–C2048 cold arrival storms
/// instead of spawning one OS thread per accepted TCP connection (`#2008`).
pub(super) const MAX_ACCEPT_WORKERS: usize = 32;
pub(super) const CLIENT_READ_TIMEOUT: Duration = Duration::from_secs(60);

struct AcceptPoolState {
    queue: std::collections::VecDeque<Box<dyn FnOnce() + Send + 'static>>,
    spawned: usize,
    active: usize,
    next_worker_id: usize,
    stopped: bool,
    handles: Vec<std::thread::JoinHandle<()>>,
}

pub(super) struct AcceptPool {
    max_workers: usize,
    state: Mutex<AcceptPoolState>,
    wake: std::sync::Condvar,
}

impl AcceptPool {
    fn new(max_workers: usize) -> Arc<Self> {
        Arc::new(Self {
            max_workers: max_workers.max(1),
            state: Mutex::new(AcceptPoolState {
                queue: std::collections::VecDeque::new(),
                spawned: 0,
                active: 0,
                next_worker_id: 0,
                stopped: false,
                handles: Vec::new(),
            }),
            wake: std::sync::Condvar::new(),
        })
    }
}

struct ActiveWorkerGuard<'a>(&'a AcceptPool);

impl Drop for ActiveWorkerGuard<'_> {
    fn drop(&mut self) {
        let mut st = self
            .0
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.active = st.active.saturating_sub(1);
        if st.stopped && st.queue.is_empty() {
            self.0.wake.notify_all();
        }
    }
}

pub(super) struct AcceptedConnections {
    pub(super) next: AtomicU64,
    /// Duplicates of the accepted sockets, keyed by an accept id. A duplicate
    /// keeps the socket addressable after the worker's own fd is gone; the
    /// guard removes it when the worker returns.
    pub(super) open: Mutex<std::collections::HashMap<u64, TcpStream>>,
    pub(super) pool: Arc<AcceptPool>,
    #[cfg(target_os = "linux")]
    pub(super) reader: super::accept_mux::AcceptReader,
    /// A fixture may end its failed-health window when its prequeued probes
    /// are exhausted instead of racing the process clock.
    #[cfg(test)]
    pub(super) failed_window_queued_only: bool,
}

impl Default for AcceptedConnections {
    fn default() -> Self {
        Self {
            next: AtomicU64::new(0),
            open: Mutex::new(std::collections::HashMap::new()),
            pool: AcceptPool::new(MAX_ACCEPT_WORKERS),
            #[cfg(target_os = "linux")]
            reader: super::accept_mux::AcceptReader::default(),
            #[cfg(test)]
            failed_window_queued_only: false,
        }
    }
}

impl AcceptedConnections {
    #[cfg(test)]
    pub(super) fn with_max_workers(max_workers: usize) -> Self {
        Self {
            pool: AcceptPool::new(max_workers),
            ..Default::default()
        }
    }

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

    fn spawn_pool_worker(&self, st: &mut AcceptPoolState) -> std::io::Result<()> {
        let worker_id = st.next_worker_id;
        st.next_worker_id = st.next_worker_id.wrapping_add(1);
        let pool = Arc::clone(&self.pool);
        match std::thread::Builder::new()
            .name(format!("world-accept-{worker_id}"))
            .spawn(move || loop {
                let task = {
                    let mut st = pool
                        .state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    loop {
                        if let Some(task) = st.queue.pop_front() {
                            st.active += 1;
                            break Some(task);
                        }
                        if st.stopped {
                            st.spawned = st.spawned.saturating_sub(1);
                            break None;
                        }
                        st = pool
                            .wake
                            .wait(st)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                };
                let Some(task) = task else {
                    break;
                };
                let _active = ActiveWorkerGuard(&pool);
                task();
            }) {
            Ok(handle) => {
                st.spawned += 1;
                st.handles.push(handle);
                Ok(())
            }
            Err(err) => {
                serve_err!(
                    "[  warn  ] World front accept: failed to spawn worker \
                     world-accept-{worker_id} (pool {}/{}): {err}",
                    st.spawned,
                    self.pool.max_workers
                );
                Err(err)
            }
        }
    }

    /// Submit a task to the bounded accept worker pool. Returns `Err(worker)`
    /// without enqueueing if no worker thread exists and creating the first
    /// worker thread fails (so callers on the accept loop can fail fast with
    /// `503` instead of blocking the accept loop or stealing another task).
    pub(super) fn try_spawn<F>(&self, worker: F) -> std::result::Result<(), F>
    where
        F: FnOnce() + Send + 'static,
    {
        let mut st = self
            .pool
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if st.stopped {
            return Err(worker);
        }
        if st.spawned == 0 && self.spawn_pool_worker(&mut st).is_err() {
            return Err(worker);
        }
        st.queue.push_back(Box::new(worker));
        let idle = st.spawned.saturating_sub(st.active);
        if st.queue.len() > idle && st.spawned < self.pool.max_workers {
            let _ = self.spawn_pool_worker(&mut st);
        }
        self.pool.wake.notify_one();
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn spawn(&self, worker: impl FnOnce() + Send + 'static) {
        if let Err(worker) = self.try_spawn(worker) {
            worker();
        }
    }

    /// Test seam: `(spawned, active)` pool + accept-reader counts.
    #[cfg(test)]
    pub(super) fn worker_counts(&self) -> (usize, usize) {
        let st = self
            .pool
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (mut spawned, mut active) = (st.spawned, st.active);
        drop(st);
        #[cfg(target_os = "linux")]
        {
            let (rs, ra) = self.reader.counts();
            spawned += rs;
            active += ra;
        }
        (spawned, active)
    }

    /// Unblock every parked worker, drain queued tasks, then join all pool threads.
    ///
    /// Called after the accept loop returned, so no worker can be spawned
    /// concurrently. Waking reads with `SHUT_RD` is what makes the drain
    /// exhaustive: every worker either handed its lane to the sink or answered
    /// its own socket, and no sink clone survives this call.
    pub(super) fn stop(&self) {
        #[cfg(target_os = "linux")]
        self.reader.stop();
        {
            let open = self
                .open
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for stream in open.values() {
                let _ = stream.shutdown(std::net::Shutdown::Read);
            }
        }
        let handles: Vec<_> = {
            let mut st = self
                .pool
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.stopped = true;
            self.pool.wake.notify_all();
            std::mem::take(&mut st.handles)
        };
        for worker in handles {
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

/// One failed-window connection's read/write bound.
///
/// The probe's header block arrives in one loopback round trip; this is short
/// enough that a parked silent connection cannot hold the window much past its
/// deadline, and short enough that a SIGINT during the window is observed well
/// inside the stop bound. A write that cannot make progress for the same bound
/// is dropped: the process is exiting, and the failed answer is best-effort
/// once the client stops reading.
pub(super) const FAILED_HEALTH_IO: Duration = Duration::from_millis(250);

/// Answer requests for the bounded window after a non-shutdown world abort.
///
/// The ranks' fronts are already returning, so this listener is the only
/// server left: a probe that connects here must read the failure once instead
/// of a refused connect. `GET /health` gets the [`health::failed_health`]
/// `503` (`"state":"failed"`, the abort reason and wave); `HEAD /health` the
/// same headers without a body. Every other request gets the same typed
/// `503 Retry-After: 1 rank_world_aborted` a dispatched lane would get, and is
/// never read further or forwarded.
///
/// The window ends at `deadline` or at the first SIGINT. Each connection is
/// answered synchronously with [`FAILED_HEALTH_IO`], so a stalled client adds
/// at most that bound and cannot extend the window without end.
fn serve_failed_window(
    listener: &TcpListener,
    world: &RankWorld,
    deadline: Instant,
    #[cfg(test)] queued_only: bool,
) {
    while !crate::serve::shutdown::requested() {
        let now = Instant::now();
        #[cfg(test)]
        let deadline = if queued_only {
            now + FAILED_HEALTH_IO
        } else {
            deadline
        };
        if now >= deadline {
            break;
        }
        let remaining = deadline - now;
        if let Err(e) = wait_readable(listener, remaining.min(SHUTDOWN_POLL)) {
            serve_err!("[  warn  ] World front accept: failed-window poll: {e}");
            std::thread::sleep(ACCEPT_ERROR_BACKOFF.min(remaining));
            continue;
        }
        let mut stream = match listener.accept() {
            Ok((stream, _)) => stream,
            #[cfg(test)]
            Err(e) if queued_only && e.kind() == std::io::ErrorKind::WouldBlock => break,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => continue,
            Err(e) => {
                serve_err!("[  warn  ] World front accept: failed-window accept: {e}");
                std::thread::sleep(ACCEPT_ERROR_BACKOFF.min(remaining));
                continue;
            }
        };
        // The listener is nonblocking; the accepted stream is blocking on
        // Linux, but do not rely on accept's flag inheritance here.
        let _ = stream.set_nonblocking(false);
        let bound = remaining
            .min(FAILED_HEALTH_IO)
            .max(Duration::from_millis(1));
        let _ = stream.set_read_timeout(Some(bound));
        let _ = stream.set_write_timeout(Some(bound));
        let Ok(head) = read_client_head(&mut stream) else {
            continue;
        };
        let route = head
            .request
            .path
            .split('?')
            .next()
            .unwrap_or(&head.request.path);
        let reason = world
            .abort_reason()
            .unwrap_or_else(|| "the world aborted".to_string());
        if let Some(raw) = (route == "/health")
            .then(|| {
                health::failed_reply(
                    &head.request.method,
                    &reason,
                    world.abort_wave(),
                    world.drain().active_requests(),
                    world.drain().oldest_request_age_ms(),
                    world.self_test().map(|state| state.as_ref()),
                )
            })
            .flatten()
        {
            let _ = stream.write_all(&raw);
            let _ = stream.flush();
        } else {
            // Every other request in the window, including a non-GET `/health`,
            // is the retryable world-abort answer.
            write_abort_json_error(&mut stream, "rank_world_aborted", &reason);
        }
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
    connections: Arc<AcceptedConnections>,
) {
    // A world abort must not leave this thread blocked in `accept` after every
    // rank front has returned: the process would never join. The listener is
    // non-blocking and the loop parks in `poll(2)` for at most SHUTDOWN_POLL,
    // so an arrival wakes `accept` at once and the abort/SIGINT check still
    // runs at least every SHUTDOWN_POLL on an idle front.
    if listener.set_nonblocking(true).is_err() {
        serve_err!("[  warn  ] World front accept: cannot set nonblocking");
        return;
    }
    #[cfg(test)]
    let initial_cohort = super::cohort_gate::for_listener(&listener);
    loop {
        if crate::serve::shutdown::requested() {
            break;
        }
        if world.abort_reason().is_some() {
            // A world abort is not a SIGINT: keep the listener answerable for
            // one bounded window so the fleet reads `"state":"failed"` with
            // the reason instead of a refused connect. A SIGINT during the
            // window ends it early; the shutdown backlog below then answers
            // any connection that completed its handshake meanwhile. After a
            // plain abort the `!shutdown` guard below just returns.
            serve_failed_window(
                &listener,
                &world,
                Instant::now() + health::FAILED_HEALTH_HOLD,
                #[cfg(test)]
                connections.failed_window_queued_only,
            );
            break;
        }
        let stream = match accept_or_park(&listener, wait_readable) {
            Ok(Some(stream)) => stream,
            Ok(None) => continue,
            Err(e) => {
                // A failed accept (EMFILE, ENOBUFS) leaves the connection in
                // the backlog, so the listener stays readable: back off
                // instead of spinning on it.
                serve_err!("[  warn  ] World front accept: {e}");
                std::thread::sleep(ACCEPT_ERROR_BACKOFF);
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
        #[cfg(test)]
        let initial_cohort = initial_cohort.clone();
        #[cfg(target_os = "linux")]
        {
            let job = super::accept_mux::AcceptHttpJob {
                stream,
                ports,
                world,
                sink,
                heads,
                guard,
                connections: Arc::clone(&connections),
                reused: false,
                initial_bytes: Vec::new(),
                #[cfg(test)]
                initial_cohort,
            };
            if let Err(mut job) = connections.reader.submit(job) {
                let _ = job.stream.set_nonblocking(false);
                let _ = job.stream.set_write_timeout(Some(FAILED_HEALTH_IO));
                write_json_error(
                    &mut job.stream,
                    503,
                    "service_unavailable",
                    "world front accept reader unavailable; retry shortly",
                );
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let connections_for_worker = Arc::clone(&connections);
            let mut stream = stream;
            let _ = stream.set_nodelay(true);
            let _ = stream.set_read_timeout(Some(CLIENT_READ_TIMEOUT));
            let _ = stream.set_write_timeout(Some(STREAM_WRITE_TIMEOUT));
            let fallback_stream = stream.try_clone().ok();
            let task = move || {
                let _guard = guard;
                let mut stream = stream;
                let head = match read_client_head(&mut stream) {
                    Ok(head) => head,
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
                        if let Some(reason) = world.abort_reason() {
                            write_abort_json_error(&mut stream, "rank_world_aborted", &reason);
                            return;
                        }
                        let (code, kind) = read_failure_status(&e);
                        write_json_error(&mut stream, code, kind, &e.to_string());
                        return;
                    }
                };
                let announced = heads
                    .as_ref()
                    .and_then(|heads| heads.announce(head.request.is_generation()));
                let lane_protocol = crate::protocols::WireProtocol::from_path(&head.request.path);
                let (request, head_at) = match read_client_body(&mut stream, head) {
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
                        if let Some(reason) = world.abort_reason() {
                            write_lane_abort_error(
                                &mut stream,
                                lane_protocol,
                                "rank_world_aborted",
                                &reason,
                            );
                            return;
                        }
                        let (code, kind) = read_failure_status(&e);
                        write_json_error(&mut stream, code, kind, &e.to_string());
                        return;
                    }
                };
                finish_accepted_request(
                    stream,
                    request,
                    head_at,
                    false,
                    Vec::new(),
                    announced,
                    None,
                    ports,
                    world,
                    sink,
                    heads,
                    &connections_for_worker,
                    #[cfg(test)]
                    initial_cohort,
                );
            };
            if connections.try_spawn(task).is_err() {
                if let Some(mut s) = fallback_stream {
                    let _ = s.set_write_timeout(Some(FAILED_HEALTH_IO));
                    write_json_error(
                        &mut s,
                        503,
                        "service_unavailable",
                        "world front accept workers unavailable; retry shortly",
                    );
                }
            }
        }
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

/// Route a completely read HTTP request after head + body parsing.
///
/// Generation requests are handed straight to `sink` (non-blocking) with their
/// `announced` guard released immediately afterward. Non-generation routes
/// (`/health`, `/metrics`, `/internal/*`) are dispatched onto `connections`'s
/// bounded `AcceptPool` on Linux so blocking rank loopback RPCs never stall the
/// single `world-accept-io` epoll reader thread.
#[allow(clippy::too_many_arguments)]
pub(super) fn finish_accepted_request<A>(
    mut stream: TcpStream,
    mut request: Request,
    head_at: Instant,
    keep_alive: bool,
    initial_bytes: Vec<u8>,
    announced: Option<A>,
    guard: Option<ConnectionGuard>,
    ports: Vec<u16>,
    world: Arc<RankWorld>,
    sink: IncomingSink,
    heads: Option<Arc<HeadArrivals>>,
    connections: &Arc<AcceptedConnections>,
    #[cfg(test)] initial_cohort: Option<Arc<super::cohort_gate::CohortGate>>,
) {
    #[cfg(not(target_os = "linux"))]
    let _ = (&keep_alive, &initial_bytes, &heads);
    // Wave membership is the front's to mint. A client header with the
    // same name must never reach a rank: it could make that rank hold a
    // phantom wave or abort the world at the gate.
    request.headers.retain(|(name, _)| {
        !name.eq_ignore_ascii_case(WAVE_ID_HEADER)
            && !name.eq_ignore_ascii_case(WAVE_LANE_HEADER)
            && !name.eq_ignore_ascii_case(WAVE_LANES_HEADER)
            && !name.eq_ignore_ascii_case(STAMP_HEADER)
            && !name.eq_ignore_ascii_case(crate::serve::dp_ep_wave::DP_EP_JOIN_HEADER)
            && !name.eq_ignore_ascii_case(
                crate::rank_group::continuation_clock::CONTINUATION_CLOCK_HEADER,
            )
            && !name.eq_ignore_ascii_case(crate::serve::continuations::dispatch::READ_HEADER)
    });
    // The drain gate (`serve/drain.rs`) is the world front's: the rank
    // fronts behind it never refuse a lane this front admitted.
    let drain = world.drain();
    let route = request.path.split('?').next().unwrap_or(&request.path);
    if route == crate::serve::drain::ADMIN_PATH {
        let authorization = request
            .headers
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case("authorization"))
            .map(|(_, value)| value.as_str());
        let answer = drain.admin(&request.method, authorization);
        let _ = stream.set_write_timeout(Some(FAILED_HEALTH_IO));
        let _ = stream.write_all(crate::serve::drain::http_response(&answer, "").as_bytes());
        let _ = stream.flush();
        drop(announced);
        drop(guard);
        return;
    }
    if route == "/health" && crate::serve::shutdown::requested() {
        // Answered here: a stopping world must not forward a probe to
        // ranks that are finishing their last lanes. A draining world
        // still relays it, so the 503 keeps the ranks' merged fields.
        let answer = drain.health(false, String::new);
        let _ = stream.set_write_timeout(Some(FAILED_HEALTH_IO));
        let _ = stream.write_all(crate::serve::drain::http_response(&answer, "").as_bytes());
        let _ = stream.flush();
        drop(announced);
        drop(guard);
        return;
    }
    if drain.refuses(&request.path) {
        let protocol = crate::protocols::WireProtocol::from_path(route);
        let refusal = crate::serve::drain::refusal_response(drain, protocol, "");
        let _ = stream.set_write_timeout(Some(FAILED_HEALTH_IO));
        let _ = stream.write_all(refusal.as_bytes());
        let _ = stream.flush();
        drop(announced);
        drop(guard);
        return;
    }
    // The boot self-test's gate: while the window is open, a
    // generation request without the driver's nonce is refused here,
    // before any rank sees it. `/health` and `/metrics` are not
    // generation routes and pass.
    if let Some(refusal) = crate::serve::self_test::refusal_for_pairs(
        world.self_test().map(|state| state.as_ref()),
        &request.method,
        &request.path,
        &request.headers,
    ) {
        let _ = stream.set_write_timeout(Some(FAILED_HEALTH_IO));
        let _ = stream.write_all(refusal.as_bytes());
        let _ = stream.flush();
        drop(announced);
        drop(guard);
        return;
    }
    if !request.is_generation() {
        drop(announced);
        #[cfg(target_os = "linux")]
        {
            let fallback_stream = stream.try_clone().ok();
            let recycler = keep_alive.then(|| super::keep_alive::KeepAliveRecycler {
                ports: ports.clone(),
                world: Arc::clone(&world),
                sink,
                heads,
                connections: Arc::clone(connections),
                initial_bytes,
                #[cfg(test)]
                initial_cohort,
            });
            let task = move || {
                let mut stream = stream;
                let drain = world.drain();
                let lane = (!crate::serve::drain::exempt(&request.path)).then(|| drain.lane());
                let can_reuse = match handle_parsed_with_keep_alive(
                    &mut stream,
                    request,
                    &ports,
                    &world,
                    recycler.is_some(),
                ) {
                    Ok(reuse) => reuse,
                    Err(e) => {
                        serve_err!("[  warn  ] World front: {e}");
                        false
                    }
                };
                drop(lane);
                drop(guard);
                if can_reuse {
                    if let Some(recycler) = recycler {
                        let _ = recycler.recycle(stream);
                    }
                }
            };
            if connections.try_spawn(task).is_err() {
                if let Some(mut s) = fallback_stream {
                    let _ = s.set_write_timeout(Some(FAILED_HEALTH_IO));
                    write_json_error(
                        &mut s,
                        503,
                        "service_unavailable",
                        "world front accept workers unavailable; retry shortly",
                    );
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = connections;
            let _guard = guard;
            let _lane = (!crate::serve::drain::exempt(&request.path)).then(|| drain.lane());
            if let Err(e) = handle_parsed(&mut stream, request, &ports, &world) {
                serve_err!("[  warn  ] World front: {e}");
            }
        }
        return;
    }
    // Both admission modes share the same seam: the request enters the
    // cohort queue exactly as the client sent it. The dispatcher relays
    // a chat-completion or Anthropic Messages lane's SSE frames live and
    // withholds only its commit block until every rank agrees; a
    // streamed Responses or NDJSON body is buffered there.
    //
    // The self-test's own warm-up traffic is not client work. It is
    // gated before this seam, and its window would otherwise put the
    // driver's prompts in the same private journal as the cells'.
    let capture = (!self_test_window(&world))
        .then(|| world.request_journal())
        .flatten()
        .map(|journal| {
            let authenticated = super::client_capture::authenticated(&world, &request);
            super::client_capture::IncomingCapture::new(journal, authenticated, &request.path)
        });
    #[cfg(target_os = "linux")]
    let client_stream = {
        let recycler = (keep_alive && world.parallelism().is_dp_ep()).then(|| {
            super::keep_alive::KeepAliveRecycler {
                ports: ports.clone(),
                world: Arc::clone(&world),
                sink: sink.clone(),
                heads: heads.clone(),
                connections: Arc::clone(connections),
                initial_bytes,
                #[cfg(test)]
                initial_cohort: initial_cohort.clone(),
            }
        });
        ClientStream::tcp_reusable(stream, capture.is_some(), recycler)
    };
    #[cfg(not(target_os = "linux"))]
    let client_stream = ClientStream::tcp(stream, capture.is_some());
    if world.parallelism().is_dp_ep() {
        super::wire::enrich_continuation_routing(&mut request, &world);
    }
    let sent = sink.send(Incoming {
        stream: client_stream,
        request,
        head_at,
        _lane: drain.lane(),
        capture,
    });
    #[cfg(test)]
    if sent.is_ok() {
        if let Some(gate) = initial_cohort {
            gate.queued();
        }
    }
    // The announcement bridges only the body read: retire it after the
    // handoff so a queued lane is never counted as still on its way.
    drop(announced);
    drop(guard);
    if let Err(mut item) = sent {
        // The continuous front's queue bound is full, or the front is
        // stopping. A shutdown is one typed refusal; a world abort
        // that closed the collector's channel is W43's retryable abort
        // in the lane's envelope; a live front answers 429 instead of
        // growing the accept-side queue.
        let shutdown = crate::serve::shutdown::requested();
        let aborted = world.abort_reason();
        let protocol = crate::protocols::WireProtocol::from_path(&item.request.path);
        item.stream.set_write_timeout(Some(FAILED_HEALTH_IO));
        match &mut item.stream {
            ClientStream::Tcp(stream, ..) if shutdown => {
                write_json_error(
                    stream,
                    503,
                    crate::serve::shutdown::CODE,
                    crate::serve::shutdown::MESSAGE,
                );
                super::client_capture::mark(&mut item, "shutdown", false);
            }
            ClientStream::Tcp(stream, ..) if aborted.is_some() => {
                write_lane_abort_error(
                    stream,
                    protocol,
                    "rank_world_aborted",
                    aborted.as_deref().unwrap_or("the world aborted"),
                );
                super::client_capture::mark(&mut item, "world_abort", false);
            }
            ClientStream::Tcp(stream, ..) => {
                write_json_error(
                    stream,
                    429,
                    "queue_full",
                    "the world front's admission queue is full; retry after \
                     in-flight requests finish",
                );
                super::client_capture::mark(&mut item, "queue_full", false);
            }
            #[cfg(target_os = "linux")]
            ClientStream::Recycled => {}
            #[cfg(test)]
            ClientStream::Sink(_) => {}
        }
    }
}

/// An empty backlog parks on the listener, then yields to the abort check
/// before accepting again. A ready connection does not park.
pub(super) fn accept_or_park(
    listener: &TcpListener,
    park: impl FnOnce(&TcpListener, Duration) -> std::io::Result<bool>,
) -> std::io::Result<Option<TcpStream>> {
    match listener.accept() {
        Ok((stream, _)) => Ok(Some(stream)),
        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
            park(listener, SHUTDOWN_POLL)?;
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

/// Park until `listener` has a pending connection or `timeout` passes. A
/// signal interruption returns early like a timeout; the caller re-checks its
/// stop condition and retries `accept` either way.
pub(super) fn wait_readable(listener: &TcpListener, timeout: Duration) -> std::io::Result<bool> {
    use std::os::fd::AsRawFd;
    let mut fd = libc::pollfd {
        fd: listener.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    let millis = timeout.as_millis().min(libc::c_int::MAX as u128) as libc::c_int;
    // SAFETY: `fd` is one initialized `pollfd` on this stack frame and the
    // count passed is 1, so `poll` reads and writes only that entry and keeps
    // no pointer after it returns.
    let ready = unsafe { libc::poll(&mut fd, 1, millis) };
    if ready < 0 {
        let error = std::io::Error::last_os_error();
        if error.kind() != std::io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
    Ok(ready > 0 && fd.revents & libc::POLLIN != 0)
}
