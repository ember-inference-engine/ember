//! Wave collection and dispatch: the cohort window, wave headers and stamps,
//! and the wave, continuous and stream dispatchers.

use super::*;
/// What one collector receive attempt produced.
pub(super) enum WaveWake {
    Item(Incoming),
    Timeout,
    Disconnected,
}

/// The collector's clock, queue and busy source. Production reads the real
/// mpsc receiver and the pending counter; the tests drive a deterministic
/// timeline, so the gather policy is pinned without wall-clock sleeps.
pub(super) trait WaveIo {
    fn now(&self) -> Instant;
    fn busy(&self) -> bool;
    /// Heads the accept seam has parsed and not yet queued: a request whose
    /// body is still arriving. The adaptive gather treats one as an arrival
    /// that is on its way.
    fn pending_heads(&self) -> usize;
    fn try_recv(&mut self) -> Option<Incoming>;
    fn recv(&mut self) -> WaveWake;
    fn recv_until(&mut self, deadline: Instant) -> WaveWake;
    fn sleep_until(&mut self, deadline: Instant);
}

/// The production seam: a blocking mpsc receive, the process-wide pending
/// wave count and the accept threads' head announcements.
pub(super) struct LiveWaveIo<'a> {
    pub(super) rx: &'a std::sync::mpsc::Receiver<Incoming>,
    pub(super) pending: &'a AtomicUsize,
    pub(super) heads: &'a HeadArrivals,
}

impl WaveIo for LiveWaveIo<'_> {
    fn now(&self) -> Instant {
        Instant::now()
    }

    fn busy(&self) -> bool {
        self.pending.load(Ordering::SeqCst) > 0
    }

    fn pending_heads(&self) -> usize {
        self.heads.outstanding()
    }

    fn try_recv(&mut self) -> Option<Incoming> {
        self.rx.try_recv().ok()
    }

    fn recv(&mut self) -> WaveWake {
        // A blocking `recv` cannot observe a flag. Poll, and report a stop as
        // the end of the front's input: every caller re-checks `requested()`
        // and takes the drain path. The accept workers are joined before the
        // drain, so a channel that is still connected here is either a worker
        // that will answer its own socket or a lane that is already queued.
        loop {
            if crate::serve::shutdown::requested() {
                return WaveWake::Disconnected;
            }
            match self.rx.recv_timeout(SHUTDOWN_POLL) {
                Ok(item) => return WaveWake::Item(item),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    return WaveWake::Disconnected;
                }
            }
        }
    }

    fn recv_until(&mut self, deadline: Instant) -> WaveWake {
        let now = Instant::now();
        if now >= deadline {
            return match self.rx.try_recv() {
                Ok(item) => WaveWake::Item(item),
                Err(std::sync::mpsc::TryRecvError::Empty) => WaveWake::Timeout,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => WaveWake::Disconnected,
            };
        }
        match self.rx.recv_timeout(deadline - now) {
            Ok(item) => WaveWake::Item(item),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => WaveWake::Timeout,
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => WaveWake::Disconnected,
        }
    }

    fn sleep_until(&mut self, deadline: Instant) {
        let now = Instant::now();
        if deadline > now {
            std::thread::sleep(deadline - now);
        }
    }
}

/// Take the next wave: up to `width` requests with the same path. A
/// request for another route is parked for the next wave, so a health check
/// cannot join (and unbalance) a generation wave.
///
/// `None` means the accept loop disconnected and every parked request has been
/// returned: the front is done.
///
/// `Adaptive` ([`GatherPolicy`]) follows the arrivals: after the first post it
/// keeps collecting while the gap since the last head is below `quiet_gap`, up
/// to `cap` from the first arrival. That holds whether or not a wave is in
/// flight: the window is the cohort rule, not a decode-time hold. A lone
/// request pays one quiet gap; a closed-loop burst is collected whole.
/// [`SettleMode::Fixed`] is the pre-adaptive control arm: like the old
/// collector, it cannot begin a wave until the previous dispatch has returned,
/// and then waits out `settle` from the first arrival, ignoring the gap and the
/// cap.
pub(super) fn collect_wave<I: WaveIo>(
    io: &mut I,
    deferred: &mut std::collections::VecDeque<Incoming>,
    width: usize,
    gather: GatherPolicy,
) -> Option<Vec<Incoming>> {
    if gather.mode == SettleMode::Fixed {
        // The base collector ran on the dispatch thread: it could not start
        // wave N+1 until wave N had returned. Starting the fixed settle while
        // N still decodes would overlap the old wait with the decode and make
        // the control arm dispatch early, so wait for the dispatcher first.
        while io.busy() {
            io.sleep_until(io.now() + BUSY_POLL);
        }
    }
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
    if wave.len() >= width || gather.settle.is_zero() {
        return Some(wave);
    }
    match gather.mode {
        SettleMode::Fixed => {
            let deadline = io.now() + gather.settle;
            wait_companions(io, deferred, &mut wave, width, &path, deadline);
        }
        SettleMode::Adaptive => {
            gather_following_arrivals(
                io,
                deferred,
                &mut wave,
                width,
                &path,
                gather.quiet_gap,
                gather.cap,
            );
        }
    }
    Some(wave)
}

/// Keep the cohort open while posts are still arriving.
///
/// The window is the gap between head arrivals: after each arrival the front
/// may wait `gap` for the next one, never past `cap` from the first arrival and
/// never past `width`. A head the accept threads have parsed but not yet queued
/// (`io.pending_heads()`) counts as an arrival on its way, so a cohort of
/// 160k-token prompts whose bodies complete at spread times still forms one
/// cohort: the heads arrived together, the bodies did not. A trickle whose
/// posts never leave a `gap` of silence is stopped by `cap`.
pub(super) fn gather_following_arrivals<I: WaveIo>(
    io: &mut I,
    deferred: &mut std::collections::VecDeque<Incoming>,
    wave: &mut Vec<Incoming>,
    width: usize,
    path: &str,
    gap: Duration,
    cap: Duration,
) {
    let cap_deadline = io.now() + cap;
    let mut quiet_deadline = wave
        .last()
        .expect("the cohort has its first arrival")
        .head_at
        + gap;
    loop {
        if wave.len() >= width {
            break;
        }
        let now = io.now();
        if now >= cap_deadline {
            break;
        }
        if now >= quiet_deadline && io.pending_heads() == 0 {
            break;
        }
        let wake = if now < quiet_deadline {
            quiet_deadline.min(cap_deadline)
        } else {
            // A head is on its way: bridge its body read, but never past the
            // cap. The poll only exists for a read that fails without a
            // handoff; a completed body wakes the receive directly.
            (now + BUSY_POLL).min(cap_deadline)
        };
        match io.recv_until(wake) {
            WaveWake::Item(item) if item.request.path == path => {
                // Body completion order is not head order: keep the latest head.
                quiet_deadline = quiet_deadline.max(item.head_at + gap);
                wave.push(item);
            }
            WaveWake::Item(item) => deferred.push_back(item),
            WaveWake::Timeout => {}
            WaveWake::Disconnected => break,
        }
    }
    // Whatever is already queued when the window closes belongs to the cohort.
    drain_ready(io, deferred, wave, width, path);
}

/// Single-pass FIFO drain of up to `width - wave.len()` deferred requests
/// matching `path`, preserving exact order of both `wave` and `deferred`.
fn drain_deferred_matching(
    deferred: &mut std::collections::VecDeque<Incoming>,
    wave: &mut Vec<Incoming>,
    width: usize,
    path: &str,
) {
    let need = width.saturating_sub(wave.len());
    if need == 0 || deferred.is_empty() {
        return;
    }
    let Some(first) = deferred.iter().position(|item| item.request.path == path) else {
        return;
    };
    if need == 1 {
        wave.push(deferred.remove(first).expect("position found"));
        return;
    }
    let tail = deferred.split_off(first);
    for item in tail {
        if wave.len() < width && item.request.path == path {
            wave.push(item);
        } else {
            deferred.push_back(item);
        }
    }
}

/// Move every already-queued request with `path` into `wave`, up to `width`.
/// Requests for other routes are parked in `deferred`.
pub(super) fn drain_ready<I: WaveIo>(
    io: &mut I,
    deferred: &mut std::collections::VecDeque<Incoming>,
    wave: &mut Vec<Incoming>,
    width: usize,
    path: &str,
) {
    drain_deferred_matching(deferred, wave, width, path);
    while wave.len() < width {
        match io.try_recv() {
            Some(item) if item.request.path == path => wave.push(item),
            Some(item) => deferred.push_back(item),
            None => break,
        }
    }
}

/// Block until `deadline` for requests with `path`, parking other routes.
pub(super) fn wait_companions<I: WaveIo>(
    io: &mut I,
    deferred: &mut std::collections::VecDeque<Incoming>,
    wave: &mut Vec<Incoming>,
    width: usize,
    path: &str,
    deadline: Instant,
) {
    drain_deferred_matching(deferred, wave, width, path);
    while wave.len() < width {
        if io.now() >= deadline {
            break;
        }
        match io.recv_until(deadline) {
            WaveWake::Item(item) if item.request.path == path => wave.push(item),
            WaveWake::Item(item) => deferred.push_back(item),
            WaveWake::Timeout | WaveWake::Disconnected => break,
        }
    }
}

/// The wave counter is process-wide and only labels request headers; the rank
/// server groups by it and never uses it for ordering.
pub(super) static NEXT_WAVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub(super) const WAVE_ID_HEADER: &str = "X-Ember-Wave-Id";
pub(super) const WAVE_LANE_HEADER: &str = "X-Ember-Wave-Lane";
pub(super) const WAVE_LANES_HEADER: &str = "X-Ember-Wave-Lanes";
/// Per-request identity the front assigns before it sends the same request to
/// every rank. Ranks mint every client-visible id and wall-clock from it, so
/// the same lane renders identical bytes on every rank. `<unix-seconds-hex>.
/// <token-hex>`, matching `serve::RequestStamp`.
pub(super) const STAMP_HEADER: &str = "X-Ember-Request-Stamp";

/// The front process's boot instant. It keeps a stamp token unique across
/// front restarts; every rank in one process receives the same token.
pub(super) static FRONT_EPOCH_NANOS: std::sync::LazyLock<u64> = std::sync::LazyLock::new(|| {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos().min(u64::MAX as u128) as u64)
        .unwrap_or(0)
});

/// Interruptible stop signal and event-driven client-disconnect watcher for a
/// continuous cohort. On Linux, uses a non-blocking self-pipe with `poll(2)`
/// (`POLLRDHUP`) so the watcher sleeps with zero periodic wakeups and detects
/// both client disconnects and cohort completion immediately.
struct CancelWatch {
    stopped: Mutex<bool>,
    wake: std::sync::Condvar,
    #[cfg(target_os = "linux")]
    wake_pipe: Option<(std::os::fd::OwnedFd, std::os::fd::OwnedFd)>,
    #[cfg(test)]
    before_wait: Option<std::sync::mpsc::Sender<()>>,
}

#[cfg(target_os = "linux")]
fn make_wake_pipe() -> Option<(std::os::fd::OwnedFd, std::os::fd::OwnedFd)> {
    use std::os::fd::FromRawFd;
    let mut fds = [-1i32; 2];
    // SAFETY: `fds` is a valid 2-element stack array for `pipe2`.
    if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC | libc::O_NONBLOCK) } != 0 {
        return None;
    }
    // SAFETY: `pipe2` returned 0, so `fds[0]` and `fds[1]` are fresh, valid,
    // exclusively owned file descriptors that are transferred into `OwnedFd`.
    let (rd, wr) = unsafe {
        (
            std::os::fd::OwnedFd::from_raw_fd(fds[0]),
            std::os::fd::OwnedFd::from_raw_fd(fds[1]),
        )
    };
    Some((rd, wr))
}

impl CancelWatch {
    fn new() -> Self {
        Self {
            stopped: Mutex::new(false),
            wake: std::sync::Condvar::new(),
            #[cfg(target_os = "linux")]
            wake_pipe: make_wake_pipe(),
            #[cfg(test)]
            before_wait: None,
        }
    }

    fn is_stopped(&self) -> bool {
        *self
            .stopped
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn stop(&self) {
        let mut stopped = self
            .stopped
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !*stopped {
            *stopped = true;
            self.wake.notify_all();
            #[cfg(target_os = "linux")]
            if let Some((_, ref wr)) = self.wake_pipe {
                use std::os::fd::AsRawFd;
                let byte = 1u8;
                // SAFETY: `wr` is a live owned non-blocking pipe write fd for
                // the duration of `&self`, and `&byte` is a valid 1-byte buffer.
                let _ = unsafe { libc::write(wr.as_raw_fd(), (&byte as *const u8).cast(), 1) };
            }
        }
    }

    #[cfg(test)]
    fn signal_before_wait(&self) {
        if let Some(ready) = &self.before_wait {
            let _ = ready.send(());
        }
    }

    /// Wait up to `timeout` for a stop signal; returns `true` once stopped.
    fn wait_stop(&self, timeout: Duration) -> bool {
        let guard = self
            .stopped
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *guard {
            return true;
        }
        #[cfg(test)]
        self.signal_before_wait(); // Still holding `stopped`; stop cannot beat this wait.
        let (guard, _) = self
            .wake
            .wait_timeout_while(guard, timeout, |stopped| !*stopped)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard
    }

    /// Watch `watched` client sockets until [`Self::stop`] is called or every
    /// lane has disconnected, invoking `on_disconnect(lane)` once per closed
    /// client socket.
    fn watch_disconnects(
        &self,
        watched: &[(usize, TcpStream)],
        mut on_disconnect: impl FnMut(usize),
    ) {
        if watched.is_empty() || self.is_stopped() {
            return;
        }
        #[cfg(target_os = "linux")]
        if let Some((ref wake_rd, _)) = self.wake_pipe {
            use std::os::fd::AsRawFd;
            let mut active: Vec<(usize, &TcpStream)> = Vec::with_capacity(watched.len());
            for (lane, stream) in watched {
                if peer_closed(stream) {
                    on_disconnect(*lane);
                } else {
                    active.push((*lane, stream));
                }
            }
            let mut pollfds: Vec<libc::pollfd> = Vec::with_capacity(active.len() + 1);
            while !active.is_empty() && !self.is_stopped() {
                pollfds.clear();
                pollfds.push(libc::pollfd {
                    fd: wake_rd.as_raw_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                });
                for &(_, stream) in &active {
                    pollfds.push(libc::pollfd {
                        fd: stream.as_raw_fd(),
                        events: libc::POLLRDHUP,
                        revents: 0,
                    });
                }
                #[cfg(test)]
                self.signal_before_wait(); // Past the stop check, with the wake pipe in pollfds.
                // SAFETY: `pollfds` is a contiguous initialized slice of
                // `pollfds.len()` entries referencing `wake_rd` and `watched`
                // sockets that all outlive this call.
                let rc =
                    unsafe { libc::poll(pollfds.as_mut_ptr(), pollfds.len() as libc::nfds_t, -1) };
                if rc < 0 {
                    if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    break;
                }
                if pollfds[0].revents != 0 {
                    break;
                }
                for idx in (0..active.len()).rev() {
                    let revents = pollfds[idx + 1].revents;
                    if revents != 0
                        && ((revents
                            & (libc::POLLRDHUP | libc::POLLHUP | libc::POLLERR | libc::POLLNVAL))
                            != 0
                            || peer_closed(active[idx].1))
                    {
                        let (lane, _) = active.swap_remove(idx);
                        on_disconnect(lane);
                    }
                }
            }
            return;
        }
        let mut active: Vec<(usize, &TcpStream)> = watched
            .iter()
            .map(|(lane, stream)| (*lane, stream))
            .collect();
        while !active.is_empty() {
            for idx in (0..active.len()).rev() {
                if peer_closed(active[idx].1) {
                    let (lane, _) = active.swap_remove(idx);
                    on_disconnect(lane);
                }
            }
            if active.is_empty() || self.wait_stop(Duration::from_millis(5)) {
                break;
            }
        }
    }
}

/// Ensures [`CancelWatch::stop`] runs before the enclosing `thread::scope`
/// joins the watcher thread, including on early returns or panics.
struct CancelWatchGuard<'a>(&'a CancelWatch);

impl Drop for CancelWatchGuard<'_> {
    fn drop(&mut self) {
        self.0.stop();
    }
}

fn current_stamp_pair() -> (u64, u64) {
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    (created, *FRONT_EPOCH_NANOS)
}

fn format_stamp(created: u64, epoch: u64, wave_id: u64, lane: usize) -> String {
    format!("{created:x}.{epoch:x}{wave_id:016x}{lane:08x}")
}

/// Mint one wave's canonical stamp strings without cloning any request body.
pub(super) fn make_wave_stamps(lanes: usize, wave_id: u64) -> Vec<String> {
    let (created, epoch) = current_stamp_pair();
    (0..lanes)
        .map(|lane| format_stamp(created, epoch, wave_id, lane))
        .collect()
}

/// Put the front's canonical stamp onto `request` in place without cloning its body.
pub(super) fn stamp_single_request(request: &mut Request, wave_id: u64, lane: usize) {
    let (created, epoch) = current_stamp_pair();
    let stamp = format_stamp(created, epoch, wave_id, lane);
    request
        .headers
        .retain(|(name, _)| !name.eq_ignore_ascii_case(STAMP_HEADER));
    request.headers.push((STAMP_HEADER.into(), stamp));
}

/// Stamp every lane of `wave` in place and mirror the stamp into its capture,
/// without cloning any request body.
pub(super) fn stamp_wave_requests(wave: &mut [Incoming], wave_id: u64) {
    let (created, epoch) = current_stamp_pair();
    for (lane, item) in wave.iter_mut().enumerate() {
        let stamp = format_stamp(created, epoch, wave_id, lane);
        item.request
            .headers
            .retain(|(name, _)| !name.eq_ignore_ascii_case(STAMP_HEADER));
        if let Some(capture) = item.capture.as_mut() {
            capture.set_stamp(Some(stamp.as_str()));
        }
        item.request.headers.push((STAMP_HEADER.into(), stamp));
    }
}

/// Send one wave to every rank, compare the responses, and publish rank 0's
/// bytes only when the world agrees.
///
/// Each rank receives every request before any response is read, in lane order,
/// and with the wave headers the rank dispatch loop uses to hold the set. A
/// rank that cannot answer, a body that disagrees across ranks, or a successful
/// wave whose completion-record digests differ aborts the world and answers
/// every client in the wave with 502: no text from any lane may be published
/// when the world is unproven.
///
/// A **request-level** failure is different: every rank answered the same
/// non-200 status with the same body (for example one prompt the sampler
/// refuses). That lane keeps its own error response, its siblings publish their
/// own bodies, and the world stays up. Such a wave has no completion-record
/// witness to compare, because the failed lane was never published.
pub(super) fn dispatch_wave(mut wave: Vec<Incoming>, ports: &[u16], world: &RankWorld) -> anyhow::Result<()> {
    // Only the shapes `relays_stream` names relay SSE. Every other lane that
    // asked to stream is rewritten to one whole-body answer before any rank
    // sees it.
    let mut kept = Vec::with_capacity(wave.len());
    for mut item in wave.drain(..) {
        if let Err(e) = prepare_rank_request(&mut item.request, world, item.capture.as_mut()) {
            write_json_error(&mut item.stream, 400, "bad_request", &e);
            continue;
        }
        kept.push(item);
    }
    if kept.is_empty() {
        return Ok(());
    }
    let mut wave = kept;
    // A wave with any relayed streaming lane must send its SSE frames as they
    // arrive; a buffered-only wave keeps the whole-body compare below.
    if wave.iter().any(|item| item.request.relays_stream()) {
        return dispatch_stream_wave(wave, ports, world);
    }
    let wave_id = NEXT_WAVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let _forget = ForgetWaveOnDrop(world, wave_id);
    let wave_start = Instant::now();
    stamp_wave_requests(&mut wave, wave_id);
    let lanes = wave.len();
    let per_rank: Vec<Result<Vec<Response>, (usize, String)>> = {
        let request_refs: Vec<&Request> = wave.iter().map(|item| &item.request).collect();
        std::thread::scope(|scope| {
            let handles: Vec<_> = ports
                .iter()
                .enumerate()
                .map(|(rank, port)| {
                    let request_refs = &request_refs;
                    scope.spawn(move || {
                        send_wave(*port, request_refs, wave_id).map_err(|error| (rank, error))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .unwrap_or_else(|_| Err((0, "rank forward thread panicked".to_string())))
                })
                .collect()
        })
    };
    let send_us = wave_start.elapsed().as_micros();
    let mut responses = Vec::with_capacity(per_rank.len());
    for entry in per_rank {
        match entry {
            Ok(rank_responses) => responses.push(rank_responses),
            Err((rank, error)) => {
                world.abort(rank, format!("rank request failed: {error}"));
                publish_aborted_wave(
                    &mut wave,
                    "rank_world_aborted",
                    &format!("rank {rank} did not answer: {error}; no text was published"),
                );
                return Ok(());
            }
        }
    }
    let verify_start = Instant::now();
    if responses
        .iter()
        .any(|rank_responses| rank_responses.len() != lanes)
    {
        world.abort(0, "a rank answered fewer requests than its wave carried");
        publish_aborted_wave(
            &mut wave,
            "rank_world_aborted",
            "a rank answered fewer requests than its wave carried; no text was published",
        );
        return Ok(());
    }
    let all_ok = wave.iter().all(|item| item.request.is_generation())
        && responses
            .iter()
            .all(|rank_responses| rank_responses.iter().all(|response| response.status == 200));
    // A wave-scoped failure record may replace the abort only when no lane on
    // any rank was answered 200: the record's guarantee is that no lane
    // launched. A 200 anywhere keeps the terminal abort path.
    let any_200 = responses
        .iter()
        .any(|rank_responses| rank_responses.iter().any(|response| response.status == 200));
    let mut unverified: Vec<Option<(usize, String)>> = vec![None; lanes];
    for lane in 0..lanes {
        let first = &responses[0][lane];
        match compare_lane(
            first,
            responses
                .iter()
                .skip(1)
                .enumerate()
                .map(|(index, rank_responses)| (index + 1, &rank_responses[lane])),
            false,
        ) {
            LaneComparison::Agree => {}
            LaneComparison::Differs { ranks } => {
                // The wave rule has one cohort-wide record witness, so the
                // first differing rank names the divergence; every rank's row
                // is covered by the digest comparison.
                let (rank, path) = ranks.first().expect("a differing lane has a rank");
                let rank = *rank;
                let path = path.clone();
                let response = &responses[rank][lane];
                let message = format!(
                    "rank {rank} disagreed with rank 0 on wave lane {lane}; no text was \
                     published"
                );
                if let Some(reason) = recorded_wave_failure(world, wave_id, any_200) {
                    serve_err!(
                        "[  warn  ] Rank wave failed.  rank {rank} wave lane {lane} differs at \
                         {path} (status {} vs {}); the ranks recorded a pre-launch failure for \
                         wave {wave_id}, so only that wave fails: {reason}",
                        response.status,
                        first.status
                    );
                    publish_wave_failure(&mut wave, &reason);
                    return Ok(());
                }
                match classify_disagreement(ports, world, all_ok, false) {
                    Disagreement::MetadataOnly(witness) => {
                        serve_err!(
                            "[  warn  ] Rank diverge.  rank {rank} wave lane {lane} differs at \
                             {path}; every rank agrees on record digest {} (frame {}), so the \
                             device state is consistent; the world stays up and the request gets \
                             its typed 502",
                            &witness.digest[..witness.digest.len().min(16)],
                            witness.frame
                        );
                        publish_wave_error(&mut wave, "rank_world_disagrees", &message);
                    }
                    Disagreement::WitnessFailure(failure) => {
                        serve_err!(
                            "[  FAIL  ] Rank abort.  rank {rank} wave lane {lane} differs at \
                             {path}; no consistent completion record: {}; the world is aborted",
                            failure.message()
                        );
                        publish_aborted_wave(&mut wave, failure.kind(), failure.message());
                    }
                    Disagreement::Abort => {
                        serve_err!(
                            "[  FAIL  ] Rank abort.  rank {rank} wave lane {lane} differs at \
                             {path} (status {} vs {}); nothing was published but the device state \
                             is unproven; the world is aborted",
                            response.status,
                            first.status
                        );
                        world.abort(
                            rank,
                            format!(
                                "rank {rank} response for wave lane {lane} disagrees with rank 0 \
                                 at {path} (status {} vs {}, {} vs {} bytes)",
                                response.status,
                                first.status,
                                response.body().len(),
                                first.body().len()
                            ),
                        );
                        publish_aborted_wave(&mut wave, "rank_world_disagrees", &message);
                    }
                }
                return Ok(());
            }
            LaneComparison::Undecodable { rank, site } => {
                serve_err!(
                    "[  warn  ] Rank unverified.  rank {rank} wave lane {lane} at {site}; the \
                     body has no decoded form, so the comparison proves no content difference; \
                     the world stays up (unverified={})",
                    note_unverified_body()
                );
                unverified[lane] = Some((rank, site));
            }
        }
    }
    let verify_us = verify_start.elapsed().as_micros();
    let digest_start = Instant::now();
    // A generation's claim is its completion record, not only its JSON. Read
    // each rank's live table once for the whole wave: every lane committed in
    // the same decode step, so one digest per rank is the correct witness.
    //
    // Only a wave where every lane succeeded gets that witness. A per-lane
    // failure (a prompt the sampler refuses) is answered as a 500 on its own
    // socket; the table's row for that lane is not a publication, and its
    // contents need not match across ranks. Requiring agreement there made one
    // bad prompt abort every rank after the front had already answered its
    // siblings.
    if responses[0].iter().all(|response| response.status == 200) {
        // A record *read* failure may answer only this wave when every lane
        // answered 200 and the bodies agreed: no lane then ran work its peers
        // did not run, so the failure is the read's, not the device's. An
        // undecodable body leaves that guarantee unproven and keeps the abort.
        let wave_scoped = all_ok && unverified.iter().all(Option::is_none);
        match record_witness(ports, world, wave_scoped) {
            Ok(witness) => serve_out!(
                "[    OK    ] Rank records.  {} ranks agree on digest {} (frame {}, {} wave lanes, {} bytes of JSON)",
                witness.ranks,
                &witness.digest[..witness.digest.len().min(16)],
                witness.frame,
                lanes,
                responses[0][0].body().len()
            ),
            Err(failure) if failure.is_wave_failed() => {
                serve_err!(
                    "[  warn  ] Rank wave failed.  every wave lane's body agreed, but the \
                     completion-record read failed: {}; only this wave fails and the world \
                     stays up",
                    failure.message()
                );
                publish_wave_failure(&mut wave, failure.message());
                return Ok(());
            }
            Err(failure) => {
                publish_aborted_wave(&mut wave, failure.kind(), failure.message());
                return Ok(());
            }
        }
    }
    let digest_us = digest_start.elapsed().as_micros();
    let publish_start = Instant::now();
    // Publish each rank-0 response verbatim, in the wave's lane order. A lane
    // whose bodies could not be compared gets one typed 502 instead: it has no
    // proof of agreement, but that is not a content difference and the world
    // stays up.
    for (lane, (item, response)) in wave.iter_mut().zip(responses[0].iter()).enumerate() {
        if let Some((rank, _)) = &unverified[lane] {
            write_json_error(
                &mut item.stream,
                502,
                "rank_world_unverified",
                &format!(
                    "rank {rank} body on wave lane {lane} could not be compared with rank 0; \
                     no text was published"
                ),
            );
            super::client_capture::mark(item, "world_unverified", false);
            continue;
        }
        if item.stream.write_all(&response.raw).is_err() {
            super::client_capture::client_gone(item);
            continue;
        }
        if item.stream.flush().is_err() {
            super::client_capture::client_gone(item);
            continue;
        }
        super::client_capture::mark(
            item,
            if response.status == 200 {
                "complete"
            } else {
                "rank_error"
            },
            response.status == 200,
        );
    }
    if trace_wave_enabled() {
        serve_err!(
            "[ wave ] id {wave_id} lanes {lanes} send_us {send_us} verify_us {verify_us} \
             digest_us {digest_us} publish_us {}",
            publish_start.elapsed().as_micros()
        );
    }
    Ok(())
}

pub(super) struct ForgetCanceledOnDrop<'a>(&'a crate::continuous::WorldAdmission, u64);

impl Drop for ForgetCanceledOnDrop<'_> {
    fn drop(&mut self) {
        self.0.forget_wave(self.1);
    }
}

/// Drop a retired wave's failure record when its dispatch ends.
///
/// The record exists for exactly the dispatch that can read it: a front that
/// forgot it on an early return would let a later wave with the same id read a
/// stale cause (ids never repeat, but the map must still stay bounded). The
/// guard is created after the wave id is minted, so every return path covers
/// it.
pub(super) struct ForgetWaveOnDrop<'a>(pub(super) &'a RankWorld, pub(super) u64);

impl Drop for ForgetWaveOnDrop<'_> {
    fn drop(&mut self) {
        self.0.forget_wave(self.1);
    }
}

/// Dispatch one continuous cohort: announce it before the bytes, write it to
/// every rank, and publish only the lanes every rank agreed on.
///
/// An `Initial` cohort also reads its own completion witness before publishing:
/// every rank's record for exactly this cohort's lanes, keyed by the front's
/// stamp ([`cohort_record_witness`]). The record is frozen at its lane's
/// finalization, so the running wave cannot advance it; the shared
/// `/internal/record` table is not this witness. A `Join` reads its lane
/// records only to classify a decoded difference, so its proof for a metadata
/// difference is the lane's own sample (identical rendered text and published
/// token ids). Either way the lane gets one typed 502 and the world keeps
/// running for the next cohort. A status difference, an empty sample, a lane
/// that already published, or a cohort whose records disagree is unproven and
/// aborts.
pub(super) fn dispatch_wave_continuous(
    mut wave: Vec<Incoming>,
    ports: &[u16],
    world: &RankWorld,
    admission: &crate::continuous::WorldAdmission,
    wave_id: u64,
    kind: crate::continuous::CohortKind,
) -> anyhow::Result<usize> {
    // Only the shapes `relays_stream` names relay SSE. Every other lane that
    // asked to stream is rewritten to one whole-body answer before any rank
    // sees it, exactly as the wave dispatcher does.
    let mut kept = Vec::with_capacity(wave.len());
    for mut item in wave.drain(..) {
        if let Err(e) = prepare_rank_request(&mut item.request, world, item.capture.as_mut()) {
            write_json_error(&mut item.stream, 400, "bad_request", &e);
            continue;
        }
        kept.push(item);
    }
    if kept.is_empty() {
        admission.forget_wave(wave_id);
        return Ok(0);
    }
    let mut wave = kept;
    // A cohort with any relayed streaming lane streams rank 0's frames live; a
    // buffered-only cohort keeps the whole-body compare below.
    if wave.iter().any(|item| item.request.relays_stream()) {
        return dispatch_stream_wave_continuous(wave, ports, world, admission, wave_id, kind);
    }
    let lanes = wave.len();
    // Measured before any rank write: the front's own share of the client's
    // pre-stamp wait, reported under `EMBER_TRACE_WAVE` beside the cohort. An
    // untraced boot arms no clock (the wave trace's switch, read once).
    let trace = trace_wave_enabled();
    let hold = trace
        .then(|| front_hold(wave.iter().map(|item| item.head_at), Instant::now()))
        .flatten();
    let _forget_canceled = ForgetCanceledOnDrop(admission, wave_id);
    let _forget = ForgetWaveOnDrop(world, wave_id);
    stamp_wave_requests(&mut wave, wave_id);
    // A client that disconnects while its lane waits to be admitted is a
    // queued cancellation. The watcher marks the lane here; the rank's
    // boundary drops it from the cohort. A lane already reserved by the
    // boundary cannot be withdrawn (`WorldAdmission::cancel` is a no-op then).
    let watch = CancelWatch::new();
    let watched: Vec<(usize, TcpStream)> = wave
        .iter()
        .enumerate()
        .filter_map(|(lane, item)| item.stream.try_clone_tcp().map(|stream| (lane, stream)))
        .collect();
    let responses: Vec<Vec<Option<Response>>> = std::thread::scope(|scope| {
        let _stop_watch = CancelWatchGuard(&watch);
        if !watched.is_empty() {
            let watch = &watch;
            scope.spawn(move || {
                watch.watch_disconnects(&watched, |lane| {
                    admission.cancel(crate::continuous::LaneKey::new(wave_id, lane));
                });
            });
        }
        // Every rank must receive the cohort before any rank's response is
        // waited on. `enter_wave` is world-wide: rank 0 cannot answer until
        // every rank has its lanes. A per-rank spawn+join in this map would
        // therefore deadlock a multi-rank cohort before its first boundary —
        // rank 0 waits for peers this loop has not written yet. Spawn all
        // ranks first, then collect their results in rank order.
        let per_rank: Vec<Result<Vec<Option<Response>>, (usize, String)>> = {
            let request_refs: Vec<&Request> = wave.iter().map(|item| &item.request).collect();
            std::thread::scope(|inner| {
                let handles: Vec<_> = ports
                    .iter()
                    .enumerate()
                    .map(|(rank, port)| {
                        let request_refs = &request_refs;
                        (
                            rank,
                            inner.spawn(move || {
                                send_wave_continuous(*port, request_refs, wave_id, admission)
                                    .map_err(|error| (rank, error))
                            }),
                        )
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|(rank, handle)| {
                        handle.join().unwrap_or_else(|_| {
                            Err((rank, "rank forward thread panicked".to_string()))
                        })
                    })
                    .collect()
            })
        };
        watch.stop();
        let mut out = Vec::with_capacity(per_rank.len());
        for entry in per_rank {
            match entry {
                Ok(responses) => out.push(responses),
                Err((rank, error)) => {
                    world.abort(rank, format!("rank request failed: {error}"));
                    publish_aborted_wave(
                        &mut wave,
                        "rank_world_aborted",
                        &format!("rank {rank} did not answer: {error}; no text was published"),
                    );
                    return out;
                }
            }
        }
        out
    });
    if responses.len() != ports.len() {
        return Ok(lanes);
    }
    if responses.iter().any(|rank| rank.len() != lanes) {
        world.abort(0, "a rank answered fewer requests than its cohort carried");
        publish_aborted_wave(
            &mut wave,
            "rank_world_aborted",
            "a rank answered fewer requests than its cohort carried; no text was published",
        );
        return Ok(lanes);
    }
    // The cohort was announced as a join, but the wave it was written into may
    // have failed before any rank adopted it: the ranks then promoted it to
    // their next initial wave and re-ran it under the same id. The coordinator
    // is the only holder of that reclassification, which happens after this
    // dispatch started. Re-read it before any kind branch so the re-run gets
    // the initial cohort witness and classification.
    let kind = admission.cohort_kind(wave_id).unwrap_or(kind);
    // A stale boundary refuses only the join lanes it settled. The coordinator
    // holds the typed reason, so the front can answer the lane even when one
    // rank dropped the job before the stale call reached it. Rank responses for
    // those lanes are discarded: the refusal is the cohort's decision, not a
    // per-rank capacity difference.
    let refused: Vec<Option<String>> = (0..lanes)
        .map(|lane| admission.refusal(crate::continuous::LaneKey::new(wave_id, lane)))
        .collect();
    let mut unverified: Vec<Option<(usize, String)>> = vec![None; lanes];
    // The cohort-wide witness precondition, exactly as `dispatch_wave` states
    // it: every lane is a generation and every answered lane is 200 on every
    // rank. A canceled lane has no answer and `flatten()` skips it; a per-lane
    // success would let a sibling's typed refusal change the table the digest
    // reads.
    let all_ok = wave.iter().all(|item| item.request.is_generation())
        && responses
            .iter()
            .all(|rank_responses| rank_responses.iter().flatten().all(|r| r.status == 200));
    // The record may replace the abort only when no lane on any rank was
    // answered 200; a 200 proves a launch, so the record's symmetric-work
    // guarantee does not hold.
    let any_200 = responses
        .iter()
        .any(|rank_responses| rank_responses.iter().flatten().any(|r| r.status == 200));
    // The cohort's own completion witness: every rank's record for exactly
    // these lanes, keyed by the stamp the front put on each lane. A record is
    // written once at its lane's finalization, so a join finishing another lane
    // while the front reads cannot advance this cohort's evidence. The read is
    // answered by each rank's front from the shared witness table, so it does
    // not wait for a wave-idle boundary; it still reads the frozen records, so
    // it cannot change what they say. The shared
    // `/internal/record` table is deliberately not this witness (docs/517 §2).
    let stamps: Option<Vec<&str>> = wave
        .iter()
        .map(|item| request_stamp(&item.request))
        .collect();
    let cohort = if kind == crate::continuous::CohortKind::Initial
        && all_ok
        && refused.iter().all(Option::is_none)
        && responses
            .iter()
            .all(|rank| rank.iter().all(Option::is_some))
    {
        stamps
            .as_deref()
            .filter(|stamps| !stamps.is_empty())
            .map(|stamps| cohort_record_witness(ports, stamps, world))
    } else {
        None
    };
    let mut cohort_note: Option<String> = None;
    let mut wave_failed: Option<String> = None;
    let witness = match cohort {
        Some(CohortOutcome::Agrees(witness)) => Some(witness),
        Some(CohortOutcome::Unavailable(why)) => {
            cohort_note = Some(why);
            None
        }
        Some(CohortOutcome::ReadFailed(why)) => {
            // The read failed, not the ranks: no rank record is written, and
            // the body gate decides each lane. To the classifier this is an
            // unavailable witness, so a sampled difference still aborts.
            serve_err!(
                "[  warn  ] Rank wave failed.  the initial cohort's lane record read failed: \
                 {why}; every agreeing lane fails typed and the world stays up"
            );
            cohort_note = Some(why.clone());
            wave_failed = Some(why);
            None
        }
        Some(CohortOutcome::Failed(failure)) => {
            serve_err!(
                "[  FAIL  ] Rank abort.  the initial cohort's lane records could not witness it: \
                 {}; the world is aborted",
                failure.message()
            );
            publish_aborted_wave(&mut wave, failure.kind(), failure.message());
            return Ok(lanes);
        }
        None => None,
    };
    let initial = match (&witness, &cohort_note) {
        (Some(witness), _) => InitialWitness::Agrees(witness),
        (None, Some(_)) => InitialWitness::Unavailable,
        (None, None) => InitialWitness::NotAttempted,
    };
    let mut suppressed: Vec<Option<String>> = vec![None; lanes];
    let mut wave_failures: Vec<Option<String>> = vec![None; lanes];
    for lane in 0..lanes {
        if refused[lane].is_some() {
            continue;
        }
        let Some(first) = responses[0][lane].as_ref() else {
            continue;
        };
        let canceled = admission.is_canceled(crate::continuous::LaneKey::new(wave_id, lane));
        // A missing rank answer is absence when the boundary canceled the lane
        // and a rank failure otherwise. The original per-rank scan answered the
        // lowest rank that was missing or differed, so keep that precedence.
        let missing = responses
            .iter()
            .enumerate()
            .skip(1)
            .find(|(_, rank_responses)| rank_responses[lane].is_none())
            .map(|(rank, _)| rank)
            .filter(|_| !canceled);
        let comparison = compare_lane(
            first,
            (1..responses.len()).filter_map(|rank| {
                responses[rank][lane]
                    .as_ref()
                    .map(|response| (rank, response))
            }),
            false,
        );
        let missing = missing.filter(|missing| match &comparison {
            LaneComparison::Differs { ranks } => {
                ranks.first().is_some_and(|(rank, _)| missing < rank)
            }
            _ => true,
        });
        if let Some(rank) = missing {
            world.abort(
                rank,
                format!("rank {rank} published no response for lane {lane}"),
            );
            publish_aborted_wave(
                &mut wave,
                "rank_world_aborted",
                "a rank omitted a lane that was not canceled; no text was published",
            );
            return Ok(lanes);
        }
        match comparison {
            LaneComparison::Agree => {
                // The bodies agree, but the cohort's record could not be read:
                // this lane has no publication proof and must not commit.
                if let Some(message) = &wave_failed {
                    wave_failures[lane] = Some(message.clone());
                }
            }
            LaneComparison::Differs { ranks } => {
                // Classify every differing rank: a metadata-only rank 1 must
                // never mask a real sampling difference on rank 3.
                let differing: Vec<(usize, &Response)> = ranks
                    .iter()
                    .map(|(rank, _)| {
                        (
                            *rank,
                            responses[*rank][lane]
                                .as_ref()
                                .expect("a differing rank answered the lane"),
                        )
                    })
                    .collect();
                let sites: Vec<String> = ranks
                    .iter()
                    .map(|(rank, site)| format!("rank {rank} at {site}"))
                    .collect();
                if let Some(reason) = recorded_wave_failure(world, wave_id, any_200) {
                    serve_err!(
                        "[  warn  ] Rank wave failed.  {} on lane {lane}; the ranks recorded a \
                         pre-launch failure for wave {wave_id}, so only that wave fails: {reason}",
                        sites.join(", ")
                    );
                    publish_wave_failure(&mut wave, &reason);
                    return Ok(lanes);
                }
                match classify_continuous_disagreement(
                    kind,
                    ports,
                    first,
                    &differing,
                    initial,
                    false,
                    request_stamp(&wave[lane].request),
                ) {
                    ContinuousVerdict::MetadataOnly(evidence) => {
                        if let Some(message) = &wave_failed {
                            // The body gate proved nothing sampled differs, but
                            // the cohort's record could not be read: the lane
                            // fails typed instead of publishing on unproven
                            // committed rows. No abort.
                            serve_err!(
                                "[  warn  ] Rank wave failed.  {} lane {lane} differs only in \
                                 metadata, but the cohort's lane record read failed: {message}; \
                                 the lane fails typed and the world stays up",
                                sites.join(", ")
                            );
                            wave_failures[lane] = Some(message.clone());
                            continue;
                        }
                        let reason = evidence.reason();
                        serve_err!(
                            "[  warn  ] Rank diverge.  {} lane {lane}; {reason}; the world stays \
                             up and the lane gets its typed 502",
                            sites.join(", ")
                        );
                        suppressed[lane] = Some(format!(
                            "{} disagreed with rank 0 on cohort lane {lane}; {reason}; no text \
                             was published",
                            sites.join(", ")
                        ));
                    }
                    ContinuousVerdict::Abort { rank, site } => {
                        let response = responses[rank][lane]
                            .as_ref()
                            .expect("an aborting rank answered the lane");
                        serve_err!(
                            "[  FAIL  ] Rank abort.  rank {rank} lane {lane} at {site} \
                             (status {} vs {}, {} vs {} bytes); the device state is unproven; \
                             the world is aborted",
                            response.status,
                            first.status,
                            response.body().len(),
                            first.body().len()
                        );
                        world.abort(
                            rank,
                            format!(
                                "rank {rank} response for lane {lane} disagrees with rank 0 at \
                                 {site} (status {} vs {}, {} vs {} bytes)",
                                response.status,
                                first.status,
                                response.body().len(),
                                first.body().len()
                            ),
                        );
                        publish_aborted_wave(
                            &mut wave,
                            "rank_world_disagrees",
                            &format!(
                                "rank {rank} disagreed with rank 0 on lane {lane}; no text was \
                                 published"
                            ),
                        );
                        return Ok(lanes);
                    }
                }
            }
            LaneComparison::Undecodable { rank, site } => {
                let witness = match kind {
                    crate::continuous::CohortKind::Initial if witness.is_some() => {
                        "the cohort's lane records agree across every rank, but an undecodable \
                         body proves no content agreement"
                    }
                    crate::continuous::CohortKind::Initial => {
                        "no cohort lane record was available, and an undecodable body proves no \
                         content agreement"
                    }
                    crate::continuous::CohortKind::Join => {
                        "a join cohort's lane record is read only when a decoded difference \
                         needs classifying, so an undecodable body leaves the lane unproven"
                    }
                };
                serve_err!(
                    "[  warn  ] Rank unverified.  rank {rank} lane {lane} at {site}; the body \
                     has no decoded form, so the comparison proves no content difference; the \
                     world stays up (unverified={}); {witness}; the lane fails typed before \
                     publication",
                    note_unverified_body()
                );
                unverified[lane] = Some((rank, site));
            }
        }
    }
    // Record the cohort witness outcome once, before any lane publishes: an
    // agreeing witness is the evidence for this cohort; an unavailable one
    // keeps body/status agreement and says why it could not witness. A read
    // failure already logged its own wave-failure line.
    if kind == crate::continuous::CohortKind::Initial && wave_failed.is_none() {
        match (&witness, &cohort_note) {
            (Some(witness), _) => serve_out!(
                "[    OK    ] Rank records.  {} ranks agree on cohort digest {} ({} initial lanes)",
                witness.ranks,
                &witness.digest[..witness.digest.len().min(16)],
                witness.lanes
            ),
            (None, Some(why)) => serve_err!(
                "[  warn  ] Rank records.  no cohort lane record: {why}; the cohort keeps body \
                 and status agreement"
            ),
            (None, None) => {}
        }
    }
    for (lane, item) in wave.iter_mut().enumerate() {
        if let Some(reason) = &refused[lane] {
            write_json_error(&mut item.stream, 500, "admission_boundary_stale", reason);
            super::client_capture::mark(item, "error", false);
            continue;
        }
        if let Some(message) = &wave_failures[lane] {
            write_wave_failed_error(&mut item.stream, message);
            super::client_capture::mark(item, "world_wave_failed", false);
            continue;
        }
        if let Some((rank, _)) = &unverified[lane] {
            write_json_error(
                &mut item.stream,
                502,
                "rank_world_unverified",
                &format!(
                    "rank {rank} body on cohort lane {lane} could not be compared with rank 0; \
                     no text was published"
                ),
            );
            super::client_capture::mark(item, "world_unverified", false);
            continue;
        }
        if let Some(message) = &suppressed[lane] {
            write_json_error(&mut item.stream, 502, "rank_world_disagrees", message);
            super::client_capture::mark(item, "world_disagrees", false);
            continue;
        }
        let Some(response) = responses[0][lane].as_ref() else {
            if admission.is_canceled(crate::continuous::LaneKey::new(wave_id, lane)) {
                super::client_capture::client_gone(item);
            } else {
                super::client_capture::mark(item, "incomplete", false);
            }
            continue;
        };
        let wrote = item.stream.write_all(&response.raw).is_ok() && item.stream.flush().is_ok();
        if !wrote {
            super::client_capture::client_gone(item);
            continue;
        }
        super::client_capture::mark(
            item,
            if response.status == 200 {
                "complete"
            } else {
                "rank_error"
            },
            response.status == 200,
        );
    }
    if trace {
        serve_err!(
            "[ wave ] id {wave_id} lanes {lanes} mode {:?} continuous",
            kind
        );
        if let Some(hold) = hold {
            trace_front_hold(wave_id, hold, lanes, "continuous");
        }
    }
    Ok(lanes)
}

/// Dispatch a continuous cohort that has at least one relayed streaming lane.
///
/// Every rank receives the cohort before any lane relay starts. Rank 0 of a
/// relayed lane forwards its SSE blocks live and holds its commit suffix
/// ([`StreamCommit`]) until every rank's frames agree. For Responses that
/// includes dispatchable function-call items. A buffered sibling is compared on status
/// and body. An `Initial` lane's completion witness is its own record
/// ([`cohort_record_witness`], one stamp), read after that lane's relay returns
/// and before the lane's verdict is applied, so its commit block does not wait
/// for the cohort: the record is frozen at finalization, so the running wave
/// cannot advance it. A `Join` reads its
/// per-lane record only when a decoded difference needs classifying, so no
/// pre-publish witness covers the cohort: an undecodable lane there fails typed
/// instead of committing on unproven bytes, and a disagreement is metadata-only
/// only when the lane's own sample text (and published token ids) agrees across
/// ranks.
///
/// A relay failure for a lane the boundary canceled (the client left while it
/// was queued) is absence, not a rank failure: the rank drops a queued lane's
/// stream at a boundary, so that lane is skipped. Any other failure aborts the
/// world and answers only the lanes whose response has not started.
pub(super) fn dispatch_stream_wave_continuous(
    mut wave: Vec<Incoming>,
    ports: &[u16],
    world: &RankWorld,
    admission: &crate::continuous::WorldAdmission,
    wave_id: u64,
    kind: crate::continuous::CohortKind,
) -> anyhow::Result<usize> {
    let lane_count = wave.len();
    let trace = trace_wave_enabled();
    let hold = trace
        .then(|| front_hold(wave.iter().map(|item| item.head_at), Instant::now()))
        .flatten();
    let _forget_canceled = ForgetCanceledOnDrop(admission, wave_id);
    let _forget = ForgetWaveOnDrop(world, wave_id);
    // Every lane gets the front's canonical request identity, exactly as the
    // buffered wave and continuous paths do. Without the stamp each rank mints
    // its own `RequestStamp::now()` id: the lane's chunk `id` field is
    // normalised by the comparator, but a typed terminal frame that embeds the
    // lane id in `error.message` would still be rank-dependent - the 253-byte
    // decode settlement that aborted boot 1.
    // The public record's join key is the engine's own identity for this lane:
    // set before any byte can reach the client, without cloning the body.
    stamp_wave_requests(&mut wave, wave_id);
    // The commit block each relayed lane withholds until the cohort agrees;
    // `None` is a lane the front compares whole (`compare_lane`'s flag).
    let commits: Vec<Option<StreamCommit>> = wave
        .iter()
        .map(|item| {
            item.request
                .relays_stream()
                .then(|| StreamCommit::of(&item.request.path))
        })
        .collect();
    debug_assert!(
        wave.iter()
            .all(|item| !item.request.stream || item.request.relays_stream()),
        "an unrelayed stream must be buffered before it reaches the relay"
    );
    // A client that disconnects while its lane waits to be admitted is a
    // queued cancellation. The watcher must outlive every lane relay: the rank
    // observes the cancellation only at its next boundary, and that is what
    // turns a queued lane's missing stream into absence.
    let watched: Vec<(usize, TcpStream)> = wave
        .iter()
        .enumerate()
        .filter_map(|(lane, item)| item.stream.try_clone_tcp().map(|stream| (lane, stream)))
        .collect();
    let start = Instant::now();
    let watch = CancelWatch::new();
    std::thread::scope(|scope| -> anyhow::Result<usize> {
        let _stop_watch = CancelWatchGuard(&watch);
        if !watched.is_empty() {
            let watch = &watch;
            scope.spawn(move || {
                watch.watch_disconnects(&watched, |lane| {
                    admission.cancel(crate::continuous::LaneKey::new(wave_id, lane));
                });
            });
        }
        // Every rank must receive the cohort before any rank's response is
        // waited on: `enter_wave` is world-wide, so a per-rank spawn+join would
        // deadlock before the first boundary. Write all ranks concurrently and
        // collect their streams in rank order.
        let write_results: Vec<Result<Vec<TcpStream>, (usize, String)>> = {
            let request_refs: Vec<&Request> = wave.iter().map(|item| &item.request).collect();
            std::thread::scope(|inner| {
                let handles: Vec<_> = ports
                    .iter()
                    .enumerate()
                    .map(|(rank, port)| {
                        let request_refs = &request_refs;
                        (
                            rank,
                            inner.spawn(move || {
                                send_wave_continuous_streams(*port, request_refs, wave_id)
                                    .map_err(|error| (rank, error))
                            }),
                        )
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|(rank, handle)| {
                        handle.join().unwrap_or_else(|_| {
                            Err((rank, "rank forward thread panicked".to_string()))
                        })
                    })
                    .collect()
            })
        };
        let mut rank_streams = Vec::with_capacity(ports.len());
        for entry in write_results {
            match entry {
                Ok(streams) => rank_streams.push(streams),
                Err((rank, error)) => {
                    watch.stop();
                    world.abort(rank, format!("rank request failed: {error}"));
                    let message =
                        format!("rank {rank} did not answer: {error}; no text was published");
                    for item in wave.iter_mut() {
                        // The relay has not run, so no lane has a status line.
                        write_lane_abort_error(
                            &mut item.stream,
                            crate::protocols::WireProtocol::from_path(&item.request.path),
                            "rank_world_aborted",
                            &message,
                        );
                        if let Some(capture) = item.capture.as_mut() {
                            capture.mark("world_abort", false);
                        }
                    }
                    return Ok(lane_count);
                }
            }
        }
        // The write phase returned rank-major streams; a lane relay owns one
        // connection per rank, so transpose to lane-major first.
        let mut lane_streams: Vec<Vec<TcpStream>> = (0..lane_count)
            .map(|_| Vec::with_capacity(ports.len()))
            .collect();
        for mut per_rank in rank_streams {
            for (lane, stream) in per_rank.drain(..).enumerate() {
                lane_streams[lane].push(stream);
            }
        }
        // A refusal recorded before the relay starts must not publish rank 0's
        // frames: the client gets one typed 500 after the relay drains. A
        // refusal recorded while the relay runs is re-read below; a lane whose
        // 200 header was already forwarded is closed, not answered with a
        // second status line (`promote_pending_joins` still refuses the lanes
        // of a partially adopted cohort, so that case is reachable).
        let refused_before: Vec<Option<String>> = (0..lane_count)
            .map(|lane| admission.refusal(crate::continuous::LaneKey::new(wave_id, lane)))
            .collect();
        #[cfg(unix)]
        {
            let publish: Vec<bool> = refused_before.iter().map(Option::is_none).collect();
            let mut clients: Vec<Option<&mut ClientStream>> = Vec::with_capacity(lane_count);
            let mut captures = Vec::with_capacity(lane_count);
            let mut lane_requests: Vec<&Request> = Vec::with_capacity(lane_count);
            for item in wave.iter_mut() {
                let Incoming {
                    stream,
                    request,
                    capture,
                    ..
                } = item;
                clients.push(Some(stream));
                captures.push(capture.as_mut());
                lane_requests.push(&*request);
            }
            // Same-process worlds resolve cohort witnesses in memory without
            // loopback HTTP I/O, so every lane verdict can run inline on the
            // multiplexed relay thread with zero extra OS threads. Remote HTTP
            // initial-cohort witnesses offload onto scoped threads so sibling
            // lanes keep streaming and requesting witnesses concurrently.
            let has_local_witness = crate::serve::local_lane_witness_tables(ports).is_some();
            let abort: Mutex<Option<(&'static str, String)>> = Mutex::new(None);
            let finish_lane = |lane: usize,
                               client: &mut ClientStream,
                               capture: Option<&mut super::client_capture::IncomingCapture>,
                               mut relay: LaneRelay| {
                let request = lane_requests[lane];
                let verdict = match abort.lock().ok().and_then(|slot| slot.clone()) {
                    Some((kind, message)) => LaneVerdict::Abort { kind, message },
                    None => match decide_continuous_lane(
                        lane,
                        &relay,
                        request,
                        commits[lane],
                        kind,
                        ports,
                        world,
                        admission,
                        wave_id,
                        refused_before[lane].as_deref(),
                    ) {
                        LaneDecision::Verdict(verdict) => verdict,
                        LaneDecision::Abort { kind, message } => {
                            if let Ok(mut slot) = abort.lock() {
                                if slot.is_none() {
                                    *slot = Some((kind, message.clone()));
                                }
                            }
                            LaneVerdict::Abort { kind, message }
                        }
                    },
                };
                // A commit block is the client's success signal. An abort
                // that landed while this lane decided outranks it.
                let verdict = match verdict {
                    LaneVerdict::Commit | LaneVerdict::PublishRaw => {
                        match abort.lock().ok().and_then(|slot| slot.clone()) {
                            Some((kind, message)) => LaneVerdict::Abort { kind, message },
                            None => verdict,
                        }
                    }
                    other => other,
                };
                apply_lane_verdict(client, request, capture, &mut relay, verdict);
            };
            let finish_lane_ref = &finish_lane;
            std::thread::scope(|inner| {
                relay_wave_poll_clients(
                    lane_streams,
                    ports,
                    &commits,
                    &publish,
                    &mut clients,
                    |lane, client, relay| {
                        let capture = captures[lane].take();
                        let effective_kind = admission.cohort_kind(wave_id).unwrap_or(kind);
                        let needs_http_witness = !has_local_witness
                            && lane_count > 1
                            && effective_kind == crate::continuous::CohortKind::Initial
                            && !relay.broken
                            && !relay.failed_frame
                            && relay.error.is_none()
                            && relay.responses.len() == ports.len()
                            && relay.responses.iter().all(|r| r.status == 200);
                        if needs_http_witness {
                            inner.spawn(move || finish_lane_ref(lane, client, capture, relay));
                        } else {
                            finish_lane_ref(lane, client, capture, relay);
                        }
                    },
                );
            });
        }
        #[cfg(not(unix))]
        {
            // Each lane thread owns its client and its public record and borrows
            // its request without cloning the body. They live on disjoint fields
            // of each `Incoming`, so split all three in one pass.
            let mut clients: Vec<Option<&mut ClientStream>> = Vec::with_capacity(lane_count);
            let mut captures = Vec::with_capacity(lane_count);
            let mut lane_requests: Vec<&Request> = Vec::with_capacity(lane_count);
            for item in wave.iter_mut() {
                let Incoming {
                    stream,
                    request,
                    capture,
                    ..
                } = item;
                clients.push(Some(stream));
                captures.push(capture.as_mut());
                lane_requests.push(&*request);
            }
            // The first abort any lane records. Every lane reads it before it
            // decides, and again before it publishes, so a lane that finishes
            // after the world aborted takes the one typed terminal answer.
            let abort: Arc<Mutex<Option<(&'static str, String)>>> = Arc::new(Mutex::new(None));
            std::thread::scope(|inner| {
                let mut handles = Vec::with_capacity(lane_count);
                for lane in 0..lane_count {
                    let Some(client) = clients[lane].take() else {
                        continue;
                    };
                    let capture = captures[lane].take();
                    let streams = std::mem::take(&mut lane_streams[lane]);
                    let lane_commit = commits[lane];
                    let publish = refused_before[lane].is_none();
                    let request = lane_requests[lane];
                    let refused = refused_before[lane].clone();
                    let abort = Arc::clone(&abort);
                    handles.push(inner.spawn(move || {
                        let mut relay = relay_lane(streams, ports, lane_commit, publish, client);
                        let verdict = match abort.lock().ok().and_then(|slot| slot.clone()) {
                            Some((kind, message)) => LaneVerdict::Abort { kind, message },
                            None => match decide_continuous_lane(
                                lane,
                                &relay,
                                request,
                                lane_commit,
                                kind,
                                ports,
                                world,
                                admission,
                                wave_id,
                                refused.as_deref(),
                            ) {
                                LaneDecision::Verdict(verdict) => verdict,
                                LaneDecision::Abort { kind, message } => {
                                    if let Ok(mut slot) = abort.lock() {
                                        if slot.is_none() {
                                            *slot = Some((kind, message.clone()));
                                        }
                                    }
                                    LaneVerdict::Abort { kind, message }
                                }
                            },
                        };
                        // A commit block is the client's success signal. An abort
                        // that landed while this lane decided outranks it.
                        let verdict = match verdict {
                            LaneVerdict::Commit | LaneVerdict::PublishRaw => {
                                match abort.lock().ok().and_then(|slot| slot.clone()) {
                                    Some((kind, message)) => LaneVerdict::Abort { kind, message },
                                    None => verdict,
                                }
                            }
                            other => other,
                        };
                        apply_lane_verdict(client, request, capture, &mut relay, verdict);
                    }));
                }
                for handle in handles {
                    let _ = handle.join();
                }
            });
        }
        watch.stop();
        if trace {
            serve_err!(
                "[ wave ] id {wave_id} lanes {lane_count} send_us {} continuous stream",
                start.elapsed().as_micros()
            );
            if let Some(hold) = hold {
                trace_front_hold(wave_id, hold, lane_count, "continuous stream");
            }
        }
        Ok(lane_count)
    })
}

/// Whether the peer has closed its write side. `MSG_PEEK | MSG_DONTWAIT` reads
/// no bytes and does not change the socket's blocking mode; `Ok(0)` is EOF.
pub(super) fn peer_closed(stream: &TcpStream) -> bool {
    use std::os::fd::AsRawFd;
    let mut byte = 0u8;
    // SAFETY: `stream` owns a live socket descriptor for the whole call;
    // `&mut byte` is a valid one-byte buffer and the length argument is 1.
    // `MSG_PEEK` writes only into that byte and consumes nothing, and
    // `MSG_DONTWAIT` cannot block.
    let n = unsafe {
        libc::recv(
            stream.as_raw_fd(),
            (&mut byte as *mut u8).cast(),
            1,
            libc::MSG_PEEK | libc::MSG_DONTWAIT,
        )
    };
    if n == 0 {
        return true;
    }
    if n > 0 {
        return false;
    }
    let error = std::io::Error::last_os_error();
    !matches!(
        error.kind(),
        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
    )
}

#[cfg(test)]
mod cancel_watch_tests {
    use super::*;

    const WATCHDOG: Duration = Duration::from_secs(30);

    #[test]
    fn cancel_watch_wakes_immediately_on_stop_and_guard_drop() {
        let (ready, waiting) = std::sync::mpsc::channel();
        let watch = Arc::new(CancelWatch {
            before_wait: Some(ready),
            ..CancelWatch::new()
        });
        let (done, finished) = std::sync::mpsc::channel();
        let watcher = Arc::clone(&watch);
        let handle = std::thread::spawn(move || {
            // Exercise the notification, not periodic timeout fallback.
            let stopped = watcher.wait_stop(Duration::MAX);
            done.send(stopped).unwrap();
        });
        waiting.recv_timeout(WATCHDOG).expect("entered wait_stop");
        drop(CancelWatchGuard(&watch));
        assert!(finished.recv_timeout(WATCHDOG).expect("guard woke waiter"));
        handle.join().expect("watcher join");
    }

    #[test]
    fn cancel_watch_detects_disconnect_once_and_ignores_trailing_bytes() {
        use std::io::Write as _;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut clients = Vec::with_capacity(4);
        let mut watched = Vec::with_capacity(4);
        for lane in 0..4usize {
            let c = std::net::TcpStream::connect(addr).unwrap();
            let (s, _) = listener.accept().unwrap();
            clients.push(Some(c));
            watched.push((lane, s));
        }
        // The trailing bytes are readable before the watcher's first scan.
        // Keep that socket open throughout: only lane 2 may be reported.
        clients[1]
            .as_mut()
            .unwrap()
            .write_all(b"pipelined")
            .unwrap();
        assert_eq!(watched[1].1.peek(&mut [0]).unwrap(), 1);
        let (ready, waiting) = std::sync::mpsc::channel();
        let watch = Arc::new(CancelWatch {
            before_wait: Some(ready),
            ..CancelWatch::new()
        });
        let (seen, observed) = std::sync::mpsc::channel();
        let (resume, acknowledged) = std::sync::mpsc::channel();
        let watcher = Arc::clone(&watch);
        let handle = std::thread::spawn(move || {
            watcher.watch_disconnects(&watched, |lane| {
                seen.send(lane).unwrap();
                acknowledged.recv().expect("acknowledge disconnect");
            });
        });
        let _guard = CancelWatchGuard(&watch);
        waiting
            .recv_timeout(WATCHDOG)
            .expect("initial scan complete");
        drop(clients[2].take());
        assert_eq!(observed.recv_timeout(WATCHDOG).expect("disconnect"), 2);
        // Discard any earlier wait entries (fallback polls or interrupted
        // syscalls). The callback cannot return to its next wait until resumed.
        while waiting.try_recv().is_ok() {}
        resume.send(()).unwrap();
        waiting.recv_timeout(WATCHDOG).expect("watch still active");
        watch.stop();
        assert_eq!(
            observed.recv_timeout(WATCHDOG),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected),
            "stop must end the watch without another disconnect"
        );
        handle.join().expect("watcher join");
    }

    #[test]
    fn drain_ready_and_wait_companions_preserve_fifo_order_across_interleaved_routes() {
        struct ScriptedIo {
            now: Instant,
            items: std::collections::VecDeque<Incoming>,
        }
        impl WaveIo for ScriptedIo {
            fn now(&self) -> Instant {
                self.now
            }
            fn busy(&self) -> bool {
                false
            }
            fn pending_heads(&self) -> usize {
                0
            }
            fn try_recv(&mut self) -> Option<Incoming> {
                self.items.pop_front()
            }
            fn recv(&mut self) -> WaveWake {
                self.items
                    .pop_front()
                    .map_or(WaveWake::Disconnected, WaveWake::Item)
            }
            fn recv_until(&mut self, _deadline: Instant) -> WaveWake {
                self.items
                    .pop_front()
                    .map_or(WaveWake::Timeout, WaveWake::Item)
            }
            fn sleep_until(&mut self, _deadline: Instant) {}
        }

        let now = Instant::now();
        let make = |id: u8, path: &str| Incoming {
            stream: ClientStream::Sink(TestSink::default()),
            request: Request {
                method: "POST".into(),
                path: path.into(),
                headers: Vec::new(),
                body: vec![id],
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            },
            head_at: now,
            _lane: crate::serve::drain::Lane::untracked(),
            capture: None,
        };

        // Case 1: deferred has more matching items than width (stops at width, keeps remainder in order).
        let mut deferred = std::collections::VecDeque::from(vec![
            make(1, "/other"),
            make(2, "/chat"),
            make(3, "/other"),
            make(4, "/chat"),
            make(5, "/chat"),
            make(6, "/other"),
        ]);
        let mut io = ScriptedIo {
            now,
            items: std::collections::VecDeque::from(vec![make(7, "/chat")]),
        };
        let mut wave = Vec::new();
        drain_ready(&mut io, &mut deferred, &mut wave, 2, "/chat");
        let wave_ids: Vec<u8> = wave.iter().map(|i| i.request.body[0]).collect();
        let def_ids: Vec<u8> = deferred.iter().map(|i| i.request.body[0]).collect();
        assert_eq!(wave_ids, vec![2, 4]);
        assert_eq!(def_ids, vec![1, 3, 5, 6]);
        assert_eq!(io.items.len(), 1);

        // Case 2: wait_companions drains remaining deferred matches then pulls from io,
        // parking non-matching io items in order.
        let mut io2 = ScriptedIo {
            now,
            items: std::collections::VecDeque::from(vec![
                make(8, "/other"),
                make(9, "/chat"),
                make(10, "/other"),
                make(11, "/chat"),
            ]),
        };
        let mut wave2 = Vec::new();
        wait_companions(
            &mut io2,
            &mut deferred,
            &mut wave2,
            3,
            "/chat",
            now + Duration::from_secs(1),
        );
        let wave2_ids: Vec<u8> = wave2.iter().map(|i| i.request.body[0]).collect();
        let def2_ids: Vec<u8> = deferred.iter().map(|i| i.request.body[0]).collect();
        assert_eq!(wave2_ids, vec![5, 9, 11]);
        assert_eq!(def2_ids, vec![1, 3, 6, 8, 10]);
    }
}
