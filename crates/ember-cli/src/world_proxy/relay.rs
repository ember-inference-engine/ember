//! Rank relay: wave sends, lane connections, the SSE relay, rank reads and
//! response-head parsing.

use super::*;
/// Open one connection per lane and write the whole continuous cohort to one
/// rank, in lane order. Unlike [`send_wave_requests`], every cohort is tagged,
/// even a one-lane one: an untagged single request takes the rank's serial path
/// and can never join a running wave. The returned streams are in lane order.
pub(super) fn send_wave_continuous_streams<R: std::borrow::Borrow<Request>>(
    port: u16,
    requests: &[R],
    wave_id: u64,
) -> Result<Vec<TcpStream>, String> {
    send_wave_continuous_streams_with_timeout(port, requests, wave_id, LANE_WRITE_TIMEOUT)
}

/// [`send_wave_continuous_streams`] with an explicit write-progress bound,
/// mirroring [`send_wave_requests_with_timeout`] for the continuous front.
pub(super) fn send_wave_continuous_streams_with_timeout<R: std::borrow::Borrow<Request>>(
    port: u16,
    requests: &[R],
    wave_id: u64,
    write_timeout: Duration,
) -> Result<Vec<TcpStream>, String> {
    send_wave_requests_inner(port, requests, wave_id, write_timeout, None)
}

#[cfg(test)]
std::thread_local! {
    // One-shot observation on just the dispatch thread running the cancellation test.
    pub(super) static CONTINUOUS_READ_STARTED: std::cell::Cell<Option<std::sync::mpsc::Sender<()>>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(all(test, target_os = "linux"))]
std::thread_local! {
    static WAVE_MUX_WAIT_SCANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(all(test, target_os = "linux"))]
fn reset_wave_mux_wait_scans() {
    WAVE_MUX_WAIT_SCANS.with(|c| c.set(0));
}

#[cfg(all(test, target_os = "linux"))]
fn wave_mux_wait_scans() -> usize {
    WAVE_MUX_WAIT_SCANS.with(std::cell::Cell::get)
}

#[cfg(unix)]
#[inline]
fn note_wave_mux_wait_scans(n: usize) {
    #[cfg(all(test, target_os = "linux"))]
    WAVE_MUX_WAIT_SCANS.with(|c| c.set(c.get().saturating_add(n)));
    #[cfg(not(all(test, target_os = "linux")))]
    let _ = n;
}

#[cfg(target_os = "linux")]
const WAVE_EPOLL_BATCH: usize = 256;

#[cfg(target_os = "linux")]
fn create_wave_epoll() -> Option<std::os::fd::OwnedFd> {
    use std::os::fd::FromRawFd;
    // SAFETY: `epoll_create1` takes plain integer flags and returns a new owned fd or -1.
    let fd = unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) };
    if fd < 0 {
        return None;
    }
    // SAFETY: `fd >= 0` is a freshly created file descriptor owned by this scope.
    Some(unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) })
}

#[cfg(target_os = "linux")]
fn wave_epoll_add(
    epfd: std::os::fd::RawFd,
    fd: std::os::fd::RawFd,
    events: u32,
    token: u64,
) -> bool {
    let mut ev = libc::epoll_event { events, u64: token };
    // SAFETY: `ev` is an initialized `epoll_event` and `epfd`/`fd` are live open descriptors.
    if unsafe { libc::epoll_ctl(epfd, libc::EPOLL_CTL_ADD, fd, &mut ev) } == 0 {
        return true;
    }
    if std::io::Error::last_os_error().raw_os_error() == Some(libc::EEXIST) {
        // SAFETY: `fd` is already registered on `epfd`; update its event mask and token.
        return unsafe { libc::epoll_ctl(epfd, libc::EPOLL_CTL_MOD, fd, &mut ev) } == 0;
    }
    false
}

#[cfg(target_os = "linux")]
fn wave_epoll_del(epfd: std::os::fd::RawFd, fd: std::os::fd::RawFd) {
    // SAFETY: deleting an fd registered on `epfd`; Linux ignores the event pointer on DEL.
    unsafe {
        libc::epoll_ctl(epfd, libc::EPOLL_CTL_DEL, fd, std::ptr::null_mut());
    }
}

/// Fixed-size intrusive doubly-linked LRU tracking open lanes ordered by
/// monotonic `last_progress` in O(1) without per-wakeup heap allocations.
#[cfg(target_os = "linux")]
struct ProgressLru {
    prev: Vec<usize>,
    next: Vec<usize>,
    in_list: Vec<bool>,
    head: usize,
    tail: usize,
    len: usize,
}

#[cfg(target_os = "linux")]
impl ProgressLru {
    const NONE: usize = usize::MAX;

    fn new(n: usize) -> Self {
        if n == 0 {
            return Self {
                prev: Vec::new(),
                next: Vec::new(),
                in_list: Vec::new(),
                head: Self::NONE,
                tail: Self::NONE,
                len: 0,
            };
        }
        let mut prev = Vec::with_capacity(n);
        let mut next = Vec::with_capacity(n);
        for i in 0..n {
            prev.push(if i == 0 { Self::NONE } else { i - 1 });
            next.push(if i + 1 == n { Self::NONE } else { i + 1 });
        }
        Self {
            prev,
            next,
            in_list: vec![true; n],
            head: 0,
            tail: n - 1,
            len: n,
        }
    }

    #[inline]
    fn remove(&mut self, i: usize) {
        if !self.in_list[i] {
            return;
        }
        self.in_list[i] = false;
        let p = self.prev[i];
        let n = self.next[i];
        if p != Self::NONE {
            self.next[p] = n;
        } else {
            self.head = n;
        }
        if n != Self::NONE {
            self.prev[n] = p;
        } else {
            self.tail = p;
        }
        self.prev[i] = Self::NONE;
        self.next[i] = Self::NONE;
        self.len -= 1;
    }

    #[inline]
    fn move_to_back(&mut self, i: usize) {
        if !self.in_list[i] || self.tail == i {
            return;
        }
        let p = self.prev[i];
        let n = self.next[i];
        if p != Self::NONE {
            self.next[p] = n;
        } else {
            self.head = n;
        }
        self.prev[n] = p;
        let old_tail = self.tail;
        self.next[old_tail] = i;
        self.prev[i] = old_tail;
        self.next[i] = Self::NONE;
        self.tail = i;
    }
}

/// The continuous form of [`send_wave`]: always tag the wave (even a one-lane
/// cohort must reach `take_queued_wave` on the rank), and treat a canceled
/// lane's missing response as absence rather than a rank failure.
pub(super) fn send_wave_continuous<R: std::borrow::Borrow<Request>>(
    port: u16,
    requests: &[R],
    wave_id: u64,
    admission: &crate::continuous::WorldAdmission,
) -> Result<Vec<Option<Response>>, String> {
    let streams = send_wave_continuous_streams(port, requests, wave_id)?;
    #[cfg(unix)]
    if streams.len() > 1 {
        #[cfg(test)]
        if let Some(started) = CONTINUOUS_READ_STARTED.take() {
            started.send(()).expect("observe the lane read");
        }
        return read_wave_streams_poll(port, streams, REQUEST_TIMEOUT, Some((wave_id, admission)));
    }
    let mut responses = Vec::with_capacity(streams.len());
    for (lane, mut stream) in streams.into_iter().enumerate() {
        let key = crate::continuous::LaneKey::new(wave_id, lane);
        let mut raw = Vec::with_capacity(4096);
        // Cancellation is checked when a response is *missing*, not before the
        // blocking read. A canceled lane's rank drops its stream at a boundary,
        // possibly after this loop sampled the mask: asking once up front turned
        // that legitimate EOF into "response has no header terminator" and
        // aborted the whole world. `cancel` is monotonic and the wave's record
        // outlives this read, so the post-read check sees every cancellation
        // the rank could have acted on.
        #[cfg(test)]
        if let Some(started) = CONTINUOUS_READ_STARTED.take() {
            started.send(()).expect("observe the lane read");
        }
        match stream.read_to_end(&mut raw) {
            Ok(_) => match parse_response(raw) {
                Ok(response) => responses.push(Some(response)),
                Err(_error) if admission.is_canceled(key) => responses.push(None),
                Err(error) => return Err(format!("rank port {port}: {error}")),
            },
            Err(_error) if admission.is_canceled(key) => responses.push(None),
            Err(error) => return Err(format!("read from rank port {port}: {error}")),
        }
    }
    Ok(responses)
}

/// Write all of a wave's requests to one rank, then read all of its responses.
/// Writing first is what lets the rank's admission see the complete lane set;
/// reading in request order lets the caller compare the same lane across ranks.
pub(super) fn send_wave<R: std::borrow::Borrow<Request>>(
    port: u16,
    requests: &[R],
    wave_id: u64,
) -> Result<Vec<Response>, String> {
    let streams = send_wave_requests(port, requests, wave_id)?;
    #[cfg(unix)]
    if streams.len() > 1 {
        let out = read_wave_streams_poll(port, streams, REQUEST_TIMEOUT, None)?;
        return out
            .into_iter()
            .map(|opt| opt.ok_or_else(|| format!("rank port {port}: missing lane response")))
            .collect();
    }
    let mut responses = Vec::with_capacity(streams.len());
    for mut stream in streams {
        let mut raw = Vec::with_capacity(4096);
        stream
            .read_to_end(&mut raw)
            .map_err(|e| format!("read from rank port {port}: {e}"))?;
        responses.push(parse_response(raw).map_err(|e| format!("rank port {port}: {e}"))?);
    }
    Ok(responses)
}

/// Open one connection per lane and write the whole wave to one rank, in lane
/// order. The returned streams are positioned to read that rank's responses for
/// the same lanes: the caller may drain them immediately (buffered) or relay
/// them as they arrive (streaming).
pub(super) fn send_wave_requests<R: std::borrow::Borrow<Request>>(
    port: u16,
    requests: &[R],
    wave_id: u64,
) -> Result<Vec<TcpStream>, String> {
    send_wave_requests_with_timeout(port, requests, wave_id, LANE_WRITE_TIMEOUT)
}

/// [`send_wave_requests`] with per-lane canonical stamps supplied out-of-band
/// so a borrowed lane slice needs no body clone.
pub(super) fn send_wave_requests_stamped<R: std::borrow::Borrow<Request>>(
    port: u16,
    requests: &[R],
    wave_id: u64,
    stamps: &[String],
) -> Result<Vec<TcpStream>, String> {
    send_wave_requests_inner(port, requests, wave_id, LANE_WRITE_TIMEOUT, Some(stamps))
}

/// [`send_wave_requests`] with an explicit write-progress bound. The test
/// harness uses a short one; production always passes [`LANE_WRITE_TIMEOUT`].
pub(super) fn send_wave_requests_with_timeout<R: std::borrow::Borrow<Request>>(
    port: u16,
    requests: &[R],
    wave_id: u64,
    write_timeout: Duration,
) -> Result<Vec<TcpStream>, String> {
    send_wave_requests_inner(port, requests, wave_id, write_timeout, None)
}

fn send_wave_requests_inner<R: std::borrow::Borrow<Request>>(
    port: u16,
    requests: &[R],
    wave_id: u64,
    write_timeout: Duration,
    stamps: Option<&[String]>,
) -> Result<Vec<TcpStream>, String> {
    let mut streams = Vec::with_capacity(requests.len());
    let mut head_buf = Vec::with_capacity(512);
    for (lane, request) in requests.iter().enumerate() {
        let mut stream = connect_rank_lane(port)?;
        stream
            .set_read_timeout(Some(REQUEST_TIMEOUT))
            .map_err(|e| e.to_string())?;
        stream
            .set_write_timeout(Some(write_timeout))
            .map_err(|e| e.to_string())?;
        // Every front cohort carries its tag, including a one-lane cohort. An
        // untagged single lane takes the rank's single-request path, and under
        // a world that path forces `allow_hit = false` (there is no wave plan
        // to decide the restore), so a lane every rank could restore ran a
        // full prefill. The acceptance replay's 26 `plan` misses were exactly
        // the 22 warm-up and 4 measured one-lane cohorts. A tagged one-lane
        // cohort reaches `take_queued_wave` and gets the same per-lane
        // admission plan as any larger wave.
        let wave = WaveHeaders {
            tag: crate::serve::WaveTag {
                id: wave_id,
                lane,
                lanes: requests.len(),
            },
            join_epoch: None,
            stamp_override: stamps.and_then(|all| all.get(lane)).map(String::as_str),
        };
        write_rank_request(
            &mut stream,
            port,
            request.borrow(),
            Some(wave),
            &mut head_buf,
        )
        .map_err(|e| format!("write to rank port {port}: {e}"))?;
        streams.push(stream);
    }
    Ok(streams)
}

/// Extract a declared `Content-Length` from a completed HTTP response header
/// block, bounded at [`MAX_BODY`] so a malformed header cannot over-reserve.
#[cfg(unix)]
fn declared_response_body_len(head: &[u8]) -> Option<usize> {
    let text = std::str::from_utf8(head).ok()?;
    for line in text.split("\r\n").skip(1) {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if name.trim().eq_ignore_ascii_case("content-length") {
            let len = value.trim().parse::<usize>().ok()?;
            return Some(len.min(MAX_BODY));
        }
    }
    None
}

/// Drain every lane's buffered response from one rank concurrently via
/// non-blocking `libc::poll(2)` while returning results in strict `0..len`
/// lane order.
///
/// Prevents short/finished lanes from waiting behind a slower earlier lane's
/// blocking `read_to_end`, avoids responder socket backpressure, pre-reserves
/// each lane's response buffer once its `Content-Length` header arrives, and
/// honors mid-read continuous cancellation per lane.
#[cfg(unix)]
fn read_wave_streams_poll(
    port: u16,
    streams: Vec<TcpStream>,
    read_timeout: Duration,
    cancel: Option<(u64, &crate::continuous::WorldAdmission)>,
) -> Result<Vec<Option<Response>>, String> {
    use std::os::fd::AsRawFd;

    struct ReadSlot {
        stream: Option<TcpStream>,
        raw: Vec<u8>,
        scan_from: usize,
        header_seen: bool,
        last_progress: Instant,
    }

    let is_canceled = |lane: usize| {
        cancel.is_some_and(|(wave_id, admission)| {
            admission.is_canceled(crate::continuous::LaneKey::new(wave_id, lane))
        })
    };

    let now = Instant::now();
    let mut states: Vec<ReadSlot> = Vec::with_capacity(streams.len());
    for stream in streams {
        stream.set_nonblocking(true).map_err(|e| e.to_string())?;
        states.push(ReadSlot {
            stream: Some(stream),
            raw: Vec::with_capacity(4096),
            scan_from: 0,
            header_seen: false,
            last_progress: now,
        });
    }
    let mut out: Vec<Option<Response>> = (0..states.len()).map(|_| None).collect();
    if states.is_empty() {
        return Ok(out);
    }
    let mut chunk = [0u8; 32 * 1024];

    #[cfg(target_os = "linux")]
    if let Some(epfd) = create_wave_epoll() {
        let epfd_raw = epfd.as_raw_fd();
        let mut all_added = true;
        for (lane, state) in states.iter().enumerate() {
            if let Some(ref stream) = state.stream {
                if !wave_epoll_add(
                    epfd_raw,
                    stream.as_raw_fd(),
                    libc::EPOLLIN as u32,
                    lane as u64,
                ) {
                    all_added = false;
                    break;
                }
            }
        }
        if all_added {
            let mut lru = ProgressLru::new(states.len());
            let mut events = vec![
                libc::epoll_event { events: 0, u64: 0 };
                states.len().clamp(1, WAVE_EPOLL_BATCH)
            ];
            while lru.len > 0 {
                let now = Instant::now();
                while lru.head != ProgressLru::NONE {
                    let head = lru.head;
                    let elapsed = now.saturating_duration_since(states[head].last_progress);
                    if elapsed < read_timeout {
                        break;
                    }
                    if let Some(ref stream) = states[head].stream {
                        wave_epoll_del(epfd_raw, stream.as_raw_fd());
                    }
                    states[head].stream = None;
                    lru.remove(head);
                    if is_canceled(head) {
                        out[head] = None;
                        continue;
                    }
                    return Err(format!("read from rank port {port}: timed out"));
                }
                if lru.len == 0 {
                    break;
                }
                let head = lru.head;
                let elapsed = now.saturating_duration_since(states[head].last_progress);
                let rem = read_timeout.saturating_sub(elapsed);
                let timeout_ms: libc::c_int =
                    rem.as_millis().clamp(1, i32::MAX as u128) as libc::c_int;
                // SAFETY: `epfd_raw` is an open epoll fd owned by `epfd`, and
                // `events` is a live writable buffer of `events.len()` entries.
                let ready = unsafe {
                    libc::epoll_wait(
                        epfd_raw,
                        events.as_mut_ptr(),
                        events.len() as libc::c_int,
                        timeout_ms,
                    )
                };
                if ready < 0 {
                    let err = std::io::Error::last_os_error();
                    if err.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    return Err(format!("read from rank port {port}: {err}"));
                }
                if ready == 0 {
                    continue;
                }
                note_wave_mux_wait_scans(ready as usize);

                let read_at = Instant::now();
                for ev in &events[..(ready as usize)] {
                    let lane = ev.u64 as usize;
                    // Cap reads per wakeup (up to 512 KiB/lane) so one fast lane
                    // cannot starve sibling lanes sharing the same loop.
                    for _ in 0..16 {
                        let read_res = match states[lane].stream.as_mut() {
                            Some(stream) => stream.read(&mut chunk),
                            None => break,
                        };
                        match read_res {
                            Ok(0) => {
                                if let Some(ref stream) = states[lane].stream {
                                    wave_epoll_del(epfd_raw, stream.as_raw_fd());
                                }
                                states[lane].stream = None;
                                lru.remove(lane);
                                let raw = std::mem::take(&mut states[lane].raw);
                                match parse_response(raw) {
                                    Ok(response) => out[lane] = Some(response),
                                    Err(_) if is_canceled(lane) => out[lane] = None,
                                    Err(error) => return Err(format!("rank port {port}: {error}")),
                                }
                                break;
                            }
                            Ok(n) => {
                                let state = &mut states[lane];
                                state.last_progress = read_at;
                                lru.move_to_back(lane);
                                state.raw.extend_from_slice(&chunk[..n]);
                                if !state.header_seen {
                                    if let Some(rel) =
                                        find_header_end(&state.raw[state.scan_from..])
                                    {
                                        let header_end = state.scan_from + rel;
                                        state.header_seen = true;
                                        if let Some(body_len) =
                                            declared_response_body_len(&state.raw[..header_end])
                                        {
                                            let need = (header_end + 4).saturating_add(body_len);
                                            if need > state.raw.len() {
                                                state.raw.reserve(need - state.raw.len());
                                            }
                                        }
                                    } else {
                                        state.scan_from = state.raw.len().saturating_sub(3);
                                    }
                                }
                            }
                            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                            Err(error) => {
                                if let Some(ref stream) = states[lane].stream {
                                    wave_epoll_del(epfd_raw, stream.as_raw_fd());
                                }
                                states[lane].stream = None;
                                lru.remove(lane);
                                if is_canceled(lane) {
                                    out[lane] = None;
                                    break;
                                }
                                return Err(format!("read from rank port {port}: {error}"));
                            }
                        }
                    }
                }
            }
            return Ok(out);
        }
    }

    let mut pollfds: Vec<libc::pollfd> = Vec::with_capacity(states.len());
    let mut active_lanes: Vec<usize> = Vec::with_capacity(states.len());

    loop {
        let now = Instant::now();
        pollfds.clear();
        active_lanes.clear();
        let mut min_remaining: Option<Duration> = None;

        for (lane, state) in states.iter_mut().enumerate() {
            let Some(ref stream) = state.stream else {
                continue;
            };
            let elapsed = now.saturating_duration_since(state.last_progress);
            if elapsed >= read_timeout {
                state.stream = None;
                if is_canceled(lane) {
                    out[lane] = None;
                    continue;
                }
                return Err(format!("read from rank port {port}: timed out"));
            }
            let rem = read_timeout - elapsed;
            min_remaining = Some(min_remaining.map_or(rem, |cur| cur.min(rem)));
            pollfds.push(libc::pollfd {
                fd: stream.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            });
            active_lanes.push(lane);
        }

        if pollfds.is_empty() {
            break;
        }

        let timeout_ms: libc::c_int = match min_remaining {
            None => -1,
            Some(rem) => rem.as_millis().clamp(1, i32::MAX as u128) as libc::c_int,
        };
        // SAFETY: `pollfds` is a live contiguous `Vec<libc::pollfd>` of length
        // `pollfds.len()`, and every `fd` in it is borrowed from an open
        // `TcpStream` owned by `states` for the duration of this call.
        let ready = unsafe {
            libc::poll(
                pollfds.as_mut_ptr(),
                pollfds.len() as libc::nfds_t,
                timeout_ms,
            )
        };
        if ready < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(format!("read from rank port {port}: {err}"));
        }
        if ready == 0 {
            continue;
        }
        note_wave_mux_wait_scans(pollfds.len());

        let read_at = Instant::now();
        for (pfd, &lane) in pollfds.iter().zip(active_lanes.iter()) {
            if pfd.revents == 0 {
                continue;
            }
            if (pfd.revents & libc::POLLNVAL) != 0 {
                states[lane].stream = None;
                if is_canceled(lane) {
                    out[lane] = None;
                    continue;
                }
                return Err(format!(
                    "read from rank port {port}: invalid socket descriptor"
                ));
            }
            // Cap reads per poll wakeup (up to 512 KiB/lane) so one fast lane
            // cannot starve sibling lanes sharing the same poll loop.
            for _ in 0..16 {
                let read_res = match states[lane].stream.as_mut() {
                    Some(stream) => stream.read(&mut chunk),
                    None => break,
                };
                match read_res {
                    Ok(0) => {
                        states[lane].stream = None;
                        let raw = std::mem::take(&mut states[lane].raw);
                        match parse_response(raw) {
                            Ok(response) => out[lane] = Some(response),
                            Err(_) if is_canceled(lane) => out[lane] = None,
                            Err(error) => return Err(format!("rank port {port}: {error}")),
                        }
                        break;
                    }
                    Ok(n) => {
                        let state = &mut states[lane];
                        state.last_progress = read_at;
                        state.raw.extend_from_slice(&chunk[..n]);
                        if !state.header_seen {
                            if let Some(rel) = find_header_end(&state.raw[state.scan_from..]) {
                                let header_end = state.scan_from + rel;
                                state.header_seen = true;
                                if let Some(body_len) =
                                    declared_response_body_len(&state.raw[..header_end])
                                {
                                    let need = (header_end + 4).saturating_add(body_len);
                                    if need > state.raw.len() {
                                        state.raw.reserve(need - state.raw.len());
                                    }
                                }
                            } else {
                                state.scan_from = state.raw.len().saturating_sub(3);
                            }
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(error) => {
                        states[lane].stream = None;
                        if is_canceled(lane) {
                            out[lane] = None;
                            break;
                        }
                        return Err(format!("read from rank port {port}: {error}"));
                    }
                }
            }
        }
    }

    Ok(out)
}

/// Connect one lane socket to a rank with the boot's connect bound.
pub(super) fn connect_rank_lane(port: u16) -> Result<TcpStream, String> {
    let address = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let stream = TcpStream::connect_timeout(&address, LANE_CONNECT_TIMEOUT)
        .map_err(|e| format!("connect to rank port {port}: {e}"))?;
    let _ = stream.set_nodelay(true);
    Ok(stream)
}

/// Answer every client of a wave that will not be published.
///
/// Once SIGINT is received, a lane that cannot be committed is a shutdown
/// refusal, not a world abort: the ranks stopped on the same signal, and the
/// typed `503 server_shutdown` is the answer every protocol can parse.
pub(super) fn publish_wave_error(wave: &mut [Incoming], kind: &str, message: &str) {
    let shutdown = crate::serve::shutdown::requested();
    for item in wave {
        if shutdown {
            write_json_error(
                &mut item.stream,
                503,
                crate::serve::shutdown::CODE,
                crate::serve::shutdown::MESSAGE,
            );
            super::client_capture::mark(item, "shutdown", false);
        } else {
            write_json_error(&mut item.stream, 502, kind, message);
            let end = if kind == "rank_world_disagrees" {
                "world_disagrees"
            } else {
                "error"
            };
            super::client_capture::mark(item, end, false);
        }
    }
}

/// Answer every lane of a wave that a world abort will not publish.
///
/// Same envelope and `kind` as [`publish_wave_error`], but `503` +
/// `Retry-After: 1`: the world is gone and a retry belongs to the replacement.
/// Used only where the abort is already recorded (a send failure, a short rank
/// answer, a witness/policy failure); a metadata-only disagreement with the
/// world still up stays on [`publish_wave_error`]'s `502`. A SIGINT that wins
/// the race keeps the plain shutdown `503` with no retry.
pub(super) fn publish_aborted_wave(wave: &mut [Incoming], kind: &str, message: &str) {
    let shutdown = crate::serve::shutdown::requested();
    for item in wave {
        if shutdown {
            write_json_error(
                &mut item.stream,
                503,
                crate::serve::shutdown::CODE,
                crate::serve::shutdown::MESSAGE,
            );
            super::client_capture::mark(item, "shutdown", false);
        } else {
            write_abort_json_error(&mut item.stream, kind, message);
            super::client_capture::mark(item, "world_abort", false);
        }
    }
}

/// Answer every lane of a wave whose ranks recorded a pre-launch failure.
///
/// Every lane gets the same `503 rank_world_wave_failed` with
/// `Retry-After: 1`; the body carries the record's reason. The world stays up
/// and a retry is a new wave. SIGINT still wins: a lane the drain is ending
/// gets the shutdown refusal exactly as [`publish_wave_error`] would answer it.
pub(super) fn publish_wave_failure(wave: &mut [Incoming], message: &str) {
    for item in wave {
        write_wave_failed_error(&mut item.stream, message);
        super::client_capture::mark(item, "world_wave_failed", false);
    }
}

/// Answer every lane still queued at the front when SIGINT stops it, and
/// return the number answered.
///
/// The accept loop returns at the same flag and drops its sender, so the
/// channel is complete before the collector drains it: `deferred` is what the
/// collector pulled while a cohort was busy, and `rx` is the rest. A lane in
/// either set has never reached a rank, so a typed 503 is its whole answer.
pub(super) fn drain_shutdown_lanes(
    deferred: &mut std::collections::VecDeque<Incoming>,
    rx: &std::sync::mpsc::Receiver<Incoming>,
) -> usize {
    let mut answered = 0usize;
    for mut item in deferred.drain(..) {
        write_json_error(
            &mut item.stream,
            503,
            crate::serve::shutdown::CODE,
            crate::serve::shutdown::MESSAGE,
        );
        super::client_capture::mark(&mut item, "shutdown", false);
        answered += 1;
    }
    while let Ok(mut item) = rx.try_recv() {
        write_json_error(
            &mut item.stream,
            503,
            crate::serve::shutdown::CODE,
            crate::serve::shutdown::MESSAGE,
        );
        super::client_capture::mark(&mut item, "shutdown", false);
        answered += 1;
    }
    answered
}

/// Answer every lane still queued at the front when its world aborted, and
/// return the number answered.
///
/// The predecessor of this drain is [`drain_shutdown_lanes`]: a stop that is
/// not SIGINT used to break the collector without touching `deferred` or the
/// accept channel, so a queued lane's connection was closed by the dropped
/// sink with a bare FIN (table row W43). Each lane now gets its route's typed
/// `503 Retry-After: 1 rank_world_aborted` before that close, with the abort
/// reason, exactly as a dispatched lane gets it from
/// [`publish_aborted_wave`]. The envelope is the lane's own: an Anthropic
/// Messages lane gets `{"type":"error"}`, every other route the front's
/// `rank_world_error` body.
///
/// `rx` is drained only after the accept loop returned and its workers were
/// joined (see [`AcceptedConnections::stop`]), so no sink clone can hand over
/// another lane after this returns.
pub(super) fn drain_aborted_lanes(
    deferred: &mut std::collections::VecDeque<Incoming>,
    rx: &std::sync::mpsc::Receiver<Incoming>,
    reason: &str,
) -> usize {
    let mut answered = 0usize;
    for mut item in deferred.drain(..) {
        answer_aborted_lane(&mut item, reason);
        answered += 1;
    }
    while let Ok(mut item) = rx.try_recv() {
        answer_aborted_lane(&mut item, reason);
        answered += 1;
    }
    answered
}

/// Answer a formed cohort that never reached a rank because the abort caught
/// its announcement: the same typed answer a queued lane gets (W43), in each
/// lane's envelope. Without this the cohort's lanes were dropped unanswered.
pub(super) fn publish_queued_abort(wave: &mut [Incoming], reason: &str) {
    for item in wave {
        answer_aborted_lane(item, reason);
    }
}

/// Write one queued lane's typed abort answer in its route's envelope.
fn answer_aborted_lane(item: &mut Incoming, reason: &str) {
    let protocol = crate::protocols::WireProtocol::from_path(&item.request.path);
    write_lane_abort_error(&mut item.stream, protocol, "rank_world_aborted", reason);
    super::client_capture::mark(item, "world_abort", false);
}

/// One lane of a streaming wave: the client it publishes to and its request.
/// Generic over the sink so the production socket and the test sink share the
/// same relay.
pub(super) struct StreamLane<'a, W: Write> {
    pub(super) client: &'a mut W,
    pub(super) request: &'a Request,
    /// The public-wire capture for this lane, when the front has a journal.
    /// The transport writes its terminal verdict here; this module never
    /// infers one from model output.
    pub(super) capture: Option<&'a mut super::client_capture::IncomingCapture>,
}

/// One lane's rank answers and the state of that lane's client stream.
pub(super) struct LaneRelay {
    /// Rank responses in rank order; empty or short when `error` is set.
    pub(super) responses: Vec<Response>,
    /// The first rank failure for this lane, if any.
    pub(super) error: Option<(usize, String)>,
    /// Whether the client response already started (a 200 SSE header went out).
    pub(super) started: bool,
    /// Commit suffix withheld until the ranks agree. Responses includes the
    /// first dispatchable tool event and everything after it, in wire order.
    pub(super) held_commit: Vec<u8>,
    /// Responses events forwarded (keep-alives do not consume a sequence).
    pub(super) next_sequence: u64,
    /// A client write failed; nothing further may be written to that lane.
    pub(super) broken: bool,
    /// [`publish_stream_error`] already wrote this lane's one terminal error
    /// answer: a 502 status line before the stream started, or one SSE error
    /// frame after. A second abort publish must not append another, and the
    /// publish tail must not follow a frame with the commit block.
    pub(super) failed_frame: bool,
}

impl LaneRelay {
    pub(super) fn failed(rank: usize, error: String) -> Self {
        Self {
            responses: Vec::new(),
            error: Some((rank, error)),
            started: false,
            held_commit: Vec::new(),
            next_sequence: 0,
            broken: false,
            failed_frame: false,
        }
    }
}

/// Mark one lane's public capture with the transport's terminal verdict.
fn mark_capture<W: Write>(lane: &mut StreamLane<'_, W>, end: &'static str, complete: bool) {
    if let Some(capture) = lane.capture.as_deref_mut() {
        capture.mark(end, complete);
    }
}

/// The end token one typed stream error names. The transport picks this from
/// the branch it took, never from response text.
fn error_end(kind: &str, aborted: bool) -> &'static str {
    if crate::serve::shutdown::requested() {
        return "shutdown";
    }
    match (aborted, kind) {
        (true, "rank_world_aborted") => "world_abort",
        (true, "rank_world_disagrees") => "world_disagrees",
        (true, "rank_world_unverified") => "world_unverified",
        (true, "rank_world_wave_failed") => "world_wave_failed",
        (false, "rank_world_disagrees") => "world_disagrees",
        (false, "rank_world_unverified") => "world_unverified",
        (false, "rank_world_wave_failed") => "world_wave_failed",
        (false, "rank_world_error") => "rank_error",
        _ => "error",
    }
}

/// Dispatch a wave that has at least one streaming lane.
pub(super) fn dispatch_stream_wave(
    mut wave: Vec<Incoming>,
    ports: &[u16],
    world: &RankWorld,
) -> anyhow::Result<()> {
    debug_assert!(
        wave.iter()
            .all(|item| !item.request.stream || item.request.relays_stream()),
        "an unrelayed stream must be buffered before it reaches the SSE relay"
    );
    let mut lanes: Vec<StreamLane<'_, ClientStream>> = wave
        .iter_mut()
        .map(|item| {
            let Incoming {
                stream,
                request,
                capture,
                ..
            } = item;
            StreamLane {
                client: stream,
                request,
                capture: capture.as_mut(),
            }
        })
        .collect();
    #[cfg(unix)]
    {
        stream_wave_with_relays(&mut lanes, ports, world, |lanes, lane_streams, commits| {
            let publish = vec![true; lanes.len()];
            let mut clients: Vec<Option<&mut ClientStream>> = lanes
                .iter_mut()
                .map(|lane| Some(&mut *lane.client))
                .collect();
            let mut relays: Vec<Option<LaneRelay>> = (0..clients.len()).map(|_| None).collect();
            relay_wave_poll_clients(
                lane_streams,
                ports,
                commits,
                &publish,
                &mut clients,
                |lane, _client, relay| {
                    relays[lane] = Some(relay);
                },
            );
            relays
                .into_iter()
                .map(|r| {
                    r.unwrap_or_else(|| {
                        LaneRelay::failed(0, "multiplexed lane relay did not complete".to_string())
                    })
                })
                .collect()
        })
    }
    #[cfg(not(unix))]
    {
        stream_wave(&mut lanes, ports, world)
    }
}

/// Relay every lane of a wave to the client, then publish only when the whole
/// world agreed.
///
/// A streaming lane's SSE frames go out as they arrive, because a token the
/// client can read before commit is the point of streaming. Only the lane's
/// commit block ([`StreamCommit`]) is withheld: it is the client's success
/// signal, and it is written only after every rank agreed on the frames and on
/// the completion record digest. A lane whose client stopped reading keeps its
/// rank sockets drained to EOF so a slow client never back-pressures the ranks.
pub(super) fn stream_wave<W: Write + Send>(
    lanes: &mut [StreamLane<'_, W>],
    ports: &[u16],
    world: &RankWorld,
) -> anyhow::Result<()> {
    stream_wave_with_relays(lanes, ports, world, |lanes, lane_streams, commits| {
        if lanes.len() == 1 {
            let mut lane_streams = lane_streams;
            let streams = lane_streams.pop().unwrap_or_default();
            return vec![relay_lane(
                streams,
                ports,
                commits[0],
                true,
                lanes[0].client,
            )];
        }
        std::thread::scope(|scope| {
            let handles: Vec<_> = lanes
                .iter_mut()
                .zip(lane_streams)
                .enumerate()
                .map(|(lane, (item, streams))| {
                    let client = &mut *item.client;
                    let lane_commit = commits[lane];
                    scope.spawn(move || relay_lane(streams, ports, lane_commit, true, client))
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle.join().unwrap_or_else(|_| {
                        LaneRelay::failed(0, "lane relay thread panicked".to_string())
                    })
                })
                .collect()
        })
    })
}

fn stream_wave_with_relays<W: Write + Send>(
    lanes: &mut [StreamLane<'_, W>],
    ports: &[u16],
    world: &RankWorld,
    relay_lanes: impl FnOnce(
        &mut [StreamLane<'_, W>],
        Vec<Vec<TcpStream>>,
        &[Option<StreamCommit>],
    ) -> Vec<LaneRelay>,
) -> anyhow::Result<()> {
    let wave_id = NEXT_WAVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let _forget = ForgetWaveOnDrop(world, wave_id);
    let wave_start = Instant::now();
    let stamps = make_wave_stamps(lanes.len(), wave_id);
    for (lane, stamp) in lanes.iter_mut().zip(&stamps) {
        if let Some(capture) = lane.capture.as_deref_mut() {
            capture.set_stamp(Some(stamp.as_str()));
        }
    }
    let lane_count = lanes.len();
    let write_results: Vec<Result<Vec<TcpStream>, (usize, String)>> = {
        let request_refs: Vec<&Request> = lanes.iter().map(|lane| lane.request).collect();
        std::thread::scope(|scope| {
            let handles: Vec<_> = ports
                .iter()
                .enumerate()
                .map(|(rank, port)| {
                    let request_refs = &request_refs;
                    let stamps = &stamps;
                    scope.spawn(move || {
                        send_wave_requests_stamped(*port, request_refs, wave_id, stamps)
                            .map_err(|error| (rank, error))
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
    let mut rank_streams = Vec::with_capacity(ports.len());
    for entry in write_results {
        match entry {
            Ok(streams) => rank_streams.push(streams),
            Err((rank, error)) => {
                world.abort(rank, format!("rank request failed: {error}"));
                let message = format!("rank {rank} did not answer: {error}; no text was published");
                for lane in lanes.iter_mut() {
                    write_lane_abort_error(
                        lane.client,
                        crate::protocols::WireProtocol::from_path(&lane.request.path),
                        "rank_world_aborted",
                        &message,
                    );
                    mark_capture(lane, "world_abort", false);
                }
                return Ok(());
            }
        }
    }
    // The write phase returned rank-major streams; a lane thread owns one
    // connection per rank, so transpose to lane-major first.
    let mut lane_streams: Vec<Vec<TcpStream>> = (0..lane_count)
        .map(|_| Vec::with_capacity(ports.len()))
        .collect();
    for mut per_rank in rank_streams {
        for (lane, stream) in per_rank.drain(..).enumerate() {
            lane_streams[lane].push(stream);
        }
    }
    // The commit block each relayed lane withholds until the wave agrees;
    // `None` is a lane the front compares whole (`compare_lane`'s flag).
    let commits: Vec<Option<StreamCommit>> = lanes
        .iter()
        .map(|lane| {
            lane.request
                .relays_stream()
                .then(|| StreamCommit::of(&lane.request.path))
        })
        .collect();
    debug_assert!(
        lanes
            .iter()
            .all(|lane| !lane.request.stream || lane.request.relays_stream()),
        "an unrelayed stream must be buffered before it reaches stream_wave"
    );
    let mut relays: Vec<LaneRelay> = relay_lanes(lanes, lane_streams, &commits);
    let send_us = wave_start.elapsed().as_micros();
    // Owned: the copy must not keep `relays` borrowed, because the abort
    // publish below needs it mutably to record the one terminal frame.
    let any_broken = relays.iter().any(|relay| relay.broken);
    let worst = relays
        .iter()
        .filter(|relay| !relay.broken)
        .filter_map(|relay| relay.error.as_ref())
        .min_by_key(|entry| entry.0)
        .map(|(rank, error)| (*rank, error.clone()));
    if let Some((rank, error)) = worst {
        world.abort(rank, format!("rank request failed: {error}"));
        publish_aborted_stream_error(
            lanes,
            &mut relays,
            "rank_world_aborted",
            &format!("rank {rank} did not answer: {error}; no text was published"),
        );
        return Ok(());
    }
    if relays
        .iter()
        .filter(|relay| !relay.broken)
        .any(|relay| relay.responses.len() != ports.len())
    {
        world.abort(0, "a rank answered fewer requests than its wave carried");
        publish_aborted_stream_error(
            lanes,
            &mut relays,
            "rank_world_aborted",
            "a rank answered fewer requests than its wave carried; no text was published",
        );
        return Ok(());
    }
    let verify_start = Instant::now();
    let published = relays.iter().any(|relay| relay.started);
    // A client-gone lane has no response to prove; it must not make a sibling's
    // wave-wide record witness read a table that lacks that lane.
    let all_ok = !any_broken
        && relays.iter().all(|relay| {
            relay
                .responses
                .iter()
                .all(|response| response.status == 200)
        });
    // A wave failure record may replace the abort only when no lane on any
    // rank was answered 200 (and nothing was published): a 200 proves a
    // launch, so the record's symmetric-work guarantee does not hold.
    let any_200 = relays.iter().any(|relay| {
        relay
            .responses
            .iter()
            .any(|response| response.status == 200)
    });
    // Scan every lane for a decodable difference while remembering the lanes
    // whose bodies cannot be compared: an undecodable sibling never masks a
    // real difference, whatever the rank order.
    let mut unverified: Vec<Option<(usize, String)>> = vec![None; lane_count];
    let mut divergence = None;
    for (lane, relay) in relays.iter().enumerate() {
        let Some(first) = relay.responses.first() else {
            continue;
        };
        match compare_lane(
            first,
            relay.responses.iter().enumerate().skip(1),
            commits[lane].is_some(),
        ) {
            LaneComparison::Agree => {}
            LaneComparison::Differs { ranks } => {
                let (rank, site) = ranks.first().expect("a differing lane has a rank");
                let rank = *rank;
                let response = &relay.responses[rank];
                divergence = Some((
                    lane,
                    rank,
                    response.status,
                    first.status,
                    response.body().len(),
                    first.body().len(),
                    site.clone(),
                ));
                break;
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
    if let Some((lane, rank, status, first_status, body_len, first_len, path)) = divergence {
        let message =
            format!("rank {rank} disagreed with rank 0 on wave lane {lane}; no text was published");
        if let Some(reason) = recorded_wave_failure(world, wave_id, any_200) {
            serve_err!(
                "[  warn  ] Rank wave failed.  rank {rank} wave lane {lane} differs at {path} \
                 (status {status} vs {first_status}, published {published}); the ranks recorded \
                 a pre-launch failure for wave {wave_id}, so only that wave fails: {reason}"
            );
            publish_stream_wave_failure(lanes, &mut relays, &reason);
            return Ok(());
        }
        match classify_disagreement(ports, world, all_ok, published) {
            Disagreement::MetadataOnly(witness) => {
                serve_err!(
                    "[  warn  ] Rank diverge.  rank {rank} wave lane {lane} differs at \
                     {path}; every rank agrees on record digest {} (frame {}), so the \
                     device state is consistent; the world stays up and the request gets \
                     its typed 502",
                    &witness.digest[..witness.digest.len().min(16)],
                    witness.frame
                );
                publish_stream_error(lanes, &mut relays, "rank_world_disagrees", &message);
            }
            Disagreement::WitnessFailure(failure) => {
                serve_err!(
                    "[  FAIL  ] Rank abort.  rank {rank} wave lane {lane} differs at \
                     {path}; no consistent completion record: {}; the world is aborted",
                    failure.message()
                );
                publish_aborted_stream_error(lanes, &mut relays, failure.kind(), failure.message());
            }
            Disagreement::Abort => {
                serve_err!(
                    "[  FAIL  ] Rank abort.  rank {rank} wave lane {lane} differs at \
                     {path} (status {status} vs {first_status}, published {published}); the \
                     world is aborted"
                );
                world.abort(
                    rank,
                    format!(
                        "rank {rank} response for wave lane {lane} disagrees with rank 0 \
                         at {path} (status {status} vs {first_status}, {body_len} vs \
                         {first_len} bytes)"
                    ),
                );
                publish_aborted_stream_error(lanes, &mut relays, "rank_world_disagrees", &message);
            }
        }
        return Ok(());
    }
    let verify_us = verify_start.elapsed().as_micros();
    let digest_start = Instant::now();
    // A wave-wide witness only exists when every rank answered every lane 200:
    // a per-lane 500 has no publication to compare. Remember whether it ran and
    // agreed, because an undecodable body may only commit on that evidence.
    let mut witnessed = false;
    if !any_broken && relays.iter().all(|relay| relay.responses[0].status == 200) {
        // A record *read* failure may answer only this wave when every lane
        // answered 200 and the bodies agreed: no lane ran work its peers did
        // not run. A started lane gets the one terminal frame (the commit block
        // stays withheld); an unstarted lane gets the retryable 503. An
        // undecodable body keeps the abort.
        let wave_scoped = all_ok && unverified.iter().all(Option::is_none);
        match record_witness(ports, world, wave_scoped) {
            Ok(witness) => {
                witnessed = true;
                serve_out!(
                    "[    OK    ] Rank records.  {} ranks agree on digest {} (frame {}, {} wave lanes, {} bytes of JSON)",
                    witness.ranks,
                    &witness.digest[..witness.digest.len().min(16)],
                    witness.frame,
                    lane_count,
                    relays[0].responses[0].body().len()
                );
            }
            Err(failure) if failure.is_wave_failed() => {
                serve_err!(
                    "[  warn  ] Rank wave failed.  every wave lane's body agreed, but the \
                     completion-record read failed: {}; only this wave fails and the world \
                     stays up",
                    failure.message()
                );
                publish_stream_wave_failure(lanes, &mut relays, failure.message());
                return Ok(());
            }
            Err(failure) => {
                publish_aborted_stream_error(lanes, &mut relays, failure.kind(), failure.message());
                return Ok(());
            }
        }
    }
    let digest_us = digest_start.elapsed().as_micros();
    let publish_start = Instant::now();
    for (lane, (stream_lane, relay)) in lanes.iter_mut().zip(relays.iter_mut()).enumerate() {
        if relay.broken {
            mark_capture(stream_lane, "client_gone", false);
            continue;
        }
        // Every abort path returns from `publish_stream_error`, so a lane that
        // got its terminal error frame cannot reach this publish today; the
        // flag keeps that true if a path ever stops returning.
        if relay.failed_frame {
            continue;
        }
        if let Some((rank, _)) = &unverified[lane] {
            // An unverifiable body is not a content difference: a lane whose
            // header never went out gets one typed 502 and publishes no text.
            if !relay.started {
                write_json_error(
                    stream_lane.client,
                    502,
                    "rank_world_unverified",
                    &format!(
                        "rank {rank} body on wave lane {lane} could not be compared with rank 0; \
                         no text was published"
                    ),
                );
                mark_capture(stream_lane, "world_unverified", false);
                continue;
            }
            // The frames are already out, but the commit block is the success
            // signal: commit only on a wave witness that actually ran and
            // agreed. A mixed wave (a sibling lane that was not 200) skips the
            // witness, so its undecodable lane must fail typed, not claim
            // success.
            if !witnessed {
                write_stream_error(
                    stream_lane,
                    relay,
                    "rank_world_unverified",
                    &format!(
                        "rank {rank} body on wave lane {lane} could not be compared with rank 0 \
                         and no completion-record witness covers this wave; the stream is not \
                         committed"
                    ),
                );
                continue;
            }
        }
        if relay.started {
            // The frames are already out; the commit block is the success
            // signal.
            if relay.held_commit.is_empty() {
                if commits[lane] == Some(StreamCommit::Responses) {
                    write_stream_error(
                        stream_lane,
                        relay,
                        "rank_world_unverified",
                        "rank stream ended before the Responses terminal",
                    );
                } else {
                    mark_capture(stream_lane, "incomplete", false);
                }
                continue;
            }
            if stream_lane.client.write_all(&relay.held_commit).is_err() {
                mark_capture(stream_lane, "client_gone", false);
                continue;
            }
            if stream_lane.client.flush().is_err() {
                mark_capture(stream_lane, "client_gone", false);
                continue;
            }
            mark_capture(stream_lane, "complete", true);
            continue;
        }
        // A buffered lane, or a streaming request the rank answered whole
        // (a non-200 or a non-SSE body): publish rank 0's response verbatim.
        let Some(first) = relay.responses.first() else {
            mark_capture(stream_lane, "incomplete", false);
            continue;
        };
        if stream_lane.client.write_all(&first.raw).is_err() {
            mark_capture(stream_lane, "client_gone", false);
            continue;
        }
        if stream_lane.client.flush().is_err() {
            mark_capture(stream_lane, "client_gone", false);
            continue;
        }
        mark_capture(
            stream_lane,
            if first.status == 200 {
                "complete"
            } else {
                "rank_error"
            },
            first.status == 200,
        );
    }
    if trace_wave_enabled() {
        serve_err!(
            "[ wave ] id {wave_id} lanes {lane_count} send_us {send_us} verify_us {verify_us} \
             digest_us {digest_us} publish_us {}",
            publish_start.elapsed().as_micros()
        );
    }
    Ok(())
}

/// Answer every lane that will not be published.
///
/// A lane whose response has not started gets one typed `502` JSON answer (a
/// metadata-only divergence or an unproven body with the world still up). A
/// lane already streaming must never receive a second status line, and its
/// held commit block is discarded — but closing the socket silently left the
/// client unable to tell an abort from a truncated stream, so it gets exactly
/// one terminal SSE error frame instead. The commit block is never written on
/// an abort: it is the success signal, and nothing was committed.
/// `failed_frame` makes the frame exactly once even when two abort sites reach
/// this seam.
pub(super) fn publish_stream_error<W: Write>(
    lanes: &mut [StreamLane<'_, W>],
    relays: &mut [LaneRelay],
    kind: &str,
    message: &str,
) {
    for (lane, relay) in lanes.iter_mut().zip(relays.iter_mut()) {
        write_stream_error(lane, relay, kind, message);
    }
}

/// [`publish_stream_error`] for a world-aborting failure.
///
/// An unstarted lane gets `503` + `Retry-After: 1` with the same code/type (the
/// world is gone; retry against the replacement); a started lane gets the same
/// one terminal error frame as every abort, never a second status line.
pub(super) fn publish_aborted_stream_error<W: Write>(
    lanes: &mut [StreamLane<'_, W>],
    relays: &mut [LaneRelay],
    kind: &str,
    message: &str,
) {
    for (lane, relay) in lanes.iter_mut().zip(relays.iter_mut()) {
        write_stream_error_aborted(lane, relay, kind, message, true);
    }
}

/// Answer every lane of a wave whose ranks recorded a pre-launch failure.
///
/// The record may only be used when no rank answered 200, so no lane started:
/// every client takes one `503 rank_world_wave_failed` with `Retry-After: 1`.
/// A lane a write already broke is skipped, and a started lane (which the
/// caller's no-200 precondition excludes) gets one terminal frame with the
/// same code rather than a second status line.
pub(super) fn publish_stream_wave_failure<W: Write>(
    lanes: &mut [StreamLane<'_, W>],
    relays: &mut [LaneRelay],
    message: &str,
) {
    for (lane, relay) in lanes.iter_mut().zip(relays.iter_mut()) {
        if relay.failed_frame {
            continue;
        }
        if relay.broken {
            mark_capture(lane, "client_gone", false);
            continue;
        }
        if relay.started {
            write_stream_error(lane, relay, "rank_world_wave_failed", message);
        } else {
            relay.failed_frame = true;
            write_wave_failed_error(lane.client, message);
            mark_capture(lane, "world_wave_failed", false);
        }
    }
}

/// Answer one lane that will not be committed.
///
/// A lane whose response has not started gets one typed `502` JSON answer, in
/// its route's envelope. A started lane cannot take a second status line: it
/// gets exactly one terminal SSE error frame and no commit block, because the
/// commit block is the success signal and nothing was proven. `failed_frame`
/// makes the answer exactly once even when two paths reach this seam.
pub(super) fn write_stream_error<W: Write>(
    lane: &mut StreamLane<'_, W>,
    relay: &mut LaneRelay,
    kind: &str,
    message: &str,
) {
    write_stream_error_aborted(lane, relay, kind, message, false);
}

/// [`write_stream_error`] for a world-aborting failure: an unstarted lane gets
/// `503` + `Retry-After: 1`; a started lane's terminal frame is unchanged.
pub(super) fn write_aborted_stream_error<W: Write>(
    lane: &mut StreamLane<'_, W>,
    relay: &mut LaneRelay,
    kind: &str,
    message: &str,
) {
    write_stream_error_aborted(lane, relay, kind, message, true);
}

fn write_stream_error_aborted<W: Write>(
    lane: &mut StreamLane<'_, W>,
    relay: &mut LaneRelay,
    kind: &str,
    message: &str,
    aborted: bool,
) {
    if relay.failed_frame {
        return;
    }
    if relay.broken {
        mark_capture(lane, "client_gone", false);
        return;
    }
    relay.failed_frame = true;
    // A lane the SIGINT drain ends gets the same typed code on every rank and
    // in both framings. A started stream cannot take a second status line, so
    // the terminal error frame carries the code instead. A world abort is
    // retryable, so its unstarted answer carries `Retry-After: 1`.
    let (status, kind, message, retryable) = if crate::serve::shutdown::requested() {
        (
            503,
            crate::serve::shutdown::CODE,
            crate::serve::shutdown::MESSAGE,
            false,
        )
    } else if aborted {
        (503, kind, message, true)
    } else {
        (502, kind, message, false)
    };
    let end = error_end(kind, aborted);
    let protocol = crate::protocols::WireProtocol::from_path(&lane.request.path);
    if !relay.started {
        if retryable {
            write_lane_abort_error(lane.client, protocol, kind, message);
        } else {
            write_lane_json_error(lane.client, protocol, status, kind, message);
        }
        mark_capture(lane, end, false);
        return;
    }
    let frame = match protocol {
        // The Anthropic surface has no `[DONE]` and no typed code field: its
        // started stream takes one named `error` event carrying the same
        // `{"type":"error"}` body its buffered refusal uses.
        crate::protocols::WireProtocol::Messages => crate::protocols::SseFrame::named(
            "error",
            crate::protocols::anthropic_error(status, message),
        )
        .render(),
        crate::protocols::WireProtocol::Responses => crate::protocols::SseFrame::named(
            "error",
            serde_json::json!({
                "type": "error", "code": kind, "message": message, "param": null,
                "sequence_number": relay.next_sequence,
            }),
        )
        .render(),
        _ => {
            let body = serde_json::json!({
                "error": {
                    "message": message,
                    "type": "rank_world_error",
                    "code": kind,
                }
            })
            .to_string();
            format!("data: {body}\n\n")
        }
    };
    // A failed write means the client is gone; there is nothing to retry,
    // exactly as on every other client write.
    if lane.client.write_all(frame.as_bytes()).is_err() || lane.client.flush().is_err() {
        relay.broken = true;
        mark_capture(lane, "client_gone", false);
    } else {
        mark_capture(lane, end, false);
    }
}

/// Read one lane's responses: rank 0's frames are forwarded live when the lane
/// relays a stream, and every other rank (and a buffered lane) is read whole.
///
/// `commit` is the lane's withheld commit block ([`StreamCommit`]), `None` for a
/// lane the front compares whole.
pub(super) fn relay_lane<W: Write + Send>(
    mut streams: Vec<TcpStream>,
    ports: &[u16],
    commit: Option<StreamCommit>,
    publish: bool,
    client: &mut W,
) -> LaneRelay {
    if ports.is_empty() || streams.len() != ports.len() {
        return LaneRelay::failed(0, "a lane has fewer rank streams than ranks".to_string());
    }
    if ports.len() == 1 {
        let rank0 = streams.remove(0);
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let forwarded = if let Some(commit) = commit {
            if publish {
                forward_rank0(rank0, ports[0], commit, client, &cancel)
            } else {
                let mut sink = std::io::sink();
                forward_rank0(rank0, ports[0], commit, &mut sink, &cancel)
            }
        } else {
            match read_rank(0, rank0, ports[0]) {
                Ok(response) => Forwarded {
                    response: Some(response),
                    error: None,
                    started: false,
                    held_commit: Vec::new(),
                    next_sequence: 0,
                    broken: false,
                },
                Err(error) => Forwarded {
                    response: None,
                    error: Some(error),
                    started: false,
                    held_commit: Vec::new(),
                    next_sequence: 0,
                    broken: false,
                },
            }
        };
        let mut responses = Vec::with_capacity(1);
        let error = forwarded.error;
        if let Some(response) = forwarded.response {
            if error.is_none() {
                responses.push(response);
            }
        }
        return LaneRelay {
            responses,
            error,
            started: forwarded.started,
            held_commit: forwarded.held_commit,
            next_sequence: forwarded.next_sequence,
            broken: forwarded.broken || cancel.load(Ordering::SeqCst),
            failed_frame: false,
        };
    }
    #[cfg(unix)]
    {
        if publish {
            relay_lane_poll(streams, ports, commit, client)
        } else {
            // A lane the coordinator already refused must still drain every
            // rank socket, but no frame may reach the client: the front writes
            // one typed 500 after the relay.
            let mut sink = std::io::sink();
            relay_lane_poll(streams, ports, commit, &mut sink)
        }
    }
    #[cfg(not(unix))]
    {
        relay_lane_threaded(streams, ports, commit, publish, client)
    }
}

/// Multiplex every rank's lane socket on the caller's single thread with
/// `poll(2)`, eliminating `ranks - 1` OS threads per lane and 25 ms read-timeout
/// cancellation polling while closing all peer sockets immediately on client
/// disconnect.
#[cfg(unix)]
fn relay_lane_poll<W: Write>(
    streams: Vec<TcpStream>,
    ports: &[u16],
    commit: Option<StreamCommit>,
    client: &mut W,
) -> LaneRelay {
    use std::os::fd::AsRawFd;

    struct RankRead {
        stream: Option<TcpStream>,
        port: u16,
        raw: Vec<u8>,
        error: Option<(usize, String)>,
        timeout: Option<Duration>,
        last_progress: Instant,
    }

    let now = Instant::now();
    let mut states: Vec<RankRead> = streams
        .into_iter()
        .zip(ports.iter().copied())
        .enumerate()
        .map(|(rank, (stream, port))| {
            let timeout = stream.read_timeout().ok().flatten();
            let mut error = None;
            let open = match stream.set_nonblocking(true) {
                Ok(()) => Some(stream),
                Err(e) => {
                    error = Some((rank, format!("rank port {port}: {e}")));
                    None
                }
            };
            RankRead {
                stream: open,
                port,
                raw: Vec::with_capacity(4096),
                error,
                timeout,
                last_progress: now,
            }
        })
        .collect();

    let mut pending_start = 0;
    let mut header_done = false;
    let mut started = false;
    let mut broken = false;
    let mut held_commit = Vec::new();
    let mut commit_seen = false;
    let mut next_sequence = 0;

    let mut pollfds: Vec<libc::pollfd> = Vec::with_capacity(states.len());
    let mut active_ranks: Vec<usize> = Vec::with_capacity(states.len());
    let mut chunk = [0u8; 32768];

    loop {
        let now = Instant::now();
        pollfds.clear();
        active_ranks.clear();
        let mut min_remaining: Option<Duration> = None;

        for (rank, state) in states.iter_mut().enumerate() {
            let Some(ref stream) = state.stream else {
                continue;
            };
            if let Some(timeout) = state.timeout {
                let elapsed = now.saturating_duration_since(state.last_progress);
                if elapsed >= timeout {
                    let e = std::io::Error::from(std::io::ErrorKind::TimedOut);
                    state.error = Some((rank, format!("read from rank port {}: {e}", state.port)));
                    state.stream = None;
                    continue;
                }
                let rem = timeout - elapsed;
                min_remaining = Some(min_remaining.map_or(rem, |cur| cur.min(rem)));
            }
            pollfds.push(libc::pollfd {
                fd: stream.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            });
            active_ranks.push(rank);
        }

        if pollfds.is_empty() {
            break;
        }

        let timeout_ms: libc::c_int = match min_remaining {
            None => -1,
            Some(rem) => rem.as_millis().clamp(1, i32::MAX as u128) as libc::c_int,
        };

        // SAFETY: `pollfds` is a live, contiguous `Vec<libc::pollfd>` of length
        // `pollfds.len()`, and every `fd` in it is borrowed from an open
        // `TcpStream` owned by `states` for the entire duration of this call.
        let ready = unsafe {
            libc::poll(
                pollfds.as_mut_ptr(),
                pollfds.len() as libc::nfds_t,
                timeout_ms,
            )
        };
        if ready < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            for &rank in &active_ranks {
                let state = &mut states[rank];
                if state.error.is_none() {
                    state.error =
                        Some((rank, format!("read from rank port {}: {err}", state.port)));
                }
                state.stream = None;
            }
            break;
        }
        if ready == 0 {
            continue;
        }

        let read_at = Instant::now();
        for (pfd, &rank) in pollfds.iter().zip(active_ranks.iter()) {
            if pfd.revents == 0 {
                continue;
            }
            if (pfd.revents & libc::POLLNVAL) != 0 {
                let state = &mut states[rank];
                state.error = Some((
                    rank,
                    format!("read from rank port {}: invalid descriptor", state.port),
                ));
                state.stream = None;
                continue;
            }
            // Cap reads per poll wakeup so a fast peer cannot starve rank 0's
            // live SSE forwarding.
            for _ in 0..8 {
                let read_res = match states[rank].stream.as_mut() {
                    Some(stream) => stream.read(&mut chunk),
                    None => break,
                };
                match read_res {
                    Ok(0) => {
                        states[rank].stream = None;
                        break;
                    }
                    Ok(n) => {
                        let state = &mut states[rank];
                        state.last_progress = read_at;
                        state.raw.extend_from_slice(&chunk[..n]);
                        if rank == 0 {
                            if let Some(commit) = commit {
                                if !header_done {
                                    if let Some(end) = find_header_end(&state.raw) {
                                        header_done = true;
                                        let head = String::from_utf8_lossy(&state.raw[..end]);
                                        if head.starts_with("HTTP/1.1 200")
                                            && header_is_event_stream(&head)
                                        {
                                            if write_client(client, &state.raw[..end + 4]) {
                                                started = true;
                                            } else {
                                                broken = true;
                                            }
                                        }
                                        pending_start = end + 4;
                                    }
                                }
                                if started && !broken {
                                    match drain_sse_blocks(
                                        &state.raw[pending_start..],
                                        n,
                                        client,
                                        commit,
                                        &mut held_commit,
                                        &mut commit_seen,
                                        &mut next_sequence,
                                    ) {
                                        Ok(consumed) => pending_start += consumed,
                                        Err(()) => broken = true,
                                    }
                                }
                                if broken {
                                    // Close rank 0 and every still-open peer
                                    // immediately so every rank observes EOF at
                                    // its next plan boundary.
                                    states[0].stream = None;
                                    for (peer_rank, peer) in states.iter_mut().enumerate().skip(1) {
                                        if peer.stream.take().is_some() && peer.error.is_none() {
                                            peer.error = Some((
                                                peer_rank,
                                                format!("rank port {}: client gone", peer.port),
                                            ));
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => {
                        let state = &mut states[rank];
                        state.error =
                            Some((rank, format!("read from rank port {}: {e}", state.port)));
                        state.stream = None;
                        break;
                    }
                }
            }
            if broken {
                break;
            }
        }
        if broken {
            break;
        }
    }

    if let Some(commit) = commit {
        let pending = &states[0].raw[pending_start..];
        if commit == StreamCommit::Responses && !commit_seen {
            // Never publish a partial frame or a dispatchable item from a
            // stream that reached EOF without a complete terminal event.
            held_commit.clear();
        } else if states[0].error.is_none()
            && started
            && !broken
            && !commit_seen
            && !pending.is_empty()
        {
            if commit.could_close(pending) {
                held_commit = pending.to_vec();
            } else if !write_client(client, pending) {
                broken = true;
            }
        }
    }

    let mut results: Vec<Result<Response, (usize, String)>> = Vec::with_capacity(ports.len());
    let mut rank_iter = states.into_iter().enumerate();
    if let Some((_, mut rank0)) = rank_iter.next() {
        if commit.is_some() {
            let response = match parse_response(rank0.raw) {
                Ok(response) => Some(response),
                Err(e) => {
                    if rank0.error.is_none() {
                        rank0.error = Some((0, format!("rank port {}: {e}", rank0.port)));
                    }
                    None
                }
            };
            if let Some(response) = response {
                results.push(Ok(response));
            }
            if let Some(err) = rank0.error {
                results.push(Err(err));
            }
        } else if let Some(err) = rank0.error {
            results.push(Err(err));
        } else {
            results.push(
                parse_response(rank0.raw)
                    .map_err(|e| (0, format!("rank port {}: {e}", rank0.port))),
            );
        }
    }
    for (rank, state) in rank_iter {
        if let Some(err) = state.error {
            results.push(Err(err));
        } else {
            results.push(
                parse_response(state.raw)
                    .map_err(|e| (rank, format!("rank port {}: {e}", state.port))),
            );
        }
    }

    let mut error = None;
    let mut responses = Vec::with_capacity(results.len());
    for result in results {
        match result {
            Ok(response) => {
                if error.is_none() {
                    responses.push(response);
                }
            }
            Err(failure) => {
                if error.is_none() {
                    error = Some(failure);
                }
            }
        }
    }
    LaneRelay {
        responses,
        error,
        started,
        held_commit,
        next_sequence,
        broken,
        failed_frame: false,
    }
}

#[cfg(unix)]
struct NonBlockingClientWriter<'a> {
    client: &'a mut ClientStream,
    pending: &'a mut Vec<u8>,
    pending_off: &'a mut usize,
    stalled_since: &'a mut Option<Instant>,
    publish: bool,
    now: Instant,
}

#[cfg(unix)]
impl Write for NonBlockingClientWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if !self.publish || buf.is_empty() {
            return Ok(buf.len());
        }
        if *self.pending_off < self.pending.len() {
            self.pending.extend_from_slice(buf);
            return Ok(buf.len());
        }
        let mut written = 0usize;
        while written < buf.len() {
            match self.client.write_nonblocking(&buf[written..]) {
                Ok(0) => {
                    self.client.mark_capture_failed();
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::WriteZero,
                        "zero-byte client write",
                    ));
                }
                Ok(n) => {
                    written += n;
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    if self.client.raw_tcp_fd().is_some() {
                        self.pending.clear();
                        self.pending.extend_from_slice(&buf[written..]);
                        *self.pending_off = 0;
                        *self.stalled_since = Some(self.now);
                        return Ok(buf.len());
                    }
                    return Err(e);
                }
                Err(e) => return Err(e),
            }
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[cfg(unix)]
struct WaveRankRead {
    stream: Option<TcpStream>,
    port: u16,
    raw: Vec<u8>,
    error: Option<(usize, String)>,
    timeout: Option<Duration>,
    last_progress: Instant,
    #[cfg(target_os = "linux")]
    epoll_registered: bool,
    #[cfg(target_os = "linux")]
    timer_armed: bool,
}

#[cfg(unix)]
struct WaveLaneState {
    states: Vec<WaveRankRead>,
    commit: Option<StreamCommit>,
    publish: bool,
    pending_start: usize,
    header_done: bool,
    started: bool,
    broken: bool,
    held_commit: Vec<u8>,
    commit_seen: bool,
    next_sequence: u64,
    client_pending: Vec<u8>,
    client_pending_off: usize,
    stalled_since: Option<Instant>,
    eof_tail_flushed: bool,
    completed: bool,
    #[cfg(target_os = "linux")]
    client_out_registered: bool,
    #[cfg(target_os = "linux")]
    write_timer_armed: bool,
}

#[cfg(unix)]
impl WaveLaneState {
    #[inline]
    fn has_pending_client_write(&self) -> bool {
        self.client_pending_off < self.client_pending.len()
    }

    fn mark_broken(&mut self) {
        self.broken = true;
        self.client_pending.clear();
        self.client_pending_off = 0;
        self.stalled_since = None;
        if let Some(rank0) = self.states.first_mut() {
            rank0.stream = None;
        }
        for (peer_rank, peer) in self.states.iter_mut().enumerate().skip(1) {
            if peer.stream.take().is_some() && peer.error.is_none() {
                peer.error = Some((peer_rank, format!("rank port {}: client gone", peer.port)));
            }
        }
    }

    fn finalize_relay(&mut self, ports_len: usize) -> LaneRelay {
        let states = std::mem::take(&mut self.states);
        let mut results: Vec<Result<Response, (usize, String)>> = Vec::with_capacity(ports_len);
        let mut rank_iter = states.into_iter().enumerate();
        if let Some((_, mut rank0)) = rank_iter.next() {
            if self.commit.is_some() {
                let response = match parse_response(rank0.raw) {
                    Ok(response) => Some(response),
                    Err(e) => {
                        if rank0.error.is_none() {
                            rank0.error = Some((0, format!("rank port {}: {e}", rank0.port)));
                        }
                        None
                    }
                };
                if let Some(response) = response {
                    results.push(Ok(response));
                }
                if let Some(err) = rank0.error {
                    results.push(Err(err));
                }
            } else if let Some(err) = rank0.error {
                results.push(Err(err));
            } else {
                results.push(
                    parse_response(rank0.raw)
                        .map_err(|e| (0, format!("rank port {}: {e}", rank0.port))),
                );
            }
        }
        for (rank, state) in rank_iter {
            if let Some(err) = state.error {
                results.push(Err(err));
            } else {
                results.push(
                    parse_response(state.raw)
                        .map_err(|e| (rank, format!("rank port {}: {e}", state.port))),
                );
            }
        }
        let mut error = None;
        let mut responses = Vec::with_capacity(results.len());
        for result in results {
            match result {
                Ok(response) => {
                    if error.is_none() {
                        responses.push(response);
                    }
                }
                Err(failure) => {
                    if error.is_none() {
                        error = Some(failure);
                    }
                }
            }
        }
        LaneRelay {
            responses,
            error,
            started: self.started,
            held_commit: std::mem::take(&mut self.held_commit),
            next_sequence: self.next_sequence,
            broken: self.broken,
            failed_frame: false,
        }
    }
}

/// Multiplex every lane × rank socket of a streaming TP wave on the caller's
/// thread using `poll(2)`, eliminating `O(C)` per-lane OS thread spawns while
/// forwarding SSE frames non-blockingly (`MSG_DONTWAIT | MSG_NOSIGNAL`) with
/// per-lane `POLLOUT` backpressure spillover bounded by `STREAM_WRITE_TIMEOUT`.
///
/// Calls `on_lane_complete` as soon as an individual lane's rank streams finish
/// (and any buffered client tail drains), enabling immediate per-lane verdicts
/// for continuous streaming cohorts without waiting on slower sibling lanes.
#[cfg(unix)]
pub(super) fn relay_wave_poll_clients<'c>(
    lane_streams: Vec<Vec<TcpStream>>,
    ports: &[u16],
    commits: &[Option<StreamCommit>],
    publish: &[bool],
    clients: &mut [Option<&'c mut ClientStream>],
    on_lane_complete: impl FnMut(usize, &'c mut ClientStream, LaneRelay),
) {
    relay_wave_poll_clients_with_write_timeout(
        lane_streams,
        ports,
        commits,
        publish,
        clients,
        STREAM_WRITE_TIMEOUT,
        on_lane_complete,
    );
}

#[cfg(unix)]
fn try_complete_wave_lane<'c>(
    lane_idx: usize,
    lane: &mut WaveLaneState,
    client_slot: &mut Option<&'c mut ClientStream>,
    ports_len: usize,
    at: Instant,
    on_complete: &mut dyn FnMut(usize, &'c mut ClientStream, LaneRelay),
) -> bool {
    if lane.completed {
        return false;
    }
    if !lane.broken {
        if lane.states.iter().any(|s| s.stream.is_some()) || lane.has_pending_client_write() {
            return false;
        }
        if !lane.eof_tail_flushed {
            lane.eof_tail_flushed = true;
            if let Some(commit) = lane.commit {
                let pending = &lane.states[0].raw[lane.pending_start..];
                if commit == StreamCommit::Responses && !lane.commit_seen {
                    lane.held_commit.clear();
                } else if lane.states[0].error.is_none()
                    && lane.started
                    && !lane.broken
                    && !lane.commit_seen
                    && !pending.is_empty()
                {
                    if commit.could_close(pending) {
                        lane.held_commit = pending.to_vec();
                    } else if let Some(client) = client_slot.as_deref_mut() {
                        let mut writer = NonBlockingClientWriter {
                            client,
                            pending: &mut lane.client_pending,
                            pending_off: &mut lane.client_pending_off,
                            stalled_since: &mut lane.stalled_since,
                            publish: lane.publish,
                            now: at,
                        };
                        if !write_client(&mut writer, pending) {
                            lane.mark_broken();
                        }
                    }
                }
            }
            if !lane.broken && lane.has_pending_client_write() {
                return false;
            }
        }
    }
    lane.completed = true;
    let relay = lane.finalize_relay(ports_len);
    if let Some(client) = client_slot.take() {
        on_complete(lane_idx, client, relay);
    }
    true
}

#[cfg(target_os = "linux")]
const CLIENT_OUT_TAG: u64 = 1u64 << 63;

#[cfg(target_os = "linux")]
#[inline]
fn encode_rank_token(lane: usize, rank: usize, ports_len: usize) -> u64 {
    (lane * ports_len + rank) as u64
}

#[cfg(target_os = "linux")]
#[inline]
fn encode_client_token(lane: usize) -> u64 {
    CLIENT_OUT_TAG | (lane as u64)
}

#[cfg(target_os = "linux")]
#[inline]
fn deadline_after(now: Instant, rem: Duration) -> Option<Instant> {
    now.checked_add(rem)
}

#[cfg(target_os = "linux")]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum DeadlineTarget {
    ClientOut { lane: usize },
    Rank { lane: usize, rank: usize },
}

#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
struct WaveEpollCtx {
    epfd: std::os::fd::RawFd,
    ports_len: usize,
    write_timeout: Duration,
}

#[cfg(target_os = "linux")]
fn unregister_lane_fds(
    epfd: std::os::fd::RawFd,
    lane: &mut WaveLaneState,
    client_fd: Option<std::os::fd::RawFd>,
) {
    use std::os::fd::AsRawFd;

    if lane.client_out_registered {
        if let Some(fd) = client_fd {
            wave_epoll_del(epfd, fd);
        }
        lane.client_out_registered = false;
    }
    for state in &mut lane.states {
        if state.epoll_registered {
            if let Some(ref stream) = state.stream {
                wave_epoll_del(epfd, stream.as_raw_fd());
            }
            state.epoll_registered = false;
        }
    }
}

#[cfg(target_os = "linux")]
#[inline]
fn close_rank_stream(epfd: std::os::fd::RawFd, state: &mut WaveRankRead) {
    use std::os::fd::AsRawFd;

    if state.epoll_registered {
        if let Some(ref stream) = state.stream {
            wave_epoll_del(epfd, stream.as_raw_fd());
        }
        state.epoll_registered = false;
    }
    state.stream = None;
}

#[cfg(target_os = "linux")]
fn sync_lane_epoll(
    ctx: WaveEpollCtx,
    lane_idx: usize,
    lane: &mut WaveLaneState,
    client_fd: Option<std::os::fd::RawFd>,
    now: Instant,
    timers: &mut std::collections::BinaryHeap<std::cmp::Reverse<(Instant, DeadlineTarget)>>,
) -> bool {
    use std::cmp::Reverse;
    use std::os::fd::AsRawFd;

    if lane.completed || lane.broken {
        unregister_lane_fds(ctx.epfd, lane, client_fd);
        return true;
    }
    let backpressured = lane.has_pending_client_write();
    if backpressured && !lane.client_out_registered {
        let Some(fd) = client_fd else {
            return false;
        };
        if !wave_epoll_add(
            ctx.epfd,
            fd,
            libc::EPOLLOUT as u32,
            encode_client_token(lane_idx),
        ) {
            return false;
        }
        lane.client_out_registered = true;
        if !lane.write_timer_armed {
            let elapsed = lane
                .stalled_since
                .map_or(Duration::ZERO, |t| now.saturating_duration_since(t));
            if let Some(deadline) = deadline_after(now, ctx.write_timeout.saturating_sub(elapsed)) {
                timers.push(Reverse((
                    deadline,
                    DeadlineTarget::ClientOut { lane: lane_idx },
                )));
                lane.write_timer_armed = true;
            }
        }
    } else if !backpressured && lane.client_out_registered {
        if let Some(fd) = client_fd {
            wave_epoll_del(ctx.epfd, fd);
        }
        lane.client_out_registered = false;
    }

    for (rank, state) in lane.states.iter_mut().enumerate() {
        let want_in = state.stream.is_some() && !(rank == 0 && backpressured);
        if want_in && !state.epoll_registered {
            let fd = state
                .stream
                .as_ref()
                .expect("want_in implies open stream")
                .as_raw_fd();
            if wave_epoll_add(
                ctx.epfd,
                fd,
                libc::EPOLLIN as u32,
                encode_rank_token(lane_idx, rank, ctx.ports_len),
            ) {
                state.epoll_registered = true;
                if let Some(timeout) = state.timeout {
                    if !state.timer_armed {
                        let elapsed = now.saturating_duration_since(state.last_progress);
                        if let Some(deadline) = deadline_after(now, timeout.saturating_sub(elapsed))
                        {
                            timers.push(Reverse((
                                deadline,
                                DeadlineTarget::Rank {
                                    lane: lane_idx,
                                    rank,
                                },
                            )));
                            state.timer_armed = true;
                        }
                    }
                }
            } else {
                let err = std::io::Error::last_os_error();
                if state.error.is_none() {
                    state.error =
                        Some((rank, format!("read from rank port {}: {err}", state.port)));
                }
                state.stream = None;
            }
        } else if !want_in && state.epoll_registered {
            if let Some(ref stream) = state.stream {
                wave_epoll_del(ctx.epfd, stream.as_raw_fd());
            }
            state.epoll_registered = false;
        }
    }
    true
}

#[cfg(target_os = "linux")]
fn finish_or_sync_lane<'c>(
    ctx: WaveEpollCtx,
    lane_idx: usize,
    lane: &mut WaveLaneState,
    client_slot: &mut Option<&'c mut ClientStream>,
    now: Instant,
    timers: &mut std::collections::BinaryHeap<std::cmp::Reverse<(Instant, DeadlineTarget)>>,
    on_complete: &mut dyn FnMut(usize, &'c mut ClientStream, LaneRelay),
) -> bool {
    let client_fd = client_slot.as_deref().and_then(ClientStream::raw_tcp_fd);
    if !sync_lane_epoll(ctx, lane_idx, lane, client_fd, now, timers) {
        if let Some(client) = client_slot.as_deref_mut() {
            client.mark_capture_failed();
        }
        unregister_lane_fds(ctx.epfd, lane, client_fd);
        lane.mark_broken();
    }
    if try_complete_wave_lane(lane_idx, lane, client_slot, ctx.ports_len, now, on_complete) {
        return true;
    }
    // `try_complete_wave_lane` may have flushed an EOF tail that hit
    // `WouldBlock` and entered client backpressure; sync again so `ClientOut`
    // is immediately registered and its `write_timeout` armed.
    if lane.has_pending_client_write() && !lane.client_out_registered {
        let client_fd = client_slot.as_deref().and_then(ClientStream::raw_tcp_fd);
        if !sync_lane_epoll(ctx, lane_idx, lane, client_fd, now, timers) {
            if let Some(client) = client_slot.as_deref_mut() {
                client.mark_capture_failed();
            }
            unregister_lane_fds(ctx.epfd, lane, client_fd);
            lane.mark_broken();
            return try_complete_wave_lane(
                lane_idx,
                lane,
                client_slot,
                ctx.ports_len,
                now,
                on_complete,
            );
        }
    }
    false
}

#[cfg(target_os = "linux")]
fn relay_wave_epoll_clients<'c>(
    epfd: std::os::fd::OwnedFd,
    lanes: &mut [WaveLaneState],
    clients: &mut [Option<&'c mut ClientStream>],
    ports_len: usize,
    write_timeout: Duration,
    active_lanes: &mut usize,
    on_complete: &mut dyn FnMut(usize, &'c mut ClientStream, LaneRelay),
) {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    use std::os::fd::AsRawFd;

    let ctx = WaveEpollCtx {
        epfd: epfd.as_raw_fd(),
        ports_len,
        write_timeout,
    };
    let startup_now = Instant::now();
    let mut timers: BinaryHeap<Reverse<(Instant, DeadlineTarget)>> = BinaryHeap::new();
    for (lane_idx, lane) in lanes.iter_mut().enumerate() {
        if lane.completed || lane.broken {
            continue;
        }
        for (rank, state) in lane.states.iter_mut().enumerate() {
            if state.stream.is_some() {
                if let Some(timeout) = state.timeout {
                    let elapsed = startup_now.saturating_duration_since(state.last_progress);
                    if let Some(deadline) =
                        deadline_after(startup_now, timeout.saturating_sub(elapsed))
                    {
                        timers.push(Reverse((
                            deadline,
                            DeadlineTarget::Rank {
                                lane: lane_idx,
                                rank,
                            },
                        )));
                        state.timer_armed = true;
                    }
                }
            }
        }
    }

    let event_cap = lanes
        .len()
        .saturating_mul(ports_len.saturating_add(1))
        .clamp(1, WAVE_EPOLL_BATCH);
    let mut events = vec![libc::epoll_event { events: 0, u64: 0 }; event_cap];
    let mut chunk = [0u8; 32768];

    while *active_lanes > 0 {
        let now = Instant::now();
        let mut min_remaining: Option<Duration> = None;
        while let Some(&Reverse((deadline, target))) = timers.peek() {
            match target {
                DeadlineTarget::ClientOut { lane: lane_idx } => {
                    let lane = &mut lanes[lane_idx];
                    if lane.completed || lane.broken || !lane.has_pending_client_write() {
                        timers.pop();
                        lane.write_timer_armed = false;
                        continue;
                    }
                    if deadline > now {
                        min_remaining = Some(deadline.saturating_duration_since(now));
                        break;
                    }
                    timers.pop();
                    lane.write_timer_armed = false;
                    let elapsed = lane
                        .stalled_since
                        .map_or(Duration::ZERO, |t| now.saturating_duration_since(t));
                    if elapsed >= ctx.write_timeout {
                        let client_fd = clients[lane_idx]
                            .as_deref()
                            .and_then(ClientStream::raw_tcp_fd);
                        if let Some(client) = clients[lane_idx].as_deref_mut() {
                            client.mark_capture_failed();
                        }
                        unregister_lane_fds(ctx.epfd, lane, client_fd);
                        lane.mark_broken();
                        if try_complete_wave_lane(
                            lane_idx,
                            lane,
                            &mut clients[lane_idx],
                            ctx.ports_len,
                            now,
                            on_complete,
                        ) {
                            *active_lanes -= 1;
                        }
                    } else if let Some(next_deadline) =
                        deadline_after(now, ctx.write_timeout - elapsed)
                    {
                        timers.push(Reverse((next_deadline, target)));
                        lane.write_timer_armed = true;
                    }
                }
                DeadlineTarget::Rank {
                    lane: lane_idx,
                    rank,
                } => {
                    let lane = &mut lanes[lane_idx];
                    let is_stale = lane.completed
                        || lane.broken
                        || (rank == 0 && lane.has_pending_client_write())
                        || lane
                            .states
                            .get(rank)
                            .is_none_or(|s| s.stream.is_none() || s.timeout.is_none());
                    if is_stale {
                        timers.pop();
                        if let Some(state) = lane.states.get_mut(rank) {
                            state.timer_armed = false;
                        }
                        continue;
                    }
                    if deadline > now {
                        min_remaining = Some(deadline.saturating_duration_since(now));
                        break;
                    }
                    timers.pop();
                    let state = &mut lane.states[rank];
                    state.timer_armed = false;
                    let timeout = state.timeout.expect("checked above");
                    let elapsed = now.saturating_duration_since(state.last_progress);
                    if elapsed >= timeout {
                        let e = std::io::Error::from(std::io::ErrorKind::TimedOut);
                        state.error =
                            Some((rank, format!("read from rank port {}: {e}", state.port)));
                        close_rank_stream(ctx.epfd, state);
                        if finish_or_sync_lane(
                            ctx,
                            lane_idx,
                            lane,
                            &mut clients[lane_idx],
                            now,
                            &mut timers,
                            on_complete,
                        ) {
                            *active_lanes -= 1;
                        }
                    } else if let Some(next_deadline) = deadline_after(now, timeout - elapsed) {
                        timers.push(Reverse((next_deadline, target)));
                        state.timer_armed = true;
                    }
                }
            }
        }

        if *active_lanes == 0 {
            break;
        }

        let timeout_ms: libc::c_int = match min_remaining {
            None => -1,
            Some(rem) => rem.as_millis().clamp(1, i32::MAX as u128) as libc::c_int,
        };

        // SAFETY: `ctx.epfd` is an open epoll fd owned by `epfd`, and `events`
        // is a live writable buffer of `events.len()` entries.
        let ready = unsafe {
            libc::epoll_wait(
                ctx.epfd,
                events.as_mut_ptr(),
                events.len() as libc::c_int,
                timeout_ms,
            )
        };
        if ready < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            let fail_at = Instant::now();
            for (lane_idx, (lane, client_slot)) in
                lanes.iter_mut().zip(clients.iter_mut()).enumerate()
            {
                if lane.completed {
                    continue;
                }
                let client_fd = client_slot.as_deref().and_then(ClientStream::raw_tcp_fd);
                unregister_lane_fds(ctx.epfd, lane, client_fd);
                for (rank, state) in lane.states.iter_mut().enumerate() {
                    if state.stream.take().is_some() && state.error.is_none() {
                        state.error =
                            Some((rank, format!("read from rank port {}: {err}", state.port)));
                    }
                }
                if lane.has_pending_client_write() {
                    if let Some(client) = client_slot.as_deref_mut() {
                        client.mark_capture_failed();
                    }
                    lane.mark_broken();
                }
                if try_complete_wave_lane(
                    lane_idx,
                    lane,
                    client_slot,
                    ctx.ports_len,
                    fail_at,
                    on_complete,
                ) {
                    *active_lanes -= 1;
                }
            }
            break;
        }
        if ready == 0 {
            continue;
        }
        note_wave_mux_wait_scans(ready as usize);

        let read_at = Instant::now();
        for ev in &events[..(ready as usize)] {
            let token = ev.u64;
            if (token & CLIENT_OUT_TAG) != 0 {
                let lane_idx = (token & !CLIENT_OUT_TAG) as usize;
                let lane = &mut lanes[lane_idx];
                if lane.completed || lane.broken {
                    continue;
                }
                let client_fd = clients[lane_idx]
                    .as_deref()
                    .and_then(ClientStream::raw_tcp_fd);
                if let Some(client) = clients[lane_idx].as_deref_mut() {
                    while lane.client_pending_off < lane.client_pending.len() {
                        match client
                            .write_nonblocking(&lane.client_pending[lane.client_pending_off..])
                        {
                            Ok(0) => {
                                client.mark_capture_failed();
                                unregister_lane_fds(ctx.epfd, lane, client_fd);
                                lane.mark_broken();
                                break;
                            }
                            Ok(n) => {
                                lane.client_pending_off += n;
                                lane.stalled_since = Some(read_at);
                            }
                            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                            Err(_) => {
                                unregister_lane_fds(ctx.epfd, lane, client_fd);
                                lane.mark_broken();
                                break;
                            }
                        }
                    }
                }
                if !lane.broken && !lane.has_pending_client_write() {
                    lane.client_pending.clear();
                    lane.client_pending_off = 0;
                    lane.stalled_since = None;
                    if let Some(rank0) = lane.states.first_mut() {
                        rank0.last_progress = read_at;
                    }
                }
                if finish_or_sync_lane(
                    ctx,
                    lane_idx,
                    lane,
                    &mut clients[lane_idx],
                    read_at,
                    &mut timers,
                    on_complete,
                ) {
                    *active_lanes -= 1;
                }
            } else {
                let packed = token as usize;
                let lane_idx = packed / ctx.ports_len;
                let rank = packed % ctx.ports_len;
                let lane = &mut lanes[lane_idx];
                if lane.completed || lane.broken {
                    continue;
                }
                let client_fd = clients[lane_idx]
                    .as_deref()
                    .and_then(ClientStream::raw_tcp_fd);
                if let Some(client) = clients[lane_idx].as_deref_mut() {
                    for _ in 0..8 {
                        if rank == 0 && lane.has_pending_client_write() {
                            break;
                        }
                        let read_res = match lane.states[rank].stream.as_mut() {
                            Some(stream) => stream.read(&mut chunk),
                            None => break,
                        };
                        match read_res {
                            Ok(0) => {
                                close_rank_stream(ctx.epfd, &mut lane.states[rank]);
                                break;
                            }
                            Ok(n) => {
                                let state = &mut lane.states[rank];
                                state.last_progress = read_at;
                                state.raw.extend_from_slice(&chunk[..n]);
                                if rank == 0 {
                                    if let Some(commit) = lane.commit {
                                        if !lane.header_done {
                                            if let Some(end) = find_header_end(&state.raw) {
                                                lane.header_done = true;
                                                let head =
                                                    String::from_utf8_lossy(&state.raw[..end]);
                                                if head.starts_with("HTTP/1.1 200")
                                                    && header_is_event_stream(&head)
                                                {
                                                    let mut writer = NonBlockingClientWriter {
                                                        client,
                                                        pending: &mut lane.client_pending,
                                                        pending_off: &mut lane.client_pending_off,
                                                        stalled_since: &mut lane.stalled_since,
                                                        publish: lane.publish,
                                                        now: read_at,
                                                    };
                                                    if write_client(
                                                        &mut writer,
                                                        &state.raw[..end + 4],
                                                    ) {
                                                        lane.started = true;
                                                    } else {
                                                        lane.broken = true;
                                                    }
                                                }
                                                lane.pending_start = end + 4;
                                            }
                                        }
                                        if lane.started && !lane.broken {
                                            let mut writer = NonBlockingClientWriter {
                                                client,
                                                pending: &mut lane.client_pending,
                                                pending_off: &mut lane.client_pending_off,
                                                stalled_since: &mut lane.stalled_since,
                                                publish: lane.publish,
                                                now: read_at,
                                            };
                                            match drain_sse_blocks(
                                                &state.raw[lane.pending_start..],
                                                n,
                                                &mut writer,
                                                commit,
                                                &mut lane.held_commit,
                                                &mut lane.commit_seen,
                                                &mut lane.next_sequence,
                                            ) {
                                                Ok(consumed) => lane.pending_start += consumed,
                                                Err(()) => lane.broken = true,
                                            }
                                        }
                                        if lane.broken {
                                            unregister_lane_fds(ctx.epfd, lane, client_fd);
                                            lane.mark_broken();
                                            break;
                                        }
                                    }
                                }
                            }
                            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                            Err(e) => {
                                let state = &mut lane.states[rank];
                                state.error = Some((
                                    rank,
                                    format!("read from rank port {}: {e}", state.port),
                                ));
                                close_rank_stream(ctx.epfd, state);
                                break;
                            }
                        }
                    }
                }
                if finish_or_sync_lane(
                    ctx,
                    lane_idx,
                    lane,
                    &mut clients[lane_idx],
                    read_at,
                    &mut timers,
                    on_complete,
                ) {
                    *active_lanes -= 1;
                }
            }
        }
    }
}

#[cfg(unix)]
fn relay_wave_poll_clients_with_write_timeout<'c>(
    lane_streams: Vec<Vec<TcpStream>>,
    ports: &[u16],
    commits: &[Option<StreamCommit>],
    publish: &[bool],
    clients: &mut [Option<&'c mut ClientStream>],
    write_timeout: Duration,
    mut on_lane_complete: impl FnMut(usize, &'c mut ClientStream, LaneRelay),
) {
    use std::os::fd::AsRawFd;

    #[derive(Clone, Copy)]
    enum PollTarget {
        Rank { lane: usize, rank: usize },
        ClientOut { lane: usize },
    }

    let lane_count = clients.len();
    if lane_count == 0 {
        return;
    }

    let now = Instant::now();
    let mut active_lanes = 0usize;
    let mut lanes: Vec<WaveLaneState> = Vec::with_capacity(lane_count);

    for (lane_idx, streams) in lane_streams.into_iter().enumerate() {
        let lane_commit = commits[lane_idx];
        let lane_publish = publish[lane_idx];
        if clients[lane_idx].is_none() || ports.is_empty() || streams.len() != ports.len() {
            if let Some(client) = clients[lane_idx].take() {
                on_lane_complete(
                    lane_idx,
                    client,
                    LaneRelay::failed(0, "a lane has fewer rank streams than ranks".to_string()),
                );
            }
            lanes.push(WaveLaneState {
                states: Vec::new(),
                commit: lane_commit,
                publish: lane_publish,
                pending_start: 0,
                header_done: false,
                started: false,
                broken: false,
                held_commit: Vec::new(),
                commit_seen: false,
                next_sequence: 0,
                client_pending: Vec::new(),
                client_pending_off: 0,
                stalled_since: None,
                eof_tail_flushed: true,
                completed: true,
                #[cfg(target_os = "linux")]
                client_out_registered: false,
                #[cfg(target_os = "linux")]
                write_timer_armed: false,
            });
            continue;
        }
        let states: Vec<WaveRankRead> = streams
            .into_iter()
            .zip(ports.iter().copied())
            .enumerate()
            .map(|(rank, (stream, port))| {
                let timeout = stream.read_timeout().ok().flatten();
                let mut error = None;
                let open = match stream.set_nonblocking(true) {
                    Ok(()) => Some(stream),
                    Err(e) => {
                        error = Some((rank, format!("rank port {port}: {e}")));
                        None
                    }
                };
                WaveRankRead {
                    stream: open,
                    port,
                    raw: Vec::with_capacity(4096),
                    error,
                    timeout,
                    last_progress: now,
                    #[cfg(target_os = "linux")]
                    epoll_registered: false,
                    #[cfg(target_os = "linux")]
                    timer_armed: false,
                }
            })
            .collect();
        active_lanes += 1;
        lanes.push(WaveLaneState {
            states,
            commit: lane_commit,
            publish: lane_publish,
            pending_start: 0,
            header_done: false,
            started: false,
            broken: false,
            held_commit: Vec::new(),
            commit_seen: false,
            next_sequence: 0,
            client_pending: Vec::new(),
            client_pending_off: 0,
            stalled_since: None,
            eof_tail_flushed: false,
            completed: false,
            #[cfg(target_os = "linux")]
            client_out_registered: false,
            #[cfg(target_os = "linux")]
            write_timer_armed: false,
        });
    }

    // Complete any lane whose sockets all failed `set_nonblocking` at startup.
    for (lane_idx, (lane, client_slot)) in lanes.iter_mut().zip(clients.iter_mut()).enumerate() {
        if try_complete_wave_lane(
            lane_idx,
            lane,
            client_slot,
            ports.len(),
            now,
            &mut on_lane_complete,
        ) {
            active_lanes -= 1;
        }
    }

    if active_lanes == 0 {
        return;
    }

    #[cfg(target_os = "linux")]
    if let Some(epfd) = create_wave_epoll() {
        let epfd_raw = epfd.as_raw_fd();
        let mut all_added = true;
        'register: for (lane_idx, lane) in lanes.iter_mut().enumerate() {
            if lane.completed || lane.broken {
                continue;
            }
            for (rank, state) in lane.states.iter_mut().enumerate() {
                if let Some(ref stream) = state.stream {
                    if !wave_epoll_add(
                        epfd_raw,
                        stream.as_raw_fd(),
                        libc::EPOLLIN as u32,
                        encode_rank_token(lane_idx, rank, ports.len()),
                    ) {
                        all_added = false;
                        break 'register;
                    }
                    state.epoll_registered = true;
                }
            }
        }
        if all_added {
            relay_wave_epoll_clients(
                epfd,
                &mut lanes,
                clients,
                ports.len(),
                write_timeout,
                &mut active_lanes,
                &mut on_lane_complete,
            );
            return;
        }
        for lane in &mut lanes {
            for state in &mut lane.states {
                state.epoll_registered = false;
            }
        }
    }

    let cap = lane_count.saturating_mul(ports.len().saturating_add(1));
    let mut pollfds: Vec<libc::pollfd> = Vec::with_capacity(cap);
    let mut targets: Vec<PollTarget> = Vec::with_capacity(cap);
    let mut chunk = [0u8; 32768];

    while active_lanes > 0 {
        let now = Instant::now();
        pollfds.clear();
        targets.clear();
        let mut min_remaining: Option<Duration> = None;

        for lane_idx in 0..lane_count {
            let lane = &mut lanes[lane_idx];
            if lane.completed {
                continue;
            }
            if !lane.broken && lane.has_pending_client_write() {
                let elapsed = lane
                    .stalled_since
                    .map_or(Duration::ZERO, |t| now.saturating_duration_since(t));
                if elapsed >= write_timeout {
                    if let Some(client) = clients[lane_idx].as_deref_mut() {
                        client.mark_capture_failed();
                    }
                    lane.mark_broken();
                } else {
                    let rem = write_timeout - elapsed;
                    min_remaining = Some(min_remaining.map_or(rem, |cur| cur.min(rem)));
                    if let Some(fd) = clients[lane_idx]
                        .as_deref()
                        .and_then(ClientStream::raw_tcp_fd)
                    {
                        pollfds.push(libc::pollfd {
                            fd,
                            events: libc::POLLOUT,
                            revents: 0,
                        });
                        targets.push(PollTarget::ClientOut { lane: lane_idx });
                    }
                }
            }
            if !lane.broken {
                let backpressured = lane.has_pending_client_write();
                for (rank, state) in lane.states.iter_mut().enumerate() {
                    if rank == 0 && backpressured {
                        // Pause reading rank 0 until its client socket drains
                        // the buffered tail (bounded by `write_timeout`).
                        continue;
                    }
                    let Some(ref stream) = state.stream else {
                        continue;
                    };
                    if let Some(timeout) = state.timeout {
                        let elapsed = now.saturating_duration_since(state.last_progress);
                        if elapsed >= timeout {
                            let e = std::io::Error::from(std::io::ErrorKind::TimedOut);
                            state.error =
                                Some((rank, format!("read from rank port {}: {e}", state.port)));
                            state.stream = None;
                            continue;
                        }
                        let rem = timeout - elapsed;
                        min_remaining = Some(min_remaining.map_or(rem, |cur| cur.min(rem)));
                    }
                    pollfds.push(libc::pollfd {
                        fd: stream.as_raw_fd(),
                        events: libc::POLLIN,
                        revents: 0,
                    });
                    targets.push(PollTarget::Rank {
                        lane: lane_idx,
                        rank,
                    });
                }
            }
            if try_complete_wave_lane(
                lane_idx,
                lane,
                &mut clients[lane_idx],
                ports.len(),
                now,
                &mut on_lane_complete,
            ) {
                active_lanes -= 1;
            }
        }

        if active_lanes == 0 {
            break;
        }
        if pollfds.is_empty() {
            continue;
        }

        let timeout_ms: libc::c_int = match min_remaining {
            None => -1,
            Some(rem) => rem.as_millis().clamp(1, i32::MAX as u128) as libc::c_int,
        };

        // SAFETY: `pollfds` is a live, contiguous `Vec<libc::pollfd>` of length
        // `pollfds.len()`, and every `fd` in it is borrowed from an open
        // `TcpStream` or `ClientStream` owned for the entire duration of this call.
        let ready = unsafe {
            libc::poll(
                pollfds.as_mut_ptr(),
                pollfds.len() as libc::nfds_t,
                timeout_ms,
            )
        };
        if ready < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            let fail_at = Instant::now();
            for lane_idx in 0..lane_count {
                let lane = &mut lanes[lane_idx];
                if lane.completed {
                    continue;
                }
                for (rank, state) in lane.states.iter_mut().enumerate() {
                    if state.stream.take().is_some() && state.error.is_none() {
                        state.error =
                            Some((rank, format!("read from rank port {}: {err}", state.port)));
                    }
                }
                if lane.has_pending_client_write() {
                    if let Some(client) = clients[lane_idx].as_deref_mut() {
                        client.mark_capture_failed();
                    }
                    lane.mark_broken();
                }
                let _ = try_complete_wave_lane(
                    lane_idx,
                    lane,
                    &mut clients[lane_idx],
                    ports.len(),
                    fail_at,
                    &mut on_lane_complete,
                );
            }
            break;
        }
        if ready == 0 {
            continue;
        }
        note_wave_mux_wait_scans(pollfds.len());

        let read_at = Instant::now();
        for (pfd, &target) in pollfds.iter().zip(targets.iter()) {
            if pfd.revents == 0 {
                continue;
            }
            match target {
                PollTarget::ClientOut { lane: lane_idx } => {
                    let lane = &mut lanes[lane_idx];
                    if lane.completed || lane.broken {
                        continue;
                    }
                    if let Some(client) = clients[lane_idx].as_deref_mut() {
                        while lane.client_pending_off < lane.client_pending.len() {
                            match client
                                .write_nonblocking(&lane.client_pending[lane.client_pending_off..])
                            {
                                Ok(0) => {
                                    client.mark_capture_failed();
                                    lane.mark_broken();
                                    break;
                                }
                                Ok(n) => {
                                    lane.client_pending_off += n;
                                    lane.stalled_since = Some(read_at);
                                }
                                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                                Err(_) => {
                                    lane.mark_broken();
                                    break;
                                }
                            }
                        }
                    }
                    if !lane.broken && !lane.has_pending_client_write() {
                        lane.client_pending.clear();
                        lane.client_pending_off = 0;
                        lane.stalled_since = None;
                        if let Some(rank0) = lane.states.first_mut() {
                            rank0.last_progress = read_at;
                        }
                    }
                    if try_complete_wave_lane(
                        lane_idx,
                        lane,
                        &mut clients[lane_idx],
                        ports.len(),
                        read_at,
                        &mut on_lane_complete,
                    ) {
                        active_lanes -= 1;
                    }
                }
                PollTarget::Rank {
                    lane: lane_idx,
                    rank,
                } => {
                    let lane = &mut lanes[lane_idx];
                    if lane.completed || lane.broken {
                        continue;
                    }
                    if (pfd.revents & libc::POLLNVAL) != 0 {
                        let state = &mut lane.states[rank];
                        state.error = Some((
                            rank,
                            format!("read from rank port {}: invalid descriptor", state.port),
                        ));
                        state.stream = None;
                        if try_complete_wave_lane(
                            lane_idx,
                            lane,
                            &mut clients[lane_idx],
                            ports.len(),
                            read_at,
                            &mut on_lane_complete,
                        ) {
                            active_lanes -= 1;
                        }
                        continue;
                    }
                    if let Some(client) = clients[lane_idx].as_deref_mut() {
                        for _ in 0..8 {
                            if rank == 0 && lane.has_pending_client_write() {
                                break;
                            }
                            let read_res = match lane.states[rank].stream.as_mut() {
                                Some(stream) => stream.read(&mut chunk),
                                None => break,
                            };
                            match read_res {
                                Ok(0) => {
                                    lane.states[rank].stream = None;
                                    break;
                                }
                                Ok(n) => {
                                    let state = &mut lane.states[rank];
                                    state.last_progress = read_at;
                                    state.raw.extend_from_slice(&chunk[..n]);
                                    if rank == 0 {
                                        if let Some(commit) = lane.commit {
                                            if !lane.header_done {
                                                if let Some(end) = find_header_end(&state.raw) {
                                                    lane.header_done = true;
                                                    let head =
                                                        String::from_utf8_lossy(&state.raw[..end]);
                                                    if head.starts_with("HTTP/1.1 200")
                                                        && header_is_event_stream(&head)
                                                    {
                                                        let mut writer = NonBlockingClientWriter {
                                                            client,
                                                            pending: &mut lane.client_pending,
                                                            pending_off: &mut lane
                                                                .client_pending_off,
                                                            stalled_since: &mut lane.stalled_since,
                                                            publish: lane.publish,
                                                            now: read_at,
                                                        };
                                                        if write_client(
                                                            &mut writer,
                                                            &state.raw[..end + 4],
                                                        ) {
                                                            lane.started = true;
                                                        } else {
                                                            lane.broken = true;
                                                        }
                                                    }
                                                    lane.pending_start = end + 4;
                                                }
                                            }
                                            if lane.started && !lane.broken {
                                                let mut writer = NonBlockingClientWriter {
                                                    client,
                                                    pending: &mut lane.client_pending,
                                                    pending_off: &mut lane.client_pending_off,
                                                    stalled_since: &mut lane.stalled_since,
                                                    publish: lane.publish,
                                                    now: read_at,
                                                };
                                                match drain_sse_blocks(
                                                    &state.raw[lane.pending_start..],
                                                    n,
                                                    &mut writer,
                                                    commit,
                                                    &mut lane.held_commit,
                                                    &mut lane.commit_seen,
                                                    &mut lane.next_sequence,
                                                ) {
                                                    Ok(consumed) => lane.pending_start += consumed,
                                                    Err(()) => lane.broken = true,
                                                }
                                            }
                                            if lane.broken {
                                                lane.mark_broken();
                                                break;
                                            }
                                        }
                                    }
                                }
                                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                                Err(e) => {
                                    let state = &mut lane.states[rank];
                                    state.error = Some((
                                        rank,
                                        format!("read from rank port {}: {e}", state.port),
                                    ));
                                    state.stream = None;
                                    break;
                                }
                            }
                        }
                    }
                    if try_complete_wave_lane(
                        lane_idx,
                        lane,
                        &mut clients[lane_idx],
                        ports.len(),
                        read_at,
                        &mut on_lane_complete,
                    ) {
                        active_lanes -= 1;
                    }
                }
            }
        }
    }
}

#[cfg(not(unix))]
fn relay_lane_threaded<W: Write + Send>(
    mut streams: Vec<TcpStream>,
    ports: &[u16],
    commit: Option<StreamCommit>,
    publish: bool,
    client: &mut W,
) -> LaneRelay {
    let rank0 = streams.remove(0);
    // A relayed stream's client can leave before the ranks finish. The front
    // is the ranks' only client here, so it must close their lane sockets; a
    // drained-to-EOF socket keeps every rank decoding to `max_tokens`.
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    std::thread::scope(|scope| {
        let handles: Vec<_> = streams
            .into_iter()
            .zip(ports.iter().copied().skip(1))
            .enumerate()
            .map(|(index, (stream, port))| {
                let rank = index + 1;
                let cancel = Arc::clone(&cancel);
                let relayed = commit.is_some();
                scope.spawn(move || {
                    if relayed {
                        read_rank_cancellable(rank, stream, port, &cancel)
                    } else {
                        read_rank(rank, stream, port)
                    }
                })
            })
            .collect();
        let forwarded = if let Some(commit) = commit {
            if publish {
                forward_rank0(rank0, ports[0], commit, client, &cancel)
            } else {
                // A lane the coordinator already refused must still drain every
                // rank socket, but no frame may reach the client: the front
                // writes one typed 500 after the relay.
                let mut sink = std::io::sink();
                forward_rank0(rank0, ports[0], commit, &mut sink, &cancel)
            }
        } else {
            match read_rank(0, rank0, ports[0]) {
                Ok(response) => Forwarded {
                    response: Some(response),
                    error: None,
                    started: false,
                    held_commit: Vec::new(),
                    next_sequence: 0,
                    broken: false,
                },
                Err(error) => Forwarded {
                    response: None,
                    error: Some(error),
                    started: false,
                    held_commit: Vec::new(),
                    next_sequence: 0,
                    broken: false,
                },
            }
        };
        let mut results: Vec<Result<Response, (usize, String)>> = Vec::with_capacity(ports.len());
        if let Some(response) = forwarded.response {
            results.push(Ok(response));
        }
        if let Some(error) = forwarded.error {
            results.push(Err(error));
        }
        for handle in handles {
            match handle.join() {
                Ok(result) => results.push(result),
                Err(_) => results.push(Err((0, "rank read thread panicked".to_string()))),
            }
        }
        let mut error = None;
        let mut responses = Vec::with_capacity(results.len());
        for result in results {
            match result {
                Ok(response) => {
                    if error.is_none() {
                        responses.push(response);
                    }
                }
                Err(failure) => {
                    if error.is_none() {
                        error = Some(failure);
                    }
                }
            }
        }
        LaneRelay {
            responses,
            error,
            started: forwarded.started,
            held_commit: forwarded.held_commit,
            next_sequence: forwarded.next_sequence,
            broken: forwarded.broken || cancel.load(Ordering::SeqCst),
            failed_frame: false,
        }
    })
}

/// One rank's raw answer to a lane plus the state of a forwarded stream.
pub(super) struct Forwarded {
    pub(super) response: Option<Response>,
    pub(super) error: Option<(usize, String)>,
    pub(super) started: bool,
    pub(super) held_commit: Vec<u8>,
    pub(super) next_sequence: u64,
    pub(super) broken: bool,
}

/// Read rank 0's response, forwarding a 200 `text/event-stream` answer to the
/// client as it arrives. The lane's commit block ([`StreamCommit`]) is held
/// back so the caller can discard it when the world turns out to disagree;
/// partial blocks are held too, since any prefix of the commit must not leak
/// early.
pub(super) fn forward_rank0<W: Write>(
    mut stream: TcpStream,
    port: u16,
    commit: StreamCommit,
    client: &mut W,
    cancel: &std::sync::atomic::AtomicBool,
) -> Forwarded {
    let mut raw = Vec::new();
    let mut pending_start = 0;
    let mut header_done = false;
    let mut started = false;
    let mut broken = false;
    let mut held_commit = Vec::new();
    let mut commit_seen = false;
    let mut next_sequence = 0;
    let mut error = None;
    let mut chunk = [0u8; 8192];
    loop {
        let n = match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) => {
                error = Some((0, format!("read from rank port {port}: {e}")));
                break;
            }
        };
        raw.extend_from_slice(&chunk[..n]);
        if !header_done {
            let Some(end) = find_header_end(&raw) else {
                continue;
            };
            header_done = true;
            let head = String::from_utf8_lossy(&raw[..end]).to_string();
            if head.starts_with("HTTP/1.1 200") && header_is_event_stream(&head) {
                if write_client(client, &raw[..end + 4]) {
                    started = true;
                } else {
                    broken = true;
                }
            }
            pending_start = end + 4;
        }
        if started && !broken {
            match drain_sse_blocks(
                &raw[pending_start..],
                n,
                client,
                commit,
                &mut held_commit,
                &mut commit_seen,
                &mut next_sequence,
            ) {
                Ok(consumed) => pending_start += consumed,
                Err(()) => broken = true,
            }
        }
        if broken {
            // The bytes cannot reach a client. Closing this stream and the
            // peers' streams is what lets every rank observe the hang-up and
            // retire the lane at its next plan boundary; continuing the read
            // only keeps the rank decoding for a client that is not there.
            cancel.store(true, Ordering::SeqCst);
            break;
        }
    }
    let pending = &raw[pending_start..];
    if commit == StreamCommit::Responses && !commit_seen {
        held_commit.clear();
    } else if error.is_none() && started && !broken && !commit_seen && !pending.is_empty() {
        if commit.could_close(pending) {
            held_commit = pending.to_vec();
        } else if !write_client(client, pending) {
            broken = true;
            cancel.store(true, Ordering::SeqCst);
        }
    }
    let response = match parse_response(raw) {
        Ok(response) => Some(response),
        Err(e) => {
            if error.is_none() {
                error = Some((0, format!("rank port {port}: {e}")));
            }
            None
        }
    };
    Forwarded {
        response,
        error,
        started,
        held_commit,
        next_sequence,
        broken,
    }
}

/// Whether rank 0's header block announces an SSE response.
pub(super) fn header_is_event_stream(head: &str) -> bool {
    const SSE_PREFIX: &str = "text/event-stream";
    head.lines().any(|line| {
        let Some((name, value)) = line.split_once(':') else {
            return false;
        };
        let value = value.trim();
        name.trim().eq_ignore_ascii_case("content-type")
            && value
                .get(..SSE_PREFIX.len())
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case(SSE_PREFIX))
    })
}

/// Forward complete SSE blocks from rank 0's retained reply. Return the
/// consumed length, leaving any incomplete block in `raw` for the next read.
pub(super) fn drain_sse_blocks<W: Write>(
    pending: &[u8],
    bytes_read: usize,
    client: &mut W,
    commit: StreamCommit,
    held_commit: &mut Vec<u8>,
    commit_seen: &mut bool,
    next_sequence: &mut u64,
) -> Result<usize, ()> {
    let mut pos = 0usize;
    let mut flush_start = 0usize;
    // The previous read had no complete delimiter in the pending block. Only
    // its final byte can join the new read to make one across the boundary.
    let mut search = pending.len().saturating_sub(bytes_read + 1);
    while let Some(rel_end) = find_double_newline(&pending[search..]) {
        let block_end = search + rel_end + 2;
        search = block_end;
        if *commit_seen {
            // A stream ends at its commit block; nothing after it is published.
            pos = block_end;
            flush_start = pos;
            continue;
        }
        let block = &pending[pos..block_end];
        if !held_commit.is_empty() || commit.begins_hold(block) {
            if pos > flush_start && !write_client(client, &pending[flush_start..pos]) {
                return Err(());
            }
            held_commit.extend_from_slice(block);
            *commit_seen = commit.closes(block);
            pos = block_end;
            flush_start = pos;
        } else {
            if commit == StreamCommit::Responses && block.starts_with(b"event: ") {
                *next_sequence += 1;
            }
            pos = block_end;
        }
    }
    if pos > flush_start && !*commit_seen && !write_client(client, &pending[flush_start..pos]) {
        return Err(());
    }
    Ok(pos)
}

pub(super) fn write_client<W: Write>(client: &mut W, bytes: &[u8]) -> bool {
    client.write_all(bytes).is_ok() && client.flush().is_ok()
}

pub(super) fn find_double_newline(buf: &[u8]) -> Option<usize> {
    memchr::memchr_iter(b'\n', &buf[..buf.len().saturating_sub(1)]).find(|&at| buf[at + 1] == b'\n')
}

/// Read one rank's whole response for a lane.
pub(super) fn read_rank(
    rank: usize,
    mut stream: TcpStream,
    port: u16,
) -> Result<Response, (usize, String)> {
    let mut raw = Vec::with_capacity(4096);
    stream
        .read_to_end(&mut raw)
        .map_err(|e| (rank, format!("read from rank port {port}: {e}")))?;
    parse_response(raw).map_err(|e| (rank, format!("rank port {port}: {e}")))
}

/// [`read_rank`] for a relayed lane: the reader polls `cancel` and drops the
/// rank stream when the client is gone, instead of draining it to the rank's
/// `max_tokens`. Dropping the fd closes the peer's write path, which is the
/// only signal a rank's SSE writer receives from the world front.
#[cfg(not(unix))]
pub(super) fn read_rank_cancellable(
    rank: usize,
    mut stream: TcpStream,
    port: u16,
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<Response, (usize, String)> {
    // A finite read wait is what makes the cancellation check reachable; the
    // production bound is one rank decode round, not a client deadline.
    stream
        .set_read_timeout(Some(Duration::from_millis(25)))
        .map_err(|e| (rank, format!("rank port {port}: {e}")))?;
    let mut raw = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        if cancel.load(Ordering::SeqCst) {
            return Err((rank, format!("rank port {port}: client gone")));
        }
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => raw.extend_from_slice(&chunk[..n]),
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock
                        | std::io::ErrorKind::TimedOut
                        | std::io::ErrorKind::Interrupted
                ) =>
            {
                continue
            }
            Err(e) => return Err((rank, format!("read from rank port {port}: {e}"))),
        }
    }
    parse_response(raw).map_err(|e| (rank, format!("rank port {port}: {e}")))
}

/// Whether two streaming rank answers agree: the same status line and content
/// type, then the same decoded body. [`compare_rank`] understands SSE
/// (`data:`-only and named events), NDJSON, and one JSON value, so the relay
/// and the buffered paths share one definition of agreement. Only a proven
/// agreement is `true`; an undecodable body is not.
///
/// Test-only: the production lanes take the three-way [`compare_lane`] verdict,
/// which can keep serving past an undecodable body.
#[cfg(test)]
pub(super) fn stream_responses_agree(first: &Response, other: &Response) -> bool {
    matches!(compare_rank(first, other, true), RankComparison::Agree)
}

pub(super) fn is_event_stream_response(response: &Response) -> bool {
    if response.status != 200 {
        return false;
    }
    match response_content_type_ascii(&response.raw) {
        Some(Some(value)) => {
            const PREFIX: &[u8] = b"text/event-stream";
            value.len() >= PREFIX.len() && value[..PREFIX.len()].eq_ignore_ascii_case(PREFIX)
        }
        Some(None) => false,
        None => response_content_type(&response.raw)
            .is_some_and(|value| value.starts_with("text/event-stream")),
    }
}

pub(super) fn response_status_line(raw: &[u8]) -> &[u8] {
    let end = memchr::memmem::find(raw, b"\r\n").unwrap_or(raw.len());
    &raw[..end]
}

/// Zero-allocation raw header scan for pure-ASCII HTTP response heads.
/// Returns `Some(Some(val))` when a `Content-Type` header is present,
/// `Some(None)` when the head is ASCII with no `Content-Type` (or no header
/// terminator), and `None` when non-ASCII bytes require the Unicode-aware
/// fallback [`response_content_type`].
fn response_content_type_ascii(raw: &[u8]) -> Option<Option<&[u8]>> {
    let Some(end) = find_header_end(raw) else {
        return Some(None);
    };
    let head = &raw[..end];
    if !head.is_ascii() {
        return None;
    }
    let mut start = 0usize;
    loop {
        let (line_end, next_start) = match memchr::memchr(b'\n', &head[start..]) {
            Some(rel) => (start + rel, Some(start + rel + 1)),
            None => (head.len(), None),
        };
        let line = &head[start..line_end];
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if let Some(colon) = memchr::memchr(b':', line) {
            let name = line[..colon].trim_ascii();
            if name.eq_ignore_ascii_case(b"content-type") {
                return Some(Some(line[colon + 1..].trim_ascii()));
            }
        }
        let Some(next) = next_start else {
            break;
        };
        start = next;
    }
    Some(None)
}

/// Zero-allocation ASCII case-insensitive equality for two HTTP responses'
/// `Content-Type` headers, falling back to Unicode-aware [`response_content_type`]
/// only when a non-ASCII byte is present in either response head.
pub(super) fn response_content_types_match(a: &[u8], b: &[u8]) -> bool {
    match (
        response_content_type_ascii(a),
        response_content_type_ascii(b),
    ) {
        (Some(None), Some(None)) => true,
        (Some(Some(va)), Some(Some(vb))) => va.eq_ignore_ascii_case(vb),
        (Some(_), Some(_)) => false,
        _ => response_content_type(a) == response_content_type(b),
    }
}

pub(super) fn response_content_type(raw: &[u8]) -> Option<String> {
    let end = find_header_end(raw)?;
    String::from_utf8_lossy(&raw[..end])
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.trim()
                .eq_ignore_ascii_case("content-type")
                .then(|| value.trim().to_ascii_lowercase())
        })
}

#[cfg(all(test, unix))]
mod poll_wave_tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
    use std::sync::Arc;

    fn read_http_request(stream: &mut TcpStream) -> (String, Vec<u8>) {
        let mut buf = Vec::new();
        let mut tmp = [0u8; 16384];
        let header_end = loop {
            if let Some(pos) = find_header_end(&buf) {
                break pos;
            }
            let n = stream.read(&mut tmp).expect("read request head");
            assert!(n > 0, "eof before header terminator");
            buf.extend_from_slice(&tmp[..n]);
        };
        let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
        let content_len: usize = head
            .lines()
            .find_map(|line| {
                let (k, v) = line.split_once(':')?;
                k.trim()
                    .eq_ignore_ascii_case("content-length")
                    .then(|| v.trim().parse::<usize>().ok())
                    .flatten()
            })
            .unwrap_or(0);
        let mut body = buf[header_end + 4..].to_vec();
        body.reserve(content_len.saturating_sub(body.len()));
        while body.len() < content_len {
            let need = (content_len - body.len()).min(tmp.len());
            let n = stream.read(&mut tmp[..need]).expect("read request body");
            assert!(n > 0, "eof mid-body");
            body.extend_from_slice(&tmp[..n]);
        }
        body.truncate(content_len);
        (head, body)
    }

    fn http_json_reply(body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(128 + body.len());
        write!(
            &mut out,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .unwrap();
        out.extend_from_slice(body);
        out
    }

    #[test]
    fn send_wave_requests_reuses_head_buffer_and_preserves_lane_stamps() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind rank");
        let port = listener.local_addr().unwrap().port();
        let lanes = 8usize;
        let requests: Vec<Request> = (0..lanes)
            .map(|lane| Request {
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                headers: vec![("X-Test-Lane".into(), lane.to_string())],
                body: format!(r#"{{"lane":{lane}}}"#).into_bytes(),
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            })
            .collect();
        let stamps: Vec<String> = (0..lanes)
            .map(|lane| format!("stamp-lane-{lane}"))
            .collect();

        let server = std::thread::spawn(move || {
            (0..lanes)
                .map(|_| {
                    let (mut stream, _) = listener.accept().expect("accept lane");
                    read_http_request(&mut stream)
                })
                .collect::<Vec<_>>()
        });

        let streams =
            send_wave_requests_stamped(port, &requests, 99, &stamps).expect("send stamped wave");
        assert_eq!(streams.len(), lanes);
        let observed = server.join().unwrap();

        for (lane, (head, body)) in observed.into_iter().enumerate() {
            let lower = head.to_ascii_lowercase();
            assert!(lower.contains("x-ember-wave-id: 99"), "{head}");
            assert!(
                lower.contains(&format!("x-ember-wave-lane: {lane}")),
                "{head}"
            );
            assert!(
                lower.contains(&format!("x-ember-wave-lanes: {lanes}")),
                "{head}"
            );
            assert!(
                lower.contains(&format!("x-ember-request-stamp: stamp-lane-{lane}")),
                "{head}"
            );
            assert_eq!(body, format!(r#"{{"lane":{lane}}}"#).as_bytes());
        }
    }

    /// Fast continuous lanes drain and release rank responder backpressure
    /// while slow lane 0 is still running, and a canceled lane returns `None`
    /// without failing sibling lanes.
    #[test]
    fn multiplexed_wave_continuous_read_drains_fast_lanes_before_slow_lane_and_handles_cancel() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind rank");
        let port = listener.local_addr().unwrap().port();
        let lanes = 6usize;
        let reply_bytes = 4 << 20; // 4 MiB each so a serial reader blocked on lane 0 stalls writers.
        let admission = Arc::new(crate::continuous::WorldAdmission::new(1));
        admission
            .announce_initial(11, lanes, &vec![false; lanes])
            .expect("announce continuous wave");

        let requests: Vec<Request> = (0..lanes)
            .map(|lane| Request {
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                headers: Vec::new(),
                body: format!(r#"{{"lane":{lane}}}"#).into_bytes(),
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            })
            .collect();

        let fast_writers_finished = Arc::new(AtomicUsize::new(0));
        let (read_started_tx, read_started_rx) = std::sync::mpsc::channel();
        let server = {
            let admission = Arc::clone(&admission);
            let fast_writers_finished = Arc::clone(&fast_writers_finished);
            std::thread::spawn(move || {
                let mut streams: Vec<Option<TcpStream>> = (0..lanes)
                    .map(|_| {
                        let (mut s, _) = listener.accept().expect("accept lane");
                        let _ = read_http_request(&mut s);
                        Some(s)
                    })
                    .collect();
                read_started_rx
                    .recv_timeout(Duration::from_secs(5))
                    .expect("reader entered poll loop");

                // Cancel lane 2 mid-read and close its socket without a reply.
                admission.cancel(crate::continuous::LaneKey::new(11, 2));
                drop(streams[2].take());

                // Write 4 MiB replies on lanes 1, 3, 4, 5 BEFORE writing lane 0.
                // A serial reader blocked on lane 0 would block these writes once
                // the loopback buffer fills; multiplexed polling drains them all
                // concurrently so every fast write completes before lane 0 starts.
                let mut handles = Vec::new();
                for lane in [1usize, 3, 4, 5] {
                    let mut stream = streams[lane].take().unwrap();
                    let finished = Arc::clone(&fast_writers_finished);
                    handles.push(std::thread::spawn(move || {
                        let body = vec![b'0' + lane as u8; reply_bytes];
                        let raw = http_json_reply(&body);
                        stream.write_all(&raw).expect("write fast lane");
                        let _ = stream.shutdown(std::net::Shutdown::Write);
                        finished.fetch_add(1, AtomicOrdering::SeqCst);
                    }));
                }
                for handle in handles {
                    handle.join().unwrap();
                }
                assert_eq!(
                    fast_writers_finished.load(AtomicOrdering::SeqCst),
                    4,
                    "all fast lane writers completed before lane 0 sent any byte"
                );
                let mut lane0 = streams[0].take().unwrap();
                let raw0 = http_json_reply(b"{\"lane\":0}");
                lane0.write_all(&raw0).expect("write slow lane 0");
            })
        };

        CONTINUOUS_READ_STARTED.set(Some(read_started_tx));
        let responses = send_wave_continuous(port, &requests, 11, &admission)
            .expect("multiplexed continuous wave succeeds");
        server.join().unwrap();

        assert_eq!(responses.len(), lanes);
        assert_eq!(
            responses[0].as_ref().expect("lane 0").body(),
            b"{\"lane\":0}"
        );
        assert!(responses[2].is_none(), "canceled lane 2 is absent");
        for lane in [1usize, 3, 4, 5] {
            let body = responses[lane].as_ref().expect("fast lane").body();
            assert_eq!(body.len(), reply_bytes);
            assert!(body.iter().all(|&b| b == b'0' + lane as u8));
        }
    }

    #[test]
    fn multiplexed_wave_read_matches_serial_order_and_status() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind rank");
        let port = listener.local_addr().unwrap().port();
        let lanes = 8usize;
        let requests: Vec<Request> = (0..lanes)
            .map(|lane| Request {
                method: "POST".into(),
                path: "/v1/completions".into(),
                headers: Vec::new(),
                body: format!(r#"{{"lane":{lane}}}"#).into_bytes(),
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            })
            .collect();

        let server = std::thread::spawn(move || {
            let mut accepted: Vec<TcpStream> = (0..lanes)
                .map(|_| {
                    let (mut s, _) = listener.accept().expect("accept");
                    let _ = read_http_request(&mut s);
                    s
                })
                .collect();
            for lane in [7usize, 5, 3, 1, 6, 4, 2, 0] {
                let body = format!(r#"{{"reply_lane":{lane}}}"#);
                let raw = http_json_reply(body.as_bytes());
                accepted[lane].write_all(&raw).expect("reply");
                let _ = accepted[lane].shutdown(std::net::Shutdown::Write);
            }
        });

        let responses = send_wave(port, &requests, 55).expect("send_wave");
        server.join().unwrap();
        assert_eq!(responses.len(), lanes);
        for (lane, resp) in responses.iter().enumerate() {
            assert_eq!(resp.status, 200);
            assert_eq!(
                resp.body(),
                format!(r#"{{"reply_lane":{lane}}}"#).as_bytes()
            );
        }
    }

    #[test]
    fn multiplexed_wave_read_fails_typed_on_uncanceled_eof() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind rank");
        let port = listener.local_addr().unwrap().port();
        let requests: Vec<Request> = (0..4)
            .map(|lane| Request {
                method: "POST".into(),
                path: "/v1/completions".into(),
                headers: Vec::new(),
                body: format!(r#"{{"lane":{lane}}}"#).into_bytes(),
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            })
            .collect();
        let server = std::thread::spawn(move || {
            let mut accepted: Vec<TcpStream> = (0..4)
                .map(|_| {
                    let (mut s, _) = listener.accept().expect("accept");
                    let _ = read_http_request(&mut s);
                    s
                })
                .collect();
            // Drop lane 2 with no HTTP response while other lanes reply.
            let _ = accepted.remove(2);
            for mut s in accepted {
                let raw = http_json_reply(b"{\"ok\":true}");
                let _ = s.write_all(&raw);
            }
        });
        let Err(err) = send_wave(port, &requests, 88) else {
            panic!("truncated lane must fail");
        };
        server.join().unwrap();
        assert!(err.contains(&format!("rank port {port}")), "{err}");
    }

    #[test]
    fn zero_alloc_content_type_helpers_match_string_oracle() {
        let headers: &[&[u8]] = &[
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n\r\n",
            b"HTTP/1.1 200 OK\r\ncontent-type:   TEXT/EVENT-STREAM; CHARSET=UTF-8  \r\n\r\n",
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n",
            b"HTTP/1.1 200 OK\r\nX-Other: 1\r\n\r\n",
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; note=caf\xc3\xa9\r\n\r\n",
            b"HTTP/1.1 200 OK\r\n\xc2\xa0Content-Type: text/event-stream\r\n\r\n",
            b"HTTP/1.1 200 OK\nContent-Type: application/json\r\n\r\n",
            b"HTTP/1.1 200 OK: ok\r\nX-A: 1\r\nContent-Type: text/event-stream\r\n\r\n",
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Type: text/event-stream\r\n\r\n",
            b"HTTP/1.1 200 OK\r\n\r\n",
            b"truncated-without-crlfcrlf",
        ];
        for &a in headers {
            if let Ok(resp) = parse_response(a.to_vec()) {
                let oracle_sse = resp.status == 200
                    && response_content_type(a).is_some_and(|v| v.starts_with("text/event-stream"));
                assert_eq!(is_event_stream_response(&resp), oracle_sse);
            }
            for &b in headers {
                assert_eq!(
                    response_content_types_match(a, b),
                    response_content_type(a) == response_content_type(b)
                );
            }
        }
    }

    #[cfg(unix)]
    fn tcp_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback");
        let addr = listener.local_addr().expect("local_addr");
        let client = TcpStream::connect(addr).expect("connect loopback");
        let (server, _) = listener.accept().expect("accept loopback");
        (client, server)
    }

    /// Multiplexed `poll(2)` wave relay completes fast lanes and fires
    /// `on_lane_complete` immediately while slower sibling lanes are still open.
    #[cfg(unix)]
    #[test]
    fn relay_wave_poll_clients_completes_fast_lanes_before_slow_sibling() {
        let lanes = 4usize;
        let ports = [19001u16, 19002u16];
        let mut client_readers = Vec::with_capacity(lanes);
        let mut client_streams = Vec::with_capacity(lanes);
        let mut lane_streams = Vec::with_capacity(lanes);
        let mut rank_writers: Vec<Vec<TcpStream>> = (0..lanes).map(|_| Vec::new()).collect();

        for writers in &mut rank_writers {
            let (c_side, s_side) = tcp_pair();
            client_readers.push(c_side);
            client_streams.push(ClientStream::tcp(s_side, true));
            let mut per_lane = Vec::with_capacity(ports.len());
            for _ in 0..ports.len() {
                let (r_read, r_write) = tcp_pair();
                per_lane.push(r_read);
                writers.push(r_write);
            }
            lane_streams.push(per_lane);
        }

        let (fast_done_tx, fast_done_rx) = std::sync::mpsc::channel();
        let rank_thread = std::thread::spawn(move || {
            let sse_head = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n";
            // Finish lane 2 immediately while lanes 0, 1, 3 stay open waiting for
            // the callback signal proving lane 2 completed before they closed.
            for _ in 0..2 {
                let mut w = rank_writers[2].remove(0);
                w.write_all(sse_head).unwrap();
                w.write_all(b"data: {\"lane\":2,\"delta\":\"fast\"}\n\n")
                    .unwrap();
                w.write_all(b"data: [DONE]\n\n").unwrap();
                drop(w);
            }
            fast_done_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("fast lane 2 must complete before slow siblings close");

            for (lane, mut writers) in rank_writers.into_iter().enumerate() {
                if lane == 2 {
                    continue;
                }
                for mut w in writers.drain(..) {
                    w.write_all(sse_head).unwrap();
                    w.write_all(format!("data: {{\"lane\":{lane}}}\n\n").as_bytes())
                        .unwrap();
                    w.write_all(b"data: [DONE]\n\n").unwrap();
                    drop(w);
                }
            }
        });

        let commits = vec![Some(StreamCommit::Done); lanes];
        let publish = vec![true; lanes];
        let mut client_refs: Vec<Option<&mut ClientStream>> =
            client_streams.iter_mut().map(Some).collect();
        let mut order = Vec::new();
        let mut relays: Vec<Option<LaneRelay>> = (0..lanes).map(|_| None).collect();

        relay_wave_poll_clients(
            lane_streams,
            &ports,
            &commits,
            &publish,
            &mut client_refs,
            |lane, client, relay| {
                order.push(lane);
                assert!(relay.started, "lane {lane} should have started SSE");
                assert!(!relay.broken, "lane {lane} should not be broken");
                assert_eq!(relay.held_commit, b"data: [DONE]\n\n");
                assert_eq!(relay.responses.len(), 2);
                assert!(write_client(client, &relay.held_commit));
                relays[lane] = Some(relay);
                if lane == 2 {
                    let _ = fast_done_tx.send(());
                }
            },
        );
        rank_thread.join().unwrap();
        drop(client_streams);

        assert_eq!(order[0], 2, "fast lane 2 must complete first: {order:?}");
        assert_eq!(order.len(), lanes);
        for (lane, mut reader) in client_readers.into_iter().enumerate() {
            let mut body = String::new();
            reader.read_to_string(&mut body).unwrap();
            assert!(
                body.contains(&format!("\"lane\":{lane}")),
                "lane {lane} body: {body}"
            );
            assert!(
                body.ends_with("data: [DONE]\n\n"),
                "lane {lane} missing [DONE]: {body}"
            );
        }
    }

    /// A stalled backpressured client on lane 0 must not stall healthy lane 1
    /// and must time out cleanly after `write_timeout` with `broken == true`.
    #[cfg(unix)]
    #[test]
    fn relay_wave_poll_clients_isolates_slow_backpressured_client_and_times_out_cleanly() {
        let ports = [19011u16, 19012u16];
        let (c0_read, c0_write) = tcp_pair();
        let (mut c1_read, c1_write) = tcp_pair();
        let mut client_streams = vec![
            ClientStream::tcp(c0_write, true),
            ClientStream::tcp(c1_write, true),
        ];

        let mut lane_streams = Vec::with_capacity(2);
        let mut rank_writers: Vec<Vec<TcpStream>> = vec![Vec::new(), Vec::new()];
        for writers in &mut rank_writers {
            let mut per_lane = Vec::with_capacity(2);
            for _ in 0..2 {
                let (r_read, r_write) = tcp_pair();
                per_lane.push(r_read);
                writers.push(r_write);
            }
            lane_streams.push(per_lane);
        }

        // Keep `c0_read` open without ever reading from it so lane 0's kernel
        // send buffer fills up and triggers `WouldBlock` + `POLLOUT` spillover.
        let (lane1_done_tx, lane1_done_rx) = std::sync::mpsc::channel();
        let rank_thread = std::thread::spawn(move || {
            let sse_head = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n";
            let big_chunk = format!("data: {}\n\n", "x".repeat(32 * 1024));
            let mut r0_l0 = rank_writers[0].remove(0);
            let mut r1_l0 = rank_writers[0].remove(0);
            let mut r0_l1 = rank_writers[1].remove(0);
            let mut r1_l1 = rank_writers[1].remove(0);

            // Spawn lane 0 feeder that blasts > 8 MiB until broken/closed.
            let l0_feeder = std::thread::spawn(move || {
                let _ = r0_l0.write_all(sse_head);
                let _ = r1_l0.write_all(sse_head);
                for _ in 0..300 {
                    if r0_l0.write_all(big_chunk.as_bytes()).is_err() {
                        break;
                    }
                    let _ = r1_l0.write_all(b"data: ok\n\n");
                }
            });

            // Healthy lane 1 sends and closes immediately while lane 0 is stalled.
            for w in [&mut r0_l1, &mut r1_l1] {
                w.write_all(sse_head).unwrap();
                w.write_all(b"data: {\"lane\":1,\"ok\":true}\n\n").unwrap();
                w.write_all(b"data: [DONE]\n\n").unwrap();
            }
            drop(r0_l1);
            drop(r1_l1);
            lane1_done_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("healthy lane 1 must complete without waiting on stalled lane 0");
            l0_feeder.join().unwrap();
        });

        let commits = [Some(StreamCommit::Done), Some(StreamCommit::Done)];
        let publish = [true, true];
        let mut client_refs: Vec<Option<&mut ClientStream>> =
            client_streams.iter_mut().map(Some).collect();
        let mut results: [Option<LaneRelay>; 2] = [None, None];
        let mut completion_order = Vec::new();

        relay_wave_poll_clients_with_write_timeout(
            lane_streams,
            &ports,
            &commits,
            &publish,
            &mut client_refs,
            Duration::from_millis(120),
            |lane, client, relay| {
                completion_order.push(lane);
                if lane == 1 {
                    assert!(write_client(client, &relay.held_commit));
                    let _ = lane1_done_tx.send(());
                }
                results[lane] = Some(relay);
            },
        );
        rank_thread.join().unwrap();
        drop(c0_read);

        assert_eq!(completion_order, vec![1, 0]);
        let r0 = results[0].as_ref().unwrap();
        let r1 = results[1].as_ref().unwrap();
        assert!(r0.broken, "stalled lane 0 must time out as broken");
        assert!(!r1.broken && r1.error.is_none() && r1.started);
        let (_, cap0_failed) = client_streams[0].take_captured();
        assert!(cap0_failed, "stalled lane 0 must mark capture failed");
        drop(client_streams);

        let mut c1_body = String::new();
        c1_read.read_to_string(&mut c1_body).unwrap();
        assert!(c1_body.contains("\"lane\":1") && c1_body.ends_with("data: [DONE]\n\n"));
    }

    /// Pre-refused (`publish = false`) lanes drain silently with zero bytes
    /// written to the client, while healthy and disconnected lanes coexist cleanly.
    #[cfg(unix)]
    #[test]
    fn relay_wave_poll_clients_handles_unpublish_drain_and_client_disconnect() {
        let ports = [19021u16, 19022u16];
        let (mut c0_read, c0_write) = tcp_pair();
        let (mut c1_read, c1_write) = tcp_pair();
        let (c2_read, c2_write) = tcp_pair();
        drop(c2_read); // Client 2 disconnected before reply arrives.

        let mut client_streams = vec![
            ClientStream::tcp(c0_write, true),
            ClientStream::tcp(c1_write, true),
            ClientStream::tcp(c2_write, true),
        ];
        let mut lane_streams = Vec::with_capacity(3);
        let mut rank_writers: Vec<Vec<TcpStream>> = vec![Vec::new(), Vec::new(), Vec::new()];
        for writers in &mut rank_writers {
            let mut per_lane = Vec::with_capacity(2);
            for _ in 0..2 {
                let (r_read, r_write) = tcp_pair();
                per_lane.push(r_read);
                writers.push(r_write);
            }
            lane_streams.push(per_lane);
        }

        let rank_thread = std::thread::spawn(move || {
            let sse_head = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n";
            for (lane, mut writers) in rank_writers.into_iter().enumerate() {
                for mut w in writers.drain(..) {
                    let _ = w.write_all(sse_head);
                    for k in 0..4 {
                        if w.write_all(
                            format!("data: {{\"lane\":{lane},\"k\":{k}}}\n\n").as_bytes(),
                        )
                        .is_err()
                        {
                            break;
                        }
                    }
                    let _ = w.write_all(b"data: [DONE]\n\n");
                }
            }
        });

        let commits = [Some(StreamCommit::Done); 3];
        let publish = [true, false, true];
        let mut client_refs: Vec<Option<&mut ClientStream>> =
            client_streams.iter_mut().map(Some).collect();
        let mut relays: [Option<LaneRelay>; 3] = [None, None, None];

        relay_wave_poll_clients(
            lane_streams,
            &ports,
            &commits,
            &publish,
            &mut client_refs,
            |lane, client, relay| {
                if lane == 0 {
                    assert!(write_client(client, &relay.held_commit));
                }
                relays[lane] = Some(relay);
            },
        );
        rank_thread.join().unwrap();
        drop(client_streams);

        let r0 = relays[0].as_ref().unwrap();
        let r1 = relays[1].as_ref().unwrap();
        let r2 = relays[2].as_ref().unwrap();
        assert!(!r0.broken && r0.error.is_none() && r0.responses.len() == 2);
        assert!(!r1.broken && r1.error.is_none() && r1.responses.len() == 2);
        assert!(r2.broken, "disconnected lane 2 must report broken");

        let mut b0 = String::new();
        c0_read.read_to_string(&mut b0).unwrap();
        assert!(b0.contains("\"lane\":0") && b0.ends_with("data: [DONE]\n\n"));

        let mut b1 = Vec::new();
        c1_read.read_to_end(&mut b1).unwrap();
        assert!(b1.is_empty(), "unpublished lane 1 must receive 0 bytes");
    }

    #[cfg(unix)]
    #[test]
    #[ignore = "CPU A/B microbenchmark comparing multiplexed poll(2) wave relay vs thread-per-lane at C=64 x 4 ranks"]
    fn bench_relay_wave_poll_vs_threaded_c64() {
        let lanes = 64usize;
        let ranks = 4usize;
        let ports = [19100u16, 19101, 19102, 19103];
        let mut sse_payload =
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n".to_vec();
        for tok in 0..8 {
            sse_payload.extend_from_slice(
                format!("data: {{\"choices\":[{{\"delta\":{{\"content\":\"tok{tok}\"}}}}]}}\n\n")
                    .as_bytes(),
            );
        }
        sse_payload.extend_from_slice(b"data: [DONE]\n\n");
        let payload = Arc::new(sse_payload);

        let run_once = |multiplexed: bool| -> (Duration, Vec<Vec<u8>>) {
            let mut client_readers = Vec::with_capacity(lanes);
            let mut client_streams = Vec::with_capacity(lanes);
            let mut lane_streams = Vec::with_capacity(lanes);
            let mut rank_writers: Vec<TcpStream> = Vec::with_capacity(lanes * ranks);
            for _ in 0..lanes {
                let (c_read, c_write) = tcp_pair();
                client_readers.push(c_read);
                client_streams.push(ClientStream::tcp(c_write, false));
                let mut per_lane = Vec::with_capacity(ranks);
                for _ in 0..ranks {
                    let (r_read, r_write) = tcp_pair();
                    per_lane.push(r_read);
                    rank_writers.push(r_write);
                }
                lane_streams.push(per_lane);
            }
            let payload_ref = Arc::clone(&payload);
            let writer_handle = std::thread::spawn(move || {
                for mut w in rank_writers {
                    w.write_all(&payload_ref).unwrap();
                }
            });
            let reader_handle = std::thread::spawn(move || {
                let mut out = Vec::with_capacity(lanes);
                for mut r in client_readers {
                    let mut buf = Vec::new();
                    r.read_to_end(&mut buf).unwrap();
                    out.push(buf);
                }
                out
            });

            let commits = vec![Some(StreamCommit::Done); lanes];
            let publish = vec![true; lanes];
            let t0 = Instant::now();
            if multiplexed {
                let mut client_refs: Vec<Option<&mut ClientStream>> =
                    client_streams.iter_mut().map(Some).collect();
                relay_wave_poll_clients(
                    lane_streams,
                    &ports,
                    &commits,
                    &publish,
                    &mut client_refs,
                    |_lane, client, relay| {
                        assert!(!relay.broken && relay.error.is_none());
                        assert!(write_client(client, &relay.held_commit));
                    },
                );
            } else {
                std::thread::scope(|scope| {
                    let handles: Vec<_> = client_streams
                        .iter_mut()
                        .zip(lane_streams)
                        .enumerate()
                        .map(|(lane, (client, streams))| {
                            let lane_commit = commits[lane];
                            scope.spawn(move || {
                                let relay = relay_lane(streams, &ports, lane_commit, true, client);
                                assert!(!relay.broken && relay.error.is_none());
                                assert!(write_client(client, &relay.held_commit));
                            })
                        })
                        .collect();
                    for h in handles {
                        h.join().unwrap();
                    }
                });
            }
            let elapsed = t0.elapsed();
            drop(client_streams);
            writer_handle.join().unwrap();
            let bodies = reader_handle.join().unwrap();
            (elapsed, bodies)
        };

        // Warmup + parity check.
        let (_, b_mux) = run_once(true);
        let (_, b_thr) = run_once(false);
        assert_eq!(b_mux, b_thr);

        let rounds = 8usize;
        let mut mux_us = Vec::with_capacity(rounds);
        let mut thr_us = Vec::with_capacity(rounds);
        for r in 0..rounds {
            if r % 2 == 0 {
                let (d_m, _) = run_once(true);
                let (d_t, _) = run_once(false);
                mux_us.push(d_m.as_secs_f64() * 1e6);
                thr_us.push(d_t.as_secs_f64() * 1e6);
            } else {
                let (d_t, _) = run_once(false);
                let (d_m, _) = run_once(true);
                thr_us.push(d_t.as_secs_f64() * 1e6);
                mux_us.push(d_m.as_secs_f64() * 1e6);
            }
        }
        mux_us.sort_by(f64::total_cmp);
        thr_us.sort_by(f64::total_cmp);
        let med_mux = mux_us[rounds / 2];
        let med_thr = thr_us[rounds / 2];
        eprintln!(
            "BENCH_WORLD_PROXY_STREAM_WAVE_C64x4 threaded_med_us={med_thr:.1} poll_mux_med_us={med_mux:.1} speedup={:.2}x threaded_min_us={:.1} poll_mux_min_us={:.1}",
            med_thr / med_mux,
            thr_us[0],
            mux_us[0]
        );
    }

    /// Linux `epoll` wave relay scales O(ready) rather than O(L * R * wakeups)
    /// when lanes complete in lockstep while siblings remain open.
    #[cfg(target_os = "linux")]
    #[test]
    fn relay_wave_poll_clients_epoll_scales_o_ready_on_staggered_c64x2() {
        const LANES: usize = 64;
        const RANKS: usize = 2;
        let ports = [19041u16, 19042u16];
        let mut client_readers = Vec::with_capacity(LANES);
        let mut client_streams = Vec::with_capacity(LANES);
        let mut lane_streams = Vec::with_capacity(LANES);
        let mut rank_writers: Vec<Vec<TcpStream>> = (0..LANES).map(|_| Vec::new()).collect();

        for writers in &mut rank_writers {
            let (c_read, c_write) = tcp_pair();
            client_readers.push(c_read);
            client_streams.push(ClientStream::tcp(c_write, true));
            let mut per_lane = Vec::with_capacity(RANKS);
            for _ in 0..RANKS {
                let (r_read, r_write) = tcp_pair();
                per_lane.push(r_read);
                writers.push(r_write);
            }
            lane_streams.push(per_lane);
        }

        let (lane_done_tx, lane_done_rx) = std::sync::mpsc::channel::<usize>();
        let rank_thread = std::thread::spawn(move || {
            let sse_head = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n";
            // Complete lanes 0..32 strictly one at a time in lockstep while
            // lanes 32..64 stay open, forcing >= 32 distinct wakeups.
            for (lane, writers) in rank_writers.iter_mut().enumerate().take(32) {
                for mut w in writers.drain(..) {
                    w.write_all(sse_head).unwrap();
                    w.write_all(format!("data: {{\"lane\":{lane}}}\n\n").as_bytes())
                        .unwrap();
                    w.write_all(b"data: [DONE]\n\n").unwrap();
                    drop(w);
                }
                let completed = lane_done_rx
                    .recv_timeout(Duration::from_secs(5))
                    .expect("lockstep lane must complete while siblings remain open");
                assert_eq!(completed, lane);
            }
            for (lane, writers) in rank_writers.iter_mut().enumerate().skip(32) {
                for mut w in writers.drain(..) {
                    w.write_all(sse_head).unwrap();
                    w.write_all(format!("data: {{\"lane\":{lane}}}\n\n").as_bytes())
                        .unwrap();
                    w.write_all(b"data: [DONE]\n\n").unwrap();
                    drop(w);
                }
            }
        });

        let commits = [Some(StreamCommit::Done); LANES];
        let publish = [true; LANES];
        let mut client_refs: Vec<Option<&mut ClientStream>> =
            client_streams.iter_mut().map(Some).collect();
        let mut order = Vec::with_capacity(LANES);

        reset_wave_mux_wait_scans();
        relay_wave_poll_clients(
            lane_streams,
            &ports,
            &commits,
            &publish,
            &mut client_refs,
            |lane, client, relay| {
                order.push(lane);
                assert!(relay.started, "lane {lane} should have started SSE");
                assert!(!relay.broken, "lane {lane} should not be broken");
                assert!(relay.error.is_none(), "lane {lane}: {:?}", relay.error);
                assert_eq!(relay.held_commit, b"data: [DONE]\n\n");
                assert_eq!(relay.responses.len(), RANKS);
                assert!(write_client(client, &relay.held_commit));
                if lane < 32 {
                    let _ = lane_done_tx.send(lane);
                }
            },
        );
        let scans = wave_mux_wait_scans();
        rank_thread.join().unwrap();
        drop(client_streams);

        assert_eq!(order.len(), LANES);
        assert!(
            order[..32].iter().copied().eq(0..32),
            "first 32 completions must preserve lockstep order: {:?}",
            &order[..32]
        );
        assert!(
            scans > 0 && scans <= LANES * RANKS * 4,
            "expected O(ready) epoll event scans (<= {}), got {scans}",
            LANES * RANKS * 4
        );
        for (lane, mut reader) in client_readers.into_iter().enumerate() {
            let mut body = String::new();
            reader.read_to_string(&mut body).unwrap();
            assert!(
                body.contains(&format!("\"lane\":{lane}")),
                "lane {lane} body: {body}"
            );
            assert!(
                body.ends_with("data: [DONE]\n\n"),
                "lane {lane} missing [DONE]: {body}"
            );
        }
    }

    /// Linux `epoll` + `ProgressLru` in `read_wave_streams_poll` scales O(ready)
    /// on staggered responses and preserves idle timeout and cancel parity.
    #[cfg(target_os = "linux")]
    #[test]
    fn read_wave_streams_poll_epoll_o_ready_and_timeout_cancel_parity() {
        const LANES: usize = 32;
        let mut streams = Vec::with_capacity(LANES);
        let mut writers = Vec::with_capacity(LANES);
        for _ in 0..LANES {
            let (r, w) = tcp_pair();
            streams.push(r);
            writers.push(w);
        }

        let writer_thread = std::thread::spawn(move || {
            for (lane, mut w) in writers.into_iter().enumerate() {
                if lane < 20 {
                    std::thread::sleep(Duration::from_millis(3));
                }
                let body = format!("lane-{lane}");
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                );
                w.write_all(resp.as_bytes()).unwrap();
                drop(w);
            }
        });

        reset_wave_mux_wait_scans();
        let responses = read_wave_streams_poll(19050, streams, Duration::from_secs(5), None)
            .expect("staggered buffered wave read succeeds");
        let scans = wave_mux_wait_scans();
        writer_thread.join().unwrap();

        assert_eq!(responses.len(), LANES);
        for (lane, resp) in responses.iter().enumerate() {
            let resp = resp.as_ref().expect("lane response present");
            assert_eq!(resp.status, 200);
            assert_eq!(resp.body(), format!("lane-{lane}").as_bytes());
        }
        assert!(
            scans > 0 && scans <= LANES * 4,
            "expected O(ready) epoll scans (<= {}), got {scans}",
            LANES * 4
        );

        // Idle non-canceled stream must time out with `"timed out"`.
        let (r0, mut w0) = tcp_pair();
        let (r1, _w1) = tcp_pair();
        w0.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\nok-lane-0")
            .unwrap();
        drop(w0);
        let Err(err) = read_wave_streams_poll(19051, vec![r0, r1], Duration::from_millis(60), None)
        else {
            panic!("idle non-canceled stream must time out");
        };
        assert!(err.contains("timed out"), "unexpected timeout err: {err}");

        // Idle canceled stream returns `Ok(vec![Some(resp0), None])`.
        let (r0, mut w0) = tcp_pair();
        let (r1, _w1) = tcp_pair();
        w0.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\nok-lane-0")
            .unwrap();
        drop(w0);
        let admission = crate::continuous::WorldAdmission::new(1);
        admission
            .announce_initial(7, 2, &[false; 2])
            .expect("announce wave 7");
        admission.cancel(crate::continuous::LaneKey::new(7, 1));
        let canceled = read_wave_streams_poll(
            19052,
            vec![r0, r1],
            Duration::from_millis(60),
            Some((7, &admission)),
        )
        .expect("canceled idle stream returns None without error");
        assert_eq!(canceled.len(), 2);
        let resp0 = canceled[0].as_ref().expect("lane 0 response present");
        assert_eq!(resp0.status, 200);
        assert_eq!(resp0.body(), b"ok-lane-0");
        assert!(canceled[1].is_none(), "canceled lane 1 must return None");
    }

    /// Backpressured lane 0 must pause rank 0 while `EPOLLOUT`/`POLLOUT` drains
    /// the client buffer, then resume rank 0 cleanly and deliver every byte
    /// without stalling healthy sibling lane 1.
    #[cfg(unix)]
    #[test]
    fn relay_wave_poll_clients_resumes_rank0_after_client_backpressure_drains() {
        const CHUNKS: usize = 200;
        let ports = [19061u16, 19062u16];
        let sse_head = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n";
        let big_chunk = format!("data: {}\n\n", "x".repeat(32 * 1024));
        let expected_len = sse_head.len() + CHUNKS * big_chunk.len() + b"data: [DONE]\n\n".len();

        let (mut c0_read, c0_write) = tcp_pair();
        let (mut c1_read, c1_write) = tcp_pair();
        let mut client_streams = [
            ClientStream::tcp(c0_write, true),
            ClientStream::tcp(c1_write, true),
        ];

        let mut lane_streams = Vec::with_capacity(2);
        let mut rank_writers: [Vec<TcpStream>; 2] = [Vec::new(), Vec::new()];
        for writers in &mut rank_writers {
            let mut per_lane = Vec::with_capacity(2);
            for _ in 0..2 {
                let (r_read, r_write) = tcp_pair();
                per_lane.push(r_read);
                writers.push(r_write);
            }
            lane_streams.push(per_lane);
        }

        // Delay reading `c0_read` briefly so lane 0 fills its kernel send buffer
        // and enters `EPOLLOUT`/`POLLOUT` backpressure, then drain to EOF.
        let c0_reader = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(40));
            let mut body = Vec::with_capacity(expected_len);
            c0_read.read_to_end(&mut body).unwrap();
            body
        });

        let [mut l0_writers, mut l1_writers] = rank_writers;
        let big_chunk_send = big_chunk;
        let rank_thread = std::thread::spawn(move || {
            let mut r0_l0 = l0_writers.remove(0);
            let mut r1_l0 = l0_writers.remove(0);
            let mut r0_l1 = l1_writers.remove(0);
            let mut r1_l1 = l1_writers.remove(0);

            let l0_feeder = std::thread::spawn(move || {
                r0_l0.write_all(sse_head).unwrap();
                r1_l0.write_all(sse_head).unwrap();
                for _ in 0..CHUNKS {
                    r0_l0.write_all(big_chunk_send.as_bytes()).unwrap();
                    r1_l0.write_all(b"data: ok\n\n").unwrap();
                }
                r0_l0.write_all(b"data: [DONE]\n\n").unwrap();
                r1_l0.write_all(b"data: [DONE]\n\n").unwrap();
            });

            for w in [&mut r0_l1, &mut r1_l1] {
                w.write_all(sse_head).unwrap();
                w.write_all(b"data: {\"lane\":1,\"ok\":true}\n\n").unwrap();
                w.write_all(b"data: [DONE]\n\n").unwrap();
            }
            drop(r0_l1);
            drop(r1_l1);
            l0_feeder.join().unwrap();
        });

        let commits = [Some(StreamCommit::Done), Some(StreamCommit::Done)];
        let publish = [true, true];
        let mut client_refs: Vec<Option<&mut ClientStream>> =
            client_streams.iter_mut().map(Some).collect();
        let mut results: [Option<LaneRelay>; 2] = [None, None];

        relay_wave_poll_clients_with_write_timeout(
            lane_streams,
            &ports,
            &commits,
            &publish,
            &mut client_refs,
            Duration::from_secs(5),
            |lane, client, relay| {
                assert!(write_client(client, &relay.held_commit));
                results[lane] = Some(relay);
            },
        );
        rank_thread.join().unwrap();
        drop(client_streams);

        let r0 = results[0].as_ref().unwrap();
        let r1 = results[1].as_ref().unwrap();
        assert!(
            !r0.broken && r0.error.is_none() && r0.started && r0.responses.len() == 2,
            "lane 0 failed after backpressure drain: broken={} err={:?}",
            r0.broken,
            r0.error
        );
        assert!(
            !r1.broken && r1.error.is_none() && r1.started && r1.responses.len() == 2,
            "lane 1 failed: broken={} err={:?}",
            r1.broken,
            r1.error
        );

        let c0_body = c0_reader.join().unwrap();
        assert_eq!(c0_body.len(), expected_len);
        assert!(c0_body.ends_with(b"data: [DONE]\n\n"));

        let mut c1_body = String::new();
        c1_read.read_to_string(&mut c1_body).unwrap();
        assert!(c1_body.contains("\"lane\":1") && c1_body.ends_with("data: [DONE]\n\n"));
    }
}
