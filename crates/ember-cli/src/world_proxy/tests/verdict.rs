//! World-front tests: agreement verdicts, divergence sites and the stamping
//! and record rules they cover.

use super::*;

pub(super) fn pair() -> (TcpStream, TcpStream) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind pair");
    let address = listener.local_addr().unwrap();
    let client = TcpStream::connect(address).expect("connect pair");
    let (server, _) = listener.accept().expect("accept pair");
    (server, client)
}

/// One buffered lane whose client is a test sink, not a socket.
pub(super) fn incoming(path: &str) -> (Incoming, TestSink) {
    let sink = TestSink::default();
    (
        Incoming {
            stream: ClientStream::Sink(sink.clone()),
            request: Request {
                method: "POST".into(),
                path: path.into(),
                headers: Vec::new(),
                body: b"{}".to_vec(),
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            },
            head_at: Instant::now(),
            _lane: crate::serve::drain::Lane::untracked(),
            capture: None,
        },
        sink,
    )
}

/// The adaptive gather at the shipped gap and cap. `settle` is the
/// diagnostic switch only: zero takes what is already queued.
pub(super) fn adaptive_gather(settle: Duration) -> GatherPolicy {
    GatherPolicy {
        settle,
        mode: SettleMode::Adaptive,
        quiet_gap: WAVE_QUIET_GAP,
        cap: WAVE_GATHER_CAP,
    }
}

/// The pre-adaptive control arm.
pub(super) fn fixed_gather(settle: Duration) -> GatherPolicy {
    GatherPolicy {
        settle,
        mode: SettleMode::Fixed,
        quiet_gap: WAVE_QUIET_GAP,
        cap: WAVE_GATHER_CAP,
    }
}

/// A deterministic clock/channel/busy backend for the front collector.
/// Nothing sleeps and no wall clock is read: arrivals are absolute times
/// after `base`, and `busy` intervals model waves in flight.
pub(super) struct FakeWaveIo {
    pub(super) base: Instant,
    pub(super) now: Instant,
    pub(super) arrivals: std::collections::VecDeque<(Instant, Incoming)>,
    pub(super) busy: Vec<(Instant, Instant)>,
}

impl FakeWaveIo {
    pub(super) fn new(base: Instant, busy_us: &[(u64, u64)]) -> Self {
        Self {
            base,
            now: base,
            arrivals: std::collections::VecDeque::new(),
            busy: busy_us
                .iter()
                .map(|(start, end)| {
                    (
                        base + Duration::from_micros(*start),
                        base + Duration::from_micros(*end),
                    )
                })
                .collect(),
        }
    }

    pub(super) fn at(&self, us: u64) -> Instant {
        self.base + Duration::from_micros(us)
    }

    /// Queue a same-route arrival at `us` after `base`, returning its sink.
    /// The head arrives with the body: this is the plain client timeline.
    pub(super) fn queue(&mut self, us: u64, path: &str) -> TestSink {
        self.queue_body(us, us, path)
    }

    /// Queue a request whose head is seen at `head_us` and whose completed
    /// body is queued at `body_us`, the long-prompt timeline.
    pub(super) fn queue_body(&mut self, head_us: u64, body_us: u64, path: &str) -> TestSink {
        let (mut item, sink) = incoming(path);
        item.head_at = self.at(head_us);
        self.arrivals.push_back((self.at(body_us), item));
        sink
    }

    pub(super) fn elapsed_us(&self) -> u64 {
        self.now.saturating_duration_since(self.base).as_micros() as u64
    }
}

impl WaveIo for FakeWaveIo {
    fn now(&self) -> Instant {
        self.now
    }

    fn busy(&self) -> bool {
        self.busy
            .iter()
            .any(|(start, end)| *start <= self.now && self.now < *end)
    }

    fn pending_heads(&self) -> usize {
        // Exactly the production rule: a head is announced once its
        // header block is parsed and retires when its body is handed over.
        self.arrivals
            .iter()
            .filter(|(at, item)| item.head_at <= self.now && *at > self.now)
            .count()
    }

    fn try_recv(&mut self) -> Option<Incoming> {
        match self.arrivals.front() {
            Some((at, _)) if *at <= self.now => self.arrivals.pop_front().map(|(_, item)| item),
            _ => None,
        }
    }

    fn recv(&mut self) -> WaveWake {
        let (at, item) = self
            .arrivals
            .pop_front()
            .expect("fake collector recv needs a queued arrival");
        if at > self.now {
            self.now = at;
        }
        WaveWake::Item(item)
    }

    fn recv_until(&mut self, deadline: Instant) -> WaveWake {
        if let Some((at, _)) = self.arrivals.front() {
            if *at <= deadline {
                let (at, item) = self.arrivals.pop_front().expect("front arrival");
                if at > self.now {
                    self.now = at;
                }
                return WaveWake::Item(item);
            }
        }
        if deadline > self.now {
            self.now = deadline;
        }
        WaveWake::Timeout
    }

    fn sleep_until(&mut self, deadline: Instant) {
        if deadline > self.now {
            self.now = deadline;
        }
    }
}

pub(super) fn header_of<'a>(headers: &'a str, name: &str) -> Option<&'a str> {
    headers.lines().find_map(|line| {
        let (field, value) = line.split_once(':')?;
        field
            .trim()
            .eq_ignore_ascii_case(name)
            .then(|| value.trim())
    })
}

/// A rank that answers with the lane header it received and records every
/// `(wave, lane, lanes)` it saw. One digest for all lanes.
pub(super) fn lane_echo_rank(
    seen: Arc<std::sync::Mutex<Vec<(u64, usize, usize)>>>,
    digest: &'static str,
) -> u16 {
    lane_rank(seen, digest, None)
}

/// The same rank, but one lane answers a per-request 500 (a prompt the
/// sampler refuses) instead of its echo body.
pub(super) fn lane_rank(
    seen: Arc<std::sync::Mutex<Vec<(u64, usize, usize)>>>,
    digest: &'static str,
    fail_lane: Option<usize>,
) -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind lane rank");
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = match stream {
                Ok(stream) => stream,
                Err(_) => continue,
            };
            let mut buf = Vec::new();
            let mut chunk = [0u8; 2048];
            let header_end = loop {
                if let Some(pos) = find_header_end(&buf) {
                    break pos;
                }
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break buf.len(),
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
            };
            let head = String::from_utf8_lossy(&buf[..header_end.min(buf.len())]).to_string();
            let length = head
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.trim()
                        .eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            let mut have = buf.len().saturating_sub(header_end + 4);
            while have < length {
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => have += n,
                }
            }
            let path = head
                .lines()
                .next()
                .and_then(|line| line.split_whitespace().nth(1))
                .unwrap_or("");
            let (status, payload) = if path == "/internal/record" {
                (
                    "200 OK",
                    format!("{{\"rank\":0,\"frame\":0,\"digest\":\"{digest}\"}}"),
                )
            } else {
                let wave: u64 = header_of(&head, "x-ember-wave-id")
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(0);
                let lane: usize = header_of(&head, "x-ember-wave-lane")
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(usize::MAX);
                let lanes: usize = header_of(&head, "x-ember-wave-lanes")
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(0);
                seen.lock().unwrap().push((wave, lane, lanes));
                if fail_lane == Some(lane) {
                    (
                        "500 Internal Server Error",
                        "{\"error\":\"refused prompt\"}".to_string(),
                    )
                } else {
                    ("200 OK", format!("{{\"lane\":{lane}}}"))
                }
            };
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
                     Connection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    port
}

/// A rank that answers one whole JSON body, except for one lane, which it
/// answers with `variant`. `differ_lane` is read from the wave-lane header,
/// so a four-rank cohort differs on exactly that lane and agrees elsewhere.
/// `/internal/record` answers `digest`; when `lane_record` is set,
/// `/internal/lane` answers that per-lane token witness.
pub(super) fn lane_variant_rank(
    body: &'static str,
    variant: &'static str,
    differ_lane: usize,
    digest: &'static str,
) -> u16 {
    lane_variant_rank_with(body, variant, differ_lane, digest, None)
}

/// [`lane_variant_rank`] whose `/internal/lane` answers a token witness.
pub(super) fn lane_record_rank(
    body: &'static str,
    variant: &'static str,
    differ_lane: usize,
    digest: &'static str,
    lane_digest: &'static str,
    lane_tokens: usize,
) -> u16 {
    lane_variant_rank_with(
        body,
        variant,
        differ_lane,
        digest,
        Some((lane_digest, lane_tokens)),
    )
}

pub(super) fn lane_variant_rank_with(
    body: &'static str,
    variant: &'static str,
    differ_lane: usize,
    digest: &'static str,
    lane_record: Option<(&'static str, usize)>,
) -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind variant rank");
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = match stream {
                Ok(stream) => stream,
                Err(_) => continue,
            };
            let mut buf = Vec::new();
            let mut chunk = [0u8; 2048];
            let header_end = loop {
                if let Some(pos) = find_header_end(&buf) {
                    break pos;
                }
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break buf.len(),
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
            };
            let head = String::from_utf8_lossy(&buf[..header_end.min(buf.len())]).to_string();
            let length = head
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.trim()
                        .eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            let mut have = buf.len().saturating_sub(header_end + 4);
            while have < length {
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => have += n,
                }
            }
            let path = head
                .lines()
                .next()
                .and_then(|line| line.split_whitespace().nth(1))
                .unwrap_or("");
            let (status, payload) = if path == "/internal/record" {
                (
                    "200 OK",
                    format!("{{\"rank\":0,\"frame\":0,\"digest\":\"{digest}\"}}"),
                )
            } else if path.starts_with("/internal/lane") {
                match lane_record {
                    Some((lane_digest, lane_tokens)) => (
                        "200 OK",
                        serde_json::json!({
                            "digest": lane_digest,
                            "tokens": lane_tokens,
                            "usage": lane_tokens,
                            "exact": true,
                        })
                        .to_string(),
                    ),
                    None => (
                        "404 Not Found",
                        "{\"error\":\"no lane record\"}".to_string(),
                    ),
                }
            } else {
                let lane = header_of(&head, "x-ember-wave-lane")
                    .and_then(|value| value.parse::<usize>().ok())
                    .unwrap_or(usize::MAX);
                if lane == differ_lane {
                    ("200 OK", variant.to_string())
                } else {
                    ("200 OK", body.to_string())
                }
            };
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\n\
                     Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    port
}

/// A rank for a mixed wave (one buffered lane, one relayed stream). Lane 0
/// answers a per-lane 500 when `refuse_buffered`, otherwise a whole JSON
/// body; lane 1 answers `frames` as SSE. Both answer `/internal/record`
/// with `digest`, so a wave whose lanes are all 200 can run the witness.
pub(super) fn mixed_wave_rank(frames: &'static str, digest: &'static str, refuse_buffered: bool) -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind mixed rank");
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = match stream {
                Ok(stream) => stream,
                Err(_) => continue,
            };
            let mut buf = Vec::new();
            let mut chunk = [0u8; 2048];
            let header_end = loop {
                if let Some(pos) = find_header_end(&buf) {
                    break pos;
                }
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break buf.len(),
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
            };
            let head = String::from_utf8_lossy(&buf[..header_end.min(buf.len())]).to_string();
            let length = head
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.trim()
                        .eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            let mut have = buf.len().saturating_sub(header_end + 4);
            while have < length {
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => have += n,
                }
            }
            let path = head
                .lines()
                .next()
                .and_then(|line| line.split_whitespace().nth(1))
                .unwrap_or("");
            let (status, content_type, payload) = if path == "/internal/record" {
                (
                    "200 OK",
                    "application/json",
                    format!("{{\"rank\":0,\"frame\":0,\"digest\":\"{digest}\"}}"),
                )
            } else {
                let lane: usize = header_of(&head, "x-ember-wave-lane")
                    .and_then(|value| value.parse().ok())
                    .unwrap_or(usize::MAX);
                if lane == 0 {
                    if refuse_buffered {
                        (
                            "500 Internal Server Error",
                            "application/json",
                            "{\"error\":{\"code\":\"sampler_refused\"}}".to_string(),
                        )
                    } else {
                        ("200 OK", "application/json", "{\"lane\":0}".to_string())
                    }
                } else {
                    ("200 OK", "text/event-stream", frames.to_string())
                }
            };
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n\
                     Connection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.shutdown(std::net::Shutdown::Write);
        }
    });
    port
}

/// Build a wave of `lanes` client/server pairs and return the client ends.
pub(super) fn wave_clients(lanes: usize) -> (Vec<Incoming>, Vec<TcpStream>) {
    let mut wave = Vec::new();
    let mut clients = Vec::new();
    for _ in 0..lanes {
        let (server, client) = pair();
        wave.push(Incoming {
            stream: ClientStream::tcp(server, false),
            request: Request {
                method: "POST".into(),
                path: "/v1/completions".into(),
                headers: Vec::new(),
                body: b"{}".to_vec(),
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            },
            head_at: Instant::now(),
            _lane: crate::serve::drain::Lane::untracked(),
            capture: None,
        });
        clients.push(client);
    }
    (wave, clients)
}

/// A lane answer to a world-aborting failure is retryable: `503` with
/// `Retry-After: 1` (the code and type stay the front's). Before this change
/// the same sites answered `502` with no retry header.
pub(super) fn assert_retryable_abort(response: &str) {
    assert!(
        response.starts_with("HTTP/1.1 503 Service Unavailable"),
        "a world abort is a retryable 503: {response}"
    );
    assert!(
        response
            .split("\r\n")
            .any(|line| line.trim().eq_ignore_ascii_case("retry-after: 1")),
        "a world abort must carry Retry-After: 1: {response}"
    );
}

pub(super) fn read_client(client: TcpStream) -> String {
    String::from_utf8_lossy(&read_client_bytes(client)).into_owned()
}

pub(super) fn read_client_bytes(mut client: TcpStream) -> Vec<u8> {
    client
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .unwrap();
    let mut response = Vec::new();
    client.read_to_end(&mut response).expect("complete client response");
    response
}
#[rustfmt::skip]
mod agreement;
#[rustfmt::skip]
mod waves;
pub(in crate::world_proxy::tests) use self::agreement::parse_request;
