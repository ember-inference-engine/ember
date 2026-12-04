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
    let mut streams = Vec::with_capacity(requests.len());
    let wave_id_s = wave_id.to_string();
    let lanes_s = requests.len().to_string();
    for (lane, request) in requests.iter().enumerate() {
        let mut stream = connect_rank_lane(port)?;
        stream
            .set_read_timeout(Some(REQUEST_TIMEOUT))
            .map_err(|e| e.to_string())?;
        stream
            .set_write_timeout(Some(write_timeout))
            .map_err(|e| e.to_string())?;
        let lane_s = lane.to_string();
        let extra = [
            (WAVE_ID_HEADER, wave_id_s.as_str()),
            (WAVE_LANE_HEADER, lane_s.as_str()),
            (WAVE_LANES_HEADER, lanes_s.as_str()),
        ];
        write_request_with_headers(&mut stream, port, request.borrow(), &extra, None)
            .map_err(|e| format!("write to rank port {port}: {e}"))?;
        streams.push(stream);
    }
    Ok(streams)
}

#[cfg(test)]
std::thread_local! {
    // One-shot observation on just the dispatch thread running the cancellation test.
    pub(super) static CONTINUOUS_READ_STARTED: std::cell::Cell<Option<std::sync::mpsc::Sender<()>>> =
        const { std::cell::Cell::new(None) };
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
    let wave_id_s = wave_id.to_string();
    let lanes_s = requests.len().to_string();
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
        let lane_s = lane.to_string();
        let extra = [
            (WAVE_ID_HEADER, wave_id_s.as_str()),
            (WAVE_LANE_HEADER, lane_s.as_str()),
            (WAVE_LANES_HEADER, lanes_s.as_str()),
        ];
        let stamp = stamps.and_then(|all| all.get(lane)).map(String::as_str);
        write_request_with_headers(&mut stream, port, request.borrow(), &extra, stamp)
            .map_err(|e| format!("write to rank port {port}: {e}"))?;
        streams.push(stream);
    }
    Ok(streams)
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
    stream_wave(&mut lanes, ports, world)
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
    let mut relays: Vec<LaneRelay> = std::thread::scope(|scope| {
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
    });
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

    let mut pending: Vec<u8> = Vec::new();
    let mut header_done = false;
    let mut started = false;
    let mut broken = false;
    let mut held_commit = Vec::new();
    let mut commit_seen = false;
    let mut next_sequence = 0;

    let mut pollfds: Vec<libc::pollfd> = Vec::with_capacity(states.len());
    let mut active_ranks: Vec<usize> = Vec::with_capacity(states.len());
    let mut chunk = [0u8; 8192];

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
                                        if started && !broken {
                                            pending.extend_from_slice(&state.raw[end + 4..]);
                                        }
                                    }
                                } else if !broken {
                                    pending.extend_from_slice(&chunk[..n]);
                                }
                                if started && !broken {
                                    drain_sse_blocks(
                                        &mut pending,
                                        client,
                                        commit,
                                        &mut held_commit,
                                        &mut commit_seen,
                                        &mut next_sequence,
                                        &mut broken,
                                    );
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
            if commit.could_close(&pending) {
                held_commit = pending;
            } else if !write_client(client, &pending) {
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
    let mut pending: Vec<u8> = Vec::new();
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
            // `pending` only ever holds bytes that are still candidates for
            // publication; the raw response keeps everything for verification.
            if started && !broken {
                pending.extend_from_slice(&raw[end + 4..]);
            }
        } else if !broken {
            pending.extend_from_slice(&chunk[..n]);
        }
        if started && !broken {
            drain_sse_blocks(
                &mut pending,
                client,
                commit,
                &mut held_commit,
                &mut commit_seen,
                &mut next_sequence,
                &mut broken,
            );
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
    if commit == StreamCommit::Responses && !commit_seen {
        held_commit.clear();
    } else if error.is_none() && started && !broken && !commit_seen && !pending.is_empty() {
        if commit.could_close(&pending) {
            held_commit = pending;
        } else if !write_client(client, &pending) {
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

/// Forward every complete SSE block, holding the lane's commit block.
pub(super) fn drain_sse_blocks<W: Write>(
    pending: &mut Vec<u8>,
    client: &mut W,
    commit: StreamCommit,
    held_commit: &mut Vec<u8>,
    commit_seen: &mut bool,
    next_sequence: &mut u64,
    broken: &mut bool,
) {
    let mut pos = 0usize;
    let mut flush_start = 0usize;
    while let Some(rel_end) = find_double_newline(&pending[pos..]) {
        let block_end = pos + rel_end + 2;
        if *commit_seen {
            // A stream ends at its commit block; nothing after it is published.
            pos = block_end;
            flush_start = pos;
            continue;
        }
        let block = &pending[pos..block_end];
        if !held_commit.is_empty() || commit.begins_hold(block) {
            if pos > flush_start && !write_client(client, &pending[flush_start..pos]) {
                pending.drain(..pos);
                *broken = true;
                return;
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
        pending.drain(..pos);
        *broken = true;
        return;
    }
    if pos == pending.len() {
        pending.clear();
    } else if pos > 0 {
        pending.drain(..pos);
    }
}

pub(super) fn write_client<W: Write>(client: &mut W, bytes: &[u8]) -> bool {
    client.write_all(bytes).is_ok() && client.flush().is_ok()
}

pub(super) fn find_double_newline(buf: &[u8]) -> Option<usize> {
    let mut i = 0;
    while i + 1 < buf.len() {
        let rel = buf[i..buf.len() - 1].iter().position(|&b| b == b'\n')?;
        let at = i + rel;
        if buf[at + 1] == b'\n' {
            return Some(at);
        }
        i = at + 1;
    }
    None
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
    response.status == 200
        && response_content_type(&response.raw)
            .is_some_and(|value| value.starts_with("text/event-stream"))
}

pub(super) fn response_status_line(raw: &[u8]) -> &[u8] {
    let end = raw
        .windows(2)
        .position(|window| window == b"\r\n")
        .unwrap_or(raw.len());
    &raw[..end]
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
