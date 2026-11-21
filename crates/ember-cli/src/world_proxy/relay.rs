//! Rank relay: wave sends, lane connections, the SSE relay, rank reads and
//! response-head parsing.

use super::*;
/// Open one connection per lane and write the whole continuous cohort to one
/// rank, in lane order. Unlike [`send_wave_requests`], every cohort is tagged,
/// even a one-lane one: an untagged single request takes the rank's serial path
/// and can never join a running wave. The returned streams are in lane order.
pub(super) fn send_wave_continuous_streams(
    port: u16,
    requests: &[Request],
    wave_id: u64,
) -> Result<Vec<TcpStream>, String> {
    send_wave_continuous_streams_with_timeout(port, requests, wave_id, LANE_WRITE_TIMEOUT)
}

/// [`send_wave_continuous_streams`] with an explicit write-progress bound,
/// mirroring [`send_wave_requests_with_timeout`] for the continuous front.
pub(super) fn send_wave_continuous_streams_with_timeout(
    port: u16,
    requests: &[Request],
    wave_id: u64,
    write_timeout: Duration,
) -> Result<Vec<TcpStream>, String> {
    let mut streams = Vec::with_capacity(requests.len());
    for (lane, request) in requests.iter().enumerate() {
        let mut stream = connect_rank_lane(port)?;
        stream
            .set_read_timeout(Some(REQUEST_TIMEOUT))
            .map_err(|e| e.to_string())?;
        stream
            .set_write_timeout(Some(write_timeout))
            .map_err(|e| e.to_string())?;
        let mut tagged = clone_request(request);
        tagged
            .headers
            .push((WAVE_ID_HEADER.into(), wave_id.to_string()));
        tagged
            .headers
            .push((WAVE_LANE_HEADER.into(), lane.to_string()));
        tagged
            .headers
            .push((WAVE_LANES_HEADER.into(), requests.len().to_string()));
        write_request(&mut stream, port, &tagged)
            .map_err(|e| format!("write to rank port {port}: {e}"))?;
        streams.push(stream);
    }
    Ok(streams)
}

/// The continuous form of [`send_wave`]: always tag the wave (even a one-lane
/// cohort must reach `take_queued_wave` on the rank), and treat a canceled
/// lane's missing response as absence rather than a rank failure.
pub(super) fn send_wave_continuous(
    port: u16,
    requests: &[Request],
    wave_id: u64,
    admission: &crate::continuous::WorldAdmission,
) -> Result<Vec<Option<Response>>, String> {
    let streams = send_wave_continuous_streams(port, requests, wave_id)?;
    let mut responses = Vec::with_capacity(streams.len());
    for (lane, mut stream) in streams.into_iter().enumerate() {
        let key = crate::continuous::LaneKey::new(wave_id, lane);
        let mut raw = Vec::new();
        // Cancellation is checked when a response is *missing*, not before the
        // blocking read. A canceled lane's rank drops its stream at a boundary,
        // possibly after this loop sampled the mask: asking once up front turned
        // that legitimate EOF into "response has no header terminator" and
        // aborted the whole world. `cancel` is monotonic and the wave's record
        // outlives this read, so the post-read check sees every cancellation
        // the rank could have acted on.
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
pub(super) fn send_wave(port: u16, requests: &[Request], wave_id: u64) -> Result<Vec<Response>, String> {
    let streams = send_wave_requests(port, requests, wave_id)?;
    let mut responses = Vec::with_capacity(streams.len());
    for mut stream in streams {
        let mut raw = Vec::new();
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
pub(super) fn send_wave_requests(
    port: u16,
    requests: &[Request],
    wave_id: u64,
) -> Result<Vec<TcpStream>, String> {
    send_wave_requests_with_timeout(port, requests, wave_id, LANE_WRITE_TIMEOUT)
}

/// [`send_wave_requests`] with an explicit write-progress bound. The test
/// harness uses a short one; production always passes [`LANE_WRITE_TIMEOUT`].
pub(super) fn send_wave_requests_with_timeout(
    port: u16,
    requests: &[Request],
    wave_id: u64,
    write_timeout: Duration,
) -> Result<Vec<TcpStream>, String> {
    let mut streams = Vec::with_capacity(requests.len());
    for (lane, request) in requests.iter().enumerate() {
        let mut stream = connect_rank_lane(port)?;
        stream
            .set_read_timeout(Some(REQUEST_TIMEOUT))
            .map_err(|e| e.to_string())?;
        stream
            .set_write_timeout(Some(write_timeout))
            .map_err(|e| e.to_string())?;
        let mut tagged = clone_request(request);
        // Every front cohort carries its tag, including a one-lane cohort. An
        // untagged single lane takes the rank's single-request path, and under
        // a world that path forces `allow_hit = false` (there is no wave plan
        // to decide the restore), so a lane every rank could restore ran a
        // full prefill. The acceptance replay's 26 `plan` misses were exactly
        // the 22 warm-up and 4 measured one-lane cohorts. A tagged one-lane
        // cohort reaches `take_queued_wave` and gets the same per-lane
        // admission plan as any larger wave.
        tagged
            .headers
            .push((WAVE_ID_HEADER.into(), wave_id.to_string()));
        tagged
            .headers
            .push((WAVE_LANE_HEADER.into(), lane.to_string()));
        tagged
            .headers
            .push((WAVE_LANES_HEADER.into(), requests.len().to_string()));
        write_request(&mut stream, port, &tagged)
            .map_err(|e| format!("write to rank port {port}: {e}"))?;
        streams.push(stream);
    }
    Ok(streams)
}

/// Connect one lane socket to a rank with the boot's connect bound.
pub(super) fn connect_rank_lane(port: u16) -> Result<TcpStream, String> {
    let address = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    TcpStream::connect_timeout(&address, LANE_CONNECT_TIMEOUT)
        .map_err(|e| format!("connect to rank port {port}: {e}"))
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
        } else {
            write_json_error(&mut item.stream, 502, kind, message);
        }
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
        answered += 1;
    }
    while let Ok(mut item) = rx.try_recv() {
        write_json_error(
            &mut item.stream,
            503,
            crate::serve::shutdown::CODE,
            crate::serve::shutdown::MESSAGE,
        );
        answered += 1;
    }
    answered
}

/// One lane of a streaming wave: the client it publishes to and its request.
/// Generic over the sink so the production socket and the test sink share the
/// same relay.
pub(super) struct StreamLane<'a, W: Write> {
    pub(super) client: &'a mut W,
    pub(super) request: &'a Request,
}

/// One lane's rank answers and the state of that lane's client stream.
pub(super) struct LaneRelay {
    /// Rank responses in rank order; empty or short when `error` is set.
    pub(super) responses: Vec<Response>,
    /// The first rank failure for this lane, if any.
    pub(super) error: Option<(usize, String)>,
    /// Whether the client response already started (a 200 SSE header went out).
    pub(super) started: bool,
    /// The lane's commit block ([`StreamCommit`]) withheld until that lane's
    /// rank copies agree: `data: [DONE]` or `event: message_stop`.
    pub(super) held_commit: Vec<u8>,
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
            broken: false,
            failed_frame: false,
        }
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
                stream, request, ..
            } = item;
            StreamLane {
                client: stream,
                request,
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
    let wave_start = Instant::now();
    let requests = stamped_requests(lanes.iter().map(|lane| lane.request), wave_id);
    let lane_count = requests.len();
    let write_results: Vec<Result<Vec<TcpStream>, (usize, String)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = ports
            .iter()
            .enumerate()
            .map(|(rank, port)| {
                let requests = &requests;
                scope.spawn(move || {
                    send_wave_requests(*port, requests, wave_id).map_err(|error| (rank, error))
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
    });
    let mut rank_streams = Vec::with_capacity(ports.len());
    for entry in write_results {
        match entry {
            Ok(streams) => rank_streams.push(streams),
            Err((rank, error)) => {
                world.abort(rank, format!("rank request failed: {error}"));
                let message = format!("rank {rank} did not answer: {error}; no text was published");
                for lane in lanes.iter_mut() {
                    write_json_error(lane.client, 502, "rank_world_aborted", &message);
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
    let commits: Vec<Option<StreamCommit>> = requests
        .iter()
        .map(|request| {
            request
                .relays_stream()
                .then(|| StreamCommit::of(&request.path))
        })
        .collect();
    debug_assert!(
        requests
            .iter()
            .all(|request| !request.stream || request.relays_stream()),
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
        publish_stream_error(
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
        publish_stream_error(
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
                    response.body.len(),
                    first.body.len(),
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
                publish_stream_error(lanes, &mut relays, failure.kind(), failure.message());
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
                publish_stream_error(lanes, &mut relays, "rank_world_disagrees", &message);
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
        match record_witness(ports, world) {
            Ok(witness) => {
                witnessed = true;
                serve_out!(
                    "[    OK    ] Rank records.  {} ranks agree on digest {} (frame {}, {} wave lanes, {} bytes of JSON)",
                    witness.ranks,
                    &witness.digest[..witness.digest.len().min(16)],
                    witness.frame,
                    lane_count,
                    relays[0].responses[0].body.len()
                );
            }
            Err(failure) => {
                publish_stream_error(lanes, &mut relays, failure.kind(), failure.message());
                return Ok(());
            }
        }
    }
    let digest_us = digest_start.elapsed().as_micros();
    let publish_start = Instant::now();
    for (lane, (stream_lane, relay)) in lanes.iter_mut().zip(relays.iter_mut()).enumerate() {
        if relay.broken {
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
                continue;
            }
            if stream_lane.client.write_all(&relay.held_commit).is_err() {
                continue;
            }
            let _ = stream_lane.client.flush();
            continue;
        }
        // A buffered lane, or a streaming request the rank answered whole
        // (a non-200 or a non-SSE body): publish rank 0's response verbatim.
        let Some(first) = relay.responses.first() else {
            continue;
        };
        if stream_lane.client.write_all(&first.raw).is_err() {
            continue;
        }
        let _ = stream_lane.client.flush();
    }
    if std::env::var("EMBER_TRACE_WAVE").is_ok() {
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
/// A lane whose response has not started gets one typed `502` JSON answer. A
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
    if relay.broken || relay.failed_frame {
        return;
    }
    relay.failed_frame = true;
    // A lane the SIGINT drain ends gets the same typed code on every rank and
    // in both framings. A started stream cannot take a second status line, so
    // the terminal error frame carries the code instead.
    let (status, kind, message) = if crate::serve::shutdown::requested() {
        (
            503,
            crate::serve::shutdown::CODE,
            crate::serve::shutdown::MESSAGE,
        )
    } else {
        (502, kind, message)
    };
    let protocol = crate::protocols::WireProtocol::from_path(&lane.request.path);
    if !relay.started {
        write_lane_json_error(lane.client, protocol, status, kind, message);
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
    let _ = lane.client.write_all(frame.as_bytes());
    let _ = lane.client.flush();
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
                    broken: false,
                },
                Err(error) => Forwarded {
                    response: None,
                    error: Some(error),
                    started: false,
                    held_commit: Vec::new(),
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
    if error.is_none() && started && !broken && !commit_seen && !pending.is_empty() {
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
        broken,
    }
}

/// Whether rank 0's header block announces an SSE response.
pub(super) fn header_is_event_stream(head: &str) -> bool {
    head.lines().any(|line| {
        let Some((name, value)) = line.split_once(':') else {
            return false;
        };
        name.trim().eq_ignore_ascii_case("content-type")
            && value
                .trim()
                .to_ascii_lowercase()
                .starts_with("text/event-stream")
    })
}

/// Forward every complete SSE block, holding the lane's commit block.
pub(super) fn drain_sse_blocks<W: Write>(
    pending: &mut Vec<u8>,
    client: &mut W,
    commit: StreamCommit,
    held_commit: &mut Vec<u8>,
    commit_seen: &mut bool,
    broken: &mut bool,
) {
    while let Some(end) = find_double_newline(pending) {
        let block: Vec<u8> = pending.drain(..end + 2).collect();
        if *commit_seen {
            // A stream ends at its commit block; nothing after it is published.
            continue;
        }
        if commit.closes(&block) {
            *held_commit = block;
            *commit_seen = true;
        } else if !write_client(client, &block) {
            *broken = true;
            return;
        }
    }
}

pub(super) fn write_client<W: Write>(client: &mut W, bytes: &[u8]) -> bool {
    client.write_all(bytes).is_ok() && client.flush().is_ok()
}

pub(super) fn find_double_newline(buf: &[u8]) -> Option<usize> {
    buf.windows(2).position(|window| window == b"\n\n")
}

/// Read one rank's whole response for a lane.
pub(super) fn read_rank(rank: usize, mut stream: TcpStream, port: u16) -> Result<Response, (usize, String)> {
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| (rank, format!("read from rank port {port}: {e}")))?;
    parse_response(raw).map_err(|e| (rank, format!("rank port {port}: {e}")))
}

/// [`read_rank`] for a relayed lane: the reader polls `cancel` and drops the
/// rank stream when the client is gone, instead of draining it to the rank's
/// `max_tokens`. Dropping the fd closes the peer's write path, which is the
/// only signal a rank's SSE writer receives from the world front.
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
