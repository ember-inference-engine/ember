//! Failure frames, the shutdown drain, dispatch outcomes and `openai_error`; moved out of `serve.rs` unchanged (wave 0).
use super::*;

/// Count one rejected or failed request. The guard makes a second counting
/// seam a no-op, so a delegated batch request cannot be counted twice.
pub(crate) fn record_error(conn: &mut NetConn, metrics: &mut Metrics) {
    if !conn.counted {
        if let Some(trace) = &conn.direct {
            trace.failed();
        }
        conn.counted = true;
        metrics.errors += 1;
    }
}

/// Count one failed request and (unless a response has begun) answer it.
pub(crate) fn note_failure(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    err: &anyhow::Error,
    context_dead: bool,
) {
    note_failure_for(conn, metrics, WireProtocol::Chat, err, context_dead);
}

pub(crate) fn note_failure_for(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    protocol: WireProtocol,
    err: &anyhow::Error,
    context_dead: bool,
) {
    record_error(conn, metrics);
    conn.fail_for(protocol, err, context_dead);
}

/// A batch lane failure also updates the server-wide CUDA-death flag before the
/// lane is answered. Without this, only the first lane's error reached the outer
/// loop and a later lane's illegal access left `/health` saying `ok`.
pub(crate) fn note_lane_failure(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    err: &anyhow::Error,
    context_dead: &mut bool,
) {
    note_cuda_error(context_dead, err);
    note_failure(conn, metrics, err, *context_dead);
}

/// A streamed lane that fails after its 200/SSE header must name the failure in
/// a terminal data frame. Closing the socket after a partial role or tool frame
/// is indistinguishable from a truncated success. The OpenAI routes (chat and
/// legacy completions) share this `data: {error}` shape from docs/73: one typed
/// error frame, no `[DONE]`.
pub(crate) fn stream_failure_frame(
    protocol: WireProtocol,
    err: &anyhow::Error,
    context_dead: bool,
) -> Option<String> {
    let (_, body) = error_response_for(protocol, err, context_dead);
    let payload: serde_json::Value = serde_json::from_str(&body).ok()?;
    Some(format!("data: {payload}\n\n"))
}

/// The one stateless terminal SSE frame a started batch lane may still carry,
/// in its route's named shape.
///
/// A lane cannot reach the writers above: they own a `NetConn`, and a lane's
/// socket is private to its sink. This seam renders the same bytes so
/// [`crate::serve::lane_sink::LaneSink::terminal`] can publish them through the
/// one gated choke point: the OpenAI `data: {error}` body for chat and
/// completions, a named `error` event for Messages, and the stateless
/// `response.failed` terminal (sequence 0) for Responses. A lane that still
/// holds its protocol stream renders its own bytes instead
/// (`lane_stream_failure_frame`): this is the shape for a stream that never
/// started its lifecycle.
pub(crate) fn lane_terminal_frame(
    protocol: WireProtocol,
    err: &anyhow::Error,
    context_dead: bool,
) -> Option<String> {
    match protocol {
        WireProtocol::Chat | WireProtocol::Completions => {
            stream_failure_frame(protocol, err, context_dead)
        }
        WireProtocol::Messages => {
            let (_, body) = error_response_for(protocol, err, context_dead);
            let error_body = serde_json::from_str::<serde_json::Value>(&body).ok()?;
            Some(protocols::SseFrame::named("error", error_body).render())
        }
        WireProtocol::Responses => {
            let (_, body) = error_response_for(protocol, err, context_dead);
            let payload = serde_json::from_str::<serde_json::Value>(&body).ok()?;
            let error = payload.get("error").cloned().unwrap_or(payload);
            let response = serde_json::json!({"status": "failed", "error": error});
            Some(protocols::responses_terminal_event(0, response).render())
        }
        WireProtocol::Ollama => None,
    }
}

/// Write one protocol-shaped terminal frame for a started SSE stream, guarded
/// so the request never appends a second one. Responses and Messages need their
/// own lifecycle writers and have already been answered by the time an error
/// reaches the generic seam; this is the last-resort shape for those two, and
/// the OpenAI shape for chat/completions.
pub(crate) fn write_started_stream_failure(
    conn: &mut NetConn,
    protocol: WireProtocol,
    err: &anyhow::Error,
    context_dead: bool,
) -> bool {
    if !conn.started || conn.stream_failure_sent {
        return false;
    }
    if conn.sse {
        match protocol {
            WireProtocol::Chat | WireProtocol::Completions => {
                return write_openai_stream_failure(conn, protocol, err, context_dead)
            }
            WireProtocol::Messages => return write_messages_failure(conn, err),
            WireProtocol::Responses => {
                return write_responses_failure_without_state(conn, err, context_dead)
            }
            WireProtocol::Ollama => return false,
        }
    }
    if conn.ndjson && protocol == WireProtocol::Ollama {
        return write_ollama_failure(conn, err, context_dead);
    }
    false
}

/// The OpenAI `data: {error}` terminal frame for a started chat/completions
/// stream, with the exactly-once guard.
pub(crate) fn write_openai_stream_failure(
    conn: &mut NetConn,
    protocol: WireProtocol,
    err: &anyhow::Error,
    context_dead: bool,
) -> bool {
    use std::io::Write;
    if conn.stream_failure_sent {
        return false;
    }
    let Some(frame) = stream_failure_frame(protocol, err, context_dead) else {
        return false;
    };
    // Set before the write so a failed first attempt still makes a later seam
    // treat the terminal as already owned, never as permission to append a
    // second error frame.
    conn.stream_failure_sent = true;
    // Write through `NetConn`, not its socket: a continuous admission buffers
    // the SSE header until the world confirms the lane, and the terminal frame
    // must queue behind that header rather than reach the client first.
    conn.write_all(frame.as_bytes())
        .and_then(|()| conn.flush())
        .is_ok()
}

pub(crate) fn write_chat_stream_failure(
    conn: &mut NetConn,
    err: &anyhow::Error,
    context_dead: bool,
) -> bool {
    write_started_stream_failure(conn, WireProtocol::Chat, err, context_dead)
}

/// The legacy completions stream's terminal frame. A completions client parses
/// `data:` events, so the OpenAI error body is one more event under the 200; a
/// close with no terminal frame is the silent-close defect, not a success.
pub(crate) fn write_completions_failure(
    conn: &mut NetConn,
    err: &anyhow::Error,
    context_dead: bool,
) -> bool {
    write_started_stream_failure(conn, WireProtocol::Completions, err, context_dead)
}

/// A terminal Responses failure when its lifecycle state is no longer reachable
/// (the generic dispatch seam). A request that still holds its
/// `ResponsesStream` uses [`write_responses_failure`], which emits the full
/// ordered `response.failed` sequence; this is the same terminal event with
/// `sequence_number` 0, the only ordinal the stateless seam can truthfully
/// claim.
pub(crate) fn write_responses_failure_without_state(
    conn: &mut NetConn,
    err: &anyhow::Error,
    context_dead: bool,
) -> bool {
    if conn.stream_failure_sent {
        return false;
    }
    let (_, body) = error_response_for(WireProtocol::Responses, err, context_dead);
    let Ok(payload) = serde_json::from_str::<serde_json::Value>(&body) else {
        return false;
    };
    let error = payload.get("error").cloned().unwrap_or(payload);
    let response = serde_json::json!({"status": "failed", "error": error});
    conn.stream_failure_sent = true;
    write_sse_frame(conn, &protocols::responses_terminal_event(0, response)).is_ok()
}

/// The failure seam `finish_lane` uses for a streaming chat lane. The terminal
/// frame is written before the generic failure accounting so a committed stream
/// is never silently closed.
pub(crate) fn note_streaming_lane_failure(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    err: &anyhow::Error,
    context_dead: &mut bool,
) {
    let _ = write_started_stream_failure(conn, WireProtocol::Chat, err, *context_dead);
    note_lane_failure(conn, metrics, err, context_dead);
}

/// [`note_streaming_lane_failure`] for a batch lane whose deltas go through the
/// bounded writer task. The terminal bytes must queue behind them, or a direct
/// socket write could overtake a delta already ordered.
pub(crate) fn note_streaming_lane_failure_to(
    lane: &mut Live,
    metrics: &mut Metrics,
    err: &anyhow::Error,
    context_dead: &mut bool,
) {
    note_streaming_lane_failure_with_usage(lane, metrics, err, context_dead, None);
}

/// [`note_streaming_lane_failure_to`] with the final usage chunk a committed
/// chat stream owes.
///
/// The usage bytes and the terminal frame are one publication: the sink writes
/// them inside its exactly-once terminal branch, so a held lane writes neither
/// until its plan and a stream that already has its terminal cannot receive a
/// usage chunk after it.
pub(crate) fn note_streaming_lane_failure_with_usage(
    lane: &mut Live,
    metrics: &mut Metrics,
    err: &anyhow::Error,
    context_dead: &mut bool,
    usage: Option<&str>,
) {
    // The lane's terminal bytes are the sink's, not a second socket writer's:
    // they queue behind every delta already published, and a held lane writes
    // none of them until its plan.
    let protocol = lane.reply.protocol();
    let streams = lane.streaming && lane.completion.is_none() && !lane.gone;
    let frame = if streams {
        lane_stream_failure_frame(lane, err, *context_dead)
    } else {
        None
    };
    let _ = lane.sink.terminal(
        protocol,
        streams,
        usage,
        frame.as_deref(),
        err,
        context_dead,
        metrics,
    );
}

/// The terminal bytes a failing lane's committed SSE stream still owes.
///
/// The single path's rule is the shape here: a Messages stream opens
/// `message_start` before its error event (`write_messages_failure_after_start`)
/// because an error that belongs to no message is not a lifecycle an Anthropic
/// client can read, and a Responses stream closes with `response.failed` so the
/// ordinal continues and the response keeps its id/model/output/usage
/// (`write_responses_failure`). Both states are built lazily from the lane's
/// plan, exactly as `finish_reply` builds them: the single path creates its
/// Responses stream at admission (`responses_plan.stream(..)` + `start()`), so a
/// lane that fails before its first delta must open the same lifecycle rather
/// than answer outside one.
///
/// `None` means no bytes are the lane's to render: its 200 is not committed
/// (the sink writes the protocol's JSON error body) or a pending world fact
/// still gates the lane (the plan owns its terminal).
pub(crate) fn lane_stream_failure_frame(
    lane: &mut Live,
    err: &anyhow::Error,
    context_dead: bool,
) -> Option<String> {
    if lane.sink.is_held() || !lane.sink.started() || !lane.sink.is_sse() {
        return None;
    }
    let protocol = lane.reply.protocol();
    match &mut lane.reply {
        LaneReply::Messages { plan, stream } => {
            let model = lane.chunk.model.clone();
            let ids_len = lane.ids.len() as u64;
            let cached = lane.resume.prefix_len as u64;
            let state = stream.get_or_insert_with(|| {
                protocols::MessagesStream::new(plan.id.clone(), model, ids_len, cached)
            });
            let mut bytes = String::new();
            for frame in state.start() {
                bytes.push_str(&frame.render());
            }
            bytes.push_str(&lane_terminal_frame(protocol, err, context_dead)?);
            Some(bytes)
        }
        LaneReply::Responses { plan, stream } => {
            let model = lane.chunk.model.clone();
            // A Responses stream is opened lazily on its first publication, but
            // the single path opens it at admission. Building it here keeps a
            // pre-delta failure inside the same lifecycle: `finish` emits
            // `response.created`/`in_progress` and the item pair first, then a
            // terminal event that continues the stream's ordinal.
            let state = stream.get_or_insert_with(|| plan.stream(&model));
            // The single path's `write_responses_failure`: the same error
            // object, closed through the lane's own stream so the terminal
            // event carries the ordinal the deltas already used.
            let (_, body) = error_response(err, false);
            let error = serde_json::from_str::<serde_json::Value>(&body)
                .ok()
                .and_then(|value| value.get("error").cloned())?;
            let mut bytes = String::new();
            for frame in state.finish(ResponsesStatus::Failed, None, Some(error)) {
                bytes.push_str(&frame.render());
            }
            Some(bytes)
        }
        LaneReply::Chat => lane_terminal_frame(protocol, err, context_dead),
    }
}

/// Finish the plain chat arm of a single-request stream. `chat_reply()` enforces
/// a required/selected tool contract at finish time, so its error arrives here
/// after content deltas were already published. Unlike `finish_lane`'s batch
/// caller there is no lane object to hand to the generic failure seam: write the
/// same one typed terminal frame, never a success tail, and let the caller
/// return the error. A `gone` request has no client left and is not counted twice.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_single_request_chat_stream(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    context_dead: &mut bool,
    reply: Result<serde_json::Value>,
    streaming: bool,
    gone: bool,
    chunk: &ChunkMeta,
    role_sent: bool,
    include_usage: bool,
    continuous_usage_stats: bool,
    native_saw_tool: bool,
) -> Result<serde_json::Value> {
    match reply {
        Ok(resp) => {
            if !streaming {
                conn.reply("200 OK", &resp.to_string());
            } else if !gone {
                write_sse_tail(
                    conn,
                    &resp,
                    chunk,
                    role_sent,
                    include_usage,
                    continuous_usage_stats,
                    native_saw_tool,
                );
                reply_done(conn);
            }
            Ok(resp)
        }
        Err(err) => {
            if streaming && !gone {
                note_streaming_lane_failure(conn, metrics, &err, context_dead);
            }
            Err(err)
        }
    }
}

/// A client-disconnected lane is not an error. When a later batch-wide failure
/// aborts the remaining work, answer and count only lanes that still have a
/// client; the gone lanes are neither answered nor counted again.
#[cfg(test)]
pub(crate) fn note_batch_failure_skipping_gone(
    lives: &mut [Live],
    metrics: &mut Metrics,
    err: &anyhow::Error,
    context_dead: bool,
) {
    let mut dead = context_dead;
    for l in lives.iter_mut().filter(|l| !l.gone) {
        note_streaming_lane_failure_to(l, metrics, err, &mut dead);
    }
}

/// Count and answer a batch that failed after its lanes were admitted.
#[cfg(test)]
pub(crate) fn note_batch_failure<'a>(
    conns: impl IntoIterator<Item = &'a mut NetConn>,
    metrics: &mut Metrics,
    err: &anyhow::Error,
    context_dead: bool,
) {
    for conn in conns {
        note_failure(conn, metrics, err, context_dead);
    }
}

/// A batch that aborts must not silently close jobs it never processed: each
/// queued request gets the batch-wide error and one error count.
pub(crate) fn fail_queued_jobs(
    jobs: impl IntoIterator<Item = (std::net::TcpStream, String, String, Vec<u8>, String)>,
    metrics: &mut Metrics,
    err: &anyhow::Error,
    context_dead: bool,
    cors_origins: &[String],
) {
    for (stream, _, _, _, headers) in jobs {
        let mut conn = NetConn::new(stream);
        grant_origin(&mut conn, cors_origins, &headers);
        note_failure(&mut conn, metrics, err, context_dead);
    }
}

/// Answer every lane still queued when SIGINT stops a rank, and return the
/// number answered.
///
/// The front stops accepting at the same flag, so this is the bounded tail: a
/// job already handed off (in the admission queue or in the reader channel)
/// gets the typed `503 server_shutdown` on its own socket, and the world front
/// publishes it like any lane answer. A wave that is still executing is failed
/// by the world abort [`shutdown::request`] raises and answered by
/// `abandon_wave`; this drain is the idle and pre-wave case.
pub(crate) fn drain_shutdown(
    queue: &mut crate::admission::Queue<Job>,
    work: &std::sync::mpsc::Receiver<Job>,
    metrics: &mut Metrics,
    cors_origins: &[String],
) -> usize {
    let error = shutdown::error();
    let mut rows = Vec::new();
    for (_, job) in std::iter::from_fn(|| queue.pop_front()) {
        let Job {
            stream,
            request,
            permit,
            ..
        } = job;
        // A dropped permit releases the front's pending bound; the lane is
        // answered below, so the slot must not stay reserved.
        drop(permit);
        if let Some((method, path, body, headers)) = request {
            rows.push((stream, method, path, body, headers));
        }
    }
    for job in work.try_iter() {
        let Job {
            stream,
            request,
            permit,
            ..
        } = job;
        drop(permit);
        if let Some((method, path, body, headers)) = request {
            rows.push((stream, method, path, body, headers));
        }
    }
    let answered = rows.len();
    // `error_response_for` sees either this typed error or the requested flag
    // and answers `503 server_shutdown`; the same body every rank writes is
    // what lets the world front publish it without a content disagreement.
    fail_queued_jobs(rows, metrics, &error, false, cors_origins);
    answered
}

/// One handler outcome through the path the listener uses. A failed result is
/// counted and answered once; an inline rejection returned as `Ok` was already
/// counted by `reply_error`, and the `counted` guard keeps it at one.
#[cfg(test)]
pub(crate) fn dispatch_outcome(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    context_dead: bool,
    outcome: Result<()>,
) -> Result<()> {
    dispatch_outcome_for(conn, metrics, WireProtocol::Chat, context_dead, outcome)
}

pub(crate) fn dispatch_outcome_for(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    protocol: WireProtocol,
    context_dead: bool,
    outcome: Result<()>,
) -> Result<()> {
    if let Err(e) = &outcome {
        // A committed stream cannot be replaced by a status line. Every
        // framing gets one typed terminal frame (exactly once, guarded on the
        // connection) instead of a silent close; an unstarted connection still
        // gets the protocol's status line.
        let _ = write_started_stream_failure(conn, protocol, e, context_dead);
        note_failure_for(conn, metrics, protocol, e, context_dead);
    }
    outcome
}

/// The public body of a failed request. The detailed error stays in the server
/// log; this shape is what OpenAI clients parse, and it never carries a bearer
/// token, a host path or a backtrace.
pub(crate) fn openai_error(message: &str, kind: &str, code: &str) -> String {
    serde_json::json!({
        "error": {
            "message": message,
            "type": kind,
            "param": null,
            "code": code,
        }
    })
    .to_string()
}
