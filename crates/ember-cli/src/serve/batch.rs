//! The batch prelude, stop controls, `handle_batch`/`stage_batch` and the fence helpers; moved out of `serve.rs` unchanged (wave 0).
use super::*;

/// One request header, case-insensitively, with its value trimmed.
pub(crate) fn header_value<'a>(headers: &'a str, name: &str) -> Option<&'a str> {
    headers.lines().find_map(|line| {
        let (field, value) = line.split_once(':')?;
        field
            .trim()
            .eq_ignore_ascii_case(name)
            .then(|| value.trim())
    })
}

/// A streaming request that carries `Last-Event-ID` is asking for SSE replay.
/// Ember emits no event ids and keeps no replay buffer, so it refuses the
/// request instead of silently replaying from zero.
pub(crate) fn requests_stream_resume(headers: &str, req: &serde_json::Value) -> bool {
    req.get("stream")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false)
        && header_value(headers, "last-event-id").is_some()
}

/// The one refusal text for replay, shared by the single and batch paths.
pub(crate) const STREAM_RESUME_UNSUPPORTED: &str =
    "stream resume is not supported; retry the request without Last-Event-ID";

/// The batch admission prelude: auth, dead context, body decoding, JSON syntax
/// and the replay refusal, in that order and before `chat_input`. Both batch
/// seams (the first wave in `handle_batch` and `admit_one` for later arrivals)
/// call this, so neither can tokenize or lease a request the single path would
/// refuse. `None` means the request was answered and must not take a lane.
///
/// Every answer is written in `protocol`'s envelope: a chat row keeps the
///  body it has always had here, and a Messages or Responses row gets the
/// envelope its single path uses (`protocols::authorize` for `x-api-key`, a
/// `reply_protocol_error` for the rest), so batching a row cannot change the
/// error a client sees. The body is decoded exactly as `handle` decodes it: a
/// gzip row now reaches `chat_input` instead of failing as invalid JSON.
pub(crate) fn prepare_batch_request(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    headers: &str,
    body: &[u8],
    api_key: Option<&str>,
    context_dead: bool,
    protocol: WireProtocol,
) -> Option<serde_json::Value> {
    if let Some(key) = api_key {
        if protocol == WireProtocol::Chat {
            let presented = header_value(headers, "authorization")
                .and_then(|v| v.strip_prefix("Bearer ").map(str::trim));
            if presented != Some(key) {
                reply_error(
                    conn,
                    metrics,
                    "401 Unauthorized",
                    "missing or wrong bearer token",
                    "invalid_request_error",
                    "unauthorized",
                );
                return None;
            }
        } else if let Err(body) = protocols::authorize(
            protocol,
            Some(key),
            header_value(headers, "authorization"),
            header_value(headers, "x-api-key"),
        ) {
            record_error(conn, metrics);
            conn.write_error("401 Unauthorized", &body.to_string());
            return None;
        }
    }
    if context_dead {
        if protocol == WireProtocol::Chat {
            reply_error(
                conn,
                metrics,
                "503 Service Unavailable",
                CONTEXT_DEAD,
                "server_error",
                "context_dead",
            );
        } else {
            reply_protocol_error(
                conn,
                metrics,
                protocol,
                503,
                "503 Service Unavailable",
                CONTEXT_DEAD,
                Some("context_dead"),
            );
        }
        return None;
    }
    let body = match crate::http_body::decode(body, headers, MAX_REQUEST_BODY_BYTES) {
        Ok(decoded) => decoded,
        Err(error) => {
            reply_protocol_error(
                conn,
                metrics,
                protocol,
                error.status(),
                status_line(error.status()),
                &error.message(),
                None,
            );
            return None;
        }
    };
    let req: serde_json::Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            if protocol == WireProtocol::Chat {
                reject_request(
                    conn,
                    metrics,
                    "400 Bad Request",
                    &format!("invalid JSON request: {e}"),
                    "invalid_json",
                );
            } else {
                reply_protocol_error(
                    conn,
                    metrics,
                    protocol,
                    400,
                    "400 Bad Request",
                    &format!("invalid JSON request: {e}"),
                    None,
                );
            }
            return None;
        }
    };
    if requests_stream_resume(headers, &req) {
        if protocol == WireProtocol::Chat {
            reject_request(
                conn,
                metrics,
                "400 Bad Request",
                STREAM_RESUME_UNSUPPORTED,
                "stream_resume_unsupported",
            );
        } else {
            reply_protocol_error(
                conn,
                metrics,
                protocol,
                400,
                "400 Bad Request",
                STREAM_RESUME_UNSUPPORTED,
                Some("stream_resume_unsupported"),
            );
        }
        return None;
    }
    Some(req)
}

/// One admitted batch row: the internal chat request the wave runs and the
/// reply shape its socket answers with.
pub(crate) struct BatchLane {
    /// The internal chat request the wave admits.
    pub(crate) input: ChatInput,
    /// The body the lane's reply transforms read. A chat lane keeps the client's
    /// body; a Messages or Responses lane carries the canonical chat body its
    /// request was normalized into.
    pub(crate) req: serde_json::Value,
    pub(crate) reply: LaneReply,
    /// The front's identity for this row; the lane's ids and timestamps mint
    /// from it, so every rank renders the same bytes.
    pub(crate) stamp: RequestStamp,
}

/// Whether the route's own handler must answer this row instead of the wave.
///
/// The Anthropic version gate belongs to the Messages handler, not to the batch:
/// a row whose header that handler would refuse is parked like any other
/// non-batchable POST, and `handle` answers the exact 400 it always has. One
/// implementation of the rule, and a wrong header never becomes a lane.
///
/// The gate's surface rule is the handler's too: `2023-06-01` is the only
/// accepted version, an absent header is refused on `/v1/messages` and accepted
/// on DeepSeek's `/anthropic/` alias. A row is parked exactly when the handler
/// would refuse it.
pub(crate) fn batch_lane_refusal(shape: BatchShape, path: &str, headers: &str) -> bool {
    match shape {
        BatchShape::Chat | BatchShape::Responses => false,
        BatchShape::Messages => match header_value(headers, "anthropic-version") {
            Some("2023-06-01") => false,
            // A wrong version is a 400 on both spellings.
            Some(_) => true,
            // `handle` reads the surface from the prefix, before canonicalising.
            None => !path.starts_with("/anthropic/"),
        },
    }
}

/// Refuse one batch row in the envelope its route uses: the chat body through
/// [`reject_chat_input`]'s typed mapping, everything else through the route's
/// protocol envelope.
pub(crate) fn reject_generation_input(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    protocol: WireProtocol,
    error: &anyhow::Error,
) {
    if protocol == WireProtocol::Chat {
        reject_chat_input(conn, metrics, error);
    } else if let Some(refusal) = protocol_input_refusal(error) {
        reply_protocol_error(
            conn,
            metrics,
            protocol,
            refusal.status,
            "400 Bad Request",
            &refusal.message,
            refusal.code,
        );
    } else {
        reply_protocol_error(
            conn,
            metrics,
            protocol,
            400,
            "400 Bad Request",
            &safe_request_message(error),
            None,
        );
    }
}

/// Answer one route plan's typed refusal (`parse_messages`, `parse_responses`,
/// their serving gates), before any admission or SSE header.
pub(crate) fn reject_lane_plan(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    protocol: WireProtocol,
    error: protocols::ProtocolError,
) {
    reply_protocol_error(
        conn,
        metrics,
        protocol,
        error.status,
        status_line(error.status),
        &error.message,
        error.code,
    );
}

/// Parse and tokenize one batchable row into the internal chat request the wave
/// admits, keeping the row's own reply shape.
///
/// This is the batch seam's copy of the pre-generation gates `handle` runs for
/// the same route: [`prepare_batch_request`] (auth, dead context, decoded body,
/// JSON, replay), the route's request plan, and `chat_input`. `messages_chat_body`
/// and `responses_chat_body` are the same normalizations the single path uses,
/// so a lane and a single request render the same prompt from the same body.
/// `None` means the row was answered and must not take a lane.
pub(crate) fn prepare_batch_lane(
    serving: &mut Serving,
    conn: &mut NetConn,
    headers: &str,
    body: &[u8],
    path: &str,
) -> Option<BatchLane> {
    let shape = BatchShape::from_path(path)?;
    let protocol = shape.protocol();
    let stamp = RequestStamp::from_headers(headers);
    let mut req = prepare_batch_request(
        conn,
        &mut serving.metrics,
        headers,
        body,
        serving.api_key.as_deref(),
        serving.context_dead,
        protocol,
    )?;
    match shape {
        BatchShape::Chat => {
            let input = match chat_input(serving, &serving.tokenizer, &req, path) {
                Ok(input) => input,
                Err(error) => {
                    crate::serve_log::log_request_rejected(format_args!("{error:#}"));
                    reject_generation_input(conn, &mut serving.metrics, protocol, &error);
                    return None;
                }
            };
            Some(BatchLane {
                input,
                req,
                reply: LaneReply::Chat,
                stamp,
            })
        }
        BatchShape::Messages => {
            // A `document` block that names a Files API upload becomes a text
            // block before the Messages parser runs, exactly as the single path
            // resolves it. Without this the lane refused the block
            // the upload was made for (`unsupported content block type
            // document`), because only `handle` called the resolver.
            if let Err(error) =
                files::resolve_message_blocks(&mut req, &serving.files, &files::scope(headers))
            {
                reject_lane_plan(conn, &mut serving.metrics, protocol, error);
                return None;
            }
            // The DeepSeek surface accepts an absent `max_tokens`, a
            // `latest_reminder` turn and the server tool declarations; the plan
            // is parsed with the surface `handle` would parse it with.
            let deepseek_surface = path.starts_with("/anthropic/");
            let plan = match messages_plan_stamped(&req, &stamp, deepseek_surface) {
                Ok(plan) => plan,
                Err(error) => {
                    reject_lane_plan(conn, &mut serving.metrics, protocol, error);
                    return None;
                }
            };
            let mut canonical = protocols::messages_chat_body(&plan.request);
            // The same carry the single path does: the canonical Messages body
            // owns only that protocol's controls, so without it a lane would
            // drop `ember_test` before the one parser and boot gate see it.
            TestControls::carry(&req, &mut canonical);
            let input = match chat_input(serving, &serving.tokenizer, &canonical, "/v1/messages") {
                Ok(input) => input,
                Err(error) => {
                    crate::serve_log::log_request_rejected(format_args!("{error:#}"));
                    reject_generation_input(conn, &mut serving.metrics, protocol, &error);
                    return None;
                }
            };
            Some(BatchLane {
                input,
                req: canonical,
                reply: LaneReply::Messages { plan, stream: None },
                stamp,
            })
        }
        BatchShape::Responses => {
            let (canonical, input, plan) =
                match responses_input(serving, &serving.tokenizer, &req, &stamp) {
                    Ok(parsed) => parsed,
                    Err(error) => {
                        reject_lane_plan(conn, &mut serving.metrics, protocol, error);
                        return None;
                    }
                };
            Some(BatchLane {
                input,
                req: canonical,
                reply: LaneReply::Responses { plan, stream: None },
                stamp,
            })
        }
    }
}

/// The request's stop strings: `stop` accepts one string or an array of them.
/// Wrongly typed values never reach here; `type_errors` refuses them by name.
/// Whether a client stop must be refused because the answer is grammar-constrained.
///
/// A stop string cuts a JSON document wherever it matches, so a 200 under
/// `response_format`/`tools` could carry invalid JSON with `finish_reason:
/// "stop"` - indistinguishable from a grammar-completed, schema-valid answer.
/// The runtime does not advertise per-response schema validity, so the honest
/// contract is to refuse the combination: a constrained answer ends through the
/// grammar (or `max_tokens`), never through a client stop.
pub(crate) fn structured_stop_refusal(constrained: bool, stops: &[String]) -> Option<&'static str> {
    (constrained && !stops.is_empty()).then_some(
        "stop is not supported with structured output: a client stop can truncate a constrained \
         answer, so it cannot be returned as a schema-complete response; remove stop and let the \
         grammar finish (max_tokens still ends the answer with finish_reason length)",
    )
}

/// Parse `stop_token_ids` and `stop_token_sequences` into the official
/// `TokenStops` shape: `stop_token_ids` contributes one one-element sequence
/// each, and `stop_token_sequences` contributes its arrays
/// (`helios/src/server/protocol/decode.rs:434-443`). A wrong type is a 400, not
/// a silently dropped control.
pub(crate) fn request_token_stops(req: &serde_json::Value) -> Result<Vec<Vec<u32>>, String> {
    let mut sequences: Vec<Vec<u32>> = Vec::new();
    if let Some(value) = req.get("stop_token_sequences").filter(|v| !v.is_null()) {
        let parsed: Vec<Vec<u32>> = serde_json::from_value(value.clone())
            .map_err(|_| "invalid stop_token_sequences".to_string())?;
        sequences.extend(parsed);
    }
    if let Some(value) = req.get("stop_token_ids").filter(|v| !v.is_null()) {
        let ids: Vec<u32> = serde_json::from_value(value.clone())
            .map_err(|_| "invalid stop_token_ids".to_string())?;
        sequences.extend(ids.into_iter().map(|id| vec![id]));
    }
    Ok(sequences)
}

/// The official string/token stop contract (`helios/src/server/stops.rs:14-33,
/// 63-90`): at most four nonempty strings totaling 4096 UTF-8 bytes, at most
/// sixteen nonempty token sequences of at most 64 in-vocabulary ids, and the
/// two families cannot be combined. A grammar-constrained answer also cannot
/// carry either kind.
pub(crate) fn stop_control_errors(
    req: &serde_json::Value,
    token_stops: &[Vec<u32>],
    vocabulary: usize,
    constrained: bool,
) -> Vec<String> {
    let mut errors = Vec::new();
    let strings = stop_strings(req);
    if strings.len() > 4 {
        errors.push(format!(
            "stop allows at most four nonempty strings totaling at most 4096 UTF-8 bytes; \
             got {} strings",
            strings.len()
        ));
    }
    if strings.iter().any(String::is_empty) {
        errors.push(
            "stop allows at most four nonempty strings totaling at most 4096 UTF-8 bytes; \
             an empty string is not a stop"
                .to_string(),
        );
    }
    if strings.iter().map(String::len).sum::<usize>() > 4096 {
        errors.push(
            "stop allows at most four nonempty strings totaling at most 4096 UTF-8 bytes"
                .to_string(),
        );
    }
    if !strings.is_empty() && !token_stops.is_empty() {
        errors.push(
            "stop cannot be combined with stop_token_ids or stop_token_sequences".to_string(),
        );
    }
    if token_stops.len() > 16 {
        errors.push(
            "token stops allow at most sixteen nonempty sequences of at most 64 vocabulary IDs"
                .to_string(),
        );
    }
    if token_stops
        .iter()
        .any(|sequence| sequence.is_empty() || sequence.len() > 64)
    {
        errors.push(
            "token stops allow at most sixteen nonempty sequences of at most 64 vocabulary IDs"
                .to_string(),
        );
    }
    if token_stops
        .iter()
        .flatten()
        .any(|token| *token as usize >= vocabulary)
    {
        errors.push(
            "token stops allow at most sixteen nonempty sequences of at most 64 vocabulary IDs"
                .to_string(),
        );
    }
    if constrained && (!strings.is_empty() || !token_stops.is_empty()) {
        errors.push("structured output cannot be combined with string or token stops".to_string());
    }
    errors
}

/// The official string-stop surface (`helios/src/server/stops.rs:63-90`,
/// `validate_strings`): at most four nonempty strings totaling at most 4096
/// UTF-8 bytes, and no client stop on a grammar-constrained answer.
///
/// The Chat and Completions routes read `stop` only. `stop_sequences` is the
/// Messages field: the official chat decoder picks `stop` for every other
/// protocol and never looks at the alias
/// (`helios/src/server/protocol/decode.rs:429-433`), so a chat body carrying
/// `stop_sequences` renders the same prompt and cuts nothing. Token stops are
/// the control and are refused by the routes' control lists, not validated
/// here.
pub(crate) fn validate_stop_surface(req: &serde_json::Value, grammar: bool) -> Result<()> {
    let strings = match req.get("stop") {
        None | Some(serde_json::Value::Null) => Vec::new(),
        Some(serde_json::Value::String(one)) => vec![one.clone()],
        Some(serde_json::Value::Array(all)) => all
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| anyhow::anyhow!("stop strings must be strings"))
            })
            .collect::<Result<Vec<_>>>()?,
        _ => anyhow::bail!("stops must be a string or an array of strings"),
    };
    if strings.len() > 4
        || strings.iter().any(String::is_empty)
        || strings.iter().map(String::len).sum::<usize>() > 4096
    {
        anyhow::bail!(
            "stop allows at most four nonempty strings totaling at most 4096 UTF-8 bytes"
        );
    }
    if !strings.is_empty() && grammar {
        anyhow::bail!("structured output cannot be combined with string stops");
    }
    Ok(())
}

pub(crate) fn stop_strings(req: &serde_json::Value) -> Vec<String> {
    match req.get("stop") {
        Some(serde_json::Value::String(one)) => vec![one.clone()],
        Some(serde_json::Value::Array(all)) => all
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect(),
        _ => Vec::new(),
    }
}

/// Responses keeps an empty stop string out of the cut: `str::find("")`
/// matches at byte 0 while the SSE hold ignores empty stops, so the buffered
/// answer and the stream would disagree. The filter lives here, not in
/// `stop_strings`, because `/v1/chat/completions` and `/v1/completions` keep
/// their base bytes for an accepted `stop: ""` (an immediate cut with
/// `finish_reason: "stop"`).
pub(crate) fn responses_stop_strings(req: &serde_json::Value) -> Vec<String> {
    without_empty_stops(stop_strings(req))
}

/// The Ollama routes reuse Responses' streaming transforms, which ignore empty
/// stop strings. Their buffered cut must use the same list or `stream: false`
/// and `stream: true` disagree: `str::find("")` matches at byte 0 and would
/// empty the buffered answer while the stream publishes all of it.
pub(crate) fn ollama_cut_stops(req: &serde_json::Value) -> Vec<String> {
    without_empty_stops(stop_strings(req))
}

pub(crate) fn without_empty_stops(stops: Vec<String>) -> Vec<String> {
    stops.into_iter().filter(|stop| !stop.is_empty()).collect()
}

/// The text up to the first stop string, or `None` when no stop matches. The
/// earliest match wins, wherever it came from in the list.
pub(crate) fn cut_at_stop<'a>(stops: &[String], text: &'a str) -> Option<&'a str> {
    stops
        .iter()
        .filter_map(|t| text.find(t))
        .min()
        .map(|at| &text[..at])
}
impl Serving {
    /// A mid-wave prefill that failed **after** the lane read a rank-local
    /// world fact is adopted, not answered.
    ///
    /// The failure is stored only as this lane's local status; the pending
    /// fact is the world's. The boundary plan reports the fact, retires the
    /// lane on every rank and installs the rank-independent
    /// [`WorldRestoreRefused`] (a restore/init fact) over any suffix-local
    /// error. Dropping the lane here — the pre-fix shape — took the fact with
    /// it, so the peers retired the slot as `Lost` while this rank closed its
    /// client with no terminal frame.
    pub(crate) fn settle_mid_wave_failure(
        &mut self,
        mut lane: Live,
        error: anyhow::Error,
        lives: &mut Vec<Live>,
        first_error: &mut Option<anyhow::Error>,
    ) {
        debug_assert!(
            lane.holds_world_fact(),
            "only a lane holding a pending world fact is adopted on a mid-wave failure"
        );
        lane.failure = Some(error);
        self.settle_mid_wave_lane(lane, lives, first_error);
    }

    /// Answer a mid-wave `prepare_live` error.
    ///
    /// A lane that read a rank-local fact is adopted: the fact is the world's
    /// and the boundary plan is the only thing allowed to answer it. Any other
    /// failure is this rank's own: the lane is answered with its typed
    /// terminal and does not join the wave.
    pub(crate) fn settle_mid_wave_prepare_error(
        &mut self,
        mut lane: Live,
        error: anyhow::Error,
        lives: &mut Vec<Live>,
        first_error: &mut Option<anyhow::Error>,
    ) {
        if lane.holds_world_fact() {
            self.settle_mid_wave_failure(lane, error, lives, first_error);
            return;
        }
        self.prefix_abandon(
            lane.prefix_ticket,
            lane.resume.prefix_slot,
            lane.resume.snapshot_slot,
        );
        // The joiner's header was committed above, so a post-header failure is
        // one typed terminal frame rather than a silent close.
        note_streaming_lane_failure_to(
            &mut lane,
            &mut self.metrics,
            &error,
            &mut self.context_dead,
        );
        if first_error.is_none() {
            *first_error = Some(error);
        }
    }

    /// Serve one wave, and leave it with no launch in flight.
    ///
    /// A plan may name one launch for the *next* step: the successor prefetch.
    /// When the plan that ends the wave names no launch at all (the replay-6
    /// `step 330` empty plan), the enqueued graph has no step of its own in this
    /// wave. It must still be consumed here, on the production drain path, with
    /// no live row: its completion event, Engram ticket and host staging frame
    /// belong to this wave. Carrying the record across the wave boundary made the
    /// rank's last gate entry that `decode1` while a peer had already entered the
    /// next cohort's entry, and the next wave's first boundary paid a wasted
    /// drain (no commit, no prefetch). Every rank must leave a wave with the same
    /// launch stream behind it:.
    pub(crate) fn handle_batch(
        &mut self,
        jobs: Vec<BatchRow>,
        work: &std::sync::mpsc::Receiver<Job>,
        queue: &mut crate::admission::Queue<Job>,
        ctx: Option<&WaveAdmissionContext<'_>>,
    ) -> std::result::Result<(), BatchFailure> {
        let outcome = self.handle_batch_inner(jobs, work, queue, ctx);
        match &outcome {
            Ok(()) => self.fence_wave_end(),
            Err(_) => {
                // Every abort seam fences its own launch before it releases a
                // lane's pages; a record left here means one did not. Report it
                // instead of letting the next wave inherit an unowned graph.
                if self.step_prefetched() {
                    serve_err!(
                        "[  warn  ] Wave end.  a failed wave left a launched graph undrained; \
                         draining it after the abort"
                    );
                    self.fence_all_inflight();
                }
            }
        }
        outcome
    }

    /// Consume the successor launch a plan named for a step this wave never
    /// runs. There is no live row to read: the wait is the ownership boundary,
    /// and `finish_engram_after` consumes the launch's ticket so the next wave's
    /// first copy is not ordered behind this graph.
    pub(crate) fn fence_wave_end(&mut self) {
        let mut none: Vec<Live> = Vec::new();
        if self.dense_inflight.is_some() {
            if let Err(error) = self.drain_dense_inflight(&mut none, 0, true) {
                serve_err!(
                    "[  warn  ] Wave end.  could not drain the successor launch of the plan \
                     that ended the wave: {error:#}"
                );
                self.context_dead = true;
            }
        }
        // A queued speculative round has no lane left to commit into.
        self.discard_queued_round();
        // A wave boundary is not a round interval: the next wave's first
        // round is cold, whatever ran before it.
        self.spec_ready_at = None;
    }
}
impl Serving {
    /// Run the non-batchable rows a wave deferred, once no lane holds a lease.
    /// One row's failure is reported without skipping the rows behind it; an
    /// error already recorded by a lane keeps priority over the row error.
    pub(crate) fn run_deferred(
        &mut self,
        deferred: &mut DeferredWave,
        first_error: &mut Option<anyhow::Error>,
    ) {
        if let Some(e) = deferred.drain(|(stream, method, path, body, headers)| {
            self.note_plan_progress();
            self.handle(stream, method, path, body, headers, None)
        }) {
            if first_error.is_none() {
                *first_error = Some(e);
            }
        }
    }

    /// Run the single-path rows a continuous wave parked, on a boundary whose
    /// plan reported the whole world drained. Every rank calls this from the
    /// same published idle plan, so the single-path launches behind it meet at
    /// the world launch gate in the same order.
    ///
    /// The fence releases a prefetched decode step before the single path
    /// stages its own launch over the same stream; with no live lane there is
    /// no reader of that step to preserve, which is the same rule the
    /// drained-wave successor prefetch already applies.
    pub(crate) fn drain_deferred_at_boundary(
        &mut self,
        deferred: &mut DeferredWave,
        first_error: &mut Option<anyhow::Error>,
    ) {
        self.fence_all_inflight();
        if std::env::var("EMBER_TRACE_BATCH").is_ok() {
            serve_out!("[ batch ] deferred drain rows {}", deferred.len());
        }
        self.run_deferred(deferred, first_error);
    }

    /// The physical state row a lane's compact slot addresses.
    ///
    /// The producer's state rows are one-based: `_save_hidden` selects
    /// `(slot > 0)` and writes `Destination + slot * DS`, so row 0 is never a
    /// request row (`ignition/components/state.py`), and the signed package's
    /// prefill stage does not accept row 0. A per-lane `decode1`
    /// launch stages the lane's own row at compact index 0
    /// (`request_state_rows[0][0] = slot + 1`).
    ///
    /// An ABI-6 boot is numbered as Flare numbers every request:
    /// `1 + slot * execution_rows` (`helios/src/scheduler.rs`, and the dense
    /// host staging in `ignition/direct/packing.py`). That is not only the
    /// speculative launch's block base: a dense joiner takes the same stride,
    /// so it cannot write inside a live speculative lane's block. On a block
    /// boot this function numbers every dense lane and is the same base row
    /// the speculative launch stages; a second `1 + slot` assignment for a
    /// dense lane is the earlier check-373 state corruption.
    ///
    /// This column is the only boot-flag difference a multi-lane dense step's
    /// staged frame has from a default boot's: the graph, its build key and
    /// every other staged byte are the boot's, and the column adds no kernel,
    /// copy or launch (pinned by
    /// `the_abi6_block_numbering_is_the_only_staged_difference_of_a_dense_step`).
    pub(crate) fn live_state_slot(&self, slot: i64) -> i64 {
        if self.state_block_rows > 1 {
            // Saturating: a slot near `i64::MAX` must produce a row that the
            // staging checks can refuse, not wrap into a sibling's block.
            1i64.saturating_add(slot.saturating_mul(self.state_block_rows))
        } else {
            1 + slot
        }
    }

    /// Stage and run every admitted lane. Kept together so a failure can fail the
    /// whole batch at one seam instead of leaving some sockets with no reply.
    pub(crate) fn stage_batch(&mut self, lives: &mut [Live]) -> Result<()> {
        // Current KV windows by position, kept in step as each lane's final base
        // is chosen. Placement below runs after admission and after any inline
        // publication, so it must revalidate against the siblings as well as the
        // cache; otherwise it could move a fresh lane into a neighbour's suffix.
        let mut windows = self.live_windows(lives);
        for (position, l) in lives.iter_mut().enumerate() {
            // Staging a 164k-token lane is part of the pre-boundary work the
            // plan board is waiting for; publish it per lane.
            self.note_plan_progress();
            l.state_slot = self.live_state_slot(l.slot);
            if self.kv_pool.is_some() {
                // The lease was taken at admission; page ids are the lease's, not
                // a static slice, and the allocator already proved them disjoint.
                // Re-derive the expected list from the source entry and the lease
                // instead of trusting admission's composed list: a hit repaired
                // to a miss (or any other stale resume) must fail here rather
                // than stage pages the lane no longer owns.
                let Some(lease) = l.pool_lease.as_ref() else {
                    anyhow::bail!("a pooled lane was admitted without a page lease");
                };
                let source = if l.resume.prefix_len == 0 {
                    None
                } else {
                    Some(
                        self.cached
                            .iter()
                            .find(|entry| entry.slot == l.resume.prefix_slot)
                            .ok_or_else(|| {
                                anyhow::anyhow!("a pooled hit lost its source entry before staging")
                            })?,
                    )
                };
                let entry_pages: &[i32] = source.map_or(&[], |entry| entry.pages.as_slice());
                verify_pooled_stage(self.page_tokens, &l.resume, entry_pages, &l.pages, lease)?;
                // The launch reads this tag without the cache: `handle_batch`
                // moves `cached` out while `decode_step` runs, and the pinned
                // entry cannot move or be re-leased under an active reader.
                l.prefix_tag = source
                    .and_then(|entry| entry.lease.as_ref())
                    .map(PageLease::tag)
                    .unwrap_or(0);
                continue;
            }
            if l.resume.prefix_len == 0 {
                let pages = page_count_for(self.page_tokens, l.ids.len(), l.budget);
                // Admission chose and validated this base. Recompute against the
                // entries an inline publication may have added since and against
                // the other lanes' current windows; if none fits, keep the
                // admitted base rather than silently moving onto an alias, a
                // sibling's lease, or another entry's stored pages. The scan
                // starts at the admitted base, not a static slot stride: with
                // demand placement a lane may own a window anywhere in the pool.
                let active: Vec<(i64, usize)> = windows
                    .iter()
                    .enumerate()
                    .filter(|(other, _)| *other != position)
                    .map(|(_, (base, pages, _))| (*base, *pages))
                    .collect();
                if let Some(base) = free_page_base_avoiding(
                    &self.cached,
                    &active,
                    l.resume.page_base.max(0),
                    pages,
                    self.backed_pages(),
                ) {
                    l.resume.page_base = base;
                }
                windows[position].0 = l.resume.page_base;
            }
            l.pages = crate::contract_stage::page_window(
                self.page_tokens as u32,
                l.ids.len(),
                l.budget,
                l.resume.page_base,
                self.backed_pages(),
            )?;
            windows[position].1 = l.pages.len();
        }
        // This is after final page-window derivation and every tower resume
        // repair: no earlier admission-only check may be trusted here.
        let mut invalidated = 0u64;
        let mut released = Vec::new();
        if self.kv_pool.is_none() {
            for lane in lives.iter().filter(|lane| lane.resume.prefix_len > 0) {
                let restored = lane.resume.prefix_len / self.page_tokens.max(1);
                invalidated += evict_restore_suffix_releasing(
                    &mut self.cached,
                    lane.resume.page_base + restored as i64,
                    lane.pages.len().saturating_sub(restored),
                    lane.resume.prefix_slot,
                    &mut released,
                )? as u64;
            }
        }
        let conflicts: Vec<usize> = (0..lives.len())
            .filter(|&index| {
                let slot = lives[index].resume.snapshot_slot;
                self.snapshot_alias(slot).is_some_and(|alias| {
                    lives.iter().any(|lane| {
                        range_overlaps_alias(lane.resume.page_base, lane.pages.len(), &alias)
                    }) || alias_overlaps_entry_pages(&self.cached, &alias)
                })
            })
            .collect();
        assign_replacement_scratch_rows(
            lives,
            conflicts,
            self.max_batch,
            &mut self.reserved_snapshots,
        );
        let windows = self.live_windows(lives);
        validate_wave_aliases(&windows, self.snapshot_row_lo, &self.snapshot_pages)?;
        // `strict` gives every lane its own first-use clear. A hit keeps the
        // first `restored` ids (the entry's prefix bytes); every id after them
        // is newly owned and may hold a previous request's tail or padding.
        if self.hygiene == KvHygiene::Strict {
            self.s
                .cuda
                .stream_sync(self.stream)
                .context("fencing batch strict KV clears")?;
            let page_tokens = self.page_tokens.max(1);
            for lane in lives.iter_mut() {
                let restored = lane
                    .resume
                    .prefix_len
                    .div_ceil(page_tokens)
                    .min(lane.pages.len());
                if let Some(lease) = lane.pool_lease.as_mut() {
                    let ids = lane.pages[restored..].to_vec();
                    let cleared =
                        crate::session::clear_kv_page_ids(&self.s.cuda, &self.kv_planes, &ids)?;
                    self.s
                        .cuda
                        .stream_sync(0)
                        .context("fencing batch strict KV clears")?;
                    lease.mark_cleared();
                    self.pages_cleared_on_reuse =
                        self.pages_cleared_on_reuse.saturating_add(cleared);
                } else {
                    self.strict_clear_span(
                        lane.resume.page_base.saturating_add(restored as i64),
                        lane.pages.len().saturating_sub(restored),
                    )?;
                }
            }
        }
        if self.kv_pool.is_none() {
            invalidated +=
                evict_fresh_lane_pages_releasing(&mut self.cached, lives, &mut released)? as u64;
        }
        // An inline single-path request may publish after batch admission. Its
        // entry must not survive a snapshot alias this wave is about to write.
        for lane in lives.iter() {
            if let Some(alias) = self.snapshot_alias(lane.resume.snapshot_slot) {
                invalidated += evict_snapshot_write_releasing(
                    &mut self.cached,
                    alias.start as i64,
                    alias.end.saturating_sub(alias.start) as usize,
                    &mut released,
                )? as u64;
            }
        }
        self.clear_released_entries(released);
        if invalidated > 0 {
            self.prefix_hook.invalidated(invalidated);
        }
        if std::env::var("EMBER_TRACE_BATCH").is_ok() {
            for lane in lives.iter() {
                serve_out!(
                    "[ batch ] lease id={} slot={} prefix={} base={} pages={} state={} snapshot={}",
                    lane.chunk.id,
                    lane.slot,
                    lane.resume.prefix_len,
                    lane.resume.page_base,
                    lane.pages.len(),
                    lane.state_slot,
                    lane.resume.snapshot_slot
                );
            }
        }
        Ok(())
    }
}

impl Serving {
    pub(crate) fn handle_batch_inner(
        &mut self,
        jobs: Vec<BatchRow>,
        work: &std::sync::mpsc::Receiver<Job>,
        queue: &mut crate::admission::Queue<Job>,
        ctx: Option<&WaveAdmissionContext<'_>>,
    ) -> std::result::Result<(), BatchFailure> {
        let batch_start = std::time::Instant::now();
        let prefill_before = self.prefill_launches;
        // Deterministic mode: a wave's slot assignment must not depend on which
        // socket the dispatcher pulled first. Sorting by request identity is a
        // stable function of the cohort, so two boots with the same requests
        // assign the same compact rows even when arrival interleaving differs.
        let mut jobs = jobs;
        if self.deterministic {
            deterministic_order(&mut jobs, |row| {
                deterministic_request_key(&row.path, &row.body)
            });
        }
        let mut lives: Vec<Live> = Vec::new();
        let mut remaining = jobs.into_iter();
        // Jobs that cannot share the batch. Reads run inline; a POST behind a
        // planned lane waits until the lanes drain and release their leases.
        // `admit_one` already applies this rule mid-wave, and the first wave
        // routes through `DeferredWave`, which carries the same predicate.
        let mut deferred = DeferredWave::default();
        // The wave's batchable rows. None owns a page lease, snapshot row or
        // prefix pin until `admit_wave` commits the whole cohort in one decision.
        let mut candidates: Vec<WaveCandidate> = Vec::new();
        self.launch_fingerprint = None;
        while let Some(BatchRow {
            stream,
            method,
            path,
            body,
            headers,
            enqueued_at,
        }) = remaining.next()
        {
            // Candidate parse/tokenize is the first work after the previous
            // report; publish before it so the first lane of a cohort is not
            // invisible to a peer at the wave's step-0 plan.
            self.note_plan_progress();
            let mut conn = NetConn::new(stream);
            // The row's headers are the only carrier of the browser grant:
            // this connection never passes through `handle_request`, and
            // a `--world` boot sends every lane here.
            grant_origin(&mut conn, &self.cors_origins, &headers);
            // MTP requests join the concurrent batch: each lane owns its own
            // ABI-4 host state and the decode step runs one speculative launch
            // across the eligible lanes. A dense package keeps the same path.
            //
            // A row that cannot join, or whose route's own handler would refuse
            // it before generation (`batch_lane_refusal`, the Anthropic version
            // gate), takes the same deferred route as a non-batchable POST: it
            // is parked behind the admitted lanes and answered by `handle`,
            // which owns the surface's refusals.
            let shape = BatchShape::from_path(&path);
            let batchable = batchable_chat_request(self.contract, &method, &path)
                && shape.is_some_and(|shape| !batch_lane_refusal(shape, &path, &headers));
            if !batchable {
                conn.disown();
                let Some((stream, method, path, body, headers)) = deferred
                    .route_count(candidates.len(), (conn.stream, method, path, body, headers))
                else {
                    // A POST parked until every admitted lane releases its pin.
                    continue;
                };
                if let Err(e) = self.handle(stream, method, path, body, headers, Some(enqueued_at))
                {
                    // Abandon the wave: release the admissions taken for lanes
                    // that will never run, or their prefix entries stay pinned
                    // and their snapshot rows reserved after the abort.
                    let dead = self.context_dead;
                    self.abandon_wave_and_clear(
                        &mut lives,
                        deferred.take().chain(remaining.map(BatchRow::row)),
                        Vec::new(),
                        &e,
                        dead,
                        false,
                    );
                    return Err(self.fail_before_wave_admission(e));
                }
                continue;
            }
            let Some(lane) = prepare_batch_lane(self, &mut conn, &headers, &body, &path) else {
                continue;
            };
            let BatchLane {
                input,
                req,
                reply,
                stamp,
            } = lane;
            let protocol = reply.protocol();
            // Towers keep the single path so a batch never mixes an encoder
            // graph into a decode step.
            if batch_row_is_tower(&input) {
                // A tower owns an encoder graph and cannot join a decode step. It runs on
                // the single path before the text cohort is admitted, so it holds no wave
                // pin and cannot invalidate a sibling's restore. Every rank sees the same
                // tower and runs it in the same order.
                conn.disown();
                if let Err(e) =
                    self.handle(conn.stream, method, path, body, headers, Some(enqueued_at))
                {
                    let dead = self.context_dead;
                    self.abandon_wave_and_clear(
                        &mut lives,
                        deferred.take().chain(remaining.map(BatchRow::row)),
                        Vec::new(),
                        &e,
                        dead,
                        false,
                    );
                    return Err(self.fail_before_wave_admission(e));
                }
                continue;
            }
            // A cache bypass or a forced dense arm is a single-request switch
            // (see `admit_one_attempt`). Run it on the single path now, before
            // any candidate owns a page lease or a snapshot row, so no lane
            // silently outranks the control.
            if input.test.needs_single_path() {
                conn.disown();
                if let Err(e) =
                    self.handle(conn.stream, method, path, body, headers, Some(enqueued_at))
                {
                    let dead = self.context_dead;
                    self.abandon_wave_and_clear(
                        &mut lives,
                        deferred.take().chain(remaining.map(BatchRow::row)),
                        Vec::new(),
                        &e,
                        dead,
                        false,
                    );
                    return Err(self.fail_before_wave_admission(e));
                }
                continue;
            }
            // A package whose decode graph stages one shared sampling block cannot
            // honor this request's settings next to the lanes already admitted:
            // refuse it here, while a status line is still answerable, instead of
            // decoding the whole batch with lane 0's values.
            let baseline = candidates
                .first()
                .map(|planned| (&planned.input.sampling, planned.input.budget.max(1) as u32));
            if reject_mixed_settings_against(
                &mut conn,
                &mut self.metrics,
                protocol,
                baseline,
                &input,
                self.decode_shared_sampling,
            ) {
                continue;
            }
            // A lane whose prompt + answer exceeds the declared context is that
            // lane's request error: answer it pre-SSE and keep its siblings.
            // Page placement is checked in `admit_wave`, where a window that
            // cannot fit beside the planned cohort refuses the whole wave
            // instead of launching a partial batch.
            if let Err(e) = crate::contract_stage::check_declared_context(
                input.ids.len(),
                input.budget,
                self.context_limit_tokens(),
            ) {
                reply_generation_error(
                    &mut conn,
                    &mut self.metrics,
                    protocol,
                    400,
                    &e.to_string(),
                    "invalid_request_error",
                    "context_limit",
                );
                continue;
            }
            let lane = candidates.len();
            candidates.push(WaveCandidate {
                stamp,
                conn,
                req,
                input,
                reply,
                ownership: PrefixOwnership::Batch {
                    lane,
                    max_batch: self.max_batch,
                    page_rebinding_measured: true,
                },
                page_base: lane as i64 * self.pages_per_request(),
                enqueued_at,
            });
            // A 164k-token lane costs real tokenizer and body work before its
            // peers can reach the wave's step-0 plan. Count it as
            // progress so the board waits for the work rather than a clock.
            self.note_plan_progress();
        }
        // The wave's one admission decision. Every candidate is admitted or the
        // whole cohort is refused; no lane launches on a partial set.
        if candidates.is_empty() {
            // A wave of only towers/deferred rows still meets its peers at the
            // gate, so a peer that admitted rows cannot launch alone. It takes
            // no step-0 plan round: every rank with no candidate skips it and
            // the gate's shape is the world decision. (If this rank filtered a
            // row a peer admitted, the gate refuses the mismatch before the
            // peer's step-0 round.)
            let fingerprint = match self.wave_fingerprint(&lives) {
                Ok(fingerprint) => fingerprint,
                Err(error) => {
                    let dead = self.context_dead;
                    self.abandon_wave_and_clear(
                        &mut lives,
                        deferred.take(),
                        Vec::new(),
                        &error,
                        dead,
                        false,
                    );
                    return Err(BatchFailure::Wave(error));
                }
            };
            if let Err(error) = self.vote_wave(fingerprint) {
                let dead = self.context_dead;
                self.abandon_wave_and_clear(
                    &mut lives,
                    deferred.take(),
                    Vec::new(),
                    &error,
                    dead,
                    false,
                );
                return Err(BatchFailure::Wave(error));
            }
            let mut first_error = None;
            self.run_deferred(&mut deferred, &mut first_error);
            return match first_error {
                Some(e) => Err(BatchFailure::Lane(e)),
                None => Ok(()),
            };
        }
        lives = match self.admit_wave(candidates) {
            Ok(lives) => {
                if let Some(ctx) = ctx {
                    ctx.admission.set_live(ctx.rank, lives.len());
                }
                lives
            }
            Err(failure) => {
                let WaveAdmissionFailure {
                    error,
                    unadmitted,
                    mut lives,
                } = failure;
                let cohort_lanes = unadmitted.len() + lives.len();
                // Vote the refusal. If every rank refused the same cohort the
                // vote releases and this stays a request-level typed refusal; if
                // a peer admitted, the gate returns a typed mismatch and the
                // world fails closed instead of launching a partial set. No
                // admission or step-0 plan round is taken here: a peer that
                // admitted fails at this same gate vote, before its step-0
                // round, so the two never wait on different plan keys.
                let vote = self.vote_wave(BatchFingerprint::refused(cohort_lanes));
                for mut candidate in unadmitted {
                    note_failure(
                        &mut candidate.conn,
                        &mut self.metrics,
                        &error,
                        self.context_dead,
                    );
                }
                let dead = self.context_dead;
                self.abandon_wave_and_clear(
                    &mut lives,
                    deferred.take(),
                    Vec::new(),
                    &error,
                    dead,
                    false,
                );
                return match vote {
                    Ok(()) => Err(BatchFailure::Lane(error)),
                    Err(gate) => Err(BatchFailure::Wave(gate.context(format!(
                        "the wave was refused ({error:#}) but a peer did not refuse the same set"
                    )))),
                };
            }
        };
        // The admitted set is final. Vote it before the step-0 plan so a rank
        // that admitted a different set fails typed at the gate before it can
        // enter a plan round its peers never reach. The vote keeps the exact
        // pre-change input: the admitted lanes before any restore demotion.
        let fingerprint = match self.wave_fingerprint(&lives) {
            Ok(fingerprint) => fingerprint,
            Err(error) => {
                let dead = self.context_dead;
                self.abandon_wave_and_clear(
                    &mut lives,
                    deferred.take(),
                    Vec::new(),
                    &error,
                    dead,
                    false,
                );
                return Err(BatchFailure::Wave(error));
            }
        };
        if let Err(error) = self.vote_wave(fingerprint) {
            let dead = self.context_dead;
            self.abandon_wave_and_clear(
                &mut lives,
                deferred.take(),
                Vec::new(),
                &error,
                dead,
                false,
            );
            return Err(BatchFailure::Wave(error));
        }
        self.launch_fingerprint = Some(fingerprint);
        for (slot, lane) in lives.iter_mut().enumerate() {
            lane.slot = slot as i64;
            // The wave assigned the physical slot after the lane was staged;
            // name it in the fact-drop tripwire too.
            lane.sink.set_slot(slot as i64);
        }
        let mut first_error: Option<anyhow::Error> = None;
        // Everything the step-0 plan needs is gathered before it is submitted:
        // the SSE header is committed first, so a lane whose client already
        // hung up is `gone` in this rank's report and the plan retires it on
        // every rank before any rank stages its prefill. The wave's first plan
        // is the one ordered round before any prefill: it carries the restore
        // every rank reserved, so the wave admission decision needs no second
        // board, and its decision is applied before the cohort is staged.
        let step0 = match self.submit_wave_step_zero(&mut lives) {
            Ok(plan) => plan,
            Err(e) => {
                let dead = self.context_dead;
                self.abandon_wave_and_clear(
                    &mut lives,
                    deferred.take(),
                    Vec::new(),
                    &e,
                    dead,
                    false,
                );
                return Err(BatchFailure::Wave(e));
            }
        };
        // A lane whose client is already gone is retired here, before the
        // demotion and before any rank stages its prefill. The slot is the
        // admission key, so removing a lane does not shift another's decision.
        self.retire_planned_lanes(&mut lives, &mut first_error, &step0);
        // A request restores only when every rank's local checks left the same
        // non-zero prefix. A lane the world refuses is demoted here, before any
        // prefill launch.
        lives = match self.apply_wave_restore(lives, &step0.admission) {
            Ok(lives) => lives,
            Err((error, mut lives)) => {
                let dead = self.context_dead;
                self.abandon_wave_and_clear(
                    &mut lives,
                    deferred.take(),
                    Vec::new(),
                    &error,
                    dead,
                    false,
                );
                return Err(BatchFailure::Wave(error));
            }
        };
        self.apply_planned_refusals(&step0, &mut lives, &mut []);
        if self.kv_pool.is_some() {
            if let Err(error) = self.lease_pooled_wave(&mut lives) {
                let dead = self.context_dead;
                self.abandon_wave_and_clear(
                    &mut lives,
                    deferred.take(),
                    Vec::new(),
                    &error,
                    dead,
                    false,
                );
                // A pool refusal is the cohort's typed 503, answered above; it
                // is not a world desync. Every rank computes the same
                // world-minimum pool capacity and the same restore (the
                // admission plan), so they refuse together before the cohort
                // vote. Anything else is a staging fault and still fails the
                // world closed.
                return Err(match error.downcast_ref::<KvPoolExhausted>() {
                    Some(_) => BatchFailure::Lane(error),
                    None => BatchFailure::Wave(error),
                });
            }
        }
        let admit_us = batch_start.elapsed().as_micros();
        if std::env::var("EMBER_TRACE_BATCH").is_ok() {
            let reuse = self.prompt_tokens.borrow().stats();
            serve_out!(
                "[ admit ] token reuse hits={} misses={} reused_tokens={} encoded_tokens={} \
                 render_hits={} render_reused_bytes={} (cumulative)",
                reuse.hits,
                reuse.misses,
                reuse.reused_tokens,
                reuse.encoded_tokens,
                reuse.render_hits,
                reuse.render_reused_bytes
            );
        }
        let stage_start = std::time::Instant::now();
        if let Err(e) = self.stage_batch(&mut lives) {
            let dead = self.context_dead;
            self.abandon_wave_and_clear(&mut lives, deferred.take(), Vec::new(), &e, dead, true);
            return Err(BatchFailure::Wave(e));
        }
        let stage_us = stage_start.elapsed().as_micros();
        // One boot-time cohort decision. A `batch_capacity: 1` package logs
        // the refusal and the serial ladder below runs exactly as before; a
        // wide package can stage the first packed frame under
        // EMBER_COHORT_DRYRUN=1 before any executor is enabled.
        self.note_cohort(&lives);
        let prepare_start = std::time::Instant::now();
        let cohort = lives.len().max(1);
        for lane in lives.iter_mut() {
            if let Err(e) = self.prepare_live(lane, cohort) {
                // An error before this rung launched cannot be continued in
                // lockstep: the peers would park at the launch gate for a rung
                // this rank never makes. The abort is the authority; it spends
                // any pending fact and answers a restore-refused lane with the
                // rank-independent `WorldRestoreRefused` (`abandon_wave`). A
                // post-launch rung error on a refused lane never reaches here:
                // `prefill_step` records it and keeps the ladder running.
                let dead = self.context_dead;
                self.abandon_wave_and_clear(
                    &mut lives,
                    deferred.take(),
                    Vec::new(),
                    &e,
                    dead,
                    true,
                );
                return Err(BatchFailure::Wave(e));
            }
        }
        // The wave-start plan priced exactly these prefills; a later joiner
        // must derive its own arm, even when it reuses one of these slots.
        self.planned_prefill_slots.clear();
        let prepare_us = prepare_start.elapsed().as_micros();
        // Record the admission band before the first step. A client can
        // receive its last byte while this wave is still retiring lanes, and a
        // replay that stops the world at that instant would race a line
        // emitted at the function's end; the band is fully measured here.
        host_trace::record_turn(TurnSample {
            rank: self.rank,
            lanes: cohort,
            admit_us: admit_us as u64,
            stage_us: stage_us as u64,
            prepare_us: prepare_us as u64,
            decode_us: 0,
        });
        let decode_start = std::time::Instant::now();
        // G0: the wave's first step. `stall` is every host phase between the
        // wave's admission and its first decode launch (admission, plan,
        // staging, prepare); the prefill turns are the launches this wave's
        // ladders made. Both are one observation per wave.
        self.metrics.step_stall_us.observe(
            decode_start
                .saturating_duration_since(batch_start)
                .as_micros() as f64,
            &STEP_STALL_BUCKETS_US,
        );
        self.metrics.step_prefill_turns.observe(
            self.prefill_launches.saturating_sub(prefill_before) as f64,
            &STEP_PREFILL_TURN_BUCKETS,
        );
        // Jobs that arrived during this wave. They are admitted only at a decode
        // boundary, never mid-launch: one CUDA stream still owns the active step.
        let mut held: std::collections::VecDeque<Job> = std::collections::VecDeque::new();
        // Rows continuous admission parked for want of a page window, retried at
        // each decode boundary after a lane releases pages.
        let mut page_wait: std::collections::VecDeque<WaveRow> = std::collections::VecDeque::new();
        // Continuous admission: lanes whose prefill ladder has not finished.
        // While a lane decodes, the boundary prefills every joining lane in
        // sequence up to the measured stall budget; once no lane decodes the
        // whole waiting set is prefilled like a wave.
        let mut joining: Vec<Live> = Vec::new();
        let mut boundary_step = 0u64;
        let mut trace_step = 0i64;
        // The previous boundary's world-wide idle bit. A continuous wave can
        // outlive its whole lane set: the next join keeps it running, so the
        // end-of-wave `run_deferred` may never be reached. The parked
        // single-path rows run at the first boundary the world reported empty,
        // before this boundary admits the next cohort.
        let mut world_idle_before = false;
        loop {
            // A stop abandons the wave as a unit, before the next launch
            // . The flag used to be checked only at the four
            // dispatch seams and the boundary renders, so a wave that was
            // already decoding kept launching: on the world-less
            // `--admission wave` path nothing fails the next step (no plan
            // board, no world abort), and a rank-local prefetch that the H1
            // fence gave up would then have advanced the device state behind
            // the host — the hazard that makes a published token wrong. The
            // lanes are answered with the typed `503 server_shutdown` by the
            // same abort the world path uses, so no page they own is returned
            // while a graph can still write it.
            if shutdown::requested() {
                // Fence the armed successor *first*: this is the same ordering
                // every other abort seam uses, and it is what makes the abort's
                // lease release safe. A prefetch the stop cannot prove complete
                // is abandoned (retained, pool frozen), so the lanes' pages are
                // never returned while its graph can still write them; a
                // completed one is consumed here.
                self.fence_all_inflight();
                let error = shutdown::error();
                lives.append(&mut joining);
                let dead = self.context_dead;
                self.abandon_wave_and_clear(
                    &mut lives,
                    deferred.take().chain(page_wait.drain(..)),
                    std::mem::take(&mut held).into_iter().collect(),
                    &error,
                    dead,
                    true,
                );
                return Err(BatchFailure::Wave(error));
            }
            // G0: one observation per continuous boundary, from its first host
            // work (admission, plan, staging) to its decode launch. The wave's
            // own first step was observed before this loop; every later
            // boundary starts here.
            let boundary_started = std::time::Instant::now();
            let boundary_prefill_before = self.prefill_launches;
            // A drained world is the one boundary on which a parked media or
            // non-chat row can run: it allocates its own state row, page
            // window and feature slot, so it needs the lanes' leases released.
            // Every rank reaches this from the same published plan and parked
            // the same rows in the same order, so the single-path launches
            // stay in lockstep.
            if ctx.is_some() && deferred_drain_due(world_idle_before, &lives, &joining, &deferred) {
                #[cfg(test)]
                {
                    self.deferred_drain_at = Some(boundary_step);
                }
                self.drain_deferred_at_boundary(&mut deferred, &mut first_error);
            }
            // A prefill may have produced its last budgeted token before the
            // first decode (budget 1, or a stop id). It is **not** answered
            // here: a lane one rank read a refused state-transfer row on must
            // reach this boundary's plan as live, so the plan can retire it on
            // every rank before any rank publishes a success. Finishing it
            // before the plan would answer this rank's socket while the peers
            // answer `WorldRestoreRefused`. The block after `retire_planned_
            // lanes` releases the lanes the plan kept.
            if let Some(ctx) = ctx {
                // A join needs a live lane on every rank; publish the count
                // before the boundary that could adopt one.
                ctx.admission
                    .set_live(ctx.rank, lives.len() + joining.len());
                // A parked media/non-chat row is a world fact: publish it
                // before the boundary so every rank withholds the next join
                // cohort and the running set can drain. This is the bound that
                // does not need the arrival stream to go quiet known risk
                // risk 5): the cohort present when the row parked is finite,
                // and it is the only set the single path waits on.
                ctx.admission.set_deferred(ctx.rank, !deferred.is_empty());
            }

            // Pull everything already waiting. The queue is FIFO across both
            // sources: jobs admitted before this wave came from the admission
            // queue, later arrivals from the reader channel; the helper tags
            // both, so a mid-wave arrival is not left without its wave slot.
            pull_held_jobs(
                &mut held,
                queue,
                work,
                ctx.and_then(|ctx| ctx.admission.outstanding_initial()),
            );
            // A proposal the world never names is returned to the held queue
            // after a bounded age; its slot/page lease must not pin a lane the
            // board keeps refusing.
            self.expire_prepared_joins(&mut held, boundary_step);

            // Lanes admitted together at this boundary. The outer dispatch loop
            // records its own launch; a cohort that fills slots freed by
            // finishing lanes is the wave this decode step runs, and the gate's
            // R2.3/R2.4 ledger must see it.
            let mut admitted_here = 0usize;
            let mut oldest_admitted: Option<std::time::Instant> = None;
            // A prepared proposal is a queued request the board has not named
            // yet; the cohort trace must count it (the memory guards read this
            // line).
            let queued_before = held.len() + page_wait.len() + self.prepared_joins.len();
            // The boundary refused a stale generation and moved this rank to
            // the step the world can still accept; the next loop must call that
            // step, not increment past it.
            let mut stale_resync = false;

            // A prefetched dense step stages the same row and state inputs a
            // joining lane's prefill stages. While a join is pending or
            // prefilling, no new prefetch may start, and a step launched before
            // the front announced the cohort must be drained before the
            // boundary's prefill can stage over it.
            //
            // The boundary is a world rendezvous: every rank calls it exactly
            // once per decode boundary. Gating the rendezvous on this rank's
            // `dense_inflight` (the pre-fix shape) let one rank take the plan
            // board for wave N+1 while its peers were still inside the boundary
            // for wave N: the peer group waited out the 30 s plan timeout and
            // the continuous front stopped.
            //
            // `admission_join_active` is a rank-local sample (this rank's
            // `joining` plus the front's live counter, taken before the
            // blocking call), so it may gate only a fence that is safe without
            // agreement. `boundary_fences_join` is that fence: it drops the
            // armed successor only when no live lane reads it. Otherwise the
            // rank that sampled the announcement would drop the launch and
            // take a synchronous 'vote'/'Launch' its peers do not the
            // vote-barrier abort); the sibling `prefill_joiner_turns` keeps the
            // launch for a live lane and defers the join one step.
            self.admission_join_active = ctx
                .is_some_and(|ctx| !joining.is_empty() || sampled_pending_joins(ctx.admission) > 0);

            if let Some(ctx) = ctx {
                if boundary_fences_join(
                    self.admission_join_active,
                    self.step_prefetched(),
                    lives.len(),
                ) {
                    self.fence_all_inflight();
                }
                match self.continuous_boundary(
                    &mut held,
                    &mut lives,
                    &mut joining,
                    &mut deferred,
                    ctx,
                    &mut boundary_step,
                    &mut admitted_here,
                    &mut oldest_admitted,
                    &mut first_error,
                ) {
                    Ok(resynced) => stale_resync = resynced,
                    Err(e) => {
                        self.fence_all_inflight();
                        // A stream sync cannot be woken by the stop. On the
                        // SIGINT path the rank goes straight to its drain.
                        if !shutdown::requested() {
                            if let Err(sync) = self.sync_serving_stream() {
                                serve_err!(
                                    "[  warn  ] admission abort could not drain the serving \
                                     stream: {sync:#}"
                                );
                                self.context_dead = true;
                            }
                        }
                        lives.append(&mut joining);
                        let dead = self.context_dead;
                        self.abandon_wave_and_clear(
                            &mut lives,
                            deferred.take().chain(page_wait.drain(..)),
                            std::mem::take(&mut held).into_iter().collect(),
                            &e,
                            dead,
                            true,
                        );
                        return Err(BatchFailure::Wave(e));
                    }
                }
                // The boundary's decision is spent. Prepare the next pending
                // join while this step runs; the next boundary's board still
                // decides whether the proposal is admitted.
                self.pre_admit_next_join(
                    &mut held,
                    &mut lives,
                    &mut joining,
                    boundary_step,
                    ctx.admission,
                );
            } else if !self.deterministic {
                // A round queued behind the running one admits nothing at this
                // boundary ([`Self::queued_round_holds_joins`]): the waiting
                // request closes the queue for this step and is admitted at
                // the next boundary, with nothing on the stream.
                let behind_queue = self.queued_round_holds_joins(lives.len())
                    && free_slot_for_lanes(&lives, self.max_batch).is_some();
                self.admission_join_active =
                    behind_queue && !(held.is_empty() && page_wait.is_empty());
                loop {
                    if behind_queue {
                        break;
                    }
                    let Some(slot) = free_slot_for_lanes(&lives, self.max_batch) else {
                        break;
                    };
                    // A parked row is retried before a newer queue job: it has been
                    // waiting for pages longer and its arrival order precedes them.
                    let mut queued_at: Option<std::time::Instant> = None;
                    let row = if let Some(row) = page_wait.pop_front() {
                        row
                    } else if let Some(job) = held.pop_front() {
                        // Consuming the job hands its pending slot back now.
                        // `admit_one` and the malformed path can both return, and
                        // neither may leak the slot (BLOCKER-A1).
                        let Job {
                            stream,
                            request,
                            enqueued_at,
                            wave: _,
                            wave_checked: _,
                            permit,
                        } = job;
                        drop(permit);
                        let Some((method, path, body, headers)) = request else {
                            // The reader already answered the malformed request;
                            // this dispatch slot only accounts for it once.
                            self.metrics.errors += 1;
                            continue;
                        };
                        queued_at = Some(enqueued_at);
                        (stream, method, path, body, headers)
                    } else {
                        break;
                    };
                    let (stream, method, path, body, headers) = row;
                    // Admission work runs at the boundary, between two world
                    // rounds; the round trace charges it to the gap it opens.
                    let admit_began = std::time::Instant::now();
                    match self.admit_one(
                        stream,
                        &method,
                        &path,
                        &body,
                        &headers,
                        slot,
                        &mut lives,
                        // A mid-wave row was not in the wave's admission plan;
                        // a world takes the miss path so no rank restores a
                        // prefix another does not have.
                        crate::rank_group::installed().is_none(),
                        queued_at,
                    ) {
                        Err(e) => {
                            // No admission today returns `Err`, but an abandoned
                            // wave must still give its leases back and answer every
                            // row behind the failed one if one does. A prefetch from
                            // the previous decode step may still own these pages,
                            // so drain it and the stream before the release.
                            self.fence_all_inflight();
                            if !shutdown::requested() {
                                if let Err(sync) = self.sync_serving_stream() {
                                    serve_err!(
                                        "[  warn  ] admission abort could not drain the serving \
                                         stream: {sync:#}"
                                    );
                                    self.context_dead = true;
                                }
                            }
                            let dead = self.context_dead;
                            self.abandon_wave_and_clear(
                                &mut lives,
                                deferred.take().chain(page_wait.drain(..)),
                                std::mem::take(&mut held).into_iter().collect(),
                                &e,
                                dead,
                                true,
                            );
                            return Err(BatchFailure::Wave(e));
                        }
                        Ok(Some(BatchAdmission::Lane(mut lane))) => {
                            if let Err(e) = self.stage_batch(std::slice::from_mut(&mut lane)) {
                                self.prefix_abandon(
                                    lane.prefix_ticket,
                                    lane.resume.prefix_slot,
                                    lane.resume.snapshot_slot,
                                );
                                note_streaming_lane_failure_to(
                                    &mut lane,
                                    &mut self.metrics,
                                    &e,
                                    &mut self.context_dead,
                                );
                                if first_error.is_none() {
                                    first_error = Some(e);
                                }
                                continue;
                            }
                            start_batch_streams(
                                std::slice::from_mut(&mut lane),
                                self.sse_keepalive,
                            );
                            // The joiner shares the running wave; price its
                            // admission against that cohort, not against one.
                            // The joiner's own prefill is one lane wide; the
                            // old `.max(1) + 1` counted an empty world as two
                            // lanes and forced every lone admission dense
                            // .
                            let cohort = lives.len() + 1;
                            if let Err(e) = self.prepare_live(&mut lane, cohort) {
                                // A failure on the refused state's suffix is
                                // not this rank's answer: a fact-holding lane
                                // is adopted and the boundary plan applies
                                // it. Dropping it here would take the fact
                                // with it.
                                self.settle_mid_wave_prepare_error(
                                    lane,
                                    e,
                                    &mut lives,
                                    &mut first_error,
                                );
                                continue;
                            }
                            admitted_here += 1;
                            self.note_gap_admit(
                                lane.slot,
                                crate::serve::round_trace::micros(
                                    admit_began,
                                    std::time::Instant::now(),
                                ),
                            );
                            let at = queued_at.unwrap_or_else(std::time::Instant::now);
                            oldest_admitted = Some(oldest_admitted.map_or(at, |old| old.min(at)));
                            if std::env::var("EMBER_TRACE_BATCH").is_ok() {
                                serve_out!(
                                    "[ batch ] continuous admit slot {slot} prompt {} budget {} \
                                 state={} snapshot={}",
                                    lane.ids.len(),
                                    lane.budget,
                                    lane.state_slot,
                                    lane.resume.snapshot_slot
                                );
                            }
                            self.settle_mid_wave_lane(lane, &mut lives, &mut first_error);
                        }
                        Ok(Some(BatchAdmission::Deferred(job))) => deferred.push(job),
                        Ok(Some(BatchAdmission::Wait(row))) => {
                            // No contiguous window beside the live lanes. Keep it at
                            // the front of the retry queue and let the current wave
                            // decode; a finishing lane returns its pages.
                            page_wait.push_front(row);
                            break;
                        }
                        Ok(None) => {}
                    }
                }
            }
            // Lease the next page of every live pooled lane before the plan
            // decides the step. A rank that cannot fund a lane reports it; the
            // plan ends that lane on every rank at this boundary, so no rank
            // removes a lane its peers still launch.
            let pool_exhausted = self.grow_planned_stretch_pages(&mut lives, joining.len());
            // The plan retires lanes one rank no longer holds and installs the
            // leader's timing table. Retirement runs every boundary, prefetch
            // in flight or not: this step's launches already exclude the lane,
            // and `finish_lane` fences the previous plan's successor before the
            // lane's pages are returned.
            let step_plan = match self.submit_step_plan(
                &lives,
                &joining,
                boundary_step,
                !joining.is_empty(),
                &pool_exhausted,
            ) {
                Ok(plan) => plan,
                Err(e) => {
                    self.fence_all_inflight();
                    if !shutdown::requested() {
                        if let Err(sync) = self.sync_serving_stream() {
                            serve_err!(
                                "[  warn  ] plan abort could not drain the serving stream: \
                                 {sync:#}"
                            );
                            self.context_dead = true;
                        }
                    }
                    lives.append(&mut joining);
                    let dead = self.context_dead;
                    self.abandon_wave_and_clear(
                        &mut lives,
                        deferred.take().chain(page_wait.drain(..)),
                        std::mem::take(&mut held).into_iter().collect(),
                        &e,
                        dead,
                        true,
                    );
                    return Err(BatchFailure::Wave(e));
                }
            };
            // The next iteration's deferred drain is gated on *this* plan's
            // world-wide idle bit: every rank reported no live lane, so a
            // parked single-path row can own the device at the next boundary
            // without racing a live lease. Set it before any retirement or
            // `continue`, so every exit path carries the published decision.
            world_idle_before = step_plan.world_idle;
            // The step plan's checkpoint decision applies to every lane this
            // rank holds before any lane is retired or finalized, and the
            // refusals it carries are consumed here.
            self.apply_planned_refusals(&step_plan, &mut lives, &mut joining);
            self.retire_planned_lanes(&mut lives, &mut first_error, &step_plan);
            let mut planned_joining = std::mem::take(&mut joining);
            self.retire_planned_lanes(&mut planned_joining, &mut first_error, &step_plan);
            joining = planned_joining;
            // The plan has had its chance to retire a lane one rank read a
            // refused state-transfer row on. A lane whose prefill already
            // produced its last token is answered now: every rank either kept
            // it (the same success) or retired it (the same typed world
            // refusal). Finishing it before the plan answered this socket
            // while the peers answered the retirement.
            let mut keep = Vec::with_capacity(lives.len());
            for lane in std::mem::take(&mut lives) {
                if lane.done {
                    // A lane whose fact was not in this plan (or arrived
                    // after it) stays live for the next one.
                    if let Some(held) = self.finish_lane(lane, &mut first_error) {
                        keep.push(held);
                    }
                } else {
                    keep.push(lane);
                }
            }
            lives = keep;
            if !stale_resync {
                boundary_step = boundary_step.saturating_add(1);
            }
            // Every admitted joiner advances within one modeled stall
            // budget. If no lane is decoding, the drained fast path runs
            // every stored ladder whole, exactly as a wave would.
            let mut prefill_deferred = false;
            if ctx.is_some() {
                let prefill_before = self.prefill_launches;
                if let Err(e) = self.prefill_joiner_turns(
                    &mut joining,
                    &mut lives,
                    &step_plan,
                    &mut first_error,
                ) {
                    self.fence_all_inflight();
                    if !shutdown::requested() {
                        if let Err(sync) = self.sync_serving_stream() {
                            serve_err!(
                                "[  warn  ] prefill abort could not drain the serving stream: \
                                 {sync:#}"
                            );
                            self.context_dead = true;
                        }
                    }
                    lives.append(&mut joining);
                    let dead = self.context_dead;
                    self.abandon_wave_and_clear(
                        &mut lives,
                        deferred.take().chain(page_wait.drain(..)),
                        std::mem::take(&mut held).into_iter().collect(),
                        &e,
                        dead,
                        true,
                    );
                    return Err(BatchFailure::Wave(e));
                }
                // A planned turn list the prefetch guard deferred launched no
                // rung, so this boundary must keep the pre-change one-step
                // sequence: the share is priced on the rung, and no rung ran.
                let planned = step_plan
                    .work
                    .as_ref()
                    .is_some_and(|work| !work.prefill.is_empty());
                prefill_deferred = planned && self.prefill_launches == prefill_before;
            }
            trace_continuous_cohort(
                lives.len(),
                admitted_here,
                queued_before,
                oldest_admitted,
                std::time::Instant::now(),
            );

            // A world's wave ends only when every rank reports no lane. A rank
            // that already drained (or lost its only lane) keeps posting empty
            // reports until this boundary, so its peers never wait out the
            // board timeout for a rank that silently left the wave. The reports
            // still matter while it waits: a peer's lane missing from this
            // rank's set is the retirement the plan applies there.
            //
            // The promised join is tested by `finish_wave`, not by a separate
            // read: the withdrawal of this rank's live count and the join list
            // are one critical section. A join the front classified before
            // this point keeps this rank in the loop for the next boundary
            // (only a boundary can adopt it); one classified after it sees
            // zero live lanes and is the next initial wave. A stale `set_live`
            // from the top of this iteration therefore cannot strand
            // `leave_wave`.
            if wave_is_idle(
                self.world,
                lives.is_empty()
                    && joining.is_empty()
                    && held.is_empty()
                    && page_wait.is_empty()
                    && self.prepared_joins.is_empty(),
                step_plan.world_idle,
            ) {
                if ctx.is_none_or(|ctx| ctx.admission.finish_wave(ctx.rank)) {
                    break;
                }
                continue;
            }

            if lives.is_empty() {
                // No active work and no queued job this boundary: return to the
                // outer admission loop. Deferred non-batch work is handled below.
                // A parked row is not "no work": with no live lane its window
                // fits at page 0, so the loop above admits it before this check.
                if let Some(ctx) = ctx {
                    if !joining.is_empty() {
                        // A joining lane is still prefilling. Its next chunk is
                        // the work of the next boundary; there is no decode set
                        // to launch yet.
                        continue;
                    }
                    if !self.prepared_joins.is_empty() {
                        // A proposal is still waiting for the board to name it.
                        // The next boundary is where that decision is made.
                        continue;
                    }
                    // The wave ends on **one** decision: the step plan's
                    // `world_idle` (every rank reported no lane). This rank's
                    // empty `lives` is only its own view. Leaving here while a
                    // peer still holds a lane started wave N+1 on one rank and
                    // consumed the plan key the peers still needed: the peer
                    // group waited out the 30 s plan timeout and the continuous
                    // front stopped (acceptance replay, wave 32).
                    //
                    // A promised join is the other reason to stay: the
                    // withdrawal and the join test are atomic in
                    // `finish_wave`, so a join the front classifies afterwards
                    // is the next initial wave, not a cohort this rank can no
                    // longer adopt.
                    let may_leave = ctx.admission.finish_wave(ctx.rank);
                    if !may_leave || !step_plan.world_idle {
                        continue;
                    }
                    // Every rank is empty and no join is promised: hand queued
                    // tagged jobs back so every rank leaves together and the
                    // outer loop can form the next initial wave. A canceled
                    // lane is never admitted and its client is gone.
                    while let Some(job) = held.pop_front() {
                        let canceled = job.wave.is_some_and(|tag| {
                            ctx.admission
                                .is_canceled(crate::continuous::LaneKey::new(tag.id, tag.lane))
                        });
                        if canceled {
                            drop(job.stream);
                        } else {
                            queue.push(job.enqueued_at, job);
                        }
                    }
                    break;
                }
                if self.world {
                    // A peer still holds a lane: keep the plan cadence.
                    continue;
                }
                if drain_empty_wave(self.deterministic, &mut held, page_wait.is_empty(), queue) {
                    break;
                }
                continue;
            }
            // Growth is planned at the boundary: `grow_planned_decode_pages`
            // (below, before `submit_step_plan`) leases the pages the step needs
            // while `self.cached` is still live, so its idle-prefix eviction is
            // real and the set of lanes to end is a world decision. The decode
            // hook after the take remains for the single-request paths, which
            // have no step plan, and is a no-op for planned lanes.
            // A decode-step failure abandons the wave. `decode_or_abandon`
            // owns that seam: release every lane still live, answer its client
            // and every row still waiting, or the pinned prefix and reserved
            // snapshot row outlive the failure and the next request answers
            // `page_lease_busy` or `snapshot_capacity` until restart. The
            // cleanup fields are moved out and restored so the decode closure
            // can borrow `self` without aliasing them.
            if ctx.is_some() {
                self.metrics.step_stall_us.observe(
                    boundary_started.elapsed().as_micros() as f64,
                    &STEP_STALL_BUCKETS_US,
                );
                self.metrics.step_prefill_turns.observe(
                    self.prefill_launches
                        .saturating_sub(boundary_prefill_before) as f64,
                    &STEP_PREFILL_TURN_BUCKETS,
                );
            }
            // The boundary's join rungs are followed by the decoding lanes'
            // share of steps before the next boundary. Unset, a boundary that
            // planned no rung, a planned turn list the prefetch guard deferred
            // (`prefill_deferred`), or a plan whose only decoding lane is
            // speculative (its round graph is the leader-only width
            // controller's, so a stretch step could not be world-planned) is
            // exactly one step: the pre-change sequence. A drained plan carries
            // no live lane, so the empty branch above has already continued.
            // The plan's count is a world value; the page guard below can only
            // shorten it, on the rank whose unfunded lane would otherwise grow
            // a page.
            let decode_steps = boundary_decode_steps(step_plan.work.as_ref(), prefill_deferred);
            // The single-lane speculative round prepares the *next* boundary
            // while this one runs. That is only the next boundary when this
            // boundary runs exactly one decode step, no joiner is being
            // adopted, and the step counter actually advanced; otherwise the
            // round keeps today's post-sync board order.
            self.spec_next_step = None;
            self.spec_next_pool.clear();
            if decode_steps == 1
                && !stale_resync
                && joining.is_empty()
                && !self.admission_join_active
            {
                self.spec_next_step = Some(boundary_step);
                self.spec_next_pool = pool_exhausted.clone();
            }
            let settled_sentinel = self.stretch_settled_sentinel(decode_steps);
            for step in 0..decode_steps {
                if step > 0
                    && (lives.is_empty()
                        || shutdown::requested()
                        || !self.stretch_step_funded(&lives, settled_sentinel))
                {
                    // The boundary funded the stretch's pages; a joiner adopted
                    // after that funding needs a page here. Page growth is a
                    // world-planned decision at the next boundary, never the
                    // rank-local `grow_decode_pages` seam.
                    break;
                }
                let context_dead = self.context_dead;
                let mut cached = std::mem::take(&mut self.cached);
                let mut reserved_snapshots = std::mem::take(&mut self.reserved_snapshots);
                let mut prefix_hook = std::mem::take(&mut self.prefix_hook);
                let mut metrics = std::mem::take(&mut self.metrics);
                // `decode_step` is a closure over `self`, so the abort's grant list
                // travels by value like the fields above; the take allocates
                // nothing and the restore follows the call.
                let cors_origins = std::mem::take(&mut self.cors_origins);
                let decoded = decode_or_abandon(
                    |lives| self.decode_step_and_fence(lives, trace_step),
                    &mut lives,
                    &mut joining,
                    &mut deferred,
                    &mut held,
                    &mut cached,
                    &mut reserved_snapshots,
                    &mut prefix_hook,
                    &mut metrics,
                    context_dead,
                    &cors_origins,
                );
                self.cors_origins = cors_origins;
                self.cached = cached;
                self.reserved_snapshots = reserved_snapshots;
                self.prefix_hook = prefix_hook;
                // `decode_step` runs with `self.metrics` moved out (the take above),
                // so every observation the step makes lands on the temporary. Merge
                // the fields a step can write before restoring the persistent
                // instance, or `/metrics` silently loses them:
                //
                // * `offline_completions` — a mid-stream cancel counted by
                //   `cancel_gone_lane`; a batch-lane disconnect must be visible at
                //   `/metrics`, not only in the offline-completion log line.
                // * `decode_lanes` — G0's `ember_decode_lanes`, one sample per
                //   successful dense step from `observe_dense_step`. Without this
                //   merge the histogram reads 0 on the wave path, because the
                //   driver always runs a step with the metrics moved out.
                // * the three sampled step-timeline histograms and their gauge.
                //
                // Anything else a step starts writing must be merged here too.
                merge_step_metrics(&mut metrics, &self.metrics);
                self.metrics = metrics;
                let done = match decoded {
                    Ok(done) => done,
                    Err(error) => {
                        // `abandon_wave` already returned every lane's pin and
                        // reservation; the lanes are still here, so clear the
                        // device bytes they owned before they drop.
                        for prepared in std::mem::take(&mut self.prepared_joins) {
                            self.retire_prepared_join(prepared, &format!("{error:#}"));
                        }
                        self.clear_abandoned_lanes(&mut lives);
                        return Err(BatchFailure::Wave(error));
                    }
                };
                trace_step += 1;
                for lane in done {
                    if let Some(held) = self.finish_done_lane(lane, &mut first_error) {
                        lives.push(held);
                    }
                }
            }
        }
        // A prepared join the wave never named cannot outlive it: its client
        // is answered with the wave's typed end rather than left connected.
        for prepared in std::mem::take(&mut self.prepared_joins) {
            self.retire_prepared_join(prepared, "the continuous wave ended");
        }
        // Non-completions and image requests cannot share a batched decode. They
        // run on the single path once the active lanes have drained.
        self.run_deferred(&mut deferred, &mut first_error);
        // Deterministic mode never admits into a running wave: the no-live-lane
        // branch above requeues held jobs (with their original arrival stamp)
        // before breaking, and the outer dispatch forms the next wave. This
        // assertion pins that no page-parked row can exist on that path.
        if self.deterministic {
            debug_assert!(
                page_wait.is_empty(),
                "deterministic mode forces --admission wave, so nothing can be page-waiting"
            );
        }
        let decode_us = decode_start.elapsed().as_micros() as u64;
        if std::env::var("EMBER_PROFILE_PREFILL").is_ok() {
            serve_out!(
                "[ batchprof ] admit_us={admit_us} stage_us={stage_us} prepare_us={prepare_us} \
                 decode_us={decode_us} total_us={}",
                batch_start.elapsed().as_micros()
            );
        }
        match first_error {
            Some(e) => Err(BatchFailure::Lane(e)),
            None => Ok(()),
        }
    }
}
