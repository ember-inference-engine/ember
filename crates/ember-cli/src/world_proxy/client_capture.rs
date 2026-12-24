//! Public-wire request and reply records for the world front.
//!
//! A `--gpus` boot serves every real client through the world front. The rank
//! loopback copy is not client traffic, so this module records the bytes that
//! crossed the public socket exactly once: the request body at admission and
//! the reply bytes the client actually received, including a partial prefix
//! when a write failed or the stream never committed.
//!
//! The wire bytes are the record. They contain the model, stop reason, tool
//! calls and every streamed frame already, so this module never re-parses or
//! reserializes them. The join key is the front-assigned canonical stamp the
//! ranks render from, not a value guessed out of a reply body. Only an explicit
//! transport verdict supplies `end`/`complete`; a substring of model output
//! never classifies a request.

use super::Request;
use crate::serve::journal::wire::{
    push_bool, push_envelope_head, push_headers_pairs, push_json_str, push_opt_json_str,
    push_opt_u16, push_payload_pair, push_u64,
};
use crate::serve::journal::{
    response_status, wire_is_encoded, Journal, JournalWriter, Row, SCHEMA,
};
#[cfg(test)]
use serde::Serialize;
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// The bytes a public client connection has received, and whether a write
/// failed. Disabled captures cost one bool branch per write and allocate
/// nothing.
#[derive(Debug, Default)]
pub(super) struct WireBytes {
    enabled: bool,
    bytes: Vec<u8>,
    failed: bool,
}

impl WireBytes {
    pub(super) fn new(enabled: bool) -> Self {
        Self {
            enabled,
            bytes: Vec::new(),
            failed: false,
        }
    }

    /// Account for the bytes the socket accepted. `n` is the return of the
    /// underlying `write`, so a partial write keeps exactly the prefix that
    /// reached the kernel.
    pub(super) fn written(&mut self, buf: &[u8], n: usize) {
        if self.enabled && n > 0 {
            self.bytes.extend_from_slice(&buf[..n]);
        }
    }

    pub(super) fn failed(&mut self) {
        if self.enabled {
            self.failed = true;
        }
    }

    pub(super) fn take(&mut self) -> (Vec<u8>, bool) {
        let bytes = std::mem::take(&mut self.bytes);
        let failed = std::mem::replace(&mut self.failed, false);
        (bytes, failed)
    }
}

pub(super) struct PublicBody {
    pub(super) headers: Vec<(String, String)>,
    pub(super) bytes: Vec<u8>,
    pub(super) stream: bool,
}

/// The public request's identity, original representation if rewritten,
/// and terminal verdict.
pub(super) struct IncomingCapture {
    pub(super) journal: Arc<Journal>,
    pub(super) capture_id: String,
    /// The boot's auth verdict for this request at the public wire. Body text
    /// is kept only when this is true; an empty/503/mis-auth request never
    /// persists its prompt.
    pub(super) authenticated: bool,
    /// The front stamp exactly as `stamped_requests` wrote it on the rank
    /// copies. Set before any response byte can exist, so a client cut with
    /// zero frames still joins its rank summary.
    pub(super) stamp: Option<String>,
    /// The route's canonical wire id: `cmpl-ember-<token>` for completions,
    /// `msg-…` for Messages, `resp-…` for Responses, `chatcmpl-…` otherwise.
    pub(super) request_id: Option<String>,
    /// The batch-lane id every rank's `ChunkMeta` mints from the same stamp.
    /// Chat and single-path completions use `request_id`; a Messages or
    /// Responses batch lane's rank summary carries this one.
    pub(super) lane_id: Option<String>,
    pub(super) rewritten: Option<PublicBody>,
    path_for_prefix: String,
    /// The public transport's own terminal verdict. `None` means the dispatch
    /// never reached a terminal branch.
    pub(super) end: Option<&'static str>,
    pub(super) complete: bool,
}

impl IncomingCapture {
    pub(super) fn new(journal: Arc<Journal>, authenticated: bool, path: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let seq = NEXT.fetch_add(1, Ordering::Relaxed);
        Self {
            journal,
            capture_id: format!("wire-{:x}-{seq:016x}", std::process::id()),
            authenticated,
            stamp: None,
            request_id: None,
            lane_id: None,
            rewritten: None,
            path_for_prefix: path.split('?').next().unwrap_or(path).to_string(),
            end: None,
            complete: false,
        }
    }

    /// The canonical identity the ranks render from. The stamp is
    /// `<unix-seconds-hex>.<token-hex>`; every lane's completion id is
    /// `chatcmpl-ember-<token>` regardless of the protocol envelope.
    pub(super) fn set_stamp(&mut self, stamp: Option<&str>) {
        let Some(stamp) = stamp else {
            return;
        };
        self.stamp = Some(stamp.to_string());
        if let Some((_, token)) = stamp.split_once('.') {
            let prefix = prefix_for_path(&self.path_for_prefix);
            self.request_id = Some(format!("{prefix}-ember-{token}"));
            self.lane_id = Some(format!("chatcmpl-ember-{token}"));
        }
    }

    /// Keep the first public representation even if decoding is followed by
    /// an Ollama buffering rewrite. Its headers describe its original bytes.
    pub(super) fn note_rewrite(&mut self, request: &mut Request, replacement: Request) {
        let old = std::mem::replace(request, replacement);
        self.rewritten.get_or_insert(PublicBody {
            headers: old.headers,
            bytes: old.body,
            stream: old.stream,
        });
    }

    /// Record the transport's terminal answer. The first explicit verdict wins;
    /// a failed client write is always `client_gone` and clears completion.
    pub(super) fn mark(&mut self, end: &'static str, complete: bool) {
        if let Some(current) = self.end {
            if current == "client_gone" {
                return;
            }
        }
        self.end = Some(end);
        self.complete = complete;
    }

    pub(super) fn client_gone(&mut self) {
        self.end = Some("client_gone");
        self.complete = false;
    }
}

/// Mark one incoming lane's terminal verdict before it leaves the dispatcher.
pub(super) fn mark(incoming: &mut super::admission::Incoming, end: &'static str, complete: bool) {
    if let Some(capture) = incoming.capture.as_mut() {
        capture.mark(end, complete);
    }
}

/// Mark a client write failure: the front knows the socket refused the bytes.
pub(super) fn client_gone(incoming: &mut super::admission::Incoming) {
    if let Some(capture) = incoming.capture.as_mut() {
        capture.client_gone();
    }
}

/// The rank's own auth verdict, computed at the public wire from the same
/// `ApiKeys` the ranks use. `false` when the world never installed its keys:
/// the front then fails closed and records no prompt.
pub(super) fn authenticated(world: &super::RankWorld, request: &Request) -> bool {
    let Some(keys) = world.request_auth() else {
        return false;
    };
    let Some(keys) = keys else {
        return true;
    };
    let protocol = crate::protocols::WireProtocol::from_path(&request.path);
    // The rank's own split: the two OpenAI completion routes take a bearer
    // token; Messages, Responses and the Ollama routes go through
    // `protocols::authorize` (x-api-key or bearer, route-specific).
    let canonical =
        crate::serve::canonical_route(request.path.split('?').next().unwrap_or(&request.path));
    // Match both rank auth readers: the first occurrence wins, even if a
    // later field contains a different credential.
    let first = |name: &str| {
        request
            .headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    };
    if matches!(canonical, "/v1/chat/completions" | "/v1/completions") {
        let presented =
            first("authorization").and_then(|v| v.strip_prefix("Bearer ").map(str::trim));
        presented.and_then(|token| keys.check(token)).is_some()
    } else {
        crate::protocols::authorize(
            protocol,
            Some(&keys),
            first("authorization"),
            first("x-api-key"),
        )
        .is_ok()
    }
}

/// The replay-relevant client headers. Authorization, cookies and arbitrary
/// client metadata are deliberately absent.
const SAFE_HEADERS: [&str; 10] = [
    "content-type",
    "accept",
    "user-agent",
    "x-agent-replay-session",
    "x-session-id",
    "x-deepseek-harness-session-id",
    "x-request-id",
    "anthropic-version",
    "anthropic-beta",
    "content-encoding",
];

#[cfg(test)]
#[derive(Serialize)]
struct BodyEvent<'a> {
    plane: &'static str,
    request_id: &'a str,
    lane_id: Option<&'a str>,
    capture_id: &'a str,
    stamp: Option<&'a str>,
    x_request_id: Option<&'a str>,
    api: &'static str,
    method: String,
    path: String,
    session: Option<String>,
    stream: bool,
    body_bytes: u64,
    headers: Vec<(String, String)>,
    body: Option<String>,
    body_base64: Option<String>,
}

#[cfg(test)]
#[derive(Serialize)]
struct ReplyEvent {
    plane: &'static str,
    request_id: String,
    lane_id: Option<String>,
    capture_id: String,
    stamp: Option<String>,
    x_request_id: Option<String>,
    api: &'static str,
    status: Option<u16>,
    end: &'static str,
    started: bool,
    complete: bool,
    wire_bytes: u64,
    /// Exact bytes the client received. Every complete HTTP response is valid
    /// UTF-8; a partial response cut inside a multi-byte sequence is kept as
    /// base64 rather than lossily decoded.
    wire: Option<String>,
    wire_base64: Option<String>,
}

/// The request-side fields, present only when the front authenticated this
/// turn. The writer builds the body event from them; the producer does not
/// clone method/path/session/headers for an unauthenticated refusal.
struct BodyRecord {
    method: String,
    path: String,
    session: Option<String>,
    stream: bool,
    headers: Vec<(String, String)>,
    encoded_body: bool,
    body: Option<Vec<u8>>,
}

/// One public turn's body and reply as one writer-side row. The writer
/// destructures it, parses the status from the same wire payload, and builds
/// the schema events. The 401/403 body suppression and every UTF-8/base64
/// decision therefore happen off the serving thread.
struct Record {
    ts_us: u64,
    request_id: String,
    lane_id: Option<String>,
    capture_id: String,
    stamp: Option<String>,
    x_request_id: Option<String>,
    api: &'static str,
    body: Option<BodyRecord>,
    end: &'static str,
    complete: bool,
    wire: Vec<u8>,
}

impl Row for Record {
    fn ts_us(&self) -> u64 {
        self.ts_us
    }

    fn write(self: Box<Self>, out: &mut JournalWriter) -> io::Result<()> {
        let Self {
            ts_us,
            request_id,
            lane_id,
            capture_id,
            stamp,
            x_request_id,
            api,
            body,
            end,
            complete,
            wire,
        } = *self;
        let wire_bytes = wire.len() as u64;
        let status = response_status(&wire);
        let wire_encoded = wire_is_encoded(&wire);
        if let Some(body) = body {
            if status != Some(401) && status != Some(403) {
                let BodyRecord {
                    method,
                    path,
                    session,
                    stream,
                    headers,
                    encoded_body,
                    body,
                } = body;
                let body_bytes = body.as_ref().map_or(0, |bytes| bytes.len()) as u64;
                out.write_line_with(|buf| {
                    push_envelope_head(buf, SCHEMA, ts_us, "body");
                    buf.extend_from_slice(b"{\"plane\":\"public\",\"request_id\":");
                    push_json_str(buf, &request_id);
                    buf.extend_from_slice(b",\"lane_id\":");
                    push_opt_json_str(buf, lane_id.as_deref());
                    buf.extend_from_slice(b",\"capture_id\":");
                    push_json_str(buf, &capture_id);
                    buf.extend_from_slice(b",\"stamp\":");
                    push_opt_json_str(buf, stamp.as_deref());
                    buf.extend_from_slice(b",\"x_request_id\":");
                    push_opt_json_str(buf, x_request_id.as_deref());
                    buf.extend_from_slice(b",\"api\":");
                    push_json_str(buf, api);
                    buf.extend_from_slice(b",\"method\":");
                    push_json_str(buf, &method);
                    buf.extend_from_slice(b",\"path\":");
                    push_json_str(buf, &path);
                    buf.extend_from_slice(b",\"session\":");
                    push_opt_json_str(buf, session.as_deref());
                    buf.extend_from_slice(b",\"stream\":");
                    push_bool(buf, stream);
                    buf.extend_from_slice(b",\"body_bytes\":");
                    push_u64(buf, body_bytes);
                    buf.extend_from_slice(b",\"headers\":");
                    push_headers_pairs(buf, &headers);
                    push_payload_pair(
                        buf,
                        b",\"body\":",
                        b",\"body_base64\":",
                        body.as_deref(),
                        encoded_body,
                    );
                    buf.extend_from_slice(b"}}");
                    Ok(())
                })?;
            }
        }
        out.write_line_with(|buf| {
            push_envelope_head(buf, SCHEMA, ts_us, "reply");
            buf.extend_from_slice(b"{\"plane\":\"public\",\"request_id\":");
            push_json_str(buf, &request_id);
            buf.extend_from_slice(b",\"lane_id\":");
            push_opt_json_str(buf, lane_id.as_deref());
            buf.extend_from_slice(b",\"capture_id\":");
            push_json_str(buf, &capture_id);
            buf.extend_from_slice(b",\"stamp\":");
            push_opt_json_str(buf, stamp.as_deref());
            buf.extend_from_slice(b",\"x_request_id\":");
            push_opt_json_str(buf, x_request_id.as_deref());
            buf.extend_from_slice(b",\"api\":");
            push_json_str(buf, api);
            buf.extend_from_slice(b",\"status\":");
            push_opt_u16(buf, status);
            buf.extend_from_slice(b",\"end\":");
            push_json_str(buf, end);
            buf.extend_from_slice(b",\"started\":");
            push_bool(buf, status.is_some());
            buf.extend_from_slice(b",\"complete\":");
            push_bool(buf, complete);
            buf.extend_from_slice(b",\"wire_bytes\":");
            push_u64(buf, wire_bytes);
            push_payload_pair(
                buf,
                b",\"wire\":",
                b",\"wire_base64\":",
                Some(&wire),
                wire_encoded,
            );
            buf.extend_from_slice(b"}}");
            Ok(())
        })
    }
}

/// Finish one public request and write its body and reply events.
///
/// Both events share `request_id`, the completion id the rank rendered from
/// the front stamp. When the stamp was never assigned (a request answered
/// before dispatch), the transport-local `capture_id` is the only id; it is
/// never a client-supplied value.
pub(super) fn finish(
    journal: &Journal,
    capture_id: &str,
    request: &mut Request,
    original: Option<PublicBody>,
    request_id: Option<&str>,
    lane_id: Option<&str>,
    stamp: Option<&str>,
    authenticated: bool,
    end: &'static str,
    complete: bool,
    captured: (Vec<u8>, bool),
) {
    let (bytes, failed) = captured;
    let end = if failed { "client_gone" } else { end };
    let complete = complete && !failed;
    if let Some(original) = original {
        request.headers = original.headers;
        request.body = original.bytes;
        request.stream = original.stream;
    }
    let stream = request.stream;
    let body = (!request.body.is_empty()).then(|| std::mem::take(&mut request.body));
    let x_request_id = header_value(&request.headers, "x-request-id").map(str::to_owned);
    let api = crate::serve_log::api_name(&request.path);
    let request_id = request_id
        .map(str::to_owned)
        .unwrap_or_else(|| capture_id.to_string());
    // Auth is the rank's decision, checked at the public wire against the same
    // keys. A request the front did not authenticate never records its body.
    // The rank's explicit 401/403 verdict is withheld from the body line by the
    // writer, which reads it from the same wire bytes; no prompt is scanned on
    // this thread.
    let body = authenticated.then(|| {
        let encoded_body = request.content_coding().is_some();
        let session = header_value(&request.headers, "x-agent-replay-session")
            .or_else(|| header_value(&request.headers, "x-session-id"))
            .or_else(|| header_value(&request.headers, "x-deepseek-harness-session-id"))
            .map(str::to_owned);
        let safe_headers = request
            .headers
            .drain(..)
            .filter_map(|(mut name, value)| {
                name.make_ascii_lowercase();
                SAFE_HEADERS
                    .contains(&name.as_str())
                    .then_some((name, value))
            })
            .collect::<Vec<_>>();
        let path = match request.path.split_once('?') {
            Some((path, _)) => path.to_owned(),
            None => std::mem::take(&mut request.path),
        };
        BodyRecord {
            method: std::mem::take(&mut request.method),
            path,
            session,
            stream,
            headers: safe_headers,
            encoded_body,
            body,
        }
    });
    journal.submit_row(Box::new(Record {
        ts_us: journal.submission_time_us(),
        request_id,
        lane_id: lane_id.map(str::to_owned),
        capture_id: capture_id.to_string(),
        stamp: stamp.map(str::to_owned),
        x_request_id,
        api,
        body,
        end,
        complete,
        wire: bytes,
    }));
}

fn header_value<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .rev()
        .find(|(header, _)| header.eq_ignore_ascii_case(name))
        .map(|(_, value)| value.as_str())
}

fn prefix_for_path(path: &str) -> &'static str {
    let path = crate::serve::canonical_route(path.split('?').next().unwrap_or(path));
    match path {
        "/v1/completions" => "cmpl",
        "/v1/messages" => "msg",
        "/v1/responses" => "resp",
        "/v1/chat/completions" => "chatcmpl",
        _ => match path {
            "/api/generate" => "cmpl",
            "/api/chat" => "chatcmpl",
            _ => "req",
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::journal::{wire_fields, Journal};
    use std::path::PathBuf;

    struct Temp(PathBuf);
    impl Temp {
        fn new() -> Self {
            let dir = std::env::temp_dir().join(format!(
                "ember-wire-capture-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn request(body: serde_json::Value, headers: Vec<(&str, &str)>) -> Request {
        Request {
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            headers: headers
                .into_iter()
                .map(|(name, value)| (name.to_string(), value.to_string()))
                .collect(),
            body: serde_json::to_vec(&body).unwrap(),
            stream: body.get("stream").and_then(serde_json::Value::as_bool) == Some(true),
            body_affinity_hash: None,
            body_content_prefixes: None,
        }
    }

    fn events(temp: &Temp, journal: Journal) -> Vec<serde_json::Value> {
        drop(journal);
        let dir = temp.0.join("ember-request-records");
        std::fs::read_dir(dir)
            .unwrap()
            .flat_map(|entry| std::fs::read_to_string(entry.unwrap().path()))
            .flat_map(|text| {
                text.lines()
                    .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    #[test]
    fn a_complete_stream_keeps_the_exact_reply_and_never_the_authorization_header() {
        let temp = Temp::new();
        let journal = Journal::open_in(&temp.0).unwrap();
        let body = serde_json::json!({
            "model": "cell-alias",
            "messages": [{"role": "user", "content": "what is 2+2?"}],
            "tools": [{"type": "function", "function": {"name": "bash"}}],
            "stop": ["DONE"],
            "stream": true
        });
        let mut request = request(
            body,
            vec![
                ("Authorization", "Bearer super-secret-token"),
                ("X-Agent-Replay-Session", "cell-1/session-2"),
                ("x-request-id", "client-id-7"),
                ("anthropic-version", "2023-06-01"),
                ("X-ReQuEsT-Id", "last-id"),
                ("X-Sessiön-Id", "private-custom-value"),
            ],
        );
        let wire = concat!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n",
            "data: {\"id\":\"chatcmpl-ember-00112233\",\"model\":\"DeepSeek-V4.1\",",
            "\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call-1\",",
            "\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"cmd\\\":\\\"ls\\\"}\"}}]}}]}\n\n",
            "data: [DONE]\n\n"
        );
        finish(
            &journal,
            "wire-1",
            &mut request,
            None,
            Some("chatcmpl-ember-00112233"),
            Some("chatcmpl-ember-00112233"),
            Some("1a2b.00112233"),
            true,
            "complete",
            true,
            (wire.as_bytes().to_vec(), false),
        );
        let events = events(&temp, journal);
        let [body, reply] = events.as_slice() else {
            panic!("expected exactly one public body and reply");
        };
        assert_eq!(body["kind"], "body");
        assert_eq!(reply["kind"], "reply");
        assert!(body["ts_us"].is_u64());
        assert_eq!(body["ts_us"], reply["ts_us"]);
        for key in [
            "request_id",
            "lane_id",
            "capture_id",
            "stamp",
            "x_request_id",
        ] {
            assert_eq!(body["data"][key], reply["data"][key], "{key}");
        }
        assert_eq!(body["data"]["lane_id"], "chatcmpl-ember-00112233");
        assert_eq!(body["data"]["capture_id"], "wire-1");
        assert_eq!(body["data"]["request_id"], "chatcmpl-ember-00112233");
        assert_eq!(body["data"]["stamp"], "1a2b.00112233");
        assert_eq!(body["data"]["session"], "cell-1/session-2");
        assert_eq!(body["data"]["x_request_id"], "last-id");
        assert!(body["data"]["body"]
            .as_str()
            .unwrap()
            .contains("what is 2+2?"));
        assert_eq!(
            body["data"]["headers"],
            serde_json::json!([
                ["x-agent-replay-session", "cell-1/session-2"],
                ["x-request-id", "client-id-7"],
                ["anthropic-version", "2023-06-01"],
                ["x-request-id", "last-id"]
            ])
        );
        assert!(!events
            .iter()
            .any(|e| e.to_string().contains("private-custom-value")));
        assert!(!events
            .iter()
            .any(|e| e.to_string().contains("super-secret-token")));

        assert_eq!(reply["data"]["plane"], "public");
        assert_eq!(reply["data"]["status"], 200);
        assert_eq!(reply["data"]["request_id"], "chatcmpl-ember-00112233");
        assert_eq!(reply["data"]["wire"].as_str().unwrap(), wire);
    }

    #[test]
    fn an_unstarted_stream_journals_the_error_delivered_to_the_client() {
        use crate::world_proxy::admission::{ClientStream, Incoming};
        use crate::world_proxy::relay::{self, LaneRelay, StreamLane};
        use std::io::Read;
        use std::net::{TcpListener, TcpStream};

        for (aborted, code, status, end) in [
            (false, "rank_world_disagrees", 502, "world_disagrees"),
            (true, "rank_world_aborted", 503, "world_abort"),
        ] {
            let temp = Temp::new();
            let journal = Arc::new(Journal::open_in(&temp.0).unwrap());
            let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
            let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let request = request(serde_json::json!({"stream": true}), vec![]);
            let mut incoming = Incoming {
                stream: ClientStream::tcp(listener.accept().unwrap().0, true),
                capture: Some(IncomingCapture::new(
                    Arc::clone(&journal),
                    true,
                    &request.path,
                )),
                request,
                head_at: std::time::Instant::now(),
                _lane: crate::serve::drain::Lane::untracked(),
            };
            let mut lanes = [StreamLane {
                client: &mut incoming.stream,
                request: &incoming.request,
                capture: incoming.capture.as_mut(),
            }];
            let mut relays = [LaneRelay::failed(1, code.into())];
            if aborted {
                relay::publish_aborted_stream_error(&mut lanes, &mut relays, code, "rank error");
            } else {
                relay::publish_stream_error(&mut lanes, &mut relays, code, "rank error");
            }
            drop(incoming);

            let mut wire = String::new();
            client.read_to_string(&mut wire).unwrap();
            let events = events(&temp, Arc::into_inner(journal).unwrap());
            let reply = &events.iter().find(|e| e["kind"] == "reply").unwrap()["data"];
            assert_eq!(reply["wire"], wire);
            assert_eq!(reply["status"], status);
            assert_eq!(reply["end"], end);
            assert_eq!(reply["complete"], false);
        }
    }

    #[test]
    fn a_cut_keeps_the_published_prefix_byte_for_byte() {
        let temp = Temp::new();
        let journal = Journal::open_in(&temp.0).unwrap();
        let mut request = request(
            serde_json::json!({"messages": [{"role": "user", "content": "go"}], "stream": true}),
            Vec::new(),
        );
        let prefix = concat!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n",
            "data: {\"id\":\"chatcmpl-ember-ffeeddcc\",\"choices\":[{\"delta\":{\"content\":\"hel\"}}]}\n\n"
        );
        finish(
            &journal,
            "wire-2",
            &mut request,
            None,
            Some("chatcmpl-ember-ffeeddcc"),
            Some("chatcmpl-ember-ffeeddcc"),
            Some("1a2b.ffeeddcc"),
            true,
            "complete",
            true,
            (prefix.as_bytes().to_vec(), true),
        );
        let events = events(&temp, journal);
        let reply = events.iter().find(|e| e["kind"] == "reply").unwrap();
        assert_eq!(reply["data"]["end"], "client_gone");
        assert_eq!(reply["data"]["complete"], false);
        assert_eq!(reply["data"]["wire"].as_str().unwrap(), prefix);
        assert!(events.iter().find(|e| e["kind"] == "body").is_some());
    }

    #[test]
    fn an_unauthenticated_refusal_never_stores_its_body() {
        let temp = Temp::new();
        let journal = Journal::open_in(&temp.0).unwrap();
        let mut request = request(
            serde_json::json!({"model": "m", "messages": [{"role": "user", "content": "secret"}]}),
            Vec::new(),
        );
        let wire = "HTTP/1.1 401 Unauthorized\r\ncontent-type: application/json\r\n\r\n\
                    {\"error\":{\"code\":\"unauthorized\"}}";
        finish(
            &journal,
            "wire-3",
            &mut request,
            None,
            None,
            None,
            None,
            false,
            "unauthenticated",
            false,
            (wire.as_bytes().to_vec(), false),
        );
        let events = events(&temp, journal);
        assert!(events.iter().all(|e| e["kind"] != "body"), "{events:?}");
        let reply = events.iter().find(|e| e["kind"] == "reply").unwrap();
        assert_eq!(reply["data"]["end"], "unauthenticated");
        assert!(!events.iter().any(|e| e.to_string().contains("secret")));
    }

    #[test]
    fn coded_streams_keep_the_public_wire_across_rank_rewrites() {
        use base64::Engine;
        use flate2::{write::GzEncoder, Compression};
        use std::io::Write as _;

        let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        world.install_request_auth(None);
        for (path, live) in [("/v1/chat/completions", true), ("/api/chat", false)] {
            let temp = Temp::new();
            let journal = Arc::new(Journal::open_in(&temp.0).unwrap());
            let mut request = request(
                serde_json::json!({"messages": [{"role":"user","content":"x"}], "stream":true}),
                vec![
                    ("Content-Encoding", "gzip"),
                    ("Content-Encoding", "identity"),
                ],
            );
            let plain = request.body.clone();
            let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
            gz.write_all(&plain).unwrap();
            let wire = gz.finish().unwrap();
            request.body = wire.clone();
            request.stream = false; // The compressed bytes did not expose the stream field.
            request.path = format!("{path}?api_key=secret");
            let mut capture = IncomingCapture::new(journal.clone(), true, &request.path);
            super::super::wire::prepare_rank_request(&mut request, &world, Some(&mut capture))
                .unwrap();
            assert_eq!(request.relays_stream(), live);
            assert!(request.content_coding().is_none());
            if live {
                assert_eq!(request.body, plain);
            } else {
                assert_eq!(
                    serde_json::from_slice::<serde_json::Value>(&request.body).unwrap()["stream"],
                    false
                );
            }
            finish(
                &journal,
                "wire-4",
                &mut request,
                capture.rewritten.take(),
                None,
                None,
                None,
                true,
                "complete",
                true,
                (Vec::new(), false),
            );
            drop(capture);
            let events = events(&temp, Arc::try_unwrap(journal).ok().unwrap());
            let body = &events.iter().find(|e| e["kind"] == "body").unwrap()["data"];
            assert_eq!(body["path"], path);
            assert_eq!(body["stream"], true);
            assert_eq!(
                body["body_base64"],
                base64::engine::general_purpose::STANDARD.encode(&wire)
            );
            assert_eq!(
                body["headers"][0],
                serde_json::json!(["content-encoding", "gzip"])
            );
            assert!(!body.to_string().contains("api_key=secret"));
        }
    }

    #[test]
    fn refused_coded_requests_stay_on_the_rank_error_path() {
        let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        let mut request = request(
            serde_json::json!({"stream": true}),
            vec![("Content-Encoding", "zstd")],
        );
        let wire = zstd::encode_all(request.body.as_slice(), 1).unwrap();
        request.body = wire.clone();
        request.stream = false;
        // The world has not installed its auth policy: fail closed.
        super::super::wire::prepare_rank_request(&mut request, &world, None).unwrap();
        assert_eq!(request.body, wire);
        assert_eq!(request.content_coding(), Some("zstd"));
        let guarded = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        guarded.install_request_auth(Some(std::sync::Arc::new(
            crate::serve::api_keys::ApiKeys::from_plain("test-only"),
        )));
        request.headers.extend([
            ("Authorization".into(), "Bearer other".into()),
            ("Authorization".into(), "Bearer test-only".into()),
        ]);
        super::super::wire::prepare_rank_request(&mut request, &guarded, None).unwrap();
        assert_eq!(request.body, wire);
        assert!(!request.stream);

        world.install_request_auth(None);
        request.body = b"invalid frame".to_vec();
        super::super::wire::prepare_rank_request(&mut request, &world, None).unwrap();
        assert_eq!(request.body, b"invalid frame");
        assert_eq!(request.content_coding(), Some("zstd"));
        assert!(!request.stream);
    }

    #[test]
    fn route_prefixes_are_the_engine_ids_not_one_shared_chatcmpl() {
        assert_eq!(prefix_for_path("/v1/chat/completions"), "chatcmpl");
        assert_eq!(prefix_for_path("/v1/completions?x=1"), "cmpl");
        assert_eq!(prefix_for_path("/v1/messages"), "msg");
        assert_eq!(prefix_for_path("/v1/responses"), "resp");
        assert_eq!(prefix_for_path("/api/generate"), "cmpl");
    }

    #[test]
    fn a_partial_multibyte_reply_is_base64_not_replacement_text() {
        let (status, text, base64, len) = wire_fields(vec![b'H', 0xff, 0xfe]);
        assert!(status.is_none());
        assert!(text.is_none());
        assert!(base64.is_some());
        assert_eq!(len, 3);
    }

    #[test]
    fn an_authenticated_401_withholds_the_prompt_only_at_the_writer() {
        let temp = Temp::new();
        let journal = Journal::open_in(&temp.0).unwrap();
        let mut request = request(
            serde_json::json!({"model": "m", "messages": [{"role": "user", "content": "secret"}]}),
            Vec::new(),
        );
        let wire = "HTTP/1.1 401 Unauthorized\r\ncontent-type: application/json\r\n\r\n\
                    {\"error\":{\"code\":\"unauthorized\"}}";
        finish(
            &journal,
            "wire-5",
            &mut request,
            None,
            None,
            None,
            None,
            true,
            "unauthenticated",
            false,
            (wire.as_bytes().to_vec(), false),
        );
        let events = events(&temp, journal);
        assert!(events.iter().all(|e| e["kind"] != "body"), "{events:?}");
        let reply = events.iter().find(|e| e["kind"] == "reply").unwrap();
        assert_eq!(reply["data"]["status"], 401);
        assert!(!events.iter().any(|e| e.to_string().contains("secret")));
    }

    #[test]
    fn public_record_wire_matches_serde_byte_for_byte() {
        use crate::serve::journal::{payload_fields, wire_fields, JournalWriter};
        #[derive(Serialize)]
        struct RefLine<T> {
            schema: &'static str,
            ts_us: u64,
            kind: &'static str,
            data: T,
        }
        let cases: Vec<(Option<(&[u8], bool)>, &[u8], Option<&str>, Option<&str>)> =
            vec![
            (
                Some((br#"{"messages":[{"role":"user","content":"hi\n\"there\""}]}"#, false)),
                b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\ndata: {\"x\":1}\n\n",
                Some("chatcmpl-ember-1"),
                Some("1a2b.1"),
            ),
            (
                Some((b"gzip-raw-bytes\xff", true)),
                b"HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\n\r\n\x1f\x8b",
                None,
                None,
            ),
            (
                Some((b"secret", false)),
                b"HTTP/1.1 401 Unauthorized\r\n\r\n{\"error\":\"denied\"}",
                None,
                None,
            ),
        ];
        for (idx, (body_opt, wire, lane_id, stamp)) in cases.into_iter().enumerate() {
            let ts_us = 987_654_321 + idx as u64;
            let request_id = format!("req-pub-{idx}");
            let capture_id = format!("wire-cap-{idx}");
            let x_request_id = (idx == 0).then(|| "x-req-42".to_string());
            let headers = vec![("content-type".to_string(), "application/json".to_string())];
            let dir = std::env::temp_dir().join(format!(
                "ember-public-wire-parity-{}-{idx}.jsonl",
                std::process::id()
            ));
            {
                let file = std::fs::File::create(&dir).unwrap();
                let mut writer = JournalWriter::new(file);
                Box::new(Record {
                    ts_us,
                    request_id: request_id.clone(),
                    lane_id: lane_id.map(str::to_string),
                    capture_id: capture_id.clone(),
                    stamp: stamp.map(str::to_string),
                    x_request_id: x_request_id.clone(),
                    api: "chat_completions",
                    body: body_opt.map(|(b, encoded)| BodyRecord {
                        method: "POST".to_string(),
                        path: "/v1/chat/completions".to_string(),
                        session: (idx == 0).then(|| "sess-1".to_string()),
                        stream: idx == 0,
                        headers: headers.clone(),
                        encoded_body: encoded,
                        body: Some(b.to_vec()),
                    }),
                    end: "complete",
                    complete: idx == 0,
                    wire: wire.to_vec(),
                })
                .write(&mut writer)
                .unwrap();
                writer.flush().unwrap();
            }
            let got = std::fs::read(&dir).unwrap();
            let _ = std::fs::remove_file(&dir);

            let (status, wire_text, wire_base64, wire_bytes) = wire_fields(wire.to_vec());
            let mut expected = Vec::new();
            if let Some((b, encoded)) = body_opt {
                if status != Some(401) && status != Some(403) {
                    let (body_text, body_base64) = payload_fields(Some(b.to_vec()), encoded);
                    expected.extend_from_slice(
                        &serde_json::to_vec(&RefLine {
                            schema: SCHEMA,
                            ts_us,
                            kind: "body",
                            data: BodyEvent {
                                plane: "public",
                                request_id: &request_id,
                                lane_id,
                                capture_id: &capture_id,
                                stamp,
                                x_request_id: x_request_id.as_deref(),
                                api: "chat_completions",
                                method: "POST".to_string(),
                                path: "/v1/chat/completions".to_string(),
                                session: (idx == 0).then(|| "sess-1".to_string()),
                                stream: idx == 0,
                                body_bytes: b.len() as u64,
                                headers,
                                body: body_text,
                                body_base64,
                            },
                        })
                        .unwrap(),
                    );
                    expected.push(b'\n');
                }
            }
            expected.extend_from_slice(
                &serde_json::to_vec(&RefLine {
                    schema: SCHEMA,
                    ts_us,
                    kind: "reply",
                    data: ReplyEvent {
                        plane: "public",
                        request_id,
                        lane_id: lane_id.map(str::to_string),
                        capture_id,
                        stamp: stamp.map(str::to_string),
                        x_request_id,
                        api: "chat_completions",
                        status,
                        end: "complete",
                        started: status.is_some(),
                        complete: idx == 0,
                        wire_bytes,
                        wire: wire_text,
                        wire_base64,
                    },
                })
                .unwrap(),
            );
            expected.push(b'\n');
            assert_eq!(got, expected, "public case {idx}");
        }
    }

    #[test]
    #[ignore = "timed CPU and local disk receipt, not an assertion about card throughput"]
    fn c32_public_finish_and_stream_writer_cost() {
        use std::time::Instant;
        let temp = Temp::new();
        let journal = Journal::open_in(&temp.0).unwrap();
        let prompt = serde_json::to_vec(&serde_json::json!({
            "messages": [{"role": "user", "content": "a".repeat(200 * 1024)}],
            "stream": true
        }))
        .unwrap();
        let frame = format!("data: {{\"delta\":\"{}\"}}\n\n", "x".repeat(135));
        let header = b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n";
        let mut wire = Vec::with_capacity(header.len() + 500 * frame.len());
        wire.extend_from_slice(header);
        for _ in 0..500 {
            wire.extend_from_slice(frame.as_bytes());
        }
        let ids: Vec<String> = (0..32).map(|i| format!("wire-cost-{i}")).collect();
        let inputs: Vec<_> = (0..32)
            .map(|_| {
                let body = serde_json::from_slice(&prompt).unwrap();
                (request(body, Vec::new()), wire.clone())
            })
            .collect();
        let start = Instant::now();
        for (id, (mut request, wire)) in ids.iter().zip(inputs) {
            finish(
                &journal,
                id,
                &mut request,
                None,
                Some("chatcmpl-ember-cost"),
                None,
                Some("1a2b.cost"),
                true,
                "complete",
                true,
                (wire, false),
            );
        }
        let finish = start.elapsed();
        // `Journal::drop` joins the writer: the remaining serialization,
        // UTF-8/base64 and disk time that did not run on the serving thread.
        let drain_start = Instant::now();
        drop(journal);
        let drain = drain_start.elapsed();
        let total = start.elapsed();
        let bytes: u64 = std::fs::read_dir(temp.0.join("ember-request-records"))
            .unwrap()
            .map(|entry| entry.unwrap().metadata().unwrap().len())
            .sum();
        println!(
            "public-journal c32: turns=32 frames=16000 finish_us={} drain_us={} total_us={} file_bytes={bytes}",
            finish.as_micros(),
            drain.as_micros(),
            total.as_micros()
        );
        assert!(bytes >= 32 * (prompt.len() + wire.len()) as u64 / 2);
    }

    #[test]
    fn public_capture_records_dsh_session_id_header_as_session_fallback() {
        let temp = Temp::new();
        let journal = Journal::open_in(&temp.0).unwrap();
        let mut req = request(
            serde_json::json!({
                "model": "DeepSeek-V4.1",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": false
            }),
            vec![("X-DeepSeek-Harness-Session-Id", "dsh-sess-9")],
        );
        let wire = b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\r\n{\"id\":\"msg_1\"}";
        finish(
            &journal,
            "wire-dsh",
            &mut req,
            None,
            Some("msg_1"),
            Some("msg_1"),
            Some("1a2b.dsh"),
            true,
            "complete",
            true,
            (wire.to_vec(), false),
        );
        let events = events(&temp, journal);
        let [body, _reply] = events.as_slice() else {
            panic!("expected body and reply");
        };
        assert_eq!(body["data"]["session"], "dsh-sess-9");
        assert_eq!(
            body["data"]["headers"],
            serde_json::json!([["x-deepseek-harness-session-id", "dsh-sess-9"]])
        );
    }
}
