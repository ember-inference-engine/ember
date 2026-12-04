//! Optional per-request JSONL logging and bounded capture of replayable chat requests.

use anyhow::{Context, Result};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// The request log's schema. `/2` adds the failure join: the bundle file name,
/// what the client was sent on a failed tool frame, and the frame-marker count
/// in the assistant content. Every `/1` key is unchanged, so a `/1` reader
/// still reads a `/2` row and a `/2` reader accepts both.
pub(crate) const REQUEST_LOG_SCHEMA: &str = "ember-request-log/2";

/// Size at which the request log rotates to `PATH.1`. The previous generation
/// is replaced, so one boot writes at most two files of this size.
pub(crate) const REQUEST_LOG_ROTATE_BYTES: u64 = 64 << 20;

/// Default byte cap for captured request bodies. The cap is measured on the
/// request bytes offered, not on the compressed file, so the directory cannot
/// outgrow it; once reached, capture stops for the rest of the boot.
pub(crate) const CAPTURE_DEFAULT_BYTES: u64 = 512 << 20;

/// The separate budget for failure bundles (a native tool parse failure's
/// request and raw completion). It is not charged to the general capture cap:
/// a failure is the turn a replay is most needed for, so it is captured even
/// after general capture has stopped.
pub(crate) const FAILURE_CAPTURE_BYTES: u64 = 32 << 20;

/// The serving host's name, for the log's `host` and capture `source`.
pub(crate) fn hostname() -> String {
    if let Ok(name) = std::env::var("HOSTNAME") {
        let name = name.trim();
        if !name.is_empty() {
            return name.to_string();
        }
    }
    std::fs::read_to_string("/proc/sys/kernel/hostname")
        .ok()
        .map(|name| name.trim().to_string())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

/// One finished request's JSONL record. Borrowed from the serving record so a
/// disabled log pays nothing and an enabled one copies no token text.
#[derive(serde::Serialize)]
pub(crate) struct RequestLogEntry<'a> {
    pub(crate) schema: &'static str,
    pub(crate) ts_ms: u64,
    pub(crate) host: &'a str,
    pub(crate) session: Option<&'a str>,
    pub(crate) request_id: &'a str,
    pub(crate) model: &'a str,
    pub(crate) prompt_tokens: u64,
    pub(crate) cached_tokens: u64,
    pub(crate) prefilled_tokens: u64,
    pub(crate) completion_tokens: u64,
    pub(crate) reasoning_tokens: u64,
    pub(crate) queue_ms: f64,
    pub(crate) ttft_ms: f64,
    pub(crate) decode_tokens_per_second: Option<f64>,
    pub(crate) lanes_at_admission: u16,
    pub(crate) lanes_at_finish: u16,
    pub(crate) tool_calls: u32,
    pub(crate) tool_calls_parsed: u32,
    pub(crate) finish_reason: &'a str,
    pub(crate) status: u16,
    pub(crate) error_class: Option<&'a str>,
    pub(crate) stream_cut: bool,
    /// The failure bundle this turn wrote (`failure-NNNNNN.json.gz`), or
    /// `null`. The bundle's `source.request_id` is this record's
    /// `request_id`, so the two join by id.
    pub(crate) failure_bundle: Option<&'a str>,
    /// What the client was sent on a turn whose native tool frame failed:
    /// `text_with_frames`, `text`, `calls` or `error`; `null` when the turn
    /// failed no frame.
    pub(crate) frame_outcome: Option<&'a str>,
    /// Native tool-frame opening markers in the assistant content the client
    /// received; a count, never the text. 0 is an answer with no frame.
    pub(crate) frame_markers: u32,
    /// The requested shape's fields, at the record's top level (additive).
    #[serde(flatten)]
    pub(crate) shape: crate::serve_log::RequestShape,
    /// Decode steps the world's decode-stage vote degraded for this request.
    pub(crate) gate_degrades: u32,
    /// The last degraded step's reason token (`pipeline_split`, …); `null`
    /// when `gate_degrades` is zero.
    pub(crate) gate_degrade_reason: Option<&'static str>,
}

#[derive(Debug)]
struct LogState {
    file: Option<std::fs::File>,
    written: u64,
}

/// The opt-in per-request JSONL log (`--request-log PATH`).
#[derive(Debug)]
pub(crate) struct RequestLog {
    path: PathBuf,
    limit: u64,
    host: String,
    state: Mutex<LogState>,
}

impl RequestLog {
    pub(crate) fn open(path: &Path, limit: u64) -> Result<Self> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating request-log directory {}", parent.display()))?;
        }
        let existing = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        if existing >= limit && limit > 0 {
            rotate_file(path)?;
        }
        let file = open_private(path)?;
        // An existing file may predate the flag's 0600 contract.
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
        }
        let written = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        Ok(Self {
            path: path.to_path_buf(),
            limit,
            host: hostname(),
            state: Mutex::new(LogState {
                file: Some(file),
                written,
            }),
        })
    }

    /// A log with an explicit host and rotation limit, for a CPU test.
    #[cfg(test)]
    pub(crate) fn for_test(path: &Path, limit: u64, host: &str) -> Result<Self> {
        let mut log = Self::open(path, limit)?;
        log.host = host.to_string();
        Ok(log)
    }

    /// Append one finished request's record, or nothing when the log is off
    /// (the caller checks the `Option`).
    pub(crate) fn append_record(&self, record: &crate::serve_log::RequestRecord<'_>) {
        let entry = RequestLogEntry {
            schema: REQUEST_LOG_SCHEMA,
            ts_ms: now_ms(),
            host: &self.host,
            session: record.extras.session,
            request_id: record.id,
            model: record.extras.model,
            prompt_tokens: record.prompt,
            cached_tokens: record.cached,
            prefilled_tokens: record.prefill,
            completion_tokens: record.out,
            reasoning_tokens: record.extras.reasoning,
            queue_ms: record.queue_us as f64 / 1_000.0,
            ttft_ms: record.ttft_us as f64 / 1_000.0,
            decode_tokens_per_second: record.decode_tokens_per_second(),
            lanes_at_admission: record.extras.lanes_at_admission,
            lanes_at_finish: record.extras.lanes_at_finish,
            tool_calls: record.extras.tool_calls,
            tool_calls_parsed: record.extras.tool_calls_parsed,
            finish_reason: record.finish,
            status: record.extras.status,
            error_class: record.extras.error_class,
            stream_cut: record.extras.stream_cut,
            failure_bundle: record.extras.failure_bundle,
            frame_outcome: record.extras.frame_outcome,
            frame_markers: record.extras.frame_markers,
            shape: record.extras.shape,
            gate_degrades: record.gate_degrades,
            gate_degrade_reason: record.gate_degrade_reason.map(|reason| reason.token()),
        };
        self.append(&entry);
    }

    /// Append one record. A rotation failure disables the log and prints one
    /// warning; serving never fails because an observation file could not be
    /// written.
    fn append(&self, entry: &RequestLogEntry<'_>) {
        let Ok(mut line) = serde_json::to_string(entry) else {
            return;
        };
        line.push('\n');
        let mut state = match self.state.lock() {
            Ok(state) => state,
            Err(poisoned) => poisoned.into_inner(),
        };
        if state.file.is_none() {
            return;
        }
        if self.limit > 0 && state.written > 0 && state.written + line.len() as u64 > self.limit {
            state.file = None;
            match rotate_file(&self.path).and_then(|()| open_private(&self.path)) {
                Ok(file) => {
                    state.file = Some(file);
                    state.written = 0;
                }
                Err(error) => {
                    crate::serve_log::err(format_args!(
                        "[  warn  ] Request-Log. disabled: rotate {}: {error:#}",
                        self.path.display()
                    ));
                    return;
                }
            }
        }
        let Some(file) = state.file.as_mut() else {
            return;
        };
        if let Err(error) = file.write_all(line.as_bytes()) {
            crate::serve_log::err(format_args!(
                "[  warn  ] Request-Log. disabled: write {}: {error}",
                self.path.display()
            ));
            state.file = None;
            return;
        }
        state.written += line.len() as u64;
    }
}

fn rotate_file(path: &Path) -> Result<()> {
    let previous = PathBuf::from(format!("{}.1", path.display()));
    match std::fs::remove_file(&previous) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    match std::fs::rename(path, &previous) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

fn open_private(path: &Path) -> Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .open(path)
        .with_context(|| format!("opening {}", path.display()))
}

#[derive(Debug)]
struct CaptureState {
    written: u64,
    seq: u64,
    disabled: bool,
    failure_written: u64,
    failure_seq: u64,
}

/// The opt-in replayable request-body capture (`--capture-dir DIR`).
#[derive(Debug)]
pub(crate) struct RequestCapture {
    dir: PathBuf,
    cap_bytes: u64,
    /// Whether ordinary request bodies are captured. A collector created only
    /// for failure bundles keeps this false.
    general: bool,
    host: String,
    state: Mutex<CaptureState>,
}

/// The request-side facts capture needs, borrowed from the dispatcher.
pub(crate) struct CaptureRequest<'a> {
    pub(crate) method: &'a str,
    pub(crate) path: &'a str,
    pub(crate) body: &'a [u8],
    pub(crate) headers: &'a str,
    pub(crate) model: &'a str,
    /// The serving default used when the body carries no `max_tokens`; a
    /// replay must know how many tokens to ask for.
    pub(crate) fallback_max_tokens: u64,
}

impl RequestCapture {
    pub(crate) fn open(dir: &Path, cap_bytes: u64) -> Result<Self> {
        use std::os::unix::fs::PermissionsExt;
        std::fs::create_dir_all(dir)
            .with_context(|| format!("creating capture directory {}", dir.display()))?;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))
            .with_context(|| format!("restricting capture directory {} to 0700", dir.display()))?;
        // Continue after files a previous boot left in the same directory: a
        // reset sequence would collide with `create_new` and silently stop
        // capture on the second run.
        let seq = last_sequence(dir, "capture-");
        let failure_seq = last_sequence(dir, "failure-");
        Ok(Self {
            dir: dir.to_path_buf(),
            cap_bytes,
            general: true,
            host: hostname(),
            state: Mutex::new(CaptureState {
                written: 0,
                seq,
                disabled: false,
                failure_written: 0,
                failure_seq,
            }),
        })
    }

    /// A collector that writes only failure bundles. `--request-log` alone
    /// creates one beside the log, so a native tool parse failure still leaves
    /// a replayable body and completion without the general capture flag.
    pub(crate) fn failures_only(dir: &Path) -> Result<Self> {
        let mut capture = Self::open(dir, CAPTURE_DEFAULT_BYTES)?;
        capture.general = false;
        Ok(capture)
    }

    /// Capture one request body, if it is a replayable OpenAI chat request.
    ///
    /// A non-chat route, a body that is not a JSON object with a non-empty
    /// `messages` array, and a boot past the byte cap are all silent skips:
    /// capture is an observation, and refusing a served request because its
    /// copy could not be written would be a behaviour change.
    pub(crate) fn capture(&self, request: CaptureRequest<'_>) {
        if !self.general {
            return;
        }
        if !matches!(request.method, "POST" | "post") {
            return;
        }
        let route = request.path.split('?').next().unwrap_or(request.path);
        if route != "/v1/chat/completions" {
            return;
        }
        let Ok(body) = serde_json::from_slice::<serde_json::Value>(request.body) else {
            return;
        };
        let Some(messages) = body
            .get("messages")
            .and_then(|v| v.as_array())
            .filter(|m| !m.is_empty())
        else {
            return;
        };
        let max_tokens = body
            .get("max_tokens")
            .or_else(|| body.get("max_completion_tokens"))
            .and_then(|v| v.as_u64())
            .unwrap_or(request.fallback_max_tokens);
        let session = crate::serve_log::session_header(request.headers);
        let mut state = match self.state.lock() {
            Ok(state) => state,
            Err(poisoned) => poisoned.into_inner(),
        };
        if state.disabled {
            return;
        }
        let offered = request.body.len() as u64;
        if self.cap_bytes > 0 && state.written.saturating_add(offered) > self.cap_bytes {
            state.disabled = true;
            crate::serve_log::err(format_args!(
                "[  warn  ] Capture.  byte cap {} reached; request capture stops",
                self.cap_bytes
            ));
            return;
        }
        let seq = state.seq + 1;
        let name = format!("capture-{seq:06}.json.gz");
        let path = self.dir.join(&name);
        let trace = replay_trace(
            &self.host,
            request.model,
            max_tokens,
            messages,
            &body,
            session,
        );
        if let Err(error) = write_trace(&path, &trace) {
            state.disabled = true;
            crate::serve_log::err(format_args!(
                "[  warn  ] Capture.  disabled: write {}: {error:#}",
                path.display()
            ));
            return;
        }
        state.seq = seq;
        state.written = state.written.saturating_add(offered);
    }
}

impl RequestCapture {
    /// Capture a request whose native tool call failed to parse: its body in
    /// the replay trace, plus the raw visible completion under `source`.
    ///
    /// The general byte cap does not apply; [`FAILURE_CAPTURE_BYTES`] does, so
    /// a parser bug that fires on every turn cannot fill the disk. The bundle
    /// is written even when general capture is off, which is why
    /// `--request-log` without `--capture-dir` creates a failure-only
    /// collector beside the log.
    ///
    /// The bundle carries its request's identity (`source.request_id`) and
    /// session, and what the client was sent (`source.frame_outcome`), so the
    /// request log row and the bundle join by id without a timestamp guess.
    /// Returns the written file's name, which the request log records; a skip
    /// (no messages, past the budget, write error) returns `None`.
    pub(crate) fn capture_failure(
        &self,
        model: &str,
        req: &serde_json::Value,
        max_tokens: u64,
        raw_completion: &str,
        error_class: &str,
        request_id: &str,
        session: Option<&str>,
        frame_outcome: Option<&str>,
    ) -> Option<String> {
        let messages = req.get("messages").and_then(|v| v.as_array())?;
        if messages.is_empty() {
            return None;
        }
        let mut state = match self.state.lock() {
            Ok(state) => state,
            Err(poisoned) => poisoned.into_inner(),
        };
        let offered = serde_json::to_vec(req).map_or(0, |bytes| bytes.len()) as u64
            + raw_completion.len() as u64;
        if state.failure_written.saturating_add(offered) > FAILURE_CAPTURE_BYTES {
            crate::serve_log::err(format_args!(
                "[  warn  ] Capture.  failure budget {} reached; failure bundles stop",
                FAILURE_CAPTURE_BYTES
            ));
            return None;
        }
        let seq = state.failure_seq + 1;
        let name = format!("failure-{seq:06}.json.gz");
        let path = self.dir.join(&name);
        let mut trace = replay_trace(&self.host, model, max_tokens, messages, req, session);
        trace["id"] = serde_json::json!(format!("failure-{}", now_ms()));
        // The header a replay starts from: the same requested-shape fields the
        // request log records. `turns[0].max_tokens` stays the effective budget
        // (the body's value or the boot default); this one is what was asked.
        trace["request_shape"] = serde_json::to_value(crate::serve_log::RequestShape::from_body(
            "openai-chat",
            req,
            None,
        ))
        .unwrap_or(serde_json::Value::Null);
        trace["source"]["failure_class"] = serde_json::json!(error_class);
        trace["source"]["raw_completion"] = serde_json::json!(raw_completion);
        trace["source"]["request_id"] = serde_json::json!(request_id);
        trace["source"]["frame_outcome"] = serde_json::json!(frame_outcome);
        if let Err(error) = write_trace(&path, &trace) {
            crate::serve_log::err(format_args!(
                "[  warn  ] Capture.  failure bundle not written {}: {error:#}",
                path.display()
            ));
            return None;
        }
        state.failure_seq = seq;
        state.failure_written = state.failure_written.saturating_add(offered);
        Some(name)
    }
}

///
/// `request` is the trace-wide part: only the recorded controls the replay
/// understands, never per-request sampling (the replay owns that). `turns` has
/// one turn because Ember sees one request at a time; a recorder in front
/// still groups several captured requests into a session trace.
fn replay_trace(
    host: &str,
    model: &str,
    max_tokens: u64,
    messages: &[serde_json::Value],
    body: &serde_json::Value,
    session: Option<&str>,
) -> serde_json::Value {
    const TRACE_KEYS: [&str; 7] = [
        "tools",
        "thinking",
        "reasoning_effort",
        "chat_template_kwargs",
        "parallel_tool_calls",
        "tool_choice",
        "response_format",
    ];
    let mut request = serde_json::Map::new();
    for key in TRACE_KEYS {
        if let Some(value) = body.get(key) {
            request.insert(key.to_string(), value.clone());
        }
    }
    serde_json::json!({
        "schema": "ember-request-trace/1",
        "id": format!("capture-{}", now_ms()),
        "api": "openai-chat",
        "source": {
            "harness": "ember-capture",
            "provider": "ember",
            "model": model,
            "host": host,
            "session": session,
            "captured_at_ms": now_ms(),
        },
        "request": request,
        "turns": [{
            "messages": messages,
            "max_tokens": max_tokens,
        }],
    })
}

fn write_trace(path: &Path, trace: &serde_json::Value) -> Result<()> {
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::os::unix::fs::OpenOptionsExt;
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
        .with_context(|| format!("creating {}", path.display()))?;
    let mut encoder = GzEncoder::new(file, Compression::default());
    serde_json::to_writer(&mut encoder, trace)
        .with_context(|| format!("encoding {}", path.display()))?;
    encoder
        .finish()
        .with_context(|| format!("finishing {}", path.display()))?;
    Ok(())
}

/// The largest `prefix<digits>.json.gz` sequence already in `dir`.
fn last_sequence(dir: &Path, prefix: &str) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name();
            let name = name.to_str()?;
            let digits = name.strip_prefix(prefix)?.strip_suffix(".json.gz")?;
            digits.parse::<u64>().ok()
        })
        .max()
        .unwrap_or(0)
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ember-request_capture-{tag}-{}-{}",
            std::process::id(),
            now_ms()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    fn entry<'a>(host: &'a str, id: &'a str) -> RequestLogEntry<'a> {
        RequestLogEntry {
            schema: REQUEST_LOG_SCHEMA,
            ts_ms: 1,
            host,
            session: None,
            request_id: id,
            model: "m",
            prompt_tokens: 10,
            cached_tokens: 4,
            prefilled_tokens: 6,
            completion_tokens: 2,
            reasoning_tokens: 0,
            queue_ms: 1.0,
            ttft_ms: 2.0,
            decode_tokens_per_second: Some(10.0),
            lanes_at_admission: 1,
            lanes_at_finish: 1,
            tool_calls: 0,
            tool_calls_parsed: 0,
            finish_reason: "stop",
            status: 200,
            error_class: None,
            stream_cut: false,
            failure_bundle: None,
            frame_outcome: None,
            frame_markers: 0,
            shape: crate::serve_log::RequestShape::default(),
            gate_degrades: 0,
            gate_degrade_reason: None,
        }
    }

    #[test]
    fn request_log_writes_one_json_line_and_rotates() {
        let dir = temp_dir("rotate");
        let path = dir.join("requests.jsonl");
        let log = RequestLog::for_test(&path, 300, "gpu-test").expect("open log");
        for index in 0..4 {
            let id = format!("chatcmpl-{index}");
            log.append(&entry("gpu-test", &id));
        }
        let current = std::fs::read_to_string(&path).expect("current log");
        let previous = std::fs::read_to_string(format!("{}.1", path.display())).expect("rotated");
        let lines: Vec<&str> = current.lines().collect();
        assert!(!lines.is_empty(), "current generation is not empty");
        for line in lines.iter().copied().chain(previous.lines()) {
            let value: serde_json::Value = serde_json::from_str(line).expect("one JSON object");
            assert_eq!(value["schema"], REQUEST_LOG_SCHEMA);
            assert_eq!(value["host"], "gpu-test");
            assert!(value["prompt_tokens"].is_u64());
        }
        // Rotation keeps the newline-delimited contract across the boundary.
        assert!(!current.contains('\0'));
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn capture_writes_a_replayable_trace_and_honours_the_cap() {
        let dir = temp_dir("capture").join("bodies");
        let capture = RequestCapture::open(&dir, 1024).expect("open capture");
        let body = serde_json::json!({
            "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
            "max_tokens": 7,
            "tools": [{"type": "function", "function": {"name": "bash"}}],
            "temperature": 0.7,
        });
        let bytes = serde_json::to_vec(&body).expect("body");
        capture.capture(CaptureRequest {
            method: "POST",
            path: "/v1/chat/completions?x=1",
            body: &bytes,
            headers: "X-Session-Id: sess-1\r\n",
            model: "replay-model",
            fallback_max_tokens: 99,
        });
        let files: Vec<PathBuf> = std::fs::read_dir(&dir)
            .expect("capture dir")
            .map(|entry| entry.expect("entry").path())
            .collect();
        assert_eq!(files.len(), 1, "one trace for one request: {files:?}");
        let file = std::fs::File::open(&files[0]).expect("trace file");
        let mut decoder = flate2::read::GzDecoder::new(file);
        let trace: serde_json::Value =
            serde_json::from_reader(&mut decoder).expect("gzip JSON trace");
        assert_eq!(trace["schema"], "ember-request-trace/1");
        assert_eq!(trace["source"]["session"], "sess-1");
        assert_eq!(trace["turns"][0]["max_tokens"], 7);
        assert_eq!(
            trace["turns"][0]["messages"]
                .as_array()
                .expect("messages")
                .len(),
            2
        );
        assert_eq!(trace["request"]["tools"][0]["function"]["name"], "bash");
        assert!(trace["request"].get("temperature").is_none());

        // A second request past the cap is not written and disables capture.
        let bigger = serde_json::json!({
            "messages": [{"role": "user", "content": "x".repeat(4096)}],
        });
        let bytes = serde_json::to_vec(&bigger).expect("body");
        capture.capture(CaptureRequest {
            method: "POST",
            path: "/v1/chat/completions",
            body: &bytes,
            headers: "",
            model: "replay-model",
            fallback_max_tokens: 1,
        });
        let files = std::fs::read_dir(&dir).expect("capture dir").count();
        assert_eq!(files, 1, "the cap refuses the second file");
        std::fs::remove_dir_all(dir.parent().expect("parent")).ok();
    }

    #[test]
    fn failure_capture_writes_body_and_raw_completion_even_when_general_is_off() {
        let dir = temp_dir("failure");
        let capture = RequestCapture::failures_only(&dir).expect("failure collector");
        let req = serde_json::json!({
            "messages": [{"role": "user", "content": "call bash"}],
            "tools": [{"type": "function", "function": {"name": "bash"}}],
        });
        // General capture is off, so the same body offered to `capture` is a
        // no-op; the failure bundle is the one that must be written.
        let bytes = serde_json::to_vec(&req).expect("body");
        capture.capture(CaptureRequest {
            method: "POST",
            path: "/v1/chat/completions",
            body: &bytes,
            headers: "",
            model: "m",
            fallback_max_tokens: 8,
        });
        assert_eq!(std::fs::read_dir(&dir).expect("dir").count(), 0);
        let name = capture
            .capture_failure(
                "m",
                &req,
                8,
                "call bash<tool name=\"bash\"",
                "native_tool_parse",
                "chatcmpl-join",
                Some("cell/s1"),
                Some("error"),
            )
            .expect("the bundle's name");
        let files: Vec<PathBuf> = std::fs::read_dir(&dir)
            .expect("dir")
            .map(|entry| entry.expect("entry").path())
            .collect();
        assert_eq!(files.len(), 1, "one failure bundle: {files:?}");
        assert!(files[0]
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("failure-"));
        assert_eq!(
            files[0].file_name().unwrap().to_str().unwrap(),
            name,
            "the returned name is the file the log records"
        );
        let file = std::fs::File::open(&files[0]).expect("bundle");
        let mut decoder = flate2::read::GzDecoder::new(file);
        let trace: serde_json::Value = serde_json::from_reader(&mut decoder).expect("trace");
        assert_eq!(trace["source"]["failure_class"], "native_tool_parse");
        assert_eq!(
            trace["source"]["raw_completion"],
            "call bash<tool name=\"bash\""
        );
        // The bundle carries the request identity and session, and what the
        // client was sent, so the log row and the file join by id.
        assert_eq!(trace["source"]["request_id"], "chatcmpl-join");
        assert_eq!(trace["source"]["session"], "cell/s1");
        assert_eq!(trace["source"]["frame_outcome"], "error");
        assert_eq!(trace["turns"][0]["messages"][0]["content"], "call bash");
        // The bundle's header carries what the request asked for. The body
        // named no budget, so the shape says null while the replay turn keeps
        // the effective fallback the caller passed.
        assert_eq!(trace["request_shape"]["api"], "openai-chat");
        assert!(trace["request_shape"]["max_tokens"].is_null());
        assert_eq!(trace["request_shape"]["tools_declared"], 1);
        assert_eq!(trace["request_shape"]["stream"], false);
        assert_eq!(trace["request_shape"]["thinking"], false);
        assert_eq!(trace["turns"][0]["max_tokens"], 8);
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn capture_skips_non_chat_and_non_chat_bodies() {
        let dir = temp_dir("skip");
        let capture = RequestCapture::open(&dir, 1024).expect("open capture");
        let body = b"{\"messages\":[]}";
        for (method, path) in [
            ("GET", "/v1/chat/completions"),
            ("POST", "/v1/models"),
            ("POST", "/v1/completions"),
        ] {
            capture.capture(CaptureRequest {
                method,
                path,
                body,
                headers: "",
                model: "m",
                fallback_max_tokens: 1,
            });
        }
        assert_eq!(std::fs::read_dir(&dir).expect("dir").count(), 0);
        std::fs::remove_dir_all(dir).ok();
    }
}
