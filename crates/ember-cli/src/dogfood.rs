//! Dogfood collection: the opt-in per-request JSONL log and the replayable
//! request-body capture.
//!
//! Both flags are off by default and are a pure observation of the serving
//! path: no request decision reads either file. The log holds counts only -
//! never prompt or completion text - and is size-rotated. The capture holds
//! the request body in the `ember-agent-replay/1` trace shape that
//! `tools/agent-replay/replay.py` already loads, one one-turn trace per chat
//! request, gzip-compressed, under a byte cap, readable only by the serving
//! user (`0700` directory, `0600` files).
//!
//! The request log's schema is `ember-request-log/2`; `/1` records carry every
//! key `/2` does except the failure join (`failure_bundle`, `frame_outcome`,
//! `frame_markers`), and every reader accepts both. A reader pins the keys in
//! `tools/dogfood_digest.py`.

pub(crate) mod provenance;
pub(crate) use provenance::{MtpStepProvenance, ProvenanceMode, TokenProvenanceLog};

use anyhow::{Context, Result};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// The request log's schema. `/2` adds the failure join: the bundle file name,
/// what the client was sent on a failed tool frame, and the frame-marker count
/// in the assistant content. Every `/1` key is unchanged, so a `/1` reader
/// still reads a `/2` row and a `/2` reader accepts both.
pub(crate) const REQUEST_LOG_SCHEMA: &str = "ember-request-log/2";

/// Size at which the request log rotates to `PATH.1`. The previous generation
/// is replaced, so one boot writes at most two files of this size.
pub(crate) const REQUEST_LOG_ROTATE_BYTES: u64 = 64 << 20;

/// Default byte cap for captured request bodies in MiB (8 GiB compressed on
/// disk, summed across restarts in the same `--capture-dir`, ~90k live agent
/// turns). Configurable via `--capture-max-mib` (`0` = unlimited).
pub(crate) const CAPTURE_DEFAULT_MIB: u64 = 8_192;

/// Default byte cap for captured request bodies (compressed bytes on disk,
/// summed across restarts in the same `--capture-dir`). Once reached, general
/// capture stops for the rest of the boot.
pub(crate) const CAPTURE_DEFAULT_BYTES: u64 = CAPTURE_DEFAULT_MIB << 20;

/// Convert `--capture-max-mib` into a byte cap (`0` = unlimited).
pub(crate) const fn capture_cap_bytes(max_mib: u64) -> u64 {
    max_mib.saturating_mul(1 << 20)
}

/// Maximum raw uncompressed HTTP request body size eligible for general
/// capture before JSON parsing and gzip encoding inside the serve path
/// (64 MiB). Larger bodies are skipped silently without parsing or gzipping.
pub(crate) const MAX_CAPTURE_BODY_BYTES: u64 = 64 << 20;

/// The separate budget for failure bundles (a native tool parse failure's
/// request, raw completion, and generated IDs), measured in compressed bytes
/// on disk (summed across restarts). It is not charged to the general capture
/// cap: a failure is the turn a replay is most needed for, so it is captured
/// even after general capture has stopped.
pub(crate) const FAILURE_CAPTURE_BYTES: u64 = 32 << 20;

/// Bound outstanding captures, including producers copying bodies and the writer.
const CAPTURE_QUEUE_DEPTH: usize = 8;

/// Maximum raw body bytes allowed to sit in the background capture queue at
/// once. Matches the largest single body eligible for capture
/// (`MAX_CAPTURE_BODY_BYTES`), so one full-size render can be queued without
/// letting many large bodies accumulate off the request path.
const CAPTURE_MAX_QUEUED_BODY_BYTES: usize = MAX_CAPTURE_BODY_BYTES as usize;

/// Shared file handles: log rotation, byte budgets and capture sequence
/// numbers must have one owner even when different ranks serve the requests.
#[derive(Clone, Default)]
pub(crate) struct RequestCollectors {
    pub(crate) log: Option<std::sync::Arc<RequestLog>>,
    pub(crate) capture: Option<std::sync::Arc<RequestCapture>>,
}

impl RequestCollectors {
    pub(crate) fn open(
        log_path: Option<&Path>,
        capture_dir: Option<&Path>,
        capture_max_bytes: u64,
    ) -> Result<Self> {
        let log = log_path
            .map(|path| RequestLog::open(path, REQUEST_LOG_ROTATE_BYTES))
            .transpose()?
            .map(std::sync::Arc::new);
        let capture = match capture_dir {
            Some(dir) => Some(RequestCapture::open(dir, capture_max_bytes)?),
            None => log_path
                .and_then(Path::parent)
                .map(|parent| RequestCapture::failures_only(&parent.join("dogfood-failures")))
                .transpose()?,
        };
        Ok(Self {
            log,
            capture: capture.map(std::sync::Arc::new),
        })
    }
}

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
    /// Serving DP rank (`0..world_size-1`, `0` on single-GPU or TP-only boots).
    pub(crate) rank: usize,
    /// Dual-mode execution mode for this turn (`narrow`, `wide`,
    /// `narrow_to_wide`, `wide_to_narrow`), or `null` when dual-mode is inactive.
    pub(crate) exec_mode: Option<&'static str>,
    /// Where `cached_tokens` came from: `local`, `peer_p2p`, `host_tier`, or
    /// `none` when `cached_tokens == 0`.
    pub(crate) prefix_source: &'static str,
    /// Why this turn did not reuse the longest available prefix (`no_match`,
    /// `peer_held`, `peer_longer`, `window_overlap`, `snapshot_capacity`,
    /// `hit_refused`, …); `null` when the full prompt hit or no rank held a
    /// longer reusable prefix than `cached_tokens`.
    pub(crate) prefix_miss_reason: Option<&'static str>,
    /// Longest matching prefix checkpoint (in tokens) held on any sibling DP
    /// rank at admission when `prefilled_tokens > 0` under dual-mode (`0` when
    /// checked and no sibling matched; `null` when full-hit, multimodal, or
    /// single-rank/non-dual-mode).
    pub(crate) peer_best_tokens: Option<u64>,
    /// Sibling DP rank holding `peer_best_tokens`, when `peer_best_tokens > 0`.
    pub(crate) peer_best_rank: Option<usize>,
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
            rank: record.rank,
            exec_mode: record.extras.exec_mode,
            prefix_source: record.extras.prefix_source,
            prefix_miss_reason: record.extras.prefix_miss_reason,
            peer_best_tokens: record.extras.peer_best_tokens,
            peer_best_rank: record.extras.peer_best_rank,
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
    failure_budget_warned: bool,
}

/// One captured body handed from a request worker to the background writer.
struct CaptureJob {
    body: Vec<u8>,
    model: String,
    fallback_max_tokens: u64,
    session: Option<String>,
    captured_at_ms: u64,
    _reservation: CaptureReservation,
}

#[derive(Default)]
struct Outstanding {
    jobs: usize,
    bytes: usize,
    disabled: bool,
    #[cfg(test)]
    on_wait: Option<Sender<()>>,
}

#[derive(Default)]
struct CaptureBudget {
    outstanding: Mutex<Outstanding>,
    changed: Condvar,
}

impl CaptureBudget {
    // Reserve before copying, not after sending: concurrent producers must
    // share the same memory bound as the writer and queued jobs.
    fn reserve(self: &Arc<Self>, bytes: usize) -> Option<CaptureReservation> {
        let mut used = self.outstanding.lock().unwrap();
        while !used.disabled
            && (used.jobs == CAPTURE_QUEUE_DEPTH
                || bytes > CAPTURE_MAX_QUEUED_BODY_BYTES - used.bytes)
        {
            #[cfg(test)]
            if let Some(observer) = used.on_wait.take() {
                let _ = observer.send(());
            }
            used = self.changed.wait(used).unwrap();
        }
        if used.disabled {
            return None;
        }
        used.jobs += 1;
        used.bytes += bytes;
        Some(CaptureReservation {
            budget: Arc::clone(self),
            bytes,
        })
    }
}

struct CaptureReservation {
    budget: Arc<CaptureBudget>,
    bytes: usize,
}

impl Drop for CaptureReservation {
    fn drop(&mut self) {
        let mut used = self.budget.outstanding.lock().unwrap();
        used.jobs -= 1;
        used.bytes -= self.bytes;
        // Different-sized waiters can fit; waking only one can strand the rest.
        self.budget.changed.notify_all();
    }
}

struct CaptureWorker {
    sender: Option<Sender<CaptureJob>>,
    join: Option<JoinHandle<()>>,
    budget: Arc<CaptureBudget>,
}

impl CaptureWorker {
    fn spawn(
        dir: PathBuf,
        cap_bytes: u64,
        host: String,
        state: Arc<Mutex<CaptureState>>,
    ) -> Result<Self> {
        // Every message owns a reservation, so no second capacity wait is needed.
        let (sender, receiver) = mpsc::channel::<CaptureJob>();
        let budget = Arc::new(CaptureBudget::default());
        let writer_budget = Arc::clone(&budget);
        let join = std::thread::Builder::new()
            .name("ember-capture".to_string())
            .spawn(move || {
                for job in receiver {
                    write_queued_capture(&dir, cap_bytes, &host, &state, &job);
                    if state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .disabled
                    {
                        writer_budget.outstanding.lock().unwrap().disabled = true;
                        break;
                    }
                }
            })
            .context("spawning request capture worker")?;
        Ok(Self {
            sender: Some(sender),
            join: Some(join),
            budget,
        })
    }
}

impl Drop for CaptureWorker {
    fn drop(&mut self) {
        // Disconnect first; the writer drains the FIFO before exiting.
        self.sender.take();
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

/// The opt-in replayable request-body capture (`--capture-dir DIR`).
pub(crate) struct RequestCapture {
    dir: PathBuf,
    max_body_bytes: u64,
    host: String,
    state: Arc<Mutex<CaptureState>>,
    /// Background writer for general capture; `None` for failure-only
    /// collectors, whose bundles are rare and returned by name synchronously.
    worker: Option<CaptureWorker>,
}

impl std::fmt::Debug for RequestCapture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RequestCapture")
            .field("dir", &self.dir)
            .field("max_body_bytes", &self.max_body_bytes)
            .field("general", &self.worker.is_some())
            .field("host", &self.host)
            .finish_non_exhaustive()
    }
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
        Self::open_inner(dir, cap_bytes, true)
    }

    fn open_inner(dir: &Path, cap_bytes: u64, general: bool) -> Result<Self> {
        use std::os::unix::fs::PermissionsExt;
        std::fs::create_dir_all(dir)
            .with_context(|| format!("creating capture directory {}", dir.display()))?;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))
            .with_context(|| format!("restricting capture directory {} to 0700", dir.display()))?;
        // Continue sequence numbers AND on-disk compressed byte totals after
        // files a previous boot left in the same directory: a reset sequence
        // would collide with `create_new`, and resetting `written` to 0 would
        // let each restart add another full cap to a long-lived directory.
        let (seq, written) = scan_existing_captures(dir, "capture-")?;
        let (failure_seq, failure_written) = scan_existing_captures(dir, "failure-")?;
        let disabled = cap_bytes > 0 && written >= cap_bytes;
        let host = hostname();
        let state = Arc::new(Mutex::new(CaptureState {
            written,
            seq,
            disabled,
            failure_written,
            failure_seq,
            failure_budget_warned: false,
        }));
        let worker = if general && !disabled {
            Some(CaptureWorker::spawn(
                dir.to_path_buf(),
                cap_bytes,
                host.clone(),
                Arc::clone(&state),
            )?)
        } else {
            None
        };
        Ok(Self {
            dir: dir.to_path_buf(),
            max_body_bytes: MAX_CAPTURE_BODY_BYTES,
            host,
            state,
            worker,
        })
    }

    /// A collector that writes only failure bundles. `--request-log` alone
    /// creates one beside the log, so a native tool parse failure still leaves
    /// a replayable body and completion without the general capture flag.
    pub(crate) fn failures_only(dir: &Path) -> Result<Self> {
        Self::open_inner(dir, CAPTURE_DEFAULT_BYTES, false)
    }

    /// Wait until every general capture accepted before this call has been
    /// encoded and written (or skipped by the worker). Failure bundles are
    /// synchronous and need no flush. The installed world can outlive all ranks.
    pub(crate) fn flush(&self) {
        if let Some(worker) = &self.worker {
            let budget = &worker.budget;
            let mut used = budget.outstanding.lock().unwrap();
            while used.jobs != 0 {
                used = budget.changed.wait(used).unwrap();
            }
        }
    }

    /// Capture one request body, if it is a replayable OpenAI chat request.
    ///
    /// A non-chat route, a body that is not a JSON object with a non-empty
    /// `messages` array, and a boot past the byte cap are all silent skips:
    /// capture is an observation, and refusing a served request because its
    /// copy could not be written would be a behaviour change.
    pub(crate) fn capture(&self, request: CaptureRequest<'_>) {
        let Some(worker) = &self.worker else {
            return;
        };
        if !matches!(request.method, "POST" | "post") {
            return;
        }
        let route = request.path.split('?').next().unwrap_or(request.path);
        if crate::serve::canonical_route(route) != "/v1/chat/completions" {
            return;
        }
        // Bound raw uncompressed work before JSON parsing and gzip encoding so
        // an oversized body never stalls the serve path.
        if request.body.len() as u64 > self.max_body_bytes {
            return;
        }
        let captured_at_ms = now_ms();
        let Some(reservation) = worker.budget.reserve(request.body.len()) else {
            return;
        };
        let job = CaptureJob {
            _reservation: reservation,
            captured_at_ms,
            body: request.body.to_vec(),
            model: request.model.to_string(),
            fallback_max_tokens: request.fallback_max_tokens,
            session: crate::serve_log::session_header(request.headers).map(str::to_owned),
        };
        // Only Drop takes the sender. A disconnected writer has stopped capture.
        let _ = worker.sender.as_ref().unwrap().send(job);
    }
}

/// Worker-side half of general capture: unchanged parse/validate/trace/cap
/// semantics, run off the serving threads and serialized by `CaptureState`.
fn write_queued_capture(
    dir: &Path,
    cap_bytes: u64,
    host: &str,
    state: &Mutex<CaptureState>,
    job: &CaptureJob,
) {
    let Ok(mut body) = serde_json::from_slice::<serde_json::Value>(&job.body) else {
        return;
    };
    let max_tokens = body
        .get("max_tokens")
        .or_else(|| body.get("max_completion_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(job.fallback_max_tokens);
    let messages = match body
        .as_object_mut()
        .and_then(|object| object.remove("messages"))
    {
        Some(serde_json::Value::Array(messages)) if !messages.is_empty() => messages,
        _ => return,
    };
    let trace = replay_trace_parts(
        host,
        &job.model,
        max_tokens,
        messages,
        take_trace_request(&mut body),
        job.session.as_deref(),
        job.captured_at_ms,
    );
    let encoded = match encode_trace_gz(&trace) {
        Ok(encoded) => encoded,
        Err(error) => {
            let mut state = match state.lock() {
                Ok(state) => state,
                Err(poisoned) => poisoned.into_inner(),
            };
            state.disabled = true;
            crate::serve_log::err(format_args!(
                "[  warn  ] Capture.  disabled: encode: {error:#}"
            ));
            return;
        }
    };
    let written_bytes = encoded.len() as u64;
    let mut state = match state.lock() {
        Ok(state) => state,
        Err(poisoned) => poisoned.into_inner(),
    };
    if cap_bytes > 0 && state.written.saturating_add(written_bytes) > cap_bytes {
        state.disabled = true;
        crate::serve_log::err(format_args!(
            "[  warn  ] Capture.  byte cap {cap_bytes} reached; request capture stops"
        ));
        return;
    }
    let seq = state.seq + 1;
    let name = format!("capture-{seq:06}.json.gz");
    let path = dir.join(&name);
    if let Err(error) = write_encoded_trace(&path, &encoded) {
        state.disabled = true;
        crate::serve_log::err(format_args!(
            "[  warn  ] Capture.  disabled: write {}: {error:#}",
            path.display()
        ));
        return;
    }
    state.seq = seq;
    state.written = state.written.saturating_add(written_bytes);
    state.disabled = cap_bytes > 0 && state.written >= cap_bytes;
}

impl RequestCapture {
    /// Capture a request whose native tool call failed to parse: its body in
    /// the replay trace, plus the raw visible completion and generated token IDs under `source`.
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
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn capture_failure(
        &self,
        model: &str,
        req: &serde_json::Value,
        max_tokens: u64,
        raw_completion: &str,
        generated_token_ids: &[u32],
        error_class: &str,
        request_id: &str,
        session: Option<&str>,
        frame_outcome: Option<&str>,
        token_provenance: Option<&TokenProvenanceLog>,
    ) -> Option<String> {
        let messages = req.get("messages").and_then(|v| v.as_array())?;
        if messages.is_empty() {
            return None;
        }
        {
            let mut state = match self.state.lock() {
                Ok(state) => state,
                Err(poisoned) => poisoned.into_inner(),
            };
            if state.failure_written >= FAILURE_CAPTURE_BYTES {
                if !state.failure_budget_warned {
                    state.failure_budget_warned = true;
                    crate::serve_log::err(format_args!(
                        "[  warn  ] Capture.  failure budget {} reached; failure bundles stop",
                        FAILURE_CAPTURE_BYTES
                    ));
                }
                return None;
            }
        }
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
        trace["source"]["generated_token_ids"] = serde_json::json!(generated_token_ids);
        trace["source"]["request_id"] = serde_json::json!(request_id);
        trace["source"]["frame_outcome"] = serde_json::json!(frame_outcome);
        if let Some(prov) = token_provenance.filter(|p| !p.is_empty()) {
            trace["source"]["token_provenance"] = prov.to_json(generated_token_ids.len());
        }
        let encoded = match encode_trace_gz(&trace) {
            Ok(encoded) => encoded,
            Err(error) => {
                crate::serve_log::err(format_args!(
                    "[  warn  ] Capture.  failure bundle not encoded: {error:#}"
                ));
                return None;
            }
        };
        let written_bytes = encoded.len() as u64;
        let mut state = match self.state.lock() {
            Ok(state) => state,
            Err(poisoned) => poisoned.into_inner(),
        };
        if state.failure_written.saturating_add(written_bytes) > FAILURE_CAPTURE_BYTES {
            if !state.failure_budget_warned {
                state.failure_budget_warned = true;
                crate::serve_log::err(format_args!(
                    "[  warn  ] Capture.  failure budget {} reached; failure bundles stop",
                    FAILURE_CAPTURE_BYTES
                ));
            }
            return None;
        }
        let seq = state.failure_seq + 1;
        let name = format!("failure-{seq:06}.json.gz");
        let path = self.dir.join(&name);
        if let Err(error) = write_encoded_trace(&path, &encoded) {
            crate::serve_log::err(format_args!(
                "[  warn  ] Capture.  failure bundle not written {}: {error:#}",
                path.display()
            ));
            return None;
        }
        state.failure_seq = seq;
        state.failure_written = state.failure_written.saturating_add(written_bytes);
        Some(name)
    }
}

/// The `ember-agent-replay/1` trace `tools/agent-replay/replay.py` loads.
///
/// `request` is the trace-wide part: only the recorded controls the replay
/// understands, never per-request sampling (the replay owns that). `turns` has
/// one turn because Ember sees one request at a time; a recorder in front
/// still groups several captured requests into a session trace.
const TRACE_KEYS: [&str; 7] = [
    "tools",
    "thinking",
    "reasoning_effort",
    "chat_template_kwargs",
    "parallel_tool_calls",
    "tool_choice",
    "response_format",
];

/// Move the replayable request controls out of a parsed body without cloning
/// large prompt/tool values.
fn take_trace_request(body: &mut serde_json::Value) -> serde_json::Map<String, serde_json::Value> {
    let mut request = serde_json::Map::new();
    if let Some(object) = body.as_object_mut() {
        for key in TRACE_KEYS {
            if let Some(value) = object.remove(key) {
                request.insert(key.to_string(), value);
            }
        }
    }
    request
}

fn replay_trace(
    host: &str,
    model: &str,
    max_tokens: u64,
    messages: &[serde_json::Value],
    body: &serde_json::Value,
    session: Option<&str>,
) -> serde_json::Value {
    let mut request = serde_json::Map::new();
    for key in TRACE_KEYS {
        if let Some(value) = body.get(key) {
            request.insert(key.to_string(), value.clone());
        }
    }
    replay_trace_parts(
        host,
        model,
        max_tokens,
        messages.to_vec(),
        request,
        session,
        now_ms(),
    )
}

fn replay_trace_parts(
    host: &str,
    model: &str,
    max_tokens: u64,
    messages: Vec<serde_json::Value>,
    request: serde_json::Map<String, serde_json::Value>,
    session: Option<&str>,
    captured_at_ms: u64,
) -> serde_json::Value {
    use serde_json::{Map, Value};
    let mut source = Map::new();
    source.insert("harness".to_string(), Value::from("ember-capture"));
    source.insert("provider".to_string(), Value::from("ember"));
    source.insert("model".to_string(), Value::from(model));
    source.insert("host".to_string(), Value::from(host));
    source.insert(
        "session".to_string(),
        session.map_or(Value::Null, Value::from),
    );
    source.insert("captured_at_ms".to_string(), Value::from(captured_at_ms));
    let mut turn = Map::new();
    turn.insert("messages".to_string(), Value::Array(messages));
    turn.insert("max_tokens".to_string(), Value::from(max_tokens));
    let mut root = Map::new();
    root.insert("schema".to_string(), Value::from("ember-agent-replay/1"));
    root.insert(
        "id".to_string(),
        Value::from(format!("capture-{captured_at_ms}")),
    );
    root.insert("api".to_string(), Value::from("openai-chat"));
    root.insert("source".to_string(), Value::Object(source));
    root.insert("request".to_string(), Value::Object(request));
    root.insert("turns".to_string(), Value::Array(vec![Value::Object(turn)]));
    Value::Object(root)
}

fn encode_trace_gz(trace: &serde_json::Value) -> Result<Vec<u8>> {
    use flate2::write::GzEncoder;
    use flate2::Compression;
    let mut encoder = GzEncoder::new(Vec::new(), Compression::fast());
    // Coalesce small JSON writes without materializing a second complete trace.
    {
        let mut buffer = std::io::BufWriter::with_capacity(32 * 1024, &mut encoder);
        serde_json::to_writer(&mut buffer, trace).context("encoding capture trace")?;
        buffer
            .into_inner()
            .map_err(|e| e.into_error())
            .context("compressing capture trace")?;
    }
    encoder.finish().context("finishing capture trace")
}

fn write_encoded_trace(path: &Path, encoded: &[u8]) -> Result<()> {
    use std::os::unix::fs::OpenOptionsExt;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
        .with_context(|| format!("creating {}", path.display()))?;
    file.write_all(encoded)
        .with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

/// The largest `prefix<digits>.json.gz` sequence and cumulative compressed
/// byte size already on disk in `dir`. Fails closed on directory read or
/// matching-entry metadata errors so a restart never resets `written`/`seq`
/// to `0` and silently bypasses the on-disk byte cap.
fn scan_existing_captures(dir: &Path, prefix: &str) -> Result<(u64, u64)> {
    let entries = std::fs::read_dir(dir)
        .with_context(|| format!("scanning capture directory {}", dir.display()))?;
    let mut max_seq = 0u64;
    let mut total_bytes = 0u64;
    for entry in entries {
        let entry = entry
            .with_context(|| format!("reading entry in capture directory {}", dir.display()))?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        let Some(digits) = name
            .strip_prefix(prefix)
            .and_then(|s| s.strip_suffix(".json.gz"))
        else {
            continue;
        };
        let Ok(seq) = digits.parse::<u64>() else {
            continue;
        };
        max_seq = max_seq.max(seq);
        let path = entry.path();
        let meta = std::fs::metadata(&path)
            .with_context(|| format!("reading metadata for {}", path.display()))?;
        total_bytes = total_bytes.saturating_add(meta.len());
    }
    Ok((max_seq, total_bytes))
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
            "ember-dogfood-{tag}-{}-{}",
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
            rank: 0,
            exec_mode: None,
            prefix_source: "local",
            prefix_miss_reason: None,
            peer_best_tokens: None,
            peer_best_rank: None,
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
    fn request_log_records_rank_exec_mode_and_prefix_attribution() {
        let dir = temp_dir("prefix-attr");
        let path = dir.join("requests.jsonl");
        let log = RequestLog::for_test(&path, REQUEST_LOG_ROTATE_BYTES, "super").expect("open log");
        let mut extras = crate::serve_log::RequestExtras::answered("dsv41");
        extras.exec_mode = Some("wide");
        extras.prefix_source = "none";
        extras.prefix_miss_reason = Some("peer_held");
        extras.peer_best_tokens = Some(5_376);
        extras.peer_best_rank = Some(2);
        let record = crate::serve_log::RequestRecord {
            rank: 3,
            id: "chatcmpl-attr",
            prompt: 5_752,
            cached: 0,
            prefill: 5_752,
            prefill_us: 120_000,
            prefill_measured: true,
            join_runnable: 1,
            queue_us: 5_000,
            ttft_us: 125_000,
            ttft_measured: true,
            first_content_us: 125_000,
            first_content_measured: true,
            out: 40,
            decode_us: 800_000,
            width_min: 4,
            width_max: 4,
            gate_degrades: 0,
            gate_degrade_reason: None,
            finish: "tool_calls",
            extras,
            internal: false,
        };
        log.append_record(&record);
        let line = std::fs::read_to_string(&path).expect("read log");
        let value: serde_json::Value = serde_json::from_str(line.trim()).expect("valid json");
        assert_eq!(value["schema"], REQUEST_LOG_SCHEMA);
        assert_eq!(value["rank"], 3);
        assert_eq!(value["exec_mode"], "wide");
        assert_eq!(value["prefix_source"], "none");
        assert_eq!(value["prefix_miss_reason"], "peer_held");
        assert_eq!(value["peer_best_tokens"], 5_376);
        assert_eq!(value["peer_best_rank"], 2);
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn capture_cap_zero_is_unlimited_and_captures_unversioned_chat_route() {
        let dir = temp_dir("unlimited");
        let capture = RequestCapture::open(&dir, capture_cap_bytes(0)).expect("open unlimited");
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let payload: String = (0..2048)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                char::from(b'!' + (x % 90) as u8)
            })
            .collect();
        let body = serde_json::to_vec(&serde_json::json!({
            "messages": [{"role": "user", "content": payload}],
        }))
        .expect("body");
        // Both `/v1/chat/completions` and hosted-style `/chat/completions`
        // capture without tripping any byte cap when `--capture-max-mib 0`.
        for path in ["/v1/chat/completions", "/chat/completions"] {
            capture.capture(CaptureRequest {
                method: "POST",
                path,
                body: &body,
                headers: "",
                model: "m",
                fallback_max_tokens: 16,
            });
        }
        capture.flush();
        assert_eq!(std::fs::read_dir(&dir).expect("dir").count(), 2);
        assert!(!capture.state.lock().unwrap().disabled);
        let reopened = RequestCapture::open(&dir, 0).expect("reopen unlimited");
        assert!(!reopened.state.lock().unwrap().disabled);
        assert_eq!(reopened.state.lock().unwrap().seq, 2);
        assert_eq!(CAPTURE_DEFAULT_MIB, 8_192);
        assert_eq!(CAPTURE_DEFAULT_BYTES, 8_192 << 20);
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
            headers: "X-Agent-Replay-Session: sess-1\r\n",
            model: "replay-model",
            fallback_max_tokens: 99,
        });
        capture.flush();
        let files: Vec<PathBuf> = std::fs::read_dir(&dir)
            .expect("capture dir")
            .map(|entry| entry.expect("entry").path())
            .collect();
        assert_eq!(files.len(), 1, "one trace for one request: {files:?}");
        let file = std::fs::File::open(&files[0]).expect("trace file");
        let mut decoder = flate2::read::GzDecoder::new(file);
        let trace: serde_json::Value =
            serde_json::from_reader(&mut decoder).expect("gzip JSON trace");
        assert_eq!(trace["schema"], "ember-agent-replay/1");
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

        // A highly compressible 4 KiB request compresses well under the 1 KiB
        // compressed-byte cap and MUST be captured (charging compressed bytes
        // on disk rather than uncompressed `request.body.len()`).
        let compressible = serde_json::json!({
            "messages": [{"role": "user", "content": "x".repeat(4096)}],
        });
        let bytes = serde_json::to_vec(&compressible).expect("body");
        assert!(bytes.len() > 1024);
        capture.capture(CaptureRequest {
            method: "POST",
            path: "/v1/chat/completions",
            body: &bytes,
            headers: "",
            model: "replay-model",
            fallback_max_tokens: 1,
        });
        capture.flush();
        let disk_bytes: u64 = std::fs::read_dir(&dir)
            .expect("capture dir")
            .map(|entry| entry.expect("entry").metadata().expect("meta").len())
            .sum();
        let files = std::fs::read_dir(&dir).expect("capture dir").count();
        assert_eq!(files, 2, "compressible body fits under compressed cap");
        assert_eq!(
            capture.state.lock().unwrap().written,
            disk_bytes,
            "budget tracks exact compressed bytes written on disk"
        );

        // An incompressible request whose gzip size pushes past the 1 KiB cap
        // is refused without writing a third file and disables capture.
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let incompressible: String = (0..2048)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                char::from(b'!' + (x % 90) as u8)
            })
            .collect();
        let bigger = serde_json::json!({
            "messages": [{"role": "user", "content": incompressible}],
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
        capture.flush();
        let files = std::fs::read_dir(&dir).expect("capture dir").count();
        assert_eq!(files, 2, "the compressed cap refuses the oversized file");
        assert!(capture.state.lock().unwrap().disabled);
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
        let mut prov = TokenProvenanceLog::new(true);
        prov.record_non_spec(ProvenanceMode::Prefill, 0, 1, Some(true));
        prov.record_mtp(MtpStepProvenance {
            mode: ProvenanceMode::WideSplit,
            start_offset: 1,
            published_len: 3,
            published_usage: &[],
            offered: 2,
            accepted: 2,
            sa_offers: Some((1, 1)),
            mask_active: Some(true),
        });
        let name = capture
            .capture_failure(
                "m",
                &req,
                8,
                "call bash<tool name=\"bash\"",
                &[0, 151_645, 151_645, u32::MAX],
                "native_tool_parse",
                "chatcmpl-join",
                Some("cell/s1"),
                Some("error"),
                Some(&prov),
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
        assert_eq!(
            trace["source"]["generated_token_ids"],
            serde_json::json!([0, 151_645, 151_645, u32::MAX])
        );
        assert_eq!(
            trace["source"]["token_provenance"]["summary"]["total_tokens"],
            4
        );
        assert_eq!(
            trace["source"]["token_provenance"]["summary"]["sa_tail_tokens"],
            1
        );
        assert_eq!(
            trace["source"]["token_provenance"]["summary"]["dspark_tokens"],
            1
        );
        assert_eq!(
            trace["source"]["token_provenance"]["steps"]
                .as_array()
                .map(Vec::len),
            Some(2)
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
        let disk_bytes = files[0].metadata().expect("meta").len();
        assert_eq!(
            capture.state.lock().unwrap().failure_written,
            disk_bytes,
            "failure budget tracks exact compressed bytes written on disk"
        );
        // Re-opening the same directory carries forward existing failure_written and failure_seq.
        let reopened = RequestCapture::failures_only(&dir).expect("reopen failure collector");
        {
            let st = reopened.state.lock().unwrap();
            assert_eq!(st.failure_seq, 1);
            assert_eq!(st.failure_written, disk_bytes);
        }
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn capture_open_preserves_disk_bytes_across_restart_and_enforces_raw_body_bound() {
        let dir = temp_dir("restart-and-bound");
        let mut capture = RequestCapture::open(&dir, 1024).expect("open capture");
        assert_eq!(capture.max_body_bytes, MAX_CAPTURE_BODY_BYTES);

        // Oversized uncompressed body is skipped before JSON parse / gzip,
        // without disabling capture for normal subsequent requests.
        capture.max_body_bytes = 256;
        let huge = serde_json::to_vec(&serde_json::json!({
            "messages": [{"role": "user", "content": "z".repeat(512)}],
        }))
        .expect("huge body");
        assert!(huge.len() > 256);
        capture.capture(CaptureRequest {
            method: "POST",
            path: "/v1/chat/completions",
            body: &huge,
            headers: "",
            model: "replay-model",
            fallback_max_tokens: 1,
        });
        assert_eq!(std::fs::read_dir(&dir).expect("dir").count(), 0);
        assert!(!capture.state.lock().unwrap().disabled);

        // Normal body captures cleanly.
        capture.max_body_bytes = MAX_CAPTURE_BODY_BYTES;
        let small = serde_json::to_vec(&serde_json::json!({
            "messages": [{"role": "user", "content": "hello"}],
        }))
        .expect("small body");
        capture.capture(CaptureRequest {
            method: "POST",
            path: "/v1/chat/completions",
            body: &small,
            headers: "",
            model: "replay-model",
            fallback_max_tokens: 1,
        });
        capture.flush();
        let first_bytes = capture.state.lock().unwrap().written;
        assert!(first_bytes > 0);

        // Restarting against the same directory restores `seq` and `written`,
        // and starts disabled when existing files already meet the cap.
        let reopened = RequestCapture::open(&dir, first_bytes).expect("reopen at exact cap");
        {
            let st = reopened.state.lock().unwrap();
            assert_eq!(st.seq, 1);
            assert_eq!(st.written, first_bytes);
            assert!(st.disabled, "existing on-disk bytes already met cap");
        }
        reopened.capture(CaptureRequest {
            method: "POST",
            path: "/v1/chat/completions",
            body: &small,
            headers: "",
            model: "replay-model",
            fallback_max_tokens: 1,
        });
        assert_eq!(
            std::fs::read_dir(&dir).expect("dir").count(),
            1,
            "restart must not add another full cap on top of existing files"
        );
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn failure_capture_charges_generated_ids_before_writing() {
        let dir = temp_dir("failure-budget");
        let capture = RequestCapture::failures_only(&dir).expect("failure collector");
        let req = serde_json::json!({"messages": [{"role": "user", "content": "test"}]});
        let body_len = serde_json::to_vec(&req).unwrap().len() as u64;
        // Room for the request and a binary u32, but not "[4294967295]".
        capture.state.lock().unwrap().failure_written = FAILURE_CAPTURE_BYTES - body_len - 4;
        assert!(capture
            .capture_failure(
                "m",
                &req,
                1,
                "",
                &[u32::MAX],
                "parse",
                "id",
                None,
                None,
                None
            )
            .is_none());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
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

    #[test]
    fn capture_waits_for_body_and_job_capacity_without_losing_the_request() {
        let dir = temp_dir("backpressure");
        let capture = RequestCapture::open(&dir, 0).unwrap();
        let budget = &capture.worker.as_ref().unwrap().budget;
        for (jobs, bytes) in [(1, CAPTURE_MAX_QUEUED_BODY_BYTES), (CAPTURE_QUEUE_DEPTH, 1)] {
            let held: Vec<_> = (0..jobs).map(|_| budget.reserve(bytes).unwrap()).collect();
            let (tx, rx) = mpsc::channel();
            budget.outstanding.lock().unwrap().on_wait = Some(tx);
            std::thread::scope(|scope| {
                let producer = scope.spawn(|| {
                    capture.capture(CaptureRequest {
                        method: "POST",
                        path: "/v1/chat/completions",
                        body: br#"{"messages":[{"role":"user","content":"waiting"}]}"#,
                        headers: "",
                        model: "replay-model",
                        fallback_max_tokens: 7,
                    });
                });
                let waited = rx.recv_timeout(std::time::Duration::from_secs(30));
                drop(held);
                producer.join().unwrap();
                waited.expect("producer waited for capacity");
            });
            capture.flush();
        }
        for seq in 1..=2 {
            let file = std::fs::File::open(dir.join(format!("capture-{seq:06}.json.gz"))).unwrap();
            let trace: serde_json::Value =
                serde_json::from_reader(flate2::read::GzDecoder::new(file)).unwrap();
            assert_eq!(trace["turns"][0]["messages"][0]["content"], "waiting");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn buffered_fast_gzip_preserves_large_and_escaped_replay_fields() {
        let trace = serde_json::json!({
            "schema": "ember-agent-replay/1",
            "turns": [{"messages": [{"role": "user", "content": "capture \u{2603}\n\"".repeat(8192)}]}],
        });
        let encoded = encode_trace_gz(&trace).unwrap();
        let mut decoder = flate2::read::GzDecoder::new(encoded.as_slice());
        let decoded: serde_json::Value = serde_json::from_reader(&mut decoder).unwrap();
        assert_eq!(decoded, trace);
    }

    #[test]
    fn capture_worker_preserves_order_and_replays_concurrent_bodies() {
        let dir = temp_dir("worker-concurrent");
        let capture = Arc::new(RequestCapture::open(&dir, 0).expect("open capture"));
        let mut threads = Vec::new();
        for index in 0..8 {
            let capture = Arc::clone(&capture);
            threads.push(std::thread::spawn(move || {
                let body = serde_json::to_vec(&serde_json::json!({
                    "messages": [{"role": "user", "content": format!("worker-{index}")}],
                    "max_tokens": index + 1,
                }))
                .expect("body");
                capture.capture(CaptureRequest {
                    method: "POST",
                    path: "/v1/chat/completions",
                    body: &body,
                    headers: &format!("X-Agent-Replay-Session: sess-{index}\r\n"),
                    model: "replay-model",
                    fallback_max_tokens: 99,
                });
            }));
        }
        for thread in threads {
            thread.join().expect("capture thread");
        }
        capture.flush();
        let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
            .expect("capture dir")
            .map(|entry| entry.expect("entry").path())
            .collect();
        files.sort();
        assert_eq!(files.len(), 8, "every queued capture is written once");
        for (index, path) in files.iter().enumerate() {
            assert_eq!(
                path.file_name().unwrap().to_str().unwrap(),
                format!("capture-{:06}.json.gz", index + 1)
            );
            let file = std::fs::File::open(path).expect("trace file");
            let mut decoder = flate2::read::GzDecoder::new(file);
            let trace: serde_json::Value =
                serde_json::from_reader(&mut decoder).expect("gzip JSON trace");
            assert_eq!(trace["schema"], "ember-agent-replay/1");
            assert_eq!(trace["turns"][0]["messages"].as_array().unwrap().len(), 1);
            let session = trace["source"]["session"].as_str().expect("session");
            let expected = session.strip_prefix("sess-").expect("session prefix");
            let max_tokens: u64 = expected.parse::<u64>().expect("session index") + 1;
            assert_eq!(trace["turns"][0]["max_tokens"], max_tokens);
        }
        assert_eq!(capture.state.lock().unwrap().seq, 8);
        assert_eq!(
            capture
                .worker
                .as_ref()
                .unwrap()
                .budget
                .outstanding
                .lock()
                .unwrap()
                .bytes,
            0
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn capture_worker_drop_drains_queued_captures_and_skips_invalid_bodies() {
        let dir = temp_dir("worker-drop-drain");
        {
            let capture = RequestCapture::open(&dir, 0).expect("open capture");
            for body in [
                b"not json".as_slice(),
                b"{\"messages\":[]}".as_slice(),
                br#"{"messages":[{"role":"user","content":"drain"}]}"#.as_slice(),
            ] {
                capture.capture(CaptureRequest {
                    method: "POST",
                    path: "/v1/chat/completions",
                    body,
                    headers: "",
                    model: "replay-model",
                    fallback_max_tokens: 3,
                });
            }
            // No explicit flush: dropping the collector must drain the worker.
        }
        let files: Vec<PathBuf> = std::fs::read_dir(&dir)
            .expect("capture dir")
            .map(|entry| entry.expect("entry").path())
            .collect();
        assert_eq!(files.len(), 1, "only the valid body is written: {files:?}");
        assert_eq!(
            files[0].file_name().unwrap().to_str().unwrap(),
            "capture-000001.json.gz"
        );
        let file = std::fs::File::open(&files[0]).expect("trace file");
        let mut decoder = flate2::read::GzDecoder::new(file);
        let trace: serde_json::Value = serde_json::from_reader(&mut decoder).expect("trace");
        assert_eq!(trace["turns"][0]["messages"][0]["content"], "drain");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn capture_worker_preserves_sequential_enqueue_order() {
        let dir = temp_dir("worker-sequential");
        let capture = RequestCapture::open(&dir, 0).expect("open capture");
        let count = 3 * CAPTURE_QUEUE_DEPTH;
        for index in 0..count {
            let body = serde_json::to_vec(&serde_json::json!({
                "messages": [{"role": "user", "content": format!("seq-{index}")}],
                "max_tokens": 10 + index,
            }))
            .expect("body");
            let headers = format!("X-Agent-Replay-Session: seq-{index}\r\n");
            capture.capture(CaptureRequest {
                method: "POST",
                path: "/v1/chat/completions",
                body: &body,
                headers: &headers,
                model: "replay-model",
                fallback_max_tokens: 99,
            });
        }
        capture.flush();
        let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
            .expect("capture dir")
            .map(|entry| entry.expect("entry").path())
            .collect();
        files.sort();
        assert_eq!(files.len(), count, "backlog must not drop valid captures");
        for (index, path) in files.iter().enumerate() {
            let index = index as u64;
            assert_eq!(
                path.file_name().unwrap().to_str().unwrap(),
                format!("capture-{:06}.json.gz", index + 1)
            );
            let file = std::fs::File::open(path).expect("trace file");
            let mut decoder = flate2::read::GzDecoder::new(file);
            let trace: serde_json::Value =
                serde_json::from_reader(&mut decoder).expect("gzip JSON trace");
            assert_eq!(
                trace["turns"][0]["messages"][0]["content"],
                format!("seq-{index}"),
                "FIFO order must match the enqueue order"
            );
            assert_eq!(trace["source"]["session"], format!("seq-{index}"));
            assert_eq!(trace["turns"][0]["max_tokens"], 10 + index);
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn scan_existing_captures_fails_closed_on_unreadable_dir_or_entry_metadata() {
        let dir = temp_dir("scan-fail-closed");
        std::fs::create_dir_all(&dir).expect("create dir");

        // Passing a non-directory path fails closed rather than returning (0, 0).
        let file_path = dir.join("not-a-dir");
        std::fs::write(&file_path, b"x").expect("write marker file");
        assert!(
            scan_existing_captures(&file_path, "capture-").is_err(),
            "read_dir error must fail closed"
        );

        // A dangling symlink matching `capture-<digits>.json.gz` causes
        // `std::fs::metadata(&path)` (which follows links, unlike
        // `DirEntry::metadata()`) to fail even when running as root and must
        // fail closed instead of dropping the file's bytes from `written`.
        let broken = dir.join("capture-000007.json.gz");
        std::os::unix::fs::symlink(dir.join("missing-target.json.gz"), &broken)
            .expect("create dangling symlink");
        assert!(
            scan_existing_captures(&dir, "capture-").is_err(),
            "matching entry metadata error must fail closed"
        );
        assert!(
            RequestCapture::open(&dir, 1024).is_err(),
            "RequestCapture::open must propagate scan_existing_captures error"
        );
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn failure_capture_warns_once_on_restart_already_full_pre_encode_guard() {
        let dir = temp_dir("failure-already-full-warn");
        let capture = RequestCapture::failures_only(&dir).expect("failure collector");
        let req = serde_json::json!({"messages": [{"role": "user", "content": "test"}]});
        // Simulate restarting against a directory already at FAILURE_CAPTURE_BYTES.
        {
            let mut st = capture.state.lock().unwrap();
            st.failure_written = FAILURE_CAPTURE_BYTES;
            assert!(!st.failure_budget_warned);
        }
        assert!(capture
            .capture_failure("m", &req, 1, "", &[1], "parse", "id-1", None, None, None)
            .is_none());
        assert!(
            capture.state.lock().unwrap().failure_budget_warned,
            "pre-encode guard must emit operator warning on restart-already-full path"
        );
        // Subsequent failures remain dropped without writing any file.
        assert!(capture
            .capture_failure("m", &req, 1, "", &[1], "parse", "id-2", None, None, None)
            .is_none());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        std::fs::remove_dir_all(dir).ok();
    }
}
