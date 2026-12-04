//! The bounded in-memory digest served at `GET /v1/ember/digest`.
//!
//! The request log (`--request-log`) answers the same questions from a file
//! only the serving account can read. This digest holds the same counts in
//! bounded memory so a client with a valid bearer can read the fleet's
//! numbers without the operator's help. It never reads the log, never holds
//! prompt or completion text, and allocates nothing on the common per-request
//! path: the counters are plain `u64` fields on the dispatch thread, the
//! class maps have a fixed alphabet, and a session name is looked up by
//! `&str` and only allocated when it is new. The one exception is a session
//! name longer than [`MAX_SESSION_NAME_BYTES`]: it is truncated into a new
//! `String` on every request with that name, because the map key is the
//! truncated name. Names that long are rare; the cost measurement uses a
//! short one and does not include that path.
//!
//! Space is bounded three ways:
//! * sixty one-minute windows for the last-hour figures;
//! * at most [`MAX_DIGEST_SESSIONS`] session names, each truncated to
//!   [`MAX_SESSION_NAME_BYTES`] bytes; once full, the session with the fewest
//!   requests is evicted;
//! * class labels come from a fixed alphabet (the request log's error
//!   classes, a bounded `http_<status>` fallback for a record with a status
//!   and no class, and the gate-degrade reasons), so their maps cannot grow
//!   with traffic. A request refused before it gets a record (auth, bad body)
//!   never reaches the digest; `/metrics` still counts it.
//!
//! Percentiles are read from the same fixed-bucket histograms `/metrics`
//! exposes, so a p50 is the upper bound of the bucket that holds the middle
//! sample (the digest is a bucket resolution, not an exact order statistic).
//!
//! TTFT has two clocks. `first_token_ms_*` is admission to the first published
//! token of any kind; `first_content_ms_*` is admission to the first answer
//! content publication, which a reasoning preamble can delay because it
//! publishes tokens first. The client's first-token/first-content summary uses
//! the same names.

use std::collections::BTreeMap;
use std::time::Instant;

use super::metrics::{Histogram, REQUEST_TOKENS_PER_SECOND_BUCKETS, TTFT_BUCKETS};

/// How many one-minute windows the last-hour figures cover.
pub(crate) const DIGEST_MINUTES: usize = 60;
/// The session-name bound. `top_sessions` only ever returns ten.
pub(crate) const MAX_DIGEST_SESSIONS: usize = 256;
/// A session name longer than this is truncated. The header is free text on
/// the wire, so the digest must not let it name an unbounded map key.
pub(crate) const MAX_SESSION_NAME_BYTES: usize = 64;
/// Maximum number of sessions reported per window.
pub(crate) const TOP_SESSIONS: usize = 10;

/// The boot facts a digest response repeats. They do not change after the
/// listener starts.
#[derive(Debug, Clone, Default)]
pub(crate) struct DigestBoot {
    pub(crate) model: String,
    pub(crate) rank: usize,
    pub(crate) degree: usize,
    pub(crate) build_commit: Option<String>,
    pub(crate) flags: serde_json::Value,
}

/// One session's counters. Boot totals stay for the whole process; the ring
/// holds the same counts per minute so the last-hour top ten can be computed
/// without a second map.
#[derive(Debug, Clone)]
struct SessionTotals {
    requests: u64,
    errors: u64,
    prompt_tokens: u64,
    completion_tokens: u64,
    /// Whether this session's most recent turn failed a native tool frame.
    /// The digest's "sessions whose last turn was one" gauge reads it for the
    /// boot window; the minute ring answers the same question for the hour.
    last_tool_failure: bool,
    minutes: [SessionMinute; DIGEST_MINUTES],
    /// The absolute minute stored in each `minutes[slot]`, or `u64::MAX` when
    /// untouched. Lets [`Digest::advance`] stay O(1) instead of clearing every
    /// session ring on each minute rollover.
    slot_minute: [u64; DIGEST_MINUTES],
}

#[derive(Debug, Clone, Copy, Default)]
struct SessionMinute {
    requests: u64,
    errors: u64,
    prompt_tokens: u64,
    completion_tokens: u64,
    /// Whether the last turn in this minute failed a native tool frame.
    last_tool_failure: bool,
}

impl Default for SessionTotals {
    fn default() -> Self {
        Self {
            requests: 0,
            errors: 0,
            prompt_tokens: 0,
            completion_tokens: 0,
            last_tool_failure: false,
            minutes: [SessionMinute::default(); DIGEST_MINUTES],
            slot_minute: [u64::MAX; DIGEST_MINUTES],
        }
    }
}

/// Counters shared by the boot window and one minute window.
#[derive(Debug, Clone, Default)]
struct Totals {
    requests: u64,
    prompt_tokens: u64,
    cached_tokens: u64,
    completion_tokens: u64,
    errors: u64,
    anomalies: u64,
    /// Turns whose request declared at least one client tool.
    tool_turns: u64,
    /// Turns whose native tool frame or call failed, by class.
    tool_failures: u64,
    tool_failures_by_class: BTreeMap<&'static str, u64>,
    /// Requests whose prompt was restored from the session cache (cached > 0).
    turn_resume_hits: u64,
    /// Requests admitted on the `--exact-continue` policy with a restored
    /// prefix. Only meaningful when the boot flag is on; the renderer omits
    /// the key on a boot that does not have the flag.
    reply_continue_hits: u64,
    errors_by_class: BTreeMap<&'static str, u64>,
    anomalies_by_class: BTreeMap<&'static str, u64>,
}

/// One minute of history, with the two percentiles the digest reports.
#[derive(Debug, Clone, Default)]
struct MinuteWindow {
    totals: Totals,
    first_token_seconds: Histogram<12>,
    first_content_seconds: Histogram<12>,
    decode_tokens_per_second: Histogram<11>,
}

/// The process's request digest. `Default` starts the clock now and exposes
/// an empty boot block until [`Self::set_boot`] runs.
#[derive(Debug, Clone)]
pub(crate) struct Digest {
    started: Instant,
    #[cfg(test)]
    pub(super) fixed_now: Option<Instant>,
    minute: u64,
    boot: Totals,
    boot_first_token_seconds: Histogram<12>,
    boot_first_content_seconds: Histogram<12>,
    boot_decode_tokens_per_second: Histogram<11>,
    minutes: [MinuteWindow; DIGEST_MINUTES],
    /// The absolute minute each ring slot holds, or `u64::MAX` when empty.
    /// The tag is what lets a read that happens after an idle hour exclude a
    /// stale slot without mutating the digest.
    minute_of_slot: [u64; DIGEST_MINUTES],
    sessions: BTreeMap<String, SessionTotals>,
    boot_info: DigestBoot,
}

impl Default for Digest {
    fn default() -> Self {
        Self {
            started: Instant::now(),
            #[cfg(test)]
            fixed_now: None,
            minute: 0,
            boot: Totals::default(),
            boot_first_token_seconds: Histogram::default(),
            boot_first_content_seconds: Histogram::default(),
            boot_decode_tokens_per_second: Histogram::default(),
            minutes: std::array::from_fn(|_| MinuteWindow::default()),
            minute_of_slot: [u64::MAX; DIGEST_MINUTES],
            sessions: BTreeMap::new(),
            boot_info: DigestBoot::default(),
        }
    }
}

impl Digest {
    /// Install the boot facts once, after the package and flags resolved.
    pub(crate) fn set_boot(&mut self, boot: DigestBoot) {
        self.boot_info = boot;
    }

    /// The minute index `now` falls in, measured from the digest's start.
    fn minute_at(&self, now: Instant) -> u64 {
        #[cfg(test)]
        let now = self.fixed_now.unwrap_or(now);
        now.saturating_duration_since(self.started).as_secs() / 60
    }

    /// Fold one finished request into the boot totals and the current minute.
    /// The caller reads the clock once; every counter below is a plain
    /// increment on the dispatch thread, so there is no lock on this path.
    pub(crate) fn observe(&mut self, record: &crate::serve_log::RequestRecord<'_>, now: Instant) {
        let minute = self.minute_at(now);
        self.advance(minute);
        let error = error_class(record);
        let (anomaly_classes, anomaly_count) = anomaly_classes(record);
        let anomalies = &anomaly_classes[..anomaly_count];
        self.boot.add(record, error, anomalies);
        if let Some(ttft_ms) = record_ttft_ms(record) {
            self.boot_first_token_seconds
                .observe(ttft_ms / 1000.0, &TTFT_BUCKETS);
        }
        if record.out > 0 && record.first_content_us > 0 {
            self.boot_first_content_seconds
                .observe(record.first_content_us as f64 / 1_000_000.0, &TTFT_BUCKETS);
        }
        if let Some(rate) = record.decode_tokens_per_second() {
            self.boot_decode_tokens_per_second
                .observe(rate, &REQUEST_TOKENS_PER_SECOND_BUCKETS);
        }
        let slot = (minute % DIGEST_MINUTES as u64) as usize;
        let window = &mut self.minutes[slot];
        window.totals.add(record, error, anomalies);
        if let Some(ttft_ms) = record_ttft_ms(record) {
            window
                .first_token_seconds
                .observe(ttft_ms / 1000.0, &TTFT_BUCKETS);
        }
        if record.out > 0 && record.first_content_us > 0 {
            window
                .first_content_seconds
                .observe(record.first_content_us as f64 / 1_000_000.0, &TTFT_BUCKETS);
        }
        if let Some(rate) = record.decode_tokens_per_second() {
            window
                .decode_tokens_per_second
                .observe(rate, &REQUEST_TOKENS_PER_SECOND_BUCKETS);
        }
        self.add_session(
            record,
            error.is_some(),
            tool_failure_class(record).is_some(),
            minute,
            slot,
        );
    }

    /// Clear the ring slots between the last observed minute and `minute`.
    /// Session rings clear lazily via `SessionTotals::slot_minute`, so rolling
    /// over a minute never walks all 256 sessions.
    fn advance(&mut self, minute: u64) {
        if minute != self.minute {
            let gap = minute.saturating_sub(self.minute);
            if gap >= DIGEST_MINUTES as u64 {
                for slot in 0..DIGEST_MINUTES {
                    self.minutes[slot] = MinuteWindow::default();
                    self.minute_of_slot[slot] = u64::MAX;
                }
            } else {
                for advancing in (self.minute + 1)..=minute {
                    let slot = (advancing % DIGEST_MINUTES as u64) as usize;
                    self.minutes[slot] = MinuteWindow::default();
                    self.minute_of_slot[slot] = advancing;
                }
            }
            self.minute = minute;
        }
        let slot = (minute % DIGEST_MINUTES as u64) as usize;
        if self.minute_of_slot[slot] != minute {
            // The first observation, or a slot whose tag the loop above could
            // not set (a fresh digest at minute zero).
            self.minutes[slot] = MinuteWindow::default();
            self.minute_of_slot[slot] = minute;
        }
    }

    /// Look up the session by `&str`; allocate only when the name is new.
    fn add_session(
        &mut self,
        record: &crate::serve_log::RequestRecord<'_>,
        error: bool,
        tool_failure: bool,
        minute_num: u64,
        slot: usize,
    ) {
        let Some(name) = record.extras.session.filter(|name| !name.is_empty()) else {
            return;
        };
        let key = if name.len() <= MAX_SESSION_NAME_BYTES {
            std::borrow::Cow::Borrowed(name)
        } else {
            std::borrow::Cow::Owned(truncate_name(name))
        };
        let session = match self.sessions.get_mut(key.as_ref()) {
            Some(session) => session,
            None => {
                if self.sessions.len() >= MAX_DIGEST_SESSIONS {
                    let victim = self
                        .sessions
                        .iter()
                        .min_by(|(left_name, left), (right_name, right)| {
                            left.requests
                                .cmp(&right.requests)
                                .then_with(|| left_name.cmp(right_name))
                        })
                        .map(|(name, _)| name.clone());
                    if let Some(victim) = victim {
                        self.sessions.remove(&victim);
                    }
                }
                let key = key.into_owned();
                self.sessions.insert(key.clone(), SessionTotals::default());
                self.sessions
                    .get_mut(&key)
                    .expect("the session just inserted under its own key")
            }
        };
        session.requests = session.requests.saturating_add(1);
        session.errors = session.errors.saturating_add(u64::from(error));
        session.prompt_tokens = session.prompt_tokens.saturating_add(record.prompt);
        session.completion_tokens = session.completion_tokens.saturating_add(record.out);
        session.last_tool_failure = tool_failure;
        if session.slot_minute[slot] != minute_num {
            session.minutes[slot] = SessionMinute::default();
            session.slot_minute[slot] = minute_num;
        }
        let minute = &mut session.minutes[slot];
        minute.requests = minute.requests.saturating_add(1);
        minute.errors = minute.errors.saturating_add(u64::from(error));
        minute.prompt_tokens = minute.prompt_tokens.saturating_add(record.prompt);
        minute.completion_tokens = minute.completion_tokens.saturating_add(record.out);
        minute.last_tool_failure = tool_failure;
    }

    fn sessions_ended_by_tool_failure_boot(&self) -> u64 {
        self.sessions
            .values()
            .filter(|session| session.last_tool_failure)
            .count() as u64
    }

    /// The digest document. `observe` keeps the digest's own boot-window
    /// histograms, so `render_json` reads them directly and does not take the
    /// `Metrics` document.
    pub(crate) fn render_json(&self, now: Instant) -> serde_json::Value {
        let current = self.minute_at(now);
        let mut hour = MinuteWindow::default();
        for slot in 0..DIGEST_MINUTES {
            let tag = self.minute_of_slot[slot];
            if tag == u64::MAX || tag > current || tag + DIGEST_MINUTES as u64 <= current {
                continue;
            }
            let window = &self.minutes[slot];
            hour.totals.merge(&window.totals);
            hour.first_token_seconds.absorb(&window.first_token_seconds);
            hour.first_content_seconds
                .absorb(&window.first_content_seconds);
            hour.decode_tokens_per_second
                .absorb(&window.decode_tokens_per_second);
        }
        let reply_continue = self.reply_continue_enabled();
        let boot_sessions = self.top_sessions_boot();
        let (hour_sessions, hour_ended) = self.hour_sessions_and_tool_failures(current);
        let boot_ended = self.sessions_ended_by_tool_failure_boot();
        serde_json::json!({
            "schema": "ember-digest/1",
            "since_boot": window_json(
                &self.boot,
                &self.boot_first_token_seconds,
                &self.boot_first_content_seconds,
                &self.boot_decode_tokens_per_second,
                &boot_sessions,
                reply_continue,
                boot_ended,
            ),
            "last_hour": window_json(
                &hour.totals,
                &hour.first_token_seconds,
                &hour.first_content_seconds,
                &hour.decode_tokens_per_second,
                &hour_sessions,
                reply_continue,
                hour_ended,
            ),
            "boot": {
                "model": self.boot_info.model,
                "rank": self.boot_info.rank,
                "degree": self.boot_info.degree,
                "build_commit": self.boot_info.build_commit,
                "flags": self.boot_info.flags,
            },
            "bounds": {
                "minutes": DIGEST_MINUTES,
                "sessions": MAX_DIGEST_SESSIONS,
                "session_name_bytes": MAX_SESSION_NAME_BYTES,
            },
        })
    }

    fn reply_continue_enabled(&self) -> bool {
        self.boot_info
            .flags
            .get("exact_continue")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
    }

    fn top_sessions_boot(&self) -> Vec<serde_json::Value> {
        let mut rows: Vec<_> = self
            .sessions
            .iter()
            .map(|(name, session)| {
                (
                    name.as_str(),
                    session.requests,
                    session.errors,
                    session.prompt_tokens,
                    session.completion_tokens,
                    session.last_tool_failure,
                )
            })
            .collect();
        rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        rows.into_iter()
            .take(TOP_SESSIONS)
            .map(
                |(name, requests, errors, prompt, completion, last_failure)| {
                    session_json(name, requests, errors, prompt, completion, last_failure)
                },
            )
            .collect()
    }

    fn hour_sessions_and_tool_failures(&self, current: u64) -> (Vec<serde_json::Value>, u64) {
        let mut active_slots = [(0usize, 0u64); DIGEST_MINUTES];
        let mut active_len = 0usize;
        for slot in 0..DIGEST_MINUTES {
            let tag = self.minute_of_slot[slot];
            if tag != u64::MAX && tag <= current && tag + DIGEST_MINUTES as u64 > current {
                active_slots[active_len] = (slot, tag);
                active_len += 1;
            }
        }
        let active = &active_slots[..active_len];
        let mut rows = Vec::new();
        let mut ended_by_tool_failure = 0_u64;
        for (name, session) in &self.sessions {
            let mut requests = 0_u64;
            let mut errors = 0_u64;
            let mut prompt = 0_u64;
            let mut completion = 0_u64;
            let mut last: Option<(u64, bool)> = None;
            for &(slot, tag) in active {
                if session.slot_minute[slot] != tag {
                    continue;
                }
                let minute = session.minutes[slot];
                if minute.requests == 0 {
                    continue;
                }
                requests = requests.saturating_add(minute.requests);
                errors = errors.saturating_add(minute.errors);
                prompt = prompt.saturating_add(minute.prompt_tokens);
                completion = completion.saturating_add(minute.completion_tokens);
                if last.is_none_or(|(seen, _)| tag > seen) {
                    last = Some((tag, minute.last_tool_failure));
                }
            }
            if requests > 0 {
                let last_failure = last.is_some_and(|(_, failed)| failed);
                if last_failure {
                    ended_by_tool_failure += 1;
                }
                rows.push((
                    name.as_str(),
                    requests,
                    errors,
                    prompt,
                    completion,
                    last_failure,
                ));
            }
        }
        rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        let top = rows
            .into_iter()
            .take(TOP_SESSIONS)
            .map(
                |(name, requests, errors, prompt, completion, last_failure)| {
                    session_json(name, requests, errors, prompt, completion, last_failure)
                },
            )
            .collect();
        (top, ended_by_tool_failure)
    }
}

impl Totals {
    fn add(
        &mut self,
        record: &crate::serve_log::RequestRecord<'_>,
        error: Option<&'static str>,
        anomalies: &[&'static str],
    ) {
        self.requests = self.requests.saturating_add(1);
        if record.extras.shape.tools_declared > 0 {
            self.tool_turns = self.tool_turns.saturating_add(1);
        }
        if let Some(class) = tool_failure_class(record) {
            self.tool_failures = self.tool_failures.saturating_add(1);
            *self.tool_failures_by_class.entry(class).or_insert(0) += 1;
        }
        self.prompt_tokens = self.prompt_tokens.saturating_add(record.prompt);
        self.cached_tokens = self.cached_tokens.saturating_add(record.cached);
        self.completion_tokens = self.completion_tokens.saturating_add(record.out);
        if record.cached > 0 {
            self.turn_resume_hits = self.turn_resume_hits.saturating_add(1);
        }
        if record.extras.reply_continue_hit {
            self.reply_continue_hits = self.reply_continue_hits.saturating_add(1);
        }
        if let Some(class) = error {
            self.errors = self.errors.saturating_add(1);
            *self.errors_by_class.entry(class).or_insert(0) += 1;
        }
        for class in anomalies {
            self.anomalies = self.anomalies.saturating_add(1);
            *self.anomalies_by_class.entry(*class).or_insert(0) += 1;
        }
    }

    fn merge(&mut self, other: &Self) {
        self.requests = self.requests.saturating_add(other.requests);
        self.prompt_tokens = self.prompt_tokens.saturating_add(other.prompt_tokens);
        self.cached_tokens = self.cached_tokens.saturating_add(other.cached_tokens);
        self.completion_tokens = self
            .completion_tokens
            .saturating_add(other.completion_tokens);
        self.errors = self.errors.saturating_add(other.errors);
        self.anomalies = self.anomalies.saturating_add(other.anomalies);
        self.tool_turns = self.tool_turns.saturating_add(other.tool_turns);
        self.tool_failures = self.tool_failures.saturating_add(other.tool_failures);
        for (class, count) in &other.tool_failures_by_class {
            *self.tool_failures_by_class.entry(*class).or_insert(0) += count;
        }
        self.turn_resume_hits = self.turn_resume_hits.saturating_add(other.turn_resume_hits);
        self.reply_continue_hits = self
            .reply_continue_hits
            .saturating_add(other.reply_continue_hits);
        for (class, count) in &other.errors_by_class {
            *self.errors_by_class.entry(*class).or_insert(0) += count;
        }
        for (class, count) in &other.anomalies_by_class {
            *self.anomalies_by_class.entry(*class).or_insert(0) += count;
        }
    }
}

/// The request log's error class, or the status family when the record has
/// none. `status >= 400` with no class is still an error: the log's own
/// failures rule is `status >= 400 || error_class.is_some()`.
fn error_class(record: &crate::serve_log::RequestRecord<'_>) -> Option<&'static str> {
    let class = match record.extras.error_class {
        Some("native_tool_parse") => Some("native_tool_parse"),
        Some("native_tool_incomplete") => Some("native_tool_incomplete"),
        Some("native_tool_frame_malformed") => Some("native_tool_frame_malformed"),
        Some("native_tool_undeclared") => Some("native_tool_undeclared"),
        Some("tool_frame_unstructured_as_text") => Some("tool_frame_unstructured_as_text"),
        Some("tool_frame_undeclared_as_text") => Some("tool_frame_undeclared_as_text"),
        Some("native_tool_malformed") => Some("native_tool_malformed"),
        Some("native_tool_capped") => Some("native_tool_capped"),
        Some("native_tool_stopped_incomplete") => Some("native_tool_stopped_incomplete"),
        Some("terminal_error") => Some("terminal_error"),
        Some("client_gone") => Some("client_gone"),
        // A future or test-only class still has one bounded bucket: the
        // digest must not let a caller grow the map key by key.
        Some(_) => Some("other"),
        None => None,
    };
    class.or_else(|| {
        (record.extras.status >= 400).then_some(match record.extras.status {
            400 => "http_400",
            401 => "http_401",
            403 => "http_403",
            404 => "http_404",
            408 => "http_408",
            409 => "http_409",
            413 => "http_413",
            422 => "http_422",
            429 => "http_429",
            500 => "http_500",
            502 => "http_502",
            503 => "http_503",
            504 => "http_504",
            _ => "http_error",
        })
    })
}

/// The class of a turn whose native tool frame or call failed: every
/// `native_tool_*` class the request log writes. This is the reducer's
/// "failed tool turn", and the digest's ratio is these over `tool_turns`.
fn tool_failure_class(record: &crate::serve_log::RequestRecord<'_>) -> Option<&'static str> {
    match record.extras.error_class {
        Some("native_tool_parse") => Some("native_tool_parse"),
        Some("native_tool_incomplete") => Some("native_tool_incomplete"),
        Some("native_tool_frame_malformed") => Some("native_tool_frame_malformed"),
        Some("native_tool_undeclared") => Some("native_tool_undeclared"),
        Some("native_tool_malformed") => Some("native_tool_malformed"),
        Some("native_tool_capped") => Some("native_tool_capped"),
        Some("native_tool_stopped_incomplete") => Some("native_tool_stopped_incomplete"),
        Some("tool_frame_undeclared_as_text") => Some("tool_frame_undeclared_as_text"),
        _ => None,
    }
}

/// The non-error anomalies the request log names. A native tool failure is
/// already an error class; these are the events that can ride an otherwise
/// answered turn.
fn anomaly_classes(record: &crate::serve_log::RequestRecord<'_>) -> ([&'static str; 2], usize) {
    let mut classes = [""; 2];
    let mut count = 0;
    if record.extras.stream_cut {
        classes[count] = "stream_cut";
        count += 1;
    }
    if record.gate_degrades > 0 {
        classes[count] = match record.gate_degrade_reason {
            Some(crate::rank_group::DegradeReason::PipelineSplit) => "gate_degrade_pipeline_split",
            Some(crate::rank_group::DegradeReason::RoundSplit) => "gate_degrade_round_split",
            Some(crate::rank_group::DegradeReason::NoSpeculativeRound) => {
                "gate_degrade_no_speculative_round"
            }
            Some(crate::rank_group::DegradeReason::WorkSplit) => "gate_degrade_work_split",
            None => "gate_degrade_unknown",
        };
        count += 1;
    }
    (classes, count)
}

fn record_ttft_ms(record: &crate::serve_log::RequestRecord<'_>) -> Option<f64> {
    (record.out > 0).then(|| record.ttft_us as f64 / 1_000.0)
}

fn truncate_name(name: &str) -> String {
    let mut end = 0;
    for (at, ch) in name.char_indices() {
        if at + ch.len_utf8() > MAX_SESSION_NAME_BYTES {
            break;
        }
        end = at + ch.len_utf8();
    }
    name[..end].to_string()
}

fn session_json(
    name: &str,
    requests: u64,
    errors: u64,
    prompt_tokens: u64,
    completion_tokens: u64,
    last_tool_failure: bool,
) -> serde_json::Value {
    serde_json::json!({
        "name": name,
        "requests": requests,
        "errors": errors,
        "tokens": prompt_tokens.saturating_add(completion_tokens),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "last_tool_failure": last_tool_failure,
    })
}

fn window_json(
    totals: &Totals,
    first_token: &Histogram<12>,
    first_content: &Histogram<12>,
    decode_rate: &Histogram<11>,
    sessions: &[serde_json::Value],
    reply_continue: bool,
    sessions_ended_by_tool_failure: u64,
) -> serde_json::Value {
    let mut value = serde_json::json!({
        "requests": totals.requests,
        "errors_total": totals.errors,
        "errors_by_class": class_json(&totals.errors_by_class),
        "anomalies_total": totals.anomalies,
        "anomalies_by_class": class_json(&totals.anomalies_by_class),
        "tool_turns": totals.tool_turns,
        "tool_failures": totals.tool_failures,
        "tool_failure_share": (totals.tool_turns > 0)
            .then(|| totals.tool_failures as f64 / totals.tool_turns as f64),
        "tool_failures_by_class": class_json(&totals.tool_failures_by_class),
        "sessions_ended_by_tool_failure": sessions_ended_by_tool_failure,
        "first_token_ms_p50": quantile(first_token, &TTFT_BUCKETS, 0.50).map(|s| s * 1_000.0),
        "first_token_ms_p95": quantile(first_token, &TTFT_BUCKETS, 0.95).map(|s| s * 1_000.0),
        "first_content_ms_p50":
            quantile(first_content, &TTFT_BUCKETS, 0.50).map(|s| s * 1_000.0),
        "first_content_ms_p95":
            quantile(first_content, &TTFT_BUCKETS, 0.95).map(|s| s * 1_000.0),
        "tokens": totals.prompt_tokens.saturating_add(totals.completion_tokens),
        "tokens_per_second_p50":
            quantile(decode_rate, &REQUEST_TOKENS_PER_SECOND_BUCKETS, 0.50),
        "tokens_per_second_p5":
            quantile(decode_rate, &REQUEST_TOKENS_PER_SECOND_BUCKETS, 0.05),
        "cached_share": (totals.prompt_tokens > 0)
            .then(|| totals.cached_tokens as f64 / totals.prompt_tokens as f64),
        "prompt_tokens": totals.prompt_tokens,
        "cached_tokens": totals.cached_tokens,
        "completion_tokens": totals.completion_tokens,
        "turn_resume_hits": totals.turn_resume_hits,
        "sessions": sessions,
    });
    if reply_continue {
        value["reply_continue_hits"] = serde_json::json!(totals.reply_continue_hits);
    }
    value
}

fn class_json(classes: &BTreeMap<&'static str, u64>) -> serde_json::Value {
    let mut map = serde_json::Map::new();
    for (class, count) in classes {
        map.insert((*class).to_string(), serde_json::json!(count));
    }
    serde_json::Value::Object(map)
}

/// The nearest-rank quantile of a cumulative fixed-bucket histogram: the
/// upper bound of the first bucket whose cumulative count reaches the target.
/// An empty histogram is `None`; a sample above the last finite bound reports
/// that bound, because a Prometheus histogram carries no finer value.
fn quantile<const N: usize>(histogram: &Histogram<N>, bounds: &[f64; N], q: f64) -> Option<f64> {
    if histogram.count == 0 {
        return None;
    }
    let target = ((q.clamp(0.0, 1.0) * histogram.count as f64).ceil() as u64).max(1);
    for (count, bound) in histogram.buckets.iter().zip(bounds) {
        if *count >= target {
            return Some(*bound);
        }
    }
    bounds.last().copied()
}

/// Resolve the commit this binary was built from: the compile-time value the
/// build script stamped, then `EMBER_SOURCE_COMMIT`, then `git rev-parse` of the
/// build checkout. The runtime fallbacks exist for a build made outside this
/// checkout; they are anchored to the checkout the crate was compiled in, so a
/// process started inside another repository never reports that repository's
/// HEAD. The digest reports `null` when none resolves.
pub(crate) fn build_commit() -> Option<String> {
    if let Some(commit) = option_env!("EMBER_BUILD_COMMIT") {
        if let Some(commit) = normalize(commit) {
            return Some(commit);
        }
    }
    if let Ok(value) = std::env::var("EMBER_SOURCE_COMMIT") {
        if let Some(commit) = normalize(&value) {
            return Some(commit);
        }
    }
    let output = std::process::Command::new("git")
        .args([
            "-C",
            concat!(env!("CARGO_MANIFEST_DIR"), "/../.."),
            "rev-parse",
            "--verify",
            "HEAD",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    normalize(std::str::from_utf8(&output.stdout).ok()?)
}

fn normalize(value: &str) -> Option<String> {
    let value = value.trim().to_ascii_lowercase();
    (value.len() == 40 && value.bytes().all(|byte| byte.is_ascii_hexdigit())).then_some(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rank_group::DegradeReason;
    use crate::serve::Metrics;
    use crate::serve_log::{RequestExtras, RequestRecord};

    fn record<'a>(
        session: Option<&'a str>,
        prompt: u64,
        cached: u64,
        out: u64,
        ttft_us: u64,
        decode_us: u64,
    ) -> RequestRecord<'a> {
        RequestRecord {
            rank: 0,
            id: "r",
            prompt,
            cached,
            prefill: prompt.saturating_sub(cached),
            prefill_us: 100_000,
            prefill_measured: true,
            join_runnable: 0,
            queue_us: 2_000,
            ttft_us,
            ttft_measured: ttft_us != 0,
            first_content_us: ttft_us,
            first_content_measured: ttft_us != 0,
            out,
            decode_us,
            width_min: 1,
            width_max: 1,
            gate_degrades: 0,
            gate_degrade_reason: None,
            finish: "stop",
            extras: RequestExtras {
                model: "m",
                session,
                reasoning: 0,
                lanes_at_admission: 1,
                lanes_at_finish: 1,
                tool_calls: 0,
                tool_calls_parsed: 0,
                status: 200,
                error_class: None,
                stream_cut: false,
                failure_bundle: None,
                frame_outcome: None,
                frame_markers: 0,
                shape: crate::serve_log::RequestShape::default(),
                reply_continue_hit: false,
            },
            internal: false,
        }
    }

    #[test]
    fn bucket_arithmetic_is_cumulative() {
        let mut histogram: Histogram<4> = Histogram::default();
        let bounds = [1.0, 2.0, 4.0, 8.0];
        histogram.observe(2.5, &bounds);
        assert_eq!(histogram.buckets, [0, 0, 1, 1]);
        assert_eq!(histogram.count, 1);
        histogram.observe(0.5, &bounds);
        assert_eq!(histogram.buckets, [1, 1, 2, 2]);
        assert_eq!(histogram.sum, 3.0);
        assert_eq!(quantile(&histogram, &bounds, 0.5), Some(1.0));
        assert_eq!(quantile(&histogram, &bounds, 0.95), Some(4.0));
        assert_eq!(quantile(&Histogram::default(), &bounds, 0.5), None);
    }

    #[test]
    fn the_digest_reports_first_content_with_the_same_names_as_first_token() {
        let start = Instant::now();
        let mut digest = Digest {
            started: start,
            ..Digest::default()
        };
        // TTFT 150 ms and first content 300 ms: the bucket resolution is the
        // upper bound of the bucket each sample lands in (0.25 s and 0.5 s).
        let mut first = record(Some("content"), 10, 0, 5, 150_000, 0);
        first.first_content_us = 300_000;
        digest.observe(&first, start);
        let boot = &digest.render_json(start)["since_boot"];
        assert_eq!(boot["first_token_ms_p50"], 250.0);
        assert_eq!(boot["first_token_ms_p95"], 250.0);
        assert_eq!(boot["first_content_ms_p50"], 500.0);
        assert_eq!(boot["first_content_ms_p95"], 500.0);
        assert_eq!(boot["tokens"], 15);

        // An unmeasured first content is omitted: 0 must not be observed as a
        // zero-second TTFT, which would move the p50 down a bucket.
        let mut unmeasured = record(Some("content"), 2, 0, 1, 10_000, 0);
        unmeasured.first_content_us = 0;
        digest.observe(&unmeasured, start);
        let boot = &digest.render_json(start)["since_boot"];
        assert_eq!(boot["first_content_ms_p50"], 500.0);
        assert_eq!(boot["tokens"], 18);
    }

    #[test]
    fn request_record_falls_back_to_the_first_token_without_reasoning() {
        let started = Instant::now();
        let mut timing = crate::serve::LaneTiming::default();
        timing.note(2, started + std::time::Duration::from_micros(150_000));
        let timing_default = crate::serve::RequestTiming::default();
        let record = crate::serve::request_record(
            0,
            "r",
            2,
            0,
            2,
            &timing,
            started,
            &timing_default,
            "stop",
            RequestExtras::answered("m"),
            false,
        );
        assert_eq!(record.ttft_us, 150_000);
        assert_eq!(record.first_content_us, 150_000);

        // With reasoning the first token is the preamble, so an unmeasured
        // first content stays 0 instead of borrowing that clock.
        let mut extras = RequestExtras::answered("m");
        extras.reasoning = 10;
        let reasoning = crate::serve::request_record(
            0,
            "r",
            2,
            0,
            2,
            &timing,
            started,
            &timing_default,
            "stop",
            extras,
            false,
        );
        assert_eq!(reasoning.first_content_us, 0);
    }

    #[test]
    fn the_digest_classifies_errors_anomalies_and_sessions() {
        let start = Instant::now();
        let mut digest = Digest {
            started: start,
            ..Digest::default()
        };
        digest.set_boot(DigestBoot {
            model: "m".into(),
            rank: 0,
            degree: 1,
            build_commit: Some("a".repeat(40)),
            flags: serde_json::json!({"exact_continue": true}),
        });
        // alpha: two successful turns, one a cache resume and one an exact
        // reply continuation.
        let mut first = record(Some("alpha"), 1_000, 800, 51, 150_000, 500_000);
        first.extras.reply_continue_hit = true;
        digest.observe(&first, start);
        digest.observe(&record(Some("alpha"), 500, 0, 10, 50_000, 100_000), start);
        // beta: one native-tool error and one cut stream.
        let mut error = record(Some("beta"), 400, 0, 1, 0, 0);
        error.extras.status = 500;
        error.extras.error_class = Some("native_tool_parse");
        error.finish = "error";
        digest.observe(&error, start);
        let mut cut = record(Some("beta"), 300, 200, 2, 100_000, 100_000);
        cut.extras.stream_cut = true;
        cut.extras.error_class = Some("client_gone");
        digest.observe(&cut, start);
        // gamma: an answered turn whose decode gate degraded.
        let mut degraded = record(Some("gamma"), 200, 0, 20, 20_000, 200_000);
        degraded.gate_degrades = 2;
        degraded.gate_degrade_reason = Some(DegradeReason::PipelineSplit);
        digest.observe(&degraded, start);

        let json = digest.render_json(start);
        let boot = &json["since_boot"];
        assert_eq!(boot["requests"], 5);
        assert_eq!(boot["errors_total"], 2);
        assert_eq!(boot["errors_by_class"]["native_tool_parse"], 1);
        assert_eq!(boot["errors_by_class"]["client_gone"], 1);
        assert_eq!(boot["anomalies_total"], 2);
        assert_eq!(boot["anomalies_by_class"]["stream_cut"], 1);
        assert_eq!(boot["anomalies_by_class"]["gate_degrade_pipeline_split"], 1);
        assert_eq!(boot["turn_resume_hits"], 2);
        assert_eq!(boot["reply_continue_hits"], 1);
        assert_eq!(boot["cached_share"], 1000.0 / 2400.0);
        let sessions = boot["sessions"].as_array().expect("sessions");
        assert_eq!(sessions.len(), 3);
        assert_eq!(sessions[0]["name"], "alpha");
        assert_eq!(sessions[0]["requests"], 2);
        assert_eq!(sessions[0]["tokens"], 1_561);
        assert_eq!(sessions[1]["name"], "beta");
        // One minute has not passed, so the hour and boot windows agree.
        assert_eq!(json["last_hour"]["requests"], 5);
    }

    #[test]
    fn the_digest_ratios_failed_tool_turns_and_counts_sessions_they_end() {
        let start = Instant::now();
        let mut digest = Digest {
            started: start,
            ..Digest::default()
        };
        // cell/a: a failed frame, then a successful call, so the session
        // continued and its last turn is not a failure.
        let mut failed = record(Some("cell/a"), 100, 0, 5, 0, 0);
        failed.extras.shape.tools_declared = 2;
        failed.extras.error_class = Some("native_tool_frame_malformed");
        digest.observe(&failed, start);
        let mut call = record(Some("cell/a"), 120, 0, 5, 0, 0);
        call.extras.shape.tools_declared = 2;
        call.extras.tool_calls = 1;
        call.extras.tool_calls_parsed = 1;
        call.finish = "tool_calls";
        digest.observe(&call, start);
        // cell/b: its one turn failed, so the session ended on it.
        let mut ended = record(Some("cell/b"), 80, 0, 1, 0, 0);
        ended.extras.shape.tools_declared = 1;
        ended.extras.error_class = Some("native_tool_stopped_incomplete");
        ended.finish = "length";
        digest.observe(&ended, start);
        // cell/c: a tool turn that answered cleanly, and a prose turn. The
        // denominators are tool turns, not every request.
        let mut prose = record(Some("cell/c"), 50, 0, 2, 0, 0);
        prose.extras.shape.tools_declared = 1;
        digest.observe(&prose, start);
        digest.observe(&record(Some("cell/c"), 30, 0, 2, 0, 0), start);

        let json = digest.render_json(start);
        let boot = &json["since_boot"];
        assert_eq!(boot["tool_turns"], 4);
        assert_eq!(boot["tool_failures"], 2);
        assert_eq!(
            boot["tool_failures_by_class"]["native_tool_frame_malformed"],
            1
        );
        assert_eq!(
            boot["tool_failures_by_class"]["native_tool_stopped_incomplete"],
            1
        );
        assert_eq!(boot["errors_by_class"]["native_tool_stopped_incomplete"], 1);
        assert_eq!(boot["tool_failure_share"], 0.5);
        assert_eq!(boot["sessions_ended_by_tool_failure"], 1);
        let session = |name: &str| {
            boot["sessions"]
                .as_array()
                .expect("sessions")
                .iter()
                .find(|row| row["name"] == name)
                .cloned()
                .expect("the session is top-ranked")
        };
        assert_eq!(session("cell/a")["last_tool_failure"], false);
        assert_eq!(session("cell/b")["last_tool_failure"], true);
        assert_eq!(session("cell/c")["last_tool_failure"], false);
        assert_eq!(json["last_hour"]["tool_turns"], 4);
        assert_eq!(json["last_hour"]["sessions_ended_by_tool_failure"], 1);
        // The boot gauge keeps the last turn's state past the hour ring; the
        // hour gauge only counts sessions with a turn in the window.
        let later = start + std::time::Duration::from_secs(61 * 60);
        let json = digest.render_json(later);
        assert_eq!(json["since_boot"]["sessions_ended_by_tool_failure"], 1);
        assert_eq!(json["last_hour"]["sessions_ended_by_tool_failure"], 0);
        assert_eq!(json["last_hour"]["tool_failures"], 0);
    }

    #[test]
    fn the_last_hour_excludes_older_minutes() {
        let start = Instant::now();
        let mut digest = Digest {
            started: start,
            ..Digest::default()
        };
        digest.observe(&record(Some("old"), 10, 0, 1, 10_000, 0), start);
        let later = start + std::time::Duration::from_secs(61 * 60);
        let mut fresh = record(Some("new"), 20, 0, 2, 20_000, 0);
        fresh.extras.reply_continue_hit = true;
        digest.observe(&fresh, later);
        let json = digest.render_json(later);
        assert_eq!(json["since_boot"]["requests"], 2);
        assert_eq!(json["last_hour"]["requests"], 1);
        assert_eq!(json["last_hour"]["prompt_tokens"], 20);
        assert_eq!(json["last_hour"]["sessions"][0]["name"], "new");
        // The key is omitted when the boot did not enable --exact-continue.
        assert!(json["since_boot"].get("reply_continue_hits").is_none());
    }

    /// The measured cost of the new request-path work: the requested shape,
    /// five `/metrics` histograms and the digest's boot and minute counters.
    /// Run with
    /// `cargo test --release -p ember-cli --bin ember request_observation_cost -- --ignored --nocapture`.
    #[test]
    #[ignore = "CPU cost measurement; run with --release --ignored --nocapture"]
    fn request_observation_cost() {
        let mut metrics = Metrics::default();
        let mut record = record(Some("cost"), 1_000, 800, 51, 150_000, 500_000);
        let body = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 500,
            "temperature": 0.7,
            "top_p": 0.95,
            "tools": [{"type": "function", "function": {"name": "bash"}}],
            "tool_choice": "auto",
            "stop": ["END"],
            "thinking": {"type": "enabled"},
        });
        let now = Instant::now();
        let runs = 200_000_u32;
        for _ in 0..runs {
            record.extras.shape =
                crate::serve_log::RequestShape::from_body("openai-chat", &body, None);
            super::super::metrics::record_request(&mut metrics, &record);
            metrics.digest.observe(&record, now);
        }
        let elapsed = now.elapsed();
        println!(
            "request observation: {:.1} ns/request over {runs} runs ({elapsed:?})",
            elapsed.as_nanos() as f64 / f64::from(runs)
        );
    }

    #[test]
    fn session_names_are_bounded_and_evict_the_weakest() {
        let start = Instant::now();
        let mut digest = Digest {
            started: start,
            ..Digest::default()
        };
        let long = "x".repeat(MAX_SESSION_NAME_BYTES + 10);
        digest.observe(&record(Some(&long), 1, 0, 1, 0, 0), start);
        digest.observe(&record(Some("short"), 1, 0, 1, 0, 0), start);
        assert_eq!(digest.sessions.len(), 2);
        assert!(
            digest
                .sessions
                .keys()
                .any(|name| name.len() == MAX_SESSION_NAME_BYTES),
            "the long name is truncated to the bound"
        );
        for index in 0..MAX_DIGEST_SESSIONS {
            let name = format!("s{index}");
            digest.observe(&record(Some(&name), 1, 0, 1, 0, 0), start);
        }
        assert_eq!(digest.sessions.len(), MAX_DIGEST_SESSIONS);
    }

    #[test]
    fn lazy_session_ring_handles_rollover_wrap_and_idle_hour_gaps() {
        let start = Instant::now();
        let mut digest = Digest {
            started: start,
            ..Digest::default()
        };
        let mut fail_a = record(Some("alpha"), 100, 0, 10, 50_000, 100_000);
        fail_a.extras.error_class = Some("native_tool_parse");
        let ok_b = record(Some("beta"), 200, 50, 20, 50_000, 100_000);

        // Minute 0: alpha fails, beta succeeds.
        digest.observe(&fail_a, start);
        digest.observe(&ok_b, start);

        // Minute 60 (exact slot-0 wrap-around): only beta writes. Alpha's stale
        // minute-0 slot must NOT leak into the last_hour window at minute 60.
        let m60 = start + std::time::Duration::from_secs(60 * 60 + 1);
        digest.observe(&ok_b, m60);
        let j60 = digest.render_json(m60);
        assert_eq!(j60["last_hour"]["requests"], 1);
        assert_eq!(j60["last_hour"]["sessions_ended_by_tool_failure"], 0);
        let hour_sessions = j60["last_hour"]["sessions"].as_array().unwrap();
        assert_eq!(hour_sessions.len(), 1);
        assert_eq!(hour_sessions[0]["name"], "beta");
        assert_eq!(hour_sessions[0]["requests"], 1);
        // Boot window still remembers alpha's failure and both sessions.
        assert_eq!(j60["since_boot"]["sessions_ended_by_tool_failure"], 1);

        // Minute 140 (> 60-minute idle gap): alpha writes a clean turn.
        let m140 = start + std::time::Duration::from_secs(140 * 60 + 1);
        let ok_a = record(Some("alpha"), 80, 0, 8, 50_000, 100_000);
        digest.observe(&ok_a, m140);
        let j140 = digest.render_json(m140);
        assert_eq!(j140["last_hour"]["requests"], 1);
        assert_eq!(j140["last_hour"]["sessions_ended_by_tool_failure"], 0);
        assert_eq!(j140["since_boot"]["sessions_ended_by_tool_failure"], 0);
        let s140 = j140["last_hour"]["sessions"].as_array().unwrap();
        assert_eq!(s140.len(), 1);
        assert_eq!(s140[0]["name"], "alpha");
        assert_eq!(s140[0]["requests"], 1);
    }
}
