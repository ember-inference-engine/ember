//! Drain: stop taking new requests, let the running ones finish, then stop.
//!
//! A drain is how an operator takes the cards back without cutting a client
//! mid-answer (david/ember#998). It starts on the first SIGTERM, when
//! `--drain-timeout` is not 0, or on an authenticated `POST /admin/drain`. From
//! then on:
//!
//! - a public front answers every new request, except `/health`, `/metrics`
//!   and the rank-internal routes, with `503 server_draining` and a
//!   `Retry-After` header;
//! - `/health` answers `503` with `"state":"draining"`, so a fleet probe moves
//!   its clients to another endpoint;
//! - the requests already admitted keep running. The monitor thread polls the
//!   in-flight count; once it has stayed at zero for [`SETTLE`], or the
//!   deadline has passed, it calls [`shutdown::request`]. That is the existing
//!   bounded stop: it aborts the world, ends every lane that is still running
//!   with one typed `503 server_shutdown` (a terminal SSE error frame once the
//!   stream has started, never a silent close), and exits the process, which
//!   releases the cards.
//!
//! The worst case is therefore the drain deadline plus the stop's own
//! [`shutdown::BOUND`]: 130 s with the defaults, inside a 150 s container stop
//! grace. That bound is armed when the drain starts and enforced by the stop
//! deadline thread, which only sleeps and exits, so a full stderr or a stuck
//! rank cannot hold the process past it (`docs/1045-stop-deadline.md`). A
//! second SIGTERM (or SIGINT) skips the drain and exits at once (`_exit(143)`,
//! or 130).
//!
//! Only a *public* front refuses. The rank fronts of a `--gpus` world sit behind
//! the world front, which applies the gate once; a rank front that refused too
//! would turn a lane the world front already admitted into a world abort.
//!
//! The state lives in a [`Drain`] value so a front test can drain its own
//! instance; the server uses the process-wide [`GLOBAL`].

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Duration;
#[cfg(not(test))]
use std::time::Instant;

use super::api_keys::ApiKeys;
use super::shutdown;
#[cfg(test)]
use super::shutdown::test_clock::Instant;

/// The stable machine code of a drain refusal.
pub(crate) const CODE: &str = "server_draining";

/// The one client-facing text of a drain refusal.
pub(crate) const MESSAGE: &str =
    "the server is draining before a restart and takes no new requests; retry after \
     Retry-After seconds or use another endpoint";

/// `--drain-timeout`'s default: how long admitted requests may keep running.
pub(crate) const DEFAULT_TIMEOUT: Duration = Duration::from_secs(120);

/// The authenticated admin route that starts a drain.
pub(crate) const ADMIN_PATH: &str = "/admin/drain";

/// How long the in-flight count must stay at zero before the drain ends.
///
/// A request moves from the front's queue to the dispatch loop's request gauge
/// on the dispatch thread; this covers that handoff so a request between the
/// two counters is not mistaken for an idle server.
pub(crate) const SETTLE: Duration = Duration::from_millis(250);

/// How often the monitor samples the in-flight count.
const POLL: Duration = Duration::from_millis(100);

/// The process-wide drain every production front reads.
pub(crate) static GLOBAL: Drain = Drain::new(&super::admission::PENDING_JOBS);

/// The state of one drain.
pub(crate) struct Drain {
    /// The deadline length in milliseconds; 0 means SIGTERM does not drain.
    timeout_ms: AtomicU64,
    /// Set once, when the drain starts. `Some` is the draining state.
    started: OnceLock<Instant>,
    /// Every serving loop's `ember_active_requests` gauge.
    gauges: Mutex<Vec<Arc<AtomicU64>>>,
    /// Requests queued between a front and its dispatch loop.
    pending: &'static AtomicUsize,
    /// Generation lanes the world front holds, from admission to answer.
    front_lanes: AtomicUsize,
    /// Every in-flight request's start instant, keyed by a monotonic id. The
    /// world front's lanes and each rank's request guard both register here,
    /// so `/health` can name the oldest request's age even when the rank's
    /// `ember_active_requests` snapshot is one wave stale (#998, block 14:
    /// `/health` said 1 while `/metrics` said 0).
    in_flight: Mutex<std::collections::BTreeMap<u64, Instant>>,
    /// The next [`Self::request`] id.
    next_request: AtomicU64,
    /// A world front owns the public listener; its lane count is the answer.
    world_front: AtomicBool,
    /// Who may call [`ADMIN_PATH`]: the serve's bearer tokens.
    keys: OnceLock<Arc<ApiKeys>>,
}

/// One `/health` answer: status line, JSON body and the `Retry-After` value.
#[derive(Debug)]
pub(crate) struct HealthAnswer {
    pub(crate) status: &'static str,
    pub(crate) body: String,
    pub(crate) retry_after: Option<u64>,
}

/// The health state names the contract publishes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum State {
    Serving,
    Draining,
    Stopped,
    /// The world aborted and the process is about to exit. Only the world
    /// front's bounded failed-health window publishes this (`world_proxy`);
    /// a drain never does, because a draining world is still serving its
    /// admitted lanes.
    Failed,
}

impl State {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            State::Serving => "serving",
            State::Draining => "draining",
            State::Stopped => "stopped",
            State::Failed => "failed",
        }
    }
}

impl Drain {
    pub(crate) const fn new(pending: &'static AtomicUsize) -> Self {
        Self {
            timeout_ms: AtomicU64::new(0),
            started: OnceLock::new(),
            gauges: Mutex::new(Vec::new()),
            pending,
            front_lanes: AtomicUsize::new(0),
            in_flight: Mutex::new(std::collections::BTreeMap::new()),
            next_request: AtomicU64::new(0),
            world_front: AtomicBool::new(false),
            keys: OnceLock::new(),
        }
    }

    /// Set the deadline (`--drain-timeout`). Zero keeps SIGTERM the immediate
    /// hard stop; the admin route then stops at once as well.
    pub(crate) fn configure(&self, timeout: Duration) {
        self.timeout_ms
            .store(timeout.as_millis() as u64, Ordering::Release);
    }

    /// The configured deadline.
    pub(crate) fn timeout(&self) -> Duration {
        Duration::from_millis(self.timeout_ms.load(Ordering::Acquire))
    }

    /// Whether the first SIGTERM drains. Read from the signal handler: a
    /// lock-free atomic load is async-signal-safe.
    pub(crate) fn sigterm_drains(&self) -> bool {
        self.timeout_ms.load(Ordering::Relaxed) > 0
    }

    /// Record the tokens the admin route accepts. First boot wins: every rank
    /// of a world builds the same set from the same flags.
    pub(crate) fn set_keys(&self, keys: Arc<ApiKeys>) {
        let _ = self.keys.set(keys);
    }

    /// Count a serving loop's request gauge in the in-flight total.
    pub(crate) fn register_gauge(&self, gauge: Arc<AtomicU64>) {
        self.gauges
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(gauge);
    }

    /// Mark that a world front owns the public listener.
    pub(crate) fn set_world_front(&self) {
        self.world_front.store(true, Ordering::Release);
    }

    /// Enter the draining state. Returns `true` for the call that started it.
    pub(crate) fn begin(&self) -> bool {
        let mut first = false;
        self.started.get_or_init(|| {
            first = true;
            Instant::now()
        });
        first
    }

    /// Whether a drain has started.
    pub(crate) fn draining(&self) -> bool {
        self.started.get().is_some()
    }

    /// Seconds left until the drain deadline, at least 1 while draining.
    pub(crate) fn retry_after_secs(&self) -> u64 {
        let Some(started) = self.started.get() else {
            return 0;
        };
        let left = self.timeout().saturating_sub(started.elapsed());
        left.as_secs_f64().ceil().max(1.0) as u64
    }

    /// Whether the deadline has passed.
    fn expired(&self) -> bool {
        self.started
            .get()
            .is_some_and(|started| started.elapsed() >= self.timeout())
    }

    /// The `active_requests` the public `/health` reports.
    ///
    /// A world front reports the lanes it holds; each rank's gauge counts the
    /// same lanes again. A single-rank server reports its request gauge plus
    /// the requests queued for its dispatch loop.
    pub(crate) fn active_requests(&self) -> u64 {
        if self.world_front.load(Ordering::Acquire) {
            return self.front_lanes.load(Ordering::Acquire) as u64;
        }
        self.gauge_sum() + self.pending.load(Ordering::Acquire) as u64
    }

    fn gauge_sum(&self) -> u64 {
        self.gauges
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .map(|gauge| gauge.load(Ordering::Acquire))
            .sum()
    }

    /// Whether nothing admitted is still running: no world-front lane, no
    /// queued job and no request on any serving loop.
    pub(crate) fn quiescent(&self) -> bool {
        self.front_lanes.load(Ordering::Acquire) == 0
            && self.pending.load(Ordering::Acquire) == 0
            && self.gauge_sum() == 0
    }

    /// Whether a public front must refuse this route now.
    pub(crate) fn refuses(&self, path: &str) -> bool {
        self.draining() && !exempt(path)
    }

    /// Count one world-front lane until the returned guard drops.
    pub(crate) fn lane(&'static self) -> Lane {
        self.front_lanes.fetch_add(1, Ordering::AcqRel);
        Lane {
            count: Some(&self.front_lanes),
            _request: Some(self.request()),
        }
    }

    /// Register one in-flight request. A rank's request guard calls this too,
    /// so an age exists whether or not the world front owns the listener.
    pub(crate) fn request(&'static self) -> RequestTicket {
        let id = self.next_request.fetch_add(1, Ordering::Relaxed);
        self.in_flight
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(id, Instant::now());
        RequestTicket {
            map: Some(&self.in_flight),
            id,
        }
    }

    /// The oldest in-flight request's age, or `None` when nothing is running.
    ///
    /// This is the live fact `/health` publishes as `oldest_request_age_ms`.
    /// `/metrics` renders `ember_active_requests` from the dispatch thread's
    /// last published snapshot, so a request that parks inside a wave leaves
    /// the gauge at its previous value while this age keeps growing.
    pub(crate) fn oldest_request_age(&self) -> Option<Duration> {
        let map = self
            .in_flight
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        map.values().min().map(|started| started.elapsed())
    }

    /// [`Self::oldest_request_age`] in milliseconds; 0 when idle.
    pub(crate) fn oldest_request_age_ms(&self) -> u64 {
        self.oldest_request_age()
            .map_or(0, |age| u64::try_from(age.as_millis()).unwrap_or(u64::MAX))
    }

    /// The public `/health` answer.
    ///
    /// `ok_body` builds today's 200 body. Every branch adds `state`,
    /// `retry_after_s`, `active_requests` and `oldest_request_age_ms` to the
    /// body the route answered before this contract, so an existing probe
    /// keeps every field it read.
    /// A draining server still serves its admitted requests, so its `503`
    /// keeps the whole serving body (`status`, the warm view, the graph
    /// counts) and adds the typed `server_draining` error beside it.
    pub(crate) fn health(
        &self,
        context_dead: bool,
        ok_body: impl FnOnce() -> String,
    ) -> HealthAnswer {
        let (status, body, state, retry_after) = if shutdown::requested() {
            #[cfg(test)]
            use std::time::Instant; // shutdown::deadline returns a system-clock instant
            let left = shutdown::deadline()
                .map(|at| at.saturating_duration_since(Instant::now()))
                .unwrap_or(shutdown::BOUND);
            let left = left.as_secs_f64().ceil().max(1.0) as u64;
            (
                "503 Service Unavailable",
                shutdown::health_body(),
                State::Stopped,
                Some(left),
            )
        } else if context_dead {
            (
                "503 Service Unavailable",
                super::health_unavailable_body().to_string(),
                State::Stopped,
                None,
            )
        } else if self.draining() {
            let failure = crate::protocols::openai_failure(503, CODE, MESSAGE);
            let mut body = serde_json::from_str::<serde_json::Value>(&ok_body())
                .ok()
                .filter(serde_json::Value::is_object)
                .unwrap_or_else(|| serde_json::json!({}));
            body["error"] = failure["error"].clone();
            (
                "503 Service Unavailable",
                body.to_string(),
                State::Draining,
                Some(self.retry_after_secs()),
            )
        } else {
            ("200 OK", ok_body(), State::Serving, None)
        };
        HealthAnswer {
            status,
            body: with_state(
                &body,
                state,
                retry_after.unwrap_or(0),
                self.active_requests(),
                self.oldest_request_age_ms(),
            ),
            retry_after,
        }
    }

    /// Answer `POST /admin/drain`: `202` with the health body once a drain has
    /// started, `401` for a missing or wrong token, `403` when the serve has no
    /// token at all (an open admin route would let any client stop the
    /// server), `405` for another method.
    pub(crate) fn admin(&'static self, method: &str, authorization: Option<&str>) -> HealthAnswer {
        let refusal = |status: &'static str, code: u16, kind: &str, message: &str| HealthAnswer {
            status,
            body: crate::protocols::openai_failure(code, kind, message).to_string(),
            retry_after: None,
        };
        if method != "POST" {
            return refusal(
                "405 Method Not Allowed",
                405,
                "method_not_allowed",
                "POST /admin/drain starts a drain",
            );
        }
        let Some(keys) = self.keys.get() else {
            return refusal(
                "403 Forbidden",
                403,
                "admin_disabled",
                "the admin route needs a bearer token; start the server with --token-hashes",
            );
        };
        let presented = authorization.and_then(|value| value.strip_prefix("Bearer "));
        let Some(name) = presented.and_then(|token| keys.check(token)) else {
            return refusal(
                "401 Unauthorized",
                401,
                "unauthorized",
                "missing or invalid API key",
            );
        };
        start(self, &format!("POST {ADMIN_PATH} (token {name})"));
        let mut answer = self.health(false, String::new);
        answer.status = "202 Accepted";
        answer
    }
}

/// Routes a drain never refuses: the probes, and the rank-internal witness
/// routes the world front reads while its admitted lanes finish.
pub(crate) fn exempt(path: &str) -> bool {
    let route = path.split('?').next().unwrap_or(path);
    route == "/health"
        || route == "/metrics"
        || route == ADMIN_PATH
        || route.starts_with("/internal/")
}

/// Add the contract's four fields to a JSON object body. A body that is not
/// an object is replaced by one carrying only the fields; every route above
/// writes an object, so that branch is a guard, not a shape.
///
/// `oldest_request_age_ms` is the live age of the oldest in-flight request
/// (0 when idle), not a published snapshot: a probe must be able to alarm on
/// a request that has been stuck for minutes while `/metrics` still renders
/// its last wave's gauge (#998).
pub(crate) fn with_state(
    body: &str,
    state: State,
    retry_after_s: u64,
    active: u64,
    oldest_request_age_ms: u64,
) -> String {
    let mut value = serde_json::from_str::<serde_json::Value>(body)
        .ok()
        .filter(serde_json::Value::is_object)
        .unwrap_or_else(|| serde_json::json!({}));
    let map = value.as_object_mut().expect("filtered to an object");
    map.insert("state".into(), state.as_str().into());
    map.insert("retry_after_s".into(), retry_after_s.into());
    map.insert("active_requests".into(), active.into());
    map.insert("oldest_request_age_ms".into(), oldest_request_age_ms.into());
    value.to_string()
}

/// Frame one answer the way the poll front writes its probes.
pub(crate) fn http_response(answer: &HealthAnswer, cors: &str) -> String {
    let retry_after = answer
        .retry_after
        .map(|secs| format!("Retry-After: {secs}\r\n"))
        .unwrap_or_default();
    format!(
        "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
         Cache-Control: no-store\r\n{retry_after}Connection: close\r\n{cors}\r\n{}",
        answer.status,
        answer.body.len(),
        answer.body
    )
}

/// The framed `503 server_draining` for a request a draining front refuses,
/// in the route's own error envelope.
pub(crate) fn refusal_response(
    drain: &Drain,
    protocol: crate::protocols::WireProtocol,
    cors: &str,
) -> String {
    let body = protocol.failure(503, CODE, MESSAGE).to_string();
    format!(
        "HTTP/1.1 503 Service Unavailable\r\nRetry-After: {}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n{cors}\r\n{body}",
        drain.retry_after_secs(),
        body.len()
    )
}

/// One world-front lane in [`Drain::quiescent`]'s count.
pub(crate) struct Lane {
    /// The world front's live-lane count.
    count: Option<&'static AtomicUsize>,
    /// This lane's entry in the oldest-request registry; dropped with the
    /// lane, which is the only use.
    _request: Option<RequestTicket>,
}

impl Lane {
    /// A lane no drain counts: test fixtures that build an `Incoming` directly.
    #[cfg(test)]
    pub(crate) fn untracked() -> Self {
        Self {
            count: None,
            _request: None,
        }
    }
}

impl Drop for Lane {
    fn drop(&mut self) {
        if let Some(count) = self.count {
            count.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// One registered in-flight request. Removes its start instant on drop, so the
/// oldest age is live and `0` only when nothing is running.
pub(crate) struct RequestTicket {
    map: Option<&'static Mutex<std::collections::BTreeMap<u64, Instant>>>,
    id: u64,
}

impl Drop for RequestTicket {
    fn drop(&mut self) {
        if let Some(map) = self.map.take() {
            map.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .remove(&self.id);
        }
    }
}

/// Start the drain once and spawn its monitor. A zero `--drain-timeout` asks
/// for no drain: the stop starts at once.
pub(crate) fn start(drain: &'static Drain, origin: &str) {
    if drain.timeout().is_zero() {
        shutdown::request(origin);
        return;
    }
    if !drain.begin() {
        return;
    }
    // Arm the process's drain deadline before anything that can block (the log
    // line below takes the stderr lock). An in-process test drain owns no
    // process, so only the server's drain arms it.
    if std::ptr::eq(drain, &GLOBAL) {
        shutdown::arm_drain(drain.timeout());
    }
    serve_err!(
        "[  STOP  ] Drain.  {origin}: refusing new requests with 503 {CODE}; {} in flight; \
         stopping when idle or in {} s (a second SIGTERM stops at once)",
        drain.active_requests(),
        drain.timeout().as_secs()
    );
    let spawned = std::thread::Builder::new()
        .name("drain-monitor".into())
        .spawn(move || monitor(drain));
    if let Err(error) = spawned {
        // No monitor means no deadline: stop now rather than drain forever.
        serve_err!("[  FAIL  ] Drain.  cannot start the monitor ({error}); stopping now");
        shutdown::request("drain");
    }
}

/// Wait until nothing admitted is running (for [`SETTLE`]) or the deadline
/// passes, then hand over to the bounded stop.
///
/// Every wait here is a [`POLL`] sleep, so the loop observes a stop that
/// started elsewhere (SIGINT, a world abort) within one poll and leaves.
fn monitor(drain: &'static Drain) {
    let mut idle_since: Option<Instant> = None;
    loop {
        if shutdown::requested() {
            return;
        }
        if drain.quiescent() {
            let since = *idle_since.get_or_insert_with(Instant::now);
            if since.elapsed() >= SETTLE {
                serve_err!(
                    "[  STOP  ] Drain.  idle after {} ms; stopping",
                    drain
                        .started
                        .get()
                        .map_or(0, |started| started.elapsed().as_millis())
                );
                shutdown::request("drain");
                return;
            }
        } else {
            idle_since = None;
        }
        if drain.expired() {
            serve_err!(
                "[  STOP  ] Drain.  deadline {} s passed with {} request(s) in flight; ending them \
                 with 503 {}",
                drain.timeout().as_secs(),
                drain.active_requests(),
                shutdown::CODE
            );
            shutdown::request("drain deadline");
            return;
        }
        std::thread::sleep(POLL);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One drain per test: the tests run in parallel inside one process, and
    /// none of them may drain another's state (or the process-wide one).
    macro_rules! fresh {
        () => {{
            static PENDING: AtomicUsize = AtomicUsize::new(0);
            static DRAIN: Drain = Drain::new(&PENDING);
            &DRAIN
        }};
    }

    #[test]
    fn health_publishes_the_state_fields_on_every_branch() {
        let _clock = shutdown::test_clock::FrozenThread::new();
        let drain: &'static Drain = fresh!();
        let gauge = Arc::new(AtomicU64::new(2));
        drain.register_gauge(Arc::clone(&gauge));
        drain.pending.store(1, Ordering::SeqCst);

        let serving = drain.health(false, || "{\"status\":\"ok\",\"graphs_ready\":true}".into());
        assert_eq!(serving.status, "200 OK");
        assert_eq!(serving.retry_after, None);
        let body: serde_json::Value = serde_json::from_str(&serving.body).unwrap();
        assert_eq!(body["status"], "ok", "today's fields stay");
        assert_eq!(body["graphs_ready"], true);
        assert_eq!(body["state"], "serving");
        assert_eq!(body["retry_after_s"], 0);
        assert_eq!(body["active_requests"], 3);

        let dead = drain.health(true, || unreachable!("a dead context is not serving"));
        assert_eq!(dead.status, "503 Service Unavailable");
        let body: serde_json::Value = serde_json::from_str(&dead.body).unwrap();
        assert_eq!(body["state"], "stopped");
        assert!(body["error"]["message"].is_string());

        drain.configure(Duration::from_secs(30));
        assert!(drain.begin());
        assert!(!drain.begin(), "a drain starts once");
        let draining = drain.health(false, || "{\"status\":\"ok\",\"graphs_ready\":true}".into());
        assert_eq!(draining.status, "503 Service Unavailable");
        let retry = draining
            .retry_after
            .expect("a draining probe carries Retry-After");
        assert_eq!(retry, 30);
        let body: serde_json::Value = serde_json::from_str(&draining.body).unwrap();
        assert_eq!(body["state"], "draining");
        assert_eq!(body["retry_after_s"], retry);
        assert_eq!(body["active_requests"], 3);
        assert_eq!(body["error"]["code"], CODE);
        assert_eq!(
            body["status"], "ok",
            "a draining server keeps the serving fields"
        );
        assert_eq!(body["graphs_ready"], true);
    }

    #[test]
    fn quiescence_needs_every_counter_at_zero() {
        let drain: &'static Drain = fresh!();
        assert!(drain.quiescent());
        let gauge = Arc::new(AtomicU64::new(1));
        drain.register_gauge(Arc::clone(&gauge));
        assert!(!drain.quiescent());
        gauge.store(0, Ordering::SeqCst);
        assert!(drain.quiescent());
        drain.pending.store(1, Ordering::SeqCst);
        assert!(!drain.quiescent());
        drain.pending.store(0, Ordering::SeqCst);
        let lane = drain.lane();
        assert!(!drain.quiescent());
        drain.set_world_front();
        assert_eq!(
            drain.active_requests(),
            1,
            "a world front reports its own lanes"
        );
        drop(lane);
        assert!(drain.quiescent());
        assert_eq!(drain.active_requests(), 0);
    }

    #[test]
    fn a_drain_refuses_work_but_never_the_probes() {
        let drain: &'static Drain = fresh!();
        assert!(!drain.refuses("/v1/chat/completions"));
        drain.begin();
        for path in [
            "/v1/chat/completions",
            "/v1/models",
            "/v1/messages?beta=true",
            "/",
        ] {
            assert!(drain.refuses(path), "{path}");
        }
        for path in [
            "/health",
            "/health?x=1",
            "/metrics",
            "/internal/lane?stamp=a",
            ADMIN_PATH,
        ] {
            assert!(!drain.refuses(path), "{path}");
        }
        let response = refusal_response(drain, crate::protocols::WireProtocol::Chat, "");
        assert!(response.starts_with("HTTP/1.1 503 Service Unavailable\r\nRetry-After: "));
        assert!(response.contains(CODE));
    }

    #[test]
    fn the_admin_route_needs_a_configured_token() {
        if !shutdown::test_clock::isolated_drain_test() {
            return;
        }
        let drain: &'static Drain = fresh!();
        let refused = drain.admin("POST", Some("Bearer anything"));
        assert_eq!(refused.status, "403 Forbidden");
        assert!(!drain.draining());

        drain.set_keys(Arc::new(ApiKeys::from_plain("s3cret")));
        assert_eq!(
            drain.admin("GET", Some("Bearer s3cret")).status,
            "405 Method Not Allowed"
        );
        assert_eq!(drain.admin("POST", None).status, "401 Unauthorized");
        assert_eq!(
            drain.admin("POST", Some("Bearer s3cre")).status,
            "401 Unauthorized"
        );
        assert_eq!(
            drain.admin("POST", Some("s3cret")).status,
            "401 Unauthorized"
        );
        assert!(!drain.draining(), "a refused call must not drain");

        drain.configure(Duration::from_secs(30));
        drain.pending.store(1, Ordering::SeqCst);
        let accepted = drain.admin("POST", Some("Bearer s3cret"));
        assert_eq!(accepted.status, "202 Accepted");
        assert!(drain.draining());
        let body: serde_json::Value = serde_json::from_str(&accepted.body).unwrap();
        assert_eq!(body["state"], "draining");
        assert_eq!(body["active_requests"], 1);
    }

    /// The ticket's block-14 observation: a rank parked inside a wave serves a
    /// stale `ember_active_requests 0` from `/metrics` while `/health` must
    /// still say one request is live and name its age.
    #[test]
    fn health_names_the_oldest_in_flight_request_behind_a_stale_gauge() {
        let clock = shutdown::test_clock::FrozenThread::new();
        let drain: &'static Drain = fresh!();
        let gauge = Arc::new(AtomicU64::new(0));
        drain.register_gauge(Arc::clone(&gauge));
        assert_eq!(drain.oldest_request_age_ms(), 0, "nothing in flight");

        let first = drain.request();
        clock.advance(Duration::from_secs(50));
        let second = drain.request();
        clock.advance(Duration::from_secs(10));
        let assert_health_age = |expected_ms: u64| {
            // The dispatch loop's gauge stays at zero until the wave ends.
            let body: serde_json::Value =
                serde_json::from_str(&drain.health(false, || "{\"status\":\"ok\"}".into()).body)
                    .unwrap();
            assert_eq!(body["oldest_request_age_ms"], expected_ms);
            assert_eq!(body["active_requests"], 0, "the stale gauge is untouched");
        };
        assert_health_age(60_000);

        drop(first);
        assert_health_age(10_000);
        drop(second);
        assert_eq!(drain.oldest_request_age_ms(), 0, "back to idle");
        assert!(drain.quiescent());
    }

    /// A world-front lane is a request too, and the registry outlives the
    /// lane's own count so both `/health` fields agree.
    #[test]
    fn a_world_front_lane_registers_and_unregisters_an_age() {
        let clock = shutdown::test_clock::FrozenThread::new();
        let drain: &'static Drain = fresh!();
        drain.set_world_front();
        let lane = drain.lane();
        assert_eq!(drain.active_requests(), 1);
        clock.advance(Duration::from_millis(5));
        assert_eq!(drain.oldest_request_age_ms(), 5);
        drop(lane);
        assert_eq!(drain.active_requests(), 0);
        assert_eq!(drain.oldest_request_age_ms(), 0);
    }
}
