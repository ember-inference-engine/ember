//! Mid-wave admission for a multi-rank world.
//!
//! The world front used to admit one wave at a time: a request that arrived
//! while a cohort decoded waited for the whole cohort. This module carries the
//! membership protocol that lets the front hand a new cohort to the ranks while
//! the previous cohort is still decoding, and makes every rank apply exactly the
//! same membership delta at exactly the same decode-step boundary.
//!
//! The protocol has three parts:
//!
//! 1. **Announcement.** The front, after forming a cohort, announces it here
//!    *before* writing the request bytes to any rank. A cohort announced while
//!    every rank is running is a **join**; a cohort announced while the world is
//!    not settled is the **next initial wave**. Only one initial wave may be
//!    outstanding.
//! 2. **Boundary decision.** At every decode boundary each rank calls
//!    [`WorldAdmission::boundary`] with its free-slot count and the tagged lanes
//!    it already holds. The call blocks until every rank arrived for the same
//!    step, then returns the same list of lane keys to every rank. The list is
//!    taken from the oldest announced join cohort that every rank holds, so
//!    arrival order at the HTTP fronts cannot choose membership. The no-change
//!    case is an empty list: the running lane set continues unchanged. A round
//!    stays open until every rank has *consumed* its decision: a rank may not
//!    start step N+1 while a peer is still reading step N. Without that
//!    departure barrier the fast rank's next call would look like a step
//!    mismatch (or, worse, a second decision for the same step).
//! 3. **Confirmation.** Admission is rank-local, so each rank reports the
//!    outcome of every delta lane. The world keeps the lane only when every
//!    rank admitted it; it refuses it only when every rank refused it; every
//!    other combination (a rank-local page/snapshot/slot difference) retries
//!    the lane at a later boundary. The ranks that did admit a retried lane
//!    withdraw their reservation before answering. A different *lane set* is
//!    still a protocol fault and fails the world closed instead of launching
//!    two different lane shapes.
//!
//! The launch gate (`ember_cuda::LaunchGate`) remains the last witness: the
//! rank votes [`ember_cuda::BatchFingerprint`] for the live lane count and
//! dense group list at every decode step. This module makes the inputs to that
//! vote agree; the gate still refuses a divergent plan.
//!
//! The module is pure: no CUDA, no HTTP, no package. Its tests drive several
//! fake ranks with a fake launch backend that records the lane set of every
//! decode launch, so the agreement property is exercised without a device.

use std::collections::{BTreeSet, VecDeque};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

/// How a boot admits work (`--admission`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum AdmissionMode {
    /// One wave at a time, the pre-change behaviour. A request that arrives
    /// while a cohort decodes waits for the cohort to finish. This is the
    /// explicit control arm and the default for a one-device or
    /// `--rank`/`--peer` boot, which has no world front.
    Wave,
    /// A new cohort joins a running wave at the next decode boundary. The
    /// default for a multi-rank `--gpus` world: the earlier replay measured 5.37 lanes
    /// per cohort against a wide idle machine, and the continuous front is
    /// what closes the handoff gap. A boot with no world front
    /// refuses an explicit request for it; the one-device world front
    /// (`--gpus <device>`, named explicitly) can carry it.
    #[default]
    Continuous,
}

impl AdmissionMode {
    /// Whether the mode needs the world membership protocol at all.
    #[must_use]
    pub fn is_continuous(self) -> bool {
        self == Self::Continuous
    }
}

/// The world's default boundary deadline. A rank blocked here while a peer
/// reads a long decode step is normal; the bound is a fail-safe against a dead
/// rank, not a step limit (the launch gate's own fail-safe is 600 s).
const BOUNDARY_TIMEOUT: Duration = Duration::from_secs(600);

/// How long a finishing rank waits for an announced join before failing the
/// world closed. A rank that has already left its boundary loop cannot adopt
/// the cohort itself, and its peers would otherwise wait forever at the next
/// boundary.
const LEAVE_GRACE: Duration = Duration::from_secs(5);

/// How long an announced join may stay undelivered before the world fails
/// closed. The front announces a cohort before it writes the bytes; if its
/// dispatch thread dies in that window, `joins` would stay non-empty forever
/// and a rank with no live lanes would loop empty boundaries. The front's
/// write is local and bounded, so this is a dead-front fail-safe, not a
/// batching window.
const ANNOUNCE_DEADLINE: Duration = Duration::from_secs(30);

/// The measured prefill-launch cost table, ascending by staged token width.
/// A launch whose next window has no token count (init, snapshot, or an MTP
/// helper) is charged the narrowest measured prefill cost rather than zero:
/// no launch is assumed free.
const MEASURED_LAUNCH_COSTS_US: &[(usize, u64)] = &[
    (128, 36_000),
    (512, 64_000),
    (1024, 89_000),
    (2048, 139_000),
    (4096, 265_000),
];

/// The modeled stall of one prefill launch staging `tokens` prompt tokens.
///
/// The table is the measured 128/512/1024/2048/4096 ladder; a width between
/// two rows takes the next wider row (a conservative bound), and a width
/// beyond the last row extrapolates at the measured 2048 -> 4096 slope. A
/// zero width is a non-prefill launch and takes the 128-token cost, so an
/// init/snapshot launch is never assumed free.
///
/// The step plan charges this table when it selects a joiner's turns
/// (`launch_plan::plan_work`); the boundary itself no longer owns a budget or
/// a cursor.
#[must_use]
pub fn prefill_launch_cost_us(tokens: usize) -> u64 {
    let tokens = tokens.max(1);
    for (width, cost) in MEASURED_LAUNCH_COSTS_US {
        if tokens <= *width {
            return *cost;
        }
    }
    let (last_width, last_cost) = MEASURED_LAUNCH_COSTS_US[MEASURED_LAUNCH_COSTS_US.len() - 1];
    let (prev_width, prev_cost) = MEASURED_LAUNCH_COSTS_US[MEASURED_LAUNCH_COSTS_US.len() - 2];
    let extra_tokens = u64::try_from(tokens.saturating_sub(last_width)).unwrap_or(u64::MAX);
    let slope = last_cost.saturating_sub(prev_cost) as u128;
    let span = u64::try_from(last_width.saturating_sub(prev_width))
        .unwrap_or(1)
        .max(1);
    last_cost.saturating_add(
        u64::try_from(extra_tokens as u128 * slope / u128::from(span)).unwrap_or(u64::MAX),
    )
}

/// One lane's stable identity across the front and every rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LaneKey {
    pub wave: u64,
    pub lane: usize,
}

impl LaneKey {
    #[must_use]
    pub fn new(wave: u64, lane: usize) -> Self {
        Self { wave, lane }
    }
}

/// The rank-local result of admitting one lane from a boundary delta.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// The lane owns a slot, a page lease and its state row; it may prefill.
    Admitted,
    /// The lane was answered with its own typed refusal and must not join.
    Refused,
    /// The lane could not be admitted *yet* (no contiguous page window). It
    /// stays queued with its original arrival stamp and is retried at a later
    /// boundary.
    Retry,
}

/// Why a boundary call was refused because the world had already left that
/// generation. The rank answers only the join lanes this refusal covers and
/// resumes the running cohort at `resume`; the world is not poisoned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaleStep {
    /// The step the lagging rank asked for.
    pub requested: u64,
    /// The next generation step the world can still accept. The rank must
    /// retry at this step instead of the one it asked for.
    pub resume: u64,
    /// Join lanes this refusal settled. The front publishes the typed error
    /// for these lanes; the running cohort is untouched.
    pub refused: Vec<LaneKey>,
}

/// What one boundary decided for every rank.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Decision {
    /// Lane keys to admit, in cohort lane order. Empty means "no membership
    /// change"; the running lane set continues unchanged.
    pub admit: Vec<LaneKey>,
    /// Membership epoch after the decision. Every rank sees the same value.
    pub epoch: u64,
    /// Set when the caller asked for a generation the world has already
    /// consumed. The rank must refuse `refused` (if it holds those lanes) and
    /// retry the boundary at `resume`. A stale call never creates a round and
    /// never poisons the world.
    pub stale: Option<StaleStep>,
}

/// The confirmation of one boundary's admission attempts.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Confirmation {
    /// Lanes every rank admitted; they are live from the next decode step.
    pub admitted: Vec<LaneKey>,
    /// Lanes at least one rank could not admit yet (a rank-local page window,
    /// snapshot row or slot difference). Their jobs stay queued and are handed
    /// out again at a later boundary.
    pub retry: Vec<LaneKey>,
    /// Lanes every rank refused; each rank already answered its own socket.
    pub refused: Vec<LaneKey>,
    pub epoch: u64,
}

/// How the front announced one cohort.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CohortKind {
    /// Every rank is running; the boundary may adopt this cohort.
    Join,
    /// The world is settling; this cohort is the next initial wave and must
    /// start whole on every rank before any other cohort is collected.
    Initial,
}

/// A typed protocol failure. Every path that returns this has also poisoned
/// the coordinator, so every other rank wakes with the same error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorldError(pub String);

impl std::fmt::Display for WorldError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for WorldError {}

pub type Result<T, E = WorldError> = std::result::Result<T, E>;

/// One announced cohort.
#[derive(Debug, Clone)]
struct Cohort {
    wave: u64,
    lanes: usize,
    canceled: Vec<bool>,
    /// A lane the coordinator handed out and is waiting to confirm.
    reserved: Vec<bool>,
    /// A lane that was admitted, refused or canceled. It never participates
    /// again.
    settled: Vec<bool>,
    /// When the front announced this cohort; the dead-front deadline starts
    /// here.
    announced_at: Instant,
    /// Whether every rank has reported the cohort's lanes at a boundary. Once
    /// delivered, the cohort may legitimately retry across many boundaries and
    /// the announcement deadline no longer applies.
    delivered: bool,
}

impl Cohort {
    fn new(wave: u64, lanes: usize, canceled: &[bool]) -> Self {
        let mut canceled_mask = vec![false; lanes];
        for (slot, flag) in canceled_mask.iter_mut().zip(canceled.iter()) {
            *slot = *flag;
        }
        Self {
            wave,
            lanes,
            canceled: canceled_mask,
            reserved: vec![false; lanes],
            settled: vec![false; lanes],
            announced_at: Instant::now(),
            delivered: false,
        }
    }

    fn key(&self, lane: usize) -> LaneKey {
        LaneKey {
            wave: self.wave,
            lane,
        }
    }

    fn is_ready_lane(&self, lane: usize) -> bool {
        !self.canceled[lane] && !self.settled[lane] && !self.reserved[lane]
    }

    /// Every lane this cohort can still hand out, in lane order.
    fn ready_keys(&self) -> Vec<LaneKey> {
        (0..self.lanes)
            .filter(|lane| self.is_ready_lane(*lane))
            .map(|lane| self.key(lane))
            .collect()
    }

    /// Whether every lane is canceled, admitted or refused.
    fn settled(&self) -> bool {
        (0..self.lanes).all(|lane| self.canceled[lane] || self.settled[lane])
    }

    /// Reserve up to `limit` lanes in lane order. The coordinator hands these
    /// out; none is settled until `confirm`.
    fn reserve(&mut self, limit: usize) -> Vec<LaneKey> {
        let mut out = Vec::with_capacity(limit);
        for lane in 0..self.lanes {
            if out.len() >= limit {
                break;
            }
            if self.is_ready_lane(lane) {
                self.reserved[lane] = true;
                out.push(self.key(lane));
            }
        }
        out
    }

    fn settle(&mut self, key: LaneKey, admitted: bool) {
        if key.wave != self.wave || key.lane >= self.lanes {
            return;
        }
        self.reserved[key.lane] = false;
        if admitted {
            self.settled[key.lane] = true;
        }
    }

    /// Release a reservation without settling (a retry).
    fn release(&mut self, key: LaneKey) {
        if key.wave == self.wave && key.lane < self.lanes {
            self.reserved[key.lane] = false;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Idle,
    Starting(u64),
    Running(u64),
}

#[derive(Debug)]
struct Round {
    step: u64,
    free: Vec<usize>,
    local: Vec<BTreeSet<LaneKey>>,
    arrived: usize,
    /// Which ranks already contributed to this round. A second call from the
    /// same rank for one step is a protocol fault (the departure barrier
    /// releases a rank only after it read the decision).
    seen: Vec<bool>,
    decision: Option<Decision>,
    readers: usize,
}

#[derive(Debug)]
struct ConfirmRound {
    step: u64,
    results: Vec<Option<Vec<(LaneKey, Outcome)>>>,
    arrived: usize,
    seen: Vec<bool>,
    outcome: Option<Confirmation>,
    readers: usize,
}

struct State {
    aborted: Option<String>,
    phases: Vec<Phase>,
    /// Live lane count published by each rank. A join needs at least one live
    /// lane on every rank: a wave with nothing to decode has no boundary loop
    /// to adopt it.
    live: Vec<usize>,
    /// Ranks that have withdrawn their live count for this wave and cannot
    /// publish another lane: `finish_wave` returned true, so the rank has no
    /// boundary loop left to adopt a join. One such rank is enough to make a
    /// join impossible (every rank must advertise a live lane), so the front
    /// classifies the next cohort Initial instead of waiting for an exit that
    /// cannot publish one.
    finished: Vec<bool>,
    initial: Option<Cohort>,
    joins: VecDeque<Cohort>,
    /// Cancellations that outlive their cohort object (a cohort can settle on
    /// its other lanes while the front still waits on a canceled lane's EOF).
    canceled: BTreeSet<LaneKey>,
    /// Typed refusals a stale boundary issued to join lanes. The front reads
    /// this to answer those lanes even when a rank dropped its job before the
    /// stale call reached it. Cleared with the wave's cancellations.
    refused: std::collections::BTreeMap<LaneKey, String>,
    /// Whether each rank has a media/non-chat row parked in its wave's
    /// `deferred` queue. A park is a world fact: the front writes every lane
    /// to every rank, so the same row is parked everywhere. While every rank
    /// reports one, the boundary withholds new join admissions so the running
    /// cohort drains and the single path can own the state row and page
    /// window it needs.
    deferred: Vec<bool>,
    epoch: u64,
    round: Option<Round>,
    confirm: Option<ConfirmRound>,
    /// The last boundary step whose round was created. A new round may only
    /// be step N+1; anything else is a skipped or replayed boundary.
    last_step: Option<u64>,
    /// The same generation guard for the confirmation barrier.
    last_confirm_step: Option<u64>,
}

impl State {
    fn all_running(&self) -> bool {
        !self.phases.is_empty()
            && self
                .phases
                .iter()
                .all(|phase| matches!(phase, Phase::Running(_)))
    }

    fn all_live(&self) -> bool {
        !self.live.is_empty() && self.live.iter().all(|lanes| *lanes > 0)
    }

    fn any_finished(&self) -> bool {
        self.finished.iter().any(|finished| *finished)
    }

    fn all_same_start(&self, wave: u64) -> bool {
        !self.phases.is_empty()
            && self
                .phases
                .iter()
                .all(|phase| *phase == Phase::Starting(wave))
    }

    fn running_wave(&self) -> Option<u64> {
        let mut waves = self.phases.iter().filter_map(|phase| match phase {
            Phase::Running(wave) => Some(*wave),
            _ => None,
        });
        let first = waves.next()?;
        waves.all(|wave| wave == first).then_some(first)
    }
}

/// The process-wide mid-wave membership coordinator.
///
/// One instance is owned by `RankWorld`; every rank thread and the world front
/// share it. `degree == 1` (a single-rank boot with the continuous switch) has
/// no peers, so every barrier releases on its single arrival.
pub struct WorldAdmission {
    degree: usize,
    timeout: Duration,
    announce_deadline: Duration,
    state: Mutex<State>,
    cv: Condvar,
    /// Wakes only the front's live-lane wait in [`Self::announce_cohort`].
    /// `set_live` and `finish_wave` publish every boundary; waking the
    /// boundary/confirmation/leave waiters for a count they do not read would
    /// turn every rank's live-count republish into a scheduling event.
    live_cv: Condvar,
}

impl std::fmt::Debug for WorldAdmission {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorldAdmission")
            .field("degree", &self.degree)
            .field("timeout", &self.timeout)
            .finish()
    }
}

impl WorldAdmission {
    #[must_use]
    pub fn new(degree: usize) -> Self {
        Self::with_timeout(degree, BOUNDARY_TIMEOUT)
    }

    #[must_use]
    pub fn with_timeout(degree: usize, timeout: Duration) -> Self {
        Self::with_deadlines(degree, timeout, ANNOUNCE_DEADLINE)
    }

    /// Both fail-safe deadlines. The protocol tests shorten them so a hung
    /// front or rank fails in milliseconds instead of minutes.
    #[must_use]
    fn with_deadlines(degree: usize, timeout: Duration, announce_deadline: Duration) -> Self {
        assert!(degree > 0, "a rank world has at least one rank");
        Self {
            degree,
            timeout,
            announce_deadline,
            state: Mutex::new(State {
                aborted: None,
                phases: vec![Phase::Idle; degree],
                live: vec![0; degree],
                finished: vec![false; degree],
                initial: None,
                joins: VecDeque::new(),
                canceled: BTreeSet::new(),
                refused: std::collections::BTreeMap::new(),
                deferred: vec![false; degree],
                epoch: 0,
                round: None,
                confirm: None,
                last_step: None,
                last_confirm_step: None,
            }),
            cv: Condvar::new(),
            live_cv: Condvar::new(),
        }
    }

    /// The number of ranks taking part.
    #[must_use]
    #[allow(dead_code)] // read by the front trace and the protocol tests
    pub fn degree(&self) -> usize {
        self.degree
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn notify(&self) {
        self.cv.notify_all();
        self.live_cv.notify_all();
    }

    fn abort_locked(state: &mut State, reason: impl Into<String>) -> WorldError {
        let reason = reason.into();
        let error = WorldError(reason.clone());
        if state.aborted.is_none() {
            state.aborted = Some(reason);
        }
        error
    }

    fn poison(&self, reason: impl Into<String>) -> WorldError {
        let mut state = self.lock();
        let error = Self::abort_locked(&mut state, reason);
        self.notify();
        error
    }

    fn aborted(&self, state: &State) -> Option<WorldError> {
        state.aborted.clone().map(WorldError)
    }

    /// Wait on the condition variable until `deadline`, turning a timeout into
    /// a poisoned world. The return is the reacquired guard.
    fn wait<'a>(
        &self,
        state: std::sync::MutexGuard<'a, State>,
        deadline: Instant,
        what: &str,
    ) -> Result<std::sync::MutexGuard<'a, State>> {
        self.wait_on(&self.cv, state, deadline, what)
    }

    fn wait_on<'a>(
        &self,
        cv: &Condvar,
        state: std::sync::MutexGuard<'a, State>,
        deadline: Instant,
        what: &str,
    ) -> Result<std::sync::MutexGuard<'a, State>> {
        let now = Instant::now();
        if now >= deadline {
            // `poison` takes the same mutex: release the guard first or the
            // timeout path deadlocks instead of failing typed.
            drop(state);
            return Err(self.poison(format!(
                "stream admission timed out after {:?} waiting for {what}",
                self.timeout
            )));
        }
        let (state, timed) = cv
            .wait_timeout(state, deadline - now)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if timed.timed_out() {
            if let Some(error) = self.aborted(&state) {
                return Err(error);
            }
            drop(state);
            return Err(self.poison(format!(
                "stream admission timed out after {:?} waiting for {what}",
                self.timeout
            )));
        }
        if let Some(error) = self.aborted(&state) {
            return Err(error);
        }
        Ok(state)
    }

    /// Fail every current and future protocol call.
    pub fn abort(&self, reason: impl Into<String>) {
        let mut state = self.lock();
        if state.aborted.is_none() {
            state.aborted = Some(reason.into());
        }
        self.notify();
    }

    #[must_use]
    #[allow(dead_code)] // read by the front trace and the protocol tests
    pub fn aborted_reason(&self) -> Option<String> {
        self.lock().aborted.clone()
    }

    /// The current membership epoch: incremented once per admitted lane.
    #[must_use]
    #[allow(dead_code)] // read by the front trace and the protocol tests
    pub fn epoch(&self) -> u64 {
        self.lock().epoch
    }

    /// How many announced join cohorts are not fully settled. A rank must not
    /// leave a running wave while this is nonzero: the front has promised the
    /// cohort to every rank, and only the boundary can adopt it.
    #[must_use]
    #[allow(dead_code)] // read by the front trace and the protocol tests
    pub fn pending_joins(&self) -> usize {
        self.lock().joins.len()
    }

    /// Whether `key` is a lane of a pending join cohort that this rank has not
    /// been handed yet. A pre-admission proposal is only useful for such a
    /// lane: an initial cohort (or an unannounced delivery) is not admitted by
    /// a boundary.
    #[must_use]
    pub fn is_pending_join(&self, key: LaneKey) -> bool {
        let state = self.lock();
        state.joins.iter().any(|cohort| {
            cohort.wave == key.wave && key.lane < cohort.lanes && cohort.is_ready_lane(key.lane)
        })
    }

    /// Whether `rank` is blocked entering `wave`. The staggered-restart tests
    /// use this to hold a peer in its old wave until one rank has entered the
    /// next one, which is the ordering the production threads produce when
    /// they leave at different times.
    #[cfg(test)]
    pub fn waiting_to_enter(&self, rank: usize, wave: u64) -> bool {
        matches!(
            self.lock().phases.get(rank),
            Some(Phase::Starting(current)) if *current == wave
        )
    }

    /// Whether a join cohort may be announced now: every rank is running and
    /// no initial wave is outstanding.
    #[must_use]
    #[allow(dead_code)] // lower-level primitive used by the front/tests
    pub fn joinable(&self) -> bool {
        let state = self.lock();
        state.aborted.is_none()
            && state.all_running()
            && state.all_live()
            && state.initial.is_none()
    }

    /// Announce a cohort that the front is about to write to every rank while
    /// they are running. Returns `false` when the world is not ready; the
    /// caller then treats the cohort as the next initial wave instead.
    #[allow(dead_code)] // lower-level primitive used by the front/tests
    pub fn announce_join(&self, wave: u64, lanes: usize, canceled: &[bool]) -> bool {
        let mut state = self.lock();
        if state.aborted.is_some()
            || !state.all_running()
            || !state.all_live()
            || state.initial.is_some()
            || state.joins.iter().any(|cohort| cohort.wave == wave)
        {
            return false;
        }
        state.joins.push_back(Cohort::new(wave, lanes, canceled));
        self.notify();
        true
    }

    /// Classify and announce one front cohort atomically. A cohort announced
    /// while every rank is running and advertising a live lane joins the wave;
    /// one announced while the world is settling, or after a running rank has
    /// withdrawn its last lane and left, becomes the next initial wave.
    ///
    /// A running world that has not advertised a live lane yet is waited on,
    /// not classified Initial: the cohort the front just wrote is at the ranks
    /// but has not reached a boundary, and calling the next one the next
    /// initial wave would park it behind the predecessor's whole response —
    /// the one-whole-request stagger removes. `finish_wave`
    /// withdraws the rank's live count atomically with its pending-join check,
    /// so the wait ends as a join when a lane lands and as an initial wave when
    /// every rank leaves. Waiting for an outstanding initial wave to start is
    /// what serialises two initial dispatches.
    pub fn announce_cohort(
        &self,
        wave: u64,
        lanes: usize,
        canceled: &[bool],
    ) -> Result<CohortKind> {
        let deadline = Instant::now() + self.timeout;
        let mut state = self.lock();
        loop {
            if let Some(error) = self.aborted(&state) {
                return Err(error);
            }
            if state.joins.iter().any(|cohort| cohort.wave == wave) {
                return Err(Self::abort_locked(
                    &mut state,
                    format!("wave {wave} was announced twice"),
                ));
            }
            if state.initial.is_some() {
                // The previous initial wave has not started on every rank yet.
                // Its membership and this one must not overlap.
                state = self.wait(state, deadline, "the outstanding initial wave to start")?;
                continue;
            }
            if state.all_running() {
                if state.all_live() {
                    state.joins.push_back(Cohort::new(wave, lanes, canceled));
                    self.notify();
                    return Ok(CohortKind::Join);
                }
                // Running, but no rank has published a live lane: either the
                // predecessor cohort is on its way to a boundary (adopt this
                // one as a join when it lands) or a rank has withdrawn its last
                // lane and is leaving. The live count is the only fact that
                // separates them, plus the terminal withdrawal: a rank whose
                // `finish_wave` returned true cannot publish a lane or adopt a
                // join, so `all_live` can never become true again in this wave.
                if state.any_finished() {
                    state.initial = Some(Cohort::new(wave, lanes, canceled));
                    self.notify();
                    return Ok(CohortKind::Initial);
                }
                state = self.wait_on(
                    &self.live_cv,
                    state,
                    deadline,
                    "a live lane before this cohort can join",
                )?;
                continue;
            }
            state.initial = Some(Cohort::new(wave, lanes, canceled));
            self.notify();
            return Ok(CohortKind::Initial);
        }
    }

    /// The wave id of the initial cohort that has been announced but has not
    /// started on every rank yet.
    #[must_use]
    #[allow(dead_code)] // lower-level primitive used by the front/tests
    pub fn outstanding_initial(&self) -> Option<u64> {
        self.lock().initial.as_ref().map(|cohort| cohort.wave)
    }

    /// Announce the next wave that will be dispatched whole to every rank.
    /// Only the front calls this; at most one may be outstanding.
    #[allow(dead_code)] // lower-level primitive used by the front/tests
    pub fn announce_initial(&self, wave: u64, lanes: usize, canceled: &[bool]) -> Result<()> {
        let mut state = self.lock();
        if let Some(error) = self.aborted(&state) {
            return Err(error);
        }
        if state.initial.is_some() {
            return Err(Self::abort_locked(
                &mut state,
                format!("a second initial wave was announced before wave {wave} started"),
            ));
        }
        if state.joins.iter().any(|cohort| cohort.wave == wave) {
            return Err(Self::abort_locked(
                &mut state,
                format!("wave {wave} was announced both as an initial wave and as a join"),
            ));
        }
        state.initial = Some(Cohort::new(wave, lanes, canceled));
        self.notify();
        Ok(())
    }

    /// Wait until every rank has entered the same initial wave. The front uses
    /// this to serialise dispatches: a second initial cohort is not written
    /// until the first is running on every rank.
    pub fn await_initial_started(&self, wave: u64) -> Result<()> {
        let deadline = Instant::now() + self.timeout;
        let mut state = self.lock();
        loop {
            if let Some(error) = self.aborted(&state) {
                return Err(error);
            }
            if state.all_same_start(wave) || state.running_wave() == Some(wave) {
                return Ok(());
            }
            state = self.wait(state, deadline, "the initial wave to start")?;
        }
    }

    /// Enter the initial wave on one rank. Every rank must enter the same wave;
    /// the call blocks until the whole world has, then marks all ranks running.
    ///
    /// A rank that is still finishing the previous wave calls this after its
    /// last lane, so a cohort cannot start on one rank while another is still
    /// decoding the old set.
    pub fn enter_wave(&self, rank: usize, wave: u64) -> Result<()> {
        if rank >= self.degree {
            return Err(WorldError(format!(
                "rank {rank} is outside the {}-rank world",
                self.degree
            )));
        }
        let deadline = Instant::now() + self.timeout;
        let mut state = self.lock();
        if let Some(error) = self.aborted(&state) {
            return Err(error);
        }
        match state.phases[rank] {
            Phase::Running(current) if current == wave => return Ok(()),
            Phase::Starting(current) if current == wave => {}
            Phase::Running(current) => {
                return Err(Self::abort_locked(
                    &mut state,
                    format!(
                        "rank {rank} entered wave {wave} while wave {current} was still running"
                    ),
                ));
            }
            _ => state.phases[rank] = Phase::Starting(wave),
        }
        self.notify();
        loop {
            if let Some(error) = self.aborted(&state) {
                return Err(error);
            }
            // The last entrant may have completed the transition after this
            // rank was notified but before it reacquired the lock.
            if state.running_wave() == Some(wave) {
                return Ok(());
            }
            // A rank waiting on a different wave can never meet this one. It is
            // a front-protocol fault, not a slow rank.
            if let Some(Phase::Starting(other)) = state
                .phases
                .iter()
                .find(|phase| matches!(phase, Phase::Starting(w) if *w != wave))
            {
                let reason = format!(
                    "rank {rank} entered wave {wave} while a peer entered wave {other}; the \
                     front dispatched two initial waves"
                );
                return Err(Self::abort_locked(&mut state, reason));
            }
            if state.all_same_start(wave) {
                match state.initial.as_ref() {
                    Some(initial) if initial.wave != wave => {
                        let reason = format!(
                            "rank {rank} started wave {wave} but the front announced wave {} \
                             as the initial wave",
                            initial.wave
                        );
                        return Err(Self::abort_locked(&mut state, reason));
                    }
                    Some(_) => {
                        state.initial = None;
                    }
                    None => {
                        // A join cohort cannot become the next initial wave
                        // unless the front re-announced it. Fail closed rather
                        // than run two rank loops with different ownership.
                        let reason =
                            format!("rank {rank} started wave {wave} with no initial announcement");
                        return Err(Self::abort_locked(&mut state, reason));
                    }
                }
                // This is the only point where every rank has left its previous
                // boundary loop. Reset the generation here, not on entry: ranks
                // leave a wave at staggered times, so the first entrant cannot
                // see every peer idle. Resetting on entry left the previous
                // wave's consumed round in place, and the next wave's first
                // `boundary(0)` was read as a step mismatch ("rank N called
                // boundary step 0 while the world was at step 319"). Every rank
                // is Starting(wave) here, so no rank is reading the old round.
                state.round = None;
                state.confirm = None;
                state.last_step = None;
                state.last_confirm_step = None;
                for phase in &mut state.phases {
                    *phase = Phase::Running(wave);
                }
                // A new wave has no parked single-path row and no rank has
                // withdrawn from it yet.
                state.deferred = vec![false; self.degree];
                state.finished = vec![false; self.degree];
                self.notify();
                return Ok(());
            }
            state = self.wait(state, deadline, "the initial wave to start on every rank")?;
        }
    }

    /// Publish this rank's live lane count. A join is only formed while every
    /// rank has at least one live lane; a wave with nothing to decode has no
    /// boundary loop to adopt it. The first lane a rank publishes wakes the
    /// front waiting in [`Self::announce_cohort`], so a cohort that arrives
    /// between a wave's admission and its first boundary joins it instead of
    /// becoming a serialised initial wave.
    pub fn set_live(&self, rank: usize, lanes: usize) {
        // Only a change that crosses zero can change `all_live`, the predicate
        // the front waits on; a boundary's 8 -> 7 republish does not wake every
        // waiter. A count that goes 1 -> 0 is still notified: it makes the
        // join impossible, and the wait then ends by timeout or a withdrawal.
        let crossed_zero = {
            let mut state = self.lock();
            // A rank that publishes a lane is not finished: `finish_wave` may
            // have recorded a withdrawal while the rank still had boundaries
            // to run, and that terminal fact must not outlive a later lane.
            if lanes > 0 {
                if let Some(finished) = state.finished.get_mut(rank) {
                    *finished = false;
                }
            }
            match state.live.get_mut(rank) {
                Some(slot) if *slot != lanes => {
                    let crossed = (*slot == 0) != (lanes == 0);
                    *slot = lanes;
                    crossed
                }
                _ => false,
            }
        };
        if crossed_zero {
            self.live_cv.notify_all();
        }
    }

    /// Publish whether this rank has a media/non-chat row parked in the
    /// wave's `deferred` queue.
    ///
    /// A parked row cannot join a decode step: the single path owns its own
    /// state row, page window and feature slot, and no lane may hold those
    /// when it runs. A continuous wave can be kept alive forever by joins, so
    /// the parked row would otherwise wait out the whole arrival stream
    /// (known risk 5). The world therefore treats a park as a fact it acts
    /// on: while every rank reports one, [`Self::drain_waiting`] is true, the
    /// boundary withholds new join admissions, and the current cohort is
    /// finite. The parked rows run at the first boundary whose published step
    /// plan reports the world drained, and joins resume once they have run.
    ///
    /// The front writes every lane to every rank, so all ranks park the same
    /// row at the same boundary. The flag is cleared when the rank leaves or
    /// enters a wave.
    pub fn set_deferred(&self, rank: usize, parked: bool) {
        if let Some(slot) = self.lock().deferred.get_mut(rank) {
            *slot = parked;
        }
    }

    /// Whether every rank has a parked single-path row.
    ///
    /// The boundary reads this to withhold join admissions and the front reads
    /// it to stop forming new join cohorts, so no client is announced into a
    /// wave that is draining for the single path. Every rank writes the flag
    /// before its boundary call, so the value is world-agreed by the time all
    /// ranks arrive at the round.
    #[must_use]
    pub fn drain_waiting(&self) -> bool {
        let state = self.lock();
        !state.deferred.is_empty() && state.deferred.iter().all(|parked| *parked)
    }

    /// Withdraw this rank's live count and say whether it may leave the wave.
    ///
    /// The publish and the pending-join test are one critical section on
    /// purpose. The front forms a join only when every rank advertises a live
    /// lane, and a rank whose last prefill lane finished after its final
    /// boundary has no boundary loop left to adopt one. Publishing the zero
    /// only after a separate pending-join check read false left a window where
    /// the front saw the stale count, announced a join, and this rank failed
    /// the world closed at `leave_wave` after the grace. Returning `false`
    /// means the rank must keep running boundaries until the promised cohort
    /// settles.
    pub fn finish_wave(&self, rank: usize) -> bool {
        let mut state = self.lock();
        if let Some(slot) = state.live.get_mut(rank) {
            *slot = 0;
        }
        let finished = state.aborted.is_none() && state.joins.is_empty();
        if finished {
            if let Some(slot) = state.finished.get_mut(rank) {
                *slot = true;
            }
        }
        // A front waiting at the exit seam must see the withdrawal: with this
        // rank unable to publish a lane, the cohort is the next initial wave,
        // not a join to wait for. Only the live-lane waiter reads it.
        self.live_cv.notify_all();
        finished
    }

    /// Refuse every announced join cohort because the running wave ended
    /// without a boundary that could adopt it.
    ///
    /// A wave can fail at a plan round. The rank then has no boundary loop to
    /// adopt a promised cohort, and `leave_wave` would otherwise wait the
    /// leave grace and abort the world — the continuous front's stop. Draining
    /// the cohorts here is the typed alternative: every lane is canceled (so
    /// the front reads a missing rank response as absence) and carries the
    /// same reason. The front answers a buffered lane, and a stream before its
    /// 200 header, with one typed 500; a stream that already started is closed
    /// (a truncated stream, not a hang). The world stays up and the next
    /// cohort is a normal initial wave.
    ///
    /// This is only for a wave that is not aborting the world. A real world
    /// abort poisons the state and every waiter is released by `aborted`.
    pub fn fail_pending_joins(&self, reason: &str) {
        let mut state = self.lock();
        let cohorts = std::mem::take(&mut state.joins);
        for cohort in cohorts {
            for lane in 0..cohort.lanes {
                let key = cohort.key(lane);
                state.canceled.insert(key);
                state.refused.insert(key, reason.to_string());
            }
        }
        self.notify();
    }

    /// Leave the running wave on one rank. A rank may not leave while a join
    /// cohort is outstanding: the boundary must adopt it first, or the front's
    /// promised membership would be dropped.
    pub fn leave_wave(&self, rank: usize, wave: u64) -> Result<()> {
        if rank >= self.degree {
            return Err(WorldError(format!(
                "rank {rank} is outside the {}-rank world",
                self.degree
            )));
        }
        // A normal finish has already adopted or requeued every announced
        // cohort; this grace covers the narrow window between the front's
        // announcement and this rank's last boundary. A rank that has no
        // boundary loop left cannot adopt the join, so it fails the world
        // closed instead of deadlocking every peer at the boundary.
        let deadline = Instant::now() + self.timeout.min(LEAVE_GRACE);
        let mut state = self.lock();
        loop {
            if let Some(error) = self.aborted(&state) {
                return Err(error);
            }
            if !matches!(state.phases.get(rank), Some(Phase::Running(current)) if *current == wave)
                && !matches!(state.phases.get(rank), Some(Phase::Starting(current)) if *current == wave)
            {
                // Already idle: leaving twice is harmless, but a different
                // wave is a protocol fault.
                if matches!(state.phases.get(rank), Some(Phase::Running(other)) if *other != wave) {
                    return Err(Self::abort_locked(
                        &mut state,
                        format!("rank {rank} left wave {wave} while running another wave"),
                    ));
                }
                state.deferred[rank] = false;
                return Ok(());
            }
            if state.joins.is_empty() {
                state.phases[rank] = Phase::Idle;
                state.live[rank] = 0;
                state.deferred[rank] = false;
                self.notify();
                return Ok(());
            }
            let now = Instant::now();
            if now >= deadline {
                let error = Self::abort_locked(
                    &mut state,
                    format!(
                        "rank {rank} cannot leave wave {wave}: a join cohort is still pending                          and this rank has no boundary loop to adopt it"
                    ),
                );
                self.notify();
                return Err(error);
            }
            let (next, timed) = self
                .cv
                .wait_timeout(state, deadline - now)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state = next;
            if timed.timed_out() && !state.joins.is_empty() {
                let error = Self::abort_locked(
                    &mut state,
                    format!(
                        "rank {rank} cannot leave wave {wave}: a join cohort is still pending                          and this rank has no boundary loop to adopt it"
                    ),
                );
                self.notify();
                return Err(error);
            }
        }
    }

    /// The boundary decision for one rank. Every rank calls this exactly once
    /// per decode boundary, in the same order, with its own free-slot count and
    /// the tagged lanes it holds locally.
    pub fn boundary(
        &self,
        rank: usize,
        step: u64,
        free: usize,
        local: &BTreeSet<LaneKey>,
    ) -> Result<Decision> {
        if rank >= self.degree {
            return Err(WorldError(format!(
                "rank {rank} is outside the {}-rank world",
                self.degree
            )));
        }
        let deadline = Instant::now() + self.timeout;
        let mut state = self.lock();
        loop {
            if let Some(error) = self.aborted(&state) {
                return Err(error);
            }
            match state.round.as_ref().map(|round| round.step) {
                Some(current) if current == step => break,
                Some(current) if step == current.saturating_add(1) => {
                    // Departure barrier: step N+1 does not begin until every
                    // rank has consumed step N. A rank released as soon as it
                    // increments `readers` could otherwise call the next step
                    // while a peer still holds step N, which the peer's late
                    // read sees as a step mismatch (or as a second decision
                    // for one round).
                    let drained = state.round.as_ref().is_some_and(|round| {
                        round.decision.is_some() && round.readers >= self.degree
                    });
                    if drained {
                        state.round = None;
                        continue;
                    }
                    state = self.wait(
                        state,
                        deadline,
                        "every rank to consume the boundary decision",
                    )?;
                }
                Some(current) if step < current => {
                    // The world has consumed this generation and moved on. A
                    // lagging rank must not poison the world: refuse only the
                    // join lanes waiting at its boundary and report the step it
                    // can retry. The running cohort on every rank keeps going.
                    let resume = match state.round.as_ref() {
                        Some(round) if round.decision.is_some() && round.readers >= self.degree => {
                            current.saturating_add(1)
                        }
                        _ => current,
                    };
                    return Ok(Self::stale_decision(&mut state, step, resume));
                }
                Some(current) => {
                    // A rank that jumped past the next step is a genuine
                    // protocol fault; only a rank behind the world is a stale
                    // delivery we can refuse lane-by-lane.
                    let reason = format!(
                        "rank {rank} called boundary step {step} while the world was at step \
                         {current}; a rank skipped a boundary"
                    );
                    return Err(Self::abort_locked(&mut state, reason));
                }
                None => {
                    if let Some(last) = state.last_step {
                        if step <= last {
                            // The last round was already consumed and removed.
                            // Retry at the next generation instead of aborting.
                            return Ok(Self::stale_decision(
                                &mut state,
                                step,
                                last.saturating_add(1),
                            ));
                        }
                        if step > last.saturating_add(1) {
                            let reason = format!(
                                "rank {rank} called boundary step {step} after step {last}; a \
                                 rank skipped a boundary"
                            );
                            return Err(Self::abort_locked(&mut state, reason));
                        }
                    }
                    state.last_step = Some(step);
                    let mut free_by_rank = vec![usize::MAX; self.degree];
                    free_by_rank[rank] = free;
                    let mut local_by_rank = vec![BTreeSet::new(); self.degree];
                    local_by_rank[rank] = local.clone();
                    state.round = Some(Round {
                        step,
                        free: free_by_rank,
                        local: local_by_rank,
                        arrived: 0,
                        seen: vec![false; self.degree],
                        decision: None,
                        readers: 0,
                    });
                    self.notify();
                    break;
                }
            }
        }
        {
            // The loop above either installed `state.round = Some(..)` for this
            // step and broke, or returned; `state` is still locked, so no other
            // rank can clear it between the break and this borrow.
            let round = state.round.as_mut().expect("a round for this step");
            if round.seen[rank] {
                let reason =
                    format!("rank {rank} called boundary step {step} twice before consuming it");
                return Err(Self::abort_locked(&mut state, reason));
            }
            round.seen[rank] = true;
            round.free[rank] = free;
            round.local[rank] = local.clone();
            round.arrived += 1;
        }
        if state
            .round
            .as_ref()
            .is_some_and(|round| round.arrived >= self.degree)
        {
            let decision = match Self::decide(&mut state, self.announce_deadline) {
                Ok(decision) => decision,
                Err(error) => {
                    self.notify();
                    return Err(error);
                }
            };
            if let Some(round) = state.round.as_mut() {
                round.decision = Some(decision);
            }
            self.notify();
        }
        loop {
            if let Some(error) = self.aborted(&state) {
                return Err(error);
            }
            let ready = state.round.as_ref().and_then(|round| {
                (round.step == step)
                    .then_some(round.decision.clone())
                    .flatten()
            });
            if let Some(decision) = ready {
                if let Some(round) = state.round.as_mut() {
                    round.readers += 1;
                }
                self.notify();
                return Ok(decision);
            }
            state = self.wait(state, deadline, "every rank to reach the decode boundary")?;
        }
    }

    /// Compute the membership delta shared by every rank. Called with the state
    /// lock held after all ranks arrived for one step.
    ///
    /// The first time every rank reports the head cohort's ready lanes, the
    /// cohort is marked delivered and the dead-front deadline stops applying.
    /// A cohort that is never delivered aborts the world here instead of
    /// leaving a rank in an empty-boundary loop forever.
    fn decide(state: &mut State, announce_deadline: Duration) -> Result<Decision> {
        if state.round.is_none() {
            return Ok(Decision {
                admit: Vec::new(),
                epoch: state.epoch,
                stale: None,
            });
        }
        let (free, drained, ready_by_cohort) = {
            // The guard immediately above returned when `state.round` was
            // `None`; `state` is borrowed mutably for this whole function.
            let round = state.round.as_ref().expect("round checked");
            let free = round
                .free
                .iter()
                .copied()
                .min()
                .unwrap_or(0)
                .min(usize::MAX - 1);
            // A rank publishes its live lane count before the boundary. When
            // every rank reports zero, no lane is decoding: the wave drained.
            // A drained world admits every waiting cohort up to the free rows
            // in one decision, exactly as a wave would, instead of spending
            // one boundary per announced cohort. `live` includes prefilling
            // joiners; the rank's local `lives.is_empty()` check inside the
            // same boundary runs their ladders whole.
            let drained = !state.live.is_empty() && state.live.iter().all(|lanes| *lanes == 0);
            let ready_by_cohort: Vec<Vec<LaneKey>> = if drained {
                state.joins.iter().map(Cohort::ready_keys).collect()
            } else {
                state
                    .joins
                    .front()
                    .map(|front| vec![front.ready_keys()])
                    .unwrap_or_default()
            };
            (free, drained, ready_by_cohort)
        };
        let delivered_by: Vec<bool> = ready_by_cohort
            .iter()
            .map(|needed| {
                needed.iter().all(|key| {
                    state
                        .round
                        .as_ref()
                        .is_some_and(|round| round.local.iter().all(|local| local.contains(key)))
                })
            })
            .collect();
        // The first time every rank reports a cohort's ready lanes, the cohort
        // is marked delivered and the dead-front deadline stops applying. In
        // the drained path this covers every cohort in the same boundary.
        for (index, delivered) in delivered_by.iter().enumerate() {
            if !*delivered {
                break;
            }
            if let Some(cohort) = state.joins.get_mut(index) {
                cohort.delivered = true;
            }
        }
        if let Some(error) = Self::expire_undelivered(state, announce_deadline) {
            return Err(error);
        }
        if free == 0 || !delivered_by.first().copied().unwrap_or(false) {
            return Ok(Decision {
                admit: Vec::new(),
                epoch: state.epoch,
                stale: None,
            });
        }
        let admit = if drained {
            let mut admit = Vec::new();
            for cohort in state.joins.iter_mut() {
                if !cohort.delivered {
                    // FIFO: a later cohort is never adopted past an earlier
                    // one whose lanes have not reached every rank.
                    break;
                }
                let remaining = free.saturating_sub(admit.len());
                if remaining == 0 {
                    break;
                }
                admit.extend(cohort.reserve(remaining));
            }
            admit
        } else {
            let Some(front) = state.joins.front_mut() else {
                return Ok(Decision {
                    admit: Vec::new(),
                    epoch: state.epoch,
                    stale: None,
                });
            };
            front.reserve(free)
        };
        if admit.is_empty() {
            return Ok(Decision {
                admit,
                epoch: state.epoch,
                stale: None,
            });
        }
        let epoch = state.epoch + admit.len() as u64;
        Ok(Decision {
            admit,
            epoch,
            stale: None,
        })
    }

    /// Refuse the announced joins a stale boundary call can no longer adopt.
    /// The world is not poisoned: the returned decision names the step the
    /// caller must retry, and every refused lane is recorded with the same
    /// typed reason so the front can answer it even if a rank dropped the job
    /// before the stale call reached it. The running lane set is untouched.
    fn stale_decision(state: &mut State, requested: u64, resume: u64) -> Decision {
        let reason = format!(
            "admission boundary moved past this join (requested step {requested}, world at step \
             {resume}); the running cohort continued"
        );
        let mut keys = Vec::new();
        for cohort in state.joins.iter_mut() {
            for key in cohort.ready_keys() {
                cohort.canceled[key.lane] = true;
                keys.push(key);
            }
        }
        for key in &keys {
            state.canceled.insert(*key);
            state.refused.insert(*key, reason.clone());
        }
        state.joins.retain(|cohort| !cohort.settled());
        Decision {
            admit: Vec::new(),
            epoch: state.epoch,
            stale: Some(StaleStep {
                requested,
                resume,
                refused: keys,
            }),
        }
    }

    /// The typed refusal recorded for `key` by a stale boundary, if any.
    #[must_use]
    pub fn refusal(&self, key: LaneKey) -> Option<String> {
        self.lock().refused.get(&key).cloned()
    }

    /// Fail the world closed when an announced join never reaches the ranks.
    /// Callers notify the condition variable on the returned error path.
    fn expire_undelivered(state: &mut State, grace: Duration) -> Option<WorldError> {
        let now = Instant::now();
        let expired = state
            .joins
            .iter()
            .find(|cohort| {
                !cohort.delivered && now.saturating_duration_since(cohort.announced_at) > grace
            })
            .map(|cohort| cohort.wave)?;
        Some(Self::abort_locked(
            state,
            format!(
                "wave {expired} was announced but its lanes did not reach every rank within \
                 {grace:?}; the world front is not delivering"
            ),
        ))
    }

    /// Confirm every lane of one boundary's delta. Every rank calls this exactly
    /// once after its admission attempts; the call blocks until every rank has
    /// reported. Rank-local capacity differences are resolved (admit only what
    /// every rank admitted, retry the rest); a different lane set still fails
    /// the world closed.
    pub fn confirm(
        &self,
        rank: usize,
        step: u64,
        results: &[(LaneKey, Outcome)],
    ) -> Result<Confirmation> {
        if rank >= self.degree {
            return Err(WorldError(format!(
                "rank {rank} is outside the {}-rank world",
                self.degree
            )));
        }
        let deadline = Instant::now() + self.timeout;
        let mut state = self.lock();
        loop {
            if let Some(error) = self.aborted(&state) {
                return Err(error);
            }
            if let Some(error) = Self::expire_undelivered(&mut state, self.announce_deadline) {
                self.notify();
                return Err(error);
            }
            match state.confirm.as_ref().map(|round| round.step) {
                Some(current) if current == step => break,
                Some(current) if step == current.saturating_add(1) => {
                    // The same departure barrier as `boundary`: a rank may not
                    // confirm step N+1 until every peer has consumed step N's
                    // outcome.
                    let drained = state.confirm.as_ref().is_some_and(|round| {
                        round.outcome.is_some() && round.readers >= self.degree
                    });
                    if drained {
                        state.confirm = None;
                        continue;
                    }
                    state = self.wait(state, deadline, "every rank to consume the confirmation")?;
                }
                Some(current) => {
                    let reason = format!(
                        "rank {rank} confirmed step {step} while the world was confirming step \
                         {current}"
                    );
                    return Err(Self::abort_locked(&mut state, reason));
                }
                None => {
                    if let Some(last) = state.last_confirm_step {
                        if step <= last {
                            let reason = format!(
                                "rank {rank} confirmed step {step} after step {last} was consumed"
                            );
                            return Err(Self::abort_locked(&mut state, reason));
                        }
                        if step > last.saturating_add(1) {
                            let reason = format!(
                                "rank {rank} confirmed step {step} after step {last}; a rank \
                                 skipped a confirmation"
                            );
                            return Err(Self::abort_locked(&mut state, reason));
                        }
                    }
                    state.last_confirm_step = Some(step);
                    let mut by_rank = vec![None; self.degree];
                    by_rank[rank] = Some(results.to_vec());
                    state.confirm = Some(ConfirmRound {
                        step,
                        results: by_rank,
                        arrived: 0,
                        seen: vec![false; self.degree],
                        outcome: None,
                        readers: 0,
                    });
                    self.notify();
                    break;
                }
            }
        }
        {
            // As in `boundary`: the loop installed `state.confirm = Some(..)`
            // for this step and broke, and the lock excludes another rank.
            let round = state
                .confirm
                .as_mut()
                .expect("a confirm round for this step");
            if round.seen[rank] {
                let reason = format!("rank {rank} confirmed step {step} twice before consuming it");
                return Err(Self::abort_locked(&mut state, reason));
            }
            round.seen[rank] = true;
            round.results[rank] = Some(results.to_vec());
            round.arrived += 1;
        }
        if state
            .confirm
            .as_ref()
            .is_some_and(|round| round.arrived >= self.degree)
        {
            match Self::apply_confirm(&mut state) {
                Ok(outcome) => {
                    if let Some(round) = state.confirm.as_mut() {
                        round.outcome = Some(outcome);
                    }
                    self.notify();
                }
                Err(error) => {
                    self.notify();
                    return Err(error);
                }
            }
        }
        loop {
            if let Some(error) = self.aborted(&state) {
                return Err(error);
            }
            let ready = state.confirm.as_ref().and_then(|round| {
                (round.step == step)
                    .then_some(round.outcome.clone())
                    .flatten()
            });
            if let Some(outcome) = ready {
                if let Some(round) = state.confirm.as_mut() {
                    round.readers += 1;
                }
                self.notify();
                return Ok(outcome);
            }
            state = self.wait(state, deadline, "every rank to confirm the boundary delta")?;
        }
    }

    /// Resolve one boundary's admission attempts into the world's membership
    /// delta.
    ///
    /// Admission is rank-local: a rank can be out of snapshot rows, a page
    /// window or a pool lease while its peers are not. Those are ordinary
    /// capacity differences, so they do not fail the world:
    ///
    /// * every rank admitted the lane → it is live and the epoch advances;
    /// * every rank refused the lane → it is refused (each rank already holds
    ///   its typed answer;
    /// * any other combination → the lane is retried at a later boundary, and
    ///   the ranks that admitted it withdraw their reservation.
    ///
    /// Every rank must still report the same *lane set*. A different delta is a
    /// boundary fault, not a capacity difference, and still fails the world
    /// closed rather than launching two lane shapes.
    fn apply_confirm(state: &mut State) -> Result<Confirmation> {
        let Some(round) = state.confirm.as_ref() else {
            return Ok(Confirmation {
                epoch: state.epoch,
                ..Confirmation::default()
            });
        };
        let reports: Vec<Vec<(LaneKey, Outcome)>> = round
            .results
            .iter()
            .map(|results| results.clone().unwrap_or_default())
            .collect();
        let first = &reports[0];
        for (rank, report) in reports.iter().enumerate().skip(1) {
            if report.len() != first.len()
                || report
                    .iter()
                    .zip(first)
                    .any(|((key, _), (base, _))| key != base)
            {
                let reason = format!(
                    "rank {rank} confirmed a different lane set than rank 0: {:?} vs {:?}",
                    report.iter().map(|(key, _)| *key).collect::<Vec<_>>(),
                    first.iter().map(|(key, _)| *key).collect::<Vec<_>>()
                );
                return Err(Self::abort_locked(state, reason));
            }
        }
        let mut outcome = Confirmation {
            epoch: state.epoch,
            ..Confirmation::default()
        };
        for (index, (key, _)) in first.iter().enumerate() {
            let mut admitted = true;
            let mut refused = true;
            for report in &reports {
                match report[index].1 {
                    Outcome::Admitted => refused = false,
                    Outcome::Refused => admitted = false,
                    Outcome::Retry => {
                        admitted = false;
                        refused = false;
                    }
                }
            }
            let Some(cohort) = state
                .joins
                .iter_mut()
                .find(|cohort| cohort.wave == key.wave)
            else {
                continue;
            };
            if admitted {
                cohort.settle(*key, true);
                state.epoch += 1;
                outcome.admitted.push(*key);
            } else if refused {
                cohort.settle(*key, true);
                outcome.refused.push(*key);
            } else {
                cohort.release(*key);
                outcome.retry.push(*key);
            }
        }
        state.joins.retain(|cohort| !cohort.settled());
        outcome.epoch = state.epoch;
        Ok(outcome)
    }

    /// Mark a lane canceled. A lane that is already reserved or settled cannot
    /// be withdrawn: its state row/pages are already part of the wave.
    pub fn cancel(&self, key: LaneKey) {
        fn cancel_in(cohort: &mut Cohort, key: LaneKey) {
            if cohort.wave == key.wave
                && key.lane < cohort.lanes
                && !cohort.reserved[key.lane]
                && !cohort.settled[key.lane]
            {
                cohort.canceled[key.lane] = true;
            }
        }
        let mut state = self.lock();
        let mut was_live = false;
        for cohort in state.joins.iter_mut() {
            let before = cohort.canceled.clone();
            cancel_in(cohort, key);
            was_live |= cohort.canceled != before;
        }
        if let Some(cohort) = state.initial.as_mut() {
            let before = cohort.canceled.clone();
            cancel_in(cohort, key);
            was_live |= cohort.canceled != before;
        }
        if was_live {
            state.canceled.insert(key);
        }
        state.joins.retain(|cohort| !cohort.settled());
        self.notify();
    }

    /// Whether `key` was canceled before it was reserved. Diagnostic: the front
    /// uses its own record to skip the request; ranks use the cohort mask.
    #[must_use]
    pub fn is_canceled(&self, key: LaneKey) -> bool {
        let state = self.lock();
        state.canceled.contains(&key)
            || state
                .joins
                .iter()
                .chain(state.initial.iter())
                .find(|cohort| cohort.wave == key.wave)
                .is_some_and(|cohort| key.lane < cohort.lanes && cohort.canceled[key.lane])
    }

    /// Release the cancellation and typed-refusal records for one finished
    /// front wave.
    pub fn forget_wave(&self, wave: u64) {
        let mut state = self.lock();
        state.canceled.retain(|key| key.wave != wave);
        state.refused.retain(|key, _| key.wave != wave);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::sync::{Arc, Barrier};

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum LaunchKind {
        Prefill,
        Decode,
    }

    /// The fake rank's own bounded-prefill cadence. The serving path's turns
    /// are plan-owned (`launch_plan::plan_work`); this double keeps the
    /// membership tests' two-launch boundary without importing the planner.
    const FAKE_JOIN_BUDGET_US: u64 = 200_000;

    /// Which fake joiners advance one launch inside `budget_us`, starting at
    /// `cursor` and wrapping. At least one lane always advances.
    fn fake_prefill_turns(costs: &[u64], cursor: usize, budget_us: u64) -> Vec<usize> {
        if costs.is_empty() {
            return Vec::new();
        }
        let mut order = Vec::with_capacity(costs.len());
        let mut spent = 0u64;
        for turn in 0..costs.len() {
            let index = (cursor % costs.len() + turn) % costs.len();
            let cost = costs[index];
            if !order.is_empty() && spent.saturating_add(cost) > budget_us {
                break;
            }
            spent = spent.saturating_add(cost);
            order.push(index);
        }
        order
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct Launch {
        rank: usize,
        step: u64,
        kind: LaunchKind,
        lanes: Vec<LaneKey>,
    }

    /// One fake rank's engine. It owns the lane set, a FIFO of admitted lanes
    /// whose (fake) prefill needs `chunks` launches, and the set of tagged
    /// lanes delivered by the front. Every launch is recorded in `trace`.
    struct FakeRank {
        rank: usize,
        live: Vec<LaneKey>,
        joining: Vec<(LaneKey, usize)>,
        held: BTreeSet<LaneKey>,
        trace: Arc<Mutex<Vec<Launch>>>,
        outcomes: Vec<(LaneKey, Outcome)>,
        /// The first joining lane the next boundary tries, so a wide lane
        /// cannot starve the lanes behind it.
        cursor: usize,
    }

    impl FakeRank {
        fn new(rank: usize, trace: Arc<Mutex<Vec<Launch>>>) -> Self {
            Self {
                rank,
                live: Vec::new(),
                joining: Vec::new(),
                held: BTreeSet::new(),
                trace,
                outcomes: Vec::new(),
                cursor: 0,
            }
        }

        fn record(&self, step: u64, kind: LaunchKind, lanes: Vec<LaneKey>) {
            self.trace.lock().unwrap().push(Launch {
                rank: self.rank,
                step,
                kind,
                lanes,
            });
        }

        fn free(&self, max_batch: usize) -> usize {
            // A joining lane owns its physical row: the production boundary
            // appends `joining` to `lives` before it computes its free slots.
            max_batch.saturating_sub(self.live.len() + self.joining.len())
        }

        /// Every fake prefill chunk is a 1024-token launch, the measured
        /// joiner cap. Two fit the 200 ms boundary budget (178 ms).
        const CHUNK_COST_US: u64 = 89_000;

        /// One boundary iteration: finish the scripted lane, deliver the
        /// scripted arrivals, ask the coordinator, admit and confirm, then
        /// advance every admitted joiner the budget allows and one decode
        /// launch. When no lane decodes (`live` empty) the whole ladder of
        /// every joining lane runs at once, exactly as a wave would prefill.
        fn step(
            &mut self,
            world: &WorldAdmission,
            step: u64,
            max_batch: usize,
            finish: Option<LaneKey>,
            deliver: &[LaneKey],
            chunks: &std::collections::HashMap<LaneKey, usize>,
        ) -> Result<()> {
            if let Some(done) = finish {
                self.live.retain(|key| *key != done);
            }
            for key in deliver {
                self.held.insert(*key);
            }
            let decision = world.boundary(self.rank, step, self.free(max_batch), &self.held)?;
            self.outcomes.clear();
            for key in &decision.admit {
                self.held.remove(key);
                let result = if chunks.contains_key(key) {
                    Outcome::Admitted
                } else {
                    Outcome::Refused
                };
                self.outcomes.push((*key, result));
                if result == Outcome::Admitted {
                    let count = chunks.get(key).copied().unwrap_or(1).max(1);
                    self.joining.push((*key, count));
                }
            }
            world.confirm(self.rank, step, &self.outcomes)?;
            self.prefill(step);
            if !self.live.is_empty() {
                self.record(step, LaunchKind::Decode, self.live.clone());
            }
            Ok(())
        }

        /// Advance the joining lanes: the whole set when the wave drained (no
        /// decode lane), otherwise `fake_prefill_turns`' budgeted turns.
        fn prefill(&mut self, step: u64) {
            if self.live.is_empty() {
                // A drained continuous server must not be slower than wave
                // mode: every admitted lane's whole ladder runs now.
                while !self.joining.is_empty() {
                    let mut completed = Vec::new();
                    for index in 0..self.joining.len() {
                        let key = self.joining[index].0;
                        self.record(step, LaunchKind::Prefill, vec![key]);
                        let (_, left) = &mut self.joining[index];
                        *left = left.saturating_sub(1);
                        if *left == 0 {
                            completed.push((index, key));
                        }
                    }
                    for (index, key) in completed.into_iter().rev() {
                        self.joining.remove(index);
                        self.live.push(key);
                    }
                }
                self.cursor = 0;
                return;
            }
            let costs = vec![Self::CHUNK_COST_US; self.joining.len()];
            let turns = fake_prefill_turns(&costs, self.cursor, FAKE_JOIN_BUDGET_US);
            let original_len = self.joining.len();
            let mut completed = Vec::new();
            for index in &turns {
                let key = self.joining[*index].0;
                self.record(step, LaunchKind::Prefill, vec![key]);
                let (_, left) = &mut self.joining[*index];
                *left = left.saturating_sub(1);
                if *left == 0 {
                    completed.push((*index, key));
                }
            }
            // `turns` wraps from a rotating cursor, so completed indices are
            // not ascending. Remove from the back of an ascending list or a
            // later removal reads past the shortened vector.
            completed.sort_by_key(|(index, _)| *index);
            for (index, key) in completed.into_iter().rev() {
                self.joining.remove(index);
                self.live.push(key);
            }
            self.cursor = match turns.last() {
                Some(last) if !self.joining.is_empty() => {
                    ((last + 1) % original_len.max(1)).min(self.joining.len() - 1)
                }
                _ => 0,
            };
        }
    }

    fn keys(wave: u64, lanes: usize) -> Vec<LaneKey> {
        (0..lanes).map(|lane| LaneKey::new(wave, lane)).collect()
    }

    /// Publish a live lane on every fake rank: a join requires one on each.
    fn set_live_all(world: &WorldAdmission) {
        for rank in 0..world.degree() {
            world.set_live(rank, 1);
        }
    }

    fn boundary_pair(
        world: &WorldAdmission,
        step: u64,
        free: usize,
        local0: &BTreeSet<LaneKey>,
        local1: &BTreeSet<LaneKey>,
    ) -> (Result<Decision>, Result<Decision>) {
        std::thread::scope(|scope| {
            let one = scope.spawn(|| world.boundary(0, step, free, local0));
            let other = world.boundary(1, step, free, local1);
            (one.join().unwrap(), other)
        })
    }

    fn confirm_pair(
        world: &WorldAdmission,
        step: u64,
        r0: &[(LaneKey, Outcome)],
        r1: &[(LaneKey, Outcome)],
    ) -> (Result<Confirmation>, Result<Confirmation>) {
        std::thread::scope(|scope| {
            let one = scope.spawn(|| world.confirm(0, step, r0));
            let other = world.confirm(1, step, r1);
            (one.join().unwrap(), other)
        })
    }

    /// Run `degree` fake ranks over `steps` boundaries with scripted arrivals
    /// and returns the launch trace per rank.
    fn run(
        degree: usize,
        steps: u64,
        max_batch: usize,
        initial: Vec<LaneKey>,
        joins: Vec<(Vec<LaneKey>, u64)>, // (lanes, deliver_before_step)
        finish: Vec<(LaneKey, u64)>,
        chunks: std::collections::HashMap<LaneKey, usize>,
    ) -> (Vec<Vec<Launch>>, Arc<WorldAdmission>) {
        let world = Arc::new(WorldAdmission::with_timeout(
            degree,
            Duration::from_secs(10),
        ));
        let wave = initial[0].wave;
        world
            .announce_initial(wave, initial.len(), &vec![false; initial.len()])
            .expect("initial announcement");
        let trace = Arc::new(Mutex::new(Vec::new()));
        let (entered_tx, entered_rx) = mpsc::channel();
        let go = Arc::new(Barrier::new(degree + 1));
        let mut rank_threads = Vec::new();
        for rank in 0..degree {
            let world = Arc::clone(&world);
            let trace = Arc::clone(&trace);
            let go = Arc::clone(&go);
            let entered_tx = entered_tx.clone();
            let initial = initial.clone();
            let joins = joins.clone();
            let finish = finish.clone();
            let chunks = chunks.clone();
            rank_threads.push(std::thread::spawn(move || {
                let mut fake = FakeRank::new(rank, trace);
                let mut initial_keys = initial.clone();
                initial_keys.sort();
                fake.live = initial_keys;
                world.enter_wave(rank, wave).expect("enter initial wave");
                world.set_live(rank, initial.len().max(1));
                entered_tx.send(()).expect("entered");
                go.wait();
                for step in 0..steps {
                    let deliver: Vec<LaneKey> = joins
                        .iter()
                        .filter(|(_, at)| *at == step)
                        .flat_map(|(lanes, _)| lanes.iter().copied())
                        .collect();
                    let done = finish
                        .iter()
                        .find(|(_, at)| *at == step)
                        .map(|(key, _)| *key);
                    fake.step(&world, step, max_batch, done, &deliver, &chunks)
                        .expect("fake rank boundary");
                }
                fake
            }));
        }
        drop(entered_tx);
        for _ in 0..degree {
            entered_rx.recv().expect("every rank entered");
        }
        assert!(world.joinable(), "every rank is running");
        // Announce every cohort before the first step. A cohort whose lanes are
        // not delivered yet is simply not adopted: delivery is scripted per
        // step, exactly as an HTTP front would deliver it.
        for (lanes, _) in &joins {
            let mut canceled = vec![false; lanes.len()];
            if world.is_canceled(lanes[0]) {
                canceled[0] = true;
            }
            assert!(
                world.announce_join(lanes[0].wave, lanes.len(), &canceled),
                "join announced"
            );
        }
        go.wait();
        let _ranks: Vec<FakeRank> = rank_threads
            .into_iter()
            .map(|thread| thread.join().expect("fake rank thread"))
            .collect();
        let trace = trace.lock().unwrap().clone();
        let mut per_rank = vec![Vec::new(); degree];
        for mut launch in trace {
            if let Some(slot) = per_rank.get_mut(launch.rank) {
                // The rank id is trace metadata, not part of the lane-set
                // agreement this backend tests; normalize it so two ranks'
                // traces compare directly.
                launch.rank = 0;
                slot.push(launch);
            }
        }
        (per_rank, world)
    }

    /// A request that arrives while a wave decodes is adopted on every rank at
    /// the next boundary, prefills once, and joins the following decode step.
    #[test]
    fn a_mid_wave_join_prefills_at_the_next_boundary_and_joins_on_every_rank() {
        let initial = keys(1, 2);
        let join = keys(2, 1);
        let mut chunks = std::collections::HashMap::new();
        chunks.insert(join[0], 1);
        let (ranks, world) = run(
            3,
            4,
            8,
            initial.clone(),
            vec![(join.clone(), 1)],
            Vec::new(),
            chunks,
        );
        for rank in 1..3 {
            assert_eq!(ranks[0], ranks[rank], "rank {rank} diverged");
        }
        assert!(
            !ranks[0]
                .iter()
                .any(|launch| launch.step == 0 && launch.kind == LaunchKind::Prefill),
            "the join must not prefill before its boundary"
        );
        let prefill_at_one = ranks[0]
            .iter()
            .find(|launch| launch.step == 1 && launch.kind == LaunchKind::Prefill)
            .expect("the join prefills at the next boundary");
        assert_eq!(prefill_at_one.lanes, join);
        let decode_at_one = ranks[0]
            .iter()
            .find(|launch| launch.step == 1 && launch.kind == LaunchKind::Decode)
            .expect("the joined step decodes");
        assert_eq!(
            decode_at_one.lanes,
            vec![initial[0], initial[1], join[0]],
            "the join is live in the following decode step"
        );
        assert!(world.aborted_reason().is_none());
    }

    /// Two live lanes select one exact-width decode graph, the width at which
    /// `Serving::dense_lookahead_possible` prefetches. A join announced into
    /// that wave must still be admitted at the next boundary and the wave must
    /// keep decoding: the production gate refuses the prefetch while the join
    /// is pending or prefilling, so the join prefill cannot race a prefetched
    /// step. This is the fake-rank half of the regression (the predicate half
    /// is `a_join_refuses_the_dense_lookahead_at_a_two_lane_width`).
    #[test]
    fn a_join_at_a_two_lane_lookahead_width_is_admitted_without_an_abort() {
        let initial = keys(21, 2);
        let join = keys(22, 1);
        let mut chunks = std::collections::HashMap::new();
        chunks.insert(join[0], 1);
        let (ranks, world) = run(
            2,
            3,
            8,
            initial.clone(),
            vec![(join.clone(), 1)],
            Vec::new(),
            chunks,
        );
        assert_eq!(ranks[0], ranks[1], "both ranks agree on every launch");
        let decode_at_zero = ranks[0]
            .iter()
            .find(|launch| launch.step == 0 && launch.kind == LaunchKind::Decode)
            .expect("the two-lane wave decodes");
        assert_eq!(
            decode_at_zero.lanes, initial,
            "two lanes are the lookahead width"
        );
        let prefill_at_one = ranks[0]
            .iter()
            .find(|launch| launch.step == 1 && launch.kind == LaunchKind::Prefill)
            .expect("the join prefills at its first boundary");
        assert_eq!(prefill_at_one.lanes, join);
        let decode_at_one = ranks[0]
            .iter()
            .find(|launch| launch.step == 1 && launch.kind == LaunchKind::Decode)
            .expect("the wave continues with the joiner");
        assert_eq!(
            decode_at_one.lanes,
            vec![initial[0], initial[1], join[0]],
            "the joiner is live beside both running lanes"
        );
        assert_eq!(world.epoch(), 1, "exactly one lane was admitted");
        assert!(
            world.aborted_reason().is_none(),
            "the join must not abort the world: {:?}",
            world.aborted_reason()
        );
    }

    /// The running lanes' decode sequence is unchanged by a join: same launch
    /// order, same survivors; the join is appended in cohort order.
    #[test]
    fn the_running_lanes_launch_sequence_is_otherwise_unchanged() {
        let initial = keys(7, 3);
        let join = keys(8, 1);
        let mut chunks = std::collections::HashMap::new();
        chunks.insert(join[0], 1);
        let (with_join, _) = run(
            2,
            4,
            8,
            initial.clone(),
            vec![(join.clone(), 2)],
            Vec::new(),
            chunks,
        );
        let (baseline, _) = run(
            2,
            4,
            8,
            initial.clone(),
            Vec::new(),
            Vec::new(),
            Default::default(),
        );
        let decodes: Vec<Vec<LaneKey>> = with_join[0]
            .iter()
            .filter(|launch| launch.kind == LaunchKind::Decode)
            .map(|launch| launch.lanes.clone())
            .collect();
        let baseline_decodes: Vec<Vec<LaneKey>> = baseline[0]
            .iter()
            .filter(|launch| launch.kind == LaunchKind::Decode)
            .map(|launch| launch.lanes.clone())
            .collect();
        assert_eq!(decodes[..2], baseline_decodes[..2], "pre-join steps match");
        for (joined, base) in decodes.iter().zip(baseline_decodes.iter()) {
            assert_eq!(
                &joined[..base.len()],
                base.as_slice(),
                "the surviving lanes keep their order; only the tail is new"
            );
        }
    }

    /// A lane finishing and a lane joining in the same boundary reuse the freed
    /// slot; the decode step runs survivors plus the new lane.
    #[test]
    fn a_finish_and_a_join_in_one_boundary_use_the_same_slot() {
        let initial = keys(10, 2);
        let join = keys(11, 1);
        let mut chunks = std::collections::HashMap::new();
        chunks.insert(join[0], 1);
        let (ranks, _) = run(
            2,
            3,
            2,
            initial.clone(),
            vec![(join.clone(), 1)],
            vec![(initial[0], 1)],
            chunks,
        );
        let decode = ranks[0]
            .iter()
            .find(|launch| launch.step == 1 && launch.kind == LaunchKind::Decode)
            .expect("a decode step");
        assert_eq!(decode.lanes, vec![initial[1], join[0]]);
        assert_eq!(
            decode.lanes.len(),
            2,
            "the freed slot is refilled at the boundary"
        );
    }

    /// An eight-client closed loop stays at eight live lanes: one lane finishes
    /// and one queued lane joins in each boundary.
    #[test]
    fn refill_keeps_an_eight_client_closed_loop_at_eight_lanes() {
        let initial = keys(20, 8);
        let mut joins = Vec::new();
        let mut finish = Vec::new();
        for i in 0..6u64 {
            let wave = 21 + i;
            joins.push((keys(wave, 1), i));
            finish.push((initial[i as usize], i));
        }
        let mut chunks = std::collections::HashMap::new();
        for (lanes, _) in &joins {
            for key in lanes {
                chunks.insert(*key, 1);
            }
        }
        let (ranks, _) = run(2, 7, 8, initial.clone(), joins, finish, chunks);
        let decodes: Vec<usize> = ranks[0]
            .iter()
            .filter(|launch| launch.kind == LaunchKind::Decode)
            .map(|launch| launch.lanes.len())
            .collect();
        assert_eq!(decodes, vec![8, 8, 8, 8, 8, 8, 8]);
    }

    /// A canceled queued lane is removed before admission. It never prefills and
    /// never appears in a decode launch; its siblings are unaffected.
    #[test]
    fn a_canceled_join_is_not_admitted() {
        let initial = keys(30, 2);
        let join = keys(31, 2);
        let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
        // A join announced while idle is refused; joins need every rank running.
        assert!(!world.announce_join(31, 2, &[false, false]));
        world.announce_initial(30, 2, &[false, false]).unwrap();
        std::thread::scope(|scope| {
            let one = scope.spawn(|| world.enter_wave(0, 30));
            world.enter_wave(1, 30).unwrap();
            one.join().unwrap().unwrap();
        });
        set_live_all(&world);
        assert!(world.announce_join(31, 2, &[false, false]));
        world.cancel(LaneKey::new(31, 1));
        let local: BTreeSet<LaneKey> = join.iter().copied().collect();
        let (d0, d1) = boundary_pair(&world, 0, 8, &local, &local);
        let d0 = d0.unwrap();
        let d1 = d1.unwrap();
        assert_eq!(d0.admit, vec![join[0]]);
        assert_eq!(d0, d1);
        let one = [(join[0], Outcome::Admitted)];
        let (c0, c1) = confirm_pair(&world, 0, &one, &one);
        let c0 = c0.unwrap();
        let c1 = c1.unwrap();
        assert_eq!(c0, c1);
        assert_eq!(
            world.pending_joins(),
            0,
            "the canceled lane settles the cohort"
        );
        let _ = initial;
    }

    /// A join that cannot be admitted yet is retried on the next boundary and
    /// is not checked off the cohort.
    #[test]
    fn a_retry_keeps_the_cohort_for_the_next_boundary() {
        let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
        world.announce_initial(40, 0, &[]).unwrap();
        std::thread::scope(|scope| {
            let one = scope.spawn(|| world.enter_wave(0, 40));
            world.enter_wave(1, 40).unwrap();
            one.join().unwrap().unwrap();
        });
        set_live_all(&world);
        assert!(world.announce_join(41, 1, &[false]));
        let key = LaneKey::new(41, 0);
        let local: BTreeSet<LaneKey> = [key].into_iter().collect();
        let (d0, d1) = boundary_pair(&world, 0, 1, &local, &local);
        assert_eq!(d0.unwrap().admit, vec![key]);
        assert_eq!(d1.unwrap().admit, vec![key]);
        let retry = [(key, Outcome::Retry)];
        let (c0, c1) = confirm_pair(&world, 0, &retry, &retry);
        let c0 = c0.unwrap();
        let c1 = c1.unwrap();
        assert_eq!(c0.retry, vec![key]);
        assert_eq!(c0, c1);
        assert_eq!(world.pending_joins(), 1);
        let (d0, d1) = boundary_pair(&world, 1, 1, &local, &local);
        assert_eq!(d0.unwrap().admit, vec![key]);
        assert_eq!(d1.unwrap().admit, vec![key]);
    }

    /// A rank that is missing one lane of the announced cohort cannot have it
    /// adopted: the boundary is empty on every rank until delivery is complete.
    /// This is what keeps HTTP arrival order out of membership.
    #[test]
    fn a_partially_delivered_cohort_is_not_adopted() {
        let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
        world.announce_initial(50, 0, &[]).unwrap();
        std::thread::scope(|scope| {
            let one = scope.spawn(|| world.enter_wave(0, 50));
            world.enter_wave(1, 50).unwrap();
            one.join().unwrap().unwrap();
        });
        set_live_all(&world);
        assert!(world.announce_join(51, 2, &[false, false]));
        let late = LaneKey::new(51, 1);
        let rank0: BTreeSet<LaneKey> = [LaneKey::new(51, 0), late].into_iter().collect();
        let rank1: BTreeSet<LaneKey> = [LaneKey::new(51, 0)].into_iter().collect();
        let (d0, d1) = boundary_pair(&world, 0, 2, &rank0, &rank1);
        assert!(d0.unwrap().admit.is_empty());
        assert!(d1.unwrap().admit.is_empty());
        let (c0, c1) = confirm_pair(&world, 0, &[], &[]);
        assert_eq!(c0.unwrap(), c1.unwrap());
        assert_eq!(world.pending_joins(), 1);
    }

    /// Rank-local capacity differences are normal: a rank that admitted the
    /// lane and a rank that could not place it yet resolve to a retry, not a
    /// world abort. The admitted rank withdraws; the lane is handed out again.
    #[test]
    fn a_rank_local_retry_against_an_admission_is_retried_not_aborted() {
        let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
        world.announce_initial(60, 0, &[]).unwrap();
        std::thread::scope(|scope| {
            let one = scope.spawn(|| world.enter_wave(0, 60));
            world.enter_wave(1, 60).unwrap();
            one.join().unwrap().unwrap();
        });
        set_live_all(&world);
        assert!(world.announce_join(61, 1, &[false]));
        let key = LaneKey::new(61, 0);
        let local: BTreeSet<LaneKey> = [key].into_iter().collect();
        let (d0, d1) = boundary_pair(&world, 0, 1, &local, &local);
        assert_eq!(d0.unwrap().admit, vec![key]);
        assert_eq!(d1.unwrap().admit, vec![key]);
        let admitted = [(key, Outcome::Admitted)];
        let wait = [(key, Outcome::Retry)];
        let (c0, c1) = confirm_pair(&world, 0, &admitted, &wait);
        let c0 = c0.unwrap();
        let c1 = c1.unwrap();
        assert_eq!(c0, c1, "both ranks see the same retry");
        assert_eq!(c0.retry, vec![key]);
        assert!(c0.admitted.is_empty());
        assert_eq!(world.epoch(), 0, "a retry does not advance membership");
        assert_eq!(world.pending_joins(), 1, "the cohort stays for the retry");
        assert!(world.aborted_reason().is_none());
        // The next boundary hands the same lane out again and both ranks now
        // admit it.
        let (d0, d1) = boundary_pair(&world, 1, 1, &local, &local);
        assert_eq!(d0.unwrap().admit, vec![key]);
        assert_eq!(d1.unwrap().admit, vec![key]);
        let both = [(key, Outcome::Admitted)];
        let (c0, c1) = confirm_pair(&world, 1, &both, &both);
        assert_eq!(c0.unwrap().admitted, vec![key]);
        assert_eq!(c1.unwrap().admitted, vec![key]);
        assert_eq!(world.epoch(), 1);
        assert_eq!(world.pending_joins(), 0);
    }

    /// A refusal on one rank against an admission on another is also a
    /// capacity difference: the lane is retried, not dropped and not fatal.
    #[test]
    fn a_rank_local_refusal_against_an_admission_is_retried_not_aborted() {
        let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
        world.announce_initial(62, 0, &[]).unwrap();
        std::thread::scope(|scope| {
            let one = scope.spawn(|| world.enter_wave(0, 62));
            world.enter_wave(1, 62).unwrap();
            one.join().unwrap().unwrap();
        });
        set_live_all(&world);
        assert!(world.announce_join(63, 1, &[false]));
        let key = LaneKey::new(63, 0);
        let local: BTreeSet<LaneKey> = [key].into_iter().collect();
        let (d0, d1) = boundary_pair(&world, 0, 1, &local, &local);
        d0.unwrap();
        d1.unwrap();
        let admitted = [(key, Outcome::Admitted)];
        let refused = [(key, Outcome::Refused)];
        let (c0, c1) = confirm_pair(&world, 0, &admitted, &refused);
        let c0 = c0.unwrap();
        let c1 = c1.unwrap();
        assert_eq!(c0, c1);
        assert_eq!(c0.retry, vec![key]);
        assert!(c0.refused.is_empty());
        assert_eq!(world.pending_joins(), 1);
        assert!(world.aborted_reason().is_none());
    }

    /// Every rank refusing is a settled refusal: the cohort drops the lane and
    /// the epoch does not advance.
    #[test]
    fn an_all_rank_refusal_settles_the_lane() {
        let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
        world.announce_initial(64, 0, &[]).unwrap();
        std::thread::scope(|scope| {
            let one = scope.spawn(|| world.enter_wave(0, 64));
            world.enter_wave(1, 64).unwrap();
            one.join().unwrap().unwrap();
        });
        set_live_all(&world);
        assert!(world.announce_join(65, 1, &[false]));
        let key = LaneKey::new(65, 0);
        let local: BTreeSet<LaneKey> = [key].into_iter().collect();
        let (d0, d1) = boundary_pair(&world, 0, 1, &local, &local);
        d0.unwrap();
        d1.unwrap();
        let refused = [(key, Outcome::Refused)];
        let (c0, c1) = confirm_pair(&world, 0, &refused, &refused);
        assert_eq!(c0.unwrap().refused, vec![key]);
        assert_eq!(c1.unwrap().refused, vec![key]);
        assert_eq!(world.pending_joins(), 0);
        assert_eq!(world.epoch(), 0);
    }

    /// A different lane set (not a different outcome) is still a boundary
    /// protocol fault: two ranks cannot launch different lane shapes.
    #[test]
    fn a_confirmed_lane_set_mismatch_aborts_the_world() {
        let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
        world.announce_initial(66, 0, &[]).unwrap();
        std::thread::scope(|scope| {
            let one = scope.spawn(|| world.enter_wave(0, 66));
            world.enter_wave(1, 66).unwrap();
            one.join().unwrap().unwrap();
        });
        set_live_all(&world);
        assert!(world.announce_join(67, 1, &[false]));
        let key = LaneKey::new(67, 0);
        let local: BTreeSet<LaneKey> = [key].into_iter().collect();
        let (d0, d1) = boundary_pair(&world, 0, 1, &local, &local);
        d0.unwrap();
        d1.unwrap();
        let one = [(key, Outcome::Admitted)];
        let other: [(LaneKey, Outcome); 0] = [];
        let (c0, c1) = confirm_pair(&world, 0, &one, &other);
        assert!(c0.is_err(), "the first confirmer wakes with the abort");
        assert!(c1.is_err(), "the mismatching confirmer fails typed");
        assert!(world.aborted_reason().is_some(), "the world is poisoned");
        assert!(world.boundary(0, 1, 1, &local).is_err());
    }

    /// A rank that has read step N must be able to start step N+1 while a peer
    /// is still reading N. The consumption barrier makes the fast rank wait
    /// instead of reporting a step mismatch; the world never aborts.
    #[test]
    fn a_fast_rank_waits_for_peers_to_consume_step_n_before_step_n_plus_one() {
        let degree = 8;
        let world = Arc::new(WorldAdmission::with_timeout(degree, Duration::from_secs(5)));
        world.announce_initial(1, 1, &[false]).unwrap();
        for result in enter_all(&world, 1) {
            result.unwrap();
        }
        for rank in 0..degree {
            world.set_live(rank, 1);
        }
        let local = BTreeSet::new();
        let go = Arc::new(Barrier::new(degree));
        let mut results = Vec::new();
        std::thread::scope(|scope| {
            let mut peers = Vec::new();
            for rank in 1..degree {
                let world = Arc::clone(&world);
                let go = Arc::clone(&go);
                let local = local.clone();
                peers.push(scope.spawn(move || {
                    go.wait();
                    let first = world.boundary(rank, 0, 1, &local);
                    let second = world.boundary(rank, 1, 1, &local);
                    (rank, first, second)
                }));
            }
            go.wait();
            // Rank 0 arrives last at step 0, then immediately calls step 1.
            std::thread::sleep(Duration::from_millis(40));
            let first = world.boundary(0, 0, 1, &local);
            let second = world.boundary(0, 1, 1, &local);
            results.push((0, first, second));
            for peer in peers {
                results.push(peer.join().expect("a peer rank"));
            }
        });
        results.sort_by_key(|(rank, _, _)| *rank);
        assert_eq!(results.len(), degree);
        for (rank, first, second) in results {
            first.unwrap_or_else(|error| panic!("rank {rank} step 0: {error}"));
            second.unwrap_or_else(|error| panic!("rank {rank} step 1: {error}"));
        }
        assert!(
            world.aborted_reason().is_none(),
            "a fast rank never poisons the world"
        );
    }

    /// A join that the front announces but never delivers must fail the world
    /// closed instead of leaving a rank in an empty-boundary loop forever. A
    /// degree-1 world has no peer whose step mismatch could wake it.
    #[test]
    fn a_promised_join_that_is_never_delivered_fails_the_world_closed() {
        let world =
            WorldAdmission::with_deadlines(1, Duration::from_secs(5), Duration::from_millis(50));
        world.announce_initial(1, 1, &[false]).unwrap();
        world.enter_wave(0, 1).unwrap();
        world.set_live(0, 1);
        assert!(world.announce_join(2, 1, &[false]));
        assert!(
            !world.finish_wave(0),
            "the promised join keeps the rank in its boundary loop"
        );
        let local = BTreeSet::new();
        let mut error = None;
        for step in 0..200u64 {
            match world.boundary(0, step, 1, &local) {
                Ok(_) => {
                    let _ = world.confirm(0, step, &[]);
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(e) => {
                    error = Some(e.to_string());
                    break;
                }
            }
        }
        let error = error.expect("the undelivered join aborts the empty loop");
        assert!(
            error.contains("did not reach every rank"),
            "typed dead-front reason, got: {error}"
        );
        assert!(world.aborted_reason().is_some());
    }

    /// A rank cannot leave while a join is outstanding; otherwise the front's
    /// promised cohort could be dropped.
    #[test]
    fn leaving_a_wave_waits_for_an_outstanding_join() {
        let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
        world.announce_initial(70, 0, &[]).unwrap();
        std::thread::scope(|scope| {
            let one = scope.spawn(|| world.enter_wave(0, 70));
            world.enter_wave(1, 70).unwrap();
            one.join().unwrap().unwrap();
        });
        set_live_all(&world);
        assert!(world.announce_join(71, 1, &[false]));
        let leaving = {
            let world = Arc::clone(&world);
            std::thread::spawn(move || world.leave_wave(0, 70))
        };
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(world.pending_joins(), 1);
        world.cancel(LaneKey::new(71, 0));
        leaving.join().unwrap().unwrap();
    }

    /// A rank with no boundary loop left cannot adopt a promised join; it
    /// must fail the world closed instead of letting its peers block at the
    /// next boundary forever.
    #[test]
    fn leaving_with_an_unadoptable_join_fails_the_world_closed() {
        let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_millis(100)));
        world.announce_initial(120, 0, &[]).unwrap();
        std::thread::scope(|scope| {
            let one = scope.spawn(|| world.enter_wave(0, 120));
            world.enter_wave(1, 120).unwrap();
            one.join().unwrap().unwrap();
        });
        set_live_all(&world);
        assert!(world.announce_join(121, 1, &[false]));
        let result = world.leave_wave(0, 120);
        assert!(result.is_err(), "an unadoptable join must fail closed");
        assert!(world.aborted_reason().is_some());
    }

    /// A wave that fails at a plan round has no boundary loop left to adopt a
    /// promised join. Refusing the cohort typed keeps `leave_wave` from
    /// waiting out the grace and aborting the world: every rank leaves, the
    /// front has a refusal for every lane, and the next cohort is a normal
    /// initial wave.
    #[test]
    fn a_failed_wave_refuses_its_pending_join_instead_of_stopping_the_world() {
        let world = Arc::new(WorldAdmission::with_timeout(4, Duration::from_millis(100)));
        world.announce_initial(130, 0, &[]).unwrap();
        std::thread::scope(|scope| {
            let mut entered = Vec::new();
            for rank in 0..4 {
                let world = Arc::clone(&world);
                entered.push(scope.spawn(move || world.enter_wave(rank, 130)));
            }
            for handle in entered {
                handle.join().unwrap().unwrap();
            }
        });
        set_live_all(&world);
        assert!(world.announce_join(131, 2, &[false, false]));
        let reason = "the running wave ended before this join could be admitted";
        world.fail_pending_joins(reason);
        assert_eq!(world.pending_joins(), 0);
        for lane in 0..2 {
            let key = LaneKey::new(131, lane);
            assert!(
                world.is_canceled(key),
                "lane {lane} is absence for the front"
            );
            assert_eq!(world.refusal(key).as_deref(), Some(reason));
        }
        for rank in 0..4 {
            world
                .leave_wave(rank, 130)
                .unwrap_or_else(|error| panic!("rank {rank} leaves: {error}"));
        }
        assert!(
            world.aborted_reason().is_none(),
            "a failed wave is not a world abort: {:?}",
            world.aborted_reason()
        );
    }

    /// The mode predicate is the single gate the integration uses, and the
    /// flip's default is the continuous arm.
    #[test]
    fn admission_mode_predicate_and_default() {
        assert!(!AdmissionMode::Wave.is_continuous());
        assert!(AdmissionMode::Continuous.is_continuous());
        assert_eq!(
            AdmissionMode::default(),
            AdmissionMode::Continuous,
            "the continuous-admission flip installs continuous as the default"
        );
    }

    /// One fake launch backend over several fake ranks: a join recorded on one
    /// rank must be recorded identically on every rank at the same step.
    #[test]
    fn every_fake_rank_records_the_same_lane_sets_per_launch() {
        let initial = keys(80, 2);
        let join = keys(81, 2);
        let mut chunks = std::collections::HashMap::new();
        for key in &join {
            chunks.insert(*key, 1);
        }
        let (ranks, _) = run(4, 3, 8, initial, vec![(join, 1)], Vec::new(), chunks);
        let first = &ranks[0];
        assert!(!first.is_empty());
        for rank in &ranks[1..] {
            assert_eq!(first, rank);
        }
        for launch in first.iter().filter(|l| l.kind == LaunchKind::Decode) {
            // Boundary 1 adopts both lanes and both one-chunk prefills fit the
            // 200 ms budget (2 x 89 ms), so the whole cohort is live in that
            // boundary's decode launch.
            let expected = match launch.step {
                0 => 2,
                _ => 4,
            };
            assert_eq!(launch.lanes.len(), expected, "{launch:?}");
        }
    }

    /// A running wave that has not advertised a live lane yet is waited on: the
    /// predecessor cohort is at the ranks but has not reached a boundary. The
    /// first live lane makes the next cohort a join, so a backlog overlaps the
    /// running wave instead of parking one whole response per cohort.
    #[test]
    fn a_cohort_waits_for_the_running_waves_first_live_lane() {
        let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
        world.announce_initial(115, 0, &[]).unwrap();
        std::thread::scope(|scope| {
            let one = scope.spawn(|| world.enter_wave(0, 115));
            world.enter_wave(1, 115).unwrap();
            one.join().unwrap().unwrap();
        });
        assert!(!world.joinable(), "no live lane yet");
        std::thread::scope(|scope| {
            let announce = scope.spawn(|| world.announce_cohort(116, 1, &[false]));
            std::thread::sleep(Duration::from_millis(20));
            assert!(
                !announce.is_finished(),
                "the announcement waits for the live count"
            );
            set_live_all(&world);
            assert_eq!(announce.join().unwrap(), Ok(CohortKind::Join));
        });
        assert_eq!(world.pending_joins(), 1);
        assert_eq!(world.outstanding_initial(), None);
    }

    /// An announced next initial wave must not keep a finishing wave alive: if
    /// it did, the last running rank would wait for itself to leave and the
    /// initial could never start.
    #[test]
    fn an_initial_wave_does_not_keep_a_finishing_wave_alive() {
        let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
        world.announce_initial(1, 0, &[]).unwrap();
        std::thread::scope(|scope| {
            let one = scope.spawn(|| world.enter_wave(0, 1));
            world.enter_wave(1, 1).unwrap();
            one.join().unwrap().unwrap();
        });
        set_live_all(&world);
        world.leave_wave(1, 1).unwrap();
        assert_eq!(
            world.announce_cohort(2, 1, &[false]).unwrap(),
            CohortKind::Initial
        );
        assert_eq!(world.pending_joins(), 0, "an initial wave is not a join");
        assert_eq!(world.outstanding_initial(), Some(2));
        world.leave_wave(0, 1).unwrap();
        std::thread::scope(|scope| {
            let one = scope.spawn(|| world.enter_wave(0, 2));
            world.enter_wave(1, 2).unwrap();
            one.join().unwrap().unwrap();
        });
        set_live_all(&world);
        assert_eq!(world.pending_joins(), 0);
    }

    /// A cohort is a join only while every rank is running; one idle rank
    /// makes it the next initial wave.
    #[test]
    fn a_cohort_is_a_join_only_while_every_rank_runs() {
        let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
        world.announce_initial(10, 0, &[]).unwrap();
        std::thread::scope(|scope| {
            let one = scope.spawn(|| world.enter_wave(0, 10));
            world.enter_wave(1, 10).unwrap();
            one.join().unwrap().unwrap();
        });
        set_live_all(&world);
        assert_eq!(
            world.announce_cohort(11, 1, &[false]).unwrap(),
            CohortKind::Join
        );
        // Cancel the join so the rank may leave (a promised join blocks a
        // leave by design). The next cohort then arrives while one rank is
        // idle and must be initial, not a join.
        world.cancel(LaneKey::new(11, 0));
        world.leave_wave(1, 10).unwrap();
        assert_eq!(
            world.announce_cohort(12, 1, &[false]).unwrap(),
            CohortKind::Initial
        );
        assert_eq!(world.pending_joins(), 0);
    }

    /// A duplicate announcement is refused; the front uses the `false` result
    /// to fall back to an initial wave instead of forming two memberships.
    #[test]
    fn a_duplicate_join_announcement_is_refused() {
        let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
        world.announce_initial(90, 0, &[]).unwrap();
        std::thread::scope(|scope| {
            let one = scope.spawn(|| world.enter_wave(0, 90));
            world.enter_wave(1, 90).unwrap();
            one.join().unwrap().unwrap();
        });
        set_live_all(&world);
        assert!(world.announce_join(91, 1, &[false]));
        assert!(!world.announce_join(91, 1, &[false]));
        assert_eq!(world.pending_joins(), 1);
    }

    /// The epoch advances by exactly one per admitted lane, independently of
    /// the rank that observed the confirmation.
    #[test]
    fn the_epoch_advances_once_per_admitted_lane() {
        let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
        world.announce_initial(100, 0, &[]).unwrap();
        std::thread::scope(|scope| {
            let one = scope.spawn(|| world.enter_wave(0, 100));
            world.enter_wave(1, 100).unwrap();
            one.join().unwrap().unwrap();
        });
        set_live_all(&world);
        assert!(world.announce_join(101, 2, &[false, false]));
        let local: BTreeSet<LaneKey> = keys(101, 2).into_iter().collect();
        let (d0, d1) = boundary_pair(&world, 0, 2, &local, &local);
        d0.unwrap();
        d1.unwrap();
        let results = vec![
            (LaneKey::new(101, 0), Outcome::Admitted),
            (LaneKey::new(101, 1), Outcome::Admitted),
        ];
        assert_eq!(world.epoch(), 0);
        let (c0, c1) = confirm_pair(&world, 0, &results, &results);
        let c0 = c0.unwrap();
        let c1 = c1.unwrap();
        assert_eq!(c0.epoch, 2);
        assert_eq!(c0, c1);
        assert_eq!(world.epoch(), 2);
    }

    /// A single-rank continuous boot still uses the same barrier, which
    /// releases immediately and does not need a peer.
    #[test]
    fn a_single_rank_barrier_releases_on_its_own_arrival() {
        let world = WorldAdmission::with_timeout(1, Duration::from_secs(5));
        world.announce_initial(110, 1, &[false]).unwrap();
        world.enter_wave(0, 110).unwrap();
        world.set_live(0, 1);
        assert!(world.announce_join(111, 1, &[false]));
        let local: BTreeSet<LaneKey> = [LaneKey::new(111, 0)].into_iter().collect();
        let d = world.boundary(0, 0, 1, &local).unwrap();
        assert_eq!(d.admit, vec![LaneKey::new(111, 0)]);
        let c = world
            .confirm(0, 0, &[(LaneKey::new(111, 0), Outcome::Admitted)])
            .unwrap();
        assert_eq!(c.admitted.len(), 1);
    }

    /// A rank at its exit seam has withdrawn its live count before a join can
    /// be announced, and `finish_wave` records that it cannot publish another
    /// lane. The front must not wait for a lane that cannot arrive: the next
    /// cohort is the initial wave immediately, before the rank's leave. This is
    /// the seam that hung the staggered-restart stress when the front waited
    /// for `leave_wave` inside the announcement.
    #[test]
    fn a_finished_rank_withdraws_its_live_count_before_a_join_can_be_announced() {
        let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(2)));
        world.announce_initial(1, 1, &[false]).unwrap();
        std::thread::scope(|scope| {
            let one = scope.spawn(|| world.enter_wave(0, 1));
            world.enter_wave(1, 1).unwrap();
            one.join().unwrap().unwrap();
        });
        set_live_all(&world);
        // Both ranks reach the exit seam with their last published live count
        // still 1 (a joining prefill completed after that publication).
        assert!(world.finish_wave(0), "no join is pending yet");
        assert!(world.finish_wave(1), "no join is pending yet");
        assert!(
            !world.announce_join(2, 1, &[false]),
            "a finished rank advertises no live lane"
        );
        assert_eq!(
            world.announce_cohort(2, 1, &[false]).unwrap(),
            CohortKind::Initial,
            "a rank with no boundary loop left makes the cohort initial, not a join"
        );
        world.leave_wave(0, 1).unwrap();
        world.leave_wave(1, 1).unwrap();
        assert_eq!(world.pending_joins(), 0);
        assert!(world.aborted_reason().is_none());
    }

    /// A front that announces a join before the rank reaches its exit seam keeps
    /// that rank in the boundary loop. `finish_wave` reports the promise and the
    /// rank must adopt the cohort before it may leave; otherwise the front's
    /// promised lane set would be dropped.
    #[test]
    fn a_promised_join_keeps_the_rank_in_its_boundary_loop() {
        let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_millis(40)));
        world.announce_initial(1, 1, &[false]).unwrap();
        std::thread::scope(|scope| {
            let one = scope.spawn(|| world.enter_wave(0, 1));
            world.enter_wave(1, 1).unwrap();
            one.join().unwrap().unwrap();
        });
        set_live_all(&world);
        // The front still sees the stale live count from before the last
        // prefill completed, so it classifies the arrival as a join.
        assert!(world.announce_join(2, 1, &[false]));
        assert!(
            !world.finish_wave(0),
            "a promised join forbids leaving the wave"
        );
        assert!(!world.finish_wave(1));
        // The rank stays alive and its next boundary adopts the cohort.
        let local: BTreeSet<LaneKey> = keys(2, 1).into_iter().collect();
        let (d0, d1) = boundary_pair(&world, 0, 1, &local, &local);
        assert_eq!(d0.unwrap().admit, keys(2, 1));
        assert_eq!(d1.unwrap().admit, keys(2, 1));
        let results = [(LaneKey::new(2, 0), Outcome::Admitted)];
        let (c0, c1) = confirm_pair(&world, 0, &results, &results);
        c0.unwrap();
        c1.unwrap();
        assert_eq!(world.pending_joins(), 0, "the cohort settled");
        assert!(world.finish_wave(0));
        assert!(world.finish_wave(1));
        world.leave_wave(0, 1).unwrap();
        world.leave_wave(1, 1).unwrap();
        assert!(world.aborted_reason().is_none());
    }

    /// Deterministic xorshift for the seeded stress; the seed is the only
    /// source of variation, so a failing schedule is reproducible by number.
    struct SeedRng(u64);

    impl SeedRng {
        fn new(seed: u64) -> Self {
            Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
        }

        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, limit: usize) -> usize {
            (self.next() % limit.max(1) as u64) as usize
        }

        fn chance(&mut self, percent: u64) -> bool {
            self.next() % 100 < percent
        }
    }

    fn boundary_all(
        world: &WorldAdmission,
        step: u64,
        free: usize,
        local: &BTreeSet<LaneKey>,
    ) -> Vec<Result<Decision>> {
        std::thread::scope(|scope| {
            let mut peers = Vec::new();
            for rank in 1..world.degree() {
                let local = local.clone();
                peers.push(scope.spawn(move || world.boundary(rank, step, free, &local)));
            }
            let mut out = vec![world.boundary(0, step, free, local)];
            for peer in peers {
                out.push(peer.join().expect("a fake rank's boundary thread"));
            }
            out
        })
    }

    fn confirm_all(
        world: &WorldAdmission,
        step: u64,
        results: &[(LaneKey, Outcome)],
    ) -> Vec<Result<Confirmation>> {
        std::thread::scope(|scope| {
            let mut peers = Vec::new();
            for rank in 1..world.degree() {
                let results = results.to_vec();
                peers.push(scope.spawn(move || world.confirm(rank, step, &results)));
            }
            let mut out = vec![world.confirm(0, step, results)];
            for peer in peers {
                out.push(peer.join().expect("a fake rank's confirm thread"));
            }
            out
        })
    }

    fn enter_all(world: &WorldAdmission, wave: u64) -> Vec<Result<()>> {
        std::thread::scope(|scope| {
            let mut peers = Vec::new();
            for rank in 1..world.degree() {
                peers.push(scope.spawn(move || world.enter_wave(rank, wave)));
            }
            let mut out = vec![world.enter_wave(0, wave)];
            for peer in peers {
                out.push(peer.join().expect("a fake rank's enter thread"));
            }
            out
        })
    }

    /// Seeded fake-front/fake-rank stress over arrivals, cancellations,
    /// finishes and joins. Every rank withdraws its live count at its exit seam
    /// and the front may classify the next cohort in the window between that
    /// withdrawal and `leave_wave`; the world must never abort or leave a rank
    /// without a boundary loop for a promised join. Runs thousands of seeds so
    /// a rare ordering is found by number, not by another GPU run.
    #[test]
    fn randomized_arrivals_cancellations_finishes_and_joins_never_abort_the_world() {
        for seed in 0..2_000u64 {
            let mut rng = SeedRng::new(seed);
            let degree = 2 + rng.below(2);
            let max_batch = 2 + rng.below(3);
            let world = Arc::new(WorldAdmission::with_timeout(degree, Duration::from_secs(1)));
            let mut next_wave = 1u64;
            let mut pending_initial: Option<(u64, usize)> = None;
            for _round in 0..2 {
                let (wave, lanes) = match pending_initial.take() {
                    Some(pending) => pending,
                    None => {
                        let wave = next_wave;
                        next_wave += 1;
                        let lanes = 1 + rng.below(max_batch);
                        assert_eq!(
                            world
                                .announce_cohort(wave, lanes, &vec![false; lanes])
                                .unwrap_or_else(|error| panic!(
                                    "seed {seed}: initial announcement: {error}"
                                )),
                            CohortKind::Initial
                        );
                        (wave, lanes)
                    }
                };
                for result in enter_all(&world, wave) {
                    result.unwrap_or_else(|error| panic!("seed {seed}: enter wave: {error}"));
                }
                for rank in 0..degree {
                    world.set_live(rank, lanes);
                }
                let mut live = keys(wave, lanes);
                let mut joining: VecDeque<(LaneKey, usize)> = VecDeque::new();
                let mut held: BTreeSet<LaneKey> = BTreeSet::new();
                let mut chunks: std::collections::HashMap<LaneKey, usize> =
                    std::collections::HashMap::new();
                let mut canceled: BTreeSet<LaneKey> = BTreeSet::new();
                // A finite arrival budget bounds the wave's backlog; without
                // it a dense arrival stream never drains and the test measures
                // no exit at all.
                let mut arrivals_left = rng.below(4);
                let mut step = 0u64;
                let mut finished = false;
                while step < 64 {
                    // A live lane may retire before this boundary.
                    if !live.is_empty() && rng.chance(60) {
                        let victim = rng.below(live.len());
                        live.remove(victim);
                    }
                    // A cohort arrives while the wave still runs.
                    if arrivals_left > 0 && rng.chance(25) && world.joinable() {
                        arrivals_left -= 1;
                        let join_lanes = 1 + rng.below(max_batch);
                        let join_wave = next_wave;
                        next_wave += 1;
                        assert_eq!(
                            world
                                .announce_cohort(join_wave, join_lanes, &vec![false; join_lanes])
                                .unwrap_or_else(|error| panic!(
                                    "seed {seed} step {step}: join announcement: {error}"
                                )),
                            CohortKind::Join
                        );
                        for key in keys(join_wave, join_lanes) {
                            held.insert(key);
                            chunks.insert(key, 1 + rng.below(2));
                        }
                    }
                    // A queued client may disconnect before the boundary.
                    let cancel_now: Vec<LaneKey> =
                        held.iter().copied().filter(|_| rng.chance(15)).collect();
                    for key in &cancel_now {
                        world.cancel(*key);
                        canceled.insert(*key);
                    }
                    let occupied = live.len() + joining.len();
                    let free = max_batch.saturating_sub(occupied);
                    for rank in 0..degree {
                        world.set_live(rank, occupied);
                    }
                    let local = held.clone();
                    let mut agreed: Option<Decision> = None;
                    for result in boundary_all(&world, step, free, &local) {
                        let decision = result.unwrap_or_else(|error| {
                            panic!("seed {seed} step {step}: boundary: {error}")
                        });
                        if let Some(first) = &agreed {
                            assert_eq!(
                                *first, decision,
                                "seed {seed} step {step}: ranks disagreed"
                            );
                        } else {
                            agreed = Some(decision);
                        }
                    }
                    let mut results = Vec::new();
                    for key in agreed.expect("a boundary decision").admit {
                        assert!(
                            held.contains(&key),
                            "seed {seed} step {step}: admitted unheld {key:?}"
                        );
                        match rng.below(10) {
                            0 => {
                                held.remove(&key);
                                results.push((key, Outcome::Refused));
                            }
                            1 => results.push((key, Outcome::Retry)),
                            _ => {
                                held.remove(&key);
                                let count = chunks.get(&key).copied().unwrap_or(1);
                                joining.push_back((key, count));
                                results.push((key, Outcome::Admitted));
                            }
                        }
                    }
                    for result in confirm_all(&world, step, &results) {
                        result.unwrap_or_else(|error| {
                            panic!("seed {seed} step {step}: confirm: {error}")
                        });
                    }
                    // A canceled lane was never reserved; every rank drops its
                    // stream after this boundary.
                    held.retain(|key| !canceled.contains(key));
                    // One prefill chunk for the head joining lane.
                    if let Some((_, left)) = joining.front_mut() {
                        *left = left.saturating_sub(1);
                        if *left == 0 {
                            let key = joining.pop_front().expect("the head lane").0;
                            // A one-token budget finishes during prefill; it
                            // never reaches the decode set.
                            if !rng.chance(40) {
                                live.push(key);
                            }
                        }
                    }
                    step += 1;
                    if !live.is_empty() || !joining.is_empty() {
                        continue;
                    }
                    let ready: Vec<bool> =
                        (0..degree).map(|rank| world.finish_wave(rank)).collect();
                    if !ready.iter().all(|ready| *ready) {
                        // A promised join keeps the ranks in the boundary loop;
                        // the next iteration adopts it.
                        continue;
                    }
                    assert!(
                        held.is_empty(),
                        "seed {seed} step {step}: exit with held lanes"
                    );
                    // The front may classify the next arrival in the window
                    // between every rank's withdrawal and `leave_wave`.
                    if rng.chance(50) {
                        let next_lanes = 1 + rng.below(max_batch);
                        let next_id = next_wave;
                        next_wave += 1;
                        assert_eq!(
                            world
                                .announce_cohort(next_id, next_lanes, &vec![false; next_lanes])
                                .unwrap_or_else(|error| panic!(
                                    "seed {seed} step {step}: exit announcement: {error}"
                                )),
                            CohortKind::Initial,
                            "seed {seed} step {step}: a finished rank must not form a join"
                        );
                        pending_initial = Some((next_id, next_lanes));
                    }
                    for rank in 0..degree {
                        world.leave_wave(rank, wave).unwrap_or_else(|error| {
                            panic!("seed {seed} step {step}: leave wave: {error}")
                        });
                    }
                    finished = true;
                    break;
                }
                assert!(
                    finished,
                    "seed {seed}: wave {wave} did not finish in {step} boundaries"
                );
                assert!(
                    world.aborted_reason().is_none(),
                    "seed {seed}: the world aborted"
                );
            }
        }
    }

    /// A strict closed loop: each of `clients` sends its next request only after
    /// the answer returns, so a successor cannot be queued (let alone
    /// prefilled) before its predecessor finishes. The fake backend launches one
    /// prefill chunk per boundary for the head joining lane and one decode step
    /// for every live lane; a lane whose prefill completes joins that same
    /// boundary's decode. Returns the live decode lanes recorded at each
    /// boundary.
    fn closed_loop_occupancy(
        clients: usize,
        prefill: usize,
        decode: usize,
        ticks: usize,
    ) -> Vec<usize> {
        let mut queue: VecDeque<usize> = std::iter::repeat_n(prefill, clients).collect();
        let mut live: Vec<usize> = Vec::new();
        let mut out = Vec::with_capacity(ticks);
        for _ in 0..ticks {
            if let Some(left) = queue.front_mut() {
                *left = left.saturating_sub(1);
                if *left == 0 {
                    queue.pop_front();
                    live.push(decode);
                }
            }
            out.push(live.len());
            let mut still = Vec::with_capacity(live.len());
            for left in live {
                if left > 1 {
                    still.push(left - 1);
                } else {
                    queue.push_back(prefill);
                }
            }
            live = still;
        }
        out
    }

    /// Observation 3: a strict 8-client closed loop cannot hold 8 live lanes
    /// when a request's prefill takes a large share of its decode time. One
    /// prefill chunk is launched per boundary, so while prefill is saturated
    /// (`decode < 7 * prefill`) the loop settles at `decode / prefill` live
    /// lanes, alternating between the floor and ceiling. Above that it is
    /// decode-bound and settles at `8 * decode / (decode + prefill - 1)` (the
    /// successor's last prefill chunk is also its first decode boundary; the
    /// other `prefill - 1` boundaries are not live). The GPU's 3-4 lanes for
    /// short answers is this arithmetic, not a missing overlap: a queued
    /// successor *is* prefilled while other lanes decode, but a strict client's
    /// successor does not exist until the answer returns.
    #[test]
    fn a_strict_closed_loop_of_eight_clients_is_bounded_by_the_prefill_share() {
        let cases = [
            (1usize, 8usize),
            (2, 8),
            (2, 16),
            (2, 64),
            (3, 8),
            (4, 8),
            (4, 32),
            (8, 32),
        ];
        for (prefill, decode) in cases {
            let occupancy = closed_loop_occupancy(8, prefill, decode, 4_000);
            let measured: f64 =
                occupancy[500..].iter().sum::<usize>() as f64 / occupancy[500..].len() as f64;
            let expected = if decode < 7 * prefill {
                decode as f64 / prefill as f64
            } else {
                8.0 * decode as f64 / (decode + prefill - 1) as f64
            };
            assert!(
                (measured - expected).abs() < 0.15,
                "prefill {prefill}, decode {decode}: measured {measured:.3}, expected \
                 {expected:.3} (lanes {occupancy:?})"
            );
        }
    }

    /// The measured launch table is a conservative bucket rule: a width
    /// between two measured rows takes the next wider row, and a non-prefill
    /// launch is charged the narrowest measured prefill cost, never zero.
    #[test]
    fn measured_launch_costs_price_the_launch_ladder() {
        assert_eq!(prefill_launch_cost_us(128), 36_000);
        assert_eq!(prefill_launch_cost_us(1024), 89_000);
        assert_eq!(prefill_launch_cost_us(129), 64_000);
        assert_eq!(prefill_launch_cost_us(2049), 265_000);
        assert_eq!(prefill_launch_cost_us(0), 36_000);
        assert!(prefill_launch_cost_us(8192) > 265_000);
    }

    /// A burst joins as many lanes as there are free rows, not one: with two
    /// running lanes and a batch of eight, the first boundary admits six, and
    /// the 200 ms budget prefills two 1024-token launches per boundary (178 ms)
    /// instead of one. The two lanes that did not fit are admitted as the
    /// running lanes finish.
    #[test]
    fn a_burst_of_eight_into_two_running_lanes_fills_every_free_row() {
        let initial = keys(1, 2);
        let join = keys(2, 8);
        let chunks: std::collections::HashMap<LaneKey, usize> =
            join.iter().map(|key| (*key, 1)).collect();
        let (ranks, world) = run(
            2,
            4,
            8,
            initial.clone(),
            vec![(join.clone(), 0)],
            vec![(initial[0], 2), (initial[1], 3)],
            chunks,
        );
        assert!(
            world.aborted_reason().is_none(),
            "{:?}",
            world.aborted_reason()
        );
        let launches = &ranks[0];
        let prefills = |at: u64| {
            launches
                .iter()
                .filter(|launch| launch.step == at && launch.kind == LaunchKind::Prefill)
                .count()
        };
        assert_eq!(prefills(0), 2, "two 1024-token launches fit 200 ms");
        let decode = |at: u64| {
            launches
                .iter()
                .find(|launch| launch.step == at && launch.kind == LaunchKind::Decode)
                .map_or(0, |launch| launch.lanes.len())
        };
        assert_eq!(
            decode(0),
            4,
            "the first boundary admits six joiners, of which two prefill in time"
        );
        let prefilled: BTreeSet<LaneKey> = launches
            .iter()
            .filter(|launch| launch.kind == LaunchKind::Prefill)
            .flat_map(|launch| launch.lanes.iter().copied())
            .collect();
        assert_eq!(prefilled.len(), 8, "every burst lane is prefilled once");
        assert_eq!(decode(3), 8, "the drained burst decodes as eight lanes");
    }

    /// When every rank has no decoding lane, the boundary admits every waiting
    /// cohort in one decision. Thirty-two arrivals that were announced as four
    /// eight-lane joins are adopted at once, and a wave-like full prefill makes
    /// all thirty-two live in that same boundary.
    #[test]
    fn thirty_two_arrivals_into_a_drained_server_are_admitted_in_one_boundary() {
        let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(10)));
        world.announce_initial(1, 1, &[false]).unwrap();
        std::thread::scope(|scope| {
            let entering = scope.spawn(|| world.enter_wave(0, 1));
            world.enter_wave(1, 1).unwrap();
            entering.join().unwrap().unwrap();
        });
        world.set_live(0, 1);
        world.set_live(1, 1);
        let waves = [2u64, 3, 4, 5];
        for wave in waves {
            assert!(world.announce_join(wave, 8, &[false; 8]));
        }
        // The running wave drained before any of the announced cohorts were
        // adopted.
        world.set_live(0, 0);
        world.set_live(1, 0);

        let held: BTreeSet<LaneKey> = waves.iter().flat_map(|wave| keys(*wave, 8)).collect();
        assert_eq!(held.len(), 32);
        let chunks: std::collections::HashMap<LaneKey, usize> =
            held.iter().map(|key| (*key, 1)).collect();
        let trace = Arc::new(Mutex::new(Vec::new()));
        let go = Arc::new(Barrier::new(3));
        let mut threads = Vec::new();
        for rank in 0..2 {
            let world = Arc::clone(&world);
            let trace = Arc::clone(&trace);
            let go = Arc::clone(&go);
            let held = held.clone();
            let chunks = chunks.clone();
            threads.push(std::thread::spawn(move || {
                let mut fake = FakeRank::new(rank, trace);
                fake.held = held;
                go.wait();
                fake.step(&world, 0, 32, None, &[], &chunks)
                    .expect("drained boundary");
            }));
        }
        go.wait();
        for thread in threads {
            thread.join().expect("fake rank");
        }
        assert!(
            world.aborted_reason().is_none(),
            "{:?}",
            world.aborted_reason()
        );
        assert_eq!(world.epoch(), 32, "one epoch per admitted lane");
        assert_eq!(world.pending_joins(), 0, "every cohort is settled");
        let trace = trace.lock().unwrap();
        for rank in 0..2 {
            let rank_trace: Vec<&Launch> = trace.iter().filter(|l| l.rank == rank).collect();
            let decodes: Vec<&&Launch> = rank_trace
                .iter()
                .filter(|launch| launch.kind == LaunchKind::Decode)
                .collect();
            assert_eq!(
                decodes.len(),
                1,
                "one decode launch in the admission boundary"
            );
            assert_eq!(
                decodes[0].lanes.len(),
                32,
                "all thirty-two lanes live at once"
            );
            assert_eq!(
                rank_trace
                    .iter()
                    .filter(|launch| launch.kind == LaunchKind::Prefill)
                    .count(),
                32,
                "a drained server prefills the whole set like a wave"
            );
        }
    }

    /// One two-wave restart: the first cohort drains, every rank leaves it at
    /// its own time, and the next initial wave starts while one peer is still
    /// in the old wave. The test front deliberately announces the next wave in
    /// that window, which is what the production front does when it sees one
    /// rank's live count drop to zero before its peers have left.
    struct TwoWavePlan {
        w1_lanes: usize,
        w1_last_step: u64,
        w2_lanes: usize,
        /// Join cohorts: their lanes and the wave-2 step that first reports
        /// them at the boundary.
        joins: Vec<(Vec<LaneKey>, u64)>,
        w2_last_step: u64,
        chunks: std::collections::HashMap<LaneKey, usize>,
    }

    fn run_staggered_restart(
        degree: usize,
        plan: &TwoWavePlan,
    ) -> (
        Vec<Launch>,
        Arc<WorldAdmission>,
        Vec<Result<(), WorldError>>,
    ) {
        let world = Arc::new(WorldAdmission::with_timeout(
            degree,
            Duration::from_secs(10),
        ));
        let w1 = keys(1, plan.w1_lanes);
        world
            .announce_initial(1, w1.len(), &vec![false; w1.len()])
            .expect("wave 1 initial announcement");
        let trace = Arc::new(Mutex::new(Vec::new()));
        let w2_live = Arc::new(Barrier::new(degree + 1));
        let after_step0 = Arc::new(Barrier::new(degree + 1));
        let join_go = Arc::new(Barrier::new(degree + 1));
        let rank0_go = Arc::new(Barrier::new(2));
        let (ready_tx, ready_rx) = mpsc::channel();
        let mut errors = Vec::new();
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for rank in 0..degree {
                let world = Arc::clone(&world);
                let trace = Arc::clone(&trace);
                let w2_live = Arc::clone(&w2_live);
                let after_step0 = Arc::clone(&after_step0);
                let join_go = Arc::clone(&join_go);
                let rank0_go = Arc::clone(&rank0_go);
                let ready_tx = ready_tx.clone();
                handles.push(scope.spawn(move || -> Result<(), WorldError> {
                    world.enter_wave(rank, 1)?;
                    let mut fake = FakeRank::new(rank, Arc::clone(&trace));
                    fake.live = keys(1, plan.w1_lanes);
                    for step in 0..=plan.w1_last_step {
                        if step == plan.w1_last_step {
                            fake.live.clear();
                        }
                        world.set_live(rank, fake.live.len() + fake.joining.len());
                        fake.step(&world, step, 32, None, &[], &plan.chunks)?;
                    }
                    assert!(world.finish_wave(rank), "wave 1 promised no join");
                    if rank == 0 {
                        ready_tx.send(()).expect("the front is collecting");
                        rank0_go.wait();
                        world.leave_wave(rank, 1)?;
                        world.enter_wave(rank, 2)?;
                    } else {
                        // Do not leave until rank 0 is blocked entering wave 2.
                        // That is the production ordering: one rank reaches its
                        // next dispatch loop while a peer is still finishing the
                        // old one. It is the window in which the old round can
                        // outlive its wave.
                        let mut spins = 0u64;
                        while !world.waiting_to_enter(0, 2) {
                            spins += 1;
                            assert!(spins < 10_000_000, "rank 0 never entered wave 2");
                            std::thread::yield_now();
                        }
                        world.leave_wave(rank, 1)?;
                        world.enter_wave(rank, 2)?;
                    }
                    let mut fake = FakeRank::new(rank, Arc::clone(&trace));
                    fake.live = keys(2, plan.w2_lanes);
                    world.set_live(rank, fake.live.len());
                    w2_live.wait();
                    world.set_live(rank, fake.live.len() + fake.joining.len());
                    let first = fake.step(&world, 0, 32, None, &[], &plan.chunks);
                    // The front's join announcement happens between step 0 and
                    // step 1; every rank must reach these barriers even when
                    // step 0 failed, or the reproduction would hang instead of
                    // reporting the stale boundary.
                    after_step0.wait();
                    join_go.wait();
                    first?;
                    for step in 1..=plan.w2_last_step {
                        let deliver: Vec<LaneKey> = plan
                            .joins
                            .iter()
                            .filter(|(_, at)| *at == step)
                            .flat_map(|(lanes, _)| lanes.iter().copied())
                            .collect();
                        world.set_live(rank, fake.live.len() + fake.joining.len());
                        fake.step(&world, step, 32, None, &deliver, &plan.chunks)?;
                    }
                    fake.live.clear();
                    world.set_live(rank, 0);
                    let _ = world.boundary(rank, plan.w2_last_step + 1, 32, &BTreeSet::new())?;
                    let _ = world.confirm(rank, plan.w2_last_step + 1, &[])?;
                    assert!(world.finish_wave(rank), "every announced join settled");
                    world.leave_wave(rank, 2)?;
                    Ok(())
                }));
            }
            drop(ready_tx);
            ready_rx.recv().expect("rank 0 finished wave 1");
            let kind = world.announce_cohort(2, plan.w2_lanes, &vec![false; plan.w2_lanes]);
            rank0_go.wait();
            w2_live.wait();
            after_step0.wait();
            let mut joins_announced = true;
            for (lanes, _) in &plan.joins {
                let canceled = vec![false; lanes.len()];
                joins_announced &= world.announce_join(lanes[0].wave, lanes.len(), &canceled);
            }
            // Every rank is waiting at `join_go`; release them even when an
            // assertion below will fail, or a poisoned world turns the test
            // into a 20-minute deadlock instead of a failed assertion.
            join_go.wait();
            for handle in handles {
                errors.push(handle.join().expect("a fake rank thread"));
            }
            assert_eq!(
                kind.expect("wave 2 announcement"),
                CohortKind::Initial,
                "wave 1 drained, so the next cohort is an initial wave"
            );
            assert!(
                joins_announced,
                "join announced: {:?}",
                world.aborted_reason()
            );
        });
        let trace = trace.lock().unwrap().clone();
        (trace, world, errors)
    }

    /// Shape (a): sixteen requests arrive as one cohort and decode to step 319;
    /// a one-lane cohort is the next initial wave. When a fourteen-lane join
    /// arrives beside it, every rank must still start the one-lane wave at
    /// boundary 0 (the old round was consumed but not cleared), then adopt the
    /// join at the next boundary and keep decoding. Before the generation reset
    /// this aborts every rank with `called boundary step 0 while the world was
    /// at step 319`, which is the GPU swarm's last warning.
    #[test]
    fn sixteen_lane_wave_then_a_fourteen_lane_join_survives_a_staggered_restart() {
        let join = keys(3, 14);
        let mut chunks = std::collections::HashMap::new();
        for key in &join {
            chunks.insert(*key, 1);
        }
        let plan = TwoWavePlan {
            w1_lanes: 16,
            w1_last_step: 319,
            w2_lanes: 1,
            joins: vec![(join.clone(), 1)],
            w2_last_step: 12,
            chunks,
        };
        let (trace, world, errors) = run_staggered_restart(4, &plan);
        for (rank, result) in errors.iter().enumerate() {
            if let Err(error) = result {
                panic!("rank {rank}: {error}");
            }
        }
        assert_eq!(world.epoch(), 14, "every fourteen-lane joiner was admitted");
        assert_eq!(world.pending_joins(), 0, "the join settled");
        assert!(
            world.aborted_reason().is_none(),
            "the staggered restart must not poison the world: {:?}",
            world.aborted_reason()
        );
        assert!(
            trace
                .iter()
                .any(|launch| launch.kind == LaunchKind::Decode && launch.lanes.len() == 15),
            "the running one-lane cohort and all fourteen joiners decoded together: {:?}",
            trace
                .iter()
                .filter(|launch| launch.kind == LaunchKind::Decode)
                .map(|launch| launch.lanes.len())
                .collect::<Vec<_>>()
        );
    }

    /// Shape (b): the first cohort finishes after one boundary; eight long
    /// requests then arrive staggered while each other's prefill is in flight.
    /// A join delivered after the next initial wave has consumed step 1 must
    /// not be read as a fresh generation. All seven joiners must be admitted
    /// and no rank may abort. The stale step in this shape is the one the 8 x
    /// 20k GPU arm logged as `step 0 while the world was at step 1`.
    #[test]
    fn eight_staggered_long_joins_survive_a_staggered_restart() {
        let mut joins = Vec::new();
        let mut chunks = std::collections::HashMap::new();
        for index in 0..7u64 {
            let lanes = keys(3 + index, 1);
            chunks.insert(lanes[0], 20);
            joins.push((lanes, 1 + index));
        }
        let plan = TwoWavePlan {
            w1_lanes: 1,
            w1_last_step: 1,
            w2_lanes: 1,
            joins,
            w2_last_step: 90,
            chunks,
        };
        let (trace, world, errors) = run_staggered_restart(4, &plan);
        for (rank, result) in errors.iter().enumerate() {
            if let Err(error) = result {
                panic!("rank {rank}: {error}");
            }
        }
        assert_eq!(world.epoch(), 7, "every staggered long joiner was admitted");
        assert_eq!(world.pending_joins(), 0);
        assert!(
            world.aborted_reason().is_none(),
            "the staggered restart must not poison the world: {:?}",
            world.aborted_reason()
        );
        assert!(
            trace
                .iter()
                .any(|launch| launch.kind == LaunchKind::Decode && launch.lanes.len() == 8),
            "one initial lane and seven long joiners eventually decoded together: {:?}",
            trace
                .iter()
                .filter(|launch| launch.kind == LaunchKind::Decode)
                .map(|launch| launch.lanes.len())
                .collect::<Vec<_>>()
        );
    }

    /// A stale boundary is not a world fault. It refuses exactly the announced
    /// join lanes and reports the next generation; the running cohort continues
    /// at that step. Before this, the call poisoned the world and every rank
    /// aborted with `called boundary step 0 while the world was at step N`.
    #[test]
    fn a_stale_boundary_refuses_the_join_and_keeps_the_running_cohort() {
        let world = Arc::new(WorldAdmission::with_timeout(2, Duration::from_secs(5)));
        world.announce_initial(1, 1, &[false]).unwrap();
        std::thread::scope(|scope| {
            let one = scope.spawn(|| world.enter_wave(0, 1));
            world.enter_wave(1, 1).unwrap();
            one.join().unwrap().unwrap();
        });
        set_live_all(&world);
        let local = BTreeSet::new();
        let (d0, d1) = boundary_pair(&world, 5, 8, &local, &local);
        d0.unwrap();
        d1.unwrap();
        let join = keys(2, 2);
        assert!(world.announce_join(2, 2, &[false, false]));
        let held: BTreeSet<LaneKey> = join.iter().copied().collect();
        let (d0, d1) = boundary_pair(&world, 0, 8, &held, &held);
        let d0 = d0.expect("a stale boundary is a decision, not an abort");
        let d1 = d1.expect("a stale boundary is a decision, not an abort");
        assert_eq!(
            d0.stale.as_ref().map(|stale| stale.resume),
            Some(6),
            "the running cohort resumes after its consumed step"
        );
        assert_eq!(d1.stale.as_ref().map(|stale| stale.resume), Some(6));
        assert!(
            world.aborted_reason().is_none(),
            "a stale join must not poison the world"
        );
        assert_eq!(world.pending_joins(), 0, "the refused cohort settled");
        for key in &join {
            assert!(world.is_canceled(*key));
            assert!(
                world
                    .refusal(*key)
                    .is_some_and(|reason| reason.contains("admission boundary moved past")),
                "the front must have a typed refusal for {key:?}"
            );
        }
        let (d0, d1) = boundary_pair(&world, 6, 8, &local, &local);
        assert!(d0.unwrap().admit.is_empty());
        assert!(d1.unwrap().admit.is_empty());
        assert!(
            world.aborted_reason().is_none(),
            "the running cohort continues after the refusal"
        );
    }

    /// The counter is diagnostic; this also catches a state leak between
    /// constructions.
    #[test]
    fn a_new_world_starts_idle() {
        let world = WorldAdmission::new(4);
        assert_eq!(world.degree(), 4);
        assert!(!world.joinable());
        assert_eq!(world.pending_joins(), 0);
        assert_eq!(world.epoch(), 0);
    }
}
