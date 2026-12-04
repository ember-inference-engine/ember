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

use ember_cuda::SpinBudget;
use std::cell::Cell;
use std::collections::{BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

mod refill;

thread_local! {
    /// How many times this thread parked on an admission condvar in
    /// [`WorldAdmission`]'s protocol waits. A rank thread reads its own count
    /// for the step profile's `acct_admit_parks`; spin-only waits never count.
    static ADMIT_PARKS: Cell<u64> = const { Cell::new(0) };
}

/// The calling thread's admission parks so far (see `ADMIT_PARKS`).
pub(crate) fn admit_parks() -> u64 {
    ADMIT_PARKS.get()
}

/// How a boot admits work (`--admission`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum AdmissionMode {
    Wave,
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

/// Legacy prices from the older TP4 run, by staged token width.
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

fn busy_join_limit(resident: usize, eligible: usize) -> usize {
    let refill = refill::WIDTH.saturating_sub(resident);
    if eligible <= refill.max(1) {
        return eligible;
    }
    let decode_us = crate::decode_cover::seed_step_us(resident);
    let stall_us = crate::launch_plan::prefill_stall_us(decode_us);
    let turns = usize::try_from(stall_us / prefill_launch_cost_us(0)).unwrap_or(usize::MAX);
    eligible.min(refill.max(turns.max(1)))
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

/// Current decoding occupancy (OR across ranks). Pending prefills reserve
/// slots but are not decoding peers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JoinPeers {
    pub decoding: bool,
}

/// What one boundary decided for every rank.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Decision {
    pub peers: JoinPeers,
    /// Lane keys to admit, in cohort lane order. Empty means "no membership
    /// change"; the running lane set continues unchanged.
    pub admit: Vec<LaneKey>,
    /// Otherwise eligible lanes of the oldest delivered cohort held back by
    /// the busy-width limit (excludes unavailable slots and later cohorts).
    pub width_deferred: usize,
    /// Membership epoch after the decision. Every rank sees the same value.
    pub epoch: u64,
    pub joins_pending: bool,
    /// Set when the caller asked for a generation the world has already
    /// consumed. The rank must refuse `refused` (if it holds those lanes) and
    /// retry the boundary at `resume`. A stale call never creates a round and
    /// never poisons the world.
    pub stale: Option<StaleStep>,
    /// This step consumed the world-agreed no-join word instead of taking the
    /// boundary. `admit` is empty, `epoch` is the word's epoch and
    /// `joins_pending` is `false`: a join that arrived after the word was
    /// written is adopted at the next real boundary, not at this step.
    pub quiet: bool,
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

    /// Whether this cohort is still wholly unadopted: no lane was canceled,
    /// handed to a rank, or settled. Only such a cohort can be re-run whole
    /// as the next initial wave; a partially adopted one has already consumed
    /// a rank's stream or slots and keeps the failed wave's failure.
    fn wholly_unadopted(&self) -> bool {
        (0..self.lanes)
            .all(|lane| !self.canceled[lane] && !self.reserved[lane] && !self.settled[lane])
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
    peers: JoinPeers,
    free: Vec<usize>,
    local: Vec<BTreeSet<LaneKey>>,
    arrived: usize,
    /// When the last rank arrived, before `decide` ran. The account's
    /// `admit_wait` ends here; a rank that arrived earlier reads the same
    /// instant.
    arrived_at: Option<Instant>,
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
    /// When the last rank's outcome was resolved, before the waiting ranks
    /// wake. The account's `admit_wake` ends here.
    outcome_at: Option<Instant>,
    outcome: Option<Confirmation>,
    readers: usize,
}

/// Per-rank consumption flags for one [`QuietStep`]. Uses an inline `u64`
/// bitmask for `degree <= 64` to avoid a heap allocation on every quiet step.
#[derive(Debug)]
enum QuietConsumed {
    Mask { bits: u64, all: u64 },
    Wide(Vec<bool>),
}

impl QuietConsumed {
    fn new(degree: usize) -> Self {
        if degree <= 64 {
            let all = if degree == 64 {
                u64::MAX
            } else {
                (1u64 << degree) - 1
            };
            Self::Mask { bits: 0, all }
        } else {
            Self::Wide(vec![false; degree])
        }
    }

    fn get(&self, rank: usize) -> bool {
        match self {
            Self::Mask { bits, .. } => (*bits & (1u64 << rank)) != 0,
            Self::Wide(flags) => flags[rank],
        }
    }

    fn set(&mut self, rank: usize) {
        match self {
            Self::Mask { bits, .. } => *bits |= 1u64 << rank,
            Self::Wide(flags) => flags[rank] = true,
        }
    }

    fn any(&self) -> bool {
        match self {
            Self::Mask { bits, .. } => *bits != 0,
            Self::Wide(flags) => flags.iter().any(|consumed| *consumed),
        }
    }

    fn all(&self) -> bool {
        match self {
            Self::Mask { bits, all } => *bits == *all,
            Self::Wide(flags) => flags.iter().all(|consumed| *consumed),
        }
    }
}

#[derive(Clone, Copy)]
enum WaitQueue {
    Main,
    Live,
}

/// The world-agreed no-join word for one step.
///
/// It is written once, under the admission mutex, by the rank that completed
/// step `step - 1`: every rank had arrived there, so the word is a world fact
/// before any rank can read it. A rank that reaches `step` consumes the word
/// instead of taking the boundary; the word stays readable until every rank
/// has consumed it, so no rank can be told it skipped a boundary that a peer
/// took.
#[derive(Debug)]
struct QuietStep {
    step: u64,
    /// Which ranks have read the word. The word is retired only when every
    /// rank has, so a late rank still finds it after an early peer has moved
    /// on (the plan board bounds that skew to one step).
    consumed: QuietConsumed,
    peers: JoinPeers,
    epoch: u64,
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
    /// Announced but not yet started initial waves, in start order. A normal
    /// front classification appends only after the queue drains
    /// ([`WorldAdmission::announce_cohort`] waits); a failed wave appends the
    /// join cohorts it could not adopt ([`WorldAdmission::promote_pending_joins`]).
    /// Only the front may start.
    initial: VecDeque<Cohort>,
    /// Every wave the front classified as an initial wave, normal or promoted.
    /// It survives `enter_wave` so the front can re-read a promoted cohort's
    /// kind after the ranks failed its original wave; only
    /// [`WorldAdmission::forget_wave`] clears it.
    initial_kinds: std::collections::BTreeMap<u64, CohortKind>,
    joins: VecDeque<Cohort>,
    /// Cancellations that outlive their cohort object (a cohort can settle on
    /// its other lanes while the front still waits on a canceled lane's EOF).
    canceled: BTreeSet<LaneKey>,
    /// Typed refusals a stale boundary issued to join lanes. The front reads
    /// this to answer those lanes even when a rank dropped its job before the
    /// stale call reached it. Cleared with the wave's cancellations.
    refused: std::collections::BTreeMap<LaneKey, String>,
    deferred: Vec<bool>,
    epoch: u64,
    round: Option<Round>,
    confirm: Option<ConfirmRound>,
    /// The no-join word for the next step, written once by the boundary that
    /// completed the previous one. `None` means the next step takes a real
    /// boundary.
    quiet: Option<QuietStep>,
    /// The last boundary step whose round was created. A new round may only
    /// be step N+1; anything else is a skipped or replayed boundary.
    last_step: Option<u64>,
    /// The same generation guard for the confirmation barrier.
    last_confirm_step: Option<u64>,
    /// When the current boundary / confirmation decision was stored. A
    /// waiter reads it before the next one: that round needs its arrival.
    decided_at: [Option<Instant>; 2],
    /// Number of threads currently parked on `WorldAdmission::cv`.
    cv_waiters: usize,
    /// Number of threads spinning in [`WorldAdmission::wait_on`] before they
    /// park on `cv`. While non-zero, `notify_locked` advances `wake_seq`.
    cv_spinners: usize,
    /// Number of threads currently parked on `WorldAdmission::live_cv`.
    live_cv_waiters: usize,
    #[cfg(test)]
    paused_boundary_reader: Option<usize>,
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
    /// Atomic mirrors of `State` predicates updated under `self.state` so
    /// steady-state per-step queries and unchanged publishes avoid mutex traffic.
    pending_joins_count: AtomicUsize,
    drain_waiting_flag: AtomicBool,
    initial_empty: AtomicBool,
    live_mirror: Vec<AtomicUsize>,
    deferred_mirror: Vec<AtomicBool>,
    finished_mirror: Vec<AtomicBool>,
    /// Each rank's last released `[boundary, confirm]` split in ns:
    /// `[boundary_wait, boundary_wake, confirm_wait, confirm_wake]`.
    split_ns: Vec<[AtomicU64; 4]>,
    /// The last successful [`Self::boundary`]'s wait, per rank, in
    /// microseconds: entry to the last rank's arrival (the account's
    /// `admit_wait`). One relaxed store per call, read by the step profile and
    /// the simulator bench; nothing branches on it.
    boundary_wait_us: Vec<AtomicU64>,
    /// The last successful [`Self::confirm`]'s wait, per rank, in
    /// microseconds: entry to the last rank's outcome (`admit_wake`).
    confirm_wake_us: Vec<AtomicU64>,
    /// The spin before a protocol wait parks on `cv` (`EMBER_ADMIT_SPIN_US`,
    /// none by default).
    spin: SpinBudget,
    /// Advanced by `notify_locked` while a waiter spins, so the spinner sees
    /// every wake it would have taken from `cv` without holding the mutex.
    wake_seq: AtomicU64,
    /// Test-only baseline switch: `false` disables the no-join word and the
    /// empty-confirmation fast path so the simulator can price the
    /// pre-change round. Production always reads `true`.
    #[cfg(test)]
    fast_admission: AtomicBool,
    /// Test-only: how many boundaries took the no-join word, across ranks.
    #[cfg(test)]
    quiet_steps: AtomicU64,
    /// Lets a test observe a parked thread without waking protocol waiters.
    #[cfg(test)]
    parked: std::sync::OnceLock<Condvar>,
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
                initial: VecDeque::new(),
                initial_kinds: std::collections::BTreeMap::new(),
                joins: VecDeque::new(),
                canceled: BTreeSet::new(),
                refused: std::collections::BTreeMap::new(),
                deferred: vec![false; degree],
                epoch: 0,
                round: None,
                confirm: None,
                quiet: None,
                last_step: None,
                last_confirm_step: None,
                decided_at: [None; 2],
                cv_waiters: 0,
                cv_spinners: 0,
                live_cv_waiters: 0,
                #[cfg(test)]
                paused_boundary_reader: None,
            }),
            cv: Condvar::new(),
            live_cv: Condvar::new(),
            pending_joins_count: AtomicUsize::new(0),
            drain_waiting_flag: AtomicBool::new(false),
            initial_empty: AtomicBool::new(true),
            live_mirror: (0..degree).map(|_| AtomicUsize::new(0)).collect(),
            deferred_mirror: (0..degree).map(|_| AtomicBool::new(false)).collect(),
            finished_mirror: (0..degree).map(|_| AtomicBool::new(false)).collect(),
            split_ns: (0..degree)
                .map(|_| {
                    [
                        AtomicU64::new(0),
                        AtomicU64::new(0),
                        AtomicU64::new(0),
                        AtomicU64::new(0),
                    ]
                })
                .collect(),
            boundary_wait_us: (0..degree).map(|_| AtomicU64::new(0)).collect(),
            confirm_wake_us: (0..degree).map(|_| AtomicU64::new(0)).collect(),
            spin: SpinBudget::admit(),
            wake_seq: AtomicU64::new(0),
            #[cfg(test)]
            fast_admission: AtomicBool::new(true),
            #[cfg(test)]
            quiet_steps: AtomicU64::new(0),
            #[cfg(test)]
            parked: std::sync::OnceLock::new(),
        }
    }

    /// This world with an explicit admission spin instead of the process's
    /// `EMBER_ADMIT_SPIN_US`.
    #[cfg(test)]
    #[must_use]
    fn with_spin(mut self, spin: SpinBudget) -> Self {
        self.spin = spin;
        self
    }

    /// The number of ranks taking part.
    #[must_use]
    #[allow(dead_code)] // read by the front trace and the protocol tests
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// Whether the no-join word and the empty-confirmation fast path are on.
    /// Production has no way to turn them off; the simulator bench does.
    fn fast_admission(&self) -> bool {
        #[cfg(test)]
        {
            self.fast_admission.load(Ordering::Relaxed)
        }
        #[cfg(not(test))]
        {
            true
        }
    }

    /// The simulator's pre-change baseline. Never reachable in a production
    /// build: the field it writes exists only under `cfg(test)`.
    #[cfg(test)]
    pub(crate) fn set_fast_admission(&self, enabled: bool) {
        self.fast_admission.store(enabled, Ordering::Relaxed);
    }

    /// The last successful boundary's `admit_wait`, in microseconds.
    #[cfg(test)]
    pub(crate) fn last_boundary_wait_us(&self, rank: usize) -> u64 {
        self.boundary_wait_us
            .get(rank)
            .map_or(0, |slot| slot.load(Ordering::Relaxed))
    }

    /// The last successful confirmation's `admit_wake`, in microseconds.
    #[cfg(test)]
    pub(crate) fn last_confirm_wake_us(&self, rank: usize) -> u64 {
        self.confirm_wake_us
            .get(rank)
            .map_or(0, |slot| slot.load(Ordering::Relaxed))
    }

    /// Test-only: how many boundaries took the world-agreed word.
    #[cfg(test)]
    pub(crate) fn quiet_steps(&self) -> u64 {
        self.quiet_steps.load(Ordering::Relaxed)
    }

    fn store_boundary_wait(&self, rank: usize, micros: u64) {
        if let Some(slot) = self.boundary_wait_us.get(rank) {
            slot.store(micros, Ordering::Relaxed);
        }
    }

    /// Whole microseconds elapsed since `entered`, saturated for the u64 slot.
    fn since_us(entered: Instant) -> u64 {
        Self::between_us(entered, Instant::now())
    }

    fn between_us(from: Instant, to: Instant) -> u64 {
        u64::try_from(to.saturating_duration_since(from).as_micros()).unwrap_or(u64::MAX)
    }

    fn store_confirm_wake(&self, rank: usize, micros: u64) {
        if let Some(slot) = self.confirm_wake_us.get(rank) {
            slot.store(micros, Ordering::Relaxed);
        }
    }

    /// Record `rank`'s split for barrier `which` (0 boundary, 1 confirm) as
    /// it reads the stored decision.
    fn note_release(&self, state: &State, which: usize, rank: usize, entered: Instant) {
        let now = Instant::now();
        let decided = state.decided_at[which].unwrap_or(now);
        let ns = |span: Duration| u64::try_from(span.as_nanos()).unwrap_or(u64::MAX);
        if let Some(split) = self.split_ns.get(rank) {
            let base = which * 2;
            split[base].store(
                ns(decided.saturating_duration_since(entered)),
                Ordering::Release,
            );
            split[base + 1].store(
                ns(now.saturating_duration_since(decided)),
                Ordering::Release,
            );
        }
    }

    /// `rank`'s last released `[boundary, confirm]` wait split, `(entry ->
    /// the world's decision, decision -> this rank's wake)`, in nanoseconds.
    #[must_use]
    pub fn last_wait_ns(&self, rank: usize) -> [(u64, u64); 2] {
        let Some(split) = self.split_ns.get(rank) else {
            return [(0, 0); 2];
        };
        [
            (
                split[0].load(Ordering::Acquire),
                split[1].load(Ordering::Acquire),
            ),
            (
                split[2].load(Ordering::Acquire),
                split[3].load(Ordering::Acquire),
            ),
        ]
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn notify_locked(&self, state: &State) {
        if state.cv_spinners > 0 {
            self.wake_seq.fetch_add(1, Ordering::Release);
        }
        if state.cv_waiters > 0 {
            self.cv.notify_all();
        }
        if state.live_cv_waiters > 0 {
            self.live_cv.notify_all();
        }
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
        self.notify_locked(&state);
        error
    }

    fn aborted(&self, state: &State) -> Option<WorldError> {
        state.aborted.clone().map(WorldError)
    }

    /// Wait on the condition variable until `deadline`, turning a timeout into
    /// a poisoned world. The return is the reacquired guard.
    fn wait<'a>(
        &'a self,
        state: std::sync::MutexGuard<'a, State>,
        deadline: Instant,
        what: &str,
    ) -> Result<std::sync::MutexGuard<'a, State>> {
        self.wait_on(WaitQueue::Main, state, deadline, what)
    }

    fn wait_on<'a>(
        &'a self,
        queue: WaitQueue,
        mut state: std::sync::MutexGuard<'a, State>,
        deadline: Instant,
        what: &str,
    ) -> Result<std::sync::MutexGuard<'a, State>> {
        let mut now = Instant::now();
        if now >= deadline {
            // `poison` takes the same mutex: release the guard first or the
            // timeout path deadlocks instead of failing typed.
            drop(state);
            return Err(self.poison(format!(
                "stream admission timed out after {:?} waiting for {what}",
                self.timeout
            )));
        }
        // Opt-in spin before the park (`EMBER_ADMIT_SPIN_US`). The spinner
        // registers under the mutex, so every `notify_locked` from here on
        // advances `wake_seq`; one that lands before the re-lock is seen
        // there, and a later one needs the mutex this thread then holds into
        // its park. A wake returns to the caller's loop, which re-checks its
        // predicate exactly as after a condvar wake. Only the main queue
        // spins: the live queue has wakes that bypass `notify_locked`.
        if matches!(queue, WaitQueue::Main) && !self.spin.is_zero() {
            let seq = self.wake_seq.load(Ordering::Acquire);
            state.cv_spinners += 1;
            drop(state);
            self.spin.spin(now, deadline, || {
                self.wake_seq.load(Ordering::Acquire) != seq
            });
            state = self.lock();
            state.cv_spinners -= 1;
            if self.wake_seq.load(Ordering::Acquire) != seq {
                if let Some(error) = self.aborted(&state) {
                    return Err(error);
                }
                return Ok(state);
            }
            now = Instant::now();
            if now >= deadline {
                drop(state);
                return Err(self.poison(format!(
                    "stream admission timed out after {:?} waiting for {what}",
                    self.timeout
                )));
            }
        }
        ADMIT_PARKS.set(ADMIT_PARKS.get() + 1);
        let cv = match queue {
            WaitQueue::Main => {
                state.cv_waiters += 1;
                &self.cv
            }
            WaitQueue::Live => {
                state.live_cv_waiters += 1;
                &self.live_cv
            }
        };
        #[cfg(test)]
        self.notify_parked();
        let (mut state, timed) = cv
            .wait_timeout(state, deadline - now)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match queue {
            WaitQueue::Main => state.cv_waiters -= 1,
            WaitQueue::Live => state.live_cv_waiters -= 1,
        }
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
        state.quiet = None;
        self.notify_locked(&state);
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
        self.pending_joins_count.load(Ordering::Acquire)
    }

    /// Whether `key` is a lane of a pending join cohort that this rank has not
    /// been handed yet. A pre-admission proposal is only useful for such a
    /// lane: an initial cohort (or an unannounced delivery) is not admitted by
    /// a boundary.
    #[must_use]
    pub fn is_pending_join(&self, key: LaneKey) -> bool {
        if self.pending_joins_count.load(Ordering::Acquire) == 0 {
            return false;
        }
        let state = self.lock();
        state.joins.iter().any(|cohort| {
            cohort.wave == key.wave && key.lane < cohort.lanes && cohort.is_ready_lane(key.lane)
        })
    }

    #[cfg(test)]
    fn notify_parked(&self) {
        if let Some(observer) = self.parked.get() {
            observer.notify_all();
        }
    }

    /// The deadline is a hang diagnostic, never evidence that a peer is parked.
    #[cfg(test)]
    fn wait_for_park(&self, what: &str, ready: impl Fn(&State) -> bool) {
        let observer = self.parked.get_or_init(Condvar::new);
        let (state, _) = observer
            .wait_timeout_while(self.lock(), self.timeout, |s| {
                !ready(s) && s.aborted.is_none()
            })
            .unwrap();
        assert!(
            ready(&state),
            "did not observe {what}; abort: {:?}",
            state.aborted
        );
    }

    #[cfg(test)]
    pub(crate) fn wait_for_live_waiter(&self) {
        self.wait_for_park("a waiter on the live-lane queue", |s| s.live_cv_waiters > 0);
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
            && state.initial.is_empty()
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
            || state.initial.iter().any(|cohort| cohort.wave == wave)
            || state.joins.iter().any(|cohort| cohort.wave == wave)
        {
            return false;
        }
        Self::clear_unconsumed_quiet(&mut state);
        state.joins.push_back(Cohort::new(wave, lanes, canceled));
        self.pending_joins_count
            .store(state.joins.len(), Ordering::Release);
        self.notify_locked(&state);
        true
    }

    /// Classify and announce one front cohort atomically. A cohort announced
    /// while every rank is running and advertising a live lane joins the wave;
    /// one announced while the world is settling, or after a running rank has
    /// withdrawn its last lane and left, becomes the next initial wave.
    ///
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
            // Any announced cohort is a membership arrival: it retires a word
            // no rank has read yet, so every rank takes the next boundary.
            Self::clear_unconsumed_quiet(&mut state);
            if state.initial.iter().any(|cohort| cohort.wave == wave)
                || state.joins.iter().any(|cohort| cohort.wave == wave)
            {
                return Err(Self::abort_locked(
                    &mut state,
                    format!("wave {wave} was announced twice"),
                ));
            }
            if !state.initial.is_empty() {
                // The previous initial wave has not started on every rank yet.
                // Its membership and this one must not overlap.
                state = self.wait(state, deadline, "the outstanding initial wave to start")?;
                continue;
            }
            if state.all_running() {
                if state.all_live() {
                    state.joins.push_back(Cohort::new(wave, lanes, canceled));
                    self.pending_joins_count
                        .store(state.joins.len(), Ordering::Release);
                    self.notify_locked(&state);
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
                    state.initial_kinds.insert(wave, CohortKind::Initial);
                    state.initial.push_back(Cohort::new(wave, lanes, canceled));
                    self.initial_empty.store(false, Ordering::Release);
                    self.notify_locked(&state);
                    return Ok(CohortKind::Initial);
                }
                state = self.wait_on(
                    WaitQueue::Live,
                    state,
                    deadline,
                    "a live lane before this cohort can join",
                )?;
                continue;
            }
            state.initial_kinds.insert(wave, CohortKind::Initial);
            state.initial.push_back(Cohort::new(wave, lanes, canceled));
            self.initial_empty.store(false, Ordering::Release);
            self.notify_locked(&state);
            return Ok(CohortKind::Initial);
        }
    }

    /// The wave id of the initial cohort that has been announced but has not
    /// started on every rank yet.
    #[must_use]
    #[allow(dead_code)] // lower-level primitive used by the front/tests
    pub fn outstanding_initial(&self) -> Option<u64> {
        if self.initial_empty.load(Ordering::Acquire) {
            return None;
        }
        self.lock().initial.front().map(|cohort| cohort.wave)
    }

    /// The next initial wave this rank must start, with its announced lane
    /// count. `None` means no initial is queued: the dispatch loop takes the
    /// oldest tagged wave, as a world with no promoted cohort always did.
    #[must_use]
    pub fn next_initial(&self) -> Option<(u64, usize)> {
        if self.initial_empty.load(Ordering::Acquire) {
            return None;
        }
        self.lock()
            .initial
            .front()
            .map(|cohort| (cohort.wave, cohort.lanes))
    }

    /// Every initial wave that has been announced and not started. A rank's
    /// boundary pulls no held job of these waves: their lanes were written
    /// while a previous wave was running, and only `enter_wave` may adopt
    /// them.
    #[must_use]
    pub fn initial_waves(&self) -> BTreeSet<u64> {
        if self.initial_empty.load(Ordering::Acquire) {
            return BTreeSet::new();
        }
        self.lock()
            .initial
            .iter()
            .map(|cohort| cohort.wave)
            .collect()
    }

    /// Whether `wave` is an announced initial wave that has not started.
    #[must_use]
    pub fn is_initial_pending(&self, wave: u64) -> bool {
        if self.initial_empty.load(Ordering::Acquire) {
            return false;
        }
        self.lock().initial.iter().any(|cohort| cohort.wave == wave)
    }

    /// How the front announced `wave`, as the coordinator knows it now.
    ///
    /// A promoted join is an `Initial` from the moment its failed wave could
    /// not adopt it, even though the front originally dispatched it as a
    /// `Join`: the front re-reads this after the rank answers and takes the
    /// initial witness/classification path. `None` means the coordinator has
    /// no record (a settled join, or a wave already forgotten), and the
    /// caller keeps the kind it announced.
    #[must_use]
    pub fn cohort_kind(&self, wave: u64) -> Option<CohortKind> {
        let state = self.lock();
        if let Some(kind) = state.initial_kinds.get(&wave) {
            return Some(*kind);
        }
        state
            .joins
            .iter()
            .any(|cohort| cohort.wave == wave)
            .then_some(CohortKind::Join)
    }

    /// Announce the next wave that will be dispatched whole to every rank.
    /// Only the front calls this; at most one may be outstanding.
    #[allow(dead_code)] // lower-level primitive used by the front/tests
    pub fn announce_initial(&self, wave: u64, lanes: usize, canceled: &[bool]) -> Result<()> {
        let mut state = self.lock();
        if let Some(error) = self.aborted(&state) {
            return Err(error);
        }
        if !state.initial.is_empty() {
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
        state.initial_kinds.insert(wave, CohortKind::Initial);
        state.initial.push_back(Cohort::new(wave, lanes, canceled));
        self.initial_empty.store(false, Ordering::Release);
        self.notify_locked(&state);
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
        self.notify_locked(&state);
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
                match state.initial.front() {
                    Some(initial) if initial.wave != wave => {
                        let reason = format!(
                            "rank {rank} started wave {wave} but the front announced wave {} \
                             as the initial wave",
                            initial.wave
                        );
                        return Err(Self::abort_locked(&mut state, reason));
                    }
                    Some(_) => {
                        // Only the front of the queue may start: a later
                        // announced initial waits for this one to finish.
                        state.initial.pop_front();
                        self.initial_empty
                            .store(state.initial.is_empty(), Ordering::Release);
                    }
                    None => {
                        // A join cohort cannot become the next initial wave
                        // unless the front promoted it. Fail closed rather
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
                state.quiet = None;
                state.last_step = None;
                state.last_confirm_step = None;
                for phase in &mut state.phases {
                    *phase = Phase::Running(wave);
                }
                // A new wave has no parked single-path row and no rank has
                // withdrawn from it yet.
                state.deferred.fill(false);
                state.finished.fill(false);
                for slot in &self.deferred_mirror {
                    slot.store(false, Ordering::Release);
                }
                for slot in &self.finished_mirror {
                    slot.store(false, Ordering::Release);
                }
                self.drain_waiting_flag.store(false, Ordering::Release);
                self.notify_locked(&state);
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
        if lanes > 0
            && self
                .live_mirror
                .get(rank)
                .is_some_and(|slot| slot.load(Ordering::Acquire) == lanes)
            && self
                .finished_mirror
                .get(rank)
                .is_some_and(|slot| !slot.load(Ordering::Acquire))
        {
            return;
        }
        // Only a change that crosses zero can change `all_live`, the predicate
        // the front waits on; a boundary's 8 -> 7 republish does not wake every
        // waiter. A count that goes 1 -> 0 is still notified: it makes the
        // join impossible, and the wait then ends by timeout or a withdrawal.
        let notify_live = {
            let mut state = self.lock();
            // A rank that publishes no lane has drained its last cohort: the
            // next boundary is where the world agrees the wave is idle and
            // where a join (impossible now) would be classified. Retire a word
            // no rank has read yet; a word already consumed stays, because
            // every rank will read the same value and no join can move on it.
            if lanes == 0 {
                Self::clear_unconsumed_quiet(&mut state);
            }
            // A rank that publishes a lane is not finished: `finish_wave` may
            // have recorded a withdrawal while the rank still had boundaries
            // to run, and that terminal fact must not outlive a later lane.
            if lanes > 0 {
                if let Some(finished) = state.finished.get_mut(rank) {
                    *finished = false;
                    self.finished_mirror[rank].store(false, Ordering::Release);
                }
            }
            let crossed_zero = match state.live.get_mut(rank) {
                Some(slot) if *slot != lanes => {
                    let crossed = (*slot == 0) != (lanes == 0);
                    *slot = lanes;
                    self.live_mirror[rank].store(lanes, Ordering::Release);
                    crossed
                }
                _ => false,
            };
            crossed_zero && state.live_cv_waiters > 0
        };
        if notify_live {
            self.live_cv.notify_all();
        }
    }

    /// Publish whether this rank has a media/non-chat row parked in the
    /// wave's `deferred` queue.
    ///
    ///
    /// The front writes every lane to every rank, so all ranks park the same
    /// row at the same boundary. The flag is cleared when the rank leaves or
    /// enters a wave.
    pub fn set_deferred(&self, rank: usize, parked: bool) {
        if !parked
            && self
                .deferred_mirror
                .get(rank)
                .is_some_and(|slot| !slot.load(Ordering::Acquire))
        {
            return;
        }
        let notify_drain = {
            let mut state = self.lock();
            if parked {
                // The single path needs the running cohort to drain; no further
                // join may be adopted. A word nobody has read yet must not hide
                // the boundary that withholds them.
                Self::clear_unconsumed_quiet(&mut state);
            }
            if let Some(slot) = state.deferred.get_mut(rank) {
                *slot = parked;
                self.deferred_mirror[rank].store(parked, Ordering::Release);
                let all_deferred =
                    !state.deferred.is_empty() && state.deferred.iter().all(|flag| *flag);
                let was_waiting = self.drain_waiting_flag.swap(all_deferred, Ordering::AcqRel);
                was_waiting && !all_deferred && state.live_cv_waiters > 0
            } else {
                false
            }
        };
        if notify_drain {
            self.live_cv.notify_all();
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
        self.drain_waiting_flag.load(Ordering::Acquire)
    }

    /// Wait until [`Self::drain_waiting`] clears, the world aborts, or
    /// `timeout` elapses, waking immediately on the condition variable instead
    /// of polling with a 1 ms sleep.
    pub fn wait_drain_clear(&self, timeout: Duration) -> bool {
        if !self.drain_waiting() {
            return true;
        }
        let mut state = self.lock();
        if !self.drain_waiting_flag.load(Ordering::Acquire) || state.aborted.is_some() {
            return !self.drain_waiting_flag.load(Ordering::Acquire);
        }
        state.live_cv_waiters += 1;
        #[cfg(test)]
        self.notify_parked();
        let (mut state, _) = self
            .live_cv
            .wait_timeout(state, timeout)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.live_cv_waiters -= 1;
        !self.drain_waiting_flag.load(Ordering::Acquire)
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
        // A withdrawal is a membership arrival: the wave may end here, so a
        // word no rank has read yet must not let a peer skip the boundary
        // that agrees the idle world.
        Self::clear_unconsumed_quiet(&mut state);
        if let Some(slot) = state.live.get_mut(rank) {
            *slot = 0;
            self.live_mirror[rank].store(0, Ordering::Release);
        }
        let finished = state.aborted.is_none() && state.joins.is_empty();
        if finished {
            if let Some(slot) = state.finished.get_mut(rank) {
                *slot = true;
                self.finished_mirror[rank].store(true, Ordering::Release);
            }
        }
        // A front waiting at the exit seam must see the withdrawal: with this
        // rank unable to publish a lane, the cohort is the next initial wave,
        // not a join to wait for. Only the live-lane waiter reads it.
        if state.live_cv_waiters > 0 {
            self.live_cv.notify_all();
        }
        finished
    }

    /// Take the announced join cohorts a failed wave could not adopt and make
    /// them the next initial waves, instead of failing their requests.
    ///
    /// A wave can fail at a plan round, a launch, or a decode step. The rank
    /// then has no boundary loop to adopt a promised cohort, and `leave_wave`
    /// would wait the leave grace and abort the world — the continuous front's
    /// stop. A cohort no rank adopted is still exactly the request the front
    /// wrote: its lanes are in every rank's admission queue, nothing launched,
    /// and no answer was written. Moving it to the back of the initial queue
    /// re-runs it whole under the same wave id. The front reads
    /// [`Self::cohort_kind`] and takes the initial witness/classification path
    /// after the ranks answer.
    ///
    /// A cohort that is not wholly unadopted keeps the old failure: a lane that
    /// was reserved, admitted, refused or canceled has already consumed a rank
    /// slot, page window or client stream, and re-running the fixed lane set
    /// would double-admit it or wait for a lane nobody will answer. Those lanes
    /// are canceled (the front reads a missing rank response as absence) and
    /// carry `reason`; a buffered lane, and a stream before its 200 header,
    /// gets one typed 500.
    ///
    /// Every rank calls this independently after the same failed wave. The
    /// move happens once; the return value is the **full** initial set (an
    /// earlier initial plus every promoted cohort), so a rank that arrives
    /// after the first has already drained `joins` still learns every wave the
    /// front will start.
    ///
    /// This is only for a wave that is not aborting the world. A real world
    /// abort poisons the state and every waiter is released by `aborted`.
    pub fn promote_pending_joins(&self, reason: &str) -> BTreeSet<u64> {
        let mut state = self.lock();
        // A promoted cohort is the next initial wave, a membership change
        // every rank starts whole; no quiet word may skip that decision.
        Self::clear_unconsumed_quiet(&mut state);
        let cohorts = std::mem::take(&mut state.joins);
        self.pending_joins_count.store(0, Ordering::Release);
        for cohort in cohorts {
            if cohort.wholly_unadopted() {
                state.initial_kinds.insert(cohort.wave, CohortKind::Initial);
                state.initial.push_back(cohort);
            } else {
                for lane in 0..cohort.lanes {
                    let key = cohort.key(lane);
                    state.canceled.insert(key);
                    state.refused.insert(key, reason.to_string());
                }
            }
        }
        self.initial_empty
            .store(state.initial.is_empty(), Ordering::Release);
        let initial = state.initial.iter().map(|cohort| cohort.wave).collect();
        self.notify_locked(&state);
        initial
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
                self.deferred_mirror[rank].store(false, Ordering::Release);
                if self.drain_waiting_flag.swap(false, Ordering::AcqRel)
                    && state.live_cv_waiters > 0
                {
                    self.live_cv.notify_all();
                }
                return Ok(());
            }
            if state.joins.is_empty() {
                state.phases[rank] = Phase::Idle;
                state.live[rank] = 0;
                state.deferred[rank] = false;
                self.live_mirror[rank].store(0, Ordering::Release);
                self.deferred_mirror[rank].store(false, Ordering::Release);
                self.drain_waiting_flag.store(false, Ordering::Release);
                self.notify_locked(&state);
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
                self.notify_locked(&state);
                return Err(error);
            }
            state.cv_waiters += 1;
            #[cfg(test)]
            self.notify_parked();
            let (mut next, timed) = self
                .cv
                .wait_timeout(state, deadline - now)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            next.cv_waiters -= 1;
            state = next;
            if timed.timed_out() && !state.joins.is_empty() {
                let error = Self::abort_locked(
                    &mut state,
                    format!(
                        "rank {rank} cannot leave wave {wave}: a join cohort is still pending                          and this rank has no boundary loop to adopt it"
                    ),
                );
                self.notify_locked(&state);
                return Err(error);
            }
        }
    }

    /// Consume the world-agreed no-join word for `step`, if it names it.
    ///
    /// `None` means this step takes a real boundary. `Some(decision)` is the
    /// same empty decision on every rank that reads the word, returned without
    /// waiting for a peer. `Err` is a protocol fault: a rank that skipped the
    /// word, read it twice, or reached it before the previous round's
    /// departure barrier was consumed fails the world closed rather than
    /// taking a boundary a peer skipped.
    fn consume_quiet(
        state: &mut State,
        degree: usize,
        rank: usize,
        step: u64,
        fast_admission: bool,
    ) -> Result<Option<Decision>> {
        let Some(quiet) = state.quiet.as_ref() else {
            return Ok(None);
        };
        if quiet.step < step {
            let reason = format!(
                "rank {rank} called boundary step {step} after the quiet step {}; a rank \
                 skipped the world-agreed no-join word",
                quiet.step
            );
            return Err(Self::abort_locked(state, reason));
        }
        if quiet.step > step {
            return Ok(None);
        }
        if quiet.consumed.get(rank) {
            let reason = format!("rank {rank} consumed the quiet boundary step {step} twice");
            return Err(Self::abort_locked(state, reason));
        }
        // The word replaces this step's boundary, not the previous round's
        // departure barrier. Every rank must have read the previous decision
        // and confirmation before one may skip the next boundary.
        if let Some(round) = state.round.as_ref() {
            if round.step < step && !(round.decision.is_some() && round.readers >= degree) {
                let reason = format!(
                    "rank {rank} skipped the departure barrier of boundary step {} to \
                     consume quiet step {step}",
                    round.step
                );
                return Err(Self::abort_locked(state, reason));
            }
        }
        if let Some(confirm) = state.confirm.as_ref() {
            if confirm.step < step && !(confirm.outcome.is_some() && confirm.readers >= degree) {
                let reason = format!(
                    "rank {rank} skipped the departure barrier of confirmation step {} to \
                     consume quiet step {step}",
                    confirm.step
                );
                return Err(Self::abort_locked(state, reason));
            }
        }
        let (peers, epoch, retired) = {
            let quiet = state.quiet.as_mut().expect("quiet checked");
            quiet.consumed.set(rank);
            (quiet.peers, quiet.epoch, quiet.consumed.all())
        };
        if retired {
            state.quiet = None;
        }
        // The skip advances both generations once. The value is the same on
        // every rank, so the next real boundary and confirmation are N+1.
        state.last_step = Some(step);
        state.last_confirm_step = Some(step);
        if state.round.as_ref().is_some_and(|round| round.step < step) {
            state.round = None;
        }
        if state
            .confirm
            .as_ref()
            .is_some_and(|confirm| confirm.step < step)
        {
            state.confirm = None;
        }
        // The last consumer extends the word one step. Every rank has consumed
        // this step before the plan board releases any of them to the next, so
        // the extension is complete before a rank can read it; an arrival
        // during the plan clears it (`clear_unconsumed_quiet`), and no rank has
        // consumed it yet, so all ranks take the real boundary together.
        if retired && fast_admission {
            Self::write_quiet(state, step, peers, epoch, degree);
        }
        Ok(Some(Decision {
            peers,
            admit: Vec::new(),
            width_deferred: 0,
            epoch,
            joins_pending: false,
            stale: None,
            quiet: true,
        }))
    }

    /// Whether the world can go a whole step without the boundary.
    ///
    /// Fail-closed: every input a boundary would read and the quiet path would
    /// not must be inert. Any announced join, a pending initial wave, a parked
    /// single-path row (drain), a rank with no live lane, a withdrawn rank and
    /// an abort all force the next step to take the real boundary. Membership
    /// arrivals clear the written word; this predicate is the second gate.
    fn quiet_steady(state: &State, degree: usize) -> bool {
        state.aborted.is_none()
            && state.joins.is_empty()
            && state.initial.is_empty()
            && state.live.len() == degree
            && state.live.iter().all(|lanes| *lanes > 0)
            && state.deferred.len() == degree
            && state.deferred.iter().all(|parked| !*parked)
            && !state.any_finished()
    }

    /// A real boundary may publish the next step's word only when its own
    /// decision was empty and nothing was waiting.
    fn quiet_eligible(state: &State, decision: &Decision, degree: usize) -> bool {
        decision.admit.is_empty()
            && decision.stale.is_none()
            && !decision.joins_pending
            && Self::quiet_steady(state, degree)
    }

    /// Retire a word nobody has read yet when a membership arrival lands.
    ///
    /// This is the whole arrival rule: before the first rank consumes the
    /// word, an arrival removes it, so the next step takes the real boundary
    /// on every rank; once any rank has consumed it, the word is frozen and
    /// the arrival is parked for the next real boundary. Both the clear and
    /// the first consume hold the state lock, so a rank never sees a word a
    /// peer does not.
    fn clear_unconsumed_quiet(state: &mut State) {
        if state
            .quiet
            .as_ref()
            .is_some_and(|quiet| !quiet.consumed.any())
        {
            state.quiet = None;
        }
    }

    /// Write the next step's word from the facts of the step that just
    /// completed. The caller holds the lock.
    fn write_quiet(state: &mut State, step: u64, peers: JoinPeers, epoch: u64, degree: usize) {
        if Self::quiet_steady(state, degree) {
            let Some(next) = step.checked_add(1) else {
                return;
            };
            // A rank without the plan barrier may already have installed the
            // next round. The word is a skip, never a replacement for a round
            // a peer is waiting in: leave that round real for everyone.
            if state.last_step.is_some_and(|last| last >= next)
                || state.round.as_ref().is_some_and(|round| round.step >= next)
            {
                return;
            }
            state.quiet = Some(QuietStep {
                step: next,
                consumed: QuietConsumed::new(degree),
                peers,
                epoch,
            });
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
        peers: JoinPeers,
    ) -> Result<Decision> {
        if rank >= self.degree {
            return Err(WorldError(format!(
                "rank {rank} is outside the {}-rank world",
                self.degree
            )));
        }
        let entered = Instant::now();
        let deadline = entered + self.timeout;
        let mut state = self.lock();
        loop {
            if let Some(error) = self.aborted(&state) {
                self.store_boundary_wait(rank, Self::since_us(entered));
                return Err(error);
            }
            // A caller without the plan barrier (the protocol tests) can reach
            // the next step's word before every peer has read the previous
            // decision. The word is already frozen, so wait for that departure
            // instead of clearing the round under a peer or splitting it.
            loop {
                // A rank that already read this word may reach a later step
                // before every peer has read it: the peers still own the word
                // for the skipped step. Wait for them instead of starting a
                // real boundary they would skip.
                let waiting_for_peers = state
                    .quiet
                    .as_ref()
                    .is_some_and(|quiet| quiet.step < step && quiet.consumed.get(rank));
                if waiting_for_peers {
                    state = self.wait(state, deadline, "peers to consume the quiet step")?;
                    continue;
                }
                let pending = state.round.as_ref().is_some_and(|round| {
                    round.step < step && (round.decision.is_none() || round.readers < self.degree)
                }) || state.confirm.as_ref().is_some_and(|confirm| {
                    confirm.step < step
                        && (confirm.outcome.is_none() || confirm.readers < self.degree)
                });
                let named = state.quiet.as_ref().is_some_and(|quiet| quiet.step == step);
                if !pending || !named {
                    break;
                }
                state = self.wait(state, deadline, "peers to consume the previous boundary")?;
            }
            match Self::consume_quiet(&mut state, self.degree, rank, step, self.fast_admission()) {
                Ok(Some(decision)) => {
                    // Consuming retires or advances the shared word and may
                    // clear the previous round; wake any peer waiting for that
                    // departure before it reads the word itself.
                    #[cfg(test)]
                    self.quiet_steps.fetch_add(1, Ordering::Relaxed);
                    self.notify_locked(&state);
                    self.store_boundary_wait(rank, Self::since_us(entered));
                    return Ok(decision);
                }
                Ok(None) => {}
                Err(error) => {
                    self.notify_locked(&state);
                    self.store_boundary_wait(rank, Self::since_us(entered));
                    return Err(error);
                }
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
                        // Reuse the completed round's buffers in place rather
                        // than dropping and reallocating `free`/`local`/`seen`.
                        if let Some(round) = state.round.as_mut() {
                            round.step = step;
                            round.peers = JoinPeers::default();
                            round.free.fill(usize::MAX);
                            for local_set in &mut round.local {
                                local_set.clear();
                            }
                            round.arrived = 0;
                            round.arrived_at = None;
                            round.seen.fill(false);
                            round.decision = None;
                            round.readers = 0;
                        }
                        state.last_step = Some(step);
                        self.notify_locked(&state);
                        break;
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
                    let decision = Self::stale_decision(&mut state, step, resume);
                    self.pending_joins_count
                        .store(state.joins.len(), Ordering::Release);
                    return Ok(decision);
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
                            let decision =
                                Self::stale_decision(&mut state, step, last.saturating_add(1));
                            self.pending_joins_count
                                .store(state.joins.len(), Ordering::Release);
                            return Ok(decision);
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
                    state.round = Some(Round {
                        step,
                        peers: JoinPeers::default(),
                        free: vec![usize::MAX; self.degree],
                        local: vec![BTreeSet::new(); self.degree],
                        arrived: 0,
                        arrived_at: None,
                        seen: vec![false; self.degree],
                        decision: None,
                        readers: 0,
                    });
                    self.notify_locked(&state);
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
            round.peers.decoding |= peers.decoding;
            round.free[rank] = free;
            round.local[rank] = local.clone();
            round.arrived += 1;
        }
        if state
            .round
            .as_ref()
            .is_some_and(|round| round.arrived >= self.degree)
        {
            let arrived_at = Instant::now();
            if let Some(round) = state.round.as_mut() {
                round.arrived_at = Some(arrived_at);
            }
            let mut decision = match Self::decide(&mut state, self.announce_deadline) {
                Ok(decision) => decision,
                Err(error) => {
                    self.notify_locked(&state);
                    return Err(error);
                }
            };
            refill::complete(&mut state, &mut decision);
            // An empty delta carries no cross-rank confirmation input: the
            // confirmation is the unchanged epoch. Advance the confirmation
            // generation here, under the same lock every rank reads, so the
            // caller does not take the barrier. This is not the no-join word:
            // that is published only for a round that is also steady.
            if self.fast_admission() && decision.admit.is_empty() && decision.stale.is_none() {
                state.last_confirm_step = Some(step);
                if state
                    .confirm
                    .as_ref()
                    .is_some_and(|confirm| confirm.step < step)
                {
                    state.confirm = None;
                }
            }
            if self.fast_admission() && Self::quiet_eligible(&state, &decision, self.degree) {
                Self::write_quiet(
                    &mut state,
                    step,
                    decision.peers,
                    decision.epoch,
                    self.degree,
                );
            }
            if let Some(round) = state.round.as_mut() {
                round.decision = Some(decision);
            }
            state.decided_at[0] = Some(Instant::now());
            self.notify_locked(&state);
        }
        loop {
            if let Some(error) = self.aborted(&state) {
                self.store_boundary_wait(rank, Self::since_us(entered));
                return Err(error);
            }
            let ready = state.round.as_ref().and_then(|round| {
                (round.step == step)
                    .then_some(round.decision.clone())
                    .flatten()
            });
            if let Some(decision) = ready {
                #[cfg(test)]
                while state.paused_boundary_reader == Some(rank) {
                    state =
                        self.wait(state, deadline, "the test to release the boundary reader")?;
                }
                let arrived = state
                    .round
                    .as_ref()
                    .and_then(|round| round.arrived_at)
                    .unwrap_or_else(Instant::now);
                self.store_boundary_wait(rank, Self::between_us(entered, arrived));
                if let Some(round) = state.round.as_mut() {
                    round.readers += 1;
                }
                self.note_release(&state, 0, rank, entered);
                self.notify_locked(&state);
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
        let peers = state
            .round
            .as_ref()
            .map(|round| round.peers)
            .unwrap_or_default();
        let joins_pending = !state.joins.is_empty();
        if !joins_pending || state.round.is_none() {
            return Ok(Decision {
                peers,
                admit: Vec::new(),
                width_deferred: 0,
                epoch: state.epoch,
                joins_pending,
                stale: None,
                quiet: false,
            });
        }
        let free = {
            let round = state.round.as_ref().expect("round checked");
            round
                .free
                .iter()
                .copied()
                .min()
                .unwrap_or(0)
                .min(usize::MAX - 1)
        };
        // A rank publishes its live lane count before the boundary. When
        // every rank reports zero, no lane is decoding: the wave drained.
        // A drained world admits every waiting cohort up to the free rows
        // in one decision, exactly as a wave would, instead of spending
        // one boundary per announced cohort. `live` includes prefilling
        // joiners; the rank's local `lives.is_empty()` check inside the
        // same boundary runs their ladders whole.
        let resident = state.live.iter().copied().max().unwrap_or(0);
        let drained = resident == 0;
        let mut front_ready = 0;
        let front_delivered = if drained {
            let round = state.round.as_ref().expect("round checked");
            let mut delivered_count = 0usize;
            for cohort in &state.joins {
                let delivered = (0..cohort.lanes)
                    .filter(|&lane| cohort.is_ready_lane(lane))
                    .all(|lane| {
                        let key = cohort.key(lane);
                        round.local.iter().all(|local| local.contains(&key))
                    });
                if !delivered {
                    break;
                }
                delivered_count += 1;
            }
            for cohort in state.joins.iter_mut().take(delivered_count) {
                cohort.delivered = true;
            }
            delivered_count > 0
        } else {
            let delivered = {
                let round = state.round.as_ref().expect("round checked");
                state.joins.front().is_some_and(|front| {
                    (0..front.lanes)
                        .filter(|&lane| front.is_ready_lane(lane))
                        .all(|lane| {
                            front_ready += 1;
                            let key = front.key(lane);
                            round.local.iter().all(|local| local.contains(&key))
                        })
                })
            };
            if delivered {
                if let Some(front) = state.joins.front_mut() {
                    front.delivered = true;
                }
            }
            delivered
        };
        if let Some(error) = Self::expire_undelivered(state, announce_deadline) {
            return Err(error);
        }
        if free == 0 || !front_delivered {
            return Ok(Decision {
                peers,
                admit: Vec::new(),
                width_deferred: 0,
                epoch: state.epoch,
                joins_pending,
                stale: None,
                quiet: false,
            });
        }
        let mut width_deferred = 0;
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
                    peers,
                    admit: Vec::new(),
                    width_deferred: 0,
                    epoch: state.epoch,
                    joins_pending,
                    stale: None,
                    quiet: false,
                });
            };
            let eligible = free.min(front_ready);
            let limit = if peers.decoding {
                busy_join_limit(resident, eligible)
            } else {
                eligible
            };
            width_deferred = eligible - limit;
            front.reserve(limit)
        };
        if admit.is_empty() {
            return Ok(Decision {
                peers,
                admit,
                width_deferred: 0,
                epoch: state.epoch,
                joins_pending,
                stale: None,
                quiet: false,
            });
        }
        let epoch = state.epoch + admit.len() as u64;
        Ok(Decision {
            peers,
            admit,
            width_deferred,
            epoch,
            joins_pending,
            stale: None,
            quiet: false,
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
            peers: JoinPeers::default(),
            admit: Vec::new(),
            width_deferred: 0,
            epoch: state.epoch,
            joins_pending: false,
            stale: Some(StaleStep {
                requested,
                resume,
                refused: keys,
            }),
            quiet: false,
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
        let entered = Instant::now();
        let deadline = entered + self.timeout;
        let mut state = self.lock();
        // A boundary whose delta was empty has nothing to confirm: every rank
        // reports an empty list, so the lane-set check has no input and the
        // world's membership is unchanged. The boundary already advanced the
        // confirmation generation under the lock. Return the same empty value
        // without a barrier; a caller that still asks for the confirmation
        // reads it here, so both orders are safe.
        if results.is_empty() && self.fast_admission() {
            if let Some(error) = self.aborted(&state) {
                self.store_confirm_wake(rank, Self::since_us(entered));
                return Err(error);
            }
            // A peer can consume the next quiet step before this rank confirms
            // the previous one. But opening a real confirmation also advances
            // the generation: its reports must meet at the barrier, empty or not.
            if state.last_confirm_step.is_some_and(|last| step <= last)
                && state
                    .confirm
                    .as_ref()
                    .is_none_or(|round| round.step != step)
            {
                let epoch = state.epoch;
                self.store_confirm_wake(rank, 0);
                return Ok(Confirmation {
                    epoch,
                    ..Confirmation::default()
                });
            }
        }
        loop {
            if let Some(error) = self.aborted(&state) {
                self.store_confirm_wake(rank, Self::since_us(entered));
                return Err(error);
            }
            if let Some(error) = Self::expire_undelivered(&mut state, self.announce_deadline) {
                self.notify_locked(&state);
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
                    state.confirm = Some(ConfirmRound {
                        step,
                        results: vec![None; self.degree],
                        arrived: 0,
                        seen: vec![false; self.degree],
                        outcome_at: None,
                        outcome: None,
                        readers: 0,
                    });
                    self.notify_locked(&state);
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
                    self.pending_joins_count
                        .store(state.joins.len(), Ordering::Release);
                    let resolved = Instant::now();
                    if let Some(round) = state.confirm.as_mut() {
                        round.outcome_at = Some(resolved);
                        round.outcome = Some(outcome);
                    }
                    state.decided_at[1] = Some(Instant::now());
                    self.notify_locked(&state);
                }
                Err(error) => {
                    self.notify_locked(&state);
                    return Err(error);
                }
            }
        }
        loop {
            if let Some(error) = self.aborted(&state) {
                self.store_confirm_wake(rank, Self::since_us(entered));
                return Err(error);
            }
            let ready = state.confirm.as_ref().and_then(|round| {
                (round.step == step)
                    .then_some(round.outcome.clone())
                    .flatten()
            });
            if let Some(outcome) = ready {
                let resolved = state
                    .confirm
                    .as_ref()
                    .and_then(|round| round.outcome_at)
                    .unwrap_or_else(Instant::now);
                self.store_confirm_wake(rank, Self::between_us(entered, resolved));
                if let Some(round) = state.confirm.as_mut() {
                    round.readers += 1;
                }
                self.note_release(&state, 1, rank, entered);
                self.notify_locked(&state);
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
    ///   its typed answer);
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
        fn cancel_in(cohort: &mut Cohort, key: LaneKey) -> bool {
            if cohort.wave == key.wave
                && key.lane < cohort.lanes
                && !cohort.reserved[key.lane]
                && !cohort.settled[key.lane]
                && !cohort.canceled[key.lane]
            {
                cohort.canceled[key.lane] = true;
                true
            } else {
                false
            }
        }
        let mut state = self.lock();
        let mut was_live = false;
        for cohort in state.joins.iter_mut() {
            was_live |= cancel_in(cohort, key);
        }
        for cohort in state.initial.iter_mut() {
            was_live |= cancel_in(cohort, key);
        }
        if was_live {
            state.canceled.insert(key);
        }
        state.joins.retain(|cohort| !cohort.settled());
        self.pending_joins_count
            .store(state.joins.len(), Ordering::Release);
        self.notify_locked(&state);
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

    /// Release the cancellation, typed-refusal and initial-kind records for
    /// one finished front wave. The wave's initial-queue entry, if any, is
    /// consumed by `enter_wave`; a promoted cohort's kind must survive until
    /// its re-run answers, which is why only this front seam clears it.
    pub fn forget_wave(&self, wave: u64) {
        let mut state = self.lock();
        state.canceled.retain(|key| key.wave != wave);
        state.refused.retain(|key, _| key.wave != wave);
        state.initial_kinds.remove(&wave);
    }
}

#[cfg(test)]
#[rustfmt::skip]
mod tests;
