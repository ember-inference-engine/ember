//! The same-process rank world: one CUDA context per rank, one lockstep gate.
//!
//! A tensor-parallel package declares disjoint per-rank VA sets, so all four
//! ranks can be mapped in one process: rank `r` maps only its own allocations,
//! grants every rank's device access to them, and reads `PEER` views at the
//! owner's VA. This module owns the process-wide coordination the four rank
//! threads need:
//!
//! * a shared [`ember_cuda::LaunchGate`] installed in every rank's `Cuda`, so a
//!   `graph_launch` on one rank blocks until all ranks have committed and
//!   arrived at the same launch generation;
//! * a context registry: each rank publishes its `CUcontext` after opening its
//!   device, waits for every peer, then enables peer access to each one;
//! * a commit barrier after mapping, so the supervisor can log "all ranks
//!   committed" and must not let an HTTP request through before that.
//!
//! The world is installed once per process by `ember serve --gpus`. A process
//! without `--gpus` has no world and keeps the single-rank path unchanged.

use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use ember_cuda::LaunchGate;

use crate::launch_plan::{StepBoard, StepPlan, StepReport};

mod decode;
pub(crate) use self::decode::{DenseInputs, StageIntent, StageWork};

static INSTALLED: OnceLock<Arc<RankWorld>> = OnceLock::new();

/// How long a launch may wait for its peers by default (30 s), in whole
/// milliseconds, for the CLI default.
///
/// The longest legal launch stages a 32-lane decode step or one 4096-token
/// prefill chunk; the observed worst case is a first-use graph instantiation
/// (~262 ms) on the arriving rank. Thirty seconds is two orders of magnitude
/// above that, and it turns a desynchronised world into a typed failure within
/// tens of seconds of the divergence instead of the old hard-coded 600.
///
/// The plan board takes the same value as a **no-progress** bound, not a step
/// limit: a rank that has not reported yet resets it by publishing one
/// [`crate::launch_plan::ProgressClock`] epoch at its admission or prefill
/// seam. A 164k-token prefill is a legitimate tens-of-seconds wait, so a
/// wall-clock deadline of this length would fail every big wave.
pub(crate) const DEFAULT_LAUNCH_GATE_TIMEOUT_MS: u64 = 30_000;

/// How long a rank waits for its peers at boot. The model maps 80 GiB per rank;
/// a slow NVMe and four concurrent uploads can legitimately take minutes.
const BOOT_WAIT: Duration = Duration::from_secs(1800);

#[derive(Default)]
struct CommitState {
    committed: Vec<bool>,
    aborted: Option<String>,
}

pub(crate) struct RankWorld {
    gpus: Vec<i32>,
    gate: Arc<LaunchGate>,
    /// Mid-wave membership protocol for `--admission continuous`. One instance
    /// is shared by every rank thread and the world front; in `wave` mode no
    /// caller touches it.
    admission: Arc<crate::continuous::WorldAdmission>,
    /// One plan rendezvous per step, carrying the wave admission decision on
    /// step 0 and every later step's lane decision. The launch gate compares
    /// what each rank *did*; this board decides what every rank does from the
    /// reports gathered at the same boundary. There is deliberately **one**
    /// board: a second, independently keyed board let a rank wait on one board
    /// while its peer waited on the other, and neither published progress.
    step_plan: Arc<StepBoard>,
    /// Per-rank liveness for the step board's submission wait. A rank inside a
    /// legitimate admission or prefill publishes an epoch; a rank that
    /// publishes none for the world's stall bound is dead and the wave fails
    /// typed. Without this, a 164k-token prefill was mistaken for a lost rank.
    progress: Arc<crate::launch_plan::ProgressClock>,
    /// The generation each plan round was opened at. The board keys a round
    /// by its ordinal only, so a rank that left a wave early can submit the
    /// next wave's step 0 under the same key as a peer still in the old
    /// wave. `plan_step` refuses such a round: the plan would otherwise take
    /// the leader's generation and apply one wave's lane decisions to another
    /// (a silent retirement, not a typed failure).
    plan_waves: Mutex<std::collections::BTreeMap<u64, u64>>,
    contexts: Mutex<Vec<Option<u64>>>,
    contexts_cv: Condvar,
    commits: Mutex<CommitState>,
    commits_cv: Condvar,
    capacities: Mutex<Vec<Option<(u64, u64, u64)>>>,
    capacities_cv: Condvar,
    /// One optional peer-visible buffer per rank (VA, mapped bytes), published
    /// before the commit barrier. A rank that cannot map one publishes `None`
    /// and every rank keeps the package path.
    peer_buffers: PeerTable,
    /// The fast logits gather's second, independent region: the DSpark draft
    /// head's gathered tensor. A separate table for the same reason the fence
    /// has one: the target publishes first, and a second publication into its
    /// table would return a mixed table without waiting for the other ranks.
    gather_draft_buffers: PeerTable,
    /// The departure fence's counters, published before the commit barrier in
    /// the same way. A separate table is required: the gather publishes first,
    /// and a second publication into the gather's table would return a mixed
    /// table without waiting for the other ranks.
    fence_buffers: PeerTable,
    /// Compare dense inputs only if executable work differs or is unavailable.
    stage_agreement: Arc<decode::StageBoard>,
    /// One contiguous [`PlanBoard`](crate::launch_plan::PlanBoard) key per
    /// rank; the real wave/step/entry identity travels in the report.
    stage_keys: Vec<AtomicU64>,
}

/// One purpose-scoped peer-buffer rendezvous.
///
/// A world can have more than one peer-mapped buffer (the fast logits gather
/// and the deterministic departure fence), and each publication is a full
/// barrier: every rank writes its slot, then every rank waits for the table.
/// The tables are independent so one publication cannot observe another's
/// addresses as its own.
struct PeerTable {
    /// The buffer class, used in the wait and poisoning errors.
    name: &'static str,
    buffers: Mutex<Vec<Option<(u64, u64)>>>,
    cv: Condvar,
}

impl PeerTable {
    fn new(degree: usize, name: &'static str) -> Self {
        Self {
            name,
            buffers: Mutex::new(vec![None; degree]),
            cv: Condvar::new(),
        }
    }

    fn publish(
        &self,
        rank: usize,
        buffer: Option<(u64, u64)>,
        world: &RankWorld,
    ) -> anyhow::Result<Option<Vec<(u64, u64)>>> {
        let degree = world.degree();
        if rank >= degree {
            anyhow::bail!("rank {rank} is outside the {degree}-rank world");
        }
        let mut buffers = self
            .buffers
            .lock()
            .map_err(|_| anyhow::anyhow!("rank-world {} mutex poisoned", self.name))?;
        buffers[rank] = Some(buffer.unwrap_or((0, 0)));
        self.cv.notify_all();
        // A world abort that happened before this rank reached the table would
        // otherwise be lost: `abort`'s notify only wakes a thread already in
        // `wait_timeout`, and the boot wait is 30 minutes.
        if let Some(reason) = world.abort_reason() {
            anyhow::bail!("the rank world aborted: {reason}");
        }
        let deadline = Instant::now() + BOOT_WAIT;
        while buffers.iter().any(Option::is_none) {
            let now = Instant::now();
            if now >= deadline {
                let missing: Vec<usize> = buffers
                    .iter()
                    .enumerate()
                    .filter(|(_, buffer)| buffer.is_none())
                    .map(|(rank, _)| rank)
                    .collect();
                anyhow::bail!(
                    "rank {rank} waited {BOOT_WAIT:?} for {}s; missing {missing:?}",
                    self.name
                );
            }
            let (next, _) = self
                .cv
                .wait_timeout(buffers, deadline - now)
                .map_err(|_| anyhow::anyhow!("rank-world {} mutex poisoned", self.name))?;
            buffers = next;
            if let Some(reason) = world.abort_reason() {
                anyhow::bail!("the rank world aborted: {reason}");
            }
        }
        if let Some(reason) = world.abort_reason() {
            anyhow::bail!("the rank world aborted: {reason}");
        }
        let table: Vec<(u64, u64)> = buffers
            .iter()
            .map(|buffer| buffer.unwrap_or((0, 0)))
            .collect();
        if table.iter().any(|(va, size)| *va == 0 || *size == 0) {
            return Ok(None);
        }
        let size = table[0].1;
        if table.iter().any(|(_, bytes)| *bytes != size) {
            return Ok(None);
        }
        Ok(Some(table))
    }
}

impl RankWorld {
    /// A test world on the serving default deadline. Production installs one
    /// through [`install`], which takes the CLI deadline.
    #[cfg(test)]
    pub(crate) fn new(gpus: Vec<i32>) -> anyhow::Result<Arc<Self>> {
        Self::with_gate_timeout(gpus, Duration::from_millis(DEFAULT_LAUNCH_GATE_TIMEOUT_MS))
    }

    /// A world whose launch gate expires after `gate_timeout`. The serving boot
    /// takes the deadline from `--launch-gate-timeout-ms`; tests and the
    /// single-rank path use the default.
    pub(crate) fn with_gate_timeout(
        gpus: Vec<i32>,
        gate_timeout: Duration,
    ) -> anyhow::Result<Arc<Self>> {
        if gate_timeout.is_zero() {
            anyhow::bail!("a launch gate deadline must be at least one millisecond");
        }
        if !(1..=ember_core::rank::MAX_BOOT_DEGREE).contains(&gpus.len()) {
            anyhow::bail!(
                "--gpus names {} device(s); a same-process world needs 1..={}",
                gpus.len(),
                ember_core::rank::MAX_BOOT_DEGREE
            );
        }
        let mut seen = std::collections::BTreeSet::new();
        for gpu in &gpus {
            if !seen.insert(*gpu) {
                anyhow::bail!("--gpus names device {gpu} more than once");
            }
        }
        let degree = gpus.len();
        let progress = crate::launch_plan::ProgressClock::new(degree);
        Ok(Arc::new(Self {
            gpus,
            gate: LaunchGate::new(degree, gate_timeout),
            admission: Arc::new(crate::continuous::WorldAdmission::new(degree)),
            step_plan: crate::launch_plan::PlanBoard::with_progress(
                degree,
                gate_timeout,
                crate::launch_plan::plan_step,
                Some(Arc::clone(&progress)),
            ),
            stage_agreement: crate::launch_plan::PlanBoard::with_progress(
                degree,
                gate_timeout,
                decode::decide_stage,
                Some(Arc::clone(&progress)),
            ),
            stage_keys: (0..degree).map(|_| AtomicU64::new(0)).collect(),
            progress,
            plan_waves: Mutex::new(std::collections::BTreeMap::new()),
            contexts: Mutex::new(vec![None; degree]),
            contexts_cv: Condvar::new(),
            commits: Mutex::new(CommitState {
                committed: vec![false; degree],
                aborted: None,
            }),
            commits_cv: Condvar::new(),
            capacities: Mutex::new(vec![None; degree]),
            capacities_cv: Condvar::new(),
            peer_buffers: PeerTable::new(degree, "peer-buffer"),
            gather_draft_buffers: PeerTable::new(degree, "gather-draft-buffer"),
            fence_buffers: PeerTable::new(degree, "fence-counter"),
        }))
    }

    pub(crate) fn degree(&self) -> usize {
        self.gpus.len()
    }

    pub(crate) fn gpus(&self) -> &[i32] {
        &self.gpus
    }

    pub(crate) fn gpu(&self, rank: usize) -> Option<i32> {
        self.gpus.get(rank).copied()
    }

    pub(crate) fn gate(&self) -> Arc<LaunchGate> {
        Arc::clone(&self.gate)
    }

    /// The mid-wave membership coordinator shared by every rank and the front.
    pub(crate) fn admission(&self) -> Arc<crate::continuous::WorldAdmission> {
        Arc::clone(&self.admission)
    }

    /// Submit this rank's step report and return the world's one plan. Every
    /// rank of the world must call this once per step with the same `key`; the
    /// board returns the same `Arc<StepPlan>` to all of them.
    pub(crate) fn plan_step(
        &self,
        rank: usize,
        key: u64,
        report: StepReport,
    ) -> anyhow::Result<Arc<StepPlan>> {
        // The board keys a round by its ordinal only. Two ranks that are a
        // whole wave apart can therefore take the same key: a rank that left
        // wave N with a queued row re-submits step 0 of wave N+1 while a peer
        // still submits the boundary plan of wave N. `plan_step` would copy
        // the leader's generation and pair two different cohorts; the wave-13
        // lanes would then be retired from the wave-12 empty report. Refuse
        // the round as soon as the reports disagree, before any rank gets a
        // plan, and abort the world with the same reason on every rank.
        let generation = report.generation;
        {
            let mut waves = self
                .plan_waves
                .lock()
                .map_err(|_| anyhow::anyhow!("rank-world plan-wave mutex poisoned"))?;
            match waves.get(&key).copied() {
                Some(opened) if opened != generation => {
                    let reason = format!(
                        "plan round {key} pairs wave {generation} with wave {opened}; the ranks \
                         are not in the same wave"
                    );
                    drop(waves);
                    self.abort(rank, &reason);
                    anyhow::bail!(reason);
                }
                Some(_) => {}
                None => {
                    waves.insert(key, generation);
                }
            }
        }
        let plan = self.step_plan.report(rank, key, report)?;
        if let Ok(mut waves) = self.plan_waves.lock() {
            waves.remove(&key);
        }
        Ok(plan)
    }

    /// Publish one unit of liveness for `rank`.
    ///
    /// The plan board treats a missing report as a dead rank only after this
    /// epoch has been still for the world's stall bound. Serving calls it at
    /// every admission, prefill launch and decode step, so a legitimate long
    /// prefill (164k tokens is tens of seconds of ladder work) keeps the
    /// boundary waiting; a rank that stops publishing is the case the bound
    /// exists to catch.
    pub(crate) fn progress(&self, rank: usize) {
        self.progress.note(rank);
    }

    /// This rank's published progress epoch. Tests use it to pin that the
    /// serving admission/prefill seams actually call [`Self::progress`].
    #[cfg(test)]
    pub(crate) fn progress_epoch(&self, rank: usize) -> u64 {
        self.progress.epoch(rank)
    }

    /// The plan round a stuck world is waiting on, for SIM4's hang watchdog.
    /// `None` when no round is installed.
    #[cfg(test)]
    pub(crate) fn plan_pending(&self) -> Option<(u64, Vec<usize>)> {
        self.step_plan.pending_round()
    }

    /// Publish this rank's context and wait until every rank published one.
    /// Returns the complete rank-to-context table, indexed by rank.
    pub(crate) fn register_context(&self, rank: usize, context: u64) -> anyhow::Result<Vec<u64>> {
        let degree = self.degree();
        if rank >= degree {
            anyhow::bail!("rank {rank} is outside the {degree}-rank world");
        }
        if let Some(reason) = self.abort_reason() {
            anyhow::bail!("the rank world aborted: {reason}");
        }
        let mut contexts = self
            .contexts
            .lock()
            .map_err(|_| anyhow::anyhow!("rank-world context mutex poisoned"))?;
        contexts[rank] = Some(context);
        self.contexts_cv.notify_all();
        let deadline = Instant::now() + BOOT_WAIT;
        while contexts.iter().any(Option::is_none) {
            let now = Instant::now();
            if now >= deadline {
                let missing: Vec<usize> = contexts
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.is_none())
                    .map(|(rank, _)| rank)
                    .collect();
                anyhow::bail!(
                    "rank {rank} waited {BOOT_WAIT:?} for peer contexts; still missing ranks \
                     {missing:?}"
                );
            }
            let (next, _) = self
                .contexts_cv
                .wait_timeout(contexts, deadline - now)
                .map_err(|_| anyhow::anyhow!("rank-world context mutex poisoned"))?;
            contexts = next;
            if let Some(reason) = self.abort_reason() {
                anyhow::bail!("the rank world aborted: {reason}");
            }
        }
        if let Some(reason) = self.abort_reason() {
            anyhow::bail!("the rank world aborted: {reason}");
        }
        Ok(contexts.iter().map(|c| c.unwrap_or(0)).collect())
    }

    /// Mark this rank's mapping complete and wait for every rank. The return is
    /// the boot evidence: all ranks mapped before any request may launch.
    pub(crate) fn commit(&self, rank: usize) -> anyhow::Result<()> {
        let degree = self.degree();
        if rank >= degree {
            anyhow::bail!("rank {rank} is outside the {degree}-rank world");
        }
        let mut state = self
            .commits
            .lock()
            .map_err(|_| anyhow::anyhow!("rank-world commit mutex poisoned"))?;
        if let Some(reason) = &state.aborted {
            anyhow::bail!("the rank world aborted: {reason}");
        }
        state.committed[rank] = true;
        self.commits_cv.notify_all();
        let deadline = Instant::now() + BOOT_WAIT;
        loop {
            if let Some(reason) = &state.aborted {
                anyhow::bail!("the rank world aborted: {reason}");
            }
            if state.committed.iter().all(|c| *c) {
                return Ok(());
            }
            let now = Instant::now();
            if now >= deadline {
                let pending: Vec<usize> = state
                    .committed
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| !**c)
                    .map(|(rank, _)| rank)
                    .collect();
                anyhow::bail!(
                    "rank {rank} waited {BOOT_WAIT:?} for peers to commit; still pending \
                     {pending:?}"
                );
            }
            let (next, _) = self
                .commits_cv
                .wait_timeout(state, deadline - now)
                .map_err(|_| anyhow::anyhow!("rank-world commit mutex poisoned"))?;
            state = next;
        }
    }

    /// Publish this rank's mapped KV and state extents and return the world's
    /// minimum. Four ranks that each mapped 14 GiB share 14 GiB of request
    /// window, not 56: a request is backed on every rank, so the smallest rank
    /// bounds it. Every rank waits for all four before any of them serves.
    pub(crate) fn report_capacity(
        &self,
        rank: usize,
        kv_bytes: u64,
        kv_pages: u64,
        state_bytes: u64,
    ) -> anyhow::Result<ember_core::rank::WorldCapacity> {
        let degree = self.degree();
        if rank >= degree {
            anyhow::bail!("rank {rank} is outside the {degree}-rank world");
        }
        let mut capacities = self
            .capacities
            .lock()
            .map_err(|_| anyhow::anyhow!("rank-world capacity mutex poisoned"))?;
        capacities[rank] = Some((kv_bytes, kv_pages, state_bytes));
        self.capacities_cv.notify_all();
        let deadline = Instant::now() + BOOT_WAIT;
        while capacities.iter().any(Option::is_none) {
            let now = Instant::now();
            if now >= deadline {
                let missing: Vec<usize> = capacities
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.is_none())
                    .map(|(rank, _)| rank)
                    .collect();
                anyhow::bail!(
                    "rank {rank} waited {BOOT_WAIT:?} for peer capacities; missing {missing:?}"
                );
            }
            let (next, _) = self
                .capacities_cv
                .wait_timeout(capacities, deadline - now)
                .map_err(|_| anyhow::anyhow!("rank-world capacity mutex poisoned"))?;
            capacities = next;
            if let Some(reason) = self.abort_reason() {
                anyhow::bail!("the rank world aborted: {reason}");
            }
        }
        if let Some(reason) = self.abort_reason() {
            anyhow::bail!("the rank world aborted: {reason}");
        }
        let caps: Vec<ember_core::rank::RankCapacity> = capacities
            .iter()
            .enumerate()
            .map(|(rank, value)| {
                let (kv, pages, state) = value.unwrap_or((0, 0, 0));
                ember_core::rank::RankCapacity {
                    rank,
                    kv_bytes: kv,
                    kv_pages: pages,
                    state_bytes: state,
                }
            })
            .collect();
        ember_core::rank::WorldCapacity::min_over(&caps).map_err(|error| anyhow::anyhow!("{error}"))
    }

    /// Publish this rank's peer-visible buffer and wait for every rank.
    ///
    /// `None` is a valid publication: the rank could not map the buffer, so
    /// every caller must fall back to the package path instead of waiting for
    /// memory that will never appear. The size is the buffer's **logical
    /// capacity**, not its rounded mapping: the gather's rendezvous counters
    /// and verify word are addressed at `va + capacity`, so peers that
    /// computed different capacities must not use each other's buffers. The
    /// return is `Some` only when every rank published the same capacity.
    pub(crate) fn publish_peer_buffer(
        &self,
        rank: usize,
        buffer: Option<(u64, u64)>,
    ) -> anyhow::Result<Option<Vec<(u64, u64)>>> {
        self.peer_buffers.publish(rank, buffer, self)
    }

    /// Publish this rank's draft gathered region and wait for every rank.
    ///
    /// Same rendezvous contract as [`Self::publish_peer_buffer`], but a
    /// separate table: the target region publishes first, and its addresses
    /// must never be read as the draft region's (or the reverse). `None` makes
    /// every rank keep the draft site on the package gather; the target site
    /// is unaffected.
    pub(crate) fn publish_gather_draft_buffer(
        &self,
        rank: usize,
        buffer: Option<(u64, u64)>,
    ) -> anyhow::Result<Option<Vec<(u64, u64)>>> {
        self.gather_draft_buffers.publish(rank, buffer, self)
    }

    /// Publish this rank's departure-fence counter and wait for every rank.
    ///
    /// Same rendezvous contract as [`Self::publish_peer_buffer`], but a
    /// separate table: the fence has no fallback, and its addresses must never
    /// be read as the gather table's (or the reverse).
    pub(crate) fn publish_fence_buffer(
        &self,
        rank: usize,
        buffer: Option<(u64, u64)>,
    ) -> anyhow::Result<Option<Vec<(u64, u64)>>> {
        self.fence_buffers.publish(rank, buffer, self)
    }

    pub(crate) fn abort(&self, rank: usize, reason: impl Into<String>) {
        let reason = reason.into();
        if let Ok(mut state) = self.commits.lock() {
            if state.aborted.is_none() {
                state.aborted = Some(format!("rank {rank}: {reason}"));
            }
            self.commits_cv.notify_all();
        }
        self.gate.abort(format!("rank {rank}: {reason}"));
        // A rank that fails while its peers wait for a step plan releases them
        // typed there too; a plan board timeout would otherwise be the only
        // exit.
        self.step_plan.abort(format!("rank {rank}: {reason}"));
        // The continuous-admission waiters have their own condvar; a rank
        // failure must wake them with the same cause instead of letting a
        // boundary block until its deadline.
        self.admission.abort(format!("rank {rank}: {reason}"));
        // Wake every other boot barrier, not only graph launches: a rank that
        // fails while a peer waits for contexts, commits or capacities must
        // produce an error there, not a timeout.
        if let Ok(_guard) = self.contexts.lock() {
            self.contexts_cv.notify_all();
        }
        if let Ok(_guard) = self.capacities.lock() {
            self.capacities_cv.notify_all();
        }
        if let Ok(_guard) = self.peer_buffers.buffers.lock() {
            self.peer_buffers.cv.notify_all();
        }
        if let Ok(_guard) = self.gather_draft_buffers.buffers.lock() {
            self.gather_draft_buffers.cv.notify_all();
        }
        if let Ok(_guard) = self.fence_buffers.buffers.lock() {
            self.fence_buffers.cv.notify_all();
        }
        // The pre-staging agreement board is a PlanBoard with its own waiters;
        // a rank that fails elsewhere must wake it with the same cause instead
        // of letting the step sit until the launch-gate deadline.
        self.stage_agreement.abort(format!("rank {rank}: {reason}"));
    }

    pub(crate) fn abort_reason(&self) -> Option<String> {
        self.commits
            .lock()
            .ok()
            .and_then(|state| state.aborted.clone())
    }
}

/// Install the process world. A second install is a refusal: two supervisors in
/// one process would share the barrier with different rank sets.
pub(crate) fn install(gpus: Vec<i32>, gate_timeout: Duration) -> anyhow::Result<Arc<RankWorld>> {
    let world = RankWorld::with_gate_timeout(gpus, gate_timeout)?;
    INSTALLED
        .set(Arc::clone(&world))
        .map_err(|_| anyhow::anyhow!("a same-process rank world is already installed"))?;
    Ok(world)
}

pub(crate) fn installed() -> Option<Arc<RankWorld>> {
    INSTALLED.get().cloned()
}

#[cfg(test)]
mod tests {
    use super::RankWorld;
    use ember_cuda::{BatchFingerprint, LaunchGateError, LaunchIdentity};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    /// Play one rank's gated entries of a wave in order, returning the first
    /// refusal.
    fn play(
        world: &Arc<RankWorld>,
        rank: usize,
        wave: u64,
        plan: &[(u64, &'static str)],
    ) -> anyhow::Result<()> {
        let gate = world.gate();
        let one_lane = BatchFingerprint::new(1, &[1]);
        for (entry, graph) in plan {
            gate.wait(rank, LaunchIdentity::new(wave, *entry, graph), one_lane)?;
        }
        Ok(())
    }

    /// The CPU reproduction of the two wedged boots.
    ///
    /// After `--session-cache on` the maintenance snapshot is a gated launch
    /// per lane per step, and whether a rank makes it depends on rank-local
    /// cache state (`cache_boundary`, the verified boundary, the row ring). The
    /// interleaving: all four ranks vote, prefill the first long request in two
    /// chunks, and decode one step; rank 2 then launches `snapshot1` where its
    /// peers launch the next `decode1`.
    ///
    /// With the old global arrival counter the four arrivals released that
    /// barrier — rank 2 launched a maintenance copy while its peers launched a
    /// decode collective that waits for rank 2 — and rank 2 then parked alone
    /// at the next barrier for 600 s. With the launch identity the same
    /// interleaving is a typed `IdentityMismatch` naming `snapshot1` and
    /// `decode1` within milliseconds, and the wave's abort reason carries it.
    #[test]
    fn a_skipped_maintenance_launch_fails_the_world_typed_instead_of_parking_it() {
        let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(30))
            .expect("a four-rank test world");
        let wave = 25;
        let peers: [(u64, &'static str); 6] = [
            (1, "vote"),
            (2, "prefill4096"),
            (3, "prefill4096"),
            (4, "decode1"),
            (5, "decode1"),
            (6, "decode1"),
        ];
        // Rank 2 makes one extra maintenance launch between its first and
        // second decode step.
        let divergent: [(u64, &'static str); 6] = [
            (1, "vote"),
            (2, "prefill4096"),
            (3, "prefill4096"),
            (4, "decode1"),
            (5, "snapshot1"),
            (6, "decode1"),
        ];
        let started = Instant::now();
        let mut threads = Vec::new();
        for rank in 0..4 {
            let world = Arc::clone(&world);
            let plan = if rank == 2 { divergent } else { peers };
            threads.push(std::thread::spawn(move || play(&world, rank, wave, &plan)));
        }
        let results: Vec<anyhow::Result<()>> = threads
            .into_iter()
            .map(|thread| thread.join().expect("a rank thread"))
            .collect();
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_secs(1),
            "a desync must fail typed at once, not park the world: {elapsed:?}"
        );
        let mut failure = String::new();
        for (rank, result) in results.into_iter().enumerate() {
            let error = result.expect_err("every rank of a desynchronised barrier fails");
            let typed = error
                .downcast::<LaunchGateError>()
                .expect("a gate failure is typed");
            assert!(
                matches!(typed, LaunchGateError::IdentityMismatch { .. }),
                "rank {rank}: {typed:?}"
            );
            let text = typed.to_string();
            assert!(text.contains("'snapshot1'"), "rank {rank}: {text}");
            assert!(text.contains("'decode1'"), "rank {rank}: {text}");
            if rank == 2 {
                failure = text;
            }
        }
        // The rank loop's exit cause: the wave names the gate failure, so the
        // `[ FAIL ] Rank.` line and the 502 the front publishes are typed.
        world.abort(2, format!("wave {wave} failed: {failure}"));
        let reason = world.abort_reason().expect("the world records the cause");
        assert!(reason.contains("wave 25 failed"), "{reason}");
        assert!(reason.contains("identity mismatch"), "{reason}");
        assert!(world.gate().is_aborted());
    }

    /// Requirement 2 of the launch-plan ticket at the world seam: one rank is
    /// given divergent local state per bullet and the four real rank
    /// threads still execute exactly the same planned launches, through the
    /// real launch gate, and the request's lanes finish.
    ///
    /// Divergences: rank 2 cannot take the step-2 checkpoint (a refused
    /// snapshot), rank 2's measured table is slower, rank 3 backs 18 fewer
    /// pages, and every rank retires the lanes at step 4 (a client event one
    /// step later is the same shape: the plan retires on all).
    #[test]
    fn one_plan_per_step_runs_the_same_launches_on_every_rank() {
        use crate::launch_plan::{CoverGroup, LaneReport, StepReport};
        use crate::mtp_serve::DenseFallbackPolicy;
        use ember_cuda::{BatchFingerprint, LaunchIdentity};
        use std::collections::BTreeMap;
        use std::sync::Mutex;

        let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(10))
            .expect("a four-rank test world");
        let sequences = Arc::new(Mutex::new(vec![Vec::new(); 4]));
        let retired = Arc::new(Mutex::new(vec![0usize; 4]));
        let mut threads = Vec::new();
        for rank in 0..4usize {
            let world = Arc::clone(&world);
            let sequences = Arc::clone(&sequences);
            let retired = Arc::clone(&retired);
            threads.push(std::thread::spawn(move || {
                let gate = world.gate();
                let mut ordinal = 0u64;
                let mut launched = Vec::new();
                let mut retired_here = 0usize;
                for step in 0..6u64 {
                    let done = step >= 4;
                    let mut lanes = BTreeMap::new();
                    for slot in 0..2i64 {
                        lanes.insert(
                            slot,
                            LaneReport {
                                live: !done,
                                retire: done,
                                lost: false,
                                pool_exhausted: false,
                                prefix_len: 0,
                                prefetch: false,
                                arm: None,
                            },
                        );
                    }
                    let mut report = StepReport {
                        generation: 9,
                        step,
                        lanes,
                        ..StepReport::default()
                    };
                    if !done {
                        report.cover = vec![CoverGroup {
                            slots: vec![0, 1],
                            width: 2,
                        }];
                    }
                    report.backing_pages = Some(if rank == 3 { 94_045 } else { 94_063 });
                    report.costs = Some(if rank == 2 {
                        DenseFallbackPolicy::seeded(1, 9_000, 2, 5_000)
                    } else {
                        DenseFallbackPolicy::seeded(1, 6_000, 2, 7_000)
                    });
                    let plan = world
                        .plan_step(rank, step + 1, report)
                        .expect("every rank receives the world plan");
                    for launch in plan.launches(|_| Some("decode2".to_string())) {
                        gate.wait(
                            rank,
                            LaunchIdentity::new(plan.generation, ordinal, &launch.graph),
                            BatchFingerprint::new_with_slots(
                                launch.slots.len(),
                                &[launch.slots.len()],
                                &launch.slots,
                            ),
                        )
                        .expect("every rank executes the same planned launch");
                        ordinal += 1;
                        launched.push((launch.kind, launch.graph, launch.slots));
                    }
                    retired_here += plan.retire.len();
                }
                sequences.lock().unwrap()[rank] = launched;
                retired.lock().unwrap()[rank] = retired_here;
            }));
        }
        for thread in threads {
            thread.join().expect("a rank thread");
        }
        assert!(
            !world.gate().is_aborted(),
            "the identity check must not fire"
        );
        let sequences = sequences.lock().unwrap();
        for rank in 1..4 {
            assert_eq!(sequences[rank], sequences[0], "rank {rank}");
        }
        // Steps 0-3 launch one decode each; steps 4-5 retire both lanes and
        // launch nothing. A checkpoint is not a planned launch.
        assert_eq!(sequences[0].len(), 4);
        assert_eq!(*retired.lock().unwrap(), vec![4, 4, 4, 4]);
        assert_eq!(world.abort_reason(), None);
    }

    /// The wave-admission decision travels in the step-0 plan and is still one
    /// decision for every rank: one rank's missing hit makes the request a miss
    /// on all four; four equal hits restore the same span on all four.
    #[test]
    fn one_step_plan_decides_every_ranks_restore() {
        use crate::launch_plan::{AdmissionReport, LaneKey, LaneReport, StepReport};
        use std::collections::BTreeMap;
        use std::sync::Mutex;

        let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(10))
            .expect("a four-rank test world");
        let decisions = Arc::new(Mutex::new(Vec::new()));
        for round in 0..2u64 {
            let mut threads = Vec::new();
            for rank in 0..4usize {
                let world = Arc::clone(&world);
                let decisions = Arc::clone(&decisions);
                threads.push(std::thread::spawn(move || {
                    let key = LaneKey::new(7, 0);
                    let hit = if round == 0 && rank == 1 {
                        None
                    } else {
                        Some(4096)
                    };
                    let report = StepReport {
                        generation: 7,
                        step: 0,
                        lanes: BTreeMap::from([(0, LaneReport::live(0, 0))]),
                        admission: AdmissionReport {
                            hits: BTreeMap::from([(key, hit)]),
                            ..AdmissionReport::default()
                        },
                        ..StepReport::default()
                    };
                    let plan = world
                        .plan_step(rank, round + 1, report)
                        .expect("a step plan");
                    decisions
                        .lock()
                        .unwrap()
                        .push((round, rank, plan.admission.restore(key)));
                }));
            }
            for thread in threads {
                thread.join().expect("a rank thread");
            }
        }
        let decisions = decisions.lock().unwrap();
        let first: Vec<_> = decisions.iter().filter(|(round, ..)| *round == 0).collect();
        let second: Vec<_> = decisions.iter().filter(|(round, ..)| *round == 1).collect();
        assert!(first.iter().all(|(_, _, restore)| *restore == Some(None)));
        assert!(second
            .iter()
            .all(|(_, _, restore)| *restore == Some(Some(4096))));
    }

    /// A restore row that only rank 2 reads as bad is retired on every rank by
    /// the same step plan that carries the refusal: no rank stages the suffix,
    /// and the siblings keep their own steps.
    #[test]
    fn a_refused_restore_on_rank_two_retires_the_lane_on_every_rank() {
        use crate::launch_plan::{LaneReport, RetireReason, StepReport};
        use std::collections::BTreeMap;
        use std::sync::Mutex;

        let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(10))
            .expect("a four-rank test world");
        let decisions = Arc::new(Mutex::new(Vec::new()));
        let rank_threads = |round: u64, decisions: Arc<Mutex<Vec<_>>>| {
            let mut threads = Vec::new();
            for rank in 0..4usize {
                let world = Arc::clone(&world);
                let decisions = Arc::clone(&decisions);
                threads.push(std::thread::spawn(move || {
                    let mut lanes = BTreeMap::new();
                    for slot in 0..2i64 {
                        lanes.insert(slot, LaneReport::live(slot, 4096));
                    }
                    let report = StepReport {
                        generation: 9,
                        step: round,
                        lanes,
                        restore_refused: if round == 1 && rank == 2 {
                            [1].into_iter().collect()
                        } else {
                            Default::default()
                        },
                        ..StepReport::default()
                    };
                    let plan = world
                        .plan_step(rank, 50 + round, report)
                        .expect("a step plan");
                    decisions.lock().unwrap().push((
                        round,
                        rank,
                        plan.retire.get(&1).copied(),
                        plan.lanes.clone(),
                    ));
                }));
            }
            for thread in threads {
                thread.join().expect("a rank thread");
            }
        };
        rank_threads(0, Arc::clone(&decisions));
        rank_threads(1, Arc::clone(&decisions));
        let decisions = decisions.lock().unwrap();
        let first: Vec<_> = decisions.iter().filter(|(round, ..)| *round == 0).collect();
        let second: Vec<_> = decisions.iter().filter(|(round, ..)| *round == 1).collect();
        assert!(
            first
                .iter()
                .all(|(_, _, retire, lanes)| retire.is_none() && lanes.len() == 2),
            "the first step keeps every lane"
        );
        assert_eq!(second.len(), 4);
        for (_, rank, retire, lanes) in second {
            assert_eq!(
                *retire,
                Some(RetireReason::RestoreRefused),
                "rank {rank} must retire the refused lane"
            );
            assert_eq!(*lanes, vec![0], "rank {rank} launches only the sibling");
        }
    }

    #[test]
    fn a_world_accepts_one_device_but_never_a_duplicate() {
        // A one-device world is the single-5090 continuous-admission front;
        // duplicate ordinals remain a boot error.
        assert!(RankWorld::new(vec![0]).is_ok());
        assert!(RankWorld::new(vec![0, 0]).is_err());
        assert!(RankWorld::new(vec![0, 1]).is_ok());
    }

    #[test]
    fn contexts_are_published_once_and_all_ranks_must_arrive() {
        let world = RankWorld::new(vec![0, 1]).unwrap();
        // Rank 0 waits; a second thread publishes rank 1 and both return the
        // complete table.
        let peer = {
            let world = std::sync::Arc::clone(&world);
            std::thread::spawn(move || world.register_context(1, 0xfeed).unwrap())
        };
        std::thread::sleep(std::time::Duration::from_millis(20));
        let table = world.register_context(0, 0xbeef).unwrap();
        assert_eq!(table, vec![0xbeef, 0xfeed]);
        assert_eq!(peer.join().unwrap(), table);
    }

    #[test]
    fn a_commit_waits_for_every_rank() {
        let world = RankWorld::new(vec![0, 1]).unwrap();
        let peer = {
            let world = std::sync::Arc::clone(&world);
            std::thread::spawn(move || world.commit(1).unwrap())
        };
        std::thread::sleep(std::time::Duration::from_millis(20));
        world.commit(0).unwrap();
        peer.join().unwrap();
    }

    #[test]
    fn an_abort_wakes_context_and_commit_waiters() {
        let world = RankWorld::new(vec![0, 1]).unwrap();
        let waiter = {
            let world = std::sync::Arc::clone(&world);
            std::thread::spawn(move || world.commit(0).unwrap_err().to_string())
        };
        std::thread::sleep(std::time::Duration::from_millis(20));
        world.abort(1, "CUDA_ERROR_ILLEGAL_ADDRESS");
        let error = waiter.join().unwrap();
        assert!(error.contains("rank 1"), "{error}");
        assert!(world.abort_reason().unwrap().contains("rank 1"));
    }

    /// A plan round is keyed by its ordinal only. Reports from two waves must
    /// not take one round: the plan would copy the leader's generation and
    /// apply wave N's lane decision to wave N+1's cohort. The round fails
    /// typed and aborts the world instead (the wave-exit park and the
    /// plan-key skew are the silent-retirement class.
    #[test]
    fn a_plan_round_refuses_reports_from_two_waves() {
        let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("a four-rank world");
        let waves = [12u64, 12, 13, 13];
        let results: Arc<std::sync::Mutex<Vec<(usize, Result<u64, String>)>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        std::thread::scope(|scope| {
            for (rank, generation) in waves.into_iter().enumerate() {
                let world = Arc::clone(&world);
                let results = Arc::clone(&results);
                scope.spawn(move || {
                    let report = crate::launch_plan::StepReport {
                        generation,
                        step: 0,
                        ..crate::launch_plan::StepReport::default()
                    };
                    let result = world
                        .plan_step(rank, 7, report)
                        .map(|plan| plan.generation)
                        .map_err(|error| error.to_string());
                    results.lock().unwrap().push((rank, result));
                });
            }
        });
        let results = results.lock().unwrap();
        assert!(
            results.iter().all(|(_, result)| result.is_err()),
            "a mixed-wave plan round must not hand out a plan: {results:?}"
        );
        let reason = world.abort_reason().expect("the world aborts");
        assert!(reason.contains("pairs wave"), "{reason}");
    }

    /// A rank that fails while a peer is between the previous boot barrier and
    /// this publication must not leave that peer asleep for the 30-minute boot
    /// deadline. The abort is checked before the wait, not only after a wake.
    #[test]
    fn a_publish_after_an_abort_does_not_wait_for_the_boot_deadline() {
        let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(10))
            .expect("a four-rank test world");
        world.abort(0, "fence allocation failed");
        let error = world
            .publish_fence_buffer(1, Some((0x1000, 64)))
            .expect_err("a publication after an abort must refuse");
        assert!(error.to_string().contains("aborted"), "{error}");
    }

    /// The gather's target region, its draft region and the departure fence
    /// publish three different peer-mapped buffers through the same boot
    /// rendezvous. They must be separate tables: the target publishes first
    /// in the default mode, and a second publication into its table would
    /// return immediately with the target's VAs as the draft's or fence's
    /// (or the reverse). Each rank's own slot is checked too.
    #[test]
    fn the_gather_draft_and_fence_tables_do_not_alias() {
        let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(10))
            .expect("a four-rank test world");
        let gather_size = 4096u64;
        let draft_size = 2 * 1024 * 1024u64;
        let fence_size = 2 * 1024 * 1024u64;
        let gather_va = |rank: usize| 0x1_0000 + rank as u64 * 0x1000;
        let draft_va = |rank: usize| 0x4_0000 + rank as u64 * 0x1000;
        let fence_va = |rank: usize| 0x8_0000 + rank as u64 * 0x1000;
        std::thread::scope(|scope| {
            for rank in 0..4usize {
                let world = Arc::clone(&world);
                scope.spawn(move || {
                    let gather = world
                        .publish_peer_buffer(rank, Some((gather_va(rank), gather_size)))
                        .expect("gather publication")
                        .expect("every gather slot is mapped");
                    let draft = world
                        .publish_gather_draft_buffer(rank, Some((draft_va(rank), draft_size)))
                        .expect("draft publication")
                        .expect("every draft slot is mapped");
                    let fence = world
                        .publish_fence_buffer(rank, Some((fence_va(rank), fence_size)))
                        .expect("fence publication")
                        .expect("every fence slot is mapped");
                    assert_eq!(gather.len(), 4);
                    assert_eq!(draft.len(), 4);
                    assert_eq!(fence.len(), 4);
                    for peer in 0..4usize {
                        assert_eq!(gather[peer], (gather_va(peer), gather_size));
                        assert_eq!(draft[peer], (draft_va(peer), draft_size));
                        assert_eq!(fence[peer], (fence_va(peer), fence_size));
                    }
                });
            }
        });
    }
}
