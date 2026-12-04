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
use crate::mtp_serve::SpecSampler;

mod batch_prep;
mod decode;
pub(crate) use self::batch_prep::{
    BatchPrepCache, BatchPrepTicket, SharedBatchPrep, SharedLaneReply,
};
pub(crate) use self::decode::{DegradeReason, DenseInputs, StageIntent, StageWork};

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

/// How many wave-scoped failure records a world keeps before it drops the
/// oldest id. A front forgets a record when its dispatch ends
/// ([`RankWorld::forget_wave`]), so the map is normally empty between waves;
/// the bound is a leak guard for a front that died between the rank write and
/// its own cleanup. Wave ids are monotonic and never reused, so dropping the
/// lowest id can never resurrect a stale failure.
const MAX_WAVE_FAILURES: usize = 64;

#[derive(Default)]
struct CommitState {
    committed: Vec<bool>,
    #[cfg(test)]
    entered_commit_wait: bool,
    aborted: Option<String>,
    /// The admitted wave the first abort belongs to, when the failure is one
    /// wave's. A rank death, a failed front or a watchdog abort has no wave;
    /// its reason text is the only witness of those.
    wave: Option<u64>,
    /// Wave-scoped failures that did not launch a lane the peers did not: the
    /// pre-launch gate/plan/admission refusals. A front reads this to answer
    /// only that wave instead of aborting the world on rank-local body text.
    /// First writer wins; [`CommitState::aborted`] dominates (a terminal abort
    /// clears the map and [`RankWorld::wave_failure`] then reports `None`).
    waves: std::collections::BTreeMap<u64, String>,
}

/// The identity of one MTP restore whose completion header every rank
/// validates before its suffix launches.
///
/// The wave, request slot and the rung's frame and submission sequence all
/// come from the launch, so two restores cannot alias each other and a late
/// rank cannot join another round.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct RestoreVoteKey {
    pub(crate) wave: u64,
    pub(crate) slot: i64,
    pub(crate) frame: usize,
    pub(crate) sequence: i64,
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
    plan_waves: Mutex<PlanWaveTable>,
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
    /// The boot self-test's one state, shared by every rank, the world front
    /// and its driver. `None` on a `--self-test off` boot. Scoped to this world
    /// (not a process static) so parallel tests cannot disarm each other.
    self_test: std::sync::OnceLock<Arc<crate::serve::self_test::SelfTest>>,
    /// The departure fence's counters, published before the commit barrier in
    /// the same way. A separate table is required: the gather publishes first,
    /// and a second publication into the gather's table would return a mixed
    /// table without waiting for the other ranks.
    fence_buffers: PeerTable,
    /// Compare dense inputs only if executable work differs or is unavailable.
    stage_agreement: Arc<decode::StageBoard>,
    /// One contiguous [`PlanBoard`](crate::launch_plan::PlanBoard) key per
    /// rank; the real wave/step/entry identity travels in the report.
    stage_keys: Vec<PaddedAtomicU64>,
    /// Mid-round two-phase split verification width agreement: rank 0 chooses
    /// `packed` from round `t`'s `proposal_confidence` and broadcasts the
    /// single `usize` to all peers before phase 2 (`packed-verify`) launches.
    split_verify: Arc<crate::launch_plan::PlanBoard<Option<usize>, usize>>,
    /// Per-rank monotonic key for [`Self::split_verify`].
    split_verify_keys: Vec<PaddedAtomicU64>,
    /// A test world's own drain, so a world-front drain test never drains
    /// the process-wide [`crate::serve::drain::GLOBAL`] other tests read.
    #[cfg(test)]
    test_drain: std::sync::OnceLock<&'static crate::serve::drain::Drain>,
    /// Each rank's cumulative device/wall rows (`serve::device_perf`). Rank 0
    /// folds every rank's row for a shape to the slowest, so `/metrics` reports
    /// the max-over-ranks device interval hyperflare reports, with the
    /// device-side wait kept in its own column. The last per-round sample of
    /// each rank travels beside its cumulative row so the minute census can
    /// print the same slowest-rank sample without reading cumulative rows as
    /// per-round values.
    perf: Vec<PaddedPerfSlot>,
    /// The leader's public-wire journal, observed by the world front. Weak on
    /// purpose: the transport holds the strong reference for one request, and
    /// the journal drains when the last live client record is dropped.
    request_journal: OnceLock<std::sync::Weak<crate::serve::journal::Journal>>,
    /// The boot's accepted bearer tokens, for the public front's body-record
    /// auth verdict. `None` means the keys were installed and the boot is open;
    /// an unset cell means this world cannot decide and the front fails closed
    /// (no prompt body is recorded).
    request_auth: OnceLock<Option<std::sync::Arc<crate::serve::api_keys::ApiKeys>>>,
    /// Shared prompt render/tokenization/block-chain cache across all ranks.
    prompt_tokens: Arc<Mutex<crate::prompt_token_cache::PromptTokenCache>>,
    /// Single-flight batch preparation cache shared across ranks.
    batch_prep: BatchPrepCache,
    /// Shared read-only Engram weight mappings and resident scale planes across
    /// ranks in this world (deduplicating identical full-table planes).
    engram_planes: Arc<ember_core::engram::SharedEngramPlanes>,
    /// Single-flight parsed package tokenizer + SHA-256 digest shared across
    /// all ranks at boot.
    boot_tokenizer_cache: SingleFlightCache<(), (Arc<ember_core::Tokenizer>, [u8; 32])>,
    /// Single-flight rank-0 speculative verifier classification keyed by
    /// `(namespace, graph_name)`.
    boot_spec_verifier_cache: SingleFlightCache<(String, String), SpecSampler>,
    /// Single-flight grammar consumer graph scan keyed by
    /// `(namespace, mask_va, grammar_catalog_indices)`.
    boot_grammar_scan_cache: SingleFlightCache<(String, u64, Vec<usize>), (bool, Option<String>)>,
    /// Single-flight compiled `GrammarEngine` keyed by `(mask_words, eos_ids)`.
    boot_grammar_engine_cache:
        SingleFlightCache<(usize, Vec<u32>), ember_core::grammar::GrammarEngine>,
}

enum SingleFlightSlot<V> {
    Loading,
    Ready(V),
}

/// Lock-free-during-work single-flight cache for immutable boot artifacts
/// shared across all ranks in a same-process world. Errors and panics remove
/// the in-flight marker so peers wake cleanly and failures are never cached.
struct SingleFlightCache<K, V> {
    entries: Mutex<std::collections::HashMap<K, SingleFlightSlot<V>>>,
    cv: Condvar,
}

impl<K, V> Default for SingleFlightCache<K, V> {
    fn default() -> Self {
        Self {
            entries: Mutex::new(std::collections::HashMap::new()),
            cv: Condvar::new(),
        }
    }
}

impl<K, V> SingleFlightCache<K, V>
where
    K: Eq + std::hash::Hash + Clone,
    V: Clone,
{
    fn get_or_try_init<E>(
        &self,
        key: K,
        init: impl FnOnce() -> std::result::Result<V, E>,
    ) -> std::result::Result<V, E> {
        let mut guard = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            match guard.get(&key) {
                Some(SingleFlightSlot::Ready(value)) => return Ok(value.clone()),
                Some(SingleFlightSlot::Loading) => {
                    guard = self
                        .cv
                        .wait(guard)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                None => {
                    guard.insert(key.clone(), SingleFlightSlot::Loading);
                    drop(guard);
                    break;
                }
            }
        }

        struct LoadingGuard<'a, K: Eq + std::hash::Hash, V> {
            cache: &'a SingleFlightCache<K, V>,
            key: Option<K>,
        }
        impl<K: Eq + std::hash::Hash, V> Drop for LoadingGuard<'_, K, V> {
            fn drop(&mut self) {
                if let Some(key) = self.key.take() {
                    let mut guard = self
                        .cache
                        .entries
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if matches!(guard.get(&key), Some(SingleFlightSlot::Loading)) {
                        guard.remove(&key);
                    }
                    self.cache.cv.notify_all();
                }
            }
        }

        let mut cleanup = LoadingGuard {
            cache: self,
            key: Some(key.clone()),
        };
        let value = init()?;
        let mut guard = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(key, SingleFlightSlot::Ready(value.clone()));
        cleanup.key = None;
        self.cv.notify_all();
        Ok(value)
    }
}

/// Cache-line-padded atomic counter so per-rank decode-stage sequence numbers
/// never false-share across worker cores.
#[repr(align(64))]
struct PaddedAtomicU64(AtomicU64);

/// One rank's cumulative device/wall rows plus its latest per-round delta.
#[derive(Default)]
struct RankPerfSlot {
    rows: Vec<crate::serve::PerfRow>,
    sample: Option<crate::serve::PerfRow>,
}

/// Cache-line-padded per-rank lock so converging TP ranks never contend when
/// publishing round timings.
#[repr(align(64))]
struct PaddedPerfSlot(Mutex<RankPerfSlot>);

/// Inline zero-allocation tracker for active `(plan_key, generation)` rounds.
/// Each entry records the opening generation and a bitmask of distinct ranks
/// that have checked in; once all `degree` ranks match, the last arriver
/// retires the entry in the same lock acquisition, halving mutex traffic per
/// `plan_step` and removing `BTreeMap` node allocations.
///
/// If >16 incomplete rounds ever pile up (e.g. repeated `PlanTimeout`s) or a
/// world ever exceeds 64 ranks, entries spill to `overflow` so a late rank can
/// never bypass generation-mismatch detection.
#[derive(Default)]
struct PlanWaveTable {
    entries: [(u64, u64, u64); 16],
    len: usize,
    overflow: std::collections::BTreeMap<u64, u64>,
}

impl PlanWaveTable {
    /// Record `rank`'s arrival for `(key, generation)`. Returns `Err(opened)`
    /// when another rank opened `key` under a different generation.
    fn check_in(
        &mut self,
        rank: usize,
        degree: usize,
        key: u64,
        generation: u64,
    ) -> Result<(), u64> {
        if !self.overflow.is_empty() {
            if let Some(&opened) = self.overflow.get(&key) {
                return if opened == generation {
                    Ok(())
                } else {
                    Err(opened)
                };
            }
        }
        if degree > u64::BITS as usize || rank >= u64::BITS as usize {
            let opened = *self.overflow.entry(key).or_insert(generation);
            return if opened == generation {
                Ok(())
            } else {
                Err(opened)
            };
        }
        let bit = 1u64 << rank;
        for idx in 0..self.len {
            let (entry_key, opened, seen_mask) = self.entries[idx];
            if entry_key == key {
                if opened != generation {
                    return Err(opened);
                }
                let updated = seen_mask | bit;
                if updated.count_ones() as usize >= degree {
                    self.len -= 1;
                    self.entries[idx] = self.entries[self.len];
                } else {
                    self.entries[idx].2 = updated;
                }
                return Ok(());
            }
        }
        if degree <= 1 {
            return Ok(());
        }
        if self.len == self.entries.len() {
            // Spill the oldest unretired entry to `overflow` rather than
            // dropping it so a very late rank still trips generation mismatch.
            let (old_key, old_gen, _) = self.entries[0];
            self.overflow.insert(old_key, old_gen);
            self.entries.copy_within(1.., 0);
            self.len -= 1;
        }
        self.entries[self.len] = (key, generation, bit);
        self.len += 1;
        Ok(())
    }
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
            gate: LaunchGate::with_copy_policy(
                degree,
                gate_timeout,
                crate::serve::stall::SERVING_STREAM_BOUND,
                Some(|cause| {
                    crate::serve::shutdown::request_fault(cause);
                }),
            ),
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
            stage_keys: (0..degree)
                .map(|_| PaddedAtomicU64(AtomicU64::new(0)))
                .collect(),
            split_verify: crate::launch_plan::PlanBoard::with_progress(
                degree,
                gate_timeout,
                decide_split_verify,
                Some(Arc::clone(&progress)),
            ),
            split_verify_keys: (0..degree)
                .map(|_| PaddedAtomicU64(AtomicU64::new(0)))
                .collect(),
            progress,
            plan_waves: Mutex::new(PlanWaveTable::default()),
            contexts: Mutex::new(vec![None; degree]),
            contexts_cv: Condvar::new(),
            commits: Mutex::new(CommitState {
                committed: vec![false; degree],
                #[cfg(test)]
                entered_commit_wait: false,
                aborted: None,
                wave: None,
                waves: std::collections::BTreeMap::new(),
            }),
            commits_cv: Condvar::new(),
            capacities: Mutex::new(vec![None; degree]),
            capacities_cv: Condvar::new(),
            peer_buffers: PeerTable::new(degree, "peer-buffer"),
            gather_draft_buffers: PeerTable::new(degree, "gather-draft-buffer"),
            fence_buffers: PeerTable::new(degree, "fence-counter"),
            perf: (0..degree)
                .map(|_| PaddedPerfSlot(Mutex::new(RankPerfSlot::default())))
                .collect(),
            prompt_tokens: Arc::new(Mutex::new(Default::default())),
            batch_prep: BatchPrepCache::default(),
            engram_planes: Arc::new(ember_core::engram::SharedEngramPlanes::default()),
            boot_tokenizer_cache: SingleFlightCache::default(),
            boot_spec_verifier_cache: SingleFlightCache::default(),
            boot_grammar_scan_cache: SingleFlightCache::default(),
            boot_grammar_engine_cache: SingleFlightCache::default(),
            self_test: std::sync::OnceLock::new(),
            request_journal: std::sync::OnceLock::new(),
            request_auth: std::sync::OnceLock::new(),
            #[cfg(test)]
            test_drain: std::sync::OnceLock::new(),
        }))
    }

    /// Install this boot's self-test state. First call wins; a world without
    /// one is a `--self-test off` world.
    pub(crate) fn install_self_test(&self, state: Arc<crate::serve::self_test::SelfTest>) {
        let _ = self.self_test.set(state);
    }

    /// This boot's self-test state, if it was armed.
    pub(crate) fn self_test(&self) -> Option<&Arc<crate::serve::self_test::SelfTest>> {
        self.self_test.get()
    }

    /// Install the leader's public-wire journal. The world keeps a weak
    /// reference: the front upgrades it for one request's lifetime, and the
    /// writer drains when that last transport record is dropped. First call
    /// wins, as with every other world-local singleton.
    pub(crate) fn install_request_journal(
        &self,
        journal: std::sync::Arc<crate::serve::journal::Journal>,
    ) {
        let _ = self
            .request_journal
            .set(std::sync::Arc::downgrade(&journal));
    }

    /// The leader's journal, if this boot still owns a live one.
    pub(crate) fn request_journal(&self) -> Option<std::sync::Arc<crate::serve::journal::Journal>> {
        self.request_journal.get()?.upgrade()
    }

    /// Install the boot's auth verdict input. `Some(keys)` checks a presented
    /// token; `None` is an open boot and admits every request. First call wins.
    pub(crate) fn install_request_auth(
        &self,
        keys: Option<std::sync::Arc<crate::serve::api_keys::ApiKeys>>,
    ) {
        let _ = self.request_auth.set(keys);
    }

    /// `None` when the boot never installed the keys: no prompt body may be
    /// recorded from the public wire in that state.
    pub(crate) fn request_auth(
        &self,
    ) -> Option<Option<std::sync::Arc<crate::serve::api_keys::ApiKeys>>> {
        self.request_auth.get().cloned()
    }

    /// The drain this world's front gates on (`serve/drain.rs`).
    pub(crate) fn drain(&self) -> &'static crate::serve::drain::Drain {
        #[cfg(test)]
        if let Some(drain) = self.test_drain.get() {
            return drain;
        }
        &crate::serve::drain::GLOBAL
    }

    /// Give a test world its own drain. First call wins.
    #[cfg(test)]
    pub(crate) fn use_drain(&self, drain: &'static crate::serve::drain::Drain) {
        let _ = self.test_drain.set(drain);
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

    pub(crate) fn gate_ref(&self) -> &Arc<LaunchGate> {
        &self.gate
    }

    pub(crate) fn prompt_tokens(&self) -> Arc<Mutex<crate::prompt_token_cache::PromptTokenCache>> {
        Arc::clone(&self.prompt_tokens)
    }

    pub(crate) fn batch_prep(&self) -> &BatchPrepCache {
        &self.batch_prep
    }

    pub(crate) fn engram_planes(&self) -> &Arc<ember_core::engram::SharedEngramPlanes> {
        &self.engram_planes
    }

    /// Parse and hash the package tokenizer once per world, sharing the
    /// immutable `(Arc<Tokenizer>, [u8; 32])` across all ranks.
    pub(crate) fn boot_tokenizer<E>(
        &self,
        load: impl FnOnce() -> std::result::Result<(Arc<ember_core::Tokenizer>, [u8; 32]), E>,
    ) -> std::result::Result<(Arc<ember_core::Tokenizer>, [u8; 32]), E> {
        self.boot_tokenizer_cache.get_or_try_init((), load)
    }

    /// Classify the rank-0 speculative verifier once per `(namespace, graph_name)`.
    pub(crate) fn boot_spec_verifier<E>(
        &self,
        namespace: &str,
        graph_name: &str,
        check: impl FnOnce() -> std::result::Result<SpecSampler, E>,
    ) -> std::result::Result<SpecSampler, E> {
        self.boot_spec_verifier_cache
            .get_or_try_init((namespace.to_string(), graph_name.to_string()), check)
    }

    /// Run the sampling-graph grammar consumer scan once per distinct
    /// `(namespace, mask_va, grammar_catalog_indices)`.
    pub(crate) fn boot_grammar_consumer_scan<E>(
        &self,
        namespace: &str,
        mask_va: u64,
        grammar_cat_indices: &[usize],
        scan: impl FnOnce() -> std::result::Result<(bool, Option<String>), E>,
    ) -> std::result::Result<(bool, Option<String>), E> {
        self.boot_grammar_scan_cache.get_or_try_init(
            (namespace.to_string(), mask_va, grammar_cat_indices.to_vec()),
            scan,
        )
    }

    /// Build the package `GrammarEngine` once per `(mask_words, eos_ids)`.
    pub(crate) fn boot_grammar_engine<E>(
        &self,
        mask_words: usize,
        eos_ids: &[u32],
        build: impl FnOnce() -> std::result::Result<ember_core::grammar::GrammarEngine, E>,
    ) -> std::result::Result<ember_core::grammar::GrammarEngine, E> {
        self.boot_grammar_engine_cache
            .get_or_try_init((mask_words, eos_ids.to_vec()), build)
    }

    /// Publish one rank's updated `(lanes, shape)` row. The row vector is
    /// sorted, so a steady round replaces one entry in place. The delta from
    /// the row it replaces is kept as the rank's latest per-round sample; a
    /// first publication is its own sample.
    pub(crate) fn publish_perf_row(&self, rank: usize, row: crate::serve::PerfRow) {
        let Some(slot) = self.perf.get(rank) else {
            return;
        };
        let mut guard = slot.0.lock().unwrap_or_else(|error| error.into_inner());
        let sample = match guard
            .rows
            .binary_search_by_key(&(row.lanes, row.shape), |seen| (seen.lanes, seen.shape))
        {
            Ok(index) => {
                let previous = guard.rows[index];
                guard.rows[index] = row;
                crate::serve::PerfRow {
                    lanes: row.lanes,
                    shape: row.shape,
                    rounds: row.rounds.saturating_sub(previous.rounds),
                    device_us: row.device_us.saturating_sub(previous.device_us),
                    wait_us: row.wait_us.saturating_sub(previous.wait_us),
                    wall_us: row.wall_us.saturating_sub(previous.wall_us),
                }
            }
            Err(index) => {
                guard.rows.insert(index, row);
                row
            }
        };
        guard.sample = Some(sample);
    }

    /// Every other rank's rows, for the leader's max-over-ranks fold.
    pub(crate) fn fold_perf(&self, rank: usize) -> Vec<crate::serve::PerfRow> {
        let mut rows = Vec::new();
        for (peer, slot) in self.perf.iter().enumerate() {
            if peer == rank {
                continue;
            }
            let guard = slot.0.lock().unwrap_or_else(|error| error.into_inner());
            rows.extend_from_slice(&guard.rows);
        }
        rows
    }

    /// The slowest rank's latest per-round sample for `(lanes, shape)`: the
    /// same rank [`Self::fold_perf`] selects for `/metrics`, but with the
    /// round's own delta rather than its cumulative row. `None` when no rank
    /// has published that key or the winner published no sample yet.
    pub(crate) fn fold_perf_sample(
        &self,
        lanes: usize,
        shape: crate::serve::Shape,
    ) -> Option<crate::serve::PerfRow> {
        let mut winner: Option<(u64, Option<crate::serve::PerfRow>)> = None;
        for slot in &self.perf {
            let guard = slot.0.lock().unwrap_or_else(|error| error.into_inner());
            if let Ok(index) = guard
                .rows
                .binary_search_by_key(&(lanes, shape), |seen| (seen.lanes, seen.shape))
            {
                let busy = guard.rows[index].busy_us();
                if winner.is_none_or(|(best_busy, _)| busy > best_busy) {
                    winner = Some((busy, guard.sample));
                }
            }
        }
        let (_, sample) = winner?;
        sample.filter(|sample| sample.lanes == lanes && sample.shape == shape)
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
        let degree = self.degree();
        if degree > 1 {
            let generation = report.generation;
            let mismatch = {
                let mut waves = self
                    .plan_waves
                    .lock()
                    .map_err(|_| anyhow::anyhow!("rank-world plan-wave mutex poisoned"))?;
                waves.check_in(rank, degree, key, generation).err()
            };
            if let Some(opened) = mismatch {
                let reason = format!(
                    "plan round {key} pairs wave {generation} with wave {opened}; the ranks \
                     are not in the same wave"
                );
                self.abort(rank, &reason);
                anyhow::bail!(reason);
            }
        }
        self.step_plan.report(rank, key, report)
    }

    /// `rank`'s last step-plan rendezvous split, in microseconds: its
    /// submission to the last rank's arrival, and that arrival to the wake.
    /// `(0, 0)` before the first plan, which is what a single-rank boot reports.
    pub(crate) fn plan_wait_us(&self, rank: usize) -> (u64, u64) {
        self.step_plan.last_wait_us(rank)
    }

    /// `rank`'s last decode-stage agreement split, in microseconds, as
    /// [`Self::plan_wait_us`]. A degraded boundary runs two rounds; this is
    /// the second.
    pub(crate) fn stage_wait_us(&self, rank: usize) -> (u64, u64) {
        self.stage_agreement.last_wait_us(rank)
    }

    /// `rank`'s cumulative condvar parks on the step-plan board (also the
    /// wide window's board) and the stage agreement board, for the step
    /// profile's wait census.
    pub(crate) fn board_parks(&self, rank: usize) -> u64 {
        self.step_plan.parks(rank) + self.stage_agreement.parks(rank)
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

    #[cfg(test)]
    pub(crate) fn test_step_board(&self) -> &StepBoard {
        &self.step_plan
    }

    #[cfg(test)]
    pub(crate) fn expire_plan_deadline_at(&self, key: u64) {
        self.step_plan.expire_progress_deadline_at(key);
    }

    /// Hold this rank back until every peer has reported its next stage round.
    #[cfg(test)]
    pub(crate) fn wait_for_stage_peers(&self, rank: usize) {
        let key = self.stage_keys[rank]
            .0
            .load(std::sync::atomic::Ordering::Relaxed)
            + 1;
        self.stage_agreement
            .wait_for_arrivals(key, self.degree() - 1);
    }

    #[cfg(test)]
    pub(crate) fn set_stage_test_time(&self, now: std::time::Instant) {
        self.stage_agreement.set_test_time(now);
    }

    /// Whether the world's step board was failed closed. A wave-scoped launch
    /// failure must leave it un-aborted, so the next wave can take a new round.
    #[cfg(test)]
    pub(crate) fn plan_aborted(&self) -> bool {
        self.step_plan.is_aborted()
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
            #[cfg(test)]
            {
                state.entered_commit_wait = true;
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
        self.record_abort(rank, None, reason.into());
    }

    /// Record a world abort caused by an admitted wave, keeping the wave
    /// beside the reason.
    ///
    /// The text stays exactly what [`Self::abort`] writes (`rank N: wave W
    /// failed: …`), so every existing log reader and test keeps matching. The
    /// structured wave is what lets `/health` and the process's last line name
    /// `wave=W` without parsing the prose.
    pub(crate) fn abort_in_wave(&self, rank: usize, wave: u64, reason: impl Into<String>) {
        self.record_abort(rank, Some(wave), reason.into());
    }

    fn record_abort(&self, rank: usize, wave: Option<u64>, reason: String) {
        if let Ok(mut state) = self.commits.lock() {
            if state.aborted.is_none() {
                state.aborted = Some(format!("rank {rank}: {reason}"));
                state.wave = wave;
            }
            // A terminal abort dominates every wave-scoped record: a front
            // that reads after this must take the abort path, never a
            // wave-only 503. Clearing here also keeps the map bounded.
            state.waves.clear();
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
        self.split_verify.abort(format!("rank {rank}: {reason}"));
    }

    /// Broadcast rank 0's midpoint `packed-verify` token capacity to every
    /// rank in this world so all ranks launch the exact same phase-2 verify
    /// graph in lockstep.
    pub(crate) fn agree_split_verify(
        &self,
        rank: usize,
        leader_packed: Option<usize>,
    ) -> anyhow::Result<usize> {
        self.agree_split_verify_or_discard(rank, leader_packed)?
            .ok_or_else(|| {
                anyhow::anyhow!("split verify agreement received no leader selection from rank 0")
            })
    }

    /// Lockstep midpoint agreement for a queued two-phase split proposal:
    /// rank 0 reports `Some(packed)` (`packed > 0`) when open, followers
    /// report `None` when open, and any rank whose lane ended or lost coverage
    /// reports `Some(0)` to veto verification. Returns `Ok(None)` when any
    /// rank voted discard, otherwise `Ok(Some(packed))`.
    pub(crate) fn agree_split_verify_or_discard(
        &self,
        rank: usize,
        report: Option<usize>,
    ) -> anyhow::Result<Option<usize>> {
        let Some(counter) = self.split_verify_keys.get(rank) else {
            anyhow::bail!("rank {rank} is outside the {}-rank world", self.gpus.len());
        };
        let key = counter.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        let chosen = *self
            .split_verify
            .report(rank, key, report)
            .map_err(|error| anyhow::anyhow!("split verify agreement failed: {error}"))?;
        Ok((chosen > 0).then_some(chosen))
    }

    pub(crate) fn abort_reason(&self) -> Option<String> {
        self.commits
            .lock()
            .ok()
            .and_then(|state| state.aborted.clone())
    }

    /// The first abort's admitted wave, when the failure named one.
    ///
    /// `None` for a rank death, a failed front or a watchdog abort, and for
    /// every clean world. The `/health` failed window and the process's last
    /// line publish it beside the reason.
    pub(crate) fn abort_wave(&self) -> Option<u64> {
        self.commits.lock().ok().and_then(|state| state.wave)
    }

    /// Record that `wave` failed before it could launch a lane the peers did
    /// not launch.
    ///
    /// This is **not** a poison and never a terminal state: the gate, the plan
    /// boards, the admission board and [`Self::abort_reason`] are untouched,
    /// so every later wave runs normally. It only lets the world front turn a
    /// rank-local *body* difference on this one wave (two ranks refusing the
    /// same pre-launch cohort for different local reasons) into a typed
    /// retryable answer instead of failing the whole world.
    ///
    /// Only the writers that are detected at a shared lockstep point may call
    /// this: a [`PlanTimeout`](crate::launch_plan::PlanTimeout), a wave-scoped
    /// [`ember_cuda::LaunchGateError`], the vote-agreed cohort refusal and the
    /// vote-agreed pooled refusal. A failure after any lane may have launched
    /// is not symmetric and must stay an abort. The first writer wins; an
    /// aborted world ignores the call and reports only its abort.
    pub(crate) fn fail_wave(&self, wave: u64, reason: impl Into<String>) {
        if let Ok(mut state) = self.commits.lock() {
            if state.aborted.is_some() {
                return;
            }
            if !state.waves.contains_key(&wave) && state.waves.len() >= MAX_WAVE_FAILURES {
                if let Some(oldest) = state.waves.keys().next().copied() {
                    state.waves.remove(&oldest);
                }
            }
            state.waves.entry(wave).or_insert_with(|| reason.into());
        }
    }

    /// This wave's recorded failure, or `None`.
    ///
    /// `None` once the world aborted: an abort always wins, so a front that
    /// reaches this after a concurrent terminal failure takes the abort path.
    pub(crate) fn wave_failure(&self, wave: u64) -> Option<String> {
        let state = self.commits.lock().ok()?;
        if state.aborted.is_some() {
            return None;
        }
        state.waves.get(&wave).cloned()
    }

    /// Drop a retired wave's record. The front calls this when its dispatch
    /// that could read the record is over, so a long-lived serving process
    /// keeps the failure map empty between waves.
    pub(crate) fn forget_wave(&self, wave: u64) {
        if let Ok(mut state) = self.commits.lock() {
            state.waves.remove(&wave);
        }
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

pub(crate) fn installed_ref() -> Option<&'static Arc<RankWorld>> {
    INSTALLED.get()
}

/// Rank 0 is the authority for the midpoint split-verify capacity `P_t`;
/// followers report `None` and receive rank 0's chosen `usize`.
fn decide_split_verify(reports: &[Option<usize>]) -> usize {
    if reports.contains(&Some(0)) {
        return 0;
    }
    reports.first().copied().flatten().unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::{RankWorld, SpecSampler, MAX_WAVE_FAILURES};
    use ember_cuda::{BatchFingerprint, LaunchGateError, LaunchIdentity};
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::Duration;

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
    /// `decode1` at the divergent barrier, not a timeout. Both graphs sit at
    /// the same entry, so no rank launched it and every rank's ordinal is still
    /// aligned: the failure is wave-scoped, the world stays up and the next
    /// wave releases.
    #[test]
    fn a_skipped_maintenance_launch_fails_its_wave_typed_instead_of_parking_the_world() {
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
            assert!(typed.wave_scoped(), "rank {rank}: {typed:?}");
        }
        assert!(
            !world.gate().is_aborted(),
            "one failed wave is not a desync"
        );
        assert!(!world.gate().failure_open(), "every rank took the failure");
        assert_eq!(world.abort_reason(), None);
        let next: [(u64, &'static str); 1] = [(6, "vote")];
        let threads: Vec<_> = (0..4)
            .map(|rank| {
                let world = Arc::clone(&world);
                std::thread::spawn(move || play(&world, rank, wave + 1, &next))
            })
            .collect();
        for thread in threads {
            thread
                .join()
                .expect("a rank thread")
                .expect("the next wave releases");
        }
    }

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
                    let mut lanes = crate::launch_plan::SlotMap::new();
                    for slot in 0..2i64 {
                        lanes.insert(
                            slot,
                            LaneReport {
                                live: !done,
                                retire: done,
                                lost: false,
                                finished: false,
                                pool_exhausted: false,
                                prefix_len: 0,
                                prefetch: false,
                                arm: None,
                                cut_span: 0,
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
                        lanes: crate::launch_plan::SlotMap::from([(0, LaneReport::live(0, 0))]),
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
                    let mut lanes = crate::launch_plan::SlotMap::new();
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

    /// A `fail_wave` record never becomes a terminal state: the first writer
    /// wins, `forget_wave` drops it, and a later `abort` dominates and clears
    /// every record. A front reads `wave_failure` only while its dispatch
    /// lives; the map is bounded for a front that died before forgetting.
    #[test]
    fn a_wave_failure_record_is_first_writer_wins_and_an_abort_clears_it() {
        let world = RankWorld::new(vec![0, 1]).unwrap();
        assert_eq!(world.wave_failure(7), None);
        world.fail_wave(7, "first writer");
        world.fail_wave(7, "second writer");
        assert_eq!(world.wave_failure(7).as_deref(), Some("first writer"));
        assert_eq!(world.abort_reason(), None);
        assert_eq!(world.abort_wave(), None);
        world.forget_wave(7);
        assert_eq!(world.wave_failure(7), None);
        world.fail_wave(8, "wave 8 failed before admission");
        assert_eq!(world.abort_reason(), None, "a record is not an abort");
        world.abort(0, "rank died");
        assert_eq!(
            world.wave_failure(8),
            None,
            "an abort wins over a wave record"
        );
        world.fail_wave(9, "late record");
        assert_eq!(
            world.wave_failure(9),
            None,
            "an aborted world records no wave failure"
        );
    }

    /// The map keeps only the newest [`MAX_WAVE_FAILURES`] ids, so a front
    /// that never forgets cannot grow it without bound. Wave ids never repeat,
    /// so dropping the oldest cannot resurrect a stale record.
    #[test]
    fn a_wave_failure_map_is_bounded() {
        let world = RankWorld::new(vec![0]).unwrap();
        let last = MAX_WAVE_FAILURES as u64 + 1;
        for wave in 0..=last {
            world.fail_wave(wave, format!("wave {wave} failed"));
        }
        assert_eq!(
            world.wave_failure(0),
            None,
            "the oldest record is dropped at the cap"
        );
        assert_eq!(
            world.wave_failure(last),
            Some(format!("wave {last} failed")),
            "the newest record survives the cap"
        );
    }

    /// Observe the first rank's publication under the same lock as its wait.
    /// The timeout only diagnoses a rank that never reached the barrier.
    fn wait_for_publication<T>(
        state: &Mutex<T>,
        changed: &Condvar,
        published: impl Fn(&T) -> bool,
    ) {
        let (state, _) = changed
            .wait_timeout_while(state.lock().unwrap(), Duration::from_secs(30), |state| {
                !published(state)
            })
            .unwrap();
        assert!(
            published(&state),
            "rank did not publish at the boot barrier"
        );
    }

    #[test]
    fn contexts_are_published_once_and_all_ranks_must_arrive() {
        let world = RankWorld::new(vec![0, 1]).unwrap();
        // Rank 1 publishes first; neither rank can return a partial table.
        let peer = {
            let world = std::sync::Arc::clone(&world);
            std::thread::spawn(move || world.register_context(1, 0xfeed).unwrap())
        };
        wait_for_publication(&world.contexts, &world.contexts_cv, |slots| {
            slots[1] == Some(0xfeed)
        });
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
        wait_for_publication(&world.commits, &world.commits_cv, |state| {
            state.entered_commit_wait
        });
        world.commit(0).unwrap();
        peer.join().unwrap();
    }

    #[test]
    fn an_abort_wakes_context_and_commit_waiters() {
        let world = RankWorld::new(vec![0, 1]).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let commit = {
            let world = Arc::clone(&world);
            let tx = tx.clone();
            std::thread::spawn(move || tx.send(world.commit(0).unwrap_err()).unwrap())
        };
        let context = {
            let world = Arc::clone(&world);
            std::thread::spawn(move || {
                tx.send(world.register_context(0, 0xbeef).unwrap_err())
                    .unwrap()
            })
        };
        wait_for_publication(&world.commits, &world.commits_cv, |state| {
            state.entered_commit_wait
        });
        wait_for_publication(&world.contexts, &world.contexts_cv, |slots| {
            slots[0] == Some(0xbeef)
        });
        world.abort(1, "CUDA_ERROR_ILLEGAL_ADDRESS");
        for _ in 0..2 {
            let error = rx
                .recv_timeout(Duration::from_secs(30))
                .expect("abort did not release both boot waiters");
            assert!(error.to_string().contains("rank 1"), "{error}");
        }
        commit.join().unwrap();
        context.join().unwrap();
        assert!(world.abort_reason().unwrap().contains("rank 1"));
    }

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

    #[test]
    fn plan_wave_table_detects_mismatches_retires_and_bounds_timeouts() {
        let mut table = super::PlanWaveTable::default();
        // 4 distinct ranks agree on key 7 generation 3 -> entry retires on rank 3.
        assert_eq!(table.check_in(0, 4, 7, 3), Ok(()));
        assert_eq!(table.check_in(1, 4, 7, 3), Ok(()));
        // Duplicate rank check-in does not prematurely retire.
        assert_eq!(table.check_in(1, 4, 7, 3), Ok(()));
        assert_eq!(table.len, 1);
        // Mismatching generation is refused and leaves the opening generation intact.
        assert_eq!(table.check_in(2, 4, 7, 4), Err(3));
        assert_eq!(table.check_in(2, 4, 7, 3), Ok(()));
        assert_eq!(table.check_in(3, 4, 7, 3), Ok(()));
        assert_eq!(table.len, 0);

        // Next wave can reuse key 7 with generation 4 cleanly.
        assert_eq!(table.check_in(0, 4, 7, 4), Ok(()));
        assert_eq!(table.len, 1);

        // Repeated incomplete (timed-out) keys spill to overflow so a very
        // late rank still trips generation-mismatch detection.
        for k in 100..130u64 {
            assert_eq!(table.check_in(0, 4, k, 1), Ok(()));
        }
        assert_eq!(table.len, table.entries.len());
        assert_eq!(table.check_in(1, 4, 100, 1), Ok(()));
        assert_eq!(table.check_in(2, 4, 100, 2), Err(1));

        // Worlds above 64 ranks also preserve exact mismatch detection.
        assert_eq!(table.check_in(0, 65, 999, 5), Ok(()));
        assert_eq!(table.check_in(64, 65, 999, 5), Ok(()));
        assert_eq!(table.check_in(64, 65, 999, 6), Err(5));
    }

    #[test]
    fn boot_single_flight_caches_share_across_ranks_and_do_not_cache_errors() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Barrier;

        let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(10))
            .expect("four-rank world");

        // 1. boot_tokenizer: error is NOT cached; next 4 concurrent calls parse once.
        let tok_calls = Arc::new(AtomicUsize::new(0));
        let err: Result<_, &str> = world.boot_tokenizer(|| {
            tok_calls.fetch_add(1, Ordering::Relaxed);
            Err("transient")
        });
        assert_eq!(err.err(), Some("transient"));
        assert_eq!(tok_calls.load(Ordering::Relaxed), 1);

        let tiny_tok_json =
            br#"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}}"#;
        let barrier = Arc::new(Barrier::new(4));
        let results: Vec<(Arc<ember_core::Tokenizer>, [u8; 32])> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 0..4 {
                let w = Arc::clone(&world);
                let b = Arc::clone(&barrier);
                let calls = Arc::clone(&tok_calls);
                handles.push(scope.spawn(move || {
                    b.wait();
                    w.boot_tokenizer(|| {
                        calls.fetch_add(1, Ordering::Relaxed);
                        let tok = ember_core::Tokenizer::from_json(tiny_tok_json)
                            .expect("tiny tokenizer");
                        Ok::<_, anyhow::Error>((Arc::new(tok), [0x5Au8; 32]))
                    })
                    .expect("boot tokenizer")
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(tok_calls.load(Ordering::Relaxed), 2);
        for (tok, digest) in &results[1..] {
            assert!(Arc::ptr_eq(&results[0].0, tok));
            assert_eq!(digest, &[0x5Au8; 32]);
        }

        // 2. boot_spec_verifier: shares per (namespace, graph_name), distinct keys run independently, errors not cached.
        let spec_calls = Arc::new(AtomicUsize::new(0));
        assert!(world
            .boot_spec_verifier("ns0", "spec_g", || {
                spec_calls.fetch_add(1, Ordering::Relaxed);
                Err::<SpecSampler, _>("fail")
            })
            .is_err());
        let barrier = Arc::new(Barrier::new(4));
        let verdicts: Vec<SpecSampler> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 0..4 {
                let w = Arc::clone(&world);
                let b = Arc::clone(&barrier);
                let calls = Arc::clone(&spec_calls);
                handles.push(scope.spawn(move || {
                    b.wait();
                    w.boot_spec_verifier("ns0", "spec_g", || {
                        calls.fetch_add(1, Ordering::Relaxed);
                        Ok::<_, anyhow::Error>(SpecSampler::VocabularyFiltered)
                    })
                    .expect("spec verifier")
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(verdicts, vec![SpecSampler::VocabularyFiltered; 4]);
        assert_eq!(spec_calls.load(Ordering::Relaxed), 2);
        assert_eq!(
            world
                .boot_spec_verifier("ns0", "other_g", || {
                    spec_calls.fetch_add(1, Ordering::Relaxed);
                    Ok::<_, anyhow::Error>(SpecSampler::VocabularyUnfiltered)
                })
                .unwrap(),
            SpecSampler::VocabularyUnfiltered
        );
        assert_eq!(spec_calls.load(Ordering::Relaxed), 3);

        // 3. boot_grammar_consumer_scan: shares per (namespace, mask_va, grammar_cat_indices).
        let scan_calls = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(4));
        let scans: Vec<(bool, Option<String>)> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 0..4 {
                let w = Arc::clone(&world);
                let b = Arc::clone(&barrier);
                let calls = Arc::clone(&scan_calls);
                handles.push(scope.spawn(move || {
                    b.wait();
                    w.boot_grammar_consumer_scan("ns0", 0x1000, &[3, 7], || {
                        calls.fetch_add(1, Ordering::Relaxed);
                        Ok::<_, anyhow::Error>((true, None))
                    })
                    .expect("grammar scan")
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(scans, vec![(true, None); 4]);
        assert_eq!(scan_calls.load(Ordering::Relaxed), 1);
        // Different mask_va must NOT reuse the cached verdict.
        let other_va = world
            .boot_grammar_consumer_scan("ns0", 0x2000, &[3, 7], || {
                scan_calls.fetch_add(1, Ordering::Relaxed);
                Ok::<_, anyhow::Error>((false, Some("decode1".to_string())))
            })
            .unwrap();
        assert_eq!(other_va, (false, Some("decode1".to_string())));
        assert_eq!(scan_calls.load(Ordering::Relaxed), 2);
        // Different grammar catalog indices must NOT reuse the cached verdict.
        let other_cat = world
            .boot_grammar_consumer_scan("ns0", 0x1000, &[4], || {
                scan_calls.fetch_add(1, Ordering::Relaxed);
                Ok::<_, anyhow::Error>((false, Some("prefill1".to_string())))
            })
            .unwrap();
        assert_eq!(other_cat, (false, Some("prefill1".to_string())));
        assert_eq!(scan_calls.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn split_verify_agreement_broadcasts_leader_packed_capacity() {
        let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        let chosen: Vec<usize> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for rank in 0..4 {
                let w = Arc::clone(&world);
                handles.push(scope.spawn(move || {
                    w.agree_split_verify(rank, (rank == 0).then_some(16))
                        .expect("split verify agreement")
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(chosen, vec![16, 16, 16, 16]);
    }

    #[test]
    fn split_verify_or_discard_vetoes_all_ranks_when_any_rank_reports_zero() {
        let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();

        // 1. Open round: rank 0 selects P=6, followers pass None -> all agree Some(6).
        let open: Vec<Option<usize>> = std::thread::scope(|scope| {
            (0..4)
                .map(|rank| {
                    let w = Arc::clone(&world);
                    scope.spawn(move || {
                        w.agree_split_verify_or_discard(rank, (rank == 0).then_some(6))
                            .expect("open split verify agreement")
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect()
        });
        assert_eq!(open, vec![Some(6); 4]);

        // 2. Leader gone: rank 0 reports Some(0) -> all 4 ranks agree None (discard).
        let leader_veto: Vec<Option<usize>> = std::thread::scope(|scope| {
            (0..4)
                .map(|rank| {
                    let w = Arc::clone(&world);
                    scope.spawn(move || {
                        w.agree_split_verify_or_discard(rank, (rank == 0).then_some(0))
                            .expect("leader veto split verify agreement")
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect()
        });
        assert_eq!(leader_veto, vec![None; 4]);

        // 3. Follower gone: rank 0 proposes Some(8) while rank 2 vetoes with Some(0)
        //    -> all 4 ranks agree None (discard) without deadlock.
        let follower_veto: Vec<Option<usize>> = std::thread::scope(|scope| {
            (0..4)
                .map(|rank| {
                    let w = Arc::clone(&world);
                    scope.spawn(move || {
                        let report = match rank {
                            0 => Some(8),
                            2 => Some(0),
                            _ => None,
                        };
                        w.agree_split_verify_or_discard(rank, report)
                            .expect("follower veto split verify agreement")
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect()
        });
        assert_eq!(follower_veto, vec![None; 4]);
    }
}
