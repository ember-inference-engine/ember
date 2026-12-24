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

use std::sync::atomic::{fence, AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use ember_cuda::LaunchGate;

use crate::launch_plan::{StepBoard, StepPlan, StepReport};
use crate::mtp_serve::{DpEpSplitMidpointState, SpecSampler};

mod abort;
mod batch_prep;
pub(crate) mod continuation_clock;
pub(crate) mod cp_prefill;
mod decode;
mod dp_ep_decode;
pub(crate) mod dp_ep_prefill;
pub(crate) mod duration_cache;
mod duration_staging;
mod split_grammar;

use self::duration_staging::PendingDurationSlot;

pub(crate) use self::batch_prep::{
    BatchPrepCache, BatchPrepGuard, BatchPrepTicket, OwnedBatchPrepGuard, SharedBatchPrep,
    SharedLaneReply, TryConsumePrepared,
};
pub(crate) use self::decode::{DegradeReason, DenseInputs, StageIntent, StageWork};
use dp_ep_decode::{decide_dp_ep_decode_step, DecodeTurn};
#[cfg(test)]
use dp_ep_prefill::ep_single_strip;
use dp_ep_prefill::{
    should_accept_coexec_prefill, try_decide_coexec_packed_prefill, try_decide_coexec_prefill,
    try_decide_hetero_packed_prefill, try_decide_hetero_prefill, EpStripPolicy,
};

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
    plan_waves: PlanWaveRing,
    contexts: Mutex<Vec<Option<u64>>>,
    contexts_cv: Condvar,
    commits: Mutex<CommitState>,
    commits_cv: Condvar,
    /// Lock-free mirror of `commits.aborted.is_some()`, written under
    /// `commits` with `Release` once a terminal abort is recorded so healthy
    /// serving and proxy paths never lock `commits` on `abort_reason()`.
    aborted_flag: AtomicBool,
    /// Set when the world stopped due to a typed boot `ConfigRefusal` (exit 2),
    /// suppressing the runtime `Kind::Abort` forced `_exit(1)` deadline even if
    /// sibling ranks or the world front record follow-up aborts.
    config_refusal_flag: AtomicBool,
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
    split_verify: SplitVerifyGate,
    /// Per-rank monotonic key for [`Self::split_verify`].
    split_verify_keys: Vec<PaddedAtomicU64>,
    /// One boot vote. Rank-local VAs need not agree, but every rank must
    /// recognize the same mask presence and physical row strides.
    packed_mask_boot: Arc<crate::launch_plan::PlanBoard<Option<[usize; 4]>, bool>>,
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
    request_collectors: SingleFlightCache<(), crate::dogfood::RequestCollectors>,
    /// The boot's accepted bearer tokens, for the public front's body-record
    /// auth verdict. `None` means the keys were installed and the boot is open;
    /// an unset cell means this world cannot decide and the front fails closed
    /// (no prompt body is recorded).
    request_auth: OnceLock<Option<std::sync::Arc<crate::serve::api_keys::ApiKeys>>>,
    /// Shared prompt render/tokenization/block-chain cache across all ranks.
    prompt_tokens: Arc<Mutex<crate::prompt_token_cache::PromptTokenCache>>,
    /// Shared raw-byte chat prefix & tool-menu cache across all ranks.
    raw_body_cache: Arc<crate::serve::raw_body_cache::RawChatPrefixCache>,
    /// Single-flight batch preparation cache shared across ranks.
    batch_prep: BatchPrepCache,
    /// Keep the canonical body whichever rank prepares it for a collector.
    pub(crate) keep_batch_payload: bool,
    /// Shared read-only Engram weight mappings and resident scale planes across
    /// ranks in this world (deduplicating identical full-table planes).
    engram_planes: Arc<ember_core::engram::SharedEngramPlanes>,
    /// Single-flight cross-rank Engram hash and row-gather coalescer for ranks
    /// sharing identical `SpanLocal` planes (e.g. DP4-EP4 narrow prefill).
    engram_shared_gather: Arc<crate::engram_delivery::SharedEngramGather>,
    /// Rank-partitioned Engram mailbox gather counters registered by every
    /// local rank so rank 0's `/metrics` scrape aggregates across the world.
    engram_gather_registry: Arc<crate::engram_delivery::EngramGatherRegistry>,
    /// Single-flight parsed package tokenizer + SHA-256 digest shared across
    /// all ranks at boot.
    boot_tokenizer_cache: SingleFlightCache<(), (Arc<ember_core::Tokenizer>, [u8; 32])>,
    /// Single-flight rank-0 speculative sampler classification keyed by
    /// `(namespace, ordered_target_graph_names)`.
    boot_spec_sampler_cache: SingleFlightCache<(String, Vec<String>), SpecSampler>,
    /// Single-flight grammar consumer graph scan keyed by
    /// `(namespace, mask_va, grammar_catalog_indices)`.
    boot_grammar_scan_cache: SingleFlightCache<(String, u64, Vec<usize>), (bool, Option<String>)>,
    /// Single-flight compiled `GrammarEngine` keyed by `(mask_words, eos_ids)`.
    boot_grammar_engine_cache:
        SingleFlightCache<(usize, Vec<u32>), ember_core::grammar::GrammarEngine>,
    /// Package parallelism topology (TP default vs signed DP-Attention + EP-MoE).
    parallelism: OnceLock<ember_core::ParallelismContract>,
    /// Effective per-rank `--max-batch` after package `serving_concurrency` and
    /// widest decode/speculative batch capping, agreed across all ranks before
    /// the world front binds its public port.
    effective_max_batch: OnceLock<usize>,
    /// Sorted captured wide per-rank batch widths (`<= effective_max_batch`),
    /// agreed across all ranks so the DP-EP router preserves bucket headroom.
    dp_ep_wide_batch_buckets: OnceLock<Vec<usize>>,
    /// Live DP-EP prefix-affinity rank router, initialized only when `parallelism.is_dp_ep()`.
    dp_ep_router: OnceLock<Mutex<crate::dp_ep_router::DpRankAssigner>>,
    /// Immutable graph capacities; all ranks validate their agreed EP step concurrently.
    dp_ep_coordinator: OnceLock<crate::dp_ep_router::DpEpStepCoordinator>,
    /// Lockstep per-step EP agreement board across all `W` ranks in a DP-EP wave.
    dp_ep_step_board: Arc<crate::launch_plan::PlanBoard<DpEpRankStepReport, DpEpStepDecision>>,
    /// Same-process Wide `CP4-EP4` / `DP2-CP2-EP4` chunk relay, bitmask mirror
    /// tracker, and 2-phase staging readiness vote.
    pub(crate) cp_relay: cp_prefill::CpWorldRelay,
    /// Per-rank monotonic key for [`Self::dp_ep_step_board`].
    dp_ep_step_keys: Vec<PaddedAtomicU64>,
    /// Last quantized live GPU KV headroom bucket published per rank into
    /// [`Self::dp_ep_router`] (`u64::MAX` sentinel before first update), so
    /// steady waves skip locking the router mutex whenever headroom stays in
    /// the same quantized bucket and watermark state.
    dp_ep_kv_headroom_buckets: Vec<PaddedAtomicU64>,
    /// Last quantized live pending-prefill backlog bucket (in KV pages)
    /// published per rank into [`Self::dp_ep_router`] (`0` initial sentinel),
    /// so steady decode and `< 4k`-token prefill waves skip locking the router
    /// mutex completely.
    dp_ep_prefill_backlog_buckets: Vec<PaddedAtomicU64>,
    /// Cumulative DP-EP lockstep step & zero-live participant telemetry
    /// (lock-free `AtomicU64` counters on the production serving hot path).
    dp_ep_telemetry: DpEpAtomicTelemetry,
    #[cfg(test)]
    dp_ep_recent: Mutex<(Vec<DpEpStepRecord>, Vec<String>)>,
    /// Atomic continuous-epoch state shared between the DP-EP world front and
    /// `decide_dp_ep_step` so mid-wave rank-local joins can never race `Done`.
    dp_ep_epoch: Arc<DpEpEpochSync>,
    /// World-shared adaptive speculative packed-budget policy across DP-EP
    /// epochs (rolling steady wall medians, population hazard, and yield
    /// calibration per `(batch, packed, load_bucket)`).
    dp_ep_spec_policy: Arc<Mutex<crate::dp_ep_spec_policy::DpEpSpecPolicy>>,
    /// Fleet-shared per-graph execution durations (homogeneous EMA + hetero min
    /// bound) used to compute `HeteroSplit` sibling prefill makespan floors and
    /// fallback verifier timings without cross-rank mid-wave sync.
    dp_ep_graph_durations: Arc<Mutex<DpEpGraphDurationTracker>>,
    dp_ep_staged_durations: Arc<[PendingDurationSlot]>,
    pub(crate) dp_ep_split: DpEpSplitMidpointState,
    /// One-package dual-mode (`TP-Attention + EP-MoE` narrow ↔ `DP-Attention + EP-MoE`
    /// wide) hysteresis state, narrow catalog, and cross-rank peer memory table.
    /// Initialized only when `parallelism.supports_narrow_mode()`; `None` on
    /// pure-TP and wide-only DP-EP packages.
    dual_mode: OnceLock<Arc<crate::dual_mode::runtime::DualModeWorldState>>,
    /// In-process 4-rank coordinator and `Live` mailbox for sub-millisecond
    /// PCIe P2P live Wide lane rebalancing (`david/ember#2334`).
    wide_rebalance: Arc<crate::serve::dp_ep_wave::WideRebalanceWorld>,
    pub(crate) continuation_clock: Arc<continuation_clock::WorldContinuationClock>,
    gate_timeout: Duration,
}

struct DpEpEpochInner {
    active_wave: Option<u64>,
    pending_joins: Vec<std::collections::BTreeSet<u64>>,
}

pub(crate) struct DpEpEpochSync {
    state: Mutex<DpEpEpochInner>,
    cv: Condvar,
    active: AtomicBool,
    pending_join_count: AtomicUsize,
}

impl std::fmt::Debug for DpEpEpochSync {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DpEpEpochSync")
    }
}

impl DpEpEpochSync {
    fn new(degree: usize) -> Self {
        Self {
            state: Mutex::new(DpEpEpochInner {
                active_wave: None,
                pending_joins: vec![std::collections::BTreeSet::new(); degree],
            }),
            cv: Condvar::new(),
            active: AtomicBool::new(false),
            pending_join_count: AtomicUsize::new(0),
        }
    }

    /// Atomic continuous-epoch check matching `decide_dp_ep_step`:
    /// returns `true` if any mid-wave join is still in flight (`WaitJoin`),
    /// otherwise clears `active_wave == Some(generation)` and returns `false`
    /// (`Done`).
    pub(crate) fn has_pending_or_clear_if_active(&self, generation: u64) -> bool {
        let mut inner = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let has_pending = inner.pending_joins.iter().any(|s| !s.is_empty());
        if has_pending {
            return true;
        }
        if inner.active_wave == Some(generation) {
            inner.active_wave = None;
            self.active.store(false, Ordering::Release);
            self.pending_join_count.store(0, Ordering::Release);
            self.cv.notify_all();
        }
        false
    }
}

/// Result of atomically entering or joining a continuous DP-EP epoch from the
/// world front.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DpEpDispatchBatch {
    /// No epoch was running: the front owns starting a new lockstep wave with
    /// `wave_id` (sending requests to active owners and barrier sentinels to
    /// idle sibling ranks).
    StartWave { wave_id: u64 },
    /// An epoch (`epoch_wave`) is already running: the front sends ONLY to the
    /// assigned owner ranks tagged with `X-Ember-Dp-Ep-Join: <epoch_wave>`
    /// without stalling for wave drain or sending sibling barriers. Each entry
    /// of `join_wave_ids` corresponds 1:1 to the `owners` slice passed to
    /// [`RankWorld::dp_ep_start_or_join_batch`].
    JoinEpoch {
        epoch_wave: u64,
        join_wave_ids: Vec<u64>,
    },
}

/// One ready single-lane EP-collective prefill rung available on a rank.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DpEpPrefillCandidate {
    pub(crate) graph: String,
    pub(crate) tokens: usize,
    pub(crate) capacity: usize,
    /// `true` if this candidate is the lane's own planned rung (eligible to
    /// elect a world prefill step); `false` if it is a wider compatible rung
    /// this rank can up-cast into when a sibling rank elects it.
    pub(crate) native: bool,
    /// `true` for complete prefill graphs (`prefill128`, `prefill256`,
    /// `terminal_prefill*`, or all single-lane prefills on non-terminal
    /// exports) that traverse all 40 main MoE layers (`FullMainOnly`); `false`
    /// for encoder-only `prefill*` twins that stop at the YOCO boundary
    /// (`EncoderOnly`).
    pub(crate) complete: bool,
}

/// A packed prefill the local planner actually selected for two or more lanes.
#[derive(Clone, Debug)]
pub(crate) struct DpEpPackedPrefill {
    pub(crate) graph: String,
    pub(crate) batch: u64,
    pub(crate) capacity: u64,
    pub(crate) tokens: usize,
}

impl DpEpPackedPrefill {
    pub(crate) fn priority(&self) -> (u64, bool, u64, usize, &str) {
        // At equal token capacity and phase, a narrower row count strands
        // lanes on the wider trigger's rank, costing another EP collective.
        (
            self.capacity,
            crate::prefill_policy::is_terminal_prefill(&self.graph),
            self.batch,
            self.tokens,
            &self.graph,
        )
    }
}

/// Fleet-shared per-graph execution duration tracker for DP-EP waves.
///
/// Homogeneous waves record an EMA (`alpha = 0.25`) reflecting the graph's true
/// standalone duration; heterogeneous waves (whose observed duration is
/// `max(self, sibling)`) record only a conservative minimum upper bound used
/// until a homogeneous sample arrives.
#[derive(Default)]
pub(crate) struct DpEpGraphDurationTracker {
    /// `(homog_ema_us, homog_observed_at_secs)` stored together so steady-state
    /// updates mutate in place with zero heap `String` allocations and one
    /// `HashMap` lookup.
    homog_entries: std::collections::HashMap<String, (f64, u64)>,
    /// `(hetero_min_us, hetero_observed_at_secs)` tracked independently of
    /// `homog_entries` so a live homogeneous sample never re-dates a disk-seeded
    /// `hetero_min_us` (and vice versa), and slower hetero samples never refresh
    /// the retained minimum's timestamp.
    hetero_entries: std::collections::HashMap<String, (u64, u64)>,
    live_observations: u64,
    coexec_ctx_ema: dp_ep_prefill::CoexecContextEmaTable,
    /// Optional cache-line-padded per-rank lock-free duration staging slots
    /// owned by [`RankWorld`] and drained before any tracker read/mutation.
    staged_durations: Option<Arc<[PendingDurationSlot]>>,
}

impl std::fmt::Debug for DpEpGraphDurationTracker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DpEpGraphDurationTracker")
            .field("homog", &self.homog_entries.len())
            .field("hetero", &self.hetero_entries.len())
            .finish()
    }
}

impl DpEpGraphDurationTracker {
    pub(crate) fn record(&mut self, graph: &str, us: u64, homogeneous: bool) {
        self.record_at(graph, us, homogeneous, duration_cache::unix_now_secs());
    }

    pub(crate) fn record_at(
        &mut self,
        graph: &str,
        us: u64,
        homogeneous: bool,
        observed_at_secs: u64,
    ) {
        if us == 0 || graph.is_empty() {
            return;
        }
        self.live_observations = self.live_observations.saturating_add(1);
        if homogeneous {
            let sample = us as f64;
            match self.homog_entries.get_mut(graph) {
                Some((ema, observed)) => {
                    *ema = *ema * 0.75 + sample * 0.25;
                    *observed = observed_at_secs;
                }
                None => {
                    self.homog_entries
                        .insert(graph.to_owned(), (sample, observed_at_secs));
                }
            }
        } else {
            match self.hetero_entries.get_mut(graph) {
                Some((best, observed)) => {
                    // Only refresh `hetero_observed_at_secs` when the stored
                    // minimum is established or confirmed (`us <= best`); a
                    // slower sample leaves the earlier minimum and timestamp.
                    if us <= *best {
                        *best = us;
                        *observed = observed_at_secs;
                    }
                }
                None => {
                    self.hetero_entries
                        .insert(graph.to_owned(), (us, observed_at_secs));
                }
            }
        }
    }

    /// True once at least one live DP-EP wave measurement has been recorded in
    /// this process (seeded entries from disk alone do not count).
    pub(crate) fn has_live_observations(&self) -> bool {
        self.live_observations > 0
    }

    pub(crate) fn duration_us(&self, graph: &str) -> Option<u64> {
        if let Some(&(ema, _)) = self.homog_entries.get(graph) {
            let v = ema.round().max(1.0) as u64;
            return (v > 0).then_some(v);
        }
        self.hetero_entries
            .get(graph)
            .map(|&(v, _)| v)
            .filter(|&v| v > 0)
    }

    pub(crate) fn homog_duration_us(&self, graph: &str) -> Option<u64> {
        self.homog_entries
            .get(graph)
            .map(|&(ema, _)| ema.round().max(1.0) as u64)
            .filter(|&v| v > 0)
    }

    pub(crate) fn record_coexec_context(
        &mut self,
        graph: &str,
        kv_context_tokens: usize,
        run_tokens: usize,
        us: u64,
        sibling_decode_us: Option<u64>,
    ) {
        self.record(graph, us, false);
        self.coexec_ctx_ema
            .record(graph, kv_context_tokens, run_tokens, us, sibling_decode_us);
    }

    pub(crate) fn coexec_duration_us(&self, graph: &str, kv_context_tokens: usize) -> Option<u64> {
        self.coexec_ctx_ema
            .lookup_us_or_lower(graph, kv_context_tokens)
            .or_else(|| self.duration_us(graph))
    }

    pub(super) fn coexec_ctx_snapshot(&self) -> dp_ep_prefill::CoexecContextTable<u64> {
        self.coexec_ctx_ema.snapshot()
    }

    /// Snapshot all non-expired graph duration entries in deterministic
    /// graph-name order for persistence by [`duration_cache::save_duration_cache`].
    ///
    /// Both `homog_ema_us` and `hetero_min_us` carry their own per-observation
    /// timestamps (stamped when observed, never re-dated at shutdown) and are
    /// independently pruned once past `ttl_secs` or forward clock skew.
    pub(crate) fn export_cached_entries(
        &self,
        now_secs: u64,
        ttl_secs: u64,
    ) -> Vec<duration_cache::CachedGraphDuration> {
        let mut names: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
        for k in self.homog_entries.keys() {
            names.insert(k.as_str());
        }
        for k in self.hetero_entries.keys() {
            names.insert(k.as_str());
        }
        names
            .into_iter()
            .filter_map(|graph| {
                let (homog_ema_us, homog_observed_at_secs) = self
                    .homog_entries
                    .get(graph)
                    .copied()
                    .filter(|&(v, ts)| {
                        v.is_finite()
                            && v > 0.0
                            && duration_cache::is_fresh_timestamp(ts, now_secs, ttl_secs)
                    })
                    .map_or((None, None), |(v, ts)| {
                        (Some(v.round().max(1.0) as u64), Some(ts))
                    });
                let (hetero_min_us, hetero_observed_at_secs) = self
                    .hetero_entries
                    .get(graph)
                    .copied()
                    .filter(|&(v, ts)| {
                        v > 0 && duration_cache::is_fresh_timestamp(ts, now_secs, ttl_secs)
                    })
                    .map_or((None, None), |(v, ts)| (Some(v), Some(ts)));
                // Conservative combined timestamp for legacy v1 readers.
                let observed_at_secs = match (homog_observed_at_secs, hetero_observed_at_secs) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (Some(a), None) | (None, Some(a)) => Some(a),
                    (None, None) => None,
                };
                (homog_ema_us.is_some() || hetero_min_us.is_some()).then(|| {
                    duration_cache::CachedGraphDuration {
                        graph: graph.to_owned(),
                        homog_ema_us,
                        hetero_min_us,
                        observed_at_secs,
                        homog_observed_at_secs,
                        hetero_observed_at_secs,
                    }
                })
            })
            .collect()
    }

    /// Seed missing graph duration entries from a verified on-disk cache without
    /// overwriting any fresher live in-process measurement. Returns the count of
    /// graphs that gained at least one seeded timing.
    pub(crate) fn import_cached_entries(
        &mut self,
        entries: &[duration_cache::CachedGraphDuration],
        fallback_saved_at_secs: u64,
    ) -> usize {
        let mut seeded = 0usize;
        for entry in entries {
            if entry.graph.is_empty() {
                continue;
            }
            let mut updated = false;
            if let Some(homog) = entry.homog_ema_us.filter(|&v| v > 0) {
                if !self.homog_entries.contains_key(&entry.graph) {
                    let ts = entry
                        .homog_observed_at_secs
                        .or(entry.observed_at_secs)
                        .unwrap_or(fallback_saved_at_secs);
                    self.homog_entries
                        .insert(entry.graph.clone(), (homog as f64, ts));
                    updated = true;
                }
            }
            if let Some(hetero) = entry.hetero_min_us.filter(|&v| v > 0) {
                if !self.hetero_entries.contains_key(&entry.graph) {
                    let ts = entry
                        .hetero_observed_at_secs
                        .or(entry.observed_at_secs)
                        .unwrap_or(fallback_saved_at_secs);
                    self.hetero_entries
                        .insert(entry.graph.clone(), (hetero, ts));
                    updated = true;
                }
            }
            if updated {
                seeded += 1;
            }
        }
        seeded
    }
}

/// Per-rank action executed inside a heterogeneous [`DpEpStepKind::HeteroMain`]
/// or [`DpEpStepKind::HeteroSplit`] step (`ep_hetero_recv_tokens > 0`). Every
/// action in one step is guaranteed to share the exact same collective class
/// (`FullMainOnly` or `EncoderOnly`) and single-strip EP layout
/// (`ep_num_strips == 1`), preventing cross-rank collective deadlocks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DpEpRankAction {
    Prefill(String),
    PackedPrefill(String),
    Decode(String),
    SpecWidthOne(String),
    /// Full-width split verification inside a [`DpEpStepKind::HeteroSplit`]
    /// wave: Phase 1 executes the shared `packed-proposal` across all ranks,
    /// then Phase 2 selects a causal, makespan-aware `packed-verify` graph
    /// bounded by `verify_budget` locally on this rank.
    SplitVerify {
        verify_graph: String,
        verify_budget: usize,
    },
    ZeroLive(String),
}

impl DpEpRankAction {
    pub(crate) fn graph(&self) -> &str {
        match self {
            Self::Prefill(g)
            | Self::PackedPrefill(g)
            | Self::Decode(g)
            | Self::SpecWidthOne(g)
            | Self::ZeroLive(g) => g.as_str(),
            Self::SplitVerify { verify_graph, .. } => verify_graph.as_str(),
        }
    }
}

/// Per-rank work report submitted at every lockstep step of a DP-EP wave.
#[derive(Clone, Debug, Default)]
pub(crate) struct DpEpRankStepReport {
    pub(crate) generation: u64,
    /// Monotonic world step key stamped by [`RankWorld::dp_ep_agree_step`] so
    /// the agreed `LaunchGate` fingerprint is bound directly to the world step.
    pub(crate) world_step: u64,
    /// All distinct ready single-lane EP-collective prefill graphs currently
    /// runnable on this rank (native planned rungs plus compatible wider up-cast
    /// rungs so sibling ranks ride on an elected wider prefill instead of
    /// sitting zero-live idle).
    pub(crate) prefill_candidates: Vec<DpEpPrefillCandidate>,
    /// Per-candidate maximum wait count (in epoch prefill collectives since the
    /// oldest matching native lane became prefill-ready), indexed identically
    /// to `prefill_candidates`. Empty when wait tracking is unused, in which
    /// case every candidate has wait `0`.
    pub(crate) prefill_candidate_waits: Vec<u32>,
    /// First pending native row on an auto-packed owner. It may join a
    /// peer's winning homogeneous single graph, but cannot nominate one.
    pub(crate) packed_owner_native: Option<(String, usize)>,
    /// Multi-lane packed prefill graph triggered on this rank (`>= 2` packable
    /// lanes fitting one declared `packed_prefill*` / `terminal_packed_prefill*`
    /// graph), if any.
    pub(crate) packed_prefill: Option<DpEpPackedPrefill>,
    /// Maximum wait count (in epoch prefill collectives) across the lanes in
    /// `packed_prefill` and `packed_prefill_candidates` (`0` when absent or
    /// untracked).
    pub(crate) packed_prefill_max_wait: u32,
    /// All declared packed prefill graphs for which this rank has `>= 1`
    /// packable lane ready so sibling ranks can piggyback on another rank's
    /// triggered packed prefill collective instead of running zero-live.
    pub(crate) packed_prefill_candidates: Vec<DpEpPrefillCandidate>,
    /// Speculative (MTP) decode-ready live lanes currently owned by this rank.
    pub(crate) spec_lanes: usize,
    /// Best covering speculative graph for `spec_lanes` (if `> 0`).
    pub(crate) spec_graph: Option<String>,
    pub(crate) spec_batch: usize,
    pub(crate) spec_width: usize,
    pub(crate) spec_packed: usize,
    /// Desired packed work on this owner at the signed split width.
    pub(crate) split_tokens: usize,
    /// Number of speculative-ready lanes on this owner with non-zero split
    /// ceiling, matching `DpEpSplitMidpointBid::active`'s `submitted_lanes`
    /// whenever `spec_lanes <= elected.batch`.
    pub(crate) split_submitted_lanes: usize,
    /// Host-known first-draft floor (`submitted_lanes + count(ceiling > 1)`)
    /// matching `DpEpSplitMidpointBid::active` before Phase 1.
    pub(crate) split_first_draft_floor: usize,
    /// `(width, lane_limit)` of the split graph used to compute `split_tokens`,
    /// `split_submitted_lanes`, and `split_first_draft_floor`; `None` when
    /// exact host bounds were not computed (keeps pre-Phase-1 bypass fail-closed).
    pub(crate) split_bounds_shape: Option<(usize, usize)>,
    /// Zero is unbounded, like `VerificationPolicy::max_verification_tokens`.
    pub(crate) max_split_tokens: usize,
    /// Present when native-mask demand or a split-only catalog requires split
    /// election. The signed ladder is shared across steps of this epoch.
    pub(crate) masked_verifiers: Option<Arc<[crate::mtp_serve::NamedSpecGraph]>>,
    /// Signed split verifier rows eligible for full-width [`DpEpStepKind::HeteroSplit`]
    /// overlap alongside `FullMainOnly` sibling prefills when `ep_hetero_recv_tokens > 0`.
    pub(crate) hetero_split_verifiers: Option<Arc<[crate::mtp_serve::NamedSpecGraph]>>,
    /// Signed split proposal rows paired with [`Self::hetero_split_verifiers`].
    pub(crate) hetero_split_proposals: Option<Arc<[crate::mtp_serve::NamedSpecGraph]>>,
    /// Whether any ready speculative lane actually requires a native packed
    /// target mask, independently of split-only catalog routing.
    pub(crate) native_masked_spec: bool,
    /// Smallest covering width-1 speculative graph (`speculative{B}x1`,
    /// `self.draft = None`, `FullMainOnly`) for `spec_lanes > 0`, enabling
    /// deadlock-free decode overlap on sibling ranks during a `FullMainOnly`
    /// heterogeneous prefill step when `ep_hetero_recv_tokens > 0`.
    pub(crate) spec_width_one_graph: Option<String>,
    /// True when this rank's DSML-masked speculative lanes are attested and
    /// armed to enforce `sampling_grammar_mask` on `spec_width_one_graph`
    /// inside a `FullMainOnly` heterogeneous step.
    pub(crate) width_one_masked_ok: bool,
    /// Batch of the width-one alternate if no local ready lane can draft.
    /// Zero abstains; never replace the ordinary candidate in a mixed world.
    pub(crate) pending_only_batch: usize,
    /// Whether this rank permits world-measured adaptive packed speculative
    /// budget (`P`) selection (false under `--deterministic` or non-adaptive
    /// catalogs).
    pub(crate) spec_adaptive: bool,
    /// Whether this rank runs DP-EP split midpoint confidence selection (`#1823`).
    pub(crate) spec_split_midpoint: bool,
    /// Cached draft-bearing speculative candidates declared at `spec_batch`
    /// and its two nearest wider batches so the world coordinator can evaluate
    /// tighter `packed` capacities `P` and priced batch-up escapes without
    /// per-step heap allocations.
    pub(crate) spec_candidates: Option<Arc<[crate::dp_ep_spec_policy::DpEpSpecCandidate]>>,
    /// Compact per-ready-lane censored-MLE draft survival inputs for this rank.
    pub(crate) spec_lane_hazards: crate::dp_ep_spec_policy::DpEpLaneHazards,
    /// Completed speculative step telemetry from the immediately preceding
    /// lockstep speculative round on this rank (if any).
    pub(crate) last_spec_obs: Option<crate::dp_ep_spec_policy::DpEpSpecStepObs>,
    /// Dense decode-ready live lanes currently owned by this rank.
    pub(crate) decode_lanes: usize,
    /// Smallest covering dense decode graph for `decode_lanes` (if `> 0`).
    pub(crate) decode_graph: Option<String>,
    /// Live token count for `decode_graph` (0 if idle).
    pub(crate) decode_tokens: usize,
    /// Consecutive steps dense decode-ready lanes on this rank waited behind
    /// speculative steps (guarantees round-robin fairness in mixed waves).
    pub(crate) decode_waited: usize,
    /// Consecutive decode rounds ready prefill work on this rank waited for
    /// lockstep coalescing in a continuous homogeneous epoch.
    pub(crate) prefill_waited: usize,
    /// Consecutive world prefill-only steps. A mixed step serves decode and
    /// resets the streak on every rank, including zero-live participants.
    pub(crate) prefill_streak: usize,
    /// Prefill turns since this ready masked owner last got a signed verifier.
    pub(crate) masked_prefill_streak: usize,
    /// Consecutive non-terminal `coexec_prefill` steps this rank has executed
    /// while owning active local decode/speculative lanes (unmasked or masked).
    pub(crate) coexec_prefill_streak: usize,
    /// Consecutive prefill steps (`Prefill` or `PackedPrefill`, including inside
    /// `HeteroMain`/`HeteroSplit` where sibling ranks decode) this rank has
    /// executed while owning active local decode/speculative lanes.
    pub(crate) local_prefill_streak: usize,
    /// Consecutive world prefill steps where this rank had ready prefill work
    /// but sat zero-live behind higher-rate sibling prefill graphs.
    pub(crate) prefill_bypassed: usize,
    /// Monotonic count of executed prefill collective steps in this epoch
    /// (lockstep-identical across all ranks), governing the `2:1` rescue:fast
    /// cadence while any single-lane candidate is starved.
    pub(crate) prefill_epoch_step: u64,
    /// Cheapest declared `FullMainOnly` graph for a zero-live idle participant
    /// during a heterogeneous `FullMainOnly` step (e.g. `decode1` /
    /// `speculative1x1` / `prefill128`). The name is shared with every step
    /// report of the wave (an `Arc` clone, no per-step heap allocation).
    pub(crate) zero_live_full_main_graph: Option<Arc<str>>,
    /// Cheapest declared `EncoderOnly` graph for a zero-live idle participant
    /// during a heterogeneous `EncoderOnly` step (e.g. `prefill512`). The name
    /// is shared with every step report of the wave (an `Arc` clone, no
    /// per-step heap allocation).
    pub(crate) zero_live_encoder_graph: Option<Arc<str>>,
    /// Cheapest declared two-strip `FullMainOnly` prefill graph for a zero-live
    /// idle participant during a two-strip TBO heterogeneous `FullMainOnly` step
    /// (e.g. `terminal_prefill1024`).
    pub(crate) zero_live_full_main_two_strip_graph: Option<Arc<str>>,
    /// Cheapest declared two-strip `EncoderOnly` prefill graph for a zero-live
    /// idle participant during a two-strip TBO heterogeneous `EncoderOnly` step
    /// (e.g. `prefill1024`).
    pub(crate) zero_live_encoder_two_strip_graph: Option<Arc<str>>,
    /// Package heterogeneous EP receive token budget (`0` = homogeneous only),
    /// stamped by [`RankWorld::dp_ep_agree_step`] from `world.parallelism()`.
    pub(crate) ep_hetero_recv_tokens: usize,
    /// Whether the package enables dual-runtime EP ping-pong stripping (which
    /// splits graphs with `capacity >= 2048` into `>= 2` strips), stamped by
    /// [`RankWorld::dp_ep_agree_step`] from `world.parallelism()`.
    pub(crate) ep_ping_pong: bool,
    /// Per-rank single-strip local token ceiling (`0` = legacy `ep_ping_pong`
    /// rule), stamped by [`RankWorld::dp_ep_agree_step`] from `world.parallelism()`.
    pub(crate) ep_max_local_tokens: usize,
    /// Per-strip cross-rank EP receive token budget for two-strip TBO prefill
    /// heterogeneous waves (`0` = disabled), stamped by
    /// [`RankWorld::dp_ep_agree_step`] from `world.parallelism()`.
    pub(crate) ep_tbo_hetero_recv_tokens: usize,
    /// Single-strip `FullMainOnly` alternatives for overlap with sibling decode:
    /// non-sampling `coexec_prefill` chunks and entire sampling
    /// `coexec_terminal_prefill` tails. Both traverse all main layers.
    pub(crate) coexec_prefill_candidates: Vec<DpEpPrefillCandidate>,
    /// Per-candidate wait-step ages aligned 1:1 with `coexec_prefill_candidates`.
    pub(crate) coexec_prefill_candidate_waits: Vec<u32>,
    /// Per-candidate post-chunk KV context length (`prompt_end`) aligned 1:1
    /// with `coexec_prefill_candidates` for context-aware ITL pacing.
    pub(crate) coexec_prefill_candidate_kv_contexts: Vec<usize>,
    /// Minimum even local token count at which prefill graphs execute two EP
    /// strips per MoE layer (`0` = disabled), stamped by
    /// [`RankWorld::dp_ep_agree_step`] from `world.parallelism()`.
    pub(crate) ep_prefill_tbo_min_tokens: usize,
    /// Maximum local token capacity for both co-execution prefill families
    /// (`0` = disabled), stamped by [`RankWorld::dp_ep_agree_step`] from
    /// `world.parallelism()`.
    pub(crate) ep_coexec_prefill_max_tokens: usize,
    /// Opt-in gate set only by callers whose helper ranks support cross-rank
    /// CP chunk staging (fail-closed `false` by default).
    pub(crate) cp_prefill_enabled: bool,
    /// Per-rank fail-closed helper readiness block (`true` when this rank lacks
    /// a non-colliding scratch slot or VRAM headroom above its active-decode
    /// reserve to act as a CP helper). Checked strictly on assigned helper ranks
    /// in [`cp_prefill::try_decide_cp_prefill`] so a VRAM-tight owner can still
    /// run CP when its helpers are ready, while a candidate-holding rank can
    /// never be drafted as a CP helper unsafely.
    pub(crate) cp_helper_blocked: bool,
    /// Cold/continuation token headroom after reserving local decode pages.
    /// None for unpooled helpers. Full warm bootstraps use their page budget.
    pub(crate) cp_helper_delta_tokens: Option<usize>,
    /// Signed maximum CP chunk token capacity (`0` = disabled), stamped by
    /// [`RankWorld::dp_ep_agree_step`] from `world.parallelism().cp_prefill`.
    pub(crate) cp_prefill_max_tokens: usize,
    /// Signed bitmask of supported CP group sizes (`CP_GROUP_BIT_2` / `CP_GROUP_BIT_4`).
    pub(crate) cp_group_sizes_mask: u8,
    /// Signed Zig-Zag half-chunk reversal flag (`true` by default when CP is enabled).
    pub(crate) cp_prefill_zigzag: bool,
    /// Non-terminal `CP4-EP4` prefill candidates (`cp4_prefill{T}[-no-mtp]`).
    pub(crate) cp4_prefill_candidates: Vec<DpEpPrefillCandidate>,
    /// Non-terminal `DP2-CP2-EP4` prefill candidates (`cp2_prefill{T}[-no-mtp]`).
    pub(crate) cp2_prefill_candidates: Vec<DpEpPrefillCandidate>,
    /// Out-of-line full-main CP2 (`coexec_cp2_prefill*`) offers and helper
    /// catalog (`None` when the package declares no `coexec_cp2` graphs).
    pub(crate) coexec_cp2: Option<Box<cp_prefill::DpEpCoexecCp2Report>>,
    pub(crate) cp_warm_helper_vram_pages: usize,
    /// Per-candidate warm-prefix VRAM pages needed on each helper rank, aligned
    /// 1-to-1 with `cp4_prefill_candidates` (`0` = cold or already mirrored).
    pub(crate) cp4_warm_needed_pages: Vec<usize>,
    /// Per-candidate warm-prefix VRAM pages needed on each pair helper rank,
    /// aligned 1-to-1 with `cp2_prefill_candidates` (`0` = cold or already mirrored).
    pub(crate) cp2_warm_needed_pages: Vec<usize>,
    /// Whether this epoch runs in continuous rank-local refill mode.
    pub(crate) continuous: bool,
    /// Number of mid-wave joins already ingested on this rank that are still
    /// waiting for a physical slot (`deferred_joins.len()`). Prevents `Done`
    /// from retiring the epoch before deferred joins are admitted.
    pub(crate) deferred_joins: usize,
    /// Number of lanes on this rank whose host-tier KV checkpoint restore is
    /// still streaming on the async transfer engine (`lane.host_return_pending()`).
    /// Prevents `Done` from retiring the epoch while any rank is still
    /// restoring a returning session.
    pub(crate) pending_host_returns: usize,
    /// Rank's live unused GPU KV headroom (`pool.free_pages() +
    /// peer_block_cache.reclaimable_pages() + reclaimable_idle_prefix_pages`,
    /// i.e. free pages plus immediately reclaimable peer and idle unpinned
    /// prefix-cache pages; `0` when untracked in unit tests).
    pub(crate) kv_free_pages: usize,
    /// Rank's physical GPU KV pool capacity in pages (`0` when untracked).
    pub(crate) kv_capacity_pages: usize,
    /// Rank-0 handle to the atomic continuous-epoch state checked inside
    /// `decide_dp_ep_step` before broadcasting `Done` vs `WaitJoin`.
    epoch_sync: Option<Arc<DpEpEpochSync>>,
    /// Rank-0 handle to the world-shared adaptive speculative packed-budget
    /// controller consulted inside `decide_dp_ep_step`.
    pub(crate) spec_policy: Option<Arc<Mutex<crate::dp_ep_spec_policy::DpEpSpecPolicy>>>,
    /// Rank-0 handle to the fleet-shared per-graph duration tracker used to
    /// price sibling prefill makespan floors on [`DpEpStepKind::HeteroSplit`].
    pub(crate) dp_ep_graph_durations: Option<Arc<Mutex<DpEpGraphDurationTracker>>>,
    /// Rank-0 handle to the world's dual-mode coordinator so a steady-wide
    /// epoch that skips `dual_mode_step_turn` and drains to `Done` still
    /// resets cleanly back to `ExecutionMode::Narrow` before releasing the
    /// wave epoch.
    dual_mode: Option<Arc<crate::dual_mode::runtime::DualModeWorldState>>,
}

impl DpEpRankStepReport {
    /// True when this rank has crossed the `90%` GPU KV occupancy watermark
    /// (`kv_free_pages < 10%` of `kv_capacity_pages`).
    #[inline]
    pub(crate) fn kv_tight(&self) -> bool {
        self.kv_capacity_pages > 0
            && self
                .kv_free_pages
                .saturating_mul(crate::dp_ep_router::KV_WATERMARK_FREE_DIVISOR)
                < self.kv_capacity_pages
    }
}

/// Kind of world-agreed lockstep step inside one DP-EP wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DpEpStepKind {
    Done,
    WaitJoin,
    /// Every rank has zero ready compute work, while at least one rank is still
    /// draining a deferred host-tier KV restore slice. Restoring ranks advance
    /// immediately without sleeping; idle peers re-enter `dp_ep_agree_step`.
    WaitHostReturn,
    Prefill,
    PackedPrefill,
    Speculative,
    /// No signed verifier can serve the requested speculative operation.
    UnavailableSpec,
    Decode,
    /// Deadlock-free heterogeneous step (`ep_hetero_recv_tokens > 0`) where
    /// every rank executes `per_rank_actions[rank]` within one shared collective
    /// class (`FullMainOnly` or `EncoderOnly`) and `ep_num_strips == 1`.
    HeteroMain,
    /// Two-phase heterogeneous split-speculative overlap (`FullMainOnly` only):
    /// Phase 1 runs a homogeneous lockstep `packed-proposal` across all ranks
    /// (`SplitVerify` live, others zero-live), then Phase 2 overlaps per-rank
    /// causal `packed-verify` with sibling `Prefill`/`PackedPrefill`/`Decode`/
    /// `SpecWidthOne`/`ZeroLive` inside `ep_hetero_recv_tokens`.
    HeteroSplit,
}

/// Phase-1 metadata and sibling prefill makespan floor for a
/// [`DpEpStepKind::HeteroSplit`] wave.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HeteroSplitPhasePlan {
    /// Shared homogeneous Phase-1 proposal graph executed across all `W` ranks.
    pub(crate) proposal_graph: String,
    /// World-agreed LaunchGate fingerprint for Phase 1 (`packed-proposal`).
    pub(crate) phase1_fingerprint: ember_cuda::BatchFingerprint,
    /// Conservative lower bound on sibling Phase-2 prefill duration in
    /// microseconds (`max` over active prefill ranks), or `None` while any
    /// active prefill graph is still unmeasured.
    pub(crate) prefill_floor_us: Option<u64>,
}

/// World-agreed lockstep EP step decision broadcast identically to all `W` ranks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DpEpStepDecision {
    pub(crate) kind: DpEpStepKind,
    pub(crate) generation: u64,
    /// Monotonic world step index agreed across all `W` ranks for this step.
    pub(crate) world_step: u64,
    /// Agreed CUDA graph name (for homogeneous steps) or canonical world
    /// `LaunchGate` label (`hetero:g0|g1|...` for [`DpEpStepKind::HeteroMain`];
    /// empty for [`DpEpStepKind::Done`] / [`DpEpStepKind::WaitJoin`]).
    pub(crate) graph: String,
    /// Per-rank local actions for [`DpEpStepKind::HeteroMain`] (empty for all
    /// homogeneous steps).
    pub(crate) per_rank_actions: Vec<DpEpRankAction>,
    /// Per-rank live tokens fed into [`RankWorld::dp_ep_plan_wave`]; `0` marks a
    /// zero-live EP participant.
    pub(crate) local_live_tokens: Vec<usize>,
    /// Per-rank active bit (`local_live_tokens[r] > 0`).
    pub(crate) active_ranks: Vec<bool>,
    /// World-agreed LaunchGate fingerprint identical across all `W` ranks.
    pub(crate) fingerprint: ember_cuda::BatchFingerprint,
    /// When `Some(verify_name)`, host-known pre-Phase-1 rung pruning proved
    /// `kept_len == 1` (`SingleCandidate` or `CeilingCap`), so all `W` ranks
    /// bypass the midpoint `cuStreamSynchronize` + `proposal_confidence` D2H +
    /// `world.dp_ep_split.agree` barrier and chain `packed-proposal` ->
    /// `packed-verify(verify_name)` back-to-back on `self.stream`.
    pub(crate) split_midpoint_verify: Option<String>,
    /// Ranks in a prefill-anchored [`DpEpStepKind::HeteroMain`] step whose
    /// ready dense decode fitted the EP strip but found no receive budget
    /// left; `0` for every other step.
    pub(crate) hetero_parked_decode: usize,
    /// Exact fleet-wide ready lane sum reported across all ranks for
    /// homogeneous [`DpEpStepKind::Speculative`] (`spec_lanes`) and
    /// [`DpEpStepKind::Decode`] (`decode_lanes`) steps; `0` otherwise.
    pub(crate) fleet_live_lanes: usize,
    /// Phase-1 proposal plan and prefill makespan floor when
    /// `kind == DpEpStepKind::HeteroSplit`; `None` for all other steps.
    pub(crate) hetero_split: Option<Box<HeteroSplitPhasePlan>>,
    /// World-agreed `CP4-EP4` / `DP2-CP2-EP4` context-parallel prefill wave plan
    /// (`Prefill` or one pair of a `HeteroMain` step; `None` for non-CP steps).
    pub(crate) cp_prefill: Option<Box<cp_prefill::CpWavePlan>>,
}

impl DpEpStepDecision {
    /// `(owners, dense riders, width-one riders, split-verify riders, prefill
    /// tokens, hidden tokens)` folded over the elected per-rank actions.
    pub(crate) fn hetero_work_detailed(&self) -> (u64, u64, u64, u64, u64, u64) {
        let (mut owners, mut decode, mut width_one, mut split_verify, mut prefill_tokens) =
            (0u64, 0u64, 0u64, 0u64, 0u64);
        for (action, &tokens) in self.per_rank_actions.iter().zip(&self.local_live_tokens) {
            match action {
                DpEpRankAction::Prefill(_) | DpEpRankAction::PackedPrefill(_) => {
                    owners += 1;
                    let tokens = u64::try_from(tokens).unwrap_or(u64::MAX);
                    prefill_tokens = prefill_tokens.saturating_add(tokens);
                }
                DpEpRankAction::Decode(_) => decode += 1,
                DpEpRankAction::SpecWidthOne(_) => width_one += 1,
                DpEpRankAction::SplitVerify { .. } => split_verify += 1,
                DpEpRankAction::ZeroLive(_) => {}
            }
        }
        let hidden = if decode + width_one + split_verify > 0 {
            prefill_tokens
        } else {
            0
        };
        (
            owners,
            decode,
            width_one,
            split_verify,
            prefill_tokens,
            hidden,
        )
    }

    /// `(owners, dense riders, width-one riders, prefill tokens, hidden
    /// tokens)` folded over the elected per-rank actions.
    ///
    /// The signed `ep_hetero_recv_tokens` budget only pays when an owner
    /// exists and a rider rides it: [`crate::rank_group::try_decide_hetero_prefill`]
    /// elects the prefill owner and pass 2 then offers the leftover to sibling
    /// `Decode`/`SpecWidthOne` ranks (`FullMainOnly` only), optionally upgraded
    /// to full-width `SplitVerify` in [`DpEpStepKind::HeteroSplit`]. Hidden
    /// tokens are the owners' prefill tokens in such a step; a prefill whose
    /// siblings are all zero-live stalls the world exactly as a homogeneous
    /// step does, and a step without an owner is decode-width mixing with
    /// nothing to hide.
    #[cfg(test)]
    pub(crate) fn hetero_work(&self) -> (u64, u64, u64, u64, u64) {
        let (owners, decode, width_one, _split_verify, prefill_tokens, hidden) =
            self.hetero_work_detailed();
        (owners, decode, width_one, prefill_tokens, hidden)
    }

    /// `(carries a prefill action, a sibling rides decode/spec/split in this step)`.
    #[cfg(test)]
    pub(crate) fn hetero_prefill_shape(&self) -> (bool, bool) {
        let (owners, decode, width_one, split_verify, _, _) = self.hetero_work_detailed();
        (owners > 0, decode + width_one + split_verify > 0)
    }

    /// `(prefill tokens in this step, of those hidden behind a riding decode)`.
    ///
    /// Step counts alone cannot tell a 128-token terminal tail from a
    /// 4,096-token chunk. A ladder compares the second number with the
    /// receipt's uncached suffix tokens to price what the signed
    /// `ep_hetero_recv_tokens` budget actually hides.
    #[cfg(test)]
    pub(crate) fn hetero_prefill_tokens(&self) -> (u64, u64) {
        let (_, _, _, prefill, hidden) = self.hetero_work();
        (prefill, hidden)
    }
}

/// Per-step witness retained by the lockstep integration tests.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DpEpStepRecord {
    pub(crate) generation: u64,
    pub(crate) kind: DpEpStepKind,
    pub(crate) graph: String,
    pub(crate) active_ranks: usize,
    pub(crate) idle_ranks: usize,
    pub(crate) local_live_tokens: Vec<usize>,
}

/// Cumulative DP-EP lockstep step & zero-live participation telemetry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct DpEpStepTelemetry {
    pub(crate) prefill_steps: u64,
    pub(crate) packed_prefill_steps: u64,
    pub(crate) cp4_prefill_steps: u64,
    pub(crate) cp2_prefill_steps: u64,
    pub(crate) cp_prefill_tokens: u64,
    /// Lockstep DP-EP waves executing at least one wide `coexec_prefill{T}`
    /// rank action (elastic PD co-execution alongside sibling decode / split
    /// verify).
    pub(crate) coexec_prefill_steps: u64,
    /// Total live prefill tokens advanced by wide `coexec_prefill{T}` actions
    /// across all ranks.
    pub(crate) coexec_prefill_tokens: u64,
    pub(crate) single_owner_prefill_steps: u64,
    pub(crate) zero_live_prefill_participants: u64,
    pub(crate) upcast_prefill_steps: u64,
    pub(crate) upcast_refused_steps: u64,
    pub(crate) spec_steps: u64,
    pub(crate) decode_steps: u64,
    pub(crate) hetero_steps: u64,
    /// Two-phase full-width [`DpEpStepKind::HeteroSplit`] overlap waves.
    pub(crate) hetero_split_steps: u64,
    /// [`Self::hetero_steps`] whose elected step carries a prefill action. This
    /// is the first half of the signed `ep_hetero_recv_tokens` funnel: a signed
    /// budget that never elects a prefill-anchored heterogeneous step cannot
    /// have hidden any suffix prefill behind decode.
    pub(crate) hetero_prefill_steps: u64,
    /// [`Self::hetero_prefill_steps`] that also run a sibling's dense decode or
    /// width-one speculative lane. Only these steps actually overlap suffix
    /// prefill with decode; a prefill step whose siblings are all zero-live
    /// stalls the world exactly as a homogeneous one does. The three counts
    /// (`hetero_steps >= hetero_prefill_steps >= hetero_prefill_decode_steps`)
    /// separate "no overlap attempt", "overlap attempt with no decode riding",
    /// and "overlap achieved".
    pub(crate) hetero_prefill_decode_steps: u64,
    /// Rank participations running dense decode beside a prefill owner.
    pub(crate) hetero_decode_participants: u64,
    /// Rank participations running width-one speculation beside a prefill
    /// owner.
    pub(crate) hetero_width_one_participants: u64,
    /// Rank participations running full-width split verification beside a
    /// prefill owner inside [`DpEpStepKind::HeteroSplit`].
    pub(crate) hetero_split_verify_participants: u64,
    /// Rank participations whose single-strip dense decode fitted the EP strip
    /// but was refused only for lack of budget inside a step that still ran
    /// heterogeneously. A count that grows with load is the readout that
    /// justifies a larger budget on the next export.
    pub(crate) hetero_parked_decode_participants: u64,
    /// Prefill tokens carried by [`Self::hetero_prefill_steps`]. The suffix
    /// ladder's own uncached token count is the denominator a ladder reader
    /// needs: a large step count over tiny terminal tails moves no time.
    pub(crate) hetero_prefill_tokens: u64,
    /// Of [`Self::hetero_prefill_tokens`], the tokens in steps that also run a
    /// sibling `Decode`/`SpecWidthOne` lane — the prefill work actually hidden
    /// behind decode. Always `<= hetero_prefill_tokens`.
    pub(crate) hetero_overlap_tokens: u64,
    pub(crate) zero_live_participants: u64,
    pub(crate) rank_local_launches: u64,
    pub(crate) mid_wave_joins: u64,
    #[cfg(test)]
    pub(crate) recent_steps: Vec<DpEpStepRecord>,
    #[cfg(test)]
    pub(crate) recent_local_graphs: Vec<String>,
}

#[cfg(test)]
const DP_EP_RECENT_STEP_LIMIT: usize = 256;

#[inline]
fn saturating_fetch_add(counter: &AtomicU64, delta: u64) {
    if delta == 0 {
        return;
    }
    let _ = counter.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
        Some(cur.saturating_add(delta))
    });
}

#[derive(Default)]
struct DpEpAtomicTelemetry {
    prefill_steps: AtomicU64,
    packed_prefill_steps: AtomicU64,
    cp4_prefill_steps: AtomicU64,
    cp2_prefill_steps: AtomicU64,
    cp_prefill_tokens: AtomicU64,
    coexec_prefill_steps: AtomicU64,
    coexec_prefill_tokens: AtomicU64,
    single_owner_prefill_steps: AtomicU64,
    zero_live_prefill_participants: AtomicU64,
    upcast_prefill_steps: AtomicU64,
    upcast_refused_steps: AtomicU64,
    spec_steps: AtomicU64,
    decode_steps: AtomicU64,
    hetero_steps: AtomicU64,
    hetero_split_steps: AtomicU64,
    hetero_prefill_steps: AtomicU64,
    hetero_prefill_decode_steps: AtomicU64,
    hetero_decode_participants: AtomicU64,
    hetero_width_one_participants: AtomicU64,
    hetero_split_verify_participants: AtomicU64,
    hetero_parked_decode_participants: AtomicU64,
    hetero_prefill_tokens: AtomicU64,
    hetero_overlap_tokens: AtomicU64,
    zero_live_participants: AtomicU64,
    rank_local_launches: AtomicU64,
    mid_wave_joins: AtomicU64,
}

impl DpEpAtomicTelemetry {
    fn record_hetero_step(&self, decision: &DpEpStepDecision) {
        let (owners, decode, width_one, split_verify, prefill_tokens, hidden) =
            decision.hetero_work_detailed();
        if owners == 0 {
            return;
        }
        self.hetero_prefill_steps.fetch_add(1, Ordering::Relaxed);
        self.hetero_prefill_decode_steps.fetch_add(
            u64::from(decode + width_one + split_verify > 0),
            Ordering::Relaxed,
        );
        self.hetero_decode_participants
            .fetch_add(decode, Ordering::Relaxed);
        self.hetero_width_one_participants
            .fetch_add(width_one, Ordering::Relaxed);
        self.hetero_split_verify_participants
            .fetch_add(split_verify, Ordering::Relaxed);
        saturating_fetch_add(
            &self.hetero_parked_decode_participants,
            u64::try_from(decision.hetero_parked_decode).unwrap_or(u64::MAX),
        );
        saturating_fetch_add(&self.hetero_prefill_tokens, prefill_tokens);
        saturating_fetch_add(&self.hetero_overlap_tokens, hidden);
        let mut coexec_owners = 0u64;
        let mut coexec_tokens = 0u64;
        for (action, &tokens) in decision
            .per_rank_actions
            .iter()
            .zip(&decision.local_live_tokens)
        {
            if matches!(
                action,
                DpEpRankAction::Prefill(g) if crate::prefill_policy::is_coexec_prefill(g)
                    || crate::prefill_policy::is_coexec_cp2_prefill(g)
            ) {
                coexec_owners += 1;
                coexec_tokens =
                    coexec_tokens.saturating_add(u64::try_from(tokens).unwrap_or(u64::MAX));
            }
        }
        if coexec_owners > 0 {
            self.coexec_prefill_steps.fetch_add(1, Ordering::Relaxed);
            saturating_fetch_add(&self.coexec_prefill_tokens, coexec_tokens);
        }
    }

    fn snapshot(&self) -> DpEpStepTelemetry {
        DpEpStepTelemetry {
            prefill_steps: self.prefill_steps.load(Ordering::Relaxed),
            packed_prefill_steps: self.packed_prefill_steps.load(Ordering::Relaxed),
            cp4_prefill_steps: self.cp4_prefill_steps.load(Ordering::Relaxed),
            cp2_prefill_steps: self.cp2_prefill_steps.load(Ordering::Relaxed),
            cp_prefill_tokens: self.cp_prefill_tokens.load(Ordering::Relaxed),
            coexec_prefill_steps: self.coexec_prefill_steps.load(Ordering::Relaxed),
            coexec_prefill_tokens: self.coexec_prefill_tokens.load(Ordering::Relaxed),
            single_owner_prefill_steps: self.single_owner_prefill_steps.load(Ordering::Relaxed),
            zero_live_prefill_participants: self
                .zero_live_prefill_participants
                .load(Ordering::Relaxed),
            upcast_prefill_steps: self.upcast_prefill_steps.load(Ordering::Relaxed),
            upcast_refused_steps: self.upcast_refused_steps.load(Ordering::Relaxed),
            spec_steps: self.spec_steps.load(Ordering::Relaxed),
            decode_steps: self.decode_steps.load(Ordering::Relaxed),
            hetero_steps: self.hetero_steps.load(Ordering::Relaxed),
            hetero_split_steps: self.hetero_split_steps.load(Ordering::Relaxed),
            hetero_prefill_steps: self.hetero_prefill_steps.load(Ordering::Relaxed),
            hetero_prefill_decode_steps: self.hetero_prefill_decode_steps.load(Ordering::Relaxed),
            hetero_decode_participants: self.hetero_decode_participants.load(Ordering::Relaxed),
            hetero_width_one_participants: self
                .hetero_width_one_participants
                .load(Ordering::Relaxed),
            hetero_split_verify_participants: self
                .hetero_split_verify_participants
                .load(Ordering::Relaxed),
            hetero_parked_decode_participants: self
                .hetero_parked_decode_participants
                .load(Ordering::Relaxed),
            hetero_prefill_tokens: self.hetero_prefill_tokens.load(Ordering::Relaxed),
            hetero_overlap_tokens: self.hetero_overlap_tokens.load(Ordering::Relaxed),
            zero_live_participants: self.zero_live_participants.load(Ordering::Relaxed),
            rank_local_launches: self.rank_local_launches.load(Ordering::Relaxed),
            mid_wave_joins: self.mid_wave_joins.load(Ordering::Relaxed),
            #[cfg(test)]
            recent_steps: Vec::new(),
            #[cfg(test)]
            recent_local_graphs: Vec::new(),
        }
    }
}

pub(super) fn dp_ep_step_fingerprint(
    step_tag: usize,
    world_step: u64,
    graph: &str,
    local_live_tokens: &[usize],
) -> ember_cuda::BatchFingerprint {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in graph.as_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let mut hasher = ember_cuda::BatchGroupHasher::new();
    hasher.push(step_tag);
    hasher.push((world_step & 0xffff_ffff) as usize);
    hasher.push(((world_step >> 32) & 0xffff_ffff) as usize);
    hasher.push((hash & 0xffff_ffff) as usize);
    hasher.push(((hash >> 32) & 0xffff_ffff) as usize);
    let mut active_mask: usize = 0;
    let mut total_live: usize = 0;
    for (rank, &toks) in local_live_tokens.iter().enumerate() {
        if toks > 0 && rank < usize::BITS as usize {
            active_mask |= 1usize << rank;
        }
        total_live = total_live.saturating_add(toks);
        hasher.push(toks);
    }
    hasher.push(active_mask);
    hasher.finish_with_slots(total_live, &[])
}

/// Try to form a heterogeneous dense decode step (`FullMainOnly`) when
/// `ep_hetero_recv_tokens > 0` and ranks carry different active decode widths
/// (e.g. `decode16` on rank 0, `decode1` on rank 1, zero-live `decode1` on
/// ranks 2-3).
fn try_decide_hetero_decode(
    reports: &[DpEpRankStepReport],
    generation: u64,
    world_step: u64,
    winner_graph: &str,
    hetero_cap: usize,
    strip_policy: EpStripPolicy,
) -> Option<DpEpStepDecision> {
    if hetero_cap == 0 {
        return None;
    }
    let rank_graphs = reports.iter().map(|r| {
        let graph = if r.decode_lanes > 0 {
            r.decode_graph.as_deref()
        } else {
            Some(
                r.zero_live_full_main_graph
                    .as_deref()
                    .unwrap_or(winner_graph),
            )
        };
        (r, graph)
    });
    // Equal graph names use the homogeneous gate. Check the borrowed names
    // before allocating and then discarding a candidate action for every rank.
    if rank_graphs.clone().all(|(_, g)| g == Some(winner_graph)) {
        return None;
    }
    let world = reports.len();
    let mut per_rank_actions = Vec::with_capacity(world);
    let mut local_live_tokens = Vec::with_capacity(world);
    let mut total_live = 0usize;
    for (r, graph) in rank_graphs {
        let graph = graph?;
        if r.decode_lanes > 0 {
            let toks = r.decode_tokens.max(r.decode_lanes);
            if !strip_policy.is_single_strip_non_prefill(toks) {
                return None;
            }
            total_live = total_live.saturating_add(toks);
            if total_live > hetero_cap {
                return None;
            }
            per_rank_actions.push(DpEpRankAction::Decode(graph.to_owned()));
            local_live_tokens.push(toks);
        } else {
            per_rank_actions.push(DpEpRankAction::ZeroLive(graph.to_owned()));
            local_live_tokens.push(0);
        }
    }
    let gate_label = format!(
        "hetero:{}",
        per_rank_actions
            .iter()
            .map(DpEpRankAction::graph)
            .collect::<Vec<_>>()
            .join("|")
    );
    let active_ranks = local_live_tokens.iter().map(|&t| t > 0).collect();
    let fingerprint = dp_ep_step_fingerprint(5, world_step, &gate_label, &local_live_tokens);
    Some(DpEpStepDecision {
        kind: DpEpStepKind::HeteroMain,
        generation,
        world_step,
        graph: gate_label,
        per_rank_actions,
        local_live_tokens,
        active_ranks,
        fingerprint,
        split_midpoint_verify: None,
        hetero_parked_decode: 0,
        fleet_live_lanes: 0,
        hetero_split: None,
        cp_prefill: None,
    })
}

fn dp_ep_hetero_cap(reports: &[DpEpRankStepReport]) -> usize {
    reports
        .iter()
        .map(|r| r.ep_hetero_recv_tokens)
        .min()
        .unwrap_or(0)
}

fn decide_dp_ep_prefill_step(
    reports: &[DpEpRankStepReport],
    generation: u64,
    world_step: u64,
    policy: Option<&mut crate::dp_ep_spec_policy::DpEpSpecPolicy>,
) -> Option<DpEpStepDecision> {
    let mut policy = policy;
    let hetero_cap = dp_ep_hetero_cap(reports);
    // A masked owner cannot co-launch width-one decode with peer prefill.
    // A mixed turn resets the world streak, but still ages this owner.
    if reports.iter().any(|r| {
        r.continuous
            && r.masked_verifiers.is_some()
            && r.spec_lanes > 0
            && r.split_tokens > 0
            && r.masked_prefill_streak >= crate::dp_ep_schedule::DP_EP_MAX_PREFILL_STREAK
    }) {
        if let Some(decode) = decide_dp_ep_decode_step(
            reports,
            generation,
            world_step,
            DecodeTurn::MaskedDue,
            policy.as_deref_mut(),
        ) {
            return Some(decode);
        }
    }
    let strip_policy = EpStripPolicy::from_reports(reports);
    let any_hetero_budget = hetero_cap > 0 || strip_policy.ep_tbo_hetero_recv_tokens > 0;
    let mut elected = crate::dp_ep_schedule::elect_dp_ep_prefill(
        reports,
        hetero_cap.max(strip_policy.ep_tbo_hetero_recv_tokens),
    )?;
    let hetero = match &elected {
        crate::dp_ep_schedule::ElectedDpEpPrefill::Single {
            graph,
            capacity,
            complete,
            ..
        } if any_hetero_budget => try_decide_hetero_prefill(
            reports,
            generation,
            world_step,
            graph,
            *capacity,
            *complete,
            hetero_cap,
            strip_policy,
        ),
        crate::dp_ep_schedule::ElectedDpEpPrefill::Packed {
            graph,
            local_live_tokens,
        } if any_hetero_budget => try_decide_hetero_packed_prefill(
            reports,
            generation,
            world_step,
            graph,
            local_live_tokens,
            hetero_cap,
            strip_policy,
        ),
        _ => None,
    };
    let mut hetero = if hetero_cap > 0 {
        split_grammar::try_upgrade_hetero_to_split(
            reports,
            &elected,
            hetero,
            generation,
            world_step,
            hetero_cap,
            strip_policy.ep_ping_pong,
        )
    } else {
        hetero
    };
    let elected_is_full_main = match &elected {
        crate::dp_ep_schedule::ElectedDpEpPrefill::Single { complete, .. } => *complete,
        crate::dp_ep_schedule::ElectedDpEpPrefill::Packed { graph, .. } => {
            crate::prefill_policy::is_terminal_prefill(graph)
        }
    };
    // Native single-strip terminals already overlap decode. A clamped native
    // terminal may have no mixed strip at all; only a signed terminal offer
    // opens that additional path, never a legacy prefix alone.
    let needs_coexec = match &elected {
        crate::dp_ep_schedule::ElectedDpEpPrefill::Single {
            graph, capacity, ..
        } => {
            !elected_is_full_main
                || match strip_policy.prefill_strips_for_graph(graph, *capacity) {
                    Some(2) => true,
                    None => reports.iter().any(|r| {
                        r.coexec_prefill_candidates
                            .iter()
                            .any(|c| crate::prefill_policy::is_coexec_terminal_prefill(&c.graph))
                    }),
                    _ => false,
                }
        }
        crate::dp_ep_schedule::ElectedDpEpPrefill::Packed { graph, .. } => {
            let elected_cap = reports.iter().find_map(|r| {
                r.packed_prefill
                    .as_ref()
                    .filter(|p| p.graph == *graph)
                    .map(|p| p.capacity as usize)
                    .or_else(|| {
                        r.packed_prefill_candidates
                            .iter()
                            .find(|c| c.graph == *graph)
                            .map(|c| c.capacity)
                    })
            });
            elected_cap.is_none_or(|cap| {
                !elected_is_full_main
                    || strip_policy.prefill_strips_for_graph(graph, cap) != Some(1)
            }) && reports.iter().any(|r| {
                r.packed_prefill_candidates.iter().any(|c| {
                    crate::prefill_policy::is_coexec_packed_terminal_prefill(&c.graph)
                        && strip_policy.prefill_strips_for_graph(&c.graph, c.capacity) == Some(1)
                })
            })
        }
    };
    let has_coexec_decode_partner = crate::dp_ep_schedule::has_runnable_decode(reports)
        || reports.iter().any(|r| {
            r.spec_lanes > 0
                && (r.spec_width_one_graph.is_some()
                    || r.hetero_split_verifiers
                        .as_ref()
                        .is_some_and(|v| !v.is_empty()))
        });
    let mixed_pair = if has_coexec_decode_partner && hetero_cap > 0 {
        cp_prefill::try_decide_coexec_cp2(
            reports,
            &elected,
            hetero.as_ref(),
            generation,
            world_step,
            hetero_cap,
            strip_policy,
        )
    } else {
        None
    };
    if let Some(pair) = mixed_pair {
        hetero = Some(pair);
    } else if needs_coexec
        && hetero_cap > 0
        && strip_policy.ep_coexec_prefill_max_tokens > 0
        && has_coexec_decode_partner
    {
        // Compute which ranks would already execute live prefill in the native
        // `EncoderOnly` / two-strip TBO wave. Only replace it with `coexec_prefill`
        // when `should_accept_coexec_prefill` confirms parallelism, token work
        // efficiency, and backlog safety (`Refs #2516`).
        let enc_live: &[usize] = match hetero.as_ref() {
            Some(h) => h.local_live_tokens.as_slice(),
            None => match &elected {
                crate::dp_ep_schedule::ElectedDpEpPrefill::Single {
                    local_live_tokens, ..
                }
                | crate::dp_ep_schedule::ElectedDpEpPrefill::Packed {
                    local_live_tokens, ..
                } => local_live_tokens.as_slice(),
            },
        };
        let has_zero_live_decode_sibling = reports.iter().enumerate().any(|(rank, r)| {
            enc_live.get(rank).copied().unwrap_or(0) == 0
                && ((r.decode_lanes > 0 && r.decode_graph.is_some())
                    || (r.spec_lanes > 0
                        && (r.spec_graph.is_some()
                            || r.spec_width_one_graph.is_some()
                            || r.hetero_split_verifiers
                                .as_ref()
                                .is_some_and(|v| !v.is_empty()))))
        });
        if has_zero_live_decode_sibling {
            let coexec_candidate = match &elected {
                crate::dp_ep_schedule::ElectedDpEpPrefill::Single { .. } => {
                    try_decide_coexec_prefill(
                        reports,
                        enc_live,
                        generation,
                        world_step,
                        hetero_cap,
                        strip_policy,
                    )
                }
                crate::dp_ep_schedule::ElectedDpEpPrefill::Packed { .. } => {
                    try_decide_coexec_packed_prefill(
                        reports,
                        enc_live,
                        generation,
                        world_step,
                        hetero_cap,
                        strip_policy,
                    )
                }
            };
            if let Some((coexec_elected, coexec_base)) = coexec_candidate {
                let coexec_upgraded = split_grammar::try_upgrade_hetero_to_split(
                    reports,
                    &coexec_elected,
                    coexec_base,
                    generation,
                    world_step,
                    hetero_cap,
                    strip_policy.ep_ping_pong,
                );
                let accept_coexec = coexec_upgraded.as_ref().is_some_and(|d| {
                    should_accept_coexec_prefill(reports, enc_live, d, strip_policy)
                });
                if accept_coexec {
                    elected = coexec_elected;
                    hetero = coexec_upgraded;
                }
            }
        }
    }
    // When an `EncoderOnly` wave does NOT overlap any active sibling decode /
    // spec / co-execution step and 50–75% of GPUs would sit `ZeroLive` idle
    // (whether homogeneous `Prefill` or `HeteroMain` with `ZeroLive("prefill128")`
    // helpers), try upgrading to lockstep `CP4-EP4` (`C=1`) or `DP2-CP2-EP4`
    // (`C=2`) context-parallel prefill.
    let hetero_has_overlap_or_coexec = hetero.as_ref().is_some_and(|d| {
        d.per_rank_actions.iter().any(|a| {
            matches!(
                a,
                DpEpRankAction::Decode(_)
                    | DpEpRankAction::SpecWidthOne(_)
                    | DpEpRankAction::SplitVerify { .. }
            ) || matches!(
                a,
                DpEpRankAction::Prefill(g) if crate::prefill_policy::is_coexec_prefill(g)
            )
        })
    });
    if !elected_is_full_main && !hetero_has_overlap_or_coexec {
        let enc_live: &[usize] = match hetero.as_ref() {
            Some(h) => h.local_live_tokens.as_slice(),
            None => match &elected {
                crate::dp_ep_schedule::ElectedDpEpPrefill::Single {
                    local_live_tokens, ..
                }
                | crate::dp_ep_schedule::ElectedDpEpPrefill::Packed {
                    local_live_tokens, ..
                } => local_live_tokens.as_slice(),
            },
        };
        if let Some(cp_decision) =
            cp_prefill::try_decide_cp_prefill(reports, enc_live, generation, world_step)
        {
            // `DP2-CP2` (`cp2_prefill{4096,8192}`) may execute on a decode-free
            // pair while the sibling pair holds parked active decoders. Enforce
            // continuous prefill-vs-decode deferral (`#2516 c141094`) so heavy
            // CP prefill chunks cannot starve sibling decoders across a whole
            // cold prompt.
            let defer_cp = reports
                .iter()
                .any(|r| r.continuous && (r.decode_lanes > 0 || r.spec_lanes > 0))
                && (reports.iter().any(|r| r.prefill_streak >= 1)
                    || crate::dp_ep_schedule::should_defer_hetero_prefill(
                        reports,
                        &elected,
                        hetero.as_ref(),
                    ));
            if defer_cp {
                if let Some(decode) = decide_dp_ep_decode_step(
                    reports,
                    generation,
                    world_step,
                    DecodeTurn::FleetDue,
                    policy,
                ) {
                    return Some(decode);
                }
            }
            return Some(cp_decision);
        }
    }
    if any_hetero_budget {
        if crate::dp_ep_schedule::should_defer_hetero_prefill(reports, &elected, hetero.as_ref()) {
            if let Some(decode) = decide_dp_ep_decode_step(
                reports,
                generation,
                world_step,
                DecodeTurn::FleetDue,
                policy,
            ) {
                return Some(decode);
            }
        }
        if hetero.is_some() {
            return hetero;
        }
    } else if crate::dp_ep_schedule::should_defer_continuous_prefill_elected(
        reports, &elected, hetero_cap,
    ) {
        return None;
    }
    let (kind, tag, graph, local_live_tokens) = match elected {
        crate::dp_ep_schedule::ElectedDpEpPrefill::Packed {
            graph,
            local_live_tokens,
        } => (DpEpStepKind::PackedPrefill, 4, graph, local_live_tokens),
        crate::dp_ep_schedule::ElectedDpEpPrefill::Single {
            graph,
            local_live_tokens,
            ..
        } => (DpEpStepKind::Prefill, 1, graph, local_live_tokens),
    };
    let active_ranks = local_live_tokens.iter().map(|&t| t > 0).collect();
    let fingerprint = dp_ep_step_fingerprint(tag, world_step, &graph, &local_live_tokens);
    Some(DpEpStepDecision {
        kind,
        generation,
        world_step,
        graph,
        per_rank_actions: Vec::new(),
        local_live_tokens,
        active_ranks,
        fingerprint,
        split_midpoint_verify: None,
        hetero_parked_decode: 0,
        fleet_live_lanes: 0,
        hetero_split: None,
        cp_prefill: None,
    })
}

pub(crate) fn decide_dp_ep_step(reports: &[DpEpRankStepReport]) -> DpEpStepDecision {
    if let Some(tracker) = reports
        .iter()
        .find_map(|r| r.dp_ep_graph_durations.as_ref())
    {
        let mut guard = tracker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.drain_staged();
    }
    let mut policy_guard = reports
        .iter()
        .any(|r| r.last_spec_obs.is_some())
        .then(|| reports.iter().find_map(|r| r.spec_policy.as_ref()))
        .flatten()
        .map(|policy| {
            let mut guard = policy
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.ingest_observations(reports);
            guard
        });
    let generation = reports.first().map_or(0, |r| r.generation);
    let world_step = reports.first().map_or(0, |r| r.world_step);
    let world = reports.len();

    // A packed piggyback cannot trigger a collective on its own. Without a
    // trigger or single-lane offer, skip prefill election and coalescing.
    if reports
        .iter()
        .any(|r| r.packed_prefill.is_some() || !r.prefill_candidates.is_empty())
    {
        if let Some(mut decision) =
            decide_dp_ep_prefill_step(reports, generation, world_step, policy_guard.as_deref_mut())
        {
            if decision.fleet_live_lanes == 0
                && matches!(
                    decision.kind,
                    DpEpStepKind::Prefill
                        | DpEpStepKind::PackedPrefill
                        | DpEpStepKind::HeteroMain
                        | DpEpStepKind::HeteroSplit
                )
            {
                decision.fleet_live_lanes = reports
                    .iter()
                    .map(|r| r.spec_lanes.saturating_add(r.decode_lanes))
                    .sum();
            }
            return decision;
        }
    }

    if let Some(decode) = decide_dp_ep_decode_step(
        reports,
        generation,
        world_step,
        DecodeTurn::NoPrefill,
        policy_guard.as_deref_mut(),
    ) {
        return decode;
    }
    drop(policy_guard);

    // 5. All `W` ranks have zero active work. Keep the epoch alive whenever any
    //    rank still has a deferred host-tier KV restore streaming; otherwise in
    //    continuous refill mode check `dp_ep_epoch` atomically under its mutex
    //    so in-flight mid-wave joins never miss the epoch.
    if reports.iter().any(|r| r.pending_host_returns > 0) {
        return DpEpStepDecision {
            kind: DpEpStepKind::WaitHostReturn,
            generation,
            world_step,
            graph: String::new(),
            per_rank_actions: Vec::new(),
            local_live_tokens: vec![0; world],
            active_ranks: vec![false; world],
            fingerprint: ember_cuda::BatchFingerprint::unshaped(),
            split_midpoint_verify: None,
            hetero_parked_decode: 0,
            fleet_live_lanes: 0,
            hetero_split: None,
            cp_prefill: None,
        };
    }
    let continuous = reports.iter().any(|r| r.continuous);
    if continuous && reports.iter().any(|r| r.deferred_joins > 0) {
        return DpEpStepDecision {
            kind: DpEpStepKind::WaitJoin,
            generation,
            world_step,
            graph: String::new(),
            per_rank_actions: Vec::new(),
            local_live_tokens: vec![0; world],
            active_ranks: vec![false; world],
            fingerprint: ember_cuda::BatchFingerprint::unshaped(),
            split_midpoint_verify: None,
            hetero_parked_decode: 0,
            fleet_live_lanes: 0,
            hetero_split: None,
            cp_prefill: None,
        };
    }
    if let Some(sync) = reports.iter().find_map(|r| r.epoch_sync.as_ref()) {
        let mut inner = sync
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if continuous && inner.pending_joins.iter().any(|set| !set.is_empty()) {
            return DpEpStepDecision {
                kind: DpEpStepKind::WaitJoin,
                generation,
                world_step,
                graph: String::new(),
                per_rank_actions: Vec::new(),
                local_live_tokens: vec![0; world],
                active_ranks: vec![false; world],
                fingerprint: ember_cuda::BatchFingerprint::unshaped(),
                split_midpoint_verify: None,
                hetero_parked_decode: 0,
                fleet_live_lanes: 0,
                hetero_split: None,
                cp_prefill: None,
            };
        }
        // Reset dual-mode cleanly back to Narrow before releasing `active_wave`
        // so a steady-wide epoch that bypassed `dual_mode_step_turn` cannot
        // leave `ExecutionMode::Wide` visible to the next wave's admission.
        if let Some(dm) = reports.iter().find_map(|r| r.dual_mode.as_ref()) {
            dm.reset_to_narrow_on_idle();
        }
        if inner.active_wave == Some(generation) {
            inner.active_wave = None;
            sync.active.store(false, Ordering::Release);
            sync.pending_join_count.store(0, Ordering::Release);
            sync.cv.notify_all();
        }
    } else if let Some(dm) = reports.iter().find_map(|r| r.dual_mode.as_ref()) {
        dm.reset_to_narrow_on_idle();
    }

    DpEpStepDecision {
        kind: DpEpStepKind::Done,
        generation,
        world_step,
        graph: String::new(),
        per_rank_actions: Vec::new(),
        local_live_tokens: vec![0; world],
        active_ranks: vec![false; world],
        fingerprint: ember_cuda::BatchFingerprint::unshaped(),
        split_midpoint_verify: None,
        hetero_parked_decode: 0,
        fleet_live_lanes: 0,
        hetero_split: None,
        cp_prefill: None,
    }
}

/// RAII lane reservation on one DP rank; releases the active lane slot on drop.
pub(crate) struct DpLaneLease {
    world: Arc<RankWorld>,
    rank: usize,
    prefix_hash: Option<u64>,
}

impl DpLaneLease {
    #[must_use]
    pub(crate) fn rank(&self) -> usize {
        self.rank
    }
}

impl Drop for DpLaneLease {
    fn drop(&mut self) {
        if let Some(router) = self.world.dp_ep_router.get() {
            router
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .release_with_hash(self.rank, self.prefix_hash);
        }
    }
}

/// RAII accounting guard attached to a [`crate::serve::lanes::Live`]'s
/// `LaneSink` once live Wide P2P rebalancing moves it off its admission rank
/// (`origin_rank`) onto `current_rank`. Reverts `current_rank -> origin_rank`
/// on drop right before closing the TCP socket triggers `DpLaneLease::drop`.
pub(crate) struct MigratedRankGuard {
    world: Arc<RankWorld>,
    origin_rank: usize,
    current_rank: usize,
}

impl MigratedRankGuard {
    pub(crate) fn new(world: Arc<RankWorld>, origin_rank: usize, dst_rank: usize) -> Self {
        world.dp_ep_transfer_migrated_lane(origin_rank, dst_rank, true);
        Self {
            world,
            origin_rank,
            current_rank: dst_rank,
        }
    }

    pub(crate) fn move_to(&mut self, dst_rank: usize) {
        if self.current_rank == dst_rank {
            return;
        }
        self.world
            .dp_ep_transfer_migrated_lane(self.current_rank, dst_rank, false);
        self.current_rank = dst_rank;
    }
}

impl Drop for MigratedRankGuard {
    fn drop(&mut self) {
        self.world
            .dp_ep_revert_migrated_lane(self.current_rank, self.origin_rank);
    }
}

/// Point-in-time snapshot of the DP-EP rank router for `/health` telemetry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DpEpRouterSnapshot {
    pub(crate) active_lanes: Vec<usize>,
    pub(crate) wide_batch_buckets: Vec<usize>,
    pub(crate) stats: crate::dp_ep_router::AssignStats,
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
    /// O(1) hint into `rows` for the most recently updated `(lanes, shape)`.
    last_index: usize,
}

const PERF_META_VALID: u64 = 1 << 0;
const PERF_META_MULTI_ROW: u64 = 1 << 1;
const PERF_META_SHAPE_SHIFT: u32 = 2;
const PERF_META_SHAPE_MASK: u64 = 0b11;
const PERF_SHAPE_DENSE: u64 = 0;
const PERF_SHAPE_SPEC: u64 = 1;
const PERF_SHAPE_PREFILL: u64 = 2;
const PERF_SHAPE_WIDE: u64 = 3;
const PERF_META_LANES_SHIFT: u32 = 4;
const PERF_META_LANES_MASK: u64 = (1 << 12) - 1;
const PERF_META_BATCH_SHIFT: u32 = 16;
const PERF_META_WIDTH_SHIFT: u32 = 32;
const PERF_META_PACKED_SHIFT: u32 = 48;
const PERF_SEQLOCK_MAX_RETRIES: u32 = 64;

#[derive(Clone, Copy)]
struct PerfLatestSnapshot {
    multi_row: bool,
    cum_busy_us: u64,
    sample: crate::serve::PerfRow,
}

/// Wait-free single-cache-line (64-byte) seqlock mirror of one rank's latest
/// published per-round sample and cumulative `busy_us` for that `(lanes, shape)`
/// key.
///
/// `PERF_META` packs the signed extents but has no spare bit for the graph
/// family, so the family occupies its own word: the packed meta is unchanged
/// and a split verifier/proposal still round-trips exactly to its own key.
///
/// Writers are serialized by the owning slot's `Mutex<RankPerfSlot>`.
/// Readers (`fold_perf_sample`) perform only plain atomic loads with Boehm
/// C++11/20 release/acquire fence pairing and never contend on the per-rank
/// mutex in the steady state.
#[repr(align(64))]
struct PerfSeqlock {
    /// Even = stable (`0` = never written), odd = writer updating payload.
    seq: AtomicU64,
    /// Packed `(packed:16 | width:16 | batch:16 | lanes:12 | shape:2 | multi:1 | valid:1)`.
    meta: AtomicU64,
    /// `ShapeFamily::code` for a speculative row; `0` (fused) for dense and
    /// prefill, whose shape has no family.
    family: AtomicU64,
    cum_busy_us: AtomicU64,
    rounds: AtomicU64,
    device_us: AtomicU64,
    wait_us: AtomicU64,
    wall_us: AtomicU64,
}

impl Default for PerfSeqlock {
    fn default() -> Self {
        Self {
            seq: AtomicU64::new(0),
            meta: AtomicU64::new(0),
            family: AtomicU64::new(0),
            cum_busy_us: AtomicU64::new(0),
            rounds: AtomicU64::new(0),
            device_us: AtomicU64::new(0),
            wait_us: AtomicU64::new(0),
            wall_us: AtomicU64::new(0),
        }
    }
}

impl PerfSeqlock {
    /// Publish the latest sample while holding `PaddedPerfSlot::state`.
    fn write(&self, sample: crate::serve::PerfRow, cum_busy_us: u64, multi_row: bool) {
        let meta = if sample.lanes > PERF_META_LANES_MASK as usize {
            PERF_META_VALID | (PERF_SHAPE_WIDE << PERF_META_SHAPE_SHIFT)
        } else {
            let packed_shape = match sample.shape {
                crate::serve::Shape::Dense => Some((PERF_SHAPE_DENSE, 0u64, 0u64, 0u64)),
                crate::serve::Shape::Prefill => Some((PERF_SHAPE_PREFILL, 0u64, 0u64, 0u64)),
                crate::serve::Shape::Spec(key) => {
                    if key.batch <= u16::MAX as usize
                        && key.width <= u16::MAX as usize
                        && key.packed <= u16::MAX as usize
                    {
                        Some((
                            PERF_SHAPE_SPEC,
                            key.batch as u64,
                            key.width as u64,
                            key.packed as u64,
                        ))
                    } else {
                        None
                    }
                }
            };
            match packed_shape {
                Some((tag, batch, width, packed)) => {
                    PERF_META_VALID
                        | if multi_row { PERF_META_MULTI_ROW } else { 0 }
                        | (tag << PERF_META_SHAPE_SHIFT)
                        | ((sample.lanes as u64) << PERF_META_LANES_SHIFT)
                        | (batch << PERF_META_BATCH_SHIFT)
                        | (width << PERF_META_WIDTH_SHIFT)
                        | (packed << PERF_META_PACKED_SHIFT)
                }
                None => PERF_META_VALID | (PERF_SHAPE_WIDE << PERF_META_SHAPE_SHIFT),
            }
        };

        let family = match sample.shape {
            crate::serve::Shape::Spec(key) => key.family.code(),
            crate::serve::Shape::Dense | crate::serve::Shape::Prefill => 0,
        };

        let s = self.seq.load(Ordering::Relaxed);
        self.seq.store(s.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);
        self.meta.store(meta, Ordering::Relaxed);
        self.family.store(family, Ordering::Relaxed);
        self.cum_busy_us.store(cum_busy_us, Ordering::Relaxed);
        self.rounds.store(sample.rounds, Ordering::Relaxed);
        self.device_us.store(sample.device_us, Ordering::Relaxed);
        self.wait_us.store(sample.wait_us, Ordering::Relaxed);
        self.wall_us.store(sample.wall_us, Ordering::Relaxed);
        self.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    /// Lock-free snapshot of the rank's latest published row.
    ///
    /// Returns `Ok(None)` when the rank has never published a row,
    /// `Ok(Some(snap))` on a consistent lock-free read, or `Err(())` when
    /// fallback to `PaddedPerfSlot::state` is needed (oversized key or
    /// sustained writer contention past `PERF_SEQLOCK_MAX_RETRIES`).
    fn try_read(&self) -> Result<Option<PerfLatestSnapshot>, ()> {
        for _ in 0..PERF_SEQLOCK_MAX_RETRIES {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 == 0 {
                return Ok(None);
            }
            if (s1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let meta = self.meta.load(Ordering::Relaxed);
            let family = self.family.load(Ordering::Relaxed);
            let cum_busy_us = self.cum_busy_us.load(Ordering::Relaxed);
            let rounds = self.rounds.load(Ordering::Relaxed);
            let device_us = self.device_us.load(Ordering::Relaxed);
            let wait_us = self.wait_us.load(Ordering::Relaxed);
            let wall_us = self.wall_us.load(Ordering::Relaxed);
            fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Relaxed);
            if s1 != s2 {
                std::hint::spin_loop();
                continue;
            }
            if (meta & PERF_META_VALID) == 0 {
                return Ok(None);
            }
            let lanes = ((meta >> PERF_META_LANES_SHIFT) & PERF_META_LANES_MASK) as usize;
            let shape = match (meta >> PERF_META_SHAPE_SHIFT) & PERF_META_SHAPE_MASK {
                PERF_SHAPE_DENSE => crate::serve::Shape::Dense,
                PERF_SHAPE_PREFILL => crate::serve::Shape::Prefill,
                PERF_SHAPE_SPEC => {
                    let Some(family) = crate::serve::ShapeFamily::from_code(family) else {
                        return Err(());
                    };
                    crate::serve::Shape::split(
                        family,
                        ((meta >> PERF_META_BATCH_SHIFT) & 0xffff) as usize,
                        ((meta >> PERF_META_WIDTH_SHIFT) & 0xffff) as usize,
                        ((meta >> PERF_META_PACKED_SHIFT) & 0xffff) as usize,
                    )
                }
                _ => return Err(()),
            };
            return Ok(Some(PerfLatestSnapshot {
                multi_row: (meta & PERF_META_MULTI_ROW) != 0,
                cum_busy_us,
                sample: crate::serve::PerfRow {
                    lanes,
                    shape,
                    rounds,
                    device_us,
                    wait_us,
                    wall_us,
                },
            }));
        }
        Err(())
    }
}

/// Cache-line-padded per-rank state plus wait-free seqlock mirror so
/// converging TP ranks never contend when publishing or folding round timings.
#[repr(align(64))]
struct PaddedPerfSlot {
    state: Mutex<RankPerfSlot>,
    latest: PerfSeqlock,
}

impl Default for PaddedPerfSlot {
    fn default() -> Self {
        Self {
            state: Mutex::new(RankPerfSlot::default()),
            latest: PerfSeqlock::default(),
        }
    }
}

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
    /// Import an active ring entry during escalation to overflow mode.
    fn import_active(&mut self, key: u64, generation: u64, seen_mask: u64) {
        if self.len == self.entries.len() {
            let (old_key, old_gen, _) = self.entries[0];
            self.overflow.insert(old_key, old_gen);
            self.entries.copy_within(1.., 0);
            self.len -= 1;
        }
        self.entries[self.len] = (key, generation, seen_mask);
        self.len += 1;
    }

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

const PLAN_WAVE_RING_SLOTS: usize = 16;
const PLAN_WAVE_FAST_MAX_DEGREE: usize = 16;
const PLAN_WAVE_SEEN_MASK: u64 = (1u64 << PLAN_WAVE_FAST_MAX_DEGREE) - 1;
const PLAN_WAVE_PHASE_SHIFT: u32 = 16;
const PLAN_WAVE_PHASE_MASK: u64 = 0b11 << PLAN_WAVE_PHASE_SHIFT;
const PLAN_WAVE_PHASE_EMPTY: u64 = 0 << PLAN_WAVE_PHASE_SHIFT;
const PLAN_WAVE_PHASE_OPENING: u64 = 1 << PLAN_WAVE_PHASE_SHIFT;
const PLAN_WAVE_PHASE_ACTIVE: u64 = 2 << PLAN_WAVE_PHASE_SHIFT;
const PLAN_WAVE_PHASE_SEALED: u64 = 3 << PLAN_WAVE_PHASE_SHIFT;
const PLAN_WAVE_EPOCH_SHIFT: u32 = 18;

/// One direct-mapped cache-line-isolated slot of [`PlanWaveRing`].
///
/// `state` packs `(epoch: 46b | phase: 2b | seen_mask: 16b)` so each active
/// round's `(key, generation)` is immutable for its `epoch` and retirement
/// advances `epoch`, eliminating ABA without locks or `unsafe`.
#[repr(align(64))]
struct PlanWaveSlot {
    state: AtomicU64,
    key: AtomicU64,
    generation: AtomicU64,
}

impl PlanWaveSlot {
    fn new() -> Self {
        Self {
            state: AtomicU64::new(PLAN_WAVE_PHASE_EMPTY),
            key: AtomicU64::new(0),
            generation: AtomicU64::new(0),
        }
    }
}

/// Lock-free 16-slot direct-mapped atomic ring for `(plan_key, generation)`
/// wave-mismatch detection on the hot `plan_step` path, escalating to the
/// exact [`PlanWaveTable`] mutex fallback only on modulo-16 incomplete-round
/// collisions or worlds above 16 ranks.
struct PlanWaveRing {
    overflow_mode: AtomicBool,
    slots: [PlanWaveSlot; PLAN_WAVE_RING_SLOTS],
    overflow: Mutex<PlanWaveTable>,
}

impl Default for PlanWaveRing {
    fn default() -> Self {
        Self {
            overflow_mode: AtomicBool::new(false),
            slots: std::array::from_fn(|_| PlanWaveSlot::new()),
            overflow: Mutex::new(PlanWaveTable::default()),
        }
    }
}

impl PlanWaveRing {
    fn check_in(&self, rank: usize, degree: usize, key: u64, generation: u64) -> Result<(), u64> {
        if degree <= 1 {
            return Ok(());
        }
        if degree > PLAN_WAVE_FAST_MAX_DEGREE
            || rank >= degree
            || self.overflow_mode.load(Ordering::Acquire)
        {
            return self.check_in_overflow(rank, degree, key, generation);
        }
        let all_mask = if degree == PLAN_WAVE_FAST_MAX_DEGREE {
            PLAN_WAVE_SEEN_MASK
        } else {
            (1u64 << degree) - 1
        };
        let bit = 1u64 << rank;
        let slot = &self.slots[(key as usize) & (PLAN_WAVE_RING_SLOTS - 1)];
        loop {
            let s = slot.state.load(Ordering::Acquire);
            match s & PLAN_WAVE_PHASE_MASK {
                PLAN_WAVE_PHASE_SEALED => {
                    return self.check_in_overflow(rank, degree, key, generation);
                }
                PLAN_WAVE_PHASE_OPENING => {
                    std::hint::spin_loop();
                }
                PLAN_WAVE_PHASE_EMPTY => {
                    let next_epoch = (s >> PLAN_WAVE_EPOCH_SHIFT).wrapping_add(1);
                    let opening = (next_epoch << PLAN_WAVE_EPOCH_SHIFT) | PLAN_WAVE_PHASE_OPENING;
                    if slot
                        .state
                        .compare_exchange_weak(s, opening, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                    {
                        slot.key.store(key, Ordering::Relaxed);
                        slot.generation.store(generation, Ordering::Relaxed);
                        let active =
                            (next_epoch << PLAN_WAVE_EPOCH_SHIFT) | PLAN_WAVE_PHASE_ACTIVE | bit;
                        slot.state.store(active, Ordering::Release);
                        return Ok(());
                    }
                }
                PLAN_WAVE_PHASE_ACTIVE => {
                    let slot_key = slot.key.load(Ordering::Relaxed);
                    let slot_gen = slot.generation.load(Ordering::Relaxed);
                    if slot_key == key && slot_gen == generation {
                        let seen = s & PLAN_WAVE_SEEN_MASK;
                        let new_mask = seen | bit;
                        if new_mask == seen {
                            // Duplicate check-in by an already-recorded rank: verify
                            // the epoch did not advance while we read key/gen.
                            fence(Ordering::SeqCst);
                            let s2 = slot.state.load(Ordering::Relaxed);
                            if (s2 & !PLAN_WAVE_SEEN_MASK) == (s & !PLAN_WAVE_SEEN_MASK) {
                                return Ok(());
                            }
                            continue;
                        }
                        let next = if new_mask == all_mask {
                            let next_epoch = (s >> PLAN_WAVE_EPOCH_SHIFT).wrapping_add(1);
                            (next_epoch << PLAN_WAVE_EPOCH_SHIFT) | PLAN_WAVE_PHASE_EMPTY
                        } else {
                            (s & !PLAN_WAVE_SEEN_MASK) | new_mask
                        };
                        if slot
                            .state
                            .compare_exchange_weak(s, next, Ordering::AcqRel, Ordering::Acquire)
                            .is_ok()
                        {
                            return Ok(());
                        }
                    } else {
                        // Cold path (mismatch or modulo-16 collision): fence and
                        // re-verify epoch so a concurrent retirement/re-open cannot
                        // produce a spurious mismatch or escalation.
                        fence(Ordering::SeqCst);
                        let s2 = slot.state.load(Ordering::Relaxed);
                        if (s2 & !PLAN_WAVE_SEEN_MASK) != (s & !PLAN_WAVE_SEEN_MASK) {
                            continue;
                        }
                        if slot_key == key {
                            return Err(slot_gen);
                        }
                        self.escalate_to_overflow();
                        return self.check_in_overflow(rank, degree, key, generation);
                    }
                }
                _ => unreachable!(),
            }
        }
    }

    fn escalate_to_overflow(&self) {
        let mut table = self
            .overflow
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.overflow_mode.load(Ordering::Acquire) {
            return;
        }
        for slot in &self.slots {
            loop {
                let s = slot.state.load(Ordering::Acquire);
                match s & PLAN_WAVE_PHASE_MASK {
                    PLAN_WAVE_PHASE_SEALED => break,
                    PLAN_WAVE_PHASE_OPENING => {
                        std::hint::spin_loop();
                    }
                    PLAN_WAVE_PHASE_EMPTY => {
                        let sealed = ((s >> PLAN_WAVE_EPOCH_SHIFT).wrapping_add(1)
                            << PLAN_WAVE_EPOCH_SHIFT)
                            | PLAN_WAVE_PHASE_SEALED;
                        if slot
                            .state
                            .compare_exchange_weak(s, sealed, Ordering::AcqRel, Ordering::Acquire)
                            .is_ok()
                        {
                            break;
                        }
                    }
                    PLAN_WAVE_PHASE_ACTIVE => {
                        let slot_key = slot.key.load(Ordering::Relaxed);
                        let slot_gen = slot.generation.load(Ordering::Relaxed);
                        let seen_mask = s & PLAN_WAVE_SEEN_MASK;
                        let sealed = ((s >> PLAN_WAVE_EPOCH_SHIFT).wrapping_add(1)
                            << PLAN_WAVE_EPOCH_SHIFT)
                            | PLAN_WAVE_PHASE_SEALED;
                        if slot
                            .state
                            .compare_exchange_weak(s, sealed, Ordering::AcqRel, Ordering::Acquire)
                            .is_ok()
                        {
                            table.import_active(slot_key, slot_gen, seen_mask);
                            break;
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }
        self.overflow_mode.store(true, Ordering::Release);
    }

    fn check_in_overflow(
        &self,
        rank: usize,
        degree: usize,
        key: u64,
        generation: u64,
    ) -> Result<(), u64> {
        let mut table = self
            .overflow
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        table.check_in(rank, degree, key, generation)
    }
}

const SPLIT_STATUS_PENDING: u8 = 0;
const SPLIT_STATUS_READY: u8 = 1;
const SPLIT_STATUS_COLD: u8 = 2;
const SPLIT_SPIN_CHECK: u32 = 64;
const SPLIT_SPIN_TIGHT: Duration = Duration::from_micros(100);
const SPLIT_SPIN_TOTAL: Duration = Duration::from_micros(500);
const SPLIT_WAIT_SLICE: Duration = Duration::from_millis(100);

#[repr(align(64))]
struct SplitVerifyBank {
    arrivals: AtomicUsize,
    veto: AtomicU8,
    leader_val: AtomicUsize,
    decided: AtomicUsize,
    status: AtomicU8,
}

impl SplitVerifyBank {
    fn new() -> Self {
        Self {
            arrivals: AtomicUsize::new(0),
            veto: AtomicU8::new(0),
            leader_val: AtomicUsize::new(0),
            decided: AtomicUsize::new(0),
            status: AtomicU8::new(SPLIT_STATUS_PENDING),
        }
    }

    #[inline]
    fn reset_relaxed(&self) {
        self.arrivals.store(0, Ordering::Relaxed);
        self.veto.store(0, Ordering::Relaxed);
        self.leader_val.store(0, Ordering::Relaxed);
        self.status.store(SPLIT_STATUS_PENDING, Ordering::Relaxed);
    }
}

struct ColdSplitRound {
    reports: Vec<Option<Option<usize>>>,
    arrived: usize,
    decision: Option<usize>,
    read_count: usize,
}

#[derive(Default)]
struct SplitVerifyCold {
    aborted: Option<String>,
    rounds: std::collections::BTreeMap<u64, ColdSplitRound>,
    failed_keys: std::collections::BTreeMap<u64, String>,
}

/// Zero-allocation double-buffered lock-free midpoint rendezvous for two-phase
/// split verification (`packed-proposal` -> `packed-verify`).
///
/// Every rank participates in strictly monotonic keys `1, 2, 3, ...`, alternating
/// between two cache-line-isolated banks `(key & 1)`. On the healthy path the
/// `degree`-th arriver resets the opposite bank (which every peer has already
/// exited before entering round `key`), computes `decide_split_verify` without
/// allocating an `Arc<usize>`, and releases all peers via a single `SeqCst` CAS.
/// Aborts and `ProgressClock` no-progress timeouts escalate cleanly to `cold`.
struct SplitVerifyGate {
    degree: usize,
    timeout: Duration,
    progress: Arc<crate::launch_plan::ProgressClock>,
    cold_or_aborted: AtomicBool,
    waiters: AtomicUsize,
    banks: [SplitVerifyBank; 2],
    cold: Mutex<SplitVerifyCold>,
    cv: Condvar,
}

impl SplitVerifyGate {
    fn new(
        degree: usize,
        timeout: Duration,
        progress: Arc<crate::launch_plan::ProgressClock>,
    ) -> Self {
        Self {
            degree,
            timeout,
            progress,
            cold_or_aborted: AtomicBool::new(false),
            waiters: AtomicUsize::new(0),
            banks: [SplitVerifyBank::new(), SplitVerifyBank::new()],
            cold: Mutex::new(SplitVerifyCold::default()),
            cv: Condvar::new(),
        }
    }

    fn abort(&self, reason: String) {
        let mut guard = self
            .cold
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.aborted.is_none() {
            guard.aborted = Some(reason);
        }
        self.cold_or_aborted.store(true, Ordering::SeqCst);
        self.cv.notify_all();
    }

    fn report(
        &self,
        rank: usize,
        key: u64,
        report: Option<usize>,
    ) -> anyhow::Result<Option<usize>> {
        if self.cold_or_aborted.load(Ordering::Acquire) {
            return self.report_cold(rank, key, report);
        }
        if self.degree <= 1 {
            return Ok(report.filter(|&v| v > 0));
        }
        let bank_idx = (key & 1) as usize;
        let bank = &self.banks[bank_idx];
        if report == Some(0) {
            bank.veto.store(1, Ordering::Relaxed);
        }
        if rank == 0 {
            bank.leader_val
                .store(report.unwrap_or(0), Ordering::Relaxed);
        }
        let prev = bank.arrivals.fetch_add(1, Ordering::AcqRel);
        if prev + 1 == self.degree {
            let decided = if bank.veto.load(Ordering::Relaxed) != 0 {
                0
            } else {
                bank.leader_val.load(Ordering::Relaxed)
            };
            // Every rank finished round `key - 1` before arriving at round `key`,
            // and no rank can leave round `key` until `bank.status` leaves
            // `PENDING`, so the opposite bank is completely idle here.
            self.banks[bank_idx ^ 1].reset_relaxed();
            bank.decided.store(decided, Ordering::Relaxed);
            match bank.status.compare_exchange(
                SPLIT_STATUS_PENDING,
                SPLIT_STATUS_READY,
                Ordering::SeqCst,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    if self.waiters.load(Ordering::SeqCst) != 0 {
                        let _guard = self
                            .cold
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        self.cv.notify_all();
                    }
                    return Ok((decided > 0).then_some(decided));
                }
                Err(_) => return self.report_cold(rank, key, report),
            }
        }

        // Fast tight spin, then brief yield spin, before parking on the condvar.
        let spin_total = SPLIT_SPIN_TOTAL.min(self.timeout);
        let spin_tight = SPLIT_SPIN_TIGHT.min(spin_total);
        let mut started: Option<Instant> = None;
        let mut spins = 0u32;
        loop {
            match bank.status.load(Ordering::Acquire) {
                SPLIT_STATUS_READY => {
                    let decided = bank.decided.load(Ordering::Relaxed);
                    return Ok((decided > 0).then_some(decided));
                }
                SPLIT_STATUS_COLD => return self.report_cold(rank, key, report),
                _ => {}
            }
            if self.cold_or_aborted.load(Ordering::Acquire) {
                return self.report_cold(rank, key, report);
            }
            spins += 1;
            if spins < SPLIT_SPIN_CHECK {
                std::hint::spin_loop();
                continue;
            }
            spins = 0;
            let now = Instant::now();
            let t0 = *started.get_or_insert(now);
            let elapsed = now.saturating_duration_since(t0);
            if elapsed >= spin_total {
                break;
            }
            if elapsed >= spin_tight {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }

        self.wait_parked(rank, key, report, bank)
    }

    fn wait_parked(
        &self,
        rank: usize,
        key: u64,
        report: Option<usize>,
        bank: &SplitVerifyBank,
    ) -> anyhow::Result<Option<usize>> {
        let mut epochs: Vec<u64> = (0..self.degree).map(|r| self.progress.epoch(r)).collect();
        let mut last_progress = Instant::now();
        let mut guard = self
            .cold
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.waiters.fetch_add(1, Ordering::SeqCst);
        let result = loop {
            match bank.status.load(Ordering::Acquire) {
                SPLIT_STATUS_READY => {
                    let decided = bank.decided.load(Ordering::Relaxed);
                    break Ok(Some((decided > 0).then_some(decided)));
                }
                SPLIT_STATUS_COLD => break Ok(None),
                _ => {}
            }
            if let Some(reason) = &guard.aborted {
                break Err(anyhow::anyhow!(
                    "split verify agreement failed: plan board aborted: {reason}"
                ));
            }
            if let Some(reason) = guard.failed_keys.get(&key) {
                break Err(anyhow::anyhow!("split verify agreement failed: {reason}"));
            }
            let mut progressed = false;
            for (peer, seen) in epochs.iter_mut().enumerate() {
                let current = self.progress.epoch(peer);
                if current != *seen {
                    *seen = current;
                    progressed = true;
                }
            }
            let now = Instant::now();
            if progressed {
                last_progress = now;
            }
            let idle = now.saturating_duration_since(last_progress);
            if idle >= self.timeout {
                match bank.status.compare_exchange(
                    SPLIT_STATUS_PENDING,
                    SPLIT_STATUS_COLD,
                    Ordering::SeqCst,
                    Ordering::Acquire,
                ) {
                    Err(SPLIT_STATUS_READY) => {
                        let decided = bank.decided.load(Ordering::Relaxed);
                        break Ok(Some((decided > 0).then_some(decided)));
                    }
                    Ok(_) | Err(_) => {
                        let reason = guard
                            .failed_keys
                            .entry(key)
                            .or_insert_with(|| {
                                format!(
                                    "split verify round {key} timed out after {:?} waiting for peers",
                                    self.timeout
                                )
                            })
                            .clone();
                        self.cold_or_aborted.store(true, Ordering::Release);
                        self.cv.notify_all();
                        break Err(anyhow::anyhow!("split verify agreement failed: {reason}"));
                    }
                }
            }
            let slice = SPLIT_WAIT_SLICE.min(self.timeout - idle);
            let (next, _) = self
                .cv
                .wait_timeout(guard, slice)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard = next;
        };
        self.waiters.fetch_sub(1, Ordering::Relaxed);
        drop(guard);
        match result? {
            Some(chosen) => Ok(chosen),
            None => self.report_cold(rank, key, report),
        }
    }

    fn report_cold(
        &self,
        rank: usize,
        key: u64,
        report: Option<usize>,
    ) -> anyhow::Result<Option<usize>> {
        let mut epochs: Vec<u64> = (0..self.degree).map(|r| self.progress.epoch(r)).collect();
        let mut last_progress = Instant::now();
        let mut guard = self
            .cold
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(reason) = &guard.aborted {
            anyhow::bail!("split verify agreement failed: plan board aborted: {reason}");
        }
        if let Some(reason) = guard.failed_keys.get(&key) {
            anyhow::bail!("split verify agreement failed: {reason}");
        }
        let degree = self.degree;
        let entry = guard.rounds.entry(key).or_insert_with(|| ColdSplitRound {
            reports: vec![None; degree],
            arrived: 0,
            decision: None,
            read_count: 0,
        });
        if entry.reports[rank].is_none() {
            entry.reports[rank] = Some(report);
            entry.arrived += 1;
            if entry.arrived == degree {
                let raw: Vec<Option<usize>> =
                    entry.reports.iter().map(|slot| slot.flatten()).collect();
                entry.decision = Some(decide_split_verify(&raw));
                self.cv.notify_all();
            }
        }
        loop {
            if let Some(reason) = &guard.aborted {
                anyhow::bail!("split verify agreement failed: plan board aborted: {reason}");
            }
            if let Some(reason) = guard.failed_keys.get(&key) {
                anyhow::bail!("split verify agreement failed: {reason}");
            }
            if let Some(decided) = guard.rounds.get(&key).and_then(|round| round.decision) {
                let remove = if let Some(round) = guard.rounds.get_mut(&key) {
                    round.read_count += 1;
                    round.read_count >= degree
                } else {
                    false
                };
                if remove {
                    guard.rounds.remove(&key);
                }
                return Ok((decided > 0).then_some(decided));
            }
            let mut progressed = false;
            for (peer, seen) in epochs.iter_mut().enumerate() {
                let current = self.progress.epoch(peer);
                if current != *seen {
                    *seen = current;
                    progressed = true;
                }
            }
            let now = Instant::now();
            if progressed {
                last_progress = now;
            }
            let idle = now.saturating_duration_since(last_progress);
            if idle >= self.timeout {
                guard.rounds.remove(&key);
                let reason = guard
                    .failed_keys
                    .entry(key)
                    .or_insert_with(|| {
                        format!(
                            "split verify round {key} timed out after {:?} waiting for peers",
                            self.timeout
                        )
                    })
                    .clone();
                self.cv.notify_all();
                anyhow::bail!("split verify agreement failed: {reason}");
            }
            let slice = SPLIT_WAIT_SLICE.min(self.timeout - idle);
            let (next, _) = self
                .cv
                .wait_timeout(guard, slice)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard = next;
        }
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

    /// Collector-free test world with an explicit deadline.
    #[cfg(test)]
    pub(crate) fn with_gate_timeout(
        gpus: Vec<i32>,
        gate_timeout: Duration,
    ) -> anyhow::Result<Arc<Self>> {
        Self::for_boot(gpus, gate_timeout, false)
    }

    pub(crate) fn for_boot(
        gpus: Vec<i32>,
        gate_timeout: Duration,
        keep_batch_payload: bool,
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
        let dp_ep_staged_durations: Arc<[PendingDurationSlot]> = (0..degree.max(1))
            .map(|_| PendingDurationSlot::new())
            .collect::<Vec<_>>()
            .into();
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
            split_verify: SplitVerifyGate::new(degree, gate_timeout, Arc::clone(&progress)),
            split_verify_keys: (0..degree)
                .map(|_| PaddedAtomicU64(AtomicU64::new(0)))
                .collect(),
            packed_mask_boot: crate::launch_plan::PlanBoard::with_progress(
                degree,
                BOOT_WAIT,
                |layouts| layouts.windows(2).all(|pair| pair[0] == pair[1]),
                None,
            ),
            progress: Arc::clone(&progress),
            plan_waves: PlanWaveRing::default(),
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
            aborted_flag: AtomicBool::new(false),
            config_refusal_flag: AtomicBool::new(false),
            capacities: Mutex::new(vec![None; degree]),
            capacities_cv: Condvar::new(),
            peer_buffers: PeerTable::new(degree, "peer-buffer"),
            gather_draft_buffers: PeerTable::new(degree, "gather-draft-buffer"),
            fence_buffers: PeerTable::new(degree, "fence-counter"),
            perf: (0..degree).map(|_| PaddedPerfSlot::default()).collect(),
            prompt_tokens: Arc::new(Mutex::new(
                crate::prompt_token_cache::PromptTokenCache::for_world(degree),
            )),
            raw_body_cache: Arc::new(crate::serve::raw_body_cache::RawChatPrefixCache::new()),
            batch_prep: BatchPrepCache::default(),
            keep_batch_payload,
            engram_planes: Arc::new(ember_core::engram::SharedEngramPlanes::default()),
            engram_shared_gather: Arc::new(crate::engram_delivery::SharedEngramGather::default()),
            engram_gather_registry: Arc::new(
                crate::engram_delivery::EngramGatherRegistry::default(),
            ),
            boot_tokenizer_cache: SingleFlightCache::default(),
            boot_spec_sampler_cache: SingleFlightCache::default(),
            boot_grammar_scan_cache: SingleFlightCache::default(),
            boot_grammar_engine_cache: SingleFlightCache::default(),
            self_test: std::sync::OnceLock::new(),
            request_journal: std::sync::OnceLock::new(),
            request_collectors: SingleFlightCache::default(),
            request_auth: std::sync::OnceLock::new(),
            #[cfg(test)]
            test_drain: std::sync::OnceLock::new(),
            parallelism: OnceLock::new(),
            effective_max_batch: OnceLock::new(),
            dp_ep_wide_batch_buckets: OnceLock::new(),
            dp_ep_router: OnceLock::new(),
            dp_ep_coordinator: OnceLock::new(),
            dp_ep_step_board: crate::launch_plan::PlanBoard::with_progress(
                degree,
                gate_timeout,
                decide_dp_ep_step,
                Some(Arc::clone(&progress)),
            ),
            cp_relay: cp_prefill::CpWorldRelay::new(degree, gate_timeout),
            dp_ep_step_keys: (0..degree)
                .map(|_| PaddedAtomicU64(AtomicU64::new(0)))
                .collect(),
            dp_ep_kv_headroom_buckets: (0..degree)
                .map(|_| PaddedAtomicU64(AtomicU64::new(u64::MAX)))
                .collect(),
            dp_ep_prefill_backlog_buckets: (0..degree)
                .map(|_| PaddedAtomicU64(AtomicU64::new(0)))
                .collect(),
            dp_ep_telemetry: DpEpAtomicTelemetry::default(),
            #[cfg(test)]
            dp_ep_recent: Mutex::new((Vec::new(), Vec::new())),
            dp_ep_epoch: Arc::new(DpEpEpochSync::new(degree)),
            dp_ep_spec_policy: Arc::new(Mutex::new(
                crate::dp_ep_spec_policy::DpEpSpecPolicy::default(),
            )),
            dp_ep_graph_durations: Arc::new(Mutex::new(DpEpGraphDurationTracker::with_staged(
                Arc::clone(&dp_ep_staged_durations),
            ))),
            dp_ep_staged_durations,
            dp_ep_split: DpEpSplitMidpointState::new(degree, gate_timeout, progress),
            dual_mode: OnceLock::new(),
            wide_rebalance: Arc::new(crate::serve::dp_ep_wave::WideRebalanceWorld::new(
                degree,
                gate_timeout,
            )),
            continuation_clock: Arc::new(continuation_clock::WorldContinuationClock::new()),
            gate_timeout,
        }))
    }

    /// World-shared coordinator for live Wide P2P lane rebalancing.
    #[must_use]
    pub(crate) fn wide_rebalance(&self) -> &Arc<crate::serve::dp_ep_wave::WideRebalanceWorld> {
        &self.wide_rebalance
    }

    /// Sorted captured wide per-rank batch widths agreed at boot.
    #[must_use]
    pub(crate) fn dp_ep_wide_batch_buckets(&self) -> Option<&[usize]> {
        self.dp_ep_wide_batch_buckets.get().map(Vec::as_slice)
    }

    /// Transfer router active-lane accounting when a live lane migrates across
    /// Wide ranks (`first_hop = true` on initial leave from `origin_rank`).
    pub(crate) fn dp_ep_transfer_migrated_lane(
        &self,
        src_rank: usize,
        dst_rank: usize,
        first_hop: bool,
    ) {
        if let Some(router) = self.dp_ep_router.get() {
            router
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .transfer_migrated_lane(src_rank, dst_rank, first_hop);
        }
    }

    /// Revert router active-lane accounting when a migrated lane drops.
    pub(crate) fn dp_ep_revert_migrated_lane(&self, current_rank: usize, origin_rank: usize) {
        if let Some(router) = self.dp_ep_router.get() {
            router
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .revert_migrated_lane(current_rank, origin_rank);
        }
    }

    /// Record and cross-check the package's signed [`ember_core::ParallelismContract`].
    ///
    /// Every rank calls this after reading the signed package metadata; a
    /// disagreement across ranks is a typed boot refusal.
    pub(crate) fn install_parallelism(
        &self,
        contract: ember_core::ParallelismContract,
    ) -> anyhow::Result<()> {
        contract.validate(self.degree())?;
        let existing = *self.parallelism.get_or_init(|| contract);
        if existing != contract {
            anyhow::bail!(
                "rank parallelism contract mismatch: existing {} vs {}",
                existing.summary(),
                contract.summary()
            );
        }
        // Always synchronize derived DP-EP and dual-mode coordinators via
        // `OnceLock::get_or_init` before returning `Ok(())`. Returning early on
        // `self.parallelism.get().is_some()` raced concurrently booting sibling
        // ranks into `init_boot_ep_shadow` while `self.dual_mode` was still
        // `None`, skipping shadow registration and observer patching on that
        // rank for the entire boot.
        if contract.is_dp_ep() {
            let _ = self.dp_ep_coordinator.get_or_init(|| {
                crate::dp_ep_router::DpEpStepCoordinator::new(
                    self.degree(),
                    vec![
                        1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384,
                        32768, 65536,
                    ],
                )
            });
        }
        if let Some(policy) = crate::dual_mode::DualModePolicy::from_contract(&contract) {
            let _ = self.dual_mode.get_or_init(|| {
                Arc::new(crate::dual_mode::runtime::DualModeWorldState::with_sync(
                    policy,
                    self.gate_timeout,
                    Some(Arc::clone(&self.progress)),
                ))
            });
        }
        Ok(())
    }

    /// Dual-mode coordination state when the loaded package declares
    /// `dp_ep_narrow_lanes > 0`, or `None` on pure-TP / wide-only DP-EP packages.
    pub(crate) fn dual_mode(&self) -> Option<&crate::dual_mode::runtime::DualModeWorldState> {
        self.dual_mode.get().map(Arc::as_ref)
    }

    /// Cloned `Arc` handle to the world's dual-mode coordinator for lockstep
    /// step agreement inside `handle_dp_ep_wave`.
    pub(crate) fn dual_mode_arc(
        &self,
    ) -> Option<Arc<crate::dual_mode::runtime::DualModeWorldState>> {
        self.dual_mode.get().cloned()
    }

    /// Shared handle to the continuous DP-EP epoch state used by dual-mode
    /// lockstep `Done` / `WaitJoin` agreement.
    pub(crate) fn dp_ep_epoch_sync(&self) -> Arc<DpEpEpochSync> {
        Arc::clone(&self.dp_ep_epoch)
    }

    /// Resolved package parallelism contract, defaulting to TP when unset.
    pub(crate) fn parallelism(&self) -> ember_core::ParallelismContract {
        self.parallelism
            .get()
            .copied()
            .unwrap_or_else(|| ember_core::ParallelismContract::tp_default(self.degree()))
    }

    /// Record and cross-check each rank's resolved per-rank `batch_cap` after
    /// capping CLI `--max-batch` against the signed package's request slots and
    /// widest decode/speculative graph. A disagreement across ranks is refused
    /// fail-closed before the world front opens.
    pub(crate) fn install_effective_max_batch(&self, batch_cap: usize) -> anyhow::Result<()> {
        if batch_cap == 0 {
            anyhow::bail!("effective per-rank max_batch must be at least 1");
        }
        let existing = *self.effective_max_batch.get_or_init(|| batch_cap);
        if existing != batch_cap {
            anyhow::bail!("rank effective max_batch mismatch: existing {existing} vs {batch_cap}");
        }
        Ok(())
    }

    /// Resolved per-rank `batch_cap` published by the ranks during boot, if any.
    pub(crate) fn effective_max_batch(&self) -> Option<usize> {
        self.effective_max_batch.get().copied()
    }

    /// Record and cross-check the signed package's captured wide per-rank batch
    /// widths (`> 0`, sorted and deduplicated) so the DP-EP router preserves
    /// bucket headroom across ranks. Disagreement across ranks fails closed.
    pub(crate) fn install_dp_ep_wide_batch_buckets(
        &self,
        mut buckets: Vec<usize>,
    ) -> anyhow::Result<()> {
        buckets.retain(|&b| b > 0);
        buckets.sort_unstable();
        buckets.dedup();
        let existing = self
            .dp_ep_wide_batch_buckets
            .get_or_init(|| buckets.clone());
        if *existing != buckets {
            anyhow::bail!(
                "rank DP-EP wide batch buckets mismatch: existing {existing:?} vs {buckets:?}"
            );
        }
        Ok(())
    }

    /// Per-rank mapped KV page counts recorded by [`Self::report_capacity`].
    /// Ranks that have not reported (or reported zero pages) yield `None`.
    pub(crate) fn rank_kv_pages(&self) -> Vec<Option<u64>> {
        let capacities = self
            .capacities
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        capacities
            .iter()
            .map(|entry| entry.and_then(|(_, pages, _)| (pages > 0).then_some(pages)))
            .collect()
    }

    /// Smallest nonzero backing any owner reported. A zero report imposes no
    /// mapped-page bound on that owner's declared request window.
    pub(crate) fn smallest_mapped_kv_pages(&self) -> Option<u64> {
        self.capacities
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .flatten()
            .map(|&(_, pages, _)| pages)
            .filter(|&pages| pages != 0)
            .min()
    }

    /// Aggregate `(total_pages, min_pages, max_pages)` across all ranks once
    /// every rank has reported its independent KV capacity.
    pub(crate) fn dp_ep_capacity_summary(&self) -> Option<(u64, u64, u64)> {
        let capacities = self
            .capacities
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if capacities.iter().any(Option::is_none) {
            return None;
        }
        let mut total = 0u64;
        let mut min_pages = u64::MAX;
        let mut max_pages = 0u64;
        for entry in capacities.iter().flatten() {
            let pages = entry.1;
            total = total.saturating_add(pages);
            min_pages = min_pages.min(pages);
            max_pages = max_pages.max(pages);
        }
        Some((total, min_pages, max_pages))
    }

    /// Production `(max_skew, affinity_slack)` tuning for [`DpRankAssigner`].
    /// Shared with `serve::trace_sim` so branch edits to router tuning apply
    /// identically during CPU trace replay.
    #[must_use]
    pub(crate) fn dp_ep_router_tuning(max_lanes_per_rank: usize) -> (usize, usize) {
        let max_skew = (max_lanes_per_rank / 4).clamp(2, 32);
        let affinity_slack = (max_lanes_per_rank / 16).clamp(0, 8);
        (max_skew, affinity_slack)
    }

    /// Production prefix-directory capacity (`max_entries`) for [`DpRankAssigner`].
    ///
    /// Keeps the historical `16_384` bound through C512 (`fleet_slots <= 512`) and
    /// scales linearly (`fleet_slots * 64`, capped at `262_144`) for C1024 (`65,536`)
    /// and C2048 (`131,072`) so live multi-turn prefix entries (~19,700+ fleet at
    /// C2048) never evict active session home affinities.
    #[must_use]
    pub(crate) fn dp_ep_router_directory_capacity(
        world_size: usize,
        max_lanes_per_rank: usize,
    ) -> usize {
        let fleet_slots = world_size.max(1).saturating_mul(max_lanes_per_rank.max(1));
        if fleet_slots <= 512 {
            16_384
        } else {
            fleet_slots.saturating_mul(64).clamp(16_384, 262_144)
        }
    }

    /// Initialize the DP-EP prefix-affinity rank router for the world front.
    ///
    /// Seeds each rank's KV page budget from its independent mapped page count
    /// recorded in [`Self::report_capacity`], falling back to `pages_per_rank`
    /// only for ranks that did not report mapped pages (e.g. mock proxy tests).
    pub(crate) fn init_dp_ep_router(&self, max_lanes_per_rank: usize, pages_per_rank: usize) {
        if !self.parallelism().is_dp_ep() {
            return;
        }
        let (max_skew, affinity_slack) = Self::dp_ep_router_tuning(max_lanes_per_rank);
        let dir_cap = Self::dp_ep_router_directory_capacity(self.degree(), max_lanes_per_rank);
        let mut assigner = crate::dp_ep_router::DpRankAssigner::new(
            self.degree(),
            max_lanes_per_rank.max(1),
            pages_per_rank.max(1),
            max_skew,
            dir_cap,
        );
        assigner.set_affinity_slack(affinity_slack);
        // Boot-time seed uses mapped KV pages from `report_capacity`; on pooled
        // boots where `PagePool::capacity()` differs (e.g. reserved/unpooled
        // slices), the first wave's `dp_ep_publish_kv_headroom` updates both
        // `kv_capacity_pages` and `kv_headroom_pages` authoritatively to the
        // live `PagePool::capacity()` denominator.
        for (rank, reported) in self.rank_kv_pages().into_iter().enumerate() {
            if let Some(pages) = reported {
                let cap = usize::try_from(pages).unwrap_or(usize::MAX);
                assigner.update_free_pages(rank, cap);
                assigner.set_kv_capacity(rank, cap);
            }
        }
        if let Some(buckets) = self.dp_ep_wide_batch_buckets.get() {
            assigner.set_wide_batch_buckets(buckets.iter().copied());
        }
        assigner.set_cp2_pair_spread(self.parallelism().supports_cp_group(2));
        let _ = self.dp_ep_router.set(Mutex::new(assigner));
    }

    /// Assign one DP owner rank for an incoming request, returning an RAII
    /// lease that automatically releases the lane slot on drop.
    #[cfg(test)]
    pub(crate) fn dp_ep_assign_lane(
        self: &Arc<Self>,
        prefix_hash: Option<u64>,
        estimated_pages: usize,
    ) -> Option<DpLaneLease> {
        self.dp_ep_assign_lane_with_content(
            prefix_hash,
            crate::dp_ep_router::ContentPrefixes::EMPTY,
            estimated_pages,
        )
    }

    pub(crate) fn dp_ep_assign_lane_with_content(
        self: &Arc<Self>,
        prefix_hash: Option<u64>,
        content_prefixes: crate::dp_ep_router::ContentPrefixes,
        estimated_pages: usize,
    ) -> Option<DpLaneLease> {
        let router = self.dp_ep_router.get()?;
        let narrow_active = self
            .dual_mode
            .get()
            .is_some_and(|dm| dm.active_mode() == crate::dual_mode::ExecutionMode::Narrow);
        let allow_slack = !narrow_active && self.dp_ep_epoch_active();
        let mut guard = router
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let rank = if narrow_active {
            guard.assign_narrow_balanced_with_content(
                prefix_hash,
                content_prefixes,
                estimated_pages,
            )?
        } else {
            guard.assign_with_slack_and_content(
                prefix_hash,
                content_prefixes,
                estimated_pages,
                allow_slack,
            )?
        };
        drop(guard);
        Some(DpLaneLease {
            world: Arc::clone(self),
            rank,
            prefix_hash,
        })
    }

    /// Assign a collected batch from one router snapshot. Deliver leases in
    /// arrival order, outside the lock: the receiver may write a refusal to a
    /// client or drop a lease (which locks the router again).
    pub(crate) fn dp_ep_assign_batch(
        self: &Arc<Self>,
        bids: &mut [crate::dp_ep_router::DpLaneBid],
        mut receive: impl FnMut(Option<DpLaneLease>),
    ) {
        if let [bid] = bids {
            receive(self.dp_ep_assign_lane_with_content(
                bid.prefix_hash,
                bid.content_prefixes,
                bid.estimated_pages,
            ));
            return;
        }
        let Some(router) = self.dp_ep_router.get() else {
            for _ in bids {
                receive(None);
            }
            return;
        };
        let narrow_active = self
            .dual_mode
            .get()
            .is_some_and(|dm| dm.active_mode() == crate::dual_mode::ExecutionMode::Narrow);
        let allow_slack = !narrow_active && self.dp_ep_epoch_active();
        {
            let mut guard = router
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if narrow_active {
                guard.assign_narrow_batch(bids);
            } else {
                guard.assign_batch_with_slack(bids, allow_slack);
            }
        }
        for bid in bids {
            let prefix_hash = bid.prefix_hash;
            receive(bid.owner.take().map(|rank| DpLaneLease {
                world: Arc::clone(self),
                rank,
                prefix_hash,
            }));
        }
    }

    /// Public EOF precedes relay teardown. After the last client finishes,
    /// wait for its lease to drop before checking the idle `/health` report.
    #[cfg(test)]
    pub(crate) fn wait_for_dp_ep_leases_to_drain(&self) {
        let router = self.dp_ep_router.get().expect("DP-EP router installed");
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let active = router.lock().unwrap().total_active_lanes();
            if active == 0 {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "{active} DP-EP leases still held"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Total active DP-EP lane leases currently held across all ranks, or `0`
    /// when the DP-EP router has not been installed.
    pub(crate) fn dp_ep_total_active_lanes(&self) -> usize {
        self.dp_ep_router.get().map_or(0, |router| {
            router
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_active_lanes()
        })
    }

    /// Snapshot DP-EP router utilization and affinity stats for `/health`.
    pub(crate) fn dp_ep_router_snapshot(&self) -> Option<DpEpRouterSnapshot> {
        let router = self.dp_ep_router.get()?;
        let guard = router
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let active_lanes = (0..guard.world_size())
            .map(|r| guard.active_lanes(r))
            .collect();
        Some(DpEpRouterSnapshot {
            active_lanes,
            wide_batch_buckets: guard.wide_batch_buckets().to_vec(),
            stats: guard.stats(),
        })
    }

    /// Plan one lockstep EP wave across all ranks (including idle ranks with
    /// `live_local == 0`). Returns `None` on TP worlds.
    pub(crate) fn dp_ep_plan_wave<'a>(
        &self,
        local_live_tokens: &'a [usize],
    ) -> Option<anyhow::Result<Option<crate::dp_ep_router::DpEpWavePlan<'a>>>> {
        let coordinator = self.dp_ep_coordinator.get()?;
        Some(
            coordinator
                .plan_wave(local_live_tokens)
                .map_err(anyhow::Error::msg),
        )
    }

    /// Atomically either open a new DP-EP wave (when idle) or enroll `owners`
    /// as mid-wave joins into the currently running continuous DP-EP epoch.
    pub(crate) fn dp_ep_start_or_join_batch(
        &self,
        owners: &[usize],
        mut next_wave: impl FnMut() -> u64,
    ) -> DpEpDispatchBatch {
        let mut inner = self
            .dp_ep_epoch
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(epoch_wave) = inner.active_wave {
            let mut join_wave_ids = Vec::with_capacity(owners.len());
            let mut added = 0usize;
            for &owner in owners {
                let join_wave_id = next_wave();
                if let Some(slot) = inner.pending_joins.get_mut(owner) {
                    if slot.insert(join_wave_id) {
                        added += 1;
                    }
                }
                join_wave_ids.push(join_wave_id);
            }
            if added > 0 {
                self.dp_ep_epoch
                    .pending_join_count
                    .fetch_add(added, Ordering::Release);
            }
            self.dp_ep_epoch.cv.notify_all();
            DpEpDispatchBatch::JoinEpoch {
                epoch_wave,
                join_wave_ids,
            }
        } else {
            let wave_id = next_wave();
            inner.active_wave = Some(wave_id);
            for slot in &mut inner.pending_joins {
                slot.clear();
            }
            self.dp_ep_epoch.active.store(true, Ordering::Release);
            self.dp_ep_epoch
                .pending_join_count
                .store(0, Ordering::Release);
            self.dp_ep_epoch.cv.notify_all();
            DpEpDispatchBatch::StartWave { wave_id }
        }
    }

    /// Currently active continuous DP-EP epoch wave id, if any.
    pub(crate) fn dp_ep_active_epoch(&self) -> Option<u64> {
        self.dp_ep_epoch
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .active_wave
    }

    /// Whether a continuous DP-EP epoch is currently active.
    pub(crate) fn dp_ep_epoch_active(&self) -> bool {
        self.dp_ep_epoch.active.load(Ordering::Acquire)
    }

    /// Mark the mid-wave join identified by `join_wave_id` on `rank` as
    /// consumed (or terminated before ingestion). Idempotent across rank
    /// ingestion and world-proxy relay completion so a refused/dropped join
    /// can never pin `WaitJoin` forever.
    pub(crate) fn dp_ep_join_consumed(&self, rank: usize, join_wave_id: u64) {
        let mut inner = self
            .dp_ep_epoch
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(slot) = inner.pending_joins.get_mut(rank) {
            if slot.remove(&join_wave_id) {
                let remaining: usize = inner
                    .pending_joins
                    .iter()
                    .map(std::collections::BTreeSet::len)
                    .sum();
                self.dp_ep_epoch
                    .pending_join_count
                    .store(remaining, Ordering::Release);
                self.dp_ep_epoch.cv.notify_all();
            }
        }
    }

    /// Number of mid-wave joins currently in flight toward `rank`.
    pub(crate) fn dp_ep_pending_joins_for(&self, rank: usize) -> usize {
        self.dp_ep_epoch
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pending_joins
            .get(rank)
            .map_or(0, std::collections::BTreeSet::len)
    }

    /// Spin briefly then park on the DP-EP epoch condvar during
    /// [`DpEpStepKind::WaitJoin`] until a pending join arrives/consumes or
    /// the world aborts.
    pub(crate) fn dp_ep_wait_for_join_or_abort(&self, timeout: Duration) {
        let done = || {
            self.aborted_flag.load(Ordering::Acquire)
                || self.dp_ep_epoch.pending_join_count.load(Ordering::Acquire) == 0
        };
        if done() {
            return;
        }
        let start = Instant::now();
        let deadline = start + timeout;
        let spin = ember_cuda::SpinBudget::admit();
        if !spin.is_zero() && spin.spin(start, deadline, done) {
            return;
        }
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return;
        };
        let inner = self
            .dp_ep_epoch
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.aborted_flag.load(Ordering::Acquire)
            || inner
                .pending_joins
                .iter()
                .all(std::collections::BTreeSet::is_empty)
        {
            return;
        }
        let _ = self.dp_ep_epoch.cv.wait_timeout(inner, remaining);
    }

    /// Clear `active_wave` if a wave exits abnormally before reaching `Done`.
    pub(crate) fn dp_ep_clear_epoch(&self, wave: u64) {
        let mut inner = self
            .dp_ep_epoch
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if inner.active_wave == Some(wave) {
            inner.active_wave = None;
            for slot in &mut inner.pending_joins {
                slot.clear();
            }
            self.dp_ep_epoch.active.store(false, Ordering::Release);
            self.dp_ep_epoch
                .pending_join_count
                .store(0, Ordering::Release);
            self.dp_ep_epoch.cv.notify_all();
        }
    }

    /// Record one mid-wave rank-local join admitted into a running DP-EP epoch.
    pub(crate) fn note_dp_ep_mid_wave_join(&self) {
        self.dp_ep_telemetry
            .mid_wave_joins
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Record one live Narrow-mode `CP4-EP4` (`cp4_prefill{T}`) execution rung
    /// and its token span into lock-free DP-EP step telemetry (called once on
    /// the lane owner rank per launched CP4 rung).
    pub(crate) fn note_dp_ep_narrow_cp4_prefill_step(&self, tokens: usize) {
        self.dp_ep_telemetry
            .cp4_prefill_steps
            .fetch_add(1, Ordering::Relaxed);
        saturating_fetch_add(
            &self.dp_ep_telemetry.cp_prefill_tokens,
            u64::try_from(tokens).unwrap_or(u64::MAX),
        );
    }

    /// Publish one rank's quantized live GPU KV headroom into `dp_ep_router`
    /// only when its `256`-page bucket, `20%`-pressured regime, `90%`-watermark
    /// crossing, or `capacity_pages` denominator changes, avoiding router mutex
    /// traffic on steady waves.
    pub(crate) fn dp_ep_publish_kv_headroom(
        &self,
        rank: usize,
        headroom_pages: usize,
        capacity_pages: usize,
    ) {
        if capacity_pages == 0 {
            return;
        }
        let Some(slot) = self.dp_ep_kv_headroom_buckets.get(rank) else {
            return;
        };
        let quantum = crate::dp_ep_router::KV_HEADROOM_QUANTUM_PAGES;
        let tight_divisor = crate::dp_ep_router::KV_WATERMARK_FREE_DIVISOR;
        let pressure_pct = crate::dp_ep_router::KV_PRESSURE_FREE_PCT;
        let clamped = headroom_pages.min(capacity_pages);
        let tight = clamped.saturating_mul(tight_divisor) < capacity_pages;
        let pressured = clamped.saturating_mul(100) < capacity_pages.saturating_mul(pressure_pct);
        let raw_quantized = (clamped / quantum) * quantum;
        // Preserve exact 10% (`tight`) and 20% (`pressured`) watermark regimes
        // across quantization — including small pools (`capacity_pages < 2560`)
        // and `[20%, next 256-page boundary)` on production pools — so a healthy
        // rank never falsely crosses into `is_kv_pressured` or `is_kv_tight`.
        let quantized = if tight {
            raw_quantized
        } else if pressured {
            raw_quantized.max(capacity_pages.div_ceil(tight_divisor))
        } else {
            raw_quantized.max(capacity_pages.saturating_mul(pressure_pct).div_ceil(100))
        };
        let bucket = ((capacity_pages as u64 & 0xFFFF_FFFF) << 32)
            | (((quantized / quantum) as u64 & 0x3FFF_FFFF) << 2)
            | (u64::from(pressured) << 1)
            | u64::from(tight);
        if slot.0.load(std::sync::atomic::Ordering::Relaxed) == bucket {
            return;
        }
        slot.0.store(bucket, std::sync::atomic::Ordering::Relaxed);
        if let Some(router) = self.dp_ep_router.get() {
            router
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .update_kv_headroom(rank, quantized, capacity_pages);
        }
    }

    /// Publish rank `rank`'s live remaining uncached prefill backlog (in KV
    /// pages) into [`Self::dp_ep_router`], quantized at
    /// [`crate::dp_ep_router::PREFILL_BACKLOG_QUANTUM_PAGES`] (`32` pages,
    /// ~4,096 tokens). Steady decode steps and `< 4k`-token prefills stay in
    /// bucket `0` and exit on a single relaxed atomic load without locking the
    /// router mutex.
    pub(crate) fn dp_ep_publish_prefill_backlog(&self, rank: usize, pending_prefill_pages: usize) {
        let Some(slot) = self.dp_ep_prefill_backlog_buckets.get(rank) else {
            return;
        };
        let quantum = crate::dp_ep_router::PREFILL_BACKLOG_QUANTUM_PAGES.max(1);
        let quantized = (pending_prefill_pages / quantum) * quantum;
        let bucket = quantized as u64;
        if slot.0.load(std::sync::atomic::Ordering::Relaxed) == bucket {
            return;
        }
        slot.0.store(bucket, std::sync::atomic::Ordering::Relaxed);
        if let Some(router) = self.dp_ep_router.get() {
            router
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .update_prefill_backlog(rank, quantized);
        }
    }

    #[cfg(test)]
    pub(crate) fn dp_ep_router_live_prefill_pages(&self) -> Option<Vec<usize>> {
        let router = self.dp_ep_router.get()?;
        Some(
            router
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .live_prefill_pages_snapshot(),
        )
    }

    /// Rendezvous across all `W` DP-EP ranks to choose the next lockstep EP
    /// step (`PackedPrefill`, `Prefill`, `Speculative`, `Decode`, `WaitJoin`,
    /// or `Done`) and validate the per-rank live token vector through
    /// [`Self::dp_ep_plan_wave`].
    pub(crate) fn dp_ep_agree_step(
        &self,
        rank: usize,
        mut report: DpEpRankStepReport,
    ) -> anyhow::Result<(
        Arc<DpEpStepDecision>,
        Option<crate::dp_ep_router::RankStepPlan>,
    )> {
        if report.kv_capacity_pages > 0 {
            self.dp_ep_publish_kv_headroom(rank, report.kv_free_pages, report.kv_capacity_pages);
        }
        let expected_gen = report.generation;
        let parallelism = self.parallelism();
        if report.ep_hetero_recv_tokens == 0 {
            report.ep_hetero_recv_tokens = parallelism.ep_hetero_recv_tokens;
        }
        if !report.ep_ping_pong {
            report.ep_ping_pong = parallelism.ep_ping_pong;
        }
        if report.ep_max_local_tokens == 0 {
            report.ep_max_local_tokens = parallelism.ep_max_local_tokens;
        }
        if report.ep_tbo_hetero_recv_tokens == 0 {
            report.ep_tbo_hetero_recv_tokens = parallelism.ep_tbo_hetero_recv_tokens;
        }
        if report.ep_prefill_tbo_min_tokens == 0 {
            report.ep_prefill_tbo_min_tokens = parallelism.ep_prefill_tbo_min_tokens;
        }
        if report.ep_coexec_prefill_max_tokens == 0 {
            report.ep_coexec_prefill_max_tokens = parallelism.ep_coexec_prefill_max_tokens;
        }
        if let Some(cp) = parallelism.cp_prefill {
            if report.cp_prefill_max_tokens == 0 {
                report.cp_prefill_max_tokens = cp.max_tokens;
            }
            if report.cp_group_sizes_mask == 0 {
                report.cp_group_sizes_mask = cp.group_sizes_mask;
            }
            report.cp_prefill_zigzag = cp.zigzag;
        }
        if rank == 0 {
            report.epoch_sync = Some(Arc::clone(&self.dp_ep_epoch));
            report.spec_policy = Some(Arc::clone(&self.dp_ep_spec_policy));
            report.dp_ep_graph_durations = Some(Arc::clone(&self.dp_ep_graph_durations));
            report.dual_mode = self.dual_mode_arc();
        }
        let key = self.dp_ep_step_keys[rank]
            .0
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            .saturating_add(1);
        report.world_step = key;
        let decision = self.dp_ep_step_board.report(rank, key, report)?;
        if decision.generation != expected_gen || decision.world_step != key {
            anyhow::bail!(
                "DP-EP step board mismatch on rank {rank}: local (wave {expected_gen}, step {key}) \
                 vs agreed (wave {}, step {})",
                decision.generation,
                decision.world_step
            );
        }
        if decision.kind == DpEpStepKind::UnavailableSpec {
            anyhow::bail!(
                "DP-EP wave {expected_gen} step {key}: no eligible signed speculative verifier"
            );
        }
        if matches!(
            decision.kind,
            DpEpStepKind::Done | DpEpStepKind::WaitJoin | DpEpStepKind::WaitHostReturn
        ) {
            return Ok((decision, None));
        }
        let plan = match self.dp_ep_plan_wave(&decision.local_live_tokens) {
            Some(Ok(plan)) => plan,
            Some(Err(err)) => return Err(err),
            None => anyhow::bail!("DP-EP step coordinator not installed for DP-EP world"),
        };
        if rank == 0 {
            if let Some(ref p) = plan {
                let tel = &self.dp_ep_telemetry;
                if let Some(cp) = &decision.cp_prefill {
                    let steps = match cp.topology {
                        cp_prefill::CpPrefillTopology::Cp4AllRanks => &tel.cp4_prefill_steps,
                        cp_prefill::CpPrefillTopology::Dp2Cp2Pairs => &tel.cp2_prefill_steps,
                    };
                    steps.fetch_add(1, Ordering::Relaxed);
                    let tokens: usize = cp
                        .per_rank_chunk_tokens
                        .chunks(cp.cp_group_size)
                        .map(|group| group[0])
                        .sum();
                    saturating_fetch_add(&tel.cp_prefill_tokens, tokens as u64);
                }
                match decision.kind {
                    DpEpStepKind::Prefill => {
                        tel.prefill_steps.fetch_add(1, Ordering::Relaxed);
                        if crate::prefill_policy::is_coexec_prefill(&decision.graph) {
                            tel.coexec_prefill_steps.fetch_add(1, Ordering::Relaxed);
                            let coexec_toks: u64 =
                                decision.local_live_tokens.iter().fold(0u64, |acc, &t| {
                                    acc.saturating_add(u64::try_from(t).unwrap_or(u64::MAX))
                                });
                            saturating_fetch_add(&tel.coexec_prefill_tokens, coexec_toks);
                        }
                    }
                    DpEpStepKind::PackedPrefill => {
                        tel.packed_prefill_steps.fetch_add(1, Ordering::Relaxed);
                    }
                    DpEpStepKind::Speculative => {
                        tel.spec_steps.fetch_add(1, Ordering::Relaxed);
                    }
                    DpEpStepKind::Decode => {
                        tel.decode_steps.fetch_add(1, Ordering::Relaxed);
                    }
                    DpEpStepKind::HeteroMain => {
                        tel.hetero_steps.fetch_add(1, Ordering::Relaxed);
                        tel.record_hetero_step(&decision);
                    }
                    DpEpStepKind::HeteroSplit => {
                        tel.hetero_steps.fetch_add(1, Ordering::Relaxed);
                        tel.hetero_split_steps.fetch_add(1, Ordering::Relaxed);
                        tel.record_hetero_step(&decision);
                    }
                    DpEpStepKind::Done
                    | DpEpStepKind::WaitJoin
                    | DpEpStepKind::WaitHostReturn
                    | DpEpStepKind::UnavailableSpec => {}
                }
                tel.zero_live_participants
                    .fetch_add(p.idle_ranks as u64, Ordering::Relaxed);
                if matches!(
                    decision.kind,
                    DpEpStepKind::Prefill | DpEpStepKind::PackedPrefill
                ) {
                    tel.single_owner_prefill_steps
                        .fetch_add(u64::from(p.active_ranks == 1), Ordering::Relaxed);
                    tel.zero_live_prefill_participants
                        .fetch_add(p.idle_ranks as u64, Ordering::Relaxed);
                }
                #[cfg(test)]
                {
                    let mut recent = self
                        .dp_ep_recent
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if recent.0.len() >= DP_EP_RECENT_STEP_LIMIT {
                        recent.0.remove(0);
                    }
                    recent.0.push(DpEpStepRecord {
                        generation: decision.generation,
                        kind: decision.kind,
                        graph: decision.graph.clone(),
                        active_ranks: p.active_ranks,
                        idle_ranks: p.idle_ranks,
                        local_live_tokens: decision.local_live_tokens.clone(),
                    });
                }
            }
        }
        let rank_plan = plan.and_then(|p| p.rank(rank));
        Ok((decision, rank_plan))
    }

    /// Record a measured graph execution duration in microseconds for DP-EP
    /// makespan-aware [`DpEpStepKind::HeteroSplit`] verifier selection.
    pub(crate) fn record_dp_ep_graph_duration_us(&self, graph: &str, us: u64, homogeneous: bool) {
        if us == 0 || graph.is_empty() {
            return;
        }
        let mut tracker = self
            .dp_ep_graph_durations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        tracker.drain_staged();
        tracker.record(graph, us, homogeneous);
    }

    /// Lock-free per-rank fast path for [`Self::record_dp_ep_graph_duration_us`]:
    /// stages into `rank`'s 64-byte-aligned slot without taking
    /// `dp_ep_graph_durations` or calling `SystemTime::now()`, draining in one
    /// uncontended pass on the next `decide_dp_ep_step` or tracker reader.
    pub(crate) fn record_dp_ep_graph_duration_us_for_rank(
        &self,
        rank: usize,
        graph: &str,
        us: u64,
        homogeneous: bool,
    ) {
        if us == 0 || graph.is_empty() {
            return;
        }
        if let Some(slot) = self.dp_ep_staged_durations.get(rank) {
            if slot.try_push(graph, us, homogeneous) {
                return;
            }
        }
        self.record_dp_ep_graph_duration_us(graph, us, homogeneous);
    }

    /// Record a context-bucketed `coexec_prefill` execution duration (`Refs #2516`).
    pub(crate) fn record_dp_ep_coexec_duration_us(
        &self,
        graph: &str,
        kv_context_tokens: usize,
        run_tokens: usize,
        us: u64,
        sibling_decode_us: Option<u64>,
    ) {
        if us == 0 || graph.is_empty() {
            return;
        }
        let mut tracker = self
            .dp_ep_graph_durations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        tracker.drain_staged();
        tracker.record_coexec_context(graph, kv_context_tokens, run_tokens, us, sibling_decode_us);
    }

    /// Look up the standalone homogeneous EMA duration in microseconds for `graph`.
    pub(crate) fn dp_ep_homog_graph_duration_us(&self, graph: &str) -> Option<u64> {
        let mut tracker = self
            .dp_ep_graph_durations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        tracker.drain_staged();
        tracker.homog_duration_us(graph)
    }

    /// Look up the fleet-measured duration in microseconds for `graph`.
    pub(crate) fn dp_ep_graph_duration_us(&self, graph: &str) -> Option<u64> {
        let mut tracker = self
            .dp_ep_graph_durations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        tracker.drain_staged();
        tracker.duration_us(graph)
    }

    /// Fail-open load of persisted DP-EP graph step durations for `key` into this
    /// world's shared [`DpEpGraphDurationTracker`].
    pub(crate) fn load_dp_ep_graph_durations_cache(
        &self,
        path: &std::path::Path,
        key: &duration_cache::DpEpDurationCacheKey,
        ttl_secs: u64,
    ) -> duration_cache::CacheLoadOutcome {
        let now = duration_cache::unix_now_secs();
        let mut tracker = self
            .dp_ep_graph_durations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        tracker.drain_staged();
        duration_cache::load_duration_cache(path, key, now, ttl_secs, &mut tracker)
    }

    /// Atomically persist this world's measured DP-EP graph step durations under
    /// `key` (merging with any sibling profiles already stored in `path`).
    ///
    /// Callers must enforce single-writer ownership (rank 0 only in a DP-EP
    /// world, matching rank 0's ownership of `dp_ep_graph_durations` in
    /// lockstep planning).
    pub(crate) fn save_dp_ep_graph_durations_cache(
        &self,
        path: &std::path::Path,
        key: &duration_cache::DpEpDurationCacheKey,
    ) -> duration_cache::CacheSaveOutcome {
        let now = duration_cache::unix_now_secs();
        let mut tracker = self
            .dp_ep_graph_durations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        tracker.drain_staged();
        duration_cache::save_duration_cache(path, key, now, &tracker)
    }

    /// Record one ungated rank-local DP-EP maintenance/resume launch
    /// (`init*`, `restore*`, `snapshot*`, `resume*`) that executed on an owner
    /// rank without entering the world [`LaunchGate`].
    pub(crate) fn note_dp_ep_rank_local_launch(&self, graph: &str) {
        self.dp_ep_telemetry
            .rank_local_launches
            .fetch_add(1, Ordering::Relaxed);
        #[cfg(test)]
        {
            let mut recent = self
                .dp_ep_recent
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if recent.1.len() < DP_EP_RECENT_STEP_LIMIT {
                recent.1.push(graph.to_string());
            }
        }
        #[cfg(not(test))]
        let _ = graph;
    }

    /// Record one DP-EP single-lane prefill rung that up-cast cleanly onto a
    /// wider compatible prefill graph (`#998`).
    pub(crate) fn note_dp_ep_upcast_prefill(&self) {
        self.dp_ep_telemetry
            .upcast_prefill_steps
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Record one DP-EP single-lane prefill rung whose up-cast staging refused
    /// pre-launch and fell back cleanly to a zero-live participant (`#998`).
    pub(crate) fn note_dp_ep_upcast_refused(&self) {
        self.dp_ep_telemetry
            .upcast_refused_steps
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Snapshot cumulative DP-EP lockstep step telemetry.
    pub(crate) fn dp_ep_step_telemetry(&self) -> DpEpStepTelemetry {
        #[cfg(test)]
        let mut snap = self.dp_ep_telemetry.snapshot();
        #[cfg(not(test))]
        let snap = self.dp_ep_telemetry.snapshot();
        #[cfg(test)]
        {
            let recent = self
                .dp_ep_recent
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            snap.recent_steps = recent.0.clone();
            snap.recent_local_graphs = recent.1.clone();
        }
        snap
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

    pub(crate) fn raw_body_cache(&self) -> Arc<crate::serve::raw_body_cache::RawChatPrefixCache> {
        Arc::clone(&self.raw_body_cache)
    }

    pub(crate) fn batch_prep(&self) -> &BatchPrepCache {
        &self.batch_prep
    }

    pub(crate) fn engram_planes(&self) -> &Arc<ember_core::engram::SharedEngramPlanes> {
        &self.engram_planes
    }

    pub(crate) fn engram_shared_gather(&self) -> &Arc<crate::engram_delivery::SharedEngramGather> {
        &self.engram_shared_gather
    }

    pub(crate) fn engram_gather_registry(
        &self,
    ) -> &Arc<crate::engram_delivery::EngramGatherRegistry> {
        &self.engram_gather_registry
    }

    pub(crate) fn register_engram_gather(
        &self,
        counters: Arc<crate::engram_delivery::EngramGatherCounters>,
    ) {
        self.engram_gather_registry.register(counters);
    }

    pub(crate) fn agree_packed_mask_boot(
        &self,
        rank: usize,
        layout: Option<[usize; 4]>,
    ) -> anyhow::Result<()> {
        let agrees = self.packed_mask_boot.report(rank, 1, layout)?;
        anyhow::ensure!(
            *agrees,
            "ranks disagree on signed packed grammar mask presence or geometry"
        );
        Ok(())
    }

    /// A TP follower only mirrors the leader. A DP rank serves distinct
    /// requests and publishes them into the same rotation/sequence space.
    pub(crate) fn rank_request_collectors(
        &self,
        rank: usize,
        log: Option<&std::path::Path>,
        capture: Option<&std::path::Path>,
        capture_max_bytes: u64,
    ) -> anyhow::Result<crate::dogfood::RequestCollectors> {
        if (log.is_none() && capture.is_none()) || (rank != 0 && !self.parallelism().is_dp_ep()) {
            return Ok(crate::dogfood::RequestCollectors::default());
        }
        self.request_collectors.get_or_try_init((), || {
            crate::dogfood::RequestCollectors::open(log, capture, capture_max_bytes)
        })
    }

    /// Parse and hash the package tokenizer once per world, sharing the
    /// immutable `(Arc<Tokenizer>, [u8; 32])` across all ranks.
    pub(crate) fn boot_tokenizer<E>(
        &self,
        load: impl FnOnce() -> std::result::Result<(Arc<ember_core::Tokenizer>, [u8; 32]), E>,
    ) -> std::result::Result<(Arc<ember_core::Tokenizer>, [u8; 32]), E> {
        self.boot_tokenizer_cache.get_or_try_init((), load)
    }

    /// Classify the rank-0 speculative sampler once per
    /// `(namespace, ordered_target_graph_names)` across all ranks in this world.
    pub(crate) fn boot_spec_sampler<E>(
        &self,
        namespace: &str,
        targets: &[&str],
        check: impl FnOnce() -> std::result::Result<SpecSampler, E>,
    ) -> std::result::Result<SpecSampler, E> {
        let key = (
            namespace.to_string(),
            targets.iter().map(|&name| name.to_string()).collect(),
        );
        self.boot_spec_sampler_cache.get_or_try_init(key, check)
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
        let mut guard = slot
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let key = (row.lanes, row.shape);
        let last_index = guard.last_index;
        let sample = if let Some(existing) = guard
            .rows
            .get_mut(last_index)
            .filter(|seen| (seen.lanes, seen.shape) == key)
        {
            let previous = *existing;
            *existing = row;
            crate::serve::PerfRow {
                lanes: row.lanes,
                shape: row.shape,
                rounds: row.rounds.saturating_sub(previous.rounds),
                device_us: row.device_us.saturating_sub(previous.device_us),
                wait_us: row.wait_us.saturating_sub(previous.wait_us),
                wall_us: row.wall_us.saturating_sub(previous.wall_us),
            }
        } else {
            match guard
                .rows
                .binary_search_by_key(&key, |seen| (seen.lanes, seen.shape))
            {
                Ok(index) => {
                    let previous = guard.rows[index];
                    guard.rows[index] = row;
                    guard.last_index = index;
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
                    guard.last_index = index;
                    row
                }
            }
        };
        guard.sample = Some(sample);
        let multi_row = guard.rows.len() > 1;
        slot.latest.write(sample, row.busy_us(), multi_row);
    }

    /// Every other rank's rows, plus the max across all peer ranks of each
    /// peer's own `(prefill_device_us, decode_device_us)` totals.
    ///
    /// Keeping per-rank phase totals separate from the `(lanes, shape)` row
    /// fold prevents Wide DP4-EP4 ranks with distinct live-lane counts
    /// (`225/228/224/223`) from summing disjoint rows across ranks into a
    /// single `ember_{prefill,decode}_device_seconds_total` counter.
    pub(crate) fn fold_perf_with_phase(
        &self,
        rank: usize,
    ) -> (Vec<crate::serve::PerfRow>, u64, u64) {
        let mut rows = Vec::new();
        let mut max_prefill_us = 0u64;
        let mut max_decode_us = 0u64;
        for (peer, slot) in self.perf.iter().enumerate() {
            if peer == rank {
                continue;
            }
            let guard = slot
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let (peer_prefill, peer_decode) =
                crate::serve::DevicePerf::sum_phase_device_us(&guard.rows);
            max_prefill_us = max_prefill_us.max(peer_prefill);
            max_decode_us = max_decode_us.max(peer_decode);
            rows.extend_from_slice(&guard.rows);
        }
        (rows, max_prefill_us, max_decode_us)
    }

    /// The slowest rank's latest per-round sample for `(lanes, shape)`: the
    /// same rank [`Self::fold_perf_with_phase`] selects for `/metrics`, but with the
    /// round's own delta rather than its cumulative row. `None` when no rank
    /// has published that key or the winner published no sample yet.
    pub(crate) fn fold_perf_sample(
        &self,
        lanes: usize,
        shape: crate::serve::Shape,
    ) -> Option<crate::serve::PerfRow> {
        let mut winner: Option<(u64, Option<crate::serve::PerfRow>)> = None;
        for slot in &self.perf {
            match slot.latest.try_read() {
                Ok(None) => continue,
                Ok(Some(snap)) if snap.sample.lanes == lanes && snap.sample.shape == shape => {
                    if winner.is_none_or(|(best_busy, _)| snap.cum_busy_us > best_busy) {
                        winner = Some((snap.cum_busy_us, Some(snap.sample)));
                    }
                    continue;
                }
                Ok(Some(snap)) if !snap.multi_row => continue,
                Ok(Some(_)) | Err(()) => {}
            }
            let guard = slot
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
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
            if let Err(opened) = self.plan_waves.check_in(rank, degree, key, generation) {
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
        self.step_plan.expire_progress_deadline_at(key, None);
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
        let key = counter.0.fetch_add(1, Ordering::Relaxed) + 1;
        self.split_verify.report(rank, key, report)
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
pub(crate) fn install(
    gpus: Vec<i32>,
    gate_timeout: Duration,
    keep_batch_payload: bool,
) -> anyhow::Result<Arc<RankWorld>> {
    let world = RankWorld::for_boot(gpus, gate_timeout, keep_batch_payload)?;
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
mod tests;
