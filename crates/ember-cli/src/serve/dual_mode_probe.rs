//! Gate G0.5 real-package live cross-rank state migration & Phase-2c `restore*`
//! hydration probe (`ember dual-mode-probe`; `david/ember#998`).
//!
//! Runs on ANY existing signed multi-rank DP-EP package (including wide-only
//! `c64sx3`, zero export wait!) to empirically validate model-level state
//! preservation on real Blackwell GPUs before narrow graphs finish exporting:
//!
//! * **Probe 1a (Snapshot-Sealed 1-Row Live Migration, `3.04 MB`):** Rank 0
//!   prefills a multi-page prompt (`>= 2` whole pages + mutable tail) and
//!   decodes `prefix_rounds` greedy speculative rounds (`slot 0`). Ranks `1..W`
//!   pull coalesced whole pages (Phase 1 P2P), Rank 0 seals the live
//!   continuation row + partial tail page into `snap_row_p1` via rank-local
//!   `snapshot*` (Phase 2a), Ranks `1..W` pull that single `3.04 MB` row into
//!   their own `snap_row_p1` (Phase 2b P2P), and all `W` ranks run rank-local
//!   `restore*` (`prefix_slot = snap_row_p1 != state_slot`, Phase 2c) into
//!   `dst_slot = 2` (with Rank 0 using fresh tail/decode pages so `slot 0`
//!   remains untouched) plus host-staged `request_pending_token[2]`. All `W`
//!   ranks then execute `verify_rounds` greedy speculative rounds in lockstep
//!   and verify 100% bit-exact token parity across strictly distinct physical
//!   KV page IDs.
//! * **Probe 1b (Raw Live-Row Copy + In-Place `restore*`, fail-soft diagnostic):**
//!   Tests whether copying Rank 0's raw un-snapshotted live continuation block
//!   (`state_block_rows * 3.04 MB`) + mutable tail page directly into `slot 3`
//!   and running in-place `restore*` (`prefix_slot == state_slot`) is also
//!   accepted by the package's `state_transfer` validator. If any rank's
//!   `restore*` refuses, all ranks record the exact refusal reason in the JSON
//!   receipt and proceed cleanly to Probe 1c and Probe 2.
//! * **Probe 1c (Unmigrated Ground-Truth Control):** Rank 0 continues its
//!   untouched, unmigrated `slot 0` (zero `restore*`, zero P2P, untouched
//!   `request_pending_token[0]`) in the exact same 4-rank EP4 lockstep batch as
//!   Ranks `1..W` running P2P-migrated + `restore*`-hydrated pristine
//!   `peer_slot = 1` backed by immutable `pages_1a[..whole_blocks]` plus fresh
//!   `pages_1c[whole_blocks..]` (zero state or tail-page reuse from Probe 1a's
//!   `slot 2`), proving migrated peer ranks match Rank 0's unmigrated ground
//!   truth bit-for-bit and recording pre-round-0 device-state FNV-1a witnesses.
//! * **Probe 2 (Burst-and-Return Parked Checkpoint Hydration):** Rank `W - 1`
//!   prefills an exact 2-whole-page prefix and snapshots into `snap_row_p2` via
//!   `snapshot*`. Ranks `0..W-1` hydrate the 2 whole KV pages + 1 snapshot row
//!   over P2P into distinct physical KV pages and `snap_row_p2`, all `W` ranks
//!   run `restore*` (`prefix_slot = snap_row_p2 != state_slot`) + the exact
//!   same 32-token Turn-2 suffix prefill + `verify_rounds` greedy speculative
//!   rounds, and verify 100% bit-exact parity.
//! * **Sentinel Check:** Verifies `state_pool[0]` (reserved zero/padding row)
//!   remains 100% byte-identical on every rank before and after all probes.

use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use serde::Serialize;

use super::*;
use crate::dual_mode::transfer::{
    coalesce_peer_page_copies, CudaPeerBackend, PeerCopyBackend, PeerMemoryTable, PeerRankMemory,
    ResolvedPageCopy,
};

/// CLI options for `ember dual-mode-probe`.
#[derive(Clone, Debug)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct DualModeProbeOpts {
    pub(crate) package: PathBuf,
    pub(crate) publisher: PathBuf,
    pub(crate) namespace: String,
    pub(crate) gpus: Vec<i32>,
    pub(crate) cache_gib: u64,
    pub(crate) prompt_tokens: usize,
    pub(crate) prefix_rounds: usize,
    pub(crate) verify_rounds: usize,
    pub(crate) json: bool,
    pub(crate) admission: ember_core::payload2::AdmissionOptions,
}

/// Boot-time cache/pool configuration passed to `crate::serve::serve(...)` by
/// `run_dual_mode_probe`.
///
/// Passing `legacy_prefix_cache_flag = false` with `kv_pool_pages = 0` selects
/// the default block-chain session cache (`serve/run.rs:902-904`), which arms
/// `session_cache_auto_pool` (`serve/run.rs:1564`) and pages the package's
/// already-mapped KV planes into `Serving.kv_pool` with zero extra VRAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ProbeServeCacheConfig {
    contract_mode: bool,
    legacy_prefix_cache_flag: bool,
    kv_pool_pages: usize,
    deterministic: bool,
}

#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
const PROBE_SERVE_CACHE_CONFIG: ProbeServeCacheConfig = ProbeServeCacheConfig {
    contract_mode: true,
    legacy_prefix_cache_flag: false,
    kv_pool_pages: 0,
    deterministic: false,
};

static ACTIVE_PROBE: Mutex<Option<Arc<DualModeProbeRuntime>>> = Mutex::new(None);

/// Return the active Gate G0.5 probe runtime when invoked via
/// `ember dual-mode-probe`, or `None` on every normal `ember serve` run
/// (Class A: zero overhead on production serving).
pub(crate) fn active_probe() -> Option<Arc<DualModeProbeRuntime>> {
    ACTIVE_PROBE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(Arc::clone)
}

#[cfg(feature = "cuda")]
struct ActiveProbeResetGuard;

#[cfg(feature = "cuda")]
impl Drop for ActiveProbeResetGuard {
    fn drop(&mut self) {
        if let Ok(mut slot) = ACTIVE_PROBE.lock() {
            *slot = None;
        }
    }
}

/// Multi-rank barrier that immediately wakes all waiting peers if any rank
/// fails or panics, preventing a single-rank error from hanging a 4-GPU run.
struct AbortableBarrier {
    parties: usize,
    state: Mutex<BarrierState>,
    cv: Condvar,
}

struct BarrierState {
    generation: u64,
    arrived: usize,
    aborted: Option<String>,
}

impl AbortableBarrier {
    #[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
    fn new(parties: usize) -> Self {
        Self {
            parties: parties.max(1),
            state: Mutex::new(BarrierState {
                generation: 0,
                arrived: 0,
                aborted: None,
            }),
            cv: Condvar::new(),
        }
    }

    fn abort(&self, reason: &str) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if s.aborted.is_none() {
            s.aborted = Some(reason.to_string());
        }
        self.cv.notify_all();
    }

    fn wait(&self) -> Result<()> {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref reason) = s.aborted {
            bail!("dual-mode-probe peer aborted: {reason}");
        }
        let generation = s.generation;
        s.arrived += 1;
        if s.arrived >= self.parties {
            s.arrived = 0;
            s.generation = s.generation.wrapping_add(1);
            self.cv.notify_all();
            return Ok(());
        }
        while s.generation == generation && s.aborted.is_none() {
            s = self.cv.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        if let Some(ref reason) = s.aborted {
            bail!("dual-mode-probe peer aborted: {reason}");
        }
        Ok(())
    }
}

struct BarrierPanicGuard<'a> {
    barrier: &'a AbortableBarrier,
    rank: usize,
}

impl Drop for BarrierPanicGuard<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.barrier.abort(&format!(
                "rank {} panicked during dual-mode-probe",
                self.rank
            ));
        }
    }
}

const PROBE_EOS_COUNT: usize = 0;
const PROBE_EOS_POLICY: ember_core::mtp::EosPolicy = ember_core::mtp::EosPolicy::new(true, 0);
/// Pristine peer slot reserved exclusively for Probe 1c (`slot 0` is Rank 0's
/// untouched ground-truth slot, `slot 2` is Probe 1a, `slot 3` is Probe 1b,
/// `slot 4` is Probe 2 source, and `slot 5` is Probe 2 destination).
const PROBE_1C_PEER_SLOT: usize = 1;
const FNV1A_64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;

#[derive(Clone, Debug, Default, Serialize)]
struct MigrationVariantReport {
    label: String,
    state_copy_bytes: usize,
    phase1_ops: usize,
    phase1_bytes: u64,
    phase1_us_max: u64,
    phase2a_us: u64,
    phase2b_ops: usize,
    phase2b_bytes: u64,
    phase2b_us_max: u64,
    phase2c_restore_us_max: u64,
    restore_sequence: i64,
    restore_completion_frame: usize,
    transferred_row_fnv64_per_rank: Vec<String>,
    total_flip_pause_us: u64,
    verify_rounds: usize,
    tokens_per_rank: Vec<usize>,
    common_prefix_len: usize,
    first_tokens: Vec<u32>,
    first_tokens_per_rank: Vec<Vec<u32>>,
    bit_exact_parity: bool,
    divergence: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize)]
struct UnmigratedControlReport {
    peer_slot: usize,
    restore_sequence: i64,
    restore_completion_frame: usize,
    state_row_fnv64_per_rank: Vec<String>,
    tail_page_fnv64_per_rank: Vec<Option<String>>,
    pre_round0_pending_per_rank: Vec<i64>,
    verify_rounds: usize,
    tokens_per_rank: Vec<usize>,
    common_prefix_len: usize,
    rank0_unmigrated_first_tokens: Vec<u32>,
    peer_migrated_first_tokens: Vec<u32>,
    first_tokens_per_rank: Vec<Vec<u32>>,
    matches_probe_1a: bool,
    bit_exact_parity: bool,
    divergence: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize)]
struct HydrationProbeReport {
    source_rank: usize,
    snapshot_row: usize,
    hit_blocks: usize,
    hit_tokens: usize,
    hydration_ops: usize,
    hydration_bytes: u64,
    hydration_p2p_us_max: u64,
    hydration_restore_us_max: u64,
    restore_sequence: i64,
    restore_completion_frame: usize,
    first_token_per_rank: Vec<u32>,
    tokens_per_rank: Vec<usize>,
    common_prefix_len: usize,
    first_tokens_per_rank: Vec<Vec<u32>>,
    bit_exact_parity: bool,
    divergence: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
struct ProbeSummaryReceipt {
    world_size: usize,
    gpus: Vec<i32>,
    kv_planes: usize,
    page_tokens: usize,
    page_bytes: usize,
    state_row_bytes: usize,
    state_block_rows: usize,
    prompt_tokens: usize,
    prefix_rounds: usize,
    verify_rounds: usize,
    eos_ids: Vec<u32>,
    prefix_consumed: usize,
    prefix_generated: usize,
    prefix_pending_token: u32,
    prefix_tokens: Vec<u32>,
    prefix_hit_eos: bool,
    spec_proposal_graph: Option<String>,
    spec_verify_graph: String,
    distinct_page_bases: Vec<u32>,
    probe_1a_snapshot_sealed: MigrationVariantReport,
    probe_1b_raw_live_row: MigrationVariantReport,
    probe_1c_unmigrated_control: UnmigratedControlReport,
    raw_live_row_matches_snapshot_sealed: bool,
    probe_2_checkpoint_hydration: HydrationProbeReport,
    sentinel_row0_intact: bool,
    overall_pass: bool,
}

#[derive(Clone, Debug, Default)]
struct BroadcastPrefillRung {
    graph: String,
    done: bool,
}

#[derive(Clone, Debug, Default)]
struct BroadcastPrefixState {
    consumed_tokens: usize,
    generated: usize,
    prompt_len: usize,
    pending_token: u32,
    prefix_tokens: Vec<u32>,
    hit_eos: bool,
    r0_pages: Vec<u32>,
    max_submission: i64,
    lag_tokens: Option<usize>,
}

#[derive(Clone, Debug, Default)]
struct BroadcastHydrationState {
    source_rank: usize,
    snapshot_row: usize,
    hit_blocks: usize,
    src_pages: Vec<u32>,
    max_submission: i64,
}

struct ProbeShared {
    peer_slots: Vec<Option<PeerRankMemory>>,
    peer_table: Option<Arc<PeerMemoryTable>>,
    page_tokens: usize,
    effective_prompt_tokens: usize,
    eos_ids: Vec<u32>,
    prefill_rung: BroadcastPrefillRung,
    prefix_state: BroadcastPrefixState,
    hydration_state: BroadcastHydrationState,
    distinct_page_bases: Vec<u32>,
    spec_proposal: Option<String>,
    spec_verify: String,
    round_finished: Vec<bool>,
    sync_submissions: Vec<i64>,
    // Per-rank measurements for Probe 1a (snapshot-sealed 1-row)
    p1a_phase1_us: Vec<u64>,
    p1a_phase1_ops: Vec<usize>,
    p1a_phase1_bytes: Vec<u64>,
    p1a_phase2a_us: u64,
    p1a_phase2b_us: Vec<u64>,
    p1a_phase2b_ops: Vec<usize>,
    p1a_phase2b_bytes: Vec<u64>,
    p1a_restore_us: Vec<u64>,
    p1a_restore_seq: i64,
    p1a_restore_frame: usize,
    p1a_transferred_row_fnv64: Vec<String>,
    p1a_tokens: Vec<Vec<u32>>,
    // Per-rank measurements for Probe 1b (raw live-row diagnostic, fail-soft)
    p1b_phase1_us: Vec<u64>,
    p1b_phase1_ops: Vec<usize>,
    p1b_phase1_bytes: Vec<u64>,
    p1b_phase2a_us: u64,
    p1b_phase2b_us: Vec<u64>,
    p1b_phase2b_ops: Vec<usize>,
    p1b_phase2b_bytes: Vec<u64>,
    p1b_restore_us: Vec<u64>,
    p1b_restore_seq: i64,
    p1b_restore_frame: usize,
    p1b_transferred_row_fnv64: Vec<String>,
    p1b_restore_errors: Vec<Option<String>>,
    p1b_tokens: Vec<Vec<u32>>,
    // Per-rank measurements for Probe 1c (unmigrated Rank 0 slot 0 vs migrated peers)
    p1c_restore_seq: i64,
    p1c_restore_frame: usize,
    p1c_state_row_fnv64: Vec<String>,
    p1c_tail_page_fnv64: Vec<Option<String>>,
    p1c_pre_round0_pending: Vec<i64>,
    p1c_tokens: Vec<Vec<u32>>,
    // Per-rank measurements for Probe 2
    p2_p2p_us: Vec<u64>,
    p2_ops: Vec<usize>,
    p2_bytes: Vec<u64>,
    p2_restore_us: Vec<u64>,
    p2_restore_seq: i64,
    p2_restore_frame: usize,
    p2_first_tokens: Vec<u32>,
    p2_tokens: Vec<Vec<u32>>,
    sentinel_ok: Vec<bool>,
}

/// Process-wide coordinator for `ember dual-mode-probe`.
pub(crate) struct DualModeProbeRuntime {
    opts: DualModeProbeOpts,
    world_size: usize,
    barrier: AbortableBarrier,
    shared: Mutex<ProbeShared>,
}

impl DualModeProbeRuntime {
    #[cfg(feature = "cuda")]
    fn new(opts: DualModeProbeOpts) -> Self {
        let w = opts.gpus.len().max(1);
        Self {
            opts,
            world_size: w,
            barrier: AbortableBarrier::new(w),
            shared: Mutex::new(ProbeShared {
                peer_slots: vec![None; w],
                peer_table: None,
                page_tokens: 128,
                effective_prompt_tokens: 300,
                eos_ids: Vec::new(),
                prefill_rung: BroadcastPrefillRung::default(),
                prefix_state: BroadcastPrefixState::default(),
                hydration_state: BroadcastHydrationState::default(),
                distinct_page_bases: vec![0; w],
                spec_proposal: None,
                spec_verify: String::new(),
                round_finished: vec![false; w],
                sync_submissions: vec![0; w],
                p1a_phase1_us: vec![0; w],
                p1a_phase1_ops: vec![0; w],
                p1a_phase1_bytes: vec![0; w],
                p1a_phase2a_us: 0,
                p1a_phase2b_us: vec![0; w],
                p1a_phase2b_ops: vec![0; w],
                p1a_phase2b_bytes: vec![0; w],
                p1a_restore_us: vec![0; w],
                p1a_restore_seq: 0,
                p1a_restore_frame: 0,
                p1a_transferred_row_fnv64: vec![String::new(); w],
                p1a_tokens: vec![Vec::new(); w],
                p1b_phase1_us: vec![0; w],
                p1b_phase1_ops: vec![0; w],
                p1b_phase1_bytes: vec![0; w],
                p1b_phase2a_us: 0,
                p1b_phase2b_us: vec![0; w],
                p1b_phase2b_ops: vec![0; w],
                p1b_phase2b_bytes: vec![0; w],
                p1b_restore_us: vec![0; w],
                p1b_restore_seq: 0,
                p1b_restore_frame: 0,
                p1b_transferred_row_fnv64: vec![String::new(); w],
                p1b_restore_errors: vec![None; w],
                p1b_tokens: vec![Vec::new(); w],
                p1c_restore_seq: 0,
                p1c_restore_frame: 0,
                p1c_state_row_fnv64: vec![String::new(); w],
                p1c_tail_page_fnv64: vec![None; w],
                p1c_pre_round0_pending: vec![-1; w],
                p1c_tokens: vec![Vec::new(); w],
                p2_p2p_us: vec![0; w],
                p2_ops: vec![0; w],
                p2_bytes: vec![0; w],
                p2_restore_us: vec![0; w],
                p2_restore_seq: 0,
                p2_restore_frame: 0,
                p2_first_tokens: vec![0; w],
                p2_tokens: vec![Vec::new(); w],
                sentinel_ok: vec![false; w],
            }),
        }
    }

    /// Called by each rank during `serve/run.rs` boot right after mapping its
    /// KV planes and `state_pool`.
    pub(crate) fn register_peer_memory(&self, mem: PeerRankMemory) -> Result<()> {
        let mut g = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        ensure!(
            mem.rank < self.world_size,
            "probe rank {} outside world_size {}",
            mem.rank,
            self.world_size
        );
        let idx = mem.rank;
        g.peer_slots[idx] = Some(mem);
        if g.peer_slots.iter().all(Option::is_some) {
            let slots: Vec<PeerRankMemory> = g
                .peer_slots
                .iter()
                .map(|s| s.clone().expect("all ranks populated"))
                .collect();
            g.peer_table = Some(Arc::new(PeerMemoryTable::new(slots)?));
        }
        Ok(())
    }

    fn peer_table(&self) -> Result<Arc<PeerMemoryTable>> {
        self.shared
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .peer_table
            .as_ref()
            .map(Arc::clone)
            .context("PeerMemoryTable was not built across all probe ranks")
    }

    /// Synchronize `serving.submission` to the world max across all `W` ranks
    /// after any rank-asymmetric `snapshot*` or `restore*` call so every rank
    /// enters the next `restore*` or lockstep verify wave on the exact same
    /// submission sequence and completion frame index (`seq & 1`).
    fn sync_submission(&self, rank: usize, serving: &mut Serving) -> Result<()> {
        {
            let mut g = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            g.sync_submissions[rank] = serving.submission;
        }
        self.barrier.wait()?;
        let max_sub = self
            .shared
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .sync_submissions
            .iter()
            .copied()
            .max()
            .unwrap_or(serving.submission);
        serving.submission = serving.submission.max(max_sub);
        self.barrier.wait()?;
        Ok(())
    }

    /// Synchronize whether any rank has already ended (`EOS` / spent budget)
    /// before launching the next collective verify round so an early stop on
    /// one rank can never desynchronize `LaunchGate` or EP4 collectives.
    fn any_rank_finished_round(&self, rank: usize, my_finished: bool) -> Result<bool> {
        {
            let mut g = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            g.round_finished[rank] = my_finished;
        }
        self.barrier.wait()?;
        let any_finished = self
            .shared
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .round_finished
            .iter()
            .any(|&f| f);
        self.barrier.wait()?;
        Ok(any_finished)
    }

    /// Execute Gate G0.5 Probe 1a, Probe 1b, Probe 1c, Probe 2, and sentinel
    /// check on this booted `Serving` rank in lockstep with its `W - 1`
    /// siblings. Any error aborts the shared barrier immediately so peer ranks
    /// never hang.
    pub(crate) fn run_rank(&self, serving: &mut Serving) -> Result<()> {
        let rank = serving.rank;
        let _panic_guard = BarrierPanicGuard {
            barrier: &self.barrier,
            rank,
        };
        let res = self.run_rank_inner(serving);
        if let Err(ref err) = res {
            self.barrier.abort(&format!("rank {rank}: {err:#}"));
        }
        res
    }

    fn run_rank_inner(&self, serving: &mut Serving) -> Result<()> {
        let rank = serving.rank;
        let w = self.world_size;
        self.barrier.wait()?;
        let memory = self.peer_table()?;
        ensure!(
            serving.s.session.is_some(),
            "dual-mode-probe requires a live CUDA session"
        );
        ensure!(
            serving.max_batch >= 6,
            "dual-mode-probe requires max_batch >= 6 (got {})",
            serving.max_batch
        );
        // Tag every rank with the same non-zero cohort generation so
        // `LaunchGate`'s multi-rank untagged-cohort guard (`serve/launch.rs`)
        // admits the probe's lockstep collective launches.
        serving.generation = 1;

        let page_tokens = serving.page_tokens.max(1);
        let prompt_tokens = self.opts.prompt_tokens.max(2 * page_tokens + 32);
        let max_spec_tokens = (self.opts.prefix_rounds + self.opts.verify_rounds)
            .saturating_mul(8)
            .saturating_add(16);
        let budget_usize = max_spec_tokens.max(256);
        let budget = u32::try_from(budget_usize).unwrap_or(u32::MAX);
        let hit_blocks = 2usize;
        let hit_tokens = hit_blocks * page_tokens;
        let suffix_len = 32usize;

        let snap_row_p1_i64 = serving.slot_lo;
        ensure!(
            snap_row_p1_i64 > 0 && snap_row_p1_i64 <= serving.slot_hi,
            "package exposes no valid snapshot ring [{}..={}] for Gate G0.5 probe",
            serving.slot_lo,
            serving.slot_hi
        );
        let snap_row_p2_i64 = if snap_row_p1_i64 < serving.slot_hi {
            snap_row_p1_i64 + 1
        } else {
            snap_row_p1_i64
        };
        let snap_row_p1 =
            usize::try_from(snap_row_p1_i64).context("Probe 1 snapshot row overflows usize")?;
        let snap_row_p2 =
            usize::try_from(snap_row_p2_i64).context("Probe 2 snapshot row overflows usize")?;

        // Snapshot sentinel row 0 (`state_pool[0]`) head + tail bytes before any probe work.
        let (sent_va, _, sent_row_bytes) = memory.state_row_va(rank, 0)?;
        let sent_sample = sent_row_bytes.min(4096);
        let sent_head_before = read_device_slice(serving, sent_va, sent_sample)?;
        let sent_tail_before = read_device_slice(
            serving,
            sent_va + (sent_row_bytes - sent_sample) as u64,
            sent_sample,
        )?;

        // Pick smallest-batch speculative pair (preferring split `packed-proposal1x*`
        // + `packed-verify1x*` when packed target masks are active).
        let (proposal_graph, verify_named) = select_probe_spec_graphs(serving)?;
        let verify_graph = verify_named.name.clone();
        let execution_rows = serving
            .mtp_catalog
            .as_ref()
            .map(|c| c.execution_rows())
            .unwrap_or_else(|| u64::try_from(serving.state_block_rows.max(1)).unwrap_or(1));
        if rank == 0 {
            let mut g = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            g.page_tokens = page_tokens;
            g.effective_prompt_tokens = prompt_tokens;
            g.eos_ids = serving.eos.clone();
            g.spec_proposal = proposal_graph.clone();
            g.spec_verify = verify_graph.clone();
        }

        // Deterministic real-vocabulary prompts via the package's own tokenizer.
        // Probe 1 uses a clean, unbroken continuation cue at the exact tail of
        // `prompt_tokens` so `prefix_rounds` and `verify_rounds` stay in high-
        // confidence prose without mid-sentence truncation or early `<EOS>`.
        let prompt_ids = build_deterministic_continuation_prompt(serving, prompt_tokens)?;
        let turn1_ids = build_deterministic_prompt(serving, hit_tokens)?;
        let turn2_suffix_ids = build_deterministic_suffix(serving, suffix_len)?;

        let mut sampling = ember_core::stage::Sampling {
            seed: 42,
            temperature: 1.0,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            top_k: 1,
        };
        sampling.make_greedy();

        // Allocate strictly rank-disjoint physical KV pages by temporarily holding
        // `rank * 16` offset leases before leasing working pages, then releasing the offset.
        let total_probe_pages = (prompt_tokens + budget_usize).div_ceil(page_tokens) + 4;
        let p2_pages_needed = (hit_tokens + suffix_len + budget_usize).div_ceil(page_tokens) + 2;
        let offset_leases = lease_pages_from_pool(serving, rank * 16)?;
        let (pages_1a, leases_1a) = lease_pages_from_pool(serving, total_probe_pages)?;
        let (pages_1b, leases_1b) = lease_pages_from_pool(serving, total_probe_pages)?;
        let (pages_1c, leases_1c) = lease_pages_from_pool(serving, total_probe_pages)?;
        let (pages_2, leases_2) = lease_pages_from_pool(serving, p2_pages_needed)?;
        let (r0_src_pages, r0_src_leases) = if rank == 0 {
            lease_pages_from_pool(serving, total_probe_pages)?
        } else {
            (Vec::new(), Vec::new())
        };
        let (p2_src_pages, p2_src_leases) = if rank == w - 1 {
            lease_pages_from_pool(serving, p2_pages_needed)?
        } else {
            (Vec::new(), Vec::new())
        };
        drop(offset_leases);

        // Fail closed if any leased probe KV page overlaps the KV pages aliased
        // by our chosen snapshot ring rows (`c64sx3` aliases from the top of the
        // KV pool downward, while pool leases start from page 0 upward).
        for &(snap_slot, label) in &[
            (snap_row_p1_i64, "Probe 1 snapshot row"),
            (snap_row_p2_i64, "Probe 2 snapshot row"),
        ] {
            for pages in [
                &pages_1a,
                &pages_1b,
                &pages_1c,
                &pages_2,
                &r0_src_pages,
                &p2_src_pages,
            ] {
                assert_pages_disjoint_from_snapshot_alias(
                    serving.snapshot_row_lo,
                    &serving.snapshot_pages,
                    snap_slot,
                    pages,
                    label,
                )?;
            }
        }

        {
            let mut g = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            g.distinct_page_bases[rank] = pages_1a.first().copied().unwrap_or(0);
        }

        // Dedicated non-blocking P2P stream on this rank's CUDA context.
        let cuda = std::rc::Rc::clone(&serving.s.cuda);
        let p2p_stream = cuda.stream_create().context("creating probe P2P stream")?;
        let backend = CudaPeerBackend::new(rank, &cuda);

        // =====================================================================
        // PROBE 1: Step 1.1 — Rank 0 Prefill + `prefix_rounds` Greedy Speculative
        // Decode on `slot 0` while Ranks `1..W` participate zero-live in EP4.
        // =====================================================================
        let gen1: i64 = 101;
        let r0_pages_i32: Vec<i32> = r0_src_pages.iter().map(|&p| p as i32).collect();
        let mut r0_sidecar: Option<crate::mtp_serve::ServingLane> = None;
        let mut r0_prefix_tokens: Vec<u32> = Vec::new();
        if rank == 0 {
            let state_slot0 = serving.live_state_slot(0);
            serving.execute_rank_local_init(
                0,
                state_slot0,
                gen1,
                &r0_pages_i32,
                &sampling,
                budget,
                None,
                PROBE_EOS_COUNT,
            )?;
            let ladder = plan_probe_prefill_rungs(serving, prompt_ids.len())?;
            for (rung_idx, (graph, start, end, sample)) in ladder.into_iter().enumerate() {
                {
                    let mut g = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                    g.prefill_rung = BroadcastPrefillRung {
                        graph: graph.clone(),
                        done: false,
                    };
                }
                self.barrier.wait()?;
                let fp = probe_fingerprint(1, rung_idx as u64, &graph, 0);
                let frame = run_probe_prefill_rung(
                    serving,
                    &graph,
                    0,
                    state_slot0,
                    gen1,
                    &prompt_ids[start..end],
                    &prompt_ids,
                    start,
                    &r0_pages_i32,
                    &sampling,
                    budget,
                    sample,
                    fp,
                )?;
                if sample {
                    let record =
                        crate::session::read_completion_record_from(&serving.s, frame, 0, None)
                            .context("reading Probe 1 admission completion record")?;
                    let first_raw = crate::session::read_pending(&serving.s, 0);
                    let first_tok = u32::try_from(first_raw)
                        .with_context(|| format!("invalid Probe 1 first token {first_raw}"))?;
                    let mut sidecar = crate::mtp_serve::ServingLane::from_admission_record(
                        &record,
                        gen1,
                        prompt_ids.len(),
                        first_tok,
                        budget_usize,
                        (prompt_ids.len() + budget_usize + 128).max(4096),
                        serving.eos.clone(),
                        PROBE_EOS_POLICY,
                        serving.tokenizer.vocab_len() as u32,
                        false,
                        false,
                    )?;
                    verify_named.apply_commit_lag(&mut sidecar.limits);
                    r0_prefix_tokens.push(first_tok);
                    r0_sidecar = Some(sidecar);
                }
                self.barrier.wait()?;
            }
            {
                let mut g = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                g.prefill_rung = BroadcastPrefillRung {
                    graph: String::new(),
                    done: true,
                };
            }
            self.barrier.wait()?;
        } else {
            let mut rung_idx = 0u64;
            loop {
                self.barrier.wait()?;
                let rung = self
                    .shared
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .prefill_rung
                    .clone();
                if rung.done {
                    break;
                }
                let fp = probe_fingerprint(1, rung_idx, &rung.graph, 0);
                serving.launch_gate_graph = None;
                serving.launch_fingerprint = Some(fp);
                serving.launch_dp_ep_zero_live_with(&rung.graph, true)?;
                serving.launch_fingerprint = None;
                self.barrier.wait()?;
                rung_idx += 1;
            }
        }

        // Run `prefix_rounds` greedy speculative rounds on Rank 0 (`slot 0`), peers zero-live.
        for round in 0..self.opts.prefix_rounds {
            let my_finished = rank == 0
                && r0_sidecar
                    .as_ref()
                    .is_some_and(|s| s.lane.end.is_some() || s.lane.pending.is_none());
            if self.any_rank_finished_round(rank, my_finished)? {
                break;
            }
            let fp = probe_fingerprint(2, round as u64, &verify_graph, 0);
            if rank == 0 {
                let sidecar = r0_sidecar
                    .as_mut()
                    .context("Rank 0 missing sidecar after Probe 1 prefill")?;
                let emitted = run_probe_spec_step(
                    serving,
                    proposal_graph.as_deref(),
                    &verify_named,
                    execution_rows,
                    0,
                    gen1,
                    sidecar,
                    &r0_pages_i32,
                    &sampling,
                    budget,
                    None,
                    fp,
                )?;
                r0_prefix_tokens.extend_from_slice(&emitted);
            } else {
                serving.launch_gate_graph = None;
                serving.launch_fingerprint = Some(fp);
                serving.launch_dp_ep_zero_live_with(&verify_graph, true)?;
                serving.launch_fingerprint = None;
            }
            self.barrier.wait()?;
        }

        // Broadcast Rank 0's post-prefix state & sync max submission counter across ranks.
        if rank == 0 {
            let sidecar = r0_sidecar.as_ref().expect("Rank 0 sidecar");
            ensure!(
                sidecar.lane.end.is_none(),
                "Rank 0 lane ended during prefix_rounds ({:?}) before migration \
                 (consumed={}, generated={}, pending={:?})",
                sidecar.lane.end,
                sidecar.lane.consumed,
                sidecar.lane.generated,
                sidecar.lane.pending,
            );
            let pending_tok = sidecar
                .lane
                .pending
                .context("Rank 0 lane has no pending token after prefix_rounds before migration")?;
            let hit_eos = prefix_tokens_hit_eos(&r0_prefix_tokens, &serving.eos);
            let mut g = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            g.prefix_state = BroadcastPrefixState {
                consumed_tokens: sidecar.lane.consumed,
                generated: sidecar.lane.generated,
                prompt_len: sidecar.lane.prompt_tokens,
                pending_token: pending_tok,
                prefix_tokens: r0_prefix_tokens.clone(),
                hit_eos,
                r0_pages: r0_src_pages.clone(),
                max_submission: serving.submission,
                lag_tokens: sidecar.limits.lag_tokens,
            };
        }
        self.barrier.wait()?;
        let prefix = self
            .shared
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .prefix_state
            .clone();
        serving.submission = serving.submission.max(prefix.max_submission + 10);
        self.sync_submission(rank, serving)?;

        let whole_blocks = prefix.consumed_tokens / page_tokens;
        let total_pages = prefix.consumed_tokens.div_ceil(page_tokens);
        let remaining_budget = budget.saturating_sub(prefix.generated as u32).max(16);

        // =====================================================================
        // PROBE 1a: Snapshot-Sealed 1-Row Live Migration (`3.04 MB` -> slot 2)
        //
        // Phase 1: P2P whole immutable pages (Ranks 1..W).
        // Phase 2a: Rank 0 rank-local `snapshot*` (`slot 0 -> snap_row_p1`),
        //           stamping `Consumed` + packing any partial tail page into
        //           the 3.04 MB continuation row while leaving `slot 0` intact.
        // Phase 2b: Ranks 1..W P2P-copy `snap_row_p1` (`3.04 MB`, 1 op).
        // Phase 2c: ALL `W` ranks execute rank-local `restore*`
        //           (`prefix_slot = snap_row_p1 != state_slot`) into `slot 2`
        //           and seed `request_pending_token[2] = prefix.pending_token`
        //           on round 0.
        // =====================================================================
        {
            let dst_slot = 2usize;
            let gen_id: i64 = 201;
            let dst_state_slot = serving.live_state_slot(dst_slot as i64);

            // Phase 1: coalesced whole-page P2P on `p2p_stream` (Ranks 1..W).
            let (p1_ops, p1_bytes, p1_us) = if rank != 0 && whole_blocks > 0 {
                let copies: Vec<ResolvedPageCopy> = (0..whole_blocks)
                    .map(|b| ResolvedPageCopy {
                        lane_id: gen_id as u64,
                        src_rank: 0,
                        dst_rank: rank,
                        block_index: b,
                        src_page_id: prefix.r0_pages[b],
                        dst_page_id: pages_1a[b],
                    })
                    .collect();
                let ops = coalesce_peer_page_copies(&copies, &memory)?;
                let t0 = Instant::now();
                let mut bytes = 0u64;
                for op in &ops {
                    backend.copy_peer_async(
                        rank, p2p_stream, op.dst_va, op.dst_ctx, op.src_va, op.src_ctx, op.bytes,
                    )?;
                    bytes = bytes.saturating_add(op.bytes as u64);
                }
                backend.stream_sync(rank, p2p_stream)?;
                (ops.len(), bytes, t0.elapsed().as_micros() as u64)
            } else {
                (0, 0, 0)
            };
            self.barrier.wait()?;

            // Phase 2a: Rank 0 seals `slot 0` -> `snap_row_p1` via production rank-local `snapshot*`.
            let p2a_us = if rank == 0 {
                let state_slot0 = serving.live_state_slot(0);
                let t0 = Instant::now();
                serving.execute_rank_local_snapshot(
                    0,
                    state_slot0,
                    snap_row_p1_i64,
                    gen1,
                    prefix.consumed_tokens,
                    prefix.generated,
                    &r0_pages_i32,
                    &sampling,
                    budget,
                    PROBE_EOS_COUNT,
                )?;
                t0.elapsed().as_micros() as u64
            } else {
                0
            };
            // Sync `serving.submission` across all `W` ranks AFTER Rank 0's `snapshot*`
            // so all ranks run Phase-2c `restore*` and verify rounds on the exact same
            // submission sequence and completion frame index (`seq & 1`).
            self.sync_submission(rank, serving)?;

            // Phase 2b: Ranks 1..W pull `snap_row_p1` (`3.04 MB`, carrying SWA +
            // DSpark draft state + any partial tail page) into their own `snap_row_p1`.
            let (p2b_ops, p2b_bytes, p2b_us) = if rank != 0 {
                let t0 = Instant::now();
                let (s_va, s_ctx, row_bytes) = memory.state_row_va(0, snap_row_p1)?;
                let (d_va, d_ctx, _) = memory.state_row_va(rank, snap_row_p1)?;
                backend.copy_peer_async(
                    rank,
                    serving.stream,
                    d_va,
                    d_ctx,
                    s_va,
                    s_ctx,
                    row_bytes,
                )?;
                backend.stream_sync(rank, serving.stream)?;
                (1usize, row_bytes as u64, t0.elapsed().as_micros() as u64)
            } else {
                (0, 0, 0)
            };
            // Barrier 2: ensure every peer finished P2P-reading Rank 0's
            // `snap_row_p1` before any rank hashes witnesses or enters Phase-2c
            // `restore*` (matches production `commit_rank_phase2` Barrier 2).
            self.barrier.wait()?;
            let (snap_va, _, snap_len) = memory.state_row_va(rank, snap_row_p1)?;
            let p1a_transferred_row_fnv64 = hash_device_region_fnv64(serving, snap_va, snap_len)?;

            // Rank 0 shares read-only immutable whole pages `r0_src_pages[..whole_blocks]`
            // and binds fresh `pages_1a[whole_blocks..]` for the unpacked tail + decode
            // pages so `slot 0`'s live tail page stays 100% untouched.
            let active_pages_i32: Vec<i32> = if rank == 0 {
                let mut v: Vec<i32> = r0_pages_i32[..whole_blocks].to_vec();
                v.extend(pages_1a[whole_blocks..].iter().map(|&p| p as i32));
                v
            } else {
                pages_1a.iter().map(|&p| p as i32).collect()
            };

            // Phase 2c: ALL `W` ranks execute production rank-local `restore*`
            // (`prefix_slot = snap_row_p1 != state_slot`) on an ODD submission
            // sequence (`completion_frame == 1` on two-frame tables), dynamically
            // proving the non-frame-0 production restore readback path.
            align_submission_for_next_parity(&mut serving.submission, true);
            let t_restore = Instant::now();
            serving.execute_rank_local_restore(
                dst_slot as i64,
                dst_state_slot,
                snap_row_p1_i64,
                gen_id,
                prefix.consumed_tokens,
                &active_pages_i32,
                &sampling,
                remaining_budget,
                None,
                PROBE_EOS_COUNT,
                false,
            )?;
            let restore_us = t_restore.elapsed().as_micros() as u64;
            let p1a_restore_seq = serving.submission;
            let p1a_restore_frame =
                ember_core::stage_contract::completion_frame(&serving.s.plan, p1a_restore_seq);
            self.barrier.wait()?;

            let mut sidecar = build_migrated_sidecar(
                serving,
                &verify_named,
                gen_id,
                prefix.prompt_len,
                prefix.consumed_tokens,
                prefix.pending_token,
                prefix.lag_tokens,
                remaining_budget as usize,
            );
            let mut emitted_all = Vec::new();
            for round in 0..self.opts.verify_rounds {
                let my_finished = sidecar.lane.end.is_some() || sidecar.lane.pending.is_none();
                if self.any_rank_finished_round(rank, my_finished)? {
                    break;
                }
                let fp = probe_fingerprint(10, round as u64, &verify_graph, dst_slot);
                let seed_pending = (round == 0).then_some(prefix.pending_token);
                let emitted = run_probe_spec_step(
                    serving,
                    proposal_graph.as_deref(),
                    &verify_named,
                    execution_rows,
                    dst_slot,
                    gen_id,
                    &mut sidecar,
                    &active_pages_i32,
                    &sampling,
                    remaining_budget,
                    seed_pending,
                    fp,
                )?;
                emitted_all.extend_from_slice(&emitted);
                self.barrier.wait()?;
            }

            {
                let mut g = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                g.p1a_phase1_us[rank] = p1_us;
                g.p1a_phase1_ops[rank] = p1_ops;
                g.p1a_phase1_bytes[rank] = p1_bytes;
                if rank == 0 {
                    g.p1a_phase2a_us = p2a_us;
                }
                g.p1a_phase2b_us[rank] = p2b_us;
                g.p1a_phase2b_ops[rank] = p2b_ops;
                g.p1a_phase2b_bytes[rank] = p2b_bytes;
                g.p1a_restore_us[rank] = restore_us;
                if rank == 0 {
                    g.p1a_restore_seq = p1a_restore_seq;
                    g.p1a_restore_frame = p1a_restore_frame;
                }
                g.p1a_transferred_row_fnv64[rank] = p1a_transferred_row_fnv64;
                g.p1a_tokens[rank] = emitted_all;
            }
            self.barrier.wait()?;
        }

        // =====================================================================
        // PROBE 1b (Fail-Soft Diagnostic): Raw Un-Snapshotted Live-Row Copy
        // (`state_block_rows * 3.04 MB` -> slot 3) + In-Place `restore*`
        // (`prefix_slot == state_slot`).
        //
        // Empirically tests whether the package's `restore*` validator accepts
        // a raw live row without `snapshot*` and with `source == destination`.
        // Refusals are synchronized across all ranks and recorded cleanly in
        // `probe_1b_raw_live_row.divergence` without aborting the probe.
        // =====================================================================
        {
            let dst_slot = 3usize;
            let gen_id: i64 = 301;
            let dst_state_slot = serving.live_state_slot(dst_slot as i64);

            let (p1_ops, p1_bytes, p1_us) = if rank != 0 && whole_blocks > 0 {
                let copies: Vec<ResolvedPageCopy> = (0..whole_blocks)
                    .map(|b| ResolvedPageCopy {
                        lane_id: gen_id as u64,
                        src_rank: 0,
                        dst_rank: rank,
                        block_index: b,
                        src_page_id: prefix.r0_pages[b],
                        dst_page_id: pages_1b[b],
                    })
                    .collect();
                let ops = coalesce_peer_page_copies(&copies, &memory)?;
                let t0 = Instant::now();
                let mut bytes = 0u64;
                for op in &ops {
                    backend.copy_peer_async(
                        rank, p2p_stream, op.dst_va, op.dst_ctx, op.src_va, op.src_ctx, op.bytes,
                    )?;
                    bytes = bytes.saturating_add(op.bytes as u64);
                }
                backend.stream_sync(rank, p2p_stream)?;
                (ops.len(), bytes, t0.elapsed().as_micros() as u64)
            } else {
                (0, 0, 0)
            };
            self.barrier.wait()?;

            let p2a_us = if rank == 0 {
                let t0 = Instant::now();
                let (src_va, _, copy_bytes) = memory.live_state_row_va(0, 0)?;
                let (dst_va, _, _) = memory.live_state_row_va(0, dst_slot)?;
                backend.copy_dtod_async(0, serving.stream, dst_va, src_va, copy_bytes)?;
                if total_pages > whole_blocks {
                    // Copy Rank 0's mutable tail page D2D into fresh `pages_1b[whole_blocks]`
                    // so `slot 0`'s live tail page stays untouched for Probe 1c.
                    for plane in 0..memory.plane_count() {
                        let (sv, _, bytes) =
                            memory.kv_run_va(0, plane, prefix.r0_pages[whole_blocks], 1)?;
                        let (dv, _, _) = memory.kv_run_va(0, plane, pages_1b[whole_blocks], 1)?;
                        backend.copy_dtod_async(0, serving.stream, dv, sv, bytes)?;
                    }
                }
                backend.stream_sync(0, serving.stream)?;
                t0.elapsed().as_micros() as u64
            } else {
                0
            };
            self.barrier.wait()?;

            let (p2b_ops, p2b_bytes, p2b_us) = if rank != 0 {
                let mut ops_count = 0usize;
                let mut bytes = 0u64;
                let t0 = Instant::now();
                if total_pages > whole_blocks {
                    let tail = ResolvedPageCopy {
                        lane_id: gen_id as u64,
                        src_rank: 0,
                        dst_rank: rank,
                        block_index: whole_blocks,
                        src_page_id: prefix.r0_pages[whole_blocks],
                        dst_page_id: pages_1b[whole_blocks],
                    };
                    let tail_ops = coalesce_peer_page_copies(&[tail], &memory)?;
                    for op in &tail_ops {
                        backend.copy_peer_async(
                            rank,
                            serving.stream,
                            op.dst_va,
                            op.dst_ctx,
                            op.src_va,
                            op.src_ctx,
                            op.bytes,
                        )?;
                        bytes = bytes.saturating_add(op.bytes as u64);
                        ops_count += 1;
                    }
                }
                let (s_va, s_ctx, state_bytes) = memory.live_state_row_va(0, dst_slot)?;
                let (d_va, d_ctx, _) = memory.live_state_row_va(rank, dst_slot)?;
                backend.copy_peer_async(
                    rank,
                    serving.stream,
                    d_va,
                    d_ctx,
                    s_va,
                    s_ctx,
                    state_bytes,
                )?;
                bytes = bytes.saturating_add(state_bytes as u64);
                ops_count += 1;
                backend.stream_sync(rank, serving.stream)?;
                (ops_count, bytes, t0.elapsed().as_micros() as u64)
            } else {
                (0, 0, 0)
            };
            // Barrier 2: ensure every peer finished P2P-reading Rank 0's `dst_slot`
            // live state row and tail page before Rank 0 launches in-place `restore*`.
            self.barrier.wait()?;
            let (p1b_va, _, p1b_len) = memory.live_state_row_va(rank, dst_slot)?;
            let p1b_transferred_row_fnv64 = hash_device_region_fnv64(serving, p1b_va, p1b_len)?;

            let active_pages_i32: Vec<i32> = if rank == 0 {
                let mut v: Vec<i32> = r0_pages_i32[..whole_blocks].to_vec();
                v.extend(pages_1b[whole_blocks..].iter().map(|&p| p as i32));
                v
            } else {
                pages_1b.iter().map(|&p| p as i32).collect()
            };

            let t_restore = Instant::now();
            let restore_res = serving.execute_rank_local_restore(
                dst_slot as i64,
                dst_state_slot,
                dst_state_slot,
                gen_id,
                prefix.consumed_tokens,
                &active_pages_i32,
                &sampling,
                remaining_budget,
                None,
                PROBE_EOS_COUNT,
                true,
            );
            let restore_us = t_restore.elapsed().as_micros() as u64;
            let p1b_restore_seq = serving.submission;
            let p1b_restore_frame =
                ember_core::stage_contract::completion_frame(&serving.s.plan, p1b_restore_seq);
            {
                let mut g = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                g.p1b_phase1_us[rank] = p1_us;
                g.p1b_phase1_ops[rank] = p1_ops;
                g.p1b_phase1_bytes[rank] = p1_bytes;
                if rank == 0 {
                    g.p1b_phase2a_us = p2a_us;
                    g.p1b_restore_seq = p1b_restore_seq;
                    g.p1b_restore_frame = p1b_restore_frame;
                }
                g.p1b_phase2b_us[rank] = p2b_us;
                g.p1b_phase2b_ops[rank] = p2b_ops;
                g.p1b_phase2b_bytes[rank] = p2b_bytes;
                g.p1b_restore_us[rank] = restore_us;
                g.p1b_transferred_row_fnv64[rank] = p1b_transferred_row_fnv64;
                g.p1b_restore_errors[rank] = restore_res.err().map(|e| format!("{e:#}"));
            }
            self.barrier.wait()?;

            let all_restored = self
                .shared
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .p1b_restore_errors
                .iter()
                .all(Option::is_none);

            if all_restored {
                let mut sidecar = build_migrated_sidecar(
                    serving,
                    &verify_named,
                    gen_id,
                    prefix.prompt_len,
                    prefix.consumed_tokens,
                    prefix.pending_token,
                    prefix.lag_tokens,
                    remaining_budget as usize,
                );
                let mut emitted_all = Vec::new();
                for round in 0..self.opts.verify_rounds {
                    let my_finished = sidecar.lane.end.is_some() || sidecar.lane.pending.is_none();
                    if self.any_rank_finished_round(rank, my_finished)? {
                        break;
                    }
                    let fp = probe_fingerprint(11, round as u64, &verify_graph, dst_slot);
                    let seed_pending = (round == 0).then_some(prefix.pending_token);
                    let emitted = run_probe_spec_step(
                        serving,
                        proposal_graph.as_deref(),
                        &verify_named,
                        execution_rows,
                        dst_slot,
                        gen_id,
                        &mut sidecar,
                        &active_pages_i32,
                        &sampling,
                        remaining_budget,
                        seed_pending,
                        fp,
                    )?;
                    emitted_all.extend_from_slice(&emitted);
                    self.barrier.wait()?;
                }
                let mut g = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                g.p1b_tokens[rank] = emitted_all;
            }
            self.sync_submission(rank, serving)?;
        }

        // =====================================================================
        // PROBE 1c: Unmigrated Ground-Truth Control
        //
        // Rank 0 continues its untouched, unmigrated `slot 0` (`gen1 = 101`,
        // zero `restore*`, zero P2P, untouched `request_pending_token[0]`) in
        // the exact same 4-rank EP4 lockstep batch as Ranks `1..W` running
        // P2P-migrated + `restore*`-hydrated pristine `peer_slot = 1`
        // (`gen = 351 > 201`) backed by immutable `pages_1a[..whole_blocks]`
        // plus freshly leased `pages_1c[whole_blocks..]` (zero state or tail-
        // page reuse from Probe 1a's `slot 2`).
        // =====================================================================
        {
            let peer_slot = PROBE_1C_PEER_SLOT;
            let peer_gen: i64 = 351;
            let peer_pages_i32 = build_probe_1c_peer_pages(&pages_1a, &pages_1c, whole_blocks);
            let mut p1c_restore_seq = 0i64;
            let mut p1c_restore_frame = 0usize;
            let mut peer_sidecar = if rank != 0 {
                let dst_state_slot = serving.live_state_slot(peer_slot as i64);
                serving.execute_rank_local_restore(
                    peer_slot as i64,
                    dst_state_slot,
                    snap_row_p1_i64,
                    peer_gen,
                    prefix.consumed_tokens,
                    &peer_pages_i32,
                    &sampling,
                    remaining_budget,
                    None,
                    PROBE_EOS_COUNT,
                    false,
                )?;
                p1c_restore_seq = serving.submission;
                p1c_restore_frame =
                    ember_core::stage_contract::completion_frame(&serving.s.plan, p1c_restore_seq);
                Some(build_migrated_sidecar(
                    serving,
                    &verify_named,
                    peer_gen,
                    prefix.prompt_len,
                    prefix.consumed_tokens,
                    prefix.pending_token,
                    prefix.lag_tokens,
                    remaining_budget as usize,
                ))
            } else {
                None
            };
            // Sync `serving.submission` across Rank 0 (no restore*) and Peers 1..W
            // (ran restore*) so all ranks enter Probe 1c verify rounds on the exact
            // same sequence and completion frame index (`seq & 1`).
            self.sync_submission(rank, serving)?;

            // Capture lightweight pre-round-0 device-state byte-integrity witnesses
            // (<1 ms DtoH, zero extra GPU launches) to discriminate state/page
            // divergence from EP4 BF16 near-tie logit drift directly in JSON.
            let my_slot = if rank == 0 { 0usize } else { peer_slot };
            let (my_state_va, _, my_state_len) = memory.live_state_row_va(rank, my_slot)?;
            let state_row_fnv64 = hash_device_region_fnv64(serving, my_state_va, my_state_len)?;
            let tail_page_fnv64 = if total_pages > whole_blocks {
                let tail_page_id = if rank == 0 {
                    r0_src_pages[whole_blocks]
                } else {
                    pages_1c[whole_blocks]
                };
                Some(hash_kv_page_fnv64(serving, &memory, rank, tail_page_id)?)
            } else {
                None
            };
            let pre_round0_pending = crate::session::read_pending(&serving.s, my_slot as i64);
            self.barrier.wait()?;

            let mut emitted_all = Vec::new();
            for round in 0..self.opts.verify_rounds {
                let my_finished = if rank == 0 {
                    let s = r0_sidecar.as_ref().expect("Rank 0 untouched sidecar");
                    s.lane.end.is_some() || s.lane.pending.is_none()
                } else {
                    let s = peer_sidecar.as_ref().expect("peer sidecar");
                    s.lane.end.is_some() || s.lane.pending.is_none()
                };
                if self.any_rank_finished_round(rank, my_finished)? {
                    break;
                }
                // Shared slot tag `0` so all 4 ranks agree identically at `LaunchGate`.
                let fp = probe_fingerprint(12, round as u64, &verify_graph, 0);
                let emitted = if rank == 0 {
                    let sidecar = r0_sidecar.as_mut().expect("Rank 0 untouched sidecar");
                    run_probe_spec_step(
                        serving,
                        proposal_graph.as_deref(),
                        &verify_named,
                        execution_rows,
                        0,
                        gen1,
                        sidecar,
                        &r0_pages_i32,
                        &sampling,
                        budget,
                        None,
                        fp,
                    )?
                } else {
                    let sidecar = peer_sidecar.as_mut().expect("peer sidecar");
                    let seed_pending = (round == 0).then_some(prefix.pending_token);
                    run_probe_spec_step(
                        serving,
                        proposal_graph.as_deref(),
                        &verify_named,
                        execution_rows,
                        peer_slot,
                        peer_gen,
                        sidecar,
                        &peer_pages_i32,
                        &sampling,
                        remaining_budget,
                        seed_pending,
                        fp,
                    )?
                };
                emitted_all.extend_from_slice(&emitted);
                self.barrier.wait()?;
            }

            {
                let mut g = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                if rank == 1 {
                    g.p1c_restore_seq = p1c_restore_seq;
                    g.p1c_restore_frame = p1c_restore_frame;
                }
                g.p1c_state_row_fnv64[rank] = state_row_fnv64;
                g.p1c_tail_page_fnv64[rank] = tail_page_fnv64;
                g.p1c_pre_round0_pending[rank] = pre_round0_pending;
                g.p1c_tokens[rank] = emitted_all;
            }
            self.barrier.wait()?;
        }

        // =====================================================================
        // PROBE 2: Burst-and-Return Parked Checkpoint Hydration (`snapshot*` on
        // Rank `W - 1` -> P2P to Ranks `0..W-1` `snap_row_p2` -> `restore*`
        // (`prefix_slot = snap_row_p2 != state_slot`) -> Turn-2 Suffix Prefill
        // -> Greedy Speculative Parity across all `W` ranks).
        // =====================================================================
        let src_rank = w - 1;
        let p2_gen_turn1: i64 = 401;
        let p2_gen_turn2: i64 = 501;
        let p2_src_slot = 4usize;
        let p2_dst_slot = 5usize;
        let p2_src_pages_i32: Vec<i32> = p2_src_pages.iter().map(|&p| p as i32).collect();

        if rank == src_rank {
            let src_state_slot = serving.live_state_slot(p2_src_slot as i64);
            serving.execute_rank_local_init(
                p2_src_slot as i64,
                src_state_slot,
                p2_gen_turn1,
                &p2_src_pages_i32,
                &sampling,
                budget,
                None,
                PROBE_EOS_COUNT,
            )?;
            let ladder = plan_probe_prefill_rungs(serving, turn1_ids.len())?;
            for (rung_idx, (graph, start, end, _)) in ladder.into_iter().enumerate() {
                {
                    let mut g = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                    g.prefill_rung = BroadcastPrefillRung {
                        graph: graph.clone(),
                        done: false,
                    };
                }
                self.barrier.wait()?;
                let fp = probe_fingerprint(20, rung_idx as u64, &graph, p2_src_slot);
                let _ = run_probe_prefill_rung(
                    serving,
                    &graph,
                    p2_src_slot as i64,
                    src_state_slot,
                    p2_gen_turn1,
                    &turn1_ids[start..end],
                    &turn1_ids,
                    start,
                    &p2_src_pages_i32,
                    &sampling,
                    budget,
                    false,
                    fp,
                )?;
                self.barrier.wait()?;
            }
            {
                let mut g = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                g.prefill_rung = BroadcastPrefillRung {
                    graph: String::new(),
                    done: true,
                };
            }
            self.barrier.wait()?;

            // Run production rank-local `snapshot*` into `snap_row_p2` at `consumed = hit_tokens`, `generated = 0`.
            serving.execute_rank_local_snapshot(
                p2_src_slot as i64,
                src_state_slot,
                snap_row_p2_i64,
                p2_gen_turn1,
                hit_tokens,
                0,
                &p2_src_pages_i32,
                &sampling,
                budget,
                PROBE_EOS_COUNT,
            )?;
            let mut g = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            g.hydration_state = BroadcastHydrationState {
                source_rank: src_rank,
                snapshot_row: snap_row_p2,
                hit_blocks,
                src_pages: p2_src_pages.clone(),
                max_submission: serving.submission,
            };
        } else {
            let mut rung_idx = 0u64;
            loop {
                self.barrier.wait()?;
                let rung = self
                    .shared
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .prefill_rung
                    .clone();
                if rung.done {
                    break;
                }
                let fp = probe_fingerprint(20, rung_idx, &rung.graph, p2_src_slot);
                serving.launch_gate_graph = None;
                serving.launch_fingerprint = Some(fp);
                serving.launch_dp_ep_zero_live_with(&rung.graph, true)?;
                serving.launch_fingerprint = None;
                self.barrier.wait()?;
                rung_idx += 1;
            }
        }
        self.barrier.wait()?;

        let hyd = self
            .shared
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .hydration_state
            .clone();
        serving.submission = serving.submission.max(hyd.max_submission + 10);
        self.sync_submission(rank, serving)?;

        let dst_state_slot2 = serving.live_state_slot(p2_dst_slot as i64);
        let my_p2_pages_i32: Vec<i32> = if rank == src_rank {
            // Owner reuses its own 2 cached whole pages + fresh suffix/decode pages.
            let mut v: Vec<i32> = hyd.src_pages[..hit_blocks]
                .iter()
                .map(|&p| p as i32)
                .collect();
            v.extend(pages_2[hit_blocks..].iter().map(|&p| p as i32));
            v
        } else {
            pages_2.iter().map(|&p| p as i32).collect()
        };

        // P2P hydrate 2 whole KV pages + 1 snapshot row into each peer's `snap_row_p2`
        // so `restore*` runs with strictly `prefix_slot = snap_row_p2 != state_slot` on all ranks.
        let (hyd_ops, hyd_bytes, hyd_p2p_us) = if rank != src_rank {
            let copies: Vec<ResolvedPageCopy> = (0..hit_blocks)
                .map(|b| ResolvedPageCopy {
                    lane_id: p2_gen_turn2 as u64,
                    src_rank,
                    dst_rank: rank,
                    block_index: b,
                    src_page_id: hyd.src_pages[b],
                    dst_page_id: pages_2[b],
                })
                .collect();
            let ops = coalesce_peer_page_copies(&copies, &memory)?;
            let t0 = Instant::now();
            let mut bytes = 0u64;
            for op in &ops {
                backend.copy_peer_async(
                    rank,
                    serving.stream,
                    op.dst_va,
                    op.dst_ctx,
                    op.src_va,
                    op.src_ctx,
                    op.bytes,
                )?;
                bytes = bytes.saturating_add(op.bytes as u64);
            }
            let (s_va, s_ctx, row_bytes) = memory.state_row_va(src_rank, hyd.snapshot_row)?;
            let (d_va, d_ctx, _) = memory.state_row_va(rank, hyd.snapshot_row)?;
            backend.copy_peer_async(rank, serving.stream, d_va, d_ctx, s_va, s_ctx, row_bytes)?;
            bytes = bytes.saturating_add(row_bytes as u64);
            backend.stream_sync(rank, serving.stream)?;
            (ops.len() + 1, bytes, t0.elapsed().as_micros() as u64)
        } else {
            (0, 0, 0)
        };
        // Barrier 2: ensure every peer finished P2P-reading `src_rank`'s cached
        // pages and `snap_row_p2` before any rank enters Phase-2c `restore*`.
        self.barrier.wait()?;

        // Align Probe 2 `restore*` to an EVEN submission sequence (`completion_frame == 0`),
        // pairing with Probe 1a's ODD sequence (`completion_frame == 1`) so one run proves
        // both frames on production `Serving::execute_rank_local_restore`.
        align_submission_for_next_parity(&mut serving.submission, false);
        let t_hyd_restore = Instant::now();
        serving.execute_rank_local_restore(
            p2_dst_slot as i64,
            dst_state_slot2,
            hyd.snapshot_row as i64,
            p2_gen_turn2,
            hit_tokens,
            &my_p2_pages_i32,
            &sampling,
            budget,
            None,
            PROBE_EOS_COUNT,
            false,
        )?;
        let hyd_restore_us = t_hyd_restore.elapsed().as_micros() as u64;
        let p2_restore_seq = serving.submission;
        let p2_restore_frame =
            ember_core::stage_contract::completion_frame(&serving.s.plan, p2_restore_seq);
        self.barrier.wait()?;

        // All `W` ranks prefill the exact same 32-token Turn-2 suffix simultaneously!
        let mut full_turn2 = turn1_ids.clone();
        full_turn2.extend_from_slice(&turn2_suffix_ids);
        let suffix_graph = select_suffix_prefill_graph(serving, turn2_suffix_ids.len())?;
        let suffix_fp = probe_fingerprint(21, 0, &suffix_graph, p2_dst_slot);
        let suffix_frame = run_probe_prefill_rung(
            serving,
            &suffix_graph,
            p2_dst_slot as i64,
            dst_state_slot2,
            p2_gen_turn2,
            &turn2_suffix_ids,
            &full_turn2,
            hit_tokens,
            &my_p2_pages_i32,
            &sampling,
            budget,
            true,
            suffix_fp,
        )?;
        let turn2_record = crate::session::read_completion_record_from(
            &serving.s,
            suffix_frame,
            p2_dst_slot as i64,
            None,
        )
        .context("reading Probe 2 Turn-2 admission completion record")?;
        let turn2_first_raw = crate::session::read_pending(&serving.s, p2_dst_slot as i64);
        let turn2_first = u32::try_from(turn2_first_raw)
            .with_context(|| format!("invalid Probe 2 Turn-2 first token {turn2_first_raw}"))?;
        let mut p2_sidecar = crate::mtp_serve::ServingLane::from_admission_record(
            &turn2_record,
            p2_gen_turn2,
            full_turn2.len(),
            turn2_first,
            budget_usize,
            (full_turn2.len() + budget_usize + 128).max(4096),
            serving.eos.clone(),
            PROBE_EOS_POLICY,
            serving.tokenizer.vocab_len() as u32,
            false,
            false,
        )?;
        verify_named.apply_commit_lag(&mut p2_sidecar.limits);
        self.barrier.wait()?;

        let mut p2_emitted = vec![turn2_first];
        for round in 0..self.opts.verify_rounds {
            let my_finished = p2_sidecar.lane.end.is_some() || p2_sidecar.lane.pending.is_none();
            if self.any_rank_finished_round(rank, my_finished)? {
                break;
            }
            let fp = probe_fingerprint(22, round as u64, &verify_graph, p2_dst_slot);
            let emitted = run_probe_spec_step(
                serving,
                proposal_graph.as_deref(),
                &verify_named,
                execution_rows,
                p2_dst_slot,
                p2_gen_turn2,
                &mut p2_sidecar,
                &my_p2_pages_i32,
                &sampling,
                budget,
                None,
                fp,
            )?;
            p2_emitted.extend_from_slice(&emitted);
            self.barrier.wait()?;
        }

        // Verify sentinel row `state_pool[0]` stayed 100% untouched!
        let sent_head_after = read_device_slice(serving, sent_va, sent_sample)?;
        let sent_tail_after = read_device_slice(
            serving,
            sent_va + (sent_row_bytes - sent_sample) as u64,
            sent_sample,
        )?;
        let sentinel_ok =
            sent_head_before == sent_head_after && sent_tail_before == sent_tail_after;

        let _ = serving.s.cuda.stream_destroy(p2p_stream);
        drop((
            leases_1a,
            leases_1b,
            leases_1c,
            leases_2,
            r0_src_leases,
            p2_src_leases,
        ));

        {
            let mut g = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            g.p2_p2p_us[rank] = hyd_p2p_us;
            g.p2_ops[rank] = hyd_ops;
            g.p2_bytes[rank] = hyd_bytes;
            g.p2_restore_us[rank] = hyd_restore_us;
            if rank == 0 {
                g.p2_restore_seq = p2_restore_seq;
                g.p2_restore_frame = p2_restore_frame;
            }
            g.p2_first_tokens[rank] = turn2_first;
            g.p2_tokens[rank] = p2_emitted;
            g.sentinel_ok[rank] = sentinel_ok;
        }
        self.barrier.wait()?;
        Ok(())
    }

    /// Emit the structured Gate G0.5 report and fail non-zero on any divergence
    /// or sentinel corruption.
    pub(crate) fn emit_report_and_verify(&self) -> Result<()> {
        let memory = self.peer_table()?;
        let g = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        let min_verify_tokens = self.opts.verify_rounds.max(1);
        let p1a = build_migration_report(
            "1a-snapshot-sealed-one-row",
            memory.state_row_bytes(),
            &g.p1a_phase1_ops,
            &g.p1a_phase1_bytes,
            &g.p1a_phase1_us,
            g.p1a_phase2a_us,
            &g.p1a_phase2b_ops,
            &g.p1a_phase2b_bytes,
            &g.p1a_phase2b_us,
            &g.p1a_restore_us,
            g.p1a_restore_seq,
            g.p1a_restore_frame,
            g.p1a_transferred_row_fnv64.clone(),
            &g.p1a_tokens,
            None,
            self.opts.verify_rounds,
            min_verify_tokens,
        );
        let p1b_restore_refusal = g
            .p1b_restore_errors
            .iter()
            .enumerate()
            .find_map(|(r, err)| err.as_ref().map(|msg| format!("rank {r} restore*: {msg}")));
        let p1b = build_migration_report(
            "1b-raw-live-row",
            memory.live_state_bytes(),
            &g.p1b_phase1_ops,
            &g.p1b_phase1_bytes,
            &g.p1b_phase1_us,
            g.p1b_phase2a_us,
            &g.p1b_phase2b_ops,
            &g.p1b_phase2b_bytes,
            &g.p1b_phase2b_us,
            &g.p1b_restore_us,
            g.p1b_restore_seq,
            g.p1b_restore_frame,
            g.p1b_transferred_row_fnv64.clone(),
            &g.p1b_tokens,
            p1b_restore_refusal,
            self.opts.verify_rounds,
            min_verify_tokens,
        );
        let (p1c_parity, p1c_common_len, p1c_div) =
            check_token_parity(&g.p1c_tokens, min_verify_tokens);
        let p1c_matches_1a = {
            let n = g.p1c_tokens[0].len().min(g.p1a_tokens[0].len());
            n >= min_verify_tokens && g.p1c_tokens[0][..n] == g.p1a_tokens[0][..n]
        };
        let p1c = UnmigratedControlReport {
            peer_slot: PROBE_1C_PEER_SLOT,
            restore_sequence: g.p1c_restore_seq,
            restore_completion_frame: g.p1c_restore_frame,
            state_row_fnv64_per_rank: g.p1c_state_row_fnv64.clone(),
            tail_page_fnv64_per_rank: g.p1c_tail_page_fnv64.clone(),
            pre_round0_pending_per_rank: g.p1c_pre_round0_pending.clone(),
            verify_rounds: self.opts.verify_rounds,
            tokens_per_rank: g.p1c_tokens.iter().map(Vec::len).collect(),
            common_prefix_len: p1c_common_len,
            rank0_unmigrated_first_tokens: g
                .p1c_tokens
                .first()
                .map(|v| v.iter().take(8).copied().collect())
                .unwrap_or_default(),
            peer_migrated_first_tokens: g
                .p1c_tokens
                .get(1)
                .map(|v| v.iter().take(8).copied().collect())
                .unwrap_or_default(),
            first_tokens_per_rank: g
                .p1c_tokens
                .iter()
                .map(|v| v.iter().take(8).copied().collect())
                .collect(),
            matches_probe_1a: p1c_matches_1a,
            bit_exact_parity: p1c_parity,
            divergence: p1c_div,
        };
        let raw_live_row_matches_snapshot_sealed = p1b.bit_exact_parity && {
            let n = g.p1a_tokens[0].len().min(g.p1b_tokens[0].len());
            n >= min_verify_tokens && g.p1a_tokens[0][..n] == g.p1b_tokens[0][..n]
        };
        let (p2_parity, p2_common_len, p2_div) =
            check_token_parity(&g.p2_tokens, min_verify_tokens.saturating_add(1));
        let p2_first_ok = g
            .p2_first_tokens
            .first()
            .is_some_and(|first| g.p2_first_tokens.iter().all(|t| t == first));
        let probe2 = HydrationProbeReport {
            source_rank: g.hydration_state.source_rank,
            snapshot_row: g.hydration_state.snapshot_row,
            hit_blocks: g.hydration_state.hit_blocks,
            hit_tokens: g.hydration_state.hit_blocks * g.page_tokens,
            hydration_ops: g.p2_ops.iter().copied().sum(),
            hydration_bytes: g.p2_bytes.iter().copied().sum(),
            hydration_p2p_us_max: g.p2_p2p_us.iter().copied().max().unwrap_or(0),
            hydration_restore_us_max: g.p2_restore_us.iter().copied().max().unwrap_or(0),
            restore_sequence: g.p2_restore_seq,
            restore_completion_frame: g.p2_restore_frame,
            first_token_per_rank: g.p2_first_tokens.clone(),
            tokens_per_rank: g.p2_tokens.iter().map(Vec::len).collect(),
            common_prefix_len: p2_common_len,
            first_tokens_per_rank: g
                .p2_tokens
                .iter()
                .map(|v| v.iter().take(8).copied().collect())
                .collect(),
            bit_exact_parity: p2_parity && p2_first_ok,
            divergence: if !p2_first_ok {
                Some(format!(
                    "Turn-2 first_token diverged across ranks: {:?}",
                    g.p2_first_tokens
                ))
            } else {
                p2_div
            },
        };
        let sentinel_row0_intact = g.sentinel_ok.iter().all(|&ok| ok);
        let overall_pass = !g.prefix_state.hit_eos
            && (p1a.bit_exact_parity || p1b.bit_exact_parity)
            && p1c.bit_exact_parity
            && probe2.bit_exact_parity
            && sentinel_row0_intact;

        let summary = ProbeSummaryReceipt {
            world_size: self.world_size,
            gpus: self.opts.gpus.clone(),
            kv_planes: memory.plane_count(),
            page_tokens: g.page_tokens,
            page_bytes: memory.total_page_bytes(),
            state_row_bytes: memory.state_row_bytes(),
            state_block_rows: memory.state_block_rows(),
            prompt_tokens: g.effective_prompt_tokens,
            prefix_rounds: self.opts.prefix_rounds,
            verify_rounds: self.opts.verify_rounds,
            eos_ids: g.eos_ids.clone(),
            prefix_consumed: g.prefix_state.consumed_tokens,
            prefix_generated: g.prefix_state.generated,
            prefix_pending_token: g.prefix_state.pending_token,
            prefix_tokens: g.prefix_state.prefix_tokens.clone(),
            prefix_hit_eos: g.prefix_state.hit_eos,
            spec_proposal_graph: g.spec_proposal.clone(),
            spec_verify_graph: g.spec_verify.clone(),
            distinct_page_bases: g.distinct_page_bases.clone(),
            probe_1a_snapshot_sealed: p1a,
            probe_1b_raw_live_row: p1b,
            probe_1c_unmigrated_control: p1c,
            raw_live_row_matches_snapshot_sealed,
            probe_2_checkpoint_hydration: probe2,
            sentinel_row0_intact,
            overall_pass,
        };

        if self.opts.json {
            println!("{}", serde_json::to_string_pretty(&summary)?);
        } else {
            println!("=== Gate G0.5 Dual-Mode Live Migration & Restore Probe ===");
            println!(
                "World: {} GPUs {:?} · {} KV planes ({} B/page, {} tok/page) · state_pool {}x{} B · page bases {:?}",
                summary.world_size,
                summary.gpus,
                summary.kv_planes,
                summary.page_bytes,
                summary.page_tokens,
                summary.state_block_rows,
                summary.state_row_bytes,
                summary.distinct_page_bases,
            );
            println!(
                "Graphs: proposal={:?} verify={} · prompt={} tok · prefix_rounds={} · verify_rounds={} · prefix_hit_eos={}",
                summary.spec_proposal_graph,
                summary.spec_verify_graph,
                summary.prompt_tokens,
                summary.prefix_rounds,
                summary.verify_rounds,
                summary.prefix_hit_eos,
            );
            for v in [
                &summary.probe_1a_snapshot_sealed,
                &summary.probe_1b_raw_live_row,
            ] {
                println!(
                    "Probe {}: state={} B · P1={} us ({} ops, {} B) · P2a={} us · P2b={} us ({} ops, {} B) · P2c restore*={} us · pause={} us · tokens={:?} · parity={}",
                    v.label,
                    v.state_copy_bytes,
                    v.phase1_us_max,
                    v.phase1_ops,
                    v.phase1_bytes,
                    v.phase2a_us,
                    v.phase2b_us_max,
                    v.phase2b_ops,
                    v.phase2b_bytes,
                    v.phase2c_restore_us_max,
                    v.total_flip_pause_us,
                    v.tokens_per_rank,
                    if v.bit_exact_parity { "PASS" } else { "FAIL" },
                );
                if let Some(ref div) = v.divergence {
                    println!("  divergence: {div}");
                }
            }
            println!(
                "Probe 1c (Unmigrated Rank 0 slot 0 vs migrated peer slot {}): seq={} frame={} · tokens={:?} · matches_1a={} · parity={}",
                summary.probe_1c_unmigrated_control.peer_slot,
                summary.probe_1c_unmigrated_control.restore_sequence,
                summary.probe_1c_unmigrated_control.restore_completion_frame,
                summary.probe_1c_unmigrated_control.tokens_per_rank,
                summary.probe_1c_unmigrated_control.matches_probe_1a,
                if summary.probe_1c_unmigrated_control.bit_exact_parity {
                    "PASS"
                } else {
                    "FAIL"
                },
            );
            if let Some(ref div) = summary.probe_1c_unmigrated_control.divergence {
                println!("  divergence: {div}");
            }
            println!(
                "Raw live-row vs snapshot-sealed match: {}",
                summary.raw_live_row_matches_snapshot_sealed
            );
            println!(
                "Probe 2 (Hydration from rank {} snap_row={}): P2P={} us ({} ops, {} B) · restore*={} us · first_tokens={:?} · tokens={:?} · parity={}",
                summary.probe_2_checkpoint_hydration.source_rank,
                summary.probe_2_checkpoint_hydration.snapshot_row,
                summary.probe_2_checkpoint_hydration.hydration_p2p_us_max,
                summary.probe_2_checkpoint_hydration.hydration_ops,
                summary.probe_2_checkpoint_hydration.hydration_bytes,
                summary.probe_2_checkpoint_hydration.hydration_restore_us_max,
                summary.probe_2_checkpoint_hydration.first_token_per_rank,
                summary.probe_2_checkpoint_hydration.tokens_per_rank,
                if summary.probe_2_checkpoint_hydration.bit_exact_parity {
                    "PASS"
                } else {
                    "FAIL"
                },
            );
            if let Some(ref div) = summary.probe_2_checkpoint_hydration.divergence {
                println!("  divergence: {div}");
            }
            println!(
                "Sentinel state_pool[0] intact: {} · OVERALL: {}",
                if summary.sentinel_row0_intact {
                    "PASS"
                } else {
                    "FAIL"
                },
                if summary.overall_pass { "PASS" } else { "FAIL" },
            );
        }

        if !summary.overall_pass {
            bail!("Gate G0.5 dual-mode probe failed parity or sentinel verification");
        }
        Ok(())
    }
}

/// Entry point for `ember dual-mode-probe`.
pub(crate) fn run_dual_mode_probe(opts: DualModeProbeOpts) -> Result<()> {
    ensure!(
        opts.gpus.len() >= 2,
        "dual-mode-probe requires at least 2 GPUs via --gpus (got {:?})",
        opts.gpus
    );
    #[cfg(not(feature = "cuda"))]
    {
        let _ = opts;
        bail!("ember dual-mode-probe requires a CUDA build (--features cuda) with >= 2 GPUs");
    }
    #[cfg(feature = "cuda")]
    {
        let runtime = Arc::new(DualModeProbeRuntime::new(opts.clone()));
        {
            let mut slot = ACTIVE_PROBE.lock().unwrap_or_else(|e| e.into_inner());
            ensure!(
                slot.is_none(),
                "a dual-mode probe is already active in this process"
            );
            *slot = Some(Arc::clone(&runtime));
        }
        let _guard = ActiveProbeResetGuard;
        let first_gpu = opts.gpus[0];
        let cache_cfg = PROBE_SERVE_CACHE_CONFIG;
        crate::serve::serve(
            &opts.package,
            &opts.publisher,
            first_gpu,
            None,
            ember_core::KvHygiene::Off,
            cache_cfg.contract_mode,
            crate::engram_delivery::EngramMode::Full,
            &ember_core::engram::EngramPlacementPolicy::default(),
            false,
            None,
            None,
            None,
            0,
            &[],
            cache_cfg.legacy_prefix_cache_flag,
            false,
            false,
            true,
            crate::serve::self_test::Handle::new(crate::serve::self_test::BootMode::Off)?,
            None,
            crate::prefill_batch::PrefillBatch::Off,
            crate::kindle::Mode::Off,
            None,
            64,
            crate::serve::DecodeWave::Batched,
            None,
            crate::dual_mode::shadow_eplb::EpShadowMode::Auto,
            false,
            0,
            0,
            0,
            0,
            0,
            crate::continuous::AdmissionMode::Wave,
            64,
            None,
            30,
            15,
            60_000,
            opts.cache_gib,
            cache_cfg.kv_pool_pages,
            0,
            None,
            "127.0.0.1",
            &opts.namespace,
            0,
            None,
            Some(256),
            1.0,
            0.0,
            1.0,
            1,
            &[],
            std::net::SocketAddr::from(([127, 0, 0, 1], 0)),
            60_000,
            Some(opts.gpus),
            opts.admission,
        )
    }
}

fn read_device_slice(serving: &Serving, va: u64, len: usize) -> Result<Vec<u8>> {
    let mut buf = vec![0u8; len];
    serving
        .s
        .readback()
        .read(crate::session::readback::Site::ParkStateRow, &mut buf, va)
        .context("reading device probe witness bytes")?;
    Ok(buf)
}

fn fnv1a_64_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A_64_PRIME);
    }
    hash
}

fn fnv1a_64_hex(hash: u64) -> String {
    format!("{hash:016x}")
}

fn hash_device_region_fnv64(serving: &Serving, va: u64, len: usize) -> Result<String> {
    let bytes = read_device_slice(serving, va, len)?;
    Ok(fnv1a_64_hex(fnv1a_64_update(FNV1A_64_OFFSET, &bytes)))
}

fn hash_kv_page_fnv64(
    serving: &Serving,
    memory: &PeerMemoryTable,
    rank: usize,
    page_id: u32,
) -> Result<String> {
    let mut hash = FNV1A_64_OFFSET;
    for plane in 0..memory.plane_count() {
        let (va, _, bytes) = memory.kv_run_va(rank, plane, page_id, 1)?;
        let data = read_device_slice(serving, va, bytes)?;
        hash = fnv1a_64_update(hash, &data);
    }
    Ok(fnv1a_64_hex(hash))
}

fn prefix_tokens_hit_eos(prefix_tokens: &[u32], eos_ids: &[u32]) -> bool {
    !eos_ids.is_empty() && prefix_tokens.iter().any(|tok| eos_ids.contains(tok))
}

/// Assemble Probe 1c's peer page table from immutable whole pages already
/// copied in Probe 1a Phase 1 (`whole_pages_src[..whole_blocks]`) plus fresh,
/// untouched pages (`fresh_tail_pages[whole_blocks..]`) so Probe 1c never
/// reuses Probe 1a's mutated tail or decode pages.
fn build_probe_1c_peer_pages(
    whole_pages_src: &[u32],
    fresh_tail_pages: &[u32],
    whole_blocks: usize,
) -> Vec<i32> {
    let split = whole_blocks
        .min(whole_pages_src.len())
        .min(fresh_tail_pages.len());
    let mut out = Vec::with_capacity(fresh_tail_pages.len());
    out.extend(whole_pages_src[..split].iter().map(|&p| p as i32));
    out.extend(fresh_tail_pages[split..].iter().map(|&p| p as i32));
    out
}

fn lease_pages_from_pool(
    serving: &Serving,
    count: usize,
) -> Result<(Vec<u32>, Vec<ember_core::PageLease>)> {
    let pool = serving
        .kv_pool
        .as_ref()
        .context("dual-mode-probe requires a paged KV pool")?;
    let mut ids = Vec::with_capacity(count);
    let mut leases = Vec::with_capacity(count);
    for _ in 0..count {
        let lease = pool
            .lease_in_tier(ember_core::PageTier::Vram, 1)
            .context("leasing VRAM probe KV page")?;
        let pid = u32::try_from(lease.pages()[0]).context("KV page ID overflows u32")?;
        ids.push(pid);
        leases.push(lease);
    }
    Ok((ids, leases))
}

fn assert_pages_disjoint_from_snapshot_alias(
    snapshot_row_lo: i64,
    snapshot_pages: &[std::ops::Range<u32>],
    snapshot_slot: i64,
    pages: &[u32],
    label: &str,
) -> Result<()> {
    let Some(alias) = snapshot_alias_at(snapshot_row_lo, snapshot_pages, snapshot_slot) else {
        return Ok(());
    };
    if let Some(&overlap) = pages
        .iter()
        .find(|&&pid| pid >= alias.start && pid < alias.end)
    {
        bail!(
            "{label} (state_pool row {snapshot_slot}) aliases KV pages {}..{}, colliding with \
             leased probe page {overlap}",
            alias.start,
            alias.end,
        );
    }
    Ok(())
}

fn pending_token_word_write(
    plan: &ember_core::LoadPlan,
    slot: i64,
    value: i64,
) -> Option<ember_core::FrameWrite> {
    let buffer = plan
        .buffers
        .iter()
        .find(|b| b.name == "request_pending_token")?;
    let offset = u64::try_from(slot).ok()?.checked_mul(8)?;
    if offset.checked_add(8)? > buffer.capacity {
        return None;
    }
    Some(ember_core::FrameWrite {
        launch: 0,
        buffer: "request_pending_token".to_string(),
        offset,
        alloc: None,
        data: Some(value.to_le_bytes().to_vec()),
        len: 8,
        addr: 0,
        synchronous: false,
        stream: None,
    })
}

/// Assemble an exact `target_tokens`-long continuation prompt by filling
/// background context up to `target_tokens.saturating_sub(cue.len())` and
/// appending `cue` intact at the tail so the model never sees a mid-word
/// truncation or broken clause splice right before generation begins.
fn assemble_continuation_prompt(
    background: &[u32],
    filler: &[u32],
    cue: &[u32],
    target_tokens: usize,
) -> Vec<u32> {
    if target_tokens == 0 {
        return Vec::new();
    }
    if cue.len() >= target_tokens {
        return cue[cue.len() - target_tokens..].to_vec();
    }
    let prefix_target = target_tokens - cue.len();
    let mut ids = Vec::with_capacity(target_tokens);
    let bg_take = background.len().min(prefix_target);
    ids.extend_from_slice(&background[..bg_take]);
    if !filler.is_empty() {
        while ids.len() < prefix_target {
            let need = prefix_target - ids.len();
            let take = filler.len().min(need);
            ids.extend_from_slice(&filler[..take]);
        }
    }
    ids.extend_from_slice(cue);
    ids
}

fn build_deterministic_continuation_prompt(
    serving: &Serving,
    target_tokens: usize,
) -> Result<Vec<u32>> {
    let background_paragraphs = [
        "Engineering Report: Multi-GPU Distributed Inference Memory Architecture. \
         Modern large-scale sparse mixture-of-experts language models pair compressed \
         multi-head latent attention with expert parallelism across four PCIe-connected \
         accelerators to balance interactive single-stream latency against high-concurrency \
         batch throughput. ",
        "During low-concurrency interactive operation, replicating compressed KV caches across \
         all four GPUs enables tensor-parallel attention with one-quarter of the per-card weight \
         reads per decoded token. When concurrent traffic bursts above the narrow lane ceiling, \
         switching to data-parallel attention drops follower mirrors with zero byte transfers and \
         quadruples aggregate KV cache capacity across the node. ",
        "When load subsides back below the low-concurrency threshold, live lanes migrate cleanly \
         back to narrow execution in two stages: first, immutable whole KV pages transfer \
         asynchronously over peer-to-peer DMA while wide decoding continues uninterrupted; \
         second, at a brief quiesced wave boundary, each owner seals its sliding-window \
         attention state, draft cache cursor, and partial tail KV page into a single 3.04 MB \
         continuation row for peer restoration. ",
        "Dedicated snapshot-ring rows remain strictly disjoint from live state slots and from \
         the reserved zero sentinel row, while each rank binds its own physical KV page table.",
    ];
    let mut background = Vec::with_capacity(target_tokens + 64);
    for para in background_paragraphs {
        let chunk = serving.tokenizer.encode(para)?;
        ensure!(
            !chunk.is_empty(),
            "package tokenizer encoded empty probe background paragraph"
        );
        background.extend_from_slice(&chunk);
    }
    let filler = serving.tokenizer.encode(
        " Careful alignment of paged key-value blocks across independent physical page tables \
         prevents aliasing hazards while keeping per-token latency predictable under bursty \
         workloads.",
    )?;
    ensure!(
        !filler.is_empty(),
        "package tokenizer encoded empty probe filler"
    );
    let cue = serving.tokenizer.encode(
        "\n\nWrite a detailed, step-by-step technical walkthrough of how Phase 1 asynchronous \
         page copies, Phase 2a snapshot sealing, Phase 2b peer transfer, and Phase 2c slot \
         restoration work together in four numbered sections:\n\n1. ",
    )?;
    ensure!(!cue.is_empty(), "package tokenizer encoded empty probe cue");
    let ids = assemble_continuation_prompt(&background, &filler, &cue, target_tokens);
    ensure!(
        ids.len() == target_tokens,
        "continuation prompt length {} != requested {target_tokens}",
        ids.len()
    );
    Ok(ids)
}

fn build_deterministic_prompt(serving: &Serving, target_tokens: usize) -> Result<Vec<u32>> {
    // Non-repetitive technical prose ending mid-explanation so greedy continuation
    // produces long fluent output rather than immediately closing a repeated paragraph.
    let paragraphs = [
        "Engineering Report: Multi-GPU Distributed Inference Memory Architecture. \
         Modern large-scale sparse mixture-of-experts language models pair compressed \
         multi-head latent attention with expert parallelism across four PCIe-connected \
         accelerators to balance interactive single-stream latency against high-concurrency \
         batch throughput. ",
        "During low-concurrency interactive operation, replicating compressed KV caches across \
         all four GPUs enables tensor-parallel attention with one-quarter of the per-card weight \
         reads per decoded token. When concurrent traffic bursts above the narrow lane ceiling, \
         switching to data-parallel attention drops follower mirrors with zero byte transfers and \
         quadruples aggregate KV cache capacity across the node. ",
        "When load subsides back below the low-concurrency threshold, live lanes migrate cleanly \
         back to narrow execution in two stages: first, immutable whole KV pages transfer \
         asynchronously over peer-to-peer DMA while wide decoding continues uninterrupted; \
         second, at a brief quiesced wave boundary, each owner seals its sliding-window \
         attention state, draft cache cursor, and partial tail KV page into a single continuation \
         row for peer restoration. ",
        "Section 2: Detailed Step-by-Step Analysis of Scheduling, Memory Bandwidth Bounds, \
         and Prefix Cache Hydration. Let us now explain each phase in full technical detail, \
         beginning with ",
    ];
    let mut ids = Vec::with_capacity(target_tokens + 64);
    for para in paragraphs {
        let chunk = serving.tokenizer.encode(para)?;
        ensure!(
            !chunk.is_empty(),
            "package tokenizer encoded empty probe prompt"
        );
        ids.extend_from_slice(&chunk);
    }
    let filler = "Furthermore, careful alignment of paged key-value blocks across independent \
                  physical page tables prevents aliasing hazards while keeping per-token latency \
                  predictable under bursty workloads. Next, consider how ";
    while ids.len() < target_tokens {
        let chunk = serving.tokenizer.encode(filler)?;
        ensure!(
            !chunk.is_empty(),
            "package tokenizer encoded empty probe prompt"
        );
        ids.extend_from_slice(&chunk);
    }
    ids.truncate(target_tokens);
    Ok(ids)
}

fn build_deterministic_suffix(serving: &Serving, target_tokens: usize) -> Result<Vec<u32>> {
    let suffix_text = "Summarize the key engineering tradeoff between latency and throughput \
                       in one concise paragraph with concrete metrics and hardware bounds. ";
    let mut ids = Vec::with_capacity(target_tokens + 32);
    while ids.len() < target_tokens {
        let chunk = serving.tokenizer.encode(suffix_text)?;
        ensure!(!chunk.is_empty(), "package tokenizer encoded empty suffix");
        ids.extend_from_slice(&chunk);
    }
    ids.truncate(target_tokens);
    Ok(ids)
}

fn select_probe_spec_graphs_from_catalog(
    cat: &crate::mtp_serve::SpeculativeCatalog,
    packed_masks_active: bool,
) -> Result<(Option<String>, crate::mtp_serve::NamedSpecGraph)> {
    if packed_masks_active && cat.has_split() {
        let mut proposals: Vec<&crate::mtp_serve::NamedSpecGraph> = cat
            .split_proposals()
            .iter()
            .filter(|p| p.graph.batch >= 1)
            .collect();
        proposals.sort_by_key(|p| {
            (
                p.graph.batch,
                std::cmp::Reverse(p.graph.width),
                p.name.as_str(),
            )
        });
        for prop in proposals {
            if let Some(verify) = cat
                .split_verifiers()
                .iter()
                .filter(|v| {
                    v.graph.batch == prop.graph.batch
                        && v.graph.width == prop.graph.width
                        && v.graph.drafts == prop.graph.drafts
                })
                .max_by_key(|v| (v.graph.packed, v.graph.width))
            {
                return Ok((Some(prop.name.clone()), verify.clone()));
            }
        }
    }
    if let Some(single) = cat
        .graphs()
        .iter()
        .filter(|g| g.graph.batch >= 1)
        .min_by_key(|g| {
            (
                g.graph.batch,
                std::cmp::Reverse(g.graph.width),
                g.name.as_str(),
            )
        })
    {
        return Ok((None, single.clone()));
    }
    bail!("package speculative catalog has no complete batch >= 1 graph for Gate G0.5 probe")
}

fn select_probe_spec_graphs(
    serving: &Serving,
) -> Result<(Option<String>, crate::mtp_serve::NamedSpecGraph)> {
    let cat = serving
        .mtp_catalog
        .as_ref()
        .context("dual-mode-probe requires a speculative catalog")?;
    select_probe_spec_graphs_from_catalog(cat, serving.packed_masks.is_some())
}

fn plan_probe_prefill_rungs(
    serving: &Serving,
    prompt_len: usize,
) -> Result<Vec<(String, usize, usize, bool)>> {
    let mut buckets = crate::contract_stage::prefill_buckets(&serving.contracts.model.graphs);
    ensure!(
        !buckets.is_empty(),
        "package declares no prefill ladder rungs"
    );
    buckets.sort_by_key(|(cap, _)| *cap);
    let max_cap = buckets.last().expect("non-empty").0;
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < prompt_len {
        let rem = prompt_len - pos;
        let is_final = rem <= max_cap;
        let (cap, name) = if is_final {
            buckets
                .iter()
                .find(|(c, _)| *c >= rem)
                .unwrap_or_else(|| buckets.last().expect("non-empty"))
                .clone()
        } else {
            buckets.last().expect("non-empty").clone()
        };
        let end = (pos + cap).min(prompt_len);
        out.push((name, pos, end, end == prompt_len));
        pos = end;
    }
    Ok(out)
}

fn select_suffix_prefill_graph(serving: &Serving, suffix_len: usize) -> Result<String> {
    let mut buckets = crate::contract_stage::prefill_buckets(&serving.contracts.model.graphs);
    ensure!(
        !buckets.is_empty(),
        "package declares no prefill ladder rungs"
    );
    buckets.sort_by_key(|(cap, _)| *cap);
    let (_, name) = buckets
        .iter()
        .find(|(c, _)| *c >= suffix_len)
        .unwrap_or_else(|| buckets.last().expect("non-empty"));
    Ok(name.clone())
}

fn probe_fingerprint(
    tag: usize,
    step: u64,
    graph: &str,
    slot: usize,
) -> ember_cuda::BatchFingerprint {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in graph.as_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let mut h = ember_cuda::BatchGroupHasher::new();
    h.push(0x4730_3550); // "G05P"
    h.push(tag);
    h.push((step & 0xffff_ffff) as usize);
    h.push((hash & 0xffff_ffff) as usize);
    h.finish_with_slots(1, &[slot as i64])
}

#[allow(clippy::too_many_arguments)]
fn run_probe_prefill_rung(
    serving: &mut Serving,
    graph: &str,
    slot: i64,
    state_slot: i64,
    generation: i64,
    tokens: &[u32],
    full_prompt: &[u32],
    positions_start: usize,
    pages: &[i32],
    sampling: &ember_core::stage::Sampling,
    budget: u32,
    sample: bool,
    fingerprint: ember_cuda::BatchFingerprint,
) -> Result<usize> {
    let contract = serving
        .contracts
        .model
        .graphs
        .iter()
        .find(|g| g.name == graph)
        .cloned()
        .with_context(|| format!("probe prefill graph {graph:?} missing from contract"))?;
    serving.submission = serving.submission.saturating_add(1);
    let seq = serving.submission;
    let frame_idx = ember_core::stage_contract::completion_frame(&serving.s.plan, seq);
    let ctx = ember_core::stage_contract::StageCtx {
        slot,
        generation,
        seq,
        tokens,
        prompt: full_prompt,
        positions_start,
        consumed: positions_start as i64,
        snapshot_consumed: (positions_start + tokens.len()) as i64,
        pending: -1,
        pages,
        state_slot,
        execution_rows: contract
            .state_rows_per_request
            .max(u64::try_from(serving.state_block_rows.max(1)).unwrap_or(1)),
        snapshot_slot: state_slot,
        prefix_slot: -1,
        concurrency: serving.s.plan.concurrency.max(1),
        lanes: &[],
        compact_request_rows: false,
        padded_submission_rows: false,
        cache: Some(&serving.contracts.model.cache),
        image: None,
        images: &[],
        feature_slot: -1,
        feature_offset: 0,
        image_token: ember_core::stage::IMAGE_TOKEN,
        audio: None,
        audio_feature_slot: -1,
        audio_feature_offset: 0,
        audio_token: 0,
        sampling,
        max_new_tokens: budget.max(1),
        eos_ids: &serving.eos,
        eos_count: PROBE_EOS_COUNT,
        sample,
        grammar: None,
    };
    let planned = ember_core::stage_contract::plan_graph(&contract, &serving.s.plan, &ctx, 0);
    if let Some(reason) = planned.capacity_refused() {
        bail!("probe prefill {graph}: {reason}");
    }
    let mut writes = planned.writes;
    if sample {
        // Stage the fail-closed `-1` sentinel in `request_pending_token[slot]`
        // before every sampling prefill so an unsampled launch cannot read a
        // stale token ID.
        if let Some(sentinel) = pending_token_word_write(&serving.s.plan, slot, -1) {
            writes.push(sentinel);
        }
    }
    let write_refs: Vec<&ember_core::frame::FrameWrite> = writes.iter().collect();
    let enqueued = !write_refs.is_empty();
    let mut staged = match serving.enqueue_prefill_writes(&write_refs, None, "probe prefill") {
        Ok(owner) => owner,
        Err((mut owner, err)) => {
            serving.settle_abandoned_prefill_upload(&mut owner, enqueued);
            return Err(err);
        }
    };
    let exec = serving.ensure_built(graph, false, None, None)?;
    serving.launch_gate_graph = None;
    serving.launch_fingerprint = Some(fingerprint);
    let (engram_tokens, engram_live) = if serving.engram_full() && serving.engram_consumes(graph) {
        let rows = serving.engram_rows_for(graph)?;
        (rows, tokens.len().min(rows))
    } else {
        (0, 0)
    };
    let res = (|| -> Result<()> {
        let ticket = serving.launch_with_engram(exec, graph, seq, engram_tokens, engram_live)?;
        let sync_res = serving.s.cuda.stream_sync(serving.stream);
        let final_res = if ticket.is_some() {
            serving.finish_engram_after(sync_res)
        } else {
            sync_res
        };
        drop(ticket);
        final_res
    })();
    serving.launch_fingerprint = None;
    match res {
        Ok(()) => {
            staged.mark_drained();
            serving.prefill_upload_synced();
            Ok(frame_idx)
        }
        Err(err) => {
            serving.settle_abandoned_prefill_upload(&mut staged, enqueued);
            Err(err)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_probe_spec_step(
    serving: &mut Serving,
    proposal_graph: Option<&str>,
    verify_named: &crate::mtp_serve::NamedSpecGraph,
    execution_rows: u64,
    slot: usize,
    generation: i64,
    sidecar: &mut crate::mtp_serve::ServingLane,
    pages: &[i32],
    sampling: &ember_core::stage::Sampling,
    budget: u32,
    seed_pending: Option<u32>,
    fingerprint: ember_cuda::BatchFingerprint,
) -> Result<Vec<u32>> {
    let verify_graph = verify_named.name.as_str();
    let verify_spec = &verify_named.graph;
    let stage_graph = proposal_graph.unwrap_or(verify_graph);
    let rem = sidecar
        .limits
        .max_new_tokens
        .saturating_sub(sidecar.lane.generated);
    let width = rem.min(verify_spec.lane_limit()).max(1);
    serving.mtp_fetch_ple(verify_spec.packed.max(1))?;
    serving.submission = serving.submission.saturating_add(1);
    let seq = serving.submission;
    let lane = crate::contract_stage::SpecStageLane {
        row: 0,
        slot: slot as i64,
        state_slot: crate::contract_stage::speculative_state_slot(slot as i64, execution_rows),
        generation,
        consumed: sidecar.lane.consumed as i64,
        length: width,
        pending: sidecar.lane.pending.map(i64::from).unwrap_or(-1),
        pages,
        seed: sampling.seed,
        top_k: sampling.top_k,
        eos_count: PROBE_EOS_COUNT,
    };
    let (mut frame, report) = crate::contract_stage::speculative_batch(
        &serving.contracts,
        &serving.s.plan,
        stage_graph,
        &[lane],
        seq,
        budget,
        sampling,
        &serving.eos,
        execution_rows,
    )?;
    // On the first round immediately after `restore*`, seed the migrated
    // slot's `request_pending_token[slot]` on device because `restore*` leaves
    // `request_pending_token` untouched and ABI-6 speculative graphs read their
    // input token directly from that device page.
    if let Some(tok) = seed_pending {
        if let Some(write) =
            crate::serve::waves::forced_pending_token_write(&serving.s.plan, 0, slot as i64, tok)
        {
            frame.writes.push(write);
        }
    }
    // Split verifiers (`packed-verify*`) read `packed_grammar_mask`, whose
    // boot memory is all-zero. Neutralize the active rows to all-ones before
    // launching so greedy unconstrained sampling is never masked out.
    if proposal_graph.is_some() {
        if let Some(masks) = serving.packed_masks.as_mut() {
            masks.neutralize_rows(&serving.s, serving.stream, verify_spec.batch)?;
        }
    }
    let write_refs: Vec<&ember_core::frame::FrameWrite> = frame.writes.iter().collect();
    let enqueued = !write_refs.is_empty();
    let mut staged = match serving.enqueue_prefill_writes(&write_refs, None, "probe spec") {
        Ok(owner) => owner,
        Err((mut owner, err)) => {
            serving.settle_abandoned_prefill_upload(&mut owner, enqueued);
            return Err(err);
        }
    };
    let prop_exec = match proposal_graph {
        Some(prop) => Some(serving.ensure_built(prop, false, None, None)?),
        None => None,
    };
    let verify_exec = serving.ensure_built(verify_graph, false, None, None)?;
    serving.launch_gate_graph = None;
    serving.launch_fingerprint = Some(fingerprint);
    let res = (|| -> Result<()> {
        let mut prop_ticket = if let (Some(prop), Some(exec)) = (proposal_graph, prop_exec) {
            let (pt, pl) = if serving.engram_full() && serving.engram_consumes(prop) {
                let rows = serving.engram_rows_for(prop)?;
                (rows, rows)
            } else {
                (0, 0)
            };
            serving.launch_with_engram(exec, prop, seq, pt, pl)?
        } else {
            None
        };
        let (vt, vl) = if serving.engram_full() && serving.engram_consumes(verify_graph) {
            let rows = serving.engram_rows_for(verify_graph)?;
            (rows, rows)
        } else {
            (0, 0)
        };
        // Never hold two simultaneous Engram mailbox tickets across Phase 1
        // and Phase 2 (matches `dp_ep_zero_live_split::zero_live_split_can_chain`).
        if prop_ticket.is_some() && vt > 0 {
            let sync_prop = serving.s.cuda.stream_sync(serving.stream);
            serving.finish_engram_after(sync_prop)?;
            prop_ticket = None;
        }
        let verify_ticket = if vt == 0 {
            serving.launch(verify_exec, verify_graph).map(|()| None)?
        } else {
            serving.launch_with_engram(verify_exec, verify_graph, seq, vt, vl)?
        };
        let sync_res = serving.s.cuda.stream_sync(serving.stream);
        let final_res = if verify_ticket.is_some() || prop_ticket.is_some() {
            serving.finish_engram_after(sync_res)
        } else {
            sync_res
        };
        drop(verify_ticket);
        drop(prop_ticket);
        final_res
    })();
    serving.launch_fingerprint = None;
    if let Err(err) = res {
        serving.settle_abandoned_prefill_upload(&mut staged, enqueued);
        return Err(err);
    }
    staged.mark_drained();
    serving.prefill_upload_synced();

    let record =
        crate::session::read_completion_record_from(&serving.s, report.frame, slot as i64, None)
            .with_context(|| format!("reading probe {verify_graph} record for slot {slot}"))?;
    let pending_word =
        crate::session::landed_or_unsampled(crate::session::read_pending(&serving.s, slot as i64));
    verify_named.apply_commit_lag(&mut sidecar.limits);
    let outcome = sidecar
        .commit_plain_typed(verify_spec, width, &record, pending_word)
        .map_err(anyhow::Error::from)?;
    Ok(outcome.publish.published)
}

#[allow(clippy::too_many_arguments)]
fn build_migrated_sidecar_with_limits(
    eos_ids: Vec<u32>,
    vocab: u32,
    verify_named: &crate::mtp_serve::NamedSpecGraph,
    generation: i64,
    prompt_tokens: usize,
    consumed: usize,
    pending: u32,
    lag_tokens: Option<usize>,
    remaining_budget: usize,
) -> crate::mtp_serve::ServingLane {
    let mut limits = ember_core::mtp::Limits {
        // `restore*` resets the destination slot's device `generated` counter
        // to `0`, so the post-restore sidecar starts at `generated = 0` with
        // `max_new_tokens = remaining_budget` (matching the budget staged into
        // `restore*` and `record.generated` on the first migrated round).
        max_new_tokens: remaining_budget.max(1),
        context_tokens: consumed
            .saturating_add(remaining_budget)
            .saturating_add(128)
            .max(4096),
        eos_ids,
        eos: PROBE_EOS_POLICY,
        lag_tokens,
        vocab,
    };
    verify_named.apply_commit_lag(&mut limits);
    let lane = ember_core::mtp::Lane::from_planning_state(
        generation,
        prompt_tokens,
        consumed,
        0,
        0,
        Some(pending),
        None,
        false,
        Vec::new(),
        None,
    );
    crate::mtp_serve::ServingLane {
        lane,
        limits,
        host_stop: false,
        host_stopped: false,
        skipped: 0,
        force_width_one: false,
        ledger_committed: false,
        acceptance: Default::default(),
        forecast: Default::default(),
        survival: Default::default(),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_migrated_sidecar(
    serving: &Serving,
    verify_named: &crate::mtp_serve::NamedSpecGraph,
    generation: i64,
    prompt_tokens: usize,
    consumed: usize,
    pending: u32,
    lag_tokens: Option<usize>,
    remaining_budget: usize,
) -> crate::mtp_serve::ServingLane {
    build_migrated_sidecar_with_limits(
        serving.eos.clone(),
        serving.tokenizer.vocab_len() as u32,
        verify_named,
        generation,
        prompt_tokens,
        consumed,
        pending,
        lag_tokens,
        remaining_budget,
    )
}

/// Verify bit-exact emitted target-token sequence parity across all `W` ranks.
///
/// Under multi-draft split verification (`packed-proposal*` + `packed-verify*`),
/// stochastic draft sampling can accept `6` vs `7` drafts in a round on one rank
/// under EP4 BF16 MoE row ordering while the greedy target verifier still emits
/// the exact same target token sequence. Requiring every rank to emit at least
/// `min_required_tokens` and comparing the entire common prefix `0..min_len`
/// bit-for-bit catches every single token mismatch while allowing benign draft
/// acceptance count differences across a fixed number of speculative rounds.
fn check_token_parity(
    per_rank: &[Vec<u32>],
    min_required_tokens: usize,
) -> (bool, usize, Option<String>) {
    let Some(ref0) = per_rank.first() else {
        return (false, 0, Some("no ranks reported tokens".to_string()));
    };
    let min_required = min_required_tokens.max(1);
    let min_len = per_rank.iter().map(Vec::len).min().unwrap_or(0);
    if min_len == 0 {
        let zero_rank = per_rank.iter().position(Vec::is_empty).unwrap_or(0);
        return (
            false,
            0,
            Some(format!("rank {zero_rank} emitted 0 verification tokens")),
        );
    }
    if min_len < min_required {
        let counts: Vec<usize> = per_rank.iter().map(Vec::len).collect();
        return (
            false,
            min_len,
            Some(format!(
                "minimum emitted token count {min_len} across ranks {counts:?} is below required \
                 floor {min_required}"
            )),
        );
    }
    for (rank, toks) in per_rank.iter().enumerate().skip(1) {
        if let Some(first_diff) = ref0[..min_len]
            .iter()
            .zip(toks[..min_len].iter())
            .position(|(a, b)| a != b)
        {
            return (
                false,
                first_diff,
                Some(format!(
                    "rank {rank} diverged from rank 0 at token index {first_diff} \
                     (common_len={min_len}, rank0 len={} tok={:?}, rank{rank} len={} tok={:?})",
                    ref0.len(),
                    ref0.get(first_diff),
                    toks.len(),
                    toks.get(first_diff),
                )),
            );
        }
    }
    (true, min_len, None)
}

/// Advance `submission` by at most 1 so the immediately following launch
/// (`submission + 1`) lands on the requested parity (`want_odd_next == true`
/// forces `completion_frame == 1` on two-frame tables; `false` forces `0`).
fn align_submission_for_next_parity(submission: &mut i64, want_odd_next: bool) {
    let next = submission.saturating_add(1);
    if ((next & 1) != 0) != want_odd_next {
        *submission = next;
    }
}

#[allow(clippy::too_many_arguments)]
fn build_migration_report(
    label: &str,
    state_copy_bytes: usize,
    p1_ops: &[usize],
    p1_bytes: &[u64],
    p1_us: &[u64],
    p2a_us: u64,
    p2b_ops: &[usize],
    p2b_bytes: &[u64],
    p2b_us: &[u64],
    restore_us: &[u64],
    restore_sequence: i64,
    restore_completion_frame: usize,
    transferred_row_fnv64_per_rank: Vec<String>,
    tokens: &[Vec<u32>],
    override_divergence: Option<String>,
    verify_rounds: usize,
    min_required_tokens: usize,
) -> MigrationVariantReport {
    let (parity, common_prefix_len, divergence) = match override_divergence {
        Some(reason) => (false, 0, Some(reason)),
        None => check_token_parity(tokens, min_required_tokens),
    };
    let p2b_max = p2b_us.iter().copied().max().unwrap_or(0);
    let restore_max = restore_us.iter().copied().max().unwrap_or(0);
    MigrationVariantReport {
        label: label.to_string(),
        state_copy_bytes,
        phase1_ops: p1_ops.iter().copied().sum(),
        phase1_bytes: p1_bytes.iter().copied().sum(),
        phase1_us_max: p1_us.iter().copied().max().unwrap_or(0),
        phase2a_us: p2a_us,
        phase2b_ops: p2b_ops.iter().copied().sum(),
        phase2b_bytes: p2b_bytes.iter().copied().sum(),
        phase2b_us_max: p2b_max,
        phase2c_restore_us_max: restore_max,
        restore_sequence,
        restore_completion_frame,
        transferred_row_fnv64_per_rank,
        total_flip_pause_us: p2a_us.saturating_add(p2b_max).saturating_add(restore_max),
        verify_rounds,
        tokens_per_rank: tokens.iter().map(Vec::len).collect(),
        common_prefix_len,
        first_tokens: tokens
            .first()
            .map(|v| v.iter().take(8).copied().collect())
            .unwrap_or_default(),
        first_tokens_per_rank: tokens
            .iter()
            .map(|v| v.iter().take(8).copied().collect())
            .collect(),
        bit_exact_parity: parity,
        divergence,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mtp_serve::{NamedSpecGraph, SpeculativeCatalog};
    use crate::session::BackedPages;
    use ember_core::mtp::{Record, RoundFault, SpecGraph};

    fn boot_auto_pool_with_config(
        cfg: ProbeServeCacheConfig,
    ) -> (bool, bool, Option<super::KvPoolBoot>) {
        // Exact `serve/run.rs:902-904, 1564, 2685-2705` state machine on the
        // signed `c64sx3` geometry (`98304` mapped pages of `8704 B`,
        // `page_tokens = 128`, `page_table_reach = 131072`, `max_tokens = 131072`).
        let legacy_prefix_cache = cfg.legacy_prefix_cache_flag && !cfg.deterministic;
        let session_cache_enabled = !cfg.deterministic && !legacy_prefix_cache;
        let prefix_cache = legacy_prefix_cache || session_cache_enabled;
        let auto_pool_possible = session_cache_auto_pool(
            cfg.kv_pool_pages,
            session_cache_enabled,
            cfg.contract_mode,
            128,
            128,
            true,
        );
        let backed = Some(BackedPages {
            pages: 98_304,
            page_bytes: 8_704,
        });
        let auto_cap = if auto_pool_possible {
            session_auto_pool_capacity(backed, None)
        } else {
            0
        };
        let requested = if auto_pool_possible && auto_cap > 0 {
            auto_cap
        } else {
            cfg.kv_pool_pages
        };
        let boot = kv_pool_boot(
            requested,
            cfg.contract_mode,
            prefix_cache,
            128,
            128,
            true,
            131_072,
            131_072,
            backed,
        )
        .expect("valid c64sx3 kv_pool_boot");
        (session_cache_enabled, auto_pool_possible, boot)
    }

    #[test]
    fn probe_serve_cache_config_enables_session_cache_auto_pool_on_c64sx3_geometry() {
        // Reproduces #998 c101824 / c101831: the old `prefix_cache = true` with
        // `kv_pool_pages = 0` selected legacy prefix cache and left `kv_pool = None`.
        let old_cfg = ProbeServeCacheConfig {
            legacy_prefix_cache_flag: true,
            ..PROBE_SERVE_CACHE_CONFIG
        };
        let (old_session, old_auto, old_boot) = boot_auto_pool_with_config(old_cfg);
        assert!(!old_session);
        assert!(!old_auto);
        assert!(old_boot.is_none());

        // Fixed config enables session-cache auto-pool over all 98,304 mapped pages.
        let (session, auto, boot) = boot_auto_pool_with_config(PROBE_SERVE_CACHE_CONFIG);
        assert!(session);
        assert!(auto);
        let boot = boot.expect("c64sx3 must auto-page a non-empty KV pool");
        assert_eq!(boot.capacity_pages, 98_304);
        assert_eq!(boot.page_tokens, 128);
    }

    #[test]
    fn abortable_barrier_completes_multiple_lockstep_generations() {
        let barrier = Arc::new(AbortableBarrier::new(4));
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 0..4 {
                let b = Arc::clone(&barrier);
                handles.push(scope.spawn(move || {
                    for _ in 0..16 {
                        b.wait().expect("healthy barrier round");
                    }
                }));
            }
            for h in handles {
                h.join().expect("rank joined cleanly");
            }
        });
    }

    #[test]
    fn abortable_barrier_wakes_all_waiting_peers_when_one_rank_aborts() {
        let barrier = Arc::new(AbortableBarrier::new(4));
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for rank in 0..4 {
                let b = Arc::clone(&barrier);
                handles.push(scope.spawn(move || {
                    if rank == 0 {
                        std::thread::sleep(std::time::Duration::from_millis(20));
                        b.abort("rank 0 simulated failure");
                        Ok(())
                    } else {
                        b.wait()
                    }
                }));
            }
            for (rank, h) in handles.into_iter().enumerate() {
                let res = h.join().expect("peer must not panic or hang");
                if rank == 0 {
                    assert!(res.is_ok());
                } else {
                    let msg = format!("{:#}", res.expect_err("peer must wake with abort error"));
                    assert!(
                        msg.contains("rank 0 simulated failure"),
                        "unexpected abort message: {msg}"
                    );
                }
            }
        });
    }

    #[test]
    fn build_migrated_sidecar_commits_post_restore_round_with_zero_generated_and_abi6_lag() {
        let verify_named = NamedSpecGraph {
            name: "packed-verify1x8-drafts7-tokens8".to_string(),
            graph: SpecGraph {
                batch: 1,
                width: 8,
                drafts: 7,
                packed: 8,
            },
            draft_bindings: false,
            state_rows_per_request: 1,
            draft_cursor_lag: Some(0),
            device_prefix: true,
        };
        // Rank 0 finished prefix_rounds at consumed = 320, generated = 21;
        // `restore*` resets device `generated = 0`, so the first post-restore
        // round emitting 4 tokens writes `consumed = 324`, `generated = 4`,
        // `draft_cursor = 324` (ABI-6 lag 0, overriding prefill lag 1).
        let mut sidecar = build_migrated_sidecar_with_limits(
            vec![1],
            129_280,
            &verify_named,
            201,
            300,
            320,
            42,
            Some(1),
            235,
        );
        assert_eq!(sidecar.lane.generated, 0);
        assert_eq!(sidecar.limits.lag_tokens, Some(0));

        let record = Record {
            generation: 201,
            sequence: 50,
            consumed: 324,
            generated: 4,
            sampled: 77,
            status: 1,
            error: 0,
            width: 8,
            offered: 7,
            accepted: 3,
            emitted: 4,
            copy_mask: 0,
            draft_cursor: 324,
            tokens: ember_core::mtp::padded_tokens(8, &[42, 10, 20, 77]),
        };
        let outcome = sidecar
            .commit_plain_typed(&verify_named.graph, 8, &record, 77)
            .expect("post-restore round must commit cleanly");
        assert_eq!(outcome.publish.published, vec![42, 10, 20, 77]);
        assert_eq!(sidecar.lane.consumed, 324);
        assert_eq!(sidecar.lane.generated, 4);
        assert_eq!(sidecar.lane.pending, Some(77));

        // Prove the two old failure modes:
        // 1. Keeping pre-migration `generated = 21` fails with GeneratedDelta.
        let mut stale_gen = build_migrated_sidecar_with_limits(
            vec![1],
            129_280,
            &verify_named,
            201,
            300,
            320,
            42,
            Some(0),
            235,
        );
        stale_gen.lane.generated = 21;
        assert!(matches!(
            stale_gen.commit_plain_typed(&verify_named.graph, 8, &record, 77),
            Err(RoundFault::GeneratedDelta {
                delta: -17,
                emitted: 4
            })
        ));

        // 2. Omitting `apply_commit_lag` (keeping prefill lag = 1) fails with DraftCursor.
        let mut stale_lag = build_migrated_sidecar_with_limits(
            vec![1],
            129_280,
            &verify_named,
            201,
            300,
            320,
            42,
            Some(1),
            235,
        );
        stale_lag.limits.lag_tokens = Some(1);
        assert!(matches!(
            stale_lag.commit_plain_typed(&verify_named.graph, 8, &record, 77),
            Err(RoundFault::DraftCursor {
                record: 324,
                expected: 323
            })
        ));
    }

    fn empty_load_plan(buffers: Vec<ember_core::plan::BufferBinding>) -> ember_core::LoadPlan {
        let scheduler_buffers = buffers.len();
        ember_core::LoadPlan {
            reservations: Vec::new(),
            allocations: Vec::new(),
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 64,
            state_pool_bytes: 0,
            scheduler_buffers,
            buffers,
            violations: Vec::new(),
            notes: Vec::new(),
        }
    }

    #[test]
    fn select_probe_spec_graphs_prefers_batch1_split_only_when_packed_masks_active() {
        let names = [
            "packed-speculative1x8-drafts7-tokens8",
            "packed-proposal12x8-drafts7",
            "packed-proposal1x8-drafts7",
            "packed-verify12x8-drafts7-tokens96",
            "packed-verify1x8-drafts7-tokens2",
            "packed-verify1x8-drafts7-tokens8",
        ];
        let (mut pkg, _) = crate::contract_spec::measured_packed_gb202(&names);
        pkg.model
            .graphs
            .retain(|g| names.contains(&g.name.as_str()));
        let cat = match SpeculativeCatalog::classify(&pkg.model) {
            crate::mtp_serve::PackageEligibility::Eligible(cat) => cat,
            other => panic!("expected eligible split+complete catalog, got {other:?}"),
        };

        let (prop, verify) = select_probe_spec_graphs_from_catalog(&cat, true).unwrap();
        assert_eq!(prop.as_deref(), Some("packed-proposal1x8-drafts7"));
        assert_eq!(verify.name, "packed-verify1x8-drafts7-tokens8");

        // Without packed masks, must fall back to complete `cat.graphs()` —
        // never an unpaired `packed-verify*` that would fail `dp_ep_paired_proposal`.
        let (prop, verify) = select_probe_spec_graphs_from_catalog(&cat, false).unwrap();
        assert!(prop.is_none());
        assert_eq!(verify.name, "packed-speculative1x8-drafts7-tokens8");
    }

    #[test]
    fn snapshot_alias_disjointness_guard_catches_overlap() {
        let aliases = vec![98_000..98_304, 97_700..98_000];
        assert!(assert_pages_disjoint_from_snapshot_alias(
            65,
            &aliases,
            65,
            &[0, 1, 2, 16, 17, 18],
            "Probe 1 snapshot row",
        )
        .is_ok());
        let err = assert_pages_disjoint_from_snapshot_alias(
            65,
            &aliases,
            65,
            &[0, 98_123],
            "Probe 1 snapshot row",
        )
        .expect_err("aliased overlap must fail closed");
        assert!(format!("{err:#}").contains("98123"));
    }

    #[test]
    fn pending_token_word_write_targets_physical_slot_offset() {
        let plan = empty_load_plan(vec![ember_core::plan::BufferBinding {
            name: "request_pending_token".to_string(),
            capacity: 64 * 8,
            dtype: "int64".to_string(),
            shape: vec![64],
            device: Some("staging".to_string()),
            offset: Some(0),
            arena_selector: None,
        }]);
        let sentinel = pending_token_word_write(&plan, 5, -1).expect("sentinel write");
        assert_eq!(sentinel.offset, 40);
        assert_eq!(sentinel.len, 8);
        assert_eq!(
            sentinel.data.as_deref(),
            Some((-1i64).to_le_bytes().as_slice())
        );

        let seeded = crate::serve::waves::forced_pending_token_write(&plan, 0, 2, 12345)
            .expect("forced pending write");
        assert_eq!(seeded.offset, 16);
        assert_eq!(
            seeded.data.as_deref(),
            Some(12345i64.to_le_bytes().as_slice())
        );
    }

    #[test]
    fn restore_completion_frame_alternates_on_two_frame_dsv41_table() {
        let plan = empty_load_plan(vec![ember_core::plan::BufferBinding {
            name: "completion_records".to_string(),
            capacity: 2 * 64 * 24 * 8,
            dtype: "int64".to_string(),
            shape: vec![2, 64, 24],
            device: Some("staging".to_string()),
            offset: Some(0),
            arena_selector: None,
        }]);
        assert_eq!(ember_core::stage_contract::completion_frame(&plan, 16), 0);
        assert_eq!(ember_core::stage_contract::completion_frame(&plan, 17), 1);

        // Verify parity alignment helper pins Probe 1a to odd (frame 1) and Probe 2 to even (frame 0).
        for start in [10i64, 11] {
            let mut sub_odd = start;
            align_submission_for_next_parity(&mut sub_odd, true);
            assert_eq!(
                ember_core::stage_contract::completion_frame(&plan, sub_odd + 1),
                1
            );
            let mut sub_even = start;
            align_submission_for_next_parity(&mut sub_even, false);
            assert_eq!(
                ember_core::stage_contract::completion_frame(&plan, sub_even + 1),
                0
            );
        }
    }

    #[test]
    fn check_token_parity_accepts_common_prefix_under_draft_count_variance() {
        // Reproduces david/ember#998 c102030 Probe 2 (`tokens_per_rank = [56, 48, 57, 55]`):
        // stochastic DSpark draft acceptance count can differ across ranks in 8 fixed rounds,
        // while greedy target verification produces the exact same target token sequence.
        let seq: Vec<u32> = (0..60).map(|i| 305 + i * 7).collect();
        let per_rank = vec![
            seq[..56].to_vec(),
            seq[..48].to_vec(),
            seq[..57].to_vec(),
            seq[..55].to_vec(),
        ];
        let (ok, common_len, div) = check_token_parity(&per_rank, 9);
        assert!(ok, "unexpected divergence: {div:?}");
        assert_eq!(common_len, 48);
        assert!(div.is_none());
    }

    #[test]
    fn check_token_parity_rejects_mismatch_inside_common_prefix_or_below_floor() {
        let base: Vec<u32> = (0..48).map(|i| 100 + i).collect();
        let mut diverged = base.clone();
        diverged[37] = 9999;
        let (ok, common_len, div) = check_token_parity(&[base.clone(), diverged], 8);
        assert!(!ok);
        assert_eq!(common_len, 37);
        let msg = div.expect("divergence message");
        assert!(msg.contains("token index 37"), "msg={msg}");

        // Below required verification token floor fails closed.
        let short = vec![vec![1, 2, 3], vec![1, 2, 3]];
        let (ok, common_len, div) = check_token_parity(&short, 8);
        assert!(!ok);
        assert_eq!(common_len, 3);
        assert!(div.expect("floor error").contains("below required floor 8"));

        // Zero emitted tokens on any rank fails closed.
        let empty = vec![vec![1, 2, 3], Vec::new()];
        let (ok, common_len, div) = check_token_parity(&empty, 1);
        assert!(!ok);
        assert_eq!(common_len, 0);
        assert!(div.expect("zero error").contains("rank 1 emitted 0"));
    }

    #[test]
    fn probe_eos_policy_suppresses_eos_without_ending_sidecar() {
        let verify_named = NamedSpecGraph {
            name: "packed-verify1x8-drafts7-tokens8".to_string(),
            graph: SpecGraph {
                batch: 1,
                width: 8,
                drafts: 7,
                packed: 8,
            },
            draft_bindings: false,
            state_rows_per_request: 1,
            draft_cursor_lag: Some(0),
            device_prefix: true,
        };
        let mut sidecar = build_migrated_sidecar_with_limits(
            vec![1],
            129_280,
            &verify_named,
            201,
            300,
            310,
            42,
            Some(0),
            240,
        );
        assert_eq!(PROBE_EOS_COUNT, 0);
        assert_eq!(ember_core::mtp::device_eos_count(&sidecar.limits), 0);
        // Even if the device emits EOS token `1` in a round, `PROBE_EOS_POLICY`
        // keeps `sidecar.lane.end == None` so Probe 1a/1c never run on an ended slot.
        let record = Record {
            generation: 201,
            sequence: 50,
            consumed: 313,
            generated: 3,
            sampled: 1,
            status: 1,
            error: 0,
            width: 8,
            offered: 7,
            accepted: 2,
            emitted: 3,
            copy_mask: 0,
            draft_cursor: 313,
            tokens: ember_core::mtp::padded_tokens(8, &[42, 10, 1]),
        };
        let outcome = sidecar
            .commit_plain_typed(&verify_named.graph, 8, &record, 1)
            .expect("suppressed EOS must commit cleanly");
        assert!(outcome.publish.end.is_none());
        assert!(sidecar.lane.end.is_none());
        assert_eq!(sidecar.lane.pending, Some(1));
    }

    #[test]
    fn fnv1a_64_witness_matches_standard_vectors_and_detects_single_bit_flip() {
        assert_eq!(
            fnv1a_64_hex(fnv1a_64_update(FNV1A_64_OFFSET, b"")),
            "cbf29ce484222325"
        );
        assert_eq!(
            fnv1a_64_hex(fnv1a_64_update(FNV1A_64_OFFSET, b"foobar")),
            "85944171f73967e8"
        );
        let mut a = vec![0x5au8; 4096];
        let h1 = fnv1a_64_update(FNV1A_64_OFFSET, &a);
        // Streaming chunked update matches one-shot update (multi-plane KV hashing).
        let h1_chunked = a.chunks(512).fold(FNV1A_64_OFFSET, fnv1a_64_update);
        assert_eq!(h1, h1_chunked);
        a[2047] ^= 1;
        let h2 = fnv1a_64_update(FNV1A_64_OFFSET, &a);
        assert_ne!(h1, h2);
    }

    #[test]
    fn assemble_continuation_prompt_keeps_exact_length_and_unbroken_tail_cue() {
        let background: Vec<u32> = (10..210).collect();
        let filler: Vec<u32> = (500..530).collect();
        let cue: Vec<u32> = (900..940).collect();

        // When background + cue < target, filler pads the interior and cue stays intact at the tail.
        let padded = assemble_continuation_prompt(&background, &filler, &cue, 300);
        assert_eq!(padded.len(), 300);
        assert_eq!(&padded[..200], &background[..]);
        assert_eq!(&padded[260..300], &cue[..]);

        // When background + cue > target, background truncates before cue; cue is never truncated.
        let trimmed = assemble_continuation_prompt(&background, &filler, &cue, 120);
        assert_eq!(trimmed.len(), 120);
        assert_eq!(&trimmed[..80], &background[..80]);
        assert_eq!(&trimmed[80..120], &cue[..]);

        // Short target <= cue.len() keeps the tail of cue cleanly without panic.
        let short = assemble_continuation_prompt(&background, &filler, &cue, 16);
        assert_eq!(short.len(), 16);
        assert_eq!(&short[..], &cue[24..40]);
    }

    #[test]
    fn prefix_tokens_hit_eos_detects_suppressed_eos_in_prefix_rounds() {
        assert!(!prefix_tokens_hit_eos(&[100, 200, 300], &[1, 2]));
        assert!(prefix_tokens_hit_eos(&[100, 2, 300], &[1, 2]));
        assert!(!prefix_tokens_hit_eos(&[100, 200], &[]));
    }

    #[test]
    fn probe_1c_uses_pristine_peer_slot_and_fresh_tail_pages() {
        // Probe 1c peer slot must be strictly distinct from Rank 0 slot 0, Probe 1a slot 2,
        // Probe 1b slot 3, Probe 2 source slot 4, and Probe 2 destination slot 5.
        assert_eq!(PROBE_1C_PEER_SLOT, 1);
        for other in [0usize, 2, 3, 4, 5] {
            assert_ne!(PROBE_1C_PEER_SLOT, other);
        }

        let pages_1a = vec![16u32, 17, 18, 19, 20, 21];
        let pages_1c = vec![34u32, 35, 36, 37, 38, 39];
        let combined = build_probe_1c_peer_pages(&pages_1a, &pages_1c, 2);
        // Whole immutable blocks [0..2) come from pages_1a; tail + decode pages [2..) come from fresh pages_1c.
        assert_eq!(combined, vec![16, 17, 36, 37, 38, 39]);
    }

    #[test]
    fn class_a_active_probe_is_none_on_default_serving() {
        assert!(active_probe().is_none());
    }

    #[test]
    fn lease_pages_from_pool_restricts_probe_pages_to_vram_tier() {
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        let pool = ember_core::PagePool::with_tiers(
            4,
            16,
            ember_core::KvHygiene::Off,
            ember_core::PageAllocPolicy::default(),
        );
        serving.kv_pool = Some(pool.clone());

        let (ids, leases) = lease_pages_from_pool(&serving, 4).expect("4 VRAM probe pages");
        assert_eq!(ids.len(), 4);
        assert!(
            ids.iter().all(|&pid| pid < 4),
            "every BAR1 probe page must reside in physical VRAM [0..4), got {ids:?}"
        );
        assert_eq!(pool.tier_stats().host_vmm_in_use, 0);

        // Once VRAM is full, leasing another BAR1 probe page MUST fail closed
        // instead of spilling into Host-NUMA VMM pages [4..20).
        assert!(
            lease_pages_from_pool(&serving, 1).is_err(),
            "BAR1 probe must refuse when physical VRAM tier is exhausted"
        );
        assert_eq!(pool.tier_stats().host_vmm_in_use, 0);
        drop(leases);
    }
}
