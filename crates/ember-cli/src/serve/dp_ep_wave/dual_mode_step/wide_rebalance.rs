//! In-process 4-rank coordinator and atomic fail-closed runtime execution for
//! sub-millisecond live PCIe P2P lane migration across DP-EP Wide ranks
//! (`david/ember#2334`).
//!
//! Because Ember runs all `W` DP-Attention + EP-MoE ranks as threads inside a
//! single process (`RankWorld`), a live decoding `Live` lane (together with its
//! client `LaneSink` TCP stream, `NativeStream`, `GrammarLane`, `mtp` sidecar,
//! and incremental publication cursors) can move across GPUs in `< 0.5 ms` with
//! zero client reconnect and zero SSE disruption.
//!
//! # Atomic 3-Barrier Fail-Closed Protocol
//!
//! Every check interval (`WIDE_REBALANCE_CHECK_INTERVAL` Wide steps, or skipped
//! immediately during cooldown), all `W` ranks exchange compact
//! [`WideRankLoadSnapshot`]s and deterministically compute the identical
//! [`WideRebalancePlan`] via [`plan_wide_rebalance`]:
//!
//! 1. **Stage 1 (`src_rank` seal + `dst_rank` reserve) -> Barrier 1:**
//!    - `src_rank` settles owed SSE publications, drains `self.publisher`,
//!      reserves a conflict-free snapshot-ring transfer row, seals each outgoing
//!      lane via `snapshot*` (`3.04 MiB`, packing SWA, DSpark draft, Engram
//!      history, and any partial tail KV page), and syncs `self.stream`.
//!    - `dst_rank` reserves a free request slot, a conflict-free snapshot-ring
//!      transfer row, and a fresh `PageLease` covering `total_pages`.
//!    - If **any** rank declines reservation or errors, Barrier 1 returns
//!      `abort = true` and **every** rank releases its temporary reservations
//!      without touching a single `Live` lane.
//! 2. **Stage 2 (`dst_rank` D2D + P2P + `restore*` + pending seed + post-restore
//!    histogram P2P) -> Barrier 2:**
//!    - `dst_rank` executes [`execute_wide_rebalance_p2p`] (local GDDR7 D2D for
//!      `BlockDigest`-deduped whole blocks + coalesced PCIe P2P for missing
//!      whole blocks + `3.04 MiB` sealed continuation row), runs `restore*` +
//!      `request_pending_token[dst_slot] = pending_tok` behind one
//!      `cuStreamSynchronize`, and P2P-copies `histogram_pool[src_slot] ->
//!      histogram_pool[dst_slot]` ONLY when `penalties_active` (post-restore so
//!      the live mid-reply token counts can never be overwritten).
//!    - If **any** `dst_rank` errors during P2P, `restore*`, or pending seed,
//!      Barrier 2 returns `abort = true` and **every** rank aborts cleanly
//!      while `src_rank` STILL owns its intact `Live` lanes.
//! 3. **Stage 3 (Infallible In-Process `Live` Mailbox Handoff) -> Barrier 3:**
//!    - Every GPU transfer and `restore*` is already committed on device.
//!    - `src_rank` removes each outgoing `Live` from `lives`, releases its
//!      `src`-local prefix pin/ticket and `src` `PageLease`, updates
//!      `LaneSink`'s `MigratedRankGuard` (keeping `DpRankAssigner` exact across
//!      arrivals, subsequent hops, completion, and early disconnects), and
//!      deposits the `Live` struct into `WideRebalanceWorld`'s per-rank mailbox.
//!    - Barrier 3 signals all mailboxes populated; `dst_rank` pops its incoming
//!      `Live`s, binds its fresh `dst` `pages` + `PageLease`, updates `slot`,
//!      `state_slot`, `LaneSink` slot, `MaskLane` identity, `generation`, and
//!      `mtp` sidecar, clears `src`-local prefix fields, and pushes the live
//!      lanes into `dst_rank`'s `lives`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};

use super::narrow_pipeline::RankLocalStateOp;
use super::{
    lane_device_eos_count, lane_remaining_budget, rebase_sidecar_after_restore, DualModeEpochState,
};
use crate::dual_mode::live::dual_mode_lane_id;
use crate::dual_mode::rebalance::{
    execute_wide_rebalance_p2p, plan_digest_deduped_lane_pages, plan_wide_rebalance,
    wide_rebalance_phase0, DigestDedupMode, MigrationCandidate, PlannedLaneMigration,
    ResolvedMigrationTransfer, WideRankLoadSnapshot, WideRankLoadSummary, WideRebalancePhase0,
    WideRebalancePlan, WideRebalancePolicy, WideRebalanceReason, WIDE_REBALANCE_REASON_LABELS,
};
use crate::dual_mode::transfer::{CudaPeerBackend, PeerCopyBackend, PeerMemoryTable};
use crate::rank_group::RankWorld;
use crate::serve::lanes::{Live, MigratedLive};
#[cfg(test)]
use crate::serve::pages::free_slot_for_lanes;
use crate::serve::Serving;
use crate::session_cache::BlockDigest;

/// Check cadence (in Wide steps) between cross-rank rebalance evaluations when
/// no migration occurred on the previous check. Keeps steady-state overhead
/// below `~0.5 us` amortized per Wide decode step.
pub(crate) const WIDE_REBALANCE_CHECK_INTERVAL: u64 = 8;

/// Cumulative telemetry snapshot exposed by [`WideRebalanceWorld`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct WideRebalanceStats {
    pub(crate) checks_total: u64,
    pub(crate) plans_total: u64,
    pub(crate) migrations_total: u64,
    pub(crate) aborts_total: u64,
    pub(crate) p2p_bytes_total: u64,
    pub(crate) local_d2d_bytes_total: u64,
    pub(crate) dedup_saved_p2p_bytes_total: u64,
    pub(crate) histogram_elided_bytes_total: u64,
    /// Plans emitted per [`WideRebalanceReason`] in `WIDE_REBALANCE_REASON_LABELS` order.
    pub(crate) plans_by_reason: [u64; WIDE_REBALANCE_REASON_LABELS.len()],
    /// Committed lane migrations per [`WideRebalanceReason`] in `WIDE_REBALANCE_REASON_LABELS` order.
    pub(crate) migrations_by_reason: [u64; WIDE_REBALANCE_REASON_LABELS.len()],
}

/// Metadata published by `src_rank` at Barrier 1 so `dst_rank` can complete
/// both P2P transfer and `restore*` BEFORE Barrier 2 (before `src_rank` ever
/// removes `Live` from `lives`).
#[derive(Debug, Clone)]
pub(crate) struct SealedMigrationMeta {
    pub(crate) lane_id: u64,
    pub(crate) src_rank: usize,
    pub(crate) src_slot: usize,
    pub(crate) src_tx_snap_row: usize,
    pub(crate) consumed_tokens: usize,
    pub(crate) remaining_budget: u32,
    pub(crate) eos_count: usize,
    pub(crate) pending_token: Option<u32>,
    pub(crate) sampling: ember_core::stage::Sampling,
    pub(crate) grammar_mask: Option<Vec<u32>>,
    pub(crate) arm_width_one_mask: bool,
    pub(crate) penalties_active: bool,
    pub(crate) src_page_ids: Vec<u32>,
    pub(crate) whole_block_digests: Vec<BlockDigest>,
}

/// Per-rank Barrier 1 payload (Stage 1 result).
#[derive(Debug, Clone)]
pub(crate) struct Stage1BarrierEntry {
    pub(crate) ok: bool,
    pub(crate) sealed_outgoing: Vec<SealedMigrationMeta>,
}

/// Reusable `W`-rank synchronized exchange barrier with `gate_timeout` and
/// `RankWorld::is_aborted()` escape so a crashed peer never deadlocks siblings.
struct RankExchange<T> {
    world_size: usize,
    timeout: Duration,
    state: Mutex<ExchangeState<T>>,
    cv: Condvar,
}

struct ExchangeState<T> {
    epoch: u64,
    slots: Vec<Option<T>>,
    arrived: usize,
    completed_epoch: u64,
    completed: Option<Arc<Vec<T>>>,
}

impl<T> RankExchange<T> {
    fn new(world_size: usize, timeout: Duration) -> Self {
        let w = world_size.max(1);
        Self {
            world_size: w,
            timeout,
            state: Mutex::new(ExchangeState {
                epoch: 0,
                slots: (0..w).map(|_| None).collect(),
                arrived: 0,
                completed_epoch: 0,
                completed: None,
            }),
            cv: Condvar::new(),
        }
    }

    fn exchange(&self, rank: usize, value: T, aborted: &dyn Fn() -> bool) -> Result<Arc<Vec<T>>> {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let my_epoch = st.epoch.saturating_add(1);
        if st.slots.get(rank).is_none() {
            bail!(
                "wide_rebalance exchange rank {rank} out of bounds (world={})",
                self.world_size
            );
        }
        st.slots[rank] = Some(value);
        st.arrived += 1;

        if st.arrived == self.world_size {
            let mut out = Vec::with_capacity(self.world_size);
            for slot in &mut st.slots {
                out.push(slot.take().expect("all W slots populated"));
            }
            let arc = Arc::new(out);
            st.arrived = 0;
            st.epoch = my_epoch;
            st.completed_epoch = my_epoch;
            st.completed = Some(Arc::clone(&arc));
            self.cv.notify_all();
            return Ok(arc);
        }

        let deadline = Instant::now() + self.timeout;
        while st.completed_epoch < my_epoch {
            if aborted() {
                bail!("wide_rebalance exchange aborted on rank {rank} while waiting for peers");
            }
            let now = Instant::now();
            if now >= deadline {
                bail!(
                    "wide_rebalance exchange timed out on rank {rank} after {:?} (epoch {my_epoch})",
                    self.timeout
                );
            }
            let wait_slice = (deadline - now).min(Duration::from_millis(25));
            let (next_st, _) = self
                .cv
                .wait_timeout(st, wait_slice)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st = next_st;
        }
        Ok(Arc::clone(
            st.completed
                .as_ref()
                .expect("completed_epoch implies completed payload"),
        ))
    }
}

/// World-shared coordinator for live Wide P2P lane rebalancing across all `W`
/// in-process rank threads.
pub(crate) struct WideRebalanceWorld {
    world_size: usize,
    enabled: AtomicBool,
    policy: Mutex<WideRebalancePolicy>,
    /// Epoch (`Serving::generation`) of the last committed rebalance
    /// (`u64::MAX` sentinel = none). Scopes [`Self::last_rebalance_step`] so
    /// a new DP-EP epoch whose per-epoch `wide_rebalance_step` resets to `0`
    /// never stalls in stale cooldown from an earlier epoch.
    last_rebalance_epoch: AtomicU64,
    /// Last Wide step on which a rebalance committed (`u64::MAX` sentinel = none).
    last_rebalance_step: AtomicU64,
    /// Per-lane (`lane_uid`) last migration `(epoch, wide_step)` for anti-thrash cooldown.
    lane_last_migrated: Mutex<BTreeMap<u64, (u64, u64)>>,
    /// Lock-free hint indicating whether `lane_last_migrated` contains at least
    /// one entry, letting Phase 1 avoid locking `lane_last_migrated` entirely
    /// before any migration has occurred.
    lane_last_migrated_nonempty: AtomicBool,
    summary_exchange: RankExchange<WideRankLoadSummary>,
    snap_exchange: RankExchange<WideRankLoadSnapshot>,
    stage1_exchange: RankExchange<Stage1BarrierEntry>,
    stage2_exchange: RankExchange<bool>,
    stage3_exchange: RankExchange<()>,
    /// Per-destination-rank in-process handoff mailbox holding migrated
    /// `Send`-verified [`MigratedLive`]s (carrying intact `LaneSink` TCP
    /// sockets across rank threads).
    mailboxes: Mutex<Vec<Vec<(u64, MigratedLive)>>>,
    checks_total: AtomicU64,
    plans_total: AtomicU64,
    migrations_total: AtomicU64,
    aborts_total: AtomicU64,
    p2p_bytes_total: AtomicU64,
    local_d2d_bytes_total: AtomicU64,
    dedup_saved_p2p_bytes_total: AtomicU64,
    histogram_elided_bytes_total: AtomicU64,
    plans_by_reason: [AtomicU64; WIDE_REBALANCE_REASON_LABELS.len()],
    migrations_by_reason: [AtomicU64; WIDE_REBALANCE_REASON_LABELS.len()],
}

impl WideRebalanceWorld {
    pub(crate) fn new(world_size: usize, timeout: Duration) -> Self {
        let w = world_size.max(1);
        let env_enabled = std::env::var("EMBER_WIDE_REBALANCE")
            .ok()
            .is_none_or(|v| !matches!(v.trim(), "0" | "false" | "off" | "no"));
        Self {
            world_size: w,
            enabled: AtomicBool::new(env_enabled),
            policy: Mutex::new(WideRebalancePolicy::default()),
            last_rebalance_epoch: AtomicU64::new(u64::MAX),
            last_rebalance_step: AtomicU64::new(u64::MAX),
            lane_last_migrated: Mutex::new(BTreeMap::new()),
            lane_last_migrated_nonempty: AtomicBool::new(false),
            summary_exchange: RankExchange::new(w, timeout),
            snap_exchange: RankExchange::new(w, timeout),
            stage1_exchange: RankExchange::new(w, timeout),
            stage2_exchange: RankExchange::new(w, timeout),
            stage3_exchange: RankExchange::new(w, timeout),
            mailboxes: Mutex::new((0..w).map(|_| Vec::new()).collect()),
            checks_total: AtomicU64::new(0),
            plans_total: AtomicU64::new(0),
            migrations_total: AtomicU64::new(0),
            aborts_total: AtomicU64::new(0),
            p2p_bytes_total: AtomicU64::new(0),
            local_d2d_bytes_total: AtomicU64::new(0),
            dedup_saved_p2p_bytes_total: AtomicU64::new(0),
            histogram_elided_bytes_total: AtomicU64::new(0),
            plans_by_reason: std::array::from_fn(|_| AtomicU64::new(0)),
            migrations_by_reason: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }

    #[must_use]
    pub(crate) fn is_enabled(&self) -> bool {
        self.world_size >= 2 && self.enabled.load(Ordering::Relaxed)
    }

    #[must_use]
    pub(crate) fn policy_with_memory(
        &self,
        memory: &PeerMemoryTable,
        page_tokens: usize,
    ) -> WideRebalancePolicy {
        let mut pol = *self
            .policy
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pol.enabled = self.is_enabled() && pol.enabled;
        pol.geometry = memory.transfer_geometry(page_tokens.max(1));
        // Wide live lane migration transfers a single sealed `snapshot*` ->
        // `restore*` row via `PeerMemoryTable::state_row_va`, not a
        // `state_block_rows` live execution block (`rev 9284` NOTE).
        pol.geometry.state_row_bytes = memory.state_row_bytes();
        pol
    }

    #[must_use]
    pub(crate) fn last_rebalance_step_for_epoch(
        &self,
        epoch_gen: u64,
        current_step: u64,
    ) -> Option<u64> {
        let step = self.last_rebalance_step.load(Ordering::Acquire);
        if step == u64::MAX {
            return None;
        }
        let stored_epoch = self.last_rebalance_epoch.load(Ordering::Acquire);
        (stored_epoch == epoch_gen && step <= current_step).then_some(step)
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn lane_last_migrated_step_for_epoch(
        &self,
        lane_uid: u64,
        epoch_gen: u64,
        current_step: u64,
    ) -> Option<u64> {
        if !self.lane_last_migrated_nonempty.load(Ordering::Acquire) {
            return None;
        }
        self.lane_last_migrated
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&lane_uid)
            .copied()
            .and_then(|(ep, st)| (ep == epoch_gen && st <= current_step).then_some(st))
    }

    /// Look up per-lane cooldown steps under at most one `lane_last_migrated`
    /// mutex acquisition (and zero locks before any migration has occurred).
    fn with_lane_last_migrated_map<R>(
        &self,
        f: impl FnOnce(Option<&BTreeMap<u64, (u64, u64)>>) -> R,
    ) -> R {
        if !self.lane_last_migrated_nonempty.load(Ordering::Acquire) {
            return f(None);
        }
        let guard = self
            .lane_last_migrated
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f(Some(&*guard))
    }

    fn record_lane_migrated(&self, lane_uid: u64, epoch_gen: u64, step: u64) {
        let mut guard = self
            .lane_last_migrated
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(lane_uid, (epoch_gen, step));
        if guard.len() > 4096 {
            let cutoff = step.saturating_sub(256);
            guard.retain(|_, &mut (ep, s)| ep == epoch_gen && s >= cutoff);
        }
        self.lane_last_migrated_nonempty
            .store(!guard.is_empty(), Ordering::Release);
    }

    /// Deposit a live lane from `src_rank` into `dst_rank`'s in-process mailbox.
    pub(crate) fn deposit_lane(&self, dst_rank: usize, lane_id: u64, lane: Live) -> Result<()> {
        let migrated = MigratedLive::from_live(lane)?;
        let mut boxes = self
            .mailboxes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = boxes.get_mut(dst_rank).with_context(|| {
            format!(
                "wide_rebalance deposit dst_rank {dst_rank} out of bounds (world={})",
                self.world_size
            )
        })?;
        slot.push((lane_id, migrated));
        Ok(())
    }

    /// Drain all incoming live lanes deposited for `dst_rank`.
    pub(crate) fn take_incoming_lanes(&self, dst_rank: usize) -> Vec<(u64, Live)> {
        let mut boxes = self
            .mailboxes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        boxes
            .get_mut(dst_rank)
            .map(std::mem::take)
            .unwrap_or_default()
            .into_iter()
            .map(|(id, m)| (id, m.into_live()))
            .collect()
    }

    #[must_use]
    pub(crate) fn stats(&self) -> WideRebalanceStats {
        let mut plans_by_reason = [0u64; WIDE_REBALANCE_REASON_LABELS.len()];
        for (dst, src) in plans_by_reason.iter_mut().zip(&self.plans_by_reason) {
            *dst = src.load(Ordering::Relaxed);
        }
        let mut migrations_by_reason = [0u64; WIDE_REBALANCE_REASON_LABELS.len()];
        for (dst, src) in migrations_by_reason
            .iter_mut()
            .zip(&self.migrations_by_reason)
        {
            *dst = src.load(Ordering::Relaxed);
        }
        WideRebalanceStats {
            checks_total: self.checks_total.load(Ordering::Relaxed),
            plans_total: self.plans_total.load(Ordering::Relaxed),
            migrations_total: self.migrations_total.load(Ordering::Relaxed),
            aborts_total: self.aborts_total.load(Ordering::Relaxed),
            p2p_bytes_total: self.p2p_bytes_total.load(Ordering::Relaxed),
            local_d2d_bytes_total: self.local_d2d_bytes_total.load(Ordering::Relaxed),
            dedup_saved_p2p_bytes_total: self.dedup_saved_p2p_bytes_total.load(Ordering::Relaxed),
            histogram_elided_bytes_total: self.histogram_elided_bytes_total.load(Ordering::Relaxed),
            plans_by_reason,
            migrations_by_reason,
        }
    }

    /// Phase 0: exchange 64-byte `Copy` per-rank scalar summaries and evaluate
    /// whether any trigger (`BucketDrop`, `PrefillEvacuation`, `KvPressure`)
    /// can possibly fire before hashing/copying any lane block digests or
    /// refreshing resident digest sets.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exchange_summary_and_check(
        &self,
        rank: usize,
        summary: WideRankLoadSummary,
        wide_buckets: &[usize],
        epoch_gen: u64,
        step: u64,
        policy: &WideRebalancePolicy,
        aborted: &dyn Fn() -> bool,
    ) -> Result<WideRebalancePhase0> {
        let all = self.summary_exchange.exchange(rank, summary, aborted)?;
        if rank == 0 {
            self.checks_total.fetch_add(1, Ordering::Relaxed);
        }
        Ok(wide_rebalance_phase0(
            all.as_slice(),
            wide_buckets,
            step,
            self.last_rebalance_step_for_epoch(epoch_gen, step),
            policy,
        ))
    }

    /// Exchange per-rank snapshots and compute the identical deterministic plan.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exchange_and_plan(
        &self,
        rank: usize,
        snapshot: WideRankLoadSnapshot,
        wide_buckets: &[usize],
        epoch_gen: u64,
        step: u64,
        policy: &WideRebalancePolicy,
        aborted: &dyn Fn() -> bool,
    ) -> Result<Option<WideRebalancePlan>> {
        self.exchange_and_plan_inner(
            rank,
            snapshot,
            wide_buckets,
            epoch_gen,
            step,
            policy,
            aborted,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn exchange_and_plan_inner(
        &self,
        rank: usize,
        snapshot: WideRankLoadSnapshot,
        wide_buckets: &[usize],
        epoch_gen: u64,
        step: u64,
        policy: &WideRebalancePolicy,
        aborted: &dyn Fn() -> bool,
        count_check: bool,
    ) -> Result<Option<WideRebalancePlan>> {
        let all = self.snap_exchange.exchange(rank, snapshot, aborted)?;
        if count_check && rank == 0 {
            self.checks_total.fetch_add(1, Ordering::Relaxed);
        }
        let plan = plan_wide_rebalance(
            all.as_slice(),
            wide_buckets,
            step,
            self.last_rebalance_step_for_epoch(epoch_gen, step),
            policy,
        );
        if rank == 0 {
            if let Some(ref p) = plan {
                self.plans_total.fetch_add(1, Ordering::Relaxed);
                self.plans_by_reason[p.reason.index()].fetch_add(1, Ordering::Relaxed);
            }
        }
        Ok(plan)
    }

    pub(crate) fn exchange_stage1(
        &self,
        rank: usize,
        entry: Stage1BarrierEntry,
        aborted: &dyn Fn() -> bool,
    ) -> Result<Arc<Vec<Stage1BarrierEntry>>> {
        self.stage1_exchange.exchange(rank, entry, aborted)
    }

    pub(crate) fn exchange_stage2(
        &self,
        rank: usize,
        ok: bool,
        aborted: &dyn Fn() -> bool,
    ) -> Result<bool> {
        let all = self.stage2_exchange.exchange(rank, ok, aborted)?;
        let all_ok = all.iter().all(|&v| v);
        if !all_ok && rank == 0 {
            self.aborts_total.fetch_add(1, Ordering::Relaxed);
        }
        Ok(all_ok)
    }

    pub(crate) fn barrier_stage3(&self, rank: usize, aborted: &dyn Fn() -> bool) -> Result<()> {
        let _ = self.stage3_exchange.exchange(rank, (), aborted)?;
        Ok(())
    }

    pub(crate) fn record_abort_cooldown(&self, rank: usize, epoch_gen: u64, step: u64) {
        if rank == 0 {
            self.last_rebalance_epoch
                .store(epoch_gen, Ordering::Release);
            self.last_rebalance_step.store(step, Ordering::Release);
        }
    }

    pub(crate) fn record_commit(
        &self,
        rank: usize,
        epoch_gen: u64,
        step: u64,
        reason: WideRebalanceReason,
        moved_lanes: usize,
    ) {
        if rank == 0 {
            self.last_rebalance_epoch
                .store(epoch_gen, Ordering::Release);
            self.last_rebalance_step.store(step, Ordering::Release);
            self.migrations_total
                .fetch_add(moved_lanes as u64, Ordering::Relaxed);
            self.migrations_by_reason[reason.index()]
                .fetch_add(moved_lanes as u64, Ordering::Relaxed);
        }
    }

    fn record_transfer_bytes(
        &self,
        p2p: usize,
        local_d2d: usize,
        dedup_saved: usize,
        hist_elided: usize,
    ) {
        self.p2p_bytes_total
            .fetch_add(p2p as u64, Ordering::Relaxed);
        self.local_d2d_bytes_total
            .fetch_add(local_d2d as u64, Ordering::Relaxed);
        self.dedup_saved_p2p_bytes_total
            .fetch_add(dedup_saved as u64, Ordering::Relaxed);
        self.histogram_elided_bytes_total
            .fetch_add(hist_elided as u64, Ordering::Relaxed);
    }
}

/// Compile-time guarantee that `MigratedLive` and `WideRebalanceWorld` are
/// safely shareable across in-process rank threads.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    fn assert_sync<T: Sync>() {}
    assert_send::<MigratedLive>();
    assert_sync::<WideRebalanceWorld>();
};

struct ReservedIncoming {
    mv: PlannedLaneMigration,
    dst_slot: usize,
    dst_tx_snap_row: usize,
    dst_lease: Option<ember_core::PageLease>,
    dst_pages: Vec<u32>,
}

impl Serving {
    /// Periodically evaluate and execute atomic, fail-closed sub-millisecond
    /// PCIe P2P live lane rebalancing across DP-EP Wide ranks.
    ///
    /// Returns the number of live lanes migrated on this step (`0` on fast
    /// skips, balanced fleets, or fail-closed aborts).
    pub(in crate::serve::dp_ep_wave) fn try_wide_rebalance_step(
        &mut self,
        world: &Arc<RankWorld>,
        epoch: &mut DualModeEpochState,
        lives: &mut Vec<Live>,
        wide_step: u64,
        deferred_join_count: usize,
    ) -> Result<usize> {
        let rb = world.wide_rebalance();
        if self.deterministic || !rb.is_enabled() {
            return Ok(0);
        }
        // Never rebalance live Wide lanes while a `Wide -> Narrow` Phase-1
        // background P2P mirror is in flight: all `W` ranks share the exact
        // same world-agreed `mirror_in_flight` / `epoch.phase1` state after
        // `dual_mode_step_turn`, and migrating a lane mid-mirror would both
        // drop its owner KV lease while peers' `p2p_stream`s are still reading
        // it over BAR1 and invalidate its Phase-1 copies right before commit.
        if epoch.phase1.is_some() || epoch.dual_mode.mirror_in_flight() {
            return Ok(0);
        }
        // Only run on check boundaries (every `WIDE_REBALANCE_CHECK_INTERVAL`
        // Wide steps) so steady-state decode incurs zero barrier overhead.
        if wide_step == 0 || !wide_step.is_multiple_of(WIDE_REBALANCE_CHECK_INTERVAL) {
            return Ok(0);
        }
        let Some(memory) = epoch.dual_mode.peer_memory_table() else {
            return Ok(0);
        };
        // Live Wide lane rebalancing requires a paged `PagePool`: non-pooled
        // static-window boots (`self.kv_pool.is_none()`, e.g. legacy
        // `--prefix-cache` or auto-pool fallback) cannot grow `lane.pages` at
        // decode boundaries (`grow_decode_pages` returns early without a pool)
        // and cannot safely allocate non-aliasing cross-slot KV pages on
        // `dst_rank`.
        if memory.world_size() < 2
            || self.kv_pool.is_none()
            || !self.has_snapshot_ring()
            || crate::contract_stage::restore_graph_name(&self.contracts.model).is_none()
            || self.rank_local_snapshot_graph_name().is_none()
        {
            return Ok(0);
        }

        let page_tokens = self.page_tokens.max(1);
        let mut policy = rb.policy_with_memory(&memory, page_tokens);
        if !policy.enabled {
            return Ok(0);
        }
        // Only allow `PrefillEvacuation` (elastic `1P+3D`) when the loaded
        // package actually declares wide `coexec_prefill` support. Packages
        // without `coexec_prefill` (such as 1214 `1711Z`) keep `BucketDrop`
        // and `KvPressure` active while avoiding zero-upside rank draining.
        policy.prefill_evacuation_enabled = policy.prefill_evacuation_enabled
            && self.wide_rebalance_coexec_prefill_supported(world);
        if let Some(last) = rb.last_rebalance_step_for_epoch(self.generation, wide_step) {
            if wide_step.saturating_sub(last) < policy.cooldown_rounds {
                return Ok(0);
            }
        }

        const DEFAULT_WIDE_BUCKETS: &[usize] = &[1, 2, 4, 8, 16, 32, 64, 128, 256];
        let wide_buckets = world
            .dp_ep_wide_batch_buckets()
            .unwrap_or(DEFAULT_WIDE_BUCKETS);
        let aborted = || world.abort_reason().is_some();

        // Phase 0: exchange 64-byte scalar load summaries across all `W` ranks
        // with zero digest hashing, zero `BTreeSet` cloning, and (until the first
        // lane migration is recorded) zero mutex acquisitions. On balanced
        // steady-state Wide waves (>99% of checks), returns immediately here.
        let state_pool_rows = memory.rank_memory(self.rank).map(|r| r.state_pool.rows);
        let summary = rb.with_lane_last_migrated_map(|last_map| {
            self.build_wide_rebalance_summary_with_state_pool_rows(
                lives,
                deferred_join_count,
                page_tokens,
                state_pool_rows,
                last_map,
                self.generation,
                wide_step,
                &policy,
            )
        });
        let phase0 = rb.exchange_summary_and_check(
            self.rank,
            summary,
            wide_buckets,
            self.generation,
            wide_step,
            &policy,
            &aborted,
        )?;
        if !phase0.triggered {
            return Ok(0);
        }

        // Phase 1 (trigger active): build candidate digests only on potential
        // source ranks and share `Arc<BTreeSet<BlockDigest>>` (zero deep-clone)
        // only on potential destination ranks.
        let snapshot = self.build_wide_rebalance_snapshot_for_phase0(
            rb,
            epoch,
            lives,
            wide_step,
            page_tokens,
            &policy,
            summary,
            phase0,
        );
        let Some(plan) = rb.exchange_and_plan_inner(
            self.rank,
            snapshot,
            wide_buckets,
            self.generation,
            wide_step,
            &policy,
            &aborted,
            false,
        )?
        else {
            return Ok(0);
        };

        self.execute_wide_rebalance_plan(world, epoch, lives, &memory, &plan)
    }

    /// Whether the loaded package declares both `ep_coexec_prefill_max_tokens > 0`
    /// and wide `coexec_prefill*` graphs so elastic `1P+3D` `PrefillEvacuation`
    /// can genuinely overlap prefill on the evacuated rank with sibling decodes.
    pub(super) fn wide_rebalance_coexec_prefill_supported(&self, world: &RankWorld) -> bool {
        world.parallelism().ep_coexec_prefill_max_tokens > 0
            && self.dp_ep_graph_index().has_wide_coexec_prefills()
    }

    /// Build the Phase-0 scalar summary in a single pass over
    /// `lives`. `eligible_decode_lanes` matches the exact candidate predicate
    /// used in Phase 1 (`build_wide_rebalance_snapshot_for_phase0`).
    #[cfg(test)]
    fn build_wide_rebalance_summary(
        &self,
        lives: &[Live],
        deferred_join_count: usize,
        page_tokens: usize,
        policy: &WideRebalancePolicy,
    ) -> WideRankLoadSummary {
        self.build_wide_rebalance_summary_with_state_pool_rows(
            lives,
            deferred_join_count,
            page_tokens,
            None,
            None,
            self.generation,
            0,
            policy,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_wide_rebalance_summary_with_state_pool_rows(
        &self,
        lives: &[Live],
        _deferred_join_count: usize,
        page_tokens: usize,
        state_pool_rows: Option<usize>,
        lane_last_migrated: Option<&BTreeMap<u64, (u64, u64)>>,
        epoch_gen: u64,
        wide_step: u64,
        policy: &WideRebalancePolicy,
    ) -> WideRankLoadSummary {
        let (free_kv_pages, total_kv_pages) = match self.kv_pool.as_ref() {
            Some(pool) => {
                // BAR1 PCIe P2P only maps physical VRAM pages; report raw free
                // VRAM plus immediately reclaimable unpinned VRAM pages in
                // `peer_block_cache` and idle `self.cached` prefixes (matching
                // `dp_ep_router` headroom) so a warm prefix cache neither
                // starves BucketDrop destinations nor false-triggers KvPressure.
                let ts = pool.tier_stats();
                (self.wide_vram_headroom_pages(pool, None), ts.vram_capacity)
            }
            None => (0, 0),
        };
        let mut active_decode_lanes = 0usize;
        let mut eligible_decode_lanes = 0usize;
        // Count only actual active/staged uncached prefill tokens on live lanes.
        // Counting `deferred_join_count` (queued HTTP arrivals) creates a
        // positive feedback loop: evacuating a rank lowers its lane count, so
        // `DpRankAssigner` routes new arrivals to that rank, keeping
        // `deferred_join_count` non-zero and draining the rank to 0 permanently.
        let mut queued_prefill_tokens = 0usize;
        let mut slot_bits = [0u64; 8];
        let use_stack_slots = self.max_batch <= 512;
        let mut occupied_slots = 0usize;

        for lane in lives {
            if use_stack_slots {
                if let Ok(slot) = usize::try_from(lane.slot) {
                    if slot < self.max_batch {
                        let word = &mut slot_bits[slot >> 6];
                        let mask = 1u64 << (slot & 63);
                        if (*word & mask) == 0 {
                            *word |= mask;
                            occupied_slots += 1;
                        }
                    }
                }
            }
            if lane.done || lane.gone || lane.failure.is_some() {
                continue;
            }
            // A lane waiting on a deferred host-tier return is suspended in
            // the host tier and neither decodes nor drains prefill demand, so
            // it must not inflate bucket_before or masquerade as an eligible
            // source (matching `DpEpReady::classify` and candidate
            // eligibility). Its physical slot remains occupied via the bitset
            // above until the restore finishes.
            if lane.host_return_pending() {
                continue;
            }
            if lane.prefill.is_some() || lane.mtp_prefill.is_some() {
                queued_prefill_tokens =
                    queued_prefill_tokens.saturating_add(lane_remaining_prefill_tokens(lane));
                continue;
            }
            active_decode_lanes += 1;
            if self
                .lane_candidate_admissible(lane, page_tokens, policy)
                .is_some()
            {
                // Match `candidate_eligible` exactly, including per-lane
                // cooldown, so Phase 0 never picks a source rank whose only
                // candidates are cooling and therefore never strips the next
                // eligible fallback rank from selective Phase-1 snapshots.
                let on_cooldown = lane_last_migrated
                    .and_then(|map| map.get(&lane.lane_uid).copied())
                    .filter(|&(ep, st)| ep == epoch_gen && st <= wide_step)
                    .is_some_and(|(_, st)| {
                        wide_step.saturating_sub(st) < policy.per_lane_cooldown_rounds
                    });
                if !on_cooldown {
                    eligible_decode_lanes += 1;
                }
            }
        }
        if use_stack_slots {
            for pending in self.pending_async_reply_lanes() {
                if let Ok(slot) = usize::try_from(pending.slot) {
                    if slot < self.max_batch {
                        let word = &mut slot_bits[slot >> 6];
                        let mask = 1u64 << (slot & 63);
                        if (*word & mask) == 0 {
                            *word |= mask;
                            occupied_slots += 1;
                        }
                    }
                }
            }
        } else {
            let mut occupied = occupied_request_slots(lives, self.max_batch);
            for pending in self.pending_async_reply_lanes() {
                if let Ok(slot) = usize::try_from(pending.slot) {
                    if slot < self.max_batch {
                        occupied.insert(slot);
                    }
                }
            }
            occupied_slots = occupied.len();
        }
        let free_request_slots = self.max_batch.saturating_sub(occupied_slots);
        let available_tx_rows = self.count_wide_rebalance_available_tx_rows(lives, state_pool_rows);

        WideRankLoadSummary {
            rank: self.rank,
            active_decode_lanes,
            eligible_decode_lanes,
            queued_prefill_tokens,
            free_kv_pages,
            total_kv_pages,
            free_request_slots,
            request_slot_capacity: self.max_batch,
            available_tx_rows,
        }
    }

    /// Return the carved physical overflow transfer row (`SnapshotOverflow::transfer_row`)
    /// if it is currently idle (`scratch_available()`), strictly above live
    /// execution rows, within `state_pool_rows`, alias-free, and unreferenced by
    /// `self.cached` or `lives`.
    fn wide_rebalance_idle_overflow_transfer_row(
        &self,
        lives: &[Live],
        state_pool_rows: Option<usize>,
    ) -> Option<i64> {
        let tier = self.overflow.as_ref()?;
        if !tier.scratch_available() {
            return None;
        }
        let row = tier.transfer_row()?;
        let live_end = self.live_state_slot(self.max_batch as i64);
        if row <= 0 || row < live_end {
            return None;
        }
        if let Some(rows) = state_pool_rows {
            if (row as usize) >= rows {
                return None;
            }
        }
        if self.snapshot_alias(row).is_some()
            || self.cached_entry_by_slot(row).is_some()
            || lives.iter().any(|lane| {
                lane.resume.snapshot_slot == row
                    || lane.resume.prefix_slot == row
                    || lane.state_slot == row
            })
        {
            return None;
        }
        Some(row)
    }

    /// Count conflict-free physical transfer snapshot rows immediately available
    /// on this rank for Stage 1a/1b of live Wide lane rebalancing (unpinned and
    /// unreserved rows in `[ring_lo..=ring_hi]` plus the idle carved overflow
    /// `transfer_row`, if any). The dense bitmap is stack-backed through 1,024 rows.
    pub(in crate::serve::dp_ep_wave) fn count_wide_rebalance_available_tx_rows(
        &self,
        lives: &[Live],
        state_pool_rows: Option<usize>,
    ) -> usize {
        if !self.has_snapshot_ring() {
            return 0;
        }
        let live_end = self.live_state_slot(self.max_batch as i64);
        let ring_lo = self.slot_lo.max(live_end);
        let ring_hi = match state_pool_rows {
            Some(rows) if rows > 0 => self.slot_hi.min((rows - 1) as i64),
            _ => self.slot_hi,
        };
        let ring_avail = if ring_lo > 0 && ring_lo <= ring_hi {
            // Reclaim cannot displace an idle anchor or any of its parents.
            // Merge with reservations before counting so overlaps cost one row.
            let pins = self.pinned_anchor_protected_slots();
            let unavailable = self
                .reserved_snapshots
                .iter()
                .chain(pins.iter().flat_map(|slots| slots.iter()));
            let ring_span = usize::try_from(ring_hi - ring_lo + 1).unwrap_or(0);
            if ring_span <= 1024 {
                let mut blocked = [0u64; 16];
                for &row in unavailable {
                    if row >= ring_lo && row <= ring_hi {
                        let rel = (row - ring_lo) as usize;
                        blocked[rel >> 6] |= 1u64 << (rel & 63);
                    }
                }
                for entry in &self.cached {
                    if entry.slot >= ring_lo
                        && entry.slot <= ring_hi
                        && (entry.in_use || entry.shared_readers > 0 || entry.row_reuse_inflight)
                    {
                        let rel = (entry.slot - ring_lo) as usize;
                        blocked[rel >> 6] |= 1u64 << (rel & 63);
                    }
                }
                let blocked_count: usize = blocked.iter().map(|w| w.count_ones() as usize).sum();
                ring_span.saturating_sub(blocked_count)
            } else {
                let mut blocked: BTreeSet<i64> = BTreeSet::new();
                for &row in unavailable {
                    if row >= ring_lo && row <= ring_hi {
                        blocked.insert(row);
                    }
                }
                for entry in &self.cached {
                    if entry.slot >= ring_lo
                        && entry.slot <= ring_hi
                        && (entry.in_use || entry.shared_readers > 0 || entry.row_reuse_inflight)
                    {
                        blocked.insert(entry.slot);
                    }
                }
                ring_span.saturating_sub(blocked.len())
            }
        } else {
            0
        };
        let overflow_avail = usize::from(
            self.wide_rebalance_idle_overflow_transfer_row(lives, state_pool_rows)
                .is_some(),
        );
        ring_avail.saturating_add(overflow_avail)
    }

    /// Allocate one conflict-free transfer snapshot row for Stage 1a/1b of live
    /// Wide lane rebalancing. Tries the hot snapshot ring first; when every hot
    /// row is pinned or reserved (e.g. high concurrency on DSV4.1 Flash's 7 hot
    /// rows), falls back safely to borrowing the idle carved overflow
    /// `transfer_row` via `take_scratch()` without disturbing its permanent
    /// boot-time reservation in `self.reserved_snapshots`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::serve::dp_ep_wave) fn alloc_wide_rebalance_transfer_snapshot_row(
        &mut self,
        lives: &[Live],
        epoch: &mut DualModeEpochState,
        extra_pages: &[u32],
        state_pool_rows: Option<usize>,
        reserved_tx_rows: &mut Vec<usize>,
        borrowed_overflow_scratch: &mut Option<i64>,
    ) -> Result<usize> {
        match self.alloc_dual_mode_transfer_snapshot_row(lives, epoch, extra_pages, state_pool_rows)
        {
            Ok(row) => {
                reserved_tx_rows.push(row);
                Ok(row)
            }
            Err(ring_err) => {
                if borrowed_overflow_scratch.is_some() {
                    return Err(ring_err);
                }
                let Some(row) =
                    self.wide_rebalance_idle_overflow_transfer_row(lives, state_pool_rows)
                else {
                    return Err(ring_err);
                };
                if let Some(alias) = crate::serve::pages::snapshot_alias_at(
                    self.snapshot_row_lo,
                    &self.snapshot_pages,
                    row,
                ) {
                    let protected =
                        self.collect_transfer_protected_pages(lives, epoch, extra_pages);
                    if protected.range(alias.start..alias.end).next().is_some() {
                        return Err(ring_err);
                    }
                }
                let Some(taken) = self.overflow.as_mut().and_then(|t| t.take_scratch()) else {
                    return Err(ring_err);
                };
                if taken != row {
                    self.overflow_release_scratch(taken);
                    return Err(ring_err);
                }
                *borrowed_overflow_scratch = Some(taken);
                usize::try_from(taken).context("overflow transfer snapshot row overflows usize")
            }
        }
    }

    /// Release all transfer snapshot rows acquired during Stage 1a/1b, returning
    /// regular hot-ring reservations to `self.reserved_snapshots` and returning
    /// any borrowed carved overflow `transfer_row` via `overflow_release_scratch`
    /// while preserving its permanent boot-time `reserved_snapshots` entry.
    pub(in crate::serve::dp_ep_wave) fn release_wide_rebalance_transfer_rows(
        &mut self,
        reserved_tx_rows: &[usize],
        borrowed_overflow_scratch: Option<i64>,
    ) {
        self.release_dual_mode_transfer_snapshot_rows(reserved_tx_rows);
        if let Some(row) = borrowed_overflow_scratch {
            self.overflow_release_scratch(row);
        }
    }

    #[inline]
    fn lane_candidate_admissible(
        &self,
        lane: &Live,
        page_tokens: usize,
        policy: &WideRebalancePolicy,
    ) -> Option<(usize, usize, usize)> {
        if !self.lane_eligible_for_wide_rebalance(lane, policy) {
            return None;
        }
        let src_slot = usize::try_from(lane.slot).ok()?;
        let consumed_tokens = lane_consumed_tokens(lane);
        let populated_pages = consumed_tokens.div_ceil(page_tokens).max(1);
        if let Some(vram_limit) = self.vmm_vram_page_limit() {
            // BAR1 PCIe P2P (`cuMemcpyPeerAsync`) only maps physical VRAM pages
            // (`pid < vram_page_limit`); exclude lanes whose populated KV pages
            // include Two-Tier Host-NUMA VMM pages so Stage 2 never faults.
            if lane
                .pages
                .iter()
                .filter_map(|&p| u32::try_from(p).ok())
                .take(populated_pages)
                .any(|pid| pid >= vram_limit)
            {
                return None;
            }
        }
        let total_pages = self.wide_rebalance_dst_pages_needed(lane, consumed_tokens, page_tokens);
        if self.page_table_reach > 0 && (total_pages as u64) > self.page_table_reach {
            return None;
        }
        Some((src_slot, consumed_tokens, total_pages))
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn build_wide_rebalance_snapshot(
        &mut self,
        rb: &WideRebalanceWorld,
        epoch: &mut DualModeEpochState,
        lives: &[Live],
        wide_step: u64,
        deferred_join_count: usize,
        page_tokens: usize,
        policy: &WideRebalancePolicy,
    ) -> WideRankLoadSnapshot {
        let summary =
            self.build_wide_rebalance_summary(lives, deferred_join_count, page_tokens, policy);
        self.build_wide_rebalance_snapshot_for_phase0(
            rb,
            epoch,
            lives,
            wide_step,
            page_tokens,
            policy,
            summary,
            WideRebalancePhase0 {
                triggered: true,
                source_rank_mask: u64::MAX,
                dst_rank_mask: u64::MAX,
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_wide_rebalance_snapshot_for_phase0(
        &mut self,
        rb: &WideRebalanceWorld,
        epoch: &mut DualModeEpochState,
        lives: &[Live],
        wide_step: u64,
        page_tokens: usize,
        policy: &WideRebalancePolicy,
        summary: WideRankLoadSummary,
        phase0: WideRebalancePhase0,
    ) -> WideRankLoadSnapshot {
        self.prune_retired_wide_digest_lanes(epoch, lives);
        let mut resident_digests = if phase0.is_dst(self.rank) {
            epoch
                .digests
                .sync_vmm_tier_state(self.vmm_vram_page_limit(), self.vmm_page_swap_epoch());
            epoch.digests.refresh_cached_with_peer(
                &self.cached,
                &self.peer_block_cache,
                page_tokens,
            )
        } else {
            epoch.digests.empty_blocks()
        };
        if phase0.is_dst(self.rank) && !lives.is_empty() {
            let vram_limit = self.vmm_vram_page_limit();
            self.for_each_live_lane_vram_block(
                &mut epoch.digests,
                lives,
                page_tokens,
                vram_limit,
                None,
                |digest, _pid| {
                    if !resident_digests.contains(&digest) {
                        Arc::make_mut(&mut resident_digests).insert(digest);
                    }
                    true
                },
            );
        }

        let mut candidates = Vec::new();
        if phase0.is_source(self.rank) && summary.eligible_decode_lanes > 0 {
            candidates.reserve(summary.eligible_decode_lanes);
            let epoch_gen = self.generation;
            let my_rank = self.rank;
            rb.with_lane_last_migrated_map(|last_map| {
                for lane in lives {
                    let Some((src_slot, consumed_tokens, total_pages)) =
                        self.lane_candidate_admissible(lane, page_tokens, policy)
                    else {
                        continue;
                    };
                    let lane_id = dual_mode_lane_id(my_rank, lane.lane_uid);
                    let whole_blocks = consumed_tokens / page_tokens;
                    let whole_block_digests = epoch
                        .digests
                        .lane_block_digests_seeded_with_salt(
                            lane_id,
                            &lane.ids,
                            &lane.out,
                            whole_blocks,
                            page_tokens,
                            &self.cached,
                            lane.resume.prefix_slot,
                            lane.cache_salt,
                        )
                        .to_vec();
                    let last_migrated_step = last_map.and_then(|m| {
                        m.get(&lane.lane_uid)
                            .copied()
                            .and_then(|(ep, st)| (ep == epoch_gen && st <= wide_step).then_some(st))
                    });
                    candidates.push(MigrationCandidate {
                        lane_id,
                        src_slot,
                        consumed_tokens,
                        remaining_budget: lane_remaining_budget(lane),
                        penalties_active: super::sampling_has_active_penalties(&lane.sampling),
                        last_migrated_step,
                        whole_block_digests,
                        total_pages,
                    });
                }
            });
        }
        if !candidates.is_empty() && self.has_unsettled_vmm_promotions() {
            if let Err(err) = self.settle_vmm_promotions_for_peer_read() {
                serve_err!(
                    "[  warn  ] WideRebalance. settling unsettled VMM promotions before P2P failed ({err:#}); withholding source candidates"
                );
                candidates.clear();
            }
        }

        WideRankLoadSnapshot {
            rank: summary.rank,
            active_decode_lanes: summary.active_decode_lanes,
            queued_prefill_tokens: summary.queued_prefill_tokens,
            free_kv_pages: summary.free_kv_pages,
            total_kv_pages: summary.total_kv_pages,
            free_request_slots: summary.free_request_slots,
            request_slot_capacity: summary.request_slot_capacity,
            available_tx_rows: summary.available_tx_rows,
            resident_digests,
            candidates,
        }
    }

    fn lane_eligible_for_wide_rebalance(&self, lane: &Live, policy: &WideRebalancePolicy) -> bool {
        if lane.done
            || lane.gone
            || lane.failure.is_some()
            || lane.prefill.is_some()
            || lane.mtp_prefill.is_some()
            || lane.had_images
            || !lane.images.is_empty()
            || lane.vision_feature_lease.is_some()
            || lane.shared_head_pioneer.is_some()
            || lane.completion.is_some()
            || lane.chat_group.is_some()
            || (lane.early_prefix_slot.is_some() && lane.prefix_ticket.is_some())
            || lane.host_return_pending()
            // Sharded-KV decode lanes hold only `1/W` page-striped KV pages
            // and cannot be transferred by `MigratedLive::from_live`; they
            // must reassemble first (`sharded_kv_active == false`).
            || lane.sharded_kv_active
        {
            return false;
        }
        // Live Wide rebalancing requires a paged `PagePool` and a growable
        // per-lane `PageLease`; non-pooled static-window lanes cannot grow
        // decode pages after migration (`grow_decode_pages` is a no-op when
        // `self.kv_pool.is_none()`).
        if self.kv_pool.is_none() || lane.pool_lease.is_none() {
            return false;
        }
        // An active dual-checkpoint plan owns rank-local snapshot reservations
        // and publishes its deferred secondary checkpoint when the lane ends.
        // Stage 3 `abandon_lane_prefix` would release and discard that plan on
        // migration, losing the secondary store, so leave such lanes on their
        // source rank until publication settles.
        if lane.dual_checkpoint.is_some() {
            return false;
        }
        if lane.slot < 0 || lane.state_slot <= 0 {
            return false;
        }
        if lane_remaining_budget(lane) < policy.min_remaining_budget {
            return false;
        }
        // Require an authoritative pending token so `restore*` + pending seed
        // resumes bit-exact (never falling back to stale `lane.pending` on MTP).
        lane_authoritative_pending_token(lane).is_some()
    }

    fn execute_wide_rebalance_plan(
        &mut self,
        world: &Arc<RankWorld>,
        epoch: &mut DualModeEpochState,
        lives: &mut Vec<Live>,
        memory: &PeerMemoryTable,
        plan: &WideRebalancePlan,
    ) -> Result<usize> {
        self.drain_pending_async_reply_if_needed();
        let rb = world.wide_rebalance();
        let my_rank = self.rank;
        let page_tokens = self.page_tokens.max(1);
        let aborted = || world.abort_reason().is_some();
        let state_pool_rows = memory.rank_memory(my_rank).map(|r| r.state_pool.rows);

        let outgoing: Vec<&PlannedLaneMigration> = plan
            .moves
            .iter()
            .filter(|m| m.src_rank == my_rank)
            .collect();
        let incoming: Vec<&PlannedLaneMigration> = plan
            .moves
            .iter()
            .filter(|m| m.dst_rank == my_rank)
            .collect();

        let mut reserved_tx_rows: Vec<usize> = Vec::new();
        let mut borrowed_overflow_scratch: Option<i64> = None;
        let mut reserved_incoming: Vec<ReservedIncoming> = Vec::new();
        let mut sealed_outgoing: Vec<SealedMigrationMeta> = Vec::new();

        // --- Stage 1: src seals via snapshot*, dst reserves slot + PageLease + tx_snap_row ---
        let stage1_ok = match (|| -> Result<()> {
            // 1a. Outgoing source sealing.
            if !outgoing.is_empty() {
                self.settle_owed_publications(lives)?;
                self.round_publisher.drain();
                let mut snap_ops: Vec<RankLocalStateOp> = Vec::with_capacity(outgoing.len());
                for mv in &outgoing {
                    let lane_idx = lives
                        .iter()
                        .position(|l| {
                            !l.done && dual_mode_lane_id(my_rank, l.lane_uid) == mv.lane_id
                        })
                        .with_context(|| {
                            format!(
                                "rank {my_rank} outgoing lane {} vanished before Stage 1 seal",
                                mv.lane_id
                            )
                        })?;
                    let src_tx_snap_row = self.alloc_wide_rebalance_transfer_snapshot_row(
                        lives,
                        epoch,
                        &[],
                        state_pool_rows,
                        &mut reserved_tx_rows,
                        &mut borrowed_overflow_scratch,
                    )?;

                    let lane = &lives[lane_idx];
                    let consumed_tokens = lane_consumed_tokens(lane);
                    let expected_generated = lane
                        .mtp
                        .as_ref()
                        .map_or(lane.generated, |s| s.lane.generated);
                    let eos_count = lane_device_eos_count(lane, self.eos.len());
                    let remaining_budget = lane_remaining_budget(lane);
                    let pending_token = lane_authoritative_pending_token(lane);
                    let (grammar_mask, arm_width_one_mask) =
                        self.dual_mode_owner_admission_grammar(lane);
                    let whole_blocks = consumed_tokens / page_tokens;
                    let populated_pages = consumed_tokens.div_ceil(page_tokens).max(1);
                    let whole_block_digests = epoch
                        .digests
                        .lane_block_digests_seeded_with_salt(
                            mv.lane_id,
                            &lane.ids,
                            &lane.out,
                            whole_blocks,
                            page_tokens,
                            &self.cached,
                            lane.resume.prefix_slot,
                            lane.cache_salt,
                        )
                        .to_vec();
                    let vram_limit = self.vmm_vram_page_limit();
                    let mut src_page_ids: Vec<u32> = Vec::with_capacity(populated_pages);
                    for &p in &lane.pages {
                        if let Ok(pid) = u32::try_from(p) {
                            if let Some(limit) = vram_limit {
                                anyhow::ensure!(
                                    pid < limit,
                                    "rank {my_rank} lane {} populated page {pid} resides in Host-VMM (>= {limit})",
                                    mv.lane_id
                                );
                            }
                            src_page_ids.push(pid);
                            if src_page_ids.len() == populated_pages {
                                break;
                            }
                        }
                    }
                    anyhow::ensure!(
                        src_page_ids.len() >= populated_pages,
                        "rank {my_rank} lane {} has {} pages < {populated_pages} populated pages",
                        mv.lane_id,
                        src_page_ids.len()
                    );

                    snap_ops.push(RankLocalStateOp::Snapshot {
                        slot: lane.slot,
                        src_state_slot: lane.state_slot,
                        dst_snapshot_slot: src_tx_snap_row as i64,
                        generation: lane.resume.generation,
                        consumed: consumed_tokens,
                        expected_generated,
                        pages: lane.pages.clone(),
                        sampling: lane.sampling.clone(),
                        budget: lane.budget,
                        eos_count,
                    });
                    sealed_outgoing.push(SealedMigrationMeta {
                        lane_id: mv.lane_id,
                        src_rank: my_rank,
                        src_slot: mv.src_slot,
                        src_tx_snap_row,
                        consumed_tokens,
                        remaining_budget,
                        eos_count,
                        pending_token,
                        sampling: lane.sampling.clone(),
                        grammar_mask,
                        arm_width_one_mask,
                        penalties_active: super::sampling_has_active_penalties(&lane.sampling),
                        src_page_ids,
                        whole_block_digests,
                    });
                }
                self.execute_rank_local_state_burst(&snap_ops)?;
                if self.s.session.is_some() {
                    self.sync_serving_stream()?;
                }
            }

            // 1b. Incoming destination slot + PageLease + tx_snap_row reservation.
            // Include every lane present in `lives` (including `done` lanes
            // held for host return or finish) so slot selection matches
            // `free_slot_for_lanes` (`serve/pages.rs`) and never steals a held
            // physical slot.
            //
            // Two-pass reservation: lease EVERY incoming lane's VRAM pages
            // first so `extra_pages` is complete across all incoming moves
            // before allocating any `dst_tx_snap_row`; otherwise an earlier
            // move's snapshot row could alias a later move's newly leased page.
            let mut claimed_slots = occupied_request_slots(lives, self.max_batch);
            let mut extra_pages: Vec<u32> = Vec::new();
            for mv in &incoming {
                let dst_slot = (0..self.max_batch)
                    .find(|s| !claimed_slots.contains(s))
                    .with_context(|| {
                        format!(
                            "rank {my_rank} has no free slot for incoming lane {}",
                            mv.lane_id
                        )
                    })?;
                claimed_slots.insert(dst_slot);

                let (dst_lease, dst_pages) =
                    self.reserve_wide_rebalance_dst_lease(dst_slot, mv.total_pages, mv.lane_id)?;
                extra_pages.extend_from_slice(&dst_pages);

                reserved_incoming.push(ReservedIncoming {
                    mv: (*mv).clone(),
                    dst_slot,
                    dst_tx_snap_row: 0,
                    dst_lease,
                    dst_pages,
                });
            }
            for res in &mut reserved_incoming {
                let dst_tx_snap_row = self.alloc_wide_rebalance_transfer_snapshot_row(
                    lives,
                    epoch,
                    &extra_pages,
                    state_pool_rows,
                    &mut reserved_tx_rows,
                    &mut borrowed_overflow_scratch,
                )?;
                res.dst_tx_snap_row = dst_tx_snap_row;
            }
            Ok(())
        })() {
            Ok(()) => true,
            Err(err) => {
                serve_err!(
                    "[ rebal ] rank {my_rank} wide step={} Stage 1 abort \
                     (reason={}, outgoing={}, incoming={}): {err:#}",
                    plan.step,
                    WIDE_REBALANCE_REASON_LABELS[plan.reason.index()],
                    outgoing.len(),
                    incoming.len(),
                );
                false
            }
        };

        // --- Barrier 1: verify all W ranks succeeded in Stage 1 ---
        let stage1_all = match rb.exchange_stage1(
            my_rank,
            Stage1BarrierEntry {
                ok: stage1_ok,
                sealed_outgoing,
            },
            &aborted,
        ) {
            Ok(all) => all,
            Err(err) => {
                for res in reserved_incoming.drain(..) {
                    if let Some(lease) = res.dst_lease {
                        self.release_leased_pages(lease);
                    }
                }
                self.release_wide_rebalance_transfer_rows(
                    &reserved_tx_rows,
                    borrowed_overflow_scratch.take(),
                );
                return Err(err);
            }
        };
        if !stage1_all.iter().all(|e| e.ok) {
            if my_rank == 0 {
                rb.aborts_total.fetch_add(1, Ordering::Relaxed);
            }
            rb.record_abort_cooldown(my_rank, self.generation, plan.step);
            for res in reserved_incoming.drain(..) {
                if let Some(lease) = res.dst_lease {
                    self.release_leased_pages(lease);
                }
            }
            self.release_wide_rebalance_transfer_rows(
                &reserved_tx_rows,
                borrowed_overflow_scratch.take(),
            );
            return Ok(0);
        }

        let sealed_by_lane: BTreeMap<u64, &SealedMigrationMeta> = stage1_all
            .iter()
            .flat_map(|e| e.sealed_outgoing.iter())
            .map(|m| (m.lane_id, m))
            .collect();

        // --- Stage 2: dst executes D2D + P2P + restore* + pending seed + post-restore hist ---
        let mut prepared_restored_gens: BTreeMap<u64, i64> = BTreeMap::new();
        let mut prepared_arm_w1: Vec<(i64, i64)> = Vec::new();
        let stage2_ok = match (|| -> Result<()> {
            if reserved_incoming.is_empty() {
                return Ok(());
            }
            let mut transfers: Vec<ResolvedMigrationTransfer> =
                Vec::with_capacity(reserved_incoming.len());
            let mut restore_ops: Vec<RankLocalStateOp> =
                Vec::with_capacity(reserved_incoming.len());
            let mut pending_seeds: Vec<(i64, u32)> = Vec::new();
            let mut post_restore_hists: Vec<(usize, usize, usize)> = Vec::new();

            // Refresh `epoch.digests` from live `self.cached` + `self.peer_block_cache`
            // AFTER Stage 1b so any cached checkpoint reclaimed/evicted by
            // `alloc_dual_mode_transfer_snapshot_row` (and potentially cleared or
            // reused under strict hygiene) is never selected as a local D2D dedup
            // source (`rev 9284` BLOCKER 2).
            let page_tokens = self.page_tokens.max(1);
            let dst_leased_pages: BTreeSet<u32> = reserved_incoming
                .iter()
                .flat_map(|r| r.dst_pages.iter().copied())
                .collect();
            epoch
                .digests
                .sync_vmm_tier_state(self.vmm_vram_page_limit(), self.vmm_page_swap_epoch());
            epoch.digests.refresh_cached_with_peer(
                &self.cached,
                &self.peer_block_cache,
                page_tokens,
            );

            for res in &reserved_incoming {
                let meta = sealed_by_lane
                    .get(&res.mv.lane_id)
                    .copied()
                    .with_context(|| {
                        format!(
                            "rank {my_rank} missing Stage 1 sealed meta for incoming lane {}",
                            res.mv.lane_id
                        )
                    })?;

                // Build O(1) resident digest -> phys_page map on dst_rank from
                // the post-Stage-1b refreshed cache, live peer_block_cache, and
                // immutable completed whole VRAM blocks held by active decode
                // lanes, excluding any incoming destination lease pages.
                let dst_resident_pages = self.resolve_wide_rebalance_dst_resident_pages(
                    &mut epoch.digests,
                    lives,
                    &meta.whole_block_digests,
                    &dst_leased_pages,
                    false,
                );

                let page_plan = plan_digest_deduped_lane_pages(
                    meta.lane_id,
                    meta.src_rank,
                    my_rank,
                    &meta.src_page_ids,
                    &meta.whole_block_digests,
                    &res.dst_pages,
                    &dst_resident_pages,
                    DigestDedupMode::LocalD2dIntoLease,
                )?;

                // Pass `penalties_active: false` into pre-restore P2P copy and
                // copy active histograms POST-restore so `restore*` can never
                // zero out live mid-reply penalty token counts!
                transfers.push(ResolvedMigrationTransfer {
                    lane_id: meta.lane_id,
                    src_rank: meta.src_rank,
                    src_slot: meta.src_slot,
                    dst_rank: my_rank,
                    dst_slot: res.dst_slot,
                    src_tx_snap_row: meta.src_tx_snap_row,
                    dst_tx_snap_row: res.dst_tx_snap_row,
                    penalties_active: false,
                    page_plan,
                });
                if meta.penalties_active {
                    post_restore_hists.push((meta.src_rank, meta.src_slot, res.dst_slot));
                }

                let dst_slot_i64 = res.dst_slot as i64;
                let dst_state_slot = self.live_state_slot(dst_slot_i64);
                let cur_gen = self.generations.get(&dst_slot_i64).copied().unwrap_or(0);
                let restored_gen = epoch.dual_mode.alloc_slot_epoch(dst_slot_i64, cur_gen);
                self.record_slot_epoch(dst_slot_i64, restored_gen);
                prepared_restored_gens.insert(meta.lane_id, restored_gen);
                if meta.arm_width_one_mask {
                    prepared_arm_w1.push((dst_slot_i64, restored_gen));
                }
                let pages_i32: Vec<i32> = res.dst_pages.iter().map(|&p| p as i32).collect();
                restore_ops.push(RankLocalStateOp::Restore {
                    slot: dst_slot_i64,
                    state_slot: dst_state_slot,
                    prefix_slot: res.dst_tx_snap_row as i64,
                    generation: restored_gen,
                    consumed: meta.consumed_tokens,
                    pages: pages_i32,
                    prompt: None,
                    sampling: meta.sampling.clone(),
                    budget: meta.remaining_budget,
                    grammar_mask: meta.grammar_mask.clone(),
                    eos_count: meta.eos_count,
                });
                let tok = meta.pending_token.with_context(|| {
                    format!(
                        "rank {my_rank} missing authoritative pending_token for incoming lane {}",
                        meta.lane_id
                    )
                })?;
                pending_seeds.push((dst_slot_i64, tok));
            }

            // 2a. Execute coalesced local D2D + remote PCIe P2P KV + state row copies.
            if self.s.session.is_some() {
                let backend = CudaPeerBackend::new(my_rank, &self.s.cuda);
                let report =
                    execute_wide_rebalance_p2p(my_rank, &transfers, memory, self.stream, &backend)?;
                rb.record_transfer_bytes(
                    report.p2p_bytes,
                    report.local_d2d_bytes,
                    report.dedup_saved_p2p_bytes,
                    report.histogram_elided_bytes,
                );
            }

            // 2b. Execute pipelined `restore*` + `request_pending_token` H2D seeds.
            self.execute_rank_local_state_burst_with_pending_seeds(
                epoch,
                &restore_ops,
                &pending_seeds,
            )?;

            // 2c. Post-restore live histogram P2P copy ONLY for active-penalty lanes.
            if self.s.session.is_some() && !post_restore_hists.is_empty() {
                let backend = CudaPeerBackend::new(my_rank, &self.s.cuda);
                let mut hist_copied = 0usize;
                for &(src_rank, src_slot, dst_slot) in &post_restore_hists {
                    if let Some((src_va, src_ctx, bytes)) =
                        memory.histogram_row_va(src_rank, src_slot)?
                    {
                        let (dst_va, dst_ctx, _) = memory
                            .histogram_row_va(my_rank, dst_slot)?
                            .expect("validated PeerMemoryTable histogram_pool");
                        backend.copy_peer_async(
                            my_rank,
                            self.stream,
                            dst_va,
                            dst_ctx,
                            src_va,
                            src_ctx,
                            bytes,
                        )?;
                        hist_copied = hist_copied.saturating_add(bytes);
                    }
                }
                if hist_copied > 0 {
                    backend.stream_sync(my_rank, self.stream)?;
                    self.note_overflow_stream_synced();
                    rb.record_transfer_bytes(hist_copied, 0, 0, 0);
                }
            }
            Ok(())
        })() {
            Ok(()) => true,
            Err(err) => {
                serve_err!(
                    "[ rebal ] rank {my_rank} wide step={} Stage 2 abort \
                     (reason={}, incoming={}): {err:#}",
                    plan.step,
                    WIDE_REBALANCE_REASON_LABELS[plan.reason.index()],
                    reserved_incoming.len(),
                );
                // Drain any partially queued async P2P/D2D copies on this rank
                // BEFORE Barrier 2 releases source transfer snapshot rows.
                if self.s.session.is_some() {
                    let _ = self.sync_serving_stream();
                }
                false
            }
        };

        // --- Barrier 2: all-or-nothing GPU commit gate (before ANY Live mutation!) ---
        let stage2_all_ok = match rb.exchange_stage2(my_rank, stage2_ok, &aborted) {
            Ok(all_ok) => all_ok,
            Err(err) => {
                if !reserved_incoming.is_empty() {
                    self.wave_resident.invalidate();
                }
                for res in reserved_incoming.drain(..) {
                    if let Some(lease) = res.dst_lease {
                        self.release_leased_pages(lease);
                    }
                }
                self.release_wide_rebalance_transfer_rows(
                    &reserved_tx_rows,
                    borrowed_overflow_scratch.take(),
                );
                return Err(err);
            }
        };
        if !stage2_all_ok {
            rb.record_abort_cooldown(my_rank, self.generation, plan.step);
            if !reserved_incoming.is_empty() {
                self.wave_resident.invalidate();
            }
            for res in reserved_incoming.drain(..) {
                if let Some(lease) = res.dst_lease {
                    self.release_leased_pages(lease);
                }
            }
            self.release_wide_rebalance_transfer_rows(
                &reserved_tx_rows,
                borrowed_overflow_scratch.take(),
            );
            return Ok(0);
        }

        // --- Stage 3: infallible in-process Live mailbox handoff ---
        for mv in &outgoing {
            if let Some(pos) = lives
                .iter()
                .position(|l| !l.done && dual_mode_lane_id(my_rank, l.lane_uid) == mv.lane_id)
            {
                let mut lane = lives.swap_remove(pos);
                self.abandon_lane_prefix(&mut lane);
                self.release_lane_pages(&mut lane);
                lane.pool_lease = None;
                lane.pages.clear();
                lane.sink.record_rank_migration(world, my_rank, mv.dst_rank);
                rb.record_lane_migrated(lane.lane_uid, self.generation, plan.step);
                rb.deposit_lane(mv.dst_rank, mv.lane_id, lane)?;
            }
        }

        if let Err(err) = rb.barrier_stage3(my_rank, &aborted) {
            for res in reserved_incoming.drain(..) {
                if let Some(lease) = res.dst_lease {
                    self.release_leased_pages(lease);
                }
            }
            self.release_wide_rebalance_transfer_rows(
                &reserved_tx_rows,
                borrowed_overflow_scratch.take(),
            );
            return Err(err);
        }

        let mut incoming_map: BTreeMap<u64, Live> =
            rb.take_incoming_lanes(my_rank).into_iter().collect();
        for res in reserved_incoming {
            let Some(mut lane) = incoming_map.remove(&res.mv.lane_id) else {
                continue;
            };
            let dst_slot_i64 = res.dst_slot as i64;
            let dst_state_slot = self.live_state_slot(dst_slot_i64);
            let old_slot = lane.slot;
            let old_gen = lane.resume.generation;
            let restored_gen = prepared_restored_gens
                .get(&res.mv.lane_id)
                .copied()
                .unwrap_or_else(|| {
                    let cur_gen = self.generations.get(&dst_slot_i64).copied().unwrap_or(0);
                    epoch
                        .dual_mode
                        .alloc_slot_epoch(dst_slot_i64, cur_gen.max(old_gen))
                });

            if let Some(mask) = lane.packed_mask_mut() {
                let _ =
                    mask.move_slot_with_generation(old_slot, old_gen, dst_slot_i64, restored_gen);
            }
            lane.slot = dst_slot_i64;
            lane.state_slot = dst_state_slot;
            lane.sink.set_slot(dst_slot_i64);
            lane.resume.generation = restored_gen;
            lane.resume.prefix_slot = -1;
            lane.resume.snapshot_slot = -1;
            self.adopt_migrated_lane_telemetry(&mut lane);
            lane.cache_boundary = 0;
            lane.published_prefix_pages = 0;
            lane.prefix_tag = 0;
            lane.early_prefix_slot = None;
            lane.prefix_ticket = None;
            lane.shared_head_pioneer = None;
            lane.hit_refused = false;

            let remaining_budget = lane_remaining_budget(&lane);
            if let Some(sidecar) = lane.mtp.as_mut() {
                rebase_sidecar_after_restore(sidecar, remaining_budget as usize, restored_gen);
            }
            // Non-MTP dense lanes keep cumulative `lane.generated` unchanged
            // across restore, so `lane.eos.min_tokens` stays cumulative too
            // (avoiding double-subtraction in `lane_device_eos_count` or across
            // repeated migrations).
            lane.pages = res.dst_pages.into_iter().map(|p| p as i32).collect();
            lane.pool_lease = res.dst_lease;
            lives.push(lane);
        }

        self.note_dual_mode_width_one_armed(&prepared_arm_w1);
        // Invalidate `wave_resident` once on the rare rebalance boundary so
        // `page_tables` and `sampling_grammar_mask` stay 100% coherent on GPU.
        self.wave_resident.invalidate();
        self.release_wide_rebalance_transfer_rows(
            &reserved_tx_rows,
            borrowed_overflow_scratch.take(),
        );
        self.sync_submission_past_live_lanes(lives);
        rb.record_commit(
            my_rank,
            self.generation,
            plan.step,
            plan.reason,
            plan.moves.len(),
        );
        if my_rank == 0 {
            let st = rb.stats();
            serve_err!(
                "[ rebal ] wide step={} reason={:?} moved={} post_lanes={:?} \
                 checks={} plans={} migrations={} aborts={} p2p_mib={:.2} \
                 local_d2d_mib={:.2} dedup_saved_mib={:.2} hist_elided_mib={:.2}",
                plan.step,
                plan.reason,
                plan.moves.len(),
                plan.post_rank_lanes,
                st.checks_total,
                st.plans_total,
                st.migrations_total,
                st.aborts_total,
                st.p2p_bytes_total as f64 / (1024.0 * 1024.0),
                st.local_d2d_bytes_total as f64 / (1024.0 * 1024.0),
                st.dedup_saved_p2p_bytes_total as f64 / (1024.0 * 1024.0),
                st.histogram_elided_bytes_total as f64 / (1024.0 * 1024.0),
            );
        }
        Ok(plan.moves.len())
    }

    /// Transfer active-request and phase-lane gauges from `src_rank` onto this
    /// rank (`dst_rank`), and preserve the source rank's reused prefix token
    /// count in `hydrated_cached_tokens` before clearing the src-local
    /// `resume.prefix_len` residency marker (`c134697`).
    pub(super) fn adopt_migrated_lane_telemetry(&self, lane: &mut Live) {
        if let Some(active) = lane.active.as_mut() {
            active.transfer_to(&self.metrics);
        }
        lane.per_request.hydrated_cached_tokens = lane
            .per_request
            .hydrated_cached_tokens
            .max(lane.resume.prefix_len);
        lane.resume.prefix_len = 0;
    }

    /// Physical KV pages required on `dst_rank` for a migrated live lane so it
    /// enters the immediately following Wide decode step (which runs BEFORE the
    /// next `settle_and_grow_dp_ep_lanes` pass) with its speculative/dense
    /// lookahead page already leased and present in `page_tables[dst_slot]`.
    pub(super) fn wide_rebalance_dst_pages_needed(
        &self,
        lane: &Live,
        consumed_tokens: usize,
        page_tokens: usize,
    ) -> usize {
        let pt = page_tokens.max(1);
        let populated_pages = consumed_tokens.div_ceil(pt).max(1);
        let lookahead = if lane.mtp.is_some() {
            // SA-extended split verify graphs keep `mtp_policy.draft_tokens = 5`
            // (proposal width 6) while extending verification width up to 16 via
            // suffix-automaton tail drafts. Fund the full catalog `max_width()`
            // so a migrated lane never clips SA extensions or faults on
            // `paged_batch` lookahead validation.
            let catalog_width = self
                .mtp_catalog
                .as_ref()
                .map_or(0, crate::mtp_serve::SpeculativeCatalog::max_width);
            self.mtp_policy
                .draft_tokens
                .saturating_add(1)
                .max(catalog_width)
                .max(1)
        } else {
            1
        };
        let lookahead_pages = consumed_tokens
            .saturating_add(lookahead)
            .div_ceil(pt)
            .max(1);
        self.lane_pages_needed(lane)
            .max(lookahead_pages)
            .max(populated_pages)
    }

    /// Stage 1b destination KV lease reservation + stream-ordered hygiene clear.
    ///
    /// Clears any dirty reclaimed pages on `self.stream` strictly BEFORE Stage 2
    /// D2D/P2P copies write onto `self.stream`, and fails closed if `clear_list`
    /// remains non-empty so `stage_batch` (`KvHygiene::ReuseAsync`) can never
    /// `cuMemsetD8Async` over freshly migrated KV pages on the next decode step.
    pub(in crate::serve) fn reserve_wide_rebalance_dst_lease(
        &mut self,
        dst_slot: usize,
        total_pages: usize,
        lane_id: u64,
    ) -> Result<(Option<ember_core::PageLease>, Vec<u32>)> {
        let my_rank = self.rank;
        if let Some(pool) = self.kv_pool.as_ref().cloned() {
            // BAR1 P2P destinations must reside in physical VRAM
            // (`pid < vram_page_limit`), never Two-Tier Host-NUMA VMM pages.
            let is_vmm = pool.has_host_vmm_tier();
            let free_now = || {
                if is_vmm {
                    pool.tier_stats().vram_free
                } else {
                    pool.free_pages()
                }
            };
            // Never probe with a doomed `lease`/`lease_in_tier`: a refused lease
            // increments `PagePoolStats::refusals` (`ember_kv_pool_exhausted_total`)
            // even when warm caches have plenty of reclaimable pages
            // (`serve/kv_boot.rs:773`). Check headroom and reclaim BEFORE leasing.
            if free_now() < total_pages {
                // Fail closed before evicting any warm VRAM or Host-VMM
                // prefix if total reclaimable physical VRAM still cannot
                // satisfy `total_pages`.
                if self.wide_vram_headroom_pages(&pool, None) < total_pages {
                    anyhow::bail!(
                        "rank {my_rank} VRAM KV pool declined {total_pages} pages for incoming lane {lane_id} (reclaimable VRAM headroom insufficient)"
                    );
                }
                // Reclaim unpinned follower peer blocks first, then idle
                // `SessionCache` prefixes on demand so a warm prefix cache does
                // not abort Stage 1b live migrations. Stage 2 refreshes
                // `epoch.digests` after Stage 1b before any local D2D dedup.
                // On Two-Tier VMM pools, peer-cache eviction filters strictly
                // to VRAM and prefix reclaim demotes idle VRAM to L2 Host-VMM
                // first (evicting cold L2 only if Host-VMM is saturated).
                if is_vmm {
                    let ts = pool.tier_stats();
                    let missing = total_pages.saturating_sub(ts.vram_free).max(1);
                    let _ = self
                        .peer_block_cache
                        .evict_unpinned_vram(missing, ts.vram_capacity as u64);
                } else {
                    let missing = total_pages.saturating_sub(pool.free_pages()).max(1);
                    let _ = self.peer_block_cache.evict_unpinned(missing);
                }
                if free_now() < total_pages {
                    if is_vmm {
                        let _ = self.reclaim_idle_vram_prefixes_until(total_pages);
                    } else {
                        let _ = self.evict_idle_prefixes_until(total_pages);
                    }
                }
                let avail = free_now();
                if avail < total_pages {
                    anyhow::bail!(
                        "rank {my_rank} VRAM KV pool lacks {total_pages} free pages for incoming lane {lane_id} after reclamation (available={avail})"
                    );
                }
            }
            let mut lease = if is_vmm {
                pool.lease_in_tier(ember_core::PageTier::Vram, total_pages)
            } else {
                pool.lease(total_pages)
            }
            .with_context(|| {
                format!(
                    "rank {my_rank} VRAM KV pool declined {total_pages} pages for incoming lane {lane_id}"
                )
            })?;
            self.clear_lease_pages(&mut lease);
            if self.hygiene.clears_on_reuse()
                && !self.kv_planes.is_empty()
                && !lease.clear_list().is_empty()
            {
                anyhow::bail!(
                    "rank {my_rank} failed to clear reused KV lease for incoming lane {lane_id}"
                );
            }
            let pages: Vec<u32> = lease
                .pages()
                .iter()
                .map(|&p| u32::try_from(p).context("KV page ID overflows u32"))
                .collect::<Result<Vec<_>>>()?;
            Ok((Some(lease), pages))
        } else {
            anyhow::bail!(
                "rank {my_rank} cannot reserve live Wide rebalance KV pages for incoming lane \
                 {lane_id} (dst_slot={dst_slot}) without a paged PagePool"
            );
        }
    }

    /// Visit `(digest, phys_vram_page_id)` for every immutable completed whole
    /// KV block currently held in physical VRAM by an active text-only live
    /// decode lane on this rank.
    ///
    /// Safe for both Phase-1 `resident_digests` accounting and Stage-2 local
    /// GDDR7 D2D dedup because:
    /// - active decode lanes have finished prefill and sit quiescent through
    ///   Stage 2 (outgoing lanes do not release their `PageLease` until Stage 3
    ///   after Barrier 2);
    /// - only content-hashed whole blocks `0..min(consumed/pt, (ids+out)/pt)`
    ///   with `pid < vram_limit` (never Host-NUMA VMM, never synthetic fallback
    ///   digests, never multimodal KV pages, never `exclude_pages`) are visited.
    fn for_each_live_lane_vram_block(
        &self,
        digests: &mut crate::dual_mode::digest_cache::DualModeDigestCache,
        lives: &[Live],
        page_tokens: usize,
        vram_limit: Option<u32>,
        exclude_pages: Option<&BTreeSet<u32>>,
        mut visit: impl FnMut(BlockDigest, u32) -> bool,
    ) {
        let pt = page_tokens.max(1);
        let my_rank = self.rank;
        let require_lease = self.kv_pool.is_some();
        for lane in lives {
            if lane.done
                || lane.gone
                || lane.failure.is_some()
                || lane.prefill.is_some()
                || lane.mtp_prefill.is_some()
                || lane.host_return_pending()
                || lane.had_images
                || !lane.images.is_empty()
                || !lane.media.is_empty()
                || lane.vision_feature_lease.is_some()
            {
                continue;
            }
            if require_lease && lane.pool_lease.is_none() {
                continue;
            }
            let consumed_tokens = lane_consumed_tokens(lane);
            let avail_blocks = lane.ids.len().saturating_add(lane.out.len()) / pt;
            let usable_blocks = (consumed_tokens / pt)
                .min(avail_blocks)
                .min(lane.pages.len());
            if usable_blocks == 0 {
                continue;
            }
            let lane_id = dual_mode_lane_id(my_rank, lane.lane_uid);
            let block_digests = digests.lane_block_digests_seeded_with_salt(
                lane_id,
                &lane.ids,
                &lane.out,
                usable_blocks,
                pt,
                &self.cached,
                lane.resume.prefix_slot,
                lane.cache_salt,
            );
            for (b, &digest) in block_digests.iter().take(usable_blocks).enumerate() {
                let Ok(pid) = u32::try_from(lane.pages[b]) else {
                    continue;
                };
                if vram_limit.is_some_and(|limit| pid >= limit) {
                    continue;
                }
                if exclude_pages.is_some_and(|ex| ex.contains(&pid)) {
                    continue;
                }
                if !visit(digest, pid) {
                    return;
                }
            }
        }
    }

    /// Resolve `BlockDigest -> phys_page` on the destination rank for Stage 2
    /// local D2D dedup. When `refresh` is true, refreshes `epoch.digests` from
    /// live `self.cached` and `self.peer_block_cache` first so checkpoints
    /// evicted during Stage 1b are never returned; falls back to immutable
    /// completed whole VRAM blocks on active live decode lanes (`lives`) for
    /// any remaining digests, and filters out any page ID inside
    /// `dst_leased_pages` or Host-NUMA VMM (`>= vram_limit`).
    pub(super) fn resolve_wide_rebalance_dst_resident_pages(
        &self,
        digests: &mut crate::dual_mode::digest_cache::DualModeDigestCache,
        lives: &[Live],
        whole_block_digests: &[BlockDigest],
        dst_leased_pages: &BTreeSet<u32>,
        refresh: bool,
    ) -> BTreeMap<BlockDigest, u32> {
        let vram_limit = self.vmm_vram_page_limit();
        let page_tokens = self.page_tokens.max(1);
        if refresh {
            digests.sync_vmm_tier_state(vram_limit, self.vmm_page_swap_epoch());
            digests.refresh_cached_with_peer(&self.cached, &self.peer_block_cache, page_tokens);
        }
        let is_vram_usable =
            |p: &u32| !dst_leased_pages.contains(p) && vram_limit.is_none_or(|limit| *p < limit);
        let mut dst_resident_pages = BTreeMap::new();
        let mut unresolved = BTreeSet::new();
        for &d in whole_block_digests {
            if dst_resident_pages.contains_key(&d) {
                continue;
            }
            let pid = digests
                .lookup_cached_block_page(d)
                .filter(is_vram_usable)
                .or_else(|| self.peer_block_cache.lookup_page(d).filter(is_vram_usable));
            if let Some(pid) = pid {
                dst_resident_pages.insert(d, pid);
            } else {
                unresolved.insert(d);
            }
        }
        if !unresolved.is_empty() && !lives.is_empty() {
            self.for_each_live_lane_vram_block(
                digests,
                lives,
                page_tokens,
                vram_limit,
                Some(dst_leased_pages),
                |digest, pid| {
                    if unresolved.remove(&digest) {
                        dst_resident_pages.insert(digest, pid);
                    }
                    !unresolved.is_empty()
                },
            );
        }
        dst_resident_pages
    }
}

/// Remaining uncached EP-collective prefill tokens on `lane` across pending
/// `reports[next..]`.
///
/// Reflects actual remaining prefill chunks as `state.next` advances (so a 60k
/// prompt on its final 512-token chunk no longer reports 60k queued prefill
/// tokens) while capping against `lane.ids.len() - lane.resume.prefix_len` so
/// resumed prefix tokens are never double-counted.
#[inline]
fn lane_remaining_prefill_tokens(lane: &Live) -> usize {
    let initial_uncached = lane.ids.len().saturating_sub(lane.resume.prefix_len);
    let reports_and_next = lane
        .mtp_prefill
        .as_ref()
        .map(|s| (s.reports.as_slice(), s.next))
        .or_else(|| {
            lane.prefill
                .as_ref()
                .map(|s| (s.reports.as_slice(), s.next))
        });
    let Some((reports, next)) = reports_and_next else {
        return initial_uncached;
    };
    if reports.is_empty() {
        return initial_uncached;
    }
    let clamped_next = next.min(reports.len());
    let mut saw_collective_in_ladder = false;
    let mut remaining_collective = 0usize;
    let mut remaining_any = 0usize;
    for (idx, r) in reports.iter().enumerate() {
        let is_coll = crate::serve::dp_ep_wave::is_ep_collective_graph(&r.graph);
        if is_coll {
            saw_collective_in_ladder = true;
        }
        if idx >= clamped_next {
            let start = r.prompt_start.max(lane.resume.prefix_len);
            let span = r.prompt_end.saturating_sub(start);
            remaining_any = remaining_any.saturating_add(span);
            if is_coll {
                remaining_collective = remaining_collective.saturating_add(span);
            }
        }
    }
    let remaining = if saw_collective_in_ladder {
        remaining_collective
    } else {
        remaining_any
    };
    remaining.min(initial_uncached)
}

/// Physical request slots currently held by any lane in `lives` (including
/// `done` lanes still awaiting host return or finish sweep), matching
/// `serve::pages::free_slot_for_lanes`.
fn occupied_request_slots(lives: &[Live], max_batch: usize) -> BTreeSet<usize> {
    lives
        .iter()
        .filter_map(|l| usize::try_from(l.slot).ok().filter(|&s| s < max_batch))
        .collect()
}

#[inline]
fn lane_authoritative_pending_token(lane: &Live) -> Option<u32> {
    if let Some(sidecar) = lane.mtp.as_ref() {
        sidecar.lane.pending
    } else {
        u32::try_from(lane.pending).ok()
    }
}

#[inline]
fn lane_consumed_tokens(lane: &Live) -> usize {
    // Match `dual_mode_step.rs`: MTP lanes admit with `consumed = prompt_tokens`
    // and `generated = 1`, advancing both by `emitted` each round, so
    // `sidecar.lane.consumed == ids.len() + generated - 1` (`rev 9284` BLOCKER 1).
    lane.mtp
        .as_ref()
        .map_or_else(
            || lane.ids.len().saturating_add(lane.generated),
            |s| s.lane.consumed,
        )
        .max(1)
}

#[cfg(test)]
#[path = "wide_rebalance_tests.rs"]
mod tests;
