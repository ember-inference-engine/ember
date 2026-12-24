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
        if memory.world_size() < 2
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
            None => (usize::MAX / 4, usize::MAX / 4),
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
            || self.cached.iter().any(|entry| entry.slot == row)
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
        if self.kv_pool.is_some() && lane.pool_lease.is_none() {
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
                    if self.kv_pool.is_none() {
                        while src_page_ids.len() < populated_pages {
                            src_page_ids.push(src_page_ids.len() as u32);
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
                    self.s.cuda.stream_sync(self.stream)?;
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
                    let _ = self.s.cuda.stream_sync(self.stream);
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
            let base = (dst_slot * 64) as u32;
            let pages = (0..total_pages as u32).map(|k| base + k).collect();
            Ok((None, pages))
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
mod tests {
    use super::*;
    use std::io::Read;
    use std::net::{TcpListener, TcpStream};

    use crate::dp_ep_router::DpRankAssigner;
    use crate::dual_mode::rebalance::WideRebalanceReason;
    use crate::dual_mode::transfer::test_vram::MockVramPeerBackend;
    use crate::dual_mode::transfer::{PeerRankMemory, PeerRowPool};
    use crate::dual_mode::DEFAULT_PAGE_TOKENS;
    use crate::serve::tests::test_live;
    use crate::session::KvPlane;

    fn test_digest(seed: u64) -> BlockDigest {
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&seed.to_le_bytes());
        out[8..].copy_from_slice(&(seed ^ 0x55AA_33CC_9911_77EE).to_le_bytes());
        out
    }

    fn loopback_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let client = TcpStream::connect(addr).expect("connect loopback");
        let (server, _) = listener.accept().expect("accept loopback");
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("client timeout");
        (server, client)
    }

    fn make_4rank_memory() -> PeerMemoryTable {
        let ranks = (0..4)
            .map(|r| {
                let base = ((r + 1) as u64) << 40;
                let kv_planes = (0..8u64)
                    .map(|p| KvPlane {
                        va: base + (p + 1) * 0x0100_0000,
                        page_bytes: 256,
                        pages: 64,
                        ..Default::default()
                    })
                    .collect();
                PeerRankMemory {
                    rank: r,
                    context: (r + 1) as u64,
                    kv_planes,
                    state_pool: PeerRowPool {
                        base_va: base + 0x2000_0000,
                        row_stride: 2048,
                        rows: 32,
                    },
                    state_block_rows: 1,
                    histogram_pool: Some(PeerRowPool {
                        base_va: base + 0x3000_0000,
                        row_stride: 512,
                        rows: 16,
                    }),
                }
            })
            .collect();
        PeerMemoryTable::new(ranks).expect("4-rank PeerMemoryTable")
    }

    fn dp4_contract() -> ember_core::ParallelismContract {
        ember_core::ParallelismContract::dp_ep(
            4,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .expect("dp4 contract")
    }

    #[test]
    fn dp_rank_assigner_migration_accounting_is_exact_under_both_drop_orderings() {
        // Case A: normal completion (MigratedRankGuard drops, then DpLaneLease drops).
        let mut router = DpRankAssigner::new(4, 16, 1000, 2, 64);
        let r0 = router.assign(Some(10), 4).expect("assign rank 0");
        assert_eq!(r0, 0);
        assert_eq!(router.active_lanes(0), 1);
        router.transfer_migrated_lane(0, 2, true);
        assert_eq!(router.active_lanes(0), 0);
        assert_eq!(router.active_lanes(2), 1);
        // Second hop 2 -> 3.
        router.transfer_migrated_lane(2, 3, false);
        assert_eq!(router.active_lanes(2), 0);
        assert_eq!(router.active_lanes(3), 1);
        // Guard drops first (3 -> origin 0), then DpLaneLease drops on origin 0.
        router.revert_migrated_lane(3, 0);
        assert_eq!(router.active_lanes(3), 0);
        assert_eq!(router.active_lanes(0), 1);
        router.release_with_hash(0, Some(10));
        assert_eq!(
            (0..4).map(|r| router.active_lanes(r)).collect::<Vec<_>>(),
            vec![0, 0, 0, 0]
        );

        // Case B: early client disconnect (DpLaneLease drops FIRST while lane still on rank 2,
        // a brand-new lane arrives on rank 0, THEN MigratedRankGuard drops!).
        let mut router2 = DpRankAssigner::new(4, 16, 1000, 2, 64);
        assert_eq!(router2.assign(Some(20), 4), Some(0));
        router2.transfer_migrated_lane(0, 2, true);
        assert_eq!(router2.active_lanes(0), 0);
        assert_eq!(router2.active_lanes(2), 1);
        // Client disconnects early: DpLaneLease(origin=0) drops while rank 0 has 0 active lanes!
        router2.release_with_hash(0, Some(20));
        assert_eq!(router2.active_lanes(0), 0);
        assert_eq!(router2.active_lanes(2), 1);
        // New Lane C with warm affinity on rank 0 arrives while Lane A is still finishing on rank 2.
        assert_eq!(router2.assign(Some(20), 4), Some(0));
        assert_eq!(router2.active_lanes(0), 1);
        assert_eq!(router2.active_lanes(2), 1);
        // MigratedRankGuard(Lane A, 2 -> 0) drops: consumes pending origin release, leaves Lane C intact!
        router2.revert_migrated_lane(2, 0);
        assert_eq!(router2.active_lanes(2), 0);
        assert_eq!(router2.active_lanes(0), 1);
        // Lane C completes cleanly.
        router2.release_with_hash(0, Some(20));
        assert_eq!(
            (0..4).map(|r| router2.active_lanes(r)).collect::<Vec<_>>(),
            vec![0, 0, 0, 0]
        );
    }

    #[test]
    fn four_thread_in_process_live_migration_transfers_tcp_sink_and_vram_bit_exact() {
        let world = RankWorld::new(vec![0, 1, 2, 3]).expect("rank world");
        world
            .install_parallelism(dp4_contract())
            .expect("install dp4");
        world.init_dp_ep_router(64, 4096);
        let memory = Arc::new(make_4rank_memory());
        let backend = Arc::new(MockVramPeerBackend::from_memory(&memory));

        // Admit a lane on Rank 0 via the real router so MigratedRankGuard exercises live accounting.
        let lease = world
            .dp_ep_assign_lane(Some(42), 8)
            .expect("admit lane on rank 0");
        assert_eq!(lease.rank(), 0);

        // Seed 4 whole KV blocks (2 shared preamble already on Rank 1 + 2 private on Rank 0)
        // and sealed state row 20 on Rank 0 in MockVramPeerBackend.
        let digests: Vec<BlockDigest> = (0..4).map(|b| test_digest(100 + b)).collect();
        let src_pages = [4u32, 5, 6, 7];
        let dst_pages = [30u32, 31, 32, 33];
        for plane in 0..memory.plane_count() {
            for (b, &src_page) in src_pages.iter().enumerate() {
                let pat: Vec<u8> = (0..256)
                    .map(|i| ((b * 41 + plane * 17 + i) & 0xFF) as u8)
                    .collect();
                let (sva, sctx, _) = memory.kv_run_va(0, plane, src_page, 1).unwrap();
                backend.write_bytes(sctx, sva, &pat);
                if b < 2 {
                    let (rva, rctx, _) = memory.kv_run_va(1, plane, 12 + b as u32, 1).unwrap();
                    backend.write_bytes(rctx, rva, &pat);
                }
            }
        }
        let state_pat: Vec<u8> = (0..2048).map(|i| ((i * 19 + 5) & 0xFF) as u8).collect();
        let (s_st_va, s_st_ctx, _) = memory.state_row_va(0, 20).unwrap();
        backend.write_bytes(s_st_ctx, s_st_va, &state_pat);

        // Create a real loopback TCP socket carried inside `Live::sink` (created
        // on Rank 0's thread, migrated to Rank 1's thread with zero reconnect).
        let (server_sock, mut client_sock) = loopback_pair();
        let lane_uid = 777u64;
        let lane_id = dual_mode_lane_id(0, lane_uid);

        let rb = Arc::clone(world.wide_rebalance());
        let policy = WideRebalancePolicy::default();
        let buckets = vec![1, 2, 4, 8, 16, 32, 64];

        let mut sock0_opt = Some(server_sock);
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for rank in 0..4usize {
                let world = Arc::clone(&world);
                let rb = Arc::clone(&rb);
                let memory = Arc::clone(&memory);
                let backend = Arc::clone(&backend);
                let digests = digests.clone();
                let buckets = buckets.clone();
                let my_sock = if rank == 0 { sock0_opt.take() } else { None };
                handles.push(s.spawn(move || {
                    let my_live = my_sock.map(|sock| {
                        let mut live0 = test_live(crate::serve::NetConn::new(sock));
                        live0.lane_uid = lane_uid;
                        live0.slot = 0;
                        live0.state_slot = 1;
                        live0.sink.set_slot(0);
                        // Pre-migration SSE chunk from Rank 0 via the real LaneSink choke point.
                        live0.sink.begin_sse().expect("begin sse");
                        live0
                            .sink
                            .send(
                                crate::serve::lane_sink::LaneReplyRoute::ChatDelta,
                                b"data: from-rank-0\n\n".as_slice(),
                            )
                            .expect("rank 0 pre-migration write");
                        live0
                    });
                    let aborted = || world.abort_reason().is_some();
                    let snap = if rank == 0 {
                        WideRankLoadSnapshot {
                            rank: 0,
                            active_decode_lanes: 17, // Skewed into B=32!
                            queued_prefill_tokens: 0,
                            free_kv_pages: 4000,
                            total_kv_pages: 8000,
                            free_request_slots: 47,
                            request_slot_capacity: 64,
                            available_tx_rows: 8,
                            resident_digests: Arc::new(digests[..2].iter().copied().collect()),
                            candidates: vec![MigrationCandidate {
                                lane_id,
                                src_slot: 0,
                                consumed_tokens: 4 * DEFAULT_PAGE_TOKENS + 12,
                                remaining_budget: 64,
                                penalties_active: false,
                                last_migrated_step: None,
                                whole_block_digests: digests.clone(),
                                total_pages: 5,
                            }],
                        }
                    } else {
                        WideRankLoadSnapshot {
                            rank,
                            active_decode_lanes: 10,
                            queued_prefill_tokens: 0,
                            free_kv_pages: 5000,
                            total_kv_pages: 8000,
                            free_request_slots: 54,
                            request_slot_capacity: 64,
                            available_tx_rows: 8,
                            resident_digests: Arc::new(digests[..2].iter().copied().collect()),
                            candidates: Vec::new(),
                        }
                    };
                    let plan = rb
                        .exchange_and_plan(rank, snap, &buckets, 1, 16, &policy, &aborted)
                        .expect("exchange_and_plan")
                        .expect("must emit BucketDrop 32 -> 16");
                    assert_eq!(
                        plan.reason,
                        WideRebalanceReason::BucketDrop {
                            bucket_before: 32,
                            bucket_after: 16
                        }
                    );
                    assert_eq!(plan.moves.len(), 1);
                    assert_eq!(plan.moves[0].src_rank, 0);
                    assert_eq!(plan.moves[0].dst_rank, 1);

                    // Barrier 1: Rank 0 publishes sealed row 20.
                    let sealed = if rank == 0 {
                        vec![SealedMigrationMeta {
                            lane_id,
                            src_rank: 0,
                            src_slot: 0,
                            src_tx_snap_row: 20,
                            consumed_tokens: 4 * DEFAULT_PAGE_TOKENS + 12,
                            remaining_budget: 64,
                            eos_count: 1,
                            pending_token: Some(123),
                            sampling: ember_core::stage::Sampling::default(),
                            grammar_mask: None,
                            arm_width_one_mask: false,
                            penalties_active: false,
                            src_page_ids: src_pages.to_vec(),
                            whole_block_digests: digests.clone(),
                        }]
                    } else {
                        Vec::new()
                    };
                    let s1 = rb
                        .exchange_stage1(
                            rank,
                            Stage1BarrierEntry {
                                ok: true,
                                sealed_outgoing: sealed,
                            },
                            &aborted,
                        )
                        .expect("stage1");
                    assert!(s1.iter().all(|e| e.ok));

                    // Stage 2: Rank 1 pulls deduped KV (2 local D2D + 2 remote P2P) + sealed state row!
                    if rank == 1 {
                        let meta = &s1[0].sealed_outgoing[0];
                        let mut dst_res = BTreeMap::new();
                        dst_res.insert(digests[0], 12);
                        dst_res.insert(digests[1], 13);
                        let page_plan = plan_digest_deduped_lane_pages(
                            meta.lane_id,
                            0,
                            1,
                            &meta.src_page_ids,
                            &meta.whole_block_digests,
                            &dst_pages,
                            &dst_res,
                            DigestDedupMode::LocalD2dIntoLease,
                        )
                        .expect("dedup plan");
                        let tx = ResolvedMigrationTransfer {
                            lane_id: meta.lane_id,
                            src_rank: 0,
                            src_slot: 0,
                            dst_rank: 1,
                            dst_slot: 4,
                            src_tx_snap_row: 20,
                            dst_tx_snap_row: 21,
                            penalties_active: false,
                            page_plan,
                        };
                        let rep =
                            execute_wide_rebalance_p2p(1, &[tx], &memory, 1, backend.as_ref())
                                .expect("p2p transfer");
                        assert_eq!(rep.lanes_transferred, 1);
                        assert_eq!(rep.dedup_saved_p2p_bytes, 2 * memory.total_page_bytes());
                        rb.record_transfer_bytes(
                            rep.p2p_bytes,
                            rep.local_d2d_bytes,
                            rep.dedup_saved_p2p_bytes,
                            rep.histogram_elided_bytes,
                        );
                    }
                    assert!(rb.exchange_stage2(rank, true, &aborted).expect("stage2"));

                    // Stage 3: atomic in-process Live + TCP LaneSink handoff!
                    if let Some(mut live) = my_live {
                        live.sink.record_rank_migration(&world, 0, 1);
                        rb.record_lane_migrated(live.lane_uid, 1, plan.step);
                        rb.deposit_lane(1, lane_id, live).expect("deposit");
                    }
                    rb.barrier_stage3(rank, &aborted).expect("stage3");
                    rb.record_commit(rank, 1, plan.step, plan.reason, plan.moves.len());

                    if rank == 1 {
                        let mut got = rb.take_incoming_lanes(1);
                        assert_eq!(got.len(), 1);
                        let (got_id, mut live1) = got.pop().unwrap();
                        assert_eq!(got_id, lane_id);
                        live1.slot = 4;
                        live1.sink.set_slot(4);
                        // While live1 is alive on Rank 1, router shows [0, 1, 0, 0]!
                        let snap = world.dp_ep_router_snapshot().expect("router snapshot");
                        assert_eq!(snap.active_lanes, vec![0, 1, 0, 0]);
                        // Post-migration SSE chunk directly from Rank 1 over the SAME TCP socket!
                        live1
                            .sink
                            .send(
                                crate::serve::lane_sink::LaneReplyRoute::ChatDelta,
                                b"data: from-rank-1-zero-reconnect\n\n".as_slice(),
                            )
                            .expect("rank 1 post-migration write");
                        // Dropping live1 reverts MigratedRankGuard and closes server side of socket.
                        drop(live1);
                    }
                }));
            }
            for h in handles {
                h.join().expect("rank thread");
            }
            drop(lease);
        });

        // Client receives HTTP SSE header + BOTH pre-migration (Rank 0) and
        // post-migration (Rank 1) chunks seamlessly over the single TCP stream!
        let mut received = Vec::new();
        client_sock
            .read_to_end(&mut received)
            .expect("client read seamless stream");
        let text = String::from_utf8(received).expect("utf8");
        assert!(
            text.ends_with("data: from-rank-0\n\ndata: from-rank-1-zero-reconnect\n\n"),
            "unexpected seamless stream payload: {text:?}"
        );

        // Verify bit-exact VRAM on Rank 1 across all 8 planes x 4 blocks + sealed state row.
        for plane in 0..memory.plane_count() {
            for b in 0..4usize {
                let (sva, sctx, len) = memory.kv_run_va(0, plane, src_pages[b], 1).unwrap();
                let (dva, dctx, _) = memory.kv_run_va(1, plane, dst_pages[b], 1).unwrap();
                assert_eq!(
                    backend.read_bytes(dctx, dva, len),
                    backend.read_bytes(sctx, sva, len),
                    "plane {plane} block {b} mismatch"
                );
            }
        }
        let (dst_st_va, dst_st_ctx, _) = memory.state_row_va(1, 21).unwrap();
        assert_eq!(backend.read_bytes(dst_st_ctx, dst_st_va, 2048), state_pat);

        // Verify router accounting returned cleanly to [0, 0, 0, 0] and stats recorded!
        let final_snap = world.dp_ep_router_snapshot().expect("router snapshot");
        assert_eq!(final_snap.active_lanes, vec![0, 0, 0, 0]);
        let stats = rb.stats();
        assert_eq!(stats.migrations_total, 1);
        assert_eq!(stats.aborts_total, 0);
        assert!(stats.p2p_bytes_total > 0);
        assert!(stats.dedup_saved_p2p_bytes_total > 0);
    }

    #[test]
    fn four_thread_stage2_abort_leaves_source_live_and_router_untouched() {
        let world = RankWorld::new(vec![0, 1, 2, 3]).expect("rank world");
        world
            .install_parallelism(dp4_contract())
            .expect("install dp4");
        world.init_dp_ep_router(64, 4096);
        let lease = world.dp_ep_assign_lane(Some(99), 8).expect("admit rank 0");
        let rb = Arc::clone(world.wide_rebalance());

        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for rank in 0..4usize {
                let world = Arc::clone(&world);
                let rb = Arc::clone(&rb);
                handles.push(s.spawn(move || {
                    let aborted = || world.abort_reason().is_some();
                    // Simulate Rank 1 failing Stage 2 (e.g., transient CUDA/restore refusal).
                    let ok = rank != 1;
                    let all_ok = rb.exchange_stage2(rank, ok, &aborted).expect("stage2");
                    assert!(
                        !all_ok,
                        "stage 2 must abort fleet-wide when any rank declines"
                    );
                }));
            }
            for h in handles {
                h.join().expect("rank thread");
            }
        });

        assert_eq!(rb.stats().aborts_total, 1);
        assert_eq!(rb.stats().migrations_total, 0);
        assert_eq!(
            world.dp_ep_router_snapshot().unwrap().active_lanes,
            vec![1, 0, 0, 0]
        );
        drop(lease);
        assert_eq!(
            world.dp_ep_router_snapshot().unwrap().active_lanes,
            vec![0, 0, 0, 0]
        );
    }

    #[test]
    fn dst_lease_reservation_clears_reused_pages_before_stage2_and_fails_closed_on_clear_error() {
        use std::rc::Rc;
        use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrd};

        struct RecordingAsyncClear {
            calls: AtomicUsize,
            fail: bool,
        }
        impl crate::session::KvClearDevice for RecordingAsyncClear {
            fn clear_bytes(&self, _va: u64, _len: usize) -> anyhow::Result<()> {
                anyhow::bail!("unexpected sync clear under ReuseAsync")
            }
            fn fence_stream(&self, _stream: u64) -> anyhow::Result<()> {
                anyhow::bail!("unexpected stream sync under ReuseAsync")
            }
            fn supports_async_clear(&self) -> bool {
                true
            }
            fn clear_bytes_on(&self, _stream: u64, _va: u64, _len: usize) -> anyhow::Result<()> {
                self.calls.fetch_add(1, AtomicOrd::Relaxed);
                if self.fail {
                    anyhow::bail!("injected async clear failure");
                }
                Ok(())
            }
        }

        let pool = ember_core::PagePool::with_hygiene(8, ember_core::KvHygiene::ReuseAsync);
        // Dirty pages 0..4 by leasing and dropping once.
        let seed = pool.lease(4).expect("seed lease");
        drop(seed);

        let planes = vec![crate::session::KvPlane {
            va: 0x1000_0000,
            page_bytes: 4096,
            pages: 8,
            ..Default::default()
        }];

        // 1. Healthy ReuseAsync clear: Stage 1b clears dirty pages before Stage 2
        //    P2P copies, leaving clear_list() empty so stage_batch does 0 wipes.
        let ok_dev = Rc::new(RecordingAsyncClear {
            calls: AtomicUsize::new(0),
            fail: false,
        });
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.hygiene = ember_core::KvHygiene::ReuseAsync;
        serving.kv_planes = planes.clone();
        serving.kv_pool = Some(pool.clone());
        serving.clear_probe = Some(ok_dev.clone());

        let (dst_lease, dst_pages) = serving
            .reserve_wide_rebalance_dst_lease(2, 4, 77)
            .expect("reuse-async dst reservation succeeds");
        let dst_lease = dst_lease.expect("pooled lease");
        assert_eq!(dst_pages.len(), 4);
        assert!(
            dst_lease.clear_list().is_empty(),
            "dst lease must be marked clean before Stage 2 P2P copies"
        );
        assert_eq!(serving.pages_cleared_on_reuse, 4);
        assert!(ok_dev.calls.load(AtomicOrd::Relaxed) >= 1);

        // Next stage_batch on the migrated lane must perform ZERO clears (no KV wipe!).
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("addr");
        let _client = std::net::TcpStream::connect(addr).expect("connect");
        let (server_sock, _) = listener.accept().expect("accept");
        let mut migrated = crate::serve::tests::test_live(crate::serve::NetConn::new(server_sock));
        migrated.slot = 2;
        migrated.pages = dst_pages.iter().map(|&p| p as i32).collect();
        migrated.pool_lease = Some(dst_lease);
        let calls_before = ok_dev.calls.load(AtomicOrd::Relaxed);
        let batch_cleared = crate::serve::batch::reuse_async_clear_batch_lanes_with(
            &*ok_dev,
            serving.stream,
            &planes,
            std::slice::from_mut(&mut migrated),
        )
        .expect("stage_batch reuse-async check");
        assert_eq!(
            batch_cleared, 0,
            "stage_batch must not memset over migrated KV pages"
        );
        assert_eq!(ok_dev.calls.load(AtomicOrd::Relaxed), calls_before);
        drop(migrated);

        // 2. Failing async clear: Stage 1b fails closed so Stage 2 never runs.
        let fail_dev = Rc::new(RecordingAsyncClear {
            calls: AtomicUsize::new(0),
            fail: true,
        });
        serving.clear_probe = Some(fail_dev);
        let err = serving
            .reserve_wide_rebalance_dst_lease(2, 4, 78)
            .expect_err("failed ReuseAsync clear must abort Stage 1 fail-closed");
        assert!(err.to_string().contains("failed to clear reused KV lease"));
    }

    #[test]
    fn mtp_lane_consumed_tokens_matches_sidecar_and_commits_post_migration_round() {
        use crate::serve::dp_ep_wave::NamedSpecGraph;
        use ember_core::mtp::{EosPolicy, Lane, Limits, Record, SpecGraph};

        // Construct a live MTP lane after prompt=256 (exact 2 pages of 128) + 12
        // speculative tokens: `consumed = 268`, `generated = 13` (admitted with
        // `generated = 1`, so `ids.len() + generated == 269 != 268`!).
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
        let mut limits = Limits {
            max_new_tokens: 64,
            context_tokens: 4096,
            eos_ids: vec![1],
            eos: EosPolicy::new(false, 20),
            lag_tokens: Some(0),
            vocab: 129_280,
        };
        verify_named.apply_commit_lag(&mut limits);
        let sidecar_lane = Lane::from_planning_state(
            77,
            256,
            268,
            13,
            13,
            Some(42),
            None,
            false,
            Vec::new(),
            Some(10),
        );
        let sidecar = crate::mtp_serve::ServingLane {
            lane: sidecar_lane,
            limits,
            host_stop: false,
            host_stopped: false,
            skipped: 0,
            force_width_one: false,
            ledger_committed: false,
            acceptance: Default::default(),
            forecast: Default::default(),
            survival: Default::default(),
        };

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("addr");
        let _client = TcpStream::connect(addr).expect("connect");
        let (server_sock, _) = listener.accept().expect("accept");
        let mut live = test_live(crate::serve::NetConn::new(server_sock));
        live.ids = Arc::new(vec![9u32; 256]);
        live.generated = 13;
        live.mtp = Some(sidecar);

        // Exact consumed token count (268, NOT 269) and exact page split (2 whole + 1 tail).
        let consumed = lane_consumed_tokens(&live);
        assert_eq!(consumed, 268);
        assert_eq!(consumed / DEFAULT_PAGE_TOKENS, 2);
        assert_eq!(consumed.div_ceil(DEFAULT_PAGE_TOKENS), 3);

        // Edge case: exact page boundary `consumed = 256, generated = 1` (2 whole pages,
        // 0 tail tokens -> total_pages = 2, NOT off-by-one 3 pages!).
        let boundary_sidecar = live.mtp.as_mut().unwrap();
        boundary_sidecar.lane.consumed = 256;
        boundary_sidecar.lane.generated = 1;
        assert_eq!(lane_consumed_tokens(&live), 256);
        assert_eq!(lane_consumed_tokens(&live) / DEFAULT_PAGE_TOKENS, 2);
        assert_eq!(lane_consumed_tokens(&live).div_ceil(DEFAULT_PAGE_TOKENS), 2);

        // Restore sidecar to consumed=268, rebase as Stage 3 does, and verify the
        // first post-migration speculative round commits cleanly (no ConsumedDelta!).
        let sc = live.mtp.as_mut().unwrap();
        sc.lane.consumed = 268;
        sc.lane.generated = 13;
        sc.lane.usage = 13;
        let restored_consumed = lane_consumed_tokens(&live);
        let remaining_budget = lane_remaining_budget(&live) as usize;
        let sc = live.mtp.as_mut().unwrap();
        rebase_sidecar_after_restore(sc, remaining_budget, 78);
        assert_eq!(sc.lane.consumed, restored_consumed);

        let emitted = 4usize;
        let record = Record {
            generation: 78,
            sequence: 25,
            consumed: (restored_consumed + emitted) as i64,
            generated: emitted as i64,
            sampled: 99,
            status: 1,
            error: 0,
            width: 8,
            offered: 7,
            accepted: 3,
            emitted,
            copy_mask: 0,
            draft_cursor: (restored_consumed + emitted) as i64,
            tokens: ember_core::mtp::padded_tokens(8, &[42, 55, 66, 99]),
        };
        let outcome = sc
            .commit_plain_typed(&verify_named.graph, 8, &record, 99)
            .expect("post-migration MTP round must commit without RoundFault::ConsumedDelta");
        assert_eq!(outcome.publish.published, vec![42, 55, 66, 99]);
        assert_eq!(sc.lane.consumed, 272);
    }

    #[test]
    fn stage2_dedup_refreshes_digest_index_after_stage1b_reclaim_and_excludes_evicted_or_dst_pages()
    {
        use crate::dual_mode::digest_cache::DualModeDigestCache;
        use crate::prefix_cache::{PackageIdentity, PrefixIdentity, RenderIdentity, StateArm};
        use crate::serve::CachedPrefix;
        use crate::session_cache::BlockChain;

        let page_tokens = 16usize;
        let tokens: Vec<u32> = (0..32u32).map(|i| 100 + i).collect();
        let digests = BlockChain::new(page_tokens, [0u8; 32], &tokens)
            .hashes()
            .to_vec();
        assert_eq!(digests.len(), 2);

        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.page_tokens = page_tokens;
        serving.cached.push_back(CachedPrefix {
            key: PackageIdentity::new(PrefixIdentity {
                tokens: tokens.as_slice().into(),
                render: RenderIdentity {
                    style: 0,
                    thinking: false,
                },
                images: Vec::new(),
                page_tokens: page_tokens as u32,
            }),
            slot: 20,
            page_base: 0,
            pages: vec![5, 6],
            lease: None,
            stored_pages: 2,
            page_count: 2,
            snapshot_pages: 0..0,
            in_use: false,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: None,
            writer: None,
            seq: 1,
            last_used: 1,
            last_active_ms: 0,
            arm: StateArm::Speculative,
            chain: None,
            link: None,
        });
        // Seed live `peer_block_cache` with digest[1] on safe page 42.
        serving.peer_block_cache.insert(digests[1], 42, None);

        let mut digest_cache = DualModeDigestCache::default();

        // Pre-Stage-1 snapshot populates `digest_cache` with cached pages 5 & 6.
        digest_cache.refresh_cached_with_peer(
            &serving.cached,
            &serving.peer_block_cache,
            page_tokens,
        );
        assert_eq!(digest_cache.lookup_cached_block_page(digests[0]), Some(5));
        assert_eq!(digest_cache.lookup_cached_block_page(digests[1]), Some(6));

        // Simulate Stage 1b `reclaim_transfer_snapshot_row` evicting `self.cached[0]`
        // (its pages 5 & 6 were released/cleared and page 5 was re-leased into dst_pages!).
        serving.cached.clear();

        // Without refresh, `digest_cache` is stale (still points to evicted pages 5 & 6)!
        assert_eq!(digest_cache.lookup_cached_block_page(digests[0]), Some(5));

        // Stage 2 helper refreshes `digest_cache`, purges evicted pages 5 & 6,
        // and falls back cleanly to live `peer_block_cache` page 42 for digest[1].
        let dst_leased: BTreeSet<u32> = [5u32, 9u32].into_iter().collect();
        let resolved = serving.resolve_wide_rebalance_dst_resident_pages(
            &mut digest_cache,
            &[],
            &digests,
            &dst_leased,
            true,
        );
        assert_eq!(
            resolved.get(&digests[0]),
            None,
            "evicted cached page 5 must never be used for local D2D dedup"
        );
        assert_eq!(
            resolved.get(&digests[1]),
            Some(&42),
            "evicted cached page 6 must fall back to live peer_block_cache page 42"
        );

        // Defense-in-depth: even if a live peer page ID collides with `dst_leased`,
        // it is excluded so local D2D never self-copies a newly leased destination page.
        let colliding_dst: BTreeSet<u32> = [42u32].into_iter().collect();
        let filtered = serving.resolve_wide_rebalance_dst_resident_pages(
            &mut digest_cache,
            &[],
            &digests,
            &colliding_dst,
            false,
        );
        assert!(filtered.is_empty());
    }

    #[test]
    fn wide_rebalance_two_tier_vmm_enforces_vram_only_summary_candidates_leases_and_dedup() {
        use crate::dual_mode::digest_cache::DualModeDigestCache;
        use crate::prefix_cache::{PackageIdentity, PrefixIdentity, RenderIdentity, StateArm};
        use crate::serve::CachedPrefix;
        use crate::session_cache::BlockChain;

        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.page_tokens = 128;
        serving.max_batch = 16;
        // Two-tier VMM pool: 8 physical BAR1 VRAM pages (0..8) + 16 Host-NUMA VMM pages (8..24).
        let tiered_pool = ember_core::PagePool::with_tiers(
            8,
            16,
            ember_core::KvHygiene::Off,
            ember_core::PageAllocPolicy::default(),
        );
        serving.kv_pool = Some(tiered_pool.clone());
        let policy = WideRebalancePolicy::default();

        // Lease 2 VRAM pages for a VRAM-only live lane and 1 VRAM + 1 Host-VMM page
        // for a Host-VMM-demoted live lane.
        let vram_lease = tiered_pool
            .lease_in_tier(ember_core::PageTier::Vram, 2)
            .expect("vram lease");
        let vram_pages: Vec<i32> = vram_lease.pages().iter().map(|&p| p as i32).collect();
        let host_lease = tiered_pool
            .lease_in_tier(ember_core::PageTier::HostVmm, 2)
            .expect("host vmm lease");
        let host_pages: Vec<i32> = host_lease.pages().iter().map(|&p| p as i32).collect();
        assert!(vram_pages.iter().all(|&p| p < 8));
        assert!(host_pages.iter().all(|&p| p >= 8));

        let (s1, _c1) = loopback_pair();
        let mut vram_lane = test_live(crate::serve::NetConn::new(s1));
        vram_lane.lane_uid = 101;
        vram_lane.slot = 0;
        vram_lane.state_slot = 1;
        vram_lane.ids = Arc::new(vec![11u32; 200]);
        vram_lane.generated = 1;
        vram_lane.budget = 64;
        vram_lane.pending = 42;
        vram_lane.pages = vram_pages;
        vram_lane.pool_lease = Some(vram_lease);

        let (s2, _c2) = loopback_pair();
        let mut host_lane = test_live(crate::serve::NetConn::new(s2));
        host_lane.lane_uid = 102;
        host_lane.slot = 1;
        host_lane.state_slot = 2;
        host_lane.ids = Arc::new(vec![12u32; 200]);
        host_lane.generated = 1;
        host_lane.budget = 64;
        host_lane.pending = 43;
        host_lane.pages = host_pages;
        host_lane.pool_lease = Some(host_lease);

        let lives = [vram_lane, host_lane];

        // 1. Summary reports VRAM-only free/total (6/8), NOT combined (20/24), and
        //    only counts the VRAM-resident lane as eligible (excluding Host-VMM lane).
        let summary = serving.build_wide_rebalance_summary(&lives, 0, 128, &policy);
        assert_eq!(summary.free_kv_pages, 6);
        assert_eq!(summary.total_kv_pages, 8);
        assert_eq!(summary.active_decode_lanes, 2);
        assert_eq!(summary.eligible_decode_lanes, 1);
        assert!(serving
            .lane_candidate_admissible(&lives[0], 128, &policy)
            .is_some());
        assert!(
            serving
                .lane_candidate_admissible(&lives[1], 128, &policy)
                .is_none(),
            "lane with Host-NUMA VMM populated pages must be excluded from BAR1 P2P rebalance"
        );

        // 2. Destination lease allocates strictly from VRAM and fails closed when
        //    VRAM headroom is exhausted, never touching the 14 free Host-VMM pages.
        let (dst_lease, dst_pages) = serving
            .reserve_wide_rebalance_dst_lease(2, 6, 555)
            .expect("6 remaining VRAM pages fit");
        assert!(dst_pages.iter().all(|&p| p < 8));
        assert_eq!(tiered_pool.tier_stats().vram_free, 0);
        assert_eq!(tiered_pool.tier_stats().host_vmm_free, 14);
        assert!(
            serving.reserve_wide_rebalance_dst_lease(3, 1, 556).is_err(),
            "VRAM-exhausted rank must fail closed even with 14 free Host-VMM pages"
        );
        assert_eq!(tiered_pool.tier_stats().host_vmm_free, 14);
        drop(dst_lease);

        // 3. Local D2D dedup excludes Host-VMM pages in both `self.cached` (via
        //    `sync_vmm_tier_state`) and `self.peer_block_cache`, while retaining VRAM pages.
        let tokens: Vec<u32> = (0..256u32).map(|i| 700 + i).collect();
        let digests = BlockChain::new(128, [0u8; 32], &tokens).hashes().to_vec();
        assert_eq!(digests.len(), 2);
        serving.cached.push_back(CachedPrefix {
            key: PackageIdentity::new(PrefixIdentity {
                tokens: tokens.as_slice().into(),
                render: RenderIdentity {
                    style: 0,
                    thinking: false,
                },
                images: Vec::new(),
                page_tokens: 128,
            }),
            slot: 20,
            page_base: 0,
            pages: vec![3, 10], // block 0 in VRAM (<8), block 1 in Host-VMM (>=8)
            lease: None,
            stored_pages: 2,
            page_count: 2,
            snapshot_pages: 0..0,
            in_use: false,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: None,
            writer: None,
            seq: 1,
            last_used: 1,
            last_active_ms: 0,
            arm: StateArm::Speculative,
            chain: None,
            link: None,
        });
        serving.peer_block_cache.insert(digests[1], 11, None); // also Host-VMM (>=8)

        let mut digest_cache = DualModeDigestCache::default();
        let resolved = serving.resolve_wide_rebalance_dst_resident_pages(
            &mut digest_cache,
            &[],
            &digests,
            &BTreeSet::new(),
            true,
        );
        assert_eq!(resolved.get(&digests[0]), Some(&3));
        assert_eq!(
            resolved.get(&digests[1]),
            None,
            "Host-VMM pages (>= vram_limit) must never be selected for BAR1/local-D2D dedup"
        );
    }

    #[test]
    fn wide_rebalance_excludes_chat_group_lanes_before_barrier1() {
        use std::cell::RefCell;
        use std::rc::Rc;

        let serving = crate::serve::tests::replay_serving(false, &[], false);
        let policy = WideRebalancePolicy::default();
        let (s, _c) = loopback_pair();
        let mut lane = test_live(crate::serve::NetConn::new(s));
        lane.lane_uid = 201;
        lane.slot = 0;
        lane.state_slot = 1;
        lane.ids = Arc::new(vec![9u32; 64]);
        lane.generated = 1;
        lane.budget = 64;
        lane.pending = 42;
        assert!(serving.lane_eligible_for_wide_rebalance(&lane, &policy));

        // Multi-choice chat_group lanes are rejected by `MigratedLive::from_live`,
        // so eligibility must filter them out before Barrier 1 (zero Stage-3 aborts).
        let group = Rc::new(RefCell::new(crate::serve::chat_group::ChatGroupState::new(
            "chatcmpl-rebal".to_string(),
            1_765_000_000,
            "dsv41".to_string(),
            2,
            64,
            false,
            false,
            false,
        )));
        lane.chat_group = Some(crate::serve::chat_group::ChatChoiceLane {
            group,
            index: 0,
            is_pioneer: true,
        });
        assert!(
            !serving.lane_eligible_for_wide_rebalance(&lane, &policy),
            "chat_group lanes must be excluded before Barrier 1 to match MigratedLive::from_live"
        );
    }

    #[test]
    fn wide_rebalance_excludes_active_dual_checkpoint_lanes() {
        let serving = crate::serve::tests::replay_serving(false, &[], false);
        let policy = WideRebalancePolicy::default();
        let (s, _c) = loopback_pair();
        let mut lane = test_live(crate::serve::NetConn::new(s));
        lane.lane_uid = 202;
        lane.slot = 0;
        lane.state_slot = 1;
        lane.ids = Arc::new(vec![9u32; 64]);
        lane.generated = 1;
        lane.budget = 64;
        lane.pending = 42;
        assert!(serving.lane_eligible_for_wide_rebalance(&lane, &policy));

        lane.dual_checkpoint = Some(crate::contract_stage::dual_checkpoint::DualCheckpointSpec {
            prefix_len: 0,
            primary_boundary: 32,
            primary_slot: 4,
            secondary_boundary: 64,
            secondary_slot: 5,
        });
        assert!(
            !serving.lane_eligible_for_wide_rebalance(&lane, &policy),
            "a lane with an active dual-checkpoint plan must stay on its source rank so \
             Stage 3 does not discard its deferred secondary checkpoint publication"
        );
        let summary = serving.build_wide_rebalance_summary(&[lane], 0, 128, &policy);
        assert_eq!(summary.active_decode_lanes, 1);
        assert_eq!(
            summary.eligible_decode_lanes, 0,
            "Phase-0 eligibility must not count a dual-checkpoint lane that Phase 1 cannot select"
        );
    }

    #[test]
    fn policy_geometry_matches_single_sealed_state_row_when_state_block_rows_exceeds_one() {
        let mut ranks = Vec::with_capacity(2);
        for r in 0..2usize {
            let base = ((r as u64) + 1) << 36;
            ranks.push(PeerRankMemory {
                rank: r,
                context: 0x2000 + r as u64,
                kv_planes: vec![KvPlane {
                    va: base,
                    pages: 16,
                    page_bytes: 1024,
                    ..Default::default()
                }],
                state_pool: PeerRowPool {
                    base_va: base + 0x10_0000,
                    row_stride: 4096,
                    rows: 16,
                },
                state_block_rows: 2, // ABI-6 multi-row live block
                histogram_pool: None,
            });
        }
        let memory = PeerMemoryTable::new(ranks).expect("2-rank multi-row peer memory");
        let backend = MockVramPeerBackend::from_memory(&memory);
        let rb = WideRebalanceWorld::new(2, Duration::from_secs(5));
        let pol = rb.policy_with_memory(&memory, DEFAULT_PAGE_TOKENS);

        // Planner geometry must reflect the single sealed snapshot row (4096 B),
        // NOT `live_state_bytes()` (8192 B), matching `execute_wide_rebalance_p2p`.
        assert_eq!(memory.live_state_bytes(), 8192);
        assert_eq!(pol.geometry.state_row_bytes, 4096);

        let page_plan = plan_digest_deduped_lane_pages(
            1,
            0,
            1,
            &[0, 1],
            &[test_digest(1), test_digest(2)],
            &[2, 3],
            &BTreeMap::new(),
            DigestDedupMode::LocalD2dIntoLease,
        )
        .unwrap();
        let tx = ResolvedMigrationTransfer {
            lane_id: 1,
            src_rank: 0,
            src_slot: 0,
            dst_rank: 1,
            dst_slot: 0,
            src_tx_snap_row: 8,
            dst_tx_snap_row: 9,
            penalties_active: false,
            page_plan,
        };
        let report = execute_wide_rebalance_p2p(1, &[tx], &memory, 1, &backend).unwrap();
        let expected_bytes = 2 * pol.geometry.page_bytes + pol.geometry.state_row_bytes;
        assert_eq!(report.p2p_bytes, expected_bytes);
    }

    #[test]
    fn wide_rebalance_snapshot_funds_speculative_lookahead_headroom_across_page_boundaries() {
        use ember_core::mtp::{EosPolicy, Lane, Limits};

        let world = RankWorld::new(vec![0, 1, 2, 3]).expect("world");
        let rb = world.wide_rebalance();
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.page_tokens = 128;
        serving.max_batch = 16;
        serving.mtp_policy.draft_tokens = 5; // W = 6 (1214 production width)
        serving.kv_pool = Some(ember_core::PagePool::new(512));

        fn mk_mtp_lane(
            serving: &Serving,
            slot: i64,
            uid: u64,
            prompt_len: usize,
            consumed: usize,
        ) -> Live {
            let (server_sock, _client_sock) = loopback_pair();
            let mut live = test_live(crate::serve::NetConn::new(server_sock));
            live.lane_uid = uid;
            live.slot = slot;
            live.state_slot = slot + 1;
            live.ids = Arc::new(vec![7u32; prompt_len]);
            let emitted = consumed.saturating_sub(prompt_len).saturating_add(1);
            live.generated = emitted;
            live.budget = 2048;
            let limits = Limits {
                max_new_tokens: 2048,
                context_tokens: 65_536,
                eos_ids: vec![1],
                eos: EosPolicy::new(false, 0),
                lag_tokens: Some(0),
                vocab: 129_280,
            };
            let sidecar_lane = Lane::from_planning_state(
                1,
                prompt_len,
                consumed,
                emitted,
                emitted,
                Some(42),
                None,
                false,
                Vec::new(),
                None,
            );
            live.mtp = Some(crate::mtp_serve::ServingLane {
                lane: sidecar_lane,
                limits,
                host_stop: false,
                host_stopped: false,
                skipped: 0,
                force_width_one: false,
                ledger_committed: false,
                acceptance: Default::default(),
                forecast: Default::default(),
                survival: Default::default(),
            });
            let needed = serving.wide_rebalance_dst_pages_needed(&live, consumed, 128);
            let lease = serving
                .kv_pool
                .as_ref()
                .unwrap()
                .lease(needed)
                .expect("src lease");
            live.pages = lease.pages().iter().map(|&p| p as i32).collect();
            live.pool_lease = Some(lease);
            live
        }

        // Cover every residue that triggered `device error 32` on `5779cf51`
        // (`mod 128` in `{0, 123, 124, 125, 126, 127}` for W=6) plus interior
        // residue `122` (must NOT over-allocate).
        // Exact production receipts included: 2814 (126), 2939 (123), 2428 (124),
        // 4221 (125), 2559 (127), plus exact multiple 256 (0) and safe 2938 (122).
        let cases: &[(usize, usize, usize)] = &[
            (256, 256, 3),    // mod 128 == 0: 2 populated, needs 3 for W=6
            (2938, 2938, 23), // mod 128 == 122: 23 populated, 2938+6=2944 -> 23 pages
            (2515, 2939, 24), // mod 128 == 123: 23 populated, 2939+6=2945 -> 24 pages
            (2374, 2428, 20), // mod 128 == 124: 19 populated, 2428+6=2434 -> 20 pages
            (4116, 4221, 34), // mod 128 == 125: 33 populated, 4221+6=4227 -> 34 pages
            (2697, 2814, 23), // mod 128 == 126: 22 populated, 2814+6=2820 -> 23 pages
            (2526, 2559, 21), // mod 128 == 127: 20 populated, 2559+6=2565 -> 21 pages
        ];

        let mut epoch = DualModeEpochState::new(
            Arc::new(crate::dual_mode::runtime::DualModeWorldState::new(
                crate::dual_mode::DualModePolicy::for_narrow_lanes(4, 16),
            )),
            crate::serve::dp_ep_wave::dual_mode_step::NarrowGraphMenu::default(),
        );
        let policy = WideRebalancePolicy::default();

        for (i, &(prompt_len, consumed, want_pages)) in cases.iter().enumerate() {
            let lane = mk_mtp_lane(&serving, i as i64, 100 + i as u64, prompt_len, consumed);
            let lives = vec![lane];
            let snap =
                serving.build_wide_rebalance_snapshot(rb, &mut epoch, &lives, 8, 0, 128, &policy);
            assert_eq!(snap.candidates.len(), 1);
            let cand = &snap.candidates[0];
            assert_eq!(
                cand.total_pages,
                want_pages,
                "consumed={consumed} (mod128={}) must fund {want_pages} dst pages for W=6",
                consumed % 128
            );
            // Verify `plan_digest_deduped_lane_pages` handles `dst_pages.len() == total_pages`
            // cleanly when `dst_pages` carries the extra +1 lookahead headroom page.
            let populated_pages = consumed.div_ceil(128).max(1);
            let src_pages: Vec<u32> = (0..populated_pages as u32).collect();
            let dst_pages: Vec<u32> = (100..100 + cand.total_pages as u32).collect();
            let plan = plan_digest_deduped_lane_pages(
                cand.lane_id,
                0,
                1,
                &src_pages,
                &cand.whole_block_digests,
                &dst_pages,
                &BTreeMap::new(),
                DigestDedupMode::LocalD2dIntoLease,
            )
            .expect("dedup plan must accept extra lookahead headroom page");
            assert_eq!(plan.remote_p2p_blocks, consumed / 128);
            // Simulate `paged_batch.py:442-445` validation for next decode step (W=6):
            let end_tokens = consumed + 6;
            let pages_validated_by_device = end_tokens.div_ceil(128);
            assert!(
                cand.total_pages >= pages_validated_by_device,
                "consumed={consumed}: dst pages {} < device-validated {pages_validated_by_device}",
                cand.total_pages
            );
        }

        // SA-extended width (D=15 -> W=16): residue 113 crosses 128 on W=16!
        serving.mtp_policy.draft_tokens = 15;
        let sa_lane = mk_mtp_lane(&serving, 0, 900, 241, 241); // 241 % 128 == 113, 241 + 16 = 257 -> 3 pages
        let sa_snap =
            serving.build_wide_rebalance_snapshot(rb, &mut epoch, &[sa_lane], 8, 0, 128, &policy);
        assert_eq!(sa_snap.candidates[0].total_pages, 3);

        // SA-extended split catalog (`draft_tokens = 5`, `W_verify = 16`): even
        // when `mtp_policy.draft_tokens` stays at proposal depth 5, `mtp_catalog`
        // advertises `max_width() = 16` and must fund 16-token lookahead!
        let mut abi6_inputs: Vec<ember_core::ContractInput> = crate::mtp_serve::REQUIRED_INPUTS
            .iter()
            .filter(|r| {
                !matches!(
                    r.buffer,
                    "query_lengths"
                        | "draft_page_tables"
                        | "copy_grammar_mask"
                        | "copy_grammar_mask_count"
                )
            })
            .map(|r| ember_core::ContractInput {
                name: r.buffer.to_string(),
                source: r.source,
                indexing: r.indexing,
                value_offset: 0,
                padding: r.padding,
                tensor: None,
            })
            .collect();
        abi6_inputs.push(ember_core::ContractInput {
            name: "speculative_prefix_limits".into(),
            source: 40,
            indexing: 2,
            value_offset: 0,
            padding: 0,
            tensor: None,
        });
        let mk_sa_graph = |name: &str| ember_core::GraphContract {
            name: name.into(),
            kind: crate::contract_stage::kind::SPECULATIVE,
            state_rows_per_request: 16,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: abi6_inputs.clone(),
        };
        let sa_model = ember_core::ModelContract {
            version: 6,
            vocabulary: 129_280,
            vision: ember_core::VisionCapacity::default(),
            cache: ember_core::CacheContract {
                page_tokens: 128,
                page_tables: vec![ember_core::PageTableView {
                    buffer: "page_tables".into(),
                    page_offset: 0,
                }],
                regions: 1,
            },
            frontend: ember_core::FrontendContract::default(),
            audio: None,
            graphs: vec![
                mk_sa_graph("packed-proposal16x6-drafts5"),
                mk_sa_graph("packed-verify16x16-drafts5-tokens256"),
            ],
        };
        let crate::mtp_serve::PackageEligibility::Eligible(sa_catalog) =
            crate::mtp_serve::SpeculativeCatalog::classify(&sa_model)
        else {
            panic!("SA-extended split catalog must classify as Eligible");
        };
        assert_eq!(sa_catalog.max_width(), 16);
        serving.mtp_policy.draft_tokens = 5;
        serving.mtp_catalog = Some(sa_catalog);
        let sa_split_lane = mk_mtp_lane(&serving, 0, 901, 241, 241); // 241 + 6 = 247 (2 pages), 241 + 16 = 257 (3 pages)
        let sa_split_snap = serving.build_wide_rebalance_snapshot(
            rb,
            &mut epoch,
            &[sa_split_lane],
            8,
            0,
            128,
            &policy,
        );
        assert_eq!(
            sa_split_snap.candidates[0].total_pages, 3,
            "SA-extended split catalog with W_verify=16 must fund 16-token lookahead even when draft_tokens=5"
        );
        serving.mtp_catalog = None;
        serving.mtp_policy.draft_tokens = 15;

        // `page_table_reach` guard: exclude candidate if lookahead page would overflow page_tables.
        serving.page_table_reach = 2;
        let reach_lane = mk_mtp_lane(&serving, 0, 901, 241, 241);
        let reach_snap = serving.build_wide_rebalance_snapshot(
            rb,
            &mut epoch,
            &[reach_lane],
            8,
            0,
            128,
            &policy,
        );
        assert!(
            reach_snap.candidates.is_empty(),
            "lane needing 3 pages with page_table_reach=2 must not be scheduled for migration"
        );

        // Authoritative MTP pending token: when `sidecar.lane.pending` is `None`,
        // stale `lane.pending >= 0` must NOT make the lane eligible for migration.
        serving.page_table_reach = 0;
        let mut stale_pending_lane = mk_mtp_lane(&serving, 0, 902, 200, 200);
        stale_pending_lane.pending = 999; // stale host-side token
        stale_pending_lane.mtp.as_mut().unwrap().lane.pending = None;
        assert_eq!(lane_authoritative_pending_token(&stale_pending_lane), None);
        assert!(
            !serving.lane_eligible_for_wide_rebalance(&stale_pending_lane, &policy),
            "MTP lane with sidecar.lane.pending == None must not fall back to stale lane.pending"
        );
    }

    #[test]
    fn wide_rebalance_excludes_sharded_kv_active_lane_from_candidates_and_summary() {
        let world = RankWorld::new(vec![0, 1, 2, 3]).expect("world");
        let rb = world.wide_rebalance();
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.max_batch = 16;
        serving.page_tokens = 128;
        let pool = ember_core::PagePool::new(256);
        serving.kv_pool = Some(pool.clone());
        let policy = WideRebalancePolicy::default();

        let mut lane = make_eligible_decode_lane(0, 501, 256, &pool);
        assert!(
            serving.lane_eligible_for_wide_rebalance(&lane, &policy),
            "canonical full-page decode lane is migratable"
        );
        lane.sharded_kv_active = true;
        assert!(
            !serving.lane_eligible_for_wide_rebalance(&lane, &policy),
            "sharded-KV lane must be excluded: MigratedLive::from_live rejects it at Stage 3"
        );

        let lives = [lane];
        let summary = serving.build_wide_rebalance_summary(&lives, 0, 128, &policy);
        assert_eq!(summary.active_decode_lanes, 1);
        assert_eq!(
            summary.eligible_decode_lanes, 0,
            "Phase 0 must not count a sharded-KV lane as an eligible migration source"
        );

        let mut epoch = DualModeEpochState::new(
            Arc::new(crate::dual_mode::runtime::DualModeWorldState::new(
                crate::dual_mode::DualModePolicy::for_narrow_lanes(4, 16),
            )),
            crate::serve::dp_ep_wave::dual_mode_step::NarrowGraphMenu::default(),
        );
        let snap =
            serving.build_wide_rebalance_snapshot(rb, &mut epoch, &lives, 8, 0, 128, &policy);
        assert!(
            snap.candidates.is_empty(),
            "Phase 1 must not emit a candidate for a sharded-KV lane"
        );
    }

    #[test]
    fn wide_rebalance_slot_reservation_never_steals_held_done_lane_slots() {
        let world = RankWorld::new(vec![0, 1, 2, 3]).expect("world");
        let rb = world.wide_rebalance();
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.max_batch = 4;
        serving.page_tokens = 128;

        let mk_lane = |slot: i64, done: bool| -> Live {
            let (server_sock, _client_sock) = loopback_pair();
            let mut live = test_live(crate::serve::NetConn::new(server_sock));
            live.slot = slot;
            live.state_slot = slot + 1;
            live.done = done;
            live
        };

        // Slots 0 (done, held in `lives`), 1 (active), and 3 (done, held in `lives`) are occupied;
        // ONLY slot 2 is genuinely free!
        let lives = vec![mk_lane(0, true), mk_lane(1, false), mk_lane(3, true)];
        let occupied = occupied_request_slots(&lives, serving.max_batch);
        assert_eq!(occupied, [0usize, 1, 3].into_iter().collect());

        // First free slot MUST match `free_slot_for_lanes` (slot 2, NOT done slot 0!).
        let next_free = (0..serving.max_batch).find(|s| !occupied.contains(s));
        assert_eq!(next_free, Some(2));
        assert_eq!(next_free, free_slot_for_lanes(&lives, serving.max_batch));

        let mut epoch = DualModeEpochState::new(
            Arc::new(crate::dual_mode::runtime::DualModeWorldState::new(
                crate::dual_mode::DualModePolicy::for_narrow_lanes(4, 16),
            )),
            crate::serve::dp_ep_wave::dual_mode_step::NarrowGraphMenu::default(),
        );
        let policy = WideRebalancePolicy::default();
        let snap =
            serving.build_wide_rebalance_snapshot(rb, &mut epoch, &lives, 8, 0, 128, &policy);
        assert_eq!(
            snap.free_request_slots, 1,
            "free_request_slots must count held done lanes as occupied (matching free_slot_for_lanes)"
        );
    }

    #[test]
    fn wide_rebalance_cooldown_does_not_leak_across_dp_ep_epochs() {
        let rb = WideRebalanceWorld::new(4, Duration::from_secs(5));
        // Epoch 1 commits a rebalance at wide_step = 500 for lane_uid = 42.
        rb.record_lane_migrated(42, 1, 500);
        rb.record_commit(
            0,
            1,
            500,
            crate::dual_mode::rebalance::WideRebalanceReason::BucketDrop {
                bucket_before: 16,
                bucket_after: 8,
            },
            1,
        );

        // Within epoch 1 at step 508: cooldown is active (508 - 500 = 8 < 16).
        assert_eq!(rb.last_rebalance_step_for_epoch(1, 508), Some(500));
        assert_eq!(rb.lane_last_migrated_step_for_epoch(42, 1, 508), Some(500));

        // Epoch 2 starts with `wide_rebalance_step` reset to 8: prior epoch 1's
        // step 500 must NOT stall epoch 2 in cooldown.
        assert_eq!(rb.last_rebalance_step_for_epoch(2, 8), None);
        assert_eq!(rb.lane_last_migrated_step_for_epoch(42, 2, 8), None);
        // Even if step rolls backwards within the same epoch id, stale future steps
        // are ignored cleanly rather than saturating to 0.
        assert_eq!(rb.last_rebalance_step_for_epoch(1, 8), None);
        assert_eq!(rb.lane_last_migrated_step_for_epoch(42, 1, 8), None);
    }

    #[test]
    fn wide_rebalance_prefill_evacuation_requires_coexec_and_ignores_deferred_joins() {
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.page_tokens = 128;
        serving.max_batch = 16;

        // 1. Package without `ep_coexec_prefill_max_tokens` or `coexec_prefill*`
        // graphs (e.g. 1214 `1711Z`) must NOT enable `PrefillEvacuation`.
        let world_plain = RankWorld::new(vec![0, 1, 2, 3]).expect("world");
        world_plain
            .install_parallelism(dp4_contract())
            .expect("install plain dp4");
        assert!(
            !serving.wide_rebalance_coexec_prefill_supported(&world_plain),
            "plain 1214 package without coexec_prefill must disable PrefillEvacuation"
        );

        // 2. Contract with `ep_coexec_prefill_max_tokens > 0` alone is still
        // insufficient until a wide `coexec_prefill*` graph is declared.
        let world_coexec = RankWorld::new(vec![0, 1, 2, 3]).expect("world");
        let coexec_contract = dp4_contract()
            .with_ep_hetero_recv_tokens(4096)
            .expect("hetero")
            .with_ep_coexec_prefill_max_tokens(4096)
            .expect("coexec");
        world_coexec
            .install_parallelism(coexec_contract)
            .expect("install coexec dp4");
        assert!(
            !serving.wide_rebalance_coexec_prefill_supported(&world_coexec),
            "must require declared wide coexec_prefill* graph in addition to contract cap"
        );

        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                name: "coexec_prefill2048".to_string(),
                kind: crate::contract_stage::kind::PREFILL,
                inputs: Vec::new(),
                draft_cursor_lag: None,
                pending_token: None,
                state_rows_per_request: 1,
            });
        assert!(
            serving.wide_rebalance_coexec_prefill_supported(&world_coexec),
            "must enable PrefillEvacuation automatically when coexec_prefill is declared"
        );

        // 3. `build_wide_rebalance_snapshot` must NOT inflate `queued_prefill_tokens`
        // from `deferred_join_count` (prevents the `c134592` Rank-1 drain feedback loop).
        let rb = world_coexec.wide_rebalance();
        let mut epoch = DualModeEpochState::new(
            Arc::new(crate::dual_mode::runtime::DualModeWorldState::new(
                crate::dual_mode::DualModePolicy::for_narrow_lanes(4, 16),
            )),
            crate::serve::dp_ep_wave::dual_mode_step::NarrowGraphMenu::default(),
        );
        let policy = WideRebalancePolicy::default();
        let snap = serving.build_wide_rebalance_snapshot(rb, &mut epoch, &[], 8, 32, 128, &policy);
        assert_eq!(
            snap.queued_prefill_tokens, 0,
            "queued deferred_join_count must not synthesize fake queued_prefill_tokens"
        );
    }

    #[test]
    fn wide_rebalance_stage3_preserves_cached_tokens_and_transfers_active_gauges() {
        let src_serving = crate::serve::tests::replay_serving(false, &[], false);
        let dst_serving = crate::serve::tests::replay_serving(false, &[], false);

        let (server_sock, _client_sock) = loopback_pair();
        let mut lane = test_live(crate::serve::NetConn::new(server_sock));
        lane.ids = Arc::new((0..4096).collect());
        lane.resume.prefix_len = 3584;
        let mut guard = crate::serve::ActiveRequests::enter(&src_serving.metrics);
        guard.enter_decode();
        lane.active = Some(guard);

        assert_eq!(
            src_serving.metrics.active_requests.load(Ordering::Relaxed),
            1
        );
        assert_eq!(
            src_serving
                .metrics
                .active_decode_lanes
                .load(Ordering::Relaxed),
            1
        );
        assert_eq!(
            dst_serving.metrics.active_requests.load(Ordering::Relaxed),
            0
        );
        assert_eq!(
            dst_serving
                .metrics
                .active_decode_lanes
                .load(Ordering::Relaxed),
            0
        );

        // Stage 3 handoff onto dst_serving: clears src-local `resume.prefix_len`
        // while preserving `reported_cached_tokens()` and transferring active
        // request/decode gauges cleanly from src_serving -> dst_serving.
        dst_serving.adopt_migrated_lane_telemetry(&mut lane);
        assert_eq!(lane.resume.prefix_len, 0);
        assert_eq!(lane.per_request.hydrated_cached_tokens, 3584);
        assert_eq!(lane.reported_cached_tokens(), 3584);
        assert_eq!(
            src_serving.metrics.active_requests.load(Ordering::Relaxed),
            0
        );
        assert_eq!(
            src_serving
                .metrics
                .active_decode_lanes
                .load(Ordering::Relaxed),
            0
        );
        assert_eq!(
            dst_serving.metrics.active_requests.load(Ordering::Relaxed),
            1
        );
        assert_eq!(
            dst_serving
                .metrics
                .active_decode_lanes
                .load(Ordering::Relaxed),
            1
        );

        // A second migration later on must never clobber `hydrated_cached_tokens`
        // back to 0 even though `resume.prefix_len` is already 0.
        src_serving.adopt_migrated_lane_telemetry(&mut lane);
        assert_eq!(lane.reported_cached_tokens(), 3584);
        assert_eq!(
            src_serving
                .metrics
                .active_decode_lanes
                .load(Ordering::Relaxed),
            1
        );
        assert_eq!(
            dst_serving
                .metrics
                .active_decode_lanes
                .load(Ordering::Relaxed),
            0
        );

        // Dropping the migrated lane decrements only its current owner rank.
        drop(lane);
        assert_eq!(
            src_serving.metrics.active_requests.load(Ordering::Relaxed),
            0
        );
        assert_eq!(
            src_serving
                .metrics
                .active_decode_lanes
                .load(Ordering::Relaxed),
            0
        );
        assert_eq!(
            dst_serving.metrics.active_requests.load(Ordering::Relaxed),
            0
        );
        assert_eq!(
            dst_serving
                .metrics
                .active_decode_lanes
                .load(Ordering::Relaxed),
            0
        );
    }

    fn make_eligible_decode_lane(
        slot: i64,
        lane_uid: u64,
        prompt_tokens: usize,
        pool: &ember_core::PagePool,
    ) -> Live {
        let (server_sock, _client_sock) = loopback_pair();
        let mut lane = test_live(crate::serve::NetConn::new(server_sock));
        lane.slot = slot;
        lane.state_slot = slot + 1;
        lane.lane_uid = lane_uid;
        lane.ids = Arc::new(
            (0..prompt_tokens as u32)
                .map(|i| 100 + i + (lane_uid as u32) * 17)
                .collect(),
        );
        lane.pending = 42;
        lane.budget = 256;
        lane.generated = 8;
        lane.out = vec![10, 11, 12, 13, 14, 15, 16, 17];
        let pages_needed = prompt_tokens.div_ceil(128).max(1);
        let lease = pool.lease(pages_needed).expect("lease pages");
        lane.pages = lease.pages().iter().map(|&p| p as i32).collect();
        lane.pool_lease = Some(lease);
        lane
    }

    #[test]
    fn two_phase_balanced_wide_check_skips_digest_hashing_and_matches_full_summary() {
        let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("4-rank world");
        let contract = dp4_contract()
            .with_dp_ep_narrow_lanes(16)
            .expect("narrow cap");
        world.install_parallelism(contract).expect("install");
        let dm = world.dual_mode_arc().expect("dual mode");
        let mem = make_4rank_memory();
        for r in 0..4 {
            let _ = dm.register_peer_memory(mem.rank_memory(r).unwrap().clone());
        }

        // Verify summary parity (including stack-bitset <=512 AND >512 fallback,
        // done lanes, prefill lanes, image lanes, and page_table_reach cap).
        let mut s_check = crate::serve::tests::replay_serving(false, &[], false);
        s_check.max_batch = 64;
        s_check.page_tokens = 128;
        s_check.page_table_reach = 8;
        let check_pool = ember_core::PagePool::new(512);
        s_check.kv_pool = Some(check_pool.clone());
        let mut mixed_lives = Vec::new();
        mixed_lives.push(make_eligible_decode_lane(0, 1, 512, &check_pool));
        // Over page_table_reach (10 pages > 8): active decode, NOT eligible.
        mixed_lives.push(make_eligible_decode_lane(1, 2, 1280, &check_pool));
        // Image lane: active decode, NOT eligible.
        let mut img_lane = make_eligible_decode_lane(2, 3, 256, &check_pool);
        img_lane.had_images = true;
        mixed_lives.push(img_lane);
        // Done lane holding slot 3: counts as occupied slot, NOT active decode.
        let mut done_lane = make_eligible_decode_lane(3, 4, 256, &check_pool);
        done_lane.done = true;
        mixed_lives.push(done_lane);
        // Prefill lane holding slot 4: counts toward queued_prefill_tokens.
        let mut prefill_lane = make_eligible_decode_lane(4, 5, 2048, &check_pool);
        prefill_lane.resume.prefix_len = 512;
        prefill_lane.prefill = Some(Box::new(Serving::scripted_prefill_ladder(&prefill_lane)));
        mixed_lives.push(prefill_lane);

        let rb = world.wide_rebalance();
        let policy = WideRebalancePolicy::default();
        let mut epoch_check = DualModeEpochState::new(
            Arc::clone(&dm),
            crate::serve::dp_ep_wave::dual_mode_step::NarrowGraphMenu::default(),
        );
        let summary = s_check.build_wide_rebalance_summary(&mixed_lives, 99, 128, &policy);
        let full_snap = s_check.build_wide_rebalance_snapshot(
            rb,
            &mut epoch_check,
            &mixed_lives,
            8,
            99,
            128,
            &policy,
        );
        assert_eq!(summary, full_snap.summary(0, &policy));
        assert_eq!(summary.active_decode_lanes, 3);
        assert_eq!(summary.eligible_decode_lanes, 1);
        assert_eq!(summary.queued_prefill_tokens, 1536);
        assert_eq!(summary.free_request_slots, 64 - 5);

        // Also check max_batch > 512 fallback matches exact occupied slots.
        s_check.max_batch = 600;
        let summary_wide = s_check.build_wide_rebalance_summary(&mixed_lives, 0, 128, &policy);
        assert_eq!(summary_wide.free_request_slots, 600 - 5);

        // Now run a balanced 4-rank `try_wide_rebalance_step` across 4 threads
        // and confirm Phase 0 short-circuits without building cached digest
        // indices or lane digest caches, while counting `checks_total == 1`.
        let handles: Vec<_> = (0..4usize)
            .map(|rank| {
                let world = Arc::clone(&world);
                let dm = Arc::clone(&dm);
                std::thread::spawn(move || {
                    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
                    serving.rank = rank;
                    serving.max_batch = 64;
                    serving.page_tokens = 128;
                    serving.slot_lo = 65;
                    serving.slot_hi = 72;
                    serving.next_slot = 65;
                    serving
                        .contracts
                        .model
                        .graphs
                        .push(ember_core::GraphContract {
                            name: "restore1".to_string(),
                            kind: crate::contract_stage::kind::RESTORE,
                            inputs: Vec::new(),
                            draft_cursor_lag: None,
                            pending_token: None,
                            state_rows_per_request: 1,
                        });
                    serving
                        .contracts
                        .model
                        .graphs
                        .push(ember_core::GraphContract {
                            name: "snapshot1".to_string(),
                            kind: crate::contract_stage::kind::SNAPSHOT,
                            inputs: Vec::new(),
                            draft_cursor_lag: None,
                            pending_token: None,
                            state_rows_per_request: 1,
                        });
                    let pool = ember_core::PagePool::new(512);
                    serving.kv_pool = Some(pool.clone());
                    let mut lives: Vec<Live> = (0..16usize)
                        .map(|i| {
                            make_eligible_decode_lane(
                                i as i64,
                                ((rank as u64) << 12) + i as u64 + 1,
                                1024,
                                &pool,
                            )
                        })
                        .collect();
                    let mut epoch = DualModeEpochState::new(
                        dm,
                        crate::serve::dp_ep_wave::dual_mode_step::NarrowGraphMenu::default(),
                    );
                    let moved = serving
                        .try_wide_rebalance_step(&world, &mut epoch, &mut lives, 8, 0)
                        .expect("try_wide_rebalance_step");
                    assert_eq!(moved, 0);
                    // Confirm Phase 1 never ran: `epoch.digests` cached_blocks
                    // stayed empty/untouched.
                    assert_eq!(epoch.digests.lookup_cached_block_page(test_digest(1)), None);
                })
            })
            .collect();
        for h in handles {
            h.join().expect("rank thread");
        }
        let st = world.wide_rebalance().stats();
        assert_eq!(st.checks_total, 1, "Phase 0 must record exactly one check");
        assert_eq!(st.plans_total, 0);
        assert_eq!(st.migrations_total, 0);
    }

    #[test]
    fn two_phase_batched_cooldown_lock_and_selective_phase1_preserve_exact_plan() {
        let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("4-rank world");
        let rb = world.wide_rebalance();
        let dm = Arc::new(crate::dual_mode::runtime::DualModeWorldState::new(
            crate::dual_mode::DualModePolicy::for_narrow_lanes(4, 16),
        ));
        let policy = WideRebalancePolicy::default();
        let buckets = [1usize, 2, 4, 8, 16, 32, 64];

        // Record lane_uid=101 as recently migrated at step 96 (in cooldown at step 104).
        rb.record_lane_migrated(101, 1, 96);
        assert_eq!(rb.lane_last_migrated_step_for_epoch(101, 1, 104), Some(96));
        assert_eq!(rb.lane_last_migrated_step_for_epoch(102, 1, 104), None);

        let handles: Vec<_> = (0..4usize)
            .map(|rank| {
                let world = Arc::clone(&world);
                let dm = Arc::clone(&dm);
                std::thread::spawn(move || {
                    let rb = world.wide_rebalance();
                    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
                    serving.rank = rank;
                    serving.generation = 1;
                    serving.max_batch = 64;
                    serving.slot_lo = 65;
                    serving.slot_hi = 72;
                    serving.page_tokens = 128;
                    let pool = ember_core::PagePool::new(512);
                    serving.kv_pool = Some(pool.clone());
                    let lane_count = if rank == 0 { 17usize } else { 10usize };
                    let lives: Vec<Live> = (0..lane_count)
                        .map(|i| {
                            let uid = if rank == 0 && i == 0 {
                                101 // in per-lane cooldown
                            } else {
                                ((rank as u64) << 12) + i as u64 + 102
                            };
                            make_eligible_decode_lane(i as i64, uid, 512, &pool)
                        })
                        .collect();
                    let mut epoch = DualModeEpochState::new(
                        dm,
                        crate::serve::dp_ep_wave::dual_mode_step::NarrowGraphMenu::default(),
                    );
                    let aborted = || world.abort_reason().is_some();
                    let summary = rb.with_lane_last_migrated_map(|last_map| {
                        serving.build_wide_rebalance_summary_with_state_pool_rows(
                            &lives,
                            0,
                            128,
                            None,
                            last_map,
                            serving.generation,
                            104,
                            &policy,
                        )
                    });
                    // Lane 101 is in cooldown, so Phase 0 must count only the
                    // remaining 16 eligible lanes on rank 0 (and 10 elsewhere).
                    assert_eq!(
                        summary.eligible_decode_lanes,
                        if rank == 0 { 16 } else { 10 },
                        "Phase-0 eligible_decode_lanes must exclude per-lane cooldown"
                    );
                    let phase0 = rb
                        .exchange_summary_and_check(
                            rank, summary, &buckets, 1, 104, &policy, &aborted,
                        )
                        .expect("phase0");
                    assert!(phase0.triggered);
                    // Only rank 0 is overloaded (> 16), so ranks 1..3 skip candidate builds.
                    assert_eq!(phase0.is_source(rank), rank == 0);
                    assert_eq!(phase0.is_dst(rank), rank != 0);

                    let snap = serving.build_wide_rebalance_snapshot_for_phase0(
                        rb, &mut epoch, &lives, 104, 128, &policy, summary, phase0,
                    );
                    if rank != 0 {
                        assert!(snap.candidates.is_empty());
                    } else {
                        assert_eq!(snap.candidates.len(), 17);
                        assert_eq!(snap.candidates[0].last_migrated_step, Some(96));
                        assert_eq!(snap.candidates[1].last_migrated_step, None);
                    }
                    let plan = rb
                        .exchange_and_plan_inner(
                            rank, snap, &buckets, 1, 104, &policy, &aborted, false,
                        )
                        .expect("phase1")
                        .expect("BucketDrop 32 -> 16");
                    assert_eq!(plan.moves.len(), 1);
                    // Lane 101 is in cooldown so lane 103 must be chosen instead.
                    assert_ne!(plan.moves[0].lane_id, dual_mode_lane_id(0, 101));
                    assert_eq!(plan.moves[0].src_rank, 0);
                    assert_eq!(plan.moves[0].dst_rank, 1);
                })
            })
            .collect();
        for h in handles {
            h.join().expect("rank thread");
        }
        assert_eq!(
            rb.stats().checks_total,
            1,
            "Phase 0 + Phase 1 must increment checks_total exactly once"
        );
        assert_eq!(rb.stats().plans_total, 1);
    }

    #[test]
    #[ignore = "run with --release -- --ignored --nocapture for A/B wall-clock numbers"]
    fn bench_wide_rebalance_two_phase_vs_legacy_balanced_fleet() {
        let buckets = [1usize, 2, 4, 8, 16, 32, 64, 128, 256];
        let policy = WideRebalancePolicy::default();
        let page_tokens = 128usize;

        for &(lanes_per_rank, ctx_tokens, cached_entries, iters) in &[
            (32usize, 32_768usize, 64usize, 40usize),
            (128usize, 65_536usize, 128usize, 16usize),
            (256usize, 131_072usize, 256usize, 8usize),
        ] {
            let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(30))
                .expect("world");
            let dm = Arc::new(crate::dual_mode::runtime::DualModeWorldState::new(
                crate::dual_mode::DualModePolicy::for_narrow_lanes(4, 16),
            ));
            let rb = world.wide_rebalance();
            rb.record_lane_migrated(999_999, 1, 1);

            let mut serving = crate::serve::tests::replay_serving(false, &[], false);
            serving.rank = 0;
            serving.generation = 1;
            serving.max_batch = 256;
            serving.page_tokens = page_tokens;
            let blocks_per_lane = ctx_tokens / page_tokens;
            let pool = ember_core::PagePool::new(lanes_per_rank * blocks_per_lane + 256);
            serving.kv_pool = Some(pool.clone());

            // Seed resident cached entries so `(*resident_arc).clone()` reflects
            // realistic `BTreeSet<BlockDigest>` size in steady serving.
            for c in 0..cached_entries {
                let toks: Vec<u32> = (0..(16 * page_tokens) as u32)
                    .map(|i| ((c as u32) << 16) ^ i)
                    .collect();
                let entry = crate::serve::cache::CachedPrefix {
                    key: crate::prefix_cache::PackageIdentity::new(
                        crate::prefix_cache::PrefixIdentity {
                            tokens: toks.into(),
                            render: crate::prefix_cache::RenderIdentity {
                                style: 0,
                                thinking: false,
                            },
                            images: Vec::new(),
                            page_tokens: page_tokens as u32,
                        },
                    ),
                    slot: 100 + c as i64,
                    page_base: 0,
                    pages: (0..16).map(|p| (c * 16 + p) as i32).collect(),
                    lease: None,
                    stored_pages: 16,
                    page_count: 16,
                    snapshot_pages: 0..0,
                    in_use: false,
                    shared_readers: 0,
                    row_reuse_inflight: false,
                    poisoned: false,
                    host_origin: None,
                    writer: None,
                    seq: (c + 1) as u64,
                    last_used: (c + 1) as u64,
                    last_active_ms: 0,
                    arm: crate::prefix_cache::StateArm::Speculative,
                    chain: None,
                    link: None,
                };
                serving.cached.push_back(entry);
            }

            let lives: Vec<Live> = (0..lanes_per_rank)
                .map(|i| make_eligible_decode_lane(i as i64, i as u64 + 1, ctx_tokens, &pool))
                .collect();

            let mut epoch_legacy = DualModeEpochState::new(
                Arc::clone(&dm),
                crate::serve::dp_ep_wave::dual_mode_step::NarrowGraphMenu::default(),
            );
            let mut epoch_opt = DualModeEpochState::new(
                Arc::clone(&dm),
                crate::serve::dp_ep_wave::dual_mode_step::NarrowGraphMenu::default(),
            );

            // Warm both digest caches once so legacy measures steady-state cloning/locking,
            // not cold one-time hashing.
            let _ = serving.build_wide_rebalance_snapshot(
                rb,
                &mut epoch_legacy,
                &lives,
                8,
                0,
                page_tokens,
                &policy,
            );
            let _ = epoch_opt.digests.refresh_cached_with_peer(
                &serving.cached,
                &serving.peer_block_cache,
                page_tokens,
            );

            // Legacy per-rank check cost (snapshot build + BTreeSet clone + per-lane digest clone + locks + planner).
            let t0 = Instant::now();
            let mut legacy_sink = 0usize;
            for iter in 0..iters {
                let resident_arc = epoch_legacy.digests.refresh_cached_with_peer(
                    &serving.cached,
                    &serving.peer_block_cache,
                    page_tokens,
                );
                let cloned_resident: BTreeSet<BlockDigest> = (*resident_arc).clone();
                let occupied = occupied_request_slots(&lives, serving.max_batch).len();
                let mut cands = Vec::with_capacity(lanes_per_rank);
                for lane in &lives {
                    let Some((src_slot, consumed_tokens, total_pages)) =
                        serving.lane_candidate_admissible(lane, page_tokens, &policy)
                    else {
                        continue;
                    };
                    let lane_id = dual_mode_lane_id(0, lane.lane_uid);
                    let digs = epoch_legacy
                        .digests
                        .lane_block_digests_seeded_with_salt(
                            lane_id,
                            &lane.ids,
                            &lane.out,
                            consumed_tokens / page_tokens,
                            page_tokens,
                            &serving.cached,
                            lane.resume.prefix_slot,
                            lane.cache_salt,
                        )
                        .to_vec();
                    let last = rb.lane_last_migrated_step_for_epoch(
                        lane.lane_uid,
                        1,
                        16 + (iter as u64) * 8,
                    );
                    cands.push(MigrationCandidate {
                        lane_id,
                        src_slot,
                        consumed_tokens,
                        remaining_budget: lane_remaining_budget(lane),
                        penalties_active: false,
                        last_migrated_step: last,
                        whole_block_digests: digs,
                        total_pages,
                    });
                }
                legacy_sink =
                    legacy_sink.wrapping_add(cloned_resident.len() + cands.len() + occupied);
            }
            let legacy_us = (t0.elapsed().as_secs_f64() * 1.0e6) / (iters as f64);

            // New 2-phase per-rank check cost (summary build + wide_rebalance_phase0).
            let opt_iters = iters * 200;
            let t1 = Instant::now();
            let mut opt_sink = 0usize;
            for iter in 0..opt_iters {
                let sum = serving.build_wide_rebalance_summary(&lives, 0, page_tokens, &policy);
                let all = [
                    sum,
                    WideRankLoadSummary { rank: 1, ..sum },
                    WideRankLoadSummary { rank: 2, ..sum },
                    WideRankLoadSummary { rank: 3, ..sum },
                ];
                let p0 =
                    wide_rebalance_phase0(&all, &buckets, 16 + (iter as u64) * 8, None, &policy);
                opt_sink =
                    opt_sink.wrapping_add(usize::from(p0.triggered) + sum.free_request_slots);
            }
            let opt_us = (t1.elapsed().as_secs_f64() * 1.0e6) / (opt_iters as f64);

            eprintln!(
                "BENCH wide_rebalance C={} ({lanes_per_rank}/rank, {}k ctx, {} cached): \
                 legacy={legacy_us:.1} us/check, two_phase={opt_us:.2} us/check, \
                 speedup={:.1}x (sinks={legacy_sink}/{opt_sink})",
                lanes_per_rank * 4,
                ctx_tokens / 1024,
                cached_entries,
                legacy_us / opt_us.max(1e-6),
            );
        }
    }

    #[test]
    fn wide_rebalance_reclaims_warm_vram_idle_prefixes_without_false_kv_pressure_or_stage1b_abort()
    {
        use crate::prefix_cache::{PackageIdentity, PrefixIdentity, RenderIdentity, StateArm};
        use crate::serve::CachedPrefix;

        // 1. Single-tier warm KV pool (`free_pages == 0`): 8 pinned `in_use` pages
        //    + 2 unpinned `peer_block_cache` pages + 118 idle `self.cached` pages.
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.page_tokens = 128;
        serving.max_batch = 16;
        let pool = ember_core::PagePool::new(128);
        serving.kv_pool = Some(pool.clone());

        for k in 0..2u8 {
            let lease = pool.lease(1).expect("peer lease");
            let pid = lease.pages()[0] as u32;
            serving
                .peer_block_cache
                .insert([0xD0 + k; 16], pid, Some(lease));
        }
        let make_cached = |slot: i64, lease: ember_core::PageLease, in_use: bool, seq: u64| {
            let pages: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
            let count = pages.len();
            CachedPrefix {
                key: PackageIdentity::new(PrefixIdentity {
                    tokens: vec![(1000 + slot) as u32; count * 128].into(),
                    render: RenderIdentity {
                        style: 0,
                        thinking: false,
                    },
                    images: Vec::new(),
                    page_tokens: 128,
                }),
                slot,
                page_base: pages[0] as i64,
                pages,
                lease: Some(lease),
                stored_pages: count,
                page_count: count,
                snapshot_pages: 0..0,
                in_use,
                shared_readers: u32::from(in_use),
                row_reuse_inflight: false,
                poisoned: false,
                host_origin: None,
                writer: None,
                seq,
                last_used: seq,
                last_active_ms: 0,
                arm: StateArm::Speculative,
                chain: None,
                link: None,
            }
        };
        serving
            .cached
            .push_back(make_cached(10, pool.lease(8).expect("pinned"), true, 1));
        for idx in 0..5i64 {
            let pages = if idx == 4 { 22 } else { 24 };
            serving.cached.push_back(make_cached(
                11 + idx,
                pool.lease(pages).expect("idle"),
                false,
                2 + idx as u64,
            ));
        }
        assert_eq!(pool.free_pages(), 0);

        let policy = WideRebalancePolicy::default();
        let summary = serving.build_wide_rebalance_summary(&[], 0, 128, &policy);
        assert_eq!(
            summary.free_kv_pages, 120,
            "summary must include reclaimable peer_block_cache + idle SessionCache pages (excluding in_use)"
        );
        assert_eq!(summary.total_kv_pages, 128);
        assert!(
            summary.free_kv_bps() >= 9_000,
            "warm idle prefix cache must not false-trigger KvPressure (<1500 bps)"
        );

        let (_lease, dst_pages) = serving
            .reserve_wide_rebalance_dst_lease(2, 16, 777)
            .expect("Stage 1b dst lease must reclaim idle VRAM prefixes instead of aborting");
        assert_eq!(dst_pages.len(), 16);
        assert_eq!(
            pool.stats().refusals,
            0,
            "warm Stage 1b reclamation must never probe with doomed leases or increment pool refusals"
        );
        assert_eq!(
            serving.peer_block_cache.len(),
            0,
            "unpinned peer_block_cache must be reclaimed first"
        );
        assert!(
            serving.cached.iter().any(|e| e.slot == 10 && e.in_use),
            "pinned in_use prefix must never be evicted by Stage 1b reclamation"
        );

        // 2. Two-Tier VMM pool (16 VRAM + 32 Host-VMM):
        //    - OLDER idle Host-VMM `peer_block_cache` (2 pages) + OLDER idle
        //      Host-VMM `self.cached` prefix (`seq = 1`, `last_used = 1`, 14 pages)
        //    - NEWER unpinned VRAM `peer_block_cache` (2 pages) + 4 pinned VRAM
        //      + 10 idle VRAM `self.cached` prefixes (`seq = 10..12`, `last_used = 10..12`)
        //    Reclaiming VRAM for Stage 1b MUST reclaim strictly physical VRAM
        //    and leave `host_vmm_in_use` (and every older Host-VMM entry) intact.
        let mut tiered_serving = crate::serve::tests::replay_serving(false, &[], false);
        tiered_serving.page_tokens = 128;
        tiered_serving.max_batch = 16;
        let tiered_pool = ember_core::PagePool::with_tiers(
            16,
            32,
            ember_core::KvHygiene::Off,
            ember_core::PageAllocPolicy::default(),
        );
        tiered_serving.kv_pool = Some(tiered_pool.clone());
        // Insert OLDER Host-VMM peer blocks before NEWER VRAM peer blocks.
        for k in 0..2u8 {
            let hl = tiered_pool
                .lease_in_tier(ember_core::PageTier::HostVmm, 1)
                .expect("older host peer block");
            let pid = hl.pages()[0] as u32;
            assert!(pid >= 16);
            tiered_serving
                .peer_block_cache
                .insert([0xA0 + k; 16], pid, Some(hl));
        }
        for k in 0..2u8 {
            let vl = tiered_pool
                .lease_in_tier(ember_core::PageTier::Vram, 1)
                .expect("newer vram peer block");
            let pid = vl.pages()[0] as u32;
            assert!(pid < 16);
            tiered_serving
                .peer_block_cache
                .insert([0xB0 + k; 16], pid, Some(vl));
        }
        // Push OLDER idle Host-VMM cached prefix (`seq = 1`, `last_used = 1`)
        // ahead of pinned VRAM (`seq = 2`) and NEWER idle VRAM (`seq = 10..12`).
        tiered_serving.cached.push_back(make_cached(
            30,
            tiered_pool
                .lease_in_tier(ember_core::PageTier::HostVmm, 14)
                .expect("older idle host"),
            false,
            1,
        ));
        tiered_serving.cached.push_back(make_cached(
            20,
            tiered_pool
                .lease_in_tier(ember_core::PageTier::Vram, 4)
                .expect("pinned vram"),
            true,
            2,
        ));
        for (idx, pages) in [4usize, 4, 2].into_iter().enumerate() {
            tiered_serving.cached.push_back(make_cached(
                21 + idx as i64,
                tiered_pool
                    .lease_in_tier(ember_core::PageTier::Vram, pages)
                    .expect("newer idle vram"),
                false,
                10 + idx as u64,
            ));
        }
        assert_eq!(tiered_pool.tier_stats().vram_free, 0);
        assert_eq!(tiered_pool.tier_stats().host_vmm_in_use, 16);
        assert_eq!(tiered_pool.tier_stats().host_vmm_free, 16);

        let tsum = tiered_serving.build_wide_rebalance_summary(&[], 0, 128, &policy);
        assert_eq!(
            tsum.free_kv_pages, 12,
            "Two-Tier VMM summary must count strictly idle VRAM pages (2 peer + 10 cached, never Host-VMM)"
        );
        assert_eq!(tsum.total_kv_pages, 16);

        let host_in_use_before = tiered_pool.tier_stats().host_vmm_in_use;
        let (vram_dst, vram_pages) = tiered_serving
            .reserve_wide_rebalance_dst_lease(3, 8, 778)
            .expect("8-page VRAM dst lease must reclaim newer idle VRAM pages without touching older Host-VMM");
        assert!(vram_pages.iter().all(|&p| p < 16));
        assert_eq!(
            tiered_pool.tier_stats().host_vmm_in_use,
            host_in_use_before,
            "Two-Tier VMM Stage 1b reclamation must NEVER evict older Host-NUMA VMM prefixes or peer blocks"
        );
        assert!(
            tiered_serving.cached.iter().any(|e| e.slot == 30),
            "older idle Host-VMM cached prefix (slot 30, seq=1) must remain resident"
        );
        assert!(
            tiered_serving
                .peer_block_cache
                .lookup_page([0xA0; 16])
                .is_some()
                && tiered_serving
                    .peer_block_cache
                    .lookup_page([0xA1; 16])
                    .is_some(),
            "older Host-VMM peer_block_cache entries must remain resident"
        );
        assert!(
            tiered_serving
                .peer_block_cache
                .lookup_page([0xB0; 16])
                .is_none()
                && tiered_serving
                    .peer_block_cache
                    .lookup_page([0xB1; 16])
                    .is_none(),
            "newer VRAM peer_block_cache entries must be reclaimed first"
        );
        // Only 4 idle VRAM pages remain (2 free + 2 idle cached); requesting 8 more
        // must fail closed without touching Host-VMM.
        assert!(tiered_serving
            .reserve_wide_rebalance_dst_lease(4, 8, 779)
            .is_err());
        assert_eq!(
            tiered_pool.stats().refusals,
            0,
            "Two-Tier VMM warm reclamation and fail-closed headroom decline must never increment pool refusals"
        );
        assert_eq!(tiered_pool.tier_stats().host_vmm_in_use, host_in_use_before);
        drop(vram_dst);
    }

    #[test]
    fn wide_rebalance_world_tracks_per_reason_plans_and_migrations() {
        let rb = WideRebalanceWorld::new(4, Duration::from_secs(1));
        rb.record_commit(
            0,
            1,
            100,
            WideRebalanceReason::BucketDrop {
                bucket_before: 16,
                bucket_after: 8,
            },
            3,
        );
        rb.record_commit(
            0,
            1,
            108,
            WideRebalanceReason::BucketDropProgress {
                bucket_before: 128,
                target_bucket: 64,
            },
            12,
        );
        rb.record_commit(
            0,
            1,
            116,
            WideRebalanceReason::PrefillEvacuation { prefill_rank: 1 },
            2,
        );
        rb.record_commit(
            0,
            1,
            124,
            WideRebalanceReason::KvPressure { pressured_rank: 2 },
            1,
        );
        let st = rb.stats();
        assert_eq!(st.migrations_total, 18);
        assert_eq!(st.migrations_by_reason, [3, 12, 2, 1]);
        assert_eq!(
            st.migrations_by_reason.iter().sum::<u64>(),
            st.migrations_total
        );
    }

    #[test]
    fn wide_rebalance_summary_tracks_remaining_collective_prefill_tokens_across_chunks() {
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.max_batch = 32;
        serving.page_tokens = 128;
        let pool = ember_core::PagePool::new(1024);
        serving.kv_pool = Some(pool.clone());
        let policy = WideRebalancePolicy::default();

        // 16,896-token prompt staged as init1 + 4x prefill4096 + terminal_prefill512 + snapshot1.
        let mut lane = make_eligible_decode_lane(0, 901, 16_896, &pool);
        let mk_rep =
            |graph: &str, start: usize, end: usize, seq: i64| crate::contract_stage::Report {
                graph: graph.to_string(),
                bytes: 64,
                skipped: Vec::new(),
                sample: graph.starts_with("terminal_"),
                pending_input: false,
                prompt_start: start,
                prompt_end: end,
                frame: 0,
                sequence: seq,
                boundary: None,
            };
        let mut prefill = Serving::scripted_prefill_ladder(&lane);
        prefill.reports = vec![
            mk_rep("init1", 0, 0, 1),
            mk_rep("prefill4096", 0, 4096, 2),
            mk_rep("prefill4096", 4096, 8192, 3),
            mk_rep("prefill4096", 8192, 12288, 4),
            mk_rep("prefill4096", 12288, 16384, 5),
            mk_rep("terminal_prefill512", 16384, 16896, 6),
            mk_rep("snapshot1", 0, 0, 7),
        ];
        prefill.next = 0;
        lane.prefill = Some(Box::new(prefill));

        // Before any chunk runs: full 16,896 collective prefill tokens remain.
        let sum0 =
            serving.build_wide_rebalance_summary(std::slice::from_ref(&lane), 0, 128, &policy);
        assert_eq!(sum0.queued_prefill_tokens, 16_896);

        // After 3 chunks complete (`next = 4`): 4,096 + 512 = 4,608 remain (>= 4,096).
        lane.prefill.as_mut().unwrap().next = 4;
        let sum4 =
            serving.build_wide_rebalance_summary(std::slice::from_ref(&lane), 0, 128, &policy);
        assert_eq!(sum4.queued_prefill_tokens, 4_608);

        // Only the 512-token terminal chunk remains (`next = 5`): 512 < 4,096 so
        // late-stage prefill no longer false-triggers PrefillEvacuation.
        lane.prefill.as_mut().unwrap().next = 5;
        let sum5 =
            serving.build_wide_rebalance_summary(std::slice::from_ref(&lane), 0, 128, &policy);
        assert_eq!(sum5.queued_prefill_tokens, 512);

        // Only trailing rank-local snapshot1 remains (`next = 6`): 0 collective tokens left.
        lane.prefill.as_mut().unwrap().next = 6;
        let sum6 =
            serving.build_wide_rebalance_summary(std::slice::from_ref(&lane), 0, 128, &policy);
        assert_eq!(sum6.queued_prefill_tokens, 0);
    }

    #[test]
    fn wide_rebalance_summary_excludes_host_return_pending_lanes_from_demand() {
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.max_batch = 16;
        serving.page_tokens = 128;
        let pool = ember_core::PagePool::new(256);
        serving.kv_pool = Some(pool.clone());
        let policy = WideRebalancePolicy::default();

        let decode_lane = make_eligible_decode_lane(0, 301, 256, &pool);
        let mut pending_decode = make_eligible_decode_lane(1, 302, 256, &pool);
        pending_decode.resume.prefix_slot = crate::serve::lanes::HOST_RETURN_PENDING_SLOT;
        pending_decode.resume.snapshot_slot = crate::serve::lanes::HOST_RETURN_PENDING_SLOT;
        let mut pending_prefill = make_eligible_decode_lane(2, 303, 2048, &pool);
        pending_prefill.resume.prefix_slot = crate::serve::lanes::HOST_RETURN_PENDING_SLOT;
        pending_prefill.resume.snapshot_slot = crate::serve::lanes::HOST_RETURN_PENDING_SLOT;
        pending_prefill.prefill =
            Some(Box::new(Serving::scripted_prefill_ladder(&pending_prefill)));

        let lives = [decode_lane, pending_decode, pending_prefill];
        let summary = serving.build_wide_rebalance_summary(&lives, 0, 128, &policy);
        assert_eq!(summary.active_decode_lanes, 1);
        assert_eq!(summary.eligible_decode_lanes, 1);
        assert_eq!(summary.queued_prefill_tokens, 0);
        // Pending host-return lanes still occupy their physical request slots.
        assert_eq!(summary.free_request_slots, 13);
    }

    #[test]
    fn wide_rebalance_dedups_against_active_live_decode_lane_vram_blocks_and_excludes_host_vmm_and_images(
    ) {
        use crate::dual_mode::digest_cache::DualModeDigestCache;
        use crate::session_cache::BlockChain;

        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.rank = 1;
        serving.page_tokens = 128;
        serving.max_batch = 16;
        // Two-tier VMM pool: 16 physical VRAM pages (0..16) + 16 Host-VMM pages (16..32).
        let pool = ember_core::PagePool::with_tiers(
            16,
            16,
            ember_core::KvHygiene::Off,
            ember_core::PageAllocPolicy::default(),
        );
        serving.kv_pool = Some(pool.clone());

        // Shared 4-block (512-token) system preamble held ONLY by active live decode
        // lanes on dst_rank (`self.cached` and `self.peer_block_cache` are both empty!).
        let shared_tokens: Vec<u32> = (0..512u32).map(|i| 5000 + i).collect();
        let shared_digests = BlockChain::new(128, [0u8; 32], &shared_tokens)
            .hashes()
            .to_vec();
        assert_eq!(shared_digests.len(), 4);

        // Live lane A: active text decode lane with blocks 0..2 in physical VRAM (<16)
        // and blocks 2..4 in Host-NUMA VMM (>=16).
        let vram_lease_a = pool
            .lease_in_tier(ember_core::PageTier::Vram, 2)
            .expect("vram lease a");
        let host_lease_a = pool
            .lease_in_tier(ember_core::PageTier::HostVmm, 2)
            .expect("host lease a");
        let vram_p0 = vram_lease_a.pages()[0] as u32;
        let vram_p1 = vram_lease_a.pages()[1] as u32;
        let host_p2 = host_lease_a.pages()[0] as u32;
        let host_p3 = host_lease_a.pages()[1] as u32;
        let (sa, _ca) = loopback_pair();
        let mut live_a = test_live(crate::serve::NetConn::new(sa));
        live_a.lane_uid = 801;
        live_a.slot = 0;
        live_a.state_slot = 1;
        live_a.ids = Arc::new(shared_tokens.clone());
        live_a.generated = 1;
        live_a.budget = 64;
        live_a.pending = 7;
        live_a.pages = vec![
            vram_p0 as i32,
            vram_p1 as i32,
            host_p2 as i32,
            host_p3 as i32,
        ];
        live_a.pool_lease = Some(vram_lease_a);

        // Live lane B: multimodal (`had_images = true`) lane holding block 2 in VRAM —
        // MUST be excluded so image-embedded KV pages are never aliased to text digests.
        let vram_lease_b = pool
            .lease_in_tier(ember_core::PageTier::Vram, 4)
            .expect("vram lease b");
        let (sb, _cb) = loopback_pair();
        let mut live_img = test_live(crate::serve::NetConn::new(sb));
        live_img.lane_uid = 802;
        live_img.slot = 1;
        live_img.state_slot = 2;
        live_img.ids = Arc::new(shared_tokens);
        live_img.generated = 1;
        live_img.budget = 64;
        live_img.pending = 8;
        live_img.had_images = true;
        live_img.pages = vram_lease_b.pages().iter().map(|&p| p as i32).collect();
        live_img.pool_lease = Some(vram_lease_b);

        let lives = [live_a, live_img];

        // 1. Phase-1 snapshot advertises VRAM blocks 0..2 from active text live_a,
        //    excludes Host-VMM blocks 2..4, and excludes multimodal live_img.
        let world =
            RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5)).expect("world");
        let dm = Arc::new(crate::dual_mode::runtime::DualModeWorldState::new(
            crate::dual_mode::DualModePolicy::for_narrow_lanes(4, 16),
        ));
        let mut epoch = DualModeEpochState::new(
            dm,
            crate::serve::dp_ep_wave::dual_mode_step::NarrowGraphMenu::default(),
        );
        let policy = WideRebalancePolicy::default();
        let snap = serving.build_wide_rebalance_snapshot(
            world.wide_rebalance(),
            &mut epoch,
            &lives,
            16,
            0,
            128,
            &policy,
        );
        assert!(snap.resident_digests.contains(&shared_digests[0]));
        assert!(snap.resident_digests.contains(&shared_digests[1]));
        assert!(
            !snap.resident_digests.contains(&shared_digests[2]),
            "Host-VMM block 2 on live_a and multimodal block 2 on live_img must not be advertised"
        );
        assert!(!snap.resident_digests.contains(&shared_digests[3]));

        // 2. Stage-2 resolver maps blocks 0..2 directly to live_a's VRAM pages,
        //    respects `dst_leased_pages`, and excludes Host-VMM + multimodal blocks.
        let mut digest_cache = DualModeDigestCache::default();
        let resolved = serving.resolve_wide_rebalance_dst_resident_pages(
            &mut digest_cache,
            &lives,
            &shared_digests,
            &BTreeSet::new(),
            true,
        );
        assert_eq!(resolved.get(&shared_digests[0]), Some(&vram_p0));
        assert_eq!(resolved.get(&shared_digests[1]), Some(&vram_p1));
        assert_eq!(resolved.get(&shared_digests[2]), None);
        assert_eq!(resolved.get(&shared_digests[3]), None);

        let exclude_p0: BTreeSet<u32> = [vram_p0].into_iter().collect();
        let resolved_ex = serving.resolve_wide_rebalance_dst_resident_pages(
            &mut digest_cache,
            &lives,
            &shared_digests,
            &exclude_p0,
            false,
        );
        assert_eq!(resolved_ex.get(&shared_digests[0]), None);
        assert_eq!(resolved_ex.get(&shared_digests[1]), Some(&vram_p1));
        drop(host_lease_a);
    }

    #[test]
    fn wide_rebalance_borrows_idle_overflow_transfer_row_when_hot_ring_is_pinned_and_preserves_boot_reservation(
    ) {
        use crate::prefix_cache::{PackageIdentity, PrefixIdentity, RenderIdentity, StateArm};
        use crate::serve::snapshot_overflow::SnapshotOverflow;
        use crate::serve::CachedPrefix;

        // Reproduce live DSV4.1 Flash (`--max-batch 256`):
        // - live execution rows `1..=256` (`live_state_slot(256) == 257`)
        // - 7 physical hot snapshot rows `[257..=263]`
        // - 1 carved overflow transfer row `264` permanently held in `reserved_snapshots`
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.rank = 0;
        serving.max_batch = 256;
        serving.page_tokens = 128;
        serving.slot_lo = 257;
        serving.slot_hi = 263;
        let transfer_row = 264i64;
        serving.reserved_snapshots.insert(transfer_row);
        let overflow =
            SnapshotOverflow::new(16, 16, 264, &[transfer_row], 4096).expect("overflow tier");
        serving.overflow = Some(overflow);

        // Pin all 7 physical hot snapshot rows `[257..=263]` as `in_use`
        // (matching `c4b6b40f8` under 147-191 live prefix tickets).
        for (idx, slot) in (257i64..=263i64).enumerate() {
            serving.cached.push_back(CachedPrefix {
                key: PackageIdentity::new(PrefixIdentity {
                    tokens: vec![(9000 + idx) as u32; 128].into(),
                    render: RenderIdentity {
                        style: 0,
                        thinking: false,
                    },
                    images: Vec::new(),
                    page_tokens: 128,
                }),
                slot,
                page_base: idx as i64,
                pages: vec![idx as i32],
                lease: None,
                stored_pages: 1,
                page_count: 1,
                snapshot_pages: 0..0,
                in_use: true,
                shared_readers: 1,
                row_reuse_inflight: false,
                poisoned: false,
                host_origin: None,
                writer: None,
                seq: (idx + 1) as u64,
                last_used: (idx + 1) as u64,
                last_active_ms: 0,
                arm: StateArm::Speculative,
                chain: None,
                link: None,
            });
        }

        // With all 7 hot rows pinned and overflow `transfer_row` idle, available_tx_rows == 1.
        assert_eq!(
            serving.count_wide_rebalance_available_tx_rows(&[], Some(265)),
            1
        );

        let dm = Arc::new(crate::dual_mode::runtime::DualModeWorldState::new(
            crate::dual_mode::DualModePolicy::for_narrow_lanes(4, 16),
        ));
        let mut epoch = DualModeEpochState::new(
            dm,
            crate::serve::dp_ep_wave::dual_mode_step::NarrowGraphMenu::default(),
        );
        let mut reserved_tx_rows = Vec::new();
        let mut borrowed_overflow_scratch = None;

        // First allocation falls back cleanly to carved `transfer_row = 264`.
        let row = serving
            .alloc_wide_rebalance_transfer_snapshot_row(
                &[],
                &mut epoch,
                &[],
                Some(265),
                &mut reserved_tx_rows,
                &mut borrowed_overflow_scratch,
            )
            .expect("must fall back to idle carved overflow transfer_row when hot ring is pinned");
        assert_eq!(row, transfer_row as usize);
        assert_eq!(borrowed_overflow_scratch, Some(transfer_row));
        assert!(
            reserved_tx_rows.is_empty(),
            "borrowed overflow transfer_row must NOT enter reserved_tx_rows"
        );
        assert!(!serving.overflow.as_ref().unwrap().scratch_available());
        assert_eq!(
            serving.count_wide_rebalance_available_tx_rows(&[], Some(265)),
            0,
            "while transfer_row is held, available_tx_rows must report 0"
        );

        // Second concurrent allocation while transfer_row is held fails closed.
        assert!(serving
            .alloc_wide_rebalance_transfer_snapshot_row(
                &[],
                &mut epoch,
                &[],
                Some(265),
                &mut reserved_tx_rows,
                &mut borrowed_overflow_scratch,
            )
            .is_err());

        // Release restores scratch availability AND preserves permanent boot reservation.
        serving.release_wide_rebalance_transfer_rows(
            &reserved_tx_rows,
            borrowed_overflow_scratch.take(),
        );
        assert!(serving.overflow.as_ref().unwrap().scratch_available());
        assert!(
            serving.reserved_snapshots.contains(&transfer_row),
            "releasing borrowed overflow scratch must NEVER remove permanent boot reservation"
        );
        assert_eq!(
            serving.count_wide_rebalance_available_tx_rows(&[], Some(265)),
            1
        );
    }

    #[test]
    fn wide_rebalance_abort_cooldown_prevents_tight_spin_abort_loop() {
        let rb = WideRebalanceWorld::new(4, Duration::from_secs(1));
        assert_eq!(rb.last_rebalance_step_for_epoch(1, 32), None);

        // Non-rank-0 calls are no-ops; rank 0 sets the epoch/step cooldown.
        rb.record_abort_cooldown(1, 1, 32);
        assert_eq!(rb.last_rebalance_step_for_epoch(1, 32), None);
        rb.record_abort_cooldown(0, 1, 32);
        assert_eq!(rb.last_rebalance_step_for_epoch(1, 40), Some(32));

        // Phase-0 evaluation at step 40 (`40 - 32 = 8 < 16`) short-circuits under cooldown.
        let policy = WideRebalancePolicy::default();
        let buckets = [1usize, 2, 4, 8, 16, 32, 64];
        let mk = |rank: usize, active: usize| WideRankLoadSummary {
            rank,
            active_decode_lanes: active,
            eligible_decode_lanes: active,
            queued_prefill_tokens: 0,
            free_kv_pages: 4000,
            total_kv_pages: 8000,
            free_request_slots: 64 - active,
            request_slot_capacity: 64,
            available_tx_rows: 1,
        };
        let summaries = [mk(0, 17), mk(1, 10), mk(2, 10), mk(3, 10)];
        assert!(
            !wide_rebalance_phase0(
                &summaries,
                &buckets,
                40,
                rb.last_rebalance_step_for_epoch(1, 40),
                &policy,
            )
            .triggered,
            "Phase 0 must respect abort cooldown within cooldown_rounds"
        );
        assert!(
            wide_rebalance_phase0(
                &summaries,
                &buckets,
                48,
                rb.last_rebalance_step_for_epoch(1, 48),
                &policy,
            )
            .triggered,
            "Phase 0 must resume once cooldown_rounds have elapsed"
        );
    }
}
