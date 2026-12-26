//! Lockstep multi-rank online adaptive shadow-expert P2P refresh coordinator
//! (`david/ember#2516`, `c140738`).
//!
//! Coordinates all `W` DP-EP rank threads at synchronized quiescent Wide wave
//! boundaries (`wide_step % SHADOW_REFRESH_CHECK_INTERVAL == 0`) to turn static
//! export-time `--ep-shadow-experts` slots into live workload-adaptive hot-expert
//! caches over PCIe BAR1 P2P (`cuMemcpyPeerAsync`) with **zero graph recapture**,
//! **zero repackage**, and **zero torn-weight exposure**:
//!
//! 1. **Barrier 0 (synchronized drain + plan):** Every rank drains any unread
//!    in-graph observer deltas into [`DualModeWorldState`]. The final arriving
//!    rank flushes each `(layer, rank)` staging histogram into
//!    [`ShadowEplbController::observe_routing_window`], calls
//!    [`ShadowEplbController::plan_refresh`], updates the `--ep-shadow=auto`
//!    duty-cycle gate (`*sample_gate`), and broadcasts one deterministic
//!    [`ShadowRefreshRound`] to all `W` ranks.
//! 2. **Phase 0b + Barrier 1 (quiesce overwritten slots):** Before any weight
//!    byte is overwritten, every rank fences its model stream and clears only
//!    overwritten occupied target slots to `-1` in `shadow_local_expert_id`
//!    (rolling back cleanly if any rank fails Phase 0b).
//! 3. **Phase 1 & 2 + Barrier 2 (parallel multi-rank P2P copy + fence):** All
//!    `W` destination ranks execute `cuMemcpyPeerAsync` concurrently on their
//!    pre-created boot `shadow_stream` (reading immutable native slots
//!    `0..local_experts` from each expert's owner rank across all weight/scale
//!    planes), fence `shadow_stream`, and gate on an all-or-nothing barrier.
//! 4. **Phase 3 + Barrier 3 (atomic redirect table commit):** Only when all `W`
//!    ranks pass Phase 1 & 2 does each rank upload its updated `1.5 KiB`
//!    `int32[total_experts]` redirect tables (same-stream copies share fences),
//!    committing controller state if all ranks succeed or rolling back to the
//!    quiesced Phase-0b tables on any failure.

use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Result};
use ember_cuda::Cuda;

use super::runtime::{DualModeWorldState, ShadowRefreshPlanDecision};
use super::shadow_eplb::{
    encode_shadow_table_upload, EpShadowMode, ShadowQuiescePatch, ShadowRankMemoryTable,
    ShadowRefreshPlan, ShadowRefreshReceipt,
};
use super::shadow_probe::ShadowProbeDrain;

/// Synchronized Wide-step cadence for lockstep shadow-EPLB drain and refresh.
/// At ~20 Wide waves/s (`C64..C512`), 32 steps ≈ 1.5 s per refresh check.
pub(crate) const SHADOW_REFRESH_CHECK_INTERVAL: u64 = 32;

/// Consecutive empty refresh plans after at least one applied swap before
/// `--ep-shadow=auto` enters duty-cycle sleep (`*sample_gate = 0`).
const AUTO_DUTY_CONVERGED_EMPTY_STREAK: u64 = 2;

/// Consecutive empty refresh plans with zero applied swaps before
/// `--ep-shadow=auto` enters duty-cycle sleep (e.g., static picks already match
/// live traffic).
const AUTO_DUTY_IDLE_EMPTY_STREAK: u64 = 4;

/// Number of check intervals (`7 * 32 = 224` Wide steps ≈ 10 s) spent with
/// `*sample_gate = 0` between 32-step monitoring windows in `--ep-shadow=auto`.
const AUTO_DUTY_SLEEP_CHECKS: u64 = 7;

/// Consecutive failed refresh attempts before the coordinator stops issuing
/// further P2P copies and stays safely on whatever tables are currently live.
const MAX_CONSECUTIVE_REFRESH_FAILURES: u32 = 3;

/// Default barrier timeout for lockstep shadow refresh exchanges.
pub(crate) const SHADOW_REFRESH_BARRIER_TIMEOUT: Duration = Duration::from_secs(10);

/// Abortable epoch-stamped rank exchange modeled on `WideRebalanceWorld`'s
/// `RankExchange<T>` so a world abort or rank fault never deadlocks peers.
struct ShadowRankExchange<T> {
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

/// Remove a rank's still-pending input when its wait is abandoned. Without
/// this, a non-fatal caller retry hits `duplicate arrival` forever while the
/// other ranks can complete the abandoned epoch using the withdrawn value.
fn withdraw_pending_slot<T>(slots: &mut [Option<T>], arrived: &mut usize, rank: usize) {
    if slots[rank].take().is_some() {
        *arrived = arrived.saturating_sub(1);
    }
}

impl<T> ShadowRankExchange<T> {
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
        ensure!(
            rank < self.world_size,
            "shadow_refresh exchange rank {rank} out of bounds (world={})",
            self.world_size
        );
        ensure!(
            st.slots[rank].is_none(),
            "shadow_refresh exchange duplicate arrival from rank {rank} in epoch {my_epoch}"
        );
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
                let state = &mut *st;
                withdraw_pending_slot(&mut state.slots, &mut state.arrived, rank);
                bail!("shadow_refresh exchange aborted on rank {rank} while waiting for peers");
            }
            let now = Instant::now();
            if now >= deadline {
                let state = &mut *st;
                withdraw_pending_slot(&mut state.slots, &mut state.arrived, rank);
                bail!(
                    "shadow_refresh exchange timed out on rank {rank} after {:?} (epoch {my_epoch})",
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

impl ShadowRankExchange<bool> {
    /// A rank without local patches must still learn about a failed peer.
    fn confirm_repair(
        &self,
        rank: usize,
        repaired: bool,
        aborted: &dyn Fn() -> bool,
        phase: &str,
    ) -> Result<()> {
        let votes = self.exchange(rank, repaired, aborted)?;
        if let Some(peer) = votes.iter().position(|&ok| !ok) {
            bail!("shadow refresh {phase} rollback unconfirmed on rank {peer}");
        }
        Ok(())
    }
}

/// Abortable epoch-stamped exchange where the last arriving rank computes one
/// shared decision `R` from all `W` rank inputs and broadcasts `Arc<R>`.
struct ShadowReduceExchange<T, R> {
    world_size: usize,
    timeout: Duration,
    state: Mutex<ReduceState<T, R>>,
    cv: Condvar,
}

struct ReduceState<T, R> {
    epoch: u64,
    slots: Vec<Option<T>>,
    arrived: usize,
    completed_epoch: u64,
    completed: Option<Arc<R>>,
}

impl<T, R> ShadowReduceExchange<T, R> {
    fn new(world_size: usize, timeout: Duration) -> Self {
        let w = world_size.max(1);
        Self {
            world_size: w,
            timeout,
            state: Mutex::new(ReduceState {
                epoch: 0,
                slots: (0..w).map(|_| None).collect(),
                arrived: 0,
                completed_epoch: 0,
                completed: None,
            }),
            cv: Condvar::new(),
        }
    }

    fn exchange_and_reduce(
        &self,
        rank: usize,
        value: T,
        aborted: &dyn Fn() -> bool,
        reduce: impl FnOnce(Vec<T>) -> R,
    ) -> Result<Arc<R>> {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let my_epoch = st.epoch.saturating_add(1);
        ensure!(
            rank < self.world_size,
            "shadow_refresh reduce rank {rank} out of bounds (world={})",
            self.world_size
        );
        ensure!(
            st.slots[rank].is_none(),
            "shadow_refresh reduce duplicate arrival from rank {rank} in epoch {my_epoch}"
        );
        st.slots[rank] = Some(value);
        st.arrived += 1;

        if st.arrived == self.world_size {
            let mut inputs = Vec::with_capacity(self.world_size);
            for slot in &mut st.slots {
                inputs.push(slot.take().expect("all W slots populated"));
            }
            let reduced = Arc::new(reduce(inputs));
            st.arrived = 0;
            st.epoch = my_epoch;
            st.completed_epoch = my_epoch;
            st.completed = Some(Arc::clone(&reduced));
            self.cv.notify_all();
            return Ok(reduced);
        }

        let deadline = Instant::now() + self.timeout;
        while st.completed_epoch < my_epoch {
            if aborted() {
                let state = &mut *st;
                withdraw_pending_slot(&mut state.slots, &mut state.arrived, rank);
                bail!("shadow_refresh reduce aborted on rank {rank} while waiting for peers");
            }
            let now = Instant::now();
            if now >= deadline {
                let state = &mut *st;
                withdraw_pending_slot(&mut state.slots, &mut state.arrived, rank);
                bail!(
                    "shadow_refresh reduce timed out on rank {rank} after {:?} (epoch {my_epoch})",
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

/// Shared decision broadcast from Barrier 0 to all `W` ranks.
#[derive(Debug)]
pub(crate) enum ShadowRefreshRound {
    /// No swaps proposed (or circuit breaker tripped); apply `next_sample_enabled`.
    Skip { next_sample_enabled: bool },
    /// Execute a validated 4-phase atomic multi-rank P2P shadow refresh.
    Execute {
        plan: ShadowRefreshPlan,
        quiesce_patches: Vec<ShadowQuiescePatch>,
        pre_phase3_tables: super::shadow_eplb::ShadowRollbackTables,
        next_sample_enabled: bool,
    },
}

/// Only a failed planning exchange is known to precede all device writes.
#[derive(Debug)]
pub(crate) struct ShadowPlanSkipped;

impl std::fmt::Display for ShadowPlanSkipped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("shadow refresh planning exchange failed")
    }
}

/// Outcome returned on each rank from [`execute_shadow_refresh_step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ShadowRefreshStepOutcome {
    /// Desired value of this rank's 4-byte device `sample_gate` after the step.
    pub(crate) next_sample_enabled: bool,
    /// `Some(receipt)` when a refresh plan committed cleanly across all `W` ranks.
    pub(crate) committed: Option<ShadowRefreshReceipt>,
    /// True if a refresh attempt failed safely and rolled back without aborting serving.
    pub(crate) rolled_back: bool,
    /// Wall-clock duration of the multi-rank P2P refresh in microseconds (`0` on skip).
    pub(crate) elapsed_us: u64,
}

/// A rank owns the encoded tables until both publication fences have run.
pub(crate) struct ShadowTableUpload {
    stream: u64,
    table_va: u64,
    bytes: Vec<u8>,
}

// Only synchronous H2D copies: pageable source buffers must never escape.
// Preserve per-table ordering for mixed streams and empty tables.
fn publish_tables(
    uploads: &[ShadowTableUpload],
    mut sync: impl FnMut(u64) -> Result<()>,
    mut copy: impl FnMut(u64, &[u8]) -> Result<()>,
) -> Result<()> {
    let Some(first) = uploads.first() else {
        return Ok(());
    };
    let shared = uploads
        .iter()
        .all(|u| u.stream == first.stream && !u.bytes.is_empty());
    for batch in uploads.chunks(if shared { uploads.len() } else { 1 }) {
        let stream = batch[0].stream;
        sync(stream)?;
        let copied = batch.iter().try_for_each(|u| copy(u.table_va, &u.bytes));
        // Attempt both fences even on a partial submit or failing default fence.
        let default_fence = sync(0);
        let binding_fence = if stream != 0 { sync(stream) } else { Ok(()) };
        copied.and(default_fence).and(binding_fence)?;
    }
    Ok(())
}

/// Device-operation seam for one rank's local half of the distributed 4-phase
/// shadow refresh (zero `unsafe`; implemented by both real `Cuda` and multi-rank
/// CPU mock tests).
pub(crate) trait ShadowRankDeviceOps {
    /// Ensure all prior model graph launches on this rank's execution stream
    /// have completed before any shadow table or weight slot is mutated.
    fn sync_model_stream(&self) -> Result<()>;

    fn upload_tables(&self, uploads: &[ShadowTableUpload]) -> Result<()>;

    /// Enqueue one async PCIe BAR1 P2P plane copy onto `stream`.
    fn copy_peer_async(
        &self,
        stream: u64,
        dst_va: u64,
        dst_ctx: u64,
        src_va: u64,
        src_ctx: u64,
        bytes: usize,
    ) -> Result<()>;

    /// Synchronize `stream` so all enqueued copies are HBM-visible.
    fn stream_sync(&self, stream: u64) -> Result<()>;

    /// Synchronous D2H read of a tiny rank-local slice (`184 B` W13 / `92 B` W2
    /// CSF `page_bases` rebase bounce).
    fn read_device_bytes(&self, src_va: u64, dst: &mut [u8]) -> Result<()>;

    /// Synchronous H2D write of a tiny rank-local slice (rebased CSF `page_bases`).
    fn write_device_bytes(&self, dst_va: u64, src: &[u8]) -> Result<()>;

    /// Upload one `int32[total_experts]` redirect table to `table_va` and fence
    /// so subsequent graph launches see the updated mapping.
    fn upload_table(&self, stream: u64, table_va: u64, bytes: &[u8]) -> Result<()>;
}

/// Production [`ShadowRankDeviceOps`] backed by one rank's [`ember_cuda::Cuda`].
pub(crate) struct CudaShadowRankDevice<'a> {
    cuda: &'a Cuda,
    readback: crate::session::readback::Device<'a>,
    model_stream: u64,
}

impl<'a> CudaShadowRankDevice<'a> {
    pub(crate) fn new(
        cuda: &'a Cuda,
        readback: crate::session::readback::Device<'a>,
        model_stream: u64,
    ) -> Self {
        Self {
            cuda,
            readback,
            model_stream,
        }
    }
}

impl ShadowRankDeviceOps for CudaShadowRankDevice<'_> {
    fn sync_model_stream(&self) -> Result<()> {
        self.cuda.stream_sync(self.model_stream)
    }

    fn upload_tables(&self, uploads: &[ShadowTableUpload]) -> Result<()> {
        publish_tables(
            uploads,
            |stream| self.cuda.stream_sync(stream),
            |va, bytes| self.cuda.copy_htod(va, bytes),
        )
    }

    fn copy_peer_async(
        &self,
        stream: u64,
        dst_va: u64,
        dst_ctx: u64,
        src_va: u64,
        src_ctx: u64,
        bytes: usize,
    ) -> Result<()> {
        self.cuda
            .copy_peer_async(stream, dst_va, dst_ctx, src_va, src_ctx, bytes)
    }

    fn stream_sync(&self, stream: u64) -> Result<()> {
        self.cuda.stream_sync(stream)
    }

    fn read_device_bytes(&self, src_va: u64, dst: &mut [u8]) -> Result<()> {
        let stream = super::shadow_probe::readback_stream(self.model_stream);
        self.readback.read_on(
            crate::session::readback::Site::SchedulerBytes,
            stream,
            dst,
            src_va,
        )
    }

    fn write_device_bytes(&self, dst_va: u64, src: &[u8]) -> Result<()> {
        self.cuda.copy_htod(dst_va, src)
    }

    fn upload_table(&self, stream: u64, table_va: u64, bytes: &[u8]) -> Result<()> {
        self.cuda.stream_sync(stream)?;
        self.cuda.copy_htod(table_va, bytes)?;
        self.cuda.stream_sync(0)?;
        if stream != 0 {
            self.cuda.stream_sync(stream)?;
        }
        Ok(())
    }
}

/// Duty-cycle & circuit-breaker policy state updated solely by the final
/// arriving rank inside Barrier 0 / Barrier 3 reductions.
#[derive(Debug, Default)]
struct DutyCycleState {
    empty_plan_streak: u64,
    sleep_checks_remaining: u64,
    consecutive_failures: u32,
    circuit_open: bool,
}

impl DutyCycleState {
    fn next_sample_for_skip(&mut self, mode: EpShadowMode, refresh_epoch: u64) -> bool {
        if mode != EpShadowMode::Auto {
            return true;
        }
        if self.circuit_open {
            return false;
        }
        if self.sleep_checks_remaining > 0 {
            self.sleep_checks_remaining -= 1;
            // Wake on the last sleeping check so the NEXT 32-step window collects fresh samples.
            return self.sleep_checks_remaining == 0;
        }
        self.empty_plan_streak = self.empty_plan_streak.saturating_add(1);
        let threshold = if refresh_epoch > 0 {
            AUTO_DUTY_CONVERGED_EMPTY_STREAK
        } else {
            AUTO_DUTY_IDLE_EMPTY_STREAK
        };
        if self.empty_plan_streak >= threshold {
            self.empty_plan_streak = 0;
            self.sleep_checks_remaining = AUTO_DUTY_SLEEP_CHECKS;
            return false;
        }
        true
    }

    fn on_plan_proposed(&mut self) {
        self.empty_plan_streak = 0;
        self.sleep_checks_remaining = 0;
    }

    fn on_refresh_committed(&mut self) {
        self.consecutive_failures = 0;
        self.empty_plan_streak = 0;
        self.sleep_checks_remaining = 0;
    }

    fn on_refresh_failed(&mut self) -> bool {
        self.consecutive_failures = self.consecutive_failures.saturating_add(1);
        if self.consecutive_failures >= MAX_CONSECUTIVE_REFRESH_FAILURES {
            self.circuit_open = true;
        }
        self.circuit_open
    }
}

/// World-shared coordinator for lockstep multi-rank online shadow-expert EPLB
/// refresh waves, stored inside [`DualModeWorldState`].
pub(crate) struct ShadowRefreshCoordinator {
    plan_exchange: ShadowReduceExchange<(Option<ShadowProbeDrain>, bool), ShadowRefreshRound>,
    phase0_exchange: ShadowReduceExchange<bool, bool>,
    phase0_rb_exchange: ShadowRankExchange<bool>,
    phase12_exchange: ShadowReduceExchange<Result<bool>, Result<bool>>,
    phase3_exchange: ShadowReduceExchange<bool, Option<ShadowRefreshReceipt>>,
    phase3_rb_exchange: ShadowRankExchange<bool>,
    duty: Mutex<DutyCycleState>,
}

impl ShadowRefreshCoordinator {
    pub(crate) fn new(world_size: usize, timeout: Duration) -> Self {
        Self {
            plan_exchange: ShadowReduceExchange::new(world_size, timeout),
            phase0_exchange: ShadowReduceExchange::new(world_size, timeout),
            phase0_rb_exchange: ShadowRankExchange::new(world_size, timeout),
            phase12_exchange: ShadowReduceExchange::new(world_size, timeout),
            phase3_exchange: ShadowReduceExchange::new(world_size, timeout),
            phase3_rb_exchange: ShadowRankExchange::new(world_size, timeout),
            duty: Mutex::new(DutyCycleState::default()),
        }
    }

    /// Clear transient duty-cycle streaks/sleep counters after boot `self_test`
    /// exits so live serving starts with immediate fresh adaptation.
    pub(crate) fn reset_duty_after_self_test(&self) {
        let mut duty = self
            .duty
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        duty.empty_plan_streak = 0;
        duty.sleep_checks_remaining = 0;
    }

    /// Execute one lockstep multi-rank shadow-EPLB check and (when swaps beat
    /// hysteresis) full 4-phase atomic P2P refresh on `rank`.
    pub(crate) fn run_lockstep_step(
        &self,
        dm: &DualModeWorldState,
        rank: usize,
        drain: Option<ShadowProbeDrain>,
        self_test_active: bool,
        device: &dyn ShadowRankDeviceOps,
        aborted: &dyn Fn() -> bool,
    ) -> Result<ShadowRefreshStepOutcome> {
        let Some(memory) = dm.shadow_eplb_memory_table() else {
            return Ok(ShadowRefreshStepOutcome {
                next_sample_enabled: false,
                committed: None,
                rolled_back: false,
                elapsed_us: 0,
            });
        };

        // --- Barrier 0: fold all rank drains, flush synchronized EWMA window, plan ---
        let round = self.plan_exchange.exchange_and_reduce(
            rank,
            (drain, self_test_active),
            aborted,
            |all_inputs| {
                if dm.shadow_self_test_gated() || all_inputs.iter().any(|(_, st)| *st) {
                    return ShadowRefreshRound::Skip {
                        next_sample_enabled: false,
                    };
                }
                let mut duty = self
                    .duty
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if all_inputs
                    .iter()
                    .any(|(maybe_drain, _)| maybe_drain.is_some())
                {
                    let drains = all_inputs
                        .iter()
                        .enumerate()
                        .filter_map(|(r, (maybe_drain, _))| maybe_drain.as_ref().map(|d| (r, d)));
                    let _ = dm.record_shadow_probe_drains(drains);
                }
                let (mode, refresh_epoch, adaptive_allowed) = dm.shadow_refresh_policy_state();
                if duty.circuit_open || !adaptive_allowed {
                    let next_sample = mode == EpShadowMode::Probe;
                    return ShadowRefreshRound::Skip {
                        next_sample_enabled: next_sample,
                    };
                }
                if duty.sleep_checks_remaining > 0 {
                    let next_sample = duty.next_sample_for_skip(mode, refresh_epoch);
                    return ShadowRefreshRound::Skip {
                        next_sample_enabled: next_sample,
                    };
                }
                match dm.flush_and_plan_shadow_refresh() {
                    Ok(ShadowRefreshPlanDecision::Proposed {
                        plan,
                        quiesce_patches,
                        pre_phase3_tables,
                    }) => {
                        duty.on_plan_proposed();
                        ShadowRefreshRound::Execute {
                            plan,
                            quiesce_patches,
                            pre_phase3_tables,
                            next_sample_enabled: true,
                        }
                    }
                    Ok(ShadowRefreshPlanDecision::WarmingOrIdle) => ShadowRefreshRound::Skip {
                        next_sample_enabled: true,
                    },
                    Ok(ShadowRefreshPlanDecision::ConvergedEmpty) | Err(_) => {
                        let next_sample = duty.next_sample_for_skip(mode, refresh_epoch);
                        ShadowRefreshRound::Skip {
                            next_sample_enabled: next_sample,
                        }
                    }
                }
            },
        );
        let round = round.map_err(|err| err.context(ShadowPlanSkipped))?;

        let ShadowRefreshRound::Execute {
            plan,
            quiesce_patches,
            pre_phase3_tables,
            next_sample_enabled,
        } = round.as_ref()
        else {
            let ShadowRefreshRound::Skip {
                next_sample_enabled,
            } = *round
            else {
                unreachable!()
            };
            return Ok(ShadowRefreshStepOutcome {
                next_sample_enabled,
                committed: None,
                rolled_back: false,
                elapsed_us: 0,
            });
        };

        let started = Instant::now();

        // --- Phase 0b + Barrier 1: quiesce overwritten occupied shadow slots ---
        let mut quiesce_end = 0;
        let model_settled = device.sync_model_stream().is_ok();
        let phase0_ok = model_settled
            && (|| -> Result<()> {
                let mut uploads = Vec::new();
                for (index, patch) in quiesce_patches.iter().enumerate() {
                    if patch.rank != rank {
                        continue;
                    }
                    let (stream, va, bytes) = encode_shadow_table_upload(
                        memory.as_ref(),
                        patch.layer,
                        patch.rank,
                        &patch.quiesced_table,
                    )?;
                    // The immutable prefix includes every local destination
                    // before the first copy can land, including a failing one.
                    quiesce_end = index + 1;
                    uploads.push(ShadowTableUpload {
                        stream,
                        table_va: va,
                        bytes,
                    });
                }
                device.upload_tables(&uploads)
            })()
            .is_ok();

        let phase0_all_ok =
            *self
                .phase0_exchange
                .exchange_and_reduce(rank, phase0_ok, aborted, |oks| {
                    let all_ok = oks.into_iter().all(|v| v);
                    if all_ok && dm.apply_shadow_quiesced_patches(quiesce_patches).is_ok() {
                        return true;
                    }
                    let mut duty = self
                        .duty
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let _ = duty.on_refresh_failed();
                    false
                })?;
        if !phase0_all_ok {
            // No local patch is touched on a failed model fence. Peer repairs
            // must still finish, but cannot prove prior model work is settled.
            let mut repaired = model_settled;
            for patch in quiesce_patches[..quiesce_end].iter().rev() {
                if patch.rank != rank {
                    continue;
                }
                repaired &= encode_shadow_table_upload(
                    memory.as_ref(),
                    patch.layer,
                    patch.rank,
                    &patch.prev_table,
                )
                .and_then(|(stream, va, bytes)| device.upload_table(stream, va, &bytes))
                .is_ok();
            }
            self.phase0_rb_exchange
                .confirm_repair(rank, repaired, aborted, "Phase 0b")?;
            return Ok(ShadowRefreshStepOutcome {
                next_sample_enabled: *next_sample_enabled,
                committed: None,
                rolled_back: true,
                elapsed_us: u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
            });
        }

        // --- Phase 1 & 2 + Barrier 2: parallel multi-rank P2P copy + stream fence ---
        let copies = execute_rank_phase12_copies(memory.as_ref(), rank, plan, device);
        let phase12 =
            self.phase12_exchange
                .exchange_and_reduce(rank, copies, aborted, |results| {
                    // A drained submission failure must not hide an unfenced peer.
                    let mut complete = true;
                    for (peer, result) in results.into_iter().enumerate() {
                        complete &= result.map_err(|err| {
                            err.context(format!("shadow copy settlement failed on rank {peer}"))
                        })?;
                    }
                    if !complete {
                        let mut duty = self
                            .duty
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let _ = duty.on_refresh_failed();
                    }
                    Ok(complete)
                })?;
        let complete = match phase12.as_ref() {
            Ok(complete) => *complete,
            Err(err) => bail!("{err:#}"),
        };
        if !complete {
            // Phase 0b already set overwritten slots to `-1` in device memory and
            // updated controller residency to `None`, so no live table points at
            // any partially-copied slot.
            return Ok(ShadowRefreshStepOutcome {
                next_sample_enabled: *next_sample_enabled,
                committed: None,
                rolled_back: true,
                elapsed_us: u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
            });
        }

        // --- Phase 3 + Barrier 3: upload updated redirect tables + atomic commit ---
        let mut upload_end = 0;
        let phase3_ok = (|| -> Result<()> {
            let mut uploads = Vec::new();
            for (index, patch) in plan.table_patches.iter().enumerate() {
                if patch.rank != rank {
                    continue;
                }
                let (stream, va, bytes) = encode_shadow_table_upload(
                    memory.as_ref(),
                    patch.layer,
                    patch.rank,
                    &patch.shadow_local_expert_id,
                )?;
                upload_end = index + 1;
                uploads.push(ShadowTableUpload {
                    stream,
                    table_va: va,
                    bytes,
                });
            }
            device.upload_tables(&uploads)
        })()
        .is_ok();

        let committed =
            *self
                .phase3_exchange
                .exchange_and_reduce(rank, phase3_ok, aborted, |oks| {
                    if oks.into_iter().all(|v| v) {
                        if let Ok(receipt) = dm.commit_shadow_refresh_plan(plan) {
                            let mut duty = self
                                .duty
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            duty.on_refresh_committed();
                            return Some(receipt);
                        }
                    }
                    let mut duty = self
                        .duty
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let _ = duty.on_refresh_failed();
                    None
                })?;

        if committed.is_none() {
            // Roll back any tables this rank uploaded back to their pre-Phase-3
            // quiesced state so all ranks agree cleanly.
            let mut repaired = true;
            // pre_phase3_tables_for_plan preserves plan order even for
            // unsorted patches. Check identity before using the paired bytes.
            for (index, patch) in plan.table_patches[..upload_end].iter().enumerate().rev() {
                if patch.rank != rank {
                    continue;
                }
                let (rb_layer, rb_rank) = (patch.layer, patch.rank);
                let Some((_, _, rb_table)) = pre_phase3_tables
                    .get(index)
                    .filter(|(l, r, _)| *l == rb_layer && *r == rb_rank)
                else {
                    repaired = false;
                    continue;
                };
                repaired &=
                    encode_shadow_table_upload(memory.as_ref(), rb_layer, rb_rank, rb_table)
                        .and_then(|(stream, va, bytes)| device.upload_table(stream, va, &bytes))
                        .is_ok();
            }
            self.phase3_rb_exchange
                .confirm_repair(rank, repaired, aborted, "Phase 3")?;
            return Ok(ShadowRefreshStepOutcome {
                next_sample_enabled: *next_sample_enabled,
                committed: None,
                rolled_back: true,
                elapsed_us: u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
            });
        }

        Ok(ShadowRefreshStepOutcome {
            next_sample_enabled: *next_sample_enabled,
            committed,
            rolled_back: false,
            elapsed_us: u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
        })
    }
}

/// `Ok(false)` means submitted work drained but the copy plan was incomplete.
fn execute_rank_phase12_copies(
    memory: &ShadowRankMemoryTable,
    rank: usize,
    plan: &ShadowRefreshPlan,
    device: &dyn ShadowRankDeviceOps,
) -> Result<bool> {
    let mut dirty_streams: Vec<u64> = Vec::new();
    let mut rebases: Vec<super::shadow_csf::CsfPageBasesRebase> = Vec::new();
    let mut complete = true;
    'swaps: for swap in &plan.swaps {
        if swap.dst_rank != rank {
            continue;
        }
        let Ok(dst_binding) = memory.binding(swap.layer, swap.dst_rank) else {
            complete = false;
            break;
        };
        let Ok((plane_ops, csf_rebases)) = memory.resolve_swap_ops(swap) else {
            complete = false;
            break;
        };
        if !dirty_streams.contains(&dst_binding.stream) {
            dirty_streams.push(dst_binding.stream);
        }
        for (dst_va, dst_ctx, src_va, src_ctx, bytes) in plane_ops {
            if device
                .copy_peer_async(dst_binding.stream, dst_va, dst_ctx, src_va, src_ctx, bytes)
                .is_err()
            {
                complete = false;
                break 'swaps;
            }
        }
        rebases.extend(csf_rebases);
    }
    // Always drain any already-enqueued async DMA before returning or rebasing
    // copied CSF `page_bases` slices so no copy remains in flight past this
    // barrier even on partial failure.
    let mut sync_err: Option<anyhow::Error> = None;
    for stream in dirty_streams {
        if let Err(err) = device.stream_sync(stream) {
            if sync_err.is_none() {
                sync_err = Some(err);
            }
        }
    }
    if let Some(err) = sync_err {
        return Err(err);
    }
    if !complete {
        return Ok(false);
    }
    if !rebases.is_empty() {
        // Every async P2P copy stream in `dirty_streams` is already fenced
        // above and Phase 0b already quiesced overwritten shadow slots to `-1`.
        // Prefer host-cached native `page_bases` (zero live D2H readback); any
        // fallback readback, rebase, or HtoD upload failure rolls back this
        // swap wave cleanly (`Ok(false)`) after fencing stream 0 whenever an
        // upload was attempted so no peer write can stay in flight past
        // Barrier 2.
        let mut buf: Vec<u8> = Vec::new();
        let mut wrote_any = false;
        let mut rebase_ok = true;
        for rebase in rebases {
            if let Some(cached) = rebase.src_page_bases.as_deref() {
                buf.clear();
                buf.extend_from_slice(cached);
            } else {
                buf.resize(rebase.bytes, 0);
                if let Err(err) = device.read_device_bytes(rebase.dst_va, &mut buf) {
                    serve_err!(
                        "[  warn  ] Shadow refresh. rank {rank} CSF page_bases readback \
                         failed; rolling back swap wave: {err:#}"
                    );
                    rebase_ok = false;
                    break;
                }
            }
            if let Err(err) =
                super::shadow_csf::rebase_csf_page_bases_bytes(&mut buf, rebase.delta_records)
            {
                serve_err!(
                    "[  warn  ] Shadow refresh. rank {rank} CSF page_bases rebase failed; \
                     rolling back swap wave: {err:#}"
                );
                rebase_ok = false;
                break;
            }
            wrote_any = true;
            if let Err(err) = device.write_device_bytes(rebase.dst_va, &buf) {
                serve_err!(
                    "[  warn  ] Shadow refresh. rank {rank} CSF page_bases upload failed; \
                     rolling back swap wave: {err:#}"
                );
                rebase_ok = false;
                break;
            }
        }
        // Fence stream 0 whenever any HtoD write was attempted (including on
        // upload failure) so no copy can remain in flight past Barrier 2, and
        // rebased `page_bases` bytes are strictly HBM-visible before Phase 3.
        if wrote_any {
            device.stream_sync(0)?;
        }
        if !rebase_ok {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Compile-time guarantee that [`ShadowRefreshCoordinator`] is safely shared
/// across all in-process rank threads.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    fn assert_sync<T: Sync>() {}
    assert_send::<ShadowRefreshCoordinator>();
    assert_sync::<ShadowRefreshCoordinator>();
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, Ordering};

    use ember_core::{
        EpCodec, EpExpertLayout, EpShadowContract, EpShadowSelection, NarrowModeContract,
        ParallelismContract,
    };

    use crate::dual_mode::shadow_eplb::{
        build_shadow_expert_table, decode_shadow_expert_slots, ShadowExpertPlaneSpan,
        ShadowLayerRankBinding, ShadowRankRegistration,
    };

    /// Shared 4-GPU simulated HBM backing store for multi-threaded end-to-end
    /// verification of the 4-phase lockstep P2P protocol (including bit-exact
    /// expert payload copy verification and Phase 0b/1/3 fault-injection rollback).
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum CopyFault {
        ModelFence,
        Submit,
        Fence,
        Both,
        RebaseRead,
        RebaseWrite,
        RebaseWriteAndSync,
    }

    struct MockFleetHbm {
        /// `(ctx, va) -> bytes`
        mem: Mutex<HashMap<(u64, u64), Vec<u8>>>,
        fail_phase1_rank: Option<(usize, CopyFault)>,
        fail_phase3_rank: Option<usize>,
        // Rank and upload ordinal for a rejected quiesced table.
        fail_phase0_rank: Option<(usize, usize)>,
        fail_phase3_post_copy_rank: Option<usize>,
        fail_phase0_post_copy_rank: Option<usize>,
        p2p_ops: Mutex<usize>,
        read_device_calls: Mutex<usize>,
        stream0_syncs: Mutex<usize>,
    }

    impl MockFleetHbm {
        fn new(world: usize, layers: usize, local_experts: usize, k: usize) -> Arc<Self> {
            let mut map = HashMap::new();
            let total_slots = local_experts + k;
            let total_experts = world * local_experts;
            let stride = 64usize;
            for r in 0..world {
                let ctx = (r as u64 + 1) << 40;
                for l in 0..layers {
                    let plane_base = 0x1000_0000 + (l as u64) * 0x0100_0000;
                    let mut plane_buf = vec![0u8; total_slots * stride];
                    // Stamp every native slot with its unique global expert byte signature.
                    for local_slot in 0..local_experts {
                        let ge = local_slot * world + r; // interleaved
                        let off = local_slot * stride;
                        for b in 0..stride {
                            plane_buf[off + b] = ((ge * 37 + l * 13 + b) & 0xff) as u8;
                        }
                    }
                    map.insert((ctx, plane_base), plane_buf);

                    // Initial cold static shadow table: shadow experts with low IDs not native.
                    let cold = Self::cold_initial_slots(r, world, k);
                    let tbl = build_shadow_expert_table(
                        &cold,
                        r,
                        world,
                        local_experts,
                        EpExpertLayout::Interleaved,
                    )
                    .unwrap();
                    let mut raw = Vec::with_capacity(total_experts * 4);
                    for id in tbl {
                        raw.extend_from_slice(&id.to_le_bytes());
                    }
                    let table_va = 0x2000_0000 + (l as u64) * 0x10000;
                    map.insert((ctx, table_va), raw);
                }
            }
            Arc::new(Self {
                mem: Mutex::new(map),
                fail_phase1_rank: None,
                fail_phase3_rank: None,
                fail_phase0_rank: None,
                fail_phase3_post_copy_rank: None,
                fail_phase0_post_copy_rank: None,
                p2p_ops: Mutex::new(0),
                read_device_calls: Mutex::new(0),
                stream0_syncs: Mutex::new(0),
            })
        }

        fn cold_initial_slots(rank: usize, world: usize, k: usize) -> Vec<Option<u32>> {
            let mut out = Vec::with_capacity(k);
            let mut ge = 0u32;
            while out.len() < k {
                if (ge as usize) % world != rank {
                    out.push(Some(ge));
                }
                ge += 1;
            }
            out
        }

        fn read_slice(&self, ctx: u64, base: u64, offset: usize, len: usize) -> Vec<u8> {
            let guard = self.mem.lock().unwrap();
            guard[&(ctx, base)][offset..offset + len].to_vec()
        }

        fn read_table_i32(&self, ctx: u64, table_va: u64) -> Vec<i32> {
            let guard = self.mem.lock().unwrap();
            guard[&(ctx, table_va)]
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }
    }

    struct MockRankDevice {
        rank: usize,
        ctx: u64,
        hbm: Arc<MockFleetHbm>,
        table_uploads: Mutex<usize>,
    }

    // Each probe rank runs in a fresh scoped thread. Keep the observation
    // rank-local without adding fields to every device fixture.
    thread_local! {
        static TABLE_BATCHES: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    impl ShadowRankDeviceOps for MockRankDevice {
        fn upload_tables(&self, uploads: &[ShadowTableUpload]) -> Result<()> {
            TABLE_BATCHES.with_borrow_mut(|sizes| sizes.push(uploads.len()));
            for u in uploads {
                self.upload_table(u.stream, u.table_va, &u.bytes)?;
            }
            Ok(())
        }

        fn sync_model_stream(&self) -> Result<()> {
            if self.hbm.fail_phase1_rank == Some((self.rank, CopyFault::ModelFence)) {
                bail!("injected model stream fence failure");
            }
            Ok(())
        }

        fn copy_peer_async(
            &self,
            _stream: u64,
            dst_va: u64,
            dst_ctx: u64,
            src_va: u64,
            src_ctx: u64,
            bytes: usize,
        ) -> Result<()> {
            if self.hbm.fail_phase1_rank.is_some_and(|(rank, fault)| {
                rank == self.rank && matches!(fault, CopyFault::Submit | CopyFault::Both)
            }) {
                bail!("injected Phase-1 P2P failure on rank {}", self.rank);
            }
            let mut guard = self.hbm.mem.lock().unwrap();
            // Locate containing source & destination buffers by prefix match.
            let src_base = guard
                .keys()
                .find(|&&(c, b)| c == src_ctx && src_va >= b && src_va < b + 0x0100_0000)
                .copied()
                .expect("src allocation");
            let dst_base = guard
                .keys()
                .find(|&&(c, b)| c == dst_ctx && dst_va >= b && dst_va < b + 0x0100_0000)
                .copied()
                .expect("dst allocation");
            let src_off = (src_va - src_base.1) as usize;
            let dst_off = (dst_va - dst_base.1) as usize;
            let payload = guard[&src_base][src_off..src_off + bytes].to_vec();
            guard.get_mut(&dst_base).unwrap()[dst_off..dst_off + bytes].copy_from_slice(&payload);
            *self.hbm.p2p_ops.lock().unwrap() += 1;
            Ok(())
        }

        fn stream_sync(&self, stream: u64) -> Result<()> {
            if stream == 0 {
                *self.hbm.stream0_syncs.lock().unwrap() += 1;
                if self.hbm.fail_phase1_rank == Some((self.rank, CopyFault::RebaseWriteAndSync)) {
                    bail!(
                        "injected stream 0 sync failure after rebase write on rank {}",
                        self.rank
                    );
                }
            }
            if self.hbm.fail_phase1_rank.is_some_and(|(rank, fault)| {
                rank == self.rank && matches!(fault, CopyFault::Fence | CopyFault::Both)
            }) {
                bail!("injected shadow stream fence failure");
            }
            Ok(())
        }

        fn read_device_bytes(&self, src_va: u64, dst: &mut [u8]) -> Result<()> {
            *self.hbm.read_device_calls.lock().unwrap() += 1;
            if self.hbm.fail_phase1_rank == Some((self.rank, CopyFault::RebaseRead)) {
                bail!(
                    "readback at scheduler-bytes never settled: 9 copies, 184 unlanded word(s), 0 disagreement(s)"
                );
            }
            let guard = self.hbm.mem.lock().unwrap();
            let base = guard
                .iter()
                .find(|(&(c, b), buf)| {
                    c == self.ctx
                        && src_va >= b
                        && src_va + (dst.len() as u64) <= b + buf.len() as u64
                })
                .map(|(&k, _)| k)
                .ok_or_else(|| {
                    anyhow::anyhow!("read_device_bytes missing allocation at {src_va:#x}")
                })?;
            let off = (src_va - base.1) as usize;
            dst.copy_from_slice(&guard[&base][off..off + dst.len()]);
            Ok(())
        }

        fn write_device_bytes(&self, dst_va: u64, src: &[u8]) -> Result<()> {
            if self.hbm.fail_phase1_rank.is_some_and(|(rank, fault)| {
                rank == self.rank
                    && matches!(
                        fault,
                        CopyFault::RebaseWrite | CopyFault::RebaseWriteAndSync
                    )
            }) {
                bail!(
                    "injected CSF page_bases write failure on rank {}",
                    self.rank
                );
            }
            let mut guard = self.hbm.mem.lock().unwrap();
            let base = guard
                .iter()
                .find(|(&(c, b), buf)| {
                    c == self.ctx
                        && dst_va >= b
                        && dst_va + (src.len() as u64) <= b + buf.len() as u64
                })
                .map(|(&k, _)| k)
                .ok_or_else(|| {
                    anyhow::anyhow!("write_device_bytes missing allocation at {dst_va:#x}")
                })?;
            let off = (dst_va - base.1) as usize;
            guard.get_mut(&base).unwrap()[off..off + src.len()].copy_from_slice(src);
            Ok(())
        }

        fn upload_table(&self, _stream: u64, table_va: u64, bytes: &[u8]) -> Result<()> {
            let mut count = self.table_uploads.lock().unwrap();
            *count += 1;
            let all_neg_one = bytes.iter().all(|&b| b == 0xff);
            if all_neg_one && self.hbm.fail_phase0_rank == Some((self.rank, *count)) {
                bail!("injected quiesced table failure on rank {}", self.rank);
            }
            if !all_neg_one && self.hbm.fail_phase3_rank == Some(self.rank) {
                bail!("injected Phase-3 upload failure on rank {}", self.rank);
            }
            let mut guard = self.hbm.mem.lock().unwrap();
            guard
                .get_mut(&(self.ctx, table_va))
                .expect("table allocation")
                .copy_from_slice(bytes);
            if all_neg_one && self.hbm.fail_phase0_post_copy_rank == Some(self.rank) {
                bail!(
                    "injected Phase-0b post-copy sync failure on rank {}",
                    self.rank
                );
            }
            if !all_neg_one && self.hbm.fail_phase3_post_copy_rank == Some(self.rank) {
                bail!(
                    "injected Phase-3 post-copy sync failure on rank {}",
                    self.rank
                );
            }
            Ok(())
        }
    }

    #[test]
    fn empty_redirect_table_splits_fences_and_a_failed_pre_fence_stops_submission() {
        let uploads = [
            ShadowTableUpload {
                stream: 7,
                table_va: 1,
                bytes: vec![1; 4],
            },
            ShadowTableUpload {
                stream: 7,
                table_va: 2,
                bytes: Vec::new(),
            },
        ];
        let mut fences = Vec::new();
        let mut writes = Vec::new();
        let result = publish_tables(
            &uploads,
            |stream| {
                fences.push(stream);
                ensure!(fences.len() != 4, "second pre-fence failed");
                Ok(())
            },
            |va, _| {
                writes.push(va);
                Ok(())
            },
        );
        assert!(result.is_err());
        assert_eq!(writes, [1]);
        assert_eq!(fences, [7, 0, 7, 7]);
    }

    #[test]
    fn redirect_batches_share_fences_and_drain_partial_submissions() {
        for (streams, fail_copy, fail_default, expected_fences, expected_copies) in [
            (vec![], false, false, vec![], 0),
            (vec![7], false, false, vec![7, 0, 7], 1),
            (vec![0, 0], false, false, vec![0, 0], 2),
            (vec![7, 7, 7], false, false, vec![7, 0, 7], 3),
            (vec![7, 8], false, false, vec![7, 0, 7, 8, 0, 8], 2),
            (vec![7, 7, 7], true, false, vec![7, 0, 7], 2),
            (vec![7, 7, 7], true, true, vec![7, 0, 7], 2),
            (vec![7, 7, 7], false, true, vec![7, 0, 7], 3),
        ] {
            let uploads: Vec<_> = streams
                .into_iter()
                .enumerate()
                .map(|(i, stream)| ShadowTableUpload {
                    stream,
                    table_va: i as u64,
                    bytes: vec![i as u8; 4],
                })
                .collect();
            let mut fences = Vec::new();
            let mut copies = 0;
            let result = publish_tables(
                &uploads,
                |stream| {
                    fences.push(stream);
                    ensure!(!fail_default || stream != 0, "default fence failed");
                    Ok(())
                },
                |va, bytes| {
                    assert_eq!(va, copies);
                    assert_eq!(bytes, &[va as u8; 4]);
                    copies += 1;
                    ensure!(!fail_copy || copies != 2, "second copy failed");
                    Ok(())
                },
            );
            assert_eq!(result.is_err(), fail_copy || fail_default);
            assert_eq!(copies, expected_copies);
            assert_eq!(fences, expected_fences);
        }
    }

    fn setup_world_and_hbm(
        mode: EpShadowMode,
        layers: usize,
        local_experts: usize,
        k: usize,
    ) -> (Arc<DualModeWorldState>, Arc<MockFleetHbm>) {
        let world = 4usize;
        let total_experts = world * local_experts;
        let mut par = ParallelismContract::dp_ep(
            world,
            EpCodec::Mxfp8,
            EpCodec::Bf16,
            EpExpertLayout::Interleaved,
            false,
        )
        .unwrap();
        par.narrow_mode = Some(NarrowModeContract::tp_ep(16).unwrap());
        par.ep_shadow =
            Some(EpShadowContract::new(k, EpShadowSelection::RouterCorrectionBias, None).unwrap());
        let dm = Arc::new(DualModeWorldState::new(
            crate::dual_mode::DualModePolicy::for_narrow_lanes(world, 16),
        ));
        dm.set_shadow_runtime_config(mode, par.ep_shadow.unwrap());
        let hbm = MockFleetHbm::new(world, layers, local_experts, k);
        let stride = 64usize;
        for r in 0..world {
            let ctx = (r as u64 + 1) << 40;
            let mut bindings = Vec::with_capacity(layers);
            let mut initial_slots = Vec::with_capacity(layers);
            for l in 0..layers {
                let plane_base = 0x1000_0000 + (l as u64) * 0x0100_0000;
                let table_va = 0x2000_0000 + (l as u64) * 0x10000;
                bindings.push(ShadowLayerRankBinding {
                    layer: l,
                    rank: r,
                    ctx,
                    stream: 0x100 + r as u64,
                    planes: vec![ShadowExpertPlaneSpan {
                        base_va: plane_base,
                        expert_stride_bytes: stride,
                        num_slots: local_experts + k,
                    }],
                    csf_planes: Vec::new(),
                    shadow_table_va: table_va,
                    shadow_table_bytes: total_experts * 4,
                });
                initial_slots.push(MockFleetHbm::cold_initial_slots(r, world, k));
            }
            let reg = ShadowRankRegistration {
                rank: r,
                world_size: world,
                total_experts,
                local_experts,
                shadow_slots_per_rank: k,
                model_layer_ids: (0..layers).collect(),
                planes_per_layer: 1,
                bytes_per_expert_layer: stride as u64,
                bindings,
                initial_slots: Some(initial_slots),
            };
            dm.register_shadow_rank_memory(reg, &par).unwrap();
        }
        (dm, hbm)
    }

    #[test]
    fn four_rank_lockstep_refresh_copies_hot_experts_bit_exact_and_converges_duty_cycle() {
        let layers = 2usize;
        let local_experts = 8usize; // 32 total experts across 4 ranks
        let k = 2usize;
        let (dm, hbm) = setup_world_and_hbm(EpShadowMode::Auto, layers, local_experts, k);
        let aborted = AtomicBool::new(false);

        // Hot traffic: for every rank r, experts 24..31 are hot (specifically the
        // highest 2 remote experts: on rank 0 -> 31 and 30; on rank 1 -> 31 and 30;
        // on rank 2 -> 31 and 29; on rank 3 -> 30 and 29).
        let make_drain = |rank: usize| -> ShadowProbeDrain {
            let mut deltas = Vec::with_capacity(layers);
            for l in 0..layers {
                let mut counts = vec![5u64; 32];
                // Make remote experts near 28..31 super hot (> 512 total remote tokens).
                for e in [28usize, 29, 30, 31] {
                    if e % 4 != rank {
                        counts[e] = 200 + (e as u64) * 10;
                    }
                }
                deltas.push((l, counts));
            }
            ShadowProbeDrain {
                route_launches: 64,
                total_routed_tokens: 4000,
                native_local_tokens: 1000,
                remote_routed_tokens: 3000,
                shadow_hit_tokens: 20,
                baseline_remote_sends: 1500,
                actual_remote_sends: 1490,
                eliminated_remote_sends: 10,
                layer_hist_deltas: deltas,
            }
        };

        // Round 1: all 4 ranks enter in parallel, copy hot experts bit-exact, commit!
        let outcomes: Vec<ShadowRefreshStepOutcome> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for r in 0..4 {
                let dm_c = Arc::clone(&dm);
                let hbm_c = Arc::clone(&hbm);
                let ab = &aborted;
                let drain = make_drain(r);
                handles.push(scope.spawn(move || {
                    let dev = MockRankDevice {
                        rank: r,
                        ctx: (r as u64 + 1) << 40,
                        hbm: hbm_c,
                        table_uploads: Mutex::new(0),
                    };
                    let outcome = dm_c
                        .run_lockstep_shadow_refresh_step(r, Some(drain), false, &dev, &|| {
                            ab.load(Ordering::Relaxed)
                        })
                        .unwrap();
                    TABLE_BATCHES
                        .with_borrow(|sizes| assert_eq!(sizes.as_slice(), &[layers, layers]));
                    outcome
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        for out in &outcomes {
            assert!(out.committed.is_some());
            assert!(!out.rolled_back);
            assert!(out.next_sample_enabled);
            assert_eq!(out.committed.unwrap().epoch, 1);
            assert_eq!(out.committed.unwrap().swaps_applied, layers * 4 * k);
        }

        // Verify bit-exact HBM weight bytes + decoded shadow_local_expert_id on every (layer, rank).
        for r in 0..4 {
            let ctx = (r as u64 + 1) << 40;
            for l in 0..layers {
                let table_va = 0x2000_0000 + (l as u64) * 0x10000;
                let tbl = hbm.read_table_i32(ctx, table_va);
                let slots = decode_shadow_expert_slots(
                    &tbl,
                    r,
                    4,
                    local_experts,
                    k,
                    EpExpertLayout::Interleaved,
                )
                .unwrap();
                for (slot_idx, ge_opt) in slots.iter().enumerate() {
                    let ge = ge_opt.expect("slot populated") as usize;
                    assert!(
                        ge >= 28,
                        "rank {r} layer {l} expected hot expert >=28, got {ge}"
                    );
                    let src_rank = ge % 4;
                    let src_slot = ge / 4;
                    let src_ctx = (src_rank as u64 + 1) << 40;
                    let plane_base = 0x1000_0000 + (l as u64) * 0x0100_0000;
                    let expected = hbm.read_slice(src_ctx, plane_base, src_slot * 64, 64);
                    let actual =
                        hbm.read_slice(ctx, plane_base, (local_experts + slot_idx) * 64, 64);
                    assert_eq!(
                        actual, expected,
                        "weight mismatch on rank {r} layer {l} slot {slot_idx}"
                    );
                }
            }
        }

        let snap = dm.shadow_eplb_snapshot().unwrap();
        assert_eq!(snap.refresh_epoch, 1);
        assert_eq!(snap.total_swaps_applied, (layers * 4 * k) as u64);
        assert_eq!(snap.total_swap_p2p_bytes, (layers * 4 * k * 64) as u64);

        // Rounds 2 & 3 with identical traffic -> converged -> auto duty-cycle puts sample_gate=0!
        for round_idx in 0..2 {
            let outs: Vec<ShadowRefreshStepOutcome> = std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for r in 0..4 {
                    let dm_c = Arc::clone(&dm);
                    let hbm_c = Arc::clone(&hbm);
                    let ab = &aborted;
                    let drain = make_drain(r);
                    handles.push(scope.spawn(move || {
                        let dev = MockRankDevice {
                            rank: r,
                            ctx: (r as u64 + 1) << 40,
                            hbm: hbm_c,
                            table_uploads: Mutex::new(0),
                        };
                        dm_c.run_lockstep_shadow_refresh_step(r, Some(drain), false, &dev, &|| {
                            ab.load(Ordering::Relaxed)
                        })
                        .unwrap()
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for out in outs {
                assert!(out.committed.is_none());
                assert_eq!(out.next_sample_enabled, round_idx == 0);
            }
        }
    }

    #[test]
    fn barrier0_folds_all_rank_probe_drains_with_one_oracle_recompute() {
        // 4 ranks, 1 layer, 8 local experts (32 total), k=2; counts below warmup so
        // Barrier 0 skips planning/copies and measures only the drain fold.
        let (dm, hbm) = setup_world_and_hbm(EpShadowMode::Auto, 1, 8, 2);
        let (dm_seq, _) = setup_world_and_hbm(EpShadowMode::Auto, 1, 8, 2);
        let aborted = AtomicBool::new(false);
        let before = dm.shadow_oracle_report_compute_count_for_test();

        let make_small_drain = |rank: usize| -> ShadowProbeDrain {
            let mut counts = vec![0u64; 32];
            counts[(rank * 8 + 3) % 32] = 1; // nonzero delta per rank, below min_bank_remote_tokens
            ShadowProbeDrain {
                route_launches: 1,
                total_routed_tokens: 1,
                native_local_tokens: 0,
                remote_routed_tokens: 1,
                shadow_hit_tokens: 0,
                baseline_remote_sends: 1,
                actual_remote_sends: 1,
                eliminated_remote_sends: 0,
                layer_hist_deltas: vec![(0, counts)],
            }
        };

        let outcomes: Vec<_> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for r in 0..4usize {
                let dm_c = Arc::clone(&dm);
                let hbm_c = Arc::clone(&hbm);
                let ab = &aborted;
                let drain = make_small_drain(r);
                handles.push(scope.spawn(move || {
                    let dev = MockRankDevice {
                        rank: r,
                        ctx: (r as u64 + 1) << 40,
                        hbm: hbm_c,
                        table_uploads: Mutex::new(0),
                    };
                    dm_c.run_lockstep_shadow_refresh_step(r, Some(drain), false, &dev, &|| {
                        ab.load(Ordering::Relaxed)
                    })
                    .unwrap()
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        assert_eq!(outcomes.len(), 4);
        // One all-rank Barrier-0 checkpoint over W=4 drains must materialize the
        // fleet oracle once, not once per drained rank (base count is 4).
        assert_eq!(
            dm.shadow_oracle_report_compute_count_for_test() - before,
            1,
            "Barrier-0 must fold all W rank drains with one oracle recompute"
        );

        // Exact routing & oracle parity vs 4 sequential single-drain folds.
        let before_seq = dm_seq.shadow_oracle_report_compute_count_for_test();
        for r in 0..4usize {
            let drain = make_small_drain(r);
            dm_seq.record_shadow_probe_drain(r, &drain).unwrap();
        }
        assert_eq!(
            dm_seq.shadow_oracle_report_compute_count_for_test() - before_seq,
            4
        );
        let _ = dm_seq.flush_and_plan_shadow_refresh().unwrap();
        let snap_batch = dm.shadow_eplb_snapshot().unwrap();
        let snap_seq = dm_seq.shadow_eplb_snapshot().unwrap();
        assert_eq!(snap_batch.routing, snap_seq.routing);
        assert_eq!(
            snap_batch.elastic_active_k_layer_alloc,
            snap_seq.elastic_active_k_layer_alloc
        );

        // All-None Barrier-0 checkpoint must perform zero oracle recomputes.
        let before_empty = dm.shadow_oracle_report_compute_count_for_test();
        let empty_outcomes: Vec<_> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for r in 0..4usize {
                let dm_c = Arc::clone(&dm);
                let hbm_c = Arc::clone(&hbm);
                let ab = &aborted;
                handles.push(scope.spawn(move || {
                    let dev = MockRankDevice {
                        rank: r,
                        ctx: (r as u64 + 1) << 40,
                        hbm: hbm_c,
                        table_uploads: Mutex::new(0),
                    };
                    dm_c.run_lockstep_shadow_refresh_step(r, None, false, &dev, &|| {
                        ab.load(Ordering::Relaxed)
                    })
                    .unwrap()
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(empty_outcomes.len(), 4);
        assert_eq!(
            dm.shadow_oracle_report_compute_count_for_test(),
            before_empty
        );

        // Malformed single drain preserves error parity and skips oracle recompute.
        let bad_layer = ShadowProbeDrain {
            layer_hist_deltas: vec![(99, vec![0u64; 32])],
            ..Default::default()
        };
        assert!(dm.record_shadow_probe_drain(0, &bad_layer).is_err());
        let bad_len = ShadowProbeDrain {
            layer_hist_deltas: vec![(0, vec![0u64; 3])],
            ..Default::default()
        };
        assert!(dm.record_shadow_probe_drain(0, &bad_len).is_err());
        assert_eq!(
            dm.shadow_oracle_report_compute_count_for_test(),
            before_empty
        );
    }

    #[test]
    fn phase1_p2p_failure_leaves_quiesced_neg1_tables_and_never_exposes_torn_weights() {
        let (dm, mut hbm) = setup_world_and_hbm(EpShadowMode::Probe, 1, 8, 2);
        Arc::get_mut(&mut hbm).unwrap().fail_phase1_rank = Some((2, CopyFault::Submit));
        let aborted = AtomicBool::new(false);

        let outcomes: Vec<ShadowRefreshStepOutcome> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for r in 0..4 {
                let dm_c = Arc::clone(&dm);
                let hbm_c = Arc::clone(&hbm);
                let ab = &aborted;
                let mut counts = vec![5u64; 32];
                for e in [28usize, 29, 30, 31] {
                    if e % 4 != r {
                        counts[e] = 400;
                    }
                }
                let drain = ShadowProbeDrain {
                    route_launches: 32,
                    total_routed_tokens: 2000,
                    native_local_tokens: 500,
                    remote_routed_tokens: 1500,
                    layer_hist_deltas: vec![(0, counts)],
                    ..Default::default()
                };
                handles.push(scope.spawn(move || {
                    let dev = MockRankDevice {
                        rank: r,
                        ctx: (r as u64 + 1) << 40,
                        hbm: hbm_c,
                        table_uploads: Mutex::new(0),
                    };
                    dm_c.run_lockstep_shadow_refresh_step(r, Some(drain), false, &dev, &|| {
                        ab.load(Ordering::Relaxed)
                    })
                    .unwrap()
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        for out in outcomes {
            assert!(out.committed.is_none());
            assert!(out.rolled_back);
            // Probe mode keeps sample_enabled = true continuously.
            assert!(out.next_sample_enabled);
        }
        // Refresh epoch stayed 0, and device tables are safely quiesced (-1) so no
        // half-copied slot on rank 2 is ever referenced.
        let snap = dm.shadow_eplb_snapshot().unwrap();
        assert_eq!(snap.refresh_epoch, 0);
        assert_eq!(snap.total_swaps_applied, 0);
        assert_eq!(snap.populated_slots, 0);
        for r in 0..4 {
            let tbl = hbm.read_table_i32((r as u64 + 1) << 40, 0x2000_0000);
            assert!(tbl.iter().all(|&v| v == -1));
        }
    }

    #[test]
    fn phase3_table_failure_rolls_back_all_ranks_cleanly() {
        let (dm, mut hbm) = setup_world_and_hbm(EpShadowMode::Probe, 1, 8, 2);
        Arc::get_mut(&mut hbm).unwrap().fail_phase3_rank = Some(3);
        let aborted = AtomicBool::new(false);

        let outcomes: Vec<ShadowRefreshStepOutcome> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for r in 0..4 {
                let dm_c = Arc::clone(&dm);
                let hbm_c = Arc::clone(&hbm);
                let ab = &aborted;
                let mut counts = vec![5u64; 32];
                for e in [28usize, 29, 30, 31] {
                    if e % 4 != r {
                        counts[e] = 400;
                    }
                }
                let drain = ShadowProbeDrain {
                    route_launches: 32,
                    total_routed_tokens: 2000,
                    native_local_tokens: 500,
                    remote_routed_tokens: 1500,
                    layer_hist_deltas: vec![(0, counts)],
                    ..Default::default()
                };
                handles.push(scope.spawn(move || {
                    let dev = MockRankDevice {
                        rank: r,
                        ctx: (r as u64 + 1) << 40,
                        hbm: hbm_c,
                        table_uploads: Mutex::new(0),
                    };
                    dm_c.run_lockstep_shadow_refresh_step(r, Some(drain), false, &dev, &|| {
                        ab.load(Ordering::Relaxed)
                    })
                    .unwrap()
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        for out in outcomes {
            assert!(out.committed.is_none());
            assert!(out.rolled_back);
        }
        // Ranks 0..2 rolled back their Phase-3 tables to pre-Phase-3 quiesced `-1`.
        for r in 0..4 {
            let tbl = hbm.read_table_i32((r as u64 + 1) << 40, 0x2000_0000);
            assert!(tbl.iter().all(|&v| v == -1));
        }
        let snap = dm.shadow_eplb_snapshot().unwrap();
        assert_eq!(snap.refresh_epoch, 0);
        assert_eq!(snap.total_swaps_applied, 0);
    }

    fn phase3_traffic_drain(rank: usize) -> ShadowProbeDrain {
        let mut counts = vec![5u64; 32];
        for e in [28usize, 29, 30, 31] {
            if e % 4 != rank {
                counts[e] = 400;
            }
        }
        ShadowProbeDrain {
            route_launches: 32,
            total_routed_tokens: 2000,
            native_local_tokens: 500,
            remote_routed_tokens: 1500,
            layer_hist_deltas: vec![(0, counts)],
            ..Default::default()
        }
    }

    fn run_four_rank_probe_round(
        dm: &Arc<DualModeWorldState>,
        hbm: &Arc<MockFleetHbm>,
    ) -> Vec<ShadowRefreshStepOutcome> {
        four_rank_probe_results(dm, hbm)
            .into_iter()
            .map(Result::unwrap)
            .collect()
    }

    fn four_rank_probe_results(
        dm: &Arc<DualModeWorldState>,
        hbm: &Arc<MockFleetHbm>,
    ) -> Vec<Result<ShadowRefreshStepOutcome>> {
        let aborted = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for r in 0..4 {
                let dm_c = Arc::clone(dm);
                let hbm_c = Arc::clone(hbm);
                let ab = &aborted;
                let drain = phase3_traffic_drain(r);
                handles.push(scope.spawn(move || {
                    let dev = MockRankDevice {
                        rank: r,
                        ctx: (r as u64 + 1) << 40,
                        hbm: hbm_c,
                        table_uploads: Mutex::new(0),
                    };
                    dm_c.run_lockstep_shadow_refresh_step(r, Some(drain), false, &dev, &|| {
                        ab.load(Ordering::Relaxed)
                    })
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }

    #[test]
    fn failed_model_fence_stops_every_rank_after_peer_repairs() {
        let (dm, mut hbm) = setup_world_and_hbm(EpShadowMode::Probe, 1, 8, 2);
        let initial: Vec<_> = (0..4)
            .map(|r| hbm.read_table_i32((r as u64 + 1) << 40, 0x2000_0000))
            .collect();
        Arc::get_mut(&mut hbm).unwrap().fail_phase1_rank = Some((2, CopyFault::ModelFence));
        for result in four_rank_probe_results(&dm, &hbm) {
            let error = result.unwrap_err();
            assert!(!error.is::<ShadowPlanSkipped>());
            assert!(error
                .to_string()
                .contains("Phase 0b rollback unconfirmed on rank 2"));
        }
        assert_eq!(*hbm.p2p_ops.lock().unwrap(), 0);
        assert_eq!(dm.shadow_eplb_snapshot().unwrap().refresh_epoch, 0);
        for (rank, before) in initial.iter().enumerate() {
            assert_eq!(
                &hbm.read_table_i32((rank as u64 + 1) << 40, 0x2000_0000),
                before
            );
        }
    }

    #[test]
    fn failed_shadow_copy_fence_stops_every_rank_even_after_submission_failure() {
        for fault in [CopyFault::Fence, CopyFault::Both] {
            let (dm, mut hbm) = setup_world_and_hbm(EpShadowMode::Probe, 1, 8, 2);
            Arc::get_mut(&mut hbm).unwrap().fail_phase1_rank = Some((2, fault));
            for result in four_rank_probe_results(&dm, &hbm) {
                let error = result.unwrap_err();
                assert!(!error.is::<ShadowPlanSkipped>());
                assert!(error.to_string().contains("settlement failed on rank 2"));
            }
            assert_eq!(dm.shadow_eplb_snapshot().unwrap().refresh_epoch, 0);
        }
    }

    #[test]
    fn failed_redirect_repair_stops_every_rank_after_partial_publication() {
        for (phase, attempt) in [("Phase 0b", 2), ("Phase 3", 3)] {
            let (dm, mut hbm) = setup_world_and_hbm(EpShadowMode::Probe, 1, 8, 2);
            let faults = Arc::get_mut(&mut hbm).unwrap();
            if attempt == 2 {
                faults.fail_phase0_post_copy_rank = Some(0);
                faults.fail_phase3_rank = Some(0); // Restoring the occupied table.
            } else {
                faults.fail_phase3_post_copy_rank = Some(0);
                faults.fail_phase0_rank = Some((0, attempt)); // Restoring -1.
            }
            for result in four_rank_probe_results(&dm, &hbm) {
                let error = result.unwrap_err();
                assert!(!error.is::<ShadowPlanSkipped>());
                assert!(error
                    .to_string()
                    .contains(&format!("{phase} rollback unconfirmed on rank 0")));
            }
            assert_eq!(dm.shadow_eplb_snapshot().unwrap().refresh_epoch, 0);
            let table = hbm.read_table_i32(1 << 40, 0x2000_0000);
            assert_eq!(table.iter().all(|&v| v == -1), attempt == 2);
        }
    }

    #[test]
    fn phase0b_post_copy_upload_failure_rolls_back_failing_patch_to_initial_tables() {
        let (dm, mut hbm) = setup_world_and_hbm(EpShadowMode::Probe, 1, 8, 2);
        let initial: Vec<Vec<i32>> = (0..4)
            .map(|r| hbm.read_table_i32((r as u64 + 1) << 40, 0x2000_0000))
            .collect();
        Arc::get_mut(&mut hbm).unwrap().fail_phase0_post_copy_rank = Some(0);

        let outcomes = run_four_rank_probe_round(&dm, &hbm);
        for out in outcomes {
            assert!(out.committed.is_none());
            assert!(out.rolled_back);
        }
        for (r, expected) in initial.iter().enumerate() {
            let tbl = hbm.read_table_i32((r as u64 + 1) << 40, 0x2000_0000);
            assert_eq!(
                &tbl, expected,
                "rank {r} must restore its pre-quiesce table after a failing Phase-0b post-copy sync"
            );
        }
    }

    #[test]
    fn phase3_post_copy_upload_failure_rolls_back_failing_patch_to_quiesced_tables() {
        let (dm, mut hbm) = setup_world_and_hbm(EpShadowMode::Probe, 1, 8, 2);
        Arc::get_mut(&mut hbm).unwrap().fail_phase3_post_copy_rank = Some(3);

        let outcomes = run_four_rank_probe_round(&dm, &hbm);
        for out in outcomes {
            assert!(out.committed.is_none());
            assert!(out.rolled_back);
        }
        for r in 0..4 {
            let tbl = hbm.read_table_i32((r as u64 + 1) << 40, 0x2000_0000);
            assert!(
                tbl.iter().all(|&v| v == -1),
                "rank {r} must roll its landed Phase-3 upload back to quiesced -1 after a post-copy sync failure"
            );
        }
    }

    #[test]
    fn warming_or_idle_keeps_sample_gate_armed_static_skips_and_circuit_breaker_trips() {
        // 1. Sub-threshold warmup traffic (`< min_bank_remote_tokens = 512`) and
        //    empty idle rounds must NOT prematurely advance duty-cycle sleep.
        let (dm, hbm) = setup_world_and_hbm(EpShadowMode::Auto, 1, 8, 2);
        let aborted = AtomicBool::new(false);
        for round in 0..6 {
            let outs: Vec<ShadowRefreshStepOutcome> = std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for r in 0..4 {
                    let dm_c = Arc::clone(&dm);
                    let hbm_c = Arc::clone(&hbm);
                    let ab = &aborted;
                    let drain = if round % 2 == 0 {
                        let mut counts = vec![0u64; 32];
                        counts[(r + 1) % 4] = 10; // tiny noise well below 512
                        Some(ShadowProbeDrain {
                            route_launches: 1,
                            total_routed_tokens: 10,
                            remote_routed_tokens: 10,
                            layer_hist_deltas: vec![(0, counts)],
                            ..Default::default()
                        })
                    } else {
                        None
                    };
                    handles.push(scope.spawn(move || {
                        let dev = MockRankDevice {
                            rank: r,
                            ctx: (r as u64 + 1) << 40,
                            hbm: hbm_c,
                            table_uploads: Mutex::new(0),
                        };
                        dm_c.run_lockstep_shadow_refresh_step(r, drain, false, &dev, &|| {
                            ab.load(Ordering::Relaxed)
                        })
                        .unwrap()
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for out in outs {
                assert!(out.committed.is_none());
                assert!(!out.rolled_back);
                assert!(
                    out.next_sample_enabled,
                    "round {round}: warmup/idle must keep sample_gate armed"
                );
            }
        }
        assert_eq!(*hbm.p2p_ops.lock().unwrap(), 0);

        // 2. Three consecutive Phase-1 P2P failures trip the circuit breaker and
        //    stop issuing further P2P copies in Auto mode.
        let (dm_cb, mut hbm_cb) = setup_world_and_hbm(EpShadowMode::Auto, 1, 8, 2);
        Arc::get_mut(&mut hbm_cb).unwrap().fail_phase1_rank = Some((1, CopyFault::Submit));
        let hot_drain = |r: usize| {
            let mut counts = vec![5u64; 32];
            for e in [28usize, 29, 30, 31] {
                if e % 4 != r {
                    counts[e] = 400;
                }
            }
            ShadowProbeDrain {
                route_launches: 32,
                total_routed_tokens: 2000,
                native_local_tokens: 500,
                remote_routed_tokens: 1500,
                layer_hist_deltas: vec![(0, counts)],
                ..Default::default()
            }
        };
        for attempt in 0..MAX_CONSECUTIVE_REFRESH_FAILURES {
            let outs: Vec<ShadowRefreshStepOutcome> = std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for r in 0..4 {
                    let dm_c = Arc::clone(&dm_cb);
                    let hbm_c = Arc::clone(&hbm_cb);
                    let ab = &aborted;
                    let drain = hot_drain(r);
                    handles.push(scope.spawn(move || {
                        let dev = MockRankDevice {
                            rank: r,
                            ctx: (r as u64 + 1) << 40,
                            hbm: hbm_c,
                            table_uploads: Mutex::new(0),
                        };
                        dm_c.run_lockstep_shadow_refresh_step(r, Some(drain), false, &dev, &|| {
                            ab.load(Ordering::Relaxed)
                        })
                        .unwrap()
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for out in outs {
                assert!(out.rolled_back, "attempt {attempt} should roll back");
            }
        }
        let p2p_before = *hbm_cb.p2p_ops.lock().unwrap();
        let after_trip: Vec<ShadowRefreshStepOutcome> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for r in 0..4 {
                let dm_c = Arc::clone(&dm_cb);
                let hbm_c = Arc::clone(&hbm_cb);
                let ab = &aborted;
                let drain = hot_drain(r);
                handles.push(scope.spawn(move || {
                    let dev = MockRankDevice {
                        rank: r,
                        ctx: (r as u64 + 1) << 40,
                        hbm: hbm_c,
                        table_uploads: Mutex::new(0),
                    };
                    dm_c.run_lockstep_shadow_refresh_step(r, Some(drain), false, &dev, &|| {
                        ab.load(Ordering::Relaxed)
                    })
                    .unwrap()
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(*hbm_cb.p2p_ops.lock().unwrap(), p2p_before);
        for out in after_trip {
            assert!(out.committed.is_none());
            assert!(!out.rolled_back);
            assert!(
                !out.next_sample_enabled,
                "circuit-open Auto mode must turn sample_gate off"
            );
        }

        // 3. Static mode reports shadow_eplb_adaptive_ready() == false and never swaps.
        let (dm_static, _hbm_static) = setup_world_and_hbm(EpShadowMode::Static, 1, 8, 2);
        assert!(!dm_static.shadow_eplb_adaptive_ready());
    }

    #[test]
    fn self_test_gate_blocks_swaps_and_ewma_then_clean_exit_adapts_immediately() {
        let layers = 2;
        let local_experts = 8;
        let k = 2;
        let (dm, hbm) = setup_world_and_hbm(EpShadowMode::Auto, layers, local_experts, k);
        let aborted = AtomicBool::new(false);

        let make_drain = |rank: usize, hot_start: usize| {
            let mut layer_hist_deltas = Vec::with_capacity(layers);
            for l in 0..layers {
                let mut counts = vec![5u64; 32];
                for (e, slot) in counts.iter_mut().enumerate().skip(hot_start).take(4) {
                    if e % 4 != rank {
                        *slot = 500;
                    }
                }
                layer_hist_deltas.push((l, counts));
            }
            ShadowProbeDrain {
                route_launches: 32,
                total_routed_tokens: 4_000,
                native_local_tokens: 1_000,
                remote_routed_tokens: 3_000,
                layer_hist_deltas,
                ..Default::default()
            }
        };

        // Enter boot self-test window on all 4 ranks.
        for _ in 0..4 {
            dm.enter_shadow_self_test_window();
        }
        assert!(dm.shadow_self_test_gated());

        // Even with asymmetric per-rank `self_test_active` flags and heavy
        // synthetic drains, Barrier 0 completes lockstep with zero swaps, zero
        // EWMA/oracle pollution, and `next_sample_enabled == false`.
        let gated_outcomes: Vec<ShadowRefreshStepOutcome> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for r in 0..4 {
                let dm_c = Arc::clone(&dm);
                let hbm_c = Arc::clone(&hbm);
                let ab = &aborted;
                let drain = make_drain(r, 12);
                handles.push(scope.spawn(move || {
                    let dev = MockRankDevice {
                        rank: r,
                        ctx: (r as u64 + 1) << 40,
                        hbm: hbm_c,
                        table_uploads: Mutex::new(0),
                    };
                    dm_c.run_lockstep_shadow_refresh_step(r, Some(drain), r == 0, &dev, &|| {
                        ab.load(Ordering::Relaxed)
                    })
                    .unwrap()
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for out in &gated_outcomes {
            assert!(out.committed.is_none());
            assert!(!out.rolled_back);
            assert!(!out.next_sample_enabled);
        }
        assert_eq!(*hbm.p2p_ops.lock().unwrap(), 0);
        let gated_snap = dm.shadow_eplb_snapshot().unwrap();
        assert_eq!(gated_snap.refresh_epoch, 0);
        assert_eq!(gated_snap.total_swaps_applied, 0);
        assert_eq!(gated_snap.routing.route_launches, 0);
        assert_eq!(gated_snap.routing.oracle_topk_remote_deflected_bps, 0);

        // Also verify direct drains folded before exit are scrubbed cleanly by
        // `exit_shadow_self_test_window` while preserving `graphs_patched`/`nodes_patched`.
        dm.record_shadow_probe_graph_patched(40);
        dm.record_shadow_probe_drain(0, &make_drain(0, 12)).unwrap();
        for r in 0..4 {
            dm.exit_shadow_self_test_window(r);
        }
        assert!(!dm.shadow_self_test_gated());
        let post_exit = dm.shadow_eplb_snapshot().unwrap();
        assert_eq!(post_exit.routing.graphs_patched, 1);
        assert_eq!(post_exit.routing.nodes_patched, 40);
        assert_eq!(post_exit.routing.route_launches, 0);
        assert_eq!(post_exit.routing.oracle_topk_remote_deflected_bps, 0);
        assert_eq!(post_exit.routing.oracle_curve.uniform_bps, [0; 5]);
        assert!(post_exit.elastic_active_k_layer_alloc.is_empty());

        // First real live-traffic checkpoint adapts immediately to experts 28..31
        // on epoch 1 with non-zero uniform & elastic oracle curves.
        let live_outcomes: Vec<ShadowRefreshStepOutcome> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for r in 0..4 {
                let dm_c = Arc::clone(&dm);
                let hbm_c = Arc::clone(&hbm);
                let ab = &aborted;
                let drain = make_drain(r, 28);
                handles.push(scope.spawn(move || {
                    let dev = MockRankDevice {
                        rank: r,
                        ctx: (r as u64 + 1) << 40,
                        hbm: hbm_c,
                        table_uploads: Mutex::new(0),
                    };
                    dm_c.run_lockstep_shadow_refresh_step(r, Some(drain), false, &dev, &|| {
                        ab.load(Ordering::Relaxed)
                    })
                    .unwrap()
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for out in &live_outcomes {
            let receipt = out.committed.expect("first live round must adapt");
            assert_eq!(receipt.epoch, 1);
            assert_eq!(receipt.swaps_applied, layers * 4 * k);
            assert!(out.next_sample_enabled);
        }
        let live_snap = dm.shadow_eplb_snapshot().unwrap();
        assert_eq!(live_snap.refresh_epoch, 1);
        assert!(live_snap.routing.oracle_topk_remote_deflected_bps > 0);
        assert_eq!(
            live_snap.routing.oracle_curve.uniform_bps[1],
            live_snap.routing.oracle_topk_remote_deflected_bps
        );
        assert!(
            live_snap.routing.oracle_curve.elastic_bps[1]
                >= live_snap.routing.oracle_curve.uniform_bps[1]
        );
        assert_eq!(live_snap.elastic_active_k_layer_alloc.len(), layers);
    }

    #[test]
    fn shadow_reduce_exchange_timeout_withdraws_slot_and_next_epoch_recovers() {
        let exchange = ShadowReduceExchange::<u32, u32>::new(2, Duration::from_millis(80));
        let err = exchange
            .exchange_and_reduce(0, 1, &|| false, |values| values.into_iter().sum())
            .unwrap_err();
        assert!(
            format!("{err:#}").contains("timed out"),
            "expected timeout, got {err:#}"
        );
        {
            let st = exchange.state.lock().unwrap();
            assert!(st.slots.iter().all(Option::is_none));
            assert_eq!(st.arrived, 0);
            assert_eq!(st.completed_epoch, 0);
        }

        std::thread::scope(|scope| {
            let peer = scope.spawn(|| {
                exchange
                    .exchange_and_reduce(1, 2, &|| false, |values| values.into_iter().sum())
                    .unwrap()
            });
            let rank0 = exchange
                .exchange_and_reduce(0, 3, &|| false, |values| values.into_iter().sum())
                .unwrap();
            let rank1 = peer.join().unwrap();
            assert_eq!(*rank0, 5);
            assert_eq!(*rank1, 5);
        });
    }

    #[test]
    fn shadow_rank_exchange_abort_withdraws_slot_so_retry_completes() {
        let exchange = ShadowRankExchange::<u32>::new(2, Duration::from_millis(80));
        let err = exchange.exchange(0, 7, &|| true).unwrap_err();
        assert!(
            format!("{err:#}").contains("aborted"),
            "expected abort, got {err:#}"
        );
        {
            let st = exchange.state.lock().unwrap();
            assert!(st.slots.iter().all(Option::is_none));
            assert_eq!(st.arrived, 0);
        }

        std::thread::scope(|scope| {
            let peer = scope.spawn(|| exchange.exchange(1, 8, &|| false).unwrap());
            let rank0 = exchange.exchange(0, 9, &|| false).unwrap();
            let rank1 = peer.join().unwrap();
            assert_eq!(*rank0, vec![9, 8]);
            assert_eq!(*rank1, vec![9, 8]);
        });
    }

    #[test]
    fn lockstep_4rank_csf_shadow_refresh_copies_6_planes_and_rebases_page_bases() {
        use crate::dual_mode::shadow_csf::{CsfProjection, CsfStorageLayout, ShadowCsfPlaneSpan};

        // Compact MXFP4 CSF geometry (hidden=512, inter=256, local=4, K=2 -> 6 experts, C=16).
        let world = 4usize;
        let local_experts = 4usize;
        let k = 2usize;
        let total_slots = local_experts + k;
        let total_experts = world * local_experts;
        let w1_stride = 256 * 512; // 131,072 B
        let w2_stride = 512 * 128; // 65,536 B
        let w13_layout = CsfStorageLayout::compute(total_slots, 2, 256, 16, 16).unwrap();
        let w2_layout = CsfStorageLayout::compute(total_slots, 1, 512, 8, 16).unwrap();

        let mut par = ParallelismContract::dp_ep(
            world,
            EpCodec::Mxfp8,
            EpCodec::Bf16,
            EpExpertLayout::Interleaved,
            false,
        )
        .unwrap();
        par.narrow_mode = Some(NarrowModeContract::tp_ep(16).unwrap());
        par.ep_shadow = Some(
            EpShadowContract::new(k, EpShadowSelection::Profile, Some([0xaa; 32]))
                .unwrap()
                .with_csf_record_capacities([16; 40], [16; 40])
                .unwrap(),
        );
        let dm = Arc::new(DualModeWorldState::new(
            crate::dual_mode::DualModePolicy::for_narrow_lanes(world, 16),
        ));
        dm.set_shadow_runtime_config(EpShadowMode::Auto, par.ep_shadow.unwrap());

        let w1_va = 0x1000_0000u64;
        let w2_va = 0x2000_0000u64;
        let csf_w13_va = 0x3000_0000u64;
        let csf_w2_va = 0x4000_0000u64;
        let table_va = 0x5000_0000u64;

        let mut mem: HashMap<(u64, u64), Vec<u8>> = HashMap::new();
        let seed_csf_buffer = |rank: usize, layout: &CsfStorageLayout, proj_tag: u8| -> Vec<u8> {
            let mut buf = vec![0u8; layout.total_bytes];
            buf[..8].copy_from_slice(&(layout.values_offset as u64).to_le_bytes());
            for slot in 0..total_slots {
                let slices = layout.plane_slices_for_expert(0x1000, slot).unwrap();
                for (plane_idx, (va, len)) in slices.into_iter().enumerate() {
                    let off = (va - 0x1000) as usize;
                    if plane_idx == 2 {
                        // `page_bases`: absolute record index `sub_slot * C + page_idx`.
                        let words = len / 4;
                        let words_per_sec = words / layout.sections;
                        for sec in 0..layout.sections {
                            let sub_slot = slot * layout.sections + sec;
                            for p in 0..words_per_sec {
                                let rec = (sub_slot * layout.record_capacity + p) as u32;
                                let w_off = off + (sec * words_per_sec + p) * 4;
                                buf[w_off..w_off + 4].copy_from_slice(&rec.to_le_bytes());
                            }
                        }
                    } else {
                        let tag = ((rank as u8) << 5)
                            ^ (proj_tag << 4)
                            ^ ((plane_idx as u8) << 2)
                            ^ (slot as u8);
                        buf[off..off + len].fill(tag);
                    }
                }
            }
            buf
        };

        for r in 0..world {
            let ctx = (r as u64 + 1) << 40;
            let mut w1_buf = vec![0u8; total_slots * w1_stride];
            let mut w2_buf = vec![0u8; total_slots * w2_stride];
            for slot in 0..local_experts {
                let ge = (slot * world + r) as u8;
                w1_buf[slot * w1_stride..(slot + 1) * w1_stride].fill(ge.wrapping_add(1));
                w2_buf[slot * w2_stride..(slot + 1) * w2_stride].fill(ge.wrapping_add(101));
            }
            mem.insert((ctx, w1_va), w1_buf);
            mem.insert((ctx, w2_va), w2_buf);
            mem.insert((ctx, csf_w13_va), seed_csf_buffer(r, &w13_layout, 1));
            mem.insert((ctx, csf_w2_va), seed_csf_buffer(r, &w2_layout, 2));
            let init_slots = vec![None; k];
            let table = build_shadow_expert_table(
                &init_slots,
                r,
                world,
                local_experts,
                EpExpertLayout::Interleaved,
            )
            .unwrap();
            let table_bytes: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
            mem.insert((ctx, table_va), table_bytes);

            let reg = ShadowRankRegistration {
                rank: r,
                world_size: world,
                total_experts,
                local_experts,
                shadow_slots_per_rank: k,
                model_layer_ids: vec![0],
                planes_per_layer: 4,
                bytes_per_expert_layer: (w1_stride + w2_stride) as u64
                    + w13_layout.bytes_per_logical_expert()
                    + w2_layout.bytes_per_logical_expert(),
                bindings: vec![ShadowLayerRankBinding {
                    layer: 0,
                    rank: r,
                    ctx,
                    stream: 0x100 + r as u64,
                    planes: vec![
                        ShadowExpertPlaneSpan {
                            base_va: w1_va,
                            expert_stride_bytes: w1_stride,
                            num_slots: total_slots,
                        },
                        ShadowExpertPlaneSpan {
                            base_va: w2_va,
                            expert_stride_bytes: w2_stride,
                            num_slots: total_slots,
                        },
                    ],
                    csf_planes: vec![
                        ShadowCsfPlaneSpan {
                            projection: CsfProjection::W13,
                            base_va: csf_w13_va,
                            layout: w13_layout,
                            host_native_page_bases: None,
                        },
                        ShadowCsfPlaneSpan {
                            projection: CsfProjection::W2,
                            base_va: csf_w2_va,
                            layout: w2_layout,
                            host_native_page_bases: None,
                        },
                    ],
                    shadow_table_va: table_va,
                    shadow_table_bytes: total_experts * 4,
                }],
                initial_slots: Some(vec![init_slots]),
            };
            dm.register_shadow_rank_memory(reg, &par).unwrap();
        }

        let hbm = Arc::new(MockFleetHbm {
            mem: Mutex::new(mem),
            p2p_ops: Mutex::new(0),
            fail_phase0_rank: None,
            fail_phase0_post_copy_rank: None,
            fail_phase1_rank: None,
            fail_phase3_rank: None,
            fail_phase3_post_copy_rank: None,
            read_device_calls: Mutex::new(0),
            stream0_syncs: Mutex::new(0),
        });

        // Drive hot remote expert 13 (owned by rank 1, native slot 3) on rank 0 across 3 windows
        // to cross warm-up and trigger a live CSF swap into rank 0's shadow slot 0 (MoE slot 4).
        let mut committed = None;
        for _ in 0..4 {
            let mut results = Vec::new();
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for r in 0..world {
                    let dm_c = Arc::clone(&dm);
                    let hbm_c = Arc::clone(&hbm);
                    handles.push(scope.spawn(move || {
                        let dev = MockRankDevice {
                            rank: r,
                            ctx: (r as u64 + 1) << 40,
                            hbm: hbm_c,
                            table_uploads: Mutex::new(0),
                        };
                        let mut hist = vec![0u64; total_experts];
                        if r == 0 {
                            hist[13] = 500; // rank 1 native slot 3
                        } else {
                            hist[r] = 500; // native only
                        }
                        let drain = ShadowProbeDrain {
                            route_launches: 10,
                            total_routed_tokens: 500,
                            native_local_tokens: if r == 0 { 0 } else { 500 },
                            remote_routed_tokens: if r == 0 { 500 } else { 0 },
                            shadow_hit_tokens: 0,
                            baseline_remote_sends: if r == 0 { 500 } else { 0 },
                            actual_remote_sends: if r == 0 { 500 } else { 0 },
                            eliminated_remote_sends: 0,
                            layer_hist_deltas: vec![(0, hist)],
                        };
                        dm_c.run_lockstep_shadow_refresh_step(r, Some(drain), false, &dev, &|| {
                            false
                        })
                        .unwrap()
                    }));
                }
                for h in handles {
                    results.push(h.join().unwrap());
                }
            });
            if let Some(receipt) = results[0].committed {
                committed = Some(receipt);
                break;
            }
        }
        let receipt = committed.expect("live 6-plane CSF swap must commit");
        assert!(receipt.swaps_applied >= 1);

        // Verify rank 0's shadow table maps global expert 13 -> local MoE slot 4 (`dst_e = 4`).
        let dst_ctx = 1u64 << 40;
        let src_ctx = 2u64 << 40;
        let guard = hbm.mem.lock().unwrap();
        let table_raw = &guard[&(dst_ctx, table_va)];
        let table: Vec<i32> = table_raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(table[13], 4, "expert 13 must redirect to shadow slot 4");

        // Verify fixed-stride w1_fp4 & w2_fp4 were copied from rank 1 native slot 3.
        assert!(guard[&(dst_ctx, w1_va)][4 * w1_stride..5 * w1_stride]
            .iter()
            .all(|&b| b == 13u8.wrapping_add(1)));
        assert!(guard[&(dst_ctx, w2_va)][4 * w2_stride..5 * w2_stride]
            .iter()
            .all(|&b| b == 13u8.wrapping_add(101)));

        // Verify ALL 6 CSF planes AND rebased `page_bases` in BOTH W13 (sec=2) and W2 (sec=1)!
        for (va, layout) in [(csf_w13_va, &w13_layout), (csf_w2_va, &w2_layout)] {
            let src_buf = &guard[&(src_ctx, va)];
            let dst_buf = &guard[&(dst_ctx, va)];
            let (src_e, dst_e) = (3usize, 4usize);
            let src_slices = layout.plane_slices_for_expert(va, src_e).unwrap();
            let dst_slices = layout.plane_slices_for_expert(va, dst_e).unwrap();
            let expected_delta =
                ((dst_e - src_e) * layout.sections * layout.record_capacity) as u32;
            for plane_idx in 0..6 {
                let s_off = (src_slices[plane_idx].0 - va) as usize;
                let d_off = (dst_slices[plane_idx].0 - va) as usize;
                let len = src_slices[plane_idx].1;
                if plane_idx == 2 {
                    // Every `page_bases` u32 must equal `src_val + (dst_e - src_e) * sec * C`!
                    for w in 0..(len / 4) {
                        let s_val = u32::from_le_bytes(
                            src_buf[s_off + w * 4..s_off + (w + 1) * 4]
                                .try_into()
                                .unwrap(),
                        );
                        let d_val = u32::from_le_bytes(
                            dst_buf[d_off + w * 4..d_off + (w + 1) * 4]
                                .try_into()
                                .unwrap(),
                        );
                        assert_eq!(
                            d_val,
                            s_val + expected_delta,
                            "page_bases word {w} must be rebased by +{expected_delta}"
                        );
                    }
                } else {
                    assert_eq!(
                        &dst_buf[d_off..d_off + len],
                        &src_buf[s_off..s_off + len],
                        "CSF plane {plane_idx} must match source native slot byte-for-byte"
                    );
                }
            }
        }
    }

    /// Build a 4-rank CSF shadow fixture matching the live DSV4.1 6-plane
    /// geometry (`W13` sec=2, `W2` sec=1) with optional boot-time host caching
    /// of native `page_bases` via `verify_and_cache_csf_storage_with_reader`.
    #[allow(clippy::type_complexity)]
    fn build_csf_shadow_fixture(
        cache_host_page_bases: bool,
        fail_phase1_rank: Option<(usize, CopyFault)>,
    ) -> (
        Arc<DualModeWorldState>,
        Arc<MockFleetHbm>,
        u64,
        u64,
        u64,
        crate::dual_mode::shadow_csf::CsfStorageLayout,
        crate::dual_mode::shadow_csf::CsfStorageLayout,
    ) {
        use crate::dual_mode::shadow_csf::{CsfProjection, CsfStorageLayout, ShadowCsfPlaneSpan};
        use crate::dual_mode::shadow_probe::verify_and_cache_csf_storage_with_reader;

        let world = 4usize;
        let local_experts = 4usize;
        let k = 2usize;
        let total_slots = local_experts + k;
        let total_experts = world * local_experts;
        let w1_stride = 64usize;
        let w2_stride = 32usize;
        let w13_layout = CsfStorageLayout::compute(total_slots, 2, 16, 64, 32).unwrap();
        let w2_layout = CsfStorageLayout::compute(total_slots, 1, 16, 64, 32).unwrap();

        let mut par = ParallelismContract::dp_ep(
            world,
            EpCodec::Mxfp8,
            EpCodec::Bf16,
            EpExpertLayout::Interleaved,
            false,
        )
        .unwrap();
        par.narrow_mode = Some(NarrowModeContract::tp_ep(16).unwrap());
        par.ep_shadow = Some(
            EpShadowContract::new(k, EpShadowSelection::Profile, Some([0xab; 32]))
                .unwrap()
                .with_csf_record_capacities([32; 40], [32; 40])
                .unwrap(),
        );
        let dm = Arc::new(DualModeWorldState::new(
            crate::dual_mode::DualModePolicy::for_narrow_lanes(world, 16),
        ));
        dm.set_shadow_runtime_config(EpShadowMode::Auto, par.ep_shadow.unwrap());

        let w1_va = 0x1000_0000u64;
        let w2_va = 0x2000_0000u64;
        let csf_w13_va = 0x3000_0000u64;
        let csf_w2_va = 0x4000_0000u64;
        let table_va = 0x5000_0000u64;

        let mut mem: HashMap<(u64, u64), Vec<u8>> = HashMap::new();
        for r in 0..world {
            let ctx = (r as u64 + 1) << 40;
            let mut w1 = vec![0u8; total_slots * w1_stride];
            let mut w2 = vec![0u8; total_slots * w2_stride];
            for e in 0..local_experts {
                let ge = e * world + r;
                w1[e * w1_stride..(e + 1) * w1_stride].fill((ge as u8).wrapping_add(1));
                w2[e * w2_stride..(e + 1) * w2_stride].fill((ge as u8).wrapping_add(101));
            }
            mem.insert((ctx, w1_va), w1);
            mem.insert((ctx, w2_va), w2);

            for (va, layout, salt) in [
                (csf_w13_va, &w13_layout, 0x10u8),
                (csf_w2_va, &w2_layout, 0x80u8),
            ] {
                let mut buf = vec![0u8; layout.total_bytes];
                buf[0..8].copy_from_slice(&(layout.values_offset as u64).to_le_bytes());
                for e in 0..local_experts {
                    let slices = layout.plane_slices_for_expert(va, e).unwrap();
                    for (plane_idx, &(s_va, s_len)) in slices.iter().enumerate() {
                        let off = (s_va - va) as usize;
                        if plane_idx == 2 {
                            let pages_per_slot = s_len / (4 * layout.sections);
                            for sec in 0..layout.sections {
                                let slot_idx = e * layout.sections + sec;
                                let base_rec = (slot_idx * layout.record_capacity) as u32;
                                for p in 0..pages_per_slot {
                                    let val = base_rec + (p as u32) * 3;
                                    let w_off = off + (sec * pages_per_slot + p) * 4;
                                    buf[w_off..w_off + 4].copy_from_slice(&val.to_le_bytes());
                                }
                            }
                        } else {
                            let tag = salt
                                .wrapping_add((r as u8) * 17)
                                .wrapping_add((e as u8) * 7)
                                .wrapping_add(plane_idx as u8);
                            buf[off..off + s_len].fill(tag);
                        }
                    }
                }
                mem.insert((ctx, va), buf);
            }

            let init_slots: Vec<Option<u32>> = vec![None; k];
            let table = build_shadow_expert_table(
                &init_slots,
                r,
                world,
                local_experts,
                EpExpertLayout::Interleaved,
            )
            .unwrap();
            let table_bytes: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
            mem.insert((ctx, table_va), table_bytes);

            let mut reg = ShadowRankRegistration {
                rank: r,
                world_size: world,
                total_experts,
                local_experts,
                shadow_slots_per_rank: k,
                model_layer_ids: vec![0],
                planes_per_layer: 4,
                bytes_per_expert_layer: (w1_stride + w2_stride) as u64
                    + w13_layout.bytes_per_logical_expert()
                    + w2_layout.bytes_per_logical_expert(),
                bindings: vec![ShadowLayerRankBinding {
                    layer: 0,
                    rank: r,
                    ctx,
                    stream: 0x100 + r as u64,
                    planes: vec![
                        ShadowExpertPlaneSpan {
                            base_va: w1_va,
                            expert_stride_bytes: w1_stride,
                            num_slots: total_slots,
                        },
                        ShadowExpertPlaneSpan {
                            base_va: w2_va,
                            expert_stride_bytes: w2_stride,
                            num_slots: total_slots,
                        },
                    ],
                    csf_planes: vec![
                        ShadowCsfPlaneSpan {
                            projection: CsfProjection::W13,
                            base_va: csf_w13_va,
                            layout: w13_layout,
                            host_native_page_bases: None,
                        },
                        ShadowCsfPlaneSpan {
                            projection: CsfProjection::W2,
                            base_va: csf_w2_va,
                            layout: w2_layout,
                            host_native_page_bases: None,
                        },
                    ],
                    shadow_table_va: table_va,
                    shadow_table_bytes: total_experts * 4,
                }],
                initial_slots: Some(vec![init_slots]),
            };
            if cache_host_page_bases {
                let mut boot_reader = |va: u64, dst: &mut [u8]| -> Result<()> {
                    let (&(_, base), buf) = mem
                        .iter()
                        .find(|(&(c, b), buf)| {
                            c == ctx && va >= b && va + (dst.len() as u64) <= b + buf.len() as u64
                        })
                        .ok_or_else(|| anyhow::anyhow!("missing boot buffer at {va:#x}"))?;
                    let off = (va - base) as usize;
                    dst.copy_from_slice(&buf[off..off + dst.len()]);
                    Ok(())
                };
                verify_and_cache_csf_storage_with_reader(&mut boot_reader, &mut reg).unwrap();
                assert!(reg.bindings[0]
                    .csf_planes
                    .iter()
                    .all(|p| p.host_native_page_bases.is_some()));
            }
            dm.register_shadow_rank_memory(reg, &par).unwrap();
        }

        let hbm = Arc::new(MockFleetHbm {
            mem: Mutex::new(mem),
            p2p_ops: Mutex::new(0),
            fail_phase0_rank: None,
            fail_phase0_post_copy_rank: None,
            fail_phase1_rank,
            fail_phase3_rank: None,
            fail_phase3_post_copy_rank: None,
            read_device_calls: Mutex::new(0),
            stream0_syncs: Mutex::new(0),
        });
        (
            dm, hbm, csf_w13_va, csf_w2_va, table_va, w13_layout, w2_layout,
        )
    }

    fn run_one_csf_window(
        dm: &Arc<DualModeWorldState>,
        hbm: &Arc<MockFleetHbm>,
        hot_dst_rank: usize,
        hot_global_expert: usize,
    ) -> Vec<Result<ShadowRefreshStepOutcome>> {
        let world = 4usize;
        let total_experts = 16usize;
        let mut results = Vec::new();
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for r in 0..world {
                let dm_c = Arc::clone(dm);
                let hbm_c = Arc::clone(hbm);
                handles.push(scope.spawn(move || {
                    let dev = MockRankDevice {
                        rank: r,
                        ctx: (r as u64 + 1) << 40,
                        hbm: hbm_c,
                        table_uploads: Mutex::new(0),
                    };
                    let mut hist = vec![0u64; total_experts];
                    if r == hot_dst_rank {
                        hist[hot_global_expert] = 500;
                    } else {
                        hist[r] = 500;
                    }
                    let drain = ShadowProbeDrain {
                        route_launches: 10,
                        total_routed_tokens: 500,
                        native_local_tokens: if r == hot_dst_rank { 0 } else { 500 },
                        remote_routed_tokens: if r == hot_dst_rank { 500 } else { 0 },
                        shadow_hit_tokens: 0,
                        baseline_remote_sends: if r == hot_dst_rank { 500 } else { 0 },
                        actual_remote_sends: if r == hot_dst_rank { 500 } else { 0 },
                        eliminated_remote_sends: 0,
                        layer_hist_deltas: vec![(0, hist)],
                    };
                    dm_c.run_lockstep_shadow_refresh_step(r, Some(drain), false, &dev, &|| false)
                }));
            }
            for h in handles {
                results.push(h.join().unwrap());
            }
        });
        results
    }

    /// Forced post-P2P `read_device_bytes` failure on rank 2 (reproducing the
    /// live stress-run `shadow copy settlement failed on rank 2` abort)
    /// must roll back the swap cleanly across all
    /// 4 ranks without returning `Err` or aborting the world, keep the
    /// overwritten shadow slot quiesced to `-1`, and open the refresh circuit
    /// breaker after consecutive failures.
    #[test]
    fn csf_phase12_readback_failure_rolls_back_without_aborting_world_and_opens_circuit() {
        let (dm, hbm, _, _, table_va, _, _) =
            build_csf_shadow_fixture(false, Some((2, CopyFault::RebaseRead)));

        // Target rank 2 copying hot remote expert 13 (rank 1 native slot 3).
        let mut rolled_back_waves = 0usize;
        for _ in 0..8 {
            let res = run_one_csf_window(&dm, &hbm, 2, 13);
            let outcomes: Vec<ShadowRefreshStepOutcome> = res
                .into_iter()
                .map(|r| r.expect("fenced CSF readback failure must never abort the world"))
                .collect();
            assert!(
                outcomes.iter().all(|o| o.committed.is_none()),
                "failed readback wave must never commit"
            );
            if outcomes[0].rolled_back {
                assert!(
                    outcomes.iter().all(|o| o.rolled_back),
                    "all 4 ranks must agree on rollback"
                );
                rolled_back_waves += 1;
                // Rank 2's redirect table must keep expert 13 unmapped (`-1`).
                let rank2_ctx = 3u64 << 40;
                let tbl = hbm.read_table_i32(rank2_ctx, table_va);
                assert_eq!(tbl[13], -1, "quiesced slot must remain -1 after rollback");
            }
            if !outcomes[0].next_sample_enabled {
                break;
            }
        }
        assert!(
            *hbm.read_device_calls.lock().unwrap() >= MAX_CONSECUTIVE_REFRESH_FAILURES as usize,
            "fallback D2H path must have been exercised on rank 2"
        );
        assert_eq!(
            rolled_back_waves, MAX_CONSECUTIVE_REFRESH_FAILURES as usize,
            "circuit breaker must open after {MAX_CONSECUTIVE_REFRESH_FAILURES} consecutive rollbacks"
        );
    }

    /// Forced `write_device_bytes` failure on rank 2 must fence stream 0 before
    /// rolling back (`Ok(false)`), and if `stream_sync(0)` itself fails it must
    /// still fail closed with `Err` so no unfenced write can cross Barrier 2.
    #[test]
    fn csf_phase12_write_failure_fences_stream0_before_rollback_and_fails_closed_on_sync_error() {
        // 1. Write fails, stream 0 sync succeeds -> clean rollback across all 4 ranks.
        let (dm, hbm, _, _, table_va, _, _) =
            build_csf_shadow_fixture(true, Some((2, CopyFault::RebaseWrite)));
        let mut saw_rollback = false;
        for _ in 0..4 {
            let outcomes: Vec<ShadowRefreshStepOutcome> = run_one_csf_window(&dm, &hbm, 2, 13)
                .into_iter()
                .map(|r| r.expect("fenced write failure must roll back cleanly"))
                .collect();
            if outcomes[0].rolled_back {
                assert!(outcomes
                    .iter()
                    .all(|o| o.rolled_back && o.committed.is_none()));
                saw_rollback = true;
                break;
            }
        }
        assert!(saw_rollback, "must observe rolled-back CSF swap wave");
        assert!(
            *hbm.stream0_syncs.lock().unwrap() >= 1,
            "must fence stream 0 before returning Ok(false) after write failure"
        );
        assert_eq!(
            *hbm.read_device_calls.lock().unwrap(),
            0,
            "host-cached CSF page_bases must issue zero live D2H readbacks"
        );
        let rank2_ctx = 3u64 << 40;
        assert_eq!(hbm.read_table_i32(rank2_ctx, table_va)[13], -1);

        // 2. Write fails AND stream 0 sync fails -> MUST fail closed with Err!
        let (dm2, hbm2, _, _, _, _, _) =
            build_csf_shadow_fixture(true, Some((2, CopyFault::RebaseWriteAndSync)));
        let mut saw_err = false;
        for _ in 0..4 {
            let res = run_one_csf_window(&dm2, &hbm2, 2, 13);
            if res.iter().any(Result::is_err) {
                assert!(
                    res.iter().all(Result::is_err),
                    "unfenced stream-0 sync failure must fail closed on all ranks"
                );
                saw_err = true;
                break;
            }
        }
        assert!(
            saw_err,
            "unfenced stream-0 sync error must not be swallowed"
        );
    }

    /// Boot-cached host native CSF `page_bases` commits live 6-plane swaps
    /// across ranks with ZERO serving-time `read_device_bytes` (D2H) calls and
    /// bit-exact rebased `page_bases`, while boot-time cache readback failure
    /// fails closed to `StaticOnly`.
    #[test]
    fn csf_host_cached_page_bases_commits_swap_with_zero_live_d2h_readbacks() {
        use crate::dual_mode::shadow_probe::verify_and_cache_csf_storage_with_reader;

        // Even with `CopyFault::RebaseRead` armed on rank 2, host-cached native
        // `page_bases` never touches `read_device_bytes`, so the swap commits!
        let (dm, hbm, csf_w13_va, csf_w2_va, table_va, w13_layout, w2_layout) =
            build_csf_shadow_fixture(true, Some((2, CopyFault::RebaseRead)));

        let mut committed = None;
        for _ in 0..4 {
            let outcomes: Vec<ShadowRefreshStepOutcome> = run_one_csf_window(&dm, &hbm, 2, 13)
                .into_iter()
                .map(|r| r.expect("host-cached swap must succeed without D2H readback"))
                .collect();
            if let Some(receipt) = outcomes[0].committed {
                committed = Some(receipt);
                break;
            }
        }
        let receipt = committed.expect("host-cached CSF swap must commit");
        assert!(receipt.swaps_applied >= 1);
        assert_eq!(
            *hbm.read_device_calls.lock().unwrap(),
            0,
            "live Phase 1/2 CSF swap must issue 0 D2H readbacks when host-cached"
        );

        let dst_ctx = 3u64 << 40; // rank 2
        let src_ctx = 2u64 << 40; // rank 1 (owner of expert 13, native slot 3)
        assert_eq!(hbm.read_table_i32(dst_ctx, table_va)[13], 4);
        let guard = hbm.mem.lock().unwrap();
        for (va, layout) in [(csf_w13_va, &w13_layout), (csf_w2_va, &w2_layout)] {
            let src_buf = &guard[&(src_ctx, va)];
            let dst_buf = &guard[&(dst_ctx, va)];
            let (src_e, dst_e) = (3usize, 4usize);
            let src_slices = layout.plane_slices_for_expert(va, src_e).unwrap();
            let dst_slices = layout.plane_slices_for_expert(va, dst_e).unwrap();
            let expected_delta =
                ((dst_e - src_e) * layout.sections * layout.record_capacity) as u32;
            let s_off = (src_slices[2].0 - va) as usize;
            let d_off = (dst_slices[2].0 - va) as usize;
            let len = src_slices[2].1;
            for w in 0..(len / 4) {
                let s_val = u32::from_le_bytes(
                    src_buf[s_off + w * 4..s_off + (w + 1) * 4]
                        .try_into()
                        .unwrap(),
                );
                let d_val = u32::from_le_bytes(
                    dst_buf[d_off + w * 4..d_off + (w + 1) * 4]
                        .try_into()
                        .unwrap(),
                );
                assert_eq!(d_val, s_val + expected_delta);
            }
        }
        drop(guard);

        // Boot-time native `page_bases` readback failure must fail closed (`Err`)
        // so registration degrades cleanly to `StaticOnly`.
        let mut reg = ShadowRankRegistration {
            rank: 0,
            world_size: 4,
            total_experts: 16,
            local_experts: 4,
            shadow_slots_per_rank: 2,
            model_layer_ids: vec![0],
            planes_per_layer: 4,
            bytes_per_expert_layer: 0,
            bindings: vec![ShadowLayerRankBinding {
                layer: 0,
                rank: 0,
                ctx: 1,
                stream: 2,
                planes: Vec::new(),
                csf_planes: vec![crate::dual_mode::shadow_csf::ShadowCsfPlaneSpan {
                    projection: crate::dual_mode::shadow_csf::CsfProjection::W13,
                    base_va: csf_w13_va,
                    layout: w13_layout,
                    host_native_page_bases: None,
                }],
                shadow_table_va: table_va,
                shadow_table_bytes: 64,
            }],
            initial_slots: None,
        };
        let mut failing_boot_reader = |va: u64, dst: &mut [u8]| -> Result<()> {
            if va == csf_w13_va && dst.len() == 8 {
                dst.copy_from_slice(&(w13_layout.values_offset as u64).to_le_bytes());
                return Ok(());
            }
            bail!("injected boot page_bases readback failure");
        };
        let err = verify_and_cache_csf_storage_with_reader(&mut failing_boot_reader, &mut reg)
            .expect_err("boot page_bases readback failure must fail closed");
        assert!(
            err.contains("native page_bases cache readback failed"),
            "unexpected error: {err}"
        );
    }
}
