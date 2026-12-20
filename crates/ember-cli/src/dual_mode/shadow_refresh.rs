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
//!    `int32[total_experts]` redirect table (`copy_htod` + `stream_sync(0)`),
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
        pre_phase3_tables: Vec<(usize, usize, Vec<i32>)>,
        next_sample_enabled: bool,
    },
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

/// Device-operation seam for one rank's local half of the distributed 4-phase
/// shadow refresh (zero `unsafe`; implemented by both real `Cuda` and multi-rank
/// CPU mock tests).
pub(crate) trait ShadowRankDeviceOps {
    /// Ensure all prior model graph launches on this rank's execution stream
    /// have completed before any shadow table or weight slot is mutated.
    fn sync_model_stream(&self) -> Result<()>;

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

    /// Upload one `int32[total_experts]` redirect table to `table_va` and fence
    /// so subsequent graph launches see the updated mapping.
    fn upload_table(&self, stream: u64, table_va: u64, bytes: &[u8]) -> Result<()>;
}

/// Production [`ShadowRankDeviceOps`] backed by one rank's [`ember_cuda::Cuda`].
pub(crate) struct CudaShadowRankDevice<'a> {
    cuda: &'a Cuda,
    model_stream: u64,
}

impl<'a> CudaShadowRankDevice<'a> {
    pub(crate) fn new(cuda: &'a Cuda, model_stream: u64) -> Self {
        Self { cuda, model_stream }
    }
}

impl ShadowRankDeviceOps for CudaShadowRankDevice<'_> {
    fn sync_model_stream(&self) -> Result<()> {
        self.cuda.stream_sync(self.model_stream)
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
    phase0_rb_exchange: ShadowRankExchange<()>,
    phase12_exchange: ShadowReduceExchange<bool, bool>,
    phase3_exchange: ShadowReduceExchange<bool, Option<ShadowRefreshReceipt>>,
    phase3_rb_exchange: ShadowRankExchange<()>,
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
                for (r, (maybe_drain, _)) in all_inputs.into_iter().enumerate() {
                    if let Some(d) = maybe_drain {
                        let _ = dm.record_shadow_probe_drain(r, &d);
                    }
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
        )?;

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
        let mut my_quiesced: Vec<&ShadowQuiescePatch> = Vec::new();
        let phase0_ok = (|| -> Result<()> {
            device.sync_model_stream()?;
            for patch in quiesce_patches {
                if patch.rank != rank {
                    continue;
                }
                let (stream, va, bytes) = encode_shadow_table_upload(
                    memory.as_ref(),
                    patch.layer,
                    patch.rank,
                    &patch.quiesced_table,
                )?;
                // Record before upload: a sync failure after the H2D copy lands
                // still leaves this patch mutated on device and requiring rollback.
                my_quiesced.push(patch);
                device.upload_table(stream, va, &bytes)?;
            }
            Ok(())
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
            for patch in my_quiesced.into_iter().rev() {
                if let Ok((stream, va, bytes)) = encode_shadow_table_upload(
                    memory.as_ref(),
                    patch.layer,
                    patch.rank,
                    &patch.prev_table,
                ) {
                    let _ = device.upload_table(stream, va, &bytes);
                }
            }
            let _ = self.phase0_rb_exchange.exchange(rank, (), aborted);
            return Ok(ShadowRefreshStepOutcome {
                next_sample_enabled: *next_sample_enabled,
                committed: None,
                rolled_back: true,
                elapsed_us: u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
            });
        }

        // --- Phase 1 & 2 + Barrier 2: parallel multi-rank P2P copy + stream fence ---
        let phase12_ok = execute_rank_phase12_copies(memory.as_ref(), rank, plan, device).is_ok();
        let phase12_all_ok =
            *self
                .phase12_exchange
                .exchange_and_reduce(rank, phase12_ok, aborted, |oks| {
                    let all_ok = oks.into_iter().all(|v| v);
                    if !all_ok {
                        let mut duty = self
                            .duty
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let _ = duty.on_refresh_failed();
                    }
                    all_ok
                })?;
        if !phase12_all_ok {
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
        let mut my_uploaded: Vec<(usize, usize)> = Vec::new();
        let phase3_ok = (|| -> Result<()> {
            for patch in &plan.table_patches {
                if patch.rank != rank {
                    continue;
                }
                let (stream, va, bytes) = encode_shadow_table_upload(
                    memory.as_ref(),
                    patch.layer,
                    patch.rank,
                    &patch.shadow_local_expert_id,
                )?;
                // Record before upload: a sync failure after the H2D copy lands
                // still leaves this patch mutated on device and requiring rollback.
                my_uploaded.push((patch.layer, patch.rank));
                device.upload_table(stream, va, &bytes)?;
            }
            Ok(())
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
            for (rb_layer, rb_rank) in my_uploaded.into_iter().rev() {
                if let Some((_, _, rb_table)) = pre_phase3_tables
                    .iter()
                    .find(|(l, r, _)| *l == rb_layer && *r == rb_rank)
                {
                    if let Ok((stream, va, bytes)) =
                        encode_shadow_table_upload(memory.as_ref(), rb_layer, rb_rank, rb_table)
                    {
                        let _ = device.upload_table(stream, va, &bytes);
                    }
                }
            }
            let _ = self.phase3_rb_exchange.exchange(rank, (), aborted);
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

fn execute_rank_phase12_copies(
    memory: &ShadowRankMemoryTable,
    rank: usize,
    plan: &ShadowRefreshPlan,
    device: &dyn ShadowRankDeviceOps,
) -> Result<()> {
    let mut dirty_streams: Vec<u64> = Vec::new();
    let mut copy_err: Option<anyhow::Error> = None;
    for swap in &plan.swaps {
        if swap.dst_rank != rank {
            continue;
        }
        let dst_binding = memory.binding(swap.layer, swap.dst_rank)?;
        let plane_ops = memory.resolve_swap_planes(swap)?;
        if !dirty_streams.contains(&dst_binding.stream) {
            dirty_streams.push(dst_binding.stream);
        }
        for (dst_va, dst_ctx, src_va, src_ctx, bytes) in plane_ops {
            if let Err(err) =
                device.copy_peer_async(dst_binding.stream, dst_va, dst_ctx, src_va, src_ctx, bytes)
            {
                copy_err = Some(err);
                break;
            }
        }
        if copy_err.is_some() {
            break;
        }
    }
    // Always drain any already-enqueued async DMA before returning so no copy
    // remains in flight past this barrier even on partial failure.
    let mut sync_err: Option<anyhow::Error> = None;
    for stream in dirty_streams {
        if let Err(err) = device.stream_sync(stream) {
            if sync_err.is_none() {
                sync_err = Some(err);
            }
        }
    }
    if let Some(err) = copy_err.or(sync_err) {
        return Err(err);
    }
    Ok(())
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
    struct MockFleetHbm {
        /// `(ctx, va) -> bytes`
        mem: Mutex<HashMap<(u64, u64), Vec<u8>>>,
        fail_phase1_rank: Option<usize>,
        fail_phase3_rank: Option<usize>,
        fail_phase0_rank: Option<usize>,
        fail_phase3_post_copy_rank: Option<usize>,
        fail_phase0_post_copy_rank: Option<usize>,
        p2p_ops: Mutex<usize>,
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

    impl ShadowRankDeviceOps for MockRankDevice {
        fn sync_model_stream(&self) -> Result<()> {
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
            if self.hbm.fail_phase1_rank == Some(self.rank) {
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

        fn stream_sync(&self, _stream: u64) -> Result<()> {
            Ok(())
        }

        fn upload_table(&self, _stream: u64, table_va: u64, bytes: &[u8]) -> Result<()> {
            let mut count = self.table_uploads.lock().unwrap();
            *count += 1;
            let all_neg_one = bytes.iter().all(|&b| b == 0xff);
            if all_neg_one && self.hbm.fail_phase0_rank == Some(self.rank) {
                bail!("injected Phase-0b quiesce failure on rank {}", self.rank);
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
                    dm_c.run_lockstep_shadow_refresh_step(r, Some(drain), false, &dev, &|| {
                        ab.load(Ordering::Relaxed)
                    })
                    .unwrap()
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
    fn phase1_p2p_failure_leaves_quiesced_neg1_tables_and_never_exposes_torn_weights() {
        let (dm, mut hbm) = setup_world_and_hbm(EpShadowMode::Probe, 1, 8, 2);
        Arc::get_mut(&mut hbm).unwrap().fail_phase1_rank = Some(2);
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
                    .unwrap()
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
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
        Arc::get_mut(&mut hbm_cb).unwrap().fail_phase1_rank = Some(1);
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
}
