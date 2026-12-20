//! Zero-allocation, zero-`unsafe` double-buffered atomic scalar rendezvous
//! modeled on `SplitVerifyGate` for lockstep dual-mode `world_barrier` and
//! `agree_narrow_split_verify` rounds (`david/ember#2334`).

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Result};

use crate::launch_plan::ProgressClock;

const SCALAR_GATE_PENDING: u8 = 0;
const SCALAR_GATE_READY: u8 = 1;
const SCALAR_GATE_ABORTED: u8 = 2;
const SCALAR_GATE_WAIT_SLICE: Duration = Duration::from_millis(100);

#[repr(align(64))]
struct ScalarGateBank {
    arrivals: AtomicUsize,
    leader_val: AtomicU64,
    any_val: AtomicU64,
    decided: AtomicU64,
    status: AtomicU8,
}

impl ScalarGateBank {
    fn new() -> Self {
        Self {
            arrivals: AtomicUsize::new(0),
            leader_val: AtomicU64::new(0),
            any_val: AtomicU64::new(0),
            decided: AtomicU64::new(0),
            status: AtomicU8::new(SCALAR_GATE_PENDING),
        }
    }

    #[inline]
    fn reset_relaxed(&self) {
        self.arrivals.store(0, Ordering::Relaxed);
        self.leader_val.store(0, Ordering::Relaxed);
        self.any_val.store(0, Ordering::Relaxed);
        self.decided.store(0, Ordering::Relaxed);
        self.status.store(SCALAR_GATE_PENDING, Ordering::Relaxed);
    }
}

/// Replaces `PlanBoard<u64, u64>` and `PlanBoard<Option<usize>, usize>` so
/// every Narrow split-verify and Phase-2a barrier avoids per-round `Arc<T>`
/// heap allocation while preserving `SpinBudget::barrier()`, `ProgressClock`
/// no-progress liveness, and `RankWorld::abort` wake semantics.
pub(super) struct DualModeScalarGate {
    label: &'static str,
    degree: usize,
    timeout: Duration,
    progress: Option<Arc<ProgressClock>>,
    spin: ember_cuda::SpinBudget,
    aborted: AtomicBool,
    waiters: AtomicUsize,
    banks: [ScalarGateBank; 2],
    park_mu: Mutex<Option<String>>,
    cv: Condvar,
}

impl DualModeScalarGate {
    pub(super) fn new(
        label: &'static str,
        degree: usize,
        timeout: Duration,
        progress: Option<Arc<ProgressClock>>,
    ) -> Self {
        Self {
            label,
            degree,
            timeout,
            progress,
            spin: ember_cuda::SpinBudget::barrier(),
            aborted: AtomicBool::new(false),
            waiters: AtomicUsize::new(0),
            banks: [ScalarGateBank::new(), ScalarGateBank::new()],
            park_mu: Mutex::new(None),
            cv: Condvar::new(),
        }
    }

    pub(super) fn abort(&self, reason: String) {
        let mut guard = self
            .park_mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.is_none() {
            *guard = Some(reason);
        }
        self.aborted.store(true, Ordering::SeqCst);
        for bank in &self.banks {
            let _ = bank.status.compare_exchange(
                SCALAR_GATE_PENDING,
                SCALAR_GATE_ABORTED,
                Ordering::SeqCst,
                Ordering::SeqCst,
            );
        }
        self.cv.notify_all();
    }

    fn abort_error(&self) -> anyhow::Error {
        let guard = self
            .park_mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let reason = guard.as_deref().unwrap_or("aborted");
        anyhow::anyhow!("{} failed: world aborted: {reason}", self.label)
    }

    /// Rendezvous all `degree` ranks on monotonic `key`, returning rank 0's
    /// non-zero `val` (or the first non-zero peer `val` if rank 0 passed 0).
    pub(super) fn agree_u64(&self, rank: usize, key: u64, val: u64) -> Result<u64> {
        if self.aborted.load(Ordering::Acquire) {
            return Err(self.abort_error());
        }
        if self.degree <= 1 {
            return Ok(val);
        }
        let bank_idx = (key & 1) as usize;
        let bank = &self.banks[bank_idx];
        if rank == 0 {
            bank.leader_val.store(val, Ordering::Relaxed);
        }
        if val != 0 {
            let _ = bank
                .any_val
                .compare_exchange(0, val, Ordering::Relaxed, Ordering::Relaxed);
        }
        let prev = bank.arrivals.fetch_add(1, Ordering::AcqRel);
        if prev + 1 == self.degree {
            if self.aborted.load(Ordering::Acquire) {
                return Err(self.abort_error());
            }
            let leader = bank.leader_val.load(Ordering::Relaxed);
            let decided = if leader != 0 {
                leader
            } else {
                bank.any_val.load(Ordering::Relaxed)
            };
            // Every rank finished round `key - 1` before arriving at `key`,
            // and no rank can enter `key + 1` until `bank.status` becomes
            // `READY`, so the opposite bank is quiescent here.
            self.banks[bank_idx ^ 1].reset_relaxed();
            bank.decided.store(decided, Ordering::Relaxed);
            // Linearize READY against timeout/abort without taking `park_mu`
            // on the fast path: if a peer already transitioned this bank to
            // `SCALAR_GATE_ABORTED`, fail closed instead of publishing `READY`.
            if bank
                .status
                .compare_exchange(
                    SCALAR_GATE_PENDING,
                    SCALAR_GATE_READY,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                )
                .is_err()
            {
                return Err(self.abort_error());
            }
            if self.waiters.load(Ordering::SeqCst) != 0 {
                let _guard = self
                    .park_mu
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                self.cv.notify_all();
            }
            return Ok(decided);
        }

        let start = Instant::now();
        let spin_deadline = start + self.timeout;
        if !self.spin.is_zero() {
            let ready = self.spin.spin(start, spin_deadline, || {
                bank.status.load(Ordering::Acquire) == SCALAR_GATE_READY
                    || self.aborted.load(Ordering::Acquire)
            });
            if ready {
                if bank.status.load(Ordering::Acquire) == SCALAR_GATE_READY {
                    return Ok(bank.decided.load(Ordering::Relaxed));
                }
                return Err(self.abort_error());
            }
        }

        self.wait_parked(rank, key, bank, start)
    }

    fn wait_parked(
        &self,
        rank: usize,
        key: u64,
        bank: &ScalarGateBank,
        start: Instant,
    ) -> Result<u64> {
        struct WaiterGuard<'a>(&'a AtomicUsize);
        impl Drop for WaiterGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Relaxed);
            }
        }

        let mut epochs: Vec<u64> = self
            .progress
            .as_ref()
            .map(|p| (0..self.degree).map(|r| p.epoch(r)).collect())
            .unwrap_or_default();
        let mut last_progress = start;
        let mut guard = self
            .park_mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.waiters.fetch_add(1, Ordering::SeqCst);
        let _waiter_guard = WaiterGuard(&self.waiters);
        loop {
            if bank.status.load(Ordering::SeqCst) == SCALAR_GATE_READY {
                return Ok(bank.decided.load(Ordering::Relaxed));
            }
            if let Some(reason) = guard.as_deref() {
                bail!("{} failed: world aborted: {reason}", self.label);
            }
            if let Some(progress) = self.progress.as_ref() {
                let mut advanced = false;
                for (r, prev_epoch) in epochs.iter_mut().enumerate() {
                    let cur = progress.epoch(r);
                    if cur != *prev_epoch {
                        *prev_epoch = cur;
                        advanced = true;
                    }
                }
                if advanced {
                    last_progress = Instant::now();
                }
            }
            let elapsed = last_progress.elapsed();
            if elapsed >= self.timeout {
                // Claim the bank as `ABORTED` before declaring timeout: if the
                // last arriver already won `PENDING -> READY`, agree on its
                // decided value instead of splitting the cohort.
                if bank.status.compare_exchange(
                    SCALAR_GATE_PENDING,
                    SCALAR_GATE_ABORTED,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                ) == Err(SCALAR_GATE_READY)
                {
                    return Ok(bank.decided.load(Ordering::Relaxed));
                }
                let msg = format!(
                    "{} timed out on rank {rank} round {key} after {:?}",
                    self.label, self.timeout
                );
                if guard.is_none() {
                    *guard = Some(msg.clone());
                }
                self.aborted.store(true, Ordering::SeqCst);
                for other in &self.banks {
                    let _ = other.status.compare_exchange(
                        SCALAR_GATE_PENDING,
                        SCALAR_GATE_ABORTED,
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    );
                }
                self.cv.notify_all();
                bail!("{msg}");
            }
            let slice = (self.timeout - elapsed).min(SCALAR_GATE_WAIT_SLICE);
            let (next, _) = self
                .cv
                .wait_timeout(guard, slice)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard = next;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::DualModeCohortSync;
    use super::*;
    use std::sync::Arc;
    use std::time::Duration;

    #[test]
    fn agree_u64_delayed_last_arrival_fails_closed_after_peer_timeout_or_abort() {
        // Case 1: peer arrives, times out, and aborts the bank before the last
        // arriver reaches the bank CAS; the delayed arriver must observe abort.
        let gate = Arc::new(DualModeScalarGate::new(
            "delayed-last-arrival barrier",
            2,
            Duration::from_millis(25),
            None,
        ));
        let peer_err = gate.agree_u64(1, 1, 0).expect_err("peer must time out");
        assert!(format!("{peer_err:#}").contains("timed out"));
        let late_err = gate
            .agree_u64(0, 1, 1)
            .expect_err("delayed last arriver must fail closed after peer timeout");
        assert!(format!("{late_err:#}").contains("world aborted"));

        // Case 2: bank is already transitioned to ABORTED while last arriver
        // races directly at the publication CAS (simulating entry before
        // `aborted` flipped).
        let gate2 = DualModeScalarGate::new("cas-race barrier", 2, Duration::from_secs(5), None);
        gate2.banks[1].arrivals.store(1, Ordering::Relaxed);
        gate2.abort("external abort".to_string());
        // Even if the entry guard had already been passed, the bank status is
        // ABORTED so the CAS refuses publication.
        assert_eq!(
            gate2.banks[1].status.load(Ordering::SeqCst),
            SCALAR_GATE_ABORTED
        );
        let err = gate2
            .agree_u64(0, 1, 99)
            .expect_err("aborted gate must fail closed");
        assert!(format!("{err:#}").contains("external abort"));
    }

    #[test]
    fn dual_mode_scalar_gate_four_ranks_barrier_split_abort_and_timeout() {
        let sync = Arc::new(DualModeCohortSync::new(4, Duration::from_secs(5), None));
        let mut handles = Vec::new();
        for rank in 0..4usize {
            let sync = Arc::clone(&sync);
            handles.push(std::thread::spawn(move || {
                for step in 1..=2_000usize {
                    sync.world_barrier(rank).expect("world barrier");
                    let packed = (rank == 0).then_some(32 + (step % 96));
                    let agreed = sync
                        .agree_narrow_split_verify(rank, packed)
                        .expect("split verify agreement");
                    assert_eq!(agreed, 32 + (step % 96));
                }
            }));
        }
        for h in handles {
            h.join().expect("rank worker joined");
        }

        // Verify abort wakes parked waiters promptly.
        let abort_sync = Arc::new(DualModeCohortSync::new(2, Duration::from_secs(10), None));
        let waiter_sync = Arc::clone(&abort_sync);
        let waiter = std::thread::spawn(move || waiter_sync.world_barrier(0));
        std::thread::sleep(Duration::from_millis(5));
        abort_sync.abort("synthetic abort".into());
        let err = waiter.join().expect("joined").unwrap_err();
        assert!(format!("{err:#}").contains("synthetic abort"));

        // Verify timeout fails cleanly when a peer never arrives.
        let timeout_sync = DualModeCohortSync::new(2, Duration::from_millis(20), None);
        let err = timeout_sync.world_barrier(0).unwrap_err();
        assert!(format!("{err:#}").contains("timed out"));
    }

    #[test]
    fn dp_ep_epoch_active_clears_when_continuous_epoch_reaches_done() {
        use crate::rank_group::{DpEpDispatchBatch, DpEpRankStepReport, DpEpStepKind, RankWorld};

        let world = RankWorld::new(vec![0, 1]).expect("2-rank world");
        let contract = ember_core::ParallelismContract::dp_ep(
            2,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .expect("DP2-EP2 contract");
        world
            .install_parallelism(contract)
            .expect("install DP2-EP2");
        assert!(!world.dp_ep_epoch_active());
        assert_eq!(world.dp_ep_active_epoch(), None);

        let mut seq = 0u64;
        let mut next_wave = || {
            seq += 1;
            seq
        };
        assert_eq!(
            world.dp_ep_start_or_join_batch(&[0], &mut next_wave),
            DpEpDispatchBatch::StartWave { wave_id: 1 }
        );
        assert!(world.dp_ep_epoch_active());
        assert_eq!(world.dp_ep_active_epoch(), Some(1));

        let join_id = match world.dp_ep_start_or_join_batch(&[1], &mut next_wave) {
            DpEpDispatchBatch::JoinEpoch {
                epoch_wave: 1,
                join_wave_ids,
            } => join_wave_ids[0],
            other => panic!("expected JoinEpoch for wave 1, got {other:?}"),
        };
        assert_eq!(world.dp_ep_pending_joins_for(1), 1);

        let agree_idle = |world: &Arc<RankWorld>| {
            let w0 = Arc::clone(world);
            let w1 = Arc::clone(world);
            let make_report = || {
                let mut r = DpEpRankStepReport::default();
                r.generation = 1;
                r.continuous = true;
                r
            };
            let t0 = std::thread::spawn(move || w0.dp_ep_agree_step(0, make_report()));
            let t1 = std::thread::spawn(move || w1.dp_ep_agree_step(1, make_report()));
            let (d0, _) = t0.join().expect("rank 0").expect("agree rank 0");
            let (d1, _) = t1.join().expect("rank 1").expect("agree rank 1");
            assert_eq!(d0.kind, d1.kind);
            d0.kind
        };

        assert_eq!(agree_idle(&world), DpEpStepKind::WaitJoin);
        assert!(world.dp_ep_epoch_active());

        world.dp_ep_join_consumed(1, join_id);
        assert_eq!(world.dp_ep_pending_joins_for(1), 0);
        assert_eq!(agree_idle(&world), DpEpStepKind::Done);
        assert_eq!(world.dp_ep_active_epoch(), None);
        assert!(
            !world.dp_ep_epoch_active(),
            "lock-free dp_ep_epoch_active() mirror must clear on normal continuous Done"
        );
        assert_eq!(
            world.dp_ep_start_or_join_batch(&[0], &mut next_wave),
            DpEpDispatchBatch::StartWave { wave_id: 3 }
        );
    }
}
