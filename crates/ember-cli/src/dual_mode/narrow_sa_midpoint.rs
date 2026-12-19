//! Double-buffered single-wakeup leader-elected rendezvous for Narrow TP4
//! Prompt+Self Suffix-Automaton (SA) midpoint exchange and verifier agreement
//! (`david/ember#2334`).
//!
//! Replaces the sequential two-barrier handshake (`agree_narrow_sa_extensions`
//! followed by `agree_narrow_split_verify_with_sa`) with one double-buffered
//! rendezvous:
//! - Followers submit owned SA rows once (zero mutex contention on arrival when
//!   `owned_rows` is empty, e.g. 3/4 ranks at `C=1` and 2/4 at `C=2`) and wait
//!   once for the leader's final decision.
//! - Rank 0 waits once for follower rows, resets the quiescent opposite bank,
//!   merges rows without cloning `sa_tokens`, runs verifier election + SA
//!   length allocation under a panic/error abort guard, and publishes one
//!   shared `Arc<NarrowSaMidpointDecision>` waking all followers once.
//!
//! Pure safe Rust (`0` `unsafe` blocks), preserving `SpinBudget::barrier()`,
//! `ProgressClock` no-progress liveness, and all-or-nothing abort semantics.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Result};

use crate::launch_plan::ProgressClock;
use crate::mtp_serve::sa_tail::{NarrowSaMergedBatch, NarrowSaOwnedRow};

const MIDPOINT_PENDING: u8 = 0;
const MIDPOINT_READY: u8 = 1;
const MIDPOINT_WAIT_SLICE: Duration = Duration::from_millis(100);

/// Cache-line isolation wrapper eliminating false sharing across TP rank
/// arrival counters, ready flags, and per-follower handoff slots.
#[repr(align(64))]
struct CachePadded<T>(T);

impl<T> CachePadded<T> {
    const fn new(value: T) -> Self {
        Self(value)
    }
}

impl<T> std::ops::Deref for CachePadded<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        &self.0
    }
}

/// World-agreed Narrow TP4 SA-extended midpoint outcome shared across all `W`
/// ranks in a single broadcast without cloning `rows`, `sa_lens`, or `prefix_limits`.
#[derive(Clone, Debug)]
pub(crate) struct NarrowSaMidpointDecision {
    pub(crate) packed: usize,
    pub(crate) sa_lens: Vec<u8>,
    /// Per-row Phase-2 prefix limits (`1..=verify_width`) from unified two-regime
    /// waterfill when confidence is available on the leader (`empty` = `base_lim + sa_len`).
    pub(crate) prefix_limits: Vec<u8>,
    pub(crate) batch: NarrowSaMergedBatch,
}

#[derive(Default)]
struct FollowerSlot {
    rows: Vec<NarrowSaOwnedRow>,
    decision: Option<Arc<NarrowSaMidpointDecision>>,
}

struct MidpointBank {
    followers_arrived: CachePadded<AtomicUsize>,
    nonempty_mask: CachePadded<AtomicU64>,
    nonempty_overflow: CachePadded<AtomicBool>,
    followers_ready: CachePadded<AtomicU8>,
    decision_ready: CachePadded<AtomicU8>,
    leader_waiters: CachePadded<AtomicUsize>,
    follower_waiters: CachePadded<AtomicUsize>,
    /// One cache-line-padded slot per follower (`rank - 1`), giving zero
    /// cross-follower lock contention on both arrival (`C > 1`) and wakeup,
    /// and zero mutex locks on arrival when a follower owns 0 rows (`C = 1`).
    follower_slots: Box<[CachePadded<Mutex<FollowerSlot>>]>,
}

impl MidpointBank {
    fn new(degree: usize) -> Self {
        let followers = degree.saturating_sub(1);
        Self {
            followers_arrived: CachePadded::new(AtomicUsize::new(0)),
            nonempty_mask: CachePadded::new(AtomicU64::new(0)),
            nonempty_overflow: CachePadded::new(AtomicBool::new(false)),
            followers_ready: CachePadded::new(AtomicU8::new(MIDPOINT_PENDING)),
            decision_ready: CachePadded::new(AtomicU8::new(MIDPOINT_PENDING)),
            leader_waiters: CachePadded::new(AtomicUsize::new(0)),
            follower_waiters: CachePadded::new(AtomicUsize::new(0)),
            follower_slots: (0..followers)
                .map(|_| CachePadded::new(Mutex::new(FollowerSlot::default())))
                .collect(),
        }
    }

    /// Reset a quiescent bank (all ranks have already exited its previous round
    /// and cannot enter its next round until the active bank publishes
    /// `MIDPOINT_READY`). Because the leader already drained every non-empty
    /// `slot.rows` and every follower already `.take()`d its `slot.decision`
    /// before exiting that round, this reset needs zero mutex locks.
    fn reset_quiescent(&self) {
        self.followers_arrived.store(0, Ordering::Relaxed);
        self.nonempty_mask.store(0, Ordering::Relaxed);
        self.nonempty_overflow.store(false, Ordering::Relaxed);
        self.followers_ready
            .store(MIDPOINT_PENDING, Ordering::Relaxed);
        self.decision_ready
            .store(MIDPOINT_PENDING, Ordering::Relaxed);
    }
}

struct WaiterGuard<'a>(&'a AtomicUsize);

impl Drop for WaiterGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Ensures waiting followers are immediately woken with an abort error if
/// Rank 0's midpoint decision closure returns `Err` or unwinds.
struct LeaderAbortGuard<'a> {
    board: &'a NarrowSaMidpointBoard,
    armed: bool,
    reason: Option<String>,
}

impl Drop for LeaderAbortGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let reason = self
                .reason
                .take()
                .unwrap_or_else(|| "narrow SA midpoint leader panicked".to_string());
            self.board.abort(reason);
        }
    }
}

/// Double-buffered single-wakeup leader-elected board for Narrow SA midpoints.
pub(super) struct NarrowSaMidpointBoard {
    degree: usize,
    timeout: Duration,
    progress: Option<Arc<ProgressClock>>,
    spin: ember_cuda::SpinBudget,
    aborted: AtomicBool,
    banks: [MidpointBank; 2],
    park_mu: Mutex<Option<String>>,
    leader_cv: Condvar,
    follower_cv: Condvar,
}

impl NarrowSaMidpointBoard {
    pub(super) fn new(
        degree: usize,
        timeout: Duration,
        progress: Option<Arc<ProgressClock>>,
    ) -> Self {
        Self {
            degree,
            timeout,
            progress,
            spin: ember_cuda::SpinBudget::barrier(),
            aborted: AtomicBool::new(false),
            banks: [MidpointBank::new(degree), MidpointBank::new(degree)],
            park_mu: Mutex::new(None),
            leader_cv: Condvar::new(),
            follower_cv: Condvar::new(),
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
        self.leader_cv.notify_all();
        self.follower_cv.notify_all();
    }

    fn abort_error(&self) -> anyhow::Error {
        let guard = self
            .park_mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let reason = guard.as_deref().unwrap_or("aborted");
        anyhow::anyhow!("narrow_sa_midpoint failed: world aborted: {reason}")
    }

    /// Execute one lockstep Narrow SA midpoint round across all `degree` ranks.
    ///
    /// Rank 0 merges all submitted rows, executes `leader_decide(&batch)` once,
    /// and broadcasts the resulting `Arc<NarrowSaMidpointDecision>`. Follower
    /// ranks (`rank != 0`) submit their owned rows and wait once for the
    /// broadcast without executing `leader_decide`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn agree<F>(
        &self,
        rank: usize,
        key: u64,
        cohort_len: usize,
        prop_depth: usize,
        sa_ext_depth: usize,
        owned_rows: Vec<NarrowSaOwnedRow>,
        leader_decide: F,
    ) -> Result<Arc<NarrowSaMidpointDecision>>
    where
        F: FnOnce(&NarrowSaMergedBatch) -> Result<(usize, Vec<u8>, Vec<u8>)>,
    {
        ensure!(
            rank < self.degree,
            "rank {rank} outside narrow_sa_midpoint degree {}",
            self.degree
        );
        if self.aborted.load(Ordering::Acquire) {
            return Err(self.abort_error());
        }
        if self.degree <= 1 {
            let mut rows = vec![None; cohort_len];
            for item in owned_rows {
                let row_idx = item.row_idx;
                if row_idx < cohort_len {
                    rows[row_idx] = Some(item);
                }
            }
            let batch = NarrowSaMergedBatch {
                prop_depth,
                sa_ext_depth,
                rows,
            };
            let (packed, sa_lens, prefix_limits) = leader_decide(&batch)?;
            ensure!(
                packed > 0,
                "narrow SA midpoint decision produced non-positive packed capacity"
            );
            return Ok(Arc::new(NarrowSaMidpointDecision {
                packed,
                sa_lens,
                prefix_limits,
                batch,
            }));
        }

        let bank_idx = (key & 1) as usize;
        if rank == 0 {
            self.run_leader(
                key,
                bank_idx,
                cohort_len,
                prop_depth,
                sa_ext_depth,
                owned_rows,
                leader_decide,
            )
        } else {
            self.run_follower(rank, key, bank_idx, owned_rows)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_leader<F>(
        &self,
        key: u64,
        bank_idx: usize,
        cohort_len: usize,
        prop_depth: usize,
        sa_ext_depth: usize,
        owned_rows: Vec<NarrowSaOwnedRow>,
        leader_decide: F,
    ) -> Result<Arc<NarrowSaMidpointDecision>>
    where
        F: FnOnce(&NarrowSaMergedBatch) -> Result<(usize, Vec<u8>, Vec<u8>)>,
    {
        let bank = &self.banks[bank_idx];
        if bank.followers_ready.load(Ordering::Acquire) != MIDPOINT_READY {
            self.wait_ready(
                0,
                key,
                &bank.followers_ready,
                &bank.leader_waiters,
                &self.leader_cv,
            )?;
        }

        // All `degree - 1` followers and the leader have now exited round
        // `key - 1` (`bank_idx ^ 1`), and no follower can enter `key + 1` until
        // we publish `MIDPOINT_READY` on `bank_idx`, so the opposite bank is
        // completely quiescent here.
        self.banks[bank_idx ^ 1].reset_quiescent();

        let mut rows: Vec<Option<NarrowSaOwnedRow>> = vec![None; cohort_len];
        let mask = bank.nonempty_mask.load(Ordering::Acquire);
        let overflow = bank.nonempty_overflow.load(Ordering::Acquire);
        if mask != 0 || overflow {
            for (idx, slot_mu) in bank.follower_slots.iter().enumerate() {
                if idx >= 64 || (mask & (1u64 << idx)) != 0 {
                    let taken = {
                        let mut slot = slot_mu
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        std::mem::take(&mut slot.rows)
                    };
                    for item in taken {
                        let row_idx = item.row_idx;
                        if row_idx < cohort_len {
                            rows[row_idx] = Some(item);
                        }
                    }
                }
            }
        }
        for item in owned_rows {
            let row_idx = item.row_idx;
            if row_idx < cohort_len {
                rows[row_idx] = Some(item);
            }
        }
        let batch = NarrowSaMergedBatch {
            prop_depth,
            sa_ext_depth,
            rows,
        };

        let mut abort_guard = LeaderAbortGuard {
            board: self,
            armed: true,
            reason: None,
        };
        let (packed, sa_lens, prefix_limits) = match leader_decide(&batch) {
            Ok((packed, sa_lens, prefix_limits)) if packed > 0 => (packed, sa_lens, prefix_limits),
            Ok(_) => {
                let err = anyhow::anyhow!(
                    "narrow SA midpoint decision produced non-positive packed capacity"
                );
                abort_guard.reason = Some(format!("{err:#}"));
                return Err(err);
            }
            Err(err) => {
                abort_guard.reason = Some(format!("narrow SA midpoint leader failed: {err:#}"));
                return Err(err);
            }
        };

        // Re-check abort before publishing so a peer timeout never splits the
        // world into a leader launching Phase 2 while a follower aborted.
        if self.aborted.load(Ordering::Acquire) {
            abort_guard.armed = false;
            return Err(self.abort_error());
        }

        let decision = Arc::new(NarrowSaMidpointDecision {
            packed,
            sa_lens,
            prefix_limits,
            batch,
        });
        for slot_mu in bank.follower_slots.iter() {
            let mut slot = slot_mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            slot.decision = Some(Arc::clone(&decision));
        }
        bank.decision_ready.store(MIDPOINT_READY, Ordering::SeqCst);
        if bank.follower_waiters.load(Ordering::SeqCst) != 0 {
            let _guard = self
                .park_mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.follower_cv.notify_all();
        }
        abort_guard.armed = false;
        Ok(decision)
    }

    fn run_follower(
        &self,
        rank: usize,
        key: u64,
        bank_idx: usize,
        owned_rows: Vec<NarrowSaOwnedRow>,
    ) -> Result<Arc<NarrowSaMidpointDecision>> {
        let bank = &self.banks[bank_idx];
        let slot_idx = rank - 1;
        // Fast path for zero-owned followers (e.g. 3/4 ranks at C=1, 2/4 at
        // C=2): avoid locking even this follower's private slot on arrival.
        if !owned_rows.is_empty() {
            {
                let mut slot = bank.follower_slots[slot_idx]
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                slot.rows = owned_rows;
            }
            if slot_idx < 64 {
                bank.nonempty_mask
                    .fetch_or(1u64 << slot_idx, Ordering::Release);
            } else {
                bank.nonempty_overflow.store(true, Ordering::Release);
            }
        }
        let prev = bank.followers_arrived.fetch_add(1, Ordering::AcqRel);
        if prev + 1 == self.degree - 1 {
            bank.followers_ready.store(MIDPOINT_READY, Ordering::SeqCst);
            if bank.leader_waiters.load(Ordering::SeqCst) != 0 {
                let _guard = self
                    .park_mu
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                self.leader_cv.notify_all();
            }
        }

        if bank.decision_ready.load(Ordering::Acquire) != MIDPOINT_READY {
            self.wait_ready(
                rank,
                key,
                &bank.decision_ready,
                &bank.follower_waiters,
                &self.follower_cv,
            )?;
        }

        let mut slot = bank.follower_slots[slot_idx]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        slot.decision
            .take()
            .ok_or_else(|| anyhow::anyhow!("narrow_sa_midpoint missing published leader decision"))
    }

    fn wait_ready(
        &self,
        rank: usize,
        key: u64,
        ready_flag: &AtomicU8,
        waiters: &AtomicUsize,
        cv: &Condvar,
    ) -> Result<()> {
        let start = Instant::now();
        let spin_deadline = start + self.timeout;
        if !self.spin.is_zero() {
            let woke = self.spin.spin(start, spin_deadline, || {
                ready_flag.load(Ordering::Acquire) == MIDPOINT_READY
                    || self.aborted.load(Ordering::Acquire)
            });
            if woke {
                if ready_flag.load(Ordering::Acquire) == MIDPOINT_READY {
                    return Ok(());
                }
                return Err(self.abort_error());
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
        waiters.fetch_add(1, Ordering::SeqCst);
        let _waiter_guard = WaiterGuard(waiters);
        loop {
            if ready_flag.load(Ordering::SeqCst) == MIDPOINT_READY {
                return Ok(());
            }
            if let Some(reason) = guard.as_deref() {
                bail!("narrow_sa_midpoint failed: world aborted: {reason}");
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
                let msg = format!(
                    "narrow_sa_midpoint timed out on rank {rank} round {key} after {:?}",
                    self.timeout
                );
                if guard.is_none() {
                    *guard = Some(msg.clone());
                }
                self.aborted.store(true, Ordering::SeqCst);
                self.leader_cv.notify_all();
                self.follower_cv.notify_all();
                bail!("{msg}");
            }
            let slice = (self.timeout - elapsed).min(MIDPOINT_WAIT_SLICE);
            let (next, _) = cv
                .wait_timeout(guard, slice)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard = next;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_row(row_idx: usize, slot: usize, tokens: &[u32]) -> NarrowSaOwnedRow {
        NarrowSaOwnedRow {
            row_idx,
            slot,
            generation: (slot + 1) as u64,
            legal_phase2_ceiling: 16,
            sa_hazard: 0.9,
            sa_diverged_hazard: 0.31,
            sa_agree_len: ember_core::SUFFIX_AGREE_SINGLE,
            sa_tokens: tokens.to_vec(),
        }
    }

    #[test]
    fn narrow_sa_midpoint_board_four_ranks_stress_zero_owned_and_multi_owned() {
        let board = Arc::new(NarrowSaMidpointBoard::new(4, Duration::from_secs(5), None));
        let rounds = 4_000usize;
        let mut handles = Vec::new();
        for rank in 0..4usize {
            let board = Arc::clone(&board);
            handles.push(std::thread::spawn(move || {
                for r in 1..=rounds {
                    let key = r as u64;
                    let c1_round = r % 2 == 1;
                    let cohort_len = if c1_round { 1 } else { 4 };
                    let owned = if c1_round {
                        if rank == 0 {
                            vec![mk_row(0, 0, &[10, 11, (r % 97) as u32])]
                        } else {
                            Vec::new()
                        }
                    } else if rank == 0 || rank == 2 {
                        vec![mk_row(rank, rank, &[rank as u32 + 1, (r % 251) as u32])]
                    } else {
                        Vec::new()
                    };
                    let dec = board
                        .agree(rank, key, cohort_len, 5, 10, owned, |batch| {
                            assert_eq!(rank, 0, "only rank 0 may execute leader_decide");
                            assert_eq!(batch.rows.len(), cohort_len);
                            let lens: Vec<u8> = batch
                                .rows
                                .iter()
                                .map(|opt| opt.as_ref().map_or(0, |row| row.sa_tokens.len() as u8))
                                .collect();
                            let packed = 6 * cohort_len
                                + lens.iter().map(|&l| usize::from(l)).sum::<usize>();
                            Ok((packed, lens, Vec::new()))
                        })
                        .expect("midpoint agree");
                    if c1_round {
                        assert_eq!(dec.packed, 9);
                        assert_eq!(dec.sa_lens, vec![3]);
                        assert_eq!(
                            dec.batch.rows[0].as_ref().unwrap().sa_tokens,
                            vec![10, 11, (r % 97) as u32]
                        );
                    } else {
                        assert_eq!(dec.packed, 28);
                        assert_eq!(dec.sa_lens, vec![2, 0, 2, 0]);
                        assert_eq!(
                            dec.batch.rows[2].as_ref().unwrap().sa_tokens,
                            vec![3, (r % 251) as u32]
                        );
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn narrow_sa_midpoint_board_leader_error_and_panic_immediately_wake_followers() {
        // 1. Leader returning `Err` wakes all followers immediately (no 5s timeout).
        let board = Arc::new(NarrowSaMidpointBoard::new(4, Duration::from_secs(5), None));
        let t0 = Instant::now();
        let mut handles = Vec::new();
        for rank in 0..4usize {
            let board = Arc::clone(&board);
            handles.push(std::thread::spawn(move || {
                board.agree(rank, 1, 2, 5, 10, Vec::new(), |_| {
                    anyhow::bail!("synthetic leader verifier error")
                })
            }));
        }
        for h in handles {
            let res = h.join().unwrap();
            assert!(res.is_err(), "every rank must observe leader failure");
        }
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "followers must wake immediately on leader error, took {:?}",
            t0.elapsed()
        );

        // 2. Leader panic aborts board and wakes followers immediately.
        let board_panic = Arc::new(NarrowSaMidpointBoard::new(4, Duration::from_secs(5), None));
        let t1 = Instant::now();
        let mut ph = Vec::new();
        for rank in 0..4usize {
            let board = Arc::clone(&board_panic);
            ph.push(std::thread::spawn(move || {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let res = board.agree(rank, 1, 1, 5, 10, Vec::new(), |_| {
                        panic!("synthetic leader panic")
                    });
                    assert!(
                        res.is_err(),
                        "follower must get abort error on leader panic"
                    );
                }));
            }));
        }
        for h in ph {
            h.join().unwrap();
        }
        assert!(
            t1.elapsed() < Duration::from_secs(2),
            "followers must wake immediately on leader panic, took {:?}",
            t1.elapsed()
        );
    }

    #[test]
    fn narrow_sa_midpoint_board_missing_peer_times_out_and_aborts() {
        let board = Arc::new(NarrowSaMidpointBoard::new(
            4,
            Duration::from_millis(60),
            None,
        ));
        // Only ranks 0 and 1 arrive; ranks 2 and 3 never arrive.
        let b0 = Arc::clone(&board);
        let b1 = Arc::clone(&board);
        let h0 = std::thread::spawn(move || {
            b0.agree(0, 1, 1, 5, 10, Vec::new(), |_| {
                Ok((16, vec![0], Vec::new()))
            })
        });
        let h1 = std::thread::spawn(move || {
            b1.agree(1, 1, 1, 5, 10, Vec::new(), |_| {
                Ok((16, vec![0], Vec::new()))
            })
        });
        assert!(h0.join().unwrap().is_err());
        assert!(h1.join().unwrap().is_err());
    }

    #[test]
    fn narrow_sa_midpoint_board_single_rank_fast_path() {
        let board = NarrowSaMidpointBoard::new(1, Duration::from_secs(1), None);
        let dec = board
            .agree(0, 1, 2, 5, 10, vec![mk_row(1, 1, &[7, 8, 9])], |batch| {
                assert!(batch.rows[0].is_none());
                assert_eq!(batch.rows[1].as_ref().unwrap().sa_tokens, vec![7, 8, 9]);
                Ok((15, vec![0, 3], vec![6, 9]))
            })
            .expect("single rank agree");
        assert_eq!(dec.packed, 15);
        assert_eq!(dec.sa_lens, vec![0, 3]);
        assert_eq!(dec.prefix_limits, vec![6, 9]);
    }

    #[test]
    #[ignore = "microbenchmark: run explicitly with --release -- --ignored --nocapture"]
    fn bench_narrow_sa_midpoint_2barrier_vs_fused_ab() {
        use crate::launch_plan::PlanBoard;

        #[derive(Clone)]
        struct OldExchReport {
            cohort_len: usize,
            owned_rows: Vec<NarrowSaOwnedRow>,
        }
        #[derive(Clone)]
        struct OldExchBatch {
            rows: Vec<Option<NarrowSaOwnedRow>>,
        }
        #[derive(Clone)]
        struct OldVerifyDec {
            packed: usize,
            sa_lens: Vec<u8>,
        }
        #[derive(Clone)]
        struct OldVerifyReport {
            leader_decision: Option<OldVerifyDec>,
        }

        fn old_merge_exch(reports: &[OldExchReport]) -> OldExchBatch {
            let cohort_len = reports.iter().map(|r| r.cohort_len).max().unwrap_or(0);
            let mut rows = vec![None; cohort_len];
            for r in reports {
                for item in &r.owned_rows {
                    if item.row_idx < cohort_len {
                        rows[item.row_idx] = Some(item.clone());
                    }
                }
            }
            OldExchBatch { rows }
        }
        fn old_merge_verify(reports: &[OldVerifyReport]) -> OldVerifyDec {
            reports
                .iter()
                .find_map(|r| r.leader_decision.clone())
                .unwrap_or(OldVerifyDec {
                    packed: 0,
                    sa_lens: Vec::new(),
                })
        }

        let rounds = 4_000usize;
        let trials = 5usize;
        for &(label, cohort_len, owned_per_rank) in &[("C1", 1usize, 0usize), ("C16", 16, 4)] {
            let mut old_ns = Vec::with_capacity(trials);
            let mut new_ns = Vec::with_capacity(trials);
            for _ in 0..trials {
                // Baseline: 2 sequential PlanBoard barriers + rows.clone() + sa_lens.clone().
                let exch =
                    PlanBoard::with_progress(4, Duration::from_secs(5), old_merge_exch, None);
                let verify =
                    PlanBoard::with_progress(4, Duration::from_secs(5), old_merge_verify, None);
                let t0 = Instant::now();
                let mut hs = Vec::new();
                for rank in 0..4usize {
                    let exch = Arc::clone(&exch);
                    let verify = Arc::clone(&verify);
                    hs.push(std::thread::spawn(move || {
                        let mut acc = 0usize;
                        for r in 1..=rounds {
                            let owned: Vec<NarrowSaOwnedRow> = if cohort_len == 1 {
                                if rank == 0 {
                                    vec![mk_row(0, 0, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10])]
                                } else {
                                    Vec::new()
                                }
                            } else {
                                (0..owned_per_rank)
                                    .map(|j| {
                                        let idx = rank * owned_per_rank + j;
                                        mk_row(idx, idx, &[1, 2, 3, 4, 5, 6, 7, 8])
                                    })
                                    .collect()
                            };
                            let batch = exch
                                .report(
                                    rank,
                                    r as u64,
                                    OldExchReport {
                                        cohort_len,
                                        owned_rows: owned,
                                    },
                                )
                                .unwrap();
                            let merged_rows = batch.rows.clone();
                            let leader_dec = (rank == 0).then(|| {
                                let sa_lens: Vec<u8> = merged_rows
                                    .iter()
                                    .map(|o| o.as_ref().map_or(0, |x| x.sa_tokens.len() as u8))
                                    .collect();
                                OldVerifyDec {
                                    packed: cohort_len * 16,
                                    sa_lens,
                                }
                            });
                            let agreed = verify
                                .report(
                                    rank,
                                    r as u64,
                                    OldVerifyReport {
                                        leader_decision: leader_dec,
                                    },
                                )
                                .unwrap();
                            let lens = agreed.sa_lens.clone();
                            acc = acc.wrapping_add(agreed.packed + lens.len() + merged_rows.len());
                        }
                        acc
                    }));
                }
                let mut old_sum = 0usize;
                for h in hs {
                    old_sum = old_sum.wrapping_add(h.join().unwrap());
                }
                old_ns.push(t0.elapsed().as_nanos() as f64 / rounds as f64);

                // Optimized: single fused NarrowSaMidpointBoard + zero-clone borrow.
                let fused = Arc::new(NarrowSaMidpointBoard::new(4, Duration::from_secs(5), None));
                let t1 = Instant::now();
                let mut hs = Vec::new();
                for rank in 0..4usize {
                    let fused = Arc::clone(&fused);
                    hs.push(std::thread::spawn(move || {
                        let mut acc = 0usize;
                        for r in 1..=rounds {
                            let owned: Vec<NarrowSaOwnedRow> = if cohort_len == 1 {
                                if rank == 0 {
                                    vec![mk_row(0, 0, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10])]
                                } else {
                                    Vec::new()
                                }
                            } else {
                                (0..owned_per_rank)
                                    .map(|j| {
                                        let idx = rank * owned_per_rank + j;
                                        mk_row(idx, idx, &[1, 2, 3, 4, 5, 6, 7, 8])
                                    })
                                    .collect()
                            };
                            let dec = fused
                                .agree(rank, r as u64, cohort_len, 5, 10, owned, |batch| {
                                    let sa_lens: Vec<u8> = batch
                                        .rows
                                        .iter()
                                        .map(|o| o.as_ref().map_or(0, |x| x.sa_tokens.len() as u8))
                                        .collect();
                                    Ok((cohort_len * 16, sa_lens, Vec::new()))
                                })
                                .unwrap();
                            acc = acc.wrapping_add(
                                dec.packed + dec.sa_lens.len() + dec.batch.rows.len(),
                            );
                        }
                        acc
                    }));
                }
                let mut new_sum = 0usize;
                for h in hs {
                    new_sum = new_sum.wrapping_add(h.join().unwrap());
                }
                assert_eq!(old_sum, new_sum);
                new_ns.push(t1.elapsed().as_nanos() as f64 / rounds as f64);
            }
            old_ns.sort_by(f64::total_cmp);
            new_ns.sort_by(f64::total_cmp);
            let old_med = old_ns[trials / 2];
            let new_med = new_ns[trials / 2];
            eprintln!(
                "[BENCH {label} 4-rank Narrow SA midpoint] old_2barrier={:.2} us/round  new_fused={:.2} us/round  speedup={:.2}x",
                old_med / 1000.0,
                new_med / 1000.0,
                old_med / new_med
            );
        }
    }
}
