//! Cache-line-padded per-rank staging slots for [`DpEpSplitMidpointState`] so
//! all `W` DP-EP ranks publish post-verify outcomes and retrospective chained
//! bids without colliding on `DpEpSplitMidpointState::controller`.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::Mutex;

use super::{
    DpEpSplitMidpointBid, DpEpSplitMidpointState, DpEpSplitRankOutcome, MAX_DP_EP_SPLIT_RUNGS,
};

const OUTCOME_SLOT_EMPTY: u8 = 0;
const OUTCOME_SLOT_WRITING: u8 = 1;
const OUTCOME_SLOT_READY: u8 = 2;

/// Cache-line-padded per-rank lock-free staging slot for post-verify
/// [`DpEpSplitRankOutcome`] records so all `W` ranks publish completed round
/// metrics without contending on `DpEpSplitMidpointState::controller`'s mutex
/// after every Wide speculative round.
#[derive(Debug)]
#[repr(align(64))]
pub(super) struct PendingOutcomeSlot {
    state: AtomicU8,
    world_step: AtomicU64,
    wall_us: AtomicU64,
    emitted_tokens: AtomicUsize,
    /// Packed `(steady << 48) | (submitted_lanes << 32) | (packed << 16) | batch`.
    meta: AtomicU64,
}

impl PendingOutcomeSlot {
    pub(super) const fn new() -> Self {
        Self {
            state: AtomicU8::new(OUTCOME_SLOT_EMPTY),
            world_step: AtomicU64::new(0),
            wall_us: AtomicU64::new(0),
            emitted_tokens: AtomicUsize::new(0),
            meta: AtomicU64::new(0),
        }
    }

    #[inline]
    pub(super) fn try_push(&self, outcome: DpEpSplitRankOutcome) -> bool {
        if outcome.batch > 0xFFFF || outcome.packed > 0xFFFF || outcome.submitted_lanes > 0xFFFF {
            return false;
        }
        if self
            .state
            .compare_exchange(
                OUTCOME_SLOT_EMPTY,
                OUTCOME_SLOT_WRITING,
                Ordering::Acquire,
                Ordering::Relaxed,
            )
            .is_err()
        {
            return false;
        }
        let meta = (u64::from(outcome.steady) << 48)
            | ((outcome.submitted_lanes as u64) << 32)
            | ((outcome.packed as u64) << 16)
            | (outcome.batch as u64);
        self.world_step.store(outcome.world_step, Ordering::Relaxed);
        self.wall_us.store(outcome.wall_us, Ordering::Relaxed);
        self.emitted_tokens
            .store(outcome.emitted_tokens, Ordering::Relaxed);
        self.meta.store(meta, Ordering::Relaxed);
        self.state.store(OUTCOME_SLOT_READY, Ordering::Release);
        true
    }

    #[inline]
    pub(super) fn is_pending(&self) -> bool {
        self.state.load(Ordering::Acquire) != OUTCOME_SLOT_EMPTY
    }

    /// Consume a staged outcome while holding `DpEpSplitMidpointState::controller`.
    #[inline]
    pub(super) fn take_locked(&self) -> Option<DpEpSplitRankOutcome> {
        loop {
            match self.state.load(Ordering::Acquire) {
                OUTCOME_SLOT_EMPTY => return None,
                OUTCOME_SLOT_WRITING => std::hint::spin_loop(),
                _ => {
                    let world_step = self.world_step.load(Ordering::Relaxed);
                    let wall_us = self.wall_us.load(Ordering::Relaxed);
                    let emitted_tokens = self.emitted_tokens.load(Ordering::Relaxed);
                    let meta = self.meta.load(Ordering::Relaxed);
                    self.state.store(OUTCOME_SLOT_EMPTY, Ordering::Release);
                    return Some(DpEpSplitRankOutcome {
                        world_step,
                        batch: (meta & 0xFFFF) as usize,
                        packed: ((meta >> 16) & 0xFFFF) as usize,
                        submitted_lanes: ((meta >> 32) & 0xFFFF) as usize,
                        emitted_tokens,
                        wall_us,
                        steady: (meta >> 48) != 0,
                    });
                }
            }
        }
    }
}

/// Cache-line-padded per-rank staging slot for retrospective chained-wave
/// [`DpEpSplitMidpointBid`] records so all `W` ranks publish post-Phase-2
/// retrospective bids without contending on `DpEpSplitMidpointState::controller`.
#[derive(Debug)]
#[repr(align(64))]
pub(super) struct PaddedChainedBidSlot {
    pending: AtomicBool,
    bid: Mutex<Option<DpEpSplitMidpointBid>>,
}

impl PaddedChainedBidSlot {
    pub(super) const fn new() -> Self {
        Self {
            pending: AtomicBool::new(false),
            bid: Mutex::new(None),
        }
    }

    #[inline]
    pub(super) fn is_pending(&self) -> bool {
        self.pending.load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn try_push(&self, bid: DpEpSplitMidpointBid) -> Option<DpEpSplitMidpointBid> {
        if self.pending.load(Ordering::Acquire) {
            return Some(bid);
        }
        let mut slot = self
            .bid
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if slot.is_some() {
            return Some(bid);
        }
        *slot = Some(bid);
        self.pending.store(true, Ordering::Release);
        None
    }

    #[inline]
    pub(super) fn take_locked(&self) -> Option<DpEpSplitMidpointBid> {
        if !self.pending.load(Ordering::Acquire) {
            return None;
        }
        let mut slot = self
            .bid
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let bid = slot.take();
        self.pending.store(false, Ordering::Release);
        bid
    }
}

impl DpEpSplitMidpointState {
    #[inline]
    pub(super) fn has_staged_inputs(&self) -> bool {
        self.staged_outcomes
            .iter()
            .any(PendingOutcomeSlot::is_pending)
            || self
                .staged_chained_bids
                .iter()
                .any(PaddedChainedBidSlot::is_pending)
    }

    /// Record one rank's completed Phase-1 + Phase-2 round outcome into the
    /// world controller.
    ///
    /// Fast path writes lock-free into `rank`'s cache-line-padded staging slot
    /// (zero cross-rank mutex contention at the end of steady Wide rounds) and
    /// is drained in one uncontended pass by the next controller operation.
    /// Falls back to draining + recording under the mutex if `rank`'s slot
    /// still holds an undrained prior outcome or exceeds compact packing bounds.
    pub(crate) fn record_outcome(&self, rank: usize, outcome: DpEpSplitRankOutcome) {
        if let Some(slot) = self.staged_outcomes.get(rank) {
            if slot.try_push(outcome) {
                return;
            }
        }
        let mut ctrl = self
            .controller
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ctrl.drain_staged_inputs();
        ctrl.record_outcome(rank, outcome);
    }

    /// Audit and clear any prior in-flight chained DP-EP split wave, draining
    /// staged per-rank bids and outcomes once on the single decider thread so
    /// even single-rung steady waves keep every per-rank slot empty for the
    /// next round's lock-free `record_outcome`.
    pub(crate) fn audit_in_flight_chain(&self) {
        if self.chain_snapshot.is_definitely_empty() && !self.has_staged_inputs() {
            return;
        }
        let mut ctrl = self
            .controller
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ctrl.drain_staged_inputs();
        ctrl.audit_in_flight_chain();
    }

    /// Return the canonical `(rung_count, max_packed, packeds)` ladder for an
    /// active in-flight pre-Phase-1 chained DP-EP split wave matching
    /// `(batch, packed)`.
    pub(crate) fn in_flight_chain_rungs(
        &self,
        batch: usize,
        packed: usize,
    ) -> Option<(usize, usize, [usize; MAX_DP_EP_SPLIT_RUNGS])> {
        if let Ok(rungs) = self.chain_snapshot.try_read_rungs(batch, packed) {
            return rungs;
        }
        let ctrl = self
            .controller
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ctrl.in_flight_chain_rungs(batch, packed)
    }

    /// Record one rank's retrospective causal bid from a pre-Phase-1
    /// chained/bypassed DP-EP split wave.
    ///
    /// Writes into `rank`'s cache-line-padded per-rank staging slot (zero
    /// cross-rank contention on `self.controller`) and is drained in one
    /// uncontended pass before `commit_fleet_outcome` and `audit_in_flight_chain`.
    pub(crate) fn record_chained_bid(&self, rank: usize, mut bid: DpEpSplitMidpointBid) {
        let outcome_empty = self
            .staged_outcomes
            .get(rank)
            .is_none_or(|slot| !slot.is_pending());
        if outcome_empty {
            if let Some(slot) = self.staged_chained_bids.get(rank) {
                match slot.try_push(bid) {
                    None => return,
                    Some(returned) => bid = returned,
                }
            }
        }
        let mut ctrl = self
            .controller
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ctrl.drain_staged_inputs();
        ctrl.record_chained_bid(rank, bid);
    }

    /// Predict a settled Phase-2 verifier `packed` capacity before Phase 1 on a
    /// multi-rung DP-EP split ladder so all `W` ranks can skip the midpoint
    /// `world.dp_ep_split.agree` barrier (and stream-chain Phase 1 -> Phase 2
    /// when unmasked).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn predict_chained_packed(
        &self,
        batch: usize,
        fleet_lanes: usize,
        active_mask: u64,
        packeds_slice: &[usize],
        max_rank_lanes: usize,
        min_packed: usize,
        max_rank_ceiling: usize,
        max_packed: usize,
    ) -> Option<usize> {
        let mut ctrl = self
            .controller
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ctrl.drain_staged_inputs();
        ctrl.predict_chained_packed(
            batch,
            fleet_lanes,
            active_mask,
            packeds_slice,
            max_rank_lanes,
            min_packed,
            max_rank_ceiling,
            max_packed,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use crate::launch_plan::ProgressClock;
    use crate::mtp_serve::dp_ep_split_depth::{
        pair_index, DpEpSplitMidpointBid, DpEpSplitMidpointState, DpEpSplitRankOutcome,
        DpEpSplitWorldController, MAX_DP_EP_SPLIT_PAIRS, MAX_DP_EP_SPLIT_RUNGS,
        SPLIT_CHAIN_WARMUP_STREAK,
    };
    use crate::mtp_serve::split_depth::SPLIT_COST_PROBE_SAMPLES;

    #[test]
    fn dp_ep_split_midpoint_staged_outcomes_and_chained_bids_match_direct_controller() {
        let rungs = [78usize, 192];
        let batch = 32usize;
        let max_p = 192usize;
        let mut bid = DpEpSplitMidpointBid {
            eligible: true,
            batch,
            max_packed: max_p,
            submitted_lanes: 32,
            total_ceiling: 192,
            first_draft_floor: 64,
            rung_count: rungs.len(),
            packeds: [0; MAX_DP_EP_SPLIT_RUNGS],
            expected_at: [0.0; MAX_DP_EP_SPLIT_RUNGS],
            delta_e: [0.0; MAX_DP_EP_SPLIT_PAIRS],
            step_key: 0,
            controller: None,
        };
        bid.packeds[..2].copy_from_slice(&rungs);
        bid.expected_at[..2].copy_from_slice(&[64.0, 128.0]);
        bid.delta_e[pair_index(0, 1)] = 64.0;
        let bids = [bid.clone(), bid.clone(), bid.clone(), bid.clone()];

        let progress = ProgressClock::new(4);
        let state = Arc::new(DpEpSplitMidpointState::new(
            4,
            Duration::from_secs(2),
            progress,
        ));
        let mut direct = DpEpSplitWorldController::new(4);

        // 1. Calibrate both rungs via `record_outcome` + `audit_in_flight_chain`
        //    (exercises lock-free slot staging and idle single-rung drain).
        let mut step = 1u64;
        for (&p, &wall, &emitted) in [(&78usize, &2400u64, &60usize), (&192, &3900, &122)] {
            for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                for r in 0..4 {
                    let obs = DpEpSplitRankOutcome {
                        world_step: step,
                        batch,
                        packed: p,
                        submitted_lanes: 32,
                        emitted_tokens: emitted + r,
                        wall_us: wall + (r as u64) * 15,
                        steady: true,
                    };
                    state.record_outcome(r, obs);
                    direct.record_outcome(r, obs);
                }
                state.audit_in_flight_chain();
                assert!(!state.has_staged_inputs());
                step += 1;
            }
        }

        // 2. Warm up steady chaining streak across 4 concurrent midpoint threads.
        for _ in 0..SPLIT_CHAIN_WARMUP_STREAK {
            let expected = direct.elect(&bids, step);
            let decisions: Vec<_> = std::thread::scope(|s| {
                let handles: Vec<_> = (0..4)
                    .map(|r| {
                        let st = Arc::clone(&state);
                        let b = bid.clone();
                        s.spawn(move || st.agree(r, b).expect("midpoint agree"))
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for d in decisions {
                assert_eq!(d.packed, expected.packed);
                assert_eq!(d.estimated_us.to_bits(), expected.estimated_us.to_bits());
            }
            for r in 0..4 {
                let obs = DpEpSplitRankOutcome {
                    world_step: step,
                    batch,
                    packed: expected.packed,
                    submitted_lanes: 32,
                    emitted_tokens: 118,
                    wall_us: 3950 + (r as u64) * 10,
                    steady: true,
                };
                state.record_outcome(r, obs);
                direct.record_outcome(r, obs);
            }
            step += 1;
        }

        // 3. Chained waves: all 4 ranks stage retrospective `record_chained_bid`
        //    and `record_outcome` concurrently; single decider must drain chained
        //    bids BEFORE outcomes so `commit_fleet_outcome` recovers identical
        //    yield calibration on bypassed waves.
        for wave in 0..4u64 {
            let p_state =
                state.predict_chained_packed(batch, 128, 0b1111, &rungs, 32, 64, 192, max_p);
            let p_direct =
                direct.predict_chained_packed(batch, 128, 0b1111, &rungs, 32, 64, 192, max_p);
            assert_eq!(p_state, p_direct);
            let p = p_state.expect("settled chained verifier");
            std::thread::scope(|s| {
                for r in 0..4 {
                    let st = Arc::clone(&state);
                    let b = bid.clone();
                    s.spawn(move || {
                        st.record_chained_bid(r, b);
                        st.record_outcome(
                            r,
                            DpEpSplitRankOutcome {
                                world_step: step,
                                batch,
                                packed: p,
                                submitted_lanes: 32,
                                emitted_tokens: 112 + (wave as usize),
                                wall_us: 3880 + (r as u64) * 12,
                                steady: true,
                            },
                        );
                    });
                }
            });
            for r in 0..4 {
                direct.record_chained_bid(r, bid.clone());
                direct.record_outcome(
                    r,
                    DpEpSplitRankOutcome {
                        world_step: step,
                        batch,
                        packed: p,
                        submitted_lanes: 32,
                        emitted_tokens: 112 + (wave as usize),
                        wall_us: 3880 + (r as u64) * 12,
                        steady: true,
                    },
                );
            }
            step += 1;
        }

        state.audit_in_flight_chain();
        direct.audit_in_flight_chain();
        let ctrl = state.controller().lock().unwrap();
        assert_eq!(ctrl.chain_stats(), direct.chain_stats());
        assert_eq!(ctrl.buckets.len(), direct.buckets.len());
        for (sb, db) in ctrl.buckets.iter().zip(direct.buckets.iter()) {
            assert_eq!(sb.batch, db.batch);
            assert_eq!(sb.load_bucket, db.load_bucket);
            assert_eq!(sb.rungs.len(), db.rungs.len());
            for ((sp, sr), (dp, dr)) in sb.rungs.iter().zip(db.rungs.iter()) {
                assert_eq!(sp, dp);
                assert_eq!(sr.steady_samples, dr.steady_samples);
                assert_eq!(sr.wall_median, dr.wall_median);
                assert_eq!(sr.yield_scale().to_bits(), dr.yield_scale().to_bits());
            }
        }
        drop(ctrl);

        // 4. Overflow packing fallback (`batch > 0xFFFF`) must still commit via mutex.
        let wide_obs = DpEpSplitRankOutcome {
            world_step: step,
            batch: 70_000,
            packed: 70_000,
            submitted_lanes: 1,
            emitted_tokens: 4,
            wall_us: 1200,
            steady: true,
        };
        for r in 0..4 {
            state.record_outcome(r, wide_obs);
            direct.record_outcome(r, wide_obs);
        }
        assert_eq!(
            state.controller().lock().unwrap().buckets.len(),
            direct.buckets.len()
        );
    }
}
