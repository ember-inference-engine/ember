//! Multi-rank causal midpoint verifier-width (`P_t`) selection for lockstep
//! DP4-EP4 split speculative execution (`packed-proposal` -> `proposal_confidence`
//! -> `DpEpSplitMidpointState` -> `packed-verify`).
//!
//! Under `--dp-ep`, split grammar (`#1734`) already executes every tool-capable
//! speculative round in two phases:
//! 1. All `W` ranks launch `packed-proposal{B}x{W}-drafts{D}` in lockstep and
//!    synchronize on the CPU midpoint before Phase 2.
//! 2. All `W` ranks launch `packed-verify{B}x{W}-drafts{D}-tokens{P_t}` in
//!    lockstep.
//!
//! Previously, DP-EP always launched the widest pre-elected `P` covering rank
//! demand (e.g. `1x8-t8` at C1, `16x8-t128` at C64, `32x8-t256` on P256), even
//! on low-confidence rounds where a narrower signed verifier verifies all
//! surviving drafts at lower device compute, EP All-to-All traffic, and midpoint
//! mask work.
//!
//! Because DP-EP ranks serve independent lanes, each active rank computes an
//! exact causal upper-triangular marginal token-gain matrix `DeltaE_r(P_u -> P_v)`
//! from its own mapped-host `proposal_confidence` (`0` DMAs) using the same
//! filtration-measurable stopping rule as [`SplitDepthController`]:
//! - At rung `P_u`, rank `r` inspects ONLY its already-admitted prefix state at
//!   `P_u` and each lane's immediate causal frontier confidence `c[i][L_i - 1]`,
//!   forecasting deeper un-admitted steps strictly from historical conditional
//!   transitions `E[c_d | bin(c_{d-1})]` (blended toward `mean_c[d]` while cold).
//! - Idle ranks contribute `0.0`.
//! - The world coordinator sums `DeltaE_fleet(P_u -> P_v) = sum_r DeltaE_r(P_u -> P_v)`
//!   and upgrades `P_u -> P_{u+1}` iff
//!   `max_{v > u} (DeltaE_fleet(P_u -> P_v) - lambda * (T(B, P_v, lb) - T(B, P_u, lb))) > 0`.
//!
//! Every stopping event `{P_t = P_u}` is strictly measurable in the joint causal
//! filtration `\mathcal{F}_{P_u}` (never peeking at any un-admitted draft or
//! deeper confidence on any rank), preserving exact unbiased speculative
//! rejection sampling at every temperature `T >= 0`.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::dp_ep_spec_policy::spec_load_bucket;
use crate::launch_plan::{PlanBoard, ProgressClock};
use crate::mtp_serve::split_depth::{SplitLaneInput, SplitVerifyReason, SPLIT_COST_PROBE_SAMPLES};

mod staged;
use staged::{PaddedChainedBidSlot, PendingOutcomeSlot};

/// Maximum candidate `packed-verify` rungs per batch supported inline on stack
/// (covers C64/C256/C512/C1024/C2048 catalogs up to 12 rungs/batch without
/// silently disabling midpoint election on high-budget wide packages).
pub(crate) const MAX_DP_EP_SPLIT_RUNGS: usize = 12;
/// Number of strictly-ordered pairs `(u, v)` with `0 <= u < v < MAX_DP_EP_SPLIT_RUNGS`.
pub(crate) const MAX_DP_EP_SPLIT_PAIRS: usize =
    MAX_DP_EP_SPLIT_RUNGS * (MAX_DP_EP_SPLIT_RUNGS - 1) / 2;

/// Rolling steady lockstep wall-time window per `(batch, packed, load_bucket)`.
const WALL_RING_CAPACITY: usize = 5;
/// Rolling median window for bucket-wide multiplicative latency drift
/// (`observed_wall_us / rung_normalized_median`), rejecting single-round
/// host/OS jitter spikes while converging in 2 steady rounds on real
/// KV-context growth or shrinkage across all rungs of `(batch, load_bucket)`.
const DRIFT_RING_CAPACITY: usize = 3;
/// Lower/upper bounds on per-bucket multiplicative context-drift scaling.
const DRIFT_SCALE_MIN: f64 = 0.25;
const DRIFT_SCALE_MAX: f64 = 4.0;
/// Relative deviation threshold above which an unconfirmed same-rung wall
/// jump waits for `drift_ring` confirmation before mutating `norm_ring`.
const DRIFT_CONFIRM_REL_TOL: f64 = 0.15;
/// Hard calibration attempt cap so repeated lazy graph builds never loop.
const MAX_PROBE_ATTEMPTS: u64 = 6;
/// Steady exploitation rounds per `(batch, load_bucket)` between strictly
/// causal stalest-rung wall-time refreshes.
const REFRESH_INTERVAL_STEPS: u64 = 64;
/// Maximum exponential refresh backoff shift (`1 << 2 = 4x`, up to `256`
/// steady steps between refreshes for heavily dominated rungs so short
/// saturated windows still re-sample).
const MAX_REFRESH_BACKOFF_SHIFT: u8 = 2;
/// A rung whose steady realized throughput (`tokens / us`) stays below this
/// fraction of the active `(batch, load_bucket)` best calibrated rung rate
/// backs off its periodic refresh interval exponentially when confirmed by a
/// periodic refresh, resetting immediately if rates shift.
const DOMINATED_RUNG_RATE_RATIO: f64 = 0.85;
/// Online Dinkelbach fleet rate EWMA decay (equivalent window ~64 rounds).
const RATE_DECAY: f64 = 63.0 / 64.0;
/// EWMA decay for per-rung strictly-causal actual/predicted token yield ratio.
const YIELD_CAL_DECAY: f64 = 7.0 / 8.0;
/// Reset the per-rung yield-ratio accumulator on unbiased periodic refresh
/// probes (`decay = 0.0`, with `YIELD_CAL_PRIOR_TOKENS = 400` anchoring
/// small-batch variance) so stale warm-up yield drift cannot block a newly
/// competitive rung after one steady refresh.
const REFRESH_YIELD_CAL_DECAY: f64 = 0.0;
/// Conjugate token-volume prior anchoring a cold or low-concurrency rung's
/// yield ratio toward `1.0` so small-batch binomial noise cannot cause thrash
/// while wide C256/C512 cohorts (`~1,000–1,800` fleet tok/round) converge in
/// 1–2 calibration probes.
const YIELD_CAL_PRIOR_TOKENS: f64 = 400.0;
/// Bounds on per-rung causal yield ratio calibration (`actual / predicted`).
const YIELD_CAL_MIN: f64 = 0.50;
const YIELD_CAL_MAX: f64 = 2.00;
/// Consecutive identical non-calibration midpoint waves required before
/// bypassing midpoint sync/agreement on a multi-rung DP-EP split ladder.
pub(crate) const SPLIT_CHAIN_WARMUP_STREAK: u32 = 3;
/// Maximum consecutive bypassed/chained steady DP-EP split waves on a
/// multi-rung ladder before one full midpoint-synced audit wave.
pub(crate) const SPLIT_CHAIN_AUDIT_INTERVAL: u32 = 15;

/// Fleet-summed marginal token-gain baseline captured on the most recent
/// midpoint-synced wave that confirmed a settled multi-rung verifier.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SplitChainBaseline {
    pub(crate) rung_count: usize,
    pub(crate) min_packed: usize,
    pub(crate) packeds: [usize; MAX_DP_EP_SPLIT_RUNGS],
    pub(crate) delta_e: [f64; MAX_DP_EP_SPLIT_PAIRS],
}

impl SplitChainBaseline {
    pub(crate) fn from_bids(bids: &[DpEpSplitMidpointBid]) -> Option<Self> {
        let mut shared: Option<(usize, [usize; MAX_DP_EP_SPLIT_RUNGS])> = None;
        let mut min_packed = 0usize;
        let mut delta_e = [0.0f64; MAX_DP_EP_SPLIT_PAIRS];
        for b in bids {
            if !b.eligible {
                return None;
            }
            if b.submitted_lanes == 0 {
                continue;
            }
            if b.rung_count == 0 || b.rung_count > MAX_DP_EP_SPLIT_RUNGS {
                return None;
            }
            let rc = match shared {
                None => {
                    shared = Some((b.rung_count, b.packeds));
                    b.rung_count
                }
                Some((n, p)) if n == b.rung_count && p[..n] == b.packeds[..n] => n,
                Some(_) => return None,
            };
            min_packed = min_packed.max(b.first_draft_floor);
            for u in 0..rc {
                for v in (u + 1)..rc {
                    let idx = pair_index(u, v);
                    delta_e[idx] += b.delta_e[idx];
                }
            }
        }
        let (rung_count, packeds) = shared?;
        Some(Self {
            rung_count,
            min_packed,
            packeds,
            delta_e,
        })
    }
}

/// Zero-allocation retrospective audit helper operating over any iterator of
/// `&DpEpSplitMidpointBid`: returns `Some((fleet_lanes, max_rank_lanes,
/// max_rank_ceiling, min_packed))` when `agreed_packed` is supported (no
/// eligibility fallback, no lane/first-draft floor violation, no strictly tighter
/// rung covering 100% of every rank's remaining ceiling, and no sharp collapse
/// or surge in fleet marginal token gain vs `baseline`), allowing
/// `audit_in_flight_chain` to reuse the exact aggregates in
/// `calibrated_dinkelbach_prefers_wider_iter` without rescanning bids.
fn retrospective_bids_support_packed_iter<'a, I>(
    packeds: &[usize],
    max_packed: usize,
    agreed_packed: usize,
    bids: I,
    baseline: Option<SplitChainBaseline>,
) -> Option<(usize, usize, usize, usize)>
where
    I: Iterator<Item = &'a DpEpSplitMidpointBid> + Clone,
{
    let mut fleet_lanes = 0usize;
    let mut max_rank_lanes = 0usize;
    let mut max_rank_ceiling = 0usize;
    let mut min_packed = 0usize;
    let mut shared_rungs: Option<(usize, [usize; MAX_DP_EP_SPLIT_RUNGS])> = None;
    let mut rungs_consistent = true;
    for b in bids.clone() {
        if !b.eligible {
            return (agreed_packed == max_packed).then_some((0, 0, 0, 0));
        }
        if b.submitted_lanes == 0 {
            continue;
        }
        fleet_lanes = fleet_lanes.saturating_add(b.submitted_lanes);
        max_rank_lanes = max_rank_lanes.max(b.submitted_lanes);
        max_rank_ceiling = max_rank_ceiling.max(b.total_ceiling);
        min_packed = min_packed.max(b.first_draft_floor);
        if b.rung_count == 0 || b.rung_count > MAX_DP_EP_SPLIT_RUNGS {
            rungs_consistent = false;
        } else if rungs_consistent {
            match shared_rungs {
                None => shared_rungs = Some((b.rung_count, b.packeds)),
                Some((n, p)) if n == b.rung_count && p[..n] == b.packeds[..n] => {}
                Some(_) => rungs_consistent = false,
            }
        }
    }
    if max_rank_lanes == 0 {
        return Some((0, 0, 0, 0));
    }
    if agreed_packed < max_rank_lanes {
        return None;
    }
    if agreed_packed != max_packed && agreed_packed < min_packed {
        return None;
    }
    let tighter_cover = packeds.iter().any(|&p| {
        p < agreed_packed && p >= max_rank_lanes && p >= min_packed && p >= max_rank_ceiling
    });
    if tighter_cover {
        return None;
    }
    if let (Some(base), Some((live_rc, live_packeds))) =
        (baseline, rungs_consistent.then_some(shared_rungs).flatten())
    {
        if base.rung_count == live_rc && base.packeds[..base.rung_count] == live_packeds[..live_rc]
        {
            if let Some(k) = base.packeds[..base.rung_count]
                .iter()
                .position(|&p| p == agreed_packed)
            {
                if min_packed < base.min_packed
                    && base.packeds[..k].iter().any(|&p_u| {
                        p_u >= max_rank_lanes && p_u >= min_packed && p_u < base.min_packed
                    })
                {
                    return None;
                }
                // Sum ONLY the active `(u, k)` and `(k, v)` pairs (at most
                // `rung_count - 1` entries instead of all 66 `MAX_DP_EP_SPLIT_PAIRS`).
                for u in 0..k {
                    let p_u = base.packeds[u];
                    if p_u < max_rank_lanes || (p_u != max_packed && p_u < min_packed) {
                        continue;
                    }
                    let idx = pair_index(u, k);
                    let base_gain = base.delta_e[idx];
                    let mut live_gain = 0.0f64;
                    for b in bids.clone() {
                        if b.submitted_lanes > 0 {
                            live_gain += b.delta_e[idx];
                        }
                    }
                    if !base_gain.is_finite() || !live_gain.is_finite() {
                        return None;
                    }
                    if base_gain > 0.1 && live_gain < base_gain * 0.5 {
                        return None;
                    }
                }
                let surge_floor = (fleet_lanes as f64) * 0.5;
                for v in (k + 1)..base.rung_count {
                    let p_v = base.packeds[v];
                    if p_v > max_packed {
                        continue;
                    }
                    let idx = pair_index(k, v);
                    let base_gain = base.delta_e[idx];
                    let mut live_gain = 0.0f64;
                    for b in bids.clone() {
                        if b.submitted_lanes > 0 {
                            live_gain += b.delta_e[idx];
                        }
                    }
                    if !base_gain.is_finite() || !live_gain.is_finite() {
                        return None;
                    }
                    if live_gain > (base_gain * 2.0).max(surge_floor) && live_gain > base_gain + 0.5
                    {
                        return None;
                    }
                }
            }
        }
    }
    Some((fleet_lanes, max_rank_lanes, max_rank_ceiling, min_packed))
}

#[derive(Clone, Debug, Default)]
struct SplitChainState {
    /// `(active_rank_mask, rung_count, packeds, settled_packed)`
    settled: Option<(u64, usize, [usize; MAX_DP_EP_SPLIT_RUNGS], usize)>,
    baseline: Option<SplitChainBaseline>,
    streak: u32,
    chained_since_audit: u32,
    pending_disagreement: bool,
    /// `(agreed_packed, expected_active_mask, max_packed)` for an in-flight
    /// pre-Phase-1 bypassed/chained wave awaiting retrospective bids.
    in_flight: Option<(usize, u64, usize)>,
}

/// Prune candidate `packed-verify` rungs (`packeds` sorted ascending) using
/// host-known per-rank limits (`max_rank_lanes`, `min_packed`,
/// `max_rank_ceiling`, `max_packed`).
///
/// Both `DpEpSplitWorldController::elect` (at the split midpoint) and
/// `split_grammar::forced_midpoint_verifier` (before Phase 1) call this exact
/// function so pre-Phase-1 `kept_len == 1` bypasses select the bit-identical
/// verifier without ever entering the midpoint sync or barrier.
pub(crate) fn prune_dp_ep_split_rungs(
    packeds: &[usize],
    max_rank_lanes: usize,
    min_packed: usize,
    max_rank_ceiling: usize,
    max_packed: usize,
) -> ([usize; MAX_DP_EP_SPLIT_RUNGS], usize) {
    let mut kept = [0usize; MAX_DP_EP_SPLIT_RUNGS];
    let mut kept_len = 0usize;
    let mut widest_eligible: Option<usize> = None;
    for (u, &p) in packeds.iter().enumerate().take(MAX_DP_EP_SPLIT_RUNGS) {
        if p < max_rank_lanes || p > max_packed {
            continue;
        }
        if widest_eligible.is_none_or(|prev| p >= packeds[prev]) {
            widest_eligible = Some(u);
        }
        if p != max_packed && p < min_packed {
            continue;
        }
        if kept_len > 0 && packeds[kept[kept_len - 1]] >= max_rank_ceiling {
            break;
        }
        kept[kept_len] = u;
        kept_len += 1;
    }
    if kept_len == 0 {
        if let Some(u) = widest_eligible {
            kept[0] = u;
            kept_len = 1;
        }
    }
    (kept, kept_len)
}

#[inline]
pub(crate) const fn pair_index(u: usize, v: usize) -> usize {
    debug_assert!(u < v && v < MAX_DP_EP_SPLIT_RUNGS);
    u * (2 * MAX_DP_EP_SPLIT_RUNGS - u - 1) / 2 + (v - u - 1)
}

/// Cache-line-padded atomic slot so ranks never false-share per-rank midpoint
/// sequence counters or last-agreed shape slots.
#[repr(align(64))]
struct PaddedAtomicU64(AtomicU64);

/// Lock-free single-writer (under `controller` mutex), multi-reader SeqLock
/// snapshot of the active in-flight chained DP-EP split ladder so all `W`
/// ranks read `in_flight_chain_rungs` and skip no-op `audit_in_flight_chain`
/// calls without cross-CCX mutex contention (100% safe Rust, zero `unsafe`).
#[repr(align(64))]
#[derive(Debug)]
struct AtomicChainSnapshot {
    seq: AtomicU64,
    shape: AtomicU64,
    rung_count: AtomicUsize,
    max_packed: AtomicUsize,
    packeds: [AtomicUsize; MAX_DP_EP_SPLIT_RUNGS],
}

impl AtomicChainSnapshot {
    fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            shape: AtomicU64::new(0),
            rung_count: AtomicUsize::new(0),
            max_packed: AtomicUsize::new(0),
            packeds: std::array::from_fn(|_| AtomicUsize::new(0)),
        }
    }

    #[inline]
    fn clear(&self) {
        if self.shape.load(Ordering::Relaxed) == 0 {
            return;
        }
        self.seq.fetch_add(1, Ordering::AcqRel);
        self.shape.store(0, Ordering::Relaxed);
        self.rung_count.store(0, Ordering::Relaxed);
        self.seq.fetch_add(1, Ordering::Release);
    }

    #[inline]
    fn publish(
        &self,
        batch: usize,
        packed: usize,
        rung_count: usize,
        max_packed: usize,
        packeds: &[usize; MAX_DP_EP_SPLIT_RUNGS],
    ) {
        self.seq.fetch_add(1, Ordering::AcqRel);
        let shape = if batch < u32::MAX as usize && packed < u32::MAX as usize {
            pack_shape(batch, packed)
        } else {
            u64::MAX
        };
        self.shape.store(shape, Ordering::Relaxed);
        self.rung_count.store(rung_count, Ordering::Relaxed);
        self.max_packed.store(max_packed, Ordering::Relaxed);
        let n = rung_count.min(MAX_DP_EP_SPLIT_RUNGS);
        for (dst, &src) in self.packeds.iter().zip(packeds.iter()).take(n) {
            dst.store(src, Ordering::Relaxed);
        }
        self.seq.fetch_add(1, Ordering::Release);
    }

    /// Returns `true` when no chained wave is currently in flight (stable even seq + `shape == 0`).
    #[inline]
    fn is_definitely_empty(&self) -> bool {
        let s1 = self.seq.load(Ordering::Acquire);
        if (s1 & 1) != 0 {
            return false;
        }
        let empty = self.shape.load(Ordering::Relaxed) == 0;
        std::sync::atomic::fence(Ordering::Acquire);
        empty && self.seq.load(Ordering::Relaxed) == s1
    }

    /// Lock-free read of `(rung_count, max_packed, packeds)` matching `(batch, packed)`.
    /// Returns `Ok(opt)` on a consistent snapshot, or `Err(())` to fall back to the mutex.
    #[inline]
    fn try_read_rungs(
        &self,
        batch: usize,
        packed: usize,
    ) -> Result<Option<(usize, usize, [usize; MAX_DP_EP_SPLIT_RUNGS])>, ()> {
        if batch == 0 || packed == 0 || batch >= u32::MAX as usize || packed >= u32::MAX as usize {
            return Err(());
        }
        let want = pack_shape(batch, packed);
        for _ in 0..4 {
            let s1 = self.seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let shape = self.shape.load(Ordering::Relaxed);
            if shape != want {
                std::sync::atomic::fence(Ordering::Acquire);
                if self.seq.load(Ordering::Relaxed) == s1 {
                    return if shape == u64::MAX { Err(()) } else { Ok(None) };
                }
                continue;
            }
            let rc = self.rung_count.load(Ordering::Relaxed);
            let mp = self.max_packed.load(Ordering::Relaxed);
            let mut packeds = [0usize; MAX_DP_EP_SPLIT_RUNGS];
            let n = rc.min(MAX_DP_EP_SPLIT_RUNGS);
            for (dst, src) in packeds.iter_mut().zip(self.packeds.iter()).take(n) {
                *dst = src.load(Ordering::Relaxed);
            }
            std::sync::atomic::fence(Ordering::Acquire);
            if self.seq.load(Ordering::Relaxed) == s1 {
                return Ok((rc > 1 && rc <= MAX_DP_EP_SPLIT_RUNGS).then_some((rc, mp, packeds)));
            }
        }
        Err(())
    }
}

#[inline]
fn pack_shape(batch: usize, packed: usize) -> u64 {
    let b = u64::from(u32::try_from(batch).unwrap_or(u32::MAX));
    let p = u64::from(u32::try_from(packed).unwrap_or(u32::MAX));
    (b << 32) | p
}

#[inline]
fn unpack_shape(word: u64) -> Option<(usize, usize)> {
    if word == 0 {
        return None;
    }
    Some(((word >> 32) as usize, (word & 0xffff_ffff) as usize))
}

/// Per-rank midpoint bid submitted to [`DpEpSplitMidpointState::agree`].
#[derive(Clone, Debug)]
pub(crate) struct DpEpSplitMidpointBid {
    /// False if this rank lacked confidence or adaptive midpoint selection,
    /// forcing all ranks onto the pre-elected `max_packed` fallback.
    pub(crate) eligible: bool,
    pub(crate) batch: usize,
    pub(crate) max_packed: usize,
    pub(crate) submitted_lanes: usize,
    pub(crate) total_ceiling: usize,
    /// Pending rows plus one first-draft row per lane legally able to draft.
    pub(crate) first_draft_floor: usize,
    pub(crate) rung_count: usize,
    pub(crate) packeds: [usize; MAX_DP_EP_SPLIT_RUNGS],
    pub(crate) expected_at: [f64; MAX_DP_EP_SPLIT_RUNGS],
    pub(crate) delta_e: [f64; MAX_DP_EP_SPLIT_PAIRS],
    step_key: u64,
    controller: Option<Arc<Mutex<DpEpSplitWorldController>>>,
}

impl DpEpSplitMidpointBid {
    /// Zero-live peer bid: contributes zero lanes and zero marginal tokens
    /// while remaining eligible for world-level causal Dinkelbach election.
    #[must_use]
    pub(crate) fn idle(batch: usize, max_packed: usize, eligible: bool) -> Self {
        Self {
            eligible,
            batch,
            max_packed,
            submitted_lanes: 0,
            total_ceiling: 0,
            first_draft_floor: 0,
            rung_count: 0,
            packeds: [0; MAX_DP_EP_SPLIT_RUNGS],
            expected_at: [0.0; MAX_DP_EP_SPLIT_RUNGS],
            delta_e: [0.0; MAX_DP_EP_SPLIT_PAIRS],
            step_key: 0,
            controller: None,
        }
    }

    /// Safe fallback bid (e.g. when confidence readback failed on this rank):
    /// forces all ranks to launch the pre-elected `max_packed` verifier.
    #[must_use]
    pub(crate) fn fallback(batch: usize, max_packed: usize) -> Self {
        Self::idle(batch, max_packed, false)
    }

    /// Active rank bid carrying its rank-local causal marginal token matrix.
    #[must_use]
    pub(crate) fn active(
        batch: usize,
        max_packed: usize,
        lanes: &[SplitLaneInput<'_>],
        packeds_slice: &[usize],
        expected_at: [f64; MAX_DP_EP_SPLIT_RUNGS],
        delta_e: [f64; MAX_DP_EP_SPLIT_PAIRS],
    ) -> Self {
        let submitted_lanes = lanes.len();
        let mut total_ceiling = 0usize;
        let mut first_draft_floor = submitted_lanes;
        for lane in lanes {
            total_ceiling = total_ceiling.saturating_add(lane.ceiling.max(1));
            first_draft_floor += usize::from(lane.ceiling > 1);
        }
        let mut packeds = [0usize; MAX_DP_EP_SPLIT_RUNGS];
        let rung_count = packeds_slice.len().min(MAX_DP_EP_SPLIT_RUNGS);
        packeds[..rung_count].copy_from_slice(&packeds_slice[..rung_count]);
        Self {
            eligible: rung_count > 0,
            batch,
            max_packed,
            submitted_lanes,
            total_ceiling,
            first_draft_floor,
            rung_count,
            packeds,
            expected_at,
            delta_e,
            step_key: 0,
            controller: None,
        }
    }
}

/// World-agreed midpoint Phase-2 verifier decision broadcast to all `W` ranks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DpEpSplitVerifyDecision {
    pub(crate) packed: usize,
    pub(crate) expected_emitted: f64,
    pub(crate) estimated_us: f64,
    pub(crate) reason: SplitVerifyReason,
}

/// Post-verify per-rank lockstep round telemetry fed back into
/// [`DpEpSplitWorldController`] without extra synchronization barriers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DpEpSplitRankOutcome {
    pub(crate) world_step: u64,
    pub(crate) batch: usize,
    pub(crate) packed: usize,
    pub(crate) submitted_lanes: usize,
    /// Sum of positive per-submitted-lane completion usage deltas (not the
    /// device counter, which may include a tail after a host-honored stop).
    pub(crate) emitted_tokens: usize,
    pub(crate) wall_us: u64,
    pub(crate) steady: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct RungTiming {
    wall_ring: [u64; WALL_RING_CAPACITY],
    wall_len: usize,
    wall_next: usize,
    wall_median: u64,
    /// Drift-normalized wall-time ring (`wall_us / bucket.drift_scale`) so
    /// inactive rungs stay co-scaled with live KV-context growth/shrinkage
    /// while `wall_ring`/`wall_median` preserves raw measured microseconds.
    norm_ring: [f64; WALL_RING_CAPACITY],
    norm_median: f64,
    steady_samples: u64,
    total_attempts: u64,
    last_used_step: u64,
    /// Fast EWMA of realized steady throughput (`rate_tokens / rate_micros`)
    /// observed strictly from completed prior rounds (`\mathcal{F}_{t-1}`).
    rate_tokens: f64,
    rate_micros: f64,
    /// Exponential refresh backoff exponent (`0..=MAX_REFRESH_BACKOFF_SHIFT`)
    /// increased only when post-calibration periodic refreshes confirm heavy
    /// rate dominance.
    refresh_backoff_shift: u8,
    /// True only while a periodic `CostCalibration` refresh elected for this
    /// rung is in flight so Dinkelbach exploitation rounds (which carry
    /// round-`t` confidence selection bias) never increment backoff.
    pending_refresh_probe: bool,
    /// Decayed sum of clamped realized fleet tokens emitted on this rung.
    yield_actual_tokens: f64,
    /// Decayed sum of predicted fleet tokens accompanying `yield_actual_tokens`.
    yield_predicted_tokens: f64,
}

impl RungTiming {
    #[cfg(test)]
    fn push_wall(&mut self, wall_us: u64) {
        self.push_wall_with_drift(wall_us, 1.0, true);
    }

    fn push_wall_with_drift(&mut self, wall_us: u64, drift_scale: f64, update_norm: bool) {
        let slot = self.wall_next;
        self.wall_ring[slot] = wall_us;
        self.wall_next = (slot + 1) % WALL_RING_CAPACITY;
        if self.wall_len < WALL_RING_CAPACITY {
            self.wall_len += 1;
        }
        // Election can price a rung several times before another wall sample arrives.
        let mut sorted = self.wall_ring;
        sorted[..self.wall_len].sort_unstable();
        self.wall_median = sorted[self.wall_len / 2];

        let scale = if drift_scale.is_finite() && drift_scale > 0.0 {
            drift_scale
        } else {
            1.0
        };
        let norm_val = if update_norm || self.norm_median <= 0.0 {
            (wall_us as f64 / scale).max(1.0)
        } else {
            self.norm_median
        };
        self.norm_ring[slot] = norm_val;
        let mut norm_sorted = self.norm_ring;
        norm_sorted[..self.wall_len].sort_unstable_by(f64::total_cmp);
        self.norm_median = norm_sorted[self.wall_len / 2];

        self.steady_samples = self.steady_samples.saturating_add(1);
    }

    /// Re-anchor the wall-time ring on an unbiased periodic refresh probe
    /// using an 80/20 fresh/prior blend so a stale warm-up host stall recovers
    /// in a single refresh instead of waiting for three refreshes to overturn
    /// a 5-sample median.
    fn refresh_wall_with_drift(&mut self, wall_us: u64, drift_scale: f64) {
        let blended = if let Some(prev) = self.median_wall_us() {
            (u128::from(prev) + 4u128 * u128::from(wall_us) + 2) / 5
        } else {
            u128::from(wall_us)
        } as u64;
        let anchored = blended.max(1);
        self.wall_ring[0] = anchored;
        self.wall_len = 1;
        self.wall_next = 1 % WALL_RING_CAPACITY;
        self.wall_median = anchored;

        let scale = if drift_scale.is_finite() && drift_scale > 0.0 {
            drift_scale
        } else {
            1.0
        };
        let fresh_norm = (wall_us as f64 / scale).max(1.0);
        let blended_norm = if self.norm_median > 0.0 {
            ((self.norm_median + 4.0 * fresh_norm) / 5.0).max(1.0)
        } else {
            fresh_norm
        };
        self.norm_ring[0] = blended_norm;
        self.norm_median = blended_norm;
        self.steady_samples = self.steady_samples.saturating_add(1);
    }

    fn median_wall_us(&self) -> Option<u64> {
        (self.wall_len != 0).then_some(self.wall_median)
    }

    fn norm_median_us(&self) -> Option<f64> {
        (self.wall_len != 0 && self.norm_median > 0.0).then_some(self.norm_median)
    }

    fn realized_rate(&self) -> Option<f64> {
        (self.rate_micros > 1.0).then(|| self.rate_tokens / self.rate_micros)
    }

    fn observe_yield_with_decay(&mut self, actual: f64, predicted: f64, decay: f64) {
        if predicted <= 1.0 || actual <= 0.0 || !predicted.is_finite() {
            return;
        }
        let clamped_actual = actual.clamp(predicted * YIELD_CAL_MIN, predicted * YIELD_CAL_MAX);
        self.yield_actual_tokens = self.yield_actual_tokens * decay + clamped_actual;
        self.yield_predicted_tokens = self.yield_predicted_tokens * decay + predicted;
    }

    fn yield_scale(&self) -> f64 {
        if self.yield_predicted_tokens <= 0.0 {
            return 1.0;
        }
        let num = self.yield_actual_tokens + YIELD_CAL_PRIOR_TOKENS;
        let den = self.yield_predicted_tokens + YIELD_CAL_PRIOR_TOKENS;
        (num / den).clamp(YIELD_CAL_MIN, YIELD_CAL_MAX)
    }

    fn effective_backoff_shift(&self, reference_rate: f64) -> u8 {
        if self.refresh_backoff_shift == 0 || reference_rate <= 0.0 {
            return 0;
        }
        if self
            .realized_rate()
            .is_some_and(|r| r < DOMINATED_RUNG_RATE_RATIO * reference_rate)
        {
            self.refresh_backoff_shift.min(MAX_REFRESH_BACKOFF_SHIFT)
        } else {
            0
        }
    }

    fn needs_probe(&self) -> bool {
        self.steady_samples < SPLIT_COST_PROBE_SAMPLES as u64
            && self.total_attempts < MAX_PROBE_ATTEMPTS
    }
}

#[derive(Clone, Copy, Debug)]
struct WorldRate {
    tokens: f64,
    micros: f64,
}

impl WorldRate {
    fn observe(&mut self, emitted: usize, wall_us: u64) {
        self.tokens = self.tokens * RATE_DECAY + emitted as f64;
        self.micros = self.micros * RATE_DECAY + wall_us.max(1) as f64;
    }

    fn rate(self) -> f64 {
        if self.micros > 1.0 {
            (self.tokens / self.micros).max(1e-6)
        } else {
            0.0005
        }
    }
}

#[derive(Clone, Debug)]
struct PendingStepOutcome {
    batch: usize,
    packed: usize,
    reported_mask: u64,
    count: usize,
    fleet_lanes: usize,
    fleet_emitted: usize,
    max_wall_us: u64,
    all_steady: bool,
}

#[derive(Clone, Debug)]
struct BucketState {
    batch: usize,
    load_bucket: usize,
    /// Per-`packed` rung timing stats, kept sorted strictly ascending by `packed`.
    rungs: Vec<(usize, RungTiming)>,
    rate: Option<WorldRate>,
    steps_since_refresh: u64,
    /// Shared live multiplicative latency drift factor (`1.0` on stationary
    /// workloads; scales every rung's normalized reference latency uniformly
    /// as batch KV context grows or shrinks, preventing stale wider rungs from
    /// inverting below the active rung).
    drift_scale: f64,
    drift_ring: [f64; DRIFT_RING_CAPACITY],
    drift_next: usize,
    /// `(packed, raw_expected_emitted)` from the most recent `elect()` in this
    /// bucket, consumed only when the immediately matching `packed` outcome
    /// commits (prevents stale cross-step pairing if a step aborts or skips).
    last_elected_prediction: Option<(usize, f64)>,
    /// Steady-state multi-rung verifier stability state for pre-Phase-1
    /// zero-midpoint chaining / midpoint-barrier elision.
    chain: SplitChainState,
}

impl BucketState {
    fn new(batch: usize, load_bucket: usize) -> Self {
        Self {
            batch,
            load_bucket,
            rungs: Vec::new(),
            rate: None,
            steps_since_refresh: 0,
            drift_scale: 1.0,
            drift_ring: [1.0; DRIFT_RING_CAPACITY],
            drift_next: 0,
            last_elected_prediction: None,
            chain: SplitChainState::default(),
        }
    }

    fn observe_drift(&mut self, ratio: f64) {
        if !ratio.is_finite() || ratio <= 0.0 {
            return;
        }
        let clamped = ratio.clamp(DRIFT_SCALE_MIN, DRIFT_SCALE_MAX);
        self.drift_ring[self.drift_next] = clamped;
        self.drift_next = (self.drift_next + 1) % DRIFT_RING_CAPACITY;
        let mut sorted = self.drift_ring;
        sorted.sort_unstable_by(f64::total_cmp);
        self.drift_scale = sorted[DRIFT_RING_CAPACITY / 2].clamp(DRIFT_SCALE_MIN, DRIFT_SCALE_MAX);
    }
    #[inline]
    fn rung_index(&self, packed: usize) -> Option<usize> {
        for (idx, &(p, _)) in self.rungs.iter().enumerate() {
            if p == packed {
                return Some(idx);
            }
            if p > packed {
                return None;
            }
        }
        None
    }

    fn rung_or_insert_mut(&mut self, packed: usize) -> &mut RungTiming {
        for idx in 0..self.rungs.len() {
            let p = self.rungs[idx].0;
            if p == packed {
                return &mut self.rungs[idx].1;
            }
            if p > packed {
                self.rungs.insert(idx, (packed, RungTiming::default()));
                return &mut self.rungs[idx].1;
            }
        }
        self.rungs.push((packed, RungTiming::default()));
        &mut self.rungs.last_mut().expect("just pushed").1
    }

    fn best_rung_rate(&self) -> f64 {
        let mut best = 0.0f64;
        for (_, stats) in &self.rungs {
            if stats.steady_samples >= SPLIT_COST_PROBE_SAMPLES as u64 {
                if let Some(rate) = stats.realized_rate() {
                    if rate > best {
                        best = rate;
                    }
                }
            }
        }
        best
    }

    fn estimated_total_us_fallback(&self, packed: usize) -> f64 {
        // Fallback linear interpolation across measured rungs for `(batch, load_bucket)`,
        // projected through the bucket's live multiplicative context-drift scale.
        let mut count = 0usize;
        let mut sum_x = 0.0f64;
        let mut sum_y = 0.0f64;
        let mut last = (0usize, 0.0f64);
        for &(p, ref stats) in &self.rungs {
            if let Some(norm) = stats.norm_median_us() {
                let est = (norm * self.drift_scale).max(1.0);
                count += 1;
                sum_x += p as f64;
                sum_y += est;
                last = (p, est);
            }
        }
        if count >= 2 {
            let mx = sum_x / count as f64;
            let my = sum_y / count as f64;
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for &(p, ref stats) in &self.rungs {
                if let Some(norm) = stats.norm_median_us() {
                    let est = (norm * self.drift_scale).max(1.0);
                    let dx = p as f64 - mx;
                    num += dx * (est - my);
                    den += dx * dx;
                }
            }
            if den > 1e-9 {
                let slope = (num / den).max(1.0);
                let intercept = my - slope * mx;
                return (intercept + slope * packed as f64).max(100.0);
            }
        }
        if count == 1 && last.0 > 0 {
            let scale = 0.6 + 0.4 * (packed as f64 / last.0 as f64);
            return (last.1 * scale).max(100.0);
        }
        12_000.0 + 300.0 * packed as f64
    }

    #[inline]
    fn estimated_total_us_at(&self, pos: usize, packed: usize) -> f64 {
        if pos != usize::MAX {
            if let Some(norm) = self.rungs[pos].1.norm_median_us() {
                return (norm * self.drift_scale).max(1.0);
            }
        }
        self.estimated_total_us_fallback(packed)
    }

    /// Returns `true` when post-wave retrospective causal bids from a chained
    /// wave show a calibrated wider rung now strictly beating `current_packed`
    /// under the exact Dinkelbach stopping rule (with a small hysteresis margin
    /// to avoid boundary churn on steady waves).
    ///
    /// Strictly `\mathcal{F}_{t-1}`-causal: uses only wave `t - 1`'s completed
    /// bids and outcomes to decide whether wave `t` re-enters midpoint election.
    #[allow(clippy::too_many_arguments)]
    fn calibrated_dinkelbach_prefers_wider_iter<'a, I>(
        &self,
        packeds: &[usize],
        max_packed: usize,
        current_packed: usize,
        bids: I,
        fleet_lanes: usize,
        max_rank_lanes: usize,
        max_rank_ceiling: usize,
        min_packed: usize,
    ) -> bool
    where
        I: Iterator<Item = &'a DpEpSplitMidpointBid> + Clone,
    {
        if fleet_lanes == 0 || max_rank_lanes == 0 || current_packed >= max_rank_ceiling {
            return false;
        }
        for b in bids.clone() {
            if !b.eligible {
                return false;
            }
            if b.submitted_lanes > 0 && b.rung_count != packeds.len() {
                return false;
            }
        }
        let (kept, kept_len) = prune_dp_ep_split_rungs(
            packeds,
            max_rank_lanes,
            min_packed,
            max_rank_ceiling,
            max_packed,
        );
        let Some(k) = (0..kept_len).find(|&i| packeds[kept[i]] == current_packed) else {
            return false;
        };
        if k + 1 >= kept_len {
            return false;
        }
        let Some(pos_u) = self.rung_index(current_packed) else {
            return false;
        };
        if self.rungs[pos_u].1.needs_probe() {
            return false;
        }
        let u = kept[k];
        let t_u = self.estimated_total_us_at(pos_u, current_packed);
        let yield_u = self.rungs[pos_u].1.yield_scale();
        let exp_u: f64 = bids
            .clone()
            .filter(|b| b.submitted_lanes > 0)
            .map(|b| b.expected_at[u])
            .sum();
        let bias_u = exp_u * (yield_u - 1.0);
        let lambda = self.lambda_for(fleet_lanes);
        let mut running_max_t = t_u;
        for &v in &kept[(k + 1)..kept_len] {
            let p_v = packeds[v];
            let Some(pos_v) = self.rung_index(p_v) else {
                continue;
            };
            if self.rungs[pos_v].1.needs_probe() {
                continue;
            }
            let t_v = self.estimated_total_us_at(pos_v, p_v).max(running_max_t);
            running_max_t = t_v;
            let yield_v = self.rungs[pos_v].1.yield_scale();
            let p_idx = pair_index(u, v);
            let raw_delta: f64 = bids
                .clone()
                .filter(|b| b.submitted_lanes > 0)
                .map(|b| b.delta_e[p_idx])
                .sum();
            if !(raw_delta > 0.0 && raw_delta.is_finite()) {
                continue;
            }
            let bias_v = (exp_u + raw_delta) * (yield_v - 1.0);
            let delta_e = (raw_delta + (bias_v - bias_u)).max(0.0);
            let dt = t_v - t_u;
            let threshold = if dt > 0.0 { lambda * dt * 1.05 } else { 0.0 };
            if delta_e > threshold {
                return true;
            }
        }
        false
    }

    #[inline]
    fn lambda_for(&self, fleet_lanes: usize) -> f64 {
        if let Some(rate) = self.rate {
            return rate.rate();
        }
        let approx_tok = (fleet_lanes.max(1) as f64) * 3.5;
        let approx_us = 12_000.0 + 1_500.0 * (fleet_lanes.max(1) as f64);
        approx_tok / approx_us
    }
}

/// World-shared timing and causal Dinkelbach midpoint controller for lockstep
/// DP-EP split verification.
#[derive(Clone, Debug)]
pub(crate) struct DpEpSplitWorldController {
    world: usize,
    /// Per-`(batch, load_bucket)` state sorted ascending by `(batch, load_bucket)`.
    buckets: Vec<BucketState>,
    /// Cached index of the last accessed bucket for O(1) steady-state lookup.
    last_bucket: usize,
    /// Bounded in-flight step accumulators (at most ~3 recent steps).
    pending_outcomes: Vec<(u64, PendingStepOutcome)>,
    /// Per-rank retrospective causal bids from the immediately preceding
    /// pre-Phase-1 chained/bypassed DP-EP split wave.
    chained_bids: Vec<Option<DpEpSplitMidpointBid>>,
    /// `(batch, load_bucket)` of an in-flight chained/bypassed split wave.
    in_flight_chain_bucket: Option<(usize, usize)>,
    /// Optional shared lock-free snapshot published for [`DpEpSplitMidpointState`].
    chain_snapshot: Option<Arc<AtomicChainSnapshot>>,
    /// Optional cache-line-padded per-rank lock-free outcome staging slots owned
    /// by [`DpEpSplitMidpointState`] and drained before any controller read/mutation.
    staged_outcomes: Option<Arc<[PendingOutcomeSlot]>>,
    /// Optional cache-line-padded per-rank retrospective chained-bid staging slots
    /// owned by [`DpEpSplitMidpointState`] and drained before staged outcomes so
    /// `commit_fleet_outcome` observes all per-rank chained bids on bypassed waves.
    staged_chained_bids: Option<Arc<[PaddedChainedBidSlot]>>,
    chained_waves: u64,
    disagreement_fallbacks: u64,
}

impl DpEpSplitWorldController {
    #[must_use]
    pub(crate) fn new(world: usize) -> Self {
        Self::with_snapshot_and_staged(world, None, None, None)
    }

    fn with_snapshot_and_staged(
        world: usize,
        chain_snapshot: Option<Arc<AtomicChainSnapshot>>,
        staged_outcomes: Option<Arc<[PendingOutcomeSlot]>>,
        staged_chained_bids: Option<Arc<[PaddedChainedBidSlot]>>,
    ) -> Self {
        let world = world.max(1);
        Self {
            world,
            buckets: Vec::new(),
            last_bucket: 0,
            pending_outcomes: Vec::new(),
            chained_bids: vec![None; world],
            in_flight_chain_bucket: None,
            chain_snapshot,
            staged_outcomes,
            staged_chained_bids,
            chained_waves: 0,
            disagreement_fallbacks: 0,
        }
    }

    /// Drain all per-rank staged retrospective chained bids into `self.chained_bids`.
    fn drain_staged_chained_bids(&mut self) {
        let Some(slots) = self.staged_chained_bids.as_ref().map(Arc::clone) else {
            return;
        };
        for (rank, slot) in slots.iter().enumerate() {
            if let Some(bid) = slot.take_locked() {
                self.record_chained_bid(rank, bid);
            }
        }
    }

    /// Drain all per-rank lock-free staged [`DpEpSplitRankOutcome`] slots into
    /// this controller in rank order.
    fn drain_staged_outcomes(&mut self) {
        let Some(slots) = self.staged_outcomes.as_ref().map(Arc::clone) else {
            return;
        };
        for (rank, slot) in slots.iter().enumerate() {
            if let Some(outcome) = slot.take_locked() {
                self.record_outcome(rank, outcome);
            }
        }
    }

    /// Drain staged per-rank retrospective chained bids FIRST, then staged
    /// post-verify outcomes so `commit_fleet_outcome` always sees all active
    /// ranks' chained bids when recovering `\mathcal{F}_P`-measurable
    /// predictions on pre-Phase-1 chained waves.
    fn drain_staged_inputs(&mut self) {
        self.drain_staged_chained_bids();
        self.drain_staged_outcomes();
    }

    #[inline]
    fn bucket_index(&self, batch: usize, load_bucket: usize) -> Option<usize> {
        if let Some(b) = self.buckets.get(self.last_bucket) {
            if b.batch == batch && b.load_bucket == load_bucket {
                return Some(self.last_bucket);
            }
        }
        self.buckets
            .binary_search_by_key(&(batch, load_bucket), |b| (b.batch, b.load_bucket))
            .ok()
    }

    #[inline]
    fn bucket_index_or_insert(&mut self, batch: usize, load_bucket: usize) -> usize {
        if let Some(b) = self.buckets.get(self.last_bucket) {
            if b.batch == batch && b.load_bucket == load_bucket {
                return self.last_bucket;
            }
        }
        let idx = match self
            .buckets
            .binary_search_by_key(&(batch, load_bucket), |b| (b.batch, b.load_bucket))
        {
            Ok(idx) => idx,
            Err(idx) => {
                self.buckets
                    .insert(idx, BucketState::new(batch, load_bucket));
                idx
            }
        };
        self.last_bucket = idx;
        idx
    }

    /// Record one rank's completed Phase-1 + Phase-2 split round outcome.
    /// Once all `W` ranks report the same `world_step`, commits the complete
    /// fleet observation (`max_r(wall_us)`, `sum_r(emitted_tokens)`, `all_steady`).
    pub(crate) fn record_outcome(&mut self, rank: usize, outcome: DpEpSplitRankOutcome) {
        if rank >= self.world || outcome.batch == 0 || outcome.packed == 0 {
            return;
        }
        // Keep the pending buffer bounded if an earlier step aborted mid-flight.
        let floor = outcome.world_step.saturating_sub(2);
        self.pending_outcomes.retain(|&(step, _)| step >= floor);

        let bit = if rank < 64 { 1u64 << rank } else { 0 };
        let pos = match self
            .pending_outcomes
            .iter()
            .position(|&(step, _)| step == outcome.world_step)
        {
            Some(pos) => pos,
            None => {
                self.pending_outcomes.push((
                    outcome.world_step,
                    PendingStepOutcome {
                        batch: outcome.batch,
                        packed: outcome.packed,
                        reported_mask: 0,
                        count: 0,
                        fleet_lanes: 0,
                        fleet_emitted: 0,
                        max_wall_us: 0,
                        all_steady: true,
                    },
                ));
                self.pending_outcomes.len() - 1
            }
        };
        let entry = &mut self.pending_outcomes[pos].1;
        if entry.batch != outcome.batch || entry.packed != outcome.packed {
            return;
        }
        if bit != 0 && (entry.reported_mask & bit) != 0 {
            return;
        }
        entry.reported_mask |= bit;
        entry.count += 1;
        entry.fleet_lanes = entry.fleet_lanes.saturating_add(outcome.submitted_lanes);
        entry.fleet_emitted = entry.fleet_emitted.saturating_add(outcome.emitted_tokens);
        entry.max_wall_us = entry.max_wall_us.max(outcome.wall_us);
        entry.all_steady &= outcome.steady;

        if entry.count == self.world {
            let (_, done) = self.pending_outcomes.swap_remove(pos);
            self.commit_fleet_outcome(done);
        }
    }

    fn commit_fleet_outcome(&mut self, done: PendingStepOutcome) {
        let lb = spec_load_bucket(done.fleet_lanes, done.batch, self.world);
        if lb == 0 || done.batch == 0 || done.packed == 0 {
            return;
        }
        let b_idx = self.bucket_index_or_insert(done.batch, lb);
        let in_flight_match = self.in_flight_chain_bucket == Some((done.batch, lb));
        let chained_bids = &self.chained_bids;
        let world = self.world;
        let bucket = &mut self.buckets[b_idx];
        let pred_emitted = bucket
            .last_elected_prediction
            .take()
            .filter(|&(p, _)| p == done.packed)
            .map(|(_, pred)| pred)
            .or_else(|| {
                // On pre-Phase-1 chained waves, `elect()` was bypassed, so
                // `last_elected_prediction` is `None`; recover the exact
                // `\mathcal{F}_{P}`-measurable fleet prediction from the
                // retrospective causal bids already recorded by every active
                // rank before `record_outcome`.
                if !in_flight_match {
                    return None;
                }
                let (in_packed, expected_mask, _) = bucket.chain.in_flight?;
                if in_packed != done.packed {
                    return None;
                }
                let (_, rung_count, packeds, _) = bucket.chain.settled?;
                let k = packeds[..rung_count]
                    .iter()
                    .position(|&p| p == done.packed)?;
                let mut sum = 0.0f64;
                for rank in 0..world {
                    let expect_active = rank < 64 && (expected_mask & (1u64 << rank)) != 0;
                    if let Some(bid) = chained_bids.get(rank).and_then(Option::as_ref) {
                        if !bid.eligible || bid.rung_count != rung_count {
                            return None;
                        }
                        sum += bid.expected_at[k];
                    } else if expect_active {
                        return None;
                    }
                }
                (sum > 0.0).then_some(sum)
            });
        let was_refresh_probe;
        let check_backoff;
        {
            let prev_drift_scale = bucket.drift_scale;
            let (was_refresh, rung_calibrated, prev_norm) = {
                let stats = bucket.rung_or_insert_mut(done.packed);
                stats.total_attempts = stats.total_attempts.saturating_add(1);
                let wr = stats.pending_refresh_probe;
                stats.pending_refresh_probe = false;
                (
                    wr,
                    stats.steady_samples >= SPLIT_COST_PROBE_SAMPLES as u64,
                    stats.norm_median_us(),
                )
            };
            was_refresh_probe = was_refresh;

            if done.all_steady && done.max_wall_us > 0 {
                if was_refresh_probe {
                    // Refresh probes re-anchor a stale/recovering rung inside the
                    // active bucket's reference frame without perturbing `drift_scale`.
                    let stats = bucket.rung_or_insert_mut(done.packed);
                    stats.refresh_wall_with_drift(done.max_wall_us, prev_drift_scale);
                    stats.rate_tokens = done.fleet_emitted as f64;
                    stats.rate_micros = done.max_wall_us as f64;
                    if let Some(pred) = pred_emitted {
                        stats.observe_yield_with_decay(
                            done.fleet_emitted as f64,
                            pred,
                            REFRESH_YIELD_CAL_DECAY,
                        );
                    }
                    check_backoff = stats.steady_samples > SPLIT_COST_PROBE_SAMPLES as u64;
                } else {
                    let mut update_norm = true;
                    if rung_calibrated {
                        if let Some(norm) = prev_norm {
                            let raw_ratio = (done.max_wall_us as f64 / norm)
                                .clamp(DRIFT_SCALE_MIN, DRIFT_SCALE_MAX);
                            bucket.observe_drift(raw_ratio);
                            // Wait for `drift_ring` confirmation before mutating
                            // `norm_ring` on a large sudden jump so neither 1-round
                            // host jitter nor round-1 context steps leak into the
                            // rung's normalized reference latency.
                            if (raw_ratio - bucket.drift_scale).abs()
                                > DRIFT_CONFIRM_REL_TOL * bucket.drift_scale
                            {
                                update_norm = false;
                            }
                        }
                    }
                    let drift_now = bucket.drift_scale;
                    let stats = bucket.rung_or_insert_mut(done.packed);
                    stats.push_wall_with_drift(done.max_wall_us, drift_now, update_norm);
                    stats.rate_tokens = stats.rate_tokens * 0.5 + done.fleet_emitted as f64;
                    stats.rate_micros = stats.rate_micros * 0.5 + done.max_wall_us as f64;
                    if let Some(pred) = pred_emitted {
                        stats.observe_yield_with_decay(
                            done.fleet_emitted as f64,
                            pred,
                            YIELD_CAL_DECAY,
                        );
                    }
                    check_backoff = stats.steady_samples > SPLIT_COST_PROBE_SAMPLES as u64
                        && stats.refresh_backoff_shift > 0;
                }
            } else {
                check_backoff = false;
            }
        }
        if done.all_steady && done.max_wall_us > 0 {
            // A completed steady round with no new request-accounted IDs
            // still spent its full wall interval.
            bucket
                .rate
                .get_or_insert(WorldRate {
                    tokens: done.fleet_emitted as f64 * 4.0,
                    micros: done.max_wall_us as f64 * 4.0,
                })
                .observe(done.fleet_emitted, done.max_wall_us);
        }
        if check_backoff {
            let best_rate = bucket.best_rung_rate();
            if let Some(pos) = bucket.rung_index(done.packed) {
                let stats = &mut bucket.rungs[pos].1;
                let dominated = best_rate > 0.0
                    && stats
                        .realized_rate()
                        .is_some_and(|r| r < DOMINATED_RUNG_RATE_RATIO * best_rate);
                if !dominated {
                    stats.refresh_backoff_shift = 0;
                } else if was_refresh_probe {
                    stats.refresh_backoff_shift = stats
                        .refresh_backoff_shift
                        .saturating_add(1)
                        .min(MAX_REFRESH_BACKOFF_SHIFT);
                }
            }
        }
    }

    /// Elect the lockstep Phase-2 verifier capacity `P_t` across all `W` ranks
    /// using an exact joint-filtration causal Dinkelbach stopping rule.
    pub(crate) fn elect(
        &mut self,
        bids: &[DpEpSplitMidpointBid],
        step_key: u64,
    ) -> DpEpSplitVerifyDecision {
        let Some(first) = bids.first() else {
            return DpEpSplitVerifyDecision {
                packed: 1,
                expected_emitted: 0.0,
                estimated_us: 1.0,
                reason: SplitVerifyReason::WorldElected,
            };
        };
        let batch = first.batch;
        let max_packed = first.max_packed;
        let fallback = || DpEpSplitVerifyDecision {
            packed: max_packed,
            expected_emitted: 0.0,
            estimated_us: 1.0,
            reason: SplitVerifyReason::WorldElected,
        };

        if batch == 0 || max_packed == 0 {
            return fallback();
        }
        // Any prior in-flight chained wave has finished by the time all ranks
        // enter a midpoint-synced wave.
        self.clear_in_flight_chain();

        // Single pass over `bids`: attest eligibility/shape, collect active bid
        // indices, and extract the canonical shared rung list across active ranks.
        let mut shared_rungs: Option<(usize, [usize; MAX_DP_EP_SPLIT_RUNGS])> = None;
        let mut fleet_lanes = 0usize;
        let mut max_rank_lanes = 0usize;
        let mut max_rank_ceiling = 0usize;
        let mut min_packed = 0usize;
        let mut active_mask = 0u64;
        let mut active_indices = [0usize; 8];
        let mut active_count = 0usize;
        let inline_active = bids.len() <= active_indices.len();
        for (idx, b) in bids.iter().enumerate() {
            if !b.eligible || b.batch != batch || b.max_packed != max_packed {
                return fallback();
            }
            if b.submitted_lanes == 0 {
                continue;
            }
            if idx < 64 {
                active_mask |= 1u64 << idx;
            }
            if inline_active {
                active_indices[active_count] = idx;
                active_count += 1;
            }
            fleet_lanes = fleet_lanes.saturating_add(b.submitted_lanes);
            max_rank_lanes = max_rank_lanes.max(b.submitted_lanes);
            max_rank_ceiling = max_rank_ceiling.max(b.total_ceiling);
            min_packed = min_packed.max(b.first_draft_floor);
            if b.rung_count == 0 || b.rung_count > MAX_DP_EP_SPLIT_RUNGS {
                return fallback();
            }
            match shared_rungs {
                None => shared_rungs = Some((b.rung_count, b.packeds)),
                Some((n, p)) if n == b.rung_count && p[..n] == b.packeds[..n] => {}
                Some(_) => return fallback(),
            }
        }
        let Some((rung_count, packeds)) = shared_rungs else {
            return fallback();
        };
        if fleet_lanes == 0 || max_rank_lanes == 0 {
            return fallback();
        }
        let load_bucket = spec_load_bucket(fleet_lanes, batch, bids.len());
        if load_bucket == 0 {
            return fallback();
        }

        // Each rank needs pending rows and one first draft per lane that can
        // legally draft. Take the max of these rank-local sums: the busiest
        // rank need not have the most drafting lanes. Both floor and ceiling
        // depend only on host limits known before Phase 1, never confidence.
        let (kept, kept_len) = prune_dp_ep_split_rungs(
            &packeds[..rung_count],
            max_rank_lanes,
            min_packed,
            max_rank_ceiling,
            max_packed,
        );
        if kept_len == 0 {
            return fallback();
        }

        let fleet_expected = |u: usize| -> f64 {
            if inline_active {
                let mut sum = 0.0f64;
                for &idx in &active_indices[..active_count] {
                    sum += bids[idx].expected_at[u];
                }
                sum
            } else {
                bids.iter()
                    .filter(|b| b.submitted_lanes > 0)
                    .map(|b| b.expected_at[u])
                    .sum()
            }
        };
        let fleet_delta = |u: usize, v: usize| -> f64 {
            let p_idx = pair_index(u, v);
            if inline_active {
                let mut sum = 0.0f64;
                for &idx in &active_indices[..active_count] {
                    sum += bids[idx].delta_e[p_idx];
                }
                sum
            } else {
                bids.iter()
                    .filter(|b| b.submitted_lanes > 0)
                    .map(|b| b.delta_e[p_idx])
                    .sum()
            }
        };

        let b_idx = self.bucket_index_or_insert(batch, load_bucket);
        let bucket = &mut self.buckets[b_idx];

        // Single ascending merge scan matching `packeds[kept[0..kept_len]]`
        // against `bucket.rungs` (both strictly ascending in `packed`).
        let mut rung_pos = [usize::MAX; MAX_DP_EP_SPLIT_RUNGS];
        let mut ri = 0usize;
        let rungs_len = bucket.rungs.len();
        for k in 0..kept_len {
            let p = packeds[kept[k]];
            while ri < rungs_len && bucket.rungs[ri].0 < p {
                ri += 1;
            }
            if ri < rungs_len && bucket.rungs[ri].0 == p {
                rung_pos[k] = ri;
                ri += 1;
            }
        }

        let finish = |bucket: &mut BucketState,
                      k: usize,
                      reason: SplitVerifyReason,
                      periodic_refresh: bool| {
            let u = kept[k];
            let p = packeds[u];
            let pos = rung_pos[k];
            let est = bucket.estimated_total_us_at(pos, p);
            let raw_expected = fleet_expected(u);
            let entry = if pos != usize::MAX {
                &mut bucket.rungs[pos].1
            } else {
                bucket.rung_or_insert_mut(p)
            };
            entry.last_used_step = entry.last_used_step.max(step_key);
            entry.pending_refresh_probe = periodic_refresh;
            bucket.last_elected_prediction = Some((p, raw_expected));
            if reason == SplitVerifyReason::CostCalibration || periodic_refresh {
                bucket.chain.streak = 0;
                bucket.chain.chained_since_audit = 0;
                bucket.chain.pending_disagreement = false;
            }
            DpEpSplitVerifyDecision {
                packed: p,
                expected_emitted: raw_expected,
                estimated_us: est,
                reason,
            }
        };

        if kept_len == 1 {
            let u = kept[0];
            let reason = if packeds[u] < max_packed {
                SplitVerifyReason::CeilingCap
            } else {
                SplitVerifyReason::SingleCandidate
            };
            return finish(bucket, 0, reason, false);
        }

        // 1. Strictly causal cost calibration: measure widest eligible rung
        //    first (anchoring `lambda` immediately), then remaining unmeasured
        //    rungs from widest to narrowest. Zero dependence on round `t`'s drafts.
        for k in (0..kept_len).rev() {
            let pos = rung_pos[k];
            if pos == usize::MAX || bucket.rungs[pos].1.needs_probe() {
                return finish(bucket, k, SplitVerifyReason::CostCalibration, false);
            }
        }

        // 2. Strictly causal periodic refresh: every `REFRESH_INTERVAL_STEPS`
        //    steady steps, check the stalest rung BEFORE inspecting round `t`'s
        //    `delta_e`. Reset the counter on every 64-step tick so backed-off
        //    buckets never scan `rungs` on every `elect()`. Heavily dominated
        //    rungs (`rung_rate < 0.85 * best_rung_rate` confirmed by a periodic
        //    refresh) back off exponentially (`64 -> 128 -> 256` steps)
        //    using only `\mathcal{F}_{t-1}`-measurable completed outcomes,
        //    resetting immediately if `best_rung_rate` drops into range.
        bucket.steps_since_refresh = bucket.steps_since_refresh.saturating_add(1);
        if bucket.steps_since_refresh >= REFRESH_INTERVAL_STEPS {
            bucket.steps_since_refresh = 0;
            // Scope reference best rate to active `kept[..kept_len]` rungs so an
            // excluded rung's frozen rate never backs off currently eligible rungs.
            let mut best_rate = 0.0f64;
            for &pos in &rung_pos[..kept_len] {
                if pos != usize::MAX {
                    let st = &bucket.rungs[pos].1;
                    if st.steady_samples >= SPLIT_COST_PROBE_SAMPLES as u64 {
                        if let Some(rate) = st.realized_rate() {
                            if rate > best_rate {
                                best_rate = rate;
                            }
                        }
                    }
                }
            }
            let mut stalest_overall: Option<(usize, u64, usize, u8, u64)> = None;
            let mut stalest_due: Option<(usize, u64, usize)> = None;
            for k in 0..kept_len {
                let p = packeds[kept[k]];
                let pos = rung_pos[k];
                let (last, shift) = if pos != usize::MAX {
                    let st = &mut bucket.rungs[pos].1;
                    let eff = st.effective_backoff_shift(best_rate);
                    if eff == 0 && st.refresh_backoff_shift != 0 {
                        st.refresh_backoff_shift = 0;
                    }
                    (st.last_used_step, eff)
                } else {
                    (0, 0)
                };
                let age = step_key.saturating_sub(last);
                let interval = REFRESH_INTERVAL_STEPS << shift;
                if stalest_overall.is_none_or(|(_, bl, bp, _, _)| {
                    (last, std::cmp::Reverse(p)) < (bl, std::cmp::Reverse(bp))
                }) {
                    stalest_overall = Some((k, last, p, shift, age));
                }
                if age >= interval
                    && stalest_due.is_none_or(|(_, bl, bp)| {
                        (last, std::cmp::Reverse(p)) < (bl, std::cmp::Reverse(bp))
                    })
                {
                    stalest_due = Some((k, last, p));
                }
            }
            let probe_k = match stalest_overall {
                Some((k, _, _, 0, _)) => Some(k),
                Some((k, _, _, shift, age)) if age >= (REFRESH_INTERVAL_STEPS << shift) => Some(k),
                _ => stalest_due.map(|(k, _, _)| k),
            };
            if let Some(k) = probe_k {
                return finish(bucket, k, SplitVerifyReason::CostCalibration, true);
            }
        }

        // 3. Exact joint-filtration causal Dinkelbach stopping rule:
        //    at step `k` (`u = kept[k]`), upgrade `u -> kept[k + 1]` iff some
        //    higher rung `v = kept[m]` (`m > k`) satisfies
        //    `cal_DeltaE(u -> v) - lambda * (T(v) - T(u)) > 0`, where
        //    `cal_DeltaE` adjusts raw `fleet_delta(u, v)` using each rung's
        //    strictly `\mathcal{F}_{t-1}`-measurable `actual / predicted` yield
        //    ratio (`yield_scale == 1.0` when uncalibrated -> exact identity).
        let mut est_us = [0.0f64; MAX_DP_EP_SPLIT_RUNGS];
        let mut yield_scales = [1.0f64; MAX_DP_EP_SPLIT_RUNGS];
        for k in 0..kept_len {
            est_us[k] = bucket.estimated_total_us_at(rung_pos[k], packeds[kept[k]]);
            // Within one `(batch, load_bucket)` at fixed KV context, verifying
            // strictly more packed rows cannot run faster; clamping inversions
            // prevents residual calibration noise from assigning negative
            // marginal latency cost `t_v - t_u < 0` to wider rungs.
            if k > 0 && est_us[k] < est_us[k - 1] {
                est_us[k] = est_us[k - 1];
            }
            if rung_pos[k] != usize::MAX {
                yield_scales[k] = bucket.rungs[rung_pos[k]].1.yield_scale();
            }
        }
        let lambda = bucket.lambda_for(fleet_lanes);
        let mut chosen_k = 0usize;
        for k in 0..kept_len {
            chosen_k = k;
            if k + 1 >= kept_len {
                break;
            }
            let u = kept[k];
            let p_u = packeds[u];
            if p_u >= max_rank_ceiling {
                break;
            }
            let t_u = est_us[k];
            let exp_u = fleet_expected(u);
            let bias_u = exp_u * (yield_scales[k] - 1.0);
            let mut upgrade = false;
            for m in (k + 1)..kept_len {
                let v = kept[m];
                let t_v = est_us[m];
                let raw_delta = fleet_delta(u, v);
                if !(raw_delta > 0.0 && raw_delta.is_finite()) {
                    continue;
                }
                // Anchor `bias_v` strictly on the `\mathcal{F}_{P_u}`-measurable
                // forecast `exp_u + raw_delta` (never peeking at un-admitted
                // confidences inside `fleet_expected(v)`).
                let bias_v = (exp_u + raw_delta) * (yield_scales[m] - 1.0);
                let delta_e = (raw_delta + (bias_v - bias_u)).max(0.0);
                if delta_e - lambda * (t_v - t_u) > 0.0 {
                    upgrade = true;
                    break;
                }
            }
            if !upgrade {
                break;
            }
        }

        let chosen_u = kept[chosen_k];
        let chosen_p = packeds[chosen_u];
        let raw_expected = fleet_expected(chosen_u);
        let reason = if max_rank_ceiling <= chosen_p && chosen_k + 1 < kept_len {
            SplitVerifyReason::CeilingCap
        } else {
            SplitVerifyReason::Dinkelbach
        };
        let pos = rung_pos[chosen_k];
        let entry = if pos != usize::MAX {
            &mut bucket.rungs[pos].1
        } else {
            bucket.rung_or_insert_mut(chosen_p)
        };
        entry.last_used_step = entry.last_used_step.max(step_key);
        entry.pending_refresh_probe = false;
        bucket.last_elected_prediction = Some((chosen_p, raw_expected));
        // Update steady-state chaining stability on calibrated non-probe waves.
        if self.world <= 64 {
            let sig = (active_mask, rung_count, packeds, chosen_p);
            bucket.chain.pending_disagreement = false;
            bucket.chain.chained_since_audit = 0;
            bucket.chain.baseline = SplitChainBaseline::from_bids(bids);
            if bucket.chain.settled == Some(sig) {
                bucket.chain.streak = bucket.chain.streak.saturating_add(1);
            } else {
                bucket.chain.settled = Some(sig);
                bucket.chain.streak = 1;
            }
        }
        DpEpSplitVerifyDecision {
            packed: chosen_p,
            expected_emitted: raw_expected,
            estimated_us: est_us[chosen_k],
            reason,
        }
    }

    fn clear_in_flight_chain(&mut self) {
        if let Some((batch, lb)) = self.in_flight_chain_bucket.take() {
            if let Some(bi) = self.bucket_index(batch, lb) {
                self.buckets[bi].chain.in_flight = None;
            }
        }
        if let Some(snap) = &self.chain_snapshot {
            snap.clear();
        }
        for slot in &mut self.chained_bids {
            *slot = None;
        }
    }

    /// Record one rank's retrospective causal bid computed from the
    /// asynchronously downloaded `proposal_confidence` of a pre-Phase-1
    /// chained/bypassed DP-EP split wave.
    pub(crate) fn record_chained_bid(&mut self, rank: usize, bid: DpEpSplitMidpointBid) {
        if rank < self.chained_bids.len() {
            self.chained_bids[rank] = Some(bid);
        }
    }

    /// Audit and clear any completed in-flight chained DP-EP split wave from
    /// retrospective per-rank bids collected after Phase 2 (zero heap allocation).
    pub(crate) fn audit_in_flight_chain(&mut self) {
        let Some((prev_batch, prev_lb)) = self.in_flight_chain_bucket.take() else {
            return;
        };
        if let Some(snap) = &self.chain_snapshot {
            snap.clear();
        }
        if let Some(prev_bi) = self.bucket_index(prev_batch, prev_lb) {
            self.last_bucket = prev_bi;
            if let Some((prev_packed, expected_mask, prev_max_packed)) =
                self.buckets[prev_bi].chain.in_flight.take()
            {
                let mut all_present = true;
                for rank in 0..self.world {
                    let expect_active = rank < 64 && (expected_mask & (1u64 << rank)) != 0;
                    if expect_active && self.chained_bids[rank].is_none() {
                        all_present = false;
                        break;
                    }
                }
                let bids_iter = self.chained_bids[..self.world].iter().flatten();
                let supported = all_present
                    && self.buckets[prev_bi].chain.settled.is_some_and(
                        |(_, r_count, r_packeds, _)| {
                            retrospective_bids_support_packed_iter(
                                &r_packeds[..r_count],
                                prev_max_packed,
                                prev_packed,
                                bids_iter.clone(),
                                self.buckets[prev_bi].chain.baseline,
                            )
                            .is_some_and(
                                |(fleet_lanes, max_rank_lanes, max_rank_ceiling, min_packed)| {
                                    !self.buckets[prev_bi].calibrated_dinkelbach_prefers_wider_iter(
                                        &r_packeds[..r_count],
                                        prev_max_packed,
                                        prev_packed,
                                        bids_iter.clone(),
                                        fleet_lanes,
                                        max_rank_lanes,
                                        max_rank_ceiling,
                                        min_packed,
                                    )
                                },
                            )
                        },
                    );
                if !supported {
                    let ch = &mut self.buckets[prev_bi].chain;
                    ch.pending_disagreement = true;
                    ch.streak = 0;
                    ch.chained_since_audit = 0;
                    self.disagreement_fallbacks = self.disagreement_fallbacks.saturating_add(1);
                }
            }
        }
        for slot in &mut self.chained_bids {
            *slot = None;
        }
    }

    /// Return the canonical `(rung_count, max_packed, packeds)` ladder for an
    /// active in-flight pre-Phase-1 chained DP-EP split wave matching
    /// `(batch, packed)`, or `None` when this wave is not a multi-rung
    /// chained wave.
    pub(crate) fn in_flight_chain_rungs(
        &self,
        batch: usize,
        packed: usize,
    ) -> Option<(usize, usize, [usize; MAX_DP_EP_SPLIT_RUNGS])> {
        let (in_batch, in_lb) = self.in_flight_chain_bucket?;
        if in_batch != batch {
            return None;
        }
        let bi = self.bucket_index(in_batch, in_lb)?;
        let ch = &self.buckets[bi].chain;
        let (in_packed, _, max_packed) = ch.in_flight?;
        if in_packed != packed {
            return None;
        }
        let (_, rung_count, packeds, _) = ch.settled?;
        (rung_count > 1).then_some((rung_count, max_packed, packeds))
    }

    /// Integrate retrospective bids from the previous bypassed/chained wave
    /// (if any) and predict a settled `packed` verifier before Phase 1 when
    /// `streak >= SPLIT_CHAIN_WARMUP_STREAK`, all eligible rungs are calibrated,
    /// no periodic refresh is due, and `chained_since_audit < SPLIT_CHAIN_AUDIT_INTERVAL`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn predict_chained_packed(
        &mut self,
        batch: usize,
        fleet_lanes: usize,
        active_mask: u64,
        packeds_slice: &[usize],
        max_rank_lanes: usize,
        min_packed: usize,
        max_rank_ceiling: usize,
        max_packed: usize,
    ) -> Option<usize> {
        self.audit_in_flight_chain();

        if self.world > 64 || batch == 0 || fleet_lanes == 0 || packeds_slice.len() <= 1 {
            return None;
        }
        let load_bucket = spec_load_bucket(fleet_lanes, batch, self.world);
        if load_bucket == 0 {
            return None;
        }
        let bi = self.bucket_index(batch, load_bucket)?;
        self.last_bucket = bi;
        let (kept, kept_len) = prune_dp_ep_split_rungs(
            packeds_slice,
            max_rank_lanes,
            min_packed,
            max_rank_ceiling,
            max_packed,
        );
        if kept_len <= 1 {
            return None;
        }
        let bucket = &mut self.buckets[bi];
        if bucket.chain.pending_disagreement {
            bucket.chain.pending_disagreement = false;
            bucket.chain.streak = 0;
            bucket.chain.chained_since_audit = 0;
            return None;
        }
        let (settled_mask, settled_rung_count, settled_packeds, settled_packed) =
            bucket.chain.settled?;
        if settled_mask != active_mask
            || settled_rung_count != packeds_slice.len()
            || &settled_packeds[..settled_rung_count] != packeds_slice
            || bucket.chain.streak < SPLIT_CHAIN_WARMUP_STREAK
        {
            return None;
        }
        // Single ascending merge scan verifying the settled rung is kept and
        // no eligible rung still requires initial CostCalibration probes.
        let mut settled_kept = false;
        let mut ri = 0usize;
        let rungs_len = bucket.rungs.len();
        for &u in &kept[..kept_len] {
            let p = packeds_slice[u];
            if p == settled_packed {
                settled_kept = true;
            }
            while ri < rungs_len && bucket.rungs[ri].0 < p {
                ri += 1;
            }
            if ri >= rungs_len || bucket.rungs[ri].0 != p || bucket.rungs[ri].1.needs_probe() {
                return None;
            }
            ri += 1;
        }
        if !settled_kept {
            return None;
        }
        // Never skip a scheduled periodic CostCalibration refresh tick.
        if bucket.steps_since_refresh.saturating_add(1) >= REFRESH_INTERVAL_STEPS {
            return None;
        }
        if bucket.chain.chained_since_audit >= SPLIT_CHAIN_AUDIT_INTERVAL {
            bucket.chain.chained_since_audit = 0;
            return None;
        }
        bucket.chain.chained_since_audit = bucket.chain.chained_since_audit.saturating_add(1);
        bucket.steps_since_refresh = bucket.steps_since_refresh.saturating_add(1);
        bucket.chain.in_flight = Some((settled_packed, active_mask, max_packed));
        self.in_flight_chain_bucket = Some((batch, load_bucket));
        if let Some(snap) = &self.chain_snapshot {
            snap.publish(
                batch,
                settled_packed,
                settled_rung_count,
                max_packed,
                &settled_packeds,
            );
        }
        self.chained_waves = self.chained_waves.saturating_add(1);
        Some(settled_packed)
    }

    #[cfg(test)]
    pub(crate) fn chain_stats(&self) -> (u64, u64) {
        (self.chained_waves, self.disagreement_fallbacks)
    }

    #[cfg(test)]
    pub(crate) fn steady_samples(&self, batch: usize, packed: usize, load_bucket: usize) -> u64 {
        self.bucket_index(batch, load_bucket)
            .and_then(|bi| {
                let b = &self.buckets[bi];
                b.rung_index(packed).map(|ri| b.rungs[ri].1.steady_samples)
            })
            .unwrap_or(0)
    }

    #[cfg(test)]
    pub(crate) fn median_wall_us(
        &self,
        batch: usize,
        packed: usize,
        load_bucket: usize,
    ) -> Option<u64> {
        self.bucket_index(batch, load_bucket).and_then(|bi| {
            let b = &self.buckets[bi];
            b.rung_index(packed)
                .and_then(|ri| b.rungs[ri].1.median_wall_us())
        })
    }

    #[cfg(test)]
    fn rate_for(&self, batch: usize, load_bucket: usize) -> Option<WorldRate> {
        self.bucket_index(batch, load_bucket)
            .and_then(|bi| self.buckets[bi].rate)
    }

    #[cfg(test)]
    fn steps_since_refresh_for(&self, batch: usize, load_bucket: usize) -> Option<u64> {
        self.bucket_index(batch, load_bucket)
            .map(|bi| self.buckets[bi].steps_since_refresh)
    }

    #[cfg(test)]
    pub(crate) fn clear_refresh_counters(&mut self) {
        for b in &mut self.buckets {
            b.steps_since_refresh = 0;
        }
    }

    #[cfg(test)]
    fn rung_mut(
        &mut self,
        batch: usize,
        packed: usize,
        load_bucket: usize,
    ) -> Option<&mut RungTiming> {
        let bi = self.bucket_index(batch, load_bucket)?;
        let ri = self.buckets[bi].rung_index(packed)?;
        Some(&mut self.buckets[bi].rungs[ri].1)
    }
}

fn decide_dp_ep_split_verify(bids: &[DpEpSplitMidpointBid]) -> DpEpSplitVerifyDecision {
    let step_key = bids.iter().map(|b| b.step_key).max().unwrap_or(0);
    if let Some(lock) = bids.iter().find_map(|b| b.controller.as_ref()) {
        let mut ctrl = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ctrl.drain_staged_inputs();
        ctrl.elect(bids, step_key)
    } else {
        let max_packed = bids.first().map_or(1, |b| b.max_packed);
        DpEpSplitVerifyDecision {
            packed: max_packed,
            expected_emitted: 0.0,
            estimated_us: 1.0,
            reason: SplitVerifyReason::WorldElected,
        }
    }
}

/// Lockstep midpoint board, per-rank keys, last-agreed shape slots, and
/// world-shared causal controller owned by [`crate::rank_group::RankWorld`].
pub(crate) struct DpEpSplitMidpointState {
    board: Arc<PlanBoard<DpEpSplitMidpointBid, DpEpSplitVerifyDecision>>,
    keys: Vec<PaddedAtomicU64>,
    last_agreed: Vec<PaddedAtomicU64>,
    staged_outcomes: Arc<[PendingOutcomeSlot]>,
    staged_chained_bids: Arc<[PaddedChainedBidSlot]>,
    chain_snapshot: Arc<AtomicChainSnapshot>,
    controller: Arc<Mutex<DpEpSplitWorldController>>,
}

impl std::fmt::Debug for DpEpSplitMidpointState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DpEpSplitMidpointState")
            .field("world", &self.keys.len())
            .finish()
    }
}

impl DpEpSplitMidpointState {
    pub(crate) fn new(degree: usize, timeout: Duration, progress: Arc<ProgressClock>) -> Self {
        let chain_snapshot = Arc::new(AtomicChainSnapshot::new());
        let slot_count = degree.max(1);
        let staged_outcomes: Arc<[PendingOutcomeSlot]> = (0..slot_count)
            .map(|_| PendingOutcomeSlot::new())
            .collect::<Vec<_>>()
            .into();
        let staged_chained_bids: Arc<[PaddedChainedBidSlot]> = (0..slot_count)
            .map(|_| PaddedChainedBidSlot::new())
            .collect::<Vec<_>>()
            .into();
        Self {
            board: PlanBoard::with_progress(
                degree,
                timeout,
                decide_dp_ep_split_verify,
                Some(progress),
            ),
            keys: (0..degree)
                .map(|_| PaddedAtomicU64(AtomicU64::new(0)))
                .collect(),
            last_agreed: (0..degree)
                .map(|_| PaddedAtomicU64(AtomicU64::new(0)))
                .collect(),
            controller: Arc::new(Mutex::new(
                DpEpSplitWorldController::with_snapshot_and_staged(
                    degree,
                    Some(Arc::clone(&chain_snapshot)),
                    Some(Arc::clone(&staged_outcomes)),
                    Some(Arc::clone(&staged_chained_bids)),
                ),
            )),
            staged_outcomes,
            staged_chained_bids,
            chain_snapshot,
        }
    }

    pub(crate) fn abort(&self, rank: usize, reason: &str) {
        let mut ctrl = self
            .controller
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ctrl.drain_staged_inputs();
        ctrl.clear_in_flight_chain();
        for bucket in &mut ctrl.buckets {
            bucket.last_elected_prediction = None;
            bucket.chain = SplitChainState::default();
        }
        drop(ctrl);
        self.board.abort(format!("rank {rank}: {reason}"));
    }

    /// Synchronize all `W` DP-EP ranks at the split midpoint and return the
    /// identical world-agreed Phase-2 verifier capacity `P_t`.
    pub(crate) fn agree(
        &self,
        rank: usize,
        mut bid: DpEpSplitMidpointBid,
    ) -> anyhow::Result<DpEpSplitVerifyDecision> {
        let Some(counter) = self.keys.get(rank) else {
            anyhow::bail!(
                "rank {rank} is outside the {}-rank DP-EP split midpoint world",
                self.keys.len()
            );
        };
        let key = counter.0.fetch_add(1, Ordering::Relaxed) + 1;
        let batch = bid.batch;
        bid.step_key = key;
        if rank == 0 {
            bid.controller = Some(Arc::clone(&self.controller));
        }
        let decision = *self.board.report(rank, key, bid)?;
        if let Some(slot) = self.last_agreed.get(rank) {
            slot.0
                .store(pack_shape(batch, decision.packed), Ordering::Relaxed);
        }
        Ok(decision)
    }

    /// Consume the `(batch, packed)` shape agreed by `rank` at the most recent
    /// split midpoint so post-verify telemetry records the actual executed rung.
    pub(crate) fn take_rank_agreed(&self, rank: usize) -> Option<(usize, usize)> {
        self.last_agreed
            .get(rank)
            .and_then(|slot| unpack_shape(slot.0.swap(0, Ordering::Relaxed)))
    }

    #[cfg(test)]
    pub(crate) fn controller(&self) -> &Arc<Mutex<DpEpSplitWorldController>> {
        let mut ctrl = self
            .controller
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ctrl.drain_staged_inputs();
        drop(ctrl);
        &self.controller
    }
}

#[cfg(test)]
mod drift_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mtp_serve::split_depth::{SplitDepthController, SplitLaneInput};

    fn make_active_bid(
        local: &SplitDepthController,
        batch: usize,
        packeds: &[usize],
        lanes: &[SplitLaneInput<'_>],
    ) -> DpEpSplitMidpointBid {
        let max_packed = *packeds.last().unwrap();
        let (expected_at, delta_e) = local.causal_rung_matrix(lanes, packeds);
        DpEpSplitMidpointBid::active(batch, max_packed, lanes, packeds, expected_at, delta_e)
    }

    fn seed_c1_timings(ctrl: &mut DpEpSplitWorldController, walls: [(usize, u64); 3]) {
        let mut step = 1u64;
        for &(p, wall) in &walls {
            for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                for rank in 0..4 {
                    ctrl.record_outcome(
                        rank,
                        DpEpSplitRankOutcome {
                            world_step: step,
                            batch: 1,
                            packed: p,
                            submitted_lanes: usize::from(rank == 0),
                            emitted_tokens: if rank == 0 { (p / 2).max(1) } else { 0 },
                            wall_us: wall,
                            steady: true,
                        },
                    );
                }
                step += 1;
            }
        }
    }

    #[test]
    fn wall_median_tracks_partial_and_wrapped_rings() {
        let mut timing = RungTiming::default();
        assert_eq!(timing.median_wall_us(), None);
        let samples = [42, 14, 7, 35, 21, 14, 21, 70, 1, 63, 63, 7];
        for (i, &wall) in samples.iter().enumerate() {
            timing.push_wall(wall);
            let end = i + 1;
            let mut window = samples[end.saturating_sub(WALL_RING_CAPACITY)..end].to_vec();
            window.sort_unstable();
            assert_eq!(timing.median_wall_us(), Some(window[window.len() / 2]));
        }
    }

    #[test]
    fn split_rate_charges_steady_rounds_with_zero_accounted_ids() {
        let mut ctrl = DpEpSplitWorldController::new(1);
        let mut obs = DpEpSplitRankOutcome {
            world_step: 1,
            batch: 1,
            packed: 8,
            submitted_lanes: 1,
            emitted_tokens: 0,
            wall_us: 100,
            steady: true,
        };
        ctrl.record_outcome(0, obs);
        assert_eq!(ctrl.rate_for(1, 1).unwrap().tokens, 0.0);
        obs.world_step += 1;
        obs.emitted_tokens = 4;
        ctrl.record_outcome(0, obs);
        let after_progress = ctrl.rate_for(1, 1).unwrap().rate();
        obs.world_step += 1;
        obs.emitted_tokens = 0;
        ctrl.record_outcome(0, obs);
        assert!(ctrl.rate_for(1, 1).unwrap().rate() < after_progress);
    }

    #[test]
    fn c1_dp_ep_split_selects_p2_p4_p8_from_round_confidence_with_3_idle_peers() {
        let local = SplitDepthController::new();
        let mut world = DpEpSplitWorldController::new(4);
        let packeds = [2usize, 4, 8];
        // Realistic C1 split total walls: P2=11.0ms, P4=12.6ms, P8=15.5ms.
        seed_c1_timings(&mut world, [(2, 11_000), (4, 12_600), (8, 15_500)]);
        // Anchor lambda at ~0.00028 tok/us (~4.3 tok / 15.5 ms).
        for step in 100..120u64 {
            for rank in 0..4 {
                world.record_outcome(
                    rank,
                    DpEpSplitRankOutcome {
                        world_step: step,
                        batch: 1,
                        packed: 8,
                        submitted_lanes: usize::from(rank == 0),
                        emitted_tokens: if rank == 0 { 4 } else { 0 },
                        wall_us: 15_500,
                        steady: true,
                    },
                );
            }
        }

        // Low confidence on draft 0 & 1 -> stop at P2 (saves 4.5 ms vs P8!).
        let low_conf = [0.20f32, 0.15, 0.99, 0.99, 0.99, 0.99, 0.99];
        let low_lane = [SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 8,
            confidence: &low_conf,
        }];
        let low_bids = [
            make_active_bid(&local, 1, &packeds, &low_lane),
            DpEpSplitMidpointBid::idle(1, 8, true),
            DpEpSplitMidpointBid::idle(1, 8, true),
            DpEpSplitMidpointBid::idle(1, 8, true),
        ];
        let d_low = world.elect(&low_bids, 1);
        assert_eq!(
            d_low.packed, 2,
            "low draft confidence should stop at P2: {d_low:?}"
        );
        assert_eq!(d_low.reason, SplitVerifyReason::Dinkelbach);

        // Strong drafts 0..2 then cliff at draft 3 -> stop at P4!
        let mid_conf = [0.95f32, 0.92, 0.88, 0.10, 0.99, 0.99, 0.99];
        let mid_lane = [SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 8,
            confidence: &mid_conf,
        }];
        let mid_bids = [
            make_active_bid(&local, 1, &packeds, &mid_lane),
            DpEpSplitMidpointBid::idle(1, 8, true),
            DpEpSplitMidpointBid::idle(1, 8, true),
            DpEpSplitMidpointBid::idle(1, 8, true),
        ];
        let d_mid = world.elect(&mid_bids, 2);
        assert_eq!(d_mid.packed, 4, "mid cliff should stop at P4: {d_mid:?}");
        assert_eq!(d_mid.reason, SplitVerifyReason::Dinkelbach);

        // High confidence across drafts 0..3 -> upgrade to P8!
        let high_conf = [0.97f32, 0.96, 0.95, 0.94, 0.93, 0.92, 0.91];
        let high_lane = [SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 8,
            confidence: &high_conf,
        }];
        let high_bids = [
            make_active_bid(&local, 1, &packeds, &high_lane),
            DpEpSplitMidpointBid::idle(1, 8, true),
            DpEpSplitMidpointBid::idle(1, 8, true),
            DpEpSplitMidpointBid::idle(1, 8, true),
        ];
        let d_high = world.elect(&high_bids, 3);
        assert_eq!(
            d_high.packed, 8,
            "high confidence should elect P8: {d_high:?}"
        );
        assert_eq!(d_high.reason, SplitVerifyReason::Dinkelbach);
    }

    #[test]
    fn causal_filtration_invariance_holds_across_all_four_dp_ep_ranks() {
        // Prove mathematically on CPU that `{P_t = P_u}` is strictly invariant
        // to arbitrary adversarial mutation of every un-admitted deeper
        // confidence `d >= L_{r,i}(P_u)` across all 4 independent DP ranks.
        let local = SplitDepthController::new();
        let mut world = DpEpSplitWorldController::new(4);
        let packeds = [2usize, 4, 8];
        seed_c1_timings(&mut world, [(2, 11_000), (4, 13_000), (8, 16_500)]);

        // At C1 stopping at P2 (`L=2`): only `c[0]` (admitted) and `c[1]`
        // (immediate frontier) belong to `\mathcal{F}_2`; `c[2..7]` must NEVER
        // affect stopping at P2.
        for tail_val in [0.0f32, 0.5, 1.0] {
            let conf = [
                0.35f32, 0.15, tail_val, tail_val, tail_val, tail_val, tail_val,
            ];
            let lane = [SplitLaneInput {
                slot: 0,
                generation: 1,
                ceiling: 8,
                confidence: &conf,
            }];
            let bids = [
                make_active_bid(&local, 1, &packeds, &lane),
                DpEpSplitMidpointBid::idle(1, 8, true),
                DpEpSplitMidpointBid::idle(1, 8, true),
                DpEpSplitMidpointBid::idle(1, 8, true),
            ];
            let d = world.elect(&bids, 10);
            assert_eq!(d.packed, 2, "tail={tail_val} leaked past F_2: {d:?}");
        }

        // At C1 stopping at P4 (`L=4`): `c[4..7]` must NEVER affect stopping at P4.
        for tail_val in [0.0f32, 0.5, 1.0] {
            let conf = [0.95f32, 0.90, 0.85, 0.08, tail_val, tail_val, tail_val];
            let lane = [SplitLaneInput {
                slot: 0,
                generation: 1,
                ceiling: 8,
                confidence: &conf,
            }];
            let bids = [
                make_active_bid(&local, 1, &packeds, &lane),
                DpEpSplitMidpointBid::idle(1, 8, true),
                DpEpSplitMidpointBid::idle(1, 8, true),
                DpEpSplitMidpointBid::idle(1, 8, true),
            ];
            let d = world.elect(&bids, 11);
            assert_eq!(d.packed, 4, "tail={tail_val} leaked past F_4: {d:?}");
        }

        // Multi-rank B4 (`packeds = [5, 13, 32]`, 4 active lanes per rank -> kept `[13, 32]`):
        // Verify when stopping at P13 (`L_i <= 4` on each lane, here uniform conf so
        // each of 4 lanes gets L_i = 3 or 4, max admitted index <= 3), mutating
        // `c[4..7]` across ALL 4 ranks leaves P13 strictly unchanged.
        let b4_packeds = [5usize, 13, 32];
        let mut step = 200u64;
        for &(p, wall) in &[(13usize, 18_000u64), (32, 26_000)] {
            for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                for rank in 0..4 {
                    world.record_outcome(
                        rank,
                        DpEpSplitRankOutcome {
                            world_step: step,
                            batch: 4,
                            packed: p,
                            submitted_lanes: 4,
                            emitted_tokens: if p == 13 { 10 } else { 12 },
                            wall_us: wall,
                            steady: true,
                        },
                    );
                }
                step += 1;
            }
        }
        for tail_val in [0.0f32, 1.0] {
            let conf = [0.70f32, 0.45, 0.10, 0.05, tail_val, tail_val, tail_val];
            let lanes: Vec<SplitLaneInput<'_>> = (0..4)
                .map(|slot| SplitLaneInput {
                    slot,
                    generation: 1,
                    ceiling: 8,
                    confidence: &conf,
                })
                .collect();
            let bids: Vec<_> = (0..4)
                .map(|_| make_active_bid(&local, 4, &b4_packeds, &lanes))
                .collect();
            let d = world.elect(&bids, 20);
            assert_eq!(
                d.packed, 13,
                "multi-rank B4 tail={tail_val} leaked past F_13: {d:?}"
            );
        }
    }

    #[test]
    fn c64_and_p256_catalog_filter_prunes_b_plus_1_and_probes_widest_first() {
        let local = SplitDepthController::new();
        let mut world = DpEpSplitWorldController::new(4);

        // C64 B=16 (`[17, 28, 47, 78, 128]`), 16 lanes/rank -> min_packed = 32 ->
        // prunes `17` and `28`, probes `128`, `78`, `47` (2 steady samples each).
        let packeds = [17usize, 28, 47, 78, 128];
        let conf = [0.85f32; 7];
        let lanes: Vec<SplitLaneInput<'_>> = (0..16)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &conf,
            })
            .collect();
        let bids: Vec<_> = (0..4)
            .map(|_| make_active_bid(&local, 16, &packeds, &lanes))
            .collect();

        let mut probed = Vec::new();
        for step in 1..=6u64 {
            let d = world.elect(&bids, step);
            assert_eq!(d.reason, SplitVerifyReason::CostCalibration);
            probed.push(d.packed);
            for rank in 0..4 {
                world.record_outcome(
                    rank,
                    DpEpSplitRankOutcome {
                        world_step: step,
                        batch: 16,
                        packed: d.packed,
                        submitted_lanes: 16,
                        emitted_tokens: 48,
                        wall_us: match d.packed {
                            47 => 25_000,
                            78 => 33_000,
                            128 => 49_000,
                            _ => unreachable!(),
                        },
                        steady: true,
                    },
                );
            }
        }
        assert_eq!(probed, vec![128, 128, 78, 78, 47, 47]);
        assert_eq!(world.steady_samples(16, 17, 4), 0);
        assert_eq!(world.steady_samples(16, 28, 4), 0);
        assert_eq!(world.median_wall_us(16, 47, 4), Some(25_000));
        assert_eq!(world.median_wall_us(16, 78, 4), Some(33_000));
        assert_eq!(world.median_wall_us(16, 128, 4), Some(49_000));

        // C256 B=64 on C64 (`[65, 128]`), 64 lanes/rank -> min_packed = 128 ->
        // `65` pruned, single candidate `128`, zero wasted `65` probes.
        let b64_c64 = [65usize, 128];
        let lanes64: Vec<SplitLaneInput<'_>> = (0..64)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &conf,
            })
            .collect();
        let bids64: Vec<_> = (0..4)
            .map(|_| make_active_bid(&local, 64, &b64_c64, &lanes64))
            .collect();
        let d64 = world.elect(&bids64, 1);
        assert_eq!(d64.packed, 128);
        assert_eq!(d64.reason, SplitVerifyReason::SingleCandidate);

        // C256 B=64 on P256 (`[65, 129, 256]`), 64 lanes/rank -> `129 >= 128`
        // kept alongside `256`!
        let b64_p256 = [65usize, 129, 256];
        let bids64_p256: Vec<_> = (0..4)
            .map(|_| make_active_bid(&local, 64, &b64_p256, &lanes64))
            .collect();
        let d_p256 = world.elect(&bids64_p256, 2);
        assert_eq!(d_p256.packed, 256);
        assert_eq!(d_p256.reason, SplitVerifyReason::CostCalibration);
    }

    #[test]
    fn masked_c64_election_uses_maximum_rank_local_first_draft_floor() {
        let local = SplitDepthController::new();
        let mut world = DpEpSplitWorldController::new(4);
        let packeds = [9, 24, 64];
        let bids = |confidence: &[f32], peer_lanes: usize| {
            let lane = |slot, ceiling| SplitLaneInput {
                slot,
                generation: 1,
                ceiling,
                confidence,
            };
            let saturated: [_; 8] = std::array::from_fn(|i| lane(i, if i == 0 { 8 } else { 1 }));
            let peer: Vec<_> = (0..peer_lanes).map(|i| lane(i, 4)).collect();
            [
                make_active_bid(&local, 8, &packeds, &saturated),
                make_active_bid(&local, 8, &packeds, &peer),
                DpEpSplitMidpointBid::idle(8, 64, true),
                DpEpSplitMidpointBid::idle(8, 64, true),
            ]
        };

        // Rank floors are 8+1 and 4+4, not max(8,4) + max(1,4).
        // Probe P9 and P24, but not P64: P24 covers both ceilings (15, 16).
        let low = bids(&[0.01; 7], 4);
        let high = bids(&[0.99; 7], 4);
        let mut step = 1;
        for (packed, wall_us) in [(24, 22_000), (9, 20_000)] {
            for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                for input in [&low, &high] {
                    let d = world.elect(input, step);
                    assert_eq!(
                        (d.packed, d.reason),
                        (packed, SplitVerifyReason::CostCalibration)
                    );
                }
                for (rank, b) in low.iter().enumerate() {
                    world.record_outcome(
                        rank,
                        DpEpSplitRankOutcome {
                            world_step: step,
                            batch: 8,
                            packed,
                            submitted_lanes: b.submitted_lanes,
                            emitted_tokens: b.submitted_lanes,
                            wall_us,
                            steady: true,
                        },
                    );
                }
                step += 1;
            }
        }
        for (input, packed) in [(&low, 9), (&high, 24)] {
            let d = world.elect(input, step);
            assert_eq!(
                (d.packed, d.reason),
                (packed, SplitVerifyReason::Dinkelbach)
            );
            step += 1;
        }

        // A fifth drafting peer lane raises its floor to 10, ruling out P9
        // even when all the draft confidences are low.
        let d = world.elect(&bids(&[0.01; 7], 5), step);
        assert_eq!((d.packed, d.reason), (24, SplitVerifyReason::CeilingCap));
    }

    #[test]
    fn non_monotone_wider_faster_rung_and_ineligible_fallback_behave_safely() {
        let local = SplitDepthController::new();
        let mut world = DpEpSplitWorldController::new(4);
        let packeds = [2usize, 4, 8];
        // Suppose P8 is measured faster than P4 (e.g. better kernel tile at P8):
        // Dinkelbach must upgrade past P4 to P8 even on modest confidence.
        seed_c1_timings(&mut world, [(2, 11_000), (4, 15_000), (8, 13_500)]);
        let conf = [0.92f32, 0.88, 0.80, 0.25, 0.10, 0.10, 0.10];
        let lane = [SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 8,
            confidence: &conf,
        }];
        let bids = [
            make_active_bid(&local, 1, &packeds, &lane),
            DpEpSplitMidpointBid::idle(1, 8, true),
            DpEpSplitMidpointBid::idle(1, 8, true),
            DpEpSplitMidpointBid::idle(1, 8, true),
        ];
        let d = world.elect(&bids, 1);
        assert_eq!(d.packed, 8, "faster wider rung must beat slower P4: {d:?}");

        // Any ineligible rank forces all 4 ranks onto the pre-elected `max_packed`.
        let fallback_bids = [
            make_active_bid(&local, 1, &packeds, &lane),
            DpEpSplitMidpointBid::fallback(1, 8),
            DpEpSplitMidpointBid::idle(1, 8, true),
            DpEpSplitMidpointBid::idle(1, 8, true),
        ];
        let df = world.elect(&fallback_bids, 2);
        assert_eq!(df.packed, 8);
        assert_eq!(df.reason, SplitVerifyReason::WorldElected);
    }

    #[test]
    fn four_rank_midpoint_board_agrees_concurrently_and_aborts_cleanly() {
        let progress = ProgressClock::new(4);
        let state = Arc::new(DpEpSplitMidpointState::new(
            4,
            Duration::from_secs(5),
            Arc::clone(&progress),
        ));
        let local = SplitDepthController::new();
        let packeds = [2usize, 4, 8];
        {
            let mut ctrl = state.controller().lock().unwrap();
            seed_c1_timings(&mut ctrl, [(2, 11_000), (4, 12_600), (8, 15_500)]);
        }

        let conf = [0.15f32, 0.10, 0.90, 0.90, 0.90, 0.90, 0.90];
        let handles: Vec<_> = (0..4)
            .map(|rank| {
                let s = Arc::clone(&state);
                let l = local.clone();
                std::thread::spawn(move || {
                    let bid = if rank == 0 {
                        let lane = [SplitLaneInput {
                            slot: 0,
                            generation: 1,
                            ceiling: 8,
                            confidence: &conf,
                        }];
                        make_active_bid(&l, 1, &packeds, &lane)
                    } else {
                        DpEpSplitMidpointBid::idle(1, 8, true)
                    };
                    let d = s.agree(rank, bid).expect("agreed");
                    assert_eq!(s.take_rank_agreed(rank), Some((1, d.packed)));
                    assert_eq!(s.take_rank_agreed(rank), None);
                    d
                })
            })
            .collect();
        let decisions: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert!(decisions.iter().all(|d| d.packed == 2));

        // Abort wakes waiting peers immediately without hanging.
        let s_wait = Arc::clone(&state);
        let waiter =
            std::thread::spawn(move || s_wait.agree(0, DpEpSplitMidpointBid::idle(1, 8, true)));
        std::thread::sleep(Duration::from_millis(10));
        state.abort(1, "phase-1 proposal failed");
        assert!(waiter.join().unwrap().is_err());
    }

    #[test]
    fn single_active_rank_matches_split_depth_controller_on_64_confidence_curves() {
        use crate::mtp_serve::NamedSpecGraph;
        let mut local = SplitDepthController::new();
        let mut world = DpEpSplitWorldController::new(4);
        let packeds = [2usize, 4, 8];
        let graphs: Vec<NamedSpecGraph> = packeds
            .iter()
            .map(|&p| NamedSpecGraph {
                name: format!("packed-verify1x8-drafts7-tokens{p}"),
                graph: ember_core::mtp::SpecGraph {
                    batch: 1,
                    width: 8,
                    drafts: 7,
                    packed: p,
                },
                device_prefix: true,
                draft_bindings: false,
                state_rows_per_request: 8,
                draft_cursor_lag: None,
            })
            .collect();
        let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();

        // Seed identical timings (`draft=3000, mid=0, verify={8000,9600,12500}` ->
        // total `{11000, 12600, 15500}`) and identical rate `lambda = 4.0 / 15500`
        // into both controllers.
        let mut step = 1u64;
        for &(p, total) in &[(2usize, 11_000u64), (4, 12_600), (8, 15_500)] {
            for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                local.observe_round_with_host(1, p, 3_000, 0, total - 3_000, 0, true, 4, &[]);
                for rank in 0..4 {
                    world.record_outcome(
                        rank,
                        DpEpSplitRankOutcome {
                            world_step: step,
                            batch: 1,
                            packed: p,
                            submitted_lanes: usize::from(rank == 0),
                            emitted_tokens: if rank == 0 { 4 } else { 0 },
                            wall_us: total,
                            steady: true,
                        },
                    );
                }
                step += 1;
            }
        }
        // Stabilize both `rates` identically on the same `(emitted=4, total=15500)`.
        for s in 0..20u64 {
            local.observe_round_with_host(1, 8, 3_000, 0, 12_500, 0, true, 4, &[]);
            for rank in 0..4 {
                world.record_outcome(
                    rank,
                    DpEpSplitRankOutcome {
                        world_step: 100 + s,
                        batch: 1,
                        packed: 8,
                        submitted_lanes: usize::from(rank == 0),
                        emitted_tokens: if rank == 0 { 4 } else { 0 },
                        wall_us: 15_500,
                        steady: true,
                    },
                );
            }
        }

        let mut rng: u64 = 0x5eed_cafe_1234_5678;
        let mut next_f32 = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 40) as f32) / ((1u32 << 24) as f32)
        };
        let mut seen = [0usize; 3];
        for i in 0..64u64 {
            let conf: [f32; 7] = std::array::from_fn(|_| next_f32());
            let lane = [SplitLaneInput {
                slot: 0,
                generation: 1,
                ceiling: 8,
                confidence: &conf,
            }];
            let tp_choice = local.choose_verify_graph(1, &lane, &refs);
            let bids = [
                make_active_bid(&local, 1, &packeds, &lane),
                DpEpSplitMidpointBid::idle(1, 8, true),
                DpEpSplitMidpointBid::idle(1, 8, true),
                DpEpSplitMidpointBid::idle(1, 8, true),
            ];
            // Keep `steps_since_refresh` below threshold during parity sweep.
            world.clear_refresh_counters();
            let dp_choice = world.elect(&bids, 1 + i);
            assert_eq!(
                dp_choice.packed, tp_choice.packed,
                "curve {i} ({conf:?}): dp={dp_choice:?} vs tp={tp_choice:?}"
            );
            match dp_choice.packed {
                2 => seen[0] += 1,
                4 => seen[1] += 1,
                8 => seen[2] += 1,
                other => panic!("unexpected packed {other}"),
            }
        }
        assert!(
            seen.iter().all(|&c| c > 0),
            "parity sweep should exercise all three C1 rungs (P2, P4, P8): {seen:?}"
        );
    }

    #[test]
    fn periodic_refresh_stays_causal_and_adapts_to_context_growth() {
        let local = SplitDepthController::new();
        let mut world = DpEpSplitWorldController::new(4);
        let packeds = [2usize, 4, 8];
        seed_c1_timings(&mut world, [(2, 11_000), (4, 12_500), (8, 15_000)]);

        // Drive `REFRESH_INTERVAL_STEPS - 1` rounds on P8 so P2/P4 grow stale.
        let high_conf = [0.97f32; 7];
        let low_conf = [0.10f32; 7];
        let high_lane = [SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 8,
            confidence: &high_conf,
        }];
        let low_lane = [SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 8,
            confidence: &low_conf,
        }];
        let high_bids = [
            make_active_bid(&local, 1, &packeds, &high_lane),
            DpEpSplitMidpointBid::idle(1, 8, true),
            DpEpSplitMidpointBid::idle(1, 8, true),
            DpEpSplitMidpointBid::idle(1, 8, true),
        ];
        let low_bids = [
            make_active_bid(&local, 1, &packeds, &low_lane),
            DpEpSplitMidpointBid::idle(1, 8, true),
            DpEpSplitMidpointBid::idle(1, 8, true),
            DpEpSplitMidpointBid::idle(1, 8, true),
        ];
        for step in 1..REFRESH_INTERVAL_STEPS {
            let d = world.elect(&high_bids, step);
            assert_eq!(d.packed, 8);
            assert_eq!(d.reason, SplitVerifyReason::Dinkelbach);
        }

        // On the exact refresh tick, both `high_bids` and `low_bids` MUST probe
        // the exact same stalest rung (zero dependence on round `t`'s drafts!).
        let mut world_clone = world.clone();
        let r_high = world.elect(&high_bids, REFRESH_INTERVAL_STEPS);
        let r_low = world_clone.elect(&low_bids, REFRESH_INTERVAL_STEPS);
        assert_eq!(r_high.reason, SplitVerifyReason::CostCalibration);
        assert_eq!(r_low.reason, SplitVerifyReason::CostCalibration);
        assert_eq!(
            r_high.packed, r_low.packed,
            "refresh tick must be strictly causal and independent of round t confidence"
        );
        assert_ne!(
            r_high.packed, 8,
            "refresh must probe a stale non-winning rung"
        );

        // Record new longer-context wall timings for P8 (15 ms -> 24 ms) across
        // 3 steady steps and verify the 5-sample median flips cleanly.
        for s in 0..3u64 {
            for rank in 0..4 {
                world.record_outcome(
                    rank,
                    DpEpSplitRankOutcome {
                        world_step: 500 + s,
                        batch: 1,
                        packed: 8,
                        submitted_lanes: usize::from(rank == 0),
                        emitted_tokens: if rank == 0 { 4 } else { 0 },
                        wall_us: 24_000,
                        steady: true,
                    },
                );
            }
        }
        assert_eq!(world.median_wall_us(1, 8, 1), Some(24_000));
    }

    #[test]
    fn dominated_rung_backs_off_refresh_causally_and_resets_on_regime_shift() {
        let local = SplitDepthController::new();
        let mut world = DpEpSplitWorldController::new(4);
        // Simulate C256-like 2-rung family (`P=129` heavily dominated by `P=256`).
        let packeds = [129usize, 256];
        let mut step = 1u64;
        for &(p, emitted, wall) in &[(129usize, 110usize, 80_000u64), (256, 210, 90_000)] {
            for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                for rank in 0..4 {
                    world.record_outcome(
                        rank,
                        DpEpSplitRankOutcome {
                            world_step: step,
                            batch: 64,
                            packed: p,
                            submitted_lanes: 64,
                            emitted_tokens: emitted,
                            wall_us: wall,
                            steady: true,
                        },
                    );
                }
                step += 1;
            }
        }
        let high_conf = [0.92f32; 7];
        let lanes: Vec<SplitLaneInput<'_>> = (0..64)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &high_conf,
            })
            .collect();
        let bids = [
            make_active_bid(&local, 64, &packeds, &lanes),
            make_active_bid(&local, 64, &packeds, &lanes),
            make_active_bid(&local, 64, &packeds, &lanes),
            make_active_bid(&local, 64, &packeds, &lanes),
        ];

        // Steps 1..63 exploit P=256; step 64 fires the first periodic refresh on P=129.
        for s in 1..REFRESH_INTERVAL_STEPS {
            let d = world.elect(&bids, s);
            assert_eq!(d.packed, 256);
            assert_eq!(d.reason, SplitVerifyReason::Dinkelbach);
        }
        let first_refresh = world.elect(&bids, REFRESH_INTERVAL_STEPS);
        assert_eq!(first_refresh.packed, 129);
        assert_eq!(first_refresh.reason, SplitVerifyReason::CostCalibration);

        // Record dominated steady outcome for P=129 (110/80ms << 0.85 * 210/90ms).
        for rank in 0..4 {
            world.record_outcome(
                rank,
                DpEpSplitRankOutcome {
                    world_step: 200,
                    batch: 64,
                    packed: 129,
                    submitted_lanes: 64,
                    emitted_tokens: 110,
                    wall_us: 80_000,
                    steady: true,
                },
            );
        }

        // Next 64 steps (`65..=128`) MUST NOT re-probe P=129 (backed off to 128 steps!),
        // and the 64-step tick at step 128 must reset `steps_since_refresh` to 0 so
        // `elect()` does not rescan `rungs` on every subsequent step.
        for s in (REFRESH_INTERVAL_STEPS + 1)..=(REFRESH_INTERVAL_STEPS * 2) {
            let d = world.elect(&bids, s);
            assert_eq!(
                d.packed, 256,
                "dominated rung must back off at step {s}, got {d:?}"
            );
            assert_eq!(d.reason, SplitVerifyReason::Dinkelbach);
        }
        assert_eq!(
            world.steps_since_refresh_for(64, 4),
            Some(0),
            "refresh counter must reset on the 64-step tick even when all rungs are backed off"
        );

        // At step `64 + 128 = 192`, P=129 becomes due again and refreshes causally.
        for s in (REFRESH_INTERVAL_STEPS * 2 + 1)..(REFRESH_INTERVAL_STEPS * 3) {
            assert_eq!(world.elect(&bids, s).packed, 256);
        }
        let second_refresh = world.elect(&bids, REFRESH_INTERVAL_STEPS * 3);
        assert_eq!(second_refresh.packed, 129);
        assert_eq!(second_refresh.reason, SplitVerifyReason::CostCalibration);

        // Regime shift: if `best_rung_rate` slows down so P=129 is no longer dominated,
        // backoff resets immediately and P=129 is due after `REFRESH_INTERVAL_STEPS` (64).
        for s in 0..40u64 {
            for rank in 0..4 {
                world.record_outcome(
                    rank,
                    DpEpSplitRankOutcome {
                        world_step: 400 + s,
                        batch: 64,
                        packed: 256,
                        submitted_lanes: 64,
                        emitted_tokens: 100,
                        wall_us: 120_000,
                        steady: true,
                    },
                );
            }
        }
        let next_step = REFRESH_INTERVAL_STEPS * 4;
        for s in (REFRESH_INTERVAL_STEPS * 3 + 1)..next_step {
            let _ = world.elect(&bids, s);
        }
        let reset_refresh = world.elect(&bids, next_step);
        assert_eq!(reset_refresh.packed, 129);
        assert_eq!(reset_refresh.reason, SplitVerifyReason::CostCalibration);
    }

    #[test]
    fn dinkelbach_exploitation_never_increments_backoff_and_backed_off_rung_does_not_starve_stale_sibling(
    ) {
        let local = SplitDepthController::new();
        let mut world = DpEpSplitWorldController::new(4);
        let packeds = [47usize, 78, 128];
        let mut step = 1u64;
        for &(p, emitted, wall) in &[
            (47usize, 24usize, 20_500u64),
            (78, 52, 25_000),
            (128, 90, 33_000),
        ] {
            for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                for rank in 0..4 {
                    world.record_outcome(
                        rank,
                        DpEpSplitRankOutcome {
                            world_step: step,
                            batch: 16,
                            packed: p,
                            submitted_lanes: 16,
                            emitted_tokens: emitted,
                            wall_us: wall,
                            steady: true,
                        },
                    );
                }
                step += 1;
            }
        }
        let high_conf = [0.92f32; 7];
        let low_conf = [0.20f32; 7];
        let mk_bids = |conf: &[f32; 7]| {
            let lanes: Vec<SplitLaneInput<'_>> = (0..16)
                .map(|slot| SplitLaneInput {
                    slot,
                    generation: 1,
                    ceiling: 8,
                    confidence: conf,
                })
                .collect();
            [
                make_active_bid(&local, 16, &packeds, &lanes),
                make_active_bid(&local, 16, &packeds, &lanes),
                make_active_bid(&local, 16, &packeds, &lanes),
                make_active_bid(&local, 16, &packeds, &lanes),
            ]
        };
        let high_bids = mk_bids(&high_conf);
        let low_bids = mk_bids(&low_conf);

        // Repeated low-confidence Dinkelbach exploitation on P=47 must NEVER
        // bump its refresh backoff shift, even though low-confidence P=47 emits
        // at < 0.85x of high-confidence P=128's rate.
        for s in 1..=10u64 {
            let d = world.elect(&low_bids, s);
            assert_eq!(d.packed, 47);
            assert_eq!(d.reason, SplitVerifyReason::Dinkelbach);
            for rank in 0..4 {
                world.record_outcome(
                    rank,
                    DpEpSplitRankOutcome {
                        world_step: 100 + s,
                        batch: 16,
                        packed: 47,
                        submitted_lanes: 16,
                        emitted_tokens: 24,
                        wall_us: 20_500,
                        steady: true,
                    },
                );
            }
        }
        assert_eq!(
            world.rung_mut(16, 47, 4).unwrap().refresh_backoff_shift,
            0,
            "Dinkelbach exploitation must never increment refresh_backoff_shift"
        );

        // When P=47 is the stalest rung overall (`last = 1`) and is backed off
        // (`shift = 2`, interval = 256), a due un-backed-off sibling P=78
        // (`last = 5`, age >= 64) must still be refreshed via fallback rather
        // than being starved behind P=47.
        world.rung_mut(16, 47, 4).unwrap().refresh_backoff_shift = 2;
        world.rung_mut(16, 47, 4).unwrap().last_used_step = 1;
        world.rung_mut(16, 78, 4).unwrap().last_used_step = 5;
        world.clear_refresh_counters();
        for s in 11..(11 + REFRESH_INTERVAL_STEPS - 1) {
            let d = world.elect(&high_bids, s);
            assert_eq!(d.packed, 128);
            assert_eq!(d.reason, SplitVerifyReason::Dinkelbach);
        }
        let tick_step = 11 + REFRESH_INTERVAL_STEPS - 1;
        let refresh = world.elect(&high_bids, tick_step);
        assert_eq!(
            (refresh.packed, refresh.reason),
            (78, SplitVerifyReason::CostCalibration),
            "backed-off stalest P=47 must not starve due sibling P=78"
        );

        // If P=47 is still backed off (`last = 1, age < 256`) and P=78 is fresh
        // (`age < 64`), the next 64-step tick must NOT falsely probe active P=128
        // or fresh P=78.
        world.rung_mut(16, 78, 4).unwrap().last_used_step = tick_step + 40;
        for s in (tick_step + 1)..=(tick_step + REFRESH_INTERVAL_STEPS) {
            let d = world.elect(&high_bids, s);
            assert_eq!(
                (d.packed, d.reason),
                (128, SplitVerifyReason::Dinkelbach),
                "backed-off P=47 must not force a probe on fresh siblings at step {s}"
            );
        }
    }

    #[test]
    fn flat_buckets_preserve_mru_switching_ols_fallback_and_pending_dedup() {
        let local = SplitDepthController::new();
        let mut world = DpEpSplitWorldController::new(4);

        // Interleave two distinct `(batch, load_bucket)` buckets (`(1, 1)` and
        // `(16, 4)`), exercising `last_bucket` MRU misses, sorted insertion,
        // OLS interpolation (0 -> 1 -> 2 measured rungs), and duplicate/aborted
        // pending outcome filtering.
        let c1_packeds = [2usize, 4, 8];
        let c1_conf = [0.85f32, 0.72, 0.55, 0.30, 0.20, 0.15, 0.10];
        let c1_lane = [SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 8,
            confidence: &c1_conf,
        }];
        let c1_bids = [
            make_active_bid(&local, 1, &c1_packeds, &c1_lane),
            DpEpSplitMidpointBid::idle(1, 8, true),
            DpEpSplitMidpointBid::idle(1, 8, true),
            DpEpSplitMidpointBid::idle(1, 8, true),
        ];

        // 0 measured rungs: cold linear fallback `12_000 + 300 * P`.
        let d0 = world.elect(&c1_bids, 1);
        assert_eq!(d0.packed, 8);
        assert_eq!(d0.reason, SplitVerifyReason::CostCalibration);
        assert_eq!(
            d0.estimated_us.to_bits(),
            (12_000.0f64 + 300.0 * 8.0).to_bits()
        );

        // Partial aborted step 10 + duplicate rank report on step 12 must not
        // corrupt step 12's completion or leak unbounded pending entries.
        world.record_outcome(
            0,
            DpEpSplitRankOutcome {
                world_step: 10,
                batch: 1,
                packed: 8,
                submitted_lanes: 1,
                emitted_tokens: 4,
                wall_us: 15_000,
                steady: true,
            },
        );
        for _ in 0..SPLIT_COST_PROBE_SAMPLES {
            let step = 12 + world.steady_samples(1, 8, 1);
            for rank in [0usize, 0, 1, 2, 3] {
                world.record_outcome(
                    rank,
                    DpEpSplitRankOutcome {
                        world_step: step,
                        batch: 1,
                        packed: 8,
                        submitted_lanes: usize::from(rank == 0),
                        emitted_tokens: if rank == 0 { 4 } else { 0 },
                        wall_us: 15_000,
                        steady: true,
                    },
                );
            }
        }
        assert_eq!(world.steady_samples(1, 8, 1), 2);
        assert_eq!(world.median_wall_us(1, 8, 1), Some(15_000));
        assert!(world.pending_outcomes.is_empty());

        // 1 measured rung (`P=8 -> 15_000`): next calibration probes `P=4` with
        // single-point fallback `15_000 * (0.6 + 0.4 * 4 / 8) = 12_000`.
        let d1 = world.elect(&c1_bids, 2);
        assert_eq!(d1.packed, 4);
        assert_eq!(d1.reason, SplitVerifyReason::CostCalibration);
        assert_eq!(
            d1.estimated_us.to_bits(),
            (15_000.0f64 * (0.6 + 0.4 * (4.0 / 8.0))).to_bits()
        );

        // Interleave a `(16, 4)` bucket outcome before finishing `(1, 1)`.
        for s in 20..22u64 {
            for rank in 0..4 {
                world.record_outcome(
                    rank,
                    DpEpSplitRankOutcome {
                        world_step: s,
                        batch: 16,
                        packed: 128,
                        submitted_lanes: 16,
                        emitted_tokens: 48,
                        wall_us: 40_000,
                        steady: true,
                    },
                );
            }
        }
        assert_eq!(world.median_wall_us(16, 128, 4), Some(40_000));
        assert_eq!(world.median_wall_us(1, 8, 1), Some(15_000));

        // Measure `P=4 -> 12_000` on `(1, 1)` -> 2 measured rungs (`(4, 12_000)`
        // and `(8, 15_000)`), so `P=2` OLS fallback gives exact `10_500`.
        for s in 30..32u64 {
            for rank in 0..4 {
                world.record_outcome(
                    rank,
                    DpEpSplitRankOutcome {
                        world_step: s,
                        batch: 1,
                        packed: 4,
                        submitted_lanes: usize::from(rank == 0),
                        emitted_tokens: if rank == 0 { 2 } else { 0 },
                        wall_us: 12_000,
                        steady: true,
                    },
                );
            }
        }
        let d2 = world.elect(&c1_bids, 3);
        assert_eq!(d2.packed, 2);
        assert_eq!(d2.reason, SplitVerifyReason::CostCalibration);
        assert_eq!(d2.estimated_us.to_bits(), 10_500.0f64.to_bits());
    }

    #[test]
    #[ignore = "CPU microbenchmark; run with --release -- --ignored --nocapture"]
    fn dp_ep_split_midpoint_cpu_cost() {
        let local = SplitDepthController::new();
        let mut world = DpEpSplitWorldController::new(4);
        let c1_packeds = [2usize, 4, 8];
        seed_c1_timings(&mut world, [(2, 11_000), (4, 12_600), (8, 15_500)]);
        let c1_conf = [0.85f32, 0.72, 0.55, 0.30, 0.20, 0.15, 0.10];
        let c1_lane = [SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 8,
            confidence: &c1_conf,
        }];
        let iters = 20_000u64;
        let t0 = std::time::Instant::now();
        let mut sink = 0usize;
        for step in 1..=iters {
            let bids = [
                make_active_bid(&local, 1, &c1_packeds, &c1_lane),
                DpEpSplitMidpointBid::idle(1, 8, true),
                DpEpSplitMidpointBid::idle(1, 8, true),
                DpEpSplitMidpointBid::idle(1, 8, true),
            ];
            sink ^= world.elect(&bids, step).packed;
        }
        let c1_ns = t0.elapsed().as_nanos() as f64 / iters as f64;
        eprintln!(
            "dp_ep_split_midpoint C1 (1 active lane, 3 rungs): {c1_ns:.1} ns/step (sink={sink})"
        );

        // C64: 4 ranks x 16 lanes, 5 rungs `[17, 28, 47, 78, 128]`.
        let c64_packeds = [17usize, 28, 47, 78, 128];
        let mut step_id = 10_000u64;
        for &(p, w) in &[(47usize, 25_000u64), (78, 33_000), (128, 49_000)] {
            for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                for r in 0..4 {
                    world.record_outcome(
                        r,
                        DpEpSplitRankOutcome {
                            world_step: step_id,
                            batch: 16,
                            packed: p,
                            submitted_lanes: 16,
                            emitted_tokens: 48,
                            wall_us: w,
                            steady: true,
                        },
                    );
                }
                step_id += 1;
            }
        }
        let c64_lanes: Vec<SplitLaneInput<'_>> = (0..16)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &c1_conf,
            })
            .collect();
        let c64_iters = 5_000u64;
        let t1 = std::time::Instant::now();
        for step in 1..=c64_iters {
            let bids = [
                make_active_bid(&local, 16, &c64_packeds, &c64_lanes),
                make_active_bid(&local, 16, &c64_packeds, &c64_lanes),
                make_active_bid(&local, 16, &c64_packeds, &c64_lanes),
                make_active_bid(&local, 16, &c64_packeds, &c64_lanes),
            ];
            sink ^= world.elect(&bids, step).packed;
        }
        let c64_ns = t1.elapsed().as_nanos() as f64 / c64_iters as f64;
        eprintln!(
            "dp_ep_split_midpoint C64 (4x16 lanes, 5 rungs, all 4 ranks + elect): {c64_ns:.1} ns/step (sink={sink})"
        );
    }

    #[test]
    fn prune_dp_ep_split_rungs_retains_widest_eligible_rung_when_cap_lies_between_rungs() {
        let packeds = [128usize, 136, 256];
        // `max_packed = 200` lies strictly between `136` and `256`, while
        // `min_packed = 180` exceeds `136`: must retain `136` (`kept_len == 1`)
        // so pre-Phase-1 bypass and `elect` both select the widest legal rung
        // under budget instead of returning `kept_len == 0`.
        let (kept, kept_len) = prune_dp_ep_split_rungs(&packeds, 100, 180, 600, 200);
        assert_eq!(kept_len, 1);
        assert_eq!(packeds[kept[0]], 136);

        // When no rung fits `[max_rank_lanes, max_packed]`, `kept_len` remains 0.
        let (_, empty_len) = prune_dp_ep_split_rungs(&packeds, 220, 220, 600, 200);
        assert_eq!(empty_len, 0);

        // Exact-cap behavior when `max_packed` matches an entry in `packeds` is unchanged.
        let (exact_kept, exact_len) = prune_dp_ep_split_rungs(&packeds, 100, 200, 600, 256);
        assert_eq!(exact_len, 1);
        assert_eq!(packeds[exact_kept[0]], 256);
    }

    #[test]
    fn high_budget_twelve_rung_batch_elects_midpoint_without_truncation() {
        let local = SplitDepthController::new();
        let mut world = DpEpSplitWorldController::new(4);
        let packeds = [
            257usize, 305, 363, 432, 513, 610, 725, 862, 1024, 1219, 1449, 2048,
        ];
        assert_eq!(packeds.len(), MAX_DP_EP_SPLIT_RUNGS);
        assert_eq!(
            pair_index(MAX_DP_EP_SPLIT_RUNGS - 2, MAX_DP_EP_SPLIT_RUNGS - 1),
            MAX_DP_EP_SPLIT_PAIRS - 1
        );
        let (kept, kept_len) = prune_dp_ep_split_rungs(&packeds, 256, 257, 2048, 2048);
        assert_eq!(kept_len, 12);
        assert_eq!(kept[11], 11);

        let mut step_id = 1u64;
        for (i, &p) in packeds.iter().enumerate() {
            let wall_us = 20_000 + (i as u64) * 4_500;
            for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                for r in 0..4 {
                    world.record_outcome(
                        r,
                        DpEpSplitRankOutcome {
                            world_step: step_id,
                            batch: 256,
                            packed: p,
                            submitted_lanes: 256,
                            emitted_tokens: 320,
                            wall_us,
                            steady: true,
                        },
                    );
                }
                step_id += 1;
            }
        }
        let conf = [0.20f32, 0.10, 0.05, 0.05, 0.05, 0.05, 0.05];
        let lanes: Vec<SplitLaneInput<'_>> = (0..256)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &conf,
            })
            .collect();
        let bids = [
            make_active_bid(&local, 256, &packeds, &lanes),
            make_active_bid(&local, 256, &packeds, &lanes),
            make_active_bid(&local, 256, &packeds, &lanes),
            make_active_bid(&local, 256, &packeds, &lanes),
        ];
        let decision = world.elect(&bids, step_id);
        assert!(
            packeds.contains(&decision.packed) && decision.packed < 2048,
            "12-rung batch must elect an interior midpoint rung, got {decision:?}"
        );
    }

    #[test]
    fn causal_rung_yield_calibration_promotes_underpredicted_c256_395v_and_stops_before_512v() {
        let mut world = DpEpSplitWorldController::new(4);
        let packeds = [182usize, 305, 395, 512];

        // Construct C256 (`B=64`, 60 lanes/rank) bids where the raw model
        // predicts `expected = [167, 235, 255, 295]` per rank (so raw
        // `delta_e(305 -> 395) = 20/rank = 80 fleet` is below `lambda * dt ≈ 113`),
        // whereas realized execution delivers `[167, 236, 288, 286]` per rank at
        // `[113.6, 157.9, 176.8, 196.0] ms` (matching the c112814 C256 receipt).
        let make_bid = || {
            let mut b = DpEpSplitMidpointBid::idle(64, 512, true);
            b.submitted_lanes = 60;
            b.total_ceiling = 480;
            b.first_draft_floor = 120;
            b.rung_count = 4;
            b.packeds[..4].copy_from_slice(&packeds);
            let exp = [167.0f64, 235.0, 255.0, 295.0];
            b.expected_at[..4].copy_from_slice(&exp);
            for u in 0..4 {
                for v in (u + 1)..4 {
                    b.delta_e[pair_index(u, v)] = exp[v] - exp[u];
                }
            }
            b
        };
        let bids = [make_bid(), make_bid(), make_bid(), make_bid()];
        let realized = |packed: usize| -> (usize, u64) {
            match packed {
                182 => (167, 113_600),
                305 => (236, 157_900),
                395 => (288, 176_800),
                512 => (286, 196_000),
                _ => unreachable!(),
            }
        };

        // Run the initial causal calibration probes (2 per rung, widest to narrowest).
        let mut step = 1u64;
        for _ in 0..(packeds.len() * SPLIT_COST_PROBE_SAMPLES) {
            let d = world.elect(&bids, step);
            assert_eq!(d.reason, SplitVerifyReason::CostCalibration);
            let (emitted, wall_us) = realized(d.packed);
            // Deliberately use a different outer `world_step` (`step * 10`) to
            // prove calibration pairs cleanly without requiring `step_key == world_step`.
            for r in 0..4 {
                world.record_outcome(
                    r,
                    DpEpSplitRankOutcome {
                        world_step: step * 10,
                        batch: 64,
                        packed: d.packed,
                        submitted_lanes: 60,
                        emitted_tokens: emitted,
                        wall_us,
                        steady: true,
                    },
                );
            }
            step += 1;
        }

        // First steady Dinkelbach election must pick `395` (`6,513 tok/s`),
        // upgrading past `305` (`5,970 tok/s`) without over-promoting to `512`
        // (`5,837 tok/s`).
        let steady = world.elect(&bids, step);
        assert_eq!(steady.reason, SplitVerifyReason::Dinkelbach);
        assert_eq!(
            steady.packed, 395,
            "causal yield calibration must elect 395v over 305v and stop before 512v, got {steady:?}"
        );
    }

    #[test]
    fn causal_yield_calibration_bias_ignores_unadmitted_expected_at() {
        let mut world = DpEpSplitWorldController::new(4);
        let packeds = [36usize, 47, 78, 128];
        let make_bid = |future_exp_78: f64, future_exp_128: f64| {
            let mut b = DpEpSplitMidpointBid::idle(16, 128, true);
            b.submitted_lanes = 16;
            b.total_ceiling = 128;
            b.first_draft_floor = 32;
            b.rung_count = 4;
            b.packeds[..4].copy_from_slice(&packeds);
            b.expected_at[..4].copy_from_slice(&[34.0, 44.0, future_exp_78, future_exp_128]);
            // Keep strictly causal `delta_e` fixed while perturbing un-admitted `expected_at[2..4]`.
            b.delta_e[pair_index(0, 1)] = 10.0;
            b.delta_e[pair_index(0, 2)] = 16.0;
            b.delta_e[pair_index(0, 3)] = 20.0;
            b.delta_e[pair_index(1, 2)] = 6.0;
            b.delta_e[pair_index(1, 3)] = 10.0;
            b.delta_e[pair_index(2, 3)] = 4.0;
            b
        };
        let cal_bids: [DpEpSplitMidpointBid; 4] = std::array::from_fn(|_| make_bid(50.0, 54.0));
        let realized = |packed: usize| -> (usize, u64) {
            match packed {
                36 => (34, 24_000),
                47 => (44, 30_000),
                78 => (66, 36_000),
                128 => (67, 45_000),
                _ => unreachable!(),
            }
        };
        let mut step = 1u64;
        for _ in 0..(packeds.len() * SPLIT_COST_PROBE_SAMPLES) {
            let d = world.elect(&cal_bids, step);
            let (emitted, wall_us) = realized(d.packed);
            for r in 0..4 {
                world.record_outcome(
                    r,
                    DpEpSplitRankOutcome {
                        world_step: step,
                        batch: 16,
                        packed: d.packed,
                        submitted_lanes: 16,
                        emitted_tokens: emitted,
                        wall_us,
                        steady: true,
                    },
                );
            }
            step += 1;
        }
        // Perturbing un-admitted `expected_at[2..4]` must never alter the stopping decision
        // at rung 1 (`packed = 47`), while keeping rung `78` promoted after 2 probes.
        let low_future: [DpEpSplitMidpointBid; 4] = std::array::from_fn(|_| make_bid(1.0, 1.0));
        let high_future: [DpEpSplitMidpointBid; 4] =
            std::array::from_fn(|_| make_bid(500.0, 500.0));
        let d_low = world.elect(&low_future, step);
        world.clear_refresh_counters();
        let d_high = world.elect(&high_future, step + 1);
        assert_eq!(d_low.packed, 78);
        assert_eq!(d_high.packed, 78);
    }

    #[test]
    fn zero_raw_delta_never_upgrades_or_trips_chain_audit_from_yield_variance() {
        let mut world = DpEpSplitWorldController::new(4);
        let packeds = [128usize, 192];
        let make_bid = |exp_128: f64, exp_192: f64, delta: f64| {
            let mut b = DpEpSplitMidpointBid::idle(64, 192, true);
            b.submitted_lanes = 64;
            b.total_ceiling = 512;
            b.first_draft_floor = 128;
            b.rung_count = 2;
            b.packeds[..2].copy_from_slice(&packeds);
            b.expected_at[..2].copy_from_slice(&[exp_128, exp_192]);
            b.delta_e[pair_index(0, 1)] = delta;
            b
        };
        // Calibrate `192` with higher realized-vs-predicted yield (`440 / 400`)
        // than `128` (`340 / 360`) while `192` is strictly slower (`45 ms` vs `41 ms`).
        let cal_bids: [DpEpSplitMidpointBid; 4] =
            std::array::from_fn(|_| make_bid(90.0, 100.0, 10.0));
        let mut step = 1u64;
        for _ in 0..(packeds.len() * SPLIT_COST_PROBE_SAMPLES) {
            let d = world.elect(&cal_bids, step);
            let (emitted, wall_us) = match d.packed {
                192 => (110, 45_000),
                128 => (85, 41_000),
                _ => unreachable!(),
            };
            for r in 0..4 {
                world.record_outcome(
                    r,
                    DpEpSplitRankOutcome {
                        world_step: step,
                        batch: 64,
                        packed: d.packed,
                        submitted_lanes: 64,
                        emitted_tokens: emitted,
                        wall_us,
                        steady: true,
                    },
                );
            }
            step += 1;
        }

        // Zero marginal drafts beyond `p = 128` (`raw_delta == 0.0`): rung-to-rung
        // yield variance `exp_u * (yield_192 - yield_128)` (~40.0 tok > lambda * dt ~36.3 tok)
        // must not fabricate phantom token gain to upgrade `elect()` or trip chained audits.
        let zero_gain_bids: [DpEpSplitMidpointBid; 4] =
            std::array::from_fn(|_| make_bid(100.0, 100.0, 0.0));
        let d = world.elect(&zero_gain_bids, step);
        assert_eq!(
            d.packed, 128,
            "zero raw_delta must not upgrade to slower p=192"
        );
        assert_eq!(d.reason, SplitVerifyReason::Dinkelbach);

        let lb = spec_load_bucket(256, 64, 4);
        let bidx = world.bucket_index(64, lb).expect("calibrated bucket");
        assert!(
            !world.buckets[bidx].calibrated_dinkelbach_prefers_wider_iter(
                &packeds,
                192,
                128,
                zero_gain_bids.iter(),
                256,
                64,
                512,
                128,
            ),
            "zero raw_delta must not trigger chained-audit wider-rung disagreement"
        );
    }

    #[test]
    fn periodic_refresh_scopes_best_rate_to_eligible_kept_rungs() {
        let mut world = DpEpSplitWorldController::new(4);
        let packeds = [192usize, 256, 384, 512];
        let make_bid = |max_packed: usize| {
            let mut b = DpEpSplitMidpointBid::idle(128, max_packed, true);
            b.submitted_lanes = 128;
            b.total_ceiling = 1024;
            b.first_draft_floor = 256;
            b.rung_count = 4;
            b.packeds[..4].copy_from_slice(&packeds);
            b.expected_at[..4].copy_from_slice(&[192.0, 256.0, 340.0, 460.0]);
            b.delta_e[pair_index(0, 1)] = 64.0;
            b.delta_e[pair_index(0, 2)] = 148.0;
            b.delta_e[pair_index(0, 3)] = 268.0;
            b.delta_e[pair_index(1, 2)] = 84.0;
            b.delta_e[pair_index(1, 3)] = 204.0;
            b.delta_e[pair_index(2, 3)] = 120.0;
            b
        };
        let full_bids: [DpEpSplitMidpointBid; 4] = std::array::from_fn(|_| make_bid(512));
        let lb = spec_load_bucket(512, 128, 4);
        let mut step = 1u64;
        for _ in 0..(packeds.len() * SPLIT_COST_PROBE_SAMPLES) {
            let d = world.elect(&full_bids, step);
            let (emitted, wall_us) = match d.packed {
                512 => (500, 100_000), // 20.0 tok/ms fleet rate when available
                384 => (250, 100_000), // 10.0 tok/ms
                256 => (240, 100_000), // 9.6 tok/ms (within 0.85x of 384, < 0.85x of 512)
                _ => (180, 100_000),
            };
            for r in 0..4 {
                world.record_outcome(
                    r,
                    DpEpSplitRankOutcome {
                        world_step: step,
                        batch: 128,
                        packed: d.packed,
                        submitted_lanes: 128,
                        emitted_tokens: emitted,
                        wall_us,
                        steady: true,
                    },
                );
            }
            step += 1;
        }
        // Mark `256` backed off relative to `512` and stale by exactly one refresh interval.
        world.rung_mut(128, 256, lb).unwrap().refresh_backoff_shift = 2;
        world.rung_mut(128, 256, lb).unwrap().last_used_step = step;
        world.rung_mut(128, 384, lb).unwrap().last_used_step = step + REFRESH_INTERVAL_STEPS;
        world.clear_refresh_counters();

        // Cap eligible rungs at `384` (excluding `512`): `256` (9.6 tok/ms) is within 0.85x of
        // the best *eligible* rung `384` (10.0 tok/ms), so its backoff shift must reset to 0 and
        // it must refresh right on the 64-step tick instead of waiting 256 steps behind frozen `512`.
        let capped_bids: [DpEpSplitMidpointBid; 4] = std::array::from_fn(|_| make_bid(384));
        for offset in 1..REFRESH_INTERVAL_STEPS {
            let d = world.elect(&capped_bids, step + offset);
            assert_ne!(d.reason, SplitVerifyReason::CostCalibration);
        }
        let tick = world.elect(&capped_bids, step + REFRESH_INTERVAL_STEPS);
        assert_eq!(tick.reason, SplitVerifyReason::CostCalibration);
        assert_eq!(tick.packed, 256);
        assert_eq!(
            world.rung_mut(128, 256, lb).unwrap().refresh_backoff_shift,
            0
        );
    }

    #[test]
    fn periodic_refresh_recovers_from_inflated_warm_wall_and_stale_yield_in_one_probe() {
        let mut world = DpEpSplitWorldController::new(4);
        let packeds = [157usize, 192];
        let make_bid = |exp_157: f64, exp_192: f64| {
            let mut b = DpEpSplitMidpointBid::idle(32, 192, true);
            b.submitted_lanes = 30;
            b.total_ceiling = 240;
            b.first_draft_floor = 60;
            b.rung_count = 2;
            b.packeds[..2].copy_from_slice(&packeds);
            b.expected_at[..2].copy_from_slice(&[exp_157, exp_192]);
            b.delta_e[pair_index(0, 1)] = exp_192 - exp_157;
            b
        };
        // Per-rank: 157 emits 120 tok (480 fleet), 192 adds +5.5 tok/rank (+22 fleet = 502).
        // Under a warm host stall: 157 = 99.15 ms, 192 = 105.14 ms (+5.99 ms -> lambda*dT = 29 > 22)
        // plus stale depressed warm yield (440 vs pred 502) keeps 157 winning until refresh.
        let bids: [DpEpSplitMidpointBid; 4] = std::array::from_fn(|_| make_bid(120.0, 125.5));
        let lb = spec_load_bucket(120, 32, 4);
        let mut step = 1u64;
        for _ in 0..(packeds.len() * SPLIT_COST_PROBE_SAMPLES) {
            let d = world.elect(&bids, step);
            let (emitted, wall_us) = match d.packed {
                157 => (120, 99_150),
                192 => (110, 105_140),
                _ => unreachable!(),
            };
            for r in 0..4 {
                world.record_outcome(
                    r,
                    DpEpSplitRankOutcome {
                        world_step: step,
                        batch: 32,
                        packed: d.packed,
                        submitted_lanes: 30,
                        emitted_tokens: emitted,
                        wall_us,
                        steady: true,
                    },
                );
            }
            step += 1;
        }
        for _ in 0..(REFRESH_INTERVAL_STEPS - 1) {
            let d = world.elect(&bids, step);
            assert_eq!(d.packed, 157);
            for r in 0..4 {
                world.record_outcome(
                    r,
                    DpEpSplitRankOutcome {
                        world_step: step,
                        batch: 32,
                        packed: d.packed,
                        submitted_lanes: 30,
                        emitted_tokens: 120,
                        wall_us: 100_160,
                        steady: true,
                    },
                );
            }
            step += 1;
        }
        // Periodic refresh fires on the stale 192 rung with true steady window timing (102.91 ms)
        // and true steady emission (126 tok/rank = 504 fleet).
        let refresh = world.elect(&bids, step);
        assert_eq!(refresh.reason, SplitVerifyReason::CostCalibration);
        assert_eq!(refresh.packed, 192);
        for r in 0..4 {
            world.record_outcome(
                r,
                DpEpSplitRankOutcome {
                    world_step: step,
                    batch: 32,
                    packed: refresh.packed,
                    submitted_lanes: 30,
                    emitted_tokens: 126,
                    wall_us: 102_910,
                    steady: true,
                },
            );
        }
        step += 1;

        let stats_192 = world.rung_mut(32, 192, lb).unwrap();
        assert_eq!(stats_192.median_wall_us(), Some(103_356));
        let next = world.elect(&bids, step);
        assert_eq!(
            next.packed, 192,
            "one steady refresh must overturn warm wall spike and promote 192 immediately"
        );
    }

    #[test]
    fn refresh_backoff_caps_at_256_steps_inside_short_saturated_windows() {
        let mut world = DpEpSplitWorldController::new(4);
        let mut packeds = [0usize; MAX_DP_EP_SPLIT_RUNGS];
        packeds[..2].copy_from_slice(&[512, 768]);
        let mut delta_e = [0.0f64; MAX_DP_EP_SPLIT_PAIRS];
        delta_e[pair_index(0, 1)] = 10.0;
        let mut bid = DpEpSplitMidpointBid::idle(128, 768, true);
        bid.submitted_lanes = 128;
        bid.total_ceiling = 1024;
        bid.first_draft_floor = 256;
        bid.rung_count = 2;
        bid.packeds = packeds;
        bid.delta_e = delta_e;
        let bids = vec![bid; 4];
        let lb = spec_load_bucket(512, 128, 4);
        let mut step = 1u64;
        for &(p, emitted, wall) in &[(768usize, 400usize, 260_000u64), (512, 480, 200_000)] {
            for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                for r in 0..4 {
                    world.record_outcome(
                        r,
                        DpEpSplitRankOutcome {
                            world_step: step,
                            batch: 128,
                            packed: p,
                            submitted_lanes: 128,
                            emitted_tokens: emitted,
                            wall_us: wall,
                            steady: true,
                        },
                    );
                }
                step += 1;
            }
        }
        let mut refresh_steps = Vec::new();
        for s in 1..=900u64 {
            let d = world.elect(&bids, s);
            let (emitted, wall) = if d.packed == 768 {
                refresh_steps.push(s);
                (400, 260_000)
            } else {
                (480, 200_000)
            };
            for r in 0..4 {
                world.record_outcome(
                    r,
                    DpEpSplitRankOutcome {
                        world_step: 1000 + s,
                        batch: 128,
                        packed: d.packed,
                        submitted_lanes: 128,
                        emitted_tokens: emitted,
                        wall_us: wall,
                        steady: true,
                    },
                );
            }
        }
        assert_eq!(
            world.rung_mut(128, 768, lb).unwrap().refresh_backoff_shift,
            MAX_REFRESH_BACKOFF_SHIFT
        );
        assert_eq!(MAX_REFRESH_BACKOFF_SHIFT, 2);
        assert_eq!(refresh_steps, vec![64, 192, 448, 704]);
    }

    #[test]
    fn dp_ep_split_chain_warms_up_chains_15_waves_audits_and_falls_back_on_disagreement() {
        let mut world = DpEpSplitWorldController::new(4);
        let rungs = [384usize, 512, 1024, 2048];
        let mut packeds = [0usize; MAX_DP_EP_SPLIT_RUNGS];
        packeds[..4].copy_from_slice(&rungs);

        let make_bid =
            |submitted: usize, ceiling: usize, floor: usize, d01: f64, d12: f64, d23: f64| {
                let mut delta_e = [0.0f64; MAX_DP_EP_SPLIT_PAIRS];
                delta_e[pair_index(0, 1)] = d01;
                delta_e[pair_index(0, 2)] = d01 + d12;
                delta_e[pair_index(0, 3)] = d01 + d12 + d23;
                delta_e[pair_index(1, 2)] = d12;
                delta_e[pair_index(1, 3)] = d12 + d23;
                delta_e[pair_index(2, 3)] = d23;
                let mut expected_at = [0.0f64; MAX_DP_EP_SPLIT_RUNGS];
                expected_at[0] = submitted as f64 * 1.4;
                expected_at[1] = expected_at[0] + d01;
                expected_at[2] = expected_at[1] + d12;
                expected_at[3] = expected_at[2] + d23;
                let mut bid = DpEpSplitMidpointBid::idle(256, 2048, true);
                bid.submitted_lanes = submitted;
                bid.total_ceiling = ceiling;
                bid.first_draft_floor = floor;
                bid.rung_count = 4;
                bid.packeds = packeds;
                bid.expected_at = expected_at;
                bid.delta_e = delta_e;
                bid
            };

        // 3 active ranks (0..3), 1 idle rank (rank 3, 0 live lanes -> active_mask = 0b0111).
        let active_mask = 0b0111u64;
        let steady_bids = vec![
            make_bid(256, 2048, 384, 90.0, 140.0, 12.0),
            make_bid(256, 2048, 384, 90.0, 140.0, 12.0),
            make_bid(256, 2048, 384, 90.0, 140.0, 12.0),
            DpEpSplitMidpointBid::idle(256, 2048, true),
        ];
        // Calibrate all 4 rungs cleanly so 1024 is strictly optimal (`2048` adds too much latency
        // for only +12 tok/rank).
        let mut step = 1u64;
        for &(p, emitted, wall) in &[
            (384usize, 360usize, 80_000u64),
            (512, 450, 95_000),
            (1024, 590, 115_000),
            (2048, 602, 220_000),
        ] {
            for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                for r in 0..4 {
                    world.record_outcome(
                        r,
                        DpEpSplitRankOutcome {
                            world_step: step,
                            batch: 256,
                            packed: p,
                            submitted_lanes: if r < 3 { 256 } else { 0 },
                            emitted_tokens: if r < 3 { emitted } else { 0 },
                            wall_us: wall,
                            steady: true,
                        },
                    );
                }
                step += 1;
            }
        }
        world.clear_refresh_counters();

        // Warmup requires `SPLIT_CHAIN_WARMUP_STREAK` (3) identical non-probe elections.
        for w in 0..SPLIT_CHAIN_WARMUP_STREAK {
            assert_eq!(
                world.predict_chained_packed(256, 768, active_mask, &rungs, 256, 384, 2048, 2048),
                None,
                "must not chain before warmup streak {w}"
            );
            let d = world.elect(&steady_bids, step);
            assert_eq!(d.packed, 1024);
            assert_eq!(d.reason, SplitVerifyReason::Dinkelbach);
            step += 1;
        }

        // Next `SPLIT_CHAIN_AUDIT_INTERVAL` (15) waves chain back-to-back with retrospective bids
        // submitted by active ranks 0..3 only (idle rank 3 automatically filled).
        for c in 0..SPLIT_CHAIN_AUDIT_INTERVAL {
            let pred =
                world.predict_chained_packed(256, 768, active_mask, &rungs, 256, 384, 2048, 2048);
            assert_eq!(pred, Some(1024), "chained wave {c} must predict 1024");
            assert_eq!(
                world.in_flight_chain_rungs(256, 1024),
                Some((4, 2048, packeds)),
                "in_flight_chain_rungs must expose exact canonical ladder"
            );
            assert_eq!(world.in_flight_chain_rungs(256, 512), None);
            for (r, bid) in steady_bids.iter().enumerate().take(3) {
                world.record_chained_bid(r, bid.clone());
            }
        }

        // Wave 16 forces a periodic midpoint re-audit (`None`).
        assert_eq!(
            world.predict_chained_packed(256, 768, active_mask, &rungs, 256, 384, 2048, 2048),
            None,
            "wave after SPLIT_CHAIN_AUDIT_INTERVAL must force periodic midpoint audit"
        );
        assert_eq!(world.in_flight_chain_rungs(256, 1024), None);

        // One midpoint audit re-arms chaining; then a confidence collapse (0.5x marginal gain)
        // on the retrospective bid immediately triggers fallback on the following wave.
        assert_eq!(world.elect(&steady_bids, step).packed, 1024);
        step += 1;
        assert_eq!(
            world.predict_chained_packed(256, 768, active_mask, &rungs, 256, 384, 2048, 2048),
            Some(1024)
        );
        let collapsed = make_bid(256, 2048, 384, 15.0, 20.0, 2.0);
        for r in 0..3 {
            world.record_chained_bid(r, collapsed.clone());
        }
        assert_eq!(
            world.predict_chained_packed(256, 768, active_mask, &rungs, 256, 384, 2048, 2048),
            None,
            "confidence collapse must trigger immediate fallback to midpoint"
        );
        let (chained_waves, fallbacks) = world.chain_stats();
        assert_eq!(chained_waves, u64::from(SPLIT_CHAIN_AUDIT_INTERVAL) + 1);
        assert_eq!(fallbacks, 1);

        // Re-settle, then verify missing active-rank retrospective bid fails closed.
        for _ in 0..SPLIT_CHAIN_WARMUP_STREAK {
            assert_eq!(world.elect(&steady_bids, step).packed, 1024);
            step += 1;
        }
        assert_eq!(
            world.predict_chained_packed(256, 768, active_mask, &rungs, 256, 384, 2048, 2048),
            Some(1024)
        );
        // Only ranks 0 and 1 report; active rank 2 missing -> fail closed.
        world.record_chained_bid(0, steady_bids[0].clone());
        world.record_chained_bid(1, steady_bids[1].clone());
        assert_eq!(
            world.predict_chained_packed(256, 768, active_mask, &rungs, 256, 384, 2048, 2048),
            None,
            "missing active rank retrospective bid must fail closed"
        );
        assert_eq!(world.chain_stats().1, 2);

        // Re-settle and verify periodic `REFRESH_INTERVAL_STEPS` is never skipped by chaining.
        world.clear_refresh_counters();
        for _ in 0..SPLIT_CHAIN_WARMUP_STREAK {
            assert_eq!(world.elect(&steady_bids, step).packed, 1024);
            step += 1;
        }
        let lb = spec_load_bucket(768, 256, 4);
        let bi = world.bucket_index(256, lb).unwrap();
        world.buckets[bi].steps_since_refresh = REFRESH_INTERVAL_STEPS - 1;
        assert_eq!(
            world.predict_chained_packed(256, 768, active_mask, &rungs, 256, 384, 2048, 2048),
            None,
            "chaining must never skip a scheduled CostCalibration refresh tick"
        );
    }

    #[test]
    fn dp_ep_split_chain_offcard_midpoint_elision_ab_c64_to_c2048() {
        // Off-card deterministic A/B quantifying eliminated DP-EP midpoint syncs/barriers
        // across C64..C2048 (4 ranks) over 120 steady + 15%-churn waves including a mid-run
        // confidence regime shift at wave 60.
        let configs: &[(&str, usize, [usize; 4], [u64; 4])] = &[
            (
                "C64-b16",
                16,
                [32, 48, 80, 128],
                [26_000, 30_000, 36_000, 58_000],
            ),
            (
                "C256-b64",
                64,
                [96, 128, 256, 512],
                [42_000, 48_000, 62_000, 118_000],
            ),
            (
                "C512-b128",
                128,
                [192, 256, 512, 1024],
                [62_000, 72_000, 96_000, 190_000],
            ),
            (
                "C1024-b256",
                256,
                [384, 512, 1024, 2048],
                [88_000, 104_000, 138_000, 275_000],
            ),
            (
                "C2048-b512",
                512,
                [768, 1024, 2048, 4096],
                [140_000, 165_000, 220_000, 440_000],
            ),
        ];
        for &(label, batch, rungs, walls) in configs {
            let mut world = DpEpSplitWorldController::new(4);
            let mut packeds = [0usize; MAX_DP_EP_SPLIT_RUNGS];
            packeds[..4].copy_from_slice(&rungs);
            let max_p = rungs[3];

            let mut step = 1u64;
            for (ri, (&p, &w)) in rungs.iter().zip(walls.iter()).enumerate() {
                let emitted = match ri {
                    0 => batch + batch / 2,
                    1 => batch * 2,
                    2 => batch * 3,
                    _ => batch * 3 + batch / 16,
                };
                for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                    for r in 0..4 {
                        world.record_outcome(
                            r,
                            DpEpSplitRankOutcome {
                                world_step: step,
                                batch,
                                packed: p,
                                submitted_lanes: batch,
                                emitted_tokens: emitted,
                                wall_us: w,
                                steady: true,
                            },
                        );
                    }
                    step += 1;
                }
            }
            world.clear_refresh_counters();

            let build_bids = |high_conf: bool| -> Vec<DpEpSplitMidpointBid> {
                let (d01, d12, d23) = if high_conf {
                    (batch as f64 * 0.5, batch as f64 * 1.0, batch as f64 * 0.06)
                } else {
                    (
                        batch as f64 * 0.08,
                        batch as f64 * 0.06,
                        batch as f64 * 0.02,
                    )
                };
                let mut delta_e = [0.0f64; MAX_DP_EP_SPLIT_PAIRS];
                delta_e[pair_index(0, 1)] = d01;
                delta_e[pair_index(0, 2)] = d01 + d12;
                delta_e[pair_index(0, 3)] = d01 + d12 + d23;
                delta_e[pair_index(1, 2)] = d12;
                delta_e[pair_index(1, 3)] = d12 + d23;
                delta_e[pair_index(2, 3)] = d23;
                let mut expected_at = [0.0f64; MAX_DP_EP_SPLIT_RUNGS];
                expected_at[0] = batch as f64 * 1.4;
                expected_at[1] = expected_at[0] + d01;
                expected_at[2] = expected_at[1] + d12;
                expected_at[3] = expected_at[2] + d23;
                let mut bid = DpEpSplitMidpointBid::idle(batch, max_p, true);
                bid.submitted_lanes = batch;
                bid.total_ceiling = max_p;
                bid.first_draft_floor = rungs[0];
                bid.rung_count = 4;
                bid.packeds = packeds;
                bid.expected_at = expected_at;
                bid.delta_e = delta_e;
                vec![bid; 4]
            };

            let total_waves = 120usize;
            let mut midpoint_barriers = 0usize;
            let mut chained = 0usize;
            for wave in 0..total_waves {
                let high_conf = wave < 60;
                let bids = build_bids(high_conf);
                if let Some(_settled) = world.predict_chained_packed(
                    batch,
                    batch * 4,
                    0b1111,
                    &rungs,
                    batch,
                    rungs[0],
                    max_p,
                    max_p,
                ) {
                    chained += 1;
                    for (r, bid) in bids.into_iter().enumerate() {
                        world.record_chained_bid(r, bid);
                    }
                } else {
                    midpoint_barriers += 1;
                    let _ = world.elect(&bids, step);
                    step += 1;
                }
            }
            let elision_pct = 100.0 * chained as f64 / total_waves as f64;
            let (_, fallbacks) = world.chain_stats();
            println!(
                "DpEpSplitChain A/B [{label}]: baseline_midpoints={total_waves} -> chained_midpoints={midpoint_barriers} (chained={chained}/{total_waves}, elision={elision_pct:.1}%, regime_fallbacks={fallbacks})"
            );
            assert!(
                elision_pct >= 80.0,
                "{label} expected >=80% midpoint barrier elision across 120 waves with regime shift, got {elision_pct:.1}%"
            );
            assert!(
                fallbacks >= 1,
                "{label} must detect the wave-60 regime shift via retrospective audit"
            );
        }
    }

    #[test]
    fn dp_ep_split_midpoint_abort_resets_settled_chain_state() {
        let progress = ProgressClock::new(4);
        let state = DpEpSplitMidpointState::new(4, Duration::from_secs(1), progress);
        let rungs = [128usize, 256, 384, 512];
        let batch = 64usize;
        let max_p = 512usize;

        let make_bid = |lanes: usize| {
            let mut bid = DpEpSplitMidpointBid {
                batch,
                max_packed: max_p,
                submitted_lanes: lanes,
                total_ceiling: lanes * 8,
                first_draft_floor: lanes * 2,
                eligible: true,
                rung_count: rungs.len(),
                packeds: [0; MAX_DP_EP_SPLIT_RUNGS],
                expected_at: [0.0; MAX_DP_EP_SPLIT_RUNGS],
                delta_e: [0.0; MAX_DP_EP_SPLIT_PAIRS],
                step_key: 0,
                controller: None,
            };
            bid.packeds[..rungs.len()].copy_from_slice(&rungs);
            for (u, &p) in rungs.iter().enumerate() {
                bid.expected_at[u] = lanes as f64 * (1.0 + 0.5 * (p as f64 / lanes as f64));
            }
            for u in 0..rungs.len() {
                for v in (u + 1)..rungs.len() {
                    bid.delta_e[pair_index(u, v)] =
                        (bid.expected_at[v] - bid.expected_at[u]).max(0.0);
                }
            }
            bid
        };

        // Seed rung timings so the controller exits CostCalibration into RateOptimal,
        // then warm up until the multi-rung bucket settles and `predict_chained_packed` chains.
        let mut step = 1u64;
        let walls = [12_000u64, 15_000, 19_000, 26_000];
        {
            let mut ctrl = state.controller.lock().unwrap();
            for (ri, (&p, &w)) in rungs.iter().zip(walls.iter()).enumerate() {
                let emitted = match ri {
                    0 => batch + batch / 2,
                    1 => batch * 2,
                    2 => batch * 3,
                    _ => batch * 3 + batch / 16,
                };
                for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                    for r in 0..4 {
                        ctrl.record_outcome(
                            r,
                            DpEpSplitRankOutcome {
                                world_step: step,
                                batch,
                                packed: p,
                                submitted_lanes: batch,
                                emitted_tokens: emitted,
                                wall_us: w,
                                steady: true,
                            },
                        );
                    }
                    step += 1;
                }
            }
            ctrl.clear_refresh_counters();
        }
        for _ in 0..SPLIT_CHAIN_WARMUP_STREAK + 6 {
            let bids = [
                make_bid(batch),
                make_bid(batch),
                make_bid(batch),
                make_bid(batch),
            ];
            let decision = {
                let mut ctrl = state.controller.lock().unwrap();
                ctrl.elect(&bids, step)
            };
            let _ = decision;
            step += 1;
        }
        assert!(
            state
                .predict_chained_packed(
                    batch,
                    batch * 4,
                    0b1111,
                    &rungs,
                    batch,
                    batch * 2,
                    max_p,
                    max_p
                )
                .is_some(),
            "settled DP-EP split bucket must chain before abort"
        );

        // Abort must immediately clear `SplitChainState` (settled/streak/baseline/in_flight)
        // so a subsequent `predict_chained_packed` returns `None` instead of reusing a stale
        // pre-abort settled signature.
        state.abort(0, "simulated world abort");
        assert!(
            state
                .predict_chained_packed(
                    batch,
                    batch * 4,
                    0b1111,
                    &rungs,
                    batch,
                    batch * 2,
                    max_p,
                    max_p
                )
                .is_none(),
            "post-abort predict_chained_packed must return None and re-enter midpoint election"
        );
    }

    #[test]
    fn chained_waves_update_live_telemetry_yield_and_escape_saturated_p512_to_p768() {
        // Models the live 4x225 B=256 scenario inside load_bucket=4 (769..1024 fleet lanes):
        // - `P=512` settles at L=195/rank (`fleet_lanes=780`) when marginal gain to `P=768`
        //   is still below the Dinkelbach upgrade threshold (`~145 ms` vs `~190 ms`).
        // - As concurrency ramps to L=225/rank (`fleet_lanes=900`, STILL load_bucket=4),
        //   `P=512` saturates (~496/512 rows/rank = ~3,420 tok/s/rank) while `P=768` gains
        //   surplus throughput (~695 tok/rank in 190 ms = ~3,658 tok/s/rank, +7.0%).
        // - Chained waves must keep `steady_samples`, `wall_ring`, `rate`, and `yield_scale`
        //   continuously updated via `record_outcome` + `record_chained_bid`, break out of the
        //   stale `P=512` chain immediately on the calibrated Dinkelbach upgrade check, and
        //   elect `P=768`.
        let mut world = DpEpSplitWorldController::new(4);
        let rungs = [512usize, 768, 1024];
        let mut packeds = [0usize; MAX_DP_EP_SPLIT_RUNGS];
        packeds[..3].copy_from_slice(&rungs);
        let active_mask = 0b1111u64;
        let lb = spec_load_bucket(780, 256, 4);
        assert_eq!(lb, spec_load_bucket(900, 256, 4));

        // Calibrate all 3 rungs at L=195/rank: P512=145ms (440 tok/rank -> 3,034 tok/s/rank),
        // P768=190ms (550 tok/rank -> 2,895 tok/s/rank), P1024=245ms (590 tok/rank).
        let mut step = 1u64;
        for &(p, wall, emitted) in &[
            (512usize, 145_000u64, 440usize),
            (768, 190_000, 550),
            (1024, 245_000, 590),
        ] {
            for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                for r in 0..4 {
                    world.record_outcome(
                        r,
                        DpEpSplitRankOutcome {
                            world_step: step,
                            batch: 256,
                            packed: p,
                            submitted_lanes: 195,
                            emitted_tokens: emitted,
                            wall_us: wall,
                            steady: true,
                        },
                    );
                }
                step += 1;
            }
        }
        world.clear_refresh_counters();

        let build_bid = |lanes: usize, exp512: f64, d512_768: f64, d768_1024: f64| {
            let mut expected_at = [0.0f64; MAX_DP_EP_SPLIT_RUNGS];
            expected_at[0] = exp512;
            expected_at[1] = exp512 + d512_768;
            expected_at[2] = expected_at[1] + d768_1024;
            let mut delta_e = [0.0f64; MAX_DP_EP_SPLIT_PAIRS];
            delta_e[pair_index(0, 1)] = d512_768;
            delta_e[pair_index(0, 2)] = d512_768 + d768_1024;
            delta_e[pair_index(1, 2)] = d768_1024;
            let mut bid = DpEpSplitMidpointBid::idle(256, 1024, true);
            bid.submitted_lanes = lanes;
            bid.total_ceiling = lanes * 6;
            bid.first_draft_floor = lanes * 2;
            bid.rung_count = 3;
            bid.packeds = packeds;
            bid.expected_at = expected_at;
            bid.delta_e = delta_e;
            bid
        };

        // Warm up at L=195/rank where d512->768 = 110 tok/rank < lambda * 45ms (~136 tok/rank).
        let low_load_bids = vec![build_bid(195, 440.0, 110.0, 40.0); 4];
        for _ in 0..SPLIT_CHAIN_WARMUP_STREAK {
            let d = world.elect(&low_load_bids, step);
            assert_eq!(d.packed, 512);
            for r in 0..4 {
                world.record_outcome(
                    r,
                    DpEpSplitRankOutcome {
                        world_step: step,
                        batch: 256,
                        packed: 512,
                        submitted_lanes: 195,
                        emitted_tokens: 440,
                        wall_us: 145_000,
                        steady: true,
                    },
                );
            }
            step += 1;
        }

        // Chained steady waves at L=195 must stay chained and keep updating telemetry + yield_scale.
        let samples_before = world.steady_samples(256, 512, lb);
        for c in 0..4u64 {
            assert_eq!(
                world.predict_chained_packed(256, 780, active_mask, &rungs, 195, 390, 1170, 1024),
                Some(512),
                "steady chained wave {c} must keep P=512"
            );
            for (r, bid) in low_load_bids.iter().enumerate() {
                world.record_chained_bid(r, bid.clone());
            }
            for r in 0..4 {
                world.record_outcome(
                    r,
                    DpEpSplitRankOutcome {
                        world_step: step,
                        batch: 256,
                        packed: 512,
                        submitted_lanes: 195,
                        emitted_tokens: 452,
                        wall_us: 146_000,
                        steady: true,
                    },
                );
            }
            step += 1;
        }
        assert_eq!(
            world.steady_samples(256, 512, lb),
            samples_before + 4,
            "every chained wave must record steady wall/rate samples"
        );
        assert_eq!(
            world.median_wall_us(256, 512, lb),
            Some(146_000),
            "chained outcomes must refresh median wall_us"
        );
        assert!(
            world.rung_mut(256, 512, lb).unwrap().yield_scale() > 1.0,
            "chained outcomes must keep yield_scale live using retrospective bids"
        );

        // Now load ramps to L=225/rank (`fleet_lanes=900`, still load_bucket=4):
        // P=512 is 97%-saturated (`496` tok/rank) while P=768 offers `+199` tok/rank
        // (1.81x base_gain — below the crude 2.0x surge heuristic, yet strictly beating
        // `lambda * 44ms` under calibrated Dinkelbach).
        let sat_bids = vec![build_bid(225, 496.0, 199.0, 65.0); 4];
        assert_eq!(
            world.predict_chained_packed(256, 900, active_mask, &rungs, 225, 450, 1350, 1024),
            Some(512),
            "first wave of saturation executes current settled chain"
        );
        for (r, bid) in sat_bids.iter().enumerate() {
            world.record_chained_bid(r, bid.clone());
        }
        for r in 0..4 {
            world.record_outcome(
                r,
                DpEpSplitRankOutcome {
                    world_step: step,
                    batch: 256,
                    packed: 512,
                    submitted_lanes: 225,
                    emitted_tokens: 496,
                    wall_us: 146_000,
                    steady: true,
                },
            );
        }
        step += 1;

        // Very next wave must break out of the stale P=512 chain immediately and elect P=768.
        assert_eq!(
            world.predict_chained_packed(256, 900, active_mask, &rungs, 225, 450, 1350, 1024),
            None,
            "calibrated Dinkelbach audit must break stale P=512 chain immediately on saturation"
        );
        let upgraded = world.elect(&sat_bids, step);
        assert_eq!(
            upgraded.packed, 768,
            "midpoint election must escape saturated P=512 up to P=768"
        );
    }

    #[test]
    fn lockfree_chain_snapshot_seqlock_concurrent_readers_never_observe_torn_rungs() {
        use std::sync::atomic::AtomicBool;
        let progress = ProgressClock::new(4);
        let state = Arc::new(DpEpSplitMidpointState::new(
            4,
            Duration::from_secs(1),
            progress,
        ));
        let rungs = [256usize, 512, 768, 1024];
        let batch = 256usize;
        let max_p = 1024usize;
        let bid = {
            let mut b = DpEpSplitMidpointBid {
                eligible: true,
                batch,
                max_packed: max_p,
                submitted_lanes: 128,
                total_ceiling: 1024,
                first_draft_floor: 256,
                rung_count: rungs.len(),
                packeds: [0; MAX_DP_EP_SPLIT_RUNGS],
                expected_at: [0.0; MAX_DP_EP_SPLIT_RUNGS],
                delta_e: [0.0; MAX_DP_EP_SPLIT_PAIRS],
                step_key: 0,
                controller: None,
            };
            b.packeds[..4].copy_from_slice(&rungs);
            b.expected_at[..4].copy_from_slice(&[240.0, 380.0, 405.0, 415.0]);
            b.delta_e[pair_index(0, 1)] = 140.0;
            b.delta_e[pair_index(0, 2)] = 165.0;
            b.delta_e[pair_index(0, 3)] = 175.0;
            b.delta_e[pair_index(1, 2)] = 25.0;
            b.delta_e[pair_index(1, 3)] = 35.0;
            b.delta_e[pair_index(2, 3)] = 10.0;
            b
        };
        let bids = [bid.clone(), bid.clone(), bid.clone(), bid.clone()];
        let mut step = 1u64;
        {
            let mut w = state.controller.lock().unwrap();
            for (&p, &wall) in rungs.iter().zip(&[70_000u64, 95_000, 145_000, 210_000]) {
                for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                    for r in 0..4 {
                        w.record_outcome(
                            r,
                            DpEpSplitRankOutcome {
                                world_step: step,
                                batch,
                                packed: p,
                                submitted_lanes: 128,
                                emitted_tokens: 350,
                                wall_us: wall,
                                steady: true,
                            },
                        );
                    }
                    step += 1;
                }
            }
            w.clear_refresh_counters();
            for _ in 0..SPLIT_CHAIN_WARMUP_STREAK + 1 {
                let _ = w.elect(&bids, step);
                step += 1;
            }
        }

        let ready = Arc::new(std::sync::Barrier::new(5));
        let stop = Arc::new(AtomicBool::new(false));
        let readers_sampled = Arc::new(AtomicUsize::new(0));
        let mut readers = Vec::new();
        for _ in 0..4 {
            let st = Arc::clone(&state);
            let done = Arc::clone(&stop);
            let bar = Arc::clone(&ready);
            let sampled = Arc::clone(&readers_sampled);
            readers.push(std::thread::spawn(move || {
                bar.wait();
                let mut seen_some = 0usize;
                let mut seen_none = 0usize;
                let mut reported = false;
                while !done.load(Ordering::Acquire) {
                    match st.in_flight_chain_rungs(batch, 512) {
                        Some((rc, mp, ps)) => {
                            assert_eq!(rc, 4);
                            assert_eq!(mp, max_p);
                            assert_eq!(&ps[..4], &rungs);
                            seen_some += 1;
                        }
                        None => {
                            seen_none += 1;
                        }
                    }
                    assert_eq!(st.in_flight_chain_rungs(batch, 768), None);
                    if !reported {
                        reported = true;
                        sampled.fetch_add(1, Ordering::Release);
                    }
                }
                (seen_some, seen_none)
            }));
        }

        ready.wait();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut iter = 0usize;
        while iter < 1_000
            || (readers_sampled.load(Ordering::Acquire) < 4 && std::time::Instant::now() < deadline)
        {
            {
                let mut w = state.controller.lock().unwrap();
                for b in &mut w.buckets {
                    b.steps_since_refresh = 0;
                    b.chain.chained_since_audit = 0;
                }
            }
            let p = state.predict_chained_packed(batch, 512, 0b1111, &rungs, 128, 256, 1024, max_p);
            assert_eq!(p, Some(512));
            assert_eq!(
                state.in_flight_chain_rungs(batch, 512).map(|(rc, mp, ps)| (
                    rc,
                    mp,
                    ps[..4].to_vec()
                )),
                Some((4, max_p, rungs.to_vec()))
            );
            for (r, b) in bids.iter().enumerate() {
                state.record_chained_bid(r, b.clone());
            }
            state.audit_in_flight_chain();
            assert_eq!(state.in_flight_chain_rungs(batch, 512), None);
            iter += 1;
        }

        stop.store(true, Ordering::Release);
        for h in readers {
            let (s, n) = h.join().unwrap();
            assert!(s + n > 0);
        }
    }

    #[test]
    #[ignore = "CPU microbenchmark; run with --release -- --ignored --nocapture"]
    fn split_depth_and_dp_ep_perf_bench() {
        use crate::mtp_serve::split_depth::SplitLaneOutcome;
        use crate::mtp_serve::NamedSpecGraph;
        use ember_core::mtp::SpecGraph;

        fn bench5<F: FnMut() -> u64>(label: &str, iters: usize, mut f: F) {
            // Warmup
            let mut sink = 0u64;
            for _ in 0..(iters / 10).max(5) {
                sink ^= std::hint::black_box(f());
            }
            let mut runs = [0.0f64; 5];
            for slot in &mut runs {
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    sink ^= std::hint::black_box(f());
                }
                *slot = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            }
            runs.sort_by(|a, b| a.total_cmp(b));
            eprintln!(
                "BENCH {:48} median={:8.3} us  runs=[{:.2}, {:.2}, {:.2}, {:.2}, {:.2}] (sink={sink})",
                label, runs[2], runs[0], runs[1], runs[2], runs[3], runs[4]
            );
        }

        let make_verifiers = |batch: usize, packeds: &[usize]| -> Vec<NamedSpecGraph> {
            packeds
                .iter()
                .map(|&packed| NamedSpecGraph {
                    name: format!("packed-verify{batch}x8-drafts7-tokens{packed}"),
                    graph: SpecGraph {
                        batch,
                        drafts: 7,
                        width: 8,
                        packed,
                    },
                    device_prefix: true,
                    draft_bindings: false,
                    state_rows_per_request: 8,
                    draft_cursor_lag: Some(0),
                })
                .collect()
        };

        let make_confs = |n: usize, zero_half: bool| -> Vec<[f32; 7]> {
            let mut x = 0x9e37_79b9_7f4a_7c15u64;
            (0..n)
                .map(|i| {
                    let mut c = [0.0f32; 7];
                    for (d, slot) in c.iter_mut().enumerate() {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        if zero_half && i % 2 == 0 && d >= 2 {
                            *slot = 0.0;
                        } else if i % 17 == 0 {
                            *slot = 0.85;
                        } else {
                            *slot = 0.25 + ((x & 0xffff) as f32 / 65535.0) * 0.73;
                        }
                    }
                    c
                })
                .collect()
        };

        // Train a warm SplitDepthController with 2,048 populated slots (simulating post-peak server).
        let mut warm_ctrl = SplitDepthController::new();
        let train_confs = make_confs(2048, false);
        let init_outcomes: Vec<SplitLaneOutcome<'_>> = (0..2048)
            .map(|s| SplitLaneOutcome {
                slot: s,
                generation: 1,
                offered: 7,
                accepted: (s % 7) + 1,
                confidence: &train_confs[s],
                survival: None,
            })
            .collect();
        for _ in 0..4 {
            warm_ctrl.observe_round(64, 256, 1_200, 60, 14_000, true, 160, &init_outcomes);
        }

        // 1. causal_rung_matrix across L=16, 64, 256, 512, and zero-tail L=256
        for (label, n, packeds, zero_half, iters) in [
            (
                "causal_rung_matrix L=16 K=5",
                16usize,
                &[17usize, 28, 47, 78, 128][..],
                false,
                2000usize,
            ),
            (
                "causal_rung_matrix L=64 K=7",
                64,
                &[65, 128, 192, 256, 320, 384, 512],
                false,
                500,
            ),
            (
                "causal_rung_matrix L=256 K=10",
                256,
                &[257, 384, 512, 640, 768, 1024, 1280, 1536, 1792, 2048],
                false,
                100,
            ),
            (
                "causal_rung_matrix L=512 K=8",
                512,
                &[512, 768, 1024, 1536, 2048, 2560, 3072, 4096],
                false,
                40,
            ),
            (
                "causal_rung_matrix L=256 K=8 zero_tail",
                256,
                &[256, 384, 512, 768, 1024, 1280, 1536, 2048],
                true,
                120,
            ),
        ] {
            let confs = make_confs(n, zero_half);
            let lanes: Vec<SplitLaneInput<'_>> = (0..n)
                .map(|i| SplitLaneInput {
                    slot: i,
                    generation: 1,
                    ceiling: 8,
                    confidence: &confs[i],
                })
                .collect();
            bench5(label, iters, || {
                let (e, d) = warm_ctrl.causal_rung_matrix_with_floor(&lanes, packeds, Some(0));
                e[0].to_bits() ^ d[0].to_bits() ^ d[packeds.len()].to_bits()
            });
        }

        // 2. choose_verify_graph (Dinkelbach stopping rule + CeilingCap)
        for (label, n, packeds, ceiling, iters) in [
            (
                "choose_verify_graph L=64 K=7 dinkelbach",
                64usize,
                &[64usize, 128, 192, 256, 320, 384, 512][..],
                8usize,
                600usize,
            ),
            (
                "choose_verify_graph L=256 K=8 dinkelbach",
                256,
                &[256, 384, 512, 768, 1024, 1280, 1536, 2048],
                8,
                120,
            ),
            (
                "choose_verify_graph L=512 K=8 dinkelbach",
                512,
                &[512, 768, 1024, 1536, 2048, 2560, 3072, 4096],
                8,
                60,
            ),
            (
                "choose_verify_graph L=256 CeilingCap",
                256,
                &[256, 512, 1024, 2048],
                1,
                500,
            ),
            (
                "choose_verify_graph L=256 SingleCand P=1024",
                256,
                &[1024],
                8,
                300,
            ),
        ] {
            let mut ctrl = warm_ctrl.clone();
            let graphs = make_verifiers(n, packeds);
            let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
            for (i, &p) in packeds.iter().enumerate() {
                let v_us = 10_000 + (i as u64) * 8_000;
                for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                    ctrl.observe_round(n, p, 1_200, 60, v_us, true, n * 3, &[]);
                }
            }
            let confs = make_confs(n, false);
            let lanes: Vec<SplitLaneInput<'_>> = (0..n)
                .map(|i| SplitLaneInput {
                    slot: i,
                    generation: 1,
                    ceiling,
                    confidence: &confs[i],
                })
                .collect();
            bench5(label, iters, || {
                let c = ctrl.choose_verify_graph(n, &lanes, &refs);
                (c.packed as u64) ^ c.expected_emitted.to_bits()
            });
        }

        // 3. observe_round_with_host after 2,048 peak populated slots
        for (label, active_n, iters) in [
            (
                "observe_round_with_host active=16 peak=2048",
                16usize,
                400usize,
            ),
            ("observe_round_with_host active=64 peak=2048", 64, 400),
            ("observe_round_with_host active=256 peak=2048", 256, 200),
        ] {
            let mut ctrl = warm_ctrl.clone();
            let confs = make_confs(active_n, false);
            let outcomes: Vec<SplitLaneOutcome<'_>> = (0..active_n)
                .map(|i| SplitLaneOutcome {
                    slot: i,
                    generation: 1,
                    offered: 7,
                    accepted: (i % 6) + 1,
                    confidence: &confs[i],
                    survival: None,
                })
                .collect();
            bench5(label, iters, || {
                ctrl.observe_round_with_host(
                    active_n,
                    active_n * 4,
                    1_200,
                    60,
                    14_000,
                    100,
                    true,
                    active_n * 3,
                    &outcomes,
                );
                ctrl.estimated_total_us(active_n, active_n * 4).to_bits()
            });
        }

        // 4. DpEpSplitWorldController & DpEpSplitMidpointState chain audit + lock-free rungs check
        {
            let progress = ProgressClock::new(4);
            let state = DpEpSplitMidpointState::new(4, Duration::from_secs(1), progress);
            let rungs = [256usize, 512, 768, 1024];
            let batch = 256usize;
            let max_p = 1024usize;
            let bid = {
                let mut b = DpEpSplitMidpointBid {
                    eligible: true,
                    batch,
                    max_packed: max_p,
                    submitted_lanes: 128,
                    total_ceiling: 1024,
                    first_draft_floor: 256,
                    rung_count: rungs.len(),
                    packeds: [0; MAX_DP_EP_SPLIT_RUNGS],
                    expected_at: [0.0; MAX_DP_EP_SPLIT_RUNGS],
                    delta_e: [0.0; MAX_DP_EP_SPLIT_PAIRS],
                    step_key: 0,
                    controller: None,
                };
                b.packeds[..4].copy_from_slice(&rungs);
                b.expected_at[..4].copy_from_slice(&[240.0, 380.0, 405.0, 415.0]);
                b.delta_e[pair_index(0, 1)] = 140.0;
                b.delta_e[pair_index(0, 2)] = 165.0;
                b.delta_e[pair_index(0, 3)] = 175.0;
                b.delta_e[pair_index(1, 2)] = 25.0;
                b.delta_e[pair_index(1, 3)] = 35.0;
                b.delta_e[pair_index(2, 3)] = 10.0;
                b
            };
            let bids = [bid.clone(), bid.clone(), bid.clone(), bid.clone()];
            let mut step = 1u64;
            {
                let mut w = state.controller.lock().unwrap();
                for (&p, &wall) in rungs.iter().zip(&[70_000u64, 95_000, 145_000, 210_000]) {
                    for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                        for r in 0..4 {
                            w.record_outcome(
                                r,
                                DpEpSplitRankOutcome {
                                    world_step: step,
                                    batch,
                                    packed: p,
                                    submitted_lanes: 128,
                                    emitted_tokens: 350,
                                    wall_us: wall,
                                    steady: true,
                                },
                            );
                        }
                        step += 1;
                    }
                }
                w.clear_refresh_counters();
                for _ in 0..SPLIT_CHAIN_WARMUP_STREAK + 1 {
                    let _ = w.elect(&bids, step);
                    step += 1;
                }
            }

            bench5(
                "dp_ep in_flight_chain_rungs (no chain active)",
                50_000,
                || u64::from(state.in_flight_chain_rungs(batch, 512).is_some()),
            );

            bench5("dp_ep predict+record_4+audit chained cycle", 5_000, || {
                // Keep refresh & audit counters steady for tight cycle benchmark
                {
                    let mut w = state.controller.lock().unwrap();
                    for b in &mut w.buckets {
                        b.steps_since_refresh = 0;
                        b.chain.chained_since_audit = 0;
                    }
                }
                let p = state
                    .predict_chained_packed(batch, 512, 0b1111, &rungs, 128, 256, 1024, max_p)
                    .unwrap_or(0);
                let hit = u64::from(state.in_flight_chain_rungs(batch, p).is_some());
                for (r, b) in bids.iter().enumerate() {
                    state.record_chained_bid(r, b.clone());
                }
                state.audit_in_flight_chain();
                (p as u64) ^ hit
            });
        }
    }
}
