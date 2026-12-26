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
mod tests;
