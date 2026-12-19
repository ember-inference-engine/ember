//! Out-of-line recycled-slab storage for per-rank DP-EP speculative lane
//! hazards (`DpEpLaneHazard` / `DpEpLaneHazards`) and single-pass summaries.

use std::cell::RefCell;
use std::sync::{Mutex, OnceLock};

use super::{MAX_INLINE_DRAFTS, MAX_INLINE_SPEC_LANES};

/// Compact per-lane survival state carried in [`crate::rank_group::DpEpRankStepReport`].
///
/// Keeps fused (`packed-speculative*`) and split (`packed-verify*`) lane
/// ceilings and survival histories disjoint inside the same entry so an
/// unmasked rank in a mixed masked/unmasked wave never leaks fused priors into
/// a peer-triggered split election (or split priors into a fused election),
/// while scanning live lanes only once per rank per step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct DpEpLaneHazard {
    /// Legal token ceiling for this lane on the covering fused speculative
    /// batch (`1..=width`, clamped to `u8::MAX`).
    pub(crate) ceiling: u8,
    /// Decayed sum of accepted drafts for this lane on fused steps.
    pub(crate) succ: f32,
    /// Decayed sum of tested draft trials `min(offered, accepted + 1)` on fused steps.
    pub(crate) trials: f32,
    /// Legal token ceiling for this lane on the covering split verifier batch
    /// (`1..=width`, clamped to `u8::MAX`).
    pub(crate) split_ceiling: u8,
    /// Decayed sum of accepted drafts for this lane on split steps.
    pub(crate) split_succ: f32,
    /// Decayed sum of tested draft trials `min(offered, accepted + 1)` on split steps.
    pub(crate) split_trials: f32,
}

impl DpEpLaneHazard {
    #[inline]
    pub(crate) fn ceiling_for(&self, split: bool) -> usize {
        usize::from(if split {
            self.split_ceiling
        } else {
            self.ceiling
        })
    }

    #[inline]
    pub(crate) fn stats_for(&self, split: bool) -> (f32, f32) {
        if split {
            (self.split_succ, self.split_trials)
        } else {
            (self.succ, self.trials)
        }
    }

    #[cfg(test)]
    pub(crate) const fn fused(ceiling: u8, succ: f32, trials: f32) -> Self {
        Self {
            ceiling,
            succ,
            trials,
            split_ceiling: 0,
            split_succ: 0.0,
            split_trials: 0.0,
        }
    }

    #[cfg(test)]
    pub(crate) const fn split(ceiling: u8, succ: f32, trials: f32) -> Self {
        Self {
            ceiling: 0,
            succ: 0.0,
            trials: 0.0,
            split_ceiling: ceiling,
            split_succ: succ,
            split_trials: trials,
        }
    }
}

const HAZARD_SLAB_MIN_CAP: usize = MAX_INLINE_SPEC_LANES;
const HAZARD_SLAB_MAX_RETAIN_CAP: usize = MAX_INLINE_SPEC_LANES * 4;
const HAZARD_TLS_MAX_SLABS: usize = 4;
const HAZARD_GLOBAL_MAX_SLABS: usize = 16;

thread_local! {
    static HAZARD_SLAB_TLS: RefCell<Vec<Vec<DpEpLaneHazard>>> = const { RefCell::new(Vec::new()) };
}

fn hazard_slab_global() -> &'static Mutex<Vec<Vec<DpEpLaneHazard>>> {
    static POOL: OnceLock<Mutex<Vec<Vec<DpEpLaneHazard>>>> = OnceLock::new();
    POOL.get_or_init(|| Mutex::new(Vec::with_capacity(HAZARD_GLOBAL_MAX_SLABS)))
}

fn take_hazard_slab() -> Vec<DpEpLaneHazard> {
    if let Ok(Some(buf)) = HAZARD_SLAB_TLS.try_with(|cell| cell.borrow_mut().pop()) {
        return buf;
    }
    if let Ok(mut global) = hazard_slab_global().lock() {
        if let Some(buf) = global.pop() {
            return buf;
        }
    }
    Vec::with_capacity(HAZARD_SLAB_MIN_CAP)
}

fn return_hazard_slab(mut buf: Vec<DpEpLaneHazard>) {
    let cap = buf.capacity();
    if cap == 0 || cap > HAZARD_SLAB_MAX_RETAIN_CAP {
        return;
    }
    buf.clear();
    let mut slot = Some(buf);
    let _ = HAZARD_SLAB_TLS.try_with(|cell| {
        let mut local = cell.borrow_mut();
        if local.len() < HAZARD_TLS_MAX_SLABS {
            if let Some(b) = slot.take() {
                local.push(b);
            }
        }
    });
    if let Some(buf) = slot {
        if let Ok(mut global) = hazard_slab_global().lock() {
            if global.len() < HAZARD_GLOBAL_MAX_SLABS {
                global.push(buf);
            }
        }
    }
}

/// Compact (`24 B`), single-contiguous list of ready-lane survival inputs.
///
/// Storing the hazard slice out-of-line in a recycled slab shrinks
/// [`crate::rank_group::DpEpRankStepReport`] from `13,160 B` to `864 B`
/// (`15.2×` smaller; `823 → 54` cache lines moved across 4 ranks per lockstep
/// barrier) and eliminates 12 KiB of per-step stack zeroing on
/// empty/prefill/low-C waves while staying allocation-free in steady state.
#[derive(Debug, Default)]
pub(crate) struct DpEpLaneHazards {
    items: Vec<DpEpLaneHazard>,
}

impl Clone for DpEpLaneHazards {
    fn clone(&self) -> Self {
        if self.items.is_empty() {
            return Self::default();
        }
        let mut items = take_hazard_slab();
        items.extend_from_slice(&self.items);
        Self { items }
    }
}

impl Drop for DpEpLaneHazards {
    fn drop(&mut self) {
        if self.items.capacity() > 0 {
            let buf = std::mem::take(&mut self.items);
            return_hazard_slab(buf);
        }
    }
}

impl DpEpLaneHazards {
    #[inline]
    pub(crate) fn push(&mut self, item: DpEpLaneHazard) {
        if self.items.capacity() == 0 {
            self.items = take_hazard_slab();
        }
        self.items.push(item);
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[DpEpLaneHazard] {
        &self.items
    }

    #[cfg(test)]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [DpEpLaneHazard] {
        &mut self.items
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.items.len()
    }

    #[inline]
    pub(crate) fn len_for(&self, split: bool) -> usize {
        self.items
            .iter()
            .filter(|h| h.ceiling_for(split) > 0)
            .count()
    }

    #[cfg(test)]
    pub(crate) fn iter(&self) -> impl Iterator<Item = &DpEpLaneHazard> {
        self.items.iter()
    }

    #[cfg(test)]
    pub(crate) fn total_demand(&self, width: usize) -> usize {
        self.total_demand_for(width, false)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn total_demand_for(&self, width: usize, split: bool) -> usize {
        self.items
            .iter()
            .map(|h| h.ceiling_for(split).min(width))
            .sum()
    }

    /// Single-pass ceiling-only `(demand, active_lanes)` scan used on
    /// midpoint-aware paths that skip per-lane survival water-filling.
    #[inline]
    pub(super) fn demand_and_len_for(&self, width: usize, split: bool) -> (usize, usize) {
        let mut demand = 0usize;
        let mut lanes = 0usize;
        for h in &self.items {
            let ceiling = h.ceiling_for(split);
            if ceiling != 0 {
                lanes += 1;
                demand += ceiling.min(width);
            }
        }
        (demand, lanes)
    }

    /// Single-pass per-rank summary fusing active lane count, capped demand,
    /// total draft slots, depth histogram (`width <= 8`), and uniform-stats
    /// detection over the contiguous hazard slice.
    #[inline]
    pub(super) fn summarize_for(&self, width: usize, split: bool) -> RankLaneSummary {
        if split {
            self.summarize_specialized::<true>(width)
        } else {
            self.summarize_specialized::<false>(width)
        }
    }

    #[inline]
    fn summarize_specialized<const SPLIT: bool>(&self, width: usize) -> RankLaneSummary {
        let mut summary = RankLaneSummary::default();
        let slice = self.as_slice();
        let track_hist = width <= MAX_INLINE_DRAFTS + 1 && slice.len() <= u16::MAX as usize;
        if track_hist && width > 0 && !slice.is_empty() {
            let first = &slice[0];
            let first_ceil = usize::from(if SPLIT {
                first.split_ceiling
            } else {
                first.ceiling
            });
            if first_ceil > 0 {
                let max_cap = width - 1;
                let (first_succ, first_trials) = if SPLIT {
                    (first.split_succ, first.split_trials)
                } else {
                    (first.succ, first.trials)
                };
                let first_pair =
                    u64::from(first_succ.to_bits()) | (u64::from(first_trials.to_bits()) << 32);
                let mut all_same = true;
                let mut max_cap_cnt = 0usize;
                let mut lanes = 0usize;
                let mut demand = 0usize;
                let mut total_possible = 0usize;
                for h in slice {
                    let ceiling = usize::from(if SPLIT { h.split_ceiling } else { h.ceiling });
                    if ceiling == 0 {
                        continue;
                    }
                    lanes += 1;
                    if ceiling >= width {
                        demand += width;
                        total_possible += max_cap;
                        max_cap_cnt += 1;
                    } else {
                        demand += ceiling;
                        let cap = ceiling - 1;
                        total_possible += cap;
                        summary.cap_hist[cap] += 1;
                    }
                    if all_same {
                        let (succ, trials) = if SPLIT {
                            (h.split_succ, h.split_trials)
                        } else {
                            (h.succ, h.trials)
                        };
                        let pair = u64::from(succ.to_bits()) | (u64::from(trials.to_bits()) << 32);
                        all_same = pair == first_pair;
                    }
                }
                summary.cap_hist[max_cap] = max_cap_cnt as u16;
                summary.lanes = lanes as u32;
                summary.demand = demand as u32;
                summary.total_possible = total_possible as u32;
                summary.has_hist = true;
                summary.uniform_succ = first_succ;
                summary.uniform_trials = first_trials;
                summary.has_uniform_stats = all_same;
                summary.all_same_stats = all_same;
                return summary;
            }
        }
        let mut has_first = false;
        let mut first_succ_bits = 0u32;
        let mut first_trials_bits = 0u32;
        let mut all_same = true;
        let mut lanes = 0usize;
        let mut demand = 0usize;
        let mut total_possible = 0usize;
        for h in slice {
            let ceiling = usize::from(if SPLIT { h.split_ceiling } else { h.ceiling });
            if ceiling == 0 {
                continue;
            }
            lanes += 1;
            let capped = ceiling.min(width);
            demand += capped;
            let cap = capped.saturating_sub(1);
            total_possible += cap;
            if track_hist {
                summary.cap_hist[cap] += 1;
            }
            if all_same {
                let (succ, trials) = if SPLIT {
                    (h.split_succ, h.split_trials)
                } else {
                    (h.succ, h.trials)
                };
                let sb = succ.to_bits();
                let tb = trials.to_bits();
                if !has_first {
                    has_first = true;
                    first_succ_bits = sb;
                    first_trials_bits = tb;
                    summary.uniform_succ = succ;
                    summary.uniform_trials = trials;
                } else if sb != first_succ_bits || tb != first_trials_bits {
                    all_same = false;
                }
            }
        }
        summary.lanes = lanes as u32;
        summary.demand = demand as u32;
        summary.total_possible = total_possible as u32;
        summary.has_hist = track_hist;
        summary.has_uniform_stats = all_same && has_first;
        summary.all_same_stats = all_same;
        summary
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct RankLaneSummary {
    pub(super) lanes: u32,
    pub(super) demand: u32,
    pub(super) total_possible: u32,
    pub(super) uniform_succ: f32,
    pub(super) uniform_trials: f32,
    pub(super) cap_hist: [u16; MAX_INLINE_DRAFTS + 1],
    pub(super) has_hist: bool,
    pub(super) has_uniform_stats: bool,
    pub(super) all_same_stats: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rank_group::DpEpRankStepReport;

    #[test]
    fn inline_spec_lanes_covers_c1024_and_c2048_without_overflow() {
        let mut h512 = DpEpLaneHazards::default();
        assert_eq!(h512.items.capacity(), 0);
        for i in 0..MAX_INLINE_SPEC_LANES {
            h512.push(DpEpLaneHazard::fused(8, (i % 7) as f32, 7.0));
        }
        assert_eq!(h512.len(), 512);
        assert_eq!(h512.items.capacity(), MAX_INLINE_SPEC_LANES);
        h512.push(DpEpLaneHazard::fused(8, 3.0, 7.0));
        assert_eq!(h512.len(), 513);
        assert!(h512.items.capacity() >= 513);
    }

    #[test]
    fn hazards_out_of_line_shrinks_step_report_and_recycles_slabs() {
        assert_eq!(
            std::mem::size_of::<DpEpLaneHazards>(),
            std::mem::size_of::<Vec<DpEpLaneHazard>>(),
            "DpEpLaneHazards must stay a 24-byte handle, not a 12 KiB inline array"
        );
        assert!(
            std::mem::size_of::<DpEpRankStepReport>() < 1024,
            "DpEpRankStepReport must stay compact (<1 KiB), got {} B",
            std::mem::size_of::<DpEpRankStepReport>()
        );

        // Empty Default and Clone must not allocate or draw from the recycle pool.
        let empty = DpEpLaneHazards::default();
        assert_eq!(empty.items.capacity(), 0);
        let empty_clone = empty.clone();
        assert_eq!(empty_clone.items.capacity(), 0);

        // Same-thread drop -> re-push reuses the exact backing allocation.
        let ptr_first = {
            let mut h = DpEpLaneHazards::default();
            h.push(DpEpLaneHazard::fused(8, 5.0, 6.0));
            assert!(h.items.capacity() >= HAZARD_SLAB_MIN_CAP);
            h.items.as_ptr() as usize
        };
        let mut h2 = DpEpLaneHazards::default();
        h2.push(DpEpLaneHazard::fused(6, 4.0, 5.0));
        assert_eq!(
            h2.items.as_ptr() as usize,
            ptr_first,
            "same-thread recycled slab must reuse backing storage without reallocating"
        );
        assert_eq!(h2.len(), 1);
        assert_eq!(h2.as_slice()[0].ceiling, 6);

        // Clone copies only active entries and drops cleanly back to the pool.
        let cloned = h2.clone();
        assert_eq!(cloned.as_slice(), h2.as_slice());
        assert_ne!(cloned.items.as_ptr(), h2.items.as_ptr());

        // Cross-thread producer/consumer drop recycles through the bounded global pool.
        let (tx, rx) = std::sync::mpsc::channel::<DpEpLaneHazards>();
        let producer = std::thread::spawn(move || {
            for round in 0..32 {
                let mut h = DpEpLaneHazards::default();
                for lane in 0..64 {
                    h.push(DpEpLaneHazard::fused(8, ((round + lane) % 7) as f32, 7.0));
                }
                tx.send(h).unwrap();
            }
        });
        let mut received = 0usize;
        for h in rx {
            assert_eq!(h.len(), 64);
            received += 1;
            drop(h);
        }
        producer.join().unwrap();
        assert_eq!(received, 32);
    }
}
