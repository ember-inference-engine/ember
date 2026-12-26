//! Cache-line-padded per-rank lock-free staging slots for
//! [`DpEpGraphDurationTracker`] so all `W` DP-EP ranks publish post-step graph
//! durations without colliding on `RankWorld::dp_ep_graph_durations` or calling
//! `SystemTime::now()` per rank on every Wide speculative/decode round.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

use super::{duration_cache, DpEpGraphDurationTracker};

const DURATION_SLOT_EMPTY: u8 = 0;
const DURATION_SLOT_WRITING: u8 = 1;
const DURATION_SLOT_READY: u8 = 2;

/// Maximum graph-name byte length staged inline inside [`PendingDurationSlot`]
/// (covers all Ember graph names up to 128 bytes; longer names fall back cleanly
/// to the tracker mutex).
pub(super) const MAX_INLINE_GRAPH_NAME_BYTES: usize = 128;

#[derive(Debug)]
#[repr(align(64))]
pub(super) struct PendingDurationSlot {
    state: AtomicU8,
    homogeneous: AtomicBool,
    graph_len: AtomicU8,
    us: AtomicU64,
    graph_words: [AtomicU64; MAX_INLINE_GRAPH_NAME_BYTES / 8],
    stall_state: AtomicU8,
    stall_gen: AtomicU64,
    stall_step: AtomicU64,
    stall_us: AtomicU64,
}

impl PendingDurationSlot {
    pub(super) const fn new() -> Self {
        Self {
            state: AtomicU8::new(DURATION_SLOT_EMPTY),
            homogeneous: AtomicBool::new(false),
            graph_len: AtomicU8::new(0),
            us: AtomicU64::new(0),
            graph_words: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
            stall_state: AtomicU8::new(DURATION_SLOT_EMPTY),
            stall_gen: AtomicU64::new(0),
            stall_step: AtomicU64::new(0),
            stall_us: AtomicU64::new(0),
        }
    }

    #[inline]
    pub(super) fn is_pending(&self) -> bool {
        self.state.load(Ordering::Acquire) != DURATION_SLOT_EMPTY
    }

    #[inline]
    pub(super) fn is_stall_pending(&self) -> bool {
        self.stall_state.load(Ordering::Acquire) != DURATION_SLOT_EMPTY
    }

    /// Lock-free per-rank wave wall-time publication for closed-loop
    /// `StallBoundedPrefillSlicer` max-reduction on the coordinator.
    #[inline]
    pub(super) fn push_stall(&self, generation: u64, world_step: u64, wall_us: u64) {
        if wall_us == 0 {
            return;
        }
        loop {
            let cur = self.stall_state.load(Ordering::Acquire);
            if cur == DURATION_SLOT_WRITING {
                std::hint::spin_loop();
                continue;
            }
            if self
                .stall_state
                .compare_exchange(
                    cur,
                    DURATION_SLOT_WRITING,
                    Ordering::Acquire,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                let prev_same = cur == DURATION_SLOT_READY
                    && self.stall_gen.load(Ordering::Relaxed) == generation
                    && self.stall_step.load(Ordering::Relaxed) == world_step;
                let kept_us = if prev_same {
                    self.stall_us.load(Ordering::Relaxed).max(wall_us)
                } else {
                    wall_us
                };
                self.stall_gen.store(generation, Ordering::Relaxed);
                self.stall_step.store(world_step, Ordering::Relaxed);
                self.stall_us.store(kept_us, Ordering::Relaxed);
                self.stall_state
                    .store(DURATION_SLOT_READY, Ordering::Release);
                return;
            }
        }
    }

    #[inline]
    pub(super) fn take_stall_locked(&self) -> Option<(u64, u64, u64)> {
        loop {
            match self.stall_state.load(Ordering::Acquire) {
                DURATION_SLOT_EMPTY => return None,
                DURATION_SLOT_WRITING => std::hint::spin_loop(),
                _ => {
                    if self
                        .stall_state
                        .compare_exchange(
                            DURATION_SLOT_READY,
                            DURATION_SLOT_WRITING,
                            Ordering::Acquire,
                            Ordering::Relaxed,
                        )
                        .is_ok()
                    {
                        let generation = self.stall_gen.load(Ordering::Relaxed);
                        let world_step = self.stall_step.load(Ordering::Relaxed);
                        let wall_us = self.stall_us.load(Ordering::Relaxed);
                        self.stall_state
                            .store(DURATION_SLOT_EMPTY, Ordering::Release);
                        return Some((generation, world_step, wall_us));
                    }
                }
            }
        }
    }

    #[inline]
    pub(super) fn try_push(&self, graph: &str, us: u64, homogeneous: bool) -> bool {
        if us == 0 || graph.is_empty() {
            return true;
        }
        let bytes = graph.as_bytes();
        if bytes.len() > MAX_INLINE_GRAPH_NAME_BYTES {
            return false;
        }
        if self
            .state
            .compare_exchange(
                DURATION_SLOT_EMPTY,
                DURATION_SLOT_WRITING,
                Ordering::Acquire,
                Ordering::Relaxed,
            )
            .is_err()
        {
            return false;
        }
        for (idx, chunk) in bytes.chunks(8).enumerate() {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.graph_words[idx].store(u64::from_le_bytes(word), Ordering::Relaxed);
        }
        self.graph_len.store(bytes.len() as u8, Ordering::Relaxed);
        self.us.store(us, Ordering::Relaxed);
        self.homogeneous.store(homogeneous, Ordering::Relaxed);
        self.state.store(DURATION_SLOT_READY, Ordering::Release);
        true
    }

    #[inline]
    pub(super) fn take_locked(
        &self,
        out_buf: &mut [u8; MAX_INLINE_GRAPH_NAME_BYTES],
    ) -> Option<(usize, u64, bool)> {
        loop {
            match self.state.load(Ordering::Acquire) {
                DURATION_SLOT_EMPTY => return None,
                DURATION_SLOT_WRITING => std::hint::spin_loop(),
                _ => {
                    let len = (self.graph_len.load(Ordering::Relaxed) as usize)
                        .min(MAX_INLINE_GRAPH_NAME_BYTES);
                    let us = self.us.load(Ordering::Relaxed);
                    let homogeneous = self.homogeneous.load(Ordering::Relaxed);
                    let words = len.div_ceil(8);
                    for i in 0..words {
                        let word = self.graph_words[i].load(Ordering::Relaxed).to_le_bytes();
                        let dst = i * 8;
                        let take = (len - dst).min(8);
                        out_buf[dst..dst + take].copy_from_slice(&word[..take]);
                    }
                    self.state.store(DURATION_SLOT_EMPTY, Ordering::Release);
                    return Some((len, us, homogeneous));
                }
            }
        }
    }
}

impl DpEpGraphDurationTracker {
    pub(super) fn with_staged(staged_durations: Arc<[PendingDurationSlot]>) -> Self {
        Self {
            staged_durations: Some(staged_durations),
            ..Self::default()
        }
    }

    /// Drain all lock-free per-rank staged graph-duration samples in
    /// deterministic rank order, calling `unix_now_secs()` at most once for the
    /// whole batch.
    ///
    /// Stall-slicer wall samples are intentionally NOT drained here because
    /// mid-wave readers (such as `record_dp_ep_coexec_duration_us`) can run
    /// before slower sibling ranks publish their wave completion; use
    /// [`Self::drain_staged_stall`] strictly at the lockstep coordinator
    /// barrier inside `decide_dp_ep_step`.
    pub(super) fn drain_staged(&mut self) {
        let Some(slots) = self.staged_durations.as_ref().map(Arc::clone) else {
            return;
        };
        if slots.iter().any(PendingDurationSlot::is_pending) {
            let observed_at_secs = duration_cache::unix_now_secs();
            self.drain_staged_slots_at(&slots, observed_at_secs);
        }
    }

    /// Drain all lock-free per-rank staged wave wall-time samples at the
    /// lockstep coordinator barrier and fold `max(wall_us)` across every rank
    /// that published for the preceding wave into `stall_slicer`.
    pub(super) fn drain_staged_stall(&mut self) {
        let Some(slots) = self.staged_durations.as_ref().map(Arc::clone) else {
            return;
        };
        if slots.iter().any(PendingDurationSlot::is_stall_pending) {
            self.drain_staged_stall_slots(&slots);
        }
    }

    fn drain_staged_stall_slots(&mut self, slots: &[PendingDurationSlot]) {
        let mut max_match_us = 0u64;
        let expected_key = self
            .last_wave_stall_meta
            .map(|m| (m.generation, m.world_step));
        for slot in slots {
            if let Some((generation, world_step, wall_us)) = slot.take_stall_locked() {
                if expected_key == Some((generation, world_step)) {
                    max_match_us = max_match_us.max(wall_us);
                }
            }
        }
        if let (Some((generation, world_step)), true) = (expected_key, max_match_us > 0) {
            self.record_stall_step_us(generation, world_step, max_match_us);
        }
    }

    fn drain_staged_slots_at(&mut self, slots: &[PendingDurationSlot], observed_at_secs: u64) {
        let mut buf = [0u8; MAX_INLINE_GRAPH_NAME_BYTES];
        for slot in slots {
            if let Some((len, us, homogeneous)) = slot.take_locked(&mut buf) {
                if let Ok(graph) = std::str::from_utf8(&buf[..len]) {
                    self.record_at(graph, us, homogeneous, observed_at_secs);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use crate::rank_group::{DpEpGraphDurationTracker, RankWorld};

    #[test]
    fn staged_graph_durations_match_direct_tracker_and_handle_fallbacks() {
        let world = RankWorld::for_boot(vec![0, 1, 2, 3], Duration::from_secs(2), false)
            .expect("boot 4-rank world");
        let mut direct = DpEpGraphDurationTracker::default();
        let long_graph = "g".repeat(144);
        let graphs = [
            "packed-verify32x6-drafts5-tokens192",
            "packed-verify32x6-drafts5-tokens78",
            "decode1",
            long_graph.as_str(),
        ];

        // 1. Concurrent 4-rank steady staging + occupied-slot fallback + >128B fallback.
        for round in 0..8usize {
            std::thread::scope(|s| {
                for r in 0..4usize {
                    let w = Arc::clone(&world);
                    let g = graphs[(round + r) % graphs.len()];
                    let us = 2_400 + (round as u64) * 50 + (r as u64) * 20;
                    let homog = (round + r) % 3 != 0;
                    s.spawn(move || w.record_dp_ep_graph_duration_us_for_rank(r, g, us, homog));
                }
            });
            // Verify rank-0..3 drain on reader call (exercises every entry).
            let _ = world.dp_ep_graph_duration_us(graphs[0]);
            for r in 0..4usize {
                let g = graphs[(round + r) % graphs.len()];
                let us = 2_400 + (round as u64) * 50 + (r as u64) * 20;
                let homog = (round + r) % 3 != 0;
                direct.record_at(g, us, homog, 1_700_000_000);
            }
        }

        for g in graphs {
            assert_eq!(
                world.dp_ep_homog_graph_duration_us(g),
                direct.homog_duration_us(g),
                "homog EMA mismatch for {g}"
            );
            assert_eq!(
                world.dp_ep_graph_duration_us(g),
                direct.duration_us(g),
                "duration_us mismatch for {g}"
            );
        }

        // 2. Verify independent homog vs hetero TTL timestamps in merged maps.
        let mut ttl_tracker = DpEpGraphDurationTracker::default();
        ttl_tracker.record_at("g_mix", 5_000, true, 1_000);
        ttl_tracker.record_at("g_mix", 4_000, false, 1_000);
        // Live homog at t=2_000 must NOT refresh hetero's t=1_000 timestamp.
        ttl_tracker.record_at("g_mix", 5_200, true, 2_000);
        // Slower hetero at t=2_000 must NOT refresh hetero's retained min timestamp.
        ttl_tracker.record_at("g_mix", 4_500, false, 2_000);
        let exported = ttl_tracker.export_cached_entries(2_500, 1_000);
        assert_eq!(exported.len(), 1);
        assert_eq!(exported[0].homog_ema_us, Some(5_050));
        assert_eq!(exported[0].homog_observed_at_secs, Some(2_000));
        assert_eq!(exported[0].hetero_min_us, None);
        assert_eq!(exported[0].hetero_observed_at_secs, None);
    }
}
