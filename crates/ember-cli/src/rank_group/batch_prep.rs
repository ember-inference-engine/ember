//!
//! When a front-stamped generation request arrives at a multi-rank world, all
//! ranks decode, parse, render, and BPE-encode the exact same payload. One rank
//! claims the `(stamp_key, path)` entry as the leader and publishes the shared
//! [`SharedBatchPrep`]; the remaining ranks wait on the condvar and materialize
//! their local `BatchLane` without repeating the work. Refusals, errors,
//! grammar requests, and panics drop the leader guard un-published, marking the
//! key `Uncached` so followers fall back to their local path.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex};

/// Maximum number of cached or uncached entries held at once. Bounds memory
/// even when a rank rejects at per-rank auth before calling `acquire`, while
/// keeping 2× headroom for C64 sharded cohort pre-preparation.
pub(crate) const MAX_ENTRIES: usize = 128;

pub(crate) enum SharedLaneReply {
    Chat,
    Messages(crate::serve::MessagesPlan),
    Responses(crate::serve::ResponsesPlan),
}

pub(crate) struct SharedBatchPrep {
    pub(crate) req: serde_json::Value,
    pub(crate) input: crate::serve::ChatInput,
    pub(crate) reply: SharedLaneReply,
}

enum Entry {
    InFlight(u64),
    Ready {
        prep: Arc<SharedBatchPrep>,
        remaining: usize,
    },
    Uncached,
}

#[derive(Default)]
struct BatchPrepState {
    entries: HashMap<(String, String), Entry>,
    order: VecDeque<(String, String)>,
    next_epoch: u64,
    #[cfg(test)]
    followers_waiting: usize,
}

#[derive(Default)]
pub(crate) struct BatchPrepCache {
    state: Mutex<BatchPrepState>,
    cv: Condvar,
    #[cfg(test)]
    followers_cv: Condvar,
}

pub(crate) enum BatchPrepTicket<'a> {
    Leader(BatchPrepGuard<'a>),
    Hit(Arc<SharedBatchPrep>),
    Bypass,
}

pub(crate) struct BatchPrepGuard<'a> {
    cache: &'a BatchPrepCache,
    key: (String, String),
    epoch: u64,
    armed: bool,
}

impl BatchPrepGuard<'_> {
    /// Publish the prepared payload for `followers` peer ranks and wake waiters.
    pub(crate) fn publish(mut self, prep: Arc<SharedBatchPrep>, followers: usize) {
        self.armed = false;
        let mut state = self.cache.state.lock().unwrap_or_else(|e| e.into_inner());
        let matches_epoch = matches!(
            state.entries.get(&self.key),
            Some(Entry::InFlight(epoch)) if *epoch == self.epoch
        );
        if matches_epoch {
            if followers == 0 {
                state.entries.remove(&self.key);
                state.order.retain(|k| k != &self.key);
            } else {
                state.entries.insert(
                    self.key.clone(),
                    Entry::Ready {
                        prep,
                        remaining: followers,
                    },
                );
            }
            self.cache.cv.notify_all();
        }
    }
}

impl Drop for BatchPrepGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut state = self.cache.state.lock().unwrap_or_else(|e| e.into_inner());
        let matches_epoch = matches!(
            state.entries.get(&self.key),
            Some(Entry::InFlight(epoch)) if *epoch == self.epoch
        );
        if matches_epoch {
            state.entries.insert(self.key.clone(), Entry::Uncached);
            self.cache.cv.notify_all();
        }
    }
}

impl BatchPrepCache {
    /// Non-blocking shard claim for parallel multi-rank cohort pre-preparation.
    /// Returns `Some(guard)` only when `key` is absent from the cache, allowing
    /// each TP rank to prepare its `idx % degree == rank` lanes concurrently
    /// without ever blocking on another rank. On publish, pass `world.degree()`
    /// as `followers` because every rank (including the pre-preparer) will
    /// subsequently consume the entry in deterministic `0..N` lane order via
    /// [`Self::acquire`].
    pub(crate) fn try_claim_shard(&self, key: (String, String)) -> Option<BatchPrepGuard<'_>> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.entries.contains_key(&key) {
            return None;
        }
        let mut evicted_inflight = false;
        while state.entries.len() >= MAX_ENTRIES {
            let Some(oldest) = state.order.pop_front() else {
                break;
            };
            if matches!(state.entries.remove(&oldest), Some(Entry::InFlight(_))) {
                evicted_inflight = true;
            }
        }
        state.next_epoch = state.next_epoch.wrapping_add(1);
        let epoch = state.next_epoch;
        state.entries.insert(key.clone(), Entry::InFlight(epoch));
        state.order.push_back(key.clone());
        if evicted_inflight {
            self.cv.notify_all();
        }
        Some(BatchPrepGuard {
            cache: self,
            key,
            epoch,
            armed: true,
        })
    }

    pub(crate) fn acquire(&self, key: (String, String)) -> BatchPrepTicket<'_> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut waited = false;
        loop {
            match state.entries.get_mut(&key) {
                None => {
                    if waited {
                        return BatchPrepTicket::Bypass;
                    }
                    let mut evicted_inflight = false;
                    while state.entries.len() >= MAX_ENTRIES {
                        let Some(oldest) = state.order.pop_front() else {
                            break;
                        };
                        if matches!(state.entries.remove(&oldest), Some(Entry::InFlight(_))) {
                            evicted_inflight = true;
                        }
                    }
                    state.next_epoch = state.next_epoch.wrapping_add(1);
                    let epoch = state.next_epoch;
                    state.entries.insert(key.clone(), Entry::InFlight(epoch));
                    state.order.push_back(key.clone());
                    if evicted_inflight {
                        self.cv.notify_all();
                    }
                    return BatchPrepTicket::Leader(BatchPrepGuard {
                        cache: self,
                        key,
                        epoch,
                        armed: true,
                    });
                }
                Some(Entry::InFlight(_)) => {
                    waited = true;
                    #[cfg(test)]
                    {
                        state.followers_waiting += 1;
                        self.followers_cv.notify_all();
                    }
                    state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
                    #[cfg(test)]
                    {
                        state.followers_waiting -= 1;
                    }
                }
                Some(Entry::Ready { prep, remaining }) => {
                    let shared = Arc::clone(prep);
                    *remaining -= 1;
                    if *remaining == 0 {
                        state.entries.remove(&key);
                        state.order.retain(|k| k != &key);
                    }
                    return BatchPrepTicket::Hit(shared);
                }
                Some(Entry::Uncached) => {
                    return BatchPrepTicket::Bypass;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Barrier;

    // The leader acquires the state lock only after the followers atomically
    // release it in cv.wait. Publishing, dropping, or evicting now tests a wake.
    fn wait_for_followers(cache: &BatchPrepCache, count: usize) {
        let (state, _) = cache
            .followers_cv
            .wait_timeout_while(
                cache.state.lock().unwrap(),
                std::time::Duration::from_secs(30),
                |state| state.followers_waiting < count,
            )
            .unwrap();
        assert_eq!(state.followers_waiting, count, "missing batch prep waiters");
    }

    fn sample_prep(prompt_id: u32) -> SharedBatchPrep {
        let input = crate::serve::ChatInput {
            ids: vec![prompt_id],
            budget: 8,
            eos: ember_core::mtp::EosPolicy::default(),
            token_stops: Vec::new(),
            sampling: ember_core::stage::Sampling::default(),
            logprobs: None,
            grammar: None,
            tool: false,
            native: None,
            reasoning_expected: false,
            session_boundary: 0,
            exact_end_ok: false,
            shared_head: false,
            images: Vec::new(),
            audio: None,
            media: crate::modality::MediaSpans::default(),
            streaming: false,
            include_usage: false,
            continuous_usage_stats: false,
            test: crate::serve::TestControls::default(),
        };
        SharedBatchPrep {
            req: serde_json::json!({ "prompt_id": prompt_id }),
            input,
            reply: SharedLaneReply::Chat,
        }
    }

    #[test]
    fn four_ranks_share_one_leader_and_evict_after_last_hit() {
        let cache = Arc::new(BatchPrepCache::default());
        let leader_runs = Arc::new(AtomicUsize::new(0));
        let hits = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(4));

        std::thread::scope(|scope| {
            for _ in 0..4 {
                let cache = Arc::clone(&cache);
                let leader_runs = Arc::clone(&leader_runs);
                let hits = Arc::clone(&hits);
                let barrier = Arc::clone(&barrier);
                scope.spawn(move || {
                    barrier.wait();
                    match cache.acquire(("stamp-1".into(), "/v1/chat/completions".into())) {
                        BatchPrepTicket::Leader(guard) => {
                            leader_runs.fetch_add(1, Ordering::SeqCst);
                            wait_for_followers(&cache, 3);
                            guard.publish(Arc::new(sample_prep(42)), 3);
                        }
                        BatchPrepTicket::Hit(shared) => {
                            assert_eq!(shared.req["prompt_id"], 42);
                            hits.fetch_add(1, Ordering::SeqCst);
                        }
                        BatchPrepTicket::Bypass => panic!("unexpected bypass"),
                    }
                });
            }
        });

        assert_eq!(leader_runs.load(Ordering::SeqCst), 1);
        assert_eq!(hits.load(Ordering::SeqCst), 3);
        let state = cache.state.lock().unwrap();
        assert!(state.entries.is_empty(), "last hit must evict entry");
        assert!(state.order.is_empty());
    }

    #[test]
    fn guard_drop_marks_uncached_and_wakes_followers() {
        let cache = Arc::new(BatchPrepCache::default());
        let leader_runs = Arc::new(AtomicUsize::new(0));
        let bypasses = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(4));

        std::thread::scope(|scope| {
            for _ in 0..4 {
                let cache = Arc::clone(&cache);
                let leader_runs = Arc::clone(&leader_runs);
                let bypasses = Arc::clone(&bypasses);
                let barrier = Arc::clone(&barrier);
                scope.spawn(move || {
                    barrier.wait();
                    match cache.acquire(("stamp-err".into(), "/v1/messages".into())) {
                        BatchPrepTicket::Leader(guard) => {
                            leader_runs.fetch_add(1, Ordering::SeqCst);
                            wait_for_followers(&cache, 3);
                            drop(guard);
                        }
                        BatchPrepTicket::Hit(_) => panic!("dropped leader must not yield Hit"),
                        BatchPrepTicket::Bypass => {
                            bypasses.fetch_add(1, Ordering::SeqCst);
                        }
                    }
                });
            }
        });

        assert_eq!(leader_runs.load(Ordering::SeqCst), 1);
        assert_eq!(bypasses.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn leader_panic_marks_uncached_and_wakes_followers() {
        let cache = Arc::new(BatchPrepCache::default());
        let bypasses = Arc::new(AtomicUsize::new(0));
        let key = ("stamp-panic".to_string(), "/v1/responses".to_string());

        let BatchPrepTicket::Leader(guard) = cache.acquire(key.clone()) else {
            panic!("first acquirer must be leader");
        };

        let result = std::thread::scope(|scope| {
            let mut followers = Vec::new();
            for _ in 0..3 {
                let cache = Arc::clone(&cache);
                let bypasses = Arc::clone(&bypasses);
                let key = key.clone();
                followers.push(scope.spawn(move || match cache.acquire(key) {
                    BatchPrepTicket::Bypass => {
                        bypasses.fetch_add(1, Ordering::SeqCst);
                    }
                    other => panic!(
                        "expected Bypass after leader panic, got {}",
                        match other {
                            BatchPrepTicket::Leader(_) => "Leader",
                            BatchPrepTicket::Hit(_) => "Hit",
                            BatchPrepTicket::Bypass => "Bypass",
                        }
                    ),
                }));
            }

            wait_for_followers(&cache, 3);
            let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _g = guard;
                panic!("simulated leader failure");
            }));
            for h in followers {
                h.join().unwrap();
            }
            panic_res
        });

        assert!(result.is_err());
        assert_eq!(bypasses.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn fifo_eviction_bounds_entries_and_wakes_evicted_waiter() {
        let cache = Arc::new(BatchPrepCache::default());
        let first_key = ("stamp-0".to_string(), "/v1/chat/completions".to_string());
        let BatchPrepTicket::Leader(first_guard) = cache.acquire(first_key.clone()) else {
            panic!("expected leader");
        };

        std::thread::scope(|scope| {
            let cache_waiter = Arc::clone(&cache);
            let key_waiter = first_key.clone();
            let waiter = scope
                .spawn(move || matches!(cache_waiter.acquire(key_waiter), BatchPrepTicket::Bypass));

            wait_for_followers(&cache, 1);
            for i in 1..=MAX_ENTRIES {
                let key = (format!("stamp-{i}"), "/v1/chat/completions".to_string());
                let BatchPrepTicket::Leader(g) = cache.acquire(key) else {
                    panic!("expected leader for {i}");
                };
                g.publish(Arc::new(sample_prep(i as u32)), 3);
            }

            assert!(waiter.join().unwrap(), "evicted waiter must return Bypass");
            let state = cache.state.lock().unwrap();
            assert_eq!(state.entries.len(), MAX_ENTRIES);
            assert_eq!(state.order.len(), MAX_ENTRIES);
            drop(state);
            drop(first_guard);
        });
    }

    #[test]
    fn sharded_pre_preparation_runs_in_parallel_and_serves_all_ranks() {
        let cache = Arc::new(BatchPrepCache::default());
        let degree = 4usize;
        let lanes = 16usize;
        let active = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let max_active = Arc::new(std::sync::atomic::AtomicUsize::new(0));

        std::thread::scope(|s| {
            for rank in 0..degree {
                let cache = Arc::clone(&cache);
                let active = Arc::clone(&active);
                let max_active = Arc::clone(&max_active);
                s.spawn(move || {
                    for idx in 0..lanes {
                        if idx % degree != rank {
                            continue;
                        }
                        let key = (format!("lane-{idx}"), "/v1/chat/completions".to_string());
                        if let Some(guard) = cache.try_claim_shard(key.clone()) {
                            // Duplicate non-blocking claim on the same key returns None.
                            assert!(cache.try_claim_shard(key).is_none());
                            let cur = active.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                            max_active.fetch_max(cur, std::sync::atomic::Ordering::SeqCst);
                            std::thread::sleep(std::time::Duration::from_millis(2));
                            active.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                            guard.publish(Arc::new(sample_prep(idx as u32)), degree);
                        }
                    }
                    for idx in 0..lanes {
                        let key = (format!("lane-{idx}"), "/v1/chat/completions".to_string());
                        match cache.acquire(key) {
                            BatchPrepTicket::Hit(shared) => {
                                assert_eq!(shared.input.ids, vec![idx as u32]);
                            }
                            BatchPrepTicket::Leader(guard) => {
                                // Fast rank caught up before a peer started its shard;
                                // preparing as Leader publishes for the remaining peers.
                                guard.publish(Arc::new(sample_prep(idx as u32)), degree - 1);
                            }
                            BatchPrepTicket::Bypass => {
                                panic!("rank {rank} unexpectedly bypassed lane {idx}")
                            }
                        }
                    }
                });
            }
        });

        assert!(
            max_active.load(std::sync::atomic::Ordering::SeqCst) > 1,
            "expected multiple ranks to pre-prepare shards concurrently"
        );
        let state = cache.state.lock().unwrap();
        assert!(state.entries.is_empty());
        assert!(state.order.is_empty());
    }
}
