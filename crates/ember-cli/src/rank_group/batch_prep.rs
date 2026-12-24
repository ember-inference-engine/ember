//! Single-flight batch preparation cache shared across TP ranks on [`super::RankWorld`].
//!
//! When a front-stamped generation request arrives at a multi-rank world, all
//! ranks decode, parse, render, and BPE-encode the exact same payload. One rank
//! claims the `(stamp_key, path)` entry as the leader and publishes the shared
//! [`SharedBatchPrep`]; the remaining ranks wait on the condvar and materialize
//! their local `BatchLane` without repeating the work. Grammar-constrained
//! requests deep-clone their freshly initialized `GrammarLane` per rank (moving
//! zero-copy for the final rank). Refusals, errors, and panics drop the leader
//! guard un-published, marking the key `Uncached` so followers fall back to
//! their local path.

use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex};

/// Maximum number of cached or uncached entries held at once. Bounds memory
/// even when a rank rejects at per-rank auth before calling `acquire`, while
/// keeping 2× headroom for C1024/C2048 DP-EP bursts (up to 2,048 active +
/// queued) and sharded cohort pre-preparation.
pub(crate) const MAX_ENTRIES: usize = 4096;

#[derive(Clone)]
pub(crate) enum SharedLaneReply {
    Chat,
    Messages(crate::serve::MessagesPlan),
    Responses(crate::serve::ResponsesPlan),
}

pub(crate) struct SharedBatchPrep {
    pub(crate) req: Arc<serde_json::Value>,
    pub(crate) input: crate::serve::ChatInput,
    pub(crate) reply: SharedLaneReply,
    /// Pre-computed resident session-cache `BlockChain` built off-rank by a
    /// DP-EP background prep worker (`None` for TP4 or disabled/bypassed cache).
    pub(crate) local_chain: Option<Arc<crate::session_cache::BlockChain>>,
    /// Pre-computed dual-mode `[0u8; 32]` (or salted) `BlockChain` built
    /// off-rank for Wide peer P2P hydration when sibling ranks hold parked
    /// snapshots (`None` otherwise).
    pub(crate) dm_chain: Option<Arc<crate::session_cache::BlockChain>>,
    /// Prompt tokens saved by a continuation delta expansion during pre-prep,
    /// credited once when the owning rank actually admits the prepared lane.
    pub(crate) delta_tokens_saved: u64,
}

impl SharedBatchPrep {
    /// Clone a prepared [`crate::serve::ChatInput`] for another TP rank,
    /// deep-cloning any freshly admitted grammar lane so each rank advances an
    /// independent parser without repeating JSON parsing, rendering,
    /// tokenization, or grammar compilation.
    pub(crate) fn clone_input(input: &crate::serve::ChatInput) -> crate::serve::ChatInput {
        if let Some(cloned) = input.try_clone_without_grammar() {
            return cloned;
        }
        crate::serve::ChatInput {
            ids: Arc::clone(&input.ids),
            budget: input.budget,
            eos: input.eos,
            token_stops: input.token_stops.clone(),
            sampling: input.sampling.clone(),
            logprobs: input.logprobs.clone(),
            grammar: input
                .grammar
                .as_ref()
                .map(crate::grammar_serve::GrammarLane::clone_fresh),
            packed_grammar: input
                .packed_grammar
                .as_ref()
                .map(ember_core::grammar::GrammarRequest::deep_clone),
            tool: input.tool,
            native: input.native.clone(),
            reasoning_expected: input.reasoning_expected,
            session_boundary: input.session_boundary,
            own_session_boundary: input.own_session_boundary,
            replay_anchor: input.replay_anchor,
            structural_shared_boundary: input.structural_shared_boundary,
            exact_end_ok: input.exact_end_ok,
            shared_head: input.shared_head,
            images: input.images.clone(),
            audio: input.audio.clone(),
            media: input.media.clone(),
            streaming: input.streaming,
            include_usage: input.include_usage,
            include_timings: input.include_timings,
            continuous_usage_stats: input.continuous_usage_stats,
            test: input.test,
            cache_salt: input.cache_salt,
            prefix_requirement: input.prefix_requirement,
            n: input.n,
        }
    }

    /// Move the preparation into the consuming rank if the cache has evicted
    /// it and no other hit is still using it. Overlapping consumers clone
    /// (deep-cloning any grammar lane); no rank waits for exclusive ownership.
    pub(crate) fn into_local(self: Arc<Self>) -> Self {
        match Arc::try_unwrap(self) {
            Ok(prep) => prep,
            Err(shared) => Self {
                input: Self::clone_input(&shared.input),
                req: shared.req.clone(),
                reply: shared.reply.clone(),
                local_chain: shared.local_chain.clone(),
                dm_chain: shared.dm_chain.clone(),
                delta_tokens_saved: shared.delta_tokens_saved,
            },
        }
    }
}

type PrepKey = (String, String);
type SharedKey = Arc<PrepKey>;

const NO_LINK: usize = usize::MAX;

enum Entry {
    InFlight(u64),
    Ready {
        prep: Arc<SharedBatchPrep>,
        remaining: usize,
    },
    Uncached,
}

struct FifoNode {
    key: SharedKey,
    entry: Entry,
    prev: usize,
    next: usize,
}

/// O(1) worst-case intrusive FIFO slab bounded strictly by `MAX_ENTRIES`.
///
/// Replaces `VecDeque::retain` (`O(N)` string comparisons under the cross-rank
/// mutex) and duplicate `(String, String)` clones while preserving exact FIFO
/// eviction order and `<= MAX_ENTRIES` slot residency.
#[derive(Default)]
struct FifoOrder {
    slots: Vec<Option<FifoNode>>,
    free: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
    live: usize,
}

impl FifoOrder {
    #[inline]
    #[cfg(test)]
    fn len(&self) -> usize {
        self.live
    }

    #[inline]
    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.live == 0
    }

    #[inline]
    fn get(&self, idx: usize) -> Option<&Entry> {
        self.slots.get(idx)?.as_ref().map(|node| &node.entry)
    }

    #[inline]
    fn get_mut(&mut self, idx: usize) -> Option<&mut Entry> {
        self.slots
            .get_mut(idx)?
            .as_mut()
            .map(|node| &mut node.entry)
    }

    #[inline]
    fn push_back(&mut self, key: SharedKey, entry: Entry) -> usize {
        let idx = if let Some(free_idx) = self.free.pop() {
            free_idx
        } else {
            let idx = self.slots.len();
            self.slots.push(None);
            idx
        };
        let prev = self.tail.unwrap_or(NO_LINK);
        self.slots[idx] = Some(FifoNode {
            key,
            entry,
            prev,
            next: NO_LINK,
        });
        if let Some(old_tail) = self.tail {
            self.slots[old_tail].as_mut().expect("live tail node").next = idx;
        } else {
            self.head = Some(idx);
        }
        self.tail = Some(idx);
        self.live += 1;
        idx
    }

    #[inline]
    fn remove(&mut self, idx: usize) -> FifoNode {
        let node = self.slots[idx].take().expect("valid live FifoOrder index");
        if node.prev != NO_LINK {
            self.slots[node.prev].as_mut().expect("live prev node").next = node.next;
        } else {
            self.head = (node.next != NO_LINK).then_some(node.next);
        }
        if node.next != NO_LINK {
            self.slots[node.next].as_mut().expect("live next node").prev = node.prev;
        } else {
            self.tail = (node.prev != NO_LINK).then_some(node.prev);
        }
        self.free.push(idx);
        self.live -= 1;
        node
    }

    #[inline]
    fn pop_front(&mut self) -> Option<FifoNode> {
        let head = self.head?;
        Some(self.remove(head))
    }
}

#[derive(Default)]
struct BatchPrepState {
    entries: HashMap<SharedKey, usize>,
    order: FifoOrder,
    next_epoch: u64,
    #[cfg(test)]
    followers_waiting: usize,
    #[cfg(test)]
    dp_ep_hits: usize,
}

impl BatchPrepState {
    #[inline]
    fn evict_if_full(&mut self) -> bool {
        let mut evicted_inflight = false;
        while self.entries.len() >= MAX_ENTRIES {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            self.entries.remove(&oldest.key);
            if matches!(oldest.entry, Entry::InFlight(_)) {
                evicted_inflight = true;
            }
        }
        evicted_inflight
    }

    #[inline]
    fn insert_new(&mut self, key: SharedKey, entry: Entry) -> bool {
        let evicted_inflight = self.evict_if_full();
        let idx = self.order.push_back(Arc::clone(&key), entry);
        let prev = self.entries.insert(key, idx);
        debug_assert!(prev.is_none(), "insert_new requires an absent key");
        evicted_inflight
    }

    #[inline]
    fn remove_by_key(&mut self, key: &PrepKey) -> Option<Entry> {
        let idx = self.entries.remove(key)?;
        Some(self.order.remove(idx).entry)
    }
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

/// Non-blocking result of probing a background DP-EP preparation entry.
pub(crate) enum TryConsumePrepared {
    /// Background preparation finished; caller consumes the ready payload.
    Ready(Arc<SharedBatchPrep>),
    /// Background preparation is queued or actively running (`Entry::InFlight`).
    /// Callers with active GPU work should defer admission rather than blocking
    /// the rank thread on `Condvar::wait`.
    InFlight,
    /// No background preparation exists (or it aborted/dropped); caller should
    /// prepare locally.
    Miss,
}

/// Owned single-flight guard for DP-EP background request preparation.
///
/// Claimed on the poll front **before** `jobs.try_send` and transferred with
/// `PrePrepTask` onto the background prep worker thread so an active GPU rank
/// can never race ahead of worker wakeup, write an `Entry::Uncached` tombstone,
/// and force synchronous inline JSON + BPE on the GPU wave barrier.
///
/// - [`Self::publish`] commits `Entry::Ready` and wakes any blocked waiter.
/// - [`Self::cancel`] removes the unclaimed `InFlight` entry cleanly when the
///   poll front rejects enqueue (`Full`/`Disconnected`), leaving no tombstone.
/// - `Drop` (when still armed, e.g. channel full, worker early-return, or panic)
///   transitions `InFlight(epoch)` to `Entry::Uncached` and wakes waiters so
///   the rank immediately falls back to local preparation.
pub(crate) struct OwnedBatchPrepGuard {
    world: Arc<super::RankWorld>,
    key: SharedKey,
    epoch: u64,
    armed: bool,
}

impl OwnedBatchPrepGuard {
    /// Publish the prepared payload for `followers` peer ranks and wake waiters.
    pub(crate) fn publish(mut self, prep: Arc<SharedBatchPrep>, followers: usize) {
        self.armed = false;
        let cache = self.world.batch_prep();
        let mut state = cache.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(&idx) = state.entries.get(self.key.as_ref()) else {
            return;
        };
        let matches_epoch = matches!(
            state.order.get(idx),
            Some(Entry::InFlight(epoch)) if *epoch == self.epoch
        );
        if matches_epoch {
            if followers == 0 {
                state.remove_by_key(self.key.as_ref());
            } else if let Some(slot) = state.order.get_mut(idx) {
                *slot = Entry::Ready {
                    prep,
                    remaining: followers,
                };
            }
            cache.cv.notify_all();
        }
    }

    /// Cancel an unsubmitted front claim without leaving an `Entry::Uncached`
    /// tombstone behind (used when `jobs.try_send` fails with `Full` or
    /// `Disconnected`).
    pub(crate) fn cancel(mut self) {
        self.armed = false;
        let cache = self.world.batch_prep();
        let mut state = cache.state.lock().unwrap_or_else(|e| e.into_inner());
        let matches_epoch = state.entries.get(self.key.as_ref()).is_some_and(|&idx| {
            matches!(
                state.order.get(idx),
                Some(Entry::InFlight(epoch)) if *epoch == self.epoch
            )
        });
        if matches_epoch {
            state.remove_by_key(self.key.as_ref());
            cache.cv.notify_all();
        }
    }
}

impl Drop for OwnedBatchPrepGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let cache = self.world.batch_prep();
        let mut state = cache.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(&idx) = state.entries.get(self.key.as_ref()) else {
            return;
        };
        let matches_epoch = matches!(
            state.order.get(idx),
            Some(Entry::InFlight(epoch)) if *epoch == self.epoch
        );
        if matches_epoch {
            if let Some(slot) = state.order.get_mut(idx) {
                *slot = Entry::Uncached;
            }
            cache.cv.notify_all();
        }
    }
}

pub(crate) struct BatchPrepGuard<'a> {
    cache: &'a BatchPrepCache,
    key: SharedKey,
    epoch: u64,
    armed: bool,
}

impl BatchPrepGuard<'_> {
    /// Publish the prepared payload for `followers` peer ranks and wake waiters.
    pub(crate) fn publish(mut self, prep: Arc<SharedBatchPrep>, followers: usize) {
        self.armed = false;
        let mut state = self.cache.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(&idx) = state.entries.get(self.key.as_ref()) else {
            return;
        };
        let matches_epoch = matches!(
            state.order.get(idx),
            Some(Entry::InFlight(epoch)) if *epoch == self.epoch
        );
        if matches_epoch {
            if followers == 0 {
                state.remove_by_key(self.key.as_ref());
            } else if let Some(slot) = state.order.get_mut(idx) {
                *slot = Entry::Ready {
                    prep,
                    remaining: followers,
                };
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
        let Some(&idx) = state.entries.get(self.key.as_ref()) else {
            return;
        };
        let matches_epoch = matches!(
            state.order.get(idx),
            Some(Entry::InFlight(epoch)) if *epoch == self.epoch
        );
        if matches_epoch {
            if let Some(slot) = state.order.get_mut(idx) {
                *slot = Entry::Uncached;
            }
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
        state.next_epoch = state.next_epoch.wrapping_add(1);
        let epoch = state.next_epoch;
        let shared_key = Arc::new(key);
        let evicted_inflight = state.insert_new(Arc::clone(&shared_key), Entry::InFlight(epoch));
        if evicted_inflight {
            self.cv.notify_all();
        }
        Some(BatchPrepGuard {
            cache: self,
            key: shared_key,
            epoch,
            armed: true,
        })
    }

    /// Non-blocking single-owner shard claim for background DP-EP request
    /// preparation.
    ///
    /// Returns `Some(guard)` only when `key` is absent from the cache. When the
    /// owning GPU rank thread already reached `prepare_batch_lane` before this
    /// background task started, [`Self::consume_prepared`] leaves an
    /// `Entry::Uncached` tombstone; observing that tombstone here consumes and
    /// removes it immediately so background workers neither duplicate work nor
    /// accumulate stale tombstones.
    pub(crate) fn try_claim_dp_ep_shard(
        &self,
        key: (String, String),
    ) -> Option<BatchPrepGuard<'_>> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&idx) = state.entries.get(&key) {
            if matches!(state.order.get(idx), Some(Entry::Uncached)) {
                state.remove_by_key(&key);
            }
            return None;
        }
        state.next_epoch = state.next_epoch.wrapping_add(1);
        let epoch = state.next_epoch;
        let shared_key = Arc::new(key);
        let evicted_inflight = state.insert_new(Arc::clone(&shared_key), Entry::InFlight(epoch));
        if evicted_inflight {
            self.cv.notify_all();
        }
        Some(BatchPrepGuard {
            cache: self,
            key: shared_key,
            epoch,
            armed: true,
        })
    }

    /// Owned variant of [`Self::try_claim_dp_ep_shard`] backed by
    /// `Arc<RankWorld>`, allowing the poll front to reserve `Entry::InFlight`
    /// before pushing a job onto the rank channel and hand ownership of the
    /// guard across the channel to a background `dp-ep-prep` worker thread.
    pub(crate) fn try_claim_dp_ep_shard_owned(
        world: &Arc<super::RankWorld>,
        key: (String, String),
    ) -> Option<OwnedBatchPrepGuard> {
        let cache = world.batch_prep();
        let mut state = cache.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&idx) = state.entries.get(&key) {
            if matches!(state.order.get(idx), Some(Entry::Uncached)) {
                state.remove_by_key(&key);
            }
            return None;
        }
        state.next_epoch = state.next_epoch.wrapping_add(1);
        let epoch = state.next_epoch;
        let shared_key = Arc::new(key);
        let evicted_inflight = state.insert_new(Arc::clone(&shared_key), Entry::InFlight(epoch));
        if evicted_inflight {
            cache.cv.notify_all();
        }
        Some(OwnedBatchPrepGuard {
            world: Arc::clone(world),
            key: shared_key,
            epoch,
            armed: true,
        })
    }

    /// Non-blocking single-owner probe for a background-prepared DP-EP entry.
    ///
    /// Identical to [`Self::consume_prepared`] on `Ready`, `Uncached`, and
    /// absent entries, but returns [`TryConsumePrepared::InFlight`] immediately
    /// instead of calling `Condvar::wait` when the background worker is still
    /// running.
    pub(crate) fn try_consume_prepared(
        &self,
        key: (String, String),
        tombstone_on_miss: bool,
    ) -> TryConsumePrepared {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(&idx) = state.entries.get(&key) else {
            if tombstone_on_miss {
                let evicted_inflight = state.insert_new(Arc::new(key), Entry::Uncached);
                if evicted_inflight {
                    self.cv.notify_all();
                }
            }
            return TryConsumePrepared::Miss;
        };
        match state.order.get_mut(idx) {
            None => TryConsumePrepared::Miss,
            Some(Entry::InFlight(_)) => TryConsumePrepared::InFlight,
            Some(Entry::Ready { prep, remaining }) => {
                let shared = Arc::clone(prep);
                *remaining -= 1;
                let exhausted = *remaining == 0;
                if exhausted {
                    state.remove_by_key(&key);
                }
                #[cfg(test)]
                {
                    state.dp_ep_hits += 1;
                }
                TryConsumePrepared::Ready(shared)
            }
            Some(Entry::Uncached) => {
                state.remove_by_key(&key);
                TryConsumePrepared::Miss
            }
        }
    }

    /// Consume a background-prepared single-owner entry for a DP-EP rank.
    ///
    /// - If the background worker already finished (`Entry::Ready`), removes
    ///   the entry (when `remaining` drops to 0) and returns `Some(prep)` so
    ///   `SharedBatchPrep::into_local` moves it with zero copy.
    /// - If the background worker is already mid-preparation (`Entry::InFlight`),
    ///   waits for it to publish or drop instead of repeating JSON/render/BPE work.
    /// - If absent (`None`): returns `None` immediately so an idle rank pays no
    ///   thread-wakeup penalty; when `tombstone_on_miss` is true, records an
    ///   `Entry::Uncached` tombstone so a queued background task skips the key.
    pub(crate) fn consume_prepared(
        &self,
        key: (String, String),
        tombstone_on_miss: bool,
    ) -> Option<Arc<SharedBatchPrep>> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut waited = false;
        loop {
            let Some(&idx) = state.entries.get(&key) else {
                if !waited && tombstone_on_miss {
                    let evicted_inflight = state.insert_new(Arc::new(key), Entry::Uncached);
                    if evicted_inflight {
                        self.cv.notify_all();
                    }
                }
                return None;
            };
            match state.order.get_mut(idx) {
                None => return None,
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
                    let exhausted = *remaining == 0;
                    if exhausted {
                        state.remove_by_key(&key);
                    }
                    #[cfg(test)]
                    {
                        state.dp_ep_hits += 1;
                    }
                    return Some(shared);
                }
                Some(Entry::Uncached) => {
                    state.remove_by_key(&key);
                    return None;
                }
            }
        }
    }

    /// Remove any cached or in-flight entry for `key` (for example, when a
    /// stale DP-EP mid-wave join is purged before admission). Removing an
    /// `InFlight` entry invalidates its guard's epoch so a late publish drops
    /// cleanly instead of re-inserting.
    pub(crate) fn discard(&self, key: &(String, String)) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(removed) = state.remove_by_key(key) {
            if matches!(removed, Entry::InFlight(_)) {
                self.cv.notify_all();
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn dp_ep_hits(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .dp_ep_hits
    }

    pub(crate) fn acquire(&self, key: (String, String)) -> BatchPrepTicket<'_> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut waited = false;
        loop {
            let Some(&idx) = state.entries.get(&key) else {
                if waited {
                    return BatchPrepTicket::Bypass;
                }
                state.next_epoch = state.next_epoch.wrapping_add(1);
                let epoch = state.next_epoch;
                let shared_key = Arc::new(key);
                let evicted_inflight =
                    state.insert_new(Arc::clone(&shared_key), Entry::InFlight(epoch));
                if evicted_inflight {
                    self.cv.notify_all();
                }
                return BatchPrepTicket::Leader(BatchPrepGuard {
                    cache: self,
                    key: shared_key,
                    epoch,
                    armed: true,
                });
            };
            match state.order.get_mut(idx) {
                None => return BatchPrepTicket::Bypass,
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
                    let exhausted = *remaining == 0;
                    if exhausted {
                        state.remove_by_key(&key);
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
            ids: Arc::new(vec![prompt_id]),
            budget: 8,
            eos: ember_core::mtp::EosPolicy::default(),
            token_stops: Vec::new(),
            sampling: ember_core::stage::Sampling::default(),
            logprobs: None,
            grammar: None,
            packed_grammar: None,
            tool: false,
            native: None,
            reasoning_expected: false,
            session_boundary: 0,
            own_session_boundary: 0,
            replay_anchor: 0,
            structural_shared_boundary: 0,
            exact_end_ok: false,
            shared_head: false,
            images: Vec::new(),
            audio: None,
            media: crate::modality::MediaSpans::default(),
            streaming: false,
            include_usage: false,
            include_timings: false,
            continuous_usage_stats: false,
            test: crate::serve::TestControls::default(),
            cache_salt: None,
            prefix_requirement: crate::serve::PrefixRequirement::default(),
            n: 1,
        };
        SharedBatchPrep {
            req: serde_json::json!({ "prompt_id": prompt_id }).into(),
            input,
            reply: SharedLaneReply::Chat,
            local_chain: None,
            dm_chain: None,
            delta_tokens_saved: 0,
        }
    }

    #[test]
    fn evicted_prep_moves_only_after_other_hit_releases_it() {
        let cache = BatchPrepCache::default();
        let key = ("stamp".to_string(), "/v1/chat/completions".to_string());
        let mut prep = sample_prep(17);
        prep.input.token_stops.push(vec![42]);
        let stops = prep.input.token_stops.as_ptr();
        let ids = prep.input.ids.as_ptr();
        let guard = cache.try_claim_shard(key.clone()).expect("unclaimed");
        guard.publish(Arc::new(prep), 2);
        let BatchPrepTicket::Hit(first) = cache.acquire(key.clone()) else {
            panic!("expected first hit");
        };
        let BatchPrepTicket::Hit(last) = cache.acquire(key) else {
            panic!("expected second hit");
        };
        let copy = last.into_local();
        assert_eq!(copy.input.ids.as_ptr(), ids);
        assert_ne!(copy.input.token_stops.as_ptr(), stops);
        let moved = first.into_local();
        assert_eq!(moved.input.ids.as_ptr(), ids);
        assert_eq!(moved.input.token_stops.as_ptr(), stops);
        assert_eq!(moved.req, copy.req);
        assert_eq!(moved.input.ids, copy.input.ids);
    }

    #[test]
    fn native_ranks_share_configuration_not_parser_progress() {
        use ember_core::tool_parser::{NativeParser, NativeToolFormat, ParserConfig};

        let mut prep = sample_prep(17);
        let config = ParserConfig::new(NativeToolFormat::GlmArgumentTags);
        prep.input.native = Some(Arc::new(config));
        let shared = Arc::new(prep);
        let first = Arc::clone(&shared).into_local();
        let last = shared.into_local();
        let mut left = NativeParser::new(first.input.native.unwrap());
        let mut right = NativeParser::new(last.input.native.unwrap());
        assert!(std::ptr::eq(left.config(), right.config()));
        left.feed("left").unwrap();
        right.feed("right").unwrap();
        assert_eq!(left.finish().unwrap().content.as_deref(), Some("left"));
        assert_eq!(right.finish().unwrap().content.as_deref(), Some("right"));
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
        let first_claims = (Mutex::new(0usize), Condvar::new());

        std::thread::scope(|s| {
            for rank in 0..degree {
                let cache = Arc::clone(&cache);
                let first_claims = &first_claims;
                s.spawn(move || {
                    for idx in 0..lanes {
                        if idx % degree != rank {
                            continue;
                        }
                        let key = (format!("lane-{idx}"), "/v1/chat/completions".to_string());
                        let guard = cache.try_claim_shard(key.clone());
                        if idx == rank {
                            assert!(guard.is_some(), "rank {rank} missed its first shard");
                            // Hold each rank's first guard until all four have claimed.
                            // A lost claim or a panicking peer must fail, not hang CI.
                            let (count, ready) = first_claims;
                            let mut count = count.lock().unwrap();
                            *count += 1;
                            ready.notify_all();
                            let (count, _) = ready
                                .wait_timeout_while(
                                    count,
                                    std::time::Duration::from_secs(30),
                                    |n| *n < degree,
                                )
                                .unwrap();
                            assert_eq!(*count, degree, "first shard claims did not overlap");
                        }
                        if let Some(guard) = guard {
                            // Duplicate non-blocking claim on the same key returns None.
                            assert!(cache.try_claim_shard(key).is_none());
                            guard.publish(Arc::new(sample_prep(idx as u32)), degree);
                        }
                    }
                    for idx in 0..lanes {
                        let key = (format!("lane-{idx}"), "/v1/chat/completions".to_string());
                        match cache.acquire(key) {
                            BatchPrepTicket::Hit(shared) => {
                                assert_eq!(shared.input.ids.as_slice(), &[idx as u32]);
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

        let state = cache.state.lock().unwrap();
        assert!(state.entries.is_empty());
        assert!(state.order.is_empty());
    }

    #[test]
    fn grammar_lanes_share_batch_prep_entries_with_independent_parsers_and_zero_copy_last_rank() {
        const TOK_JSON: &str = r#"{
            "version": "1.0",
            "decoder": {"type": "ByteLevel"},
            "model": {
                "type": "BPE",
                "vocab": {
                    "{": 0, "}": 1, "\"": 2, ":": 3, "a": 4, "1": 5, "2": 6, "<eos>": 7
                },
                "merges": []
            },
            "added_tokens": [{"id": 7, "content": "<eos>", "special": true}]
        }"#;
        let engine =
            ember_core::grammar::GrammarEngine::from_tokenizer_json(TOK_JSON.as_bytes(), 7, 1)
                .expect("grammar engine");
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"a": {"enum": [1, 2]}},
            "required": ["a"],
            "additionalProperties": false
        });
        let lane = crate::grammar_serve::GrammarLane::new(&engine, schema).expect("grammar lane");
        let initial_mask = lane.launch_mask().to_vec();
        let orig_mask_ptr = lane.mask.as_ptr();

        let mut prep = sample_prep(99);
        prep.input.grammar = Some(lane);
        let orig_ids_ptr = prep.input.ids.as_ptr();

        let cache = BatchPrepCache::default();
        let key = (
            "grammar-stamp".to_string(),
            "/v1/chat/completions".to_string(),
        );
        let guard = cache.try_claim_shard(key.clone()).expect("unclaimed");
        guard.publish(Arc::new(prep), 4);

        let mut locals = Vec::with_capacity(4);
        for _ in 0..4 {
            let BatchPrepTicket::Hit(shared) = cache.acquire(key.clone()) else {
                panic!("expected Hit for grammar lane");
            };
            locals.push(shared.into_local());
        }
        // First 3 ranks cloned while shared; 4th rank moved zero-copy once cache evicted.
        assert_eq!(locals[3].input.ids.as_ptr(), orig_ids_ptr);
        assert_eq!(
            locals[3].input.grammar.as_ref().unwrap().mask.as_ptr(),
            orig_mask_ptr
        );
        for local in &locals {
            assert_eq!(local.input.ids.as_ptr(), orig_ids_ptr);
            assert_eq!(
                local.input.grammar.as_ref().unwrap().launch_mask(),
                initial_mask.as_slice()
            );
        }
        // Advance rank 0 and rank 1 along different valid branches (`{"a":1}` vs `{"a":2}`).
        let mut g0 = locals[0].input.grammar.take().unwrap();
        let mut g1 = locals[1].input.grammar.take().unwrap();
        g0.advance(&[0, 2, 4, 2, 3, 5]).unwrap();
        g1.advance(&[0, 2, 4, 2, 3, 6]).unwrap();
        assert_eq!(g0.launch_mask(), g1.launch_mask());
        g0.advance(&[1]).unwrap();
        assert!(g0.complete);
        assert!(!g1.complete);
    }

    #[test]
    fn dp_ep_consume_prepared_moves_zero_copy_and_removes_entry() {
        let cache = BatchPrepCache::default();
        let key = ("dp-ep-1.0".to_string(), "/v1/chat/completions".to_string());
        let prep = sample_prep(42);
        let orig_ids_ptr = prep.input.ids.as_ptr();
        let guard = cache.try_claim_dp_ep_shard(key.clone()).expect("unclaimed");
        guard.publish(Arc::new(prep), 1);

        let shared = cache
            .consume_prepared(key.clone(), true)
            .expect("single-owner hit");
        assert_eq!(Arc::strong_count(&shared), 1, "cache dropped its handle");
        let local = shared.into_local();
        assert_eq!(local.input.ids.as_ptr(), orig_ids_ptr);
        assert_eq!(cache.dp_ep_hits(), 1);
        let state = cache.state.lock().unwrap();
        assert!(state.entries.is_empty());
        assert!(state.order.is_empty());
    }

    #[test]
    fn dp_ep_consume_prepared_waits_for_inflight_publish_and_drop() {
        let cache = Arc::new(BatchPrepCache::default());
        let pub_key = ("dp-ep-pub".to_string(), "/v1/chat/completions".to_string());
        let drop_key = ("dp-ep-drop".to_string(), "/v1/chat/completions".to_string());

        // Publish path: consumer blocks on InFlight and wakes with Ready.
        let guard = cache
            .try_claim_dp_ep_shard(pub_key.clone())
            .expect("unclaimed");
        let c1 = Arc::clone(&cache);
        let k1 = pub_key.clone();
        let waiter = std::thread::spawn(move || c1.consume_prepared(k1, true));
        wait_for_followers(&cache, 1);
        guard.publish(Arc::new(sample_prep(77)), 1);
        let hit = waiter.join().unwrap().expect("published hit");
        assert_eq!(hit.input.ids.as_slice(), &[77]);

        // Drop path: worker fails/refuses, guard drops Uncached, consumer gets None.
        let guard = cache
            .try_claim_dp_ep_shard(drop_key.clone())
            .expect("unclaimed");
        let c2 = Arc::clone(&cache);
        let k2 = drop_key.clone();
        let waiter = std::thread::spawn(move || c2.consume_prepared(k2, true));
        wait_for_followers(&cache, 1);
        drop(guard);
        assert!(waiter.join().unwrap().is_none());
        let state = cache.state.lock().unwrap();
        assert!(state.entries.is_empty());
    }

    #[test]
    fn dp_ep_miss_tombstone_skips_late_worker_and_cleans_up() {
        let cache = BatchPrepCache::default();
        let key = ("dp-ep-idle".to_string(), "/v1/chat/completions".to_string());

        // Rank thread arrives first on an idle GPU: immediate miss + tombstone.
        assert!(cache.consume_prepared(key.clone(), true).is_none());
        assert_eq!(cache.state.lock().unwrap().entries.len(), 1);

        // Late background worker pops task: observes tombstone, skips work, cleans up.
        assert!(cache.try_claim_dp_ep_shard(key.clone()).is_none());
        let state = cache.state.lock().unwrap();
        assert!(state.entries.is_empty());
        assert!(state.order.is_empty());
    }

    #[test]
    fn dp_ep_discard_frees_ready_and_invalidates_inflight() {
        let cache = Arc::new(BatchPrepCache::default());
        let ready_key = (
            "dp-ep-stale-ready".to_string(),
            "/v1/chat/completions".to_string(),
        );
        let guard = cache
            .try_claim_dp_ep_shard(ready_key.clone())
            .expect("unclaimed");
        guard.publish(Arc::new(sample_prep(11)), 1);
        cache.discard(&ready_key);
        assert!(cache.consume_prepared(ready_key, false).is_none());

        let inflight_key = (
            "dp-ep-stale-inflight".to_string(),
            "/v1/chat/completions".to_string(),
        );
        let guard = cache
            .try_claim_dp_ep_shard(inflight_key.clone())
            .expect("unclaimed");
        let c = Arc::clone(&cache);
        let k = inflight_key.clone();
        let waiter = std::thread::spawn(move || c.consume_prepared(k, false));
        wait_for_followers(&cache, 1);
        cache.discard(&inflight_key);
        assert!(waiter.join().unwrap().is_none());
        // Late publish after discard must be a clean no-op.
        guard.publish(Arc::new(sample_prep(12)), 1);
        let state = cache.state.lock().unwrap();
        assert!(state.entries.is_empty());
        assert!(state.order.is_empty());
    }

    #[test]
    fn fifo_slab_matches_legacy_vecdeque_oracle_under_randomized_churn() {
        use std::collections::VecDeque;

        #[derive(Default)]
        struct LegacyOracle {
            entries: HashMap<PrepKey, (u32, usize)>,
            order: VecDeque<PrepKey>,
        }

        impl LegacyOracle {
            fn insert(&mut self, key: PrepKey, val: u32, rem: usize) {
                if self.entries.contains_key(&key) {
                    return;
                }
                while self.entries.len() >= MAX_ENTRIES {
                    let Some(oldest) = self.order.pop_front() else {
                        break;
                    };
                    self.entries.remove(&oldest);
                }
                self.entries.insert(key.clone(), (val, rem));
                self.order.push_back(key);
            }

            fn consume(&mut self, key: &PrepKey) -> Option<u32> {
                let (val, rem) = self.entries.get_mut(key)?;
                let out = *val;
                *rem -= 1;
                if *rem == 0 {
                    self.entries.remove(key);
                    self.order.retain(|k| k != key);
                }
                Some(out)
            }

            fn discard(&mut self, key: &PrepKey) {
                if self.entries.remove(key).is_some() {
                    self.order.retain(|k| k != key);
                }
            }
        }

        let cache = BatchPrepCache::default();
        let mut oracle = LegacyOracle::default();
        let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        // Drive past `MAX_ENTRIES` with mixed inserts, middle/head/tail removals,
        // multi-consumer hits, discards, and FIFO evictions.
        let key_space = (MAX_ENTRIES + 512) as u64;
        for step in 0..8_000u32 {
            let op = next_u64() % 10;
            let id = (next_u64() % key_space) as u32;
            let key = (format!("req-{id:05}"), "/v1/chat/completions".to_string());
            if op < 5 {
                let rem = (next_u64() % 3 + 1) as usize;
                let was_absent = !oracle.entries.contains_key(&key);
                let guard = cache.try_claim_shard(key.clone());
                assert_eq!(guard.is_some(), was_absent, "step {step} claim mismatch");
                if let Some(g) = guard {
                    g.publish(Arc::new(sample_prep(id)), rem);
                    oracle.insert(key, id, rem);
                }
            } else if op < 8 {
                let expected = oracle.consume(&key);
                let got = cache
                    .consume_prepared(key.clone(), false)
                    .map(|p| p.input.ids[0]);
                assert_eq!(got, expected, "step {step} consume mismatch");
            } else {
                oracle.discard(&key);
                cache.discard(&key);
            }

            if step % 250 == 0 {
                let state = cache.state.lock().unwrap();
                assert_eq!(state.entries.len(), oracle.entries.len());
                assert_eq!(state.order.len(), oracle.order.len());
                assert!(
                    state.order.slots.len() <= MAX_ENTRIES,
                    "slab must stay bounded by MAX_ENTRIES"
                );
                // Walk linked list forward and compare exact FIFO order to oracle.
                let mut cur = state.order.head;
                let mut prev = NO_LINK;
                let mut seen = Vec::with_capacity(state.order.len());
                while let Some(idx) = cur {
                    let node = state.order.slots[idx].as_ref().expect("live node");
                    assert_eq!(node.prev, prev);
                    assert_eq!(state.entries.get(node.key.as_ref()), Some(&idx));
                    seen.push(node.key.as_ref().clone());
                    prev = idx;
                    cur = (node.next != NO_LINK).then_some(node.next);
                }
                assert_eq!(seen.len(), oracle.order.len());
                for (a, b) in seen.iter().zip(oracle.order.iter()) {
                    assert_eq!(a, b, "step {step} FIFO order diverged");
                }
            }
        }
    }

    #[test]
    fn try_consume_prepared_is_nonblocking_and_owned_cancel_leaves_no_tombstone() {
        let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
        let key_a = ("stamp-a".to_string(), "/v1/chat/completions".to_string());
        let key_b = ("stamp-b".to_string(), "/v1/chat/completions".to_string());
        let key_c = ("stamp-c".to_string(), "/v1/chat/completions".to_string());

        // 1. Owned front claim makes `Entry::InFlight` visible immediately;
        //    `try_consume_prepared` returns `InFlight` without blocking.
        let guard_a = BatchPrepCache::try_claim_dp_ep_shard_owned(&world, key_a.clone())
            .expect("owned claim succeeds");
        assert!(matches!(
            world.batch_prep().try_consume_prepared(key_a.clone(), true),
            TryConsumePrepared::InFlight
        ));

        // Publishing with precomputed chains delivers exact `Arc` pointers.
        let mut prep_a = sample_prep(42);
        let local_chain = Arc::new(crate::session_cache::BlockChain::new(
            16,
            [0x11; 32],
            &prep_a.input.ids,
        ));
        let dm_chain = Arc::new(crate::session_cache::BlockChain::new(
            16,
            [0x00; 32],
            &prep_a.input.ids,
        ));
        prep_a.local_chain = Some(Arc::clone(&local_chain));
        prep_a.dm_chain = Some(Arc::clone(&dm_chain));
        guard_a.publish(Arc::new(prep_a), 1);

        let shared = match world.batch_prep().try_consume_prepared(key_a.clone(), true) {
            TryConsumePrepared::Ready(shared) => shared,
            _ => panic!("expected Ready after publish"),
        };
        assert!(Arc::ptr_eq(
            shared.local_chain.as_ref().expect("local_chain"),
            &local_chain
        ));
        assert!(Arc::ptr_eq(
            shared.dm_chain.as_ref().expect("dm_chain"),
            &dm_chain
        ));

        // 2. Canceling an unsubmitted front claim removes `InFlight` cleanly
        //    without leaving an `Entry::Uncached` tombstone behind.
        let guard_b = BatchPrepCache::try_claim_dp_ep_shard_owned(&world, key_b.clone())
            .expect("owned claim b");
        guard_b.cancel();
        let reclaimed_b = BatchPrepCache::try_claim_dp_ep_shard_owned(&world, key_b.clone())
            .expect("cancel must not leave an Uncached tombstone blocking re-claim");
        reclaimed_b.cancel();

        // 3. Dropping an armed owned guard transitions `InFlight -> Uncached`
        //    so `try_consume_prepared` immediately returns `Miss` (inline fallback).
        let guard_c = BatchPrepCache::try_claim_dp_ep_shard_owned(&world, key_c.clone())
            .expect("owned claim c");
        drop(guard_c);
        assert!(matches!(
            world.batch_prep().try_consume_prepared(key_c, true),
            TryConsumePrepared::Miss
        ));
    }

    #[test]
    #[ignore = "CPU release microbenchmark: run with --release -- --ignored --nocapture"]
    fn bench_batch_prep_fifo_slab_vs_legacy_vecdeque_retain() {
        use std::collections::VecDeque;

        let shared_prep = Arc::new(sample_prep(1));
        for n in [128usize, 512, 1024, 2048] {
            let keys: Vec<PrepKey> = (0..n)
                .map(|i| {
                    (
                        format!("front-stamp-{i:06}.0"),
                        "/v1/chat/completions".to_string(),
                    )
                })
                .collect();
            let iters = if n >= 1024 { 10 } else { 40 };

            // Legacy: HashMap + VecDeque::retain per removal (LIFO/middle removal pattern).
            let mut legacy_hits = 0usize;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let mut entries: HashMap<PrepKey, Arc<SharedBatchPrep>> = HashMap::with_capacity(n);
                let mut order: VecDeque<PrepKey> = VecDeque::with_capacity(n);
                for k in &keys {
                    entries.insert(k.clone(), Arc::clone(&shared_prep));
                    order.push_back(k.clone());
                }
                for k in keys.iter().rev() {
                    if entries.remove(k).is_some() {
                        order.retain(|item| item != k);
                        legacy_hits += 1;
                    }
                }
            }
            let legacy_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            // New: BatchPrepCache O(1) intrusive FIFO slab.
            let cache = BatchPrepCache::default();
            let mut slab_hits = 0usize;
            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                for k in &keys {
                    let g = cache.try_claim_dp_ep_shard(k.clone()).unwrap();
                    g.publish(Arc::clone(&shared_prep), 1);
                }
                for k in keys.iter().rev() {
                    if cache.consume_prepared(k.clone(), false).is_some() {
                        slab_hits += 1;
                    }
                }
            }
            let slab_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
            assert_eq!(legacy_hits, slab_hits);
            eprintln!(
                "[bench_batch_prep] N={n}: legacy_retain={legacy_us:.2} us/wave -> o1_slab={slab_us:.2} us/wave ({:.2}x)",
                legacy_us / slab_us.max(1e-9)
            );
        }
    }
}
