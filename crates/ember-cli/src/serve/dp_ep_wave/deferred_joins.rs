//! Deferred continuous DP-EP join queue and cold shared-head pioneer gating.
//!
//! Extracted from `serve/dp_ep_wave.rs` to keep the wave loop module under the
//! repository file-size guard.

use std::collections::hash_map::RandomState;
use std::collections::VecDeque;
use std::hash::BuildHasher;
use std::sync::mpsc::Receiver;
use std::sync::OnceLock;

use super::super::admit::{PreparedBatchAdmission, PreparedBatchJoin, PreparedJoinOutcome};
use super::super::*;
use super::{dp_ep_join_epoch, lane_is_decode_ready, DP_EP_BARRIER_PATH};
use crate::rank_group::RankWorld;

const INLINE_SLOT_WORDS: usize = 8; // Covers up to 512 physical lanes/rank on the stack.
const INLINE_PIONEER_CAP: usize = 8;

/// Maximum time a continuous DP-EP join stays deferred waiting on an
/// `Entry::InFlight` background `dp-ep-prep` worker before falling back to a
/// blocking consume so a stalled worker can never starve a request.
const DP_EP_PRE_PREP_DEFER_BUDGET: std::time::Duration = std::time::Duration::from_millis(500);

#[cfg(test)]
std::thread_local! {
    /// Make the next prepared join admitted by
    /// [`Serving::admit_deferred_dp_ep_joins_with_fleet`] look like a deferred
    /// host-tier return. The CPU replay fixture has no device transfer engine
    /// to enqueue a real paced host restore.
    static FORCE_NEXT_HOST_RETURN_PENDING: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

#[cfg(test)]
fn force_next_deferred_join_host_return_pending() {
    FORCE_NEXT_HOST_RETURN_PENDING.with(|force| force.set(true));
}

/// Process-local randomized salt for open-addressed `SharedHeadKey` hashing so
/// adversarial prompt/preamble digests cannot induce predictable probe chains.
fn pioneer_hash_salt() -> u64 {
    static SALT: OnceLock<u64> = OnceLock::new();
    *SALT.get_or_init(|| {
        let state = RandomState::new();
        let h = state.hash_one(0x9e37_79b9_7f4a_7c15u64);
        h | 1
    })
}

#[inline]
fn hash_shared_head_key(key: SharedHeadKey, salt: u64) -> u64 {
    let tag =
        ((u64::from(key.arm == StateArm::Speculative)) << 1) | u64::from(key.reasoning_expected);
    let mut x = key.digest ^ (key.boundary as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ salt;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= tag.wrapping_mul(0x94d0_49bb_1331_11eb);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Bitset of occupied physical lane slots in `0..max_batch` with a monotonic
/// lowest-free-word cursor.
///
/// Mirrors `free_slot_for_lanes(lives, max_batch)` (`lowest s in 0..max_batch`
/// absent from `lives`) in `O(lives.len() + max_batch / 64)` setup and `O(1)`
/// amortized lookup/mark across a batch of sequential admissions that only
/// push new lanes onto `lives`.
struct OccupiedSlotSet {
    max_batch: usize,
    words_len: usize,
    next_word: usize,
    inline: [u64; INLINE_SLOT_WORDS],
    heap: Vec<u64>,
}

impl OccupiedSlotSet {
    fn from_lanes(lives: &[Live], max_batch: usize) -> Self {
        let words_len = max_batch.div_ceil(64);
        let mut inline = [0u64; INLINE_SLOT_WORDS];
        let mut heap = if words_len > INLINE_SLOT_WORDS {
            vec![0u64; words_len]
        } else {
            Vec::new()
        };
        let words: &mut [u64] = if words_len > INLINE_SLOT_WORDS {
            &mut heap
        } else {
            &mut inline[..words_len]
        };
        // Mark trailing out-of-range bits in the final word as occupied so
        // `word != u64::MAX` is an exact test for a free slot in `0..max_batch`.
        let rem = max_batch & 63;
        if rem != 0 && words_len > 0 {
            words[words_len - 1] = !((1u64 << rem) - 1);
        }
        for lane in lives {
            if let Ok(slot) = usize::try_from(lane.slot) {
                if slot < max_batch {
                    words[slot >> 6] |= 1u64 << (slot & 63);
                }
            }
        }
        let mut set = Self {
            max_batch,
            words_len,
            next_word: 0,
            inline,
            heap,
        };
        set.advance_cursor();
        set
    }

    #[inline]
    fn words(&self) -> &[u64] {
        if self.words_len > INLINE_SLOT_WORDS {
            &self.heap
        } else {
            &self.inline[..self.words_len]
        }
    }

    #[inline]
    fn words_mut(&mut self) -> &mut [u64] {
        if self.words_len > INLINE_SLOT_WORDS {
            &mut self.heap
        } else {
            &mut self.inline[..self.words_len]
        }
    }

    #[inline]
    fn advance_cursor(&mut self) {
        let words = self.words();
        let mut idx = self.next_word;
        while idx < self.words_len && words[idx] == u64::MAX {
            idx += 1;
        }
        self.next_word = idx;
    }

    #[inline]
    fn peek_free(&self) -> Option<usize> {
        if self.next_word >= self.words_len {
            return None;
        }
        let word = self.words()[self.next_word];
        debug_assert_ne!(word, u64::MAX);
        let slot = (self.next_word << 6) + (!word).trailing_zeros() as usize;
        (slot < self.max_batch).then_some(slot)
    }

    #[inline]
    fn mark_slot(&mut self, slot: i64) {
        let Ok(slot) = usize::try_from(slot) else {
            return;
        };
        if slot >= self.max_batch {
            return;
        }
        let word_idx = slot >> 6;
        let became_full = {
            let words = self.words_mut();
            words[word_idx] |= 1u64 << (slot & 63);
            words[word_idx] == u64::MAX
        };
        if word_idx == self.next_word && became_full {
            self.advance_cursor();
        }
    }
}

/// Compact deduplicated set of active rank-local [`SharedHeadKey`] pioneers.
///
/// Uses an inline 8-slot stack array with zero heap allocation for the common
/// single/small-preamble case and spills to a seeded open-addressed table once
/// distinct pioneers exceed `INLINE_PIONEER_CAP`, keeping membership and
/// insertion `O(1)` at C256–C512 per rank.
struct ActivePioneerSet {
    inline: [Option<SharedHeadKey>; INLINE_PIONEER_CAP],
    inline_len: usize,
    table: Vec<Option<SharedHeadKey>>,
    table_len: usize,
    salt: u64,
}

impl ActivePioneerSet {
    fn from_lanes(lives: &[Live]) -> Self {
        let mut set = Self {
            inline: [None; INLINE_PIONEER_CAP],
            inline_len: 0,
            table: Vec::new(),
            table_len: 0,
            salt: 0,
        };
        for lane in lives {
            if let Some(key) = lane.active_shared_head_pioneer() {
                set.insert(key);
            }
        }
        set
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.inline_len == 0 && self.table_len == 0
    }

    #[inline]
    fn contains(&self, key: &SharedHeadKey) -> bool {
        if self.table.is_empty() {
            return self.inline[..self.inline_len]
                .iter()
                .any(|slot| slot.as_ref() == Some(key));
        }
        let mask = self.table.len() - 1;
        let mut idx = (hash_shared_head_key(*key, self.salt) as usize) & mask;
        loop {
            match self.table[idx] {
                Some(existing) if existing == *key => return true,
                Some(_) => idx = (idx + 1) & mask,
                None => return false,
            }
        }
    }

    fn insert(&mut self, key: SharedHeadKey) -> bool {
        if self.table.is_empty() {
            for existing in &self.inline[..self.inline_len] {
                if *existing == Some(key) {
                    return false;
                }
            }
            if self.inline_len < INLINE_PIONEER_CAP {
                self.inline[self.inline_len] = Some(key);
                self.inline_len += 1;
                return true;
            }
            self.promote_to_table();
        }
        if (self.table_len + 1) * 2 > self.table.len() {
            self.grow_table(self.table.len() * 2);
        }
        Self::insert_into_table(&mut self.table, self.salt, &mut self.table_len, key)
    }

    fn promote_to_table(&mut self) {
        self.salt = pioneer_hash_salt();
        self.table = vec![None; INLINE_PIONEER_CAP * 4];
        self.table_len = 0;
        for slot in &mut self.inline[..self.inline_len] {
            if let Some(k) = slot.take() {
                Self::insert_into_table(&mut self.table, self.salt, &mut self.table_len, k);
            }
        }
        self.inline_len = 0;
    }

    fn grow_table(&mut self, new_cap: usize) {
        let mut next = vec![None; new_cap.max(32)];
        let mut next_len = 0usize;
        for k in self.table.drain(..).flatten() {
            Self::insert_into_table(&mut next, self.salt, &mut next_len, k);
        }
        self.table = next;
        self.table_len = next_len;
    }

    #[inline]
    fn insert_into_table(
        table: &mut [Option<SharedHeadKey>],
        salt: u64,
        len: &mut usize,
        key: SharedHeadKey,
    ) -> bool {
        let mask = table.len() - 1;
        let mut idx = (hash_shared_head_key(key, salt) as usize) & mask;
        loop {
            match table[idx] {
                Some(existing) if existing == key => return false,
                Some(_) => idx = (idx + 1) & mask,
                None => {
                    table[idx] = Some(key);
                    *len += 1;
                    return true;
                }
            }
        }
    }

    fn iter_narrow_keys(
        &self,
    ) -> impl Iterator<Item = crate::dual_mode::runtime::NarrowHeadKey> + '_ {
        let slice: &[Option<SharedHeadKey>] = if self.table.is_empty() {
            &self.inline[..self.inline_len]
        } else {
            &self.table
        };
        slice
            .iter()
            .filter_map(|slot| slot.map(SharedHeadKey::as_narrow_key))
    }
}

pub(super) enum DeferredDpEpPayload {
    Raw(BatchRow),
    /// A raw DP-EP join whose background `dp-ep-prep` worker is still
    /// tokenizing (`Entry::InFlight`), parked here until `Entry::Ready` or
    /// `DP_EP_PRE_PREP_DEFER_BUDGET` elapses so active GPU waves never stall.
    PrepInFlight {
        row: BatchRow,
        since: std::time::Instant,
    },
    Prepared {
        join: Box<PreparedBatchJoin>,
        head_key: Option<SharedHeadKey>,
    },
}

pub(super) struct DeferredDpEpJoin {
    pub(super) payload: DeferredDpEpPayload,
    pub(super) _permit: Option<PendingPermit>,
}

impl DeferredDpEpJoin {
    #[inline]
    pub(super) fn head_key(&self) -> crate::serve::DeferredJoinHeadKey {
        match &self.payload {
            DeferredDpEpPayload::Prepared { join, .. } => {
                crate::serve::DeferredJoinHeadKey::Prepared {
                    box_ptr: (join.as_ref() as *const PreparedBatchJoin) as usize,
                    enqueued_at: join.enqueued_at,
                }
            }
            DeferredDpEpPayload::Raw(row) => crate::serve::DeferredJoinHeadKey::Raw {
                body_ptr: row.body.as_ptr() as usize,
                enqueued_at: row.enqueued_at,
            },
            DeferredDpEpPayload::PrepInFlight { row, .. } => {
                crate::serve::DeferredJoinHeadKey::PrepInFlight {
                    body_ptr: row.body.as_ptr() as usize,
                    enqueued_at: row.enqueued_at,
                }
            }
        }
    }

    #[inline]
    pub(super) fn is_dp_ep_barrier(&self) -> bool {
        matches!(
            &self.payload,
            DeferredDpEpPayload::Raw(row)
                if row.method == "POST" && row.path == DP_EP_BARRIER_PATH
        )
    }

    /// True when this deferred join carries `RequestPriority::Interactive`
    /// (via `X-Ember-Priority` header or top-level JSON `"priority"` /
    /// `"service_tier"` on raw/in-flight rows, or resolved request JSON on
    /// prepared joins).
    #[inline]
    pub(super) fn is_interactive(&self) -> bool {
        match &self.payload {
            DeferredDpEpPayload::Raw(row) | DeferredDpEpPayload::PrepInFlight { row, .. } => {
                qos::raw_request_is_interactive(&row.headers, &row.body)
            }
            DeferredDpEpPayload::Prepared { join, .. } => {
                priority_from_req(&join.lane.req) == RequestPriority::Interactive
            }
        }
    }
}

/// Maximum consecutive `Interactive` joins allowed to bypass a waiting
/// `Normal`/`Background` join in `deferred_joins` before one non-interactive
/// join is preserved ahead of subsequent interactive arrivals (bounded
/// anti-starvation under sustained interactive floods).
pub(super) const DP_EP_DEFERRED_INTERACTIVE_BURST_CAP: usize = 8;

/// Insert an `Interactive` deferred join into `deferred_joins[start..=limit]`,
/// jumping ahead of queued `Normal`/`Background` joins up to
/// [`DP_EP_DEFERRED_INTERACTIVE_BURST_CAP`] consecutive interactive entries per
/// waiting non-interactive join while preserving FIFO order among interactive
/// peers and never crossing any `DP_EP_BARRIER_PATH` barrier outside `[start, limit]`.
fn insert_interactive_in_range(
    deferred_joins: &mut VecDeque<DeferredDpEpJoin>,
    join: DeferredDpEpJoin,
    start: usize,
    limit: usize,
) {
    let mut pos = start;
    let mut consecutive_interactive = 0usize;
    while pos < limit {
        if deferred_joins[pos].is_interactive() {
            consecutive_interactive += 1;
            pos += 1;
        } else if consecutive_interactive < DP_EP_DEFERRED_INTERACTIVE_BURST_CAP {
            break;
        } else {
            // Guarantee at least one waiting Normal/Background join every
            // `DP_EP_DEFERRED_INTERACTIVE_BURST_CAP` interactive arrivals.
            pos += 1;
            consecutive_interactive = 0;
        }
    }
    deferred_joins.insert(pos, join);
}

/// Enqueue a newly arrived deferred DP-EP join: `Interactive` requests bypass
/// queued `Normal`/`Background` joins up to [`DP_EP_DEFERRED_INTERACTIVE_BURST_CAP`]
/// consecutive interactive entries per waiting non-interactive join while
/// strictly preserving FIFO order among interactive peers and never crossing
/// any `DP_EP_BARRIER_PATH` barrier.
pub(super) fn enqueue_deferred_join(
    deferred_joins: &mut VecDeque<DeferredDpEpJoin>,
    join: DeferredDpEpJoin,
) {
    if !join.is_dp_ep_barrier() && join.is_interactive() {
        let start = deferred_joins
            .iter()
            .rposition(DeferredDpEpJoin::is_dp_ep_barrier)
            .map_or(0, |idx| idx + 1);
        let limit = deferred_joins.len();
        insert_interactive_in_range(deferred_joins, join, start, limit);
    } else {
        deferred_joins.push_back(join);
    }
}

/// Re-queue an `Interactive` join that was popped from the front of
/// `deferred_joins` during [`Serving::admit_deferred_dp_ep_joins_with_fleet`]
/// and deferred (e.g. `PrepInFlight`, `AsyncInFlight`, pioneer-blocked, or
/// capacity/VRAM-busy). Inserts strictly before the first remaining
/// `DP_EP_BARRIER_PATH` barrier (since any popped item preceded every barrier
/// still in `deferred_joins`) while preserving interactive precedence and the
/// bounded [`DP_EP_DEFERRED_INTERACTIVE_BURST_CAP`] fairness cap.
fn requeue_interactive_deferred_join(
    deferred_joins: &mut VecDeque<DeferredDpEpJoin>,
    join: DeferredDpEpJoin,
) {
    let limit = deferred_joins
        .iter()
        .position(DeferredDpEpJoin::is_dp_ep_barrier)
        .unwrap_or(deferred_joins.len());
    insert_interactive_in_range(deferred_joins, join, 0, limit);
}

pub(super) fn fail_deferred_joins(
    deferred: &mut VecDeque<DeferredDpEpJoin>,
    metrics: &mut Metrics,
    error: &anyhow::Error,
    context_dead: bool,
) {
    while let Some(item) = deferred.pop_front() {
        let mut conn = match item.payload {
            DeferredDpEpPayload::Raw(row) | DeferredDpEpPayload::PrepInFlight { row, .. } => {
                NetConn::new(row.stream)
            }
            DeferredDpEpPayload::Prepared { join, .. } => join.conn,
        };
        note_failure(&mut conn, metrics, error, context_dead);
    }
}

pub(super) fn discard_dp_ep_batch_prep(world: &RankWorld, path: &str, headers: &str) {
    if let Some(stamp_key) = RequestStamp::from_headers(headers).witness_key() {
        world.batch_prep().discard(&(stamp_key, path.to_owned()));
    }
}

impl Serving {
    /// Drop any deferred DP-EP join whose client (or proxy relay) has already
    /// hung up before the join ever claims a physical GPU slot, releasing its
    /// `PendingPermit` and closing its rank socket immediately.
    pub(super) fn prune_disconnected_dp_ep_joins(
        &mut self,
        world: &RankWorld,
        deferred_joins: &mut VecDeque<DeferredDpEpJoin>,
    ) {
        if deferred_joins.is_empty() {
            return;
        }
        deferred_joins.retain(|item| {
            let disconnected = match &item.payload {
                DeferredDpEpPayload::Raw(row) | DeferredDpEpPayload::PrepInFlight { row, .. } => {
                    if peer_closed(&row.stream) {
                        discard_dp_ep_batch_prep(world, &row.path, &row.headers);
                        true
                    } else {
                        false
                    }
                }
                DeferredDpEpPayload::Prepared { join, .. } => peer_closed(&join.conn.stream),
            };
            if disconnected {
                self.metrics.offline_completions += 1;
                serve_err!(
                    "[  info  ] stream. client disconnected while queued for DP-EP admission; \
                     request dropped"
                );
            }
            !disconnected
        });
    }

    /// Cancel and retire any live DP-EP lane whose client socket has
    /// disconnected (`StreamMux` `POLLRDHUP`/write failure, or `peer_closed`
    /// for non-streaming / fallback lanes) before the next prefill, host
    /// restore, narrow, or wide decode step runs.
    pub(super) fn retire_disconnected_dp_ep_lanes(
        &mut self,
        lives: &mut Vec<Live>,
        first_error: &mut Option<anyhow::Error>,
    ) {
        let mut any_cancelled = false;
        for lane in lives.iter_mut() {
            if lane.done || lane.gone {
                continue;
            }
            if lane.sink.client_disconnected() {
                lane.gone = true;
                lane.stopped = true;
                lane.done = true;
                note_offline_completion(&mut self.metrics, lane.public_id(), lane.out.len());
                any_cancelled = true;
            }
        }
        if any_cancelled {
            self.sweep_done_lanes(lives, first_error);
        }
    }

    /// Pull any mid-wave continuous DP-EP join requests targeting the current
    /// epoch (`self.generation`) from `work`/`queue`, purge stale joins from
    /// older epochs, forget synthetic wave ids in `WaveDelivery`, and admit
    /// deferred joins into any free physical slots on this rank.
    #[cfg(test)]
    pub(super) fn ingest_dp_ep_joins(
        &mut self,
        world: &RankWorld,
        work: &Receiver<Job>,
        queue: &mut crate::admission::Queue<Job>,
        deferred_joins: &mut VecDeque<DeferredDpEpJoin>,
        lives: &mut Vec<Live>,
        barrier_conns: &mut Vec<NetConn>,
    ) {
        self.ingest_dp_ep_joins_with_fleet(
            world,
            work,
            queue,
            deferred_joins,
            lives,
            barrier_conns,
            false,
            &mut super::cp_wide_exec::WideCpHelperPool::default(),
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn ingest_dp_ep_joins_with_fleet(
        &mut self,
        world: &RankWorld,
        work: &Receiver<Job>,
        queue: &mut crate::admission::Queue<Job>,
        deferred_joins: &mut VecDeque<DeferredDpEpJoin>,
        lives: &mut Vec<Live>,
        barrier_conns: &mut Vec<NetConn>,
        peer_ranks_active: bool,
        helpers: &mut super::cp_wide_exec::WideCpHelperPool,
    ) {
        while let Ok(job) = work.try_recv() {
            ingest_job(queue, &mut self.metrics, job);
        }
        self.drain_queued_cache_controls(queue);
        let target_epoch = self.generation;
        // `Queue::is_empty` is `#[cfg(test)]`-only; skip the scan when empty without
        // triggering `clippy::len_zero` under `--tests`.
        let queued = queue.len();
        if queued != 0 {
            // Extract stale (`< target_epoch`) and current (`== target_epoch`) joins in
            // one queue pass instead of two separate `take_matching` traversals.
            let taken = queue.take_matching(|job| {
                job.request
                    .as_ref()
                    .and_then(|(_, _, _, headers)| dp_ep_join_epoch(headers))
                    .is_some_and(|epoch| epoch <= target_epoch)
            });
            if !taken.is_empty() {
                let first_stale = taken.iter().position(|(_, job)| {
                    job.request
                        .as_ref()
                        .and_then(|(_, _, _, headers)| dp_ep_join_epoch(headers))
                        .is_some_and(|epoch| epoch < target_epoch)
                });
                let matched_iter = if let Some(first_stale_idx) = first_stale {
                    let mut stale = Vec::new();
                    let mut matched = Vec::with_capacity(taken.len().saturating_sub(1));
                    for (idx, item) in taken.into_iter().enumerate() {
                        let is_stale = idx == first_stale_idx
                            || (idx > first_stale_idx
                                && item
                                    .1
                                    .request
                                    .as_ref()
                                    .and_then(|(_, _, _, headers)| dp_ep_join_epoch(headers))
                                    .is_some_and(|epoch| epoch < target_epoch));
                        if is_stale {
                            stale.push(item);
                        } else {
                            matched.push(item);
                        }
                    }
                    // Purge any stale joins targeting an earlier (already retired) epoch so
                    // they never linger in `queue` or leak `WaveDelivery` entries.
                    for (_, job) in stale {
                        if let Some((_, path, _, headers)) = job.request.as_ref() {
                            discard_dp_ep_batch_prep(world, path, headers);
                        }
                        if let Some(tag) = job.wave {
                            if let Some(delivery) = self.wave_delivery.as_deref() {
                                delivery.forget(tag.id);
                            }
                            world.dp_ep_join_consumed(self.rank, tag.id);
                        }
                        let mut conn = NetConn::new(job.stream);
                        reply_error(
                            &mut conn,
                            &mut self.metrics,
                            "503 Service Unavailable",
                            "DP-EP epoch ended before mid-wave join could be admitted; retry shortly",
                            "server_error",
                            "dp_ep_stale_join",
                        );
                    }
                    matched
                } else {
                    taken
                };
                for (_, job) in matched_iter {
                    if let Some(tag) = job.wave {
                        if let Some(delivery) = self.wave_delivery.as_deref() {
                            delivery.forget(tag.id);
                        }
                        world.dp_ep_join_consumed(self.rank, tag.id);
                    }
                    let Some((method, path, body, headers)) = job.request else {
                        continue;
                    };
                    if peer_closed(&job.stream) {
                        discard_dp_ep_batch_prep(world, &path, &headers);
                        self.metrics.offline_completions += 1;
                        serve_err!(
                            "[  info  ] stream. client disconnected before DP-EP join admission; \
                             request skipped"
                        );
                        continue;
                    }
                    world.note_dp_ep_mid_wave_join();
                    enqueue_deferred_join(
                        deferred_joins,
                        DeferredDpEpJoin {
                            payload: DeferredDpEpPayload::Raw(BatchRow {
                                stream: job.stream,
                                method,
                                path,
                                body,
                                headers,
                                enqueued_at: job.enqueued_at,
                            }),
                            _permit: job.permit,
                        },
                    );
                }
            }
        }

        self.prune_disconnected_dp_ep_joins(world, deferred_joins);
        // This pass can admit a new client before the post-settle retry.
        // Its slot and KV allocation must take priority over dormant mirrors.
        if !helpers.is_empty() && deferred_joins.iter().any(|join| !join.is_dp_ep_barrier()) {
            helpers.release_all(self, world);
        }
        let _ = self.admit_deferred_dp_ep_joins_with_fleet(
            deferred_joins,
            lives,
            barrier_conns,
            peer_ranks_active,
        );
    }

    /// Admit as many queued [`DeferredDpEpJoin`]s as free physical slots on
    /// this rank allow, gating cold shared-head siblings behind one active
    /// rank-local pioneer per [`SharedHeadKey`]. Returns the number of lanes
    /// added to `lives`.
    #[cfg(test)]
    pub(super) fn admit_deferred_dp_ep_joins(
        &mut self,
        deferred_joins: &mut VecDeque<DeferredDpEpJoin>,
        lives: &mut Vec<Live>,
        barrier_conns: &mut Vec<NetConn>,
    ) -> usize {
        self.admit_deferred_dp_ep_joins_with_fleet(deferred_joins, lives, barrier_conns, false)
    }

    fn capture_vram_busy_gate(
        &self,
        deferred_joins: &VecDeque<DeferredDpEpJoin>,
        lives: &[Live],
        expected_busy_key: crate::serve::DeferredJoinHeadKey,
    ) -> Option<crate::serve::VramBusyGate> {
        if lives.is_empty() || self.has_pending_async_reply_snapshots() {
            return None;
        }
        let head = deferred_joins.front()?;
        // Only arm the gate when the exact `Prepared` join that returned
        // `VramTierBusy` sits at `deferred_joins.front()` — never when a
        // leading `PrepInFlight`, `Raw`, or pioneer-blocked join sits ahead of
        // it and could unblock independently of VRAM.
        if !matches!(head.payload, DeferredDpEpPayload::Prepared { .. }) {
            return None;
        }
        let head_key = head.head_key();
        if head_key != expected_busy_key {
            return None;
        }
        let stats = self.kv_pool.as_ref()?.tier_stats();
        let p2p_pin_release_epoch = self
            .rank_world_ref()
            .and_then(|w| w.dual_mode())
            .map_or(0, |dm| dm.p2p_pin_release_epoch());
        Some(crate::serve::VramBusyGate {
            head_key,
            vram_free: stats.vram_free,
            host_vmm_free: stats.host_vmm_free,
            live_lanes: lives.len(),
            cached_ring_key: (self.cached.ring_id(), self.cached.epoch()),
            in_flight_vram_pages: self.vmm_in_flight_displaced_vram_pages(),
            unsettled_promoted_slots: self.vmm_unsettled_promoted_slot_count(),
            phase1_hold_active: !self.phase1_source_hold.active_pages.is_empty(),
            p2p_pin_release_epoch,
            prepark_slot: self.host_tier.active_prepark_slot(),
            peer_block_epoch: self.peer_block_cache.epoch(),
            peer_block_reclaimable: self.peer_block_cache.reclaimable_pages(),
        })
    }

    fn is_vram_busy_gate_still_active(
        &self,
        deferred_joins: &VecDeque<DeferredDpEpJoin>,
        lives: &[Live],
    ) -> bool {
        let Some(gate) = self.vram_busy_gate else {
            return false;
        };
        if lives.is_empty() {
            return false;
        }
        let Some(head) = deferred_joins.front() else {
            return false;
        };
        if !matches!(head.payload, DeferredDpEpPayload::Prepared { .. })
            || head.head_key() != gate.head_key
        {
            return false;
        }
        let Some(stats) = self.kv_pool.as_ref().map(|p| p.tier_stats()) else {
            return false;
        };
        if stats.vram_free > gate.vram_free
            || stats.host_vmm_free > gate.host_vmm_free
            || lives.len() < gate.live_lanes
            || (self.cached.ring_id(), self.cached.epoch()) != gate.cached_ring_key
            || self.vmm_in_flight_displaced_vram_pages() != gate.in_flight_vram_pages
            || self.vmm_unsettled_promoted_slot_count() < gate.unsettled_promoted_slots
            || (gate.phase1_hold_active && self.phase1_source_hold.active_pages.is_empty())
            || self.host_tier.active_prepark_slot() != gate.prepark_slot
            || self.peer_block_cache.epoch() != gate.peer_block_epoch
            || self.peer_block_cache.reclaimable_pages() > gate.peer_block_reclaimable
        {
            return false;
        }
        let p2p_pin_release_epoch = self
            .rank_world_ref()
            .and_then(|w| w.dual_mode())
            .map_or(0, |dm| dm.p2p_pin_release_epoch());
        p2p_pin_release_epoch == gate.p2p_pin_release_epoch
    }

    /// Admit deferred DP-EP joins, using `peer_ranks_active` so a rank with
    /// zero local lanes still avoids blocking the 4-GPU barrier on an
    /// `Entry::InFlight` background `dp-ep-prep` task while peer ranks are
    /// actively decoding.
    pub(super) fn admit_deferred_dp_ep_joins_with_fleet(
        &mut self,
        deferred_joins: &mut VecDeque<DeferredDpEpJoin>,
        lives: &mut Vec<Live>,
        barrier_conns: &mut Vec<NetConn>,
        peer_ranks_active: bool,
    ) -> usize {
        let mut admitted = 0usize;
        // Retire any async reply snapshot burst that finished on `self.stream`
        // (e.g. during rank-local rung syncs between the first and second
        // admission passes) before checking slots or prefix-cache hits.
        self.poll_async_reply_snapshots();
        self.sync_wide_parked_checkpoints_if_dirty();
        let mut remaining = deferred_joins.len();
        let mut active_pioneers = ActivePioneerSet::from_lanes(lives);
        let local_total = lives.len().saturating_add(deferred_joins.len());
        let narrow_dm = self.narrow_fleet_within_cap(local_total);
        // Reconcile this rank's narrow pioneer claims once up front against `lives`,
        // then re-sync only when a narrow pioneer claim actually mutates during the
        // admission loop instead of re-locking on every blocked cold sibling.
        if let Some(dm) = narrow_dm.as_ref() {
            dm.sync_rank_narrow_pioneers(self.rank, active_pioneers.iter_narrow_keys());
        }
        if remaining == 0 {
            self.vram_busy_gate = None;
            return 0;
        }
        let mut slots = OccupiedSlotSet::from_lanes(lives, self.max_batch);
        for pending in self.pending_async_reply_lanes() {
            slots.mark_slot(pending.slot);
        }
        if slots.peek_free().is_none() {
            if self.has_pending_async_reply_snapshots() {
                self.drain_pending_async_reply_if_needed();
                slots = OccupiedSlotSet::from_lanes(lives, self.max_batch);
                for pending in self.pending_async_reply_lanes() {
                    slots.mark_slot(pending.slot);
                }
            }
            if slots.peek_free().is_none() {
                return 0;
            }
        }
        let gate_was_active = self.is_vram_busy_gate_still_active(deferred_joins, lives);
        if gate_was_active {
            if !deferred_joins
                .iter()
                .any(DeferredDpEpJoin::is_dp_ep_barrier)
            {
                return 0;
            }
        } else {
            self.vram_busy_gate = None;
        }
        let mut any_decode_ready = lives.iter().any(lane_is_decode_ready);
        let mut narrow_claim_dirty = false;
        let mut snapshot_capacity_full = false;
        let mut vram_tier_busy = gate_was_active;
        let mut vram_busy_join_key: Option<crate::serve::DeferredJoinHeadKey> = None;
        let mut drained_reply_for_empty_wait = false;
        // Hold deferred `Interactive` joins aside during this pass so they are
        // neither re-visited in the same loop nor demoted behind queued
        // `Normal`/`Background` joins (zero allocation on pure-`Normal` waves).
        let mut requeued_interactive: Vec<DeferredDpEpJoin> = Vec::new();
        let mut requeue = |deferred_joins: &mut VecDeque<DeferredDpEpJoin>,
                           item: DeferredDpEpJoin| {
            if !item.is_dp_ep_barrier() && item.is_interactive() {
                requeued_interactive.push(item);
            } else {
                deferred_joins.push_back(item);
            }
        };
        while remaining > 0 {
            if narrow_claim_dirty {
                if let Some(dm) = narrow_dm.as_ref() {
                    dm.sync_rank_narrow_pioneers(self.rank, active_pioneers.iter_narrow_keys());
                }
                narrow_claim_dirty = false;
            }
            remaining -= 1;
            let Some(slot) = slots.peek_free() else {
                break;
            };
            let Some(item) = deferred_joins.pop_front() else {
                break;
            };
            let DeferredDpEpJoin { payload, _permit } = item;
            let (prepared, cached_head_key) = match payload {
                DeferredDpEpPayload::Prepared { join, head_key } => {
                    if (snapshot_capacity_full || vram_tier_busy) && !lives.is_empty() {
                        requeue(
                            deferred_joins,
                            DeferredDpEpJoin {
                                payload: DeferredDpEpPayload::Prepared { join, head_key },
                                _permit,
                            },
                        );
                        continue;
                    }
                    let blocked = head_key.is_some_and(|key| {
                        (!active_pioneers.is_empty() && active_pioneers.contains(&key))
                            || narrow_dm.as_ref().is_some_and(|dm| {
                                dm.has_other_narrow_pioneer(self.rank, key.as_narrow_key())
                            })
                    });
                    if blocked {
                        requeue(
                            deferred_joins,
                            DeferredDpEpJoin {
                                payload: DeferredDpEpPayload::Prepared { join, head_key },
                                _permit,
                            },
                        );
                        continue;
                    }
                    (join, head_key)
                }
                DeferredDpEpPayload::Raw(row) => {
                    if row.method == "POST" && row.path == DP_EP_BARRIER_PATH {
                        barrier_conns.push(NetConn::new(row.stream));
                        continue;
                    }
                    if (snapshot_capacity_full || vram_tier_busy) && !lives.is_empty() {
                        requeue(
                            deferred_joins,
                            DeferredDpEpJoin {
                                payload: DeferredDpEpPayload::Raw(row),
                                _permit,
                            },
                        );
                        continue;
                    }
                    self.note_plan_progress();
                    let defer_inflight_prep =
                        self.dp_ep_pre_prep_active && (!lives.is_empty() || peer_ranks_active);
                    match self.prepare_dp_ep_join_with_defer(row, true, defer_inflight_prep) {
                        PreparedJoinOutcome::Prepared(join) => (join, None),
                        PreparedJoinOutcome::PrepInFlight(row) => {
                            requeue(
                                deferred_joins,
                                DeferredDpEpJoin {
                                    payload: DeferredDpEpPayload::PrepInFlight {
                                        row,
                                        since: std::time::Instant::now(),
                                    },
                                    _permit,
                                },
                            );
                            continue;
                        }
                        PreparedJoinOutcome::Deferred(row) => {
                            let mut conn = NetConn::new(row.stream);
                            grant_origin(&mut conn, &self.cors_origins, &row.headers);
                            let shape = BatchShape::from_path(&row.path);
                            let batchable =
                                batchable_chat_request(self.contract, &row.method, &row.path)
                                    && shape.is_some_and(|shape| {
                                        !batch_lane_refusal(shape, &row.path, &row.headers)
                                    });
                            let (msg, code) = if !batchable {
                                (
                                    "route is not supported in a DP-EP generation wave",
                                    "dp_ep_unsupported_route",
                                )
                            } else {
                                (
                                    "audio and single-path test controls are not \
                                     supported in a continuous DP-EP join",
                                    "dp_ep_unsupported_tower",
                                )
                            };
                            reply_error(
                                &mut conn,
                                &mut self.metrics,
                                "400 Bad Request",
                                msg,
                                "invalid_request_error",
                                code,
                            );
                            continue;
                        }
                        PreparedJoinOutcome::Refused => continue,
                    }
                }
                DeferredDpEpPayload::PrepInFlight { row, since } => {
                    if (snapshot_capacity_full || vram_tier_busy) && !lives.is_empty() {
                        requeue(
                            deferred_joins,
                            DeferredDpEpJoin {
                                payload: DeferredDpEpPayload::PrepInFlight { row, since },
                                _permit,
                            },
                        );
                        continue;
                    }
                    self.note_plan_progress();
                    let defer_inflight_prep = self.dp_ep_pre_prep_active
                        && (!lives.is_empty() || peer_ranks_active)
                        && since.elapsed() < DP_EP_PRE_PREP_DEFER_BUDGET;
                    match self.prepare_dp_ep_join_with_defer(row, true, defer_inflight_prep) {
                        PreparedJoinOutcome::Prepared(join) => (join, None),
                        PreparedJoinOutcome::PrepInFlight(row) => {
                            requeue(
                                deferred_joins,
                                DeferredDpEpJoin {
                                    payload: DeferredDpEpPayload::PrepInFlight { row, since },
                                    _permit,
                                },
                            );
                            continue;
                        }
                        PreparedJoinOutcome::Deferred(row) => {
                            let mut conn = NetConn::new(row.stream);
                            grant_origin(&mut conn, &self.cors_origins, &row.headers);
                            let shape = BatchShape::from_path(&row.path);
                            let batchable =
                                batchable_chat_request(self.contract, &row.method, &row.path)
                                    && shape.is_some_and(|shape| {
                                        !batch_lane_refusal(shape, &row.path, &row.headers)
                                    });
                            let (msg, code) = if !batchable {
                                (
                                    "route is not supported in a DP-EP generation wave",
                                    "dp_ep_unsupported_route",
                                )
                            } else {
                                (
                                    "audio and single-path test controls are not \
                                     supported in a continuous DP-EP join",
                                    "dp_ep_unsupported_tower",
                                )
                            };
                            reply_error(
                                &mut conn,
                                &mut self.metrics,
                                "400 Bad Request",
                                msg,
                                "invalid_request_error",
                                code,
                            );
                            continue;
                        }
                        PreparedJoinOutcome::Refused => continue,
                    }
                }
            };

            let mut slot = slot;
            if self.pending_async_reply_matches_input(&prepared.lane.input) {
                // This returning turn continues an uncommitted reply leaf in
                // `PendingAsyncReplyBurst`: drain the in-flight `snapshot1` so
                // `store_reply_row` commits the reply leaf into `self.cached`
                // and `DualModeWorldState` before prefix lookup instead of
                // missing and re-prefilling all reply tokens.
                self.drain_pending_async_reply_if_needed();
                slots = OccupiedSlotSet::from_lanes(lives, self.max_batch);
                for pending in self.pending_async_reply_lanes() {
                    slots.mark_slot(pending.slot);
                }
                if let Some(freed_slot) = slots.peek_free() {
                    slot = freed_slot;
                }
                self.sync_wide_parked_checkpoints_if_dirty();
            }
            let cohort = lives.len().saturating_add(1);
            if !self.cached.is_empty() && self.dp_ep_cold_pioneer_enabled() {
                self.resident_chain_index
                    .ensure_synced(&self.cached, self.page_tokens);
            }
            let head_key = self.cold_shared_head_key_with_chain(
                &prepared.lane.input,
                cohort,
                prepared.lane.precomputed_local_chain.as_ref(),
            );
            let mut claimed_narrow = false;
            let blocked = head_key.is_some_and(|key| {
                if !active_pioneers.is_empty() && active_pioneers.contains(&key) {
                    true
                } else if let Some(dm) = narrow_dm.as_ref() {
                    if dm.try_claim_narrow_pioneer(self.rank, key.as_narrow_key()) {
                        claimed_narrow = true;
                        false
                    } else {
                        true
                    }
                } else {
                    false
                }
            });
            if blocked {
                requeue(
                    deferred_joins,
                    DeferredDpEpJoin {
                        payload: DeferredDpEpPayload::Prepared {
                            join: prepared,
                            head_key,
                        },
                        _permit,
                    },
                );
                continue;
            }
            if claimed_narrow {
                narrow_claim_dirty = true;
            }
            let _ = cached_head_key;
            self.note_plan_progress();
            self.sync_shared_host_tier();
            let (wide_peer_hydrated, cached_lookup) = match self
                .try_hydrate_wide_peer_prefix_for_lane_async(
                    &prepared.lane,
                    lives,
                    !lives.is_empty() || peer_ranks_active,
                ) {
                super::WidePeerHydrationStep::Ready {
                    hydrated,
                    cached_lookup,
                } => (hydrated, cached_lookup),
                super::WidePeerHydrationStep::AsyncInFlight => {
                    debug_assert!(!claimed_narrow);
                    requeue(
                        deferred_joins,
                        DeferredDpEpJoin {
                            payload: DeferredDpEpPayload::Prepared {
                                join: prepared,
                                head_key,
                            },
                            _permit,
                        },
                    );
                    continue;
                }
            };
            let defer_host_restore = self.dp_ep_defers_host_restore();
            match self.admit_prepared_dp_ep_join_with_lookup(
                prepared,
                slot,
                lives,
                true,
                defer_host_restore,
                cached_lookup,
            ) {
                Ok(PreparedBatchAdmission::Lane(mut lane)) => {
                    if wide_peer_hydrated {
                        lane.per_request.peer_hydrated = true;
                    }
                    #[cfg(test)]
                    if FORCE_NEXT_HOST_RETURN_PENDING.with(|force| force.replace(false)) {
                        lane.resume.prefix_slot = HOST_RETURN_PENDING_SLOT;
                        lane.resume.snapshot_slot = HOST_RETURN_PENDING_SLOT;
                    }
                    if lane.host_return_pending() {
                        start_batch_streams(std::slice::from_mut(&mut lane), self.sse_keepalive);
                        slots.mark_slot(lane.slot);
                        any_decode_ready |= lane_is_decode_ready(&lane);
                        lives.push(lane);
                        admitted += 1;
                        continue;
                    }
                    let stage_res = self.stage_batch(std::slice::from_mut(&mut lane));
                    if let Err(err) = stage_res {
                        let dead = self.context_dead;
                        self.abandon_wave_and_clear(
                            std::slice::from_mut(&mut lane),
                            std::iter::empty(),
                            Vec::new(),
                            &err,
                            dead,
                            true,
                        );
                        continue;
                    }
                    start_batch_streams(std::slice::from_mut(&mut lane), self.sse_keepalive);
                    let pioneer_full_chunk = !any_decode_ready
                        && head_key.is_some_and(|k| lane.resume.prefix_len < k.boundary);
                    let chunk_cap = (!pioneer_full_chunk).then_some(self.admission_prefill_chunk);
                    let stage_engram_res = if narrow_dm.is_some() && !lane.had_images {
                        crate::contract_stage::with_prefill_chunk_cap(chunk_cap, || {
                            self.prefill_stage_ladder(&mut lane, cohort)
                        })
                    } else {
                        self.prefill_begin_with_cap(&mut lane, chunk_cap, cohort)
                    };
                    if let Err(err) = stage_engram_res {
                        let dead = self.context_dead;
                        self.abandon_wave_and_clear(
                            std::slice::from_mut(&mut lane),
                            std::iter::empty(),
                            Vec::new(),
                            &err,
                            dead,
                            true,
                        );
                        continue;
                    }
                    if let Some(key) = head_key {
                        if lane.resume.prefix_len < key.boundary
                            && (lane.prefill.is_some() || lane.mtp_prefill.is_some())
                        {
                            lane.shared_head_pioneer = Some(key);
                            active_pioneers.insert(key);
                        }
                    }
                    slots.mark_slot(lane.slot);
                    any_decode_ready |= lane_is_decode_ready(&lane);
                    lives.push(lane);
                    admitted += 1;
                }
                Ok(PreparedBatchAdmission::Wait {
                    prepared: mut join,
                    reason,
                }) => {
                    if lives.is_empty()
                        && self.has_pending_async_reply_snapshots()
                        && !drained_reply_for_empty_wait
                    {
                        // Reclaim KV pages / snapshot rows held by an in-flight
                        // async reply burst before failing an otherwise-empty rank
                        // with HTTP 503.
                        drained_reply_for_empty_wait = true;
                        self.drain_pending_async_reply_if_needed();
                        slots = OccupiedSlotSet::from_lanes(lives, self.max_batch);
                        for pending in self.pending_async_reply_lanes() {
                            slots.mark_slot(pending.slot);
                        }
                        deferred_joins.push_front(DeferredDpEpJoin {
                            payload: DeferredDpEpPayload::Prepared { join, head_key },
                            _permit,
                        });
                        remaining += 1;
                        continue;
                    }
                    if lives.is_empty() {
                        let protocol = join.lane.reply.protocol();
                        let (msg, code) = match reason {
                            crate::serve::admit::AdmitWaitReason::FeatureSlotCapacity => (
                                "no vision feature slot is available; retry after active image requests finish",
                                "feature_slot_capacity",
                            ),
                            crate::serve::admit::AdmitWaitReason::PageLeaseBusy => (
                                "the requested KV pages are still in use; retry shortly",
                                "page_lease_busy",
                            ),
                            crate::serve::admit::AdmitWaitReason::SnapshotCapacity => (
                                "no snapshot row is currently available; retry after active requests finish",
                                "snapshot_capacity",
                            ),
                            crate::serve::admit::AdmitWaitReason::VramTierBusy => (
                                "GDDR7 KV VRAM is currently busy with active requests; retry shortly",
                                "vram_tier_busy",
                            ),
                        };
                        reply_capacity_error(
                            &mut join.conn,
                            &mut self.metrics,
                            protocol,
                            msg,
                            code,
                        );
                    } else {
                        let is_vram_busy =
                            matches!(reason, crate::serve::admit::AdmitWaitReason::VramTierBusy);
                        match reason {
                            crate::serve::admit::AdmitWaitReason::SnapshotCapacity => {
                                snapshot_capacity_full = true;
                            }
                            crate::serve::admit::AdmitWaitReason::VramTierBusy => {
                                vram_tier_busy = true;
                            }
                            _ => {}
                        }
                        let deferred = DeferredDpEpJoin {
                            payload: DeferredDpEpPayload::Prepared { join, head_key },
                            _permit,
                        };
                        if is_vram_busy && vram_busy_join_key.is_none() {
                            vram_busy_join_key = Some(deferred.head_key());
                        }
                        requeue(deferred_joins, deferred);
                    }
                }
                Ok(PreparedBatchAdmission::Refused) => {}
                Err(err) => {
                    serve_err!("[  warn  ] DP-EP mid-wave join admission failed: {err:#}");
                }
            }
        }
        for item in requeued_interactive {
            requeue_interactive_deferred_join(deferred_joins, item);
        }
        if !gate_was_active {
            self.vram_busy_gate = if vram_tier_busy && !lives.is_empty() {
                vram_busy_join_key.and_then(|busy_key| {
                    self.capture_vram_busy_gate(deferred_joins, lives, busy_key)
                })
            } else {
                None
            };
        }
        if narrow_claim_dirty {
            if let Some(dm) = narrow_dm.as_ref() {
                dm.sync_rank_narrow_pioneers(self.rank, active_pioneers.iter_narrow_keys());
            }
        }
        admitted
    }
}

#[cfg(test)]
mod tests;
