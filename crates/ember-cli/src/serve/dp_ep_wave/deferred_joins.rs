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
                    deferred_joins.push_back(DeferredDpEpJoin {
                        payload: DeferredDpEpPayload::Raw(BatchRow {
                            stream: job.stream,
                            method,
                            path,
                            body,
                            headers,
                            enqueued_at: job.enqueued_at,
                        }),
                        _permit: job.permit,
                    });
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
                        deferred_joins.push_back(DeferredDpEpJoin {
                            payload: DeferredDpEpPayload::Prepared { join, head_key },
                            _permit,
                        });
                        continue;
                    }
                    let blocked = head_key.is_some_and(|key| {
                        (!active_pioneers.is_empty() && active_pioneers.contains(&key))
                            || narrow_dm.as_ref().is_some_and(|dm| {
                                dm.has_other_narrow_pioneer(self.rank, key.as_narrow_key())
                            })
                    });
                    if blocked {
                        deferred_joins.push_back(DeferredDpEpJoin {
                            payload: DeferredDpEpPayload::Prepared { join, head_key },
                            _permit,
                        });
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
                        deferred_joins.push_back(DeferredDpEpJoin {
                            payload: DeferredDpEpPayload::Raw(row),
                            _permit,
                        });
                        continue;
                    }
                    self.note_plan_progress();
                    let defer_inflight_prep =
                        self.dp_ep_pre_prep_active && (!lives.is_empty() || peer_ranks_active);
                    match self.prepare_dp_ep_join_with_defer(row, true, defer_inflight_prep) {
                        PreparedJoinOutcome::Prepared(join) => (join, None),
                        PreparedJoinOutcome::PrepInFlight(row) => {
                            deferred_joins.push_back(DeferredDpEpJoin {
                                payload: DeferredDpEpPayload::PrepInFlight {
                                    row,
                                    since: std::time::Instant::now(),
                                },
                                _permit,
                            });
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
                        deferred_joins.push_back(DeferredDpEpJoin {
                            payload: DeferredDpEpPayload::PrepInFlight { row, since },
                            _permit,
                        });
                        continue;
                    }
                    self.note_plan_progress();
                    let defer_inflight_prep = self.dp_ep_pre_prep_active
                        && (!lives.is_empty() || peer_ranks_active)
                        && since.elapsed() < DP_EP_PRE_PREP_DEFER_BUDGET;
                    match self.prepare_dp_ep_join_with_defer(row, true, defer_inflight_prep) {
                        PreparedJoinOutcome::Prepared(join) => (join, None),
                        PreparedJoinOutcome::PrepInFlight(row) => {
                            deferred_joins.push_back(DeferredDpEpJoin {
                                payload: DeferredDpEpPayload::PrepInFlight { row, since },
                                _permit,
                            });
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
                deferred_joins.push_back(DeferredDpEpJoin {
                    payload: DeferredDpEpPayload::Prepared {
                        join: prepared,
                        head_key,
                    },
                    _permit,
                });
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
                    deferred_joins.push_back(DeferredDpEpJoin {
                        payload: DeferredDpEpPayload::Prepared {
                            join: prepared,
                            head_key,
                        },
                        _permit,
                    });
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
                        deferred_joins.push_back(DeferredDpEpJoin {
                            payload: DeferredDpEpPayload::Prepared { join, head_key },
                            _permit,
                        });
                        if is_vram_busy && vram_busy_join_key.is_none() {
                            vram_busy_join_key =
                                deferred_joins.back().map(DeferredDpEpJoin::head_key);
                        }
                    }
                }
                Ok(PreparedBatchAdmission::Refused) => {}
                Err(err) => {
                    serve_err!("[  warn  ] DP-EP mid-wave join admission failed: {err:#}");
                }
            }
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
mod tests {
    use super::*;

    #[test]
    fn pending_host_return_lane_is_not_decode_ready() {
        let mut lane = crate::serve::tests::test_live(NetConn::new(crate::serve::tests::pair().1));
        assert!(
            lane_is_decode_ready(&lane),
            "control: an idle resident lane is decode-ready"
        );
        lane.resume.prefix_slot = crate::serve::HOST_RETURN_PENDING_SLOT;
        assert!(lane.host_return_pending());
        assert!(
            !lane_is_decode_ready(&lane),
            "a pending host-return lane has no resident decode demand"
        );
    }

    #[test]
    fn dp_ep_cold_shared_head_pioneer_gates_siblings_and_recovers_on_pioneer_failure() {
        let world = super::super::dp_ep_audit_tests::dp4_world();
        let cfg = crate::serve::sim4::sim::SimConfig {
            max_batch: 8,
            mtp: true,
            ..Default::default()
        };
        let mut serving = crate::serve::sim4::sim::sim_serving(&cfg, 0, &world);
        crate::serve::agent_conformance::install_recipe_frontend(&mut serving);
        assert!(serving.dp_ep_cold_pioneer_enabled());

        let sys_a1 = "Shared harness preamble alpha for DP-EP pioneer gating. ".repeat(18);
        let sys_a2 = "Tool declarations and workspace rules for alpha. ".repeat(14);
        let sys_b1 = "Distinct harness preamble beta for parallel pioneer test. ".repeat(18);
        let sys_b2 = "Tool declarations and workspace rules for beta. ".repeat(14);
        let make_row = |body: serde_json::Value| {
            let (conn, _client) = crate::serve::tests::pair();
            DeferredDpEpJoin {
                payload: DeferredDpEpPayload::Raw(BatchRow {
                    stream: conn.stream,
                    method: "POST".into(),
                    path: "/v1/chat/completions".into(),
                    body: serde_json::to_vec(&body).unwrap(),
                    headers: String::new(),
                    enqueued_at: std::time::Instant::now(),
                }),
                _permit: None,
            }
        };
        let shared_body = |s1: &str, s2: &str, task: &str| {
            serde_json::json!({
                "messages": [
                    {"role": "system", "content": s1},
                    {"role": "system", "content": s2},
                    {"role": "user", "content": task}
                ],
                "max_tokens": 8,
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.0,
            })
        };
        let plain_body = serde_json::json!({
            "messages": [{"role": "user", "content": "Unrelated non-shared request."}],
            "max_tokens": 8,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
        });

        let mut joins = VecDeque::from([
            make_row(shared_body(&sys_a1, &sys_a2, "Alpha task one")),
            make_row(shared_body(&sys_a1, &sys_a2, "Alpha task two")),
            make_row(shared_body(&sys_a1, &sys_a2, "Alpha task three")),
            make_row(shared_body(&sys_b1, &sys_b2, "Beta task one")),
            make_row(plain_body),
        ]);
        let mut lives = Vec::new();
        // First admission: Alpha task one (pioneer A), Beta task one (pioneer B),
        // and the unrelated request all admit immediately; Alpha tasks two & three
        // stay deferred as Prepared without head-of-line blocking Beta or plain.
        let admitted = serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut Vec::new());
        assert_eq!(
            admitted, 3,
            "expected pioneer A + pioneer B + plain request"
        );
        assert_eq!(lives.len(), 3);
        assert_eq!(joins.len(), 2, "expected 2 Alpha siblings deferred");
        assert!(lives[0].shared_head_pioneer.is_some());
        assert!(lives[1].shared_head_pioneer.is_some());
        assert_ne!(lives[0].shared_head_pioneer, lives[1].shared_head_pioneer);
        assert!(lives[2].shared_head_pioneer.is_none());
        assert!(joins
            .iter()
            .all(|j| matches!(j.payload, DeferredDpEpPayload::Prepared { .. })));

        // While pioneer A is still active, re-running admission admits 0 siblings.
        assert_eq!(
            serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut Vec::new()),
            0
        );
        assert_eq!(joins.len(), 2);

        // If pioneer A fails before publishing, sibling two immediately becomes
        // the new pioneer while sibling three stays gated behind sibling two.
        lives[0].failure = Some(anyhow::anyhow!("simulated pioneer abort"));
        assert_eq!(
            serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut Vec::new()),
            1,
            "failed pioneer must promote exactly one replacement sibling"
        );
        assert_eq!(joins.len(), 1);
        assert_eq!(
            lives.last().unwrap().shared_head_pioneer,
            lives[0].shared_head_pioneer
        );
    }

    #[test]
    fn prune_disconnected_dp_ep_joins_drops_closed_raw_and_prepared_and_discards_batch_prep() {
        let world = super::super::dp_ep_audit_tests::dp4_world();
        let cfg = crate::serve::sim4::sim::SimConfig {
            max_batch: 8,
            mtp: true,
            ..Default::default()
        };
        let mut serving = crate::serve::sim4::sim::sim_serving(&cfg, 0, &world);
        let body = serde_json::json!({
            "messages": [{"role": "user", "content": "Hello queued join."}],
            "max_tokens": 8,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
        });
        let raw_body = serde_json::to_vec(&body).unwrap();

        // 1. Closed Raw join with a synthetic batch_prep entry that must be discarded.
        let (dead_raw_conn, dead_raw_client) = crate::serve::tests::pair();
        drop(dead_raw_client);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while !peer_closed(&dead_raw_conn.stream) && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(peer_closed(&dead_raw_conn.stream));
        let dead_headers = "X-Ember-Request-Stamp: 1.deadbeef\r\n".to_string();
        let dead_key = ("1.deadbeef".to_string(), "/v1/chat/completions".to_string());
        let env = serving.batch_prep_env(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
            false,
        )));
        crate::serve::dp_ep_prep::pre_prepare_dp_ep_batch_lane(
            &env,
            &world,
            "POST",
            "/v1/chat/completions",
            &raw_body,
            &dead_headers,
        );

        // 2. Closed Prepared join.
        let (dead_prep_conn, dead_prep_client) = crate::serve::tests::pair();
        let dead_prep_row = BatchRow {
            stream: dead_prep_conn.stream,
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            body: raw_body.clone(),
            headers: String::new(),
            enqueued_at: std::time::Instant::now(),
        };
        let PreparedJoinOutcome::Prepared(dead_prepared) =
            serving.prepare_dp_ep_join(dead_prep_row, true)
        else {
            panic!("expected prepared join");
        };
        drop(dead_prep_client);
        while !peer_closed(&dead_prepared.conn.stream) && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }

        // 3. Healthy live Raw join that must survive pruning and admit cleanly.
        let (live_conn, _live_client) = crate::serve::tests::pair();

        let mut joins = VecDeque::from([
            DeferredDpEpJoin {
                payload: DeferredDpEpPayload::Raw(BatchRow {
                    stream: dead_raw_conn.stream,
                    method: "POST".into(),
                    path: "/v1/chat/completions".into(),
                    body: raw_body.clone(),
                    headers: dead_headers,
                    enqueued_at: std::time::Instant::now(),
                }),
                _permit: None,
            },
            DeferredDpEpJoin {
                payload: DeferredDpEpPayload::Prepared {
                    join: dead_prepared,
                    head_key: None,
                },
                _permit: None,
            },
            DeferredDpEpJoin {
                payload: DeferredDpEpPayload::Raw(BatchRow {
                    stream: live_conn.stream,
                    method: "POST".into(),
                    path: "/v1/chat/completions".into(),
                    body: raw_body,
                    headers: String::new(),
                    enqueued_at: std::time::Instant::now(),
                }),
                _permit: None,
            },
        ]);

        assert!(
            world
                .batch_prep()
                .try_claim_dp_ep_shard(dead_key.clone())
                .is_none(),
            "pre-prepared raw join should occupy batch_prep before prune"
        );
        serving.prune_disconnected_dp_ep_joins(&world, &mut joins);
        assert_eq!(joins.len(), 1, "only the live join should remain");
        assert_eq!(serving.metrics.offline_completions, 2);
        assert!(
            world
                .batch_prep()
                .consume_prepared(dead_key, false)
                .is_none(),
            "disconnected raw join's batch_prep entry must be discarded"
        );

        let mut lives = Vec::new();
        let admitted = serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut Vec::new());
        assert_eq!(admitted, 1);
        assert_eq!(lives.len(), 1);
    }

    #[test]
    fn dp_ep_exact_continue_cold_identical_burst_gates_behind_one_pioneer_without_blocking_distinct_prompts(
    ) {
        let world = super::super::dp_ep_audit_tests::dp4_world();
        let cfg = crate::serve::sim4::sim::SimConfig {
            max_batch: 8,
            page_tokens: 64,
            mtp: true,
            ..Default::default()
        };
        let mut serving = crate::serve::sim4::sim::sim_serving(&cfg, 0, &world);
        serving.exact_resume = true;
        serving.exact_continue = true;
        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                pending_token: Some("request_pending_token".to_string()),
                name: "resume1".to_string(),
                kind: crate::contract_stage::kind::RESUME,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            });
        assert!(serving.continue_allowed());
        assert!(serving.dp_ep_cold_pioneer_enabled());

        let make_row = |content: &str| {
            let body = serde_json::json!({
                "messages": [{"role": "user", "content": content}],
                "max_tokens": 8,
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.0,
            });
            let (conn, _client) = crate::serve::tests::pair();
            DeferredDpEpJoin {
                payload: DeferredDpEpPayload::Raw(BatchRow {
                    stream: conn.stream,
                    method: "POST".into(),
                    path: "/v1/chat/completions".into(),
                    body: serde_json::to_vec(&body).unwrap(),
                    headers: String::new(),
                    enqueued_at: std::time::Instant::now(),
                }),
                _permit: None,
            }
        };

        // 4 identical cold sub-page prompts (`< page_tokens`) + 2 distinct cold prompts.
        let mut joins = VecDeque::from([
            make_row("Hi there."),
            make_row("Hi there."),
            make_row("Hi there."),
            make_row("Hi there."),
            make_row("Alpha."),
            make_row("Beta."),
        ]);
        let mut lives = Vec::new();
        let admitted = serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut Vec::new());
        assert_eq!(
            admitted, 3,
            "1 pioneer for the identical burst + both distinct prompts must admit immediately"
        );
        assert_eq!(
            joins.len(),
            3,
            "3 identical siblings stay gated behind pioneer"
        );
        let pioneer_len = lives[0].ids.len();
        assert!(
            pioneer_len > 0 && pioneer_len < serving.page_tokens,
            "expected sub-page prompt ({pioneer_len} < {})",
            serving.page_tokens
        );
        assert_eq!(
            lives[0].shared_head_pioneer.map(|k| k.boundary),
            Some(pioneer_len)
        );
        assert_ne!(lives[0].shared_head_pioneer, lives[1].shared_head_pioneer);
        assert_ne!(lives[0].shared_head_pioneer, lives[2].shared_head_pioneer);

        // Simulate pioneer completing prefill + snapshot and publishing early.
        lives[0].mtp_prefill = None;
        lives[0].prefill = None;
        lives[0].cache_boundary = pioneer_len;
        lives[0].state_arm = StateArm::Speculative;
        assert!(
            serving.publish_early_prefill_prefix(&mut lives[0]),
            "sub-page pioneer must publish early"
        );
        lives[0].shared_head_pioneer = None;

        // All 3 deferred siblings now admit together and hit exact-resume!
        let unblocked = serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut Vec::new());
        assert_eq!(unblocked, 3);
        assert!(joins.is_empty());
        for sibling in &lives[3..6] {
            assert_eq!(
                sibling.resume.prefix_len, pioneer_len,
                "unblocked identical sibling must exact-resume from published pioneer"
            );
            assert!(sibling.shared_head_pioneer.is_none());
        }
        // Release completed sub-page lanes to make room for a multi-page burst.
        for lane in &mut lives {
            serving.publish_lane_prefix(lane);
        }
        lives.clear();

        // Now test a multi-page identical burst (`prompt_len > page_tokens`):
        // Pioneer 0 checkpoints the whole-page floor, Pioneer 1 captures the
        // unaligned exact prompt end as a zero-new-page chain child, and all
        // remaining siblings exact-resume the full prompt.
        let long_text = "Write a concise explanation of speculative decoding in DP-EP serving \
                         with exact-resume checkpoints across multiple pages and concurrent \
                         burst arrivals.";
        let mut long_joins = VecDeque::from([
            make_row(long_text),
            make_row(long_text),
            make_row(long_text),
            make_row(long_text),
        ]);
        let admitted_floor =
            serving.admit_deferred_dp_ep_joins(&mut long_joins, &mut lives, &mut Vec::new());
        assert_eq!(admitted_floor, 1);
        assert_eq!(long_joins.len(), 3);
        let long_len = lives[0].ids.len();
        let floor = lives[0].session_boundary / serving.page_tokens * serving.page_tokens;
        assert!(floor >= serving.page_tokens && floor < long_len);
        assert_eq!(
            lives[0].shared_head_pioneer.map(|k| k.boundary),
            Some(floor)
        );
        lives[0].mtp_prefill = None;
        lives[0].prefill = None;
        lives[0].cache_boundary = floor;
        lives[0].state_arm = StateArm::Speculative;
        assert!(serving.publish_early_prefill_prefix(&mut lives[0]));
        lives[0].shared_head_pioneer = None;

        // Floor is now resident: exactly one sibling promotes to pioneer the
        // unaligned exact prompt end (`long_len`), keeping the other two gated.
        let admitted_exact =
            serving.admit_deferred_dp_ep_joins(&mut long_joins, &mut lives, &mut Vec::new());
        assert_eq!(admitted_exact, 1);
        assert_eq!(long_joins.len(), 2);
        assert_eq!(lives[1].resume.prefix_len, floor);
        assert_eq!(
            lives[1].shared_head_pioneer.map(|k| k.boundary),
            Some(long_len)
        );
        lives[1].mtp_prefill = None;
        lives[1].prefill = None;
        lives[1].cache_boundary = long_len;
        lives[1].state_arm = StateArm::Speculative;
        assert!(
            serving.publish_early_prefill_prefix(&mut lives[1]),
            "zero-new-page exact prompt-end child must publish early"
        );
        lives[1].shared_head_pioneer = None;

        let unblocked_long =
            serving.admit_deferred_dp_ep_joins(&mut long_joins, &mut lives, &mut Vec::new());
        assert_eq!(unblocked_long, 2);
        assert!(long_joins.is_empty());
        for sibling in &lives[2..4] {
            assert_eq!(
                sibling.resume.prefix_len, long_len,
                "remaining multi-page siblings must exact-resume full prompt"
            );
        }
    }

    #[test]
    fn dp_ep_exact_resume_multi_page_cold_burst_coalesces_behind_one_pioneer() {
        let world = super::super::dp_ep_audit_tests::dp4_world();
        let cfg = crate::serve::sim4::sim::SimConfig {
            max_batch: 8,
            page_tokens: 64,
            mtp: true,
            ..Default::default()
        };
        let mut serving = crate::serve::sim4::sim::sim_serving(&cfg, 0, &world);
        serving.exact_resume = true;
        serving.exact_continue = false;
        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                pending_token: Some("request_pending_token".to_string()),
                name: "resume1".to_string(),
                kind: crate::contract_stage::kind::RESUME,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            });
        assert!(serving.full_hit_allowed());
        assert!(!serving.continue_allowed());
        assert!(serving.dp_ep_cold_pioneer_enabled());

        let make_row = |content: &str| {
            let body = serde_json::json!({
                "messages": [{"role": "user", "content": content}],
                "max_tokens": 8,
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.0,
            });
            let (conn, _client) = crate::serve::tests::pair();
            DeferredDpEpJoin {
                payload: DeferredDpEpPayload::Raw(BatchRow {
                    stream: conn.stream,
                    method: "POST".into(),
                    path: "/v1/chat/completions".into(),
                    body: serde_json::to_vec(&body).unwrap(),
                    headers: String::new(),
                    enqueued_at: std::time::Instant::now(),
                }),
                _permit: None,
            }
        };

        let burst_prompt = "Explain paged KV prefix caching across multiple pages under \
                            continuous cold-arrival churn for high-concurrency serving. "
            .repeat(24);
        let distinct_prompt = "Summarize lockstep narrow-to-wide transition semantics across \
                               four tensor-parallel ranks with independent workloads. "
            .repeat(24);
        let short_prompt = "Short sub-page prompt.";

        let mut joins = VecDeque::from([
            make_row(&burst_prompt),
            make_row(&burst_prompt),
            make_row(&burst_prompt),
            make_row(&burst_prompt),
            make_row(&distinct_prompt),
            make_row(short_prompt),
        ]);
        let mut lives = Vec::new();
        let admitted = serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut Vec::new());
        assert_eq!(
            admitted, 3,
            "1 pioneer for identical multi-page burst + distinct multi-page + short sub-page admit immediately"
        );
        assert_eq!(
            joins.len(),
            3,
            "3 identical siblings stay gated behind pioneer"
        );
        let floor = lives[0].session_boundary / serving.page_tokens * serving.page_tokens;
        assert!(floor >= serving.page_tokens);
        assert_eq!(
            lives[0].shared_head_pioneer.map(|k| k.boundary),
            Some(floor)
        );
        assert_ne!(lives[0].shared_head_pioneer, lives[1].shared_head_pioneer);
        assert!(
            lives[2].shared_head_pioneer.is_none(),
            "sub-page prompt on non-exact-continue boot must not claim a pioneer slot"
        );

        // Pioneer finishes prefill and publishes the whole-page boundary early.
        lives[0].mtp_prefill = None;
        lives[0].prefill = None;
        lives[0].cache_boundary = floor;
        lives[0].state_arm = StateArm::Speculative;
        assert!(serving.publish_early_prefill_prefix(&mut lives[0]));
        lives[0].shared_head_pioneer = None;

        // All 3 deferred siblings wake together and restore the published whole-page prefix.
        let unblocked = serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut Vec::new());
        assert_eq!(unblocked, 3);
        assert!(joins.is_empty());
        for sibling in &lives[3..6] {
            assert_eq!(
                sibling.resume.prefix_len, floor,
                "coalesced sibling on non-exact-continue boot must restore published whole-page prefix"
            );
            assert!(sibling.shared_head_pioneer.is_none());
        }
    }

    fn make_prepared_join(
        serving: &mut Serving,
        body: &serde_json::Value,
        head_key: Option<SharedHeadKey>,
    ) -> DeferredDpEpJoin {
        let (conn, _client) = crate::serve::tests::pair();
        let row = BatchRow {
            stream: conn.stream,
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            body: serde_json::to_vec(body).unwrap(),
            headers: String::new(),
            enqueued_at: std::time::Instant::now(),
        };
        let PreparedJoinOutcome::Prepared(join) = serving.prepare_dp_ep_join(row, true) else {
            panic!("expected prepared join");
        };
        DeferredDpEpJoin {
            payload: DeferredDpEpPayload::Prepared { join, head_key },
            _permit: None,
        }
    }

    fn make_live_stub(serving: &mut Serving, slot: i64, pioneer: Option<SharedHeadKey>) -> Live {
        let body = serde_json::json!({
            "messages": [{"role": "user", "content": "stub"}],
            "max_tokens": 4,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
        });
        let (conn, _client) = crate::serve::tests::pair();
        let row = BatchRow {
            stream: conn.stream,
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            body: serde_json::to_vec(&body).unwrap(),
            headers: String::new(),
            enqueued_at: std::time::Instant::now(),
        };
        let PreparedJoinOutcome::Prepared(prepared) = serving.prepare_dp_ep_join(row, true) else {
            panic!("expected prepared stub");
        };
        let Ok(PreparedBatchAdmission::Lane(mut lane)) =
            serving.admit_prepared_dp_ep_join(prepared, slot.max(0) as usize, &mut [], true, false)
        else {
            panic!("expected live stub lane");
        };
        lane.slot = slot;
        lane.shared_head_pioneer = pioneer;
        lane
    }

    #[test]
    fn occupied_slot_set_and_active_pioneer_set_match_legacy_oracles_across_seeds() {
        use super::super::free_slot_for_lanes;
        use std::collections::BTreeSet;

        let world = super::super::dp_ep_audit_tests::dp4_world();
        let cfg = crate::serve::sim4::sim::SimConfig {
            max_batch: 64,
            mtp: true,
            ..Default::default()
        };
        let mut serving = crate::serve::sim4::sim::sim_serving(&cfg, 0, &world);

        // 1. Differential parity for `OccupiedSlotSet` vs `free_slot_for_lanes`
        // across inline (`<= 512`) and heap (`> 512`) word counts, partial tail
        // words, negative/out-of-range slots, holes, and sequential mark_slot().
        let mut rng = 0x51a7_cafe_1234_9876u64;
        let next_u64 = |state: &mut u64| -> u64 {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *state
        };
        // Reuse a small pool of real `Live` structs whose `.slot` we rewrite so
        // we stay well below `ulimit -n` even at `max_batch = 640`.
        let mut lives: Vec<Live> = (0..48)
            .map(|i| make_live_stub(&mut serving, i, None))
            .collect();
        for &max_batch in &[0usize, 1, 7, 63, 64, 65, 128, 256, 512, 513, 640] {
            for seed_iter in 0..8usize {
                let active_count = if max_batch == 0 {
                    0
                } else {
                    ((next_u64(&mut rng) as usize) % lives.len().min(max_batch + 4))
                        .min(lives.len())
                };
                for (idx, lane) in lives[..active_count].iter_mut().enumerate() {
                    let r = next_u64(&mut rng);
                    lane.slot = if seed_iter == 0 && idx < max_batch {
                        idx as i64
                    } else if r % 19 == 0 {
                        -1 // out-of-range negative slot
                    } else if r % 23 == 0 {
                        (max_batch + 7) as i64 // out-of-range high slot
                    } else {
                        (r as usize % max_batch.max(1)) as i64
                    };
                }
                let slice = &mut lives[..active_count];
                let mut fast = OccupiedSlotSet::from_lanes(slice, max_batch);
                assert_eq!(
                    fast.peek_free(),
                    free_slot_for_lanes(slice, max_batch),
                    "initial free slot mismatch at max_batch={max_batch} iter={seed_iter}"
                );
                // Simulate filling free slots sequentially and verify bit-exact match.
                let mut shadow_slots: Vec<i64> = slice.iter().map(|l| l.slot).collect();
                for _ in 0..80 {
                    let expected = (0..max_batch).find(|&s| !shadow_slots.contains(&(s as i64)));
                    assert_eq!(
                        fast.peek_free(),
                        expected,
                        "step free slot mismatch at max_batch={max_batch}"
                    );
                    let Some(s) = expected else {
                        break;
                    };
                    fast.mark_slot(s as i64);
                    shadow_slots.push(s as i64);
                }
            }
        }
        // Full-rank edge case where every slot `0..max_batch` is occupied.
        for &max_batch in &[1usize, 16, 48] {
            for (i, lane) in lives[..max_batch].iter_mut().enumerate() {
                lane.slot = i as i64;
            }
            let fast = OccupiedSlotSet::from_lanes(&lives[..max_batch], max_batch);
            assert_eq!(fast.peek_free(), None);
            assert_eq!(free_slot_for_lanes(&lives[..max_batch], max_batch), None);
        }

        // 2. Differential parity for `ActivePioneerSet` across inline (`<= 8`) and
        // spilled open-addressed table (`> 8` up to `512` unique keys).
        let mut fast_set = ActivePioneerSet::from_lanes(&[]);
        let mut oracle_vec: Vec<SharedHeadKey> = Vec::new();
        assert!(fast_set.is_empty());
        for i in 0..600usize {
            // Mix fresh keys, duplicates, and distinct flags on identical digest.
            let id = if i % 5 == 0 && i > 0 { i / 3 } else { i };
            let key = SharedHeadKey {
                boundary: 64 * ((id % 16) + 1),
                digest: (id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xdead_beef,
                arm: if (id & 1) == 0 {
                    StateArm::Speculative
                } else {
                    StateArm::Dense
                },
                reasoning_expected: (id & 2) != 0,
            };
            let oracle_had = oracle_vec.contains(&key);
            assert_eq!(
                fast_set.contains(&key),
                oracle_had,
                "contains mismatch at i={i}"
            );
            let inserted = fast_set.insert(key);
            assert_eq!(inserted, !oracle_had, "insert return mismatch at i={i}");
            if !oracle_had {
                oracle_vec.push(key);
            }
            assert!(fast_set.contains(&key));
            // Probe an absent twin with flipped reasoning flag on every 17th step.
            if i % 17 == 0 {
                let probe = SharedHeadKey {
                    digest: key.digest ^ 0x1000_0000_0000_0000,
                    ..key
                };
                assert_eq!(fast_set.contains(&probe), oracle_vec.contains(&probe));
            }
        }
        let fast_narrow: BTreeSet<_> = fast_set.iter_narrow_keys().collect();
        let oracle_narrow: BTreeSet<_> = oracle_vec.iter().map(|k| k.as_narrow_key()).collect();
        assert_eq!(fast_narrow, oracle_narrow);
    }

    #[test]
    fn ingest_dp_ep_joins_single_pass_matches_two_pass_stale_current_and_future_ordering() {
        use std::io::Read;

        let world = super::super::dp_ep_audit_tests::dp4_world();
        let cfg = crate::serve::sim4::sim::SimConfig {
            max_batch: 8,
            mtp: true,
            ..Default::default()
        };
        let mut serving = crate::serve::sim4::sim::sim_serving(&cfg, 0, &world);
        serving.generation = 5;

        let make_job = |epoch: Option<u64>, tag_id: u64, prompt: &str| {
            let body = serde_json::json!({
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 4,
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.0,
            });
            let (conn, client) = crate::serve::tests::pair();
            let headers = match epoch {
                Some(ep) => format!("{}: {ep}\r\n", super::super::DP_EP_JOIN_HEADER),
                None => String::new(),
            };
            let job = Job {
                stream: conn.stream,
                request: Some((
                    "POST".into(),
                    "/v1/chat/completions".into(),
                    serde_json::to_vec(&body).unwrap(),
                    headers,
                )),
                wave: Some(WaveTag {
                    id: tag_id,
                    lane: 0,
                    lanes: 1,
                }),
                wave_checked: false,
                permit: None,
                enqueued_at: std::time::Instant::now(),
            };
            (job, client)
        };

        let mut queue: crate::admission::Queue<Job> = crate::admission::Queue::new();
        let (tx, rx) = std::sync::mpsc::channel();
        // Interleave current (epoch 5), stale (epoch 3 & 4), future (epoch 6), and non-join.
        let (j_cur1, _c_cur1) = make_job(Some(5), 101, "current-one");
        let (j_stale1, mut c_stale1) = make_job(Some(3), 102, "stale-one");
        let (j_future, _c_future) = make_job(Some(6), 103, "future-one");
        let (j_cur2, _c_cur2) = make_job(Some(5), 104, "current-two");
        let (j_stale2, mut c_stale2) = make_job(Some(4), 105, "stale-two");
        let (j_plain, _c_plain) = make_job(None, 106, "non-join");
        for job in [j_cur1, j_stale1, j_future, j_cur2, j_stale2, j_plain] {
            tx.send(job).unwrap();
        }
        drop(tx);

        let mut deferred = VecDeque::new();
        let mut lives = Vec::new();
        let mut barriers = Vec::new();
        serving.ingest_dp_ep_joins(
            &world,
            &rx,
            &mut queue,
            &mut deferred,
            &mut lives,
            &mut barriers,
        );

        // Both current-epoch jobs admitted in FIFO order; future and non-join remain queued.
        assert_eq!(lives.len(), 2, "both epoch-5 joins should admit");
        assert!(deferred.is_empty());
        assert_eq!(queue.len(), 2, "future + non-join jobs must stay in queue");
        // Both stale joins received 503 dp_ep_stale_join responses.
        for (label, client) in [("stale1", &mut c_stale1), ("stale2", &mut c_stale2)] {
            client
                .set_read_timeout(Some(std::time::Duration::from_secs(2)))
                .unwrap();
            let mut reply = String::new();
            let _ = client.read_to_string(&mut reply);
            assert!(
                reply.contains("503 Service Unavailable") && reply.contains("dp_ep_stale_join"),
                "{label} expected 503 dp_ep_stale_join, got: {reply}"
            );
        }
        // Remaining queue items preserve exact FIFO order (`future-one` then `non-join`).
        let remaining = queue.take_matching(|_| true);
        let rem_bodies: Vec<String> = remaining
            .iter()
            .map(|(_, j)| String::from_utf8_lossy(&j.request.as_ref().unwrap().2).into_owned())
            .collect();
        assert_eq!(rem_bodies.len(), 2);
        assert!(
            rem_bodies[0].contains("future-one") && rem_bodies[1].contains("non-join"),
            "unexpected remaining FIFO order: {rem_bodies:?}"
        );

        // Also test the zero-stale fast path on a fresh batch of epoch-5 joins.
        let (tx2, rx2) = std::sync::mpsc::channel();
        let (j_cur3, _c_cur3) = make_job(Some(5), 201, "current-three");
        let (j_cur4, _c_cur4) = make_job(Some(5), 202, "current-four");
        tx2.send(j_cur3).unwrap();
        tx2.send(j_cur4).unwrap();
        drop(tx2);
        serving.ingest_dp_ep_joins(
            &world,
            &rx2,
            &mut queue,
            &mut deferred,
            &mut lives,
            &mut barriers,
        );
        assert_eq!(lives.len(), 4);
        assert!(queue.is_empty());
    }

    #[test]
    fn admit_deferred_dp_ep_joins_reconciles_narrow_pioneers_on_full_rank_and_blocked_siblings() {
        let world = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1, 2, 3],
            std::time::Duration::from_secs(15),
        )
        .expect("four-rank dual-mode world");
        let contract = ember_core::ParallelismContract::dp_ep(
            4,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .expect("valid DP4-EP4 contract")
        .with_dp_ep_narrow_lanes(64)
        .expect("valid narrow cap");
        world
            .install_parallelism(contract)
            .expect("install parallelism");
        let dm = world.dual_mode_arc().expect("dual-mode installed");

        let cfg = crate::serve::sim4::sim::SimConfig {
            max_batch: 4,
            mtp: true,
            ..Default::default()
        };
        let mut serving = crate::serve::sim4::sim::sim_serving(&cfg, 0, &world);
        crate::serve::agent_conformance::install_recipe_frontend(&mut serving);

        let sys1 = "Narrow fleet shared preamble for cross-rank pioneer test. ".repeat(18);
        let sys2 = "Narrow fleet tool schema and workspace policy rules. ".repeat(14);
        let body_for = |task: &str| {
            serde_json::json!({
                "messages": [
                    {"role": "system", "content": sys1},
                    {"role": "system", "content": sys2},
                    {"role": "user", "content": task}
                ],
                "max_tokens": 8,
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.0,
            })
        };

        // 1. Seed a stale narrow claim owned by rank 0 and run with empty deferred_joins:
        // entry reconciliation must still clear the stale claim.
        let stale_key = SharedHeadKey {
            boundary: 128,
            digest: 0xfeed_face_0001,
            arm: StateArm::Speculative,
            reasoning_expected: false,
        };
        assert!(dm.try_claim_narrow_pioneer(0, stale_key.as_narrow_key()));
        assert!(dm.has_other_narrow_pioneer(1, stale_key.as_narrow_key()));
        let mut empty_joins = VecDeque::new();
        let mut lives = Vec::new();
        assert_eq!(
            serving.admit_deferred_dp_ep_joins(&mut empty_joins, &mut lives, &mut Vec::new()),
            0
        );
        assert!(
            !dm.has_other_narrow_pioneer(1, stale_key.as_narrow_key()),
            "stale rank-0 claim must be cleared even when deferred_joins is empty"
        );

        // 2. Admit 1 pioneer + 6 blocked siblings under Narrow mode.
        let mut joins = VecDeque::new();
        for i in 0..7 {
            joins.push_back(make_prepared_join(
                &mut serving,
                &body_for(&format!("task-{i}")),
                None,
            ));
        }
        let admitted = serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut Vec::new());
        assert_eq!(admitted, 1, "only one pioneer should admit");
        assert_eq!(joins.len(), 6, "6 siblings must remain deferred");
        let pioneer_key = lives[0]
            .shared_head_pioneer
            .expect("admitted lane must be active pioneer");
        assert!(
            dm.has_other_narrow_pioneer(1, pioneer_key.as_narrow_key()),
            "rank 0 must hold the narrow pioneer claim visible to rank 1"
        );

        // Re-running with all 6 siblings blocked must admit 0 and preserve rank 0's claim.
        assert_eq!(
            serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut Vec::new()),
            0
        );
        assert_eq!(joins.len(), 6);
        assert!(dm.has_other_narrow_pioneer(1, pioneer_key.as_narrow_key()));

        // 3. Fill all remaining physical slots (`max_batch = 4`), clear pioneer on lane 0,
        // and confirm full-rank early return still reconciles and releases rank 0's claim.
        lives[0].shared_head_pioneer = None;
        for slot in 1..4i64 {
            lives.push(make_live_stub(&mut serving, slot, None));
        }
        assert_eq!(
            serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut Vec::new()),
            0
        );
        assert!(
            !dm.has_other_narrow_pioneer(1, pioneer_key.as_narrow_key()),
            "full-rank early return must still reconcile narrow pioneer claims"
        );
    }

    #[test]
    #[ignore = "manual high-concurrency CPU A/B benchmark for deferred_joins"]
    fn bench_deferred_joins_high_concurrency_ab() {
        use super::super::free_slot_for_lanes;
        use std::hint::black_box;
        use std::time::Instant;

        let world = super::super::dp_ep_audit_tests::dp4_world();
        let make_plain_body = |i: usize| {
            serde_json::json!({
                "messages": [{"role": "user", "content": format!("bench prompt {i}")}],
                "max_tokens": 8,
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.0,
            })
        };

        // --- Workload 1 & 2: Blocked cold-burst `admit_deferred_dp_ep_joins` at C256 and C512 ---
        for &(label, max_batch, live_count, blocked_count, num_pioneers, iters) in &[
            (
                "admit_blocked_cold_burst_c256",
                256usize,
                200usize,
                256usize,
                16usize,
                200usize,
            ),
            (
                "admit_blocked_cold_burst_c512",
                512usize,
                300usize,
                300usize,
                32usize,
                80usize,
            ),
        ] {
            let cfg = crate::serve::sim4::sim::SimConfig {
                max_batch,
                mtp: true,
                ..Default::default()
            };
            let mut serving = crate::serve::sim4::sim::sim_serving(&cfg, 0, &world);
            let pioneer_keys: Vec<SharedHeadKey> = (0..num_pioneers)
                .map(|p| SharedHeadKey {
                    boundary: 256,
                    digest: 0xa5a5_0000_0000_0001u64.wrapping_add(p as u64 * 0x9e37_79b9),
                    arm: StateArm::Speculative,
                    reasoning_expected: (p & 1) != 0,
                })
                .collect();
            let mut lives: Vec<Live> = (0..live_count)
                .map(|i| {
                    let key = (i < num_pioneers).then(|| pioneer_keys[i]);
                    make_live_stub(&mut serving, i as i64, key)
                })
                .collect();
            let body = make_plain_body(0);
            let mut joins: VecDeque<DeferredDpEpJoin> = (0..blocked_count)
                .map(|i| {
                    make_prepared_join(&mut serving, &body, Some(pioneer_keys[i % num_pioneers]))
                })
                .collect();
            let mut barriers = Vec::new();

            // Warmup + parity check against legacy reference loop on same workload.
            let mut legacy_chk = 0u64;
            {
                let mut ref_joins = VecDeque::with_capacity(joins.len());
                for j in &joins {
                    let DeferredDpEpPayload::Prepared { head_key, .. } = &j.payload else {
                        unreachable!()
                    };
                    ref_joins.push_back(*head_key);
                }
                let ref_pioneers: Vec<SharedHeadKey> = lives
                    .iter()
                    .filter_map(Live::active_shared_head_pioneer)
                    .collect();
                let mut rem = ref_joins.len();
                while rem > 0 {
                    rem -= 1;
                    let Some(slot) = free_slot_for_lanes(&lives, max_batch) else {
                        break;
                    };
                    let hk = ref_joins.pop_front().unwrap();
                    if hk.is_some_and(|k| ref_pioneers.contains(&k)) {
                        ref_joins.push_back(hk);
                        legacy_chk = legacy_chk.wrapping_add(slot as u64 + 1);
                    }
                }
            }

            let mut opt_chk = 0u64;
            let _ = serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut barriers);
            let t0 = Instant::now();
            for _ in 0..iters {
                let admitted =
                    serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut barriers);
                opt_chk = opt_chk
                    .wrapping_add(admitted as u64)
                    .wrapping_add(joins.len() as u64);
            }
            let opt_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            black_box((opt_chk, legacy_chk));
            println!("BENCH {label}: opt_us={opt_us:.3} chk={opt_chk} ref_slot_chk={legacy_chk}");
        }

        // --- Workload 3: Narrow-mode blocked cold burst (shared mutex pressure) ---
        {
            let narrow_world = crate::rank_group::RankWorld::with_gate_timeout(
                vec![0, 1, 2, 3],
                std::time::Duration::from_secs(15),
            )
            .expect("four-rank dual-mode world");
            let contract = ember_core::ParallelismContract::dp_ep(
                4,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpExpertLayout::Interleaved,
                false,
            )
            .expect("valid DP4-EP4 contract")
            .with_dp_ep_narrow_lanes(64)
            .expect("valid narrow cap");
            narrow_world
                .install_parallelism(contract)
                .expect("install parallelism");
            let cfg = crate::serve::sim4::sim::SimConfig {
                max_batch: 64,
                mtp: true,
                ..Default::default()
            };
            let mut serving = crate::serve::sim4::sim::sim_serving(&cfg, 0, &narrow_world);
            assert!(
                serving.narrow_fleet_within_cap(16).is_some(),
                "benchmark workload 3 must exercise active Narrow pioneer coordination"
            );
            let pioneer_keys: Vec<SharedHeadKey> = (0..8)
                .map(|p| SharedHeadKey {
                    boundary: 256,
                    digest: 0xbeef_0000_0000_0001u64.wrapping_add(p as u64 * 0x517c_c1b7),
                    arm: StateArm::Speculative,
                    reasoning_expected: false,
                })
                .collect();
            let mut lives: Vec<Live> = (0..16)
                .map(|i| make_live_stub(&mut serving, i as i64, (i < 8).then(|| pioneer_keys[i])))
                .collect();
            let body = make_plain_body(1);
            let mut joins: VecDeque<DeferredDpEpJoin> = (0..64)
                .map(|i| make_prepared_join(&mut serving, &body, Some(pioneer_keys[i % 8])))
                .collect();
            let mut barriers = Vec::new();
            let iters = 1_000usize;
            let mut chk = 0u64;
            let _ = serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut barriers);
            let t0 = Instant::now();
            for _ in 0..iters {
                let admitted =
                    serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut barriers);
                chk = chk
                    .wrapping_add(admitted as u64)
                    .wrapping_add(joins.len() as u64);
            }
            let opt_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            black_box(chk);
            println!("BENCH admit_narrow_blocked_burst_c64: opt_us={opt_us:.3} chk={chk}");
        }

        // --- Workload 4: Single-pass `ingest_dp_ep_joins` queue drain (256 future + non-join items) ---
        {
            let cfg = crate::serve::sim4::sim::SimConfig {
                max_batch: 64,
                mtp: true,
                ..Default::default()
            };
            let mut serving = crate::serve::sim4::sim::sim_serving(&cfg, 0, &world);
            serving.generation = 10;
            let mut queue: crate::admission::Queue<Job> = crate::admission::Queue::new();
            let body_bytes = serde_json::to_vec(&make_plain_body(2)).unwrap();
            let now = Instant::now();
            for i in 0..256usize {
                let (conn, _client) = crate::serve::tests::pair();
                let headers = format!(
                    "Host: 127.0.0.1:8080\r\nContent-Type: application/json\r\n{}: {}\r\n",
                    super::super::DP_EP_JOIN_HEADER,
                    11 + (i % 3)
                );
                let job = Job {
                    stream: conn.stream,
                    request: Some((
                        "POST".into(),
                        "/v1/chat/completions".into(),
                        body_bytes.clone(),
                        headers,
                    )),
                    wave: None,
                    wave_checked: false,
                    permit: None,
                    enqueued_at: now,
                };
                queue.push(now, job);
            }
            let (_tx, rx) = std::sync::mpsc::channel();
            let mut deferred = VecDeque::new();
            let mut lives = Vec::new();
            let mut barriers = Vec::new();
            let iters = 2_000usize;
            let mut chk = 0u64;
            let t0 = Instant::now();
            for _ in 0..iters {
                serving.ingest_dp_ep_joins(
                    &world,
                    &rx,
                    &mut queue,
                    &mut deferred,
                    &mut lives,
                    &mut barriers,
                );
                chk = chk.wrapping_add(queue.len() as u64);
            }
            let opt_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            black_box(chk);
            println!("BENCH ingest_queue_scan_256_unmatched: opt_us={opt_us:.3} chk={chk}");
        }
    }

    fn make_wave_candidate(
        serving: &mut Serving,
        content: &str,
        lane_idx: usize,
    ) -> (WaveCandidate, std::net::TcpStream) {
        let body = serde_json::json!({
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 4,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
        });
        let (conn, client) = crate::serve::tests::pair();
        let row = BatchRow {
            stream: conn.stream,
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            body: serde_json::to_vec(&body).unwrap(),
            headers: String::new(),
            enqueued_at: std::time::Instant::now(),
        };
        let PreparedJoinOutcome::Prepared(prepared) = serving.prepare_dp_ep_join(row, true) else {
            panic!("expected prepared wave candidate");
        };
        let PreparedBatchJoin {
            conn,
            lane:
                BatchLane {
                    input,
                    session,
                    req,
                    reply,
                    stamp,
                    ..
                },
            enqueued_at,
            ..
        } = *prepared;
        let candidate = WaveCandidate {
            stamp,
            session,
            conn,
            req,
            input,
            reply,
            ownership: PrefixOwnership::Batch {
                lane: lane_idx,
                max_batch: serving.max_batch,
                page_rebinding_measured: true,
            },
            page_base: lane_idx as i64 * serving.pages_per_request(),
            enqueued_at: enqueued_at.unwrap_or_else(std::time::Instant::now),
        };
        (candidate, client)
    }

    fn read_response_nonblocking(stream: &mut std::net::TcpStream) -> String {
        use std::io::Read;
        stream
            .set_read_timeout(Some(std::time::Duration::from_millis(50)))
            .unwrap();
        let mut buf = Vec::new();
        let _ = stream.read_to_end(&mut buf);
        String::from_utf8_lossy(&buf).into_owned()
    }

    #[test]
    fn snapshot_capacity_mid_wave_join_waits_with_live_lanes_and_fails_closed_when_empty() {
        let world = super::super::dp_ep_audit_tests::dp4_world();
        let cfg = crate::serve::sim4::sim::SimConfig {
            max_batch: 8,
            mtp: true,
            ..Default::default()
        };
        let mut serving = crate::serve::sim4::sim::sim_serving(&cfg, 0, &world);
        serving.prefix_cache = true;
        serving.session_cache = true;
        serving.slot_lo = 10;
        serving.slot_hi = 11;
        serving.snapshot_row_lo = 10;
        serving.next_slot = 10;
        serving.overflow = None;

        // Admit two live lanes, exhausting the 2-row snapshot ring (rows 10..=11).
        let mut lives = Vec::new();
        for slot in 0..2usize {
            let body = serde_json::json!({
                "messages": [{"role": "user", "content": format!("live request {slot}")}],
                "max_tokens": 4,
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.0,
            });
            let (conn, _client) = crate::serve::tests::pair();
            let row = BatchRow {
                stream: conn.stream,
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                body: serde_json::to_vec(&body).unwrap(),
                headers: String::new(),
                enqueued_at: std::time::Instant::now(),
            };
            let PreparedJoinOutcome::Prepared(prepared) = serving.prepare_dp_ep_join(row, true)
            else {
                panic!("expected prepared live lane {slot}");
            };
            let Ok(PreparedBatchAdmission::Lane(mut lane)) =
                serving.admit_prepared_dp_ep_join(prepared, slot, &mut lives, true, false)
            else {
                panic!("expected live lane {slot} to admit");
            };
            lane.slot = slot as i64;
            lives.push(lane);
        }
        assert_eq!(serving.reserved_snapshots.len(), 2);

        // Prepare two waiting joins (J0, J1) plus a trailing DP-EP barrier.
        let mk_join = |serving: &mut Serving, text: &str| {
            let body = serde_json::json!({
                "messages": [{"role": "user", "content": text}],
                "max_tokens": 4,
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.0,
            });
            let (conn, client) = crate::serve::tests::pair();
            let row = BatchRow {
                stream: conn.stream,
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                body: serde_json::to_vec(&body).unwrap(),
                headers: String::new(),
                enqueued_at: std::time::Instant::now(),
            };
            let PreparedJoinOutcome::Prepared(join) = serving.prepare_dp_ep_join(row, true) else {
                panic!("expected prepared join");
            };
            let ids = join.lane.input.ids.clone();
            (
                DeferredDpEpJoin {
                    payload: DeferredDpEpPayload::Prepared {
                        join,
                        head_key: None,
                    },
                    _permit: None,
                },
                ids,
                client,
            )
        };

        let (j0, j0_ids, mut j0_client) = mk_join(&mut serving, "first waiting alpha request");
        let (j1, j1_ids, mut j1_client) =
            mk_join(&mut serving, "second waiting beta request longer");

        // Direct `admit_prepared_dp_ep_join` with live lanes returns `Wait(SnapshotCapacity)`.
        let DeferredDpEpPayload::Prepared { join: j0_prep, .. } = j0.payload else {
            unreachable!();
        };
        let wait = serving
            .admit_prepared_dp_ep_join(j0_prep, 2, &mut lives, true, false)
            .expect("snapshot capacity wait must not error");
        let j0_back = match wait {
            PreparedBatchAdmission::Wait { prepared, reason } => {
                assert_eq!(
                    reason,
                    crate::serve::admit::AdmitWaitReason::SnapshotCapacity
                );
                DeferredDpEpJoin {
                    payload: DeferredDpEpPayload::Prepared {
                        join: prepared,
                        head_key: None,
                    },
                    _permit: None,
                }
            }
            _ => panic!("expected Wait(SnapshotCapacity) while live lanes hold all snapshot rows"),
        };

        let (barrier_conn, _barrier_client) = crate::serve::tests::pair();
        let barrier_item = DeferredDpEpJoin {
            payload: DeferredDpEpPayload::Raw(BatchRow {
                stream: barrier_conn.stream,
                method: "POST".into(),
                path: super::super::DP_EP_BARRIER_PATH.into(),
                body: Vec::new(),
                headers: String::new(),
                enqueued_at: std::time::Instant::now(),
            }),
            _permit: None,
        };
        let mut deferred = VecDeque::from([j0_back, j1, barrier_item]);
        let mut barriers = Vec::new();

        // Full ring with live lanes: admits 0, collects trailing barrier, preserves exact FIFO [J0, J1].
        let admitted_full =
            serving.admit_deferred_dp_ep_joins(&mut deferred, &mut lives, &mut barriers);
        assert_eq!(admitted_full, 0);
        assert_eq!(
            barriers.len(),
            1,
            "trailing DP-EP barrier must not be blocked behind snapshot_capacity waits"
        );
        assert_eq!(deferred.len(), 2);
        let queued_ids: Vec<Arc<Vec<u32>>> = deferred
            .iter()
            .map(|item| match &item.payload {
                DeferredDpEpPayload::Prepared { join, .. } => join.lane.input.ids.clone(),
                DeferredDpEpPayload::Raw(_) | DeferredDpEpPayload::PrepInFlight { .. } => {
                    panic!("expected prepared joins in FIFO order")
                }
            })
            .collect();
        assert_eq!(queued_ids, vec![j0_ids.clone(), j1_ids.clone()]);

        // Release one active lane's snapshot row -> J0 admits cleanly; J1 stays queued with 0 503s.
        let finished = lives.remove(0);
        serving
            .reserved_snapshots
            .remove(&finished.resume.snapshot_slot);
        let admitted_after_free =
            serving.admit_deferred_dp_ep_joins(&mut deferred, &mut lives, &mut barriers);
        assert_eq!(admitted_after_free, 1);
        assert_eq!(lives.len(), 2);
        assert_eq!(lives[1].ids, j0_ids);
        assert_eq!(deferred.len(), 1);

        // Neither J0 nor J1 received a 503 while live lanes were active.
        j0_client.set_nonblocking(true).unwrap();
        let mut probe = [0u8; 64];
        assert!(
            matches!(
                std::io::Read::read(&mut j0_client, &mut probe),
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock
            ),
            "admitted waiting join J0 must not receive a 503 response"
        );
        j1_client.set_nonblocking(true).unwrap();
        assert!(
            matches!(
                std::io::Read::read(&mut j1_client, &mut probe),
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock
            ),
            "still-queued join J1 must not receive a 503 response while live lanes exist"
        );
        j1_client.set_nonblocking(false).unwrap();

        // Fail-closed check: if `lives` is empty and no snapshot row can be allocated
        // (rows 10..=11 permanently pinned), J1 must receive 503 snapshot_capacity (no deadlock).
        lives.clear();
        serving.reserved_snapshots.insert(10);
        serving.reserved_snapshots.insert(11);
        let admitted_empty =
            serving.admit_deferred_dp_ep_joins(&mut deferred, &mut lives, &mut barriers);
        assert_eq!(admitted_empty, 0);
        assert!(deferred.is_empty());
        let resp = read_response_nonblocking(&mut j1_client);
        assert!(
            resp.contains("503") && resp.contains("snapshot_capacity"),
            "empty-lives saturation must fail closed with 503 snapshot_capacity, got: {resp}"
        );
    }

    #[test]
    fn dp_ep_initial_wave_backpressures_snapshot_capacity_overflow_in_continuous_mode() {
        let world = super::super::dp_ep_audit_tests::dp4_world();
        let cfg = crate::serve::sim4::sim::SimConfig {
            max_batch: 8,
            mtp: true,
            ..Default::default()
        };
        let mut serving = crate::serve::sim4::sim::sim_serving(&cfg, 0, &world);
        serving.prefix_cache = true;
        serving.session_cache = true;
        serving.slot_lo = 10;
        serving.slot_hi = 11;
        serving.snapshot_row_lo = 10;
        serving.next_slot = 10;
        serving.overflow = None;

        let keys: Vec<Option<SharedHeadKey>> = (0..4)
            .map(|i| {
                Some(SharedHeadKey {
                    boundary: 64,
                    digest: 0x1000 + i as u64,
                    arm: StateArm::Speculative,
                    reasoning_expected: false,
                })
            })
            .collect();
        let mut candidates = Vec::new();
        let mut clients = Vec::new();
        let mut candidate_ids = Vec::new();
        for i in 0..4usize {
            let (cand, client) =
                make_wave_candidate(&mut serving, &format!("cold burst item {i}"), i);
            candidate_ids.push(cand.input.ids.clone());
            candidates.push(cand);
            clients.push(client);
        }
        // Pre-populate deferred_joins with one later-arriving sibling so we prove
        // initial-wave overflow preserves arrival order ahead of it.
        let sibling_body = serde_json::json!({
            "messages": [{"role": "user", "content": "later deferred sibling"}],
            "max_tokens": 4,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
        });
        let sibling = make_prepared_join(&mut serving, &sibling_body, None);
        let mut deferred_joins = VecDeque::from([sibling]);

        let lives = serving.admit_dp_ep_initial_wave_with_backpressure(
            candidates,
            &keys,
            true,
            &mut deferred_joins,
        );
        assert_eq!(
            lives.len(),
            2,
            "first two candidates must stay admitted instead of aborting the whole wave"
        );
        assert_eq!(lives[0].ids, candidate_ids[0]);
        assert_eq!(lives[1].ids, candidate_ids[1]);
        assert_eq!(
            deferred_joins.len(),
            3,
            "unadmitted tail [2, 3] must be queued ahead of the pre-existing sibling"
        );
        for (idx, expected_orig) in [2usize, 3usize].into_iter().enumerate() {
            match &deferred_joins[idx].payload {
                DeferredDpEpPayload::Prepared { join, head_key } => {
                    assert_eq!(join.lane.input.ids, candidate_ids[expected_orig]);
                    assert_eq!(*head_key, keys[expected_orig]);
                }
                DeferredDpEpPayload::Raw(_) | DeferredDpEpPayload::PrepInFlight { .. } => {
                    panic!("expected prepared overflow join")
                }
            }
        }
        for (i, client) in clients.iter_mut().enumerate() {
            client.set_nonblocking(true).unwrap();
            let mut probe = [0u8; 64];
            let got = std::io::Read::read(client, &mut probe);
            assert!(
                matches!(got, Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock),
                "continuous initial wave must not send 503 to candidate {i}, got {got:?}"
            );
        }

        // Release ring rows and verify closed-wave (`continuous = false`) still fails
        // closed with 503 snapshot_capacity for the whole wave.
        for lane in lives {
            serving
                .reserved_snapshots
                .remove(&lane.resume.snapshot_slot);
        }
        let mut closed_cands = Vec::new();
        let mut closed_clients = Vec::new();
        for i in 0..4usize {
            let (cand, client) =
                make_wave_candidate(&mut serving, &format!("closed burst item {i}"), i);
            closed_cands.push(cand);
            closed_clients.push(client);
        }
        let mut closed_deferred = VecDeque::new();
        let closed_lives = serving.admit_dp_ep_initial_wave_with_backpressure(
            closed_cands,
            &keys,
            false,
            &mut closed_deferred,
        );
        assert!(closed_lives.is_empty());
        assert!(closed_deferred.is_empty());
        for (i, client) in closed_clients.iter_mut().enumerate() {
            let resp = read_response_nonblocking(client);
            assert!(
                resp.contains("503") && resp.contains("snapshot_capacity"),
                "closed wave candidate {i} must still receive 503 snapshot_capacity, got: {resp}"
            );
        }
    }

    #[test]
    fn admit_deferred_dp_ep_joins_defers_inflight_pre_prep_without_stalling_and_admits_when_ready()
    {
        let world = super::super::dp_ep_audit_tests::dp4_world();
        let cfg = crate::serve::sim4::sim::SimConfig {
            max_batch: 8,
            mtp: true,
            ..Default::default()
        };
        let mut serving = crate::serve::sim4::sim::sim_serving(&cfg, 0, &world);
        crate::serve::agent_conformance::install_recipe_frontend(&mut serving);
        serving.dp_ep_pre_prep_active = true;

        let body_a = serde_json::json!({
            "messages": [{"role": "user", "content": "in-flight large request alpha"}],
            "max_tokens": 4,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
        });
        let body_b = serde_json::json!({
            "messages": [{"role": "user", "content": "ready sibling request beta"}],
            "max_tokens": 4,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
        });
        let hdr_a = "X-Ember-Request-Stamp: 9.a001\r\n";
        let hdr_b = "X-Ember-Request-Stamp: 9.b002\r\n";
        let path = "/v1/chat/completions";
        let key_a = (
            RequestStamp::from_headers(hdr_a).witness_key().unwrap(),
            path.to_string(),
        );

        // Hold `Entry::InFlight` for request A as if a background worker is mid-BPE.
        let guard_a =
            crate::rank_group::BatchPrepCache::try_claim_dp_ep_shard_owned(&world, key_a.clone())
                .expect("claim A in-flight");

        // Pre-prepare B synchronously into `world.batch_prep()` so B is `Ready`.
        let env = serving.batch_prep_env(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
            false,
        )));
        let body_a_bytes = serde_json::to_vec(&body_a).unwrap();
        let body_b_bytes = serde_json::to_vec(&body_b).unwrap();
        crate::serve::dp_ep_prep::pre_prepare_dp_ep_batch_lane(
            &env,
            &world,
            "POST",
            path,
            &body_b_bytes,
            hdr_b,
        );

        let (conn_a, _client_a) = crate::serve::tests::pair();
        let (conn_b, _client_b) = crate::serve::tests::pair();
        let mut deferred = VecDeque::from([
            DeferredDpEpJoin {
                payload: DeferredDpEpPayload::Raw(BatchRow {
                    stream: conn_a.stream,
                    method: "POST".into(),
                    path: path.into(),
                    body: body_a_bytes.clone(),
                    headers: hdr_a.into(),
                    enqueued_at: std::time::Instant::now(),
                }),
                _permit: None,
            },
            DeferredDpEpJoin {
                payload: DeferredDpEpPayload::Raw(BatchRow {
                    stream: conn_b.stream,
                    method: "POST".into(),
                    path: path.into(),
                    body: body_b_bytes,
                    headers: hdr_b.into(),
                    enqueued_at: std::time::Instant::now(),
                }),
                _permit: None,
            },
        ]);
        let mut lives = Vec::new();
        let mut barriers = Vec::new();

        // With `peer_ranks_active = true`, A must defer non-blockingly as
        // `PrepInFlight` while ready sibling B admits immediately (zero HOL stall).
        let admitted_1 = serving.admit_deferred_dp_ep_joins_with_fleet(
            &mut deferred,
            &mut lives,
            &mut barriers,
            true,
        );
        assert_eq!(admitted_1, 1, "ready join B must admit while A is InFlight");
        assert_eq!(lives.len(), 1);
        assert_eq!(deferred.len(), 1);
        assert!(matches!(
            deferred[0].payload,
            DeferredDpEpPayload::PrepInFlight { .. }
        ));

        // Second boundary while A is still InFlight: still defers immediately.
        let admitted_2 = serving.admit_deferred_dp_ep_joins_with_fleet(
            &mut deferred,
            &mut lives,
            &mut barriers,
            true,
        );
        assert_eq!(admitted_2, 0);
        assert!(matches!(
            deferred[0].payload,
            DeferredDpEpPayload::PrepInFlight { .. }
        ));

        // Background worker finishes and publishes A: next boundary admits A in O(1).
        let (mut tmp_conn, _tmp_client) = crate::serve::tests::pair();
        let local_lane = crate::serve::batch::prepare_batch_lane(
            &mut serving,
            &mut tmp_conn,
            "",
            &body_a_bytes,
            path,
        )
        .expect("build sample lane A");
        guard_a.publish(
            std::sync::Arc::new(crate::rank_group::SharedBatchPrep {
                req: local_lane.req,
                input: local_lane.input,
                reply: crate::rank_group::SharedLaneReply::Chat,
                local_chain: None,
                dm_chain: None,
                delta_tokens_saved: 0,
            }),
            1,
        );
        let hits_before = world.batch_prep().dp_ep_hits();
        let admitted_3 = serving.admit_deferred_dp_ep_joins_with_fleet(
            &mut deferred,
            &mut lives,
            &mut barriers,
            true,
        );
        assert_eq!(
            admitted_3, 1,
            "A must admit as soon as background prep is Ready"
        );
        assert!(deferred.is_empty());
        assert_eq!(lives.len(), 2);
        assert_eq!(world.batch_prep().dp_ep_hits(), hits_before + 1);

        // Bounded safety deadline: once `since` exceeds `DP_EP_PRE_PREP_DEFER_BUDGET`,
        // admission must stop deferring and unblock via blocking consume -> inline fallback.
        let hdr_c = "X-Ember-Request-Stamp: 9.c003\r\n";
        let key_c = (
            RequestStamp::from_headers(hdr_c).witness_key().unwrap(),
            path.to_string(),
        );
        let guard_c = crate::rank_group::BatchPrepCache::try_claim_dp_ep_shard_owned(&world, key_c)
            .expect("claim C");
        drop(guard_c); // Drops to Uncached so blocking consume falls back inline immediately.
        let (conn_c, _client_c) = crate::serve::tests::pair();
        deferred.push_back(DeferredDpEpJoin {
            payload: DeferredDpEpPayload::PrepInFlight {
                row: BatchRow {
                    stream: conn_c.stream,
                    method: "POST".into(),
                    path: path.into(),
                    body: body_a_bytes,
                    headers: hdr_c.into(),
                    enqueued_at: std::time::Instant::now(),
                },
                since: std::time::Instant::now() - std::time::Duration::from_secs(2),
            },
            _permit: None,
        });
        let admitted_4 = serving.admit_deferred_dp_ep_joins_with_fleet(
            &mut deferred,
            &mut lives,
            &mut barriers,
            true,
        );
        assert_eq!(
            admitted_4, 1,
            "expired PrepInFlight must fall back and admit"
        );
        assert!(deferred.is_empty());
    }

    #[test]
    fn vram_tier_busy_mid_wave_join_defers_in_fifo_order_promotes_when_headroom_returns_and_never_deadlocks(
    ) {
        exercise_busy_join_promotion(false);
    }

    #[test]
    fn vram_tier_busy_join_retires_ready_promotion_during_decode_before_admission() {
        exercise_busy_join_promotion(true);
    }

    fn exercise_busy_join_promotion(during_decode: bool) {
        use crate::session::vmm_controller::{VmmTierRuntime, VmmTierRuntimeConfig};
        use crate::session::vmm_migrate::tests::MockVmmBackend;
        use crate::session::vmm_tier::VmmPlaneDescriptor;
        use ember_core::{KvHygiene, PageAllocPolicy, PagePool, PageTier};
        use std::cell::RefCell;
        use std::rc::Rc;

        let world = super::super::dp_ep_audit_tests::dp4_world();
        let cfg = crate::serve::sim4::sim::SimConfig {
            max_batch: 8,
            mtp: true,
            ..Default::default()
        };
        let mut serving = crate::serve::sim4::sim::sim_serving(&cfg, 0, &world);
        serving.prefix_cache = true;
        serving.session_cache = true;
        serving.page_tokens = 16;
        serving.stream = 0xBEEF;
        serving.slot_lo = 10;
        serving.slot_hi = 30;
        serving.snapshot_row_lo = 10;
        serving.next_slot = 10;
        serving.overflow = None;

        // Two-tier pool: 20 GDDR7 VRAM pages (`urgent_free_floor = 1` at 97.5%)
        // + 32 Host-NUMA VMM L2 pages.
        let vram_pages = 20u64;
        let host_pages = 32u64;
        let pool = PagePool::with_tiers(
            vram_pages as usize,
            host_pages as usize,
            KvHygiene::Off,
            PageAllocPolicy::Buddy,
        );
        let planes = vec![VmmPlaneDescriptor {
            name: "kv_pages".to_owned(),
            va: 0x10_0000_0000,
            page_bytes: 4096,
            total_pages: vram_pages + host_pages,
            pinned_in_vram: false,
            vmm_vram_bytes: 0,
            vmm_host_chunk_bytes: 0,
        }];
        let runtime = VmmTierRuntime::new_mock(
            planes.clone(),
            vram_pages,
            host_pages,
            0xC0DE,
            Some(&pool),
            VmmTierRuntimeConfig::default(),
        )
        .expect("mock vmm runtime");
        let backend = Rc::new(RefCell::new(MockVmmBackend::new(&planes)));
        serving.kv_pool = Some(pool.clone());
        if let Some(boot) = serving.prefix_boot.as_mut() {
            boot.capacity_pages = Some(vram_pages + host_pages);
        }
        serving.s.test_vmm_runtime = Some(runtime);
        serving.s.test_vmm_backend = Some(backend.clone());

        let mk_join = |serving: &mut Serving, text: &str| {
            let body = serde_json::json!({
                "messages": [{"role": "user", "content": text}],
                "max_tokens": 4,
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.0,
            });
            let (conn, client) = crate::serve::tests::pair();
            let row = BatchRow {
                stream: conn.stream,
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                body: serde_json::to_vec(&body).unwrap(),
                headers: String::new(),
                enqueued_at: std::time::Instant::now(),
            };
            let PreparedJoinOutcome::Prepared(join) = serving.prepare_dp_ep_join(row, true) else {
                panic!("expected prepared join");
            };
            let ids = join.lane.input.ids.clone();
            (
                DeferredDpEpJoin {
                    payload: DeferredDpEpPayload::Prepared {
                        join,
                        head_key: None,
                    },
                    _permit: None,
                },
                ids,
                client,
            )
        };

        // Admit Live Lane 0 in GDDR7 VRAM, then pin active VRAM down to 1 free
        // page (`vram_free = 1 == urgent_free_floor`) so no additional join can
        // fit in GDDR7 without breaching the active decode-growth cushion.
        let mut lives = Vec::new();
        let (live_item, _, _live_client) = mk_join(&mut serving, "active live request zero");
        let DeferredDpEpPayload::Prepared {
            join: live_prep, ..
        } = live_item.payload
        else {
            unreachable!();
        };
        let Ok(PreparedBatchAdmission::Lane(mut live_lane)) =
            serving.admit_prepared_dp_ep_join(live_prep, 0, &mut lives, true, false)
        else {
            panic!("expected initial live lane to admit");
        };
        live_lane.slot = 0;
        lives.push(live_lane);
        let active_vram_hold = pool
            .lease_in_tier(
                PageTier::Vram,
                pool.tier_stats().vram_free.saturating_sub(1),
            )
            .expect("pin active VRAM to urgent floor");
        assert_eq!(pool.tier_stats().vram_free, 1);

        // Prepare J0 (will hit a 2-page HostVmm cached prefix and need ~2-3
        // suffix pages, well within the 20-page GDDR7 tier once active lanes
        // finish) and J1 (small cold miss).
        let j0_text = "Returning agentic prefix demoted to host VMM with suffix";
        let (j0, j0_ids, mut j0_client) = mk_join(&mut serving, j0_text);
        let (j1, j1_ids, mut j1_client) = mk_join(&mut serving, "cold miss waiting");
        assert!(
            j0_ids.len() > 32 && j0_ids.len() < 160,
            "J0 prompt ({}) must span > 2 pages (32 tokens) and fit inside 20 VRAM pages",
            j0_ids.len()
        );

        // Seed J0's 2-page (32-token) cached prefix directly in HostVmm (L2).
        let boot = serving.prefix_boot.as_ref().unwrap().clone();
        let j0_prefix_span = 32usize;
        let j0_key = store_key_with_salt(
            &boot,
            &j0_ids[..j0_prefix_span],
            false,
            &serving.render,
            j0_prefix_span,
            None,
        )
        .expect("j0 prefix key");
        let j0_host_lease = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
        let j0_host_pages: Vec<i32> = j0_host_lease.pages().iter().map(|&p| p as i32).collect();
        let j0_chain = crate::session_cache::BlockChain::new(
            serving.page_tokens,
            j0_key.domain_digest(),
            &j0_ids[..j0_prefix_span],
        );
        serving.cached.push_back(CachedPrefix {
            key: j0_key,
            slot: 25,
            page_base: j0_host_pages[0] as i64,
            pages: j0_host_pages,
            lease: Some(j0_host_lease),
            stored_pages: 2,
            page_count: 2,
            snapshot_pages: 0..0,
            in_use: false,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: None,
            writer: None,
            seq: 1,
            arm: StateArm::Speculative,
            link: None,
            last_used: 1,
            last_active_ms: 1,
            chain: Some(Arc::new(j0_chain)),
        });

        let session_hits_before = serving.metrics.session_admission_hits;
        let session_misses_before = serving.metrics.session_admission_misses;
        let copies_before = backend.borrow().copy_calls;

        // 1. Direct `admit_prepared_dp_ep_join` on J0 while active VRAM is full
        //    must return `Wait(VramTierBusy)` with zero H2D copies, zero pin
        //    mutation, and zero metric double-counting.
        let DeferredDpEpPayload::Prepared { join: j0_prep, .. } = j0.payload else {
            unreachable!();
        };
        let wait = serving
            .admit_prepared_dp_ep_join(j0_prep, 1, &mut lives, true, false)
            .expect("vram tier busy wait must not error");
        let j0_back = match wait {
            PreparedBatchAdmission::Wait { prepared, reason } => {
                assert_eq!(reason, crate::serve::admit::AdmitWaitReason::VramTierBusy);
                DeferredDpEpJoin {
                    payload: DeferredDpEpPayload::Prepared {
                        join: prepared,
                        head_key: None,
                    },
                    _permit: None,
                }
            }
            _ => panic!("expected Wait(VramTierBusy) for HostVmm hit when active VRAM is full"),
        };
        assert_eq!(backend.borrow().copy_calls, copies_before);
        assert!(!serving.cached[0].in_use && serving.cached[0].shared_readers == 0);
        assert_eq!(serving.metrics.session_admission_hits, session_hits_before);
        assert_eq!(
            serving.metrics.session_admission_misses,
            session_misses_before
        );

        // 2. Queue [J0, J1, barrier] on `admit_deferred_dp_ep_joins`: admits 0,
        //    lets the trailing barrier pass, preserves exact FIFO [J0, J1],
        //    sends zero 503s, and leaves counters untouched.
        let (barrier_conn, _barrier_client) = crate::serve::tests::pair();
        let barrier_item = DeferredDpEpJoin {
            payload: DeferredDpEpPayload::Raw(BatchRow {
                stream: barrier_conn.stream,
                method: "POST".into(),
                path: super::super::DP_EP_BARRIER_PATH.into(),
                body: Vec::new(),
                headers: String::new(),
                enqueued_at: std::time::Instant::now(),
            }),
            _permit: None,
        };
        let mut deferred = VecDeque::from([j0_back, j1, barrier_item]);
        let mut barriers = Vec::new();
        let admitted_full =
            serving.admit_deferred_dp_ep_joins(&mut deferred, &mut lives, &mut barriers);
        assert_eq!(admitted_full, 0);
        assert_eq!(
            barriers.len(),
            1,
            "trailing DP-EP barrier must not be blocked behind vram_tier_busy waits"
        );
        assert_eq!(deferred.len(), 2);
        let queued_ids: Vec<Arc<Vec<u32>>> = deferred
            .iter()
            .map(|item| match &item.payload {
                DeferredDpEpPayload::Prepared { join, .. } => join.lane.input.ids.clone(),
                DeferredDpEpPayload::Raw(_) | DeferredDpEpPayload::PrepInFlight { .. } => {
                    panic!("expected prepared joins in FIFO order")
                }
            })
            .collect();
        assert_eq!(queued_ids, vec![j0_ids.clone(), j1_ids.clone()]);
        assert_eq!(serving.metrics.session_admission_hits, session_hits_before);
        assert_eq!(
            serving.metrics.session_admission_misses,
            session_misses_before
        );

        // 2b. VramBusyGate suppresses redundant per-step lookup/VMM probes
        //     while VRAM, live lanes, `self.cached`, and the queue head stay
        //     unchanged, while still draining any newly arrived DP-EP barriers!
        assert!(
            serving.vram_busy_gate.is_some(),
            "VramTierBusy defer must arm Serving::vram_busy_gate"
        );
        let builds_after_busy = serving.metrics.session_index_builds;
        for _ in 0..3 {
            let re_admitted =
                serving.admit_deferred_dp_ep_joins(&mut deferred, &mut lives, &mut barriers);
            assert_eq!(re_admitted, 0);
        }
        assert_eq!(
            serving.metrics.session_index_builds, builds_after_busy,
            "unchanged VramBusyGate must skip resident_prefix_lookup and VMM probes in O(1)"
        );
        let (barrier_conn2, _barrier_client2) = crate::serve::tests::pair();
        deferred.push_back(DeferredDpEpJoin {
            payload: DeferredDpEpPayload::Raw(BatchRow {
                stream: barrier_conn2.stream,
                method: "POST".into(),
                path: super::super::DP_EP_BARRIER_PATH.into(),
                body: Vec::new(),
                headers: String::new(),
                enqueued_at: std::time::Instant::now(),
            }),
            _permit: None,
        });
        let admitted_with_barrier =
            serving.admit_deferred_dp_ep_joins(&mut deferred, &mut lives, &mut barriers);
        assert_eq!(admitted_with_barrier, 0);
        assert_eq!(
            barriers.len(),
            2,
            "trailing DP-EP barrier must still drain while VramBusyGate is active"
        );
        assert_eq!(
            serving.metrics.session_index_builds, builds_after_busy,
            "draining a barrier while VramBusyGate is active must not re-probe blocked joins"
        );
        assert_eq!(deferred.len(), 2);

        for client in [&mut j0_client, &mut j1_client] {
            client.set_nonblocking(true).unwrap();
            let mut probe = [0u8; 64];
            assert!(
                matches!(
                    std::io::Read::read(client, &mut probe),
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock
                ),
                "deferred joins must not receive a 503 while live lanes exist"
            );
        }

        // 3. Free active VRAM headroom -> Wave 1 opens VramBusyGate and kicks off
        //    J0's 2-page HostVmm -> VRAM promotion asynchronously on `copy_stream`
        //    with ZERO `cuStreamWaitEvent` and ZERO blocking `cuEventSynchronize`,
        //    deferring one wave while `VramBusyGate` tracks `unsettled_promoted_slots == 1`.
        backend.borrow_mut().auto_ready_events = false;
        drop(active_vram_hold);
        let admitted_wave1 =
            serving.admit_deferred_dp_ep_joins(&mut deferred, &mut lives, &mut barriers);
        assert_eq!(
            admitted_wave1, 0,
            "mid-wave async H2D promotion must defer one wave instead of stalling compute_stream"
        );
        assert_eq!(deferred.len(), 2);
        assert_eq!(
            serving.vmm_unsettled_promoted_slot_count(),
            1,
            "J0's promoted slot must be tracked as unsettled while copy_stream runs"
        );
        assert!(
            backend.borrow().copy_calls > copies_before,
            "J0's HostVmm prefix must have been promoted asynchronously via VmmCopyBackend"
        );
        assert!(
            backend.borrow().waited_events.is_empty(),
            "wave-overlapped async H2D promotion must emit ZERO cuStreamWaitEvent calls"
        );
        assert!(
            backend.borrow().synced_events.is_empty(),
            "wave-overlapped async H2D promotion must emit ZERO blocking cuEventSynchronize calls"
        );
        assert_eq!(
            serving.vram_busy_gate.map(|g| g.unsettled_promoted_slots),
            Some(1),
            "VramBusyGate must capture unsettled_promoted_slots == 1"
        );

        // 3b. While J0's copy event is still in flight, pre-admit polling leaves
        //     `unsettled_promoted_slots == 1` and `VramBusyGate` stays closed in O(1).
        let builds_while_promoting = serving.metrics.session_index_builds;
        if during_decode {
            serving.deterministic = false;
            assert!(!serving.enqueue_host_return_shadow(1));
            assert_eq!(serving.vmm_unsettled_promoted_slot_count(), 1);
        }
        serving.adopt_deferred_host_rows_pre_admit();
        assert_eq!(serving.vmm_unsettled_promoted_slot_count(), 1);
        assert_eq!(
            serving.admit_deferred_dp_ep_joins(&mut deferred, &mut lives, &mut barriers),
            0
        );
        assert_eq!(
            serving.metrics.session_index_builds, builds_while_promoting,
            "VramBusyGate must stay closed while J0's async H2D promotion is unsettled"
        );

        // 3c. A ready event can retire during decode or at the pre-admit
        // fallback. Both paths must open the gate without waiting on CUDA.
        {
            let mut b = backend.borrow_mut();
            let recorded: Vec<u64> = b.recorded_events.iter().map(|&(ev, _)| ev).collect();
            b.ready_events.extend(recorded);
            b.auto_ready_events = true;
        }
        if during_decode {
            assert!(!serving.enqueue_host_return_shadow_phase(2, 0));
            serving.host_tier.force_peer_drained_for_test = true;
            assert!(!serving.enqueue_host_return_shadow(2));
            serving.host_tier.force_peer_drained_for_test = false;
            assert_eq!(serving.vmm_unsettled_promoted_slot_count(), 1);
            assert!(!serving.enqueue_host_return_shadow(2));
            assert_eq!(serving.vmm_unsettled_promoted_slot_count(), 0);
            assert_eq!(deferred.len(), 2);
            assert_eq!(lives.len(), 1);
        }
        serving.adopt_deferred_host_rows_pre_admit();
        assert_eq!(serving.vmm_unsettled_promoted_slot_count(), 0);
        let admitted_after_free =
            serving.admit_deferred_dp_ep_joins(&mut deferred, &mut lives, &mut barriers);
        assert_eq!(admitted_after_free, 2);
        assert!(deferred.is_empty());
        assert_eq!(lives.len(), 3);
        assert_eq!(lives[1].ids, j0_ids);
        assert_eq!(lives[1].resume.prefix_len, j0_prefix_span);
        assert!(
            lives[1].pages.iter().all(|&p| p < vram_pages as i32),
            "promoted hit J0 must execute 100% in GDDR7 VRAM, got pages {:?}",
            lives[1].pages
        );
        assert_eq!(lives[2].ids, j1_ids);
        assert!(
            lives[2].pages.iter().all(|&p| p < vram_pages as i32),
            "admitted miss J1 must execute 100% in GDDR7 VRAM, got pages {:?}",
            lives[2].pages
        );
        assert!(
            backend.borrow().waited_events.is_empty(),
            "settled wave-overlapped admission must emit ZERO cuStreamWaitEvent calls"
        );
        assert!(
            backend.borrow().synced_events.is_empty(),
            "settled wave-overlapped admission must emit ZERO blocking cuEventSynchronize calls"
        );

        // 4. Deadlock-freedom check: with `lives.is_empty()` and 0 free VRAM
        //    (e.g. a lone prompt exceeding VRAM or all VRAM otherwise held),
        //    admission MUST NOT defer — it admits unconditionally via HostVmm!
        lives.clear();
        let _exhaust_vram = pool
            .lease_in_tier(PageTier::Vram, pool.tier_stats().vram_free)
            .expect("exhaust VRAM while lives is empty");
        assert_eq!(pool.tier_stats().vram_free, 0);
        let (j2, j2_ids, _j2_client) = mk_join(&mut serving, "lone request when lives is empty");
        deferred.push_back(j2);
        let admitted_empty =
            serving.admit_deferred_dp_ep_joins(&mut deferred, &mut lives, &mut barriers);
        assert_eq!(
            admitted_empty, 1,
            "lone join when lives is empty must admit unconditionally via HostVmm (zero deadlock)"
        );
        assert!(deferred.is_empty());
        assert_eq!(lives.len(), 1);
        assert_eq!(lives[0].ids, j2_ids);
        assert!(
            lives[0].pages.iter().any(|&p| p >= vram_pages as i32),
            "empty-lives fallback must lease from HostVmm when VRAM is 0"
        );
    }

    #[test]
    fn vram_busy_gate_does_not_suppress_leading_prep_in_flight_join() {
        use crate::session::vmm_controller::{VmmTierRuntime, VmmTierRuntimeConfig};
        use crate::session::vmm_migrate::tests::MockVmmBackend;
        use crate::session::vmm_tier::VmmPlaneDescriptor;
        use ember_core::{KvHygiene, PageAllocPolicy, PagePool, PageTier};
        use std::cell::RefCell;
        use std::rc::Rc;

        let world = super::super::dp_ep_audit_tests::dp4_world();
        let cfg = crate::serve::sim4::sim::SimConfig {
            max_batch: 8,
            mtp: true,
            ..Default::default()
        };
        let mut serving = crate::serve::sim4::sim::sim_serving(&cfg, 0, &world);
        crate::serve::agent_conformance::install_recipe_frontend(&mut serving);
        serving.dp_ep_pre_prep_active = true;
        serving.prefix_cache = true;
        serving.session_cache = true;
        serving.page_tokens = 16;
        serving.stream = 0xBEEF;
        serving.slot_lo = 10;
        serving.slot_hi = 30;
        serving.snapshot_row_lo = 10;
        serving.next_slot = 10;
        serving.overflow = None;

        let vram_pages = 20u64;
        let host_pages = 32u64;
        let pool = PagePool::with_tiers(
            vram_pages as usize,
            host_pages as usize,
            KvHygiene::Off,
            PageAllocPolicy::Buddy,
        );
        let planes = vec![VmmPlaneDescriptor {
            name: "kv_pages".to_owned(),
            va: 0x10_0000_0000,
            page_bytes: 4096,
            total_pages: vram_pages + host_pages,
            pinned_in_vram: false,
            vmm_vram_bytes: 0,
            vmm_host_chunk_bytes: 0,
        }];
        let runtime = VmmTierRuntime::new_mock(
            planes.clone(),
            vram_pages,
            host_pages,
            0xC0DE,
            Some(&pool),
            VmmTierRuntimeConfig::default(),
        )
        .expect("mock vmm runtime");
        let backend = Rc::new(RefCell::new(MockVmmBackend::new(&planes)));
        serving.kv_pool = Some(pool.clone());
        if let Some(boot) = serving.prefix_boot.as_mut() {
            boot.capacity_pages = Some(vram_pages + host_pages);
        }
        serving.s.test_vmm_runtime = Some(runtime);
        serving.s.test_vmm_backend = Some(backend);

        // Admit Live Lane 0 and leave 4 free VRAM pages (`urgent_free_floor = 1`):
        // a tiny 2-page join fits (`1 + 2 = 3 <= 4`), while a 6-page join hits `VramTierBusy`.
        let live_body = serde_json::json!({
            "messages": [{"role": "user", "content": "live active lane zero"}],
            "max_tokens": 4,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
        });
        let (live_conn, _live_client) = crate::serve::tests::pair();
        let live_row = BatchRow {
            stream: live_conn.stream,
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            body: serde_json::to_vec(&live_body).unwrap(),
            headers: String::new(),
            enqueued_at: std::time::Instant::now(),
        };
        let PreparedJoinOutcome::Prepared(live_prep) = serving.prepare_dp_ep_join(live_row, true)
        else {
            panic!("expected prepared live lane");
        };
        let mut lives = Vec::new();
        let PreparedBatchAdmission::Lane(live_lane) = serving
            .admit_prepared_dp_ep_join(live_prep, 0, &mut lives, true, false)
            .expect("admit live lane")
        else {
            panic!("expected live lane admission");
        };
        lives.push(live_lane);
        let hold_count = pool.tier_stats().vram_free.saturating_sub(4);
        let _active_hold = pool
            .lease_in_tier(PageTier::Vram, hold_count)
            .expect("leave 4 free VRAM pages");
        assert_eq!(pool.tier_stats().vram_free, 4);

        // Build [PrepInFlight X (tiny, fits in 4 free VRAM), Prepared A (needs >4 VRAM -> VramTierBusy)].
        let path = "/v1/chat/completions";
        let hdr_x = "X-Ember-Request-Stamp: 19.c001\r\n";
        let key_x = (
            RequestStamp::from_headers(hdr_x).witness_key().unwrap(),
            path.to_string(),
        );
        let guard_x =
            crate::rank_group::BatchPrepCache::try_claim_dp_ep_shard_owned(&world, key_x.clone())
                .expect("claim X in-flight");
        let body_x = serde_json::json!({
            "messages": [{"role": "user", "content": "tiny x"}],
            "max_tokens": 4,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
        });
        let body_x_bytes = serde_json::to_vec(&body_x).unwrap();
        let (conn_x, _client_x) = crate::serve::tests::pair();

        let big_prompt = "large request requiring more than four vram pages ".repeat(12);
        let body_a = serde_json::json!({
            "messages": [{"role": "user", "content": big_prompt}],
            "max_tokens": 4,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
        });
        let (conn_a, _client_a) = crate::serve::tests::pair();
        let row_a = BatchRow {
            stream: conn_a.stream,
            method: "POST".into(),
            path: path.into(),
            body: serde_json::to_vec(&body_a).unwrap(),
            headers: String::new(),
            enqueued_at: std::time::Instant::now(),
        };
        let PreparedJoinOutcome::Prepared(prep_a) = serving.prepare_dp_ep_join(row_a, true) else {
            panic!("expected prepared A");
        };

        let mut deferred = VecDeque::from([
            DeferredDpEpJoin {
                payload: DeferredDpEpPayload::PrepInFlight {
                    row: BatchRow {
                        stream: conn_x.stream,
                        method: "POST".into(),
                        path: path.into(),
                        body: body_x_bytes.clone(),
                        headers: hdr_x.into(),
                        enqueued_at: std::time::Instant::now(),
                    },
                    since: std::time::Instant::now(),
                },
                _permit: None,
            },
            DeferredDpEpJoin {
                payload: DeferredDpEpPayload::Prepared {
                    join: prep_a,
                    head_key: None,
                },
                _permit: None,
            },
        ]);
        let mut barriers = Vec::new();

        // 1. X stays PrepInFlight, A hits VramTierBusy behind X -> front is still PrepInFlight X,
        //    so VramBusyGate MUST NOT arm!
        let adm1 = serving.admit_deferred_dp_ep_joins(&mut deferred, &mut lives, &mut barriers);
        assert_eq!(adm1, 0);
        assert!(
            matches!(
                deferred.front().map(|j| &j.payload),
                Some(DeferredDpEpPayload::PrepInFlight { .. })
            ),
            "PrepInFlight X must stay at front"
        );
        assert!(
            serving.vram_busy_gate.is_none(),
            "VramBusyGate must NOT arm when a leading PrepInFlight join sits ahead of the VramTierBusy join"
        );

        // 2. Finish X's background prep WITHOUT changing VRAM, live lanes, or `self.cached`.
        //    Next admission call MUST immediately admit X, then arm VramBusyGate on A at front!
        drop(guard_x);
        let env = serving.batch_prep_env(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
            false,
        )));
        crate::serve::dp_ep_prep::pre_prepare_dp_ep_batch_lane(
            &env,
            &world,
            "POST",
            path,
            &body_x_bytes,
            hdr_x,
        );
        let adm2 = serving.admit_deferred_dp_ep_joins(&mut deferred, &mut lives, &mut barriers);
        assert_eq!(
            adm2, 1,
            "completed background-prep join X must admit immediately even with unchanged VRAM"
        );
        assert_eq!(deferred.len(), 1);
        assert!(
            matches!(
                deferred.front().map(|j| &j.payload),
                Some(DeferredDpEpPayload::Prepared { .. })
            ),
            "Prepared A must now sit at front"
        );
        assert!(
            serving.vram_busy_gate.is_some(),
            "once Prepared A is itself at front and returns VramTierBusy, VramBusyGate must arm"
        );
    }

    #[test]
    fn admitted_count_includes_a_host_return_pending_join() {
        let world = super::super::dp_ep_audit_tests::dp4_world();
        let cfg = crate::serve::sim4::sim::SimConfig {
            max_batch: 8,
            mtp: true,
            ..Default::default()
        };
        let mut serving = crate::serve::sim4::sim::sim_serving(&cfg, 0, &world);
        crate::serve::agent_conformance::install_recipe_frontend(&mut serving);
        let body = serde_json::json!({
            "messages": [{"role": "user", "content": "deferred host return join"}],
            "max_tokens": 4,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
        });
        let mut deferred = VecDeque::from([make_prepared_join(&mut serving, &body, None)]);
        let mut lives = Vec::new();
        let mut barriers = Vec::new();

        super::force_next_deferred_join_host_return_pending();
        let admitted = serving.admit_deferred_dp_ep_joins(&mut deferred, &mut lives, &mut barriers);
        assert_eq!(
            admitted, 1,
            "a host-return-pending lane added to lives must count as admitted"
        );
        assert_eq!(lives.len(), 1);
        assert!(
            lives[0].host_return_pending(),
            "the deferred admission must leave the lane pending host-tier restore"
        );
        assert!(deferred.is_empty());
    }

    #[test]
    fn deferred_join_admission_avoids_in_flight_async_reply_slot_and_drains_when_full() {
        let world = super::super::dp_ep_audit_tests::dp4_world();
        let cfg = crate::serve::sim4::sim::SimConfig {
            max_batch: 4,
            mtp: true,
            ..Default::default()
        };
        let mut serving = crate::serve::sim4::sim::sim_serving(&cfg, 0, &world);
        crate::serve::agent_conformance::install_recipe_frontend(&mut serving);
        let ctrl = crate::serve::reply_continue::AsyncReplyTestControl::new_deferred();
        serving
            .wave_ahead
            .reply_burst_mut()
            .set_async_reply_test(std::sync::Arc::clone(&ctrl));

        let make_pending_reply_on_slot = |serving: &mut Serving, slot: i64| {
            let (conn, _client) = crate::serve::tests::pair();
            let mut finished = crate::serve::tests::test_live(conn);
            finished.slot = slot;
            finished.state_slot = serving.live_state_slot(slot);
            finished.done = true;
            let ev = ctrl.record_event();
            serving.wave_ahead.reply_burst_mut().mark_unsynced();
            serving
                .wave_ahead
                .reply_burst_mut()
                .install_pending_async(Box::new(
                    crate::serve::reply_continue::PendingAsyncReplyBurst::for_test_lane(
                        finished, ev,
                    ),
                ));
        };

        let body = serde_json::json!({
            "messages": [{"role": "user", "content": "avoid in-flight async reply slot"}],
            "max_tokens": 4,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
        });

        // Case 1: max_batch = 4 with slot 0 held by an in-flight async reply burst.
        // Admission must pick slot 1 without draining the burst.
        make_pending_reply_on_slot(&mut serving, 0);
        let mut deferred = VecDeque::from([make_prepared_join(&mut serving, &body, None)]);
        let mut lives = Vec::new();
        let mut barriers = Vec::new();
        let admitted = serving.admit_deferred_dp_ep_joins(&mut deferred, &mut lives, &mut barriers);
        assert_eq!(admitted, 1);
        assert_eq!(lives.len(), 1);
        assert_eq!(
            lives[0].slot, 1,
            "newly admitted lane must not reuse finishing lane's slot 0 while async reply is in flight"
        );
        assert_eq!(lives[0].state_slot, serving.live_state_slot(1));
        assert!(
            serving.has_pending_async_reply_snapshots(),
            "burst must remain asynchronous when another free slot is available"
        );

        // Case 2: max_batch = 1 with only slot 0 available and held by the in-flight
        // async reply burst. Admission must drain the burst first before reusing slot 0.
        lives.clear();
        serving.max_batch = 1;
        let mut deferred2 = VecDeque::from([make_prepared_join(&mut serving, &body, None)]);
        let admitted2 =
            serving.admit_deferred_dp_ep_joins(&mut deferred2, &mut lives, &mut barriers);
        assert_eq!(admitted2, 1);
        assert!(
            !serving.has_pending_async_reply_snapshots(),
            "burst must drain before reusing its slot when max_batch is otherwise full"
        );
        assert_eq!(lives[0].slot, 0);
        assert_eq!(lives[0].state_slot, serving.live_state_slot(0));
    }

    #[test]
    fn deferred_join_drains_matching_pending_async_reply_below_max_batch_and_hits_reply_leaf() {
        const PAGE: usize = 64;
        let world = super::super::dp_ep_audit_tests::dp4_world();
        let cfg = crate::serve::sim4::sim::SimConfig {
            max_batch: 8,
            mtp: true,
            page_tokens: PAGE,
            ..Default::default()
        };
        let mut serving = crate::serve::sim4::sim::sim_serving(&cfg, 0, &world);
        crate::serve::tests::declare_restore_graph(&mut serving);
        if !serving
            .contracts
            .model
            .graphs
            .iter()
            .any(|g| g.kind == crate::contract_stage::kind::RESUME)
        {
            serving
                .contracts
                .model
                .graphs
                .push(ember_core::GraphContract {
                    pending_token: Some("request_pending_token".to_string()),
                    name: "resume1".to_string(),
                    kind: crate::contract_stage::kind::RESUME,
                    state_rows_per_request: 1,
                    draft_cursor_lag: None,
                    inputs: Vec::new(),
                });
        }
        serving.exact_resume = true;
        serving.exact_continue = true;
        serving.mtp = true;
        serving.reply_continue = true;
        serving.page_tokens = PAGE;
        serving.slot_lo = 8;
        serving.slot_hi = 23;
        serving.next_slot = 8;
        serving.kv_pool = Some(ember_core::PagePool::new(256));
        let ctrl = crate::serve::reply_continue::AsyncReplyTestControl::new_deferred();
        serving
            .wave_ahead
            .reply_burst_mut()
            .set_async_reply_test(std::sync::Arc::clone(&ctrl));
        assert!(serving.can_defer_dp_ep_reply_snapshot());

        // Park exact turn-0 prompt parent in `serving.cached`.
        let prompt0: Vec<u32> = (10_000..10_000 + (2 * PAGE) as u32).collect();
        let reply0: Vec<u32> = (20_000..20_000 + (PAGE + 16) as u32).collect();
        let boot = serving.prefix_boot.as_ref().expect("boot").clone();
        let parent_key = boot.key(
            prompt0.clone(),
            crate::serve::prefix_render(false, &serving.render),
        );
        let whole_parent = prompt0.len() / PAGE;
        let mut parent_lease = serving
            .kv_pool
            .as_ref()
            .unwrap()
            .lease(whole_parent)
            .unwrap();
        let parent_pages: Vec<i32> = parent_lease.pages().iter().map(|&p| p as i32).collect();
        let mut released = Vec::new();
        let outcome = crate::serve::insert_checkpoint_releasing(
            &mut serving.cached,
            PAGE,
            None,
            1,
            parent_key,
            serving.slot_lo,
            None,
            0,
            parent_pages.clone(),
            Some(&mut parent_lease),
            0,
            whole_parent,
            crate::serve::StateArm::Speculative,
            crate::serve::CHECKPOINTS_PER_CONVERSATION,
            &mut serving.prefix_seq,
            &mut serving.prefix_hook,
            &mut released,
        );
        serving.clear_released_entries(released);
        assert_eq!(outcome, crate::serve::StoreOutcome::Stored);

        // Finish turn 0 on slot 0 into an in-flight `PendingAsyncReplyBurst`.
        let (conn0, _client0) = crate::serve::tests::pair();
        let (mut lane0, _, _) = crate::serve::tests::mtp_advanced_live(8, 2, 8, &[]);
        lane0.sink = crate::serve::LaneSink::new(conn0);
        lane0.slot = 0;
        lane0.state_slot = serving.live_state_slot(0);
        lane0.done = true;
        lane0.stopped = true;
        lane0.exact_end_ok = true;
        lane0.state_arm = crate::serve::StateArm::Speculative;
        lane0.eos.ignore_eos = false;
        lane0.ids = std::sync::Arc::new(prompt0.clone());
        lane0.session_boundary = prompt0.len();
        lane0.own_session_boundary = prompt0.len();
        lane0.resume.prefix_len = prompt0.len();
        lane0.resume.prefix_slot = serving.slot_lo;
        lane0.resume.snapshot_slot = -1;
        lane0.resume.generation = 1;
        let extra_pages = (prompt0.len() + reply0.len()) / PAGE - parent_pages.len() + 1;
        let tail_lease = serving
            .kv_pool
            .as_ref()
            .unwrap()
            .lease(extra_pages)
            .unwrap();
        let mut all_pages = parent_pages.clone();
        all_pages.extend(tail_lease.pages().iter().map(|&p| p as i32));
        lane0.pages = all_pages;
        lane0.pool_lease = Some(tail_lease);
        let sidecar = lane0.mtp.as_mut().expect("mtp sidecar");
        sidecar.host_stopped = false;
        sidecar.lane.generation = 1;
        sidecar.lane.last_sequence = Some(10);
        sidecar.lane.consumed = prompt0.len() + reply0.len();
        sidecar.lane.generated = reply0.len();
        sidecar.lane.end = Some(ember_core::mtp::End::Length);
        sidecar.lane.text = reply0.clone();

        let mut lives = Vec::new();
        let mut first_error = None;
        serving.settle_finished_lanes(vec![lane0], &mut lives, &mut first_error);
        assert!(serving.has_pending_async_reply_snapshots());
        assert_eq!(serving.metrics.reply_rows_stored, 0);

        let make_direct_join = |ids: Vec<u32>| {
            let (conn, _client) = crate::serve::tests::pair();
            let input = crate::serve::ChatInput {
                ids: std::sync::Arc::new(ids),
                budget: 16,
                eos: crate::serve::EosPolicy::default(),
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
                exact_end_ok: true,
                shared_head: false,
                cache_salt: None,
                prefix_requirement: crate::serve::PrefixRequirement::default(),
                images: Vec::new(),
                audio: None,
                media: Default::default(),
                streaming: false,
                include_usage: false,
                include_timings: false,
                continuous_usage_stats: false,
                test: Default::default(),
                n: 1,
            };
            DeferredDpEpJoin {
                payload: DeferredDpEpPayload::Prepared {
                    join: Box::new(PreparedBatchJoin {
                        conn,
                        lane: crate::serve::BatchLane {
                            input,
                            session: None,
                            req: std::sync::Arc::new(serde_json::json!({})),
                            reply: crate::serve::LaneReply::Chat,
                            stamp: crate::serve::RequestStamp { fixed: None },
                            precomputed_local_chain: None,
                            precomputed_dm_chain: None,
                        },
                        internal_self_test_lane: false,
                        enqueued_at: None,
                    }),
                    head_key: None,
                },
                _permit: None,
            }
        };

        // 1. Unrelated join while `max_batch = 8` has plenty of free slots must NOT
        //    force-drain the pending async reply burst (zero stall for unrelated traffic).
        let unrelated_ids: Vec<u32> = (50_000..50_000 + (2 * PAGE + 10) as u32).collect();
        let mut deferred = VecDeque::from([make_direct_join(unrelated_ids)]);
        let mut barriers = Vec::new();
        let admitted_unrelated =
            serving.admit_deferred_dp_ep_joins(&mut deferred, &mut lives, &mut barriers);
        assert_eq!(admitted_unrelated, 1);
        assert_eq!(lives[0].slot, 1);
        assert!(
            serving.has_pending_async_reply_snapshots(),
            "unrelated join below max_batch must keep async reply burst deferred"
        );

        // 2. Returning turn 1 (`prompt0 + reply0 + next_user`) arrives while
        //    6 free slots still exist (`max_batch = 8`, simulating C=128 / C=32).
        //    Admission must detect the prefix match, drain & commit turn 0's reply leaf
        //    BEFORE `resident_prefix_lookup`, reuse slot 0, and hit the full reply span!
        let mut turn1_ids = prompt0.clone();
        turn1_ids.extend_from_slice(&reply0);
        turn1_ids.extend_from_slice(&[90_001, 90_002, 90_003, 90_004]);
        let mut deferred_cont = VecDeque::from([make_direct_join(turn1_ids)]);
        let admitted_cont =
            serving.admit_deferred_dp_ep_joins(&mut deferred_cont, &mut lives, &mut barriers);
        assert_eq!(admitted_cont, 1);
        assert!(
            !serving.has_pending_async_reply_snapshots(),
            "returning continuation must drain matching pending async reply before lookup"
        );
        assert_eq!(serving.metrics.reply_rows_stored, 1);
        let turn1_lane = lives.last().expect("admitted turn 1");
        assert_eq!(
            turn1_lane.slot, 0,
            "draining the completed reply frees slot 0 for immediate reuse"
        );
        assert_eq!(
            turn1_lane.resume.prefix_len,
            prompt0.len() + reply0.len(),
            "turn 1 must hit the freshly committed reply leaf instead of re-prefilling reply tokens"
        );
    }
}
