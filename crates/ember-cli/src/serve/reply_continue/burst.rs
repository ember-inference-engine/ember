//! Stream-pipelined multi-lane reply-snapshot bursts (`publish_lane_replies_batch`).
//!
//! When `K >= 2` MTP lanes finish in the same decode step (`settle_decoded_lanes`),
//! serial finalization previously blocked lanes `1..K-1` from even delivering
//! their final HTTP/SSE response and EOF while lane `0` ran `snapshot1` +
//! `2.90 MiB overflow_copy` + `cuStreamSynchronize`, and then paid `K` serial
//! GPU-CPU stream drains back-to-back.
//!
//! With wire publication decoupled in `publication.rs` (all `K` clients receive
//! their response and EOF before the first `snapshot1` starts), this module
//! partitions the `K` eligible reply snapshots into deterministic, world-agreed
//! conflict-free sub-bursts, packs each sub-burst into the lazily allocated
//! [`crate::serve::mtp::wave_read::ReplySnapshotBurstArena`] (with cross-lane
//! read-only pinned-slab deduplication for large shared staging buffers),
//! enqueues all `M` `snapshot1` launches + `CompletionHeader` read-aheads +
//! FIFO-ordered `overflow_copy` transfers (sharing the single transfer scratch
//! row across all virtual rows in the sub-burst) onto `self.stream`, fences the
//! whole sub-burst with **one** `cuStreamSynchronize`, and validates + commits
//! every lane in exact lane order.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};
use std::sync::OnceLock;

use super::*;
use crate::session::readback::{Ahead, Site};
use ember_core::completion::StateTransferFacts;

static BURST_HASH_SEED: OnceLock<u64> = OnceLock::new();

#[inline]
fn burst_hash_seed() -> u64 {
    *BURST_HASH_SEED.get_or_init(|| {
        std::collections::hash_map::RandomState::new().hash_one(0x9e37_79b9_7f4a_7c15u64)
    })
}

/// Per-process `RandomState`-seeded SplitMix64 hasher for sub-burst conflict
/// lookup tables (`parent`, `branch_root`, and `(len, token_digest)` keys).
#[derive(Clone, Copy, Debug)]
struct SeededBurstBuildHasher(u64);

impl SeededBurstBuildHasher {
    #[inline]
    fn new(seed: u64) -> Self {
        Self(seed)
    }
}

struct SeededBurstHasher(u64);

impl BuildHasher for SeededBurstBuildHasher {
    type Hasher = SeededBurstHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        SeededBurstHasher(self.0)
    }
}

impl Hasher for SeededBurstHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let word = u64::from_le_bytes(chunk.try_into().expect("8-byte chunk"));
            h = (h.rotate_left(5) ^ word).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            h = (h.rotate_left(5) ^ tail).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.write_u64(i as u64);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

/// Pipelined dual-lane Mix64 digest over a prefix token slice.
#[inline]
fn hash_token_slice(seed: u64, tokens: &[u32]) -> u64 {
    const K0: u64 = 0x9e37_79b9_7f4a_7c15;
    const K1: u64 = 0xbf58_476d_1ce4_e5b9;
    let mut h0 = seed ^ (tokens.len() as u64).wrapping_mul(K0);
    let mut h1 = seed.rotate_left(29) ^ (tokens.len() as u64).wrapping_mul(K1);
    let mut chunks = tokens.chunks_exact(4);
    for chunk in &mut chunks {
        let w0 = u64::from(chunk[0]) | (u64::from(chunk[1]) << 32);
        let w1 = u64::from(chunk[2]) | (u64::from(chunk[3]) << 32);
        h0 = (h0.rotate_left(5) ^ w0).wrapping_mul(K0);
        h1 = (h1.rotate_left(7) ^ w1).wrapping_mul(K1);
    }
    for &tok in chunks.remainder() {
        h0 = (h0.rotate_left(5) ^ u64::from(tok)).wrapping_mul(K0);
    }
    let mut x = h0 ^ h1.rotate_left(17);
    x = (x ^ (x >> 30)).wrapping_mul(K1);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// `O(1)`-amortized sub-burst conflict detector replacing the `O(K^2 * L)`
/// linear `sub_burst.iter().any(...)` scan in [`Serving::publish_lane_replies_batch`].
///
/// Tracks queued `parent`, `branch_root`, and `(tokens.len(), token_digest)`
/// keys across the active sub-burst, deferring the first item's token hash so
/// single-lane sub-bursts pay zero token-hashing work and verifying exact token
/// slice equality on every digest match (eliminating false positives and false
/// negatives even under hash collisions).
struct SubBurstConflictTracker {
    seed: u64,
    parents: HashSet<i64, SeededBurstBuildHasher>,
    branch_roots: HashSet<i64, SeededBurstBuildHasher>,
    token_index: HashMap<(usize, u64), usize, SeededBurstBuildHasher>,
    token_overflow: Vec<(usize, u64, usize)>,
    first_token_pending: bool,
}

impl SubBurstConflictTracker {
    fn with_capacity(capacity: usize) -> Self {
        let seed = burst_hash_seed();
        let hasher = SeededBurstBuildHasher::new(seed);
        Self {
            seed,
            parents: HashSet::with_capacity_and_hasher(capacity, hasher),
            branch_roots: HashSet::with_capacity_and_hasher(capacity, hasher),
            token_index: HashMap::with_capacity_and_hasher(capacity, hasher),
            token_overflow: Vec::new(),
            first_token_pending: false,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.parents.clear();
        self.branch_roots.clear();
        self.token_index.clear();
        self.token_overflow.clear();
        self.first_token_pending = false;
    }

    #[inline]
    fn insert_token_entry(&mut self, len: usize, digest: u64, idx: usize) {
        match self.token_index.entry((len, digest)) {
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(idx);
            }
            std::collections::hash_map::Entry::Occupied(_) => {
                self.token_overflow.push((len, digest, idx));
            }
        }
    }

    /// Returns `(conflicts, computed_token_digest)` against all currently queued
    /// sub-burst items (`queued_len`), matching
    /// `sub_burst.iter().any(|q| q.parent == parent || q.tokens == tokens || (branch_root.is_some() && q.branch_root == branch_root))`
    /// identically.
    #[inline]
    fn conflicts_with<'a>(
        &mut self,
        queued_len: usize,
        parent: i64,
        branch_root: Option<i64>,
        tokens: &[u32],
        tokens_at: impl Fn(usize) -> &'a [u32],
    ) -> (bool, Option<u64>) {
        self.conflicts_with_hasher(
            queued_len,
            parent,
            branch_root,
            tokens,
            tokens_at,
            hash_token_slice,
        )
    }

    #[inline]
    fn conflicts_with_hasher<'a>(
        &mut self,
        queued_len: usize,
        parent: i64,
        branch_root: Option<i64>,
        tokens: &[u32],
        tokens_at: impl Fn(usize) -> &'a [u32],
        hash_fn: impl Fn(u64, &[u32]) -> u64,
    ) -> (bool, Option<u64>) {
        if queued_len == 0 {
            return (false, None);
        }
        if self.parents.contains(&parent) {
            return (true, None);
        }
        if let Some(br) = branch_root {
            if self.branch_roots.contains(&br) {
                return (true, None);
            }
        }
        if self.first_token_pending {
            let first = tokens_at(0);
            let first_digest = hash_fn(self.seed, first);
            self.insert_token_entry(first.len(), first_digest, 0);
            self.first_token_pending = false;
        }
        let digest = hash_fn(self.seed, tokens);
        let key = (tokens.len(), digest);
        if let Some(&first_idx) = self.token_index.get(&key) {
            if tokens_at(first_idx) == tokens {
                return (true, Some(digest));
            }
            for &(olen, odigest, oidx) in &self.token_overflow {
                if olen == key.0 && odigest == key.1 && tokens_at(oidx) == tokens {
                    return (true, Some(digest));
                }
            }
        }
        (false, Some(digest))
    }

    #[inline]
    fn record(
        &mut self,
        sub_burst_idx: usize,
        parent: i64,
        branch_root: Option<i64>,
        tokens: &[u32],
        cached_digest: Option<u64>,
    ) {
        self.record_with_hasher(
            sub_burst_idx,
            parent,
            branch_root,
            tokens,
            cached_digest,
            hash_token_slice,
        );
    }

    #[inline]
    fn record_with_hasher(
        &mut self,
        sub_burst_idx: usize,
        parent: i64,
        branch_root: Option<i64>,
        tokens: &[u32],
        cached_digest: Option<u64>,
        hash_fn: impl Fn(u64, &[u32]) -> u64,
    ) {
        self.parents.insert(parent);
        if let Some(br) = branch_root {
            self.branch_roots.insert(br);
        }
        if sub_burst_idx == 0 && cached_digest.is_none() {
            self.first_token_pending = true;
        } else {
            let digest = cached_digest.unwrap_or_else(|| hash_fn(self.seed, tokens));
            self.insert_token_entry(tokens.len(), digest, sub_burst_idx);
        }
    }
}

/// Epoch-validated resident page counter avoiding `O(|cached|)` full-ring
/// summations on every lane inside a reply-snapshot burst.
#[derive(Default)]
struct CachedResidentPages {
    cached: Option<(u64, u64)>,
}

impl CachedResidentPages {
    #[inline]
    fn get_or_compute(&mut self, ring: &cache::CachedRing, page_tokens: usize) -> u64 {
        let epoch = ring.epoch();
        if let Some((cached_epoch, resident)) = self.cached {
            if cached_epoch == epoch {
                return resident;
            }
        }
        let resident: u64 = ring.iter().map(|entry| entry.pages(page_tokens)).sum();
        self.cached = Some((epoch, resident));
        resident
    }
}

struct PlannedReplyItem {
    lane_idx: usize,
    consumed: usize,
    fed: usize,
    text: Vec<u32>,
    plan: ReplyPlan,
    row: i64,
    scratch: Option<i64>,
}

pub(super) struct PreparedReplySnapshot {
    pub(super) lane_idx: usize,
    pub(super) consumed: usize,
    pub(super) fed: usize,
    pub(super) text: Vec<u32>,
    pub(super) plan: ReplyPlan,
    pub(super) row: i64,
    pub(super) scratch: Option<i64>,
    pub(super) sequence: i64,
    pub(super) writes: Vec<ember_core::stage_contract::LocalStageWrite>,
    pub(super) frame_idx: usize,
    pub(super) slot: i64,
    pub(super) resume: crate::contract_stage::Resume,
    pub(super) kind: u64,
    pub(super) facts: StateTransferFacts,
    pub(super) pt_target: Option<(
        u64,
        usize,
        super::mtp::wave_upload::local_resident::PageTableDiff,
    )>,
    pub(super) extra: Option<(u64, [u8; 4])>,
    pub(super) header_span: Option<(u64, usize)>,
    pub(super) writes_range: (usize, usize),
}

enum FlushReplyTarget<'a> {
    Sync(&'a mut [Live]),
    Async(&'a mut Vec<Live>),
}

impl FlushReplyTarget<'_> {
    #[inline]
    fn is_async(&self) -> bool {
        matches!(self, Self::Async(_))
    }

    #[inline]
    fn as_slice(&self) -> &[Live] {
        match self {
            Self::Sync(s) => s,
            Self::Async(v) => v.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [Live] {
        match self {
            Self::Sync(s) => s,
            Self::Async(v) => v.as_mut_slice(),
        }
    }

    fn extract_async_lanes(&mut self, prepared: &mut [PreparedReplySnapshot]) -> Vec<Live> {
        let Self::Async(lanes_vec) = self else {
            unreachable!("extract_async_lanes requires FlushReplyTarget::Async");
        };
        let mut in_async = vec![false; lanes_vec.len()];
        for item in prepared.iter() {
            in_async[item.lane_idx] = true;
        }
        let mut old_to_new = vec![0usize; lanes_vec.len()];
        let mut async_lanes = Vec::with_capacity(prepared.len());
        let mut remaining = Vec::with_capacity(lanes_vec.len().saturating_sub(prepared.len()));
        for (old_idx, lane) in std::mem::take(*lanes_vec).into_iter().enumerate() {
            if in_async[old_idx] {
                old_to_new[old_idx] = async_lanes.len();
                async_lanes.push(lane);
            } else {
                remaining.push(lane);
            }
        }
        **lanes_vec = remaining;
        for item in prepared.iter_mut() {
            item.lane_idx = old_to_new[item.lane_idx];
        }
        async_lanes
    }
}

/// Direct compiled staging output for a single reply `snapshot*` launch
/// produced without ladder-fitting or `Frame`/`Report` allocations.
pub(super) struct StagedReplySnapshot {
    pub(super) writes: Vec<ember_core::stage_contract::LocalStageWrite>,
    pub(super) frame_idx: usize,
    pub(super) kind: u64,
    pub(super) facts: StateTransferFacts,
}

/// Abstract stream and cache-planning operations for multi-lane reply-snapshot
/// bursts, used by unit tests to verify `K -> 1` sync collapse, deterministic
/// conflict splitting (duplicate parent, branch root, page capacity, no free
/// row), single-scratch FIFO sharing, and decoupled client-EOF ordering.
#[cfg(test)]
pub(crate) trait ReplySnapshotBurstOps {
    fn plan_lane(
        &mut self,
        lane_idx: usize,
    ) -> std::result::Result<(i64, u64, Option<i64>, u64, bool), &'static str>;
    fn capacity_remaining(&self) -> Option<u64>;
    fn allocate_row(&mut self, parent: i64) -> Option<i64>;
    fn take_scratch(&mut self) -> Option<i64>;
    fn release_scratch(&mut self, scratch: i64);
    fn enqueue_snapshot_and_copy(&mut self, lane_idx: usize, row: i64, scratch: Option<i64>);
    fn sync_stream(&mut self);
    fn commit_lane(&mut self, lane_idx: usize, row: i64, parent: i64, key_hash: u64);
    fn skip_lane(&mut self, lane_idx: usize, reason: &'static str);
}

#[cfg(test)]
struct SimPlannedReply {
    lane_idx: usize,
    parent: i64,
    key_hash: u64,
    branch_root: Option<i64>,
    row: i64,
    scratch: Option<i64>,
}

/// Pure deterministic sub-burst planner mirroring `publish_lane_replies_batch`
/// for unit testing of sub-burst boundaries and `K -> 1` stream sync accounting.
#[cfg(test)]
pub(crate) fn run_reply_snapshot_burst_plan<O: ReplySnapshotBurstOps>(
    ops: &mut O,
    lane_count: usize,
) -> (usize, usize) {
    let mut sub_burst: Vec<SimPlannedReply> = Vec::new();
    let mut shared_scratch: Option<i64> = None;
    let mut queued_owned: u64 = 0;
    let mut syncs = 0usize;
    let mut committed = 0usize;

    let flush = |ops: &mut O,
                 sub_burst: &mut Vec<SimPlannedReply>,
                 shared_scratch: &mut Option<i64>,
                 syncs: &mut usize,
                 committed: &mut usize| {
        if sub_burst.is_empty() {
            return;
        }
        for item in sub_burst.iter() {
            ops.enqueue_snapshot_and_copy(item.lane_idx, item.row, item.scratch);
        }
        ops.sync_stream();
        *syncs += 1;
        if let Some(scratch) = shared_scratch.take() {
            ops.release_scratch(scratch);
        }
        for item in sub_burst.drain(..) {
            ops.commit_lane(item.lane_idx, item.row, item.parent, item.key_hash);
            *committed += 1;
        }
    };

    for lane_idx in 0..lane_count {
        loop {
            let (parent, key_hash, branch_root, owned_pages, is_virtual) =
                match ops.plan_lane(lane_idx) {
                    Ok(v) => v,
                    Err(reason) => {
                        ops.skip_lane(lane_idx, reason);
                        break;
                    }
                };
            let cap_exceeded = ops
                .capacity_remaining()
                .is_some_and(|rem| queued_owned.saturating_add(owned_pages) > rem);
            let conflict = !sub_burst.is_empty()
                && (cap_exceeded
                    || sub_burst.iter().any(|q| {
                        q.parent == parent
                            || q.key_hash == key_hash
                            || (branch_root.is_some() && q.branch_root == branch_root)
                    }));
            if conflict {
                flush(
                    ops,
                    &mut sub_burst,
                    &mut shared_scratch,
                    &mut syncs,
                    &mut committed,
                );
                queued_owned = 0;
                continue;
            }
            let Some(row) = ops.allocate_row(parent) else {
                if !sub_burst.is_empty() {
                    flush(
                        ops,
                        &mut sub_burst,
                        &mut shared_scratch,
                        &mut syncs,
                        &mut committed,
                    );
                    queued_owned = 0;
                    continue;
                }
                ops.skip_lane(lane_idx, "no_free_row");
                break;
            };
            let scratch = if is_virtual {
                if let Some(s) = shared_scratch {
                    Some(s)
                } else if let Some(s) = ops.take_scratch() {
                    shared_scratch = Some(s);
                    Some(s)
                } else {
                    ops.skip_lane(lane_idx, "no_scratch");
                    break;
                }
            } else {
                None
            };
            queued_owned = queued_owned.saturating_add(owned_pages);
            sub_burst.push(SimPlannedReply {
                lane_idx,
                parent,
                key_hash,
                branch_root,
                row,
                scratch,
            });
            break;
        }
    }
    flush(
        ops,
        &mut sub_burst,
        &mut shared_scratch,
        &mut syncs,
        &mut committed,
    );
    (syncs, committed)
}

impl Serving {
    /// Persist decode-end reply snapshots for a batch of finished MTP lanes
    /// whose client responses and EOFs have already been flushed.
    ///
    /// Falls back to serial `keep_lane_reply` when `lanes.len() < 2`, under
    /// `--deterministic`, CPU replay, `EMBER_STATE_WRITE`, shutdown, or an
    /// unsynced burst arena (`#563`). Otherwise groups conflict-free lanes into
    /// deterministic world-agreed sub-bursts behind one `cuStreamSynchronize`
    /// per sub-burst.
    pub(crate) fn publish_lane_replies_batch(&mut self, lanes: &mut [Live]) {
        self.drain_pending_async_reply_if_needed();
        if !self.reply_continue_allowed() || lanes.is_empty() {
            return;
        }
        let started = std::time::Instant::now();
        if lanes.len() < 2
            || self.deterministic
            || self.s.session.is_none()
            || super::state_write_enabled()
            || super::shutdown::requested()
            || self.wave_ahead.reply_burst_unsynced()
        {
            for lane in lanes.iter_mut() {
                if lane.mtp.is_none() {
                    continue;
                }
                self.turn_clock += 1;
                self.keep_lane_reply(lane);
            }
            self.metrics.reply_snapshot_us = self
                .metrics
                .reply_snapshot_us
                .saturating_add(started.elapsed().as_micros() as u64);
            return;
        }

        let (mut sub_burst, mut shared_scratch) =
            self.plan_and_flush_intermediate_reply_sub_bursts(lanes);
        if !sub_burst.is_empty() {
            self.flush_reply_snapshot_sub_burst(
                FlushReplyTarget::Sync(lanes),
                &mut sub_burst,
                &mut shared_scratch,
            );
        }
        if let Some(scratch) = shared_scratch.take() {
            self.overflow_release_scratch(scratch);
        }
        self.metrics.reply_snapshot_us = self
            .metrics
            .reply_snapshot_us
            .saturating_add(started.elapsed().as_micros() as u64);
    }

    /// DP-EP asynchronous variant of [`Self::publish_lane_replies_batch`]:
    /// supports both `M == 1` and `M >= 2` finished lanes, flushes any
    /// intermediate conflict sub-bursts synchronously, and submits the final
    /// conflict-free sub-burst onto `self.stream` fenced by a `CUevent` with
    /// zero blocking `cuStreamSynchronize`. Participating lanes are moved out
    /// of `lanes` into [`PendingAsyncReplyBurst`] until the event signals.
    pub(crate) fn publish_lane_replies_batch_async(&mut self, lanes: &mut Vec<Live>) {
        self.drain_pending_async_reply_if_needed();
        if !self.reply_continue_allowed() || lanes.is_empty() {
            return;
        }
        if !self.can_defer_dp_ep_reply_snapshot() {
            self.publish_lane_replies_batch(lanes.as_mut_slice());
            return;
        }
        let started = std::time::Instant::now();
        let (mut sub_burst, mut shared_scratch) =
            self.plan_and_flush_intermediate_reply_sub_bursts(lanes.as_mut_slice());
        if !sub_burst.is_empty() {
            self.flush_reply_snapshot_sub_burst(
                FlushReplyTarget::Async(lanes),
                &mut sub_burst,
                &mut shared_scratch,
            );
        }
        if let Some(scratch) = shared_scratch.take() {
            self.overflow_release_scratch(scratch);
        }
        self.metrics.reply_snapshot_us = self
            .metrics
            .reply_snapshot_us
            .saturating_add(started.elapsed().as_micros() as u64);
    }

    fn plan_and_flush_intermediate_reply_sub_bursts(
        &mut self,
        lanes: &mut [Live],
    ) -> (Vec<PlannedReplyItem>, Option<i64>) {
        let mut sub_burst: Vec<PlannedReplyItem> = Vec::new();
        let mut conflicts: Option<SubBurstConflictTracker> = None;
        let mut resident_pages = CachedResidentPages::default();
        let mut shared_scratch: Option<i64> = None;
        let mut queued_owned_pages: u64 = 0;

        for lane_idx in 0..lanes.len() {
            if lanes[lane_idx].mtp.is_none() {
                continue;
            }
            // One finished speculative turn: matches `publish_lane_reply`'s
            // age-clock increment once per lane in exact lane order.
            self.turn_clock += 1;

            let (consumed, parent_span) = match self.reply_endpoint(&lanes[lane_idx]) {
                Ok(endpoint) => endpoint,
                Err(reason) => {
                    self.reply_skip_endpoint(lanes[lane_idx].slot, reason);
                    continue;
                }
            };
            if !self.deterministic && !self.reply_continue_gate.should_store() {
                self.reply_skip_quiet("unused_backoff");
                continue;
            }

            while lanes[lane_idx].mtp.is_some() {
                let page_tokens = self.page_tokens.max(1);
                let (fed, plan) = {
                    let lane = &lanes[lane_idx];
                    let sidecar = lane.mtp.as_ref().expect("checked mtp.is_some()");
                    let fed = match reply_row_span(
                        consumed,
                        lane.ids.len(),
                        sidecar.lane.text.len(),
                        page_tokens,
                    ) {
                        Ok(fed) => fed,
                        Err(reason) => {
                            self.reply_skip(lane.slot, reason);
                            break;
                        }
                    };
                    let turn = ReplyTurn {
                        prompt: &lane.ids,
                        reply: &sidecar.lane.text[..fed],
                        reasoning_expected: lane.reasoning_expected,
                        cache_salt: lane.cache_salt,
                        page_base: lane.resume.page_base,
                        pages: &lane.pages,
                    };
                    let plan = match self.reply_plan(&turn, parent_span) {
                        Ok(plan) => plan,
                        Err(reason) => {
                            self.reply_skip(lane.slot, reason);
                            break;
                        }
                    };
                    (fed, plan)
                };
                let branch_root = cache::chain_branch_root(&self.cached, plan.parent);
                let whole = plan.key.span() / page_tokens;
                let owned_pages = whole.saturating_sub(plan.parent_pages) as u64;
                let (conflicts_with_queued, token_digest) = if sub_burst.is_empty() {
                    (false, None)
                } else {
                    let capacity_exceeded = self
                        .prefix_boot
                        .as_ref()
                        .and_then(|boot| boot.capacity_pages)
                        .is_some_and(|cap| {
                            let resident = resident_pages.get_or_compute(&self.cached, page_tokens);
                            resident
                                .saturating_add(queued_owned_pages)
                                .saturating_add(owned_pages)
                                > cap
                        });
                    if capacity_exceeded {
                        (true, None)
                    } else {
                        conflicts.as_mut().map_or((false, None), |tracker| {
                            tracker.conflicts_with(
                                sub_burst.len(),
                                plan.parent,
                                branch_root,
                                &plan.key.prefix.tokens,
                                |i| sub_burst[i].plan.key.prefix.tokens.as_slice(),
                            )
                        })
                    }
                };
                if conflicts_with_queued {
                    self.flush_reply_snapshot_sub_burst(
                        FlushReplyTarget::Sync(lanes),
                        &mut sub_burst,
                        &mut shared_scratch,
                    );
                    if let Some(tracker) = conflicts.as_mut() {
                        tracker.clear();
                    }
                    queued_owned_pages = 0;
                    continue;
                }

                let stale = stale_reply_leaves(&self.cached, plan.parent);
                self.retire_reply_slots(&stale, "superseded");
                let Some(row) =
                    self.reply_row_with_pending(Some(plan.parent), sub_burst.len() as u64)
                else {
                    if !sub_burst.is_empty() {
                        self.flush_reply_snapshot_sub_burst(
                            FlushReplyTarget::Sync(lanes),
                            &mut sub_burst,
                            &mut shared_scratch,
                        );
                        if let Some(tracker) = conflicts.as_mut() {
                            tracker.clear();
                        }
                        queued_owned_pages = 0;
                        continue;
                    }
                    self.reply_skip(lanes[lane_idx].slot, "no_free_row");
                    break;
                };
                let scratch = if self.overflow_virtual(row) {
                    if let Some(s) = shared_scratch {
                        Some(s)
                    } else if let Some(s) = self.overflow_scratch_for_store(row) {
                        shared_scratch = Some(s);
                        Some(s)
                    } else {
                        self.reply_skip(lanes[lane_idx].slot, "no_scratch");
                        break;
                    }
                } else {
                    None
                };
                let text = lanes[lane_idx]
                    .mtp
                    .as_ref()
                    .expect("checked mtp.is_some()")
                    .lane
                    .text
                    .clone();
                self.reserved_snapshots.insert(row);
                queued_owned_pages = queued_owned_pages.saturating_add(owned_pages);
                let sub_burst_idx = sub_burst.len();
                let remaining = lanes.len() - lane_idx;
                if sub_burst_idx == 0 && sub_burst.capacity() == 0 {
                    sub_burst.reserve(remaining);
                }
                if sub_burst_idx > 0 || remaining > 1 {
                    let tracker = conflicts
                        .get_or_insert_with(|| SubBurstConflictTracker::with_capacity(remaining));
                    tracker.record(
                        sub_burst_idx,
                        plan.parent,
                        branch_root,
                        &plan.key.prefix.tokens,
                        token_digest,
                    );
                }
                sub_burst.push(PlannedReplyItem {
                    lane_idx,
                    consumed,
                    fed,
                    text,
                    plan,
                    row,
                    scratch,
                });
                break;
            }
        }
        (sub_burst, shared_scratch)
    }

    fn flush_reply_snapshot_sub_burst(
        &mut self,
        mut target: FlushReplyTarget<'_>,
        sub_burst: &mut Vec<PlannedReplyItem>,
        shared_scratch: &mut Option<i64>,
    ) {
        let items = std::mem::take(sub_burst);
        if items.is_empty() {
            return;
        }
        let defer_async = target.is_async();
        #[cfg(test)]
        if defer_async && self.s.session.is_none() {
            if let Some(ctrl) = self.wave_ahead.reply_burst().async_reply_test() {
                let mut prepared = Vec::with_capacity(items.len());
                let mut synth_headers = Vec::with_capacity(items.len());
                let forced_status = ctrl.forced_status();
                for item in items {
                    let lane = &target.as_slice()[item.lane_idx];
                    let sidecar = lane.mtp.as_ref().expect("checked mtp.is_some()");
                    let sequence = next_wave_sequence(self.submission, sidecar.lane.last_sequence);
                    self.submission = sequence;
                    let resume = crate::contract_stage::Resume {
                        prefix_len: 0,
                        prefix_slot: lane.resume.prefix_slot,
                        snapshot_slot: item.scratch.unwrap_or(item.row),
                        generation: sidecar.lane.generation,
                        page_base: lane.resume.page_base,
                    };
                    let facts = StateTransferFacts {
                        generation: resume.generation,
                        sequence,
                        consumed: item.consumed as i64,
                        generated: sidecar.lane.generated as i64,
                    };
                    if let Some(scratch) = item.scratch {
                        let _ = self.overflow_copy(RowAt::Overflow(item.row), RowAt::Pool(scratch));
                    }
                    synth_headers.push(Some(ember_core::completion::RecordHeader {
                        generation: facts.generation,
                        sequence: facts.sequence,
                        consumed: facts.consumed,
                        generated: facts.generated,
                        sampled: -1,
                        status: forced_status,
                        error: if forced_status == 3 { 72 } else { 0 },
                        reserved: 0,
                    }));
                    prepared.push(PreparedReplySnapshot {
                        lane_idx: item.lane_idx,
                        consumed: item.consumed,
                        fed: item.fed,
                        text: item.text,
                        plan: item.plan,
                        row: item.row,
                        scratch: item.scratch,
                        sequence,
                        writes: Vec::new(),
                        frame_idx: 0,
                        slot: lane.slot,
                        resume,
                        kind: crate::contract_stage::kind::SNAPSHOT,
                        facts,
                        pt_target: None,
                        extra: None,
                        header_span: None,
                        writes_range: (0, 0),
                    });
                }
                self.wave_ahead.reply_burst_mut().mark_unsynced();
                let ev = ctrl.record_event();
                let aheads: Vec<Option<Ahead>> = (0..prepared.len()).map(|_| None).collect();
                let async_lanes = target.extract_async_lanes(&mut prepared);
                let held_scratch = shared_scratch.take();
                self.install_pending_async_reply_burst(
                    async_lanes,
                    prepared,
                    aheads,
                    held_scratch,
                    ev,
                    false,
                    synth_headers,
                );
                return;
            }
        }
        if items.len() == 1 && !defer_async {
            let item = items.into_iter().next().expect("checked len == 1");
            let scratch = shared_scratch.take().or(item.scratch);
            self.settle_single_planned_reply(target.as_mut_slice(), item, scratch);
            return;
        }
        if self.wave_ahead.reply_burst_unsynced()
            || self.context_dead
            || self.abandoned_launch
            || super::shutdown::requested()
        {
            let scratch = shared_scratch.take();
            self.settle_planned_replies_serially(target.as_mut_slice(), items, scratch);
            return;
        }

        // Phase 1: Pure CPU preparation — resolve the snapshot graph &
        // executable once, stage all `M` frames in exact lane order, resolve
        // device VAs once per write, and compute total upload bytes before
        // enqueuing any GPU work.
        let graph = match crate::contract_stage::lane_snapshot_graph(&self.contracts) {
            Some(graph) => graph,
            None => {
                if let Some(scratch) = shared_scratch.take() {
                    self.overflow_release_scratch(scratch);
                }
                for item in items {
                    self.reserved_snapshots.remove(&item.row);
                    serve_err!(
                        "[  warn  ] Reply.   lane {} row {} decode-end snapshot failed: \
                         the package declares no snapshot graph",
                        target.as_slice()[item.lane_idx].slot,
                        item.row
                    );
                    self.reply_skip(target.as_slice()[item.lane_idx].slot, "launch");
                }
                return;
            }
        };
        if self.engram_full() && self.engram_consumes(&graph) {
            if let Some(scratch) = shared_scratch.take() {
                self.overflow_release_scratch(scratch);
            }
            for item in items {
                self.reserved_snapshots.remove(&item.row);
                serve_err!(
                    "[  warn  ] Reply.   lane {} row {} decode-end snapshot failed: \
                     {graph} consumes Engram rows",
                    target.as_slice()[item.lane_idx].slot,
                    item.row
                );
                self.reply_skip(target.as_slice()[item.lane_idx].slot, "launch");
            }
            return;
        }
        let exec = match self.ensure_built(&graph, false, None, None) {
            Ok(exec) => exec,
            Err(error) => {
                if let Some(scratch) = shared_scratch.take() {
                    self.overflow_release_scratch(scratch);
                }
                for item in items {
                    self.reserved_snapshots.remove(&item.row);
                    serve_err!(
                        "[  warn  ] Reply.   lane {} row {} decode-end snapshot failed: {error:#}",
                        target.as_slice()[item.lane_idx].slot,
                        item.row
                    );
                    self.reply_skip(target.as_slice()[item.lane_idx].slot, "launch");
                }
                return;
            }
        };

        let execution_rows = self
            .mtp_catalog
            .as_ref()
            .map_or(1, crate::mtp_serve::SpeculativeCatalog::execution_rows);
        let state_override = state_word_override(&self.s, &graph);
        let mut prepared: Vec<PreparedReplySnapshot> = Vec::with_capacity(items.len());
        let mut prepared_writes: Vec<(u64, usize, usize)> = Vec::with_capacity(items.len() * 16);
        let mut non_uniform_bytes = 0usize;
        let mut max_uniform_zero = 0usize;
        let mut max_uniform_ones = 0usize;
        let mut local_shadow = self.wave_resident.begin_local_state_burst();

        for item in items {
            let stage_res = (|| -> Result<PreparedReplySnapshot> {
                let lane = &target.as_slice()[item.lane_idx];
                let sidecar = lane
                    .mtp
                    .as_ref()
                    .context("the reply lane has no speculative sidecar")?;
                let resume = crate::contract_stage::Resume {
                    prefix_len: 0,
                    prefix_slot: lane.resume.prefix_slot,
                    snapshot_slot: item.scratch.unwrap_or(item.row),
                    generation: sidecar.lane.generation,
                    page_base: lane.resume.page_base,
                };
                let sequence = next_wave_sequence(self.submission, sidecar.lane.last_sequence);
                let staged = self.stage_reply_snapshot_local(
                    &graph,
                    lane,
                    resume,
                    item.consumed,
                    execution_rows,
                    sequence,
                    sidecar.lane.generated,
                )?;
                self.submission = sequence;
                let raw_pt_target = crate::session::page_table_row_target(
                    &self.s,
                    lane.slot.max(0) as usize,
                    lane.pages.as_slice(),
                )?;
                // Resolve all write VAs BEFORE mutating `local_shadow` so a
                // staging failure for this item never pollutes the burst shadow.
                let mut resolved_writes: Vec<(u64, usize, usize)> =
                    Vec::with_capacity(staged.writes.len());
                for (write_idx, w) in staged.writes.iter().enumerate() {
                    let len = w.len();
                    let va = self.s.staging.staging_va_parts(
                        w.alloc.as_deref(),
                        &w.buffer,
                        w.offset,
                        len,
                        w.addr,
                    )?;
                    if len > 0 {
                        resolved_writes.push((va, write_idx, len));
                    }
                }
                let pt_target = match raw_pt_target {
                    Some((pt_va, entries)) => {
                        let diff = local_shadow.diff_page_table_row(
                            &self.wave_resident,
                            pt_va,
                            lane.pages.as_slice(),
                            entries,
                        );
                        super::mtp::wave_upload::local_resident::PageTableUploadSlice::from_diff(
                            pt_va,
                            lane.pages.as_slice(),
                            entries,
                            diff,
                        )
                        .map(|_| (pt_va, entries, diff))
                    }
                    None => None,
                };
                let mut lane_non_uniform = pt_target
                    .and_then(|(va, entries, diff)| {
                        super::mtp::wave_upload::local_resident::PageTableUploadSlice::from_diff(
                            va,
                            lane.pages.as_slice(),
                            entries,
                            diff,
                        )
                    })
                    .map_or(0, |s| s.len());
                let mut lane_max_zero = 0usize;
                let mut lane_max_ones = 0usize;
                let writes_start = prepared_writes.len();
                for (va, write_idx, len) in resolved_writes {
                    let w = &staged.writes[write_idx];
                    if !local_shadow.filter_local_write(
                        &self.wave_resident,
                        &w.buffer,
                        va,
                        &w.payload,
                    ) {
                        continue;
                    }
                    match &w.payload {
                        ember_core::stage_contract::LocalWritePayload::Uniform {
                            byte: 0x00,
                            ..
                        } if len >= super::dp_ep_wave::local_rungs::UNIFORM_ALWAYS_DEDUP_BYTES => {
                            lane_max_zero = lane_max_zero.max(len);
                        }
                        ember_core::stage_contract::LocalWritePayload::Uniform {
                            byte: 0xFF,
                            ..
                        } if len >= super::dp_ep_wave::local_rungs::UNIFORM_ALWAYS_DEDUP_BYTES => {
                            lane_max_ones = lane_max_ones.max(len);
                        }
                        _ => {
                            lane_non_uniform = lane_non_uniform.saturating_add(len);
                        }
                    }
                    prepared_writes.push((va, write_idx, len));
                }
                let writes_end = prepared_writes.len();
                if let Some((extra_va, _)) = state_override {
                    local_shadow.invalidate_range(extra_va, 4);
                    lane_non_uniform = lane_non_uniform.saturating_add(4);
                }
                let header_span = match crate::session::record_header_span_and_mapped(
                    &self.s,
                    staged.frame_idx,
                    lane.slot,
                ) {
                    Ok((src, len, mapped)) if len > 0 && (!mapped || defer_async) => {
                        Some((src, len))
                    }
                    _ => None,
                };
                non_uniform_bytes = non_uniform_bytes.saturating_add(lane_non_uniform);
                max_uniform_zero = max_uniform_zero.max(lane_max_zero);
                max_uniform_ones = max_uniform_ones.max(lane_max_ones);
                Ok(PreparedReplySnapshot {
                    lane_idx: item.lane_idx,
                    consumed: item.consumed,
                    fed: item.fed,
                    text: item.text,
                    plan: item.plan,
                    row: item.row,
                    scratch: item.scratch,
                    sequence,
                    writes: staged.writes,
                    frame_idx: staged.frame_idx,
                    slot: lane.slot,
                    resume,
                    kind: staged.kind,
                    facts: staged.facts,
                    pt_target,
                    extra: state_override,
                    header_span,
                    writes_range: (writes_start, writes_end),
                })
            })();
            match stage_res {
                Ok(prep) => prepared.push(prep),
                Err(error) => {
                    self.reserved_snapshots.remove(&item.row);
                    serve_err!(
                        "[  warn  ] Reply.   lane {} row {} decode-end snapshot failed: {error:#}",
                        target.as_slice()[item.lane_idx].slot,
                        item.row
                    );
                    self.reply_skip(target.as_slice()[item.lane_idx].slot, "launch");
                }
            }
        }
        if prepared.is_empty() {
            if let Some(scratch) = shared_scratch.take() {
                self.overflow_release_scratch(scratch);
            }
            return;
        }

        let m = prepared.len();
        let Some(frame_overwritten) = burst_frame_overwrites(
            prepared
                .iter()
                .map(|item| (item.frame_idx, true, item.header_span.is_some())),
        ) else {
            self.finish_prepared_replies_serially(
                target.as_mut_slice(),
                prepared,
                &graph,
                exec,
                shared_scratch.take(),
            );
            return;
        };
        let arena_ready = (|| -> Result<bool> {
            let burst = self.wave_ahead.reply_burst_mut();
            if !burst.begin_upload_with_uniform(
                non_uniform_bytes,
                max_uniform_zero,
                max_uniform_ones,
                m,
            )? {
                return Ok(false);
            }
            // Pre-allocate every lane's pinned read-ahead slot before
            // submitting GPU work so no `cuMemHostAlloc` global sync fires
            // mid-burst.
            for (j, item) in prepared.iter().enumerate() {
                if let Some((_, len)) = item.header_span {
                    let want = crate::session::readback::ahead_arena_bytes(len, 0);
                    if burst.header_slots[j]
                        .as_ref()
                        .is_none_or(|buf| buf.len() < want)
                    {
                        match ember_cuda::Pinned::new(want) {
                            Ok(pinned) => burst.header_slots[j] = Some(pinned),
                            Err(_) => return Ok(false),
                        }
                    }
                }
            }
            for item in &prepared {
                let entries = &prepared_writes[item.writes_range.0..item.writes_range.1];
                let pt_slice = item.pt_target.and_then(|(va, entries_len, diff)| {
                    super::mtp::wave_upload::local_resident::PageTableUploadSlice::from_diff(
                        va,
                        target.as_slice()[item.lane_idx].pages.as_slice(),
                        entries_len,
                        diff,
                    )
                });
                burst.pack_lane_payloads_with_pt_slice(
                    pt_slice,
                    entries,
                    |write_idx| {
                        super::dp_ep_wave::local_rungs::BurstPayload::from_local_payload(
                            &item.writes[write_idx].payload,
                        )
                    },
                    item.extra,
                )?;
            }
            Ok(true)
        })();
        match arena_ready {
            Ok(true) => {}
            Ok(false) => {
                // Pinned upload/header locking unavailable: fall back cleanly
                // to serial already-staged execution before submitting any GPU work.
                let scratch = shared_scratch.take();
                self.finish_prepared_replies_serially(
                    target.as_mut_slice(),
                    prepared,
                    &graph,
                    exec,
                    scratch,
                );
                return;
            }
            Err(error) => {
                if let Some(scratch) = shared_scratch.take() {
                    self.overflow_release_scratch(scratch);
                }
                for item in prepared {
                    self.reserved_snapshots.remove(&item.row);
                    serve_err!(
                        "[  warn  ] Reply.   lane {} row {} decode-end snapshot failed: {error:#}",
                        item.slot,
                        item.row
                    );
                    self.reply_skip(item.slot, "launch");
                }
                return;
            }
        }

        // Phase 2: Enqueue all `M` H2D batches, `snapshot1` launches,
        // `CompletionHeader` D2H read-aheads, and FIFO-ordered `overflow_copy`
        // transfers onto `self.stream` back-to-back with zero intermediate syncs.
        self.wave_ahead.reply_burst_mut().mark_unsynced();
        let mut aheads: Vec<Option<Ahead>> = (0..m).map(|_| None).collect();
        let mut enqueued_any = false;
        let mut invalidated_any_spans = false;
        let mut tickets_armed = 0usize;
        let first_record = prepared.first().map(|item| (item.frame_idx, item.slot));

        let enqueue_res: Result<()> = (|| {
            for (j, item) in prepared.iter().enumerate() {
                let copies = self.wave_ahead.reply_burst().lane_copies(j);
                if !copies.is_empty() {
                    enqueued_any = true;
                    let src = self.wave_ahead.reply_burst().upload_bytes();
                    self.s
                        .cuda
                        .copy_htod_batch_async(self.stream, src, copies)
                        .with_context(|| format!("reply snapshot burst staging for {graph}"))?;
                    self.wave_resident.invalidate_spans(copies);
                    invalidated_any_spans = true;
                }
                enqueued_any = true;
                let ticket = self.launch_with_engram(exec, &graph, item.sequence, 0, 0)?;
                if ticket.is_some() {
                    tickets_armed += 1;
                }
                drop(ticket);
                if let Some((src, len)) = item.header_span {
                    aheads[j] = self.s.readback().enqueue_ahead(
                        Site::CompletionHeader,
                        self.stream,
                        &mut self.wave_ahead.reply_burst_mut().header_slots[j],
                        src,
                        len,
                    )?;
                }
                if let Some(scratch) = item.scratch {
                    self.overflow_copy(RowAt::Overflow(item.row), RowAt::Pool(scratch))?;
                }
            }
            Ok(())
        })();

        if let Err(error) = enqueue_res {
            self.wave_resident.invalidate();
            if enqueued_any && !super::shutdown::requested() {
                if self
                    .sync_stream_watched(
                        "reply snapshot burst error drain",
                        super::stall::RoundShape::prefill(first_record),
                    )
                    .is_ok()
                {
                    self.wave_ahead.reply_burst_mut().mark_synced();
                    for _ in 0..tickets_armed {
                        let _ = self.finish_engram_delivery();
                    }
                } else {
                    self.abandoned_launch = true;
                }
            } else if !enqueued_any {
                self.wave_ahead.reply_burst_mut().mark_synced();
            } else {
                self.abandoned_launch = true;
            }
            if let Some(scratch) = shared_scratch.take() {
                self.overflow_release_scratch(scratch);
            }
            for item in prepared {
                self.reserved_snapshots.remove(&item.row);
                serve_err!(
                    "[  warn  ] Reply.   lane {} row {} decode-end snapshot failed: {error:#}",
                    item.slot,
                    item.row
                );
                self.reply_skip(item.slot, "launch");
            }
            return;
        }

        // Phase 3: Under DP-EP async mode, record a completion event on
        // `self.stream` and return immediately with zero blocking
        // `cuStreamSynchronize` whenever every item captured an in-stream
        // `CompletionHeader` read-ahead and no Engram ticket needs retirement.
        if defer_async && tickets_armed == 0 && aheads.iter().all(Option::is_some) {
            let recorded = self
                .ensure_reply_snapshot_event()
                .and_then(|ev| self.s.cuda.event_record(ev, self.stream).map(|()| ev));
            if let Ok(ev) = recorded {
                // Phase 2 already ran surgical `WaveResident::invalidate_spans(copies)`
                // for every H2D write queued onto `self.stream` (clearing overlapping
                // `committed`, `uniform_caches`, `live_state_cache`, and `admission`
                // entries while preserving all untouched live lanes' resident tables
                // and `AdmissionResident`). If all lanes elided every H2D copy, still
                // run `invalidate_spans(&[])` to clear `pending_local`, bump epochs,
                // and preserve the `in_flight` fail-closed guard.
                if !invalidated_any_spans {
                    self.wave_resident.invalidate_spans(&[]);
                }
                drop(local_shadow);
                let async_lanes = target.extract_async_lanes(&mut prepared);
                let held_scratch = shared_scratch.take();
                #[cfg(test)]
                let empty_synth = Vec::new();
                self.install_pending_async_reply_burst(
                    async_lanes,
                    prepared,
                    aheads,
                    held_scratch,
                    ev,
                    true,
                    #[cfg(test)]
                    empty_synth,
                );
                return;
            }
        }

        // Synchronous Phase 3: One single `cuStreamSynchronize` drains all `M`
        // `snapshot1` launches, all `M` overflow transfers, and all `M` header D2Hs.
        let sync_res = self.sync_stream_watched(
            "reply snapshot burst",
            super::stall::RoundShape::prefill(first_record),
        );
        if let Err(error) = sync_res {
            // `#563`: `reply_burst` remains `unsynced = true` so `Drop` leaks
            // its pinned upload slab and header slots rather than freeing
            // unproven DMA memory.
            self.wave_resident.invalidate();
            self.abandoned_launch = true;
            if let Some(scratch) = shared_scratch.take() {
                self.overflow_release_scratch(scratch);
            }
            for item in prepared {
                self.reserved_snapshots.remove(&item.row);
                serve_err!(
                    "[  warn  ] Reply.   lane {} row {} decode-end snapshot failed: {error:#}",
                    item.slot,
                    item.row
                );
                self.reply_skip(item.slot, "launch");
            }
            return;
        }
        self.wave_ahead.reply_burst_mut().mark_synced();
        self.wave_resident.commit_local_state_burst(local_shadow);
        for _ in 0..tickets_armed {
            if let Err(error) = self.finish_engram_delivery() {
                if let Some(scratch) = shared_scratch.take() {
                    self.overflow_release_scratch(scratch);
                }
                for item in prepared {
                    self.reserved_snapshots.remove(&item.row);
                    serve_err!(
                        "[  warn  ] Reply.   lane {} row {} decode-end snapshot failed: {error:#}",
                        item.slot,
                        item.row
                    );
                    self.reply_skip(item.slot, "launch");
                }
                return;
            }
        }
        if let Some(scratch) = shared_scratch.take() {
            self.overflow_release_scratch(scratch);
        }

        // Phase 4: Validate every lane's `CompletionHeader` and commit its
        // reply leaf into `self.cached` in exact lane order.
        for (j, item) in prepared.into_iter().enumerate() {
            let mut slot_buf = self.wave_ahead.reply_burst_mut().header_slots[j].take();
            let had_ahead = aheads[j].is_some();
            let allow_device_recopy = !(frame_overwritten[j] && had_ahead);
            let ahead_opt = aheads[j].take().map(|ahead| (ahead, &mut slot_buf));
            let allow_recovery = std::cell::Cell::new(self.stream != 0);
            let first = crate::session::readback::read_record_header_on_stream_or_ahead(
                &self.s,
                item.frame_idx,
                item.slot,
                self.rank,
                self.stream,
                &allow_recovery,
                ahead_opt,
            );
            self.wave_ahead.reply_burst_mut().header_slots[j] = slot_buf;
            let settled = if allow_device_recopy {
                let reread = || {
                    crate::session::readback::read_record_header_on_stream_or_ahead(
                        &self.s,
                        item.frame_idx,
                        item.slot,
                        self.rank,
                        self.stream,
                        &allow_recovery,
                        None,
                    )
                };
                settle_state_transfer_row_no_retry(
                    item.kind,
                    &item.resume,
                    item.facts,
                    first,
                    reread,
                )
            } else {
                first
            };
            let row_header = match settled {
                Ok(header) => header,
                Err(error) => {
                    self.reserved_snapshots.remove(&item.row);
                    serve_err!(
                        "[  warn  ] Reply.   lane {} row {} decode-end snapshot failed: {error:#}",
                        item.slot,
                        item.row
                    );
                    self.reply_skip(item.slot, "launch");
                    continue;
                }
            };
            let refusal = if row_header.status == 3 {
                Some(format!(
                    "the package refused the transfer (status 3, error {})",
                    row_header.error
                ))
            } else {
                state_transfer_refusal(item.kind, &item.resume, &row_header, item.facts)
                    .map(|refusal| refusal.to_string())
            };
            self.commit_settled_reply_item(target.as_mut_slice(), item, refusal);
        }
    }

    fn settle_single_planned_reply(
        &mut self,
        lanes: &mut [Live],
        item: PlannedReplyItem,
        scratch: Option<i64>,
    ) {
        let verified = match self.launch_reply_snapshot(
            &lanes[item.lane_idx],
            item.row,
            scratch,
            item.consumed,
        ) {
            Ok(None) => true,
            Ok(Some(refusal)) => {
                if !self.reply_snapshot_refusal_waits_for_world() {
                    self.reserved_snapshots.remove(&item.row);
                    self.metrics.reply_rows_refused += 1;
                    serve_err!(
                        "[  warn  ] Reply.   lane {} row {} refused its decode-end \
                             snapshot at {}: {refusal} ({} refused)",
                        lanes[item.lane_idx].slot,
                        item.row,
                        item.consumed,
                        self.metrics.reply_rows_refused
                    );
                    if let Some(scratch) = scratch {
                        self.overflow_release_scratch(scratch);
                    }
                    self.reply_skip(lanes[item.lane_idx].slot, "refused");
                    return;
                }
                serve_err!(
                    "[  warn  ] Reply.   lane {} row {} decode-end snapshot at {} \
                         read refused on this rank ({refusal}); stored, the restore check decides",
                    lanes[item.lane_idx].slot,
                    item.row,
                    item.consumed
                );
                false
            }
            Err(error) => {
                self.reserved_snapshots.remove(&item.row);
                serve_err!(
                    "[  warn  ] Reply.   lane {} row {} decode-end snapshot failed: {error:#}",
                    lanes[item.lane_idx].slot,
                    item.row
                );
                if let Some(scratch) = scratch {
                    self.overflow_release_scratch(scratch);
                }
                self.reply_skip(lanes[item.lane_idx].slot, "launch");
                return;
            }
        };
        if let Some(scratch) = scratch {
            self.overflow_release_scratch(scratch);
        }
        let lane = &mut lanes[item.lane_idx];
        let turn = ReplyTurn {
            prompt: &lane.ids,
            reply: &item.text[..item.fed],
            reasoning_expected: lane.reasoning_expected,
            cache_salt: lane.cache_salt,
            page_base: lane.resume.page_base,
            pages: &lane.pages,
        };
        let stored = self.store_reply_row(item.row, &turn, item.plan, lane.pool_lease.as_mut());
        self.reserved_snapshots.remove(&item.row);
        if let Err(reason) = stored {
            self.reply_skip(lane.slot, reason);
        } else {
            self.note_session_slot(lane.session.as_deref(), lane.cache_salt, item.row);
            if verified {
                self.stamp_snapshot_writer(item.row, lane.slot, lane.resume.generation);
            }
        }
    }

    fn settle_planned_replies_serially(
        &mut self,
        lanes: &mut [Live],
        items: Vec<PlannedReplyItem>,
        mut shared_scratch: Option<i64>,
    ) {
        for item in items {
            let item_scratch = if item.scratch.is_some() {
                shared_scratch
            } else {
                None
            };
            let verified = match self.launch_reply_snapshot(
                &lanes[item.lane_idx],
                item.row,
                item_scratch,
                item.consumed,
            ) {
                Ok(None) => true,
                Ok(Some(refusal)) => {
                    if !self.reply_snapshot_refusal_waits_for_world() {
                        self.reserved_snapshots.remove(&item.row);
                        self.metrics.reply_rows_refused += 1;
                        serve_err!(
                            "[  warn  ] Reply.   lane {} row {} refused its decode-end \
                             snapshot at {}: {refusal} ({} refused)",
                            lanes[item.lane_idx].slot,
                            item.row,
                            item.consumed,
                            self.metrics.reply_rows_refused
                        );
                        self.reply_skip(lanes[item.lane_idx].slot, "refused");
                        continue;
                    }
                    serve_err!(
                        "[  warn  ] Reply.   lane {} row {} decode-end snapshot at {} \
                         read refused on this rank ({refusal}); stored, the restore check decides",
                        lanes[item.lane_idx].slot,
                        item.row,
                        item.consumed
                    );
                    false
                }
                Err(error) => {
                    self.reserved_snapshots.remove(&item.row);
                    serve_err!(
                        "[  warn  ] Reply.   lane {} row {} decode-end snapshot failed: {error:#}",
                        lanes[item.lane_idx].slot,
                        item.row
                    );
                    self.reply_skip(lanes[item.lane_idx].slot, "launch");
                    continue;
                }
            };
            let lane = &mut lanes[item.lane_idx];
            let turn = ReplyTurn {
                prompt: &lane.ids,
                reply: &item.text[..item.fed],
                reasoning_expected: lane.reasoning_expected,
                cache_salt: lane.cache_salt,
                page_base: lane.resume.page_base,
                pages: &lane.pages,
            };
            let stored = self.store_reply_row(item.row, &turn, item.plan, lane.pool_lease.as_mut());
            self.reserved_snapshots.remove(&item.row);
            if let Err(reason) = stored {
                self.reply_skip(lane.slot, reason);
            } else {
                self.note_session_slot(lane.session.as_deref(), lane.cache_salt, item.row);
                if verified {
                    self.stamp_snapshot_writer(item.row, lane.slot, lane.resume.generation);
                }
            }
        }
        if let Some(scratch) = shared_scratch.take() {
            self.overflow_release_scratch(scratch);
        }
    }

    /// Stage a single reply `snapshot*` launch directly through the cached
    /// [`ember_core::stage_contract::CompiledGraphStage::plan_local_state`],
    /// bypassing ladder fitting, `Frame`/`Report` allocations, and heap
    /// materialization of uniform payloads while matching
    /// `contract_stage::ladder_at_sequence_compiled` bit-for-bit.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stage_reply_snapshot_local(
        &mut self,
        graph: &str,
        lane: &Live,
        resume: crate::contract_stage::Resume,
        consumed: usize,
        execution_rows: u64,
        sequence: i64,
        generated: usize,
    ) -> Result<StagedReplySnapshot> {
        let backed_pages = self.backed_pages();
        if self.contracts.model.graphs.is_empty() {
            anyhow::bail!(
                "{} carries no graph contract; a package without one cannot be staged from declarations",
                self.contracts.path.display()
            );
        }
        let seq = sequence.max(1);
        let pages = crate::contract_stage::validated_page_window(
            self.contracts.model.cache.page_tokens as u32,
            lane.ids.len(),
            1,
            resume.page_base,
            backed_pages,
            &lane.pages,
        )?;
        let trace_ladder = crate::serve::trace_ladder_enabled();
        if trace_ladder {
            serve_out!(
                "[    OK    ] Pages.   prompt {} + budget 1 at {} tokens/page -> \
                 {} page(s) {}..{}",
                lane.ids.len(),
                self.contracts.model.cache.page_tokens,
                pages.len(),
                pages.first().copied().unwrap_or(-1),
                pages.last().copied().unwrap_or(-1),
            );
        }
        let image_token = self
            .contracts
            .frontend
            .image
            .and_then(|i| i.image_token_id)
            .or(self.contracts.model.frontend.image_token.map(|t| t as u32))
            .unwrap_or(ember_core::stage::IMAGE_TOKEN);
        let audio_token = self
            .contracts
            .model
            .audio
            .as_ref()
            .map_or(0, |a| a.audio_token);
        let (planned, frame_idx) = {
            #[cfg(test)]
            let load_plan = self.plan_override.as_ref().unwrap_or_else(|| &self.s.plan);
            #[cfg(not(test))]
            let load_plan = &self.s.plan;
            let (graph_idx, compiled) = self
                .wide_stage
                .graph_stage(&self.contracts, load_plan, graph)
                .with_context(|| {
                    format!(
                        "the package declares no graph named {graph}; it has {}",
                        self.contracts
                            .model
                            .graphs
                            .iter()
                            .map(|c| c.name.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                })?;
            let contract = &self.contracts.model.graphs[graph_idx];
            if contract.kind != crate::contract_stage::kind::SNAPSHOT {
                anyhow::bail!("the reply snapshot is not a state transfer");
            }
            if trace_ladder {
                serve_out!(
                    "[    OK    ] Ladder.  {:<18} kind {:<2} tokens 0..{} ({}), consumed {consumed}",
                    contract.name,
                    contract.kind,
                    lane.ids.len(),
                    lane.ids.len()
                );
            }
            let eos_ids = &self.contracts.frontend.eos_token_ids;
            let ctx = ember_core::stage_contract::StageCtx {
                lanes: &[],
                compact_request_rows: false,
                padded_submission_rows: false,
                slot: lane.slot,
                generation: resume.generation,
                seq,
                tokens: &lane.ids,
                prompt: &lane.ids,
                positions_start: 0,
                consumed: consumed as i64,
                snapshot_consumed: consumed as i64,
                pending: -1,
                pages: &pages,
                state_slot: lane.state_slot,
                execution_rows: execution_rows.max(1),
                snapshot_slot: resume.snapshot_slot,
                prefix_slot: resume.prefix_slot,
                concurrency: load_plan.concurrency.max(1),
                cache: Some(&self.contracts.model.cache),
                image: None,
                images: &[],
                feature_slot: -1,
                feature_offset: 0,
                image_token,
                audio: None,
                audio_feature_slot: -1,
                audio_feature_offset: 0,
                audio_token,
                sampling: &lane.sampling,
                max_new_tokens: 1,
                eos_ids,
                eos_count: eos_ids.len(),
                sample: false,
                grammar: None,
            };
            (
                compiled.plan_local_state(contract, load_plan, &ctx),
                compiled.completion_frame(seq),
            )
        };
        if let Some(reason) = planned.capacity_refused() {
            anyhow::bail!("{graph}: {reason}");
        }
        Ok(StagedReplySnapshot {
            writes: planned.writes,
            frame_idx,
            kind: crate::contract_stage::kind::SNAPSHOT,
            facts: StateTransferFacts {
                generation: resume.generation,
                sequence: seq,
                consumed: consumed as i64,
                generated: generated as i64,
            },
        })
    }

    fn finish_prepared_replies_serially(
        &mut self,
        lanes: &mut [Live],
        prepared: Vec<PreparedReplySnapshot>,
        graph: &str,
        exec: u64,
        mut shared_scratch: Option<i64>,
    ) {
        for item in prepared {
            let launch_res = (|| -> Result<Option<String>> {
                self.enqueue_local_stage_writes_with_page_table(
                    &item.writes,
                    Some((
                        item.slot.max(0) as usize,
                        lanes[item.lane_idx].pages.as_slice(),
                    )),
                    item.extra,
                    "reply snapshot staging",
                )?;
                let ticket = match self.launch_with_engram(exec, graph, item.sequence, 0, 0) {
                    Ok(ticket) => ticket,
                    Err(error) => {
                        self.recover_unsynced_prefill_upload("reply snapshot launch recovery");
                        return Err(error);
                    }
                };
                let _ = self.wave_ahead.enqueue_transfer_header(
                    &self.s,
                    self.stream,
                    item.frame_idx,
                    item.slot,
                );
                let shape = super::stall::RoundShape::prefill(Some((item.frame_idx, item.slot)));
                let stream_outcome = finish_reply_snapshot_stream(
                    self,
                    item.scratch.is_some(),
                    ticket.is_some(),
                    |this| {
                        let scratch = item.scratch.expect("checked item.scratch.is_some()");
                        this.overflow_copy(RowAt::Overflow(item.row), RowAt::Pool(scratch))
                    },
                    super::shutdown::requested,
                    |this| this.sync_stream_watched("reply snapshot", shape),
                    |this| {
                        this.prefill_upload.synced();
                        this.wave_resident.commit_admission_synced();
                        this.wave_ahead.transfer_header_passed(true);
                    },
                    |this| this.finish_engram_delivery(),
                );
                drop(ticket);
                match stream_outcome {
                    ReplySnapshotStreamOutcome::Ok => {}
                    ReplySnapshotStreamOutcome::ErrSynced(error) => {
                        self.wave_resident.invalidate();
                        return Err(error);
                    }
                    ReplySnapshotStreamOutcome::ErrAbandoned(error) => {
                        self.wave_resident.invalidate();
                        self.wave_ahead.leak_transfer_header_if_inflight();
                        self.abandoned_launch = true;
                        return Err(error);
                    }
                }
                let allow_recovery = std::cell::Cell::new(self.stream != 0);
                let first = crate::session::readback::read_record_header_on_stream_or_ahead(
                    &self.s,
                    item.frame_idx,
                    item.slot,
                    self.rank,
                    self.stream,
                    &allow_recovery,
                    self.wave_ahead.take_transfer_header(),
                );
                let reread = || {
                    crate::session::readback::read_record_header_on_stream_or_ahead(
                        &self.s,
                        item.frame_idx,
                        item.slot,
                        self.rank,
                        self.stream,
                        &allow_recovery,
                        None,
                    )
                };
                let row_header =
                    settle_state_transfer_row(item.kind, &item.resume, item.facts, first, reread)?;
                if row_header.status == 3 {
                    return Ok(Some(format!(
                        "the package refused the transfer (status 3, error {})",
                        row_header.error
                    )));
                }
                Ok(
                    state_transfer_refusal(item.kind, &item.resume, &row_header, item.facts)
                        .map(|refusal| refusal.to_string()),
                )
            })();
            match launch_res {
                Ok(refusal) => self.commit_settled_reply_item(lanes, item, refusal),
                Err(error) => {
                    self.reserved_snapshots.remove(&item.row);
                    serve_err!(
                        "[  warn  ] Reply.   lane {} row {} decode-end snapshot failed: {error:#}",
                        item.slot,
                        item.row
                    );
                    self.reply_skip(item.slot, "launch");
                }
            }
        }
        if let Some(scratch) = shared_scratch.take() {
            self.overflow_release_scratch(scratch);
        }
    }

    fn commit_settled_reply_item(
        &mut self,
        lanes: &mut [Live],
        item: PreparedReplySnapshot,
        refusal: Option<String>,
    ) {
        let verified = match refusal {
            None => true,
            Some(refusal) => {
                if !self.reply_snapshot_refusal_waits_for_world() {
                    self.reserved_snapshots.remove(&item.row);
                    self.metrics.reply_rows_refused += 1;
                    serve_err!(
                        "[  warn  ] Reply.   lane {} row {} refused its decode-end \
                         snapshot at {}: {refusal} ({} refused)",
                        item.slot,
                        item.row,
                        item.consumed,
                        self.metrics.reply_rows_refused
                    );
                    self.reply_skip(item.slot, "refused");
                    return;
                }
                serve_err!(
                    "[  warn  ] Reply.   lane {} row {} decode-end snapshot at {} \
                     read refused on this rank ({refusal}); stored, the restore check decides",
                    item.slot,
                    item.row,
                    item.consumed
                );
                false
            }
        };
        let lane = &mut lanes[item.lane_idx];
        let turn = ReplyTurn {
            prompt: &lane.ids,
            reply: &item.text[..item.fed],
            reasoning_expected: lane.reasoning_expected,
            cache_salt: lane.cache_salt,
            page_base: lane.resume.page_base,
            pages: &lane.pages,
        };
        let stored = self.store_reply_row(item.row, &turn, item.plan, lane.pool_lease.as_mut());
        self.reserved_snapshots.remove(&item.row);
        if let Err(reason) = stored {
            self.reply_skip(lane.slot, reason);
        } else {
            self.note_session_slot(lane.session.as_deref(), lane.cache_salt, item.row);
            if verified {
                self.stamp_snapshot_writer(item.row, lane.slot, lane.resume.generation);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, HashSet};

    struct SimLanePlan {
        parent: i64,
        key_hash: u64,
        branch_root: Option<i64>,
        owned_pages: u64,
        is_virtual: bool,
    }

    struct SimReplyDevice {
        lanes: Vec<SimLanePlan>,
        capacity_pages: Option<u64>,
        used_pages: u64,
        next_row: i64,
        max_rows: usize,
        allocated_rows: HashSet<i64>,
        scratch_held: bool,
        scratch_takes: usize,
        scratch_releases: usize,
        enqueued_events: Vec<(usize, i64, Option<i64>)>,
        sync_calls: usize,
        committed_by_parent: BTreeMap<i64, (usize, i64, u64)>,
        committed_keys: HashSet<u64>,
        skipped: Vec<(usize, &'static str)>,
    }

    impl ReplySnapshotBurstOps for SimReplyDevice {
        fn plan_lane(
            &mut self,
            lane_idx: usize,
        ) -> std::result::Result<(i64, u64, Option<i64>, u64, bool), &'static str> {
            let l = &self.lanes[lane_idx];
            if self.committed_keys.contains(&l.key_hash) {
                return Err("equal_span");
            }
            Ok((
                l.parent,
                l.key_hash,
                l.branch_root,
                l.owned_pages,
                l.is_virtual,
            ))
        }

        fn capacity_remaining(&self) -> Option<u64> {
            self.capacity_pages
                .map(|cap| cap.saturating_sub(self.used_pages))
        }

        fn allocate_row(&mut self, _parent: i64) -> Option<i64> {
            if self.allocated_rows.len() >= self.max_rows {
                return None;
            }
            let row = self.next_row;
            self.next_row += 1;
            self.allocated_rows.insert(row);
            Some(row)
        }

        fn take_scratch(&mut self) -> Option<i64> {
            if self.scratch_held {
                return None;
            }
            self.scratch_held = true;
            self.scratch_takes += 1;
            Some(999)
        }

        fn release_scratch(&mut self, scratch: i64) {
            assert_eq!(scratch, 999);
            assert!(self.scratch_held);
            self.scratch_held = false;
            self.scratch_releases += 1;
        }

        fn enqueue_snapshot_and_copy(&mut self, lane_idx: usize, row: i64, scratch: Option<i64>) {
            if scratch.is_some() {
                assert!(
                    self.scratch_held,
                    "virtual overflow copy must hold shared transfer scratch"
                );
            }
            self.enqueued_events.push((lane_idx, row, scratch));
        }

        fn sync_stream(&mut self) {
            self.sync_calls += 1;
        }

        fn commit_lane(&mut self, lane_idx: usize, row: i64, parent: i64, key_hash: u64) {
            self.used_pages += self.lanes[lane_idx].owned_pages;
            self.committed_keys.insert(key_hash);
            self.committed_by_parent
                .insert(parent, (lane_idx, row, key_hash));
        }

        fn skip_lane(&mut self, lane_idx: usize, reason: &'static str) {
            self.skipped.push((lane_idx, reason));
        }
    }

    #[test]
    fn independent_32_lane_reply_burst_collapses_syncs_and_shares_single_overflow_scratch() {
        let lanes = (0..32)
            .map(|i| SimLanePlan {
                parent: 100 + i as i64,
                key_hash: 10_000 + i as u64,
                branch_root: Some(100 + i as i64),
                owned_pages: 4,
                is_virtual: true,
            })
            .collect();
        let mut dev = SimReplyDevice {
            lanes,
            capacity_pages: Some(1024),
            used_pages: 0,
            next_row: 1000,
            max_rows: 64,
            allocated_rows: HashSet::new(),
            scratch_held: false,
            scratch_takes: 0,
            scratch_releases: 0,
            enqueued_events: Vec::new(),
            sync_calls: 0,
            committed_by_parent: BTreeMap::new(),
            committed_keys: HashSet::new(),
            skipped: Vec::new(),
        };

        let (syncs, committed) = run_reply_snapshot_burst_plan(&mut dev, 32);
        assert_eq!(
            syncs, 1,
            "32 independent virtual reply snapshots share 1 sync"
        );
        assert_eq!(dev.sync_calls, 1);
        assert_eq!(committed, 32);
        assert_eq!(
            dev.scratch_takes, 1,
            "single TRANSFER_ROWS=1 scratch leased once"
        );
        assert_eq!(dev.scratch_releases, 1);
        assert!(!dev.scratch_held);
        assert!(dev.skipped.is_empty());
        assert_eq!(dev.enqueued_events.len(), 32);
        assert!(dev.enqueued_events.iter().all(|&(_, _, s)| s == Some(999)));
    }

    #[test]
    fn duplicate_parent_equal_span_and_capacity_flush_sub_bursts_identically_to_serial() {
        // Lanes 0 & 1 share parent 10 (different keys -> lane 1 supersedes lane 0 in burst 2).
        // Lane 2 repeats lane 1's exact key -> skipped as `equal_span` after burst 2 commits.
        // Lanes 3 & 4 are distinct parents whose combined pages exceed tight capacity -> split.
        let lanes = vec![
            SimLanePlan {
                parent: 10,
                key_hash: 101,
                branch_root: Some(10),
                owned_pages: 5,
                is_virtual: true,
            },
            SimLanePlan {
                parent: 10,
                key_hash: 102,
                branch_root: Some(10),
                owned_pages: 5,
                is_virtual: true,
            },
            SimLanePlan {
                parent: 10,
                key_hash: 102,
                branch_root: Some(10),
                owned_pages: 5,
                is_virtual: true,
            },
            SimLanePlan {
                parent: 20,
                key_hash: 201,
                branch_root: Some(20),
                owned_pages: 6,
                is_virtual: false,
            },
            SimLanePlan {
                parent: 30,
                key_hash: 301,
                branch_root: Some(30),
                owned_pages: 6,
                is_virtual: false,
            },
        ];
        let mut dev = SimReplyDevice {
            lanes,
            capacity_pages: Some(20),
            used_pages: 0,
            next_row: 500,
            max_rows: 16,
            allocated_rows: HashSet::new(),
            scratch_held: false,
            scratch_takes: 0,
            scratch_releases: 0,
            enqueued_events: Vec::new(),
            sync_calls: 0,
            committed_by_parent: BTreeMap::new(),
            committed_keys: HashSet::new(),
            skipped: Vec::new(),
        };

        let (syncs, committed) = run_reply_snapshot_burst_plan(&mut dev, 5);
        // Burst 1: lane 0 (parent 10, key 101);
        // Burst 2: lane 1 (parent 10, key 102) flushed before lane 2 checks `equal_span`;
        // Lane 2 skipped as `equal_span`;
        // Burst 3: lane 3 (used 10 + 6 = 16 <= 20) flushed before lane 4 (16 + 6 = 22 > 20);
        // Burst 4: lane 4 committed (serial `store_reply_row` would decide capacity).
        assert_eq!(syncs, 4);
        assert_eq!(committed, 4);
        assert_eq!(dev.skipped, vec![(2, "equal_span")]);
        assert_eq!(dev.committed_by_parent[&10].0, 1);
        assert_eq!(dev.committed_by_parent[&10].2, 102);
        assert!(!dev.scratch_held);
        assert_eq!(dev.scratch_takes, dev.scratch_releases);
    }

    fn dsv41_reply_snapshot_fixture() -> (Serving, Vec<Live>, String, crate::session::StagingIndex)
    {
        let mut serving = crate::serve::tests::continuation_hit_serving(128, 32);
        let mut model = crate::contract_stage::terminal_39dbfb93_contract();
        model.cache.page_tokens = 128;
        let concurrency = 32u64;
        let mut buffers = Vec::new();
        let mut off = 0u64;
        let mut push_buf = |name: &str, dtype: &str, shape: Vec<u64>| {
            let width: u64 = match dtype {
                "int64" => 8,
                "int32" | "float32" => 4,
                _ => 1,
            };
            let cap = shape.iter().product::<u64>().saturating_mul(width);
            buffers.push(ember_core::plan::BufferBinding {
                name: name.to_string(),
                dtype: dtype.to_string(),
                shape,
                capacity: cap,
                device: Some("state".to_string()),
                offset: Some(off),
                arena_selector: None,
            });
            off += (cap + 63) & !63;
        };
        push_buf("request_state_rows", "int64", vec![concurrency, 8]);
        push_buf("row_slot_ids", "int32", vec![concurrency]);
        push_buf("row_generations", "int64", vec![concurrency]);
        push_buf("live_rows", "int32", vec![1]);
        push_buf("page_tables", "int32", vec![concurrency, 256]);
        push_buf("state_request_slots", "int64", vec![concurrency]);
        push_buf("state_source_slots", "int64", vec![concurrency]);
        push_buf("state_destination_slots", "int64", vec![concurrency]);
        push_buf("state_operation", "int32", vec![concurrency]);
        push_buf("state_expected_consumed", "int64", vec![concurrency]);
        push_buf("state_num_ops", "int32", vec![1]);
        push_buf("submission_sequence", "int64", vec![1]);
        push_buf("frame_index", "int32", vec![1]);
        push_buf("completion_records", "int64", vec![2, concurrency, 8]);
        push_buf("request_pending_token", "int64", vec![concurrency]);
        push_buf("token_ids", "int64", vec![4096]);
        let scheduler_buffers = buffers.len();
        let plan = ember_core::LoadPlan {
            reservations: Vec::new(),
            allocations: vec![ember_core::plan::Allocation {
                name: "state".to_string(),
                va: 0x4000_0000,
                size: off,
                declared: off,
                storage: "state".to_string(),
                extents: 1,
                stored: 0,
                arena: 0,
                memory: ember_core::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency,
            state_pool_bytes: 0,
            scheduler_buffers,
            buffers,
            violations: Vec::new(),
            notes: Vec::new(),
        };
        let raw = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/gb202-manifest.bin"
        ))
        .expect("read fixtures/gb202-manifest.bin");
        let dir = ember_core::Manifest::parse(&raw)
            .expect("parse gb202 manifest")
            .directory()
            .expect("gb202 directory");
        let staging = crate::session::StagingIndex::new(&plan, &dir);
        serving.contracts.model = model;
        serving.plan_override = Some(plan);
        let graph = crate::contract_stage::lane_snapshot_graph(&serving.contracts)
            .expect("terminal-39dbfb93 declares snapshot graph");
        let lanes: Vec<Live> = (0..32usize)
            .map(|i| {
                let (mut lane, _, _) = crate::serve::tests::mtp_advanced_live(8, 2, 8, &[]);
                lane.slot = i as i64;
                lane.state_slot = i as i64;
                lane.ids = std::sync::Arc::from(
                    (0..512u32)
                        .map(|t| (t + i as u32) % 100_000)
                        .collect::<Vec<_>>(),
                );
                lane.pages = (0..8i32).map(|p| (i as i32) * 8 + p).collect();
                lane.resume.generation = 10 + i as i64;
                lane.resume.prefix_slot = -1;
                lane.resume.page_base = 0;
                lane
            })
            .collect();
        (serving, lanes, graph, staging)
    }

    #[test]
    fn stage_reply_snapshot_local_matches_ladder_at_sequence_compiled_bit_exact() {
        let (mut serving, mut lanes, graph, _) = dsv41_reply_snapshot_fixture();
        for (idx, lane) in lanes.iter().take(8).enumerate() {
            let resume = crate::contract_stage::Resume {
                prefix_len: 0,
                prefix_slot: lane.resume.prefix_slot,
                snapshot_slot: 64 + idx as i64,
                generation: lane.resume.generation,
                page_base: lane.resume.page_base,
            };
            let consumed = 512 + idx * 17;
            let sequence = 100 + idx as i64;
            let generated = 24 + idx;
            let local = serving
                .stage_reply_snapshot_local(&graph, lane, resume, consumed, 1, sequence, generated)
                .expect("stage_reply_snapshot_local");

            let backed_pages = serving.backed_pages();
            let (contracts, plan, _, cache) = serving.contract_stage_parts();
            let (frame, reports) = crate::contract_stage::ladder_at_sequence_compiled(
                cache,
                contracts,
                plan,
                &[graph.as_str()],
                &lane.ids,
                Some(resume),
                1,
                &lane.sampling,
                &[Some((consumed, consumed))],
                crate::contract_stage::Placement {
                    slot: lane.slot,
                    state_slot: lane.state_slot,
                    execution_rows: 1,
                    page_base: lane.resume.page_base,
                    pages: &lane.pages,
                    backed_pages,
                    feature_slot: -1,
                    audio_feature_slot: -1,
                    eos_count: None,
                },
                sequence,
            )
            .expect("ladder_at_sequence_compiled");
            let report = reports.first().expect("one report");
            let (ref_kind, ref_facts) = serving
                .dense_resident
                .contract_cache()
                .graph_kind(&serving.contracts, &report.graph)
                .and_then(|k| state_transfer_facts_for_kind(k, report, &resume, generated))
                .expect("state transfer facts");

            assert_eq!(local.frame_idx, report.frame);
            assert_eq!(local.kind, ref_kind);
            assert_eq!(local.facts, ref_facts);
            assert_eq!(local.writes.len(), frame.writes.len());
            for (lw, fw) in local.writes.iter().zip(frame.writes.iter()) {
                assert_eq!(lw.buffer.as_ref(), fw.buffer.as_str());
                assert_eq!(lw.offset, fw.offset);
                assert_eq!(lw.alloc.as_deref(), fw.alloc.as_deref());
                assert_eq!(lw.addr, fw.addr);
                let l_bytes = lw.payload.to_bytes();
                let f_bytes: Vec<u8> = match &fw.data {
                    Some(b) => b.clone(),
                    None => vec![0u8; fw.len],
                };
                assert_eq!(l_bytes, f_bytes, "payload mismatch on buffer {}", lw.buffer);
            }
        }

        // Invalid short page lease must fail identically on both paths.
        lanes[0].pages = vec![0];
        let resume = crate::contract_stage::Resume {
            prefix_len: 0,
            prefix_slot: -1,
            snapshot_slot: 64,
            generation: 10,
            page_base: 0,
        };
        assert!(serving
            .stage_reply_snapshot_local(&graph, &lanes[0], resume, 512, 1, 200, 1)
            .is_err());
    }

    #[test]
    #[ignore = "microbenchmark: run via --release -- --ignored --nocapture"]
    fn bench_dsv41_reply_snapshot_stage_and_burst() {
        use crate::serve::dp_ep_wave::local_rungs::{BurstPayload, UNIFORM_ALWAYS_DEDUP_BYTES};

        let (mut serving, lanes, graph, staging) = dsv41_reply_snapshot_fixture();
        let m = 32usize;
        let rounds = 400usize;

        let mut digest_local = 0xcbf2_9ce4_8422_2325u64;
        let mut digest_ladder = 0xcbf2_9ce4_8422_2325u64;
        let mix = |h: &mut u64, va: u64, bytes: &[u8]| {
            *h = (*h ^ va).wrapping_mul(0x1000_0000_01b3);
            *h = (*h ^ bytes.len() as u64).wrapping_mul(0x1000_0000_01b3);
            for &b in bytes {
                *h = (*h ^ u64::from(b)).wrapping_mul(0x1000_0000_01b3);
            }
        };

        // 1. Baseline: `ladder_at_sequence_compiled` + `ReplySnapshotBurstArena::begin_upload`/`pack_lane_with`
        let t0 = std::time::Instant::now();
        let mut seq = 1i64;
        for _ in 0..rounds {
            let mut frames = Vec::with_capacity(m);
            let mut entries_all = Vec::with_capacity(m * 16);
            let mut ranges = Vec::with_capacity(m);
            let mut total_bytes = 0usize;
            for (idx, lane) in lanes.iter().take(m).enumerate() {
                seq += 1;
                let resume = crate::contract_stage::Resume {
                    prefix_len: 0,
                    prefix_slot: lane.resume.prefix_slot,
                    snapshot_slot: 64 + idx as i64,
                    generation: lane.resume.generation,
                    page_base: lane.resume.page_base,
                };
                let consumed = 512 + idx * 17;
                let backed_pages = serving.backed_pages();
                let (contracts, plan, _, cache) = serving.contract_stage_parts();
                let (frame, reports) = crate::contract_stage::ladder_at_sequence_compiled(
                    cache,
                    contracts,
                    plan,
                    &[graph.as_str()],
                    &lane.ids,
                    Some(resume),
                    1,
                    &lane.sampling,
                    &[Some((consumed, consumed))],
                    crate::contract_stage::Placement {
                        slot: lane.slot,
                        state_slot: lane.state_slot,
                        execution_rows: 1,
                        page_base: lane.resume.page_base,
                        pages: &lane.pages,
                        backed_pages,
                        feature_slot: -1,
                        audio_feature_slot: -1,
                        eos_count: None,
                    },
                    seq,
                )
                .expect("ladder_at_sequence_compiled");
                let report = reports.first().expect("one report");
                let _ = serving
                    .dense_resident
                    .contract_cache()
                    .graph_kind(&serving.contracts, &report.graph)
                    .and_then(|k| state_transfer_facts_for_kind(k, report, &resume, 24))
                    .expect("state transfer facts");
                let ws = entries_all.len();
                for (wi, w) in frame.writes.iter().enumerate() {
                    if w.launch != 0 {
                        continue;
                    }
                    let va = staging.staging_va(w).expect("va");
                    let len = w.data.as_ref().map_or(w.len, Vec::len);
                    if len > 0 {
                        total_bytes += len;
                        entries_all.push((va, wi, len));
                    }
                }
                ranges.push((ws, entries_all.len()));
                frames.push(frame);
            }
            let burst = serving.wave_ahead.reply_burst_mut();
            assert!(burst.begin_upload(total_bytes, m).expect("begin_upload"));
            for (j, frame) in frames.iter().enumerate() {
                let (s, e) = ranges[j];
                burst
                    .pack_lane_with(
                        None,
                        &entries_all[s..e],
                        |wi| frame.writes[wi].data.as_deref(),
                        None,
                    )
                    .expect("pack_lane_with");
            }
            let upload = burst.upload_bytes();
            for j in 0..m {
                for &(va, off, len) in burst.lane_copies(j) {
                    mix(&mut digest_ladder, va, &upload[off..off + len]);
                }
            }
        }
        let base_us = t0.elapsed().as_micros();

        // 2. Candidate: `stage_reply_snapshot_local` + `begin_upload_with_uniform`/`pack_lane_payloads`
        let t1 = std::time::Instant::now();
        let mut seq = 1i64;
        for _ in 0..rounds {
            let mut staged_lanes = Vec::with_capacity(m);
            let mut entries_all = Vec::with_capacity(m * 16);
            let mut ranges = Vec::with_capacity(m);
            let mut non_uniform = 0usize;
            let mut max_zero = 0usize;
            let mut max_ones = 0usize;
            for (idx, lane) in lanes.iter().take(m).enumerate() {
                seq += 1;
                let resume = crate::contract_stage::Resume {
                    prefix_len: 0,
                    prefix_slot: lane.resume.prefix_slot,
                    snapshot_slot: 64 + idx as i64,
                    generation: lane.resume.generation,
                    page_base: lane.resume.page_base,
                };
                let consumed = 512 + idx * 17;
                let staged = serving
                    .stage_reply_snapshot_local(&graph, lane, resume, consumed, 1, seq, 24)
                    .expect("stage_reply_snapshot_local");
                let ws = entries_all.len();
                for (wi, w) in staged.writes.iter().enumerate() {
                    let len = w.len();
                    let va = staging
                        .staging_va_parts(w.alloc.as_deref(), &w.buffer, w.offset, len, w.addr)
                        .expect("va");
                    if len > 0 {
                        match &w.payload {
                            ember_core::stage_contract::LocalWritePayload::Uniform {
                                byte: 0x00,
                                ..
                            } if len >= UNIFORM_ALWAYS_DEDUP_BYTES => {
                                max_zero = max_zero.max(len);
                            }
                            ember_core::stage_contract::LocalWritePayload::Uniform {
                                byte: 0xFF,
                                ..
                            } if len >= UNIFORM_ALWAYS_DEDUP_BYTES => {
                                max_ones = max_ones.max(len);
                            }
                            _ => non_uniform += len,
                        }
                        entries_all.push((va, wi, len));
                    }
                }
                ranges.push((ws, entries_all.len()));
                staged_lanes.push(staged);
            }
            let burst = serving.wave_ahead.reply_burst_mut();
            assert!(burst
                .begin_upload_with_uniform(non_uniform, max_zero, max_ones, m)
                .expect("begin_upload_with_uniform"));
            for (j, staged) in staged_lanes.iter().enumerate() {
                let (s, e) = ranges[j];
                burst
                    .pack_lane_payloads(
                        None,
                        &entries_all[s..e],
                        |wi| BurstPayload::from_local_payload(&staged.writes[wi].payload),
                        None,
                    )
                    .expect("pack_lane_payloads");
            }
            let upload = burst.upload_bytes();
            for j in 0..m {
                for &(va, off, len) in burst.lane_copies(j) {
                    mix(&mut digest_local, va, &upload[off..off + len]);
                }
            }
        }
        let fast_us = t1.elapsed().as_micros();

        assert_eq!(digest_local, digest_ladder, "digest mismatch");
        println!(
            "BENCH dsv41_reply_snapshot_burst_m32 base_us={base_us} fast_us={fast_us} digest={digest_local:016x}"
        );
    }

    #[derive(Clone)]
    struct ConflictItem {
        parent: i64,
        branch_root: Option<i64>,
        tokens: Vec<u32>,
    }

    /// Verbatim pre-change linear conflict predicate from `publish_lane_replies_batch`.
    fn linear_conflicts_with(
        queued: &[ConflictItem],
        parent: i64,
        branch_root: Option<i64>,
        tokens: &[u32],
    ) -> bool {
        queued.iter().any(|q| {
            q.parent == parent
                || q.tokens.as_slice() == tokens
                || (branch_root.is_some() && q.branch_root == branch_root)
        })
    }

    #[test]
    fn sub_burst_conflict_tracker_matches_linear_oracle_across_randomized_and_collision_cases() {
        let mut seed = 0x51a7_c0de_2299_1213u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        // Shared system preamble to force deep shared-prefix token comparisons.
        let shared_head: Vec<u32> = (100..612).collect();

        // 1. Randomized differential fuzz across 250 bursts (up to 96 lanes/burst),
        //    covering distinct lanes, duplicate parents, duplicate branch_roots,
        //    None branch_roots, identical token sequences with distinct parents,
        //    and multi-sub-burst clears/reuse.
        let mut tracker = SubBurstConflictTracker::with_capacity(64);
        for burst_id in 0..250usize {
            tracker.clear();
            let mut queued: Vec<ConflictItem> = Vec::new();
            let burst_len = 1 + (next_u64() as usize % 96);
            let mut pool_tokens: Vec<Vec<u32>> = Vec::new();
            for lane_i in 0..burst_len {
                let parent = if next_u64() % 7 == 0 && !queued.is_empty() {
                    queued[next_u64() as usize % queued.len()].parent
                } else {
                    1_000 + (burst_id as i64) * 200 + lane_i as i64
                };
                let branch_root = match next_u64() % 5 {
                    0 => None,
                    1 if !queued.is_empty() => {
                        queued[next_u64() as usize % queued.len()].branch_root
                    }
                    _ => Some(10_000 + (burst_id as i64) * 200 + lane_i as i64),
                };
                let tokens = if next_u64() % 6 == 0 && !pool_tokens.is_empty() {
                    pool_tokens[next_u64() as usize % pool_tokens.len()].clone()
                } else {
                    let mut v = shared_head.clone();
                    let extra = (next_u64() as usize) % 25;
                    for k in 0..extra {
                        v.push(((burst_id * 1009 + lane_i * 37 + k) as u32) % 100_000);
                    }
                    pool_tokens.push(v.clone());
                    v
                };

                let exp = linear_conflicts_with(&queued, parent, branch_root, &tokens);
                let (got, digest) =
                    tracker.conflicts_with(queued.len(), parent, branch_root, &tokens, |idx| {
                        queued[idx].tokens.as_slice()
                    });
                assert_eq!(
                    got,
                    exp,
                    "conflict mismatch burst={burst_id} lane={lane_i} queued={}",
                    queued.len()
                );

                if got {
                    queued.clear();
                    tracker.clear();
                    let (got_empty, digest_empty) =
                        tracker.conflicts_with(queued.len(), parent, branch_root, &tokens, |idx| {
                            queued[idx].tokens.as_slice()
                        });
                    assert!(!got_empty);
                    assert!(digest_empty.is_none());
                    tracker.record(0, parent, branch_root, &tokens, None);
                    queued.push(ConflictItem {
                        parent,
                        branch_root,
                        tokens,
                    });
                } else {
                    let idx = queued.len();
                    tracker.record(idx, parent, branch_root, &tokens, digest);
                    queued.push(ConflictItem {
                        parent,
                        branch_root,
                        tokens,
                    });
                }
            }
        }

        // 2. Forced 64-bit hash collision test: constant hash function forces every
        //    distinct equal-length token slice into `token_overflow`; verifies zero
        //    false positives and zero false negatives against linear oracle.
        let mut coll_tracker = SubBurstConflictTracker::with_capacity(8);
        let mut coll_queued: Vec<ConflictItem> = Vec::new();
        let forced_hash = |_seed: u64, _tokens: &[u32]| 0xdead_beef_cafe_babe_u64;
        for i in 0..12usize {
            let tokens = vec![7, 8, 9, i as u32];
            let (got, digest) = coll_tracker.conflicts_with_hasher(
                coll_queued.len(),
                100 + i as i64,
                Some(200 + i as i64),
                &tokens,
                |idx| coll_queued[idx].tokens.as_slice(),
                forced_hash,
            );
            assert!(
                !got,
                "distinct equal-length tokens must not false-positive on hash collision"
            );
            let idx = coll_queued.len();
            coll_tracker.record_with_hasher(
                idx,
                100 + i as i64,
                Some(200 + i as i64),
                &tokens,
                digest,
                forced_hash,
            );
            coll_queued.push(ConflictItem {
                parent: 100 + i as i64,
                branch_root: Some(200 + i as i64),
                tokens,
            });
        }
        assert!(
            coll_tracker.token_overflow.len() >= 10,
            "forced hash collision must exercise token_overflow chain"
        );
        // Every previously recorded item (both head in `token_index` and overflow tail)
        // must report a conflict on exact token match even with fresh parent/branch_root.
        for hit_i in [0usize, 5, 11] {
            let probe = vec![7, 8, 9, hit_i as u32];
            let (got, _) = coll_tracker.conflicts_with_hasher(
                coll_queued.len(),
                9_999,
                Some(9_999),
                &probe,
                |idx| coll_queued[idx].tokens.as_slice(),
                forced_hash,
            );
            assert!(
                got,
                "exact token match at overflow idx={hit_i} must conflict"
            );
        }
        // Distinct token slice with identical colliding hash still reports no conflict.
        let miss = vec![7, 8, 9, 999];
        let (got_miss, _) = coll_tracker.conflicts_with_hasher(
            coll_queued.len(),
            9_999,
            Some(9_999),
            &miss,
            |idx| coll_queued[idx].tokens.as_slice(),
            forced_hash,
        );
        assert!(!got_miss);
    }

    #[test]
    fn cached_resident_pages_tracks_ring_epoch_mutations_bit_exact() {
        let mut serving = crate::serve::tests::continuation_hit_serving(128, 32);
        let page_tokens = 128usize;
        let mut counter = CachedResidentPages::default();
        let ref_sum = |s: &Serving| -> u64 { s.cached.iter().map(|e| e.pages(page_tokens)).sum() };

        assert_eq!(
            counter.get_or_compute(&serving.cached, page_tokens),
            ref_sum(&serving)
        );
        // Repeated read at unchanged epoch stays exact.
        assert_eq!(
            counter.get_or_compute(&serving.cached, page_tokens),
            ref_sum(&serving)
        );

        // Mutating the ring (insert then retire) bumps `epoch()` and refreshes exact sum.
        let mut leases = Vec::new();
        for i in 0..4i64 {
            let tokens: Vec<u32> = (0..(256 + (i as usize) * 128) as u32)
                .map(|t| t + (i as u32) * 10_000)
                .collect();
            let lease = crate::serve::tests::store_pooled_entry(
                &mut serving,
                tokens,
                10 + i,
                256 + (i as usize) * 128,
                2 + i as usize,
                crate::prefix_cache::StateArm::Speculative,
            );
            leases.push(lease);
            assert_eq!(
                counter.get_or_compute(&serving.cached, page_tokens),
                ref_sum(&serving)
            );
        }
        serving.cached.clear();
        assert_eq!(counter.get_or_compute(&serving.cached, page_tokens), 0);
        assert_eq!(ref_sum(&serving), 0);
        drop(leases);
    }

    #[test]
    #[ignore = "CPU A/B microbenchmark for reply-burst conflict detection & resident page tracking"]
    fn bench_reply_burst_conflict_and_resident_ab() {
        use std::hint::black_box;

        // Shared 8k-16k prefix across K simultaneous finishing lanes (C256-C2048 burst),
        // differing only in each lane's reply tail — the worst case for O(K^2 * L) token scans.
        for &(label, burst_k, prompt_len, rounds) in &[
            ("c256_k64_l4096", 64usize, 4_096usize, 40usize),
            ("c1024_k128_l8192", 128, 8_192, 16),
            ("c2048_k256_l8192", 256, 8_192, 6),
        ] {
            let shared: Vec<u32> = (0..prompt_len as u32).map(|t| (t * 31) % 120_000).collect();
            let items: Vec<ConflictItem> = (0..burst_k)
                .map(|i| {
                    let mut tok = shared.clone();
                    for t in 0..64u32 {
                        tok.push(120_000 + (i as u32) * 100 + t);
                    }
                    ConflictItem {
                        parent: 1_000 + i as i64,
                        branch_root: Some(2_000 + i as i64),
                        tokens: tok,
                    }
                })
                .collect();

            let mut tracker = SubBurstConflictTracker::with_capacity(burst_k);
            let mut fnv = 0xcbf2_9ce4_8422_2325u64;
            let t0 = std::time::Instant::now();
            for _ in 0..rounds {
                tracker.clear();
                for (i, item) in items.iter().enumerate() {
                    let (hit, digest) = tracker.conflicts_with(
                        i,
                        item.parent,
                        item.branch_root,
                        &item.tokens,
                        |q| items[q].tokens.as_slice(),
                    );
                    fnv = (fnv ^ u64::from(hit)).wrapping_mul(0x0000_0100_0000_01b3);
                    tracker.record(i, item.parent, item.branch_root, &item.tokens, digest);
                }
            }
            let us_per_burst = t0.elapsed().as_secs_f64() * 1e6 / rounds as f64;
            black_box(&tracker);
            println!(
                "REPLY_BURST_CONFLICT_BENCH {label}: {us_per_burst:.1} us/burst (rounds={rounds} hash={fnv:016x})"
            );
        }
    }
}
