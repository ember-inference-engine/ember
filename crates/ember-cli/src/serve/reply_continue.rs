//! `--reply-continue` (david/ember#998, "carry the reply forward").
//!
//! A turn's next prompt is its own prompt, the reply the model generated as
//! the template re-renders it, and the new messages. `--exact-continue` keeps
//! the exact prompt end (P); this keeps the decode end (P + G − 1, the
//! terminal EOS is never fed) as a chain child of that entry, so a next turn
//! whose re-render reproduces the reply restores past it and prefills only the
//! EOS and the new messages. A next turn that re-renders the reply differently
//! does not continue the reply entry's tokens and falls back to the exact-P
//! entry, exactly as without the flag.
//!
//! Two parts (docs/1049-reply-continue.md):
//!
//! - [`normalise_replayed_replies`]: the stateless render rule that makes the
//!   re-render equal to what the model emitted for the two recorded
//!   divergence classes (omp's `"."` placeholder, Ember's kept `"\n\n"`
//!   separator).
//! - [`Serving::publish_lane_reply`]: one `snapshot` launch of the finished
//!   speculative lane's live state row into a fresh ring row, stored as a
//!   `reply` leaf under the turn's exact-P entry.
use super::*;

mod async_burst;
mod burst;

#[cfg(test)]
pub(crate) use async_burst::AsyncReplyTestControl;
pub(crate) use async_burst::PendingAsyncReplyBurst;

pub(crate) struct ReplyContinueGate {
    stored_since_hit: u64,
    deferred_since_probe: u64,
    /// Remaining GPU device overflow credits for speculative reply rows.
    /// Starts at `INITIAL_DEVICE_CREDIT` (`1`) so single-turn and hot
    /// `--reply-continue` workloads place their first reply row on device;
    /// each unhit store spends 1 credit and once depleted (`0`), subsequent
    /// speculative reply rows steer to pinned host overflow so hot exact
    /// prompt-boundary checkpoints keep GPU device overflow rows.
    device_credit: u64,
}

impl Default for ReplyContinueGate {
    fn default() -> Self {
        Self::new()
    }
}

impl ReplyContinueGate {
    /// Store every eligible reply row until this many consecutive stores have
    /// occurred with zero reply-row admission hits.
    pub(crate) const FULL_WINDOW: u64 = 32;
    const PROBE_TIER1_END: u64 = Self::FULL_WINDOW + 8;
    const PROBE_TIER2_END: u64 = Self::PROBE_TIER1_END + 8;
    const PROBE_STRIDE_1: u64 = 8;
    const PROBE_STRIDE_2: u64 = 32;
    const PROBE_STRIDE_3: u64 = 64;
    const INITIAL_DEVICE_CREDIT: u64 = 1;
    const HOT_HIT_WINDOW: u64 = 8;
    const HOT_HIT_CREDIT: u64 = 4;
    const ISOLATED_HIT_CREDIT: u64 = 1;
    const MAX_DEVICE_CREDIT: u64 = 128;

    pub(crate) const fn new() -> Self {
        Self {
            stored_since_hit: 0,
            deferred_since_probe: 0,
            device_credit: Self::INITIAL_DEVICE_CREDIT,
        }
    }

    #[inline]
    pub(crate) fn probe_stride(&self) -> u64 {
        if self.stored_since_hit < Self::FULL_WINDOW {
            1
        } else if self.stored_since_hit < Self::PROBE_TIER1_END {
            Self::PROBE_STRIDE_1
        } else if self.stored_since_hit < Self::PROBE_TIER2_END {
            Self::PROBE_STRIDE_2
        } else {
            Self::PROBE_STRIDE_3
        }
    }

    /// Whether speculative reply rows should prefer pinned host overflow over
    /// GPU device overflow rows to keep device capacity free for hot exact
    /// checkpoints, accounting for `pending` already-queued reply rows in an
    /// unflushed sub-burst whose `record_store()` has not yet run.
    #[inline]
    pub(crate) fn prefers_host_overflow_with_pending(&self, pending: u64) -> bool {
        self.device_credit <= pending
    }

    /// Whether speculative reply rows should prefer pinned host overflow over
    /// GPU device overflow rows (`pending == 0`).
    #[cfg(test)]
    #[inline]
    pub(crate) fn prefers_host_overflow(&self) -> bool {
        self.prefers_host_overflow_with_pending(0)
    }

    /// Decide whether the current eligible turn should spend a decode-end
    /// `snapshot` + overflow copy to store a reply row.
    pub(crate) fn should_store(&mut self) -> bool {
        let stride = self.probe_stride();
        if stride <= 1 {
            return true;
        }
        self.deferred_since_probe = self.deferred_since_probe.saturating_add(1);
        if self.deferred_since_probe >= stride {
            self.deferred_since_probe = 0;
            true
        } else {
            false
        }
    }

    /// Record that a reply row was actually stored in the prefix cache.
    pub(crate) fn record_store(&mut self) {
        self.stored_since_hit = self.stored_since_hit.saturating_add(1);
        self.deferred_since_probe = 0;
        self.device_credit = self.device_credit.saturating_sub(1);
    }

    /// Record an admission hit against a stored reply row: immediately restore
    /// full 100% storage and grant GPU device overflow credit (larger grant
    /// when hits recur within `HOT_HIT_WINDOW` stores).
    pub(crate) fn note_hit(&mut self) {
        let grant = if self.stored_since_hit < Self::HOT_HIT_WINDOW {
            Self::HOT_HIT_CREDIT
        } else {
            Self::ISOLATED_HIT_CREDIT
        };
        self.device_credit = self
            .device_credit
            .saturating_add(grant)
            .min(Self::MAX_DEVICE_CREDIT);
        self.stored_since_hit = 0;
        self.deferred_since_probe = 0;
    }

    #[cfg(test)]
    pub(crate) fn stored_since_hit(&self) -> u64 {
        self.stored_since_hit
    }

    #[cfg(test)]
    pub(crate) fn device_credit(&self) -> u64 {
        self.device_credit
    }
}

/// The content omp substitutes for whitespace-only text when an assistant
/// message carries tool calls (`requiresAssistantContentForToolCalls`). The
/// model emitted no text there, only the calls separator.
const TOOL_CALL_PLACEHOLDER: &str = ".";

/// The separator the DSML encoder writes between an assistant message's
/// content and its calls block (`render_tool_calls`).
const CALLS_SEPARATOR: &str = "\n\n";

/// Rewrite replayed assistant tool-call turns so the template re-renders the
/// tokens the model generated, and return how many messages changed.
///
/// The model emits `content` + `"\n\n"` + the DSML calls block. Two recorded
/// rewrites of that content break a byte-exact re-render (506/506 recorded
/// replies, docs/1049-reply-continue.md §1):
///
/// - content exactly `"."`: omp's placeholder for an empty text part. The
///   model emitted no text, so it renders as empty.
/// - content ending in `"\n\n"`: Ember's native parser keeps the model's
///   separator in `content` and the encoder writes it again. One trailing
///   separator is dropped, so the encoder's own is the only one.
///
/// Only assistant messages with tool calls change; a message without calls
/// has no separator to double and no placeholder.
pub(crate) fn normalise_replayed_replies(messages: &mut [ember_core::Message]) -> usize {
    let mut changed = 0;
    for message in messages
        .iter_mut()
        .filter(|message| message.role == "assistant" && !message.tool_calls.is_empty())
    {
        if message.content == TOOL_CALL_PLACEHOLDER {
            message.content.clear();
            changed += 1;
        } else if let Some(kept) = message.content.strip_suffix(CALLS_SEPARATOR) {
            let kept = kept.len();
            message.content.truncate(kept);
            changed += 1;
        }
    }
    changed
}

impl CachedPrefix {
    /// Whether this entry is a `--reply-continue` decode-end leaf.
    pub(crate) fn is_reply(&self) -> bool {
        self.link.is_some_and(|link| link.reply)
    }
}

/// Whether an interior's only child is a reply leaf. Such an interior is the
/// turn's exact-P checkpoint, the fallback for a next turn that does not
/// re-render the reply, so the budget never merges it into the reply.
#[cfg(test)]
pub(crate) fn only_child_is_reply(
    cached: &std::collections::VecDeque<CachedPrefix>,
    kids: &[i64],
) -> bool {
    matches!(kids, [only] if cached.iter().any(|entry| entry.slot == *only && entry.is_reply()))
}

/// Whether any cached entry names `slot` as its chain parent.
#[inline]
fn slot_has_child(cached: &std::collections::VecDeque<CachedPrefix>, slot: i64) -> bool {
    let (s0, s1) = cached.as_slices();
    s0.iter()
        .chain(s1.iter())
        .any(|entry| entry.parent_slot() == Some(slot))
}

/// Dense slot-index cap (`0..32_768`) shared with [`crate::serve::cache::DENSE_SLOT_LIMIT`],
/// covering C64–C2048 snapshot rings plus device/host virtual overflow slots without
/// per-call heap allocation or sorting.
const REPLY_DENSE_SLOT_LIMIT: usize = crate::serve::cache::DENSE_SLOT_LIMIT;

/// Maximum retained capacity on auxiliary thread-local scratch vectors after
/// transient high-water spikes.
const REPLY_SCRATCH_RETAIN_AUX: usize = 4_096;
/// Steady-state retained dense-slot table length (`4,096 × 16 B = 64 KiB` per
/// thread; transient C2048 spikes up to `32,768 × 16 B = 512 KiB` shrink back
/// after `REPLY_SCRATCH_SHRINK_STREAK` consecutive small-span calls), sharing
/// the exact hysteresis policy of [`crate::serve::cache::DENSE_RETAIN_SLOTS`].
const REPLY_SCRATCH_RETAIN_SLOTS: usize = crate::serve::cache::DENSE_RETAIN_SLOTS;
const REPLY_SCRATCH_SHRINK_STREAK: u32 = crate::serve::cache::DENSE_SHRINK_STREAK;

/// Per-process seeded SplitMix64 hasher for sparse fallback slot maps/sets
/// when synthetic fixtures or wide ranges exceed `0..REPLY_DENSE_SLOT_LIMIT`.
struct SeededSlotHasher {
    state: u64,
}

impl SeededSlotHasher {
    #[inline]
    fn process_seed() -> u64 {
        static SEED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        *SEED.get_or_init(|| {
            use std::collections::hash_map::RandomState;
            use std::hash::{BuildHasher, Hasher};
            let mut h = RandomState::new().build_hasher();
            h.write_u64(0x9e37_79b9_7f4a_7c15);
            h.finish()
        })
    }

    #[inline]
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn mix64(mut z: u64) -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

impl std::hash::Hasher for SeededSlotHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.state
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.state;
        for &b in bytes {
            h = Self::mix64(h.rotate_left(13) ^ u64::from(b).wrapping_add(0x9e37_79b9_7f4a_7c15));
        }
        self.state = h;
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.write_u64(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.state = Self::mix64(self.state ^ i.wrapping_add(0x9e37_79b9_7f4a_7c15));
    }
}

#[derive(Clone, Copy)]
struct SeededSlotBuildHasher {
    seed: u64,
}

impl Default for SeededSlotBuildHasher {
    #[inline]
    fn default() -> Self {
        Self {
            seed: SeededSlotHasher::process_seed(),
        }
    }
}

impl std::hash::BuildHasher for SeededSlotBuildHasher {
    type Hasher = SeededSlotHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        SeededSlotHasher::new(self.seed)
    }
}

type SeededSlotMap<V> = std::collections::HashMap<i64, V, SeededSlotBuildHasher>;
type SeededSlotSet = std::collections::HashSet<i64, SeededSlotBuildHasher>;

#[derive(Clone, Copy, Default)]
struct ReplyDenseSlot {
    first_gen: u32,
    first_idx: u32,
    child_gen: u32,
    path_gen: u32,
}

/// Lazily sized, generation-stamped per-thread scratch for O(N) zero-allocation
/// reply-leaf topology checks (`stale_reply_leaves`, `spare_reply_leaf_pages`,
/// `reply_leaf_victim_iter`, and multi-slot `retire_reply_slots`).
///
/// Per-thread `slots` retention budget:
/// - Small-span workloads (`last_peak_slot <= REPLY_SCRATCH_RETAIN_SLOTS` = `4,096`):
///   `slots` shrinks back to `4,096 × 16 B = 64 KiB` per thread after
///   `REPLY_SCRATCH_SHRINK_STREAK` (`64`) consecutive small-span calls.
/// - Sustained C1024/C2048 virtual-overflow spans (`~10.8k–21k` slots, where
///   `last_peak_slot > 4,096` on every call): `slots` stays resident at
///   `32,768 × 16 B = 512 KiB` per serving thread (matching
///   `serve::cache::index::DenseScratch`) until spans drop to `<= 4,096` for
///   `64` consecutive calls.
struct ReplyScratch {
    gen: u32,
    small_streak: u32,
    last_peak_slot: usize,
    slots: Vec<ReplyDenseSlot>,
    reply_cands: Vec<(i64, i64)>,
    spare_cands: Vec<(i64, u64)>,
    victim_indices: Vec<usize>,
    /// Lazily reused overflow candidate buffer for out-of-range slots in
    /// `spare_reply_leaf_pages`; stays empty (`0 B`) for in-range `0..32,768` slots.
    overflow_cands: Vec<(i64, u64)>,
    /// Lazily initialized/reused seeded set for out-of-range parent slots in
    /// `spare_reply_leaf_pages`; stays `None` for in-range `0..32,768` slots.
    overflow_parents: Option<SeededSlotSet>,
}

impl ReplyScratch {
    const fn new() -> Self {
        Self {
            gen: 0,
            small_streak: 0,
            last_peak_slot: 0,
            slots: Vec::new(),
            reply_cands: Vec::new(),
            spare_cands: Vec::new(),
            victim_indices: Vec::new(),
            overflow_cands: Vec::new(),
            overflow_parents: None,
        }
    }

    #[inline]
    fn next_gen(&mut self) -> u32 {
        self.last_peak_slot = 0;
        crate::serve::cache::advance_dense_gen(&mut self.gen, || {
            for slot in &mut self.slots {
                slot.first_gen = 0;
                slot.child_gen = 0;
                slot.path_gen = 0;
            }
        })
    }

    #[inline]
    fn ensure_slot(&mut self, slot: usize) -> &mut ReplyDenseSlot {
        if slot >= self.last_peak_slot {
            self.last_peak_slot = slot + 1;
        }
        if slot >= self.slots.len() {
            let new_len = crate::serve::cache::dense_grown_len(slot);
            self.slots.resize(new_len, ReplyDenseSlot::default());
        }
        &mut self.slots[slot]
    }

    #[inline]
    fn trim_aux(&mut self) {
        self.reply_cands.clear();
        if self.reply_cands.capacity() > REPLY_SCRATCH_RETAIN_AUX {
            self.reply_cands.shrink_to(REPLY_SCRATCH_RETAIN_AUX);
        }
        self.spare_cands.clear();
        if self.spare_cands.capacity() > REPLY_SCRATCH_RETAIN_AUX {
            self.spare_cands.shrink_to(REPLY_SCRATCH_RETAIN_AUX);
        }
        self.victim_indices.clear();
        if self.victim_indices.capacity() > REPLY_SCRATCH_RETAIN_AUX {
            self.victim_indices.shrink_to(REPLY_SCRATCH_RETAIN_AUX);
        }
        self.overflow_cands.clear();
        if self.overflow_cands.capacity() > REPLY_SCRATCH_RETAIN_AUX {
            self.overflow_cands.shrink_to(REPLY_SCRATCH_RETAIN_AUX);
        }
        if let Some(parents) = self.overflow_parents.as_mut() {
            parents.clear();
            if parents.capacity() > REPLY_SCRATCH_RETAIN_AUX {
                parents.shrink_to(REPLY_SCRATCH_RETAIN_AUX);
            }
        }
        if self.slots.len() > REPLY_SCRATCH_RETAIN_SLOTS
            && self.last_peak_slot <= REPLY_SCRATCH_RETAIN_SLOTS
        {
            self.small_streak = self.small_streak.saturating_add(1);
            if self.small_streak >= REPLY_SCRATCH_SHRINK_STREAK {
                self.slots.truncate(REPLY_SCRATCH_RETAIN_SLOTS);
                self.slots.shrink_to_fit();
                self.small_streak = 0;
            }
        } else {
            self.small_streak = 0;
        }
    }
}

thread_local! {
    static REPLY_SCRATCH: std::cell::RefCell<ReplyScratch> =
        const { std::cell::RefCell::new(ReplyScratch::new()) };
}

#[cfg(test)]
thread_local! {
    static RETIRE_FRONT_COMPACTIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static RETIRE_BACK_COMPACTIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static REPLY_PLAN_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static REPLY_PLAN_CHAIN_EXTENSIONS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    static REPLY_PLAN_INDEXED_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static REPLY_PARENT_SCAN_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_reply_parent_scan_visits() {
    REPLY_PARENT_SCAN_VISITS.with(|v| v.set(0));
}

#[cfg(test)]
pub(crate) fn reply_parent_scan_visits() -> usize {
    REPLY_PARENT_SCAN_VISITS.with(std::cell::Cell::get)
}

#[cfg(test)]
fn note_reply_parent_scan_visit() {
    REPLY_PARENT_SCAN_VISITS.with(|v| v.set(v.get().saturating_add(1)));
}

#[cfg(not(test))]
#[inline]
fn note_reply_parent_scan_visit() {}

#[cfg(test)]
pub(crate) fn reset_reply_plan_visits() {
    REPLY_PLAN_VISITS.with(|v| v.set(0));
    REPLY_PLAN_CHAIN_EXTENSIONS.with(|v| v.set(0));
    REPLY_PLAN_INDEXED_PROBES.with(|v| v.set(0));
}

#[cfg(test)]
pub(crate) fn reply_plan_visits() -> usize {
    REPLY_PLAN_VISITS.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(crate) fn reply_plan_chain_extensions() -> usize {
    REPLY_PLAN_CHAIN_EXTENSIONS.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(crate) fn reply_plan_indexed_probes() -> usize {
    REPLY_PLAN_INDEXED_PROBES.with(std::cell::Cell::get)
}

#[cfg(test)]
fn note_reply_plan_visit() {
    REPLY_PLAN_VISITS.with(|v| v.set(v.get() + 1));
}

#[cfg(not(test))]
#[inline]
fn note_reply_plan_visit() {}

#[cfg(test)]
pub(crate) fn reset_reply_scratch() {
    let _ = REPLY_SCRATCH.try_with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            scratch.gen = 0;
            scratch.small_streak = 0;
            scratch.last_peak_slot = 0;
            scratch.slots = Vec::new();
            scratch.reply_cands = Vec::new();
            scratch.spare_cands = Vec::new();
            scratch.victim_indices = Vec::new();
        }
    });
}

fn with_reply_scratch<R>(f: impl FnOnce(&mut ReplyScratch) -> R) -> Option<R> {
    REPLY_SCRATCH
        .try_with(|cell| {
            cell.try_borrow_mut().ok().map(|mut scratch| {
                let out = f(&mut scratch);
                scratch.trim_aux();
                out
            })
        })
        .ok()
        .flatten()
}

fn build_parent_set(cached: &std::collections::VecDeque<CachedPrefix>) -> SeededSlotSet {
    let (s0, s1) = cached.as_slices();
    let mut parents =
        SeededSlotSet::with_capacity_and_hasher(cached.len(), SeededSlotBuildHasher::default());
    for entry in s0.iter().chain(s1.iter()) {
        if let Some(p) = entry.parent_slot() {
            parents.insert(p);
        }
    }
    parents
}

/// The least-recently used reply leaf among `members` (deque indices) that is
/// unpinned, childless and not in `protect`: the first victim of every
/// retirement, ahead of any exact checkpoint.
///
/// Prunes against the running minimum `(last_used, seq, slot)` before checking
/// `protect` or children, avoiding any scratch touch on typical caches while
/// lazily switching to an O(N) zero-allocation generation-stamped dense parent
/// table (with seeded `HashSet` fallback for out-of-range slots) on deep runs.
pub(crate) fn reply_leaf_victim_iter(
    cached: &std::collections::VecDeque<CachedPrefix>,
    members: impl IntoIterator<Item = usize>,
    protect: &[i64],
) -> Option<usize> {
    const LINEAR_CHILD_BUDGET: usize = 4;
    let mut best: Option<(usize, (u64, u64, i64))> = None;
    let mut child_checks = 0usize;
    let mut sparse_parents: Option<SeededSlotSet> = None;

    let mut iter = members.into_iter();
    let mut run_loop = |mut scratch: Option<&mut ReplyScratch>| {
        let mut dense_gen: Option<u32> = None;
        for index in &mut iter {
            let entry = &cached[index];
            if !entry.is_reply() || entry.in_use {
                continue;
            }
            let key = (entry.last_used, entry.seq, entry.slot);
            if let Some((_, best_key)) = best {
                if key >= best_key {
                    continue;
                }
            }
            if protect.contains(&entry.slot) {
                continue;
            }
            let has_child = if child_checks < LINEAR_CHILD_BUDGET || cached.len() <= 64 {
                child_checks += 1;
                slot_has_child(cached, entry.slot)
            } else {
                match (
                    usize::try_from(entry.slot)
                        .ok()
                        .filter(|&u| u < REPLY_DENSE_SLOT_LIMIT),
                    scratch.as_deref_mut(),
                ) {
                    (Some(slot_u), Some(sc)) => {
                        let g = *dense_gen.get_or_insert_with(|| {
                            let g = sc.next_gen();
                            let (s0, s1) = cached.as_slices();
                            for other in s0.iter().chain(s1.iter()) {
                                if let Some(p) = other.parent_slot() {
                                    if let Ok(pu) = usize::try_from(p) {
                                        if pu < REPLY_DENSE_SLOT_LIMIT {
                                            sc.ensure_slot(pu).child_gen = g;
                                        }
                                    }
                                }
                            }
                            g
                        });
                        slot_u < sc.slots.len() && sc.slots[slot_u].child_gen == g
                    }
                    _ => {
                        let parents =
                            sparse_parents.get_or_insert_with(|| build_parent_set(cached));
                        parents.contains(&entry.slot)
                    }
                }
            };
            if !has_child {
                best = Some((index, key));
            }
        }
    };

    if with_reply_scratch(|sc| run_loop(Some(sc))).is_none() {
        run_loop(None);
    }
    best.map(|(index, _)| index)
}

/// The least-recently used reply leaf among `members` (deque indices) that is
/// unpinned, childless and not in `protect`: the first victim of every
/// retirement, ahead of any exact checkpoint.
pub(crate) fn reply_leaf_victim(
    cached: &std::collections::VecDeque<CachedPrefix>,
    members: &[usize],
    protect: &[i64],
) -> Option<usize> {
    reply_leaf_victim_iter(cached, members.iter().copied(), protect)
}

/// Pages currently held by unpinned childless reply leaves (the spare room
/// reply eviction can free without touching any exact checkpoint).
///
/// Keeps in-range slots (`0..REPLY_DENSE_SLOT_LIMIT`) on the O(N) dense table
/// even when mixed fixtures include out-of-range reply or parent slots, routing
/// only out-of-range entries into a lazily allocated seeded set.
fn spare_reply_leaf_pages(cached: &std::collections::VecDeque<CachedPrefix>, page: usize) -> u64 {
    if cached.is_empty() {
        return 0;
    }
    if let Some(spare) = with_reply_scratch(|scratch| {
        let g = scratch.next_gen();
        scratch.spare_cands.clear();
        scratch.overflow_cands.clear();
        if let Some(parents) = scratch.overflow_parents.as_mut() {
            parents.clear();
        }
        let (s0, s1) = cached.as_slices();
        for entry in s0.iter().chain(s1.iter()) {
            if entry.is_reply() && !entry.in_use {
                let slot = entry.slot;
                if usize::try_from(slot).is_ok_and(|u| u < REPLY_DENSE_SLOT_LIMIT) {
                    scratch.spare_cands.push((slot, entry.pages(page)));
                } else {
                    scratch.overflow_cands.push((slot, entry.pages(page)));
                }
            }
            if let Some(p) = entry.parent_slot() {
                if let Ok(pu) = usize::try_from(p) {
                    if pu < REPLY_DENSE_SLOT_LIMIT {
                        scratch.ensure_slot(pu).child_gen = g;
                        continue;
                    }
                }
                scratch
                    .overflow_parents
                    .get_or_insert_with(|| {
                        SeededSlotSet::with_hasher(SeededSlotBuildHasher::default())
                    })
                    .insert(p);
            }
        }
        let mut spare = 0u64;
        let slots = &scratch.slots;
        for &(slot, pages) in &scratch.spare_cands {
            let u = slot as usize;
            if u >= slots.len() || slots[u].child_gen != g {
                spare += pages;
            }
        }
        if !scratch.overflow_cands.is_empty() {
            if let Some(parents) = scratch.overflow_parents.as_ref() {
                for &(slot, pages) in &scratch.overflow_cands {
                    if !parents.contains(&slot) {
                        spare += pages;
                    }
                }
            } else {
                for &(_, pages) in &scratch.overflow_cands {
                    spare += pages;
                }
            }
        }
        spare
    }) {
        return spare;
    }

    let (s0, s1) = cached.as_slices();
    let mut stack_cands = [(0i64, 0u64); 32];
    let mut stack_len = 0usize;
    let mut heap_cands: Vec<(i64, u64)> = Vec::new();
    for entry in s0.iter().chain(s1.iter()) {
        if entry.is_reply() && !entry.in_use {
            let item = (entry.slot, entry.pages(page));
            if heap_cands.is_empty() && stack_len < stack_cands.len() {
                stack_cands[stack_len] = item;
                stack_len += 1;
            } else {
                if heap_cands.is_empty() {
                    heap_cands.extend_from_slice(&stack_cands[..stack_len]);
                }
                heap_cands.push(item);
            }
        }
    }
    if stack_len == 0 && heap_cands.is_empty() {
        return 0;
    }
    if heap_cands.is_empty() {
        let mut has_child_mask = 0u32;
        for entry in s0.iter().chain(s1.iter()) {
            if let Some(p) = entry.parent_slot() {
                for (i, &(slot, _)) in stack_cands[..stack_len].iter().enumerate() {
                    if slot == p {
                        has_child_mask |= 1u32 << i;
                    }
                }
            }
        }
        let mut spare = 0u64;
        for (i, &(_, pages)) in stack_cands[..stack_len].iter().enumerate() {
            if (has_child_mask & (1u32 << i)) == 0 {
                spare += pages;
            }
        }
        return spare;
    }
    let parents = build_parent_set(cached);
    heap_cands
        .into_iter()
        .filter(|(slot, _)| !parents.contains(slot))
        .map(|(_, pages)| pages)
        .sum()
}

#[cfg(test)]
thread_local! {
    static STALE_SCAN_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_stale_scan_visits() {
    STALE_SCAN_VISITS.with(|c| c.set(0));
}

#[cfg(test)]
pub(crate) fn stale_scan_visits() -> usize {
    STALE_SCAN_VISITS.with(std::cell::Cell::get)
}

/// The reply leaves a new decode-end row under `parent` supersedes: every
/// unpinned reply leaf hanging off `parent` or one of its ancestors below the
/// shared head. Those are this conversation's earlier replies the next turn
/// did not continue (its exact-P store chose an older parent), and a replay of
/// a turn the conversation already left. A head is shared by every session
/// of the harness, so the walk stops there and never retires another
/// conversation's leaf.
pub(crate) fn stale_reply_leaves(
    cached: &std::collections::VecDeque<CachedPrefix>,
    parent: i64,
) -> Vec<i64> {
    if cached.is_empty() {
        return Vec::new();
    }
    if cached.len() < u32::MAX as usize {
        if let Some(Some(result)) = with_reply_scratch(|scratch| {
            let g = scratch.next_gen();
            scratch.reply_cands.clear();
            let (s0, s1) = cached.as_slices();
            for (idx, entry) in s0.iter().chain(s1.iter()).enumerate() {
                #[cfg(test)]
                STALE_SCAN_VISITS.with(|c| c.set(c.get() + 1));
                let Ok(slot_u) = usize::try_from(entry.slot) else {
                    return None;
                };
                if slot_u >= REPLY_DENSE_SLOT_LIMIT {
                    return None;
                }
                let cell = scratch.ensure_slot(slot_u);
                if cell.first_gen != g {
                    cell.first_gen = g;
                    cell.first_idx = idx as u32;
                }
                if let Some(p) = entry.parent_slot() {
                    if entry.is_reply() && !entry.in_use {
                        scratch.reply_cands.push((entry.slot, p));
                    }
                    if let Ok(pu) = usize::try_from(p) {
                        if pu < REPLY_DENSE_SLOT_LIMIT {
                            scratch.ensure_slot(pu).child_gen = g;
                        }
                    }
                }
            }
            if scratch.reply_cands.is_empty() {
                return Some(Vec::new());
            }
            let Ok(parent_u) = usize::try_from(parent) else {
                return Some(Vec::new());
            };
            if parent_u >= scratch.slots.len() || scratch.slots[parent_u].first_gen != g {
                return Some(Vec::new());
            }
            let parent_entry = &cached[scratch.slots[parent_u].first_idx as usize];
            if parent_entry.is_head() {
                return Some(Vec::new());
            }
            scratch.slots[parent_u].path_gen = g;
            let mut current = parent_entry.parent_slot();
            for _ in 1..=cached.len() {
                let Some(slot) = current else {
                    break;
                };
                let Ok(slot_u) = usize::try_from(slot) else {
                    break;
                };
                if slot_u >= scratch.slots.len() || scratch.slots[slot_u].first_gen != g {
                    break;
                }
                let entry = &cached[scratch.slots[slot_u].first_idx as usize];
                if entry.is_head() || scratch.slots[slot_u].path_gen == g {
                    break;
                }
                scratch.slots[slot_u].path_gen = g;
                current = entry.parent_slot();
            }
            let slots = &scratch.slots;
            let mut stale = Vec::new();
            for &(cand_slot, cand_parent) in &scratch.reply_cands {
                let in_path = usize::try_from(cand_parent)
                    .ok()
                    .is_some_and(|pu| pu < slots.len() && slots[pu].path_gen == g);
                if in_path && slots[cand_slot as usize].child_gen != g {
                    stale.push(cand_slot);
                }
            }
            Some(stale)
        }) {
            return result;
        }
    }

    // Sparse fallback for negative or >= REPLY_DENSE_SLOT_LIMIT slot ids.
    let (s0, s1) = cached.as_slices();
    let mut first_slot: SeededSlotMap<usize> =
        SeededSlotMap::with_capacity_and_hasher(cached.len(), SeededSlotBuildHasher::default());
    let mut parents: SeededSlotSet =
        SeededSlotSet::with_capacity_and_hasher(cached.len(), SeededSlotBuildHasher::default());
    let mut reply_cands: Vec<(i64, i64)> = Vec::new();
    for (idx, entry) in s0.iter().chain(s1.iter()).enumerate() {
        #[cfg(test)]
        STALE_SCAN_VISITS.with(|c| c.set(c.get() + 1));
        first_slot.entry(entry.slot).or_insert(idx);
        if let Some(p) = entry.parent_slot() {
            parents.insert(p);
            if entry.is_reply() && !entry.in_use {
                reply_cands.push((entry.slot, p));
            }
        }
    }
    if reply_cands.is_empty() {
        return Vec::new();
    }
    let Some(&parent_idx) = first_slot.get(&parent) else {
        return Vec::new();
    };
    let parent_entry = &cached[parent_idx];
    if parent_entry.is_head() {
        return Vec::new();
    }
    let mut path: SeededSlotSet =
        SeededSlotSet::with_capacity_and_hasher(32, SeededSlotBuildHasher::default());
    path.insert(parent);
    let mut current = parent_entry.parent_slot();
    for _ in 1..=cached.len() {
        let Some(slot) = current else {
            break;
        };
        let Some(&entry_idx) = first_slot.get(&slot) else {
            break;
        };
        let entry = &cached[entry_idx];
        if entry.is_head() || !path.insert(slot) {
            break;
        }
        current = entry.parent_slot();
    }
    let mut stale = Vec::new();
    for (cand_slot, cand_parent) in reply_cands {
        if path.contains(&cand_parent) && !parents.contains(&cand_slot) {
            stale.push(cand_slot);
        }
    }
    stale
}

/// Indexed O(depth + reply_slots) fast path for [`stale_reply_leaves`] using
/// [`crate::serve::cache::ResidentChainIndex`]'s `slot -> deque_index`,
/// `reply_slots`, and `parent_counts` topology. Falls back to the full ring
/// scan whenever the index is unsynced or duplicate slots exist.
pub(crate) fn stale_reply_leaves_with_index(
    cached: &crate::serve::cache::CachedRing,
    index: &crate::serve::cache::ResidentChainIndex,
    parent: i64,
) -> Vec<i64> {
    if index.is_synced_to_ring(cached) && !index.has_duplicate_slots() {
        return stale_reply_leaves_fast(cached, index, parent);
    }
    stale_reply_leaves(cached, parent)
}

fn stale_reply_leaves_fast(
    cached: &crate::serve::cache::CachedRing,
    index: &crate::serve::cache::ResidentChainIndex,
    parent: i64,
) -> Vec<i64> {
    if cached.is_empty() || index.reply_slots().is_empty() {
        return Vec::new();
    }
    let parent_idx = match index.slot_deque_index(parent) {
        Some(idx) if cached.get(idx).is_some_and(|e| e.slot == parent) => idx,
        _ => return Vec::new(),
    };
    if cached[parent_idx].is_head() {
        return Vec::new();
    }
    let mut path: Vec<i64> = Vec::with_capacity(24);
    path.push(parent);
    let mut current = cached[parent_idx].parent_slot();
    for _ in 1..=cached.len() {
        let Some(slot) = current else {
            break;
        };
        let Some(idx) = index.slot_deque_index(slot) else {
            break;
        };
        let entry = &cached[idx];
        if entry.slot != slot || entry.is_head() || path.contains(&slot) {
            break;
        }
        path.push(slot);
        current = entry.parent_slot();
    }
    let mut stale = Vec::new();
    for &slot in index.reply_slots() {
        let Some(idx) = index.slot_deque_index(slot) else {
            continue;
        };
        let entry = &cached[idx];
        if entry.slot != slot || !entry.is_reply() || entry.in_use {
            continue;
        }
        if index.parent_count(slot) != 0 {
            continue;
        }
        if entry.parent_slot().is_some_and(|p| path.contains(&p)) {
            stale.push((idx, slot));
        }
    }
    stale.sort_unstable_by_key(|&(idx, _)| idx);
    stale.dedup_by_key(|&mut (_, slot)| slot);
    stale.into_iter().map(|(_, slot)| slot).collect()
}

/// Fused single-pass check computing both:
/// 1. `parent_will_fork_as_shared_head`: whether inserting reply `row` under
///    `parent` turns `parent` into a non-root shared-head boundary
///    (`had_child && (exact_children >= 3 || (exact_children == 2 && exact_child_has_child))`).
/// 2. `parent_branch_state`: the first entry matching `parent` when its span
///    equals `prompt_len`, preserving `(had_child, shared_or_forked)`.
///
/// Only when `exact_children == 2` does a second early-exit pass check whether
/// either of the two exact child slots has a grandchild; for `exact_children >= 3`
/// the predicate is already `true` and exits early without scanning grandchildren.
pub(crate) fn parent_fork_and_branch_state(
    cached: &std::collections::VecDeque<CachedPrefix>,
    parent: i64,
    row: i64,
    prompt_len: usize,
) -> (bool, Option<(bool, bool)>) {
    let (s0, s1) = cached.as_slices();
    let mut parent_had_child = false;
    let mut first_parent_seen = false;
    let mut parent_branch_state: Option<(bool, bool)> = None;
    let mut exact_children = 0usize;
    let mut exact_child_slots = [0i64; 2];

    for entry in s0.iter().chain(s1.iter()) {
        if entry.slot == parent {
            if !first_parent_seen {
                first_parent_seen = true;
                if entry.key.span() == prompt_len {
                    parent_branch_state = entry
                        .link
                        .map(|link| (link.had_child, link.shared_or_forked));
                }
            }
            if !parent_had_child && entry.link.is_some_and(|link| link.had_child) {
                parent_had_child = true;
            }
        }
        if exact_children < 3
            && entry.parent_slot() == Some(parent)
            && entry.slot != row
            && !entry.is_reply()
        {
            if exact_children < 2 {
                exact_child_slots[exact_children] = entry.slot;
            }
            exact_children += 1;
        }
        if first_parent_seen && parent_had_child && exact_children >= 3 {
            break;
        }
    }

    let parent_will_fork_as_shared_head = if !parent_had_child {
        false
    } else if exact_children >= 3 {
        true
    } else if exact_children == 2 {
        let [c0, c1] = exact_child_slots;
        s0.iter()
            .chain(s1.iter())
            .any(|grand| matches!(grand.parent_slot(), Some(p) if p == c0 || p == c1))
    } else {
        false
    };
    (parent_will_fork_as_shared_head, parent_branch_state)
}

/// Remove the first matching resident entry for each unique slot in `slots`
/// in-place without reallocating `cached`, pushing extracted entries into
/// `released` in exact `slots` order and preserving surviving deque order.
pub(crate) fn extract_reply_slots_in_place(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    slots: &[i64],
    released: &mut Vec<CachedPrefix>,
) {
    if slots.is_empty() || cached.is_empty() {
        return;
    }
    if slots.len() == 1 {
        let slot = slots[0];
        let (s0, s1) = cached.as_slices();
        if let Some(index) = s0
            .iter()
            .chain(s1.iter())
            .position(|entry| entry.slot == slot)
        {
            released.extend(cached.remove(index));
        }
        return;
    }

    /// Two-ended minimal-shift in-place compaction over `cached` for strictly
    /// ascending `victim_indices` (`len >= 2`), shifting only the shorter end
    /// (`0..=max_idx` toward front or `min_idx..len` toward back) and yielding
    /// every removed entry to `on_popped`.
    fn compact_victims_in_place(
        cached: &mut std::collections::VecDeque<CachedPrefix>,
        victim_indices: &[usize],
        mut on_popped: impl FnMut(CachedPrefix),
    ) {
        let k = victim_indices.len();
        debug_assert!(k >= 2);
        let len = cached.len();
        let min_idx = victim_indices[0];
        let max_idx = victim_indices[k - 1];
        if max_idx < len - min_idx {
            #[cfg(test)]
            RETIRE_FRONT_COMPACTIONS.with(|c| c.set(c.get() + 1));
            let mut write = max_idx + 1;
            let mut p = k;
            for read in (0..=max_idx).rev() {
                if p > 0 && read == victim_indices[p - 1] {
                    p -= 1;
                } else {
                    write -= 1;
                    if write != read {
                        cached.swap(write, read);
                    }
                }
            }
            debug_assert_eq!(write, k);
            for _ in 0..k {
                on_popped(
                    cached
                        .pop_front()
                        .expect("compacted victim present at front"),
                );
            }
        } else {
            #[cfg(test)]
            RETIRE_BACK_COMPACTIONS.with(|c| c.set(c.get() + 1));
            let mut write = min_idx;
            let mut p = 0usize;
            for read in min_idx..len {
                if p < k && read == victim_indices[p] {
                    p += 1;
                } else {
                    if write != read {
                        cached.swap(write, read);
                    }
                    write += 1;
                }
            }
            debug_assert_eq!(write, len - k);
            for _ in 0..k {
                on_popped(cached.pop_back().expect("compacted victim present at back"));
            }
        }
    }

    if slots.len() <= 16 {
        let mut unique_slots = 0usize;
        for (i, &s) in slots.iter().enumerate() {
            if !slots[..i].contains(&s) {
                unique_slots += 1;
            }
        }
        let mut matched_mask = 0u16;
        let mut victim_indices = [0usize; 16];
        let mut k = 0usize;
        let (s0, s1) = cached.as_slices();
        for (idx, entry) in s0.iter().chain(s1.iter()).enumerate() {
            if let Some(pos) = slots.iter().position(|&slot| slot == entry.slot) {
                let bit = 1u16 << pos;
                if (matched_mask & bit) == 0 {
                    matched_mask |= bit;
                    victim_indices[k] = idx;
                    k += 1;
                    if k == unique_slots {
                        break;
                    }
                }
            }
        }
        if k == 0 {
            return;
        }
        if k == 1 {
            released.extend(cached.remove(victim_indices[0]));
            return;
        }
        let mut extracted: [Option<CachedPrefix>; 16] = std::array::from_fn(|_| None);
        compact_victims_in_place(cached, &victim_indices[..k], |entry| {
            let pos = slots
                .iter()
                .position(|&slot| slot == entry.slot)
                .expect("compacted entry matches requested slot");
            extracted[pos] = Some(entry);
        });
        released.extend(extracted.into_iter().take(slots.len()).flatten());
        return;
    }

    // Large batch (`slots.len() > 16`): zero-allocation dense path when all
    // requested slots fit in `0..REPLY_DENSE_SLOT_LIMIT`, falling back to a
    // seeded SplitMix64 map for negative/out-of-range slots.
    if slots.len() < u32::MAX as usize
        && slots
            .iter()
            .all(|&s| usize::try_from(s).is_ok_and(|u| u < REPLY_DENSE_SLOT_LIMIT))
        && with_reply_scratch(|scratch| {
            let g = scratch.next_gen();
            let mut unique_slots = 0usize;
            for (pos, &s) in slots.iter().enumerate() {
                let cell = scratch.ensure_slot(s as usize);
                if cell.first_gen != g {
                    cell.first_gen = g;
                    cell.first_idx = pos as u32;
                    unique_slots += 1;
                }
            }
            scratch.victim_indices.clear();
            let (s0, s1) = cached.as_slices();
            for (idx, entry) in s0.iter().chain(s1.iter()).enumerate() {
                if let Ok(u) = usize::try_from(entry.slot) {
                    if u < scratch.slots.len() {
                        let cell = &mut scratch.slots[u];
                        if cell.first_gen == g && cell.child_gen != g {
                            cell.child_gen = g;
                            scratch.victim_indices.push(idx);
                            if scratch.victim_indices.len() == unique_slots {
                                break;
                            }
                        }
                    }
                }
            }
            let k = scratch.victim_indices.len();
            if k == 0 {
                return;
            }
            if k == 1 {
                released.extend(cached.remove(scratch.victim_indices[0]));
                return;
            }
            let mut ordered: Vec<(usize, CachedPrefix)> = Vec::with_capacity(k);
            let slot_table = &scratch.slots;
            compact_victims_in_place(cached, &scratch.victim_indices, |entry| {
                let pos = slot_table[entry.slot as usize].first_idx as usize;
                ordered.push((pos, entry));
            });
            ordered.sort_unstable_by_key(|(pos, _)| *pos);
            released.extend(ordered.into_iter().map(|(_, entry)| entry));
        })
        .is_some()
    {
        return;
    }

    let mut order: SeededSlotMap<usize> =
        SeededSlotMap::with_capacity_and_hasher(slots.len(), SeededSlotBuildHasher::default());
    for (pos, &slot) in slots.iter().enumerate() {
        order.entry(slot).or_insert(pos);
    }
    let unique_slots = order.len();
    let mut matched = vec![false; slots.len()];
    let mut victim_indices = Vec::with_capacity(unique_slots.min(cached.len()));
    let (s0, s1) = cached.as_slices();
    for (idx, entry) in s0.iter().chain(s1.iter()).enumerate() {
        if let Some(&pos) = order.get(&entry.slot) {
            if !matched[pos] {
                matched[pos] = true;
                victim_indices.push(idx);
                if victim_indices.len() == unique_slots {
                    break;
                }
            }
        }
    }
    if victim_indices.is_empty() {
        return;
    }
    if victim_indices.len() == 1 {
        released.extend(cached.remove(victim_indices[0]));
        return;
    }
    let mut ordered: Vec<(usize, CachedPrefix)> = Vec::with_capacity(victim_indices.len());
    compact_victims_in_place(cached, &victim_indices, |entry| {
        let pos = order[&entry.slot];
        ordered.push((pos, entry));
    });
    ordered.sort_unstable_by_key(|(pos, _)| *pos);
    released.extend(ordered.into_iter().map(|(_, entry)| entry));
}

/// Where the reply row's tail starts inside the lane's lease.
///
/// After the exact-P store the lease holds `pages[parent_pages..]` (the store
/// split the parent's tail off it): offset 0. An exact-P store suppressed as
/// `equal_span` left a full prefill's lease whole: offset `parent_pages`, and
/// the duplicate head returns to the pool exactly as a full-prefill chain
/// store's does. Any other shape is not a chain child of that parent.
pub(crate) fn reply_lease_offset(
    lease: &ember_core::PageLease,
    pages: &[i32],
    parent_pages: usize,
) -> Option<usize> {
    let want = pages
        .get(parent_pages)
        .map(|page| u64::from(*page as u32))?;
    if lease.pages().first() == Some(&want) {
        Some(0)
    } else if lease.pages().get(parent_pages) == Some(&want) {
        Some(parent_pages)
    } else {
        None
    }
}

/// One finished turn's decode end, as the reply store sees it.
pub(crate) struct ReplyTurn<'a> {
    /// The prompt the lane was admitted with (P).
    pub(crate) prompt: &'a [u32],
    /// The reply tokens the device consumed after it: every published token,
    /// never the pending terminal (G − 1).
    pub(crate) reply: &'a [u32],
    pub(crate) reasoning_expected: bool,
    pub(crate) cache_salt: Option<crate::prefix_cache::CacheSalt>,
    pub(crate) page_base: i64,
    /// The lane's whole page list, prompt and decode.
    pub(crate) pages: &'a [i32],
}

/// The checks a reply store passed: its key and its resident parent.
pub(crate) struct ReplyPlan {
    key: PackageIdentity,
    pub(super) parent: i64,
    parent_pages: usize,
}

/// Why a finished speculative lane stored no reply row (the `Reply.` warn
/// line's reason, and a label on `ember_reply_rows_skipped_by_reason_total`).
pub(crate) type ReplySkip = &'static str;

/// Whether a finished lane's end can key a decode-end reply row.
///
/// A device-clipped EOS ends the fed stream at `P + G`; a spent output budget
/// ends it at `P + G` or one token short, and either span is a prefix of the
/// next turn's render. A host stop string has already committed past the
/// stop, and `End::Device`/`End::Grammar` name no published end, so neither
/// can key a row.
pub(crate) fn reply_end_keeps_row(end: Option<ember_core::mtp::End>, pending_is_eos: bool) -> bool {
    match end {
        Some(ember_core::mtp::End::Stop) => pending_is_eos,
        Some(ember_core::mtp::End::Length) => true,
        None | Some(ember_core::mtp::End::Grammar | ember_core::mtp::End::Device) => false,
    }
}

/// The reply tokens a row at `consumed` holds: the exact fed prefix matching
/// the state row's snapshotted cursor (`prompt + reply == consumed`).
///
/// The device state-transfer validator (`ignition/components/state_transfer.py`
/// `_validate`) enforces strict equality `endpoint == Consumed[source]` on
/// every `restore*` (both aligned and unaligned spans). Because the decode-end
/// `snapshot*` stamps `Consumed[row] = consumed`:
///
/// - a spent budget leaves the last sample pending, so `text > fed` (the row's
///   cursor is one token *behind* the published text): keying the row at
///   `prompt + fed == consumed` is valid and restorable;
/// - a verification round that committed drafts *past* the published text
///   (`text < fed`, so `prompt + text < consumed`) cannot be restored at the
///   shorter published span — `restore*` would fail with `status 3, error 72`
///   (`error 3` in `_validate`). Skip storing the reply leaf
///   (`snapshot_boundary`) so the lane falls back cleanly to its exact-P parent.
pub(crate) fn reply_row_span(
    consumed: usize,
    prompt: usize,
    text: usize,
    _page: usize,
) -> Result<usize, ReplySkip> {
    let fed = consumed
        .checked_sub(prompt)
        .ok_or("text_is_not_the_fed_reply")?;
    if fed == 0 {
        return Ok(0);
    }
    if text < fed {
        return Err("snapshot_boundary");
    }
    Ok(fed)
}

impl Serving {
    /// Whether this boot keeps decode-end reply rows and normalises replayed
    /// replies (`--reply-continue`). It needs everything `--exact-continue`
    /// needs (the reply row ends inside a page and restores at that unaligned
    /// span) and a speculative boot: only an MTP lane's sidecar names the
    /// exact fed endpoint a finish-time snapshot can write.
    pub(crate) fn reply_continue_allowed(&self) -> bool {
        self.exact_cache_facts()
            .reply_continue_allowed(self.reply_continue, self.mtp)
    }

    /// Keep a finished speculative lane's decode end as a reply leaf under
    /// the exact-P checkpoint `publish_lane_prefix` just stored.
    ///
    /// Runs in the finalizer's success tail, after the prefix publication and
    /// before `release_lane_pages`: the snapshot reads the lane's live state
    /// row and pages, and the store takes the reply's whole pages out of the
    /// lane's lease. Every eligibility check is a rank-independent fact (the
    /// committed record, the flags, the shared cache), so every rank of a
    /// world launches the same snapshot or none.
    pub(crate) fn publish_lane_reply(&mut self, lane: &mut Live) {
        self.drain_pending_async_reply_if_needed();
        if !self.reply_continue_allowed() || lane.mtp.is_none() {
            return;
        }
        // The answer is complete and queued: end a close-delimited response
        // now, so neither the client nor the world front (which publishes a
        // lane only once every rank's socket reached EOF) waits for the
        // snapshot below (docs/1049-reply-continue.md §2, "C1 cost").
        lane.sink.end_response();
        let started = std::time::Instant::now();
        // One finished speculative turn: the row account's second age clock.
        self.turn_clock += 1;
        self.keep_lane_reply(lane);
        self.metrics.reply_snapshot_us = self
            .metrics
            .reply_snapshot_us
            .saturating_add(started.elapsed().as_micros() as u64);
    }

    /// Whether a refused decode-end reply snapshot must still be stored
    /// unverified for a cross-rank TP restore check. Under DP-EP (or single
    /// rank) the refusal is rank-local and must be discarded immediately.
    pub(crate) fn reply_snapshot_refusal_waits_for_world(&self) -> bool {
        self.world
            && self
                .rank_world()
                .is_some_and(|world| world.degree() > 1 && !world.parallelism().is_dp_ep())
    }

    /// Opportunistically return stale reply leaves hanging off `parent` or its
    /// ancestors below the shared head via the O(depth + reply_slots) indexed
    /// fast path when `resident_chain_index` is already synced and
    /// duplicate-free, falling back directly to `stale_reply_leaves` without
    /// triggering an O(N) `ResidentChainIndex::rebuild` when unsynced.
    pub(crate) fn stale_reply_leaves_indexed(&self, parent: i64) -> Vec<i64> {
        stale_reply_leaves_with_index(&self.cached, &self.resident_chain_index, parent)
    }

    fn keep_lane_reply(&mut self, lane: &mut Live) {
        let (consumed, parent_span) = match self.reply_endpoint(lane) {
            Ok(endpoint) => endpoint,
            Err(reason) => {
                let _ = self.reply_skip_endpoint(lane.slot, reason);
                return;
            }
        };
        if !self.deterministic && !self.reply_continue_gate.should_store() {
            return self.reply_skip_quiet("unused_backoff");
        }
        let text = match lane.mtp.as_ref() {
            Some(sidecar) => sidecar.lane.text.clone(),
            None => return,
        };
        // The row holds the exact fed reply up to `consumed`: a budget-capped
        // lane can publish one token beyond the committed cursor (`text > fed`),
        // which clips cleanly to `fed` (`prompt + fed == consumed`). If the
        // device cursor advanced past the published text (`text < fed`), skip
        // storing because `restore*` requires strict `endpoint == consumed`.
        let fed = match reply_row_span(
            consumed,
            lane.ids.len(),
            text.len(),
            self.page_tokens.max(1),
        ) {
            Ok(fed) => fed,
            Err(reason) => return self.reply_skip(lane.slot, reason),
        };
        let reply = &text[..fed];
        let turn = ReplyTurn {
            prompt: &lane.ids,
            reply,
            reasoning_expected: lane.reasoning_expected,
            cache_salt: lane.cache_salt,
            page_base: lane.resume.page_base,
            pages: &lane.pages,
        };
        let plan = match self.reply_plan(&turn, parent_span) {
            Ok(plan) => plan,
            Err(reason) => return self.reply_skip(lane.slot, reason),
        };
        let stale = self.stale_reply_leaves_indexed(plan.parent);
        self.retire_reply_slots(&stale, "superseded");
        let Some(row) = self.reply_row(Some(plan.parent)) else {
            return self.reply_skip(lane.slot, "no_free_row");
        };
        // A virtual Ember row stages through a package transfer row: the
        // snapshot graph addresses pool rows only (`--snapshot-overflow`).
        let scratch = match self.overflow_scratch_for_store(row) {
            Some(scratch) => Some(scratch),
            None if self.overflow_virtual(row) => return self.reply_skip(lane.slot, "no_scratch"),
            None => None,
        };
        self.reserved_snapshots.insert(row);
        let verified = match self.launch_reply_snapshot(lane, row, scratch, consumed) {
            Ok(None) => true,
            Ok(Some(refusal)) => {
                if !self.reply_snapshot_refusal_waits_for_world() {
                    self.reserved_snapshots.remove(&row);
                    self.metrics.reply_rows_refused += 1;
                    serve_err!(
                        "[  warn  ] Reply.   lane {} row {row} refused its decode-end \
                         snapshot at {consumed}: {refusal} ({} refused)",
                        lane.slot,
                        self.metrics.reply_rows_refused
                    );
                    if let Some(scratch) = scratch {
                        self.overflow_release_scratch(scratch);
                    }
                    return self.reply_skip(lane.slot, "refused");
                }
                // A world stores on every rank: one rank's refusal is not a
                // world fact here, and diverging caches would diverge the
                // next admission. The restore-time check is world-coordinated.
                serve_err!(
                    "[  warn  ] Reply.   lane {} row {row} decode-end snapshot at {consumed} \
                     read refused on this rank ({refusal}); stored, the restore check decides",
                    lane.slot
                );
                false
            }
            Err(error) => {
                self.reserved_snapshots.remove(&row);
                serve_err!(
                    "[  warn  ] Reply.   lane {} row {row} decode-end snapshot failed: {error:#}",
                    lane.slot
                );
                if let Some(scratch) = scratch {
                    self.overflow_release_scratch(scratch);
                }
                return self.reply_skip(lane.slot, "launch");
            }
        };
        if let Some(scratch) = scratch {
            self.overflow_release_scratch(scratch);
        }
        let stored = self.store_reply_row(row, &turn, plan, lane.pool_lease.as_mut());
        self.reserved_snapshots.remove(&row);
        if let Err(reason) = stored {
            self.reply_skip(lane.slot, reason);
        } else {
            self.note_session_slot(lane.session.as_deref(), lane.cache_salt, row);
            if verified {
                self.stamp_snapshot_writer(row, lane.slot, lane.resume.generation);
            }
        }
    }

    /// The committed device cursor and the resident parent span this render
    /// can extend. The parent is normally P. A cold first turn can instead
    /// have deliberately checkpointed the shared head without losing the
    /// renderer's evidence that the next turn reproduces P.
    pub(crate) fn reply_endpoint(&self, lane: &Live) -> Result<(usize, usize), ReplySkip> {
        let sidecar = lane.mtp.as_ref().ok_or("dense")?;
        let parent_span = if lane.exact_end_ok {
            lane.ids.len()
        } else if lane.cold_reply_head
            && lane.session_boundary > 0
            && lane.session_boundary < lane.ids.len()
            && lane.cache_boundary == lane.session_boundary
        {
            lane.session_boundary
        } else {
            return Err("no_render_evidence");
        };
        if lane.failure.is_some() || lane.gone {
            return Err("ended_early");
        }
        if lane.state_arm != StateArm::Speculative {
            return Err("dense_arm");
        }
        // A terminal id the device clipped at, or a spent output budget: the
        // device marked the lane finished, so a round queued behind it
        // executed no transition. A host stop string ends the lane after the
        // device committed past it, and a bare device finish names no
        // published end.
        if sidecar.host_stopped {
            return Err("host_stop");
        }
        let pending_is_eos = sidecar
            .lane
            .pending
            .is_some_and(|token| sidecar.limits.eos_ids.contains(&token));
        if !reply_end_keeps_row(sidecar.lane.end, pending_is_eos) {
            return Err("not_a_terminal_stop");
        }
        // `admission_eos_count = 0` commits stop ids as ordinary tokens.
        if lane.eos.ignore_eos || lane.eos.min_tokens > 0 {
            return Err("eos_policy");
        }
        let consumed = sidecar.lane.snapshot_point();
        let prompt = lane.ids.len();
        if consumed <= prompt {
            return Err("text_is_not_the_fed_reply");
        }
        if !self.has_snapshot_ring() {
            return Err("no_ring");
        }
        if self.context_dead || self.abandoned_launch {
            return Err("device");
        }
        // `finish_lane` already fenced this lane's own staged successor and
        // queued round; anything still pending names other lanes' launches.
        if self.spec_staged.is_some()
            || self.spec_queue.round.is_some()
            || self.dense_inflight.is_some()
        {
            return Err("pipeline_busy");
        }
        // A budget-capped lane may have one pending published token beyond
        // `consumed` (`text > fed`), which clips cleanly to `prompt + fed ==
        // consumed`. If `consumed` advanced past the published text (`text <
        // fed`), `restore*` refuses any shorter endpoint with `status 3, error
        // 72`, so reject with `snapshot_boundary` instead of storing a poisoned
        // reply leaf.
        reply_row_span(
            consumed,
            prompt,
            sidecar.lane.text.len(),
            self.page_tokens.max(1),
        )?;
        Ok((consumed, parent_span))
    }

    /// Key the complete fed endpoint, even when a cold first turn checkpointed
    /// the shared head instead of P. Only an immutable head of the same
    /// lineage may parent such a row: no arbitrary shorter-boundary fallback.
    pub(crate) fn reply_plan(
        &self,
        turn: &ReplyTurn<'_>,
        parent_span: usize,
    ) -> Result<ReplyPlan, ReplySkip> {
        let boot = self.prefix_boot.as_ref().ok_or("no_boot")?;
        let span = turn.prompt.len() + turn.reply.len();
        if boot.unknown_reason().is_some() || span == 0 {
            return Err("key");
        }
        let mut fed = Vec::with_capacity(span);
        fed.extend_from_slice(turn.prompt);
        fed.extend_from_slice(turn.reply);
        let key = boot.key_with_salt(
            fed,
            prefix_render(turn.reasoning_expected, &self.render),
            turn.cache_salt,
        );
        let fed_slice = key.prefix.tokens.as_slice();
        let page = self.page_tokens.max(1);
        let matches_parent = |entry: &CachedPrefix| {
            entry.in_chain()
                && !entry.poisoned
                && entry.lease.is_some()
                && entry.arm == StateArm::Speculative
                && entry.key.span() == parent_span
                && (parent_span == turn.prompt.len()
                    || (parent_span < turn.prompt.len() && entry.is_head()))
                && same_session_lineage(entry, &key, fed_slice)
        };
        const REPLY_PARENT_INDEX_MIN_RING: usize = 64;
        let mut parent = self.cached.front().filter(|&entry| {
            note_reply_plan_visit();
            note_reply_parent_scan_visit();
            matches_parent(entry)
        });
        let mut indexed_parent_checked = false;
        if parent.is_none()
            && self.cached.len() > REPLY_PARENT_INDEX_MIN_RING
            && parent_span == turn.prompt.len()
            && parent_span > 0
            && self
                .resident_chain_index
                .is_synced_to_ring_for_page(&self.cached, page)
            && !self.resident_chain_index.has_duplicate_slots()
        {
            let prompt_blocks = parent_span / page;
            if prompt_blocks > 0 {
                let prompt_chain = crate::prompt_token_cache::PromptTokenCache::chain_for_mutex(
                    &self.prompt_tokens,
                    turn.prompt,
                    page,
                    key.domain_digest(),
                );
                if prompt_chain.block_tokens() == page
                    && prompt_chain.domain() == key.domain_digest()
                    && prompt_chain.blocks() == prompt_blocks
                {
                    let mut best: Option<usize> = None;
                    let indexed = self.resident_chain_index.for_each_endpoint_match(
                        &self.cached,
                        page,
                        &prompt_chain.hashes()[prompt_blocks - 1],
                        |idx| {
                            note_reply_plan_visit();
                            note_reply_parent_scan_visit();
                            let entry = &self.cached[idx];
                            if best.is_none_or(|best_idx| idx < best_idx) && matches_parent(entry) {
                                best = Some(idx);
                            }
                        },
                    );
                    if indexed {
                        indexed_parent_checked = true;
                        if let Some(idx) = best {
                            parent = Some(&self.cached[idx]);
                        }
                    }
                }
            }
        }
        let parent = match parent {
            Some(entry) => entry,
            None if indexed_parent_checked => return Err("no_exact_parent"),
            None => self
                .cached
                .iter()
                .skip(1)
                .find(|&entry| {
                    note_reply_plan_visit();
                    note_reply_parent_scan_visit();
                    matches_parent(entry)
                })
                .ok_or("no_exact_parent")?,
        };
        let mut equal_span = false;
        let mut indexed_equal_check = false;
        // Stale, duplicate-slot, or wrong-width index falls straight to the
        // original full scan with zero chain extension/hashing overhead.
        if self
            .resident_chain_index
            .is_synced_to_ring_for_page(&self.cached, page)
            && !self.resident_chain_index.has_duplicate_slots()
        {
            if let Some(parent_chain) = parent.chain.as_deref() {
                let span_blocks = span / page;
                let domain = key.domain_digest();
                if span_blocks > 0
                    && parent_chain.block_tokens() == page
                    && parent_chain.domain() == domain
                    && parent_chain.covered_tokens() <= parent.key.span()
                    && parent.key.span() <= fed_slice.len()
                {
                    #[cfg(test)]
                    REPLY_PLAN_CHAIN_EXTENSIONS.with(|v| v.set(v.get() + 1));
                    if let Some(live_chain) = parent_chain.extend(fed_slice) {
                        if live_chain.blocks() == span_blocks {
                            #[cfg(test)]
                            REPLY_PLAN_INDEXED_PROBES.with(|v| v.set(v.get() + 1));
                            indexed_equal_check =
                                self.resident_chain_index.for_each_endpoint_match(
                                    &self.cached,
                                    page,
                                    &live_chain.hashes()[span_blocks - 1],
                                    |idx| {
                                        note_reply_plan_visit();
                                        let entry = &self.cached[idx];
                                        if entry.key.span() == span
                                            && same_session_lineage(entry, &key, fed_slice)
                                        {
                                            equal_span = true;
                                        }
                                    },
                                );
                        }
                    }
                }
            }
        }
        if !indexed_equal_check {
            equal_span = self.cached.iter().any(|entry| {
                note_reply_plan_visit();
                entry.key.span() == span && same_session_lineage(entry, &key, fed_slice)
            });
        }
        if equal_span {
            return Err("equal_span");
        }
        Ok(ReplyPlan {
            parent: parent.slot,
            parent_pages: parent.stored_pages,
            key,
        })
    }

    /// Store the reply row `row` (already written) as a reply leaf under
    /// `plan.parent`, taking its tail pages out of `lease`.
    pub(crate) fn store_reply_row(
        &mut self,
        row: i64,
        turn: &ReplyTurn<'_>,
        plan: ReplyPlan,
        lease: Option<&mut ember_core::PageLease>,
    ) -> Result<(), ReplySkip> {
        let capacity_pages = self.prefix_boot.as_ref().ok_or("no_boot")?.capacity_pages;
        let lease = lease.ok_or("no_lease")?;
        let lease_offset =
            reply_lease_offset(lease, turn.pages, plan.parent_pages).ok_or("lease_shape")?;
        let page = self.page_tokens.max(1);
        let whole = plan.key.span() / page;
        let page_ids = turn.pages.get(..whole).ok_or("lease_too_short")?.to_vec();
        let budget = CHECKPOINTS_PER_CONVERSATION + 1;
        // Run the read-only insertion precheck once here so `capacity_pages`
        // keeps its exact pre-`budget` refusal precedence without rescanning
        // `self.cached` inside `insert_reply_checkpoint_releasing_with_victims_chain_and_share`.
        let precheck = cache::precheck_checkpoint_insert_at(
            &self.cached,
            row,
            Some(plan.parent),
            capacity_pages,
            page,
            budget,
        );
        // The capacity victims a store takes are leaves, reply leaves first:
        // refuse a reply whose pages only an exact leaf's eviction would make
        // room for, so a reply never costs an exact checkpoint its pages.
        if let Some(capacity) = capacity_pages {
            let owned = whole.saturating_sub(plan.parent_pages) as u64;
            let resident = precheck.resident_pages;
            if resident.saturating_add(owned) > capacity {
                let spare = spare_reply_leaf_pages(&self.cached, page);
                if resident.saturating_sub(spare).saturating_add(owned) > capacity {
                    return Err("page_capacity");
                }
            }
        }
        // The budget: a conversation's branch holds at most
        // `CHECKPOINTS_PER_CONVERSATION` exact boundaries, so this leaf fits
        // the `+ 1` below without a retirement. A branch already over that
        // (a continued leaf whose fold was refused stays an exact boundary)
        // would make the budget retire an exact entry for a reply row, which
        // the invariant forbids unless the retirement finds a reply leaf of
        // its own; refuse the store instead and let the lane run without one.
        // A new reply row can flip `plan.parent.link.shared_or_forked` from
        // `false` to `true` when `plan.parent.link.had_child` is already set,
        // turning `plan.parent` into a non-root shared-head boundary so the
        // reply starts a fresh 1-entry branch. Because the incoming row is
        // itself a reply (`is_reply() == true`), it does NOT increment
        // `exact_children` or add a child under any exact child of
        // `plan.parent`, so the post-insert shared-head rule matches
        // `cache.rs::is_shared_head` / `index.rs::dense_is_shared_boundary`:
        // `exact_children >= 3 || (exact_children >= 2 && exact_child_has_child)`.
        let (parent_will_fork_as_shared_head, parent_branch_state) =
            parent_fork_and_branch_state(&self.cached, plan.parent, row, turn.prompt.len());
        if !parent_will_fork_as_shared_head
            && !cache::branch_fits_budget(&self.cached, plan.parent, CHECKPOINTS_PER_CONVERSATION)
        {
            if let Some(branch) = cache::chain_branch_root(&self.cached, plan.parent) {
                let members = cache::chain_branch_members(&self.cached, branch);
                if members.len() + 1 > CHECKPOINTS_PER_CONVERSATION + 1
                    && reply_leaf_victim(&self.cached, &members, &[]).is_none()
                {
                    return Err("budget");
                }
            }
        }
        let now_ms = self.cache_now_ms();
        let mut released = Vec::new();
        let mut victims = Vec::new();
        let mut dropped_prefix_share: Option<ember_core::PageLease> = None;
        let outcome = cache::insert_reply_checkpoint_releasing_with_victims_chain_and_share(
            &mut self.cached,
            self.page_tokens,
            capacity_pages,
            Some(&self.continuations),
            now_ms,
            plan.key,
            row,
            Some(plan.parent),
            turn.page_base,
            page_ids,
            Some(lease),
            lease_offset,
            turn.pages.len(),
            StateArm::Speculative,
            // The reply leaf is not a turn boundary the budget should merge
            // an exact checkpoint for.
            budget,
            &mut self.prefix_seq,
            &mut self.prefix_hook,
            &mut released,
            &mut victims,
            None,
            Some(&mut dropped_prefix_share),
            precheck,
        );
        // A reply under its own turn prompt isn't a fork. Directly under a
        // cold shared head it *is* a new conversation branch: keep the
        // insertion's flags, including when a second such branch arrives.
        if let Some((had_child, shared_or_forked)) = parent_branch_state {
            self.cached.mutate_metadata_by_slot(
                plan.parent,
                &mut self.resident_chain_index,
                |entry| {
                    if let Some(link) = entry.link.as_mut() {
                        link.had_child = had_child;
                        link.shared_or_forked = shared_or_forked;
                    }
                },
            );
        }
        // A reply store's releases are reply-driven: they are the account's
        // reply rows and, if any exact or head row with a hit ever left here,
        // a named breach of the displacement invariant (the guards above make
        // that impossible; the counter is the replay's per-window witness).
        self.note_row_releases(&victims);
        self.note_row_releases(&released);
        self.note_reply_displacement(&victims);
        self.note_reply_displacement(&released);
        self.park_policy_victims(&mut victims);
        self.clear_released_entries_caused(victims, "reply_budget");
        self.clear_released_entries_caused(released, "reply_budget");
        if let Some(share) = dropped_prefix_share {
            self.release_leased_pages(share);
        }
        if outcome != StoreOutcome::Stored {
            return Err(outcome.code());
        }
        if let Some(link) = self
            .cached
            .iter_mut()
            .find(|entry| entry.slot == row)
            .and_then(|entry| entry.link.as_mut())
        {
            link.reply = true;
            // The row account's stamps: this leaf's age zero is now.
            link.stored_alloc = self.ring_alloc_clock;
            link.stored_turns = self.turn_clock;
        }
        self.metrics.reply_rows_stored += 1;
        self.metrics.reply_tokens_stored += turn.reply.len() as u64;
        self.reply_continue_gate.record_store();
        self.sync_wide_parked_checkpoints_if_dirty();
        Ok(())
    }

    /// Structurally expected endpoint skip reasons (e.g. thinking-mode turns
    /// without exact-end render evidence, client disconnects, host stop
    /// strings, or dense lanes) that should not spam synchronous stderr
    /// `[  warn  ]` lines on every finished request while still being counted
    /// accurately in `ember_reply_rows_skipped_by_reason_total`.
    pub(super) fn reply_skip_is_expected(reason: ReplySkip) -> bool {
        matches!(
            reason,
            "no_render_evidence"
                | "ended_early"
                | "dense"
                | "dense_arm"
                | "host_stop"
                | "not_a_terminal_stop"
                | "eos_policy"
        )
    }

    /// Record a `reply_endpoint` skip, suppressing repeat synchronous stderr
    /// warning lines after the first occurrence for structurally expected
    /// non-error reasons (`Refs #2334`). Returns whether a log line was emitted.
    pub(super) fn reply_skip_endpoint(&mut self, slot: i64, reason: ReplySkip) -> bool {
        let prev = self
            .metrics
            .reply_skips_by_reason
            .get(reason)
            .copied()
            .unwrap_or(0);
        self.reply_skip_quiet(reason);
        if Self::reply_skip_is_expected(reason) {
            if prev == 0 {
                serve_err!(
                    "[  info  ] Reply.   lane {slot} keeps no decode-end row: {reason} \
                     (suppressing repeat logs; tracked in ember_reply_rows_skipped_by_reason_total)"
                );
                return true;
            }
            return false;
        }
        serve_err!(
            "[  warn  ] Reply.   lane {slot} keeps no decode-end row: {reason} ({} skipped)",
            self.metrics.reply_rows_skipped
        );
        true
    }

    pub(super) fn reply_skip_quiet(&mut self, reason: ReplySkip) {
        self.metrics.reply_rows_skipped += 1;
        *self
            .metrics
            .reply_skips_by_reason
            .entry(reason)
            .or_insert(0) += 1;
    }

    fn reply_skip(&mut self, slot: i64, reason: ReplySkip) {
        self.reply_skip_quiet(reason);
        serve_err!(
            "[  warn  ] Reply.   lane {slot} keeps no decode-end row: {reason} ({} skipped)",
            self.metrics.reply_rows_skipped
        );
    }

    /// Count the reply leaves among `entries` (removed from the cache by
    /// `reason`) before the caller releases them, and the row-eviction
    /// account for every chain entry among them.
    pub(crate) fn note_reply_releases(&mut self, entries: &[CachedPrefix], reason: &'static str) {
        for _ in entries.iter().filter(|entry| entry.is_reply()) {
            self.prefix_hook.reply_evicted(reason);
        }
        self.note_row_releases(entries);
    }

    /// The row-eviction account for `entries` (removed from the cache): every
    /// chain row that left under pressure, by kind, hit status and age
    /// (`ember_prefix_rows_evicted_total{kind}` and the replay's histograms).
    /// Ownership invalidations that merely overwrite bytes do not call this.
    pub(crate) fn note_row_releases(&mut self, entries: &[CachedPrefix]) {
        for entry in entries {
            self.trailing_anchor_gate.forget_slot(entry.slot);
            let Some(kind) = entry.row_kind() else {
                continue;
            };
            let ever_hit = entry.was_hit();
            let age = entry.row_age(self.ring_alloc_clock, self.turn_clock);
            self.prefix_hook.row_released(kind, ever_hit);
            super::metrics::RowReleaseAges::record(
                &mut self.metrics.row_release_ages,
                kind,
                ever_hit,
                age,
            );
            // The invariant: a reply row never displaces a prefix row that
            // has been hit. Every reply-driven release site guards this; a
            // released hit exact/head row here means a path lost its guard,
            // so the caller names the displacement.
        }
    }

    /// Count a reply-driven release of a hit exact or head row: the invariant
    /// `reply_row_displacements` breach the replay asserts per window.
    fn note_reply_displacement(&mut self, entries: &[CachedPrefix]) {
        for entry in entries {
            if !entry.is_reply() && entry.row_kind().is_some() && entry.was_hit() {
                self.reply_row_displacements += 1;
            }
        }
    }

    /// Remove the named reply leaves and clear their bytes. `reason` is the
    /// `ember_reply_rows_evicted_total` label.
    pub(crate) fn retire_reply_slots(&mut self, slots: &[i64], reason: &'static str) {
        if slots.is_empty() {
            return;
        }
        let mut released = Vec::with_capacity(slots.len());
        extract_reply_slots_in_place(&mut self.cached, slots, &mut released);
        for _ in 0..released.len() {
            self.prefix_hook.evicted();
            self.prefix_hook.reply_evicted(reason);
        }
        self.note_row_releases(&released);
        // A superseded reply is intentionally forgotten, not under pressure.
        // Copying it here would add DMA to an ordinary turn's finish.
        if matches!(reason, "ring" | "reply_row") {
            self.park_policy_victims(&mut released);
        }
        self.clear_released_entries_caused(released, "reply_replaced");
    }

    /// A hit admitted from the reply leaf at `leaf`: the leaf takes over the
    /// row of the exact end it extends. That parent (`P_k`) is merged into
    /// the leaf (`P_k + G − 1`), which absorbs its lease, hangs from its
    /// parent and is an ordinary exact boundary from now on. The parent's row
    /// is free before this turn allocates its own destination row, so the
    /// continued turn holds the rows `--exact-continue` would: one restore
    /// source and one destination.
    ///
    /// Only a full ring takes the row over. While a free row is left the
    /// leaf's extra row costs no other entry anything, and the finish-time
    /// fold keeps `P_k`, which a re-send of turn k restores exactly; after a
    /// takeover that re-send restores the previous boundary and prefills
    /// turn k's new messages.
    ///
    /// The parent stays when merging it would lose a boundary a later
    /// request can still need or touch a reader: pinned, shared, poisoned, a
    /// head, the branch root (a ladder's warm pass replays first turns, the
    /// rule `reclaim_interior_row` keeps), a fork, or a parent a restore has
    /// admitted from since the leaf was stored — the invariant "a reply row
    /// never displaces a prefix row that has been hit": a request came back
    /// for `P_k` itself while the reply row was resident, so merging it would
    /// make that request's next re-send restore the previous boundary. A hit
    /// older than the leaf (turn k's own row-reuse extension, which counts as
    /// a hit) is the history `reclaim_interior_row` ignores too: merging such
    /// a parent is the interior reclaim `--exact-continue` does, paid by the
    /// continued (now hit) leaf, not by a speculative reply row. The
    /// finish-time fold (`fold_continued_reply`) is then the fallback. Every
    /// check is a cache fact, so every rank of a world takes the same
    /// decision.
    pub(crate) fn take_over_continued_reply(&mut self, leaf: i64) -> bool {
        if !self.reply_continue_allowed() || self.overflow.is_some() {
            return false;
        }
        // `--snapshot-overflow` (checked above): a continued leaf holds a
        // virtual Ember row, so no package row is freed by merging the
        // parent — the finish-time fold is the only continue path, and it
        // releases the Ember row.
        if self.free_ring_row().is_some() {
            return false;
        }
        let Some(entry) = self.cached_entry_by_slot(leaf) else {
            return false;
        };
        if !entry.is_reply() || entry.shared_readers > 0 {
            return false;
        }
        let Some(parent) = entry.parent_slot() else {
            return false;
        };
        let leaf_seq = entry.seq;
        if crate::serve::cache::chain_branch_root(&self.cached, leaf) == Some(parent)
            || self.reserved_snapshots.contains(&parent)
            || self
                .cached_entry_by_slot_matching(parent, |entry| {
                    !entry.in_use
                        && entry.shared_readers == 0
                        && !entry.poisoned
                        && !entry.row_reuse_inflight
                        && !entry.is_head()
                        && entry.last_used <= leaf_seq
                })
                .is_none()
        {
            return false;
        }
        if self
            .pinned_anchor_protected_slots()
            .is_some_and(|pins| pins.contains(&parent))
        {
            return false;
        }
        let mut released = Vec::new();
        let merged = merge_interior_slot(&mut self.cached, parent, &mut released);
        self.note_row_releases(&released);
        self.reply_row_displacements += released
            .iter()
            .filter(|entry| !entry.is_reply() && entry.last_used > leaf_seq)
            .count() as u64;
        self.clear_released_entries_caused(released, "reply_takeover");
        if merged {
            self.metrics.reply_rows_taken_over += 1;
        }
        merged
    }

    /// Fold a reply leaf a finished turn continued into that turn's exact
    /// end, its only child: the child absorbs the leaf's pages and hangs from
    /// the exact-P entry again. The fallback for a continued leaf that could
    /// not take over its parent's row at admission
    /// (`take_over_continued_reply`): the chain is then `P_k → P_k+1`, the
    /// shape `--exact-continue` keeps, so the reply costs no row and no slot
    /// of the per-conversation budget once the turn ends; a replay of either
    /// turn still restores its exact end. A leaf with a reader or a second
    /// child stays an ordinary boundary.
    pub(crate) fn fold_continued_reply(&mut self, slot: i64, extra_child: bool) -> bool {
        if self
            .pinned_anchor_protected_slots()
            .is_some_and(|pins| pins.contains(&slot))
        {
            return false;
        }
        let mut released = Vec::new();
        let fast = !extra_child
            && self.cached.len() >= 2
            && self.cached[0].slot != slot
            && self.cached[0].parent_slot() == Some(slot)
            && self.cached[1].slot == slot
            && !self.cached[1].poisoned
            && !self.cached[1].in_use
            && self.cached[1].shared_readers == 0
            && self.cached[1]
                .link
                .is_some_and(|link| link.had_child && !link.shared_or_forked);
        let merged = if fast {
            cache::merge_interior_indices(&mut self.cached, 1, 0, &mut released)
        } else {
            cache::merge_idle_interior_slot(&mut self.cached, slot, &mut released)
        };
        // The row account before the flag clear below: the folded leaf was a
        // reply leaf, and it was continued (that is why it folds), so the
        // account records a used reply row freed, not a lost one.
        self.note_row_releases(&released);
        if merged {
            self.metrics.reply_rows_folded += 1;
            // The folded leaf lives on in its child's span and lease: its row
            // is free, but no reply was lost, so it is no reply eviction.
            for entry in &mut released {
                if let Some(link) = entry.link.as_mut() {
                    link.reply = false;
                }
            }
        }
        self.clear_released_entries_caused(released, "reply_fold");
        merged
    }
}

#[cfg(test)]
std::thread_local! {
    static FOLD_SCAN_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn note_fold_scan_entry() {
    FOLD_SCAN_ENTRIES.with(|c| c.set(c.get() + 1));
}

#[cfg(test)]
pub(crate) fn reset_fold_scan_entries() {
    FOLD_SCAN_ENTRIES.with(|c| c.set(0));
}

#[cfg(test)]
pub(crate) fn fold_scan_entries() -> usize {
    FOLD_SCAN_ENTRIES.with(|c| c.get())
}

/// Stack-backed occupancy bitset for package snapshot rings: covers up to 256
/// ring rows with zero heap allocations and falls back to a heap word vector
/// for wider rings.
enum RingBitset {
    Inline([u64; 4]),
    Heap(Vec<u64>),
}

impl RingBitset {
    #[inline]
    fn new(bits: usize) -> Self {
        let words = bits.div_ceil(64);
        if words <= 4 {
            Self::Inline([0u64; 4])
        } else {
            Self::Heap(vec![0u64; words])
        }
    }

    #[inline]
    fn words(&self) -> &[u64] {
        match self {
            Self::Inline(w) => w,
            Self::Heap(v) => v,
        }
    }

    #[inline]
    fn words_mut(&mut self) -> &mut [u64] {
        match self {
            Self::Inline(w) => w,
            Self::Heap(v) => v,
        }
    }

    #[inline]
    fn mark(&mut self, idx: usize) {
        self.words_mut()[idx >> 6] |= 1u64 << (idx & 63);
    }

    /// Scan bit indices in `lo..hi` for the lowest clear bit matching `pred`.
    #[inline]
    fn find_clear_in_range(
        &self,
        lo: usize,
        hi: usize,
        mut pred: impl FnMut(usize) -> bool,
    ) -> Option<usize> {
        if lo >= hi {
            return None;
        }
        let words = self.words();
        let first_word = lo >> 6;
        let last_word = (hi - 1) >> 6;
        for (word_idx, &word) in words
            .iter()
            .enumerate()
            .skip(first_word)
            .take(last_word - first_word + 1)
        {
            let mut free = !word;
            if word_idx == first_word {
                free &= u64::MAX << (lo & 63);
            }
            if word_idx == last_word {
                let end_bit = hi - (word_idx << 6);
                if end_bit < 64 {
                    free &= (1u64 << end_bit) - 1;
                }
            }
            let base = word_idx << 6;
            while free != 0 {
                let bit = free.trailing_zeros() as usize;
                let idx = base + bit;
                if pred(idx) {
                    return Some(idx);
                }
                free &= free - 1;
            }
        }
        None
    }

    /// Search circularly from `start` over `0..span` for the first clear bit
    /// accepted by `pred`.
    #[inline]
    fn find_clear_from(
        &self,
        span: usize,
        start: usize,
        mut pred: impl FnMut(usize) -> bool,
    ) -> Option<usize> {
        self.find_clear_in_range(start, span, &mut pred)
            .or_else(|| self.find_clear_in_range(0, start, &mut pred))
    }
}

/// Outcome of the post-launch overflow copy and single serving-stream fence in
/// [`Serving::launch_reply_snapshot`].
#[derive(Debug, PartialEq, Eq)]
enum ReplySnapshotStreamOutcome<E> {
    /// The snapshot graph and optional overflow copy both completed on the
    /// serving stream and any Engram delivery finished cleanly.
    Ok,
    /// `enqueue_overflow_copy` or `finish_engram` returned an error AFTER the
    /// serving stream was proven drained (`prefill_upload.synced()` ran).
    ErrSynced(E),
    /// The serving stream was NOT proven drained (shutdown skipped recovery or
    /// `sync_stream` itself failed): `prefill_upload` must remain unsynced and
    /// `abandoned_launch` must be raised so nothing reuses the stream or pages.
    ErrAbandoned(E),
}

/// Orchestrate the post-launch overflow copy and single serving-stream fence
/// for a reply snapshot.
///
/// When `has_overflow_scratch` is true, `enqueue_overflow_copy` runs
/// immediately after the snapshot launch on the same serving stream and BEFORE
/// the single `sync_stream` fence — collapsing two sequential
/// `cuStreamSynchronize` stalls into one while preserving strict stream order.
///
/// If `enqueue_overflow_copy` fails AFTER the snapshot graph has already been
/// launched on the stream, we still attempt the stream fence (unless shutdown
/// was requested) and finish any Engram delivery before returning the copy
/// error, so the caller cannot release the scratch row or lane pages while the
/// launched snapshot graph is still executing on the device.
#[allow(clippy::too_many_arguments)]
fn finish_reply_snapshot_stream<Ctx, E>(
    ctx: &mut Ctx,
    has_overflow_scratch: bool,
    has_engram_ticket: bool,
    enqueue_overflow_copy: impl FnOnce(&mut Ctx) -> std::result::Result<(), E>,
    shutdown_requested: impl FnOnce() -> bool,
    sync_stream: impl FnOnce(&mut Ctx) -> std::result::Result<(), E>,
    on_synced: impl FnOnce(&mut Ctx),
    finish_engram: impl FnOnce(&mut Ctx) -> std::result::Result<(), E>,
) -> ReplySnapshotStreamOutcome<E> {
    let copy_result = if has_overflow_scratch {
        enqueue_overflow_copy(ctx)
    } else {
        Ok(())
    };
    if let Err(copy_err) = copy_result {
        if !shutdown_requested() && sync_stream(ctx).is_ok() {
            on_synced(ctx);
            if has_engram_ticket {
                let _ = finish_engram(ctx);
            }
            return ReplySnapshotStreamOutcome::ErrSynced(copy_err);
        }
        return ReplySnapshotStreamOutcome::ErrAbandoned(copy_err);
    }
    if let Err(sync_err) = sync_stream(ctx) {
        return ReplySnapshotStreamOutcome::ErrAbandoned(sync_err);
    }
    on_synced(ctx);
    if has_engram_ticket {
        if let Err(engram_err) = finish_engram(ctx) {
            return ReplySnapshotStreamOutcome::ErrSynced(engram_err);
        }
    }
    ReplySnapshotStreamOutcome::Ok
}

impl Serving {
    /// A ring row no live request reserved, no entry holds and no alias
    /// covers, searched from the allocator's cursor.
    pub(crate) fn free_ring_row(&self) -> Option<i64> {
        if !self.has_snapshot_ring() {
            return None;
        }
        let span_i64 = self
            .slot_hi
            .checked_sub(self.slot_lo)
            .and_then(|d| d.checked_add(1))?;
        let span = usize::try_from(span_i64).ok()?;
        if span == 0 {
            return None;
        }
        let mut occupied = RingBitset::new(span);
        for entry in &self.cached {
            if entry.slot >= self.slot_lo && entry.slot <= self.slot_hi {
                occupied.mark((entry.slot - self.slot_lo) as usize);
            }
        }
        for &slot in &self.reserved_snapshots {
            if slot >= self.slot_lo && slot <= self.slot_hi {
                occupied.mark((slot - self.slot_lo) as usize);
            }
        }
        let start = (self.next_slot.clamp(self.slot_lo, self.slot_hi) - self.slot_lo) as usize;
        occupied
            .find_clear_from(span, start, |rel| {
                let row = self.slot_lo + rel as i64;
                self.snapshot_alias(row).is_none()
            })
            .map(|rel| self.slot_lo + rel as i64)
    }

    /// A ring row for a reply snapshot: a free one, else the least-recently
    /// used reply leaf's. An exact checkpoint is never displaced for a reply.
    /// With `--snapshot-overflow` on, the row is a virtual Ember row
    /// ([`Serving::overflow_reply_row`], which may also take a demoted exact
    /// leaf never hit) and the package ring is not consulted.
    pub(crate) fn reply_row(&mut self, parent: Option<i64>) -> Option<i64> {
        self.reply_row_with_pending(parent, 0)
    }

    pub(crate) fn reply_row_with_pending(
        &mut self,
        parent: Option<i64>,
        pending: u64,
    ) -> Option<i64> {
        if self.overflow.is_some() {
            let row = self.overflow_reply_row_with_pending(parent, pending)?;
            // One virtual row handed out: the row account's allocation clock
            // ticks once per reserved row, exact or virtual, so a leaf
            // stored into it ages from a defined point.
            self.ring_alloc_clock += 1;
            return Some(row);
        }
        if let Some(row) = self.free_ring_row() {
            // One ring row handed out: the row account's allocation clock
            // ticks once per reserved row, so the leaf stored into it ages
            // from a defined point.
            self.ring_alloc_clock += 1;
            self.next_slot = if row == self.slot_hi {
                self.slot_lo
            } else {
                row + 1
            };
            return Some(row);
        }
        let victim = reply_leaf_victim_iter(&self.cached, 0..self.cached.len(), parent.as_slice())?;
        let row = self.cached[victim].slot;
        if self.reserved_snapshots.contains(&row) || self.snapshot_alias(row).is_some() {
            return None;
        }
        self.ring_alloc_clock += 1;
        self.retire_reply_slots(&[row], "reply_row");
        Some(row)
    }

    /// Drain an armed `prefill_upload` after a pre-launch failure so the pinned
    /// arena is not left stuck unsynced; if shutdown was requested or the drain
    /// fails, keep the arena unsynced and raise `abandoned_launch` (#563).
    fn recover_unsynced_prefill_upload(&mut self, site: &'static str) {
        self.wave_resident.invalidate();
        if !self.prefill_upload.is_unsynced() {
            return;
        }
        if !super::shutdown::requested()
            && self
                .sync_stream_watched(site, super::stall::RoundShape::prefill(None))
                .is_ok()
        {
            self.prefill_upload.synced();
        } else {
            self.abandoned_launch = true;
        }
    }

    /// Launch the boot's one-lane snapshot graph for `lane`'s live state row
    /// into ring row `row` at the committed endpoint `consumed`, wait for it,
    /// and return the completion row's refusal, if any.
    ///
    /// The launch is the prefill ladder's own snapshot rung (`mtp.rs`
    /// `mtp_prefill_launch`) staged with the lane's page list and a sequence
    /// past every round the lane committed. A CPU replay has no session: the
    /// row reads as the launch would have published it.
    fn launch_reply_snapshot(
        &mut self,
        lane: &Live,
        row: i64,
        scratch: Option<i64>,
        consumed: usize,
    ) -> Result<Option<String>> {
        let sidecar = lane
            .mtp
            .as_ref()
            .context("the reply lane has no speculative sidecar")?;
        let graph = crate::contract_stage::lane_snapshot_graph(&self.contracts)
            .context("the package declares no snapshot graph")?;
        if self.engram_full() && self.engram_consumes(&graph) {
            anyhow::bail!("{graph} consumes Engram rows");
        }
        let resume = crate::contract_stage::Resume {
            prefix_len: 0,
            prefix_slot: lane.resume.prefix_slot,
            // A virtual Ember row cannot be a graph destination: the snapshot
            // writes the transfer row and the copy below moves the bytes in.
            snapshot_slot: scratch.unwrap_or(row),
            generation: sidecar.lane.generation,
            page_base: lane.resume.page_base,
        };
        let execution_rows = self
            .mtp_catalog
            .as_ref()
            .map_or(1, crate::mtp_serve::SpeculativeCatalog::execution_rows);
        let sequence = next_wave_sequence(self.submission, sidecar.lane.last_sequence);
        // The snapshot validates the page window for the prompt plus one token;
        // the lane's list is longer and the page-table row below names all of it.
        let staged = self.stage_reply_snapshot_local(
            &graph,
            lane,
            resume,
            consumed,
            execution_rows,
            sequence,
            sidecar.lane.generated,
        )?;
        self.submission = sequence;
        let (kind, facts) = (staged.kind, staged.facts);
        let row_header = if self.s.session.is_some() {
            let state_override = state_word_override(&self.s, &graph);
            self.enqueue_local_stage_writes_with_page_table(
                &staged.writes,
                Some((lane.slot.max(0) as usize, lane.pages.as_slice())),
                state_override,
                "reply snapshot staging",
            )?;
            if super::state_write_enabled() {
                self.sync_stream_watched(
                    "reply snapshot state override",
                    super::stall::RoundShape::prefill(None),
                )?;
                self.prefill_upload.synced();
                self.wave_resident.invalidate();
                crate::session::apply_state_writes(&mut self.s)?;
            }
            let exec = match self.ensure_built(&graph, false, None, None) {
                Ok(exec) => exec,
                Err(error) => {
                    self.recover_unsynced_prefill_upload("reply snapshot build recovery");
                    return Err(error);
                }
            };
            let ticket = match self.launch_with_engram(exec, &graph, sequence, 0, 0) {
                Ok(ticket) => ticket,
                Err(error) => {
                    self.recover_unsynced_prefill_upload("reply snapshot launch recovery");
                    return Err(error);
                }
            };
            // Enqueue the 64-byte `CompletionHeader` D2H directly behind the
            // snapshot graph on `self.stream` so the single stream sync covers
            // the graph, any overflow D2D copy, and the header readback without
            // a post-sync legacy stream-0 synchronous copy.
            let _ = self.wave_ahead.enqueue_transfer_header(
                &self.s,
                self.stream,
                staged.frame_idx,
                lane.slot,
            );
            // Enqueue the overflow D2D copy (`--snapshot-overflow`) immediately
            // behind the snapshot graph on `self.stream` and fence both with
            // one `sync_stream_watched` call (-50% stream syncs per turn).
            let shape = super::stall::RoundShape::prefill(Some((staged.frame_idx, lane.slot)));
            let stream_outcome = finish_reply_snapshot_stream(
                self,
                scratch.is_some(),
                ticket.is_some(),
                |this| {
                    let scratch = scratch.expect("checked scratch.is_some()");
                    this.overflow_copy(RowAt::Overflow(row), RowAt::Pool(scratch))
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
                staged.frame_idx,
                lane.slot,
                self.rank,
                self.stream,
                &allow_recovery,
                self.wave_ahead.take_transfer_header(),
            );
            let reread = || {
                crate::session::readback::read_record_header_on_stream_or_ahead(
                    &self.s,
                    staged.frame_idx,
                    lane.slot,
                    self.rank,
                    self.stream,
                    &allow_recovery,
                    None,
                )
            };
            settle_state_transfer_row(kind, &resume, facts, first, reread)?
        } else {
            // A CPU replay has no session, so its rows read as the launch would
            // have published them; still run `overflow_copy` so `row_copy_probe`
            // sees the row transfer.
            if let Some(scratch) = scratch {
                self.overflow_copy(RowAt::Overflow(row), RowAt::Pool(scratch))?;
            }
            ember_core::completion::RecordHeader {
                generation: facts.generation,
                sequence: facts.sequence,
                consumed: facts.consumed,
                generated: facts.generated,
                sampled: -1,
                status: 2,
                error: 0,
                reserved: 0,
            }
        };
        // A snapshot's status 3 is the device's own failure word: the prefill
        // ladder retries it, a finished lane has nothing to retry with.
        if row_header.status == 3 {
            return Ok(Some(format!(
                "the package refused the transfer (status 3, {})",
                row_header.error_detail()
            )));
        }
        Ok(state_transfer_refusal(kind, &resume, &row_header, facts)
            .map(|refusal| refusal.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_entry(
        slot: i64,
        parent: Option<i64>,
        reply: bool,
        in_use: bool,
        seq: u64,
        last_used: u64,
    ) -> CachedPrefix {
        let pages = 1 + (seq as usize % 5);
        let key = PackageIdentity::new(crate::prefix_cache::PrefixIdentity {
            tokens: vec![1u32; pages * 128].into(),
            render: crate::prefix_cache::RenderIdentity {
                style: 0,
                thinking: false,
            },
            images: Vec::new(),
            page_tokens: 128,
        });
        CachedPrefix {
            key,
            slot,
            page_base: 0,
            pages: Vec::new(),
            lease: None,
            stored_pages: pages,
            page_count: pages,
            snapshot_pages: 0..0,
            in_use,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: None,
            writer: None,
            seq,
            last_used,
            last_active_ms: 0,
            arm: crate::prefix_cache::StateArm::Speculative,
            chain: None,
            link: Some(ChainLink {
                parent,
                reply,
                stored_alloc: seq,
                stored_turns: seq,
                had_child: false,
                shared_or_forked: false,
                reused: false,
            }),
        }
    }

    fn oracle_reply_leaf_victim(
        cached: &std::collections::VecDeque<CachedPrefix>,
        members: &[usize],
        protect: &[i64],
    ) -> Option<usize> {
        let parents = slots_with_children(cached);
        members
            .iter()
            .copied()
            .filter(|&index| {
                let entry = &cached[index];
                entry.is_reply()
                    && !entry.in_use
                    && !protect.contains(&entry.slot)
                    && !parents.contains(&entry.slot)
            })
            .min_by_key(|&index| {
                (
                    cached[index].last_used,
                    cached[index].seq,
                    cached[index].slot,
                )
            })
    }

    fn oracle_stale_reply_leaves(
        cached: &std::collections::VecDeque<CachedPrefix>,
        parent: i64,
    ) -> Vec<i64> {
        if !cached.iter().any(|entry| entry.is_reply() && !entry.in_use) {
            return Vec::new();
        }
        let mut slot_info: std::collections::HashMap<i64, (bool, Option<i64>)> =
            std::collections::HashMap::with_capacity(cached.len());
        let mut parents: std::collections::HashSet<i64> = std::collections::HashSet::new();
        for entry in cached {
            slot_info
                .entry(entry.slot)
                .or_insert_with(|| (entry.is_head(), entry.parent_slot()));
            if let Some(p) = entry.parent_slot() {
                parents.insert(p);
            }
        }
        let mut path: std::collections::HashSet<i64> = std::collections::HashSet::new();
        let mut current = Some(parent);
        for _ in 0..=cached.len() {
            let Some(slot) = current else {
                break;
            };
            let Some(&(is_head, next_parent)) = slot_info.get(&slot) else {
                break;
            };
            if is_head {
                break;
            }
            if !path.insert(slot) {
                break;
            }
            current = next_parent;
        }
        if path.is_empty() {
            return Vec::new();
        }
        cached
            .iter()
            .filter(|entry| {
                entry.is_reply()
                    && !entry.in_use
                    && !parents.contains(&entry.slot)
                    && entry.parent_slot().is_some_and(|slot| path.contains(&slot))
            })
            .map(|entry| entry.slot)
            .collect()
    }

    fn oracle_spare_reply_leaf_pages(
        cached: &std::collections::VecDeque<CachedPrefix>,
        page: usize,
    ) -> u64 {
        let parents = slots_with_children(cached);
        cached
            .iter()
            .filter(|entry| entry.is_reply() && !entry.in_use && !parents.contains(&entry.slot))
            .map(|entry| entry.pages(page))
            .sum()
    }

    #[test]
    fn free_ring_row_bitset_matches_hashset_oracle_inline_and_heap() {
        for rows in [1i64, 8, 64, 256, 300] {
            let mut serving = crate::serve::tests::continuation_hit_serving(128, rows);
            let lo = serving.slot_lo;
            let hi = serving.slot_hi;
            let span = hi - lo + 1;
            serving.cached.clear();
            serving.reserved_snapshots.clear();
            // Occupy most slots (plus out-of-range virtual slots) leaving a
            // sparse set of free rows near the start, middle and end.
            let mut free_set = std::collections::HashSet::new();
            free_set.insert(lo);
            free_set.insert(lo + span / 2);
            free_set.insert(hi);
            for slot in lo..=hi {
                if !free_set.contains(&slot) {
                    if (slot - lo) % 7 == 0 {
                        serving.reserved_snapshots.insert(slot);
                    } else {
                        serving
                            .cached
                            .push_back(mk_entry(slot, None, false, false, 1, 1));
                    }
                }
            }
            // Out-of-range entries must be ignored without panicking.
            serving
                .cached
                .push_back(mk_entry(lo - 5, None, false, false, 1, 1));
            serving
                .cached
                .push_back(mk_entry(hi + 50, None, false, false, 1, 1));
            serving.reserved_snapshots.insert(hi + 51);

            let oracle = |s: &Serving| -> Option<i64> {
                let occupied: std::collections::HashSet<i64> = s
                    .cached
                    .iter()
                    .map(|entry| entry.slot)
                    .filter(|&slot| slot >= s.slot_lo && slot <= s.slot_hi)
                    .collect();
                let sp = s.slot_hi - s.slot_lo + 1;
                let st = s.next_slot.clamp(s.slot_lo, s.slot_hi) - s.slot_lo;
                (0..sp)
                    .map(|step| s.slot_lo + (st + step) % sp)
                    .find(|&row| {
                        !s.reserved_snapshots.contains(&row)
                            && s.snapshot_alias(row).is_none()
                            && !occupied.contains(&row)
                    })
            };

            for cursor in [lo - 3, lo, lo + 1, lo + span / 2, hi - 1, hi, hi + 10] {
                serving.next_slot = cursor;
                assert_eq!(
                    serving.free_ring_row(),
                    oracle(&serving),
                    "rows={rows} cursor={cursor}"
                );
            }

            // Full ring must return None.
            for slot in free_set {
                serving.reserved_snapshots.insert(slot);
            }
            serving.next_slot = lo;
            assert_eq!(serving.free_ring_row(), None, "full ring rows={rows}");
        }
    }

    #[test]
    fn reply_leaf_victim_matches_oracle_on_ties_and_adversarial_descending() {
        let mut cached = std::collections::VecDeque::new();
        cached.push_back(mk_entry(10, None, false, false, 1, 1));
        // Build > 64 entries with strictly descending keys so the linear child
        // check budget (4) spills onto `build_sorted_parents`.
        for i in 0..80i64 {
            let slot = 100 + i;
            let reply = i % 3 != 0;
            let in_use = i % 11 == 0;
            let last_used = (100 - i) as u64;
            let seq = (200 - i) as u64;
            cached.push_back(mk_entry(slot, Some(10), reply, in_use, seq, last_used));
        }
        // Make several low-key reply entries non-leaves by attaching children.
        cached.push_back(mk_entry(500, Some(179), false, false, 900, 900));
        cached.push_back(mk_entry(501, Some(178), false, false, 901, 901));
        // Add two equal-key leaves to verify first-index tie breaking.
        cached.push_back(mk_entry(600, Some(10), true, false, 5, 5));
        cached.push_back(mk_entry(600, Some(10), true, false, 5, 5));

        let all: Vec<usize> = (0..cached.len()).collect();
        for protect in [&[][..], &[600], &[600, 176], &[600, 176, 175, 173]] {
            let expected = oracle_reply_leaf_victim(&cached, &all, protect);
            assert_eq!(reply_leaf_victim(&cached, &all, protect), expected);
            assert_eq!(
                reply_leaf_victim_iter(&cached, 0..cached.len(), protect),
                expected
            );
        }
    }

    #[test]
    fn stale_reply_leaves_matches_oracle_across_depths_duplicates_cycles_and_wide() {
        // 1) Deep chain (> 32 hops) triggering both `build_first_slot_index`
        //    (step >= 16) and `path_overflow` (path_len == 32), plus > 64 stale
        //    reply candidates triggering `build_sorted_parents`.
        let mut cached = std::collections::VecDeque::new();
        cached.push_back(mk_entry(1, None, false, false, 1, 1)); // head
        let mut parent = 1i64;
        for step in 2..=48i64 {
            cached.push_back(mk_entry(
                step,
                Some(parent),
                false,
                false,
                step as u64,
                step as u64,
            ));
            parent = step;
        }
        // Attach 70 reply leaves across the chain (> 64 candidate mask spill).
        for k in 0..70i64 {
            let p = 2 + (k % 47);
            let slot = 1000 + k;
            cached.push_back(mk_entry(
                slot,
                Some(p),
                true,
                k % 17 == 0,
                500 + k as u64,
                1,
            ));
        }
        // Give one reply leaf a child and add a duplicate slot for another.
        cached.push_back(mk_entry(2000, Some(1005), false, false, 900, 900));
        cached.push_back(mk_entry(1005, Some(10), true, false, 901, 1));
        // Add a duplicate entry for slot 20 later in the deque that falsely
        // claims `is_head = true`; first-occurrence semantics must ignore it.
        cached.push_back(mk_entry(20, None, false, false, 902, 902));
        // Add an unrelated conversation off head 1 whose reply leaf must NOT be stale.
        cached.push_back(mk_entry(3000, Some(1), false, false, 903, 903));
        cached.push_back(mk_entry(3001, Some(3000), true, false, 904, 904));

        for probe in [1, 2, 10, 20, 48, 3000, 9999] {
            assert_eq!(
                stale_reply_leaves(&cached, probe),
                oracle_stale_reply_leaves(&cached, probe),
                "deep/wide probe={probe}"
            );
        }

        // 2) Cyclic parent links must terminate identically to the oracle.
        let mut cyclic = std::collections::VecDeque::new();
        cyclic.push_back(mk_entry(10, Some(11), false, false, 1, 1));
        cyclic.push_back(mk_entry(11, Some(10), false, false, 2, 2));
        cyclic.push_back(mk_entry(12, Some(10), true, false, 3, 3));
        cyclic.push_back(mk_entry(13, Some(11), true, false, 4, 4));
        assert_eq!(
            stale_reply_leaves(&cyclic, 10),
            oracle_stale_reply_leaves(&cyclic, 10)
        );
    }

    #[test]
    fn stale_reply_leaves_indexed_matches_oracle_and_visits_zero_ring_entries() {
        let mut cached: std::collections::VecDeque<CachedPrefix> =
            std::collections::VecDeque::new();
        cached.push_back(mk_entry(1, None, false, false, 1, 1));
        let mut parent = 1i64;
        for step in 2..=48i64 {
            cached.push_back(mk_entry(
                step,
                Some(parent),
                false,
                false,
                step as u64,
                step as u64,
            ));
            parent = step;
        }
        for k in 0..8i64 {
            cached.push_back(mk_entry(
                1000 + k,
                Some(2 + k),
                true,
                false,
                500 + k as u64,
                1,
            ));
        }
        cached.push_back(mk_entry(2000, Some(1005), false, false, 900, 900));
        cached.push_back(mk_entry(3000, Some(1), false, false, 901, 901));
        cached.push_back(mk_entry(3001, Some(3000), true, false, 902, 902));
        let ring: crate::serve::cache::CachedRing = cached.into_iter().collect();
        let mut index = crate::serve::cache::ResidentChainIndex::new();
        index.ensure_synced(&ring, 128);
        for probe in [1i64, 2, 10, 48, 3000, 9999] {
            let expect = oracle_stale_reply_leaves(&ring, probe);
            reset_stale_scan_visits();
            let got = stale_reply_leaves_with_index(&ring, &index, probe);
            assert_eq!(got, expect, "probe={probe}");
            assert_eq!(
                stale_scan_visits(),
                0,
                "indexed path must not walk the ring (probe={probe})"
            );
        }
        let unsynced = crate::serve::cache::ResidentChainIndex::new();
        reset_stale_scan_visits();
        assert_eq!(
            stale_reply_leaves_with_index(&ring, &unsynced, 48),
            oracle_stale_reply_leaves(&ring, 48)
        );
        assert!(stale_scan_visits() > 0);
    }

    #[test]
    fn stale_reply_leaves_fast_path_tracks_rekey_slot_and_children() {
        // 1. Single-slot childless reply leaf rename (`rekey_slot_in_place`).
        let mut leaf_only: std::collections::VecDeque<CachedPrefix> =
            std::collections::VecDeque::new();
        leaf_only.push_back(mk_entry(1, None, false, false, 1, 1));
        leaf_only.push_back(mk_entry(2, Some(1), false, false, 2, 2));
        leaf_only.push_back(mk_entry(10, Some(2), true, false, 3, 3));
        let mut ring_only: crate::serve::cache::CachedRing = leaf_only.into_iter().collect();
        let mut idx_only = crate::serve::cache::ResidentChainIndex::new();
        idx_only.ensure_synced(&ring_only, 128);
        assert!(ring_only.rekey_slot_in_place(2, 10, 20, &mut idx_only));
        assert!(idx_only.is_synced_to_ring(&ring_only));
        reset_stale_scan_visits();
        assert_eq!(
            stale_reply_leaves_with_index(&ring_only, &idx_only, 2),
            oracle_stale_reply_leaves(&ring_only, 2),
            "rekeyed childless reply leaf 10->20 must still be stale"
        );
        assert_eq!(stale_scan_visits(), 0);

        // 2. Reply leaf + live child rename (`rekey_slot_and_children_in_place`, rekey_count == 1).
        let mut with_child: std::collections::VecDeque<CachedPrefix> =
            std::collections::VecDeque::new();
        with_child.push_back(mk_entry(1, None, false, false, 1, 1));
        with_child.push_back(mk_entry(2, Some(1), false, false, 2, 2));
        with_child.push_back(mk_entry(10, Some(2), true, false, 3, 3));
        with_child.push_back(mk_entry(11, Some(10), false, false, 4, 4));
        let mut ring_child: crate::serve::cache::CachedRing = with_child.into_iter().collect();
        let mut idx_child = crate::serve::cache::ResidentChainIndex::new();
        idx_child.ensure_synced(&ring_child, 128);
        ring_child.rekey_slot_and_children_in_place(10, 20, &mut idx_child);
        assert!(idx_child.is_synced_to_ring(&ring_child));
        assert_eq!(idx_child.parent_count(10), 0);
        assert_eq!(idx_child.parent_count(20), 1);
        for probe in [1i64, 2, 20] {
            reset_stale_scan_visits();
            assert_eq!(
                stale_reply_leaves_with_index(&ring_child, &idx_child, probe),
                oracle_stale_reply_leaves(&ring_child, probe),
                "rekeyed reply leaf 20 with child 11 must not be retired, probe={probe}"
            );
            assert_eq!(stale_scan_visits(), 0);
        }

        // 3. Children-only parent rewrite (`rekey_slot_and_children_in_place`, rekey_count == 0).
        let mut orphan_child: std::collections::VecDeque<CachedPrefix> =
            std::collections::VecDeque::new();
        orphan_child.push_back(mk_entry(1, None, false, false, 1, 1));
        orphan_child.push_back(mk_entry(2, Some(1), false, false, 2, 2));
        orphan_child.push_back(mk_entry(11, Some(50), false, false, 3, 3));
        let mut ring_orphan: crate::serve::cache::CachedRing = orphan_child.into_iter().collect();
        let mut idx_orphan = crate::serve::cache::ResidentChainIndex::new();
        idx_orphan.ensure_synced(&ring_orphan, 128);
        ring_orphan.rekey_slot_and_children_in_place(50, 60, &mut idx_orphan);
        assert!(idx_orphan.is_synced_to_ring(&ring_orphan));
        assert_eq!(idx_orphan.parent_count(50), 0);
        assert_eq!(idx_orphan.parent_count(60), 1);

        // 4. Negative-slot sparse parity (`slot < 0`).
        let mut sparse: std::collections::VecDeque<CachedPrefix> =
            std::collections::VecDeque::new();
        sparse.push_back(mk_entry(1, None, false, false, 1, 1));
        sparse.push_back(mk_entry(-5, Some(1), false, false, 2, 2));
        sparse.push_back(mk_entry(-7, Some(-5), true, false, 3, 3));
        let sparse_ring: crate::serve::cache::CachedRing = sparse.into_iter().collect();
        let mut sparse_idx = crate::serve::cache::ResidentChainIndex::new();
        sparse_idx.ensure_synced(&sparse_ring, 128);
        for probe in [-5i64, 1] {
            reset_stale_scan_visits();
            assert_eq!(
                stale_reply_leaves_with_index(&sparse_ring, &sparse_idx, probe),
                oracle_stale_reply_leaves(&sparse_ring, probe),
                "negative-slot sparse parity probe={probe}"
            );
            assert_eq!(stale_scan_visits(), 0);
        }
    }

    #[test]
    fn on_push_front_records_reply_slot_and_parent_counts_once() {
        let mut cached: std::collections::VecDeque<CachedPrefix> =
            std::collections::VecDeque::new();
        cached.push_back(mk_entry(1, None, false, false, 1, 1));
        cached.push_back(mk_entry(2, Some(1), false, false, 2, 2));
        let mut ring: crate::serve::cache::CachedRing = cached.into_iter().collect();
        let mut idx = crate::serve::cache::ResidentChainIndex::new();
        idx.ensure_synced(&ring, 128);

        let pre = ring.structural_epoch();
        ring.push_front(mk_entry(10, Some(2), true, false, 3, 3));
        idx.on_push_front(&ring, 128, pre);
        assert!(idx.is_synced_to_ring(&ring));
        assert_eq!(idx.reply_slots(), &[10i64][..]);
        assert_eq!(idx.parent_count(2), 1);
        assert_eq!(idx.parent_count(1), 1);

        reset_stale_scan_visits();
        assert_eq!(stale_reply_leaves_with_index(&ring, &idx, 2), vec![10]);
        assert_eq!(stale_scan_visits(), 0);

        let pre2 = ring.structural_epoch();
        ring.push_front(mk_entry(11, Some(10), false, false, 4, 4));
        idx.on_push_front(&ring, 128, pre2);
        assert!(idx.is_synced_to_ring(&ring));
        assert_eq!(idx.reply_slots(), &[10i64][..]);
        assert_eq!(idx.parent_count(2), 1);
        assert_eq!(idx.parent_count(10), 1);
        assert_eq!(idx.parent_count(1), 1);

        reset_stale_scan_visits();
        assert!(stale_reply_leaves_with_index(&ring, &idx, 2).is_empty());
        assert_eq!(stale_scan_visits(), 0);
    }

    #[test]
    fn rekey_slot_in_place_with_live_children_fails_closed_and_matches_oracle() {
        let mut cached: std::collections::VecDeque<CachedPrefix> =
            std::collections::VecDeque::new();
        cached.push_back(mk_entry(1, None, false, false, 1, 1));
        cached.push_back(mk_entry(2, Some(1), false, false, 2, 2));
        cached.push_back(mk_entry(10, Some(2), true, false, 3, 3));
        cached.push_back(mk_entry(11, Some(10), false, false, 4, 4));
        let mut ring: crate::serve::cache::CachedRing = cached.into_iter().collect();
        let mut idx = crate::serve::cache::ResidentChainIndex::new();
        idx.ensure_synced(&ring, 128);
        assert!(ring.rekey_slot_in_place(2, 10, 20, &mut idx));
        assert!(
            !idx.is_synced_to_ring(&ring),
            "single-slot rekey of a slot with live children must fail closed (children not rewritten)"
        );
        assert_eq!(
            stale_reply_leaves_with_index(&ring, &idx, 2),
            oracle_stale_reply_leaves(&ring, 2),
            "unsynced fallback after live-child rekey must match the oracle"
        );
        idx.ensure_synced(&ring, 128);
        assert_eq!(
            stale_reply_leaves_with_index(&ring, &idx, 2),
            oracle_stale_reply_leaves(&ring, 2)
        );
    }

    #[test]
    fn stale_reply_leaves_indexed_never_rebuilds_unsynced_ring_and_uses_fast_path_when_synced() {
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.page_tokens = 128;
        serving
            .cached
            .push_back(mk_entry(1, None, false, false, 1, 1));
        serving
            .cached
            .push_back(mk_entry(2, Some(1), false, false, 2, 2));
        serving
            .cached
            .push_back(mk_entry(3, Some(2), false, false, 3, 3));
        serving
            .cached
            .push_back(mk_entry(10, Some(2), true, false, 4, 4));
        serving
            .resident_chain_index
            .ensure_synced(&serving.cached, serving.page_tokens);
        assert!(serving
            .resident_chain_index
            .is_synced_to_ring(&serving.cached));

        // Synced index: O(depth + reply_slots) fast path, zero ring visits.
        reset_stale_scan_visits();
        assert_eq!(
            serving.stale_reply_leaves_indexed(3),
            oracle_stale_reply_leaves(&serving.cached, 3)
        );
        assert_eq!(stale_scan_visits(), 0);
        assert!(serving
            .resident_chain_index
            .is_synced_to_ring(&serving.cached));

        // Unsynced ring (simulating hit extension / fold DerefMut without index update):
        // falls back directly to dense scan and must NOT trigger an O(N) rebuild.
        serving
            .cached
            .push_front(mk_entry(4, Some(3), false, false, 5, 5));
        assert!(!serving
            .resident_chain_index
            .is_synced_to_ring(&serving.cached));
        reset_stale_scan_visits();
        assert_eq!(
            serving.stale_reply_leaves_indexed(4),
            oracle_stale_reply_leaves(&serving.cached, 4)
        );
        assert!(stale_scan_visits() > 0);
        assert!(
            !serving
                .resident_chain_index
                .is_synced_to_ring(&serving.cached),
            "stale_reply_leaves_indexed must not trigger ResidentChainIndex::rebuild when unsynced"
        );

        // Once synced again, zero-scan indexed path resumes immediately.
        serving
            .resident_chain_index
            .ensure_synced(&serving.cached, serving.page_tokens);
        reset_stale_scan_visits();
        assert_eq!(
            serving.stale_reply_leaves_indexed(4),
            oracle_stale_reply_leaves(&serving.cached, 4)
        );
        assert_eq!(stale_scan_visits(), 0);
    }

    #[test]
    fn spare_reply_leaf_pages_matches_oracle_inline_and_heap() {
        for count in [0usize, 10, 40] {
            let mut cached = std::collections::VecDeque::new();
            cached.push_back(mk_entry(1, None, false, false, 1, 1));
            for i in 0..count {
                let slot = 100 + i as i64;
                cached.push_back(mk_entry(
                    slot,
                    Some(1),
                    true,
                    i % 7 == 0,
                    (i + 2) as u64,
                    (i + 2) as u64,
                ));
            }
            if count > 3 {
                cached.push_back(mk_entry(999, Some(102), false, false, 999, 999));
                // Duplicate slot of a parented reply must also be excluded.
                cached.push_back(mk_entry(102, Some(1), true, false, 1000, 1000));
            }
            assert_eq!(
                spare_reply_leaf_pages(&cached, 128),
                oracle_spare_reply_leaf_pages(&cached, 128),
                "count={count}"
            );
        }
    }

    #[test]
    fn finish_reply_snapshot_stream_single_fence_order_and_error_drains() {
        // Happy path with overflow scratch: D2D copy is enqueued BEFORE the
        // single stream sync, then on_synced and finish_engram run once.
        let mut events: Vec<&'static str> = Vec::new();
        let outcome = finish_reply_snapshot_stream(
            &mut events,
            true,
            true,
            |log| {
                log.push("overflow_copy");
                Ok::<(), &'static str>(())
            },
            || false,
            |log| {
                log.push("sync");
                Ok(())
            },
            |log| log.push("on_synced"),
            |log| {
                log.push("finish_engram");
                Ok(())
            },
        );
        assert_eq!(outcome, ReplySnapshotStreamOutcome::Ok);
        assert_eq!(
            events,
            ["overflow_copy", "sync", "on_synced", "finish_engram"]
        );

        // Happy path without overflow scratch or engram ticket: single sync.
        let mut events: Vec<&'static str> = Vec::new();
        let outcome = finish_reply_snapshot_stream(
            &mut events,
            false,
            false,
            |log| {
                log.push("overflow_copy");
                Ok::<(), &'static str>(())
            },
            || false,
            |log| {
                log.push("sync");
                Ok(())
            },
            |log| log.push("on_synced"),
            |log| {
                log.push("finish_engram");
                Ok(())
            },
        );
        assert_eq!(outcome, ReplySnapshotStreamOutcome::Ok);
        assert_eq!(events, ["sync", "on_synced"]);

        // overflow_copy error with healthy recovery drain: stream is drained,
        // on_synced and finish_engram run, returns ErrSynced.
        let mut events: Vec<&'static str> = Vec::new();
        let outcome = finish_reply_snapshot_stream(
            &mut events,
            true,
            true,
            |log| {
                log.push("overflow_copy");
                Err("copy_err")
            },
            || false,
            |log| {
                log.push("sync");
                Ok(())
            },
            |log| log.push("on_synced"),
            |log| {
                log.push("finish_engram");
                Ok(())
            },
        );
        assert_eq!(outcome, ReplySnapshotStreamOutcome::ErrSynced("copy_err"));
        assert_eq!(
            events,
            ["overflow_copy", "sync", "on_synced", "finish_engram"]
        );

        // overflow_copy error while shutdown is requested: recovery drain is
        // skipped, on_synced does NOT run, returns ErrAbandoned.
        let mut events: Vec<&'static str> = Vec::new();
        let outcome = finish_reply_snapshot_stream(
            &mut events,
            true,
            true,
            |log| {
                log.push("overflow_copy");
                Err("copy_err")
            },
            || true,
            |log| {
                log.push("sync");
                Ok(())
            },
            |log| log.push("on_synced"),
            |log| {
                log.push("finish_engram");
                Ok(())
            },
        );
        assert_eq!(
            outcome,
            ReplySnapshotStreamOutcome::ErrAbandoned("copy_err")
        );
        assert_eq!(events, ["overflow_copy"]);

        // overflow_copy error + recovery sync error: on_synced does NOT run,
        // returns ErrAbandoned with original copy error.
        let mut events: Vec<&'static str> = Vec::new();
        let outcome = finish_reply_snapshot_stream(
            &mut events,
            true,
            true,
            |log| {
                log.push("overflow_copy");
                Err("copy_err")
            },
            || false,
            |log| {
                log.push("sync");
                Err("sync_err")
            },
            |log| log.push("on_synced"),
            |log| {
                log.push("finish_engram");
                Ok(())
            },
        );
        assert_eq!(
            outcome,
            ReplySnapshotStreamOutcome::ErrAbandoned("copy_err")
        );
        assert_eq!(events, ["overflow_copy", "sync"]);

        // Normal sync failure: on_synced and finish_engram do NOT run.
        let mut events: Vec<&'static str> = Vec::new();
        let outcome = finish_reply_snapshot_stream(
            &mut events,
            true,
            true,
            |log| {
                log.push("overflow_copy");
                Ok(())
            },
            || false,
            |log| {
                log.push("sync");
                Err("sync_err")
            },
            |log| log.push("on_synced"),
            |log| {
                log.push("finish_engram");
                Ok(())
            },
        );
        assert_eq!(
            outcome,
            ReplySnapshotStreamOutcome::ErrAbandoned("sync_err")
        );
        assert_eq!(events, ["overflow_copy", "sync"]);

        // Engram delivery failure after proven sync: returns ErrSynced.
        let mut events: Vec<&'static str> = Vec::new();
        let outcome = finish_reply_snapshot_stream(
            &mut events,
            true,
            true,
            |log| {
                log.push("overflow_copy");
                Ok(())
            },
            || false,
            |log| {
                log.push("sync");
                Ok(())
            },
            |log| log.push("on_synced"),
            |log| {
                log.push("finish_engram");
                Err("engram_err")
            },
        );
        assert_eq!(outcome, ReplySnapshotStreamOutcome::ErrSynced("engram_err"));
        assert_eq!(
            events,
            ["overflow_copy", "sync", "on_synced", "finish_engram"]
        );
    }

    #[test]
    fn retire_reply_slots_small_path_preserves_order_and_duplicate_slot_semantics() {
        let mut serving = crate::serve::tests::continuation_hit_serving(128, 16);
        serving.cached.clear();
        for slot in [10, 11, 12, 11, 13, 14] {
            serving
                .cached
                .push_back(mk_entry(slot, None, true, false, slot as u64, slot as u64));
        }
        // Duplicate slot 11 in `slots` and missing slot 99 must retire only the
        // first entry with slot 11 and the single entry with slot 13.
        serving.retire_reply_slots(&[13, 11, 11, 99], "superseded");
        let kept: Vec<i64> = serving.cached.iter().map(|entry| entry.slot).collect();
        assert_eq!(kept, vec![10, 12, 11, 14]);
    }

    #[test]
    fn dp_ep_refused_reply_snapshot_is_rank_local_not_stored_unverified() {
        let tp_world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        let dp_world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        dp_world
            .install_parallelism(
                ember_core::ParallelismContract::dp_ep(
                    4,
                    ember_core::EpCodec::Mxfp8,
                    ember_core::EpCodec::Mxfp8,
                    ember_core::EpExpertLayout::Interleaved,
                    false,
                )
                .unwrap(),
            )
            .unwrap();

        let mut serving = crate::serve::tests::continuation_hit_serving(128, 16);
        serving.world = false;
        serving.test_world = None;
        assert!(
            !serving.reply_snapshot_refusal_waits_for_world(),
            "single-rank serving must discard refused reply snapshots"
        );

        serving.world = true;
        serving.test_world = Some(tp_world);
        assert!(
            serving.reply_snapshot_refusal_waits_for_world(),
            "TP4 serving must retain refused reply snapshots for world restore voting"
        );

        serving.test_world = Some(dp_world);
        assert!(
            !serving.reply_snapshot_refusal_waits_for_world(),
            "DP4-EP4 serving has rank-local KV/snapshots and must discard refused reply snapshots"
        );
    }

    #[test]
    fn reply_helpers_differential_parity_dense_boundary_sparse_and_cycles() {
        fn oracle_parent_fork_and_branch_state(
            cached: &std::collections::VecDeque<CachedPrefix>,
            parent: i64,
            row: i64,
            prompt_len: usize,
        ) -> (bool, Option<(bool, bool)>) {
            let parent_will_fork = cached
                .iter()
                .any(|entry| entry.slot == parent && entry.link.is_some_and(|link| link.had_child))
                && {
                    let mut exact_children = 0usize;
                    let mut exact_child_has_child = false;
                    for entry in cached {
                        if entry.parent_slot() == Some(parent)
                            && entry.slot != row
                            && !entry.is_reply()
                        {
                            exact_children += 1;
                            if !exact_child_has_child
                                && cached
                                    .iter()
                                    .any(|grand| grand.parent_slot() == Some(entry.slot))
                            {
                                exact_child_has_child = true;
                            }
                        }
                    }
                    exact_children >= 3 || (exact_children >= 2 && exact_child_has_child)
                };
            let parent_branch_state = cached
                .iter()
                .find(|entry| entry.slot == parent)
                .filter(|entry| entry.key.span() == prompt_len)
                .and_then(|entry| entry.link)
                .map(|link| (link.had_child, link.shared_or_forked));
            (parent_will_fork, parent_branch_state)
        }

        fn oracle_extract_reply_slots(
            cached: &mut std::collections::VecDeque<CachedPrefix>,
            slots: &[i64],
        ) -> Vec<i64> {
            let mut order: std::collections::HashMap<i64, usize> = std::collections::HashMap::new();
            for (pos, &s) in slots.iter().enumerate() {
                order.entry(s).or_insert(pos);
            }
            let mut extracted: Vec<Option<CachedPrefix>> = (0..slots.len()).map(|_| None).collect();
            let old = std::mem::take(cached);
            for entry in old {
                if let Some(&pos) = order.get(&entry.slot) {
                    if extracted[pos].is_none() {
                        extracted[pos] = Some(entry);
                        continue;
                    }
                }
                cached.push_back(entry);
            }
            extracted
                .into_iter()
                .flatten()
                .map(|entry| entry.slot)
                .collect()
        }

        struct Lcg(u64);
        impl Lcg {
            fn next(&mut self) -> u64 {
                self.0 = self
                    .0
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                self.0
            }
            fn usize(&mut self, n: usize) -> usize {
                (self.next() >> 16) as usize % n
            }
        }

        reset_reply_scratch();
        // Exercise dense (`0`), C2048 virtual-overflow (`20_000`), boundary straddling
        // `DENSE_SLOT_LIMIT = 32_768` (`32_740`), high sparse (`50_000`), and negative (`-24`).
        let base_offsets = [0i64, 20_000, 32_740, 50_000, -24];
        for (o_idx, &base) in base_offsets.iter().enumerate() {
            for seed in 1u64..=12 {
                let mut rng = Lcg((seed * 131) ^ ((o_idx as u64 + 1) * 0x9e37_79b9));
                let count = 72 + rng.usize(48);
                let mut specs: Vec<(i64, Option<i64>, bool, bool, u64, u64, bool, bool)> =
                    Vec::with_capacity(count);
                for i in 0..count {
                    let slot = if i > 8 && rng.usize(19) == 0 {
                        // Inject duplicate slot id.
                        base + rng.usize(i) as i64
                    } else {
                        base + i as i64
                    };
                    let parent = if i == 0 || rng.usize(9) == 0 {
                        None
                    } else if rng.usize(17) == 0 {
                        // Occasional forward/cyclic parent reference.
                        Some(base + rng.usize(count) as i64)
                    } else {
                        Some(base + rng.usize(i) as i64)
                    };
                    let reply = parent.is_some() && rng.usize(3) == 0;
                    let in_use = rng.usize(7) == 0;
                    let seq = 1 + rng.usize(40) as u64;
                    let last_used = 1 + rng.usize(25) as u64;
                    let had_child = rng.usize(2) == 0;
                    let shared = rng.usize(3) == 0;
                    specs.push((
                        slot, parent, reply, in_use, seq, last_used, had_child, shared,
                    ));
                }
                let build_ring = || {
                    let mut q = std::collections::VecDeque::with_capacity(specs.len() + 1);
                    // Rotate underlying ring buffer so `as_slices()` spans two slices.
                    q.push_back(mk_entry(base, None, false, false, 0, 0));
                    q.pop_front();
                    for &(slot, parent, reply, in_use, seq, last_used, had_child, shared) in &specs
                    {
                        let mut entry = mk_entry(slot, parent, reply, in_use, seq, last_used);
                        if let Some(link) = entry.link.as_mut() {
                            link.had_child = had_child;
                            link.shared_or_forked = shared;
                        }
                        q.push_back(entry);
                    }
                    q
                };
                let cached = build_ring();

                // 1. spare_reply_leaf_pages parity
                assert_eq!(
                    spare_reply_leaf_pages(&cached, 128),
                    oracle_spare_reply_leaf_pages(&cached, 128),
                    "spare_reply_leaf_pages base={base} seed={seed}"
                );

                // 2. stale_reply_leaves parity across multiple probes
                for _ in 0..8 {
                    let probe = if rng.usize(6) == 0 {
                        base + 99_999
                    } else {
                        base + rng.usize(count) as i64
                    };
                    assert_eq!(
                        stale_reply_leaves(&cached, probe),
                        oracle_stale_reply_leaves(&cached, probe),
                        "stale_reply_leaves base={base} seed={seed} probe={probe}"
                    );
                }

                // 3. reply_leaf_victim parity (including reverse-recency member order)
                let rev_members: Vec<usize> = (0..cached.len()).rev().collect();
                let protect = [
                    base + rng.usize(count) as i64,
                    base + rng.usize(count) as i64,
                ];
                assert_eq!(
                    reply_leaf_victim(&cached, &rev_members, &protect),
                    oracle_reply_leaf_victim(&cached, &rev_members, &protect),
                    "reply_leaf_victim base={base} seed={seed}"
                );

                // 4. parent_fork_and_branch_state parity
                for _ in 0..6 {
                    let p = base + rng.usize(count) as i64;
                    let row = base + rng.usize(count) as i64;
                    let prompt_len = if rng.usize(2) == 0 { 256 } else { 128 };
                    assert_eq!(
                        parent_fork_and_branch_state(&cached, p, row, prompt_len),
                        oracle_parent_fork_and_branch_state(&cached, p, row, prompt_len),
                        "parent_fork_and_branch_state base={base} seed={seed} p={p}"
                    );
                }

                // 5. extract_reply_slots_in_place parity across sizes 1, 2..=16, and > 16
                for batch_len in [1usize, 5, 16, 24] {
                    let mut slots = Vec::with_capacity(batch_len);
                    for _ in 0..batch_len {
                        let s = if rng.usize(8) == 0 {
                            base + 77_777 // missing slot
                        } else {
                            base + rng.usize(count) as i64
                        };
                        slots.push(s);
                    }
                    let mut actual_cached = build_ring();
                    let mut oracle_cached = build_ring();
                    let mut actual_released = Vec::new();
                    extract_reply_slots_in_place(&mut actual_cached, &slots, &mut actual_released);
                    let actual_rel_slots: Vec<i64> =
                        actual_released.iter().map(|e| e.slot).collect();
                    let oracle_rel_slots = oracle_extract_reply_slots(&mut oracle_cached, &slots);
                    assert_eq!(
                        actual_rel_slots, oracle_rel_slots,
                        "extract released base={base} seed={seed} batch={batch_len}"
                    );
                    let actual_kept: Vec<(i64, u64)> =
                        actual_cached.iter().map(|e| (e.slot, e.seq)).collect();
                    let oracle_kept: Vec<(i64, u64)> =
                        oracle_cached.iter().map(|e| (e.slot, e.seq)).collect();
                    assert_eq!(
                        actual_kept, oracle_kept,
                        "extract kept base={base} seed={seed} batch={batch_len}"
                    );
                }
            }
        }
    }

    #[test]
    fn extract_reply_slots_exercises_both_front_and_back_compaction_arms_and_bounds_scratch() {
        let make_ring = |n: usize| -> std::collections::VecDeque<CachedPrefix> {
            let mut q = std::collections::VecDeque::with_capacity(n);
            for i in 0..n {
                q.push_back(mk_entry(i as i64, Some(0), true, false, i as u64, i as u64));
            }
            q
        };

        // Front-clustered victims (indices 1, 2, 4 of 64) -> front compaction arm.
        let front_before = RETIRE_FRONT_COMPACTIONS.with(std::cell::Cell::get);
        let mut q_front = make_ring(64);
        let mut rel = Vec::new();
        extract_reply_slots_in_place(&mut q_front, &[4, 1, 2], &mut rel);
        assert_eq!(
            rel.iter().map(|e| e.slot).collect::<Vec<_>>(),
            vec![4, 1, 2]
        );
        assert_eq!(q_front.len(), 61);
        assert!(
            RETIRE_FRONT_COMPACTIONS.with(std::cell::Cell::get) > front_before,
            "front-clustered victims must hit the front compaction arm"
        );

        // Back-clustered victims (indices 59, 61, 63 of 64) -> back compaction arm.
        let back_before = RETIRE_BACK_COMPACTIONS.with(std::cell::Cell::get);
        let mut q_back = make_ring(64);
        rel.clear();
        extract_reply_slots_in_place(&mut q_back, &[63, 59, 61], &mut rel);
        assert_eq!(
            rel.iter().map(|e| e.slot).collect::<Vec<_>>(),
            vec![63, 59, 61]
        );
        assert_eq!(q_back.len(), 61);
        assert!(
            RETIRE_BACK_COMPACTIONS.with(std::cell::Cell::get) > back_before,
            "back-clustered victims must hit the back compaction arm"
        );

        // Auxiliary scratch vectors shrink back to REPLY_SCRATCH_RETAIN_AUX after a > 2x spike
        // (`9,000` reply leaves -> un-shrunk doubling capacity `16,384 > 8,192`, proving
        // `trim_aux`'s `shrink_to(REPLY_SCRATCH_RETAIN_AUX)` actually ran).
        reset_reply_scratch();
        let mut spike = std::collections::VecDeque::with_capacity(9_001);
        spike.push_back(mk_entry(0, None, false, false, 1, 1));
        for i in 1..=9_000i64 {
            spike.push_back(mk_entry(i, Some(0), true, false, i as u64, i as u64));
        }
        assert!(spare_reply_leaf_pages(&spike, 128) > 0);
        REPLY_SCRATCH.with(|cell| {
            let sc = cell.borrow();
            assert!(
                sc.spare_cands.capacity() > 0
                    && sc.spare_cands.capacity() <= REPLY_SCRATCH_RETAIN_AUX,
                "spare_cands capacity {} must shrink to <= {} after 9,000-entry spike",
                sc.spare_cands.capacity(),
                REPLY_SCRATCH_RETAIN_AUX
            );
            assert_eq!(
                sc.overflow_cands.capacity(),
                0,
                "pure in-range calls must not allocate overflow_cands"
            );
            assert!(
                sc.overflow_parents.is_none(),
                "pure in-range calls must not allocate overflow_parents"
            );
        });

        // `ReplyScratch.slots` grows to C2048 scale (32,768) on spike and shrinks back
        // to `REPLY_SCRATCH_RETAIN_SLOTS` (4,096) after `REPLY_SCRATCH_SHRINK_STREAK`
        // consecutive small-span calls.
        let mut high = std::collections::VecDeque::new();
        high.push_back(mk_entry(24_000, None, false, false, 1, 1));
        high.push_back(mk_entry(24_001, Some(24_000), true, false, 2, 2));
        assert!(spare_reply_leaf_pages(&high, 128) > 0);
        REPLY_SCRATCH.with(|cell| {
            assert_eq!(cell.borrow().slots.len(), REPLY_DENSE_SLOT_LIMIT);
        });
        let mut small = std::collections::VecDeque::new();
        small.push_back(mk_entry(1, None, false, false, 1, 1));
        small.push_back(mk_entry(2, Some(1), true, false, 2, 2));
        for _ in 0..REPLY_SCRATCH_SHRINK_STREAK {
            assert!(spare_reply_leaf_pages(&small, 128) > 0);
        }
        REPLY_SCRATCH.with(|cell| {
            assert!(
                cell.borrow().slots.len() <= REPLY_SCRATCH_RETAIN_SLOTS,
                "ReplyScratch.slots len {} exceeded retain bound {}",
                cell.borrow().slots.len(),
                REPLY_SCRATCH_RETAIN_SLOTS
            );
        });

        // Mixed in-range + out-of-range unpinned reply leaves stay on the dense table
        // for in-range slots while matching the exact parent-set sum for all slots.
        let mut mixed = std::collections::VecDeque::new();
        mixed.push_back(mk_entry(0, None, false, false, 1, 1));
        for i in 1..64i64 {
            mixed.push_back(mk_entry(i, Some(0), true, false, i as u64 + 1, i as u64));
        }
        // Attach child to in-range reply leaf 5 (no longer a leaf).
        mixed.push_back(mk_entry(70, Some(5), false, false, 100, 100));
        // Out-of-range childless reply leaves (-12 and 60_000) + out-of-range parented reply leaf (60_001).
        mixed.push_back(mk_entry(-12, Some(0), true, false, 101, 101));
        mixed.push_back(mk_entry(60_000, Some(0), true, false, 102, 102));
        mixed.push_back(mk_entry(60_001, Some(0), true, false, 103, 103));
        mixed.push_back(mk_entry(60_002, Some(60_001), false, false, 104, 104));
        // Expected childless unpinned reply leaves: 62 in-range + 2 out-of-range = 64 leaves, 1 page each.
        let expected_spare: u64 = mixed
            .iter()
            .filter(|e| {
                e.is_reply() && !e.in_use && !mixed.iter().any(|c| c.parent_slot() == Some(e.slot))
            })
            .map(|e| e.pages(128))
            .sum();
        assert_eq!(spare_reply_leaf_pages(&mixed, 128), expected_spare);
        let (ov_cands_cap, ov_parents_cap) = REPLY_SCRATCH.with(|cell| {
            let sc = cell.borrow();
            assert!(sc.overflow_cands.is_empty());
            let pc = sc
                .overflow_parents
                .as_ref()
                .expect("out-of-range parent must initialize reusable overflow_parents");
            assert!(pc.is_empty());
            (sc.overflow_cands.capacity(), pc.capacity())
        });
        assert!(ov_cands_cap > 0 && ov_parents_cap > 0);
        // Second identical mixed-range call reuses the TLS overflow buffers without growing them.
        assert_eq!(spare_reply_leaf_pages(&mixed, 128), expected_spare);
        REPLY_SCRATCH.with(|cell| {
            let sc = cell.borrow();
            assert_eq!(sc.overflow_cands.capacity(), ov_cands_cap);
            assert_eq!(
                sc.overflow_parents.as_ref().unwrap().capacity(),
                ov_parents_cap
            );
        });
        reset_reply_scratch();
    }

    #[test]
    #[ignore = "CPU release A/B microbenchmark for reply_continue C256-C2048 hot paths"]
    fn bench_reply_continue_c256_to_c2048() {
        use std::hint::black_box;
        use std::time::{Duration, Instant};

        for (label, conversations, turns_per_conv, iters) in [
            ("C256", 64usize, 4usize, 2_000usize),
            ("C1024", 256usize, 4usize, 600usize),
            ("C2048", 512usize, 4usize, 300usize),
        ] {
            let build_bench_cached = || {
                let mut q = std::collections::VecDeque::with_capacity(
                    1 + conversations * turns_per_conv * 2,
                );
                q.push_back(mk_entry(0, None, false, false, 1, 1));
                let mut next_slot = 1i64;
                let mut seq = 2u64;
                for _ in 0..conversations {
                    let mut parent = 0i64;
                    for t in 0..turns_per_conv {
                        let exact = next_slot;
                        next_slot += 1;
                        let mut e = mk_entry(exact, Some(parent), false, false, seq, seq);
                        if let Some(link) = e.link.as_mut() {
                            link.had_child = t + 1 < turns_per_conv;
                        }
                        q.push_back(e);
                        seq += 1;
                        let rep = next_slot;
                        next_slot += 1;
                        let last_used = 1_000_000u64.saturating_sub(seq);
                        q.push_back(mk_entry(rep, Some(exact), true, false, seq, last_used));
                        seq += 1;
                        parent = exact;
                    }
                }
                q
            };
            let mut cached = std::collections::VecDeque::new();
            cached.push_back(mk_entry(0, None, false, false, 1, 1));
            let mut next_slot = 1i64;
            let mut seq = 2u64;
            let mut probe_parents = Vec::with_capacity(conversations);
            let mut retire_batches_small: Vec<Vec<i64>> = Vec::new();
            let mut retire_batches_wide: Vec<Vec<i64>> = Vec::new();
            let mut cur_wide = Vec::new();
            for c in 0..conversations {
                let mut parent = 0i64;
                let mut conv_replies = Vec::new();
                for t in 0..turns_per_conv {
                    let exact = next_slot;
                    next_slot += 1;
                    let mut e = mk_entry(exact, Some(parent), false, false, seq, seq);
                    if let Some(link) = e.link.as_mut() {
                        link.had_child = t + 1 < turns_per_conv;
                    }
                    cached.push_back(e);
                    seq += 1;
                    // Attach an unpinned reply leaf off each turn boundary (descending last_used
                    // to stress `reply_leaf_victim` pruning + parent lookup).
                    let rep = next_slot;
                    next_slot += 1;
                    let last_used = 1_000_000u64.saturating_sub(seq);
                    cached.push_back(mk_entry(rep, Some(exact), true, false, seq, last_used));
                    seq += 1;
                    conv_replies.push(rep);
                    if cur_wide.len() < 24 {
                        cur_wide.push(rep);
                    }
                    parent = exact;
                }
                probe_parents.push(parent);
                if c % 4 == 0 {
                    retire_batches_small.push(conv_replies);
                }
                if cur_wide.len() == 24 {
                    retire_batches_wide.push(std::mem::take(&mut cur_wide));
                }
            }
            let all_members: Vec<usize> = (0..cached.len()).collect();
            let protect = [probe_parents[0], probe_parents[1]];

            // 1. stale_reply_leaves
            let t0 = Instant::now();
            let mut chk_stale = 0u64;
            for i in 0..iters {
                let p = probe_parents[i % probe_parents.len()];
                let stale = stale_reply_leaves(black_box(&cached), black_box(p));
                for &s in &stale {
                    chk_stale = chk_stale
                        .wrapping_mul(1_099_511_628_211)
                        .wrapping_add(s as u64);
                }
            }
            let stale_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            // 2. spare_reply_leaf_pages
            let t1 = Instant::now();
            let mut chk_spare = 0u64;
            for _ in 0..iters {
                chk_spare = chk_spare.wrapping_add(spare_reply_leaf_pages(black_box(&cached), 128));
            }
            let spare_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

            // 3. reply_leaf_victim_iter
            let t2 = Instant::now();
            let mut chk_victim = 0u64;
            for _ in 0..iters {
                let v = reply_leaf_victim_iter(
                    black_box(&cached),
                    all_members.iter().copied(),
                    black_box(&protect),
                );
                chk_victim = chk_victim
                    .wrapping_mul(131)
                    .wrapping_add(v.unwrap_or(usize::MAX) as u64);
            }
            let victim_us = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;

            // 4. Serving::retire_reply_slots (small=4 and wide=24, timed exclusively around retire)
            let mut serving = crate::serve::tests::continuation_hit_serving(128, 16);
            let retire_iters = (iters / 6).max(32);
            let mut retire_small_dur = Duration::ZERO;
            let mut chk_retire = 0u64;
            for i in 0..retire_iters {
                *serving.cached = build_bench_cached();
                let batch = &retire_batches_small[i % retire_batches_small.len()];
                let ts = Instant::now();
                serving.retire_reply_slots(black_box(batch), "superseded");
                retire_small_dur += ts.elapsed();
                chk_retire = chk_retire
                    .wrapping_mul(131)
                    .wrapping_add(serving.cached.len() as u64)
                    .wrapping_add(serving.cached.front().map_or(0, |e| e.slot as u64))
                    .wrapping_add(serving.cached.back().map_or(0, |e| e.slot as u64));
            }
            let retire_small_us = retire_small_dur.as_secs_f64() * 1e6 / retire_iters as f64;

            let mut retire_wide_dur = Duration::ZERO;
            for i in 0..retire_iters {
                *serving.cached = build_bench_cached();
                let batch = &retire_batches_wide[i % retire_batches_wide.len()];
                let ts = Instant::now();
                serving.retire_reply_slots(black_box(batch), "superseded");
                retire_wide_dur += ts.elapsed();
                chk_retire = chk_retire
                    .wrapping_mul(131)
                    .wrapping_add(serving.cached.len() as u64)
                    .wrapping_add(serving.cached.front().map_or(0, |e| e.slot as u64))
                    .wrapping_add(serving.cached.back().map_or(0, |e| e.slot as u64));
            }
            let retire_wide_us = retire_wide_dur.as_secs_f64() * 1e6 / retire_iters as f64;

            let chk =
                chk_stale ^ chk_spare.rotate_left(17) ^ chk_victim.rotate_left(33) ^ chk_retire;
            println!(
                "BENCH_REPLY_CONTINUE {label} entries={} stale_us={stale_us:.2} spare_us={spare_us:.2} victim_us={victim_us:.2} retire4_us={retire_small_us:.2} retire24_us={retire_wide_us:.2} chk={chk:#018x}",
                cached.len()
            );
        }
    }
}
