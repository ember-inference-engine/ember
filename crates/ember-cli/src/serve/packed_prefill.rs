//! Multi-request packed cohort prefill execution.
//!
//! When the loaded package declares wide prefill graphs (`batch_capacity > 1`,
//! e.g. `packed_prefill{B}x{P}` encoder twins and
//! `terminal_packed_prefill{B}x{P}` terminal graphs from `--packed-prefill`),
//! this module groups causally ready turns from a world-agreed
//! `StepWork::prefill` boundary (or a drained burst) into multi-request packed
//! launches, sharing one expert-weight sweep across all packed lanes instead of
//! running each lane serially.
//!
//! Packages whose signed execution table declares only `batch_capacity: 1`
//! prefill graphs (`self.prefill_batches.is_empty()`) never enter this module
//! and keep the serial `prefill_step` ladder byte-for-byte.

use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use super::*;
#[cfg(test)]
use crate::contract_stage::kind;
use crate::contract_stage::PrefillBatchLaneRef;
use crate::engram_delivery::{
    engram_window_fingerprint, PackedLookaheadKey, PackedLookaheadLaneKey, PackedPromptWindow,
};
use crate::prefill_batch::{plan_cohort_wave, CohortStep, CohortTurnItem};

/// Zero-`unsafe` SplitMix64 hasher for internal packed-prefill planning tables
/// (per-wave settings groups and `(slot -> joining_index, ahead_offset)` maps).
#[derive(Default)]
struct FastPackedHasher(u64);

impl FastPackedHasher {
    #[inline]
    fn fold(&mut self, word: u64) {
        let mut z = self
            .0
            .wrapping_add(word)
            .wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.0 = z ^ (z >> 31);
    }
}

impl Hasher for FastPackedHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.fold(u64::from(b));
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.fold(u64::from(i));
    }

    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.fold(i as u32 as u64);
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.fold(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.fold(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.fold(i as u64);
    }
}

/// Canonical 4×`u64` bit representation matching
/// `lane.sampling.same_distribution(&other.sampling) && lane.budget == other.budget`:
/// `-0.0` normalizes to `+0.0`, and any `NaN`-bearing lane returns `None` so it
/// never aliases any other lane (even another `NaN` lane) under IEEE 754 `==`.
#[derive(Clone, Copy, PartialEq, Eq)]
struct SettingsGroupKey([u64; 4]);

impl std::hash::Hash for SettingsGroupKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        // Combine all four canonical 64-bit words into one mixed 64-bit value
        // before handing it to `FastPackedHasher` (single finalizer per lane).
        let h = self.0[0]
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .rotate_left(13)
            ^ self.0[1]
                .wrapping_mul(0xbf58_476d_1ce4_e5b9)
                .rotate_left(29)
            ^ self.0[2]
                .wrapping_mul(0x94d0_49bb_1331_11eb)
                .rotate_left(43)
            ^ self.0[3];
        state.write_u64(h);
    }
}

impl SettingsGroupKey {
    #[inline]
    fn canonical_f32(v: f32) -> Option<u32> {
        if v.is_nan() {
            None
        } else if v == 0.0 {
            Some(0)
        } else {
            Some(v.to_bits())
        }
    }

    #[inline]
    fn from_lane(lane: &Live) -> Option<Self> {
        let s = &lane.sampling;
        let t = Self::canonical_f32(s.temperature)?;
        let tp = Self::canonical_f32(s.top_p)?;
        let mp = Self::canonical_f32(s.min_p)?;
        let rp = Self::canonical_f32(s.repeat_penalty)?;
        let pp = Self::canonical_f32(s.presence_penalty)?;
        let fp = Self::canonical_f32(s.frequency_penalty)?;
        Some(Self([
            u64::from(t) | (u64::from(tp) << 32),
            u64::from(mp) | (u64::from(rp) << 32),
            u64::from(pp) | (u64::from(fp) << 32),
            u64::from(s.top_k as u32) | (u64::from(lane.budget) << 32),
        ]))
    }
}

type FastSettingsMap = HashMap<SettingsGroupKey, u64, BuildHasherDefault<FastPackedHasher>>;
type FastSlotCursorMap = HashMap<i64, (usize, usize), BuildHasherDefault<FastPackedHasher>>;

/// Inline bitset words for `predict_next_packed_cohort` (`64 * 64 = 4,096` lanes).
const INLINE_ADVANCING_BITSET_WORDS: usize = 64;

/// Bounded retention cap in `u64` words for [`ADVANCING_BITSET_SCRATCH`]
/// (`4,096 × 8 B = 32 KiB`, covering steady-state waves up to `262,144` lanes).
const ADVANCING_BITSET_RETAIN_WORDS: usize = 4_096;

/// Bounded retention cap in map entries for [`SLOT_CURSOR_SCRATCH`] and
/// [`SETTINGS_GROUP_SCRATCH`] after transient extreme-width spikes.
const PACKED_MAP_RETAIN_ENTRIES: usize = 4_096;

thread_local! {
    static SETTINGS_GROUP_SCRATCH: RefCell<FastSettingsMap> =
        RefCell::new(FastSettingsMap::default());
    static SLOT_CURSOR_SCRATCH: RefCell<FastSlotCursorMap> =
        RefCell::new(FastSlotCursorMap::default());
    static ADVANCING_BITSET_SCRATCH: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

/// Evaluate `f` with an optional O(1) advancing-lane bitset over `0..joining_len`:
/// - `None` when linear `.contains` is cheaper (`candidate_len <= 8 || advancing_indices.len() <= 8`).
/// - Stack-backed `[u64; 64]` (`<= 4,096` lanes) with zero heap allocations.
/// - Recycled TLS `Vec<u64>` (`> 4,096` lanes): steady-state wide waves up to
///   `ADVANCING_BITSET_RETAIN_WORDS * 64` (`262,144`) lanes stay allocation-free
///   once warmed, while transient spikes above `262,144` lanes shrink back to
///   `ADVANCING_BITSET_RETAIN_WORDS` (`32 KiB`) after use.
pub(super) fn with_advancing_bitset<R>(
    joining_len: usize,
    candidate_len: usize,
    advancing_indices: &[usize],
    f: impl FnOnce(Option<&[u64]>) -> R,
) -> R {
    if candidate_len <= 8 || advancing_indices.len() <= 8 {
        return f(None);
    }
    let words = joining_len.div_ceil(64);
    if words <= INLINE_ADVANCING_BITSET_WORDS {
        let mut stack_bits = [0u64; INLINE_ADVANCING_BITSET_WORDS];
        for &idx in advancing_indices {
            if idx < joining_len {
                stack_bits[idx >> 6] |= 1u64 << (idx & 63);
            }
        }
        return f(Some(&stack_bits[..words]));
    }
    let mut f = Some(f);
    let tls_result = ADVANCING_BITSET_SCRATCH
        .try_with(|cell| {
            cell.try_borrow_mut().ok().map(|mut bits| {
                bits.clear();
                bits.resize(words, 0);
                for &idx in advancing_indices {
                    if idx < joining_len {
                        bits[idx >> 6] |= 1u64 << (idx & 63);
                    }
                }
                let out = (f.take().unwrap())(Some(&bits));
                bits.clear();
                if bits.capacity() > ADVANCING_BITSET_RETAIN_WORDS {
                    bits.shrink_to(ADVANCING_BITSET_RETAIN_WORDS);
                }
                out
            })
        })
        .ok()
        .flatten();
    if let Some(out) = tls_result {
        return out;
    }
    let mut heap_bits = vec![0u64; words];
    for &idx in advancing_indices {
        if idx < joining_len {
            heap_bits[idx >> 6] |= 1u64 << (idx & 63);
        }
    }
    (f.take().unwrap())(Some(&heap_bits))
}

/// Resolve every planned prefill turn to `(joining_index, ahead_offset)` matching
/// `joining.iter().position(|lane| lane.slot == turn.slot)` (first-wins on
/// duplicate joiner slots) and per-slot turn counts.
fn resolve_planned_prefill_turns(
    joining: &[Live],
    prefill: &[crate::launch_plan::PrefillTurn],
) -> Result<Vec<(usize, usize)>> {
    let mut resolved_turns: Vec<(usize, usize)> = Vec::with_capacity(prefill.len());
    if prefill.len() <= 8 && joining.len() <= 16 {
        let mut per_slot_offset: Vec<(i64, usize)> = Vec::new();
        for turn in prefill {
            let Some(index) = joining.iter().position(|lane| lane.slot == turn.slot) else {
                anyhow::bail!(
                    "launch plan: prefill turn for slot {} but this rank does not stage it",
                    turn.slot
                );
            };
            let ahead_offset = if let Some((_, count)) = per_slot_offset
                .iter_mut()
                .find(|(slot, _)| *slot == turn.slot)
            {
                let cur = *count;
                *count += 1;
                cur
            } else {
                per_slot_offset.push((turn.slot, 1));
                0
            };
            resolved_turns.push((index, ahead_offset));
        }
        return Ok(resolved_turns);
    }

    let resolve_with =
        |slot_map: &mut FastSlotCursorMap, resolved: &mut Vec<(usize, usize)>| -> Result<()> {
            slot_map.clear();
            slot_map.reserve(joining.len());
            for (idx, lane) in joining.iter().enumerate() {
                // First-wins matches `joining.iter().position(...)`.
                slot_map.entry(lane.slot).or_insert((idx, 0));
            }
            for turn in prefill {
                let Some((index, count)) = slot_map.get_mut(&turn.slot) else {
                    anyhow::bail!(
                        "launch plan: prefill turn for slot {} but this rank does not stage it",
                        turn.slot
                    );
                };
                let ahead_offset = *count;
                *count += 1;
                resolved.push((*index, ahead_offset));
            }
            Ok(())
        };
    SLOT_CURSOR_SCRATCH.with(|cell| {
        if let Ok(mut slot_map) = cell.try_borrow_mut() {
            let res = resolve_with(&mut slot_map, &mut resolved_turns);
            if slot_map.capacity() > PACKED_MAP_RETAIN_ENTRIES {
                slot_map.clear();
                slot_map.shrink_to(PACKED_MAP_RETAIN_ENTRIES);
            }
            res
        } else {
            let mut slot_map = FastSlotCursorMap::with_capacity_and_hasher(
                joining.len(),
                BuildHasherDefault::default(),
            );
            resolve_with(&mut slot_map, &mut resolved_turns)
        }
    })?;
    Ok(resolved_turns)
}

/// Resolve every drained prefill turn in `prefill` to its unique first-wins
/// lane index in `joining`, validating that each named slot exists and still
/// has a staged rung left. Uses `SLOT_CURSOR_SCRATCH` for wide queues (`O(N)`)
/// instead of `O(|prefill| * |joining| + |prefill|^2)` linear scans.
fn resolve_drained_prefill_lane_indices(
    joining: &[Live],
    prefill: &[crate::launch_plan::PrefillTurn],
) -> Result<Vec<usize>> {
    let mut lane_indices = Vec::with_capacity(prefill.len());
    if prefill.len() <= 8 && joining.len() <= 16 {
        for turn in prefill {
            let Some(index) = joining.iter().position(|lane| lane.slot == turn.slot) else {
                anyhow::bail!(
                    "launch plan: drained prefill names slot {} but this rank does not stage it",
                    turn.slot
                );
            };
            if joining[index].prefill.is_none() && joining[index].mtp_prefill.is_none() {
                anyhow::bail!(
                    "launch plan: drained prefill names slot {} but this rank has no rung left",
                    turn.slot
                );
            }
            if !lane_indices.contains(&index) {
                lane_indices.push(index);
            }
        }
        return Ok(lane_indices);
    }

    let resolve_with = |slot_map: &mut FastSlotCursorMap, out: &mut Vec<usize>| -> Result<()> {
        slot_map.clear();
        slot_map.reserve(joining.len());
        for (idx, lane) in joining.iter().enumerate() {
            // First-wins matches `joining.iter().position(...)`.
            slot_map.entry(lane.slot).or_insert((idx, 0));
        }
        for turn in prefill {
            let Some((index, seen)) = slot_map.get_mut(&turn.slot) else {
                anyhow::bail!(
                    "launch plan: drained prefill names slot {} but this rank does not stage it",
                    turn.slot
                );
            };
            let idx = *index;
            if joining[idx].prefill.is_none() && joining[idx].mtp_prefill.is_none() {
                anyhow::bail!(
                    "launch plan: drained prefill names slot {} but this rank has no rung left",
                    turn.slot
                );
            }
            if *seen == 0 {
                *seen = 1;
                out.push(idx);
            }
        }
        Ok(())
    };
    SLOT_CURSOR_SCRATCH.with(|cell| {
        if let Ok(mut slot_map) = cell.try_borrow_mut() {
            let res = resolve_with(&mut slot_map, &mut lane_indices);
            if slot_map.capacity() > PACKED_MAP_RETAIN_ENTRIES {
                slot_map.clear();
                slot_map.shrink_to(PACKED_MAP_RETAIN_ENTRIES);
            }
            res
        } else {
            let mut slot_map = FastSlotCursorMap::with_capacity_and_hasher(
                joining.len(),
                BuildHasherDefault::default(),
            );
            resolve_with(&mut slot_map, &mut lane_indices)
        }
    })?;
    Ok(lane_indices)
}

/// Predicted next packed prefill cohort for host Engram lookahead and graph
/// pre-instantiation while the current packed cohort executes on the device.
pub(super) struct PlannedNextPacked {
    pub(super) graph: String,
    /// `(lane_index_in_joining, prompt_start, prompt_end)` in exact packed lane
    /// order. `PackedLookaheadKey` fingerprints are computed lazily only when
    /// `next.graph` actually consumes Engram (avoiding wasted token hashing on
    /// non-Engram waves and double-hashing when checking admission gathers).
    pub(super) lane_windows: Vec<(usize, usize, usize)>,
}

#[cfg(test)]
impl PlannedNextPacked {
    fn lookahead_key(&self, joining: &[Live]) -> PackedLookaheadKey {
        build_packed_lookahead_key(joining, &self.lane_windows)
    }
}

/// Fail-closed conditions gating whether a non-sampling packed prefill cohort
/// `C_k` may defer its stream drain into the immediately following packed
/// cohort `C_{k+1}` via depth-2 event-fenced pipelining.
///
/// Mirrors [`super::prefill::pipeline::PrefillPipelineEligibility`] for
/// multi-request packed cohorts: all H2D staging copies and packed graph
/// launches run FIFO on `self.stream`, `prefill_upload` and `prefill_upload_alt`
/// ping-pong so `C_{k+1}` never overwrites `C_k`'s in-flight pinned staging,
/// and `C_k` retires via `wait_event_watched(&end_k)` + `finish_engram_delivery`
/// immediately after `C_{k+1}` launches — preserving `STAGING_FRAMES == 2`
/// before `prefetch_packed_prefill_lookahead(C_{k+2})`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PackedPipelineEligibility {
    /// `--deterministic` disables depth-2 pipelining and preserves per-cohort sync.
    pub(crate) deterministic: bool,
    /// Production device session (`self.s.session.is_some()`); CPU scripted
    /// replays stay on the synchronous replay path.
    pub(crate) has_session: bool,
    /// `EMBER_STATE_WRITE` requires a host-visible sync between launches.
    pub(crate) state_write_enabled: bool,
    /// Shutdown has been requested; drain promptly rather than queueing more work.
    pub(crate) shutdown_requested: bool,
    /// Another multi-lane packed cohort follows immediately in this planned
    /// boundary or drained wave (no intervening serial step or decode wave).
    pub(crate) has_next_packed: bool,
    /// Sampling cohorts (including MTP `last_prefill` rungs) must drain
    /// synchronously so logits/publication/admission reads observe completed
    /// completion rows.
    pub(crate) is_sampling: bool,
    /// Every lane in `C_k` still has at least one trailing rung left and has
    /// not refused a prior restore.
    pub(crate) any_lane_at_end: bool,
    /// A valid `(begin_k, end_k)` event pair was recorded on `self.stream`.
    pub(crate) has_events: bool,
    /// Alternate pinned upload bank (`prefill_upload_alt`) is currently clean.
    pub(crate) alt_upload_unsynced: bool,
    /// `C_{k+1}` consumes Engram on a full-Engram package yet neither a packed
    /// host lookahead nor per-lane admission gathers are armed, so `C_{k+1}`
    /// would fall back to the shared mailbox ring word.
    pub(crate) next_engram_unarmed: bool,
}

/// Pure predicate deciding whether packed cohort `C_k` may defer its drain into
/// `C_{k+1}`.
#[inline]
pub(crate) fn can_pipeline_packed_cohort(e: &PackedPipelineEligibility) -> bool {
    !e.deterministic
        && e.has_session
        && !e.state_write_enabled
        && !e.shutdown_requested
        && e.has_next_packed
        && !e.is_sampling
        && !e.any_lane_at_end
        && e.has_events
        && !e.alt_upload_unsynced
        && !e.next_engram_unarmed
}

/// Deferred non-sampling packed prefill cohort `C_k` executing on `self.stream`
/// while `C_{k+1}` stages into the idle upload bank and launches behind it.
struct PendingPackedCohort {
    graph: String,
    first_slot: Option<i64>,
    lane_count: usize,
    total_tokens: usize,
    record: Option<(usize, i64)>,
    launch_began: std::time::Instant,
    perf_started: std::time::Instant,
    copy_us: u64,
    profile_prefill: bool,
    begin_event: super::DenseEvent,
    end_event: super::DenseEvent,
    engram_guard: Option<crate::engram_delivery::EngramTicketGuard>,
    staged_owner: super::mtp::wave_upload::PageableUploadOwner,
}

#[inline]
fn packed_lane_key_with_hash(
    lane: &Live,
    start: usize,
    end: usize,
    prompt_hash: u64,
) -> PackedLookaheadLaneKey {
    PackedLookaheadLaneKey {
        slot: lane.slot,
        generation: lane.resume.generation,
        start,
        end,
        prompt_hash,
    }
}

fn packed_lane_key(lane: &Live, start: usize, end: usize) -> PackedLookaheadLaneKey {
    packed_lane_key_with_hash(
        lane,
        start,
        end,
        engram_window_fingerprint(&lane.ids, start, end),
    )
}

#[cfg(test)]
fn build_packed_lookahead_key(
    joining: &[Live],
    lane_windows: &[(usize, usize, usize)],
) -> PackedLookaheadKey {
    let lanes = lane_windows
        .iter()
        .map(|&(idx, start, end)| packed_lane_key(&joining[idx], start, end))
        .collect();
    PackedLookaheadKey { lanes }
}

/// True when every lane in `lane_windows` already holds an admission-time
/// `PrearmedEngram::Gathered` matching its exact `(start, end, prompt_hash)`.
///
/// Checks `prearmed` presence BEFORE computing `engram_window_fingerprint` so
/// lanes without an admission gather return `false` with zero token hashing.
fn all_lanes_already_gathered(joining: &[Live], lane_windows: &[(usize, usize, usize)]) -> bool {
    !lane_windows.is_empty()
        && lane_windows.iter().all(|&(idx, start, end)| {
            let lane = &joining[idx];
            let prearmed = lane
                .mtp_prefill
                .as_ref()
                .and_then(|s| s.prearmed.as_ref())
                .or_else(|| lane.prefill.as_ref().and_then(|s| s.prearmed.as_ref()));
            match prearmed {
                Some(PrearmedEngram::Gathered { pending, .. }) => {
                    let fp = engram_window_fingerprint(&lane.ids, start, end);
                    pending.matches_window(start, end, fp)
                }
                _ => false,
            }
        })
}

/// Single-pass fused check-or-build for next-cohort Engram lookahead:
/// returns `None` when every lane in `lane_windows` already holds a matching
/// admission-time `PrearmedEngram::Gathered`, or `Some(PackedLookaheadKey)`
/// reusing any fingerprints already computed for earlier lanes (at most `1×`
/// `engram_window_fingerprint` per lane instead of `2×`).
pub(super) fn build_packed_lookahead_key_if_needed(
    joining: &[Live],
    lane_windows: &[(usize, usize, usize)],
) -> Option<PackedLookaheadKey> {
    if lane_windows.is_empty() {
        return Some(PackedLookaheadKey { lanes: Vec::new() });
    }
    let mut keys: Vec<PackedLookaheadLaneKey> = Vec::new();
    let mut all_gathered = true;
    for (pos, &(idx, start, end)) in lane_windows.iter().enumerate() {
        let lane = &joining[idx];
        if all_gathered {
            let prearmed = lane
                .mtp_prefill
                .as_ref()
                .and_then(|s| s.prearmed.as_ref())
                .or_else(|| lane.prefill.as_ref().and_then(|s| s.prearmed.as_ref()));
            if let Some(PrearmedEngram::Gathered { pending, .. }) = prearmed {
                let fp = engram_window_fingerprint(&lane.ids, start, end);
                if pending.matches_window(start, end, fp) {
                    if keys.capacity() == 0 {
                        keys.reserve(lane_windows.len());
                    }
                    keys.push(packed_lane_key_with_hash(lane, start, end, fp));
                    continue;
                }
                // Mismatch on lane `pos`: promote to key build reusing `fp` and
                // all fingerprints already collected in `keys[..pos]`.
                all_gathered = false;
                if keys.capacity() == 0 {
                    keys.reserve(lane_windows.len());
                }
                keys.push(packed_lane_key_with_hash(lane, start, end, fp));
                continue;
            }
            all_gathered = false;
            if keys.capacity() == 0 {
                keys.reserve(lane_windows.len());
            }
            debug_assert_eq!(keys.len(), pos);
        }
        keys.push(packed_lane_key(lane, start, end));
    }
    if all_gathered {
        None
    } else {
        Some(PackedLookaheadKey { lanes: keys })
    }
}

/// Patch trailing pre-staged rungs (`from..reports.len()`) so every subsequent
/// rung in a lane's stored ladder keeps a strictly monotonic
/// `submission_sequence` and matching `frame_index` after an earlier rung
/// executed at a shared `cohort_seq`.
#[cfg(test)]
pub(crate) fn bump_trailing_ladder_sequences(
    frame: &mut ember_core::Frame,
    reports: &mut [crate::contract_stage::Report],
    from: usize,
    next_seq: i64,
    completion_frames: i64,
) {
    let mut empty = crate::contract_stage::DeferredLocalLaunches::default();
    bump_trailing_ladder_sequences_with_local(
        frame,
        &mut empty,
        reports,
        from,
        next_seq,
        completion_frames,
    );
}

/// Counterpart of [`bump_trailing_ladder_sequences`] that also patches
/// `submission_sequence` and `frame_index` on any zero-materialization
/// [`crate::contract_stage::DeferredLocalLaunches`] entries (such as trailing
/// `snapshot*` rungs).
pub(crate) fn bump_trailing_ladder_sequences_with_local(
    frame: &mut ember_core::Frame,
    local_launches: &mut crate::contract_stage::DeferredLocalLaunches,
    reports: &mut [crate::contract_stage::Report],
    from: usize,
    mut next_seq: i64,
    completion_frames: i64,
) {
    if from >= reports.len() {
        return;
    }
    let frames = completion_frames.max(1);
    const INLINE_RUNG_WORDS: usize = 8; // covers up to 512 trailing rungs on stack
    let tail_len = reports.len() - from;
    let words_needed = tail_len.div_ceil(64);
    let mut inline_bits = [0u64; INLINE_RUNG_WORDS];
    let mut heap_bits: Vec<u64> = if words_needed > INLINE_RUNG_WORDS {
        vec![0u64; words_needed]
    } else {
        Vec::new()
    };
    let bits: &mut [u64] = if words_needed > INLINE_RUNG_WORDS {
        &mut heap_bits
    } else {
        &mut inline_bits[..words_needed]
    };

    let mut first_changed = usize::MAX;
    let mut last_changed = 0usize;
    let mut changed_count = 0usize;
    for (rel, report) in reports[from..].iter_mut().enumerate() {
        if report.sequence >= next_seq {
            next_seq = report.sequence.saturating_add(1);
            continue;
        }
        report.sequence = next_seq;
        report.frame = next_seq.rem_euclid(frames) as usize;
        next_seq = next_seq.saturating_add(1);
        let idx = from + rel;
        if first_changed == usize::MAX {
            first_changed = idx;
        }
        last_changed = idx;
        changed_count += 1;
        bits[rel >> 6] |= 1u64 << (rel & 63);
    }
    if changed_count == 0 {
        return;
    }

    // Single pass over `frame.writes` covering every changed run without
    // assuming launch order or rewriting unchanged reports. Pre-filter by
    // changed-launch span and target buffer byte lengths (19 / 11) before
    // dereferencing heap string bytes or write data.
    const SEQ_LEN: usize = "submission_sequence".len();
    const FRAME_LEN: usize = "frame_index".len();
    let span = last_changed - first_changed;
    let all_contiguous = changed_count == span + 1;
    for write in &mut frame.writes {
        if write.launch.wrapping_sub(first_changed) > span {
            continue;
        }
        let blen = write.buffer.len();
        if blen != SEQ_LEN && blen != FRAME_LEN {
            continue;
        }
        if !all_contiguous {
            let rel = write.launch - from;
            if (bits[rel >> 6] & (1u64 << (rel & 63))) == 0 {
                continue;
            }
        }
        let report = &reports[write.launch];
        patch_ladder_write(write, report.sequence, report.frame);
    }
    local_launches.patch_sequences(
        reports,
        from,
        first_changed,
        last_changed,
        all_contiguous,
        bits,
    );
}

fn patch_ladder_write(write: &mut ember_core::FrameWrite, new_seq: i64, new_frame: usize) {
    let Some(data) = write.data.as_mut() else {
        return;
    };
    let value = match write.buffer.as_str() {
        "submission_sequence" => new_seq,
        "frame_index" => new_frame as i64,
        _ => return,
    };
    match data.len() {
        8 => data.copy_from_slice(&value.to_le_bytes()),
        4 => data.copy_from_slice(&(value as i32).to_le_bytes()),
        _ => {}
    }
}

/// Deterministic shared-settings equivalence class per turn index (no hash
/// seed dependence across ranks), delivered via `emit(pos, group)` to avoid
/// intermediate `Vec<u64>` allocations on hot cohort planning loops.
fn write_cohort_settings_groups(
    joining: &[Live],
    lane_indices: &[usize],
    mut emit: impl FnMut(usize, u64),
) {
    if lane_indices.len() <= 8 {
        for (pos, &lane_idx) in lane_indices.iter().enumerate() {
            let lane = &joining[lane_idx];
            let mut group = pos as u64;
            for (earlier_pos, &earlier_idx) in lane_indices[..pos].iter().enumerate() {
                let other = &joining[earlier_idx];
                if lane.sampling.same_distribution(&other.sampling) && lane.budget == other.budget {
                    group = earlier_pos as u64;
                    break;
                }
            }
            emit(pos, group);
        }
        return;
    }
    // Fast inline scan for up to 16 distinct canonical settings (zero HashMap
    // setup/clear overhead on homogeneous or low-cardinality multi-tenant waves),
    // seamlessly promoting to a recycled TLS SplitMix64 map once cardinality
    // exceeds 16.
    const INLINE_GROUPS: usize = 16;
    let mut inline: [(SettingsGroupKey, u64); INLINE_GROUPS] =
        [(SettingsGroupKey([0; 4]), 0); INLINE_GROUPS];
    let mut inline_len = 0usize;
    let mut last_key: Option<(SettingsGroupKey, u64)> = None;
    let mut overflow_pos: Option<usize> = None;

    for (pos, &lane_idx) in lane_indices.iter().enumerate() {
        let Some(key) = SettingsGroupKey::from_lane(&joining[lane_idx]) else {
            emit(pos, pos as u64);
            continue;
        };
        if let Some((lk, lg)) = last_key {
            if lk == key {
                emit(pos, lg);
                continue;
            }
        }
        if let Some(&(_, g)) = inline[..inline_len].iter().find(|&&(k, _)| k == key) {
            last_key = Some((key, g));
            emit(pos, g);
            continue;
        }
        if inline_len < INLINE_GROUPS {
            let g = pos as u64;
            inline[inline_len] = (key, g);
            inline_len += 1;
            last_key = Some((key, g));
            emit(pos, g);
        } else {
            overflow_pos = Some(pos);
            break;
        }
    }
    let Some(start_pos) = overflow_pos else {
        return;
    };

    let finish_with = |seen: &mut FastSettingsMap, emit: &mut dyn FnMut(usize, u64)| {
        seen.clear();
        for &(k, g) in &inline[..inline_len] {
            seen.insert(k, g);
        }
        let mut last = last_key;
        for (offset, &lane_idx) in lane_indices[start_pos..].iter().enumerate() {
            let pos = start_pos + offset;
            let Some(key) = SettingsGroupKey::from_lane(&joining[lane_idx]) else {
                emit(pos, pos as u64);
                continue;
            };
            if let Some((lk, lg)) = last {
                if lk == key {
                    emit(pos, lg);
                    continue;
                }
            }
            let group = *seen.entry(key).or_insert(pos as u64);
            last = Some((key, group));
            emit(pos, group);
        }
    };
    SETTINGS_GROUP_SCRATCH.with(|cell| {
        if let Ok(mut seen) = cell.try_borrow_mut() {
            finish_with(&mut seen, &mut emit);
            if seen.capacity() > PACKED_MAP_RETAIN_ENTRIES {
                seen.clear();
                seen.shrink_to(PACKED_MAP_RETAIN_ENTRIES);
            }
        } else {
            let mut seen = FastSettingsMap::with_capacity_and_hasher(
                inline_len + (lane_indices.len() - start_pos).min(64),
                BuildHasherDefault::default(),
            );
            finish_with(&mut seen, &mut emit);
        }
    });
}

#[inline]
fn assign_cohort_settings_groups(
    joining: &[Live],
    lane_indices: &[usize],
    items: &mut [CohortTurnItem],
) {
    debug_assert_eq!(lane_indices.len(), items.len());
    write_cohort_settings_groups(joining, lane_indices, |pos, group| {
        items[pos].settings_group = group;
    });
}

#[cfg(test)]
fn cohort_settings_groups(joining: &[Live], lane_indices: &[usize]) -> Vec<u64> {
    let mut groups = Vec::with_capacity(lane_indices.len());
    write_cohort_settings_groups(joining, lane_indices, |_, group| {
        groups.push(group);
    });
    groups
}

/// Boot-time property of the wide launch candidates (not their encoder twins).
/// If any candidate shares a distribution or budget, the planner must group
/// sampling lanes by settings before it knows which graph the group will fit.
pub(super) fn packed_graphs_bind_shared_sampling(
    batches: &[BatchGraph],
    graphs: &[ember_core::GraphContract],
) -> bool {
    batches.iter().any(|batch| {
        graphs
            .iter()
            .find(|graph| graph.name == batch.name)
            .is_some_and(crate::contract_stage::has_shared_sampling_input)
    }) || graphs.iter().any(|graph| {
        crate::prefill_policy::is_coexec_packed_terminal_prefill(&graph.name)
            && crate::contract_stage::has_shared_sampling_input(graph)
    })
}

/// Per-lane / per-report eligibility checks for multi-request packed text
/// prefill (everything except the contract-catalog graph-kind lookup).
#[inline]
pub(super) fn lane_report_packable_fields(
    lane: &Live,
    report: &crate::contract_stage::Report,
) -> bool {
    if report.prompt_end <= report.prompt_start || report.prompt_end > lane.ids.len() {
        return false;
    }
    if report.boundary.is_some() {
        return false;
    }
    if lane.grammar.is_some() || lane.logprobs.is_some() {
        return false;
    }
    // Packed-mask lanes require MTP speculative prefill (never dense prefill).
    // Prompt-opened DSML frames keep the serial prefill overlay; structured
    // output (`response_format`) cohorts stage per-slot `DirectGrammarOverride`
    // rows inline on sampling packed/upcast launches.
    if lane.packed_mask().is_some_and(|mask| {
        lane.mtp_prefill.is_none() || (!mask.is_structured() && mask.needs_prefill_overlay())
    }) {
        return false;
    }
    if lane.had_images
        || !lane.images.is_empty()
        || lane.mtp_prefill.as_ref().is_some_and(|state| state.media)
    {
        return false;
    }
    true
}

impl Serving {
    /// Number of completion record frames in the loaded plan (`>= 1`).
    pub(super) fn completion_frame_count(&self) -> i64 {
        let plan = self.load_plan();
        if let Some(frames) = self
            .wide_stage
            .dp_ep_graphs
            .borrow()
            .cached_completion_frame_count(plan)
        {
            return frames;
        }
        self.wide_stage
            .dp_ep_graphs
            .borrow_mut()
            .refresh_completion_frame_count(plan)
    }

    /// Whether a single staged prefill rung on `lane` can legally ride in a
    /// multi-request packed text prefill graph.
    ///
    /// Every condition uses replicated world-agreed request and catalog state
    /// (never rank-local clocks or rank-local restore-refusal flags) so every
    /// rank produces the exact same eligibility vector.
    pub(super) fn lane_report_packable(
        &self,
        lane: &Live,
        report: &crate::contract_stage::Report,
    ) -> bool {
        if !lane_report_packable_fields(lane, report) {
            return false;
        }
        // On a real package, confirm the staged rung's graph is a plain text
        // prefill (not init/restore/snapshot/scored_prefill/vision/audio) and
        // never downgrade a pre-snapshot complete prefill (`terminal_prefill*`
        // with `sample == false`) onto an encoder-only packed prefill graph.
        // On a scripted CPU test with an empty model graph table, trust the
        // non-empty prompt window `[prompt_start, prompt_end)`.
        let graph_index = self.dp_ep_graph_index();
        graph_index.is_prefill_graph(&report.graph)
            && !graph_index.requires_complete_non_sampling_prefill(&report.graph, report.sample)
    }

    /// Predict the next packed prefill cohort across `candidate_indices`,
    /// advancing any lane in `advancing_indices` by `+ 1` rung (the cohort
    /// currently in flight on the GPU).
    pub(super) fn predict_next_packed_cohort(
        &self,
        joining: &[Live],
        candidate_indices: &[usize],
        advancing_indices: &[usize],
    ) -> Option<PlannedNextPacked> {
        if self.prefill_batches.is_empty() {
            return None;
        }
        let mut active_indices: Vec<usize> = Vec::with_capacity(candidate_indices.len());
        let mut active_windows: Vec<(usize, usize)> = Vec::with_capacity(candidate_indices.len());
        let mut items: Vec<CohortTurnItem> = Vec::with_capacity(candidate_indices.len());
        // Replace `O(|candidate_indices| * |advancing_indices|)` linear scans
        // with an `O(1)` stack/TLS-recycled bitset membership check for wide queues.
        with_advancing_bitset(
            joining.len(),
            candidate_indices.len(),
            advancing_indices,
            |bitset_opt| {
                for &index in candidate_indices {
                    let lane = &joining[index];
                    let is_advancing = match bitset_opt {
                        Some(bits) => (bits[index >> 6] & (1u64 << (index & 63))) != 0,
                        None => advancing_indices.contains(&index),
                    };
                    let step_offset = usize::from(is_advancing);
                    let is_mtp = lane.mtp_prefill.is_some();
                    let report = if let Some(state) = lane.mtp_prefill.as_ref() {
                        state.reports.get(state.next + step_offset)
                    } else {
                        lane.prefill
                            .as_ref()
                            .and_then(|state| state.reports.get(state.next + step_offset))
                    };
                    let Some(report) = report else {
                        continue;
                    };
                    let tokens = report.prompt_end.saturating_sub(report.prompt_start);
                    let eligible = self.lane_report_packable(lane, report);
                    active_indices.push(index);
                    active_windows.push((report.prompt_start, report.prompt_end));
                    items.push(CohortTurnItem {
                        slot: lane.slot,
                        tokens,
                        sample: report.sample,
                        is_mtp,
                        eligible,
                        settings_group: 0,
                    });
                }
            },
        );
        if active_indices.len() < 2 {
            return None;
        }
        let enforce_shared = self.prefill_shared_sampling;
        if enforce_shared {
            assign_cohort_settings_groups(joining, &active_indices, &mut items);
        }
        let steps = plan_cohort_wave(
            self.prefill_batch,
            &self.prefill_batches,
            &items,
            enforce_shared,
        );
        let Some(CohortStep::Packed {
            graph,
            turn_indices,
            ..
        }) = steps.into_iter().next()
        else {
            return None;
        };
        if turn_indices.len() < 2 {
            return None;
        }
        let lane_windows: Vec<(usize, usize, usize)> = turn_indices
            .into_iter()
            .map(|pos| {
                let (start, end) = active_windows[pos];
                (active_indices[pos], start, end)
            })
            .collect();
        Some(PlannedNextPacked {
            graph,
            lane_windows,
        })
    }

    /// Build a lookahead hint when the immediately following step in a planned
    /// `work.prefill` wave is another multi-lane `CohortStep::Packed`.
    fn next_planned_packed_hint(
        joining: &[Live],
        work: &crate::launch_plan::StepWork,
        lane_indices: &[usize],
        steps: &[CohortStep],
        step_idx: usize,
    ) -> Option<PlannedNextPacked> {
        let Some(CohortStep::Packed {
            graph,
            turn_indices,
            ..
        }) = steps.get(step_idx + 1)
        else {
            return None;
        };
        if turn_indices.len() < 2 {
            return None;
        }
        let mut lane_windows = Vec::with_capacity(turn_indices.len());
        for &turn_idx in turn_indices {
            let lane_idx = lane_indices[turn_idx];
            let turn = &work.prefill[turn_idx];
            if turn.start >= turn.end || turn.end > joining[lane_idx].ids.len() {
                return None;
            }
            lane_windows.push((lane_idx, turn.start, turn.end));
        }
        Some(PlannedNextPacked {
            graph: graph.clone(),
            lane_windows,
        })
    }

    /// Build a lookahead hint when the immediately following step in a drained
    /// cohort wave is another multi-lane `CohortStep::Packed`.
    fn next_drained_packed_hint(
        joining: &[Live],
        active_indices: &[usize],
        steps: &[CohortStep],
        step_idx: usize,
    ) -> Option<PlannedNextPacked> {
        let Some(CohortStep::Packed {
            graph,
            turn_indices,
            ..
        }) = steps.get(step_idx + 1)
        else {
            return None;
        };
        if turn_indices.len() < 2 {
            return None;
        }
        let mut lane_windows = Vec::with_capacity(turn_indices.len());
        for &pos in turn_indices {
            let lane_idx = active_indices[pos];
            let (start, end) = Self::staged_window(&joining[lane_idx])?;
            if start >= end || end > joining[lane_idx].ids.len() {
                return None;
            }
            lane_windows.push((lane_idx, start, end));
        }
        Some(PlannedNextPacked {
            graph: graph.clone(),
            lane_windows,
        })
    }

    /// Execute one boundary's planned `work.prefill` turns using packed
    /// multi-request prefill launches wherever two or more causally ready turns
    /// fit a declared wide graph (`batch_capacity > 1`).
    ///
    /// Falls back transparently to the exact serial `prefill_step` path for
    /// single turns, lifecycle rungs (`init`/`restore`/`snapshot`), grammar or
    /// logprob lanes, or any cohort that cannot pack cleanly.
    pub(super) fn run_planned_prefill_turns(
        &mut self,
        joining: &mut [Live],
        work: &crate::launch_plan::StepWork,
        cross_rank: bool,
        advanced: &mut Vec<i64>,
    ) -> Result<()> {
        // Resolve every planned turn to its lane index and staged report
        // (validating slot presence identically to the serial loop).
        let mut lane_indices = Vec::with_capacity(work.prefill.len());
        let mut items = Vec::with_capacity(work.prefill.len());
        let resolved_turns = resolve_planned_prefill_turns(joining, &work.prefill)?;
        for (turn, (index, ahead_offset)) in work.prefill.iter().zip(resolved_turns) {
            let is_mtp = joining[index].mtp_prefill.is_some();
            let report = if let Some(state) = joining[index].mtp_prefill.as_ref() {
                state.reports.get(state.next + ahead_offset)
            } else {
                joining[index]
                    .prefill
                    .as_ref()
                    .and_then(|state| state.reports.get(state.next + ahead_offset))
            };
            let eligible = report.is_some_and(|r| {
                (r.prompt_start, r.prompt_end) == (turn.start, turn.end)
                    && self.lane_report_packable(&joining[index], r)
            });
            let sample = report.is_some_and(|r| r.sample);
            lane_indices.push(index);
            items.push(CohortTurnItem {
                slot: turn.slot,
                tokens: turn.tokens,
                sample,
                is_mtp,
                eligible,
                settings_group: 0,
            });
        }
        let enforce_shared = self.prefill_shared_sampling;
        if enforce_shared {
            assign_cohort_settings_groups(joining, &lane_indices, &mut items);
        }
        let steps = plan_cohort_wave(
            self.prefill_batch,
            &self.prefill_batches,
            &items,
            enforce_shared,
        );

        let mut pending_packed: Option<PendingPackedCohort> = None;
        let result = self.run_planned_prefill_steps(
            joining,
            work,
            &lane_indices,
            &steps,
            cross_rank,
            advanced,
            &mut pending_packed,
        );
        match result {
            Ok(()) => self.drain_pending_packed_cohort(&mut pending_packed),
            Err(error) => {
                if let Some(prev) = pending_packed.take() {
                    self.settle_pending_packed_on_error(prev);
                }
                Err(error)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_planned_prefill_steps(
        &mut self,
        joining: &mut [Live],
        work: &crate::launch_plan::StepWork,
        lane_indices: &[usize],
        steps: &[CohortStep],
        cross_rank: bool,
        advanced: &mut Vec<i64>,
        pending_packed: &mut Option<PendingPackedCohort>,
    ) -> Result<()> {
        let mut step_idx = 0usize;
        let mut live_turns: Vec<usize> = Vec::new();
        let mut packed_lane_indices: Vec<usize> = Vec::new();
        while step_idx < steps.len() {
            match &steps[step_idx] {
                &CohortStep::Serial(first_turn) => {
                    self.drain_pending_packed_cohort(pending_packed)?;
                    let slot = work.prefill[first_turn].slot;
                    let mut run_end = step_idx + 1;
                    while let Some(&CohortStep::Serial(next_turn)) = steps.get(run_end) {
                        if next_turn == first_turn + (run_end - step_idx)
                            && work.prefill[next_turn].slot == slot
                        {
                            run_end += 1;
                        } else {
                            break;
                        }
                    }
                    let run_len = run_end - step_idx;
                    self.run_planned_serial_prefill_run(
                        joining,
                        &work.prefill[first_turn..first_turn + run_len],
                        work.budget.runnable_joiners,
                        cross_rank,
                        advanced,
                    )?;
                    step_idx = run_end;
                    continue;
                }
                CohortStep::Packed {
                    graph,
                    sample,
                    is_mtp,
                    turn_indices,
                    ..
                } => {
                    let sample = *sample;
                    let is_mtp = *is_mtp;
                    // Re-verify every lane's live staged window immediately
                    // before packing (a prior serial restore refusal on a
                    // single-rank server can end or re-stage a lane's ladder).
                    live_turns.clear();
                    live_turns.reserve(turn_indices.len());
                    for &turn_idx in turn_indices {
                        let turn = &work.prefill[turn_idx];
                        let index = lane_indices[turn_idx];
                        let staged = Self::staged_window(&joining[index]);
                        if staged != Some((turn.start, turn.end)) {
                            if advanced.contains(&turn.slot) && (staged.is_none() || !cross_rank) {
                                continue;
                            }
                            anyhow::bail!(
                                "launch plan: slot {} plans prefill window [{}, {}) but this rank \
                                 staged {staged:?}",
                                turn.slot,
                                turn.start,
                                turn.end
                            );
                        }
                        if joining[index].mtp_prefill.is_some() == is_mtp {
                            live_turns.push(turn_idx);
                        } else {
                            self.drain_pending_packed_cohort(pending_packed)?;
                            self.run_one_serial_planned_turn(
                                joining,
                                index,
                                turn,
                                work.budget.runnable_joiners,
                                cross_rank,
                                advanced,
                            )?;
                        }
                    }
                    if live_turns.len() < 2 {
                        self.drain_pending_packed_cohort(pending_packed)?;
                        for &turn_idx in &live_turns {
                            self.run_one_serial_planned_turn(
                                joining,
                                lane_indices[turn_idx],
                                &work.prefill[turn_idx],
                                work.budget.runnable_joiners,
                                cross_rank,
                                advanced,
                            )?;
                        }
                        step_idx += 1;
                        continue;
                    }
                    packed_lane_indices.clear();
                    packed_lane_indices
                        .extend(live_turns.iter().map(|&turn_idx| lane_indices[turn_idx]));
                    let next_hint = Self::next_planned_packed_hint(
                        joining,
                        work,
                        lane_indices,
                        steps,
                        step_idx,
                    );
                    let allow_pipeline = next_hint.is_some();
                    let packed_ok = self.execute_packed_prefill_cohort_with_next(
                        joining,
                        graph.as_str(),
                        sample,
                        is_mtp,
                        &packed_lane_indices,
                        work.budget.runnable_joiners,
                        next_hint,
                        allow_pipeline,
                        pending_packed,
                    )?;
                    if packed_ok {
                        for &turn_idx in &live_turns {
                            advanced.push(work.prefill[turn_idx].slot);
                        }
                    } else {
                        self.drain_pending_packed_cohort(pending_packed)?;
                        for &turn_idx in &live_turns {
                            self.run_one_serial_planned_turn(
                                joining,
                                lane_indices[turn_idx],
                                &work.prefill[turn_idx],
                                work.budget.runnable_joiners,
                                cross_rank,
                                advanced,
                            )?;
                        }
                    }
                }
            }
            step_idx += 1;
        }
        Ok(())
    }

    /// Execute a drained wave (`work.drained == true`, no active decoders) by
    /// packing rounds across all joining lanes in `work.prefill` until every
    /// lane finishes its stored ladder.
    pub(super) fn run_drained_prefill_cohorts(
        &mut self,
        joining: &mut [Live],
        work: &crate::launch_plan::StepWork,
    ) -> Result<()> {
        let lane_indices = resolve_drained_prefill_lane_indices(joining, &work.prefill)?;
        let enforce_shared = self.prefill_shared_sampling;

        let mut pending_packed: Option<PendingPackedCohort> = None;
        let result = self.run_drained_prefill_loop(
            joining,
            work.budget.runnable_joiners,
            &lane_indices,
            enforce_shared,
            &mut pending_packed,
        );
        let outcome = match result {
            Ok(()) => self.drain_pending_packed_cohort(&mut pending_packed),
            Err(error) => {
                if let Some(prev) = pending_packed.take() {
                    self.settle_pending_packed_on_error(prev);
                }
                Err(error)
            }
        };
        self.clear_packed_engram_lookahead();
        outcome
    }

    /// Drain a multi-lane initial wave (`handle_batch_inner`) through packed
    /// prefill cohorts (`packed_prefill{B}x{P}` / `terminal_packed_prefill{B}x{P}`)
    /// with depth-2 event-fenced pipelining, collapsing `N` serial full-model
    /// MoE sweeps into `ceil(N / B)` packed cohorts per chunk while keeping
    /// non-packable rungs (`init*`, `restore*`, `snapshot*`, grammar/logprobs/
    /// media/DSML-overlay) in lockstep serial order across ranks.
    pub(super) fn run_initial_wave_prefill_cohorts(&mut self, lives: &mut [Live]) -> Result<()> {
        let lane_indices: Vec<usize> = lives
            .iter()
            .enumerate()
            .filter_map(|(index, lane)| {
                (lane.prefill.is_some() || lane.mtp_prefill.is_some()).then_some(index)
            })
            .collect();
        if lane_indices.is_empty() {
            return Ok(());
        }
        let enforce_shared = self.prefill_shared_sampling;
        let mut pending_packed: Option<PendingPackedCohort> = None;
        let result = self.run_drained_prefill_loop(
            lives,
            lane_indices.len(),
            &lane_indices,
            enforce_shared,
            &mut pending_packed,
        );
        let outcome = match result {
            Ok(()) => self.drain_pending_packed_cohort(&mut pending_packed),
            Err(error) => {
                if let Some(prev) = pending_packed.take() {
                    self.settle_pending_packed_on_error(prev);
                }
                Err(error)
            }
        };
        self.clear_packed_engram_lookahead();
        outcome?;
        // Drain any lane left with an empty staged state so post-conditions
        // match serial `prepare_live` identically.
        for &index in &lane_indices {
            if lives[index].prefill.is_some() || lives[index].mtp_prefill.is_some() {
                self.drain_staged_prefill_ladder(&mut lives[index])?;
            }
        }
        Ok(())
    }

    fn run_drained_prefill_loop(
        &mut self,
        joining: &mut [Live],
        runnable_joiners: usize,
        lane_indices: &[usize],
        enforce_shared: bool,
        pending_packed: &mut Option<PendingPackedCohort>,
    ) -> Result<()> {
        let mut active_indices: Vec<usize> = Vec::with_capacity(lane_indices.len());
        let mut items: Vec<CohortTurnItem> = Vec::with_capacity(lane_indices.len());
        let mut packed_lanes: Vec<usize> = Vec::new();
        loop {
            self.note_plan_progress();
            active_indices.clear();
            items.clear();
            for &index in lane_indices {
                let lane = &joining[index];
                let is_mtp = lane.mtp_prefill.is_some();
                let report = if let Some(state) = lane.mtp_prefill.as_ref() {
                    state.reports.get(state.next)
                } else {
                    lane.prefill
                        .as_ref()
                        .and_then(|state| state.reports.get(state.next))
                };
                let Some(report) = report else {
                    continue;
                };
                let tokens = report.prompt_end.saturating_sub(report.prompt_start);
                let eligible = self.lane_report_packable(lane, report);
                active_indices.push(index);
                items.push(CohortTurnItem {
                    slot: lane.slot,
                    tokens,
                    sample: report.sample,
                    is_mtp,
                    eligible,
                    settings_group: 0,
                });
            }
            if active_indices.is_empty() {
                break;
            }
            if active_indices.len() == 1 && self.s.session.is_some() && !self.deterministic {
                // Only one lane remains in the drained cohort: no packed cohort
                // (`>= 2` lanes) can form for its tail, so retire any in-flight
                // packed cohort and switch directly to depth-2 whole-ladder
                // pipelining for all remaining chunks.
                self.drain_pending_packed_cohort(pending_packed)?;
                let index = active_indices[0];
                if let Some(state) = joining[index].prefill.as_mut() {
                    state.whole_ladder = true;
                }
                if let Some(state) = joining[index].mtp_prefill.as_mut() {
                    state.whole_ladder = true;
                }
                self.drain_staged_prefill_ladder(&mut joining[index])?;
                break;
            }
            if enforce_shared {
                assign_cohort_settings_groups(joining, &active_indices, &mut items);
            }
            let steps = plan_cohort_wave(
                self.prefill_batch,
                &self.prefill_batches,
                &items,
                enforce_shared,
            );
            for (step_idx, step) in steps.iter().enumerate() {
                match step {
                    &CohortStep::Serial(pos) => {
                        self.drain_pending_packed_cohort(pending_packed)?;
                        let index = active_indices[pos];
                        if joining[index].prefill.is_none() && joining[index].mtp_prefill.is_none()
                        {
                            continue;
                        }
                        #[cfg(test)]
                        self.prefill_turns.push(joining[index].slot);
                        if let Some(state) = joining[index].prefill.as_mut() {
                            state.whole_ladder = false;
                        }
                        if let Some(state) = joining[index].mtp_prefill.as_mut() {
                            state.whole_ladder = false;
                        }
                        self.prefill_step(&mut joining[index])?;
                    }
                    CohortStep::Packed {
                        graph,
                        sample,
                        is_mtp,
                        turn_indices,
                        ..
                    } => {
                        packed_lanes.clear();
                        packed_lanes.extend(
                            turn_indices
                                .iter()
                                .map(|&pos| active_indices[pos])
                                .filter(|&index| {
                                    joining[index].prefill.is_some()
                                        || joining[index].mtp_prefill.is_some()
                                }),
                        );
                        if packed_lanes.len() < 2 {
                            self.drain_pending_packed_cohort(pending_packed)?;
                            for &index in &packed_lanes {
                                #[cfg(test)]
                                self.prefill_turns.push(joining[index].slot);
                                self.prefill_step(&mut joining[index])?;
                            }
                            continue;
                        }
                        let (next_hint, allow_pipeline) = if step_idx + 1 < steps.len() {
                            let hint = Self::next_drained_packed_hint(
                                joining,
                                &active_indices,
                                &steps,
                                step_idx,
                            );
                            let allow = hint.is_some();
                            (
                                hint.or_else(|| {
                                    self.predict_next_packed_cohort(
                                        joining,
                                        lane_indices,
                                        &packed_lanes,
                                    )
                                }),
                                allow,
                            )
                        } else {
                            let hint = self.predict_next_packed_cohort(
                                joining,
                                lane_indices,
                                &packed_lanes,
                            );
                            let allow = hint.is_some();
                            (hint, allow)
                        };
                        let packed_ok = self.execute_packed_prefill_cohort_with_next(
                            joining,
                            graph,
                            *sample,
                            *is_mtp,
                            &packed_lanes,
                            runnable_joiners,
                            next_hint,
                            allow_pipeline,
                            pending_packed,
                        )?;
                        if !packed_ok {
                            self.drain_pending_packed_cohort(pending_packed)?;
                            for &index in &packed_lanes {
                                #[cfg(test)]
                                self.prefill_turns.push(joining[index].slot);
                                self.prefill_step(&mut joining[index])?;
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn staged_window(lane: &Live) -> Option<(usize, usize)> {
        let report = if let Some(state) = lane.mtp_prefill.as_ref() {
            state.reports.get(state.next)
        } else {
            lane.prefill
                .as_ref()
                .and_then(|state| state.reports.get(state.next))
        };
        report.map(|r| (r.prompt_start, r.prompt_end))
    }

    fn run_one_serial_planned_turn(
        &mut self,
        joining: &mut [Live],
        index: usize,
        turn: &crate::launch_plan::PrefillTurn,
        runnable_joiners: usize,
        cross_rank: bool,
        advanced: &mut Vec<i64>,
    ) -> Result<()> {
        debug_assert_eq!(joining[index].slot, turn.slot);
        let staged = Self::staged_window(&joining[index]);
        if staged != Some((turn.start, turn.end)) {
            if advanced.contains(&turn.slot) && (staged.is_none() || !cross_rank) {
                return Ok(());
            }
            anyhow::bail!(
                "launch plan: slot {} plans prefill window [{}, {}) but this rank staged {staged:?}",
                turn.slot,
                turn.start,
                turn.end
            );
        }
        #[cfg(test)]
        self.prefill_turns.push(turn.slot);
        if let Some(state) = joining[index].prefill.as_mut() {
            state.whole_ladder = false;
        }
        if let Some(state) = joining[index].mtp_prefill.as_mut() {
            state.whole_ladder = false;
        }
        let timing = &mut joining[index].per_request;
        if timing.join_runnable == 0 {
            timing.join_runnable = runnable_joiners;
        }
        self.prefill_step(&mut joining[index])?;
        advanced.push(turn.slot);
        Ok(())
    }

    /// Stage, launch, drain, and publish one multi-request packed prefill
    /// cohort.
    ///
    /// Returns `Ok(true)` when the packed launch executed and advanced every
    /// lane in `lane_indices`, or `Ok(false)` when pre-launch staging refused
    /// cleanly (zero device work queued, caller falls back to serial
    /// `prefill_step`).
    #[cfg(test)]
    pub(super) fn execute_packed_prefill_cohort(
        &mut self,
        joining: &mut [Live],
        graph: &str,
        sample: bool,
        is_mtp: bool,
        lane_indices: &[usize],
        runnable_joiners: usize,
    ) -> Result<bool> {
        let mut no_pending = None;
        self.execute_packed_prefill_cohort_with_next(
            joining,
            graph,
            sample,
            is_mtp,
            lane_indices,
            runnable_joiners,
            None,
            false,
            &mut no_pending,
        )
    }

    /// Execute one packed prefill cohort with a caller-supplied next-cohort
    /// lookahead hint (used by DP4-EP4 waves to overlap the next packed cohort
    /// across all remaining waiting lanes in `lives` while `graph` executes).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_packed_prefill_cohort_with_hint(
        &mut self,
        joining: &mut [Live],
        graph: &str,
        sample: bool,
        is_mtp: bool,
        lane_indices: &[usize],
        runnable_joiners: usize,
        next_hint: Option<PlannedNextPacked>,
    ) -> Result<bool> {
        let mut no_pending = None;
        self.execute_packed_prefill_cohort_with_next(
            joining,
            graph,
            sample,
            is_mtp,
            lane_indices,
            runnable_joiners,
            next_hint,
            false,
            &mut no_pending,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_packed_prefill_cohort_with_next(
        &mut self,
        joining: &mut [Live],
        graph: &str,
        sample: bool,
        is_mtp: bool,
        lane_indices: &[usize],
        runnable_joiners: usize,
        next_hint: Option<PlannedNextPacked>,
        allow_pipeline: bool,
        pending: &mut Option<PendingPackedCohort>,
    ) -> Result<bool> {
        self.note_plan_progress();
        let now = std::time::Instant::now();
        #[cfg(test)]
        let stamped_now = sample_clock::stamp(now);
        let mut total_tokens = 0usize;
        let mut max_lane_seq = 0i64;
        let mut execution_rows = 1u64;
        for &index in lane_indices {
            let lane = &mut joining[index];
            if lane.per_request.join_runnable == 0 {
                lane.per_request.join_runnable = runnable_joiners;
            }
            if lane.per_request.prefill_started.is_none() {
                #[cfg(test)]
                {
                    lane.per_request.prefill_started = Some(stamped_now);
                }
                #[cfg(not(test))]
                {
                    lane.per_request.prefill_started = Some(now);
                }
            }
            if let Some(state) = lane.mtp_prefill.as_mut() {
                state.whole_ladder = false;
                execution_rows = execution_rows.max(state.execution_rows);
                if let Some(report) = state.reports.get(state.next) {
                    total_tokens += report.prompt_end.saturating_sub(report.prompt_start);
                    max_lane_seq = max_lane_seq.max(report.sequence);
                }
            } else if let Some(state) = lane.prefill.as_mut() {
                state.whole_ladder = false;
                if let Some(report) = state.reports.get(state.next) {
                    total_tokens += report.prompt_end.saturating_sub(report.prompt_start);
                    max_lane_seq = max_lane_seq.max(report.sequence);
                }
            }
        }

        #[cfg(test)]
        if self.scripted.is_some() {
            if self.is_dp_ep_world() {
                self.launch(0, graph)?;
            }
            let slots: Vec<i64> = lane_indices.iter().map(|&i| joining[i].slot).collect();
            self.packed_prefill_launches
                .push((graph.to_string(), slots.clone(), total_tokens));
            for &slot in &slots {
                self.prefill_turns.push(slot);
            }
            self.prefill_launches = self.prefill_launches.saturating_add(1);
            self.metrics
                .phase
                .live_tokens()
                .record_prefill(total_tokens as u64);
            crate::serve::sim4::sleep_prefill();
            let cohort_seq = self.submission.max(max_lane_seq).saturating_add(1).max(1);
            self.submission = cohort_seq;
            let completion_frames = self.completion_frame_count();
            let cohort_frame = cohort_seq.rem_euclid(completion_frames) as usize;
            for &index in lane_indices {
                crate::serve::sim4::note_prefill(joining[index].slot, graph);
                self.finish_packed_lane_post_launch(
                    &mut joining[index],
                    graph,
                    sample,
                    is_mtp,
                    cohort_seq,
                    cohort_frame,
                    completion_frames,
                )?;
            }
            return Ok(true);
        }

        // Compute one strictly monotonic sequence shared by every lane in this
        // packed GPU launch.
        let cohort_seq = self.submission.max(max_lane_seq).saturating_add(1).max(1);
        let batch_lanes: Vec<PrefillBatchLaneRef<'_>> = {
            let mut out = Vec::with_capacity(lane_indices.len());
            for &index in lane_indices {
                let lane = &joining[index];
                let report = if is_mtp {
                    lane.mtp_prefill
                        .as_ref()
                        .and_then(|s| s.reports.get(s.next))
                } else {
                    lane.prefill.as_ref().and_then(|s| s.reports.get(s.next))
                };
                let Some(report) = report else {
                    return Ok(false);
                };
                let eos_count = if lane.eos.suppresses(0) {
                    0
                } else {
                    self.eos.len()
                };
                out.push(PrefillBatchLaneRef {
                    slot: lane.slot,
                    state_slot: lane.state_slot,
                    generation: lane.resume.generation,
                    consumed: report.prompt_start as i64,
                    tokens: &lane.ids[report.prompt_start..report.prompt_end],
                    pages: &lane.pages,
                    sample: report.sample,
                    sampling: &lane.sampling,
                    budget: lane.budget,
                    eos_count,
                });
            }
            out
        };
        let any_overlay = batch_lanes
            .iter()
            .zip(lane_indices.iter())
            .any(|(b, &idx)| {
                b.sample
                    && joining[idx].packed_mask().is_some_and(
                        crate::serve::mtp::packed_mask::MaskLane::needs_prefill_overlay,
                    )
            });
        let (grammar_words, owned_masks): (usize, Vec<Option<Vec<u32>>>) = if any_overlay {
            let Some(pm) = self.packed_masks.as_ref() else {
                return Ok(false);
            };
            let masks = batch_lanes
                .iter()
                .zip(lane_indices.iter())
                .map(|(b, &idx)| {
                    if b.sample {
                        joining[idx]
                            .packed_mask()
                            .filter(|m| m.needs_prefill_overlay())
                            .map(|m| pm.build_prefill_mask_row(m))
                    } else {
                        None
                    }
                })
                .collect();
            (pm.mask_words(), masks)
        } else {
            (0, Vec::new())
        };
        let grammar_rows: Vec<(usize, ember_core::stage_contract::DirectGrammarRow<'_>)> =
            if any_overlay {
                batch_lanes
                    .iter()
                    .zip(owned_masks.iter())
                    .filter_map(|(b, mask_opt)| {
                        let slot = usize::try_from(b.slot).ok()?;
                        let row = match mask_opt.as_deref() {
                            Some(mask) => ember_core::stage_contract::DirectGrammarRow::Mask(mask),
                            None => ember_core::stage_contract::DirectGrammarRow::Disabled,
                        };
                        Some((slot, row))
                    })
                    .collect()
            } else {
                Vec::new()
            };
        let grammar_override =
            any_overlay.then_some(ember_core::stage_contract::DirectGrammarOverride {
                words: grammar_words,
                rows: &grammar_rows,
                report_bytes:
                    ember_core::stage_contract::DirectGrammarReportBytes::IncludeIfContractBound,
            });
        let (frame, cohort_report) = match if any_overlay {
            self.stage_packed_prefill_into_upload_with_grammar(
                graph,
                &batch_lanes,
                cohort_seq,
                execution_rows,
                grammar_override,
                true,
            )
        } else {
            self.stage_packed_prefill_into_upload(
                graph,
                &batch_lanes,
                cohort_seq,
                execution_rows,
                true,
            )
        } {
            Ok(staged) => staged,
            Err(error) => {
                serve_err!(
                    "[  warn  ] Packed prefill.  {graph} ({} lanes, {total_tokens} tokens) \
                     refused staging ({error:#}); falling back to serial prefill",
                    lane_indices.len()
                );
                return Ok(false);
            }
        };

        // Commit the sequence and extract per-lane admission Engram prefetches
        // (for rung-0 stitching) before enqueueing the packed launch.
        let engram_active = self.engram_full() && self.engram_consumes(graph);
        let (engram_tokens, engram_live) = if engram_active {
            let tokens = self.engram_rows_for(graph)?;
            (tokens, total_tokens.min(tokens))
        } else {
            (0, 0)
        };
        let delivery = self.engram_delivery.as_mut().filter(|_| engram_active);
        let (packed_prearmed, stitch) = if let Some(delivery) = delivery {
            let gathers = lane_indices.iter().map(|&index| {
                let lane = &joining[index];
                let arm = if is_mtp {
                    lane.mtp_prefill.as_ref().and_then(|s| s.prearmed.as_ref())
                } else {
                    lane.prefill.as_ref().and_then(|s| s.prearmed.as_ref())
                };
                match arm {
                    Some(PrearmedEngram::Gathered { pending, .. }) => Some(pending),
                    _ => None,
                }
            });
            delivery.select_packed_prefetch(gathers, |pos| {
                let row = &batch_lanes[pos];
                let start = row.consumed as usize;
                packed_lane_key(&joining[lane_indices[pos]], start, start + row.tokens.len())
            })
        } else {
            (None, false)
        };
        self.submission = cohort_seq;
        self.spec_ready_at = None;
        let mut stitched_pendings = stitch.then(|| Vec::with_capacity(lane_indices.len()));
        for &index in lane_indices {
            let taken = if is_mtp {
                joining[index]
                    .mtp_prefill
                    .as_mut()
                    .and_then(|state| state.prearmed.take())
            } else if let Some(state) = joining[index].prefill.as_mut() {
                state.first_rung = None;
                state.prearmed.take()
            } else {
                None
            };
            if let Some(pendings) = stitched_pendings.as_mut() {
                if let Some(PrearmedEngram::Gathered { pending, .. }) = taken {
                    pendings.push(pending);
                } else {
                    stitched_pendings = None;
                }
            }
        }
        // Fail-closed Engram mailbox guard: if this cohort needs the captured
        // mailbox handshake (lookahead missed or wasn't armed), retire any
        // in-flight deferred cohort first so its device hash cannot race the
        // shared mailbox ring word.
        if engram_active && packed_prearmed.is_none() && stitched_pendings.is_none() {
            self.drain_pending_packed_cohort(pending)?;
        }
        let next_packed = next_hint
            .or_else(|| self.predict_next_packed_cohort(joining, lane_indices, lane_indices));
        #[cfg(test)]
        {
            let slots: Vec<i64> = lane_indices.iter().map(|&i| joining[i].slot).collect();
            self.packed_prefill_launches
                .push((graph.to_string(), slots.clone(), total_tokens));
            for &slot in &slots {
                self.prefill_turns.push(slot);
            }
        }
        self.prefill_launches = self.prefill_launches.saturating_add(1);

        let profile_prefill = super::profile_prefill_enabled();
        let launch_began = std::time::Instant::now();
        let pref_copy = profile_prefill.then(std::time::Instant::now);
        let (enqueued_any, upload_res) =
            self.enqueue_staged_prefill_or_direct(frame.as_ref(), "packed prefill staging");
        let mut staged_owner = match upload_res {
            Ok(owner) => owner,
            Err((mut owner, error)) => {
                if let Some(prev) = pending.take() {
                    self.abort_pending_packed_cohort(prev, &mut owner, enqueued_any);
                } else {
                    self.settle_abandoned_prefill_upload(&mut owner, enqueued_any);
                }
                return Err(error);
            }
        };
        let copy_us = pref_copy.map_or(0, |start| start.elapsed().as_micros() as u64);

        let exec = match self.ensure_built(graph, false, None, None) {
            Ok(exec) => exec,
            Err(error) => {
                if let Some(prev) = pending.take() {
                    self.abort_pending_packed_cohort(prev, &mut staged_owner, enqueued_any);
                } else {
                    self.settle_abandoned_prefill_upload(&mut staged_owner, enqueued_any);
                }
                return Err(error);
            }
        };
        let perf_started = std::time::Instant::now();
        // On peer-copy graphs (`#1236`), `LaunchGate::launch` synchronously
        // drains the GPU graph before returning. When this cohort already owns
        // its deferred Engram bytes (`packed_prearmed` or `stitched_pendings`,
        // strictly ahead of `C_{k+1}` on the FIFO prefetch worker) and no
        // depth-2 predecessor holds a staging frame (`pending.is_none()`), arm
        // `C_{k+1}`'s CPU-only host lookahead BEFORE `launch_with_engram_*` so
        // `C_{k+1}`'s host gather overlaps 100% of `C_k`'s GPU execution.
        let mut prelaunched_next_engram: Option<bool> = None;
        if self.s.cuda.is_peer_copy_graph(exec)
            && pending.is_none()
            && (packed_prearmed.is_some() || stitched_pendings.is_some())
        {
            if let Some(next) = next_packed.as_ref() {
                if self.engram_full() && self.engram_consumes(&next.graph) {
                    let pre_res =
                        match build_packed_lookahead_key_if_needed(joining, &next.lane_windows) {
                            None => Ok(true),
                            Some(key) => {
                                let windows: Vec<PackedPromptWindow<'_>> = next
                                    .lane_windows
                                    .iter()
                                    .map(|&(idx, start, end)| PackedPromptWindow {
                                        prompt: &joining[idx].ids,
                                        start,
                                        end,
                                    })
                                    .collect();
                                self.prefetch_packed_prefill_lookahead(&next.graph, key, &windows)
                            }
                        };
                    match pre_res {
                        Ok(ready) => prelaunched_next_engram = Some(ready),
                        Err(error) => {
                            drop(packed_prearmed);
                            drop(stitched_pendings);
                            self.clear_packed_engram_lookahead();
                            self.settle_abandoned_prefill_upload(&mut staged_owner, enqueued_any);
                            return Err(error);
                        }
                    }
                }
            }
        }
        let pref_events = if self.s.session.is_some() {
            self.arm_spec_launch_events()
        } else {
            None
        };
        let ticket_res = if let Some(pending_engram) = packed_prearmed {
            self.launch_with_engram_packed_prearmed(
                exec,
                graph,
                cohort_seq,
                engram_tokens,
                pending_engram,
            )
        } else if let Some(pendings) = stitched_pendings {
            self.launch_with_engram_prearmed_concat(
                exec,
                graph,
                cohort_seq,
                engram_tokens,
                pendings,
            )
        } else {
            self.launch_with_engram(exec, graph, cohort_seq, engram_tokens, engram_live)
        };
        let ticket = match ticket_res {
            Ok(ticket) => ticket,
            Err(error) => {
                self.timeline_launch.set(None);
                if prelaunched_next_engram.is_some() {
                    self.clear_packed_engram_lookahead();
                }
                if let Some(prev) = pending.take() {
                    self.abort_pending_packed_cohort(prev, &mut staged_owner, enqueued_any);
                } else {
                    self.settle_abandoned_prefill_upload(&mut staged_owner, enqueued_any);
                }
                return Err(error);
            }
        };
        self.timeline_launch.set(None);
        let pref_events = pref_events.filter(|_| self.timeline_events_ok.get());
        let current_armed = ticket.is_some();
        let record = lane_indices
            .first()
            .map(|&index| (cohort_report.frame, joining[index].slot));

        // Depth-2 retirement: while `C_k` executes on `self.stream`, wait on
        // `C_{k-1}`'s `end_event`, release `prefill_upload_alt`, pop `C_{k-1}`'s
        // Engram ticket (freeing its frame before arming `C_{k+1}`'s lookahead),
        // and emit `C_{k-1}`'s telemetry in exact launch order.
        if let Some(prev) = pending.take() {
            if let Err(error) = self.retire_pending_packed_cohort(prev) {
                self.settle_inflight_packed_cohort(record, pref_events, &mut staged_owner, ticket);
                return Err(error);
            }
        }
        if pref_events.is_none() {
            self.retired_timeline_end = None;
        }

        // Overlap next-cohort graph pre-instantiation and host Engram lookahead
        // with `C_k` executing on GPU.
        let mut next_engram_ready = false;
        let prepare_next = (|| -> Result<()> {
            if let Some(next) = next_packed.as_ref() {
                self.ensure_built(&next.graph, false, None, None)?;
                if let Some(ready) = prelaunched_next_engram {
                    next_engram_ready = ready;
                } else {
                    let next_consumes_engram =
                        self.engram_full() && self.engram_consumes(&next.graph);
                    if !next_consumes_engram {
                        next_engram_ready = true;
                    } else if current_armed || allow_pipeline {
                        match build_packed_lookahead_key_if_needed(joining, &next.lane_windows) {
                            None => {
                                next_engram_ready = true;
                            }
                            Some(key) => {
                                let windows: Vec<PackedPromptWindow<'_>> = next
                                    .lane_windows
                                    .iter()
                                    .map(|&(idx, start, end)| PackedPromptWindow {
                                        prompt: &joining[idx].ids,
                                        start,
                                        end,
                                    })
                                    .collect();
                                next_engram_ready = self.prefetch_packed_prefill_lookahead(
                                    &next.graph,
                                    key,
                                    &windows,
                                )?;
                            }
                        }
                    } else if all_lanes_already_gathered(joining, &next.lane_windows) {
                        next_engram_ready = true;
                    }
                }
            }
            Ok(())
        })();
        if let Err(error) = prepare_next {
            self.settle_inflight_packed_cohort(record, pref_events, &mut staged_owner, ticket);
            return Err(error);
        }

        let mut any_lane_samples = sample;
        let mut any_lane_at_end = false;
        for &index in lane_indices {
            let lane = &joining[index];
            if lane.restore_refused() {
                any_lane_at_end = true;
            }
            if is_mtp {
                if let Some(state) = lane.mtp_prefill.as_ref() {
                    if state.next == state.last_prefill || state.next + 1 >= state.reports.len() {
                        any_lane_at_end = true;
                    }
                    if state.reports.get(state.next).is_some_and(|r| r.sample) {
                        any_lane_samples = true;
                    }
                } else {
                    any_lane_at_end = true;
                }
            } else if let Some(state) = lane.prefill.as_ref() {
                if state.next + 1 >= state.reports.len() {
                    any_lane_at_end = true;
                }
                if launch_samples(&state.reports, state.next) {
                    any_lane_samples = true;
                }
            } else {
                any_lane_at_end = true;
            }
        }
        let eligibility = PackedPipelineEligibility {
            deterministic: self.deterministic,
            has_session: self.s.session.is_some(),
            state_write_enabled: super::state_write_enabled(),
            shutdown_requested: super::shutdown::requested(),
            has_next_packed: allow_pipeline && next_packed.is_some(),
            is_sampling: any_lane_samples,
            any_lane_at_end,
            has_events: pref_events.is_some(),
            alt_upload_unsynced: self.prefill_upload_alt.is_unsynced(),
            next_engram_unarmed: allow_pipeline && next_packed.is_some() && !next_engram_ready,
        };
        if can_pipeline_packed_cohort(&eligibility) {
            let (begin_event, end_event) =
                pref_events.expect("pipeline eligibility requires recorded events");
            std::mem::swap(&mut self.prefill_upload, &mut self.prefill_upload_alt);
            *pending = Some(PendingPackedCohort {
                graph: graph.to_string(),
                first_slot: lane_indices.first().map(|&idx| joining[idx].slot),
                lane_count: lane_indices.len(),
                total_tokens,
                record,
                launch_began,
                perf_started,
                copy_us,
                profile_prefill,
                begin_event,
                end_event,
                engram_guard: ticket,
                staged_owner,
            });
            let completion_frames = self.completion_frame_count();
            for &index in lane_indices {
                self.finish_packed_lane_post_launch(
                    &mut joining[index],
                    graph,
                    false,
                    is_mtp,
                    cohort_seq,
                    cohort_report.frame,
                    completion_frames,
                )?;
            }
            return Ok(true);
        }

        // Synchronous drain path for terminal/sampling cohorts, lone cohorts,
        // deterministic boots, or any fail-closed fallback.
        let synced = self.sync_stream_watched(
            "packed prefill drain",
            super::stall::RoundShape::prefill(record),
        );
        let drained_ok = synced.is_ok();
        if drained_ok {
            self.prefill_upload_synced();
            staged_owner.mark_drained();
        } else {
            self.wave_resident.invalidate();
        }
        let finished = if current_armed {
            self.finish_engram_delivery()
        } else {
            Ok(())
        };
        drop(ticket);
        if let Err(error) = synced {
            self.retired_timeline_end = None;
            return Err(error);
        }
        if let Err(error) = finished {
            self.retired_timeline_end = None;
            return Err(error);
        }
        drop(staged_owner);

        let wall_us = u64::try_from(launch_began.elapsed().as_micros()).unwrap_or(u64::MAX);
        self.metrics
            .phase
            .live_tokens()
            .record_prefill(total_tokens as u64);
        if let Some(&first_idx) = lane_indices.first() {
            self.note_gap_prefill(joining[first_idx].slot, wall_us);
        }
        if let Some((begin, end)) = pref_events {
            if let Some((device_us, wait_us)) = self.read_device_window(&begin, &end) {
                let perf_wall_us =
                    u64::try_from(perf_started.elapsed().as_micros()).unwrap_or(u64::MAX);
                self.record_round_perf(
                    lane_indices.len(),
                    Shape::Prefill,
                    perf_wall_us,
                    device_us,
                    wait_us,
                );
            }
            if let Some(prev) = self.retired_timeline_end.replace(end) {
                self.retire_event(prev);
            }
            self.retire_event(begin);
        }
        if self.s.session.is_some() && !self.deterministic {
            let n_lanes = lane_indices.len().max(1);
            let per_lane_tokens = (total_tokens / n_lanes).max(1);
            let per_lane_us = (wall_us / n_lanes as u64).max(1);
            self.prefill_rung_costs
                .observe(per_lane_tokens, per_lane_us);
        }
        if profile_prefill {
            serve_out!(
                "[ prefill ] cohort lanes={} graph={graph} tokens={total_tokens} copy_us={copy_us} \
                 wall_us={wall_us}",
                lane_indices.len()
            );
        }
        if sample {
            self.dump_logits()?;
        }

        let completion_frames = self.completion_frame_count();
        for &index in lane_indices {
            self.finish_packed_lane_post_launch(
                &mut joining[index],
                graph,
                sample,
                is_mtp,
                cohort_seq,
                cohort_report.frame,
                completion_frames,
            )?;
        }
        Ok(true)
    }

    /// Retire any in-flight deferred packed cohort before switching to a serial
    /// step, Engram mailbox fallback, lone-lane tail, or returning from the
    /// packed boundary/wave.
    fn drain_pending_packed_cohort(
        &mut self,
        pending: &mut Option<PendingPackedCohort>,
    ) -> Result<()> {
        if let Some(prev) = pending.take() {
            self.retire_pending_packed_cohort(prev)?;
        }
        Ok(())
    }

    /// Retire a deferred packed prefill cohort by waiting on its `end_event`,
    /// releasing `prefill_upload_alt` and `prev.staged_owner`, popping its
    /// Engram ticket, and emitting telemetry in exact launch order.
    fn retire_pending_packed_cohort(&mut self, mut prev: PendingPackedCohort) -> Result<()> {
        let waited = self.wait_event_watched(
            "packed prefill pipeline drain",
            &prev.end_event,
            super::stall::RoundShape::prefill(prev.record),
        );
        if let Err(error) = waited {
            // Leave `prefill_upload_alt` unsynced and `prev.staged_owner`
            // enqueued (#563) so Drop leaks unproven host buffers rather than
            // freeing memory under active DMA.
            self.wave_resident.invalidate();
            self.retired_timeline_end = None;
            if prev.engram_guard.is_some() {
                let _ = self.finish_engram_delivery();
            }
            drop(prev.engram_guard);
            return Err(error);
        }
        self.prefill_upload_alt_synced_one();
        prev.staged_owner.mark_drained();
        let finished = if prev.engram_guard.is_some() {
            self.finish_engram_delivery()
        } else {
            Ok(())
        };
        drop(prev.engram_guard);
        if let Err(error) = finished {
            self.retired_timeline_end = None;
            return Err(error);
        }
        drop(prev.staged_owner);

        let wall_us = u64::try_from(prev.launch_began.elapsed().as_micros()).unwrap_or(u64::MAX);
        self.metrics
            .phase
            .live_tokens()
            .record_prefill(prev.total_tokens as u64);
        if let Some(first_slot) = prev.first_slot {
            self.note_gap_prefill(first_slot, wall_us);
        }
        if let Some((device_us, wait_us)) =
            self.read_device_window(&prev.begin_event, &prev.end_event)
        {
            let perf_wall_us =
                u64::try_from(prev.perf_started.elapsed().as_micros()).unwrap_or(u64::MAX);
            self.record_round_perf(
                prev.lane_count,
                Shape::Prefill,
                perf_wall_us,
                device_us,
                wait_us,
            );
        }
        if let Some(old_end) = self.retired_timeline_end.replace(prev.end_event) {
            self.retire_event(old_end);
        }
        self.retire_event(prev.begin_event);
        self.note_plan_progress();
        if self.s.session.is_some() && !self.deterministic {
            let n_lanes = prev.lane_count.max(1);
            let per_lane_tokens = (prev.total_tokens / n_lanes).max(1);
            let per_lane_us = (wall_us / n_lanes as u64).max(1);
            self.prefill_rung_costs
                .observe(per_lane_tokens, per_lane_us);
        }
        if prev.profile_prefill {
            serve_out!(
                "[ prefill ] cohort lanes={} graph={} tokens={} copy_us={} wall_us={wall_us}",
                prev.lane_count,
                prev.graph,
                prev.total_tokens,
                prev.copy_us,
            );
        }
        Ok(())
    }

    /// Recover from a pre-launch failure on packed cohort `C_k` while `C_{k-1}`
    /// is still in flight in `prev`.
    fn abort_pending_packed_cohort(
        &mut self,
        mut prev: PendingPackedCohort,
        current_staged_owner: &mut super::mtp::wave_upload::PageableUploadOwner,
        enqueued_current: bool,
    ) {
        let _ = enqueued_current;
        let drained = !super::shutdown::requested()
            && self
                .sync_stream_watched(
                    "packed prefill pipeline error drain",
                    super::stall::RoundShape::prefill(prev.record),
                )
                .is_ok();
        if drained {
            self.prefill_upload.synced();
            self.prefill_upload_alt.synced();
            prev.staged_owner.mark_drained();
            current_staged_owner.mark_drained();
            self.retire_event(prev.begin_event);
            self.retire_event(prev.end_event);
        }
        self.wave_resident.invalidate();
        self.retired_timeline_end = None;
        if prev.engram_guard.is_some() {
            let _ = self.finish_engram_delivery();
        }
        drop(prev.engram_guard);
    }

    /// Settle a just-launched packed cohort `C_k` after a post-launch error
    /// (e.g. retiring `C_{k-1}` or preparing `C_{k+1}` failed).
    fn settle_inflight_packed_cohort(
        &mut self,
        record: Option<(usize, i64)>,
        pref_events: Option<(super::DenseEvent, super::DenseEvent)>,
        staged_owner: &mut super::mtp::wave_upload::PageableUploadOwner,
        ticket: Option<crate::engram_delivery::EngramTicketGuard>,
    ) {
        let drained = !super::shutdown::requested()
            && self
                .sync_stream_watched(
                    "packed prefill pipeline error drain",
                    super::stall::RoundShape::prefill(record),
                )
                .is_ok();
        if drained {
            self.prefill_upload.synced();
            staged_owner.mark_drained();
            if let Some((begin, end)) = pref_events {
                self.retire_event(begin);
                self.retire_event(end);
            }
        }
        self.wave_resident.invalidate();
        self.retired_timeline_end = None;
        if ticket.is_some() {
            let _ = self.finish_engram_delivery();
        }
        drop(ticket);
    }

    /// Settle a deferred packed cohort on an intervening error between cohorts
    /// so its pinned staging bank, events, and Engram frame never leak under DMA.
    fn settle_pending_packed_on_error(&mut self, mut prev: PendingPackedCohort) {
        let drained = !super::shutdown::requested()
            && self
                .sync_stream_watched(
                    "packed prefill pipeline error drain",
                    super::stall::RoundShape::prefill(prev.record),
                )
                .is_ok();
        if drained {
            self.prefill_upload_alt.synced();
            prev.staged_owner.mark_drained();
            self.retire_event(prev.begin_event);
            self.retire_event(prev.end_event);
        }
        self.wave_resident.invalidate();
        self.retired_timeline_end = None;
        if prev.engram_guard.is_some() {
            let _ = self.finish_engram_delivery();
        }
        drop(prev.engram_guard);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_packed_lane_post_launch(
        &mut self,
        live: &mut Live,
        graph: &str,
        sample: bool,
        is_mtp: bool,
        cohort_seq: i64,
        cohort_frame: usize,
        completion_frames: i64,
    ) -> Result<()> {
        if is_mtp {
            let Some(mut state) = live.mtp_prefill.take() else {
                return Ok(());
            };
            let k = state.next;
            if let Some(report) = state.reports.get_mut(k) {
                report.graph = graph.to_string();
                report.sequence = cohort_seq;
                report.frame = cohort_frame;
            }
            state.bump_trailing_sequences(k + 1, cohort_seq.saturating_add(1), completion_frames);
            state.next += 1;
            if k == state.last_prefill && !live.restore_refused() {
                let record = self.mtp_admission_record(&state, &state.reports[k])?;
                state.first_token = record.sampled;
                if state.first_token < 0 {
                    state.first_token = self.read_pending_token(k, state.slot);
                }
                state.admission = Some(record);
            }
            crate::serve_log::trace_mtp_prefill(
                state.slot,
                state.next,
                state.reports.len(),
                if k == state.last_prefill {
                    state.admission.as_ref()
                } else {
                    None
                },
            );
            if state.next < state.reports.len() {
                if state.next == state.last_prefill + 1
                    && !live.restore_refused()
                    && self.allows_early_mtp_admission_publish()
                {
                    self.publish_mtp_admission(live, &mut state)?;
                }
                live.mtp_prefill = Some(state);
                return Ok(());
            }
            if live.restore_refused() {
                return Ok(());
            }
            self.install_mtp_prefill(live, &mut state)?;
            if let Some(began) = live.per_request.prefill_started {
                live.per_request.prefill_measured = true;
                let finished = std::time::Instant::now();
                #[cfg(test)]
                let finished = sample_clock::stamp(finished);
                live.per_request.prefill_us =
                    u64::try_from(finished.duration_since(began).as_micros()).unwrap_or(u64::MAX);
            }
            return Ok(());
        }

        let Some(mut state) = live.prefill.take() else {
            return Ok(());
        };
        let k = state.next;
        if let Some(report) = state.reports.get_mut(k) {
            report.graph = graph.to_string();
            report.sequence = cohort_seq;
            report.frame = cohort_frame;
        }
        state.bump_trailing_sequences(k + 1, cohort_seq.saturating_add(1), completion_frames);
        state.next += 1;
        let stop = match self.prefill_publish(live, &state, k, graph, sample) {
            Ok(stop) => stop,
            Err(e) if live.restore_refused() && !self.context_dead => {
                if live.failure.is_none() {
                    live.failure = Some(e);
                }
                if state.next < state.reports.len() {
                    live.prefill = Some(state);
                }
                return Ok(());
            }
            Err(e) => return Err(e),
        };
        if !stop && state.next < state.reports.len() {
            live.prefill = Some(state);
        } else if let Some(began) = live.per_request.prefill_started {
            live.per_request.prefill_measured = true;
            let finished = std::time::Instant::now();
            #[cfg(test)]
            let finished = sample_clock::stamp(finished);
            live.per_request.prefill_us =
                u64::try_from(finished.duration_since(began).as_micros()).unwrap_or(u64::MAX);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::launch_plan::{LaneClass, PrefillTurn, StepWork, WorkBudget};
    use crate::prefill_batch::BatchGraph;
    use crate::serve::tests::{pair, pending_prefill_ladder, replay_serving, test_live};
    use std::sync::Arc;
    use std::time::Duration;

    fn planned_turn(slot: i64, start: usize, end: usize) -> PrefillTurn {
        let tokens = end.saturating_sub(start);
        PrefillTurn {
            slot,
            start,
            end,
            tokens,
            cost_us: crate::continuous::prefill_launch_cost_us(tokens),
            class: LaneClass::Cold,
        }
    }

    fn work_plan(
        prefill: Vec<PrefillTurn>,
        ready: Vec<i64>,
        drained: bool,
    ) -> crate::launch_plan::StepPlan {
        crate::launch_plan::StepPlan {
            work: Some(StepWork {
                prefill,
                ready,
                waiting: Vec::new(),
                restage: Vec::new(),
                stage_restore: Vec::new(),
                classes: std::collections::BTreeMap::new(),
                budget: WorkBudget::default(),
                drained,
            }),
            ..crate::launch_plan::StepPlan::default()
        }
    }

    fn wide_catalog() -> Vec<BatchGraph> {
        let row = |name: &str, kind: &str, batch: u64, tokens: u64, spec: Option<bool>| {
            ember_core::manifest::ExecutionGraphRow {
                name: name.to_string(),
                kind: kind.to_string(),
                sampling_mode: "general".to_string(),
                batch_capacity: batch,
                token_capacity: tokens,
                packed_token_capacity: tokens,
                prefill_capacity: 0,
                draft_tokens: None,
                verify_tokens: None,
                speculation_enabled: spec,
                draft_source: 0,
                confidence_width: 0,
                estimated_duration_ns: 0,
                input_bindings: Vec::new(),
                tuned_bindings: Vec::new(),
            }
        };
        let rows = vec![
            row("packed_prefill4x512", "prefill", 4, 512, Some(true)),
            row(
                "terminal_packed_prefill4x512",
                "terminal_prefill",
                4,
                512,
                Some(true),
            ),
            row("packed_prefill8x1024", "prefill", 8, 1024, Some(true)),
            row(
                "terminal_packed_prefill8x1024",
                "terminal_prefill",
                8,
                1024,
                Some(true),
            ),
            row("packed_prefill16x2048", "prefill", 16, 2048, Some(true)),
            row(
                "terminal_packed_prefill16x2048",
                "terminal_prefill",
                16,
                2048,
                Some(true),
            ),
            row("packed_prefill32x4096", "prefill", 32, 4096, Some(true)),
            row(
                "terminal_packed_prefill32x4096",
                "terminal_prefill",
                32,
                4096,
                Some(true),
            ),
            row(
                "packed_prefill8x1024-no-mtp",
                "prefill",
                8,
                1024,
                Some(false),
            ),
            row(
                "terminal_packed_prefill8x1024-no-mtp",
                "terminal_prefill",
                8,
                1024,
                Some(false),
            ),
        ];
        BatchGraph::from_execution(&rows)
    }

    fn report_rung(
        graph: &str,
        start: usize,
        end: usize,
        sample: bool,
        sequence: i64,
    ) -> crate::contract_stage::Report {
        crate::contract_stage::Report {
            graph: graph.to_string(),
            bytes: end.saturating_sub(start) * 4,
            skipped: Vec::new(),
            sample,
            pending_input: false,
            prompt_start: start,
            prompt_end: end,
            frame: (sequence as usize) % 2,
            sequence,
            boundary: None,
        }
    }

    fn mtp_joiner(slot: i64, with_restore: bool) -> Live {
        let mut lane = test_live(pair().0);
        lane.slot = slot;
        lane.state_slot = 1 + slot * 8;
        lane.streaming = false;
        lane.ids = Arc::new(vec![7u32; 1424]);
        lane.budget = 64;
        let mut reports = Vec::new();
        let mut seq = 1i64;
        if with_restore {
            reports.push(report_rung("restore1", 0, 0, false, seq));
            seq += 1;
        }
        reports.push(report_rung("prefill1024", 0, 1024, false, seq));
        seq += 1;
        reports.push(report_rung("terminal_prefill512", 1024, 1424, true, seq));
        let last_prefill = reports.len() - 1;
        let engram_rows = vec![0; reports.len()];
        lane.mtp_prefill = Some(Box::new(MtpPrefillState {
            frame: ember_core::Frame {
                writes: Vec::new(),
                host: Vec::new(),
                launch_streams: Vec::new(),
                launches: reports.len(),
                unresolved: Vec::new(),
            },
            local_launches: Default::default(),
            reports,
            next: 0,
            last_prefill,
            resume: lane.resume,
            slot,
            state_slot: lane.state_slot,
            execution_rows: 8,
            prompt_len: lane.ids.len(),
            budget: lane.budget,
            eos: lane.eos,
            host_stop: false,
            cache_boundary: 0,
            admission: None,
            first_token: -1,
            engram_rows,
            prearmed: None,
            whole_ladder: true,
            cohort: 4,
            hit_refused: false,
            refusal: None,
            media: false,
            published: None,
            page_table_window_len: 0,
            virtual_transfers: Default::default(),
        }));
        lane
    }

    fn dense_joiner(slot: i64, start: usize, end: usize) -> Live {
        let mut lane = test_live(pair().0);
        lane.slot = slot;
        lane.state_slot = 1 + slot;
        lane.streaming = false;
        lane.ids = Arc::new(vec![9u32; end]);
        lane.budget = 64;
        let mut state = pending_prefill_ladder(start, end);
        state.reports[0].graph = "terminal_prefill512-no-mtp".to_string();
        state.reports[0].sample = true;
        lane.prefill = Some(Box::new(state));
        lane
    }

    #[test]
    fn bump_trailing_ladder_sequences_keeps_reports_and_writes_monotonic() {
        let mut frame = ember_core::Frame {
            writes: vec![
                ember_core::FrameWrite {
                    launch: 1,
                    buffer: "submission_sequence".to_string(),
                    offset: 0,
                    alloc: None,
                    data: Some(2i64.to_le_bytes().to_vec()),
                    len: 8,
                    addr: 0,
                    synchronous: false,
                    stream: None,
                },
                ember_core::FrameWrite {
                    launch: 1,
                    buffer: "frame_index".to_string(),
                    offset: 0,
                    alloc: None,
                    data: Some(0i32.to_le_bytes().to_vec()),
                    len: 4,
                    addr: 0,
                    synchronous: false,
                    stream: None,
                },
            ],
            host: Vec::new(),
            launch_streams: Vec::new(),
            launches: 2,
            unresolved: Vec::new(),
        };
        let mut reports = vec![
            report_rung("packed_prefill32x4096", 0, 1024, false, 15),
            report_rung("snapshot1", 0, 0, false, 2),
        ];
        bump_trailing_ladder_sequences(&mut frame, &mut reports, 1, 16, 2);
        assert_eq!(reports[1].sequence, 16);
        assert_eq!(reports[1].frame, 0);
        assert_eq!(
            frame.writes[0].data.as_deref(),
            Some(&16i64.to_le_bytes()[..])
        );
        assert_eq!(
            frame.writes[1].data.as_deref(),
            Some(&0i32.to_le_bytes()[..])
        );

        bump_trailing_ladder_sequences(&mut frame, &mut reports, 1, 17, 2);
        assert_eq!(reports[1].sequence, 17);
        assert_eq!(reports[1].frame, 1);
        assert_eq!(
            frame.writes[0].data.as_deref(),
            Some(&17i64.to_le_bytes()[..])
        );
        assert_eq!(
            frame.writes[1].data.as_deref(),
            Some(&1i32.to_le_bytes()[..])
        );
    }

    #[test]
    fn bump_patches_only_changed_runs_even_when_writes_are_interleaved() {
        let mut reports: Vec<_> = [10, 1, 2, 100, 100, i64::MAX, i64::MAX - 1]
            .into_iter()
            .map(|seq| report_rung("snapshot1", 0, 0, false, seq))
            .collect();
        let launches = [4, 1, 5, 2, 6, 3, 0, 8, 1];
        let mut frame = ember_core::Frame {
            writes: launches
                .iter()
                .map(|&launch| ember_core::FrameWrite {
                    launch,
                    buffer: "submission_sequence".into(),
                    offset: 0,
                    alloc: None,
                    data: Some((-1i64).to_le_bytes().to_vec()),
                    len: 8,
                    addr: 0,
                    synchronous: false,
                    stream: None,
                })
                .collect(),
            ..Default::default()
        };
        bump_trailing_ladder_sequences(&mut frame, &mut reports, 1, 11, 3);
        let expected = [101i64, 11, -1, 12, i64::MAX, -1, -1, -1, 11];
        for (write, expected) in frame.writes.iter().zip(expected) {
            assert_eq!(
                write.data.as_deref(),
                Some(expected.to_le_bytes().as_slice())
            );
        }
    }

    fn seed_packed_prefill_serving(serving: &mut Serving) {
        serving.contracts.model.vocabulary = 248_320;
        serving.prefill_batch = PrefillBatch::Auto;
        serving.prefill_batches = wide_catalog();
        for (name, graph_kind) in [
            ("restore1", kind::RESTORE),
            ("prefill1024", kind::PREFILL),
            ("terminal_prefill1024", kind::TERMINAL_PREFILL),
            ("terminal_prefill512", kind::TERMINAL_PREFILL),
            ("terminal_prefill512-no-mtp", kind::TERMINAL_PREFILL),
        ] {
            serving
                .contracts
                .model
                .graphs
                .push(ember_core::GraphContract {
                    name: name.to_string(),
                    kind: graph_kind,
                    state_rows_per_request: 8,
                    draft_cursor_lag: None,
                    pending_token: None,
                    inputs: Vec::new(),
                });
        }
    }

    #[test]
    fn dp_ep_terminal_prefill_packs_tool_lanes_except_the_prompt_opened_frame() {
        use ember_core::tool_parser::{NativeToolFormat, ParserConfig};

        let mut serving = replay_serving(false, &[], false);
        seed_packed_prefill_serving(&mut serving);
        let graph = "terminal_packed_prefill4x4096";
        serving.prefill_batches = vec![BatchGraph {
            name: graph.into(),
            batch: 4,
            tokens: 4096,
            max_query_tokens: BatchGraph::default_max_query_tokens(4, 4096),
            encoder_twin: None,
            speculation_enabled: Some(true),
        }];
        let mut lanes: Vec<_> = (0..5)
            .map(|slot| {
                let mut lane = mtp_joiner(slot, false);
                lane.mtp_prefill.as_mut().unwrap().next = 1;
                let mut config = ParserConfig::new(NativeToolFormat::Dsml {
                    tag_separator: " ".into(),
                });
                config.starts_in_tool_calls = slot == 1;
                lane.native = Some(native::NativeStream::for_admission(
                    config.into(),
                    "call_",
                    false,
                    true,
                    &[1],
                    &[],
                ));
                lane
            })
            .collect();
        let offers = serving.dp_ep_packed_prefill_report(&lanes, &Default::default(), true);
        let mut report = crate::rank_group::DpEpRankStepReport::default();
        offers.write_report(&mut report);
        let trigger = report.packed_prefill.unwrap();
        assert_eq!((trigger.graph.as_str(), trigger.tokens), (graph, 1600));
        let cohort = offers.for_graph(graph).unwrap();
        assert_eq!(cohort.lane_indices, [0, 2, 3, 4]);
        assert!(serving
            .execute_packed_prefill_cohort(&mut lanes, graph, true, true, &cohort.lane_indices, 4)
            .unwrap());
        for lane in &lanes {
            assert!(lane.needs_packed_mask());
            assert_eq!(lane.mtp.is_some(), lane.slot != 1);
        }
    }

    #[test]
    fn joiner_turns_pack_mtp_encoders_terminals_and_dense_separately_and_keep_grammar_serial() {
        let mut serving = replay_serving(false, &[], false);
        seed_packed_prefill_serving(&mut serving);

        let mut joining: Vec<Live> = (0..4i64).map(|slot| mtp_joiner(slot, true)).collect();
        joining.push(dense_joiner(10, 0, 400));
        joining.push(dense_joiner(11, 0, 400));
        // Logprobs-bearing lane stays on serial path while siblings pack.
        let mut logprob_lane = dense_joiner(12, 0, 400);
        logprob_lane.logprobs = Some(crate::logprobs_serve::ChatLogprobRequest {
            plan: ember_core::logprobs::LogprobPlan {
                top: 1,
                selection: false,
            },
            tokens_as_token_ids: false,
            logprob_token_ids: Vec::new(),
        });
        // Mark non-sampling for replay simplicity so `prefill_publish` needs no logprob geometry.
        logprob_lane.prefill.as_mut().unwrap().reports[0].sample = false;
        joining.push(logprob_lane);

        let mut turns = Vec::new();
        for slot in 0..4i64 {
            turns.push(planned_turn(slot, 0, 0));
            turns.push(planned_turn(slot, 0, 1024));
            turns.push(planned_turn(slot, 1024, 1424));
        }
        turns.push(planned_turn(10, 0, 400));
        turns.push(planned_turn(11, 0, 400));
        turns.push(planned_turn(12, 0, 400));

        // Seed scripted publications for the two Dense sampling lanes (slots 10 & 11).
        if let Some(script) = serving.scripted.as_mut() {
            script.prefill_publications.push((0, 10, vec![42], 42));
            script.prefill_publications.push((0, 11, vec![43], 43));
        }

        let work = work_plan(turns, Vec::new(), false);
        let mut lives = vec![test_live(pair().0)];
        let mut first_error = None;
        serving
            .prefill_joiner_turns(&mut joining, &mut lives, &work, &mut first_error)
            .expect("packed cohort boundary executes");
        assert!(first_error.is_none(), "{first_error:#?}");

        assert_eq!(
            serving.packed_prefill_launches,
            vec![
                (
                    "packed_prefill32x4096".to_string(),
                    vec![0, 1, 2, 3],
                    4096
                ),
                (
                    "terminal_packed_prefill16x2048".to_string(),
                    vec![0, 1, 2, 3],
                    1600
                ),
                (
                    "terminal_packed_prefill8x1024-no-mtp".to_string(),
                    vec![10, 11],
                    800
                ),
            ],
            "4 restores + 1 logprob lane ran serially; 4 MTP enc, 4 MTP term, and 2 Dense term packed into 3 launches"
        );
        // All 4 MTP lanes finished their ladders and installed MTP sidecars.
        for slot in 0..4i64 {
            let lane = joining
                .iter()
                .find(|l| l.slot == slot)
                .expect("sliced MTP lane waits in joining for next plan");
            assert!(lane.mtp_prefill.is_none(), "slot {slot} finished prefill");
            assert!(lane.mtp.is_some(), "slot {slot} installed MTP sidecar");
        }
        // Single-rung Dense lanes (slots 10, 11, 12) were adopted directly into `lives`.
        for slot in [10i64, 11, 12] {
            assert!(
                lives.iter().any(|l| l.slot == slot),
                "single-rung dense slot {slot} adopted into lives"
            );
        }
    }

    #[test]
    fn drained_wave_packs_multi_lane_mtp_burst_and_batch_one_stays_serial() {
        // 1. Wide catalog packs 4 MTP joiners (8 total rungs) into 2 packed launches.
        let mut serving = replay_serving(false, &[], false);
        seed_packed_prefill_serving(&mut serving);
        let mut joining: Vec<Live> = (0..4i64).map(|slot| mtp_joiner(slot, false)).collect();
        let turns: Vec<_> = (0..4i64).map(|slot| planned_turn(slot, 0, 1024)).collect();
        let drained = work_plan(turns, Vec::new(), true);
        let mut lives = Vec::new();
        let mut first_error = None;
        serving
            .prefill_joiner_turns(&mut joining, &mut lives, &drained, &mut first_error)
            .expect("drained packed cohort executes");
        assert!(first_error.is_none(), "{first_error:#?}");
        assert_eq!(
            serving.packed_prefill_launches,
            vec![
                ("packed_prefill32x4096".to_string(), vec![0, 1, 2, 3], 4096),
                (
                    "terminal_packed_prefill16x2048".to_string(),
                    vec![0, 1, 2, 3],
                    1600
                ),
            ]
        );
        assert_eq!(
            serving.prefill_launches, 2,
            "2 packed launches replace 8 serial"
        );
        assert!(joining
            .iter()
            .all(|l| l.mtp_prefill.is_none() && l.mtp.is_some()));

        // 2. Batch-1 package (`prefill_batches` empty): zero packed launches.
        let mut serial_serving = replay_serving(false, &[], false);
        seed_packed_prefill_serving(&mut serial_serving);
        serial_serving.prefill_batches.clear();
        let mut serial_joining: Vec<Live> = (0..4i64).map(|slot| mtp_joiner(slot, false)).collect();
        serial_serving
            .prefill_joiner_turns(&mut serial_joining, &mut Vec::new(), &drained, &mut None)
            .expect("batch-1 stays serial");
        assert!(serial_serving.packed_prefill_launches.is_empty());
        assert!(serial_joining
            .iter()
            .all(|l| l.mtp_prefill.is_none() && l.mtp.is_some()));
    }

    #[test]
    fn four_ranks_execute_identical_packed_cohort_launches_in_lockstep() {
        const RANKS: usize = 4;
        let world = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1, 2, 3],
            Duration::from_secs(5),
        )
        .expect("four-rank world");
        let recorded = std::sync::Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for rank in 0..RANKS {
                let world = Arc::clone(&world);
                let recorded = &recorded;
                scope.spawn(move || {
                    let mut serving = replay_serving(false, &[], false);
                    seed_packed_prefill_serving(&mut serving);
                    serving.world = true;
                    serving.rank = rank;
                    serving.test_world = Some(world);

                    let mut joining: Vec<Live> =
                        (0..4i64).map(|slot| mtp_joiner(slot, true)).collect();
                    let mut turns = Vec::new();
                    for slot in 0..4i64 {
                        turns.push(planned_turn(slot, 0, 0));
                        turns.push(planned_turn(slot, 0, 1024));
                        turns.push(planned_turn(slot, 1024, 1424));
                    }
                    let work = work_plan(turns, Vec::new(), false);
                    let mut lives = vec![test_live(pair().0)];
                    serving
                        .prefill_joiner_turns(&mut joining, &mut lives, &work, &mut None)
                        .expect("rank packed cohort succeeds");
                    recorded.lock().unwrap().push((
                        rank,
                        serving.packed_prefill_launches.clone(),
                        serving.prefill_turns.clone(),
                    ));
                });
            }
        });
        let results = recorded.into_inner().unwrap();
        assert_eq!(results.len(), RANKS);
        for (rank, launches, turns) in &results[1..] {
            assert_eq!(
                launches, &results[0].1,
                "rank {rank} packed launches diverged from rank 0"
            );
            assert_eq!(
                turns, &results[0].2,
                "rank {rank} prefill turns diverged from rank 0"
            );
        }
        assert_eq!(results[0].1.len(), 2, "2 packed launches on every rank");
    }

    #[test]
    fn predict_next_packed_cohort_tracks_multi_rung_and_multi_step_waves() {
        let mut serving = replay_serving(false, &[], false);
        seed_packed_prefill_serving(&mut serving);

        // 4 MTP joiners, each with rung 0 (0..1024 encoder) and rung 1 (1024..1424 terminal).
        let mut joining: Vec<Live> = (0..4i64).map(|slot| mtp_joiner(slot, false)).collect();
        let all = [0usize, 1, 2, 3];
        let next = serving
            .predict_next_packed_cohort(&joining, &all, &all)
            .expect("rung 0 predicts rung 1 terminal packed cohort");
        assert_eq!(next.graph, "terminal_packed_prefill16x2048");
        assert_eq!(
            next.lane_windows,
            vec![
                (0, 1024, 1424),
                (1, 1024, 1424),
                (2, 1024, 1424),
                (3, 1024, 1424)
            ]
        );
        assert_eq!(
            next.lookahead_key(&joining),
            build_packed_lookahead_key(&joining, &next.lane_windows)
        );

        // Advance all 4 lanes to rung 1: no rung 2 exists, so prediction returns None.
        for lane in &mut joining {
            lane.mtp_prefill.as_mut().unwrap().next = 1;
        }
        assert!(serving
            .predict_next_packed_cohort(&joining, &all, &all)
            .is_none());

        // 8-lane drained burst: 4 lanes already at rung 1 (400 tokens each) + 4 lanes
        // currently finishing rung 0 (advancing to 400-token rung 1). All 8 lanes
        // (3200 tokens <= 4096) pack together into one `terminal_packed_prefill32x4096`
        // cohort on the next iteration.
        let mut burst: Vec<Live> = (0..8i64).map(|slot| mtp_joiner(slot, false)).collect();
        for lane in &mut burst[..4] {
            lane.mtp_prefill.as_mut().unwrap().next = 1;
        }
        let all8: Vec<usize> = (0..8).collect();
        let step1 = [4usize, 5, 6, 7];
        let next_iter = serving
            .predict_next_packed_cohort(&burst, &all8, &step1)
            .expect("step 1 predicts next iteration's 8-lane terminal cohort");
        assert_eq!(next_iter.graph, "terminal_packed_prefill32x4096");
        assert_eq!(
            next_iter.lane_windows,
            (0..8usize).map(|i| (i, 1024, 1424)).collect::<Vec<_>>()
        );

        // `all_lanes_already_gathered` stays false when any lane has no admission gather.
        assert!(!all_lanes_already_gathered(&joining, &next.lane_windows));
    }

    #[test]
    fn packed_pipeline_eligibility_fails_closed_on_every_single_gate() {
        let base = PackedPipelineEligibility {
            deterministic: false,
            has_session: true,
            state_write_enabled: false,
            shutdown_requested: false,
            has_next_packed: true,
            is_sampling: false,
            any_lane_at_end: false,
            has_events: true,
            alt_upload_unsynced: false,
            next_engram_unarmed: false,
        };
        assert!(can_pipeline_packed_cohort(&base));

        let mut e = base;
        e.deterministic = true;
        assert!(!can_pipeline_packed_cohort(&e));

        let mut e = base;
        e.has_session = false;
        assert!(!can_pipeline_packed_cohort(&e));

        let mut e = base;
        e.state_write_enabled = true;
        assert!(!can_pipeline_packed_cohort(&e));

        let mut e = base;
        e.shutdown_requested = true;
        assert!(!can_pipeline_packed_cohort(&e));

        let mut e = base;
        e.has_next_packed = false;
        assert!(!can_pipeline_packed_cohort(&e));

        let mut e = base;
        e.is_sampling = true;
        assert!(!can_pipeline_packed_cohort(&e));

        let mut e = base;
        e.any_lane_at_end = true;
        assert!(!can_pipeline_packed_cohort(&e));

        let mut e = base;
        e.has_events = false;
        assert!(!can_pipeline_packed_cohort(&e));

        let mut e = base;
        e.alt_upload_unsynced = true;
        assert!(!can_pipeline_packed_cohort(&e));

        let mut e = base;
        e.next_engram_unarmed = true;
        assert!(!can_pipeline_packed_cohort(&e));
    }

    #[derive(Clone, Debug)]
    struct PackedSimCohort {
        name: &'static str,
        is_sampling: bool,
        any_lane_at_end: bool,
        consumes_engram: bool,
        has_events: bool,
        prefetch_succeeds: bool,
        lookahead_hits: bool,
        followed_by_serial: bool,
        fail_stage: bool,
        fail_launch: bool,
        fail_wait_event: bool,
        fail_engram_finish: bool,
        fail_next_prepare: bool,
        fail_stream_sync: bool,
    }

    impl PackedSimCohort {
        fn encoder(name: &'static str) -> Self {
            Self {
                name,
                is_sampling: false,
                any_lane_at_end: false,
                consumes_engram: true,
                has_events: true,
                prefetch_succeeds: true,
                lookahead_hits: true,
                followed_by_serial: false,
                fail_stage: false,
                fail_launch: false,
                fail_wait_event: false,
                fail_engram_finish: false,
                fail_next_prepare: false,
                fail_stream_sync: false,
            }
        }

        fn terminal(name: &'static str) -> Self {
            Self {
                is_sampling: true,
                any_lane_at_end: true,
                ..Self::encoder(name)
            }
        }
    }

    #[derive(Debug, Default)]
    struct PackedSimStats {
        stream_syncs: usize,
        event_syncs: usize,
        max_engram_frames: usize,
        telemetry_order: Vec<usize>,
        mailbox_fallback_drained_prev: usize,
        bank_unsynced: [bool; 2],
        leaked_pageable_buffers: usize,
    }

    /// Faithful state-machine model of `execute_packed_prefill_cohort_with_next`
    /// verifying bank ping-pong, `STAGING_FRAMES == 2` Engram framing, sync
    /// counts, lookahead-miss mailbox drains, and `#563` failure recovery.
    fn run_packed_pipeline_sim(
        cohorts: &[PackedSimCohort],
        deterministic: bool,
        engram_full: bool,
    ) -> std::result::Result<PackedSimStats, (&'static str, PackedSimStats)> {
        use std::collections::VecDeque;

        let mut stats = PackedSimStats::default();
        let mut active_bank = 0usize;
        let mut next_engram_frame = 0usize;
        let mut tickets: VecDeque<(usize, usize)> = VecDeque::new(); // (cohort_idx, frame)
        let mut armed_next = false;
        let mut pending: Option<(usize, usize, bool)> = None; // (idx, bank, has_engram)

        let retire_prev = |prev: (usize, usize, bool),
                           cohorts: &[PackedSimCohort],
                           stats: &mut PackedSimStats,
                           tickets: &mut VecDeque<(usize, usize)>|
         -> std::result::Result<(), &'static str> {
            let (p_idx, p_bank, p_engram) = prev;
            if cohorts[p_idx].fail_wait_event {
                stats.leaked_pageable_buffers += 1;
                if p_engram {
                    let _ = tickets.pop_front();
                }
                return Err("wait_event");
            }
            stats.event_syncs += 1;
            stats.bank_unsynced[p_bank] = false;
            if p_engram {
                let popped = tickets.pop_front().expect("deferred Engram ticket present");
                assert_eq!(popped.0, p_idx);
                if cohorts[p_idx].fail_engram_finish {
                    return Err("engram_finish");
                }
            }
            stats.telemetry_order.push(p_idx);
            Ok(())
        };

        for (idx, c) in cohorts.iter().enumerate() {
            let engram_active = engram_full && c.consumes_engram;
            let prearmed_hit = engram_active && armed_next && c.lookahead_hits;
            armed_next = false;

            // Fail-closed mailbox guard: retire `prev` before mailbox launch.
            if engram_active && !prearmed_hit {
                if let Some(prev) = pending.take() {
                    if let Err(err) = retire_prev(prev, cohorts, &mut stats, &mut tickets) {
                        return Err((err, stats));
                    }
                    stats.mailbox_fallback_drained_prev += 1;
                }
            }

            // Stage into active bank (must never overwrite an unsynced bank).
            assert!(
                !stats.bank_unsynced[active_bank],
                "active bank {active_bank} overwritten while unsynced on cohort {idx} ({})",
                c.name
            );
            stats.bank_unsynced[active_bank] = true;

            if c.fail_stage || c.fail_launch {
                let err = if c.fail_stage { "stage" } else { "launch" };
                if let Some((_p_idx, p_bank, p_engram)) = pending.take() {
                    if !c.fail_stream_sync {
                        stats.stream_syncs += 1;
                        stats.bank_unsynced[active_bank] = false;
                        stats.bank_unsynced[p_bank] = false;
                    } else {
                        stats.leaked_pageable_buffers += 2;
                    }
                    if p_engram {
                        let _ = tickets.pop_front();
                    }
                } else if !c.fail_stream_sync {
                    stats.stream_syncs += 1;
                    stats.bank_unsynced[active_bank] = false;
                } else {
                    stats.leaked_pageable_buffers += 1;
                }
                return Err((err, stats));
            }

            // Launch cohort `idx` with Engram frame if active.
            if engram_active {
                let frame = next_engram_frame;
                next_engram_frame = (next_engram_frame + 1) % 2;
                assert!(
                    !tickets.iter().any(|&(_, f)| f == frame),
                    "Engram frame {frame} reused while still in flight on cohort {idx}"
                );
                tickets.push_back((idx, frame));
                stats.max_engram_frames = stats.max_engram_frames.max(tickets.len());
                assert!(
                    tickets.len() <= 2,
                    "STAGING_FRAMES == 2 exceeded: {}",
                    tickets.len()
                );
            }

            // Depth-2 retirement of `prev` immediately after `idx` launches.
            if let Some(prev) = pending.take() {
                if let Err(err) = retire_prev(prev, cohorts, &mut stats, &mut tickets) {
                    if !c.fail_stream_sync {
                        stats.stream_syncs += 1;
                        stats.bank_unsynced[active_bank] = false;
                    } else {
                        stats.leaked_pageable_buffers += 1;
                    }
                    if engram_active {
                        let _ = tickets.pop_front();
                    }
                    return Err((err, stats));
                }
            }

            // Prepare `idx + 1` (overlap with `idx` on GPU).
            let next_cohort = cohorts.get(idx + 1);
            let allow_pipeline = next_cohort.is_some() && !c.followed_by_serial;
            let mut next_engram_ready = false;
            if let Some(next) = next_cohort {
                if c.fail_next_prepare {
                    if !c.fail_stream_sync {
                        stats.stream_syncs += 1;
                        stats.bank_unsynced[active_bank] = false;
                    } else {
                        stats.leaked_pageable_buffers += 1;
                    }
                    if engram_active {
                        let _ = tickets.pop_front();
                    }
                    return Err(("next_prepare", stats));
                }
                if !engram_full || !next.consumes_engram {
                    next_engram_ready = true;
                } else if c.prefetch_succeeds {
                    armed_next = true;
                    next_engram_ready = true;
                }
            }

            let alt_bank = 1 - active_bank;
            let elig = PackedPipelineEligibility {
                deterministic,
                has_session: true,
                state_write_enabled: false,
                shutdown_requested: false,
                has_next_packed: allow_pipeline,
                is_sampling: c.is_sampling,
                any_lane_at_end: c.any_lane_at_end,
                has_events: c.has_events,
                alt_upload_unsynced: stats.bank_unsynced[alt_bank],
                next_engram_unarmed: allow_pipeline && !next_engram_ready,
            };
            if can_pipeline_packed_cohort(&elig) {
                let deferred_bank = active_bank;
                active_bank = alt_bank;
                pending = Some((idx, deferred_bank, engram_active));
                continue;
            }

            // Synchronous drain path.
            if c.fail_stream_sync {
                stats.leaked_pageable_buffers += 1;
                if engram_active {
                    let _ = tickets.pop_front();
                }
                return Err(("stream_sync", stats));
            }
            stats.stream_syncs += 1;
            stats.bank_unsynced[active_bank] = false;
            if engram_active {
                let popped = tickets.pop_front().expect("sync Engram ticket present");
                assert_eq!(popped.0, idx);
                if c.fail_engram_finish {
                    return Err(("engram_finish", stats));
                }
            }
            stats.telemetry_order.push(idx);
        }

        if let Some(prev) = pending.take() {
            if let Err(err) = retire_prev(prev, cohorts, &mut stats, &mut tickets) {
                return Err((err, stats));
            }
        }
        assert!(tickets.is_empty(), "all Engram tickets must retire");
        assert_eq!(stats.bank_unsynced, [false, false]);
        Ok(stats)
    }

    #[test]
    fn packed_pipeline_sim_verifies_depth2_bounds_sync_reduction_and_error_recovery() {
        // 1. Multi-chunk bursts of 4, 8, and 16 packed cohorts collapse N
        //    `cuStreamSynchronize` calls to 1 (terminal sampling cohort only)
        //    while keeping `STAGING_FRAMES == 2` and strict telemetry order.
        for total in [4usize, 8, 16] {
            let mut cohorts: Vec<PackedSimCohort> = (0..total - 1)
                .map(|_| PackedSimCohort::encoder("packed_prefill32x4096"))
                .collect();
            cohorts.push(PackedSimCohort::terminal("terminal_packed_prefill32x4096"));

            let piped = run_packed_pipeline_sim(&cohorts, false, true).expect("pipelined ok");
            let det = run_packed_pipeline_sim(&cohorts, true, true).expect("deterministic ok");
            assert_eq!(piped.stream_syncs, 1, "total={total}: only terminal syncs");
            assert_eq!(piped.event_syncs, total - 1);
            assert_eq!(piped.max_engram_frames, 2);
            assert_eq!(piped.telemetry_order, (0..total).collect::<Vec<_>>());
            assert_eq!(det.stream_syncs, total, "deterministic syncs every cohort");
            assert_eq!(det.event_syncs, 0);
            assert_eq!(det.telemetry_order, piped.telemetry_order);
        }

        // 2. Intervening serial step forces synchronous drain before serial.
        let mut mixed = vec![
            PackedSimCohort::encoder("packed_prefill32x4096"),
            PackedSimCohort::encoder("packed_prefill32x4096"),
            PackedSimCohort::terminal("terminal_packed_prefill32x4096"),
        ];
        mixed[0].followed_by_serial = true;
        let stats = run_packed_pipeline_sim(&mixed, false, true).expect("mixed ok");
        assert_eq!(stats.stream_syncs, 2, "cohort 0 before serial + terminal");
        assert_eq!(stats.event_syncs, 1, "cohort 1 pipelines into terminal");
        assert_eq!(stats.telemetry_order, vec![0, 1, 2]);

        // 3. Lookahead miss on C_1 drains C_0 via `wait_event` before mailbox launch.
        let mut miss = vec![
            PackedSimCohort::encoder("packed_prefill32x4096"),
            PackedSimCohort::terminal("terminal_packed_prefill32x4096"),
        ];
        miss[1].lookahead_hits = false;
        let stats = run_packed_pipeline_sim(&miss, false, true).expect("miss recovers cleanly");
        assert_eq!(stats.mailbox_fallback_drained_prev, 1);
        assert_eq!(stats.event_syncs, 1);
        assert_eq!(stats.stream_syncs, 1);
        assert_eq!(stats.telemetry_order, vec![0, 1]);

        // 4. Every fault mode cleanly settles or leaks unproven DMA (#563).
        for fault in [
            "stage",
            "launch",
            "wait_event",
            "engram_finish",
            "next_prepare",
            "stream_sync",
        ] {
            let mut cohorts = vec![
                PackedSimCohort::encoder("packed_prefill32x4096"),
                PackedSimCohort::encoder("packed_prefill32x4096"),
                PackedSimCohort::terminal("terminal_packed_prefill32x4096"),
            ];
            match fault {
                "stage" => cohorts[1].fail_stage = true,
                "launch" => cohorts[1].fail_launch = true,
                "wait_event" => cohorts[0].fail_wait_event = true,
                "engram_finish" => cohorts[0].fail_engram_finish = true,
                "next_prepare" => cohorts[1].fail_next_prepare = true,
                "stream_sync" => cohorts[2].fail_stream_sync = true,
                _ => unreachable!(),
            }
            let (err, stats) = run_packed_pipeline_sim(&cohorts, false, true)
                .expect_err("injected fault must fail");
            assert_eq!(err, fault);
            if matches!(fault, "wait_event" | "stream_sync") {
                assert!(
                    stats.leaked_pageable_buffers >= 1,
                    "fault={fault} must keep unproven DMA armed (#563)"
                );
            } else {
                assert_eq!(stats.bank_unsynced, [false, false], "fault={fault}");
            }
        }
    }

    #[test]
    fn drained_multi_chunk_burst_packs_every_encoder_and_terminal_round_in_lockstep() {
        let make_4chunk_mtp = |slot: i64| -> Live {
            let mut lane = test_live(pair().0);
            lane.slot = slot;
            lane.state_slot = 1 + slot * 8;
            lane.streaming = false;
            lane.ids = Arc::new(vec![11u32; 3472]);
            lane.budget = 64;
            let reports = vec![
                report_rung("prefill1024", 0, 1024, false, 1),
                report_rung("prefill1024", 1024, 2048, false, 2),
                report_rung("prefill1024", 2048, 3072, false, 3),
                report_rung("terminal_prefill512", 3072, 3472, true, 4),
            ];
            let last_prefill = reports.len() - 1;
            let engram_rows = vec![0; reports.len()];
            lane.mtp_prefill = Some(Box::new(MtpPrefillState {
                frame: ember_core::Frame {
                    writes: Vec::new(),
                    host: Vec::new(),
                    launch_streams: Vec::new(),
                    launches: reports.len(),
                    unresolved: Vec::new(),
                },
                local_launches: Default::default(),
                reports,
                next: 0,
                last_prefill,
                resume: lane.resume,
                slot,
                state_slot: lane.state_slot,
                execution_rows: 8,
                prompt_len: lane.ids.len(),
                budget: lane.budget,
                eos: lane.eos,
                host_stop: false,
                cache_boundary: 0,
                admission: None,
                first_token: -1,
                engram_rows,
                prearmed: None,
                whole_ladder: true,
                cohort: 4,
                hit_refused: false,
                refusal: None,
                media: false,
                published: None,
                page_table_window_len: 0,
                virtual_transfers: Default::default(),
            }));
            lane
        };

        let mut serving = replay_serving(false, &[], false);
        seed_packed_prefill_serving(&mut serving);
        let mut joining: Vec<Live> = (0..4i64).map(make_4chunk_mtp).collect();
        let turns: Vec<_> = (0..4i64).map(|slot| planned_turn(slot, 0, 1024)).collect();
        let drained = work_plan(turns, Vec::new(), true);
        let mut lives = Vec::new();
        let mut first_error = None;
        serving
            .prefill_joiner_turns(&mut joining, &mut lives, &drained, &mut first_error)
            .expect("4-chunk drained packed burst succeeds");
        assert!(first_error.is_none(), "{first_error:#?}");
        assert_eq!(
            serving.packed_prefill_launches,
            vec![
                ("packed_prefill32x4096".to_string(), vec![0, 1, 2, 3], 4096),
                ("packed_prefill32x4096".to_string(), vec![0, 1, 2, 3], 4096),
                ("packed_prefill32x4096".to_string(), vec![0, 1, 2, 3], 4096),
                (
                    "terminal_packed_prefill16x2048".to_string(),
                    vec![0, 1, 2, 3],
                    1600
                ),
            ]
        );
        assert_eq!(
            serving.prefill_launches, 4,
            "16 serial rungs collapsed into 4 packed launches"
        );
        assert!(joining
            .iter()
            .all(|l| l.mtp_prefill.is_none() && l.mtp.is_some()));
    }

    #[test]
    fn initial_wave_packs_multi_lane_mtp_cohorts_and_collapses_prefill_launches() {
        let make_lane = |slot: i64, with_init: bool| -> Live {
            let mut lane = test_live(pair().0);
            lane.slot = slot;
            lane.state_slot = 1 + slot * 8;
            lane.streaming = false;
            lane.ids = Arc::new(vec![7u32; 256]);
            lane.budget = 64;
            let mut reports = Vec::new();
            let mut seq = 1i64;
            if with_init {
                reports.push(report_rung("restore1", 0, 0, false, seq));
                seq += 1;
            }
            reports.push(report_rung("prefill1024", 0, 128, false, seq));
            seq += 1;
            reports.push(report_rung("terminal_prefill512", 128, 256, true, seq));
            let last_prefill = reports.len() - 1;
            let engram_rows = vec![0; reports.len()];
            lane.mtp_prefill = Some(Box::new(MtpPrefillState {
                frame: ember_core::Frame {
                    writes: Vec::new(),
                    host: Vec::new(),
                    launch_streams: Vec::new(),
                    launches: reports.len(),
                    unresolved: Vec::new(),
                },
                local_launches: Default::default(),
                reports,
                next: 0,
                last_prefill,
                resume: lane.resume,
                slot,
                state_slot: lane.state_slot,
                execution_rows: 8,
                prompt_len: lane.ids.len(),
                budget: lane.budget,
                eos: lane.eos,
                host_stop: false,
                cache_boundary: 0,
                admission: None,
                first_token: -1,
                engram_rows,
                prearmed: None,
                whole_ladder: true,
                cohort: 32,
                hit_refused: false,
                refusal: None,
                media: false,
                published: None,
                page_table_window_len: 0,
                virtual_transfers: Default::default(),
            }));
            lane
        };

        // 1. 32-lane initial wave (`restore1` + `prefill1024` + `terminal_prefill512`):
        //    32 serial non-terminal prefills collapse into 1 `packed_prefill32x4096`,
        //    and 32 serial terminal prefills collapse into 1 `terminal_packed_prefill32x4096`!
        let mut serving = replay_serving(false, &[], false);
        serving.scripted_decode = false;
        seed_packed_prefill_serving(&mut serving);
        let mut lives: Vec<Live> = (0..32i64).map(|s| make_lane(s, true)).collect();
        serving
            .prepare_initial_wave_lives(&mut lives)
            .expect("32-lane initial wave packs cleanly");
        assert_eq!(serving.packed_prefill_launches.len(), 2);
        assert_eq!(
            serving.packed_prefill_launches[0],
            (
                "packed_prefill32x4096".to_string(),
                (0..32i64).collect::<Vec<_>>(),
                4096
            )
        );
        assert_eq!(
            serving.packed_prefill_launches[1],
            (
                "terminal_packed_prefill32x4096".to_string(),
                (0..32i64).collect::<Vec<_>>(),
                4096
            )
        );
        assert_eq!(
            serving.prefill_launches, 2,
            "64 text prefill rungs across 32 lanes collapsed into 2 packed launches"
        );
        assert!(lives
            .iter()
            .all(|l| l.mtp_prefill.is_none() && l.mtp.is_some()));

        // 2. Mixed wave (1 logprobs lane + 4 packable lanes): logprobs lane stays
        //    serial while the 4 packable lanes pack into 1 encoder + 1 terminal launch.
        let mut mixed_serving = replay_serving(false, &[], false);
        mixed_serving.scripted_decode = false;
        seed_packed_prefill_serving(&mut mixed_serving);
        let mut mixed: Vec<Live> = (0..5i64).map(|s| make_lane(s, false)).collect();
        mixed[0].logprobs = Some(crate::logprobs_serve::ChatLogprobRequest {
            plan: ember_core::logprobs::LogprobPlan {
                top: 1,
                selection: false,
            },
            tokens_as_token_ids: false,
            logprob_token_ids: Vec::new(),
        });
        mixed_serving
            .prepare_initial_wave_lives(&mut mixed)
            .expect("mixed initial wave succeeds");
        assert_eq!(
            mixed_serving.packed_prefill_launches,
            vec![
                ("packed_prefill4x512".to_string(), vec![1, 2, 3, 4], 512),
                (
                    "terminal_packed_prefill4x512".to_string(),
                    vec![1, 2, 3, 4],
                    512
                ),
            ]
        );
        assert!(mixed
            .iter()
            .all(|l| l.mtp_prefill.is_none() && l.mtp.is_some()));

        // 3. `--deterministic` and `PrefillBatch::Off` stay strictly serial (`0` packed launches).
        for (det, batch_mode) in [(true, PrefillBatch::Auto), (false, PrefillBatch::Off)] {
            let mut serial_serving = replay_serving(false, &[], false);
            serial_serving.scripted_decode = false;
            seed_packed_prefill_serving(&mut serial_serving);
            serial_serving.deterministic = det;
            serial_serving.prefill_batch = batch_mode;
            let mut serial_lives: Vec<Live> = (0..4i64).map(|s| make_lane(s, false)).collect();
            serial_serving
                .prepare_initial_wave_lives(&mut serial_lives)
                .expect("serial fallback succeeds");
            assert!(
                serial_serving.packed_prefill_launches.is_empty(),
                "det={det} batch={batch_mode:?} must stay serial"
            );
            assert!(serial_lives
                .iter()
                .all(|l| l.mtp_prefill.is_none() && l.mtp.is_some()));
        }
    }

    #[test]
    fn cohort_settings_groups_and_fast_cohort_helpers_match_legacy_oracle() {
        fn legacy_cohort_settings_groups(joining: &[Live], lane_indices: &[usize]) -> Vec<u64> {
            let mut groups = Vec::with_capacity(lane_indices.len());
            for (pos, &lane_idx) in lane_indices.iter().enumerate() {
                let lane = &joining[lane_idx];
                let mut group = pos as u64;
                for (earlier_pos, &earlier_idx) in lane_indices[..pos].iter().enumerate() {
                    let other = &joining[earlier_idx];
                    if lane.sampling.same_distribution(&other.sampling)
                        && lane.budget == other.budget
                    {
                        group = earlier_pos as u64;
                        break;
                    }
                }
                groups.push(group);
            }
            groups
        }

        let (_peer, conn) = pair();
        let mk_lane = |slot: i64| {
            let mut lane = test_live(NetConn::new(conn.try_clone().unwrap()));
            lane.slot = slot;
            lane.ids = Arc::new(vec![7u32; 256]);
            lane
        };

        // 1. Edge cases: -0.0 vs +0.0 on all 6 floats, NaN on every float field
        //    (never aliasing even another NaN), +/-inf, top_k, budget, and seed-independence.
        let mut edge_lanes: Vec<Live> = (0..24i64).map(mk_lane).collect();
        // Lanes 0 and 1 differ only in seed and -0.0 vs +0.0 across all 6 floats -> MUST group.
        edge_lanes[0].sampling.seed = 111;
        edge_lanes[0].sampling.temperature = 0.0;
        edge_lanes[0].sampling.top_p = 0.0;
        edge_lanes[0].sampling.min_p = 0.0;
        edge_lanes[0].sampling.repeat_penalty = 0.0;
        edge_lanes[0].sampling.presence_penalty = 0.0;
        edge_lanes[0].sampling.frequency_penalty = 0.0;
        edge_lanes[1].sampling.seed = 999;
        edge_lanes[1].sampling.temperature = -0.0;
        edge_lanes[1].sampling.top_p = -0.0;
        edge_lanes[1].sampling.min_p = -0.0;
        edge_lanes[1].sampling.repeat_penalty = -0.0;
        edge_lanes[1].sampling.presence_penalty = -0.0;
        edge_lanes[1].sampling.frequency_penalty = -0.0;
        // Lanes 2 & 3: both temperature = NaN -> MUST NOT group with each other!
        edge_lanes[2].sampling.temperature = f32::NAN;
        edge_lanes[3].sampling.temperature = f32::NAN;
        // Lanes 4..9: NaN on each of the other 5 float fields.
        edge_lanes[4].sampling.top_p = f32::NAN;
        edge_lanes[5].sampling.min_p = f32::NAN;
        edge_lanes[6].sampling.repeat_penalty = f32::NAN;
        edge_lanes[7].sampling.presence_penalty = f32::NAN;
        edge_lanes[8].sampling.frequency_penalty = f32::NAN;
        edge_lanes[9].sampling.top_p = f32::NAN;
        // Lanes 10 & 11: +inf == +inf, lane 12: -inf != +inf.
        edge_lanes[10].sampling.temperature = f32::INFINITY;
        edge_lanes[11].sampling.temperature = f32::INFINITY;
        edge_lanes[12].sampling.temperature = f32::NEG_INFINITY;
        // Lanes 13..15: distinct top_k and budget.
        edge_lanes[13].sampling.top_k = 40;
        edge_lanes[14].sampling.top_k = 40;
        edge_lanes[14].budget = edge_lanes[13].budget + 1;
        edge_lanes[15].sampling.top_k = 40;
        // Lanes 16..23: mix of duplicates and distinct budgets.
        for (k, lane) in edge_lanes[16..].iter_mut().enumerate() {
            lane.budget = 64 + (k as u32 % 3);
            lane.sampling.seed = 500 + k as u64;
        }

        // Check every prefix length 0..=24 (crossing the <=8 inline -> >8 map threshold).
        for len in 0..=edge_lanes.len() {
            let indices: Vec<usize> = (0..len).collect();
            let got = cohort_settings_groups(&edge_lanes, &indices);
            let want = legacy_cohort_settings_groups(&edge_lanes, &indices);
            assert_eq!(got, want, "len={len} edge parity mismatch");
        }
        // Check non-identity / reversed / duplicated index slices.
        let perm: Vec<usize> = vec![
            1, 0, 2, 3, 4, 9, 10, 11, 12, 13, 14, 15, 16, 19, 22, 0, 1, 2, 5, 6, 7, 8,
        ];
        assert_eq!(
            cohort_settings_groups(&edge_lanes, &perm),
            legacy_cohort_settings_groups(&edge_lanes, &perm)
        );
        // Explicitly assert -0.0 grouped with +0.0 and NaN did NOT group with NaN.
        let full_idx: Vec<usize> = (0..edge_lanes.len()).collect();
        let full = cohort_settings_groups(&edge_lanes, &full_idx);
        assert_eq!(full[0], 0);
        assert_eq!(full[1], 0);
        assert_eq!(full[2], 2);
        assert_eq!(full[3], 3);
        assert_eq!(full[4], 4);
        assert_eq!(full[9], 9);
        assert_eq!(full[10], 10);
        assert_eq!(full[11], 10);
        assert_eq!(full[12], 12);

        // Exercise promotion past INLINE_GROUPS (16 distinct keys -> TLS SplitMix64 map)
        // with `-0.0`/`+0.0` and `NaN` occurring both before and after the spill boundary.
        let mut wide_lanes: Vec<Live> = (0..48i64)
            .map(|s| {
                let mut lane = mk_lane(s);
                lane.budget = 100 + (s as u32 % 24);
                lane.sampling.seed = 1_000 + s as u64;
                lane
            })
            .collect();
        wide_lanes[2].sampling.min_p = -0.0;
        wide_lanes[26].sampling.min_p = 0.0;
        wide_lanes[20].sampling.temperature = f32::NAN;
        wide_lanes[44].sampling.temperature = f32::NAN;
        let wide_idx: Vec<usize> = (0..wide_lanes.len()).collect();
        let wide_got = cohort_settings_groups(&wide_lanes, &wide_idx);
        let wide_want = legacy_cohort_settings_groups(&wide_lanes, &wide_idx);
        assert_eq!(wide_got, wide_want, "spill-past-16 parity mismatch");
        assert_eq!(wide_got[26], 2);
        assert_eq!(wide_got[20], 20);
        assert_eq!(wide_got[44], 44);

        // 2. `predict_next_packed_cohort` bitset path (>8 candidates AND >8 advancing).
        let mut serving = replay_serving(false, &[], false);
        seed_packed_prefill_serving(&mut serving);
        serving.prefill_shared_sampling = true;
        let mut joining: Vec<Live> = (0..32i64)
            .map(|s| {
                let mut lane = mk_lane(s);
                lane.budget = 64;
                let mut st = pending_prefill_ladder(0, 256);
                st.reports = vec![
                    report_rung("prefill1024", 0, 128, false, 1),
                    report_rung("terminal_prefill512", 128, 256, true, 2),
                ];
                st.next = 0;
                lane.prefill = Some(Box::new(st));
                lane
            })
            .collect();
        let cands: Vec<usize> = (0..32).collect();
        let adv: Vec<usize> = (0..16).collect();
        let predicted = serving
            .predict_next_packed_cohort(&joining, &cands, &adv)
            .expect("32-lane queue predicts next packed cohort via bitset path");
        assert!(predicted.lane_windows.len() >= 2);
        // Advancing lanes (0..16) should see rung 1 (128..256), while non-advancing
        // lanes (16..32) stay on rung 0 (0..128).
        for &(idx, start, end) in &predicted.lane_windows {
            if idx < 16 {
                assert_eq!((start, end), (128, 256));
            } else {
                assert_eq!((start, end), (0, 128));
            }
        }

        // 3. `run_planned_prefill_turns` fast slot-cursor path (>16 joining, missing-slot error).
        let missing_work = work_plan(
            (0..10i64)
                .map(|s| planned_turn(if s == 9 { 999 } else { s }, 0, 128))
                .collect(),
            Vec::new(),
            false,
        )
        .work
        .unwrap();
        let mut advanced = Vec::new();
        let err = serving
            .run_planned_prefill_turns(&mut joining, &missing_work, false, &mut advanced)
            .unwrap_err();
        assert!(
            err.to_string().contains("slot 999"),
            "missing slot error must remain exact: {err}"
        );
    }

    #[test]
    #[ignore = "CPU release microbenchmark for packed_prefill cohort_settings_groups & predict scaling"]
    fn bench_packed_prefill_cohort_settings_and_predict_scaling() {
        use std::hint::black_box;
        use std::time::Instant;

        let (_peer, conn) = pair();
        // Keep open FDs at 512 (under default ulimit -n 1024), then project
        // onto 256 / 512 / 1024 / 2048 cohort slices for C256..C2048 scaling.
        let mut lanes: Vec<Live> = (0..512i64)
            .map(|s| {
                let mut lane = test_live(NetConn::new(conn.try_clone().unwrap()));
                lane.slot = s;
                lane.ids = Arc::new(vec![7u32; 256]);
                lane.budget = 64 + (s as u32);
                lane.sampling.temperature = 0.5 + ((s % 16) as f32) * 0.05;
                let mut st = pending_prefill_ladder(0, 256);
                st.reports = vec![
                    report_rung("prefill1024", 0, 128, false, 1),
                    report_rung("terminal_prefill512", 128, 256, true, 2),
                ];
                st.next = 0;
                lane.prefill = Some(Box::new(st));
                lane
            })
            .collect();
        let mut serving = replay_serving(false, &[], false);
        seed_packed_prefill_serving(&mut serving);
        serving.prefill_shared_sampling = true;

        for &(n, iters) in &[
            (64usize, 4_000usize),
            (256usize, 1_000usize),
            (512usize, 400usize),
            (1_024usize, 150usize),
            (2_048usize, 60usize),
        ] {
            let indices: Vec<usize> = (0..n).map(|i| i % lanes.len()).collect();
            let mut chk = 0u64;
            let t0 = Instant::now();
            for _ in 0..iters {
                let g = cohort_settings_groups(black_box(&lanes), black_box(&indices));
                chk = chk.wrapping_add(g.iter().copied().sum::<u64>());
            }
            let distinct_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            // Predict next packed cohort on `min(n, 512)` lanes (per-rank C256..C2048).
            let pn = n.min(lanes.len());
            let cands: Vec<usize> = (0..pn).collect();
            let adv: Vec<usize> = (0..(pn / 2)).collect();
            let mut p_chk = 0u64;
            let t1 = Instant::now();
            for _ in 0..iters {
                if let Some(plan) = serving.predict_next_packed_cohort(
                    black_box(&lanes),
                    black_box(&cands),
                    black_box(&adv),
                ) {
                    p_chk = p_chk.wrapping_add(plan.lane_windows.len() as u64);
                }
            }
            let predict_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
            println!(
                "BENCH_PACKED_PREFILL_N{n} cohort_settings_us={distinct_us:.2} predict_next_us={predict_us:.2} chk=({chk},{p_chk})"
            );
        }
        // Also measure 32-group shared-settings mix on 512 lanes in place.
        for (i, lane) in lanes.iter_mut().enumerate() {
            lane.budget = 64 + (i as u32 % 32);
        }
        let idx512: Vec<usize> = (0..512).collect();
        let mut m_chk = 0u64;
        let tm = Instant::now();
        for _ in 0..400 {
            let g = cohort_settings_groups(black_box(&lanes), black_box(&idx512));
            m_chk = m_chk.wrapping_add(g.iter().copied().sum::<u64>());
        }
        let mixed_us = tm.elapsed().as_secs_f64() * 1e6 / 400.0;
        println!("BENCH_PACKED_PREFILL_MIXED32_N512 cohort_settings_us={mixed_us:.2} chk={m_chk}");
    }

    #[test]
    fn packed_prefill_randomized_differential_parity_oracle_and_tls_bitset_recycling() {
        fn oracle_settings_groups(joining: &[Live], lane_indices: &[usize]) -> Vec<u64> {
            let mut groups = Vec::with_capacity(lane_indices.len());
            for (pos, &lane_idx) in lane_indices.iter().enumerate() {
                let lane = &joining[lane_idx];
                let mut group = pos as u64;
                for (earlier_pos, &earlier_idx) in lane_indices[..pos].iter().enumerate() {
                    let other = &joining[earlier_idx];
                    if lane.sampling.same_distribution(&other.sampling)
                        && lane.budget == other.budget
                    {
                        group = earlier_pos as u64;
                        break;
                    }
                }
                groups.push(group);
            }
            groups
        }

        fn oracle_resolve_turns(
            joining: &[Live],
            prefill: &[crate::launch_plan::PrefillTurn],
        ) -> std::result::Result<Vec<(usize, usize)>, i64> {
            let mut counts: std::collections::HashMap<i64, usize> =
                std::collections::HashMap::new();
            let mut out = Vec::with_capacity(prefill.len());
            for turn in prefill {
                let Some(idx) = joining.iter().position(|lane| lane.slot == turn.slot) else {
                    return Err(turn.slot);
                };
                let c = counts.entry(turn.slot).or_insert(0);
                out.push((idx, *c));
                *c += 1;
            }
            Ok(out)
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

        let (_peer, conn) = pair();
        let float_pool: [f32; 9] = [
            0.0,
            -0.0,
            0.5,
            1.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            0.75,
            1.25,
        ];
        // Build 64 reusable Live lanes (well below ulimit -n 1024), then sample
        // randomized waves up to 256 indices across 24 seeds.
        let mut base_lanes: Vec<Live> = (0..64i64)
            .map(|s| {
                let mut lane = test_live(NetConn::new(conn.try_clone().unwrap()));
                lane.slot = s;
                lane.ids = Arc::new(vec![5u32; 256]);
                lane
            })
            .collect();

        for seed in 1u64..=24 {
            let mut rng = Lcg(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let cardinality = if seed % 2 == 0 { 32 } else { 10 };
            for lane in &mut base_lanes {
                let bucket = rng.usize(cardinality);
                lane.budget = 32 + (bucket as u32 % 8);
                lane.sampling.top_k = (bucket as i32 % 4) * 16;
                lane.sampling.temperature = float_pool[rng.usize(float_pool.len())];
                lane.sampling.top_p = float_pool[rng.usize(float_pool.len())];
                lane.sampling.min_p = float_pool[rng.usize(float_pool.len())];
                lane.sampling.repeat_penalty = float_pool[rng.usize(float_pool.len())];
                lane.sampling.presence_penalty = float_pool[rng.usize(float_pool.len())];
                lane.sampling.frequency_penalty = float_pool[rng.usize(float_pool.len())];
                // Inject duplicate slots in ~15% of lanes to exercise first-wins resolution.
                lane.slot = if rng.usize(7) == 0 {
                    rng.usize(16) as i64
                } else {
                    rng.usize(48) as i64
                };
            }

            // 1. Randomized `cohort_settings_groups` parity across 0..=24 and 25..=256.
            for &wave_len in &[0usize, 1, 7, 8, 9, 16, 24, 48, 128, 256] {
                let indices: Vec<usize> =
                    (0..wave_len).map(|_| rng.usize(base_lanes.len())).collect();
                let got = cohort_settings_groups(&base_lanes, &indices);
                let want = oracle_settings_groups(&base_lanes, &indices);
                assert_eq!(
                    got, want,
                    "cohort_settings_groups seed={seed} wave_len={wave_len}"
                );
            }

            // 2. Randomized `resolve_planned_prefill_turns` parity across linear (<=8 & <=16)
            //    and fast `SLOT_CURSOR_SCRATCH` (>8 || >16) paths: success, repeated turns per
            //    slot, duplicate joiner slots (first-wins), and mixed missing-slot errors.
            for &(join_len, turn_len, inject_missing) in &[
                (8usize, 6usize, false),
                (16, 8, false),
                (17, 6, false),
                (10, 12, false),
                (64, 48, false),
                (64, 128, false),
                (20, 12, true),
                (64, 32, true),
            ] {
                let joining = &base_lanes[..join_len];
                let mut turns = Vec::with_capacity(turn_len);
                for t in 0..turn_len {
                    let slot = if inject_missing && t == turn_len / 2 {
                        99_999
                    } else {
                        joining[rng.usize(join_len)].slot
                    };
                    turns.push(planned_turn(slot, 0, 128));
                }
                let got = resolve_planned_prefill_turns(joining, &turns);
                let want = oracle_resolve_turns(joining, &turns);
                match (got, want) {
                    (Ok(g), Ok(w)) => assert_eq!(
                        g, w,
                        "resolve_planned_prefill_turns seed={seed} join={join_len} turns={turn_len}"
                    ),
                    (Err(e), Err(missing_slot)) => assert!(
                        e.to_string().contains(&format!("slot {missing_slot}")),
                        "unexpected error for missing slot {missing_slot}: {e}"
                    ),
                    (g, w) => panic!(
                        "resolve_planned_prefill_turns Ok/Err mismatch seed={seed}: got={g:?} want={w:?}"
                    ),
                }
            }
        }

        // 3. End-to-end successful `Serving::run_planned_prefill_turns` on the fast slot-cursor
        //    branch (`joining.len() == 20 > 16`, `work.prefill.len() == 10 > 8`), including a
        //    duplicate joiner slot (verifying first-wins) and repeated turns for the same slot.
        let mut serving = replay_serving(false, &[], false);
        seed_packed_prefill_serving(&mut serving);
        let mut joining: Vec<Live> = (0..20usize)
            .map(|i| {
                let mut lane = test_live(NetConn::new(conn.try_clone().unwrap()));
                // Duplicate slot 3 at index 19: index 3 must win!
                lane.slot = if i == 19 { 3 } else { i as i64 };
                lane.ids = Arc::new(vec![9u32; 256]);
                let mut st = pending_prefill_ladder(0, 256);
                st.reports = vec![
                    report_rung("prefill1024", 0, 128, false, 1),
                    report_rung("terminal_prefill512", 128, 256, true, 2),
                ];
                st.next = 0;
                lane.prefill = Some(Box::new(st));
                lane
            })
            .collect();
        let ok_work = work_plan(
            vec![
                planned_turn(0, 0, 128),
                planned_turn(1, 0, 128),
                planned_turn(2, 0, 128),
                planned_turn(3, 0, 128),
                planned_turn(3, 128, 256), // second turn on same slot 3 (`ahead_offset == 1`)
                planned_turn(4, 0, 128),
                planned_turn(5, 0, 128),
                planned_turn(6, 0, 128),
                planned_turn(7, 0, 128),
                planned_turn(8, 0, 128),
            ],
            Vec::new(),
            false,
        )
        .work
        .unwrap();
        let mut advanced = Vec::new();
        serving
            .run_planned_prefill_turns(&mut joining, &ok_work, false, &mut advanced)
            .expect("20-lane fast slot-cursor wave must succeed cleanly");
        assert_eq!(
            joining[0].prefill.as_ref().unwrap().next,
            1,
            "single-turn joiner 0 must advance exactly 1 rung"
        );
        assert!(
            joining[3].prefill.is_none(),
            "first joiner for duplicate slot 3 must complete both planned rungs"
        );
        assert_eq!(
            joining[19].prefill.as_ref().unwrap().next,
            0,
            "second duplicate joiner for slot 3 must remain untouched (first-wins)"
        );

        // 4. `with_advancing_bitset`: verify parity across linear, inline (`<= 4,096`), and
        //    TLS-recycled (`> 4,096`) paths AND prove non-vacuously that TLS `Vec<u64>` grows
        //    on a spike above `ADVANCING_BITSET_RETAIN_WORDS * 2`, shrinks back into bounded
        //    retention, and recycles without reallocating across steady-state waves (`<= 262,144`).
        ADVANCING_BITSET_SCRATCH.with(|cell| {
            *cell.borrow_mut() = Vec::new();
        });
        for &(joining_len, cand_len) in &[
            (64usize, 6usize),
            (64, 32),
            (4_096, 64),
            (4_097, 64),
            (8_500, 64),
            (600_000, 64), // 9,375 words > ADVANCING_BITSET_RETAIN_WORDS * 2 -> must shrink after
        ] {
            let adv: Vec<usize> = (0..16)
                .map(|k| (k * 257).min(joining_len.saturating_sub(1)))
                .collect();
            with_advancing_bitset(joining_len, cand_len, &adv, |bits_opt| {
                let expect_bitset = cand_len > 8 && adv.len() > 8;
                assert_eq!(bits_opt.is_some(), expect_bitset);
                if let Some(bits) = bits_opt {
                    assert_eq!(bits.len(), joining_len.div_ceil(64));
                    for probe in [0usize, 1, 257, 514, 4_095, 4_096, joining_len - 1] {
                        if probe < joining_len {
                            let got = (bits[probe >> 6] & (1u64 << (probe & 63))) != 0;
                            let want = adv.contains(&probe);
                            assert_eq!(got, want, "joining_len={joining_len} probe={probe}");
                        }
                    }
                }
            });
        }
        let spike_words = 600_000usize.div_ceil(64); // 9,375 > 8,192
        let cap_after_spike = ADVANCING_BITSET_SCRATCH.with(|cell| cell.borrow().capacity());
        assert!(
            cap_after_spike > 0
                && cap_after_spike < spike_words
                && cap_after_spike <= ADVANCING_BITSET_RETAIN_WORDS * 2,
            "ADVANCING_BITSET_SCRATCH must grow then shrink into bounded retention: \
             spike_words={spike_words}, cap_after_spike={cap_after_spike}, retain={}",
            ADVANCING_BITSET_RETAIN_WORDS
        );
        // Steady-state wave within the 262,144-lane cap (`200,000` lanes = 3,125 words)
        // recycles the retained TLS buffer with unchanged capacity.
        let steady_adv: Vec<usize> = (0..16).map(|k| k * 257).collect();
        with_advancing_bitset(200_000, 64, &steady_adv, |bits_opt| {
            assert_eq!(bits_opt.expect("bitset").len(), 200_000usize.div_ceil(64));
        });
        let cap_after_steady = ADVANCING_BITSET_SCRATCH.with(|cell| cell.borrow().capacity());
        assert_eq!(
            cap_after_steady, cap_after_spike,
            "steady-state <=262,144-lane wave must recycle retained TLS capacity without reallocating"
        );
        // A second 600,000-lane spike shrinks cleanly back to the same retained capacity.
        with_advancing_bitset(600_000, 64, &steady_adv, |bits_opt| {
            assert_eq!(bits_opt.expect("bitset").len(), spike_words);
        });
        let cap_after_second_spike = ADVANCING_BITSET_SCRATCH.with(|cell| cell.borrow().capacity());
        assert_eq!(
            cap_after_second_spike, cap_after_spike,
            "repeated spike must return to the same bounded retained capacity"
        );
    }

    #[test]
    fn w11f_drained_slot_resolution_lookahead_key_and_ladder_bump_match_legacy_oracle() {
        // 1) `resolve_drained_prefill_lane_indices` parity across small (<=8 & <=16),
        //    wide (>16), duplicate joiner slots (first-wins), duplicate turns, missing slot,
        //    and empty-rung error precedence.
        fn legacy_resolve_drained(
            joining: &[Live],
            prefill: &[crate::launch_plan::PrefillTurn],
        ) -> Result<Vec<usize>> {
            let mut lane_indices = Vec::with_capacity(prefill.len());
            for turn in prefill {
                let Some(index) = joining.iter().position(|lane| lane.slot == turn.slot) else {
                    anyhow::bail!(
                        "launch plan: drained prefill names slot {} but this rank does not stage it",
                        turn.slot
                    );
                };
                if joining[index].prefill.is_none() && joining[index].mtp_prefill.is_none() {
                    anyhow::bail!(
                        "launch plan: drained prefill names slot {} but this rank has no rung left",
                        turn.slot
                    );
                }
                if !lane_indices.contains(&index) {
                    lane_indices.push(index);
                }
            }
            Ok(lane_indices)
        }

        let mk_turn = |slot: i64| crate::launch_plan::PrefillTurn {
            slot,
            start: 0,
            end: 512,
            tokens: 512,
            cost_us: 100,
            class: crate::launch_plan::LaneClass::Cold,
        };
        for (n_join, n_turns) in [(4usize, 4usize), (16, 8), (17, 17), (128, 192)] {
            let mut joining: Vec<Live> = (0..n_join as i64).map(|s| mtp_joiner(s, false)).collect();
            if n_join >= 20 {
                // Duplicate slot 3 at the end to verify first-wins index parity.
                joining[n_join - 1].slot = 3;
            }
            let turns: Vec<_> = (0..n_turns)
                .map(|i| mk_turn((i % (n_join - 1).max(1)) as i64))
                .collect();
            let got = resolve_drained_prefill_lane_indices(&joining, &turns).unwrap();
            let want = legacy_resolve_drained(&joining, &turns).unwrap();
            assert_eq!(got, want, "n_join={n_join} n_turns={n_turns}");

            // Missing slot error parity.
            let mut bad_missing = turns.clone();
            bad_missing.push(mk_turn(999_999));
            let got_err = resolve_drained_prefill_lane_indices(&joining, &bad_missing)
                .unwrap_err()
                .to_string();
            let want_err = legacy_resolve_drained(&joining, &bad_missing)
                .unwrap_err()
                .to_string();
            assert_eq!(got_err, want_err);

            // Empty-rung error parity.
            let mut no_rung = joining;
            no_rung[0].mtp_prefill = None;
            no_rung[0].prefill = None;
            let got_nr = resolve_drained_prefill_lane_indices(&no_rung, &turns)
                .unwrap_err()
                .to_string();
            let want_nr = legacy_resolve_drained(&no_rung, &turns)
                .unwrap_err()
                .to_string();
            assert_eq!(got_nr, want_nr);
        }

        // 2) `build_packed_lookahead_key_if_needed` matches `all_lanes_already_gathered` +
        //    `build_packed_lookahead_key` bit-for-bit across empty, non-gathered, and partial cases.
        let joining: Vec<Live> = (0..4i64).map(|s| mtp_joiner(s, false)).collect();
        let windows = vec![(0, 0, 512), (1, 0, 512), (2, 512, 1024), (3, 0, 512)];
        assert!(!all_lanes_already_gathered(&joining, &windows));
        assert_eq!(
            build_packed_lookahead_key_if_needed(&joining, &windows),
            Some(build_packed_lookahead_key(&joining, &windows))
        );
        assert_eq!(
            build_packed_lookahead_key_if_needed(&joining, &[]),
            Some(PackedLookaheadKey { lanes: Vec::new() })
        );

        // 3) `bump_trailing_ladder_sequences` parity on > 512 trailing rungs (heap bitset path)
        //    with interleaved launches and multiple disconnected changed runs.
        let n_rungs = 560usize;
        let mk_test_reports = || -> Vec<_> {
            (0..n_rungs)
                .map(|i| {
                    let seq = if i % 7 == 0 {
                        (i as i64) * 100 + 5000
                    } else {
                        i as i64
                    };
                    report_rung("prefill1024", 0, 1024, false, seq)
                })
                .collect()
        };
        let mut reports = mk_test_reports();
        let mut writes = Vec::with_capacity(n_rungs * 4);
        for i in (0..n_rungs).rev() {
            for buf in [
                "token_ids",
                "positions",
                "submission_sequence",
                "frame_index",
            ] {
                let len = if buf == "frame_index" { 4 } else { 8 };
                writes.push(ember_core::FrameWrite {
                    launch: i,
                    buffer: buf.to_string(),
                    offset: 0,
                    alloc: None,
                    data: Some(vec![0xAAu8; len]),
                    len,
                    addr: 0,
                    synchronous: false,
                    stream: None,
                });
            }
        }
        let mut frame = ember_core::Frame {
            writes,
            launches: n_rungs,
            ..Default::default()
        };
        let mut want_reports = mk_test_reports();
        let mut want_frame = frame.clone();
        bump_trailing_ladder_sequences(&mut frame, &mut reports, 3, 20, 4);

        // Reference multi-run implementation.
        let mut idx = 3usize;
        let mut next_seq = 20i64;
        while idx < want_reports.len() {
            if want_reports[idx].sequence >= next_seq {
                next_seq = want_reports[idx].sequence.saturating_add(1);
                idx += 1;
                continue;
            }
            let first = idx;
            while idx < want_reports.len() && want_reports[idx].sequence < next_seq {
                want_reports[idx].sequence = next_seq;
                want_reports[idx].frame = next_seq.rem_euclid(4) as usize;
                next_seq = next_seq.saturating_add(1);
                idx += 1;
            }
            let changed = &want_reports[first..idx];
            for w in &mut want_frame.writes {
                if let Some(r) = changed.get(w.launch.wrapping_sub(first)) {
                    patch_ladder_write(w, r.sequence, r.frame);
                }
            }
        }
        assert_eq!(reports.len(), want_reports.len());
        for (a, b) in reports.iter().zip(&want_reports) {
            assert_eq!((a.sequence, a.frame), (b.sequence, b.frame));
        }
        for (a, b) in frame.writes.iter().zip(&want_frame.writes) {
            assert_eq!(
                a.data, b.data,
                "write mismatch launch={} buf={}",
                a.launch, a.buffer
            );
        }
    }

    #[test]
    #[ignore = "CPU A/B microbenchmark for Wave-11 W11-F packed_prefill optimizations"]
    fn bench_w11f_packed_prefill_scaling() {
        use std::hint::black_box;

        // 1) C1024 `resolve_drained_prefill_lane_indices` vs legacy double O(N^2).
        let n = 1_024usize;
        let joining: Vec<Live> = (0..n as i64).map(|s| mtp_joiner(s, false)).collect();
        let turns: Vec<crate::launch_plan::PrefillTurn> = (0..n as i64)
            .rev()
            .map(|slot| crate::launch_plan::PrefillTurn {
                slot,
                start: 0,
                end: 1024,
                tokens: 1024,
                cost_us: 100,
                class: crate::launch_plan::LaneClass::Cold,
            })
            .collect();
        fn legacy_drained(
            joining: &[Live],
            prefill: &[crate::launch_plan::PrefillTurn],
        ) -> Vec<usize> {
            let mut out = Vec::with_capacity(prefill.len());
            for turn in prefill {
                let idx = joining.iter().position(|l| l.slot == turn.slot).unwrap();
                if !out.contains(&idx) {
                    out.push(idx);
                }
            }
            out
        }
        let drain_iters = 200u32;
        let mut drain_new_ns = 0.0f64;
        let mut drain_old_ns = 0.0f64;
        for _ in 0..drain_iters {
            let t0 = std::time::Instant::now();
            let got = resolve_drained_prefill_lane_indices(black_box(&joining), black_box(&turns))
                .unwrap();
            black_box(got.len());
            drain_new_ns += t0.elapsed().as_secs_f64() * 1e9;

            let t1 = std::time::Instant::now();
            let want = legacy_drained(black_box(&joining), black_box(&turns));
            black_box(want.len());
            drain_old_ns += t1.elapsed().as_secs_f64() * 1e9;
        }
        let drain_new_us = drain_new_ns / (1e3 * f64::from(drain_iters));
        let drain_old_us = drain_old_ns / (1e3 * f64::from(drain_iters));

        // 2) `bump_trailing_ladder_sequences` on a 32-rung x 24-write/rung ladder (768 writes)
        //    with 4 disconnected bumped runs (1 pass + len prefilter vs 4 passes).
        let n_rungs = 32usize;
        let base_seqs: Vec<i64> = (0..n_rungs)
            .map(|i| {
                if i % 8 == 4 {
                    (i as i64) * 50 + 200
                } else {
                    i as i64
                }
            })
            .collect();
        let mut rep_new: Vec<_> = base_seqs
            .iter()
            .map(|&seq| report_rung("prefill1024", 0, 1024, false, seq))
            .collect();
        let mut rep_old: Vec<_> = base_seqs
            .iter()
            .map(|&seq| report_rung("prefill1024", 0, 1024, false, seq))
            .collect();
        let mut base_writes = Vec::with_capacity(n_rungs * 24);
        let bufs = [
            "token_ids",
            "positions",
            "page_tables",
            "sampling_grammar_mask",
            "query_lengths",
            "consumed_tokens",
            "request_state_rows",
            "row_slot_ids",
            "row_generations",
            "live_rows",
            "sample_enabled",
            "sampling_parameters",
            "sampling_seed",
            "sampling_top_k",
            "eos_token_ids",
            "eos_count",
            "max_new_tokens",
            "pending_token_ids",
            "image_feature_index",
            "image_left_context",
            "image_right_context",
            "grammar_enabled",
            "submission_sequence",
            "frame_index",
        ];
        for r in 0..n_rungs {
            for &buf in &bufs {
                let len = if buf == "frame_index" { 4 } else { 8 };
                base_writes.push(ember_core::FrameWrite {
                    launch: r,
                    buffer: buf.to_string(),
                    offset: 0,
                    alloc: None,
                    data: Some(vec![0u8; len]),
                    len,
                    addr: 0,
                    synchronous: false,
                    stream: None,
                });
            }
        }
        let mut frame_new = ember_core::Frame {
            writes: base_writes.clone(),
            launches: n_rungs,
            ..Default::default()
        };
        let mut frame_old = ember_core::Frame {
            writes: base_writes,
            launches: n_rungs,
            ..Default::default()
        };
        let bump_iters = 20_000u32;
        let mut bump_new_ns = 0.0f64;
        let mut bump_old_ns = 0.0f64;
        for _ in 0..bump_iters {
            for (r, &seq) in rep_new.iter_mut().zip(&base_seqs) {
                r.sequence = seq;
                r.frame = seq.rem_euclid(4) as usize;
            }
            let t0 = std::time::Instant::now();
            bump_trailing_ladder_sequences(&mut frame_new, &mut rep_new, 1, 50, 4);
            black_box(rep_new.len());
            bump_new_ns += t0.elapsed().as_secs_f64() * 1e9;

            for (r, &seq) in rep_old.iter_mut().zip(&base_seqs) {
                r.sequence = seq;
                r.frame = seq.rem_euclid(4) as usize;
            }
            let t1 = std::time::Instant::now();
            let mut idx = 1usize;
            let mut next_seq = 50i64;
            while idx < rep_old.len() {
                if rep_old[idx].sequence >= next_seq {
                    next_seq = rep_old[idx].sequence.saturating_add(1);
                    idx += 1;
                    continue;
                }
                let first = idx;
                while idx < rep_old.len() && rep_old[idx].sequence < next_seq {
                    rep_old[idx].sequence = next_seq;
                    rep_old[idx].frame = next_seq.rem_euclid(4) as usize;
                    next_seq = next_seq.saturating_add(1);
                    idx += 1;
                }
                let changed = &rep_old[first..idx];
                for w in &mut frame_old.writes {
                    if let Some(r) = changed.get(w.launch.wrapping_sub(first)) {
                        patch_ladder_write(w, r.sequence, r.frame);
                    }
                }
            }
            black_box(rep_old.len());
            bump_old_ns += t1.elapsed().as_secs_f64() * 1e9;
        }
        let bump_new_us = bump_new_ns / (1e3 * f64::from(bump_iters));
        let bump_old_us = bump_old_ns / (1e3 * f64::from(bump_iters));

        // 3) Next-cohort lookahead key check (C64 x 4,096 tokens = 262,144 tokens):
        //    fused `build_packed_lookahead_key_if_needed` (1x hash) vs legacy eager key +
        //    `all_lanes_already_gathered` (2x hash).
        let mut long_joining: Vec<Live> = (0..64i64)
            .map(|s| {
                let mut l = mtp_joiner(s, false);
                l.ids =
                    std::sync::Arc::new((0..4_096u32).map(|i| (i ^ (s as u32 * 31)) + 7).collect());
                l
            })
            .collect();
        let win64: Vec<(usize, usize, usize)> = (0..64).map(|i| (i, 0, 4_096)).collect();
        // Also ensure non-Engram prediction path (`predict_next_packed_cohort`) does 0 hashes.
        let _ = &mut long_joining;
        let fp_iters = 400u32;
        let mut fp_new_ns = 0.0f64;
        let mut fp_old_ns = 0.0f64;
        for _ in 0..fp_iters {
            let t0 = std::time::Instant::now();
            let k =
                build_packed_lookahead_key_if_needed(black_box(&long_joining), black_box(&win64));
            black_box(k.as_ref().map(|k| k.lanes.len()));
            fp_new_ns += t0.elapsed().as_secs_f64() * 1e9;

            let t1 = std::time::Instant::now();
            // Legacy: built `next.key` eagerly, then called `all_lanes_already_gathered`
            // which hashed lane 0 even when `prearmed == None` (or all 64 lanes when gathered).
            let k_old = build_packed_lookahead_key(black_box(&long_joining), black_box(&win64));
            let gathered_old = win64.iter().all(|&(idx, start, end)| {
                let fp = engram_window_fingerprint(&long_joining[idx].ids, start, end);
                black_box(fp);
                true
            });
            black_box((k_old.lanes.len(), gathered_old));
            fp_old_ns += t1.elapsed().as_secs_f64() * 1e9;
        }
        let fp_new_us = fp_new_ns / (1e3 * f64::from(fp_iters));
        let fp_old_us = fp_old_ns / (1e3 * f64::from(fp_iters));

        eprintln!(
            "BENCH_W11F drained_c1024={drain_old_us:.1}->{drain_new_us:.1}us ({:.2}x) | ladder_bump_768w={bump_old_us:.2}->{bump_new_us:.2}us ({:.2}x) | lookahead_fp_262ktok={fp_old_us:.1}->{fp_new_us:.1}us ({:.2}x)",
            drain_old_us / drain_new_us,
            bump_old_us / bump_new_us,
            fp_old_us / fp_new_us,
        );
    }
}
