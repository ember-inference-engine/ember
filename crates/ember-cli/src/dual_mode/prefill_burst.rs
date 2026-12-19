//! Heavy distinct cold-prefill burst detection for Dual-Mode (`Narrow TP4` <->
//! `Wide DP4-EP4`, `Refs #2334`).
//!
//! When `C <= narrow_max_batch` (e.g. `C4..C16`) **distinct** cold prompts
//! arrive across multiple DP ranks, staying in `Narrow` mode serializes all
//! prompts through a single `narrow-prefill{chunk}` budget (`4,096` tokens
//! total across all `W` GPUs with TP4 All-Reduce per layer). Widening
//! zero-copy (`WidenImmediate`, `0 B, 0 ms`) to `Wide` DP4-EP4 runs `W`
//! independent prefill chunks in parallel (`4 × 4,096 = 16,384` tok/step with
//! zero attention All-Reduce), then returns cleanly to `Narrow` once the cold
//! prefill burst drains into decode.
//!
//! Conversely, four regimes **must stay Narrow**:
//! 1. Single-owner / `C1` cold prompts of any length (`parallelizable == 0`).
//! 2. Identical-prompt cold stampedes (deduplicated by `uncached_tail_hash` ->
//!    `unique < 2` -> `parallelizable == 0`).
//! 3. Warm / returning multi-turn delta bursts whose post-prefix uncached work
//!    stays below `NARROW_PREFILL_ESCALATION_CHUNKS_PER_RANK * W * chunk`.
//! 4. Small cold bursts whose savings would not amortize the `Wide -> Narrow`
//!    return dwell and mirror transfer.

use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use super::live::{
    narrow_step_fingerprint_from_slots, DualModeLaneReport, DualModeStepDecision, NarrowGraphMenu,
    NarrowPackedPrefillLane, NextNarrowPackedEngram,
};
use xxhash_rust::xxh3::Xxh3;

/// Parallelizable uncached chunks per rank required before escalating a
/// multi-owner distinct cold-prefill burst out of `Narrow` into `Wide` DP4-EP4.
///
/// For `W = 4, prefill_chunk = 4,096`, the threshold is
/// `2 * 4 * 4,096 = 32,768` parallelizable tokens (8 saved Narrow 4K chunks):
/// - Keeps warm C16 multi-turn deltas (`16 × 1.5k..2k` -> `18k..24k`) and small
///   `C4 × 4k..8k` bursts (`12k..24k`) in `Narrow` with zero mode churn.
/// - Escalates `C4 × 12k..16k` (`36k..48k`), `C8 × 8k..16k` (`48k..96k`), and
///   `C16 × 8k` (`96k`, R2 concurrent-cold scorecard) before wasting Narrow
///   mirror pages or serial Narrow prefill steps.
pub(crate) const NARROW_PREFILL_ESCALATION_CHUNKS_PER_RANK: usize = 2;

/// Minimum non-terminal Narrow prefill chunk size capped at a single step per
/// decode round when active Narrow decoders are waiting (`Refs #2516 c141094`).
pub(crate) const NARROW_HEAVY_PREFILL_MIN_TOKENS: usize = 4_096;

/// Compute the Narrow prefill streak charge for a candidate Narrow prefill step,
/// or `None` when active decoders require yielding before launching another
/// heavy (`>= NARROW_HEAVY_PREFILL_MIN_TOKENS`) non-terminal chunk.
#[inline]
#[must_use]
pub(crate) fn narrow_prefill_streak_charge(
    limit_heavy: bool,
    is_terminal: bool,
    tokens: usize,
    chain_len: usize,
    streak: usize,
    max_streak: usize,
) -> Option<usize> {
    let heavy_non_terminal = !is_terminal && tokens >= NARROW_HEAVY_PREFILL_MIN_TOKENS;
    if limit_heavy && heavy_non_terminal && streak >= 1 {
        return None;
    }
    Some(if limit_heavy && heavy_non_terminal && chain_len == 0 {
        max_streak
    } else {
        chain_len.saturating_add(1)
    })
}

/// Maximum uncached tail tokens hashed exhaustively before switching to the
/// `O(1)` bounded head + strided-body + middle + tail `Xxh3` sample.
const EXACT_HASH_MAX_TOKENS: usize = 16_384;

/// Number of tokens in each boundary window (`head`, `middle`, `tail`) when
/// sampling prompts longer than [`EXACT_HASH_MAX_TOKENS`].
const SAMPLE_WINDOW_TOKENS: usize = 4_096;

/// Number of evenly-spaced interior stride windows hashed for prompts longer
/// than [`EXACT_HASH_MAX_TOKENS`].
const SAMPLE_STRIDE_WINDOWS: usize = 128;

/// Tokens per interior stride window (`128 * 32 = 4,096` tokens, keeping total
/// sampled input capped at `16,384` tokens = `64 KiB` even for 1M prompts).
const SAMPLE_STRIDE_TOKENS: usize = 32;

/// Inline stack capacity for unique-prefix deduplication in Narrow cohorts.
const INLINE_UNIQUE_ITEMS: usize = 64;

/// Inline stack capacity for per-owner token accumulation.
const INLINE_WORLD_SIZE: usize = 16;

/// Remaining uncached prefill work for one rank-owned lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OwnedPrefillWork {
    /// Content fingerprint of this lane's uncached prompt tail starting at the
    /// first uncached token, so identical cold stampedes deduplicate while
    /// distinct prompts sharing a system preamble remain distinct.
    pub(crate) uncached_tail_hash: u64,
    /// Remaining uncached prompt tokens yet to be prefilled on this lane.
    pub(crate) uncached_tokens: usize,
}

#[derive(Default)]
struct PrehashedU64Hasher(u64);

impl Hasher for PrehashedU64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        let mut z = self.0.wrapping_add(i).wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.0 = z ^ (z >> 31);
    }
}

type FastPrefixWorkMap = HashMap<u64, (usize, usize), BuildHasherDefault<PrehashedU64Hasher>>;

#[inline]
fn update_tokens_le(hasher: &mut Xxh3, tokens: &[u32]) {
    let mut buf = [0u8; 256];
    for chunk in tokens.chunks(buf.len() / 4) {
        let mut off = 0usize;
        for &tok in chunk {
            buf[off..off + 4].copy_from_slice(&tok.to_le_bytes());
            off += 4;
        }
        hasher.update(&buf[..off]);
    }
}

/// Compute a fast, deterministic, zero-`unsafe` content fingerprint over the
/// uncached tail `prompt_tokens[start..]` in strictly bounded `O(1)` time
/// (`<= 64 KiB` hashed even for 1M-token prompts).
///
/// Prompts up to `16,384` uncached tokens are hashed exhaustively. Longer
/// prompts hash `(start, remaining)`, the first `4,096` uncached tokens, `128`
/// evenly-spaced `32`-token interior windows, the middle `4,096` tokens, and
/// the final `4,096` tokens — preserving exact deduplication for identical
/// cold stampedes while separating distinct prompts that share a common system
/// preamble.
#[must_use]
pub(crate) fn hash_uncached_tail(prompt_tokens: &[u32], start: usize) -> u64 {
    let tail = prompt_tokens.get(start..).unwrap_or(&[]);
    let remaining = tail.len();
    let mut hasher = Xxh3::new();
    hasher.update(&(start as u64).to_le_bytes());
    hasher.update(&(remaining as u64).to_le_bytes());
    if remaining <= EXACT_HASH_MAX_TOKENS {
        update_tokens_le(&mut hasher, tail);
    } else {
        update_tokens_le(&mut hasher, &tail[..SAMPLE_WINDOW_TOKENS]);
        let mid_start = remaining / 2 - SAMPLE_WINDOW_TOKENS / 2;
        update_tokens_le(
            &mut hasher,
            &tail[mid_start..mid_start + SAMPLE_WINDOW_TOKENS],
        );
        update_tokens_le(&mut hasher, &tail[remaining - SAMPLE_WINDOW_TOKENS..]);
        let interior = remaining.saturating_sub(SAMPLE_STRIDE_TOKENS);
        if interior > 0 {
            for i in 0..SAMPLE_STRIDE_WINDOWS {
                let offset = (i.saturating_mul(interior)) / SAMPLE_STRIDE_WINDOWS;
                let end = offset.saturating_add(SAMPLE_STRIDE_TOKENS).min(remaining);
                update_tokens_le(&mut hasher, &tail[offset..end]);
            }
        }
    }
    hasher.digest()
}

/// Parallelizable distinct uncached prefill threshold for `world_size` ranks
/// and `prefill_chunk` tokens per chunk.
#[inline]
#[must_use]
pub(crate) fn narrow_prefill_escalation_threshold(
    world_size: usize,
    prefill_chunk: usize,
) -> usize {
    world_size
        .saturating_mul(prefill_chunk)
        .saturating_mul(NARROW_PREFILL_ESCALATION_CHUNKS_PER_RANK)
}

/// Return `true` when multi-owner distinct uncached prefill work exceeds the
/// escalation threshold and should execute in parallel on `Wide` DP4-EP4
/// instead of serializing through `Narrow` TP4.
///
/// Each item in `items` is `(owner_rank, OwnedPrefillWork)`. Identical
/// `uncached_tail_hash` entries deduplicate to the single item with the
/// largest `uncached_tokens` (tie-broken by lowest `owner_rank`), ensuring
/// identical cold stampedes never falsely escalate.
#[must_use]
pub(crate) fn should_escalate_narrow_prefill_burst(
    world_size: usize,
    prefill_chunk: usize,
    items: &[(usize, OwnedPrefillWork)],
) -> bool {
    if world_size < 2 || prefill_chunk == 0 || items.len() < 2 {
        return false;
    }
    let threshold = narrow_prefill_escalation_threshold(world_size, prefill_chunk);
    if threshold == 0 {
        return false;
    }

    let mut owner_stack = [0usize; INLINE_WORLD_SIZE];
    let mut owner_heap = Vec::new();
    let per_owner: &mut [usize] = if world_size <= owner_stack.len() {
        &mut owner_stack[..world_size]
    } else {
        owner_heap.resize(world_size, 0);
        owner_heap.as_mut_slice()
    };

    if items.len() <= INLINE_UNIQUE_ITEMS {
        let mut unique = [(0u64, 0usize, 0usize); INLINE_UNIQUE_ITEMS];
        let mut unique_len = 0usize;
        for &(owner_rank, work) in items {
            if owner_rank >= world_size || work.uncached_tokens == 0 {
                continue;
            }
            if let Some(existing) = unique[..unique_len]
                .iter_mut()
                .find(|(hash, _, _)| *hash == work.uncached_tail_hash)
            {
                if work.uncached_tokens > existing.2
                    || (work.uncached_tokens == existing.2 && owner_rank < existing.1)
                {
                    existing.1 = owner_rank;
                    existing.2 = work.uncached_tokens;
                }
            } else {
                unique[unique_len] = (work.uncached_tail_hash, owner_rank, work.uncached_tokens);
                unique_len += 1;
            }
        }
        if unique_len < 2 {
            return false;
        }
        for &(_, owner_rank, tokens) in &unique[..unique_len] {
            per_owner[owner_rank] = per_owner[owner_rank].saturating_add(tokens);
        }
    } else {
        let mut seen: FastPrefixWorkMap =
            HashMap::with_capacity_and_hasher(items.len(), BuildHasherDefault::default());
        for &(owner_rank, work) in items {
            if owner_rank >= world_size || work.uncached_tokens == 0 {
                continue;
            }
            match seen.entry(work.uncached_tail_hash) {
                Entry::Occupied(mut e) => {
                    let existing = e.get_mut();
                    if work.uncached_tokens > existing.1
                        || (work.uncached_tokens == existing.1 && owner_rank < existing.0)
                    {
                        *existing = (owner_rank, work.uncached_tokens);
                    }
                }
                Entry::Vacant(e) => {
                    e.insert((owner_rank, work.uncached_tokens));
                }
            }
        }
        if seen.len() < 2 {
            return false;
        }
        for &(owner_rank, tokens) in seen.values() {
            per_owner[owner_rank] = per_owner[owner_rank].saturating_add(tokens);
        }
    }

    let mut total = 0usize;
    let mut max_owner = 0usize;
    for &tokens in per_owner.iter() {
        total = total.saturating_add(tokens);
        if tokens > max_owner {
            max_owner = tokens;
        }
    }
    total.saturating_sub(max_owner) >= threshold
}

/// Packable Narrow prefill lane descriptor shared across `decide_step` cohort
/// selection, next-wave lookahead prediction, and `NarrowJoin` single-slot
/// cohort prearming.
pub(crate) struct NarrowPackedCandidate<'a> {
    pub(crate) lane_id: u64,
    pub(crate) owner_rank: usize,
    pub(crate) narrow_slot: usize,
    pub(crate) prompt_start: usize,
    pub(crate) prompt_end: usize,
    pub(crate) sample: bool,
    pub(crate) is_mtp: bool,
    pub(crate) sampling: Option<&'a ember_core::stage::Sampling>,
    pub(crate) budget: u32,
}

/// Best multi-lane `narrow-packed_prefill*` / `narrow-terminal_packed_prefill*`
/// cohort selected from a deterministically ordered candidate list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SelectedNarrowPackedCohort {
    pub(crate) graph: String,
    pub(crate) sample: bool,
    pub(crate) is_mtp: bool,
    pub(crate) lanes: Vec<NarrowPackedPrefillLane>,
    pub(crate) total_tokens: usize,
}

/// Core multi-lane Narrow packed prefill cohort selector shared by
/// [`select_narrow_packed_prefill`], [`predict_next_narrow_packed_engram`], and
/// `NarrowJoin` single-slot cohort Engram prearming.
///
/// `candidates` must be pre-sorted deterministically by `(narrow_slot, lane_id)`.
pub(crate) fn select_narrow_packed_cohort(
    menu: &NarrowGraphMenu,
    candidates: &[NarrowPackedCandidate<'_>],
) -> Option<SelectedNarrowPackedCohort> {
    if menu.prefill_batches.is_empty() || candidates.len() < 2 {
        return None;
    }
    let mut items: Vec<crate::prefill_batch::CohortTurnItem> = Vec::with_capacity(candidates.len());
    let mut sample_count = 0usize;
    for cand in candidates {
        let tokens = cand.prompt_end.saturating_sub(cand.prompt_start);
        if tokens == 0 {
            continue;
        }
        if cand.sample {
            sample_count += 1;
        }
        items.push(crate::prefill_batch::CohortTurnItem {
            slot: cand.narrow_slot as i64,
            tokens,
            sample: cand.sample,
            is_mtp: cand.is_mtp,
            eligible: true,
            settings_group: 0,
        });
    }
    if items.len() < 2 {
        return None;
    }
    // Keep only non-empty candidates aligned 1:1 with `items`.
    let non_empty: Vec<&NarrowPackedCandidate<'_>> = candidates
        .iter()
        .filter(|c| c.prompt_end > c.prompt_start)
        .collect();
    let enforce_shared = menu.prefill_shared_sampling && sample_count >= 2;
    if enforce_shared {
        let mut reps: Vec<(usize, &ember_core::stage::Sampling, u32)> = Vec::new();
        for (pos, cand) in non_empty.iter().enumerate() {
            let mut group = pos as u64;
            if let Some(sampling) = cand.sampling {
                let mut found = false;
                for &(rep_pos, rep_sampling, rep_budget) in &reps {
                    if cand.budget == rep_budget && sampling.same_distribution(rep_sampling) {
                        group = rep_pos as u64;
                        found = true;
                        break;
                    }
                }
                if !found {
                    reps.push((pos, sampling, cand.budget));
                }
            }
            items[pos].settings_group = group;
        }
    }
    let mode = if menu.prefill_batch_require {
        crate::prefill_batch::PrefillBatch::Require
    } else {
        crate::prefill_batch::PrefillBatch::Auto
    };
    let best =
        crate::prefill_batch::plan_cohort_wave(mode, &menu.prefill_batches, &items, enforce_shared)
            .into_iter()
            .filter_map(|step| match step {
                crate::prefill_batch::CohortStep::Packed {
                    graph,
                    batch_capacity,
                    token_capacity,
                    turn_indices,
                    sample,
                    is_mtp,
                } if turn_indices.len() >= 2 => {
                    let total_tokens: usize = turn_indices.iter().map(|&ti| items[ti].tokens).sum();
                    Some((
                        graph,
                        batch_capacity,
                        token_capacity,
                        turn_indices,
                        sample,
                        is_mtp,
                        total_tokens,
                    ))
                }
                _ => None,
            })
            .max_by(|a, b| {
                (
                    a.4,
                    a.6,
                    a.3.len(),
                    std::cmp::Reverse(a.2),
                    std::cmp::Reverse(a.1),
                    std::cmp::Reverse(a.0.as_str()),
                )
                    .cmp(&(
                        b.4,
                        b.6,
                        b.3.len(),
                        std::cmp::Reverse(b.2),
                        std::cmp::Reverse(b.1),
                        std::cmp::Reverse(b.0.as_str()),
                    ))
            })?;

    let (graph, _, _, turn_indices, sample, is_mtp, total_tokens) = best;
    let lanes: Vec<NarrowPackedPrefillLane> = turn_indices
        .into_iter()
        .map(|ti| {
            let cand = non_empty[ti];
            NarrowPackedPrefillLane {
                lane_id: cand.lane_id,
                owner_rank: cand.owner_rank,
                narrow_slot: cand.narrow_slot,
                prompt_start: cand.prompt_start,
                prompt_end: cand.prompt_end,
            }
        })
        .collect();
    Some(SelectedNarrowPackedCohort {
        graph,
        sample,
        is_mtp,
        lanes,
        total_tokens,
    })
}

/// Predict the immediately following Narrow prefill step (wave `k + 1`) across
/// all remaining waiting lanes plus multi-chunk continuations (`chain_tail[0]`)
/// of non-terminal lanes in wave `k`, matching `decide_step`'s priority rules
/// (`terminal_packed` > `terminal_single` > `non_terminal_packed` >
/// `non_terminal_single`).
fn predict_next_narrow_packed_engram(
    menu: &NarrowGraphMenu,
    all_lanes: &[&DualModeLaneReport],
    current_lanes: &[NarrowPackedPrefillLane],
    current_sample: bool,
) -> Option<NextNarrowPackedEngram> {
    struct RemainingRung<'a> {
        lane_id: u64,
        owner_rank: usize,
        narrow_slot: usize,
        graph: &'a str,
        prompt_start: usize,
        prompt_end: usize,
        sample: bool,
        is_mtp: bool,
        packable: bool,
        sampling: Option<&'a ember_core::stage::Sampling>,
        budget: u32,
    }

    let mut remaining: Vec<RemainingRung<'_>> = Vec::with_capacity(all_lanes.len());
    for &lane in all_lanes {
        let Some(narrow_slot) = lane.narrow_slot else {
            continue;
        };
        if !lane.is_prefill {
            continue;
        }
        let Some(ref rung) = lane.next_narrow_prefill else {
            continue;
        };
        let in_current = current_lanes.iter().any(|l| l.lane_id == lane.lane_id);
        if in_current {
            if current_sample {
                continue;
            }
            let Some(next_step) = rung.chain_tail.first() else {
                continue;
            };
            if next_step.prompt_end <= next_step.prompt_start {
                continue;
            }
            remaining.push(RemainingRung {
                lane_id: lane.lane_id,
                owner_rank: lane.owner_rank,
                narrow_slot,
                graph: next_step.graph.as_str(),
                prompt_start: next_step.prompt_start,
                prompt_end: next_step.prompt_end,
                sample: next_step.sample,
                is_mtp: next_step.is_mtp,
                packable: rung.packable && !next_step.graph.starts_with("cp4_"),
                sampling: lane.sampling.as_ref(),
                budget: lane.budget,
            });
        } else {
            if rung.prompt_end <= rung.prompt_start {
                continue;
            }
            remaining.push(RemainingRung {
                lane_id: lane.lane_id,
                owner_rank: lane.owner_rank,
                narrow_slot,
                graph: rung.graph.as_str(),
                prompt_start: rung.prompt_start,
                prompt_end: rung.prompt_end,
                sample: rung.sample,
                is_mtp: rung.is_mtp,
                packable: rung.packable,
                sampling: lane.sampling.as_ref(),
                budget: lane.budget,
            });
        }
    }
    if remaining.is_empty() {
        return None;
    }

    let pack_candidates: Vec<NarrowPackedCandidate<'_>> = remaining
        .iter()
        .filter(|r| r.packable)
        .map(|r| NarrowPackedCandidate {
            lane_id: r.lane_id,
            owner_rank: r.owner_rank,
            narrow_slot: r.narrow_slot,
            prompt_start: r.prompt_start,
            prompt_end: r.prompt_end,
            sample: r.sample,
            is_mtp: r.is_mtp,
            sampling: r.sampling,
            budget: r.budget,
        })
        .collect();
    if let Some(cohort) = select_narrow_packed_cohort(menu, &pack_candidates) {
        let has_terminal_single = !cohort.sample && remaining.iter().any(|r| r.sample);
        if !has_terminal_single {
            return Some(NextNarrowPackedEngram::Packed {
                graph: cohort.graph,
                lanes: cohort.lanes,
            });
        }
    }

    let best_single = remaining.iter().min_by_key(|r| {
        let tokens = r.prompt_end.saturating_sub(r.prompt_start).max(1);
        (!r.sample, tokens, r.narrow_slot, r.lane_id)
    })?;
    Some(NextNarrowPackedEngram::Single {
        lane_id: best_single.lane_id,
        owner_rank: best_single.owner_rank,
        graph: best_single.graph.to_owned(),
        prompt_start: best_single.prompt_start,
        prompt_end: best_single.prompt_end,
    })
}

/// Select the best multi-lane `narrow-packed_prefill*` /
/// `narrow-terminal_packed_prefill*` cohort across all `W` ranks' ready narrow
/// prefill lanes (`all_lanes` is already sorted deterministically by
/// `(narrow_slot, lane_id)`).
pub(super) fn select_narrow_packed_prefill(
    menu: &NarrowGraphMenu,
    all_lanes: &[&DualModeLaneReport],
    generation: u64,
    world_step: u64,
) -> Option<DualModeStepDecision> {
    if menu.prefill_batches.is_empty() || all_lanes.len() < 2 {
        return None;
    }
    let mut candidates: Vec<NarrowPackedCandidate<'_>> = Vec::with_capacity(all_lanes.len());
    for &lane in all_lanes {
        let Some(narrow_slot) = lane.narrow_slot else {
            continue;
        };
        if !lane.is_prefill {
            continue;
        }
        let Some(ref rung) = lane.next_narrow_prefill else {
            continue;
        };
        let tokens = rung.prompt_end.saturating_sub(rung.prompt_start);
        if !rung.packable || tokens == 0 {
            continue;
        }
        candidates.push(NarrowPackedCandidate {
            lane_id: lane.lane_id,
            owner_rank: lane.owner_rank,
            narrow_slot,
            prompt_start: rung.prompt_start,
            prompt_end: rung.prompt_end,
            sample: rung.sample,
            is_mtp: rung.is_mtp,
            sampling: lane.sampling.as_ref(),
            budget: lane.budget,
        });
    }
    let cohort = select_narrow_packed_cohort(menu, &candidates)?;
    let next_engram =
        predict_next_narrow_packed_engram(menu, all_lanes, &cohort.lanes, cohort.sample);
    let fp = narrow_step_fingerprint_from_slots(
        5,
        world_step,
        &cohort.graph,
        cohort.lanes.iter().map(|l| l.narrow_slot),
        cohort.total_tokens.max(1),
    );
    Some(DualModeStepDecision::NarrowPackedPrefill {
        generation,
        world_step,
        graph: cohort.graph,
        sample: cohort.sample,
        is_mtp: cohort.is_mtp,
        lanes: cohort.lanes,
        next_engram,
        fingerprint: fp,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn work(hash: u64, tokens: usize) -> OwnedPrefillWork {
        OwnedPrefillWork {
            uncached_tail_hash: hash,
            uncached_tokens: tokens,
        }
    }

    #[test]
    fn escalation_policy_matrix_covers_c1_stampede_warm_boundary_and_distinct_bursts() {
        // World < 2 or disabled chunk (0) never escalates.
        assert!(!should_escalate_narrow_prefill_burst(
            1,
            4096,
            &[(0, work(1, 100_000)), (0, work(2, 100_000))]
        ));
        assert!(!should_escalate_narrow_prefill_burst(
            4,
            0,
            &[(0, work(1, 100_000)), (1, work(2, 100_000))]
        ));

        // C1 cold prompt of any length (e.g. 512k) stays Narrow.
        assert!(!should_escalate_narrow_prefill_burst(
            4,
            4096,
            &[(0, work(1, 512_000))]
        ));

        // Multiple distinct prompts all owned by one rank stay Narrow (parallelizable == 0).
        assert!(!should_escalate_narrow_prefill_burst(
            4,
            4096,
            &[
                (0, work(1, 32_000)),
                (0, work(2, 32_000)),
                (0, work(3, 32_000)),
                (0, work(4, 32_000)),
            ]
        ));

        // Identical cold stampede across all 4 ranks deduplicates to 1 unique prompt -> Narrow.
        assert!(!should_escalate_narrow_prefill_burst(
            4,
            4096,
            &[
                (0, work(42, 64_000)),
                (1, work(42, 64_000)),
                (2, work(42, 64_000)),
                (3, work(42, 64_000)),
            ]
        ));

        // Warm C16 multi-turn delta burst (16 * 2,000 = 32k total, 24k parallelizable < 32,768) -> Narrow.
        let mut warm_c16 = Vec::new();
        for r in 0..4 {
            for i in 0..4u64 {
                warm_c16.push((r, work((r as u64) * 100 + i + 1, 2_000)));
            }
        }
        assert!(!should_escalate_narrow_prefill_burst(4, 4096, &warm_c16));

        // Small C4 * 8k cold burst (parallelizable = 24,576 < 32,768) -> Narrow.
        assert!(!should_escalate_narrow_prefill_burst(
            4,
            4096,
            &[
                (0, work(1, 8_192)),
                (1, work(2, 8_192)),
                (2, work(3, 8_192)),
                (3, work(4, 8_192)),
            ]
        ));

        // Exact threshold boundary for W=4, chunk=4096: threshold = 2 * 4 * 4096 = 32,768.
        // Sum = 43,690 (max_owner = 10,923, parallelizable = 32,767) -> Narrow.
        assert!(!should_escalate_narrow_prefill_burst(
            4,
            4096,
            &[
                (0, work(1, 10_923)),
                (1, work(2, 10_923)),
                (2, work(3, 10_922)),
                (3, work(4, 10_922)),
            ]
        ));
        // Sum = 43,691 (max_owner = 10,923, parallelizable = 32,768) -> Escalates!
        assert!(should_escalate_narrow_prefill_burst(
            4,
            4096,
            &[
                (0, work(1, 10_923)),
                (1, work(2, 10_923)),
                (2, work(3, 10_923)),
                (3, work(4, 10_922)),
            ]
        ));

        // C4 * 16k distinct cold burst (parallelizable = 49,152 >= 32,768) -> Escalates!
        assert!(should_escalate_narrow_prefill_burst(
            4,
            4096,
            &[
                (0, work(1, 16_384)),
                (1, work(2, 16_384)),
                (2, work(3, 16_384)),
                (3, work(4, 16_384)),
            ]
        ));

        // R2 scorecard C16 * 8k distinct cold burst (parallelizable = 98,304 >= 32,768) -> Escalates!
        let mut r2_c16 = Vec::new();
        for r in 0..4 {
            for i in 0..4u64 {
                r2_c16.push((r, work((r as u64) * 100 + i + 1, 8_192)));
            }
        }
        assert!(should_escalate_narrow_prefill_burst(4, 4096, &r2_c16));

        // Heap fallback path (> 64 items) matches exact parallelizable accounting.
        let mut large_heap: Vec<(usize, OwnedPrefillWork)> = Vec::new();
        for i in 0..80usize {
            large_heap.push((i % 4, work((i + 1) as u64, 1_000)));
        }
        // 80 * 1,000 = 80,000 total, max_owner = 20,000, parallelizable = 60,000 >= 32,768.
        assert!(should_escalate_narrow_prefill_burst(4, 4096, &large_heap));

        // Heap fallback with all identical hashes still deduplicates to 1 -> Narrow.
        let identical_heap: Vec<(usize, OwnedPrefillWork)> =
            (0..80usize).map(|i| (i % 4, work(999, 10_000))).collect();
        assert!(!should_escalate_narrow_prefill_burst(
            4,
            4096,
            &identical_heap
        ));
    }

    #[test]
    fn hash_uncached_tail_separates_shared_preamble_prompts_and_dedups_identical() {
        // 1,280-token shared system preamble + distinct user codebase bodies (16k total).
        let preamble: Vec<u32> = (0..1_280u32).collect();
        let mut a = preamble.clone();
        a.extend((0..15_104u32).map(|i| 10_000 + i));
        let mut b = preamble.clone();
        b.extend((0..15_104u32).map(|i| 50_000 + i));
        let a_clone = a.clone();

        assert_eq!(hash_uncached_tail(&a, 0), hash_uncached_tail(&a_clone, 0));
        assert_ne!(hash_uncached_tail(&a, 0), hash_uncached_tail(&b, 0));
        assert_ne!(hash_uncached_tail(&a, 1_280), hash_uncached_tail(&b, 1_280));
        assert_ne!(hash_uncached_tail(&a, 0), hash_uncached_tail(&a, 1_280));

        // Long (> 16,384) prompts sharing a 4,096-token preamble and identical tail,
        // differing in the middle body, still hash distinctly via O(1) bounded sampling.
        let mut long_a: Vec<u32> = (0..65_536u32).collect();
        let mut long_b = long_a.clone();
        long_b[32_768] ^= 0x1234_5678;
        assert_eq!(
            hash_uncached_tail(&long_a, 0),
            hash_uncached_tail(&long_a, 0)
        );
        assert_ne!(
            hash_uncached_tail(&long_a, 0),
            hash_uncached_tail(&long_b, 0)
        );

        // Out-of-bounds start fails closed to empty slice without panicking.
        long_a.truncate(16);
        assert_eq!(
            hash_uncached_tail(&long_a, 100),
            hash_uncached_tail(&[], 100)
        );
    }

    fn packed_test_menu(max_batch: usize, max_tokens: usize) -> NarrowGraphMenu {
        NarrowGraphMenu {
            prefill_shared_sampling: false,
            prefill_batches: vec![crate::prefill_batch::BatchGraph {
                name: format!("narrow-terminal_packed_prefill-b{max_batch}-w512-p{max_tokens}"),
                batch: max_batch as u64,
                tokens: max_tokens as u64,
                max_query_tokens: 512,
                encoder_twin: Some(format!(
                    "narrow-packed_prefill-b{max_batch}-w512-p{max_tokens}"
                )),
                speculation_enabled: Some(true),
            }],
            ..Default::default()
        }
    }

    fn packed_lane_report(
        lane_id: u64,
        owner_rank: usize,
        narrow_slot: usize,
        rung: super::super::live::NarrowPrefillRungInfo,
    ) -> DualModeLaneReport {
        DualModeLaneReport {
            lane_id,
            owner_rank,
            slot: narrow_slot,
            narrow_slot: Some(narrow_slot),
            generation: 1,
            consumed_tokens: rung.prompt_start,
            pending_token: None,
            penalties_active: false,
            sampling: None,
            budget: 128,
            eos_count: 1,
            grammar_mask: None,
            is_prefill: true,
            next_narrow_prefill: Some(rung),
            next_narrow_resume: None,
            next_wide_prefill_graph: None,
            mirrored_on_peers: true,
            is_spec_ready: false,
            is_dense_ready: false,
            spec_ceiling: 0,
            width_one: false,
            mask: None,
            block_digests: std::sync::Arc::from([]),
            page_ids: Vec::new(),
        }
    }

    #[test]
    fn narrow_packed_prefill_predicts_next_packed_cohort_single_tail_and_chain_continuation() {
        use super::super::live::{NarrowPrefillChainRung, NarrowPrefillRungInfo};

        let menu = packed_test_menu(8, 4096);

        // 1. 16-lane terminal burst (B_max = 8): Wave 0 picks lanes 0..8 and
        //    predicts Wave 1 as `NextNarrowPackedEngram::Packed` covering lanes 8..16.
        let lanes_16: Vec<DualModeLaneReport> = (0..16usize)
            .map(|i| {
                packed_lane_report(
                    (i + 1) as u64,
                    i % 4,
                    i,
                    NarrowPrefillRungInfo {
                        graph: "narrow-terminal_prefill256".to_string(),
                        prompt_start: 0,
                        prompt_end: 256,
                        complete: true,
                        sample: true,
                        is_mtp: true,
                        packable: true,
                        chain_tail: Vec::new(),
                    },
                )
            })
            .collect();
        let refs_16: Vec<&DualModeLaneReport> = lanes_16.iter().collect();
        let dec = select_narrow_packed_prefill(&menu, &refs_16, 1, 10)
            .expect("16-lane burst must elect packed Wave 0");
        let DualModeStepDecision::NarrowPackedPrefill {
            lanes,
            next_engram,
            sample,
            ..
        } = dec
        else {
            panic!("expected NarrowPackedPrefill");
        };
        assert!(sample);
        assert_eq!(lanes.len(), 8);
        let wave0_slots: Vec<usize> = lanes.iter().map(|l| l.narrow_slot).collect();
        let remaining_after_wave0: Vec<&DualModeLaneReport> = lanes_16
            .iter()
            .filter(|l| !wave0_slots.contains(&l.narrow_slot.unwrap()))
            .collect();
        let DualModeStepDecision::NarrowPackedPrefill {
            graph: wave1_actual_graph,
            lanes: wave1_actual_lanes,
            next_engram: wave1_next,
            ..
        } = select_narrow_packed_prefill(&menu, &remaining_after_wave0, 1, 11)
            .expect("remaining 8 lanes must elect packed Wave 1")
        else {
            panic!("expected NarrowPackedPrefill for Wave 1");
        };
        assert_eq!(wave1_next, None);
        match next_engram.expect("Wave 1 must be predicted") {
            NextNarrowPackedEngram::Packed {
                graph,
                lanes: next_lanes,
            } => {
                assert_eq!(graph, wave1_actual_graph);
                assert_eq!(next_lanes, wave1_actual_lanes);
                let mut all_slots = wave0_slots.clone();
                all_slots.extend(next_lanes.iter().map(|l| l.narrow_slot));
                all_slots.sort_unstable();
                assert_eq!(all_slots, (0..16).collect::<Vec<_>>());
            }
            other => panic!("expected Packed Wave 1, got {other:?}"),
        }

        // 2. 9-lane terminal burst (B_max = 8): Wave 0 picks lanes 0..8 and
        //    predicts lane 8 as `NextNarrowPackedEngram::Single`.
        let refs_9: Vec<&DualModeLaneReport> = lanes_16[..9].iter().collect();
        let DualModeStepDecision::NarrowPackedPrefill { next_engram, .. } =
            select_narrow_packed_prefill(&menu, &refs_9, 1, 11).expect("9-lane burst packs 8")
        else {
            panic!("expected NarrowPackedPrefill");
        };
        assert_eq!(
            next_engram,
            Some(NextNarrowPackedEngram::Single {
                lane_id: 9,
                owner_rank: 0,
                graph: "narrow-terminal_prefill256".to_string(),
                prompt_start: 0,
                prompt_end: 256,
            })
        );

        // 3. 8-lane single-wave terminal burst leaves `next_engram == None`.
        let refs_8: Vec<&DualModeLaneReport> = lanes_16[..8].iter().collect();
        let DualModeStepDecision::NarrowPackedPrefill { next_engram, .. } =
            select_narrow_packed_prefill(&menu, &refs_8, 1, 12).expect("8-lane burst packs all 8")
        else {
            panic!("expected NarrowPackedPrefill");
        };
        assert_eq!(next_engram, None);

        // 4. 4-lane multi-chunk non-terminal burst with `chain_tail`: Wave 0
        //    packs chunk 0 (0..512) and predicts Wave 1 packed terminal (512..768).
        let multi: Vec<DualModeLaneReport> = (0..4usize)
            .map(|i| {
                packed_lane_report(
                    (i + 100) as u64,
                    i,
                    i,
                    NarrowPrefillRungInfo {
                        graph: "narrow-prefill512".to_string(),
                        prompt_start: 0,
                        prompt_end: 512,
                        complete: false,
                        sample: false,
                        is_mtp: true,
                        packable: true,
                        chain_tail: vec![NarrowPrefillChainRung {
                            graph: "narrow-terminal_prefill256".to_string(),
                            prompt_start: 512,
                            prompt_end: 768,
                            sample: true,
                            is_mtp: true,
                        }],
                    },
                )
            })
            .collect();
        let refs_multi: Vec<&DualModeLaneReport> = multi.iter().collect();
        let DualModeStepDecision::NarrowPackedPrefill {
            sample,
            next_engram,
            ..
        } = select_narrow_packed_prefill(&menu, &refs_multi, 1, 13)
            .expect("multi-chunk burst packs chunk 0")
        else {
            panic!("expected NarrowPackedPrefill");
        };
        assert!(!sample);
        match next_engram.expect("multi-chunk Wave 1 must be predicted") {
            NextNarrowPackedEngram::Packed {
                graph,
                lanes: next_lanes,
            } => {
                assert!(graph.contains("narrow-terminal_packed_prefill"));
                assert_eq!(next_lanes.len(), 4);
                assert!(next_lanes
                    .iter()
                    .all(|l| l.prompt_start == 512 && l.prompt_end == 768));
            }
            other => panic!("expected Packed terminal Wave 1, got {other:?}"),
        }

        // 5. Waiting non-packable terminal single lane preempts a non-terminal
        //    next packed cohort (matching `decide_step`'s `!has_terminal_single`).
        let mut mixed: Vec<DualModeLaneReport> = (0..4usize)
            .map(|i| {
                packed_lane_report(
                    (i + 200) as u64,
                    i,
                    i,
                    NarrowPrefillRungInfo {
                        graph: "narrow-prefill512".to_string(),
                        prompt_start: 0,
                        prompt_end: 512,
                        complete: false,
                        sample: false,
                        is_mtp: true,
                        packable: true,
                        chain_tail: vec![NarrowPrefillChainRung {
                            graph: "narrow-prefill512".to_string(),
                            prompt_start: 512,
                            prompt_end: 1024,
                            sample: false,
                            is_mtp: true,
                        }],
                    },
                )
            })
            .collect();
        mixed.push(packed_lane_report(
            300,
            2,
            4,
            NarrowPrefillRungInfo {
                graph: "narrow-terminal_prefill256".to_string(),
                prompt_start: 0,
                prompt_end: 128,
                complete: true,
                sample: true,
                is_mtp: true,
                packable: false,
                chain_tail: Vec::new(),
            },
        ));
        let refs_mixed: Vec<&DualModeLaneReport> = mixed.iter().collect();
        let DualModeStepDecision::NarrowPackedPrefill { next_engram, .. } =
            select_narrow_packed_prefill(&menu, &refs_mixed, 1, 14)
                .expect("non-terminal lanes pack")
        else {
            panic!("expected NarrowPackedPrefill");
        };
        assert_eq!(
            next_engram,
            Some(NextNarrowPackedEngram::Single {
                lane_id: 300,
                owner_rank: 2,
                graph: "narrow-terminal_prefill256".to_string(),
                prompt_start: 0,
                prompt_end: 128,
            })
        );
    }
}
