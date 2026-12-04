//! Whether a speculative graph's next host frame is fixed before the round
//! commits.
//!
//! The host-boundary redesign stages round N+1's frame while round N runs on
//! the device; this probe decides whether a package's frame is the same bytes
//! for every acceptance outcome, which is what makes that order sound.

use anyhow::Result;

use ember_core::{Frame, LoadPlan};

use crate::contract_stage::{
    speculative_batch, speculative_round, PackageContracts, Report, SpecStageLane,
};

/// Whether a speculative graph's next host frame depends on the accepted count
/// of the round before it.
///
/// The host-boundary redesign stages round N+1's frame while round N runs on
/// the device. That is only sound when every byte of that frame is fixed before
/// N commits: the lane's committed position (`consumed`) and pending token are
/// the two values the commit advances, so a graph that binds either of them
/// makes the staged frame stale before it launches. The check builds the frame
/// three times — the base outcome, the widest accepted count, and a different
/// pending token — and compares every staged write. A package that binds no
/// counter answers [`SpecFrameOutcome::Independent`]; the serving boot keeps
/// today's post-sync order for any other answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecFrameOutcome {
    /// Every staged byte is the same for every acceptance outcome.
    Independent,
    /// The graph binds the committed position, so the frame moves with the
    /// accepted count.
    BindsConsumed,
    /// The graph binds the pending token, so the frame moves with the sample.
    BindsPending,
}

/// The staged bytes of one speculative frame in a stable order, with a
/// length-only write (which the enqueue path turns into a zero fill) compared
/// as the zero bytes it means.
fn canonical_spec_writes(frame: &Frame) -> Vec<(String, u64, usize, Vec<u8>)> {
    let mut writes: Vec<(String, u64, usize, Vec<u8>)> = frame
        .writes
        .iter()
        .map(|write| {
            let bytes = write.data.clone().unwrap_or_else(|| vec![0u8; write.len]);
            (write.buffer.clone(), write.offset, write.len, bytes)
        })
        .collect();
    writes.sort_by(|left, right| (&left.0, left.1, left.2).cmp(&(&right.0, right.1, right.2)));
    writes
}

/// Build one speculative frame three times and report whether the accepted
/// count or the pending token reaches a staged byte.
///
/// `lane.consumed` is the pre-round position and `lane.length` the widest
/// accepted count this plan reserved, so the three builds cover the outcome
/// envelope the device can report: base, `consumed + length`, and the pending
/// token one past the base. The graph, sequence, pages and reserved length are
/// identical across the builds; only the two counters move.
pub fn speculative_frame_outcome_independence(
    pkg: &PackageContracts,
    plan: &LoadPlan,
    graph: &str,
    lane: SpecStageLane<'_>,
    seq: i64,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    eos: &[u32],
    execution_rows: u64,
) -> Result<SpecFrameOutcome> {
    let build = |consumed: i64, pending: i64| -> Result<_> {
        let mut probe = lane;
        probe.consumed = consumed;
        probe.pending = pending;
        speculative_round(
            pkg,
            plan,
            graph,
            probe,
            seq,
            budget,
            sampling,
            eos,
            execution_rows,
        )
        .map(|(frame, _)| canonical_spec_writes(&frame))
    };
    let base = build(lane.consumed, lane.pending)?;
    let widest = build(widest_consumed(&lane), lane.pending)?;
    let pending = build(lane.consumed, next_pending(lane.pending))?;
    Ok(verdict(&base, &widest, &pending))
}

/// The committed position after the widest accepted count this plan reserved.
fn widest_consumed(lane: &SpecStageLane<'_>) -> i64 {
    lane.consumed
        .saturating_add(i64::try_from(lane.length.max(1)).unwrap_or(i64::MAX))
}

/// A pending token other than `pending`.
fn next_pending(pending: i64) -> i64 {
    if pending >= 0 {
        pending.saturating_add(1)
    } else {
        1
    }
}

type CanonicalWrites = Vec<(String, u64, usize, Vec<u8>)>;

fn verdict(
    base: &CanonicalWrites,
    widest: &CanonicalWrites,
    pending: &CanonicalWrites,
) -> SpecFrameOutcome {
    if base != widest {
        SpecFrameOutcome::BindsConsumed
    } else if base != pending {
        SpecFrameOutcome::BindsPending
    } else {
        SpecFrameOutcome::Independent
    }
}

/// Every argument of one speculative wave build that is not fixed for the
/// boot. The package, load plan and stop ids are; with them,
/// [`speculative_batch`] is a function of exactly these.
#[derive(Clone, Copy, Debug)]
pub struct SpecWaveInputs<'a> {
    pub graph: &'a str,
    pub lanes: &'a [SpecStageLane<'a>],
    pub seq: i64,
    pub budget: u32,
    pub sampling: &'a ember_core::stage::Sampling,
    pub execution_rows: u64,
}

impl SpecWaveInputs<'_> {
    /// Stage this wave with `lanes` in place of [`Self::lanes`].
    pub fn build_with(
        &self,
        pkg: &PackageContracts,
        plan: &LoadPlan,
        eos: &[u32],
        lanes: &[SpecStageLane<'_>],
    ) -> Result<(Frame, Report)> {
        speculative_batch(
            pkg,
            plan,
            self.graph,
            lanes,
            self.seq,
            self.budget,
            self.sampling,
            eos,
            self.execution_rows,
        )
    }

    /// Stage this wave while skipping unconstrained `sampling_grammar_mask`
    /// rows for physical slots already confirmed resident (`skip_masks` bit
    /// `s` for slot `s < 64`). Passing `0` stages every mask as in [`Self::build_with`].
    pub(crate) fn build_with_resident_masks(
        &self,
        pkg: &PackageContracts,
        plan: &LoadPlan,
        eos: &[u32],
        skip_masks: u64,
    ) -> Result<(Frame, Report)> {
        crate::contract_stage::speculative_batch_with_resident_masks(
            pkg,
            plan,
            self.graph,
            self.lanes,
            self.seq,
            self.budget,
            self.sampling,
            eos,
            self.execution_rows,
            skip_masks,
        )
    }
}

/// [`speculative_frame_outcome_independence`] for a packed wave: the three
/// builds move every lane's counters together, to the widest accepted count
/// and to another pending token.
pub fn speculative_batch_outcome_independence(
    pkg: &PackageContracts,
    plan: &LoadPlan,
    eos: &[u32],
    wave: &SpecWaveInputs<'_>,
) -> Result<SpecFrameOutcome> {
    let build = |lanes: &[SpecStageLane<'_>]| -> Result<CanonicalWrites> {
        wave.build_with(pkg, plan, eos, lanes)
            .map(|(frame, _)| canonical_spec_writes(&frame))
    };
    let base = build(wave.lanes)?;
    let widest: Vec<SpecStageLane<'_>> = wave
        .lanes
        .iter()
        .map(|lane| SpecStageLane {
            consumed: widest_consumed(lane),
            ..*lane
        })
        .collect();
    let next: Vec<SpecStageLane<'_>> = wave
        .lanes
        .iter()
        .map(|lane| SpecStageLane {
            pending: next_pending(lane.pending),
            ..*lane
        })
        .collect();
    let widest = build(&widest)?;
    let pending = build(&next)?;
    Ok(verdict(&base, &widest, &pending))
}

/// The bytes-determining inputs of one speculative wave frame except the two
/// outcome counters (`consumed`, `pending`), owned.
///
/// [`SpecWaveInputs`] is everything a build reads beyond the boot, so two
/// waves with equal keys differ at most in the counters; for a graph whose
/// [`speculative_batch_outcome_independence`] is
/// [`SpecFrameOutcome::Independent`] they stage the same bytes. The row
/// destructuring is exhaustive: a new [`SpecStageLane`] field does not compile
/// until it is keyed or named as a counter.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpecFrameKey {
    graph: String,
    seq: i64,
    budget: u32,
    sampling: ember_core::stage::Sampling,
    execution_rows: u64,
    rows: Vec<SpecKeyRow>,
    /// Flat contiguous page buffer shared by every row in [`Self::rows`],
    /// eliminating `lanes.len()` per-round heap `Vec<i32>` allocations and
    /// keeping key comparisons sequential in L1 cache.
    pages_flat: Vec<i32>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct SpecKeyRow {
    row: usize,
    slot: i64,
    state_slot: i64,
    generation: i64,
    length: usize,
    pages_start: usize,
    pages_len: usize,
    seed: u64,
    top_k: i32,
    eos_count: usize,
}

impl SpecKeyRow {
    #[inline]
    fn same(&self, lane: &SpecStageLane<'_>, pages_flat: &[i32]) -> bool {
        let SpecStageLane {
            row,
            slot,
            state_slot,
            generation,
            consumed: _,
            length,
            pending: _,
            pages,
            seed,
            top_k,
            eos_count,
        } = *lane;
        self.row == row
            && self.slot == slot
            && self.state_slot == state_slot
            && self.generation == generation
            && self.length == length
            && self.pages_len == pages.len()
            && self.seed == seed
            && self.top_k == top_k
            && self.eos_count == eos_count
            && &pages_flat[self.pages_start..self.pages_start + self.pages_len] == pages
    }
}

impl SpecFrameKey {
    #[cfg(test)]
    #[must_use]
    pub fn new(wave: &SpecWaveInputs<'_>) -> Self {
        let mut key = Self::default();
        key.update_from(wave);
        key
    }

    /// Overwrite this key in place from `wave`, reusing existing `graph`,
    /// `rows`, and `pages_flat` capacities with zero heap allocations on
    /// steady-state rounds.
    pub fn update_from(&mut self, wave: &SpecWaveInputs<'_>) {
        self.graph.clear();
        self.graph.push_str(wave.graph);
        self.seq = wave.seq;
        self.budget = wave.budget;
        self.sampling.clone_from(wave.sampling);
        self.execution_rows = wave.execution_rows;
        self.rows.clear();
        self.pages_flat.clear();
        let total_pages: usize = wave.lanes.iter().map(|l| l.pages.len()).sum();
        self.rows.reserve(wave.lanes.len());
        self.pages_flat.reserve(total_pages);
        for lane in wave.lanes {
            let SpecStageLane {
                row,
                slot,
                state_slot,
                generation,
                consumed: _,
                length,
                pending: _,
                pages,
                seed,
                top_k,
                eos_count,
            } = *lane;
            let pages_start = self.pages_flat.len();
            self.pages_flat.extend_from_slice(pages);
            self.rows.push(SpecKeyRow {
                row,
                slot,
                state_slot,
                generation,
                length,
                pages_start,
                pages_len: pages.len(),
                seed,
                top_k,
                eos_count,
            });
        }
    }

    /// Whether `wave` has this key, compared in place.
    #[must_use]
    pub fn matches(&self, wave: &SpecWaveInputs<'_>) -> bool {
        self.graph == wave.graph
            && self.seq == wave.seq
            && self.budget == wave.budget
            && self.execution_rows == wave.execution_rows
            && self.sampling == *wave.sampling
            && self.rows.len() == wave.lanes.len()
            && self
                .rows
                .iter()
                .zip(wave.lanes)
                .all(|(row, lane)| row.same(lane, &self.pages_flat))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PACKED: &str = "packed-speculative4x8-drafts7-tokens32";
    const OTHER_PACKED: &str = "packed-speculative4x8-drafts7-tokens25";

    /// A four-lane packed wave at permuted physical slots with distinct
    /// ceilings, seeds and top-k; only the outcome counters are arguments.
    fn packed_lanes(
        pages: &[Vec<i32>; 4],
        consumed: [i64; 4],
        pending: [i64; 4],
    ) -> Vec<SpecStageLane<'_>> {
        let slots = [2i64, 0, 3, 1];
        (0..4)
            .map(|index| SpecStageLane {
                row: index,
                slot: slots[index],
                state_slot: crate::contract_stage::speculative_state_slot(slots[index], 8),
                generation: 3 + index as i64,
                consumed: consumed[index],
                length: [8, 6, 4, 8][index],
                pending: pending[index],
                pages: &pages[index],
                seed: 11 * (index as u64 + 1),
                top_k: 20 + 10 * index as i32,
                eos_count: 1,
            })
            .collect()
    }

    fn packed_wave<'a>(
        lanes: &'a [SpecStageLane<'a>],
        sampling: &'a ember_core::stage::Sampling,
    ) -> SpecWaveInputs<'a> {
        SpecWaveInputs {
            graph: PACKED,
            lanes,
            seq: 9,
            budget: 64,
            sampling,
            execution_rows: 8,
        }
    }

    fn pages() -> [Vec<i32>; 4] {
        [vec![3, 4], vec![7], vec![5, 6], vec![8]]
    }

    const BEFORE_CONSUMED: [i64; 4] = [40, 51, 62, 73];
    const BEFORE_PENDING: [i64; 4] = [700, 701, 702, 703];

    /// Every input a build reads besides the counters is keyed: moving any
    /// one of them misses the window frame.
    #[test]
    fn a_moved_keyed_input_misses_the_window_frame() {
        let pages = pages();
        let sampling = ember_core::stage::Sampling::default();
        let before = packed_lanes(&pages, BEFORE_CONSUMED, BEFORE_PENDING);
        let key = SpecFrameKey::new(&packed_wave(&before, &sampling));
        let grown = vec![7, 9];
        let rows: [(&str, fn(&mut SpecStageLane<'_>)); 8] = [
            ("row", |lane| lane.row = 3),
            ("slot", |lane| lane.slot = 5),
            ("state_slot", |lane| lane.state_slot += 1),
            ("generation", |lane| lane.generation += 1),
            ("length", |lane| lane.length -= 1),
            ("seed", |lane| lane.seed += 1),
            ("top_k", |lane| lane.top_k += 1),
            ("eos_count", |lane| lane.eos_count = 0),
        ];
        for (field, change) in rows {
            let mut moved = before.clone();
            change(&mut moved[1]);
            assert!(!key.matches(&packed_wave(&moved, &sampling)), "{field}");
        }
        let mut moved = before.clone();
        moved[1].pages = &grown;
        assert!(!key.matches(&packed_wave(&moved, &sampling)), "pages");
        assert!(
            !key.matches(&packed_wave(&before[..3], &sampling)),
            "a lane fewer"
        );
        let hotter = ember_core::stage::Sampling {
            temperature: sampling.temperature + 0.25,
            ..sampling.clone()
        };
        assert!(!key.matches(&packed_wave(&before, &hotter)), "sampling");
        let wave = packed_wave(&before, &sampling);
        let waves = [
            (
                "graph",
                SpecWaveInputs {
                    graph: OTHER_PACKED,
                    ..wave
                },
            ),
            ("seq", SpecWaveInputs { seq: 10, ..wave }),
            ("budget", SpecWaveInputs { budget: 63, ..wave }),
            (
                "execution_rows",
                SpecWaveInputs {
                    execution_rows: 4,
                    ..wave
                },
            ),
        ];
        for (field, moved) in waves {
            assert!(!key.matches(&moved), "{field}");
        }
    }

    #[test]
    fn spec_frame_key_update_from_reuses_backing_and_matches_fresh_new() {
        let mut p = pages();
        let sampling = ember_core::stage::Sampling::default();
        let mut key = SpecFrameKey::default();

        let lanes_a = packed_lanes(&p, BEFORE_CONSUMED, BEFORE_PENDING);
        let wave_a = packed_wave(&lanes_a, &sampling);
        key.update_from(&wave_a);
        assert_eq!(key, SpecFrameKey::new(&wave_a));
        assert!(key.matches(&wave_a));

        // Advancing counters alone still matches.
        let lanes_moved_counters = packed_lanes(
            &p,
            BEFORE_CONSUMED.map(|v| v + 8),
            BEFORE_PENDING.map(|v| v + 1),
        );
        assert!(key.matches(&packed_wave(&lanes_moved_counters, &sampling)));

        // Appending one page on lane 2 mismatches until updated in place.
        let pages_cap_before = key.pages_flat.capacity();
        p[2].push(99);
        let lanes_b = packed_lanes(&p, BEFORE_CONSUMED, BEFORE_PENDING);
        let wave_b = packed_wave(&lanes_b, &sampling);
        assert!(!key.matches(&wave_b));
        key.update_from(&wave_b);
        assert_eq!(key, SpecFrameKey::new(&wave_b));
        assert!(key.matches(&wave_b));

        // Steady-size update reuses existing allocations without growing.
        let cap_after = key.pages_flat.capacity();
        assert!(cap_after >= pages_cap_before);
        let ptr_before = key.pages_flat.as_ptr();
        let rows_ptr_before = key.rows.as_ptr();
        p[1][0] = 777;
        let lanes_c = packed_lanes(&p, BEFORE_CONSUMED, BEFORE_PENDING);
        let wave_c = packed_wave(&lanes_c, &sampling);
        key.update_from(&wave_c);
        assert_eq!(key, SpecFrameKey::new(&wave_c));
        assert_eq!(key.pages_flat.as_ptr(), ptr_before);
        assert_eq!(key.rows.as_ptr(), rows_ptr_before);
    }
}
