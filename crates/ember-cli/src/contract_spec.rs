//! Whether a speculative graph's next host frame is fixed before the round
//! commits.
//!
//! The host-boundary redesign stages round N+1's frame while round N runs on
//! the device; this probe decides whether a package's frame is the same bytes
//! for every acceptance outcome, which is what makes that order sound.

use anyhow::Result;

use ember_core::{Frame, LoadPlan};

use crate::contract_stage::{speculative_round, PackageContracts, SpecStageLane};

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
    let widest = build(
        lane.consumed
            .saturating_add(i64::try_from(lane.length.max(1)).unwrap_or(i64::MAX)),
        lane.pending,
    )?;
    let next_pending = if lane.pending >= 0 {
        lane.pending.saturating_add(1)
    } else {
        1
    };
    let pending = build(lane.consumed, next_pending)?;
    if base != widest {
        return Ok(SpecFrameOutcome::BindsConsumed);
    }
    if base != pending {
        return Ok(SpecFrameOutcome::BindsPending);
    }
    Ok(SpecFrameOutcome::Independent)
}
