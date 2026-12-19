//! Wave sequence, idle window, demote, lane arm and MTP stop; moved out of `serve.rs` unchanged (wave 0).
use super::*;

/// The next shared submission sequence.
///
/// The device accepts a speculative record only when its `sequence` is greater
/// than the lane's last committed sequence. MTP prefill records are staged from
/// the publisher's ladder, not from `Serving::submission`, so the shared counter
/// alone can be behind a freshly admitted lane. Take the greater of the counter
/// and the highest last sequence in the wave, then advance by one.
pub(crate) fn next_wave_sequence(submission: i64, last_committed: Option<i64>) -> i64 {
    submission
        .max(last_committed.unwrap_or(0))
        .saturating_add(1)
}

/// The host-visible halves of the window a speculative round inherited from
/// its predecessor.
///
/// The interval runs from the last round's observed device end to this
/// round's launch. A serial round's `cuStreamSynchronize` returns at the
/// graph's end and the window drain's `copy_done` poll returns right behind
/// it, so both ends are host-observable without a profiler. Which of the two
/// the device idled through depends on the pipe, and the trace names it: on
/// the serial line no successor is in flight, so the whole interval is device
/// idle (`idle_us`); under the two-inflight window a successor is executing on
/// the serving stream across it, so that line prints the same number as
/// `host_tail_us` and only `pre_us`/`arm_us` say what the host spent it on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct IdleWindow {
    /// The previous round's observed end to this round's launch. `None` for
    /// the first round of a wave (cold pipe): the gap it would price belongs
    /// to whatever ran before, not to a round. Printed as `idle_us` on the
    /// serial line and as `host_tail_us` under the window, where a successor
    /// is in flight for the whole interval.
    pub(crate) idle_us: Option<u64>,
    /// The same window up to the staging start: the completion readbacks, the
    /// commit/publish tail, the boundary and the step plan.
    pub(crate) pre_us: u64,
    /// Staging start to the launch command: the frame build, the H2D enqueue,
    /// the Engram arming, the world launch gate and `cuGraphLaunch`.
    pub(crate) arm_us: u64,
}

/// Split one round's inherited window at its staging start.
///
/// `previous_end` is `None` on a cold pipe, so the whole-window field is
/// absent rather than the gap since the last round of a previous wave;
/// `pre_us` is then zero and `arm_us` still prices this round's own
/// pre-launch work. The caller names the whole interval for its pipe:
/// `idle_us` on the serial line, `host_tail_us` on the pipelined one.
pub(crate) fn idle_window(
    previous_end: Option<std::time::Instant>,
    stage_start: std::time::Instant,
    launch_at: std::time::Instant,
) -> IdleWindow {
    fn micros(from: std::time::Instant, to: std::time::Instant) -> u64 {
        u64::try_from(to.saturating_duration_since(from).as_micros()).unwrap_or(u64::MAX)
    }
    IdleWindow {
        idle_us: previous_end.map(|end| micros(end, launch_at)),
        pre_us: previous_end.map_or(0, |end| micros(end, stage_start)),
        arm_us: micros(stage_start, launch_at),
    }
}

/// The sequence one speculative wave stages for every row: greater than the
/// shared counter and every live lane's last committed record.
pub(crate) fn spec_wave_sequence(submission: i64, lanes: &[crate::mtp_serve::ServingLane]) -> i64 {
    next_wave_sequence(
        submission,
        lanes
            .iter()
            .filter_map(|lane| lane.lane.last_sequence)
            .max(),
    )
}

/// Whether this step runs the speculative arm.
///
/// The arm is chosen at a lane's *prefill* ([`DenseFallbackPolicy::arm`]), and
/// only a cohort of one may speculate. A lane admitted alone does not stay
/// alone: the world front gathers an initial cohort only while the next head
/// lands inside its 700 µs quiet gap, so the first request of a burst admits at
/// cohort one, takes the arm, and every later joiner (priced at
/// `lives.len() + 1`) runs dense. The arm is therefore a property of the
/// **step**, not of the lane: a sidecar lane speculates only while it is the
/// step's only lane, and a wave with any dense lane runs the whole wave dense.
///
/// The receipt for the rule is the gpu-609 post-merge A/B (`david/ember#609`
/// comment 27049, run 1's C16 measurement round). That cell's first request
/// admitted alone at cohort one and kept its sidecar, so `decode16` launched
/// with **15** lanes — slot 0 absent — and 194 one-lane spec rounds
/// (`[ batch ] spec round … lanes 1`, 776 rank lines) ran inside the round. The
/// 15-lane dense step cost **22.12 ms** against **17.34 ms** in the 16-lane
/// round (rank-0 step median), its prefetch share fell from 482/517 to 294/516
/// because [`DenseLookaheadFacts::mtp_lane`] refuses the successor for a wave
/// that holds a sidecar, and the cell lost **−19.84 %**. The same wave cost
/// 17.29 ms in round 1 and +1.16 % in the reverse run, where no lane
/// speculated.
///
/// Two pure shapes keep their arm: a lone speculative lane (the C1 cell, where
/// the one-lane price the policy compared holds) and a dense-only wave.
pub(crate) fn wave_runs_spec<L>(lanes: &[L]) -> bool
where
    L: std::borrow::Borrow<Live>,
{
    matches!(lanes, [lane] if lane.borrow().mtp.is_some())
}

/// The tokens this lane has committed past its prompt.
///
/// A dense lane advances `steps` once per token, so it is the position. A
/// speculative lane advances `steps` once per **round**; its sidecar's
/// `consumed` is the absolute position those rounds committed, so the position
/// past the prompt is `consumed - ids.len()` (the same base the dense stager
/// adds). Decisions that must not read the round count use this helper:
/// [`demote_dense_wave`] rebases `steps` from it and
/// [`dense_lane_survives_next`] prices the prefetch's budget from it.
pub(crate) fn lane_committed_tokens(lane: &Live) -> usize {
    lane.mtp.as_ref().map_or(lane.steps as usize, |sidecar| {
        sidecar.lane.consumed.saturating_sub(lane.ids.len())
    })
}

/// Take the dense decode arm for the rest of the request.
///
/// The arm is chosen at a lane's prefill, and a lane that admitted alone may
/// have taken the speculative arm before its joiners arrived. From the first
/// step with a second lane the wave runs dense ([`wave_runs_spec`]; under the
/// cohort mask, only a wave holding a lane without a sidecar or with no
/// width-one graph, [`Serving::cohort_step`]); this settles that lane on the
/// dense arm permanently:
///
/// - the sidecar is dropped. A dense step advances only `steps`, `generated`,
///   `pending` and `out`, never the sidecar, so keeping it would leave the
///   speculative state behind the committed prefix. Re-promoting the lane when
///   its joiners finish would then resume its rounds from a position the dense
///   steps already moved — the #615 review's second BLOCKER.
/// - `steps` is rebased from **rounds** to the tokens those rounds committed
///   past the prompt. The dense launch stages `ids.len() + steps + extra` as
///   the absolute consumed position; on a speculative lane `steps` counted
///   rounds (`apply_mtp_outcome`), so leaving it alone would stage the first
///   dense step at the wrong position — the review's first BLOCKER.
///
/// The lane keeps [`Live::state_arm`]: its cache row was written by the
/// speculative prefill, so it is still restorable on the same boot even though
/// the rest of its decode runs dense. A lone sidecar lane is the speculative
/// arm and is left untouched.
pub(crate) fn demote_dense_wave(lanes: &mut [Live]) {
    if let [lane] = lanes {
        if lane.mtp.is_some() {
            return;
        }
    }
    for lane in lanes {
        if lane.mtp.is_none() {
            continue;
        }
        debug_assert!(
            lane.mtp_prefill.is_none(),
            "an installed sidecar and a staged ladder do not coexist"
        );
        // Read the absolute position before the sidecar is dropped; the prompt
        // is the base the dense stager already adds.
        let committed = lane_committed_tokens(lane);
        lane.mtp = None;
        lane.steps = u32::try_from(committed).unwrap_or(u32::MAX);
    }
}

/// Whether one live lane may take the speculative ladder.
///
/// A pooled lane is eligible: its page list is the lease's, and each speculative
/// round stages that list into both page-table views (the target view and the
/// draft view share the ids, `page_offset = 1`). `grow_planned_decode_pages`
/// extends the lease at the boundary, so a wide round never stages a short row.
/// A cached prefix is not a gate either: the publisher-resume ladder restores
/// the entry's block base and prefills only the suffix.
pub(crate) fn mtp_lane_eligible_for(
    mtp_catalog: bool,
    gone: bool,
    has_logprobs: bool,
    has_grammar: bool,
) -> bool {
    mtp_catalog && !gone && !has_logprobs && !has_grammar
}

/// The arm a lane's prefill staged: the speculative publisher ladder or the
/// dense ladder.
///
/// The store and the finalizer stamp the entry a request leaves with this arm,
/// because the row they advertise is the one this arm's snapshot wrote
/// (`prefix_store`, `extend_prefix_in_place`; docs/442 §4.3). The fact is
/// recorded when the prefill is staged ([`Live::state_arm`]), not read off the
/// current sidecar: a lane that demotes to the dense decode arm for the rest
/// of its request drops the sidecar but keeps the speculative-staged row its
/// prefill wrote. A lane whose refused hit re-staged a dense ladder stamps
/// `Dense` — the row is what the dense ladder wrote.
pub(crate) fn lane_state_arm(lane: &Live) -> StateArm {
    lane.state_arm
}

/// Whether a committed speculative end is reported as `stop`, matching the dense
/// `status == 2` completion rule. `End::Device` is a bare device finish with no
/// terminal token and budget left; dense decode treats that row as `stopped`,
/// so the speculative batch does too instead of reporting `length`. A row that
/// spends the budget at a content id is the cap on both paths (`End::Length`).
pub(crate) fn mtp_end_is_stop(end: Option<ember_core::mtp::End>) -> bool {
    matches!(
        end,
        Some(ember_core::mtp::End::Stop | ember_core::mtp::End::Device)
    )
}

/// Whether a speculative lane's committed tokens finish it: the round sampled
/// an end, or the answer or the generated count reached the budget. Every
/// rank commits the same tokens, so every rank reaches the same answer; a
/// client hang-up is not part of it.
pub(crate) fn mtp_lane_done(live: &Live, end: Option<ember_core::mtp::End>) -> bool {
    end.is_some() || live.out.len() as u32 >= live.budget || live.generated as u32 >= live.budget
}
