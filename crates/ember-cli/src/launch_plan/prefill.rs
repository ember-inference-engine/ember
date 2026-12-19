//! The prefill planning half of the step plan: the ladder, its budget and the
//! joining-lane work the plan orders.
use super::*;
use std::collections::{BTreeMap, BTreeSet};

mod plan_step;
pub(crate) use plan_step::plan_step;
/// Price the decode cover the prefill budget may not stall.
///
/// A cover group is a captured launch, so its seed-table exact-width step time
/// is the plan's estimate; a step with no planned cover prices its decoding
/// rows at the nearest captured width. The value is a model, never a
/// rank-local measurement, so every rank reaches the same budget from the same
/// plan.
fn cover_step_us(cover: &[CoverGroup], decoding_rows: usize) -> u64 {
    if cover.is_empty() {
        return crate::decode_cover::seed_step_us(decoding_rows);
    }
    cover
        .iter()
        .map(|group| crate::decode_cover::seed_step_us(group.width))
        .sum()
}

/// Classify a joining lane from the world-agreed prompt and prefix.
fn classify_lane(prompt_len: usize, prefix_len: usize) -> LaneClass {
    let suffix_len = prompt_len.saturating_sub(prefix_len);
    if prefix_len >= HIT_PREFIX_TOKENS {
        if suffix_len <= INTERACTIVE_SUFFIX_TOKENS {
            LaneClass::InteractiveHit
        } else {
            LaneClass::BulkHit
        }
    } else if prompt_len > GIANT_PROMPT_TOKENS || suffix_len > GIANT_UNCACHED_TOKENS {
        LaneClass::Giant
    } else {
        LaneClass::Cold
    }
}

/// One joining lane the plan may advance, before the budget is applied.
struct PrefillCandidate {
    slot: i64,
    class: LaneClass,
    launched: usize,
    waited_us: u64,
    prefix_len: usize,
    turn: PrefillTurn,
    ahead: [Option<PrefillWindow>; PREFILL_AHEAD_RUNGS],
}

/// Choose the prefill turns every rank launches this step.
///
/// The policy is the track G slice-1 rule (`#456` comment 18379, §3.3/§3.5):
///
/// * every decoding lane is covered before a turn is priced; the turns may
///   spend only the decode stall the target inter-token time leaves
///   (`tbt_target_us - T(width)`, clamped), so the budget is derived from the
///   planned cover rather than the fixed 200 ms cursor;
/// * turns are ordered by class: an interactive hit, a bulk hit, a cold lane,
///   a giant. Within a class the lane with the fewest launched rungs goes
///   first (so a long ladder cannot take every boundary's single turn), then
///   the oldest admitted lane, the longest resident prefix, and the lower
///   slot;
/// * every fourth boundary reserves one launch for a waiting giant, so a
///   stream of hits cannot starve it; otherwise a giant is served only after
///   the hits and cold lanes;
/// * a turn is never skipped entirely: the first candidate always runs, even
///   when its measured cost alone exceeds the stall budget, so every joiner
///   advances;
/// * the stall the lanes' next rungs left is spent on the selected lanes'
///   following rungs, in the same lane order: a lane's rungs are consecutive
///   launches of one boundary while their priced cost fits, and its slice
///   ends at the first rung that does not. A lane therefore launches the same
///   rungs in the same order as with one rung per boundary, in fewer
///   boundaries. A giant keeps its one reserved launch;
/// * when no rank has a decoding lane the whole ladder is the step (the
///   drained fast path), so the budget does not bind and the plan carries
///   every joining lane in launch order.
/// * a completed ladder one rank is holding for a world fact is not a turn and
///   not `ready`; it goes to [`StepWork::waiting`], where the serving path
///   keeps it joining for the next plan. The decision is the plan's, so the
///   peers that never held the fact wait with the holding rank.
/// * a joining lane whose staged prefix the world refused is not a turn and
///   not `ready`: it goes to [`StepWork::restage`], where the serving path
///   demotes it to a fresh miss and re-stages the ladder from token zero. A
///   ladder that has already launched a rung cannot be re-staged and fails the
///   step typed instead.
fn plan_work(
    reports: &[StepReport],
    leader: &StepReport,
    lanes: &[i64],
    prefixes: &SlotMap<usize>,
    cover: &[CoverGroup],
) -> Result<Option<StepWork>, PrefillFailure> {
    if reports.iter().all(|report| report.prefill.is_empty()) {
        return Ok(None);
    }
    let mut join_slots: Vec<i64> = Vec::with_capacity(leader.prefill.len());
    let uniform_prefill = reports[1..].iter().all(|report| {
        report.prefill.len() == leader.prefill.len()
            && report.prefill.keys().eq(leader.prefill.keys())
    });
    if uniform_prefill {
        for &slot in leader.prefill.keys() {
            if lanes.binary_search(&slot).is_ok() {
                join_slots.push(slot);
            }
        }
    } else {
        for report in reports {
            for &slot in report.prefill.keys() {
                if lanes.binary_search(&slot).is_ok() {
                    join_slots.push(slot);
                }
            }
        }
        join_slots.sort_unstable();
        join_slots.dedup();
    }
    if join_slots.is_empty() {
        return Ok(None);
    }
    // Every element of `join_slots` is a distinct member of `lanes`.
    let decoding_rows = lanes.len() - join_slots.len();
    let drained = decoding_rows == 0;
    let mut classes = BTreeMap::new();
    let mut ready = Vec::new();
    let mut waiting = Vec::new();
    let mut restage = Vec::new();
    let mut stage_restore = Vec::new();
    let mut candidates = Vec::with_capacity(join_slots.len());
    let mut views = Vec::with_capacity(reports.len());
    for slot in join_slots {
        // A completed ladder one rank is holding for a world fact is not a
        // world-ready lane and not a turn: the peers may already have adopted
        // it, and the holding rank applies the fact at a later plan. Name it
        // `waiting` so the serving path can keep it joining without inferring
        // a wait from an empty `ready` — a completed lane the world never
        // agreed is still a typed step failure. `plan_step` also keeps it from
        // the partial-lane retirement.
        if reports.iter().any(|report| {
            report
                .prefill
                .get(&slot)
                .is_some_and(|v| v.held && v.next.is_none())
        }) {
            waiting.push(slot);
            continue;
        }
        // `plan_step` retires a lane that is prefilling on only some ranks
        // before this point, so every surviving prefill slot is reported by
        // every rank. Keep the zip total so a future caller cannot skip a
        // rank's view.
        views.clear();
        for report in reports {
            let Some(view) = report.prefill.get(&slot).copied() else {
                return Err(PrefillFailure::Missing { slot });
            };
            views.push(view);
        }
        debug_assert!(!views.is_empty(), "plan_step refuses an empty report set");
        let leader_view = views[0];
        // The prompt defines the ladder: a rank that tokenised a different
        // length cannot describe the same rung.
        if views
            .iter()
            .any(|view| view.prompt_len != leader_view.prompt_len)
        {
            return Err(PrefillFailure::PromptLen { slot });
        }
        // A deferred host return is one world identity plus one readiness
        // state. The identity is the span and the rank-neutral publication
        // origin, exactly the pair the wave admission vote compares; a rank
        // that restored a different image can never be paired with its peers.
        // A failed ticket votes the lane down to the miss every rank can run.
        // No rank may promote or consume a restore while any peer is still
        // uploading (`Pending`): the plan keeps the lane in `waiting`. Only
        // every-rank `Ready` authorises the post-plan promotion.
        if views
            .iter()
            .any(|view| view.host_restore != HostRestorePhase::None)
        {
            let origin = leader_view.host_origin;
            let same_identity = origin.is_some()
                && views.iter().all(|view| {
                    view.host_origin == origin && view.prefix_len == leader_view.prefix_len
                });
            let failed = views
                .iter()
                .any(|view| view.host_restore == HostRestorePhase::Failed);
            if failed || !same_identity {
                if views.iter().any(|view| view.launched > 0) {
                    return Err(PrefillFailure::HostRestore { slot });
                }
                classes.insert(slot, classify_lane(leader_view.prompt_len, 0));
                restage.push(slot);
                continue;
            }
            if views
                .iter()
                .any(|view| view.host_restore == HostRestorePhase::Pending)
            {
                // A rank that finished early reports `Ready`; it still owns an
                // unpublished ticket and must wait for the slowest peer's
                // plan. Neither a turn nor `ready` may name it.
                waiting.push(slot);
                continue;
            }
            classes.insert(
                slot,
                classify_lane(leader_view.prompt_len, leader_view.prefix_len),
            );
            stage_restore.push(slot);
            continue;
        }
        // The plan's prefix is the one the ladders stage. A rank that restored
        // a different span staged a different first rung. The plan cannot demote
        // it in *this* boundary (the ladder is already staged), but the world
        // demoted the lane to token zero in the admission decision, and a
        // ladder that has not launched starts nowhere the plan names: mark it
        // so the serving path re-stages it from zero after this plan. The next
        // plan then prices the miss ladder's first rung on every rank. A
        // disagreement after a rung launched has two in-flight shapes and no
        // repair; that is the typed failure.
        let prefix_len = prefixes.get(&slot).copied().unwrap_or(0);
        if views.iter().any(|view| view.prefix_len != prefix_len) {
            if views.iter().any(|view| view.launched > 0) {
                return Err(PrefillFailure::Prefix { slot });
            }
            classes.insert(slot, classify_lane(leader_view.prompt_len, prefix_len));
            restage.push(slot);
            continue;
        }
        // The MTP state is part of the restore: the same span on two ranks can
        // still stage a different block base, Engram row window or position
        // window. An unlaunched disagreement is demoted like a prefix miss; a
        // launched one has two in-flight device shapes and no repair.
        if views.iter().any(|view| view.mtp != leader_view.mtp) {
            if views.iter().any(|view| view.launched > 0) {
                return Err(PrefillFailure::Mtp { slot });
            }
            classes.insert(slot, classify_lane(leader_view.prompt_len, prefix_len));
            restage.push(slot);
            continue;
        }
        // The next rung, and the rungs a slice may order behind it, are the
        // unit the plan names. A disagreement is not a shape the world can
        // launch on every rank.
        if views
            .iter()
            .any(|view| view.next != leader_view.next || view.ahead != leader_view.ahead)
        {
            return Err(PrefillFailure::Window { slot });
        }
        let class = classify_lane(leader_view.prompt_len, prefix_len);
        classes.insert(slot, class);
        let Some(window) = leader_view.next else {
            // Every rank finished this ladder: the lane is ready to decode
            // after this plan, not a launch of this step. A held lane took the
            // early skip above.
            ready.push((
                class,
                leader_view.launched,
                leader_view.waited_us,
                prefix_len,
                slot,
            ));
            continue;
        };
        let rung_cost_us = leader
            .prefill_costs
            .price_us(window.tokens(), window.cost_us);
        candidates.push(PrefillCandidate {
            slot,
            class,
            launched: leader_view.launched,
            waited_us: leader_view.waited_us,
            prefix_len,
            turn: PrefillTurn {
                slot,
                start: window.start,
                end: window.end,
                tokens: window.tokens(),
                cost_us: rung_cost_us,
                class,
            },
            ahead: leader_view.ahead,
        });
    }
    ready.sort_unstable_by_key(|(class, launched, waited, prefix, slot)| {
        (
            *class,
            *launched,
            std::cmp::Reverse(*waited),
            std::cmp::Reverse(*prefix),
            *slot,
        )
    });
    let ready: Vec<i64> = ready.into_iter().map(|(_, _, _, _, slot)| slot).collect();
    candidates.sort_unstable_by_key(|candidate| {
        (
            candidate.class,
            candidate.launched,
            std::cmp::Reverse(candidate.waited_us),
            std::cmp::Reverse(candidate.prefix_len),
            candidate.slot,
        )
    });
    if drained {
        // No decode lane waits behind the turns, so the whole ladder is the
        // affordable work. The turns are ordered for TTFT parity, but the
        // serving path runs each lane's ladder whole, as wave mode does.
        let prefill: Vec<PrefillTurn> = candidates
            .into_iter()
            .map(|candidate| candidate.turn)
            .collect();
        let budget = WorkBudget {
            decode_rows: 0,
            runnable_joiners: prefill.len(),
            prefill_tokens: 0,
            prefill_launches: 0,
            stall_us: 0,
            tbt_target_us: 0,
        };
        return Ok(Some(StepWork {
            prefill,
            ready,
            waiting,
            restage,
            stage_restore,
            classes,
            budget,
            drained: true,
        }));
    }
    // Every fourth boundary gives a waiting giant one launch. It is charged
    // first, so the giant advances even when the hit queue is never empty; a
    // hit then waits at most that one boundary. The giant's turn may exceed
    // the stall budget on its own; the first turn is never skipped.
    // Giants are background work and must not inflate the wide-fleet stall
    // budget above the base decode-time clamp.
    let runnable_joiners = candidates.len();
    let non_giant_joiners = candidates
        .iter()
        .filter(|candidate| candidate.class != LaneClass::Giant)
        .count();
    let stall_us = prefill_stall_us_for_fleet(
        cover_step_us(cover, decoding_rows),
        decoding_rows,
        non_giant_joiners,
    );
    let mut ordered = candidates;
    let mut selected: Vec<PrefillCandidate> = Vec::new();
    let mut spent_us = 0u64;
    let giant = leader
        .step
        .is_multiple_of(GIANT_TURN_EVERY)
        .then(|| ordered.iter().position(|c| c.class == LaneClass::Giant))
        .flatten();
    let priority = giant;
    if let Some(i) = priority {
        let first = ordered.remove(i);
        spent_us = first.turn.cost_us;
        selected.push(first);
    }
    for candidate in ordered {
        // A turn that does not fit is skipped, not a stop: a later narrower
        // rung can still fit inside the same stall budget.
        if !selected.is_empty() && spent_us.saturating_add(candidate.turn.cost_us) > stall_us {
            continue;
        }
        spent_us = spent_us.saturating_add(candidate.turn.cost_us);
        selected.push(candidate);
    }
    // Every lane the budget reaches has its next rung. What is left of the
    // stall buys the same lanes' following rungs, first lane first: a rung
    // that runs here is one boundary (a decode step and the trip around it)
    // the joiner does not wait, and the decoders pay no more than the stall
    // the plan already allows. Only the charge is breadth first: the launch
    // list keeps a lane's slice together, so the first lane's following rungs
    // launch ahead of the second lane's next rung. A giant is background work
    // and keeps one launch.
    let mut turns: Vec<PrefillTurn> = Vec::with_capacity(selected.len());
    for candidate in &selected {
        turns.push(candidate.turn);
        if candidate.class == LaneClass::Giant {
            continue;
        }
        for window in candidate.ahead.iter().map_while(|window| *window) {
            let cost_us = leader
                .prefill_costs
                .price_us(window.tokens(), window.cost_us);
            if spent_us.saturating_add(cost_us) > stall_us {
                break;
            }
            spent_us = spent_us.saturating_add(cost_us);
            turns.push(PrefillTurn {
                slot: candidate.slot,
                start: window.start,
                end: window.end,
                tokens: window.tokens(),
                cost_us,
                class: candidate.class,
            });
        }
    }
    let selected = turns;
    let budget = WorkBudget {
        decode_rows: decoding_rows,
        runnable_joiners,
        prefill_tokens: selected.iter().map(|turn| turn.tokens).sum(),
        prefill_launches: selected.len(),
        stall_us,
        tbt_target_us: PREFILL_TBT_TARGET_US,
    };
    Ok(Some(StepWork {
        prefill: selected,
        ready,
        waiting,
        restage,
        stage_restore,
        classes,
        budget,
        drained: false,
    }))
}

fn plan_prefetch(
    reports: &[StepReport],
    leader: &StepReport,
    lanes: &SharedSlice<i64>,
) -> Option<PrefetchPlan> {
    let graph = leader.prefetch_graph.as_ref()?;
    if !reports.iter().all(|report| {
        report.prefetch_allowed && report.prefetch_graph.as_deref() == Some(graph.as_ref())
    }) {
        return None;
    }
    let mut all_match = true;
    let mut partial: Vec<i64> = Vec::new();
    for (idx, &slot) in lanes.iter().enumerate() {
        let ok = reports.iter().all(|report| {
            report.lanes.get(&slot).is_some_and(|lane| {
                lane.live && lane.prefetch && !lane.retire && !lane.pool_exhausted
            })
        });
        if ok {
            if !all_match {
                partial.push(slot);
            }
        } else if all_match {
            all_match = false;
            partial.reserve(lanes.len().saturating_sub(1));
            partial.extend_from_slice(&lanes[..idx]);
        }
    }
    if all_match {
        (!lanes.is_empty()).then(|| PrefetchPlan {
            graph: std::sync::Arc::clone(graph),
            slots: lanes.clone(),
        })
    } else {
        (!partial.is_empty()).then(|| PrefetchPlan {
            graph: std::sync::Arc::clone(graph),
            slots: SharedSlice::from(partial),
        })
    }
}

fn plan_cover(leader: &StepReport, lanes: &[i64]) -> Result<SharedSlice<CoverGroup>, CoverFailure> {
    if leader.cover.is_empty() {
        return Ok(SharedSlice::empty());
    }
    // Fast path for steady single-group waves: `lanes` is strictly ascending
    // (duplicate-free and verified present in `leader.lanes`), so byte-equality
    // with the sole group proves uniqueness, membership, and width bounds in
    // one slice compare without touching `SlotSet` or cloning.
    if let [group] = leader.cover.as_slice() {
        if !lanes.is_empty() && group.width >= lanes.len() && group.slots.as_slice() == lanes {
            return Ok(leader.cover.clone());
        }
    } else if !lanes.is_empty() {
        // Multi-group steady fast path: if every group is non-empty, valid-width,
        // and the concatenation of group slots equals `lanes` verbatim, every
        // invariant holds with zero allocations.
        let mut cursor = 0usize;
        let mut exact = true;
        for group in &leader.cover {
            let n = group.slots.len();
            if n == 0
                || group.width < n
                || cursor + n > lanes.len()
                || group.slots.as_slice() != &lanes[cursor..cursor + n]
            {
                exact = false;
                break;
            }
            cursor += n;
        }
        if exact && cursor == lanes.len() {
            return Ok(leader.cover.clone());
        }
    }
    let mut seen = SlotSet::default();
    let mut cover = Vec::with_capacity(leader.cover.len());
    let mut lane_cursor = 0usize;
    for (index, group) in leader.cover.iter().enumerate() {
        if group.slots.is_empty() {
            return Err(CoverFailure::EmptyGroup { index });
        }
        if group.width < group.slots.len() {
            return Err(CoverFailure::WidthBelowRows {
                index,
                width: group.width,
                rows: group.slots.len(),
            });
        }
        let mut slots = Vec::with_capacity(group.slots.len());
        for &slot in &group.slots {
            if !seen.insert(slot) {
                return Err(CoverFailure::DuplicateSlot { slot });
            }
            // Fast path: every slot in `lanes` was already verified present in
            // `leader.lanes`, and `cover` slots arrive in ascending `lanes`
            // order on steady steps.
            let in_planned = if lanes.get(lane_cursor) == Some(&slot) {
                lane_cursor += 1;
                true
            } else {
                lanes.binary_search(&slot).is_ok()
            };
            if in_planned {
                slots.push(slot);
            } else if !leader.lanes.contains_key(&slot) {
                // A slot the world retired at this boundary is in the leader's
                // report but not in the plan's lane set: drop the row, keep the
                // group (the lead's chosen width). A slot the leader never
                // reported has no lane to drop it from; that is a broken report.
                return Err(CoverFailure::UnreportedSlot { slot });
            }
        }
        if !slots.is_empty() {
            cover.push(CoverGroup {
                slots: SharedSlice::from(slots),
                width: group.width,
            });
        }
    }
    // A joining lane is in the plan's lane set but not in this step's decode
    // cover; the cover names the decoding rows, not every live lane.
    Ok(SharedSlice::from(cover))
}
