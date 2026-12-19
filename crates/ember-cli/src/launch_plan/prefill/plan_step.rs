//! The pure step planner: one report per rank in, one plan out.
use super::*;

/// Decide one step's plan from every rank's report.
///
/// Reports are in rank order; index 0 is the leader for every timing-derived
/// input. The lane rules are order-independent, so this function is also the
/// single-rank planner with a one-element slice.
pub(crate) fn plan_step(reports: &[StepReport]) -> StepPlan {
    let Some(leader) = reports.first() else {
        return StepPlan::default();
    };
    // A state-transfer refusal and a checkpoint refusal are world facts at
    // this boundary even when the reporting rank no longer names the lane as
    // live: the lane must retire (or lose its checkpoint) on every rank.
    // Fold every per-report scalar invariant in a single pass over `reports`.
    let mut restore_refused = BTreeSet::new();
    let mut checkpoints_refused = BTreeSet::new();
    let mut any_prefill = false;
    let mut prefetch_graph = leader.prefetch_graph.as_ref();
    let mut backing_pages: Option<u64> = None;
    let mut free_pages = Some(usize::MAX);
    let mask_limit = leader.mask_limit;
    let mut mask_mismatch: Option<usize> = None;
    let mut all_fallback = true;
    let mut first_fallback_true: Option<usize> = None;
    let prefill_priced = leader.prefill_priced;
    let mut prefill_priced_mismatch: Option<usize> = None;
    for (rank, report) in reports.iter().enumerate() {
        if !report.restore_refused.is_empty() {
            restore_refused.extend(report.restore_refused.iter().copied());
        }
        if !report.checkpoints_refused.is_empty() {
            checkpoints_refused.extend(report.checkpoints_refused.iter().copied());
        }
        any_prefill |= !report.prefill.is_empty();
        if let Some(graph) = prefetch_graph {
            if !report.prefetch_allowed || report.prefetch_graph.as_deref() != Some(graph.as_ref())
            {
                prefetch_graph = None;
            }
        }
        if let Some(pages) = report.backing_pages {
            backing_pages = Some(backing_pages.map_or(pages, |min| min.min(pages)));
        }
        free_pages = free_pages.and_then(|min| report.free_pages.map(|free| min.min(free)));
        if mask_mismatch.is_none() && report.mask_limit != mask_limit {
            mask_mismatch = Some(rank);
        }
        if report.fallback_round {
            if first_fallback_true.is_none() {
                first_fallback_true = Some(rank);
            }
        } else {
            all_fallback = false;
        }
        if prefill_priced_mismatch.is_none() && report.prefill_priced != prefill_priced {
            prefill_priced_mismatch = Some(rank);
        }
    }
    let fallback_mode = all_fallback;
    let fallback_mismatch = if all_fallback {
        None
    } else {
        first_fallback_true
    };
    let note_retire =
        |slot: i64, reason: RetireReason, retire: &mut BTreeMap<i64, RetireReason>| {
            match (retire.get(&slot).copied(), reason) {
                // A lane the world lost — on one rank or on every rank — is
                // never a quiet client retirement: the survivors must answer
                // with a typed frame, so a later, quieter reason cannot
                // replace it.
                (Some(RetireReason::Lost | RetireReason::Failed), _) => {}
                (_, reason) => {
                    retire.insert(slot, reason);
                }
            }
        };

    // The wave admission decision travels in the same plan, and it decides the
    // prefix the plan may name. Only the step-0 report carries a non-empty
    // admission; every later round decides an empty admission without cloning.
    let admission = plan_admission_by(reports, |report| &report.admission);
    let has_admission = !admission.restore.is_empty();

    let mut lanes_vec: Vec<i64> = Vec::new();
    let mut retire: BTreeMap<i64, RetireReason> = BTreeMap::new();
    let mut prefixes = SlotMap::with_capacity(leader.lanes.len());
    let mut arms = if leader
        .lanes
        .as_slice()
        .first()
        .is_some_and(|(_, lane)| lane.arm.is_some())
    {
        SlotMap::with_capacity(leader.lanes.len())
    } else {
        SlotMap::default()
    };
    let mut prefetch_slots_vec: Vec<i64> = Vec::new();
    let mut all_kept_prefetch = true;
    let mut finishing = false;
    let mut uniform_done = false;

    // Steady single-group waves carry the exact ordered slot slice in
    // `leader.cover[0].slots`. Reuse that `SharedSlice<i64>` directly for
    // `StepPlan::lanes` and `PrefetchPlan::slots` (zero heap allocations) when
    // every lane survives and matches in order.
    let reusable_slots: Option<&SharedSlice<i64>> = match leader.cover.as_slice() {
        [group] if !group.slots.is_empty() && group.slots.len() == leader.lanes.len() => {
            Some(&group.slots)
        }
        _ => None,
    };
    let mut reusing_slots = reusable_slots.is_some();
    let mut kept_count = 0usize;

    // Fast path: every rank reports the same lane keys (the steady decode
    // case). Walk every rank's contiguous sorted `SlotMap` slice by direct
    // index in one pass, avoiding `every_slot: BTreeSet`, per-slot `Vec`
    // allocations, and B-tree iterator state machines.
    if reports.len() <= 16
        && reports[1..]
            .iter()
            .all(|report| report.lanes.len() == leader.lanes.len())
    {
        let leader_entries = leader.lanes.as_slice();
        let peer_count = reports.len() - 1;
        let mut peer_slices: [&[(i64, LaneReport)]; 15] = [&[]; 15];
        for (dst, peer) in peer_slices.iter_mut().zip(&reports[1..]) {
            *dst = peer.lanes.as_slice();
        }
        let mut uniform = true;
        for (idx, &(slot, ref leader_lane)) in leader_entries.iter().enumerate() {
            let leader_lost = leader_lane.lost || !leader_lane.live;
            let mut any_lost = leader_lost;
            let mut all_lost = leader_lost;
            let mut any_pool_exhausted = leader_lane.pool_exhausted;
            let mut any_retire = leader_lane.retire;
            let first_cut_span = leader_lane.cut_span;
            let mut same_cut_span = true;
            let mut min_prefix = leader_lane.prefix_len;
            let first_arm = leader_lane.arm;
            let mut same_arm = first_arm.is_some();
            let mut all_prefetch = leader_lane.prefetch;
            finishing |= leader_lane.finished;

            for peer_slice in &peer_slices[..peer_count] {
                let (peer_slot, peer_lane) = &peer_slice[idx];
                if *peer_slot != slot {
                    uniform = false;
                    break;
                }
                finishing |= peer_lane.finished;
                let peer_lost = peer_lane.lost || !peer_lane.live;
                any_lost |= peer_lost;
                all_lost &= peer_lost;
                any_pool_exhausted |= peer_lane.pool_exhausted;
                any_retire |= peer_lane.retire;
                same_cut_span &= peer_lane.cut_span == first_cut_span;
                if peer_lane.prefix_len < min_prefix {
                    min_prefix = peer_lane.prefix_len;
                }
                same_arm &= peer_lane.arm == first_arm;
                all_prefetch &= peer_lane.prefetch;
            }
            if !uniform {
                break;
            }
            let retired_here = if !restore_refused.is_empty() && restore_refused.contains(&slot) {
                note_retire(slot, RetireReason::RestoreRefused, &mut retire);
                true
            } else if any_lost {
                note_retire(
                    slot,
                    if all_lost {
                        RetireReason::Failed
                    } else {
                        RetireReason::Lost
                    },
                    &mut retire,
                );
                true
            } else if any_pool_exhausted {
                note_retire(slot, RetireReason::PoolExhausted, &mut retire);
                true
            } else if any_retire {
                note_retire(
                    slot,
                    if first_cut_span != 0 && same_cut_span {
                        RetireReason::ClientWithCheckpoint(first_cut_span)
                    } else {
                        RetireReason::Client
                    },
                    &mut retire,
                );
                true
            } else if any_prefill {
                let mut held = false;
                let mut prefilling = 0usize;
                for report in reports {
                    if let Some(prefill) = report.prefill.get(&slot) {
                        held |= prefill.held;
                        prefilling += 1;
                    }
                }
                if !held && prefilling != 0 && prefilling != reports.len() {
                    retire.entry(slot).or_insert(RetireReason::Lost);
                    true
                } else {
                    false
                }
            } else {
                false
            };
            if retired_here {
                if reusing_slots {
                    reusing_slots = false;
                    if let Some(src) = reusable_slots {
                        lanes_vec.reserve(leader_entries.len().saturating_sub(1));
                        lanes_vec.extend_from_slice(&src[..kept_count]);
                    }
                }
                continue;
            }
            if reusing_slots {
                if reusable_slots.is_some_and(|src| src.get(kept_count) == Some(&slot)) {
                    kept_count += 1;
                } else {
                    reusing_slots = false;
                    lanes_vec.reserve(leader_entries.len());
                    if let Some(src) = reusable_slots {
                        lanes_vec.extend_from_slice(&src[..kept_count]);
                    }
                    lanes_vec.push(slot);
                    kept_count += 1;
                }
            } else {
                if lanes_vec.capacity() == 0 {
                    lanes_vec.reserve(leader_entries.len());
                }
                lanes_vec.push(slot);
                kept_count += 1;
            }
            let prefix = if has_admission {
                let key = LaneKey::new(leader.generation, slot as usize);
                match admission.restore(key) {
                    Some(Some(_)) | None => min_prefix,
                    Some(None) => 0,
                }
            } else {
                min_prefix
            };
            prefixes.insert(slot, prefix);
            if same_arm {
                if let Some(arm) = first_arm {
                    arms.insert(slot, arm);
                }
            }
            if prefetch_graph.is_some() {
                if all_prefetch {
                    if !all_kept_prefetch {
                        prefetch_slots_vec.push(slot);
                    }
                } else if all_kept_prefetch {
                    all_kept_prefetch = false;
                    let prev_kept = kept_count - 1;
                    if prev_kept > 0 {
                        prefetch_slots_vec.reserve(leader_entries.len().saturating_sub(1));
                        if reusing_slots {
                            if let Some(src) = reusable_slots {
                                prefetch_slots_vec.extend_from_slice(&src[..prev_kept]);
                            }
                        } else {
                            prefetch_slots_vec.extend_from_slice(&lanes_vec[..prev_kept]);
                        }
                    }
                }
            }
        }
        if uniform {
            for &slot in &restore_refused {
                note_retire(slot, RetireReason::RestoreRefused, &mut retire);
            }
            uniform_done = true;
        } else {
            lanes_vec.clear();
            reusing_slots = false;
            kept_count = 0;
            retire.clear();
            prefixes.clear();
            arms.clear();
            prefetch_slots_vec.clear();
            all_kept_prefetch = true;
            finishing = false;
        }
    }

    let (lanes, world_idle, prefetch) = if uniform_done {
        let lanes = if reusing_slots {
            if let Some(src) = reusable_slots.filter(|src| kept_count == src.len()) {
                src.clone()
            } else if let Some(src) = reusable_slots {
                SharedSlice::from(&src[..kept_count])
            } else {
                SharedSlice::empty()
            }
        } else {
            SharedSlice::from(lanes_vec)
        };
        let prefetch = prefetch_graph.and_then(|graph| {
            if all_kept_prefetch {
                (!lanes.is_empty()).then(|| PrefetchPlan {
                    graph: std::sync::Arc::clone(graph),
                    slots: lanes.clone(),
                })
            } else {
                (!prefetch_slots_vec.is_empty()).then(|| PrefetchPlan {
                    graph: std::sync::Arc::clone(graph),
                    slots: SharedSlice::from(prefetch_slots_vec),
                })
            }
        });
        (lanes, leader.lanes.is_empty(), prefetch)
    } else {
        let mut every_slot = BTreeSet::new();
        for report in reports {
            every_slot.extend(report.lanes.keys().copied());
        }
        lanes_vec.reserve(every_slot.len());
        for slot in every_slot {
            if !restore_refused.is_empty() && restore_refused.contains(&slot) {
                note_retire(slot, RetireReason::RestoreRefused, &mut retire);
                continue;
            }
            let mut missing = false;
            let mut any_lost = false;
            let mut all_lost = true;
            let mut any_pool_exhausted = false;
            let mut any_retire = false;
            let mut first_cut_span: Option<usize> = None;
            let mut same_cut_span = true;
            for report in reports {
                let Some(lane) = report.lanes.get(&slot) else {
                    missing = true;
                    break;
                };
                let is_lost = lane.lost || !lane.live;
                any_lost |= is_lost;
                all_lost &= is_lost;
                any_pool_exhausted |= lane.pool_exhausted;
                any_retire |= lane.retire;
                match first_cut_span {
                    None => first_cut_span = Some(lane.cut_span),
                    Some(first) => same_cut_span &= lane.cut_span == first,
                }
            }
            if missing {
                // One rank does not name the lane: the ranks that do must retire
                // it at this boundary, never launch a shape a peer cannot pair.
                note_retire(slot, RetireReason::Lost, &mut retire);
                continue;
            }
            if any_lost {
                note_retire(
                    slot,
                    if all_lost {
                        RetireReason::Failed
                    } else {
                        RetireReason::Lost
                    },
                    &mut retire,
                );
                continue;
            }
            if any_pool_exhausted {
                note_retire(slot, RetireReason::PoolExhausted, &mut retire);
                continue;
            }
            if any_retire {
                let first = first_cut_span.unwrap_or(0);
                note_retire(
                    slot,
                    if first != 0 && same_cut_span {
                        RetireReason::ClientWithCheckpoint(first)
                    } else {
                        RetireReason::Client
                    },
                    &mut retire,
                );
                continue;
            }
            lanes_vec.push(slot);
        }
        for &slot in &restore_refused {
            note_retire(slot, RetireReason::RestoreRefused, &mut retire);
        }
        lanes_vec.sort_unstable();
        if any_prefill {
            let mut partial = Vec::new();
            lanes_vec.retain(|slot| {
                let mut held = false;
                let mut prefilling = 0usize;
                for report in reports {
                    if let Some(prefill) = report.prefill.get(slot) {
                        held |= prefill.held;
                        prefilling += 1;
                    }
                }
                if held || prefilling == 0 || prefilling == reports.len() {
                    true
                } else {
                    partial.push(*slot);
                    false
                }
            });
            for slot in partial {
                retire.entry(slot).or_insert(RetireReason::Lost);
            }
        }
        let world_idle = reports.iter().all(|report| report.lanes.is_empty());
        for &slot in &lanes_vec {
            let mut min_prefix = usize::MAX;
            let mut first_arm: Option<SpecArm> = None;
            let mut same_arm = true;
            for (idx, report) in reports.iter().enumerate() {
                if let Some(lane) = report.lanes.get(&slot) {
                    if lane.prefix_len < min_prefix {
                        min_prefix = lane.prefix_len;
                    }
                    if idx == 0 {
                        first_arm = lane.arm;
                        same_arm = first_arm.is_some();
                    } else if lane.arm != first_arm {
                        same_arm = false;
                    }
                }
            }
            let reserved = if min_prefix == usize::MAX {
                0
            } else {
                min_prefix
            };
            let prefix = if has_admission {
                let key = LaneKey::new(leader.generation, slot as usize);
                match admission.restore(key) {
                    Some(Some(_)) | None => reserved,
                    Some(None) => 0,
                }
            } else {
                reserved
            };
            prefixes.insert(slot, prefix);
            if same_arm {
                if let Some(arm) = first_arm {
                    arms.insert(slot, arm);
                }
            }
        }
        finishing = reports.iter().any(|r| r.lanes.values().any(|l| l.finished));
        let lanes = SharedSlice::from(lanes_vec);
        let prefetch = plan_prefetch(reports, leader, &lanes);
        (lanes, world_idle, prefetch)
    };
    // The cover is built after the lane/retire decision: a row the world
    // retired at this boundary is not in `lanes`, so its group loses that row
    // instead of the whole cover being rejected. Any inconsistency left is a
    // typed refusal every rank receives (`StepPlan::failure`).
    let cover = plan_cover(leader, &lanes);
    let cover_failure = cover
        .as_ref()
        .err()
        .map(|error| StepFailure::Cover(error.clone()));
    let cover = cover.unwrap_or_default();
    // The prefill turns are chosen from the same reports and the plan's
    // prefixes. The cover is an input (its priced step time is what the
    // prefill budget may not stall), so this runs after `plan_cover`.
    let work = plan_work(reports, leader, &lanes, &prefixes, &cover);
    let (work, work_failure) = match work {
        Ok(work) => (work, None),
        Err(error) => (None, Some(StepFailure::Prefill(error))),
    };
    let mut failure = cover_failure.or(work_failure);
    // Retirement is world-agreed: drop the previous partition and let the
    // remaining cohort use the ordinary rule. A live peer with inconsistent
    // slots, generations or ceilings is different: the local old rule is not
    // necessarily the same on that peer. Refuse on every rank before dispatch.
    // The mask-off path allocates nothing here: the plan is the old dense
    // cover and never enters a wide/fallback decision.
    if let Some(rank) = mask_mismatch {
        failure.get_or_insert(StepFailure::ReportMode { rank });
    }
    if let Some(rank) = fallback_mismatch {
        failure.get_or_insert(StepFailure::ReportMode { rank });
    }
    if let Some(rank) = prefill_priced_mismatch {
        failure.get_or_insert(StepFailure::ReportMode { rank });
    }
    // If every rank retains more than the widest carried range even after
    // all retirements, no join outcome can make this decode eligible. Use the
    // control board and its dense cover without another rendezvous. Otherwise
    // a changing boundary needs #850's actual-set vote; a steady one already
    // has it. A lane that finished before this plan leaves the decode set at
    // the post-plan sweep as a retirement does, so no leader decision can
    // cover its boundary (#998: `WideState { rank: 0 }`, a world abort).
    let fallback_round = mask_limit != 0
        && !fallback_mode
        && (prefill_priced || !retire.is_empty() || finishing || any_prefill)
        && reports
            .iter()
            .any(|r| r.ready_decode.saturating_sub(retire.len()) <= mask_limit);
    let masked_decode = in_carried_wide_range(mask_limit, lanes.len());
    let (wide_round, legacy_round) = if fallback_round || !masked_decode {
        (None, None)
    } else if let Some(round) = leader
        .legacy_round
        .as_ref()
        .filter(|_| lanes.len() <= mask_limit)
    {
        let slots_ok = round.lanes.len() == lanes.len()
            && slots_set_eq_sorted(round.lanes.iter().map(|lane| lane.slot), &lanes);
        let verdict = match leader.wide.as_ref() {
            Some(wide) => legacy_round_admits_all(round, wide, reports),
            None => Err(0),
        };
        if slots_ok && verdict.is_ok() {
            (None, Some(std::sync::Arc::clone(round)))
        } else {
            let rank = verdict.err().unwrap_or(0);
            failure.get_or_insert(StepFailure::WideState { rank });
            (None, None)
        }
    } else if let Some(wide) = leader.wide_round.as_ref() {
        let slots_ok = slots_set_eq_sorted(wide.lanes.iter().map(|lane| lane.slot), &lanes);
        if slots_ok {
            if let Some(rank) = reports
                .iter()
                .position(|report| !wide_report_admits_partition(wide, report))
            {
                failure.get_or_insert(StepFailure::WideState { rank });
                (None, None)
            } else {
                (Some(std::sync::Arc::clone(wide)), None)
            }
        } else {
            failure.get_or_insert(StepFailure::WideState { rank: 0 });
            (None, None)
        }
    } else if lanes.len() >= 2 {
        // A steady masked boundary has two or more decode lanes and no exact
        // decision. Fail closed on this board; a second board would hide the
        // missing plan rather than agree one.
        failure.get_or_insert(StepFailure::WideState { rank: 0 });
        (None, None)
    } else {
        (None, None)
    };
    // The carried lone-lane round is the one speculative launch shape with no
    // partition behind it, so it is voted against every rank's ordered lane
    // facts the same way a wide partition is. A fallback boundary carries no
    // decision: its next board prices the actual lanes.
    let spec_round = if masked_decode && !fallback_round && lanes.len() == 1 {
        match (leader.spec_round.as_ref(), leader.wide.as_ref()) {
            (Some(round), Some(wide)) => {
                match spec_round_admits_all(round, wide, lanes[0], reports) {
                    Err(rank) => {
                        failure.get_or_insert(StepFailure::WideState { rank });
                        None
                    }
                    Ok(()) => Some(round.clone()),
                }
            }
            (Some(_), None) => {
                failure.get_or_insert(StepFailure::WideState { rank: 0 });
                None
            }
            (None, _) => None,
        }
    } else {
        leader.spec_round.clone()
    };
    StepPlan {
        generation: leader.generation,
        step: leader.step,
        lanes,
        prefixes,
        retire,
        prefetch,
        cover,
        failure,
        arm: leader.arm,
        arms,
        arm_reason: leader.arm_reason,
        arm_cohort: leader.arm_cohort,
        costs: leader.costs.clone(),
        round_costs: leader.round_costs.clone(),
        spec_round,
        wide_round,
        legacy_round,
        fallback_round,
        masked_decode,
        acceptance: leader.acceptance,
        backing_pages,
        free_pages,
        world_idle,
        admission,
        restore_refused,
        checkpoints_refused,
        work,
    }
}
