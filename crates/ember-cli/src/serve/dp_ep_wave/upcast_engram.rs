//! Engram lookahead preservation and next-rung arming for DP-EP up-cast
//! single-lane prefill rungs (`dp_ep_run_upcast_prefill_rung`).
//!
//! When DP-EP up-casts a lane's pending single-lane prefill rung onto a wider
//! world-elected graph (for example `prefill1024` -> `prefill4096`), two
//! Engram lookahead opportunities exist:
//! 1. If the lane already holds a deferred host gather
//!    (`PrearmedEngram::Gathered`) matching the exact immutable prompt window
//!    `(prompt_start, prompt_end)` and fitting within the wider graph's
//!    `engram_tokens` capacity, complete it directly via
//!    `launch_with_engram_packed_prearmed` (`complete_prefetch_for_tokens`,
//!    O(1) pinned-plane swap) instead of discarding it and falling back to a
//!    synchronous captured mailbox handshake.
//! 2. Immediately after launching the up-cast rung (before draining the CUDA
//!    stream), arm a deferred host lookahead for rung `k + 1` tagged with the
//!    exact sequence `finish_packed_lane_post_launch` will write via
//!    `bump_trailing_ladder_sequences` (`planned_next_seq.max(cohort_seq + 1)`),
//!    so rung `k + 1` hits lookahead whether it runs natively, up-cast, or in a
//!    packed prefill cohort.

use super::*;

/// Metadata for rung `k` and optional rung `k + 1` extracted from a lane's
/// pending single-lane prefill state before an up-cast launch.
pub(super) struct UpcastRungSpec {
    pub(super) is_mtp: bool,
    pub(super) prompt_start: usize,
    pub(super) prompt_end: usize,
    pub(super) sample: bool,
    pub(super) lane_seq: i64,
    pub(super) execution_rows: u64,
    pub(super) next_rung: Option<NextUpcastRung>,
}

/// Metadata for rung `k + 1` captured before launching an up-cast rung `k`.
pub(super) struct NextUpcastRung {
    pub(super) graph: String,
    pub(super) sequence: i64,
    pub(super) start: usize,
    pub(super) end: usize,
}

/// Extract rung `k` and optional rung `k + 1` metadata from `lane`'s pending
/// prefill ladder. Returns `None` if `lane` has no active single-lane rung.
pub(super) fn extract_upcast_rung(lane: &Live) -> Option<UpcastRungSpec> {
    if let Some(state) = lane.mtp_prefill.as_ref() {
        let report = state.reports.get(state.next)?;
        let next_rung = state.reports.get(state.next + 1).map(|r| NextUpcastRung {
            graph: r.graph.clone(),
            sequence: r.sequence,
            start: r.prompt_start,
            end: r.prompt_end,
        });
        return Some(UpcastRungSpec {
            is_mtp: true,
            prompt_start: report.prompt_start,
            prompt_end: report.prompt_end,
            sample: report.sample,
            lane_seq: report.sequence,
            execution_rows: state.execution_rows,
            next_rung,
        });
    }
    let state = lane.prefill.as_ref()?;
    let report = state.reports.get(state.next)?;
    let next_rung = state.reports.get(state.next + 1).map(|r| NextUpcastRung {
        graph: r.graph.clone(),
        sequence: r.sequence,
        start: r.prompt_start,
        end: r.prompt_end,
    });
    Some(UpcastRungSpec {
        is_mtp: false,
        prompt_start: report.prompt_start,
        prompt_end: report.prompt_end,
        sample: report.sample,
        lane_seq: report.sequence,
        execution_rows: 1,
        next_rung,
    })
}

/// Compute the exact sequence number `finish_packed_lane_post_launch` assigns
/// to rung `k + 1` via `bump_trailing_ladder_sequences` after rung `k` runs at
/// `cohort_seq`.
#[inline]
pub(super) fn upcast_next_rung_sequence(planned_next_seq: i64, cohort_seq: i64) -> i64 {
    planned_next_seq.max(cohort_seq.saturating_add(1))
}

/// Reset single-ladder assumptions on `lane` for an up-cast prefill rung and
/// move out any existing prearmed Engram state so early pre-launch errors drop
/// it cleanly without leaking prefetch slots or frames.
pub(super) fn take_lane_prearmed_for_upcast(lane: &mut Live) -> Option<PrearmedEngram> {
    let mut prearmed = None;
    if let Some(state) = lane.mtp_prefill.as_mut() {
        state.whole_ladder = false;
        prearmed = state.prearmed.take();
    }
    if let Some(state) = lane.prefill.as_mut() {
        state.whole_ladder = false;
        state.first_rung = None;
        let dense_prearmed = state.prearmed.take();
        if prearmed.is_none() {
            prearmed = dense_prearmed;
        }
    }
    prearmed
}

/// Drop any prearmed Engram arm stored on `lane` (used on post-launch failure
/// paths after the in-flight GPU rung has been drained).
pub(super) fn clear_lane_prearmed(lane: &mut Live, is_mtp: bool) {
    if is_mtp {
        if let Some(state) = lane.mtp_prefill.as_mut() {
            drop(state.prearmed.take());
        }
    } else if let Some(state) = lane.prefill.as_mut() {
        drop(state.prearmed.take());
    }
}

/// How a lane's prearmed host Engram gather can satisfy an up-cast or
/// `coexec_prefill` sub-chunk launch without re-gathering on the host.
pub(super) enum UpcastPrearmedPlan {
    /// Exact full window (`consumed_tokens == 0`) or exact remaining tail
    /// (`consumed_tokens > 0`). Completes and releases the prefetch slot.
    Exact(crate::engram_delivery::PendingPrefetch),
    /// Strict contiguous prefix of a non-CP gathered buffer (`end < orig_end`).
    /// Uploads `slice_tokens` via zero-copy direct-offset DMA and retains the
    /// buffer on `lane` for the remaining `[end .. orig_end)` window.
    PrefixSlice {
        pending: crate::engram_delivery::PendingPrefetch,
        slice_tokens: usize,
    },
}

/// Classify and extract a reusable host-gathered `PendingPrefetch` for an
/// up-cast or `coexec_prefill` sub-chunk launch.
///
/// Always consumes `prearmed.take()`, releasing any stale `Staged` arm or
/// mismatched `Gathered` arm before falling back to `launch_with_engram`.
pub(super) fn take_upcast_prearmed_plan(
    prearmed: &mut Option<PrearmedEngram>,
    consumes: bool,
    ids: &[u32],
    prompt_start: usize,
    prompt_end: usize,
    engram_tokens: usize,
    expected_cp_shard: Option<crate::engram_delivery::CpShardPlan>,
) -> Option<UpcastPrearmedPlan> {
    let armed = prearmed.take()?;
    if !consumes || prompt_start >= prompt_end || prompt_end > ids.len() {
        return None;
    }
    let live_tokens = prompt_end - prompt_start;
    if live_tokens == 0 || live_tokens > engram_tokens {
        return None;
    }
    match armed {
        PrearmedEngram::Gathered { pending, .. } => {
            match pending.matches_subslice(ids, prompt_start, prompt_end, expected_cp_shard)? {
                crate::engram_delivery::PrearmedSubsliceMatch::ExactRemaining => {
                    Some(UpcastPrearmedPlan::Exact(pending))
                }
                crate::engram_delivery::PrearmedSubsliceMatch::Prefix { slice_tokens } => {
                    Some(UpcastPrearmedPlan::PrefixSlice {
                        pending,
                        slice_tokens,
                    })
                }
            }
        }
        PrearmedEngram::Staged { .. } => None,
    }
}

/// Extract an exact-window reusable host-gathered `PendingPrefetch` (full
/// window or exact remaining tail; rejects strict prefix splits).
pub(super) fn take_upcast_prearmed_pending(
    prearmed: &mut Option<PrearmedEngram>,
    consumes: bool,
    ids: &[u32],
    prompt_start: usize,
    prompt_end: usize,
    engram_tokens: usize,
    expected_cp_shard: Option<crate::engram_delivery::CpShardPlan>,
) -> Option<crate::engram_delivery::PendingPrefetch> {
    match take_upcast_prearmed_plan(
        prearmed,
        consumes,
        ids,
        prompt_start,
        prompt_end,
        engram_tokens,
        expected_cp_shard,
    )? {
        UpcastPrearmedPlan::Exact(pending) => Some(pending),
        UpcastPrearmedPlan::PrefixSlice { .. } => None,
    }
}

/// Restore a partially-consumed non-CP `PendingPrefetch` onto `lane` for the
/// remaining sub-chunk / tail rung when its remaining window matches `next_rung`
/// exactly; drops `pending` cleanly otherwise.
pub(super) fn restore_retained_prefix_slice(
    lane: &mut Live,
    is_mtp: bool,
    cohort_seq: i64,
    next_rung: Option<&NextUpcastRung>,
    pending: crate::engram_delivery::PendingPrefetch,
) {
    let Some(next) = next_rung else {
        return;
    };
    if pending.remaining_window() != Some((next.start, next.end)) {
        return;
    }
    let dest = if is_mtp {
        lane.mtp_prefill.as_mut().map(|s| &mut s.prearmed)
    } else {
        lane.prefill.as_mut().map(|s| &mut s.prearmed)
    };
    if let Some(prearmed) = dest {
        *prearmed = Some(PrearmedEngram::Gathered {
            graph: next.graph.clone(),
            sequence: upcast_next_rung_sequence(next.sequence, cohort_seq),
            pending,
        });
    }
}

/// Scan `reports[start_idx..]` past contiguous non-consuming state-transfer
/// rungs (`prompt_start == prompt_end && !consumes(&r.graph)`, e.g.
/// intermediate `snapshot*` dual-checkpoint boundaries or `init*`/`restore*`
/// rungs), folding the exact post-bump monotonic sequence from `prev_seq`
/// matching `bump_trailing_ladder_sequences` (`min_seq = r.sequence.max(min_seq + 1)`).
///
/// When `prev_seq` is `None`, preserves each report's existing `r.sequence`
/// verbatim (used when no preceding rung bumped trailing sequences, such as
/// rank-local `restore1`/`snapshot1` bursts in `local_rungs.rs`).
pub(super) fn next_deferred_engram_after_transfers(
    reports: &[crate::contract_stage::Report],
    start_idx: usize,
    prev_seq: Option<i64>,
    mut consumes: impl FnMut(&str) -> bool,
) -> Option<NextUpcastRung> {
    let mut min_seq = prev_seq.map(|s| s.saturating_add(1));
    for report in reports.get(start_idx..)? {
        let seq = match min_seq {
            Some(ms) => {
                let bumped = report.sequence.max(ms);
                min_seq = Some(bumped.saturating_add(1));
                bumped
            }
            None => report.sequence,
        };
        if consumes(&report.graph) {
            if report.prompt_end > report.prompt_start && !report.pending_input {
                return Some(NextUpcastRung {
                    graph: report.graph.clone(),
                    sequence: seq,
                    start: report.prompt_start,
                    end: report.prompt_end,
                });
            }
            return None;
        }
        // Only skip pure non-consuming state transfers (`init*`, `restore*`,
        // `snapshot*`); stop fail-closed on any non-consuming prompt-bearing
        // rung (e.g. `vision*`, `audio*`, or unknown graph).
        if report.prompt_start != report.prompt_end || report.pending_input {
            return None;
        }
    }
    None
}

fn arm_next_rung_lookahead_inner(
    serving: &mut Serving,
    lane: &mut Live,
    is_mtp: bool,
    cohort_seq: i64,
    next_rung: Option<&NextUpcastRung>,
    skip_state_transfers: bool,
) -> Result<()> {
    let Some(next) = next_rung else {
        return Ok(());
    };
    let (target_graph, target_seq, target_start, target_end) =
        if serving.engram_consumes(&next.graph) {
            (
                next.graph.clone(),
                upcast_next_rung_sequence(next.sequence, cohort_seq),
                next.start,
                next.end,
            )
        } else if skip_state_transfers && next.start == next.end {
            // `next` is a non-consuming state transfer (e.g. an intermediate
            // `snapshot1` dual-checkpoint boundary at `state.next + 1`). Scan
            // past contiguous non-consuming state transfers in `lane`'s ladder
            // so the post-snapshot prefill chunk overlaps its Deferred host
            // Engram gather across both rung `k` and `snapshot1`.
            let reports_and_next = if is_mtp {
                lane.mtp_prefill
                    .as_ref()
                    .map(|s| (s.reports.as_slice(), s.next))
            } else {
                lane.prefill
                    .as_ref()
                    .map(|s| (s.reports.as_slice(), s.next))
            };
            let Some((reports, cur_next)) = reports_and_next else {
                return Ok(());
            };
            let start_idx = cur_next.saturating_add(1);
            let matches_next = reports
                .get(start_idx)
                .is_some_and(|r| r.graph == next.graph && r.sequence == next.sequence);
            if !matches_next {
                return Ok(());
            }
            let Some(after) =
                next_deferred_engram_after_transfers(reports, start_idx, Some(cohort_seq), |g| {
                    serving.engram_consumes(g)
                })
            else {
                return Ok(());
            };
            (after.graph, after.sequence, after.start, after.end)
        } else {
            return Ok(());
        };
    let dest = if is_mtp {
        lane.mtp_prefill.as_mut().map(|s| &mut s.prearmed)
    } else {
        lane.prefill.as_mut().map(|s| &mut s.prearmed)
    };
    let Some(prearmed) = dest else {
        return Ok(());
    };
    serving.prefetch_prefill_lookahead(
        &lane.ids,
        &target_graph,
        target_seq,
        target_start,
        target_end,
        false,
        prearmed,
    )
}

/// Arm deferred Engram host lookahead for rung `k + 1` while the up-cast rung
/// `k` runs on GPU, tagged with the exact sequence that
/// `bump_trailing_ladder_sequences` will write to `reports[k + 1]`.
pub(super) fn arm_next_rung_lookahead(
    serving: &mut Serving,
    lane: &mut Live,
    is_mtp: bool,
    cohort_seq: i64,
    next_rung: Option<&NextUpcastRung>,
) -> Result<()> {
    arm_next_rung_lookahead_inner(serving, lane, is_mtp, cohort_seq, next_rung, false)
}

/// Launch one staged up-cast prefill rung (reusing any matching host-gathered
/// `PrearmedEngram::Gathered` via `launch_with_engram_packed_prearmed`),
/// overlap rung `k + 1`'s deferred Engram gather while the GPU executes, and
/// unconditionally drain the stream + Engram ticket before returning.
#[allow(clippy::too_many_arguments)]
pub(super) fn launch_and_drain_upcast_rung(
    serving: &mut Serving,
    lane: &mut Live,
    spec: &UpcastRungSpec,
    graph: &str,
    exec: u64,
    cohort_seq: i64,
    rung_frame: usize,
    tokens: usize,
    mut raw_prearmed: Option<PrearmedEngram>,
    staged_owner: &mut super::super::mtp::wave_upload::PageableUploadOwner,
    enqueued_any: bool,
) -> Result<u64> {
    let (engram_tokens, engram_live) = if serving.engram_full() && serving.engram_consumes(graph) {
        let rows = match serving.engram_rows_for(graph) {
            Ok(rows) => rows,
            Err(error) => {
                serving.settle_abandoned_prefill_upload(staged_owner, enqueued_any);
                return Err(error);
            }
        };
        (rows, tokens.min(rows))
    } else {
        (0, 0)
    };
    let expected_cp_shard = serving.expected_cp_engram_shard(graph, engram_tokens, engram_live);
    let upcast_plan = take_upcast_prearmed_plan(
        &mut raw_prearmed,
        engram_tokens > 0,
        &lane.ids,
        spec.prompt_start,
        spec.prompt_end,
        engram_tokens,
        expected_cp_shard,
    );
    drop(raw_prearmed);
    // When rung `k` consumes its full deferred prefetch (`Exact`, so `k` sits
    // strictly ahead of `k + 1` on the FIFO `engram-<layer>-prefetch` worker
    // and will not contend for DRAM bandwidth), arm `k + 1`'s CPU-only host
    // lookahead before `launch_with_engram_packed_prearmed` enters
    // `LaunchGate::launch`'s synchronous `drain_graph()` epoch on peer-copy
    // graphs (#1236). `PrefixSlice` already owns `spec.next_rung`'s gathered
    // host bytes in its held prefetch slot, so it skips redundant re-arming.
    let prelaunched_lookahead =
        if matches!(upcast_plan, Some(UpcastPrearmedPlan::Exact(_))) && !lane.restore_refused() {
            match arm_next_rung_lookahead_inner(
                serving,
                lane,
                spec.is_mtp,
                cohort_seq,
                spec.next_rung.as_ref(),
                true,
            ) {
                Ok(()) => {
                    if spec.is_mtp {
                        lane.mtp_prefill
                            .as_ref()
                            .is_some_and(|s| s.prearmed.is_some())
                    } else {
                        lane.prefill.as_ref().is_some_and(|s| s.prearmed.is_some())
                    }
                }
                Err(error) => {
                    drop(upcast_plan);
                    clear_lane_prearmed(lane, spec.is_mtp);
                    serving.settle_abandoned_prefill_upload(staged_owner, enqueued_any);
                    return Err(error);
                }
            }
        } else {
            false
        };
    // Declared BEFORE `ticket` so even on unwind Rust drops `ticket` (running
    // `delivery.abort()`, syncing transfer streams) before `retained_slice`.
    let mut retained_slice: Option<crate::engram_delivery::PendingPrefetch> = None;
    let launch_began = std::time::Instant::now();
    let launch_res = match upcast_plan {
        Some(UpcastPrearmedPlan::Exact(pending)) => serving.launch_with_engram_packed_prearmed(
            exec,
            graph,
            cohort_seq,
            engram_tokens,
            pending,
        ),
        Some(UpcastPrearmedPlan::PrefixSlice {
            mut pending,
            slice_tokens,
        }) => {
            let res = serving.launch_with_engram_prefix_prearmed(
                exec,
                graph,
                cohort_seq,
                engram_tokens,
                &mut pending,
                slice_tokens,
            );
            if res.is_ok() {
                retained_slice = Some(pending);
            } else if serving.engram_staging_unproven() {
                std::mem::forget(pending);
            }
            res
        }
        None => serving.launch_with_engram(exec, graph, cohort_seq, engram_tokens, engram_live),
    };
    let ticket = match launch_res {
        Ok(ticket) => ticket,
        Err(error) => {
            if prelaunched_lookahead {
                clear_lane_prearmed(lane, spec.is_mtp);
            }
            serving.settle_abandoned_prefill_upload(staged_owner, enqueued_any);
            return Err(error);
        }
    };
    let host_return_shadow = serving.enqueue_host_return_shadow_uncredited();
    let lookahead_res = if !prelaunched_lookahead
        && retained_slice.is_none()
        && ticket.is_some()
        && !lane.restore_refused()
    {
        arm_next_rung_lookahead_inner(
            serving,
            lane,
            spec.is_mtp,
            cohort_seq,
            spec.next_rung.as_ref(),
            true,
        )
    } else {
        Ok(())
    };
    let sync_res = serving.sync_stream_watched(
        "dp-ep upcast prefill drain",
        super::stall::RoundShape::prefill(Some((rung_frame, lane.slot))),
    );
    if host_return_shadow {
        serving.finish_host_return_shadow();
    }
    let final_res = if ticket.is_some() {
        serving.finish_engram_after(sync_res)
    } else {
        sync_res
    };
    drop(ticket);
    if let Err(error) = final_res {
        if let Some(pending) = retained_slice.take() {
            if serving.engram_staging_unproven() {
                std::mem::forget(pending);
            }
        }
        clear_lane_prearmed(lane, spec.is_mtp);
        serving.settle_abandoned_prefill_upload(staged_owner, enqueued_any);
        return Err(error);
    }
    if let Some(pending) = retained_slice.take() {
        if !lane.restore_refused() {
            restore_retained_prefix_slice(
                lane,
                spec.is_mtp,
                cohort_seq,
                spec.next_rung.as_ref(),
                pending,
            );
        }
    }
    staged_owner.mark_drained();
    serving.prefill_upload_synced();
    if let Err(error) = lookahead_res {
        clear_lane_prearmed(lane, spec.is_mtp);
        return Err(error);
    }
    serving
        .metrics
        .phase
        .live_tokens()
        .record_prefill(tokens as u64);
    Ok(u64::try_from(launch_began.elapsed().as_micros()).unwrap_or(u64::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upcast_prearmed_reuses_exact_gathered_window_and_rejects_every_mismatch() {
        let ids: Vec<u32> = (100..2148).collect();
        let start = 0usize;
        let end = 1024usize;
        let fp = crate::engram_delivery::engram_window_fingerprint(&ids, start, end);

        // 1. Exact Gathered window planned for prefill1024 is reused on wider
        //    up-cast graph prefill4096 (`engram_tokens = 4096 >= 1024`).
        let mut armed = Some(PrearmedEngram::Gathered {
            graph: "prefill1024".to_string(),
            sequence: 7,
            pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                1024, 1024, &ids, start, end,
            ),
        });
        let reused = take_upcast_prearmed_pending(&mut armed, true, &ids, start, end, 4096, None);
        assert!(armed.is_none(), "prearmed slot must be consumed");
        let pending = reused.expect("matching Gathered window must be reused on up-cast");
        assert!(pending.matches_window(start, end, fp));

        // 2. Non-consuming target graph drops arm and returns None.
        let mut non_consuming = Some(PrearmedEngram::Gathered {
            graph: "prefill1024".to_string(),
            sequence: 7,
            pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                1024, 1024, &ids, start, end,
            ),
        });
        assert!(take_upcast_prearmed_pending(
            &mut non_consuming,
            false,
            &ids,
            start,
            end,
            4096,
            None
        )
        .is_none());
        assert!(non_consuming.is_none());

        // 3. Window span mismatch (`0..512` vs gathered `0..1024`) rejects fail-closed.
        let mut wrong_span = Some(PrearmedEngram::Gathered {
            graph: "prefill1024".to_string(),
            sequence: 7,
            pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                1024, 1024, &ids, start, end,
            ),
        });
        assert!(
            take_upcast_prearmed_pending(&mut wrong_span, true, &ids, 0, 512, 4096, None).is_none()
        );
        assert!(wrong_span.is_none());

        // 4. Token content mismatch (`prompt_hash` differs) rejects fail-closed.
        let mut altered_ids = ids.clone();
        altered_ids[42] ^= 1;
        let mut wrong_tokens = Some(PrearmedEngram::Gathered {
            graph: "prefill1024".to_string(),
            sequence: 7,
            pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                1024, 1024, &ids, start, end,
            ),
        });
        assert!(take_upcast_prearmed_pending(
            &mut wrong_tokens,
            true,
            &altered_ids,
            start,
            end,
            4096,
            None,
        )
        .is_none());
        assert!(wrong_tokens.is_none());

        // 5. Target graph narrower than live tokens (`engram_tokens < 1024`) rejects.
        let mut too_narrow = Some(PrearmedEngram::Gathered {
            graph: "prefill1024".to_string(),
            sequence: 7,
            pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                1024, 1024, &ids, start, end,
            ),
        });
        assert!(
            take_upcast_prearmed_pending(&mut too_narrow, true, &ids, start, end, 512, None)
                .is_none()
        );
        assert!(too_narrow.is_none());

        // 6. Staged (already H2D-queued for narrower graph) is dropped cleanly.
        let mut delivery = crate::engram_delivery::MailboxDelivery::empty_for_test();
        let guard = delivery.arm_for_test("prefill1024");
        let mut staged = Some(PrearmedEngram::Staged {
            graph: "prefill1024".to_string(),
            sequence: 7,
            guard,
        });
        assert!(
            take_upcast_prearmed_pending(&mut staged, true, &ids, start, end, 4096, None).is_none()
        );
        assert!(staged.is_none());

        // 7. CP Zig-Zag shard plan mismatch rejects fail-closed (both directions).
        let cp_ctx = crate::engram_delivery::CpEngramContext {
            rank: 0,
            world_size: 4,
            contract: ember_core::CpPrefillContract::new(4096, &[4], true).unwrap(),
        };
        let cp_plan =
            crate::engram_delivery::CpShardPlan::resolve(cp_ctx, "cp4_prefill4096", 4096, 1024)
                .expect("CP4 plan");
        let mut non_cp_armed = Some(PrearmedEngram::Gathered {
            graph: "prefill1024".to_string(),
            sequence: 7,
            pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                1024, 1024, &ids, start, end,
            ),
        });
        assert!(take_upcast_prearmed_pending(
            &mut non_cp_armed,
            true,
            &ids,
            start,
            end,
            4096,
            Some(cp_plan),
        )
        .is_none());
        let mut cp_armed = Some(PrearmedEngram::Gathered {
            graph: "cp4_prefill4096".to_string(),
            sequence: 7,
            pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                4096, 1024, &ids, start, end,
            )
            .with_cp_shard_for_test(Some(cp_plan)),
        });
        assert!(
            take_upcast_prearmed_pending(&mut cp_armed, true, &ids, start, end, 4096, None)
                .is_none()
        );
        let mut cp_armed_ok = Some(PrearmedEngram::Gathered {
            graph: "cp4_prefill4096".to_string(),
            sequence: 7,
            pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                4096, 1024, &ids, start, end,
            )
            .with_cp_shard_for_test(Some(cp_plan)),
        });
        assert!(take_upcast_prearmed_pending(
            &mut cp_armed_ok,
            true,
            &ids,
            start,
            end,
            4096,
            Some(cp_plan),
        )
        .is_some());
    }

    #[test]
    fn upcast_next_rung_sequence_matches_bump_trailing_ladder_sequences_and_hits_native_take() {
        let ids: Vec<u32> = (0..2048).collect();
        let make_report =
            |graph: &str, sequence: i64, start: usize, end: usize| crate::contract_stage::Report {
                graph: graph.to_string(),
                bytes: 0,
                skipped: Vec::new(),
                sequence,
                frame: 0,
                prompt_start: start,
                prompt_end: end,
                sample: false,
                pending_input: false,
                boundary: None,
            };

        // Case A: cohort_seq (25) > planned next_seq (12) -> bumped to 26.
        let cohort_seq = 25i64;
        let mut reports = vec![
            make_report("prefill1024", 11, 0, 1024),
            make_report("prefill1024", 12, 1024, 2048),
        ];
        let armed_seq = upcast_next_rung_sequence(reports[1].sequence, cohort_seq);
        assert_eq!(armed_seq, 26);

        let mut frame = ember_core::Frame {
            launches: 2,
            writes: Vec::new(),
            ..Default::default()
        };
        crate::serve::packed_prefill::bump_trailing_ladder_sequences(
            &mut frame,
            &mut reports,
            1,
            cohort_seq.saturating_add(1),
            16,
        );
        assert_eq!(reports[1].sequence, armed_seq);

        // Native `take_prearmed_engram` on rung `k + 1` hits with exact match!
        let mut prearmed = Some(PrearmedEngram::Gathered {
            graph: reports[1].graph.clone(),
            sequence: armed_seq,
            pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                1024, 1024, &ids, 1024, 2048,
            ),
        });
        assert!(Serving::take_prearmed_engram(
            &mut prearmed,
            true,
            &reports[1].graph,
            reports[1].sequence,
        )
        .is_some());

        // Case B: planned next_seq (40) > cohort_seq + 1 (26) -> preserved at 40.
        let mut reports_high = vec![
            make_report("prefill1024", 11, 0, 1024),
            make_report("prefill1024", 40, 1024, 2048),
        ];
        let armed_high = upcast_next_rung_sequence(reports_high[1].sequence, cohort_seq);
        assert_eq!(armed_high, 40);
        crate::serve::packed_prefill::bump_trailing_ladder_sequences(
            &mut frame,
            &mut reports_high,
            1,
            cohort_seq.saturating_add(1),
            16,
        );
        assert_eq!(reports_high[1].sequence, armed_high);
    }

    #[test]
    fn upcast_prearmed_plan_slices_non_cp_prefix_completes_tail_and_rejects_cp_and_drift() {
        let ids: Vec<u32> = (0..4096).collect();

        // 1. Fresh [0..4096) Gathered -> coexec_prefill1024 [0..1024) selects PrefixSlice.
        let mut armed = Some(PrearmedEngram::Gathered {
            graph: "prefill4096".to_string(),
            sequence: 1,
            pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                4096, 4096, &ids, 0, 4096,
            ),
        });
        match take_upcast_prearmed_plan(&mut armed, true, &ids, 0, 1024, 1024, None) {
            Some(UpcastPrearmedPlan::PrefixSlice { slice_tokens, .. }) => {
                assert_eq!(slice_tokens, 1024);
            }
            _ => panic!("expected PrefixSlice for [0..1024) out of [0..4096)"),
        }
        assert!(armed.is_none());

        // 2. Partially consumed (1024) -> [1024..2048) selects PrefixSlice;
        //    [2048..4096) with consumed=2048 selects Exact (final tail)!
        let mut mid = Some(PrearmedEngram::Gathered {
            graph: "prefill4096".to_string(),
            sequence: 2,
            pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                4096, 4096, &ids, 0, 4096,
            )
            .with_consumed_tokens_for_test(1024),
        });
        assert!(matches!(
            take_upcast_prearmed_plan(&mut mid, true, &ids, 1024, 2048, 1024, None),
            Some(UpcastPrearmedPlan::PrefixSlice {
                slice_tokens: 1024,
                ..
            })
        ));
        let mut tail = Some(PrearmedEngram::Gathered {
            graph: "prefill2048".to_string(),
            sequence: 3,
            pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                4096, 4096, &ids, 0, 4096,
            )
            .with_consumed_tokens_for_test(2048),
        });
        assert!(matches!(
            take_upcast_prearmed_plan(&mut tail, true, &ids, 2048, 4096, 2048, None),
            Some(UpcastPrearmedPlan::Exact(_))
        ));

        // 3. Non-contiguous start offset ([512..1024) when consumed == 0) fails closed.
        let mut non_contig = Some(PrearmedEngram::Gathered {
            graph: "prefill4096".to_string(),
            sequence: 1,
            pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                4096, 4096, &ids, 0, 4096,
            ),
        });
        assert!(
            take_upcast_prearmed_plan(&mut non_contig, true, &ids, 512, 1024, 1024, None).is_none()
        );

        // 4. Target graph narrower than slice_tokens fails closed.
        let mut narrow = Some(PrearmedEngram::Gathered {
            graph: "prefill4096".to_string(),
            sequence: 1,
            pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                4096, 4096, &ids, 0, 4096,
            ),
        });
        assert!(take_upcast_prearmed_plan(&mut narrow, true, &ids, 0, 1024, 512, None).is_none());

        // 5. CP-sharded [0..4096) NEVER allows prefix slicing (fails closed).
        let cp_ctx = crate::engram_delivery::CpEngramContext {
            rank: 0,
            world_size: 4,
            contract: ember_core::CpPrefillContract::new(4096, &[4], true).unwrap(),
        };
        let cp_plan =
            crate::engram_delivery::CpShardPlan::resolve(cp_ctx, "cp4_prefill4096", 4096, 4096)
                .unwrap();
        let mut cp_armed = Some(PrearmedEngram::Gathered {
            graph: "cp4_prefill4096".to_string(),
            sequence: 1,
            pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                4096, 4096, &ids, 0, 4096,
            )
            .with_cp_shard_for_test(Some(cp_plan)),
        });
        assert!(
            take_upcast_prearmed_plan(&mut cp_armed, true, &ids, 0, 1024, 1024, Some(cp_plan))
                .is_none()
        );
    }

    #[test]
    fn coexec_terminal_upcast_consumes_exact_tail_after_encoder_prefix() {
        let ids: Vec<u32> = (0..1112).collect();
        let (conn, _peer) = crate::serve::tests::pair();
        let mut lane = crate::serve::tests::test_live(conn);
        lane.ids = std::sync::Arc::new(ids);
        let mut state = crate::serve::tests::pending_prefill_ladder(512, 1112);
        state.reports[0].graph = "terminal_prefill1024".to_owned();
        state.reports[0].sample = true;
        state.prearmed = Some(PrearmedEngram::Gathered {
            graph: state.reports[0].graph.clone(),
            sequence: state.reports[0].sequence,
            pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                2048, 1112, &lane.ids, 0, 1112,
            )
            .with_consumed_tokens_for_test(512),
        });
        lane.prefill = Some(Box::new(state));

        let spec = extract_upcast_rung(&lane).unwrap();
        assert!(spec.sample);
        let mut arm = take_lane_prearmed_for_upcast(&mut lane);
        let plan = take_upcast_prearmed_plan(
            &mut arm,
            true,
            &lane.ids,
            spec.prompt_start,
            spec.prompt_end,
            1024,
            None,
        );
        let Some(UpcastPrearmedPlan::Exact(pending)) = plan else {
            panic!("terminal upcast must reuse the complete remaining gather");
        };
        assert_eq!(pending.remaining_window(), Some((512, 1112)));
    }

    #[test]
    fn restore_retained_prefix_slice_installs_exact_remainder_and_drops_mismatch() {
        let ids: Vec<u32> = (0..4096).collect();
        let (conn, _peer) = crate::serve::tests::pair();
        let mut lane = crate::serve::tests::test_live(conn);
        lane.ids = std::sync::Arc::new(ids.clone());
        lane.prefill = Some(Box::new(crate::serve::tests::pending_prefill_ladder(
            0, 4096,
        )));

        // After slicing [0..1024), remaining window is [1024..4096).
        let sliced =
            crate::engram_delivery::PendingPrefetch::for_window_test(4096, 4096, &ids, 0, 4096)
                .with_consumed_tokens_for_test(1024);
        let next = NextUpcastRung {
            graph: "prefill4096".to_string(),
            sequence: 12,
            start: 1024,
            end: 4096,
        };
        restore_retained_prefix_slice(&mut lane, false, 20, Some(&next), sliced);
        let prearmed = &mut lane.prefill.as_mut().unwrap().prearmed;
        // Native `take_prearmed_engram` matches exact (rem_graph, bumped_seq = 21)!
        let taken = Serving::take_prearmed_engram(prearmed, true, "prefill4096", 21)
            .expect("restored remainder must hit native take_prearmed_engram");
        match taken {
            PrearmedEngram::Gathered { pending, .. } => {
                assert_eq!(pending.remaining_window(), Some((1024, 4096)));
                assert!(pending.has_consumed_prefix());
            }
            PrearmedEngram::Staged { .. } => panic!("expected Gathered"),
        }

        // Mismatched next_rung end (e.g. [1024..2048) vs remaining [1024..4096)) fails closed.
        let sliced_mismatch =
            crate::engram_delivery::PendingPrefetch::for_window_test(4096, 4096, &ids, 0, 4096)
                .with_consumed_tokens_for_test(1024);
        let wrong_next = NextUpcastRung {
            graph: "prefill1024".to_string(),
            sequence: 12,
            start: 1024,
            end: 2048,
        };
        restore_retained_prefix_slice(&mut lane, false, 20, Some(&wrong_next), sliced_mismatch);
        assert!(
            lane.prefill.as_ref().unwrap().prearmed.is_none(),
            "mismatched remainder window must drop pending fail-closed"
        );
    }

    #[test]
    fn next_deferred_engram_after_transfers_skips_snapshot_barriers_and_matches_bumped_sequence() {
        let make_report =
            |graph: &str, sequence: i64, start: usize, end: usize| crate::contract_stage::Report {
                graph: graph.to_string(),
                bytes: 0,
                skipped: Vec::new(),
                sequence,
                frame: 0,
                prompt_start: start,
                prompt_end: end,
                sample: false,
                pending_input: false,
                boundary: None,
            };
        let consumes = |g: &str| g.starts_with("prefill") || g.starts_with("terminal_prefill");

        // 1. Intermediate `snapshot1` between two 4096-token chunks (`cohort_seq = 25 > 11`):
        //    must skip `snapshot1` and compute the exact sequence `bump_trailing_ladder_sequences`
        //    assigns to `reports[2]` (`27`), hitting native `take_prearmed_engram`.
        let mut reports = vec![
            make_report("prefill4096", 10, 0, 4096),
            make_report("snapshot1", 11, 4096, 4096),
            make_report("prefill4096", 12, 4096, 8192),
        ];
        let next = next_deferred_engram_after_transfers(&reports, 1, Some(25), consumes)
            .expect("must skip intermediate snapshot1 and find post-snapshot prefill4096");
        assert_eq!(next.graph, "prefill4096");
        assert_eq!(next.start, 4096);
        assert_eq!(next.end, 8192);
        assert_eq!(next.sequence, 27);

        let mut frame = ember_core::Frame {
            launches: 3,
            writes: Vec::new(),
            ..Default::default()
        };
        crate::serve::packed_prefill::bump_trailing_ladder_sequences(
            &mut frame,
            &mut reports,
            1,
            26,
            16,
        );
        assert_eq!(reports[1].sequence, 26);
        assert_eq!(reports[2].sequence, next.sequence);

        let ids: Vec<u32> = (0..8192).collect();
        let mut prearmed = Some(PrearmedEngram::Gathered {
            graph: next.graph.clone(),
            sequence: next.sequence,
            pending: crate::engram_delivery::PendingPrefetch::for_window_test(
                4096, 4096, &ids, next.start, next.end,
            ),
        });
        assert!(Serving::take_prearmed_engram(
            &mut prearmed,
            true,
            &reports[2].graph,
            reports[2].sequence,
        )
        .is_some());

        // 2. High pre-planned sequence (`40, 41 > cohort_seq + 1`): preserves `41`.
        let reports_high = vec![
            make_report("prefill4096", 10, 0, 4096),
            make_report("snapshot1", 40, 4096, 4096),
            make_report("prefill4096", 41, 4096, 8192),
        ];
        let next_high = next_deferred_engram_after_transfers(&reports_high, 1, Some(25), consumes)
            .expect("high planned sequence");
        assert_eq!(next_high.sequence, 41);

        // 3. `prev_seq = None` (rank-local state-transfer burst): skips chained
        //    `init1 -> restore1` and preserves existing `sequence = 12` verbatim.
        let burst_reports = vec![
            make_report("init1", 10, 0, 0),
            make_report("restore1", 11, 4096, 4096),
            make_report("prefill4096", 12, 4096, 8192),
        ];
        let burst_next = next_deferred_engram_after_transfers(&burst_reports, 0, None, consumes)
            .expect("burst next");
        assert_eq!(burst_next.sequence, 12);
        assert_eq!((burst_next.start, burst_next.end), (4096, 8192));

        // 4. Final trailing `snapshot1` returns `None`, and a non-consuming
        //    prompt-bearing rung (`vision_enc`) stops fail-closed (`None`).
        let trailing_snap = vec![
            make_report("terminal_prefill4096", 10, 0, 4096),
            make_report("snapshot1", 11, 4096, 4096),
        ];
        assert!(
            next_deferred_engram_after_transfers(&trailing_snap, 1, Some(10), consumes).is_none()
        );

        let with_vision = vec![
            make_report("init1", 10, 0, 0),
            make_report("vision_enc", 11, 0, 256),
            make_report("prefill4096", 12, 0, 4096),
        ];
        assert!(next_deferred_engram_after_transfers(&with_vision, 0, None, consumes).is_none());
    }
}
