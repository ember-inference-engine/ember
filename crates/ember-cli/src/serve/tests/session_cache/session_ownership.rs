//! Who owns a session's pages: the reuse conflicts, the snapshot and
//! suffix aliases, and the invalidations they publish.
use super::*;

/// Every rank keys, restores and grows the same continuation.
///
/// The mode namespace is a boot property, not a rank-local one, and no
/// leased page id enters the key: four ranks that ran the same conversation
/// must agree on the stored span, the restore span, the grown span, the
/// extension count and the domain digest. A disagreement here would be a
/// rank-dependent cache identity, which is exactly what the plan-owned
/// restore cannot tolerate.
#[test]
fn four_ranks_store_restore_and_grow_the_same_continuation() {
    const RANKS: usize = 4;
    let outcomes = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|_| {
                scope.spawn(|| {
                    let page = 16usize;
                    let mut serving = pooled_hit_serving(page, 4);
                    declare_restore_graph(&mut serving);
                    serving.mtp = true;
                    let first: Vec<u32> = (0..80).collect();
                    let store = serving.mtp_store_boundary(
                        first.len(),
                        synthetic_span(first.len(), page),
                        0,
                        serving.prefix_exact(false),
                    );
                    let _lease = store_pooled_entry(
                        &mut serving,
                        first[..store].to_vec(),
                        1,
                        store,
                        8,
                        StateArm::Dense,
                    );
                    let grown: Vec<u32> = (0..96).collect();
                    let admission = serving
                        .prefix_admit(
                            PrefixRoute::ChatCompletions,
                            &[],
                            0,
                            &grown,
                            8,
                            false,
                            false,
                            &[],
                            false,
                            PrefixOwnership::Single,
                            0,
                            true,
                        )
                        .expect("the continuation admits");
                    let boundary = serving.mtp_store_boundary(
                        grown.len(),
                        synthetic_span(grown.len(), page),
                        admission.resume.prefix_len,
                        serving.prefix_exact(false),
                    );
                    let mut suffix = serving
                        .kv_pool
                        .as_ref()
                        .expect("pool")
                        .lease(4)
                        .expect("suffix pages");
                    let mut lane_pages = serving.cached[0].pages.clone();
                    lane_pages.extend(suffix.pages().iter().take(1).map(|page| *page as i32));
                    serving.prefix_finish_hit_session(
                        admission.ticket,
                        admission.resume.prefix_len,
                        admission.resume.prefix_slot,
                        admission.resume.snapshot_slot,
                        &grown,
                        boundary,
                        synthetic_span(grown.len(), page),
                        &lane_pages,
                        Some(&mut suffix),
                        false,
                        false,
                        crate::prefix_cache::StateArm::Dense,
                    );
                    (
                        store,
                        admission.resume.prefix_len,
                        boundary,
                        serving.cached[0].key.span(),
                        serving.cached[0].key.domain_digest(),
                        serving.metrics.session_extensions,
                    )
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("rank"))
            .collect::<Vec<_>>()
    });
    assert_eq!(outcomes[0].0, 64, "every rank stored the last whole page");
    assert_eq!(outcomes[0].1, 64, "every rank restored that page");
    assert_eq!(
        outcomes[0].2, 80,
        "every rank snapshotted the grown boundary"
    );
    assert_eq!(outcomes[0].5, 1, "every rank extended once");
    for (rank, outcome) in outcomes.iter().enumerate().skip(1) {
        assert_eq!(
            *outcome, outcomes[0],
            "rank {rank} disagrees about the continuation's identity or span"
        );
    }
}

/// If the ladder wrote the reused row but the finalizer could not commit
/// the extension, the row holds a longer endpoint than the entry advertises.
/// The entry is invalidated instead of leaving a checkpoint every next turn
/// must have refused and demoted.
#[test]
fn a_refused_extension_on_a_reused_row_invalidates_the_entry() {
    let page = 16usize;
    let mut serving = pooled_hit_serving(page, 4);
    let tokens: Vec<u32> = (0..64).collect();
    let _lease = store_pooled_entry(&mut serving, tokens, 1, 64, 8, StateArm::Dense);
    let continuation: Vec<u32> = (0..96).collect();
    let admission = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &continuation,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("the continuation admits");
    assert_eq!(admission.resume.snapshot_slot, 1);
    let entry_pages = serving.cached[0].pages.clone();
    let mut suffix = serving
        .kv_pool
        .as_ref()
        .expect("pool")
        .lease(4)
        .expect("suffix pages");
    let mut lane_pages = entry_pages;
    lane_pages.extend(suffix.pages().iter().take(1).map(|page| *page as i32));

    let grown: Vec<u32> = (0..96).collect();
    // The row was written at 80, but the store rule refuses a boundary past
    // the request's reproduced prefix: the extension cannot commit.
    serving.prefix_finish_hit_session(
        admission.ticket,
        admission.resume.prefix_len,
        admission.resume.prefix_slot,
        admission.resume.snapshot_slot,
        &grown,
        80,
        64,
        &lane_pages,
        Some(&mut suffix),
        false,
        false,
        crate::prefix_cache::StateArm::Dense,
    );
    assert!(serving.cached.is_empty(), "the stale entry is gone");
    assert_eq!(serving.metrics.session_extension_refusals, 1);
    assert_eq!(serving.metrics.session_row_reuse_invalidations, 1);
    assert_eq!(serving.prefix_hook.metrics().invalidations, 1);
}

/// B1: the first hit's split snapshot rewrites its entry's own row. A
/// second same-lineage request in the same wave must not attach as a shared
/// reader and restore the old span from that row while it is being moved;
/// it is admitted as a miss instead. On `e8f76a6d` the second admission is
/// a shared hit whose `prefix_slot` is the first hit's destination.
#[test]
fn a_second_same_lineage_hit_is_a_miss_while_the_first_reuses_the_row() {
    let page = 16usize;
    let mut serving = pooled_hit_serving(page, 4);
    let tokens: Vec<u32> = (0..64).collect();
    let _lease = store_pooled_entry(&mut serving, tokens, 1, 64, 8, StateArm::Dense);
    let continuation: Vec<u32> = (0..96).collect();

    let first = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &continuation,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("the first continuation admits");
    assert_eq!(first.resume.prefix_len, 64);
    assert_eq!(first.resume.prefix_slot, 1);
    assert_eq!(
        first.resume.snapshot_slot, 1,
        "the first hit owns the row for its split snapshot"
    );
    assert!(
        serving.cached[0].row_reuse_inflight,
        "the row is in flight until the extension commits"
    );
    assert!(
        !serving.cached[0].may_share_reader(),
        "a second reader may not restore from a row this hit is rewriting"
    );

    let second = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            1,
            &continuation,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("the second continuation still admits, as a miss");
    assert_eq!(
        second.resume.prefix_len, 0,
        "the second request cannot restore the span the first is overwriting"
    );
    assert_eq!(
        second.view.expect("the miss reports a view").reason,
        "in_use",
        "the second request is refused the pinned, row-moving entry"
    );
    assert_ne!(
        first.resume.snapshot_slot, second.resume.prefix_slot,
        "no request may read the first hit's destination row"
    );
    assert_ne!(
        first.resume.snapshot_slot, second.resume.snapshot_slot,
        "the second request gets a fresh destination row"
    );
    assert_eq!(serving.metrics.session_row_reuses, 1);
    assert_eq!(
        serving.metrics.session_shared_reads, 0,
        "the row-moving hit is exclusive"
    );
}

/// B2: a client-gone/wave abandon after a reuse hit never reaches the
/// finalizer that commits the extension. The entry's own row may already
/// hold the split snapshot, so the entry must be invalidated, not left
/// advertising the old key over the moved row.
#[test]
fn an_abandoned_reuse_hit_invalidates_the_entry() {
    let page = 16usize;
    let mut serving = pooled_hit_serving(page, 4);
    let tokens: Vec<u32> = (0..64).collect();
    let _lease = store_pooled_entry(&mut serving, tokens, 1, 64, 8, StateArm::Dense);
    let continuation: Vec<u32> = (0..96).collect();
    let admission = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &continuation,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("the continuation admits");
    assert_eq!(admission.resume.snapshot_slot, 1);

    serving.prefix_abandon(
        admission.ticket,
        admission.resume.prefix_slot,
        admission.resume.snapshot_slot,
    );
    assert!(
        serving.cached.is_empty(),
        "an abandoned row-moving hit must not leave the entry behind"
    );
    assert_eq!(serving.metrics.session_row_reuse_invalidations, 1);
    assert_eq!(serving.prefix_hook.metrics().invalidations, 1);
    assert!(serving.reserved_snapshots.is_empty());
}

/// B2, wave-release arm: `release_lane_admissions` is the failed-wave path
/// (`abandon_wave`), which only returns pins and reservations. A lane whose
/// snapshot reused its entry's own row must take the entry with it.
#[test]
fn a_wave_release_of_a_reuse_hit_invalidates_the_entry() {
    let page = 16usize;
    let mut serving = pooled_hit_serving(page, 4);
    let tokens: Vec<u32> = (0..64).collect();
    let _lease = store_pooled_entry(&mut serving, tokens, 1, 64, 8, StateArm::Dense);
    let continuation: Vec<u32> = (0..96).collect();
    let admission = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &continuation,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("the continuation admits");
    let mut lane = test_live(pair().0);
    lane.resume = admission.resume;
    lane.prefix_ticket = admission.ticket;
    lane.cache_boundary = 80;
    let mut lives = [lane];

    release_lane_admissions(
        &mut lives,
        &mut serving.cached,
        &mut serving.reserved_snapshots,
        &mut serving.prefix_hook,
        &mut serving.metrics,
    );
    assert!(
        serving.cached.is_empty(),
        "the failed wave's row-moving lane invalidates its source entry"
    );
    assert_eq!(serving.metrics.session_row_reuse_invalidations, 1);
    assert_eq!(serving.prefix_hook.metrics().invalidations, 1);
    assert!(serving.reserved_snapshots.is_empty());
}

/// B2, local refused-snapshot arm: on a single-rank or one-device boot the
/// package refusing the split snapshot ends the lane in
/// `refuse_batch_state_transfer`. The row-moving entry is poisoned at the
/// decision, but its lease is held until the ended lane's release retires
/// it (the lane may still own the staged pages at that point). The
/// cross-rank arm keeps the lane alive and follows the same hold.
#[test]
fn a_refused_snapshot_on_a_reused_row_invalidates_the_entry() {
    use crate::contract_stage::kind;
    use ember_core::completion::StateTransferFault;

    let page = 16usize;
    let mut serving = pooled_hit_serving(page, 4);
    let tokens: Vec<u32> = (0..64).collect();
    let _lease = store_pooled_entry(&mut serving, tokens, 1, 64, 8, StateArm::Dense);
    let continuation: Vec<u32> = (0..96).collect();
    let admission = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &continuation,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("the continuation admits");
    assert_eq!(admission.resume.snapshot_slot, 1);
    let (conn, client) = pair();
    let mut lane = test_live(conn);
    lane.resume = admission.resume;
    lane.prefix_ticket = admission.ticket;
    lane.ids = continuation.into();
    lane.cache_boundary = 80;
    let refusal = StateTransferRefusal::Mismatch(StateTransferFault::Consumed {
        recorded: 64,
        expected: 80,
    });
    let action = serving
        .refuse_batch_state_transfer(
            &mut lane,
            &transfer_report("snapshot1", 7, Some(80)),
            kind::SNAPSHOT,
            refusal,
        )
        .expect("the refusal decision cannot fail");
    assert_eq!(action, BatchTransferAction::Ended);
    assert!(lane.done && lane.stopped);
    assert_eq!(
        serving.cached.len(),
        1,
        "the entry's pages stay while the ended lane still pins them"
    );
    assert!(
        serving.cached[0].poisoned,
        "the refused row's entry is never selectable again"
    );
    assert_eq!(serving.metrics.session_row_reuse_invalidations, 1);
    assert_eq!(
        serving.prefix_hook.metrics().invalidations,
        0,
        "the release has not run yet"
    );
    // The production caller finalizes the ended lane. That release is what
    // drops the poisoned entry and returns its pages.
    lane.done = true;
    let mut first_error = None;
    assert!(serving.finish_lane(lane, &mut first_error).is_none());
    assert!(
        first_error.is_some(),
        "the lane answers its typed state-transfer refusal"
    );
    assert!(
        serving.cached.is_empty(),
        "the ended lane's release retires the poisoned entry"
    );
    assert_eq!(serving.prefix_hook.metrics().invalidations, 1);
    let _ = read_reply(client);
}

/// B2, finalizer arm: a refused snapshot clears `cache_boundary` to 0, so
/// the finalizer's `attempted` is false. It must still fail closed for a
/// reuse hit whose row the snapshot may have moved.
#[test]
fn a_reuse_hit_with_no_committed_checkpoint_invalidates_at_finish() {
    let page = 16usize;
    let mut serving = pooled_hit_serving(page, 4);
    let tokens: Vec<u32> = (0..64).collect();
    let _lease = store_pooled_entry(&mut serving, tokens, 1, 64, 8, StateArm::Dense);
    let continuation: Vec<u32> = (0..96).collect();
    let admission = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &continuation,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("the continuation admits");
    assert_eq!(admission.resume.snapshot_slot, 1);
    let entry_pages = serving.cached[0].pages.clone();
    let mut suffix = serving
        .kv_pool
        .as_ref()
        .expect("pool")
        .lease(4)
        .expect("suffix pages");
    let mut lane_pages = entry_pages;
    lane_pages.extend(suffix.pages().iter().take(1).map(|page| *page as i32));

    serving.prefix_finish_hit_session(
        admission.ticket,
        admission.resume.prefix_len,
        admission.resume.prefix_slot,
        admission.resume.snapshot_slot,
        &continuation,
        0,
        96,
        &lane_pages,
        Some(&mut suffix),
        false,
        false,
        crate::prefix_cache::StateArm::Dense,
    );
    assert!(
        serving.cached.is_empty(),
        "no checkpoint committed, so the entry may not stay advertised"
    );
    assert_eq!(serving.metrics.session_row_reuse_invalidations, 1);
    assert_eq!(serving.prefix_hook.metrics().invalidations, 1);
}

/// B4: a cross-rank refused split snapshot must not drop the reuse hit's
/// entry while the lane keeps decoding. The entry's lease backs the prefix
/// ids in the lane's staged page table, so releasing it at the decision
/// returns those ids to the pool and zeroes the tag the next decode checks.
/// The entry stays pinned and flagged through the plan step; the finalizer
/// invalidates it when the lane retires, and only then do the pages return.
#[test]
fn a_cross_rank_refused_reuse_snapshot_holds_the_pages_until_the_lane_retires() {
    use crate::contract_stage::kind;
    use ember_core::completion::RecordHeader;

    const PAGE: usize = 16;
    const PROMPT: usize = 64;
    const BOUNDARY: usize = 80;
    const SEQUENCE: i64 = 7;
    const GENERATION: i64 = 4;

    let mut serving = pooled_hit_serving(PAGE, 8);
    serving.world = true;
    serving.rank = 0;
    serving.test_world = Some(
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(2))
            .expect("a two-rank test world"),
    );
    serving
        .contracts
        .model
        .graphs
        .push(transfer_graph("snapshot1", kind::SNAPSHOT));

    let tokens: Vec<u32> = (0..PROMPT as u32).collect();
    let entry_tail = store_pooled_entry(&mut serving, tokens, 1, PROMPT, 8, StateArm::Dense);
    let continuation: Vec<u32> = (0..96).collect();
    let admission = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &continuation,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("the continuation admits");
    assert_eq!(admission.resume.prefix_len, PROMPT);
    assert_eq!(admission.resume.prefix_slot, 1);
    assert_eq!(
        admission.resume.snapshot_slot, 1,
        "the hit reuses its own row"
    );
    let entry_pages = serving.cached[0].pages.clone();
    let entry_tag = serving.cached[0]
        .lease
        .as_ref()
        .expect("the entry owns its prefix pages")
        .tag();

    // Stage exactly what production stages for a hit: the entry's prefix
    // ids followed by the lane's own suffix lease. `stage_batch` captures
    // the entry's tag on the lane, which is what the decode checks.
    let (conn, client) = pair();
    let mut lane = test_live(conn);
    lane.slot = 0;
    lane.ids = continuation.into();
    lane.resume = transfer_resume(PROMPT, GENERATION);
    lane.resume.prefix_slot = 1;
    lane.resume.snapshot_slot = 1;
    lane.prefix_ticket = admission.ticket;
    let suffix = serving
        .kv_pool
        .as_ref()
        .expect("pool")
        .lease(2)
        .expect("suffix pages");
    let mut lane_pages = entry_pages.clone();
    lane_pages.extend(suffix.pages().iter().map(|page| *page as i32));
    lane.pages = lane_pages;
    lane.pool_lease = Some(suffix);
    serving
        .stage_batch(std::slice::from_mut(&mut lane))
        .expect("the hit stages its entry's prefix and its own suffix");
    assert_eq!(
        lane.prefix_tag, entry_tag,
        "the lane captured the entry's page epoch"
    );
    assert_eq!(
        lane.pages[..PROMPT / PAGE],
        entry_pages[..],
        "the staged prefix ids are the entry's"
    );

    let pool = serving.kv_pool.clone().expect("pool");
    let free_before = pool.free_pages();
    // The split snapshot staged 80 tokens but its completion row reports
    // the old 64-token endpoint: the package's consumed predicate refuses
    // it on this rank.
    serving
        .scripted
        .as_mut()
        .expect("a replay serving")
        .prefill_rows
        .push((
            1,
            lane.slot,
            RecordHeader {
                generation: GENERATION,
                sequence: SEQUENCE,
                consumed: PROMPT as i64,
                generated: 0,
                sampled: -1,
                status: 2,
                error: 0,
                reserved: 0,
            },
        ));
    let mut state = PrefillState {
        frame: ember_core::Frame::default(),
        local_launches: Default::default(),
        reports: vec![
            transfer_report("init1", SEQUENCE, None),
            transfer_report("snapshot1", SEQUENCE, Some(BOUNDARY)),
        ],
        next: 2,
        first_rung: None,
        sentinel_staged: true,
        cohort: 1,
        prearmed: None,
        whole_ladder: true,
        staging: Default::default(),
        page_table_window_len: 0,
        virtual_transfers: Default::default(),
    };
    let mut launched = false;
    let stop = serving
        .prefill_launch(&mut lane, &mut state, 1, &mut launched)
        .expect("a refused checkpoint continues the ladder");
    assert!(
        !stop,
        "the lane keeps decoding after the refused checkpoint"
    );
    assert!(
        lane.failure.is_none() && !lane.done,
        "the request is not refused"
    );
    assert_eq!(
        lane.cache_boundary, 0,
        "the refused row names no checkpoint"
    );
    assert!(
        lane.sink.holds(LaneFact::CheckpointRefused),
        "the step report must carry the checkpoint refusal"
    );
    // The decision marks the entry unusable but must not release its pages:
    // the lane is still decoding from them. The poisoned entry stays
    // resident until this lane's release retires it.
    assert_eq!(
        serving.cached.len(),
        1,
        "the entry stays resident while the lane decodes"
    );
    assert!(
        serving.cached[0].poisoned,
        "the refused row's entry is never selectable again"
    );
    assert_eq!(
        serving.metrics.session_row_reuse_invalidations, 1,
        "the decision counts the reuse invalidation once"
    );
    assert_eq!(
        pool.free_pages(),
        free_before,
        "the decision may not return a live lane's pages"
    );

    // The next ordered step plan clears the boundary on every rank and
    // spends the fact. It must neither drop the entry nor return its lease.
    let mut plan = crate::launch_plan::StepPlan::default();
    plan.checkpoints_refused.insert(lane.slot);
    serving.apply_planned_refusals(&plan, std::slice::from_mut(&mut lane), &mut []);
    assert_eq!(lane.cache_boundary, 0);
    assert_eq!(
        serving.cached.len(),
        1,
        "the entry stays resident while the lane decodes"
    );
    assert!(
        serving.cached[0].in_use
            && serving.cached[0].row_reuse_inflight
            && serving.cached[0].poisoned,
        "the entry is still pinned, flagged and inadmissible"
    );
    assert_eq!(
        serving.metrics.session_row_reuse_invalidations, 1,
        "the plan step does not count the same reuse twice"
    );
    assert_eq!(
        pool.free_pages(),
        free_before,
        "no page may return to the pool under a live lane"
    );

    // The lane's next decode: every staged id still carries the tag this
    // launch captured. A re-leased prefix page would report tag 0.
    let (prefix_tag, lease_tag) = serving.dense_row_tags(&lane);
    let inflight = DenseInflight {
        sequence: SEQUENCE,
        frame: 0,
        slots: vec![lane.slot],
        generations: vec![lane.resume.generation],
        prefix_tags: vec![prefix_tag],
        lease_tags: vec![lease_tag],
        event: None,
        timeline: None,
        engram: None,
        staged: None,
        plan_us: 0,
        stage_us: 0,
        build_us: 0,
        launch_us: 0,
    };
    let (checks, _) = collect_page_tag_checks(PAGE, &inflight, std::slice::from_ref(&lane))
        .expect("the staged row has a tag check");
    let checks: Vec<_> = checks.collect();
    assert_eq!(checks.len(), lane.pages.len());
    assert!(
        pool.verify_all(&checks).is_empty(),
        "a staged page changed owner while the lane was live"
    );
    let mut commit = vec![true];
    serving
        .fail_tag_mismatched_rows(&inflight, std::slice::from_mut(&mut lane), &mut commit)
        .expect("the decode check runs");
    assert!(
        commit[0] && lane.failure.is_none() && !lane.done,
        "the decode check must not refuse the live lane"
    );

    // The pool never hands the lane's ids out: lease every remaining free
    // page and prove none is in the staged table.
    let stolen = pool
        .lease(pool.free_pages())
        .expect("the rest of the pool is free");
    let owned: std::collections::BTreeSet<i32> = lane.pages.iter().copied().collect();
    assert!(
        stolen
            .pages()
            .iter()
            .all(|page| !owned.contains(&(*page as i32))),
        "a live lane's staged page was re-leasable"
    );
    drop(stolen);

    // Retire the lane through the real finalizer. Only now may the entry
    // go, returning its prefix lease; the lane's suffix lease returns too.
    lane.done = true;
    let mut first_error = None;
    assert!(
        serving.finish_lane(lane, &mut first_error).is_none(),
        "no pending world fact"
    );
    assert!(first_error.is_none());
    assert!(
        serving.cached.is_empty(),
        "retirement invalidates the moved-row entry"
    );
    assert_eq!(serving.metrics.session_row_reuse_invalidations, 1);
    assert_eq!(
        serving.prefix_hook.metrics().invalidations,
        1,
        "the entry is removed exactly once"
    );
    assert_eq!(serving.metrics.prefix_refused_snapshots, 1);
    assert_eq!(serving.prefix_hook.open_tickets(), 0);
    assert_eq!(
        pool.free_pages(),
        free_before + entry_pages.len() + 2,
        "the entry's prefix lease and the lane's suffix lease return at retirement"
    );
    assert!(!read_reply(client).is_empty(), "the lane answered");
    drop(entry_tail);
}

/// A confirmed hit that launched no split snapshot never moved the entry's
/// row, so it must clear the in-flight marker and leave the entry reusable.
/// The marker exists to exclude a second reader only while the row is
/// actually being rewritten.
#[test]
fn a_confirmed_hit_without_a_snapshot_clears_the_reuse_marker() {
    let page = 16usize;
    let mut serving = pooled_hit_serving(page, 4);
    let tokens: Vec<u32> = (0..64).collect();
    let _lease = store_pooled_entry(&mut serving, tokens, 1, 64, 8, StateArm::Dense);
    let continuation: Vec<u32> = (0..96).collect();
    let admission = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &continuation,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("the continuation admits");
    assert!(serving.cached[0].row_reuse_inflight);
    serving.prefix_finish_hit_session(
        admission.ticket,
        admission.resume.prefix_len,
        admission.resume.prefix_slot,
        admission.resume.snapshot_slot,
        &continuation,
        admission.resume.prefix_len,
        96,
        &[],
        None,
        false,
        false,
        crate::prefix_cache::StateArm::Dense,
    );
    assert_eq!(serving.cached.len(), 1, "the entry survives a plain hit");
    assert!(
        !serving.cached[0].row_reuse_inflight,
        "no snapshot moved the row, so the marker must be cleared"
    );
    assert!(!serving.cached[0].in_use, "the hit pin returned");
    assert_eq!(serving.metrics.session_row_reuse_invalidations, 0);
}

#[test]
fn an_unprovable_identity_cannot_produce_a_store_key() {
    let ids: Vec<u32> = (0..64).collect();
    let mut boot = test_boot(0x11, 16);
    boot.content_id = None;
    assert!(store_key(&boot, &ids, false, &boot_render(), 48).is_none());
    boot.content_id = Some(ContentDigest::new([0x11; 32]));
    boot.weights = None;
    assert!(store_key(&boot, &ids, false, &boot_render(), 48).is_none());
    boot.weights = Some(ContentDigest::new([0x22; 32]));
    assert!(store_key(&boot, &ids, false, &boot_render(), 48).is_some());
}

/// PX7 failure 1. A stored entry owns the whole pages of its advertised
/// span, not the whole window of the request that stored it. A growing
/// conversation needs more pages than that window, but its first `span`
/// tokens are still the bytes the entry holds, so it must remain a hit.
#[test]
fn growing_prompt_hits_the_cached_prefix_it_still_contains() {
    let boot = test_boot(0x11, 16);
    let first: Vec<u32> = (0..64).collect();
    let mut entries = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0;
    let key = identity_for(&boot, &first[..48]);
    assert_eq!(
        insert_prefix_legacy(
            &mut entries,
            16,
            Some(64),
            key,
            9,
            0,
            5,
            &mut seq,
            &mut hook
        ),
        StoreOutcome::Stored
    );

    // 128 prompt tokens + 12 answer tokens need 9 pages; the stored entry's
    // window was 5. Its advertised 48-token span is 3 whole pages.
    let longer: Vec<u32> = (0..128).collect();
    let warm = admitted_lookup(&boot, &entries, &longer, test_render(), 12, 16);
    assert_eq!(
        warm.index,
        Some(0),
        "a longer prompt that still starts with the stored span must hit"
    );
    assert_eq!(warm.reason, "eligible");

    // The next turns grow further; the same entry is still the prefix.
    for len in [192usize, 256, 320] {
        let longer: Vec<u32> = (0..len as u32).collect();
        assert_eq!(
            admitted_lookup(&boot, &entries, &longer, test_render(), 12, 16).index,
            Some(0),
            "prompt of {len} tokens still contains the 48-token span"
        );
    }

    // A different conversation does not hit, however long it is.
    let other: Vec<u32> = (1000..1128).collect();
    let missed = admitted_lookup(&boot, &entries, &other, test_render(), 12, 16);
    assert_eq!(missed.index, None);
    assert_eq!(missed.reason, "prefix");
}

/// PX7 failure 2a. An entry owns only the whole pages its advertised span
/// covers. A fresh request writing the request-window tail the entry never
/// advertised must not invalidate it.
#[test]
fn a_fresh_write_over_the_answer_tail_keeps_the_stored_prefix() {
    // 48 stored tokens are 3 pages; the storing request's window was 5.
    let mut entries = std::collections::VecDeque::from([cached(&[7; 48], 9, 0, 5)]);
    evict_fresh_pages(&mut entries, 3, 2).expect("a disjoint write is admissible");
    assert_eq!(
        entries.len(),
        1,
        "pages 3..5 are the previous answer's tail, not stored prefix bytes"
    );
    assert_eq!(entries[0].slot, 9);

    // The stored pages themselves are still protected: writing page 0
    // invalidates the entry.
    let mut entries = std::collections::VecDeque::from([cached(&[7; 48], 9, 0, 5)]);
    evict_fresh_pages(&mut entries, 0, 1).expect("an unpinned source may be invalidated");
    assert!(entries.is_empty(), "stored prefix page 0 was overwritten");
}

/// PX7 failure 2b. A snapshot row's KV alias is the entry's state. A fresh
/// write placed over that alias would corrupt the state, so page placement
/// must step over a live entry's alias instead of destroying the entry.
#[test]
fn a_fresh_placement_skips_a_live_entries_snapshot_alias() {
    let mut entry = cached(&[1; 48], 9, 0, 5);
    entry.snapshot_pages = 40..44;
    let entries = std::collections::VecDeque::from([entry]);
    assert_eq!(
        free_page_base(&entries, 40, 4, Some(64)),
        Some(44),
        "the candidate window must start above the live entry's state alias"
    );
    assert_eq!(
        free_page_base(&entries, 40, 4, Some(44)),
        None,
        "no window above the alias fits the ceiling"
    );
}

/// PX7 failure 2c, the mechanism as the soak saw it: a mixed wave's fresh
/// lane is placed through `free_page_base`, and its write must not evict a
/// live entry whose stored prefix is disjoint. Only the entry's state alias
/// was in the way, and placement is what must move.
#[test]
fn an_unrelated_fresh_lane_cannot_invalidate_through_a_snapshot_alias() {
    let mut entry = cached(&[1; 48], 9, 0, 5);
    entry.snapshot_pages = 40..44;
    let entries = std::collections::VecDeque::from([entry]);
    let base = free_page_base(&entries, 40, 4, Some(64)).expect("room above the alias");
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.resume.page_base = base;
    lane.pages = (base as i32..base as i32 + 4).collect();
    let lives = [lane];
    let mut entries = entries;
    evict_fresh_lane_pages(&mut entries, &lives).expect("the fresh lane is admissible");
    assert!(
        entries.iter().any(|entry| entry.slot == 9),
        "the live entry's stored prefix and state were never overwritten"
    );
}

/// PX7 growth arithmetic: the hit reuses exactly the stored whole pages and
/// the suffix is a separate, contiguous extension owned by the new request.
/// Crossing several page boundaries does not change the reused span.
#[test]
fn a_growing_hit_reuses_only_the_stored_pages_across_page_boundaries() {
    let ids: Vec<u32> = (0..64).collect();
    let entry = cached(&ids[..48], 9, 0, 5);
    for (prompt_len, budget, total) in [
        (64usize, 12u32, 5usize),
        (128, 12, 9),
        (144, 12, 10),
        (256, 12, 17),
    ] {
        let window =
            restore_destination(&entry, prompt_len, budget, 16, Some(64), PrefixExact::Off)
                .expect("the stored prefix is still contained");
        assert_eq!(window.page_base, 0);
        assert_eq!(
            window.restored_pages, 3,
            "48 tokens are three whole pages, never the storing window's five"
        );
        assert_eq!(window.total_pages, total);
        let pages = crate::contract_stage::page_window(16, prompt_len, budget, 0, Some(64))
            .expect("the destination fits");
        assert_eq!(pages.len(), total);
        assert_eq!(
            &pages[..window.restored_pages],
            &[0, 1, 2],
            "the restore reads the entry's own pages"
        );
        assert_eq!(
            pages[window.restored_pages..].to_vec(),
            (3..total as i32).collect::<Vec<_>>(),
            "the suffix is written after the stored pages, in order"
        );
    }
    // The exact page-boundary prompt is a hit; the whole-span prompt is not
    // (nothing would be left to prefill).
    assert!(restore_destination(&entry, 144, 0, 16, Some(64), PrefixExact::Off).is_some());
    assert!(restore_destination(&entry, 48, 12, 16, Some(64), PrefixExact::Off).is_none());
}

/// A destination that would name a page past the mapped plane is not a hit:
/// the request falls back to a full prefill the allocator can place.
#[test]
fn a_growing_destination_past_the_backing_is_not_a_hit() {
    let entry = cached(&[1; 48], 9, 60, 5);
    assert!(
        restore_destination(&entry, 128, 12, 16, Some(64), PrefixExact::Off).is_none(),
        "60 + 9 > 64 backed pages"
    );
    assert!(restore_destination(&entry, 128, 12, 16, Some(69), PrefixExact::Off).is_some());
}

/// Snapshot-row allocation must not choose a row whose KV alias covers a
/// live entry's stored prefix. The snapshot write would overwrite bytes a
/// hit still reads, with no policy decision behind it.
#[test]
fn a_snapshot_alias_over_a_live_stored_prefix_is_not_allocated() {
    let mut entry = cached(&[1; 48], 9, 40, 3);
    entry.snapshot_pages = 0..4;
    let entries = std::collections::VecDeque::from([entry]);
    assert!(
        alias_overlaps_entry_pages(&entries, &(40..48)),
        "this row would overwrite the entry's stored pages"
    );
    assert!(!alias_overlaps_entry_pages(&entries, &(0..4)));
    assert!(!alias_overlaps_entry_pages(&entries, &(48..52)));
}

/// A snapshot write invalidates only an entry whose **stored** pages it
/// overwrites; the storing request's answer tail is not an entry lease.
#[test]
fn a_snapshot_write_invalidates_only_stored_pages() {
    let mut entries = std::collections::VecDeque::from([
        cached(&[1; 48], 9, 100, 5),
        cached(&[2; 48], 10, 200, 5),
    ]);
    assert_eq!(
        evict_snapshot_write(&mut entries, 100, 2).unwrap(),
        1,
        "pages 100..102 are stored prefix bytes"
    );
    assert_eq!(
        evict_snapshot_write(&mut entries, 203, 2).unwrap(),
        0,
        "pages 203..205 are only the previous answer's tail"
    );
    assert!(entries.iter().any(|entry| entry.slot == 10));
}

/// A growing hit's suffix invalidates only entries whose stored bytes it
/// actually writes, and never the source it is restoring from.
#[test]
fn a_restore_suffix_invalidates_only_the_entries_it_overwrites() {
    let mut entries = std::collections::VecDeque::from([
        cached(&[1; 48], 9, 0, 5),
        cached(&[2; 32], 10, 4, 2),
        cached(&[3; 32], 11, 20, 2),
    ]);
    assert_eq!(
        evict_restore_suffix(&mut entries, 3, 5, 9).unwrap(),
        1,
        "the entry at pages 4..6 is overwritten; the source and far entry are not"
    );
    assert!(entries.iter().any(|entry| entry.slot == 9));
    assert!(entries.iter().any(|entry| entry.slot == 11));
    assert!(!entries.iter().any(|entry| entry.slot == 10));
}

/// The growth suffix is a new lease, so the same live-lane guard that
/// protects a fresh request must refuse it when it overlaps a lane. This is
/// the shared `lease_pages` seam used by both the single and batch paths.
#[test]
fn a_growth_suffix_cannot_overlap_a_live_lane() {
    let entry = cached(&[1; 48], 9, 0, 5);
    let window = restore_destination(&entry, 128, 12, 16, Some(64), PrefixExact::Off).unwrap();
    assert_eq!(window.restored_pages, 3);
    let mut entries = std::collections::VecDeque::new();
    let lane = (window.page_base + 5, 2);
    let err = lease_pages(
        &mut entries,
        [lane],
        window.page_base,
        window.total_pages,
        false,
    )
    .expect_err("a lane inside the destination must refuse the restore");
    assert!(
        format!("{err:#}").contains("overlaps a live lane"),
        "{err:#}"
    );
    assert!(entries.is_empty(), "a refusal happens before any eviction");
}

/// M3 wave regression. Two cache entries can be adjacent: entry A stores
/// pages 0..2 while its original request window reached page 4, so entry B
/// was placed at 2. Restoring A and B in the same wave is impossible as two
/// hits (A's suffix writes page 2, which B is reading), but it must not be a
/// `503 page_lease_busy`: A falls back to a fresh prefill at a base clear of
/// B's live window, and B keeps its stored entry.
#[test]
fn an_adjacent_cache_entry_does_not_force_a_wave_lease_refusal() {
    let entry_a = cached(&[1; 32], 9, 0, 3); // stored 0..2, window was 0..3
    let entry_b = cached(&[2; 32], 10, 2, 3); // placed just above A's stored span
    let mut entries = std::collections::VecDeque::from([entry_a, entry_b]);
    let window_a = restore_destination(&entries[0], 40, 12, 16, Some(64), PrefixExact::Off)
        .expect("A's stored prefix is contained");
    assert_eq!(window_a.restored_pages, 2);
    assert_eq!(window_a.total_pages, 4);

    // B's live window is 2..5. A's whole destination 0..4 overlaps it, so
    // the hit is refused as a hit (`lease_pages` sees the same conflict)...
    let live_b = [(2i64, 3usize)];
    assert!(restore_window_overlaps_live(&window_a, &live_b));
    assert!(lease_pages(&mut entries, live_b, 0, 4, false).is_err());

    // ...but the fresh fallback is placed above B and admitted. The entries
    // themselves are untouched: this is an admission decision, not churn.
    let base = free_page_base_avoiding(&entries, &live_b, 0, 4, Some(64))
        .expect("room above the live lane");
    assert_eq!(base, 5);
    assert_eq!(
        lease_pages(&mut entries, live_b, base, 4, true).expect("the fresh window fits"),
        0
    );
    assert_eq!(entries.len(), 2, "placement evicted no cached entry");
}

/// M3 wave regression, second direction: a fresh lane placed at the next
/// page after an entry's stored span must still step over the suffix a
/// concurrent restore is writing. The observed leak was a 4-lane wave where
/// lane 0 restored pages 1064..1067 and lane 1 was placed at 1066, then
/// answered `503 page_lease_busy`.
#[test]
fn a_fresh_lane_is_placed_clear_of_an_admitted_restores_suffix() {
    let entries = std::collections::VecDeque::from([cached(&[1; 32], 9, 1064, 3)]);
    let admitted_restore = [(1064i64, 3usize)];
    assert_eq!(
        free_page_base_avoiding(&entries, &admitted_restore, 1064, 3, Some(2048)),
        Some(1067),
        "placement must reserve the restore's whole window, not only the stored pages"
    );
}

/// Ownership invalidation is published separately from policy eviction, in
/// both /metrics formats, so churn cannot hide behind an unchanged
/// live-entry gauge or a zero eviction counter.
#[test]
fn ownership_invalidations_are_published_and_are_not_evictions() {
    let boot = test_boot(0x11, 16);
    let entries = std::collections::VecDeque::from([cached(&[1; 48], 9, 0, 5)]);
    let mut hook = ServingPrefixHook::new();
    hook.invalidated(2);
    hook.evicted();
    let m = hook.metrics();
    assert_eq!(m.invalidations, 2);
    assert_eq!(m.evictions, 1);
    let view = prefix_metrics_view_from(&entries, 16, &boot, &hook);
    let prometheus = metrics_body_full(&Metrics::default(), None, Some(&view));
    assert!(
        prometheus.contains("\nember_prefix_invalidations_total 2\n"),
        "{prometheus}"
    );
    let json = metrics_json_full(&Metrics::default(), None, Some(&view));
    assert_eq!(json["ember_prefix_invalidations_total"], 2);
    assert_eq!(json["ember_prefix_evictions_total"], 1);
}

/// `invalidate_prefix_entry` resolves the `row_reuse_inflight` source flag
/// through the synced `ResidentChainIndex` slot lookup and falls back to the
/// linear ring scan when that index is unsynced, counting the same row-reuse
/// invalidation on both paths.
#[test]
fn row_reuse_invalidation_counts_through_indexed_lookup_and_unsynced_fallback() {
    const PAGE: usize = 16;
    for synced in [true, false] {
        let mut serving = pooled_hit_serving(PAGE, 8);
        let _lease = store_pooled_entry(
            &mut serving,
            (0..48u32).collect(),
            1,
            48,
            4,
            StateArm::Dense,
        );
        if synced {
            serving
                .resident_chain_index
                .ensure_synced(&serving.cached, PAGE);
            serving
                .cached
                .mutate_metadata_by_slot(1, &mut serving.resident_chain_index, |entry| {
                    entry.row_reuse_inflight = true
                });
            assert!(matches!(
                serving
                    .resident_chain_index
                    .try_find_slot_deque_index(&serving.cached, 1),
                Some(Some(_))
            ));
        } else {
            serving
                .cached
                .iter_mut()
                .find(|entry| entry.slot == 1)
                .expect("stored source")
                .row_reuse_inflight = true;
            assert!(serving
                .resident_chain_index
                .try_find_slot_deque_index(&serving.cached, 1)
                .is_none());
        }
        assert_eq!(serving.metrics.session_row_reuse_invalidations, 0);
        serving.invalidate_prefix_entry(1, "test_row_reuse");
        assert_eq!(
            serving.metrics.session_row_reuse_invalidations, 1,
            "row-reuse invalidation must count under synced={synced}"
        );
        assert!(
            serving.cached.is_empty(),
            "unpinned invalidated source leaves the ring under synced={synced}"
        );
    }
}

/// Pre-launch `kv_pool_exhausted` in both multi-choice group drivers
/// (`admit_chat_choice_with` and `admit_completion_choice_with`) happens
/// before any GPU split snapshot touches the destination row, so an in-place
/// reused prefix entry must stay healthy, unpinned, and selectable.
#[test]
fn prelaunch_group_kv_pool_exhaustion_preserves_in_place_reused_entry() {
    const PAGE: usize = 16;
    let mut serving = pooled_hit_serving(PAGE, 8);
    let prefix: Vec<u32> = (0..64u32).collect();
    let _entry_tail = store_pooled_entry(&mut serving, prefix, 1, 64, 4, StateArm::Dense);
    let pool = serving.kv_pool.clone().expect("kv pool");
    let _drain = pool
        .lease(pool.free_pages())
        .expect("drain remaining pool pages");
    assert_eq!(pool.free_pages(), 0);

    let continuation: Vec<u32> = (0..96u32).collect();
    let stamp = RequestStamp::now();

    // 1. Multi-choice `/v1/chat/completions` (`admit_chat_choice_with`).
    let chat_input = ChatInput {
        ids: continuation.clone().into(),
        budget: 8,
        eos: EosPolicy::default(),
        token_stops: Vec::new(),
        sampling: ember_core::stage::Sampling::default(),
        logprobs: None,
        grammar: None,
        packed_grammar: None,
        tool: false,
        native: None,
        reasoning_expected: false,
        session_boundary: 0,
        own_session_boundary: 0,
        replay_anchor: 0,
        structural_shared_boundary: 0,
        exact_end_ok: false,
        shared_head: false,
        images: Vec::new(),
        audio: None,
        media: crate::modality::MediaSpans::default(),
        streaming: false,
        include_usage: false,
        include_timings: false,
        continuous_usage_stats: false,
        test: TestControls::default(),
        cache_salt: None,
        prefix_requirement: PrefixRequirement::default(),
        n: 2,
    };
    let chat_group = std::rc::Rc::new(std::cell::RefCell::new(
        crate::serve::chat_group::ChatGroupState::new(
            "chatcmpl-test".to_string(),
            0,
            serving.model_id.clone(),
            2,
            continuation.len() as u64,
            false,
            false,
            false,
        ),
    ));
    let (conn, _client) = pair();
    let chat_err = crate::serve::chat_group::admit_chat_choice_with(
        &mut serving,
        conn,
        std::sync::Arc::new(serde_json::json!({})),
        &chat_input,
        &stamp,
        0,
        &mut [],
        &chat_group,
        0,
    )
    .err()
    .expect("chat choice must refuse when pool is empty");
    assert!(
        matches!(
            chat_err,
            CompletionGroupRefusal::Capacity {
                code: "kv_pool_exhausted",
                ..
            }
        ),
        "expected kv_pool_exhausted chat group refusal"
    );
    assert_eq!(serving.cached.len(), 1);
    assert!(!serving.cached[0].poisoned);
    assert!(!serving.cached[0].in_use);
    assert!(!serving.cached[0].row_reuse_inflight);
    assert_eq!(serving.metrics.session_row_reuse_invalidations, 0);
    assert_eq!(serving.prefix_hook.open_tickets(), 0);
    assert!(serving.reserved_snapshots.is_empty());

    // 2. Multi-choice `/v1/completions` (`admit_completion_lane_with`).
    let cmpl_body = serde_json::json!({"prompt": "hi", "n": 2, "max_tokens": 8});
    let plan = crate::serve::completion::completion_plan(&serving.tokenizer, &cmpl_body)
        .expect("completion plan");
    let cmpl_input = crate::serve::completion::CompletionInput {
        ids: continuation,
        budget: 8,
        eos: EosPolicy::default(),
        token_stops: Vec::new(),
        sampling: ember_core::stage::Sampling::default(),
        reasoning_expected: false,
        session_boundary: 0,
        test: TestControls::default(),
        cache_salt: None,
        prefix_requirement: PrefixRequirement::default(),
    };
    let cmpl_group = std::rc::Rc::new(std::cell::RefCell::new(
        crate::serve::completion::CompletionGroupState::new(&plan, &serving.model_id, &[96]),
    ));
    let (conn2, _client2) = pair();
    let cmpl_err = crate::serve::completion::admit_completion_lane_with(
        &mut serving,
        conn2,
        serde_json::json!({}),
        cmpl_input,
        0,
        &mut [],
        &cmpl_group,
        &plan,
        0,
        0,
        0,
        "hi".to_string(),
        0,
    )
    .err()
    .expect("completion choice must refuse when pool is empty");
    assert!(
        matches!(
            cmpl_err,
            CompletionGroupRefusal::Capacity {
                code: "kv_pool_exhausted",
                ..
            }
        ),
        "expected kv_pool_exhausted completion group refusal"
    );
    assert_eq!(serving.cached.len(), 1);
    assert!(!serving.cached[0].poisoned);
    assert!(!serving.cached[0].in_use);
    assert!(!serving.cached[0].row_reuse_inflight);
    assert_eq!(serving.metrics.session_row_reuse_invalidations, 0);
    assert_eq!(serving.prefix_hook.open_tickets(), 0);
    assert!(serving.reserved_snapshots.is_empty());
}

/// Pre-launch world restore demotion (`abandon_world_restore`) for a resident
/// VRAM entry (`host_origin == None`) happens before any prefill launch touches
/// the destination row, so an in-place reused entry must stay healthy and
/// unpinned instead of being invalidated.
#[test]
fn abandon_world_restore_preserves_resident_reused_entry_without_host_origin() {
    const PAGE: usize = 16;
    let mut serving = pooled_hit_serving(PAGE, 8);
    let prefix: Vec<u32> = (0..64u32).collect();
    let _entry_tail = store_pooled_entry(&mut serving, prefix, 1, 64, 4, StateArm::Dense);
    let continuation: Vec<u32> = (0..96u32).collect();
    let admission = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &continuation,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Batch {
                lane: 0,
                max_batch: 4,
                page_rebinding_measured: true,
            },
            0,
            true,
        )
        .expect("continuation admits as in-place reuse");
    assert_eq!(admission.resume.prefix_slot, 1);
    assert_eq!(admission.resume.snapshot_slot, 1);
    assert!(serving.cached[0].row_reuse_inflight);

    let mut lane = test_live(pair().0);
    lane.slot = 0;
    lane.resume = admission.resume;
    lane.prefix_ticket = admission.ticket;
    lane.host_origin = None;

    serving.abandon_world_restore(&mut lane);
    assert_eq!(serving.cached.len(), 1);
    assert!(!serving.cached[0].poisoned);
    assert!(!serving.cached[0].in_use);
    assert!(!serving.cached[0].row_reuse_inflight);
    assert_eq!(serving.metrics.session_row_reuse_invalidations, 0);
    assert_eq!(serving.prefix_hook.metrics().invalidations, 0);
    assert_eq!(serving.prefix_hook.open_tickets(), 0);
    assert!(serving.reserved_snapshots.is_empty());
}
