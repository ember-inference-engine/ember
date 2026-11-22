//! The `session_cache` serve tests; moved out of `serve.rs` unchanged (wave 3).
use super::*;
/// A snapshot row one rank refuses is a world checkpoint decision, not a
/// silently adopted row: every rank learns it, none stores the entry, and
/// the request continues (only that turn's checkpoint is lost).
///
/// Four real rank threads drive `prefill_launch` itself with a bad row on
/// rank 2. The control store proves the harness would publish the same span
/// if the boundary had survived. `session_cache` selects the store path:
/// `true` is `--session-cache`, `false` the legacy `--prefix-cache` boot
/// that ignores `session_boundary` and derives its span from the prompt.
pub(crate) fn refused_snapshot_world(session_cache: bool) {
    use crate::contract_stage::kind;
    use ember_core::completion::RecordHeader;
    use std::sync::{Arc, Mutex};

    let path = if session_cache {
        "session cache"
    } else {
        "legacy prefix cache"
    };

    const PAGE: usize = 16;
    // The legacy ladder splits strictly inside the prompt (a checkpoint at
    // the prompt's end leaves no token to decode from), so the fixture's
    // prompt is one page longer than the staged endpoint.
    const PROMPT: usize = 64;
    const BOUNDARY: usize = 48;
    const LANE: i64 = 2;
    const SEQUENCE: i64 = 7;
    const GENERATION: i64 = 4;
    let world =
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(10))
            .expect("a four-rank test world");
    let (tokenizer, _) = replay_tokenizer();
    let ids = text_tokens(&tokenizer, &"p".repeat(PROMPT));
    assert_eq!(ids.len(), PROMPT);
    let answers = Arc::new(Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        for rank in 0..4usize {
            let world = Arc::clone(&world);
            let ids = ids.clone();
            let answers = Arc::clone(&answers);
            scope.spawn(move || {
                let mut serving = session_store_serving_with(PAGE, session_cache);
                serving.world = true;
                serving.rank = rank;
                serving.test_world = Some(Arc::clone(&world));
                serving.generation = 9;
                serving.slot_lo = 1;
                serving.slot_hi = 8;
                serving.next_slot = 1;
                serving
                    .contracts
                    .model
                    .graphs
                    .push(transfer_graph("snapshot1", kind::SNAPSHOT));

                let (conn, client) = pair();
                let mut lane = test_live(conn);
                lane.slot = LANE;
                lane.state_slot = 1;
                lane.ids = ids.clone();
                // A hit that reused its own row: the refused split snapshot
                // moved the only checkpoint it could advertise. The entry
                // must stay pinned while the lane decodes and be dropped
                // when it retires, identically on every rank.
                lane.resume = transfer_resume(PROMPT, GENERATION);
                lane.resume.prefix_slot = 1;
                lane.resume.snapshot_slot = 1;
                serving.cached.push_back(CachedPrefix {
                    in_use: true,
                    row_reuse_inflight: true,
                    ..cached(&[7u32; 16], 1, 0, 4)
                });
                let mut state = PrefillState {
                    frame: ember_core::Frame::default(),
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
                };
                // Only rank 2 reads a row that does not hold the staged
                // endpoint; every peer's row is this request's.
                let consumed = if rank == 2 {
                    (BOUNDARY - PAGE) as i64
                } else {
                    BOUNDARY as i64
                };
                serving
                    .scripted
                    .as_mut()
                    .expect("a replay serving")
                    .prefill_rows
                    .push((
                        1,
                        LANE,
                        RecordHeader {
                            generation: GENERATION,
                            sequence: SEQUENCE,
                            consumed,
                            generated: 0,
                            sampled: -1,
                            status: 2,
                            error: 0,
                            reserved: 0,
                        },
                    ));

                let mut launched = false;
                let stop = serving
                    .prefill_launch(&mut lane, &mut state, 1, &mut launched)
                    .expect("a refused checkpoint continues the ladder");
                assert!(!stop, "{path} rank {rank}: the ladder continues");
                assert!(
                    lane.failure.is_none() && !lane.done,
                    "{path} rank {rank}: the request is not refused"
                );
                // The refusing rank drops its own boundary immediately; the
                // peers learn the refusal from the next step plan, which is
                // the one ordered round every rank enters.
                if rank == 2 {
                    assert_eq!(
                        lane.cache_boundary, 0,
                        "{path} rank {rank}: the refused row names no checkpoint"
                    );
                }
                let report = serving.plan_report(
                    std::slice::from_ref(&lane),
                    &[],
                    1,
                    false,
                    &std::collections::BTreeSet::new(),
                );
                let plan = world
                    .plan_step(rank, 1, report)
                    .expect("one step plan carries the checkpoint refusal");
                serving.apply_planned_refusals(&plan, std::slice::from_mut(&mut lane), &mut []);
                assert_eq!(
                    lane.cache_boundary, 0,
                    "{path} rank {rank}: no checkpoint may name the row"
                );
                // The entry still owns this lane's staged prefix pages.
                // Releasing it at the decision would return those pages to
                // the pool under a live lane; every rank holds it until the
                // lane retires.
                assert_eq!(
                    serving.cached.len(),
                    1,
                    "{path} rank {rank}: the reused row stays pinned while the lane lives"
                );
                assert!(
                    serving.cached[0].in_use
                        && serving.cached[0].row_reuse_inflight
                        && serving.cached[0].poisoned,
                    "{path} rank {rank}: the entry is still this lane's inadmissible source"
                );
                assert_eq!(
                    serving.metrics.session_row_reuse_invalidations, 1,
                    "{path} rank {rank}: the refusal marks the entry once"
                );

                // The finalizer is the only store path. Finish the lane so
                // the answer is written, then assert the entry is dropped
                // and nothing was published.
                lane.done = true;
                let mut first_error = None;
                assert!(
                    serving.finish_lane(lane, &mut first_error).is_none(),
                    "no pending world fact"
                );
                assert!(first_error.is_none(), "{path} rank {rank} answered");
                assert!(
                    serving.cached.is_empty(),
                    "{path} rank {rank} stored an entry naming the refused checkpoint"
                );
                assert_eq!(
                    serving.metrics.session_row_reuse_invalidations, 1,
                    "{path} rank {rank}: every rank invalidates exactly once at retirement"
                );
                assert_eq!(
                    serving.metrics.prefix_refused_snapshots, 1,
                    "{path} rank {rank} counts the checkpoint it suppressed"
                );
                let line = serving
                    .prefix_refusal_log
                    .last()
                    .expect("a refused checkpoint logs a warn line");
                assert!(
                    line.contains("snapshot checkpoint")
                        && line.contains("ember_prefix_refused_snapshots_total=1"),
                    "{path} rank {rank}: {line}"
                );

                // The control: the same store with the staged boundary
                // publishes, so a boundary that survived would be caught.
                let mut control = session_store_serving_with(PAGE, session_cache);
                assert!(
                    control.prefix_store(
                        &ids,
                        BOUNDARY,
                        BOUNDARY,
                        false,
                        5,
                        0,
                        &[],
                        None,
                        0,
                        crate::prefix_cache::StateArm::Dense,
                        &[],
                        false,
                    ),
                    "the control store publishes the same span"
                );
                answers.lock().unwrap().push((rank, read_reply(client)));
            });
        }
    });
    let answers = answers.lock().unwrap();
    assert_eq!(answers.len(), 4, "every rank answered");
    for (rank, reply) in answers.iter() {
        assert!(
            !reply.is_empty(),
            "{path} rank {rank} must answer the request it did not refuse"
        );
    }
}

#[test]
fn a_refused_snapshot_on_one_rank_stores_on_no_rank_and_answers() {
    refused_snapshot_world(true);
}

/// The ticket's legacy path: `--prefix-cache` with `session_cache == false`.
/// That boot takes `prefix_store`'s legacy span rule (`storable_span` from
/// the prompt length), so clearing `cache_boundary` alone did not suppress
/// its store; the refused row was still advertised on every rank.
#[test]
fn a_refused_snapshot_is_not_stored_on_the_legacy_prefix_cache_path() {
    refused_snapshot_world(false);
}

/// A refused batch restore closes its hit ticket as a release and returns
/// the admitted source pin. Before `Live::hit_refused`, the finalizer saw
/// `resume.prefix_len == 0`, called `prefix_finish_miss` on a hit ticket,
/// and left both the ticket open (`NotThatKind`) and the source pinned.
#[test]
fn a_refused_batch_restore_closes_the_hit_ticket() {
    use crate::contract_stage::kind;
    use ember_core::completion::StateTransferFault;
    let mut serving = replay_serving(false, &[], false);
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.resume = transfer_resume(160, 4);
    lane.resume.snapshot_slot = 5;
    lane.prefix_ticket = Some(serving.prefix_hook.grant_hit());
    serving.reserved_snapshots.insert(5);
    let refusal = StateTransferRefusal::Mismatch(StateTransferFault::Consumed {
        recorded: 128,
        expected: 160,
    });
    let action = serving
        .refuse_batch_state_transfer(
            &mut lane,
            &transfer_report("restore1", 1, None),
            kind::RESTORE,
            refusal,
        )
        .expect("the decision itself cannot fail");
    assert_eq!(action, BatchTransferAction::Replan);
    assert!(
        lane.hit_refused,
        "the finalizer must know the ticket is a hit"
    );
    assert_eq!(lane.resume.prefix_len, 0, "the lane is a full prefill");
    assert_eq!(
        lane.resume.prefix_slot, 3,
        "the admitted slot survives the re-plan so the finalizer can unpin it"
    );
    assert_eq!(serving.metrics.prefix_refused_restores, 1);
    // The caller stages the replacement ladder; no device exists here, so
    // finish the lane directly. The finalizer must close the hit ticket and
    // give the snapshot row back.
    lane.done = true;
    let mut first_error = None;
    assert!(
        serving.finish_lane(lane, &mut first_error).is_none(),
        "no pending world fact"
    );
    assert_eq!(
        serving.prefix_hook.open_tickets(),
        0,
        "a refused batch restore must not leak an open hit ticket"
    );
    assert_eq!(
        serving.prefix_hook.metrics().hook_faults,
        0,
        "closing a refused hit is a legal release, not a hook fault"
    );
    assert!(
        serving.reserved_snapshots.is_empty(),
        "the refused lane's snapshot row returns"
    );
}

/// A refused restore that shares its entry with a second same-lineage
/// reader cannot drop the pages under that reader. The entry is poisoned
/// (no admission may select it), and the last reader's release removes it,
/// so concurrent traffic cannot restore the bad row forever.
#[test]
fn a_refused_shared_restore_is_poisoned_and_retired_by_the_last_reader() {
    let mut serving = replay_serving(false, &[], false);
    let mut entry = cached(&[7u32; 16], 3, 0, 4);
    entry.in_use = true;
    entry.shared_readers = 1;
    serving.cached.push_back(entry);
    serving.invalidate_prefix_entry(3, "refused restore completion record");
    assert_eq!(
        serving.cached.len(),
        1,
        "pages stay while a reader pins them"
    );
    assert!(
        serving.cached[0].poisoned,
        "the entry must never be selectable"
    );
    let live = identity_for(&test_boot(0x11, 16), &[7u32; 16]);
    let reader = ContinuationMode::Ordinary;
    assert!(
        prefix_eligible(&serving.cached[0], &live, 32, 16, reader).is_err(),
        "a poisoned entry is not an admissible source"
    );
    // The refusing reader releases first: the other reader still pins it.
    serving.release_prefix(3);
    assert_eq!(serving.cached.len(), 1);
    // The last reader releases: the poisoned entry and its lease go.
    serving.release_prefix(3);
    assert!(
        serving.cached.is_empty(),
        "the last release retires the entry"
    );
    assert!(
        serving.prefix_hook.metrics().invalidations >= 1,
        "the deferred invalidation is counted when the entry really goes"
    );
}

/// A refused `/v1/completions` restore must clear the prompt position's
/// admitted cached count: the replacement full prefill caches nothing, and
/// `GroupState::usage()` sums that vector.
#[test]
fn a_refused_completion_restore_reports_zero_cached_tokens() {
    use crate::contract_stage::kind;
    use ember_core::completion::StateTransferFault;
    let tokenizer = wire_tokenizer();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({"prompt": ["hello"], "max_tokens": 4}),
    );
    group.borrow_mut().set_cached(0, 120);
    assert_eq!(
        group.borrow().usage()["prompt_tokens_details"]["cached_tokens"],
        120,
        "admission staged the refused span first"
    );
    let (conn, _client) = pair();
    let mut serving = replay_serving(false, &[], false);
    let mut lane = completion_test_lane(conn, &group, &plan, 0, 0, "hello", Vec::new(), false, 0);
    lane.resume = transfer_resume(120, 4);
    lane.resume.snapshot_slot = 5;
    lane.prefix_ticket = Some(serving.prefix_hook.grant_hit());
    serving.reserved_snapshots.insert(5);
    let refusal = StateTransferRefusal::Mismatch(StateTransferFault::Consumed {
        recorded: 64,
        expected: 120,
    });
    let action = serving
        .refuse_batch_state_transfer(
            &mut lane,
            &transfer_report("restore1", 1, None),
            kind::RESTORE,
            refusal,
        )
        .expect("the decision itself cannot fail");
    assert_eq!(action, BatchTransferAction::Replan);
    assert_eq!(
        group.borrow().usage()["prompt_tokens_details"]["cached_tokens"],
        0,
        "a refused restore must report 0 cached tokens on the completions path"
    );
}

/// A turn with no checkpoint publishes nothing. `boundary == 0` means the
/// lane's snapshot row was never accepted (or never launched), so a miss
/// must store nothing and a hit must not move its source entry onto the
/// request's destination row or adopt its suffix pages. The accepted
/// control proves the same harness does extend when the row really holds
/// the prompt's page boundary.
#[test]
fn a_turn_without_a_checkpoint_publishes_nothing() {
    let page = 16usize;
    let (tokenizer, _) = replay_tokenizer();
    let ids = text_tokens(&tokenizer, &"p".repeat(64));
    let next = text_tokens(&tokenizer, &"p".repeat(80));
    assert_eq!(ids.len(), 64);
    assert_eq!(next.len(), 80);

    // Miss: no accepted row -> no store.
    let mut serving = session_store_serving(page);
    assert!(
        !serving.prefix_store(
            &ids,
            0,
            0,
            false,
            5,
            0,
            &[],
            None,
            6,
            StateArm::Dense,
            &[],
            false
        ),
        "a turn with no checkpoint must not store"
    );
    assert!(serving.cached.is_empty());

    // A pooled hit: the entry at slot 9 spans 48 prompt tokens. Its
    // destination row is 5. With no boundary, nothing moves.
    let build = |page: usize, span: usize| {
        let mut serving = session_store_serving(page);
        serving.kv_pool = Some(PagePool::new(64));
        let mut lease = serving
            .kv_pool
            .as_mut()
            .expect("pool")
            .lease(4)
            .expect("4 pages");
        let page_ids: Vec<i32> = lease
            .pages()
            .iter()
            .take(span / page)
            .map(|id| *id as i32)
            .collect();
        let key = serving
            .prefix_boot
            .as_ref()
            .expect("boot")
            .key(ids[..span].to_vec(), prefix_render(false, &serving.render));
        let mut released = Vec::new();
        assert_eq!(
            insert_prefix_releasing(
                &mut serving.cached,
                page,
                None,
                key,
                9,
                0,
                page_ids,
                Some(&mut lease),
                5,
                crate::prefix_cache::StateArm::Dense,
                &mut serving.prefix_seq,
                &mut serving.prefix_hook,
                &mut released,
            ),
            StoreOutcome::Stored
        );
        let suffix = serving
            .kv_pool
            .as_mut()
            .expect("pool")
            .lease(2)
            .expect("2 pages");
        let lane_pages: Vec<i32> = serving.cached[0]
            .pages
            .iter()
            .copied()
            .chain(suffix.pages().iter().map(|id| *id as i32))
            .collect();
        (serving, lane_pages, suffix)
    };

    let span = synthetic_span(ids.len(), page);
    assert_eq!(span, 48);
    let (mut invalidated, lane_pages, mut suffix) = build(page, span);
    invalidated.prefix_finish_hit_session(
        None,
        span,
        9,
        5,
        &ids,
        0,
        span,
        &lane_pages,
        Some(&mut suffix),
        false,
        false,
        crate::prefix_cache::StateArm::Dense,
    );
    assert_eq!(invalidated.cached.len(), 1);
    assert_eq!(invalidated.cached[0].key.span(), span);
    assert_eq!(
        invalidated.cached[0].slot, 9,
        "the source row still owns the entry"
    );
    assert_eq!(invalidated.cached[0].pages.len(), span / page);
    assert_eq!(suffix.len(), 2, "a turn with no checkpoint adopts no page");

    // The accepted control: 80 prompt tokens -> the entry may grow to 64.
    let boundary = synthetic_span(next.len(), page);
    assert_eq!(boundary, 64);
    let (mut accepted, lane_pages, mut suffix) = build(page, span);
    accepted.prefix_finish_hit_session(
        None,
        span,
        9,
        5,
        &next,
        boundary,
        boundary,
        &lane_pages,
        Some(&mut suffix),
        false,
        false,
        crate::prefix_cache::StateArm::Dense,
    );
    assert_eq!(accepted.cached.len(), 1);
    assert_eq!(accepted.cached[0].key.span(), boundary);
    assert_eq!(
        accepted.cached[0].slot, 5,
        "the accepted boundary moves the entry to the destination row"
    );
    assert_eq!(accepted.cached[0].pages.len(), boundary / page);
    assert_eq!(suffix.len(), 1, "the extension adopts the new whole page");
}

/// A tool-call answer is never part of the advertised span: the entry stops
/// at the prompt's last whole page, and the next request still gets a hit
/// there instead of losing the whole conversation. The rendered call and
/// the new turn are prefilled.
#[test]
fn a_tool_call_turn_still_hits_the_prompt_boundary() {
    let (tokenizer, _) = replay_tokenizer();
    let page = 16usize;
    let prompt = text_tokens(&tokenizer, &"p".repeat(40));
    let answer = text_tokens(
        &tokenizer,
        &format!("{}<tool_call>{}</tool_call>", "a".repeat(8), "b".repeat(16)),
    );
    let span = synthetic_span(prompt.len(), page);
    assert_eq!(span, 32, "the prompt is not a page multiple");
    let stored = session_store_tokens(&prompt, span, span, page).unwrap();
    assert_eq!(stored, prompt[..span].to_vec());

    let boot = test_boot(0x11, page as u32);
    let entry = cached(&stored, 9, 0, 2);
    let entries = std::collections::VecDeque::from([entry]);
    let mut next = prompt.clone();
    next.extend_from_slice(&answer);
    next.push(7_000);
    let hit = admitted_lookup(&boot, &entries, &next, test_render(), 24, page);
    assert_eq!(hit.index, Some(0));
    assert_eq!(entries[0].key.span(), span);
    assert_eq!(
        next.len() - entries[0].key.span(),
        (prompt.len() - span) + answer.len() + 1,
        "the reserved prompt tail, the rendered call and the next turn are prefilled"
    );
}

/// A ten-turn tool-using conversation on the batched path: every turn after
/// the first restores the previous page-whole span, prefills only the new
/// tool/user tokens, and extends the one resident entry through its own
/// answer. Resident tokens are the conversation length, not a sum of turns.
#[test]
fn a_ten_turn_batched_conversation_prefills_only_the_suffix() {
    let page = 16usize;
    let pool = PagePool::new(512);
    let boot = test_boot(0x11, page as u32);
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    let (tokenizer, _) = replay_tokenizer();

    // 32 tokens of system/user, then each turn adds a 16-token tool result
    // and a 16-token answer. Every turn is a whole number of pages.
    let mut conversation = text_tokens(&tokenizer, &"s".repeat(32));
    let mut entry_slot = 20i64;
    let mut snapshot_slot = 40i64;
    let mut total_suffix = 0usize;
    let mut last_span = 0usize;

    for turn in 0..10 {
        let tool_result = text_tokens(
            &tokenizer,
            &format!("{}", (b'a' + turn as u8) as char).repeat(16),
        );
        let mut prompt = conversation.clone();
        prompt.extend_from_slice(&tool_result);
        let answer = text_tokens(
            &tokenizer,
            &format!("{}", (b'A' + turn as u8) as char).repeat(16),
        );

        let hit = admitted_lookup(&boot, &cached, &prompt, test_render(), 24, page);
        let (span, hit_index) = match hit.index {
            Some(index) => (cached[index].key.span(), Some(index)),
            None => (0, None),
        };
        if turn == 0 {
            assert_eq!(hit.index, None, "turn 1 is a cold prefill");
        } else {
            assert_eq!(hit.index, Some(0), "the same entry continues the lineage");
            assert_eq!(span, last_span, "the hit starts at the entry's span");
        }
        let suffix = prompt.len() - span;
        if turn > 0 {
            // The reserved previous-prompt page, the previous answer and
            // the new tool result.
            assert_eq!(
                suffix, 48,
                "the prompt tail, the answer and the new tool result"
            );
            total_suffix += suffix;
        }

        let boundary = synthetic_span(prompt.len(), page);
        assert!(boundary < prompt.len());
        let total_pages = (prompt.len() + answer.len()).div_ceil(page);
        if turn == 0 {
            let tokens = session_store_tokens(&prompt, boundary, boundary, page)
                .expect("the prompt page span");
            let key = identity_for(&boot, &tokens);
            let mut lease = pool.lease(total_pages).expect("the turn's pages");
            let page_ids: Vec<i32> = lease
                .pages()
                .iter()
                .take(boundary / page)
                .map(|id| *id as i32)
                .collect();
            assert_eq!(
                insert_prefix_releasing(
                    &mut cached,
                    page,
                    None,
                    key,
                    entry_slot,
                    0,
                    page_ids,
                    Some(&mut lease),
                    total_pages,
                    crate::prefix_cache::StateArm::Dense,
                    &mut seq,
                    &mut hook,
                    &mut released,
                ),
                StoreOutcome::Stored
            );
        } else {
            let old_pages = cached[hit_index.expect("a hit")].stored_pages;
            let suffix_pages = total_pages - old_pages;
            let mut lease = pool.lease(suffix_pages).expect("the suffix pages");
            let lane_pages: Vec<i32> = cached[0]
                .pages
                .iter()
                .copied()
                .chain(lease.pages().iter().map(|id| *id as i32))
                .collect();
            let tokens = session_store_tokens(&prompt, boundary, boundary, page)
                .expect("the prompt page span");
            let key = identity_for(&boot, &tokens);
            snapshot_slot += 1;
            let outcome = extend_prefix_in_place(
                &mut cached,
                page,
                entry_slot,
                snapshot_slot,
                boundary,
                key,
                &lane_pages,
                Some(&mut lease),
                0..0,
                None,
                crate::prefix_cache::StateArm::Dense,
                &mut seq,
                &mut released,
            );
            assert!(outcome.extended, "{outcome:?}");
            entry_slot = snapshot_slot;
        }
        assert_eq!(cached.len(), 1, "one copy per conversation lineage");
        assert_eq!(
            cached[0].key.span(),
            boundary,
            "the entry covers the prompt's page boundary, not the answer"
        );
        conversation = prompt;
        conversation.extend_from_slice(&answer);
        last_span = boundary;
    }
    assert_eq!(total_suffix, 9 * 48, "one suffix per later turn");
    assert_eq!(released.len(), 0, "no lineage copy was replaced");
    let mut divergent = conversation.clone();
    divergent[20] ^= 1;
    divergent.extend([9_000]);
    assert_eq!(
        admitted_lookup(&boot, &cached, &divergent, test_render(), 24, page).index,
        None,
        "a prompt that diverges inside the stored span is a miss"
    );
}

/// Two batched lanes in one wave: each restores its own checkpoint and
/// grows it independently. A lane that finishes first keeps its entry while
/// its sibling continues; no page or snapshot row is shared.
#[test]
fn two_batched_sessions_in_one_wave_keep_their_own_checkpoints() {
    let page = 16usize;
    let pool = PagePool::new(128);
    let boot = test_boot(0x11, page as u32);
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    let (tokenizer, _) = replay_tokenizer();

    let mut build = |prefix: &[u32], slot: i64, base: i64| {
        let prompt = prefix.to_vec();
        let answer = text_tokens(&tokenizer, &"z".repeat(16));
        let boundary = synthetic_span(prompt.len(), page);
        assert!(boundary < prompt.len());
        let tokens = session_store_tokens(&prompt, boundary, boundary, page).unwrap();
        let key = identity_for(&boot, &tokens);
        let total = (prompt.len() + answer.len()).div_ceil(page);
        let mut lease = pool.lease(total).unwrap();
        let page_ids: Vec<i32> = lease
            .pages()
            .iter()
            .take(boundary / page)
            .map(|id| *id as i32)
            .collect();
        assert_eq!(
            insert_prefix_releasing(
                &mut cached,
                page,
                None,
                key,
                slot,
                base,
                page_ids,
                Some(&mut lease),
                total,
                crate::prefix_cache::StateArm::Dense,
                &mut seq,
                &mut hook,
                &mut released,
            ),
            StoreOutcome::Stored
        );
        (prompt, answer, boundary)
    };
    let prefix_a = text_tokens(&tokenizer, &"a".repeat(32));
    let prefix_b = text_tokens(&tokenizer, &"b".repeat(32));
    let (prompt_a, answer_a, span_a) = build(&prefix_a, 30, 0);
    let (prompt_b, answer_b, span_b) = build(&prefix_b, 31, 16);
    assert_eq!(span_a, 16);
    assert_eq!(span_b, 16);
    assert_eq!(cached.len(), 2);

    // Both lanes receive their next turn at the same wave boundary.
    let mut next_a = prompt_a.clone();
    next_a.extend_from_slice(&answer_a);
    next_a.extend(text_tokens(&tokenizer, &"t".repeat(16)));
    let mut next_b = prompt_b.clone();
    next_b.extend_from_slice(&answer_b);
    next_b.extend(text_tokens(&tokenizer, &"u".repeat(16)));
    let hit_a = admitted_lookup(&boot, &cached, &next_a, test_render(), 24, page);
    let hit_b = admitted_lookup(&boot, &cached, &next_b, test_render(), 24, page);
    assert_eq!(cached[hit_a.index.unwrap()].slot, 30);
    assert_eq!(cached[hit_b.index.unwrap()].slot, 31);
    assert_ne!(
        hit_a.index, hit_b.index,
        "the lanes never share a checkpoint"
    );

    // Lane A finishes its turn first and extends its entry; lane B's entry
    // and pages are untouched.
    let span_b_before = cached[hit_b.index.unwrap()].key.span();
    let answer_a2 = text_tokens(&tokenizer, &"v".repeat(16));
    let boundary_a = synthetic_span(next_a.len(), page);
    let old_pages_a = cached[hit_a.index.unwrap()].stored_pages;
    let total_pages_a = (next_a.len() + answer_a2.len()).div_ceil(page);
    let mut lease_a = pool.lease(total_pages_a - old_pages_a).unwrap();
    let lane_pages_a: Vec<i32> = cached[hit_a.index.unwrap()]
        .pages
        .iter()
        .copied()
        .chain(lease_a.pages().iter().map(|id| *id as i32))
        .collect();
    let tokens_a = session_store_tokens(&next_a, boundary_a, boundary_a, page).unwrap();
    let key_a = identity_for(&boot, &tokens_a);
    let slot_a = cached[hit_a.index.unwrap()].slot;
    let outcome = extend_prefix_in_place(
        &mut cached,
        page,
        slot_a,
        50,
        boundary_a,
        key_a,
        &lane_pages_a,
        Some(&mut lease_a),
        0..0,
        None,
        crate::prefix_cache::StateArm::Dense,
        &mut seq,
        &mut released,
    );
    assert!(outcome.extended, "{outcome:?}");
    let b_after = cached
        .iter()
        .find(|entry| entry.slot == 31)
        .expect("lane B is still resident");
    assert_eq!(b_after.key.span(), span_b_before, "lane B did not move");
    assert_eq!(cached.len(), 2);
}

/// One scripted client conversation for the fake serving world.
pub(crate) struct FakeSession {
    pub(crate) conversation: Vec<u32>,
    pub(crate) cursor: u32,
    /// Last prompt page boundary the resident entry covered.
    pub(crate) span: usize,
    /// Previous prompt's length, for the boundary assertion.
    pub(crate) previous_prompt: usize,
    /// Fresh snapshot row per turn, as the ring would allocate.
    pub(crate) next_slot: i64,
}

impl FakeSession {
    pub(crate) fn new(base: u32, first_prompt: usize, next_slot: i64) -> Self {
        Self {
            conversation: (0..first_prompt as u32).map(|i| base + i).collect(),
            cursor: base + first_prompt as u32,
            span: 0,
            previous_prompt: 0,
            next_slot,
        }
    }
}

/// Play one turn on the fake world: admit, restore or prefill, then either
/// extend the resident entry through this turn's page boundary or store a
/// first one. This is the production growth path (`admitted_lookup`,
/// `session_store_tokens`, `extend_prefix_in_place`,
/// `insert_prefix_releasing`) with a page pool standing in for the device.
///
/// Returns `(cached_tokens, prompt_tokens)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fake_session_turn(
    page: usize,
    pool: &PagePool,
    boot: &PrefixBoot,
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    hook: &mut ServingPrefixHook,
    seq: &mut u64,
    released: &mut Vec<CachedPrefix>,
    session: &mut FakeSession,
    answer_len: usize,
    new_len: usize,
) -> (usize, usize) {
    let prompt = session.conversation.clone();
    let answer: Vec<u32> = (0..answer_len as u32).map(|i| session.cursor + i).collect();
    session.cursor += answer_len as u32;
    let hit = admitted_lookup(boot, cached, &prompt, test_render(), 0, page);
    let (span, index) = match hit.index {
        Some(index) => (cached[index].key.span(), Some(index)),
        None => (0, None),
    };
    if session.span > 0 {
        assert_eq!(
            span, session.span,
            "turn restores exactly the previous prompt boundary"
        );
        let previous_boundary = synthetic_span(session.previous_prompt, page);
        assert!(
            span >= previous_boundary,
            "cached span {span} does not reach the previous prompt boundary \
                 {previous_boundary}"
        );
    }
    let total_pages = (prompt.len() + answer.len()).div_ceil(page);
    let boundary = synthetic_span(prompt.len(), page);
    let tokens =
        session_store_tokens(&prompt, boundary, boundary, page).expect("a prompt page boundary");
    let key = identity_for(boot, &tokens);
    if let Some(index) = index {
        let old_pages = cached[index].stored_pages;
        let suffix_pages = total_pages.saturating_sub(old_pages);
        let mut lease = pool.lease(suffix_pages).expect("the suffix pages");
        let lane_pages: Vec<i32> = cached[index]
            .pages
            .iter()
            .copied()
            .chain(lease.pages().iter().map(|id| *id as i32))
            .collect();
        let slot = cached[index].slot;
        let snapshot_slot = session.next_slot;
        session.next_slot += 1;
        let outcome = extend_prefix_in_place(
            cached,
            page,
            slot,
            snapshot_slot,
            boundary,
            key,
            &lane_pages,
            Some(&mut lease),
            0..0,
            None,
            crate::prefix_cache::StateArm::Dense,
            seq,
            released,
        );
        assert!(outcome.extended, "turn extension: {outcome:?}");
    } else {
        let mut lease = pool.lease(total_pages).expect("the turn's pages");
        let mut page_ids: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
        page_ids.truncate(boundary / page);
        let snapshot_slot = session.next_slot;
        session.next_slot += 1;
        assert_eq!(
            insert_prefix_releasing(
                cached,
                page,
                None,
                key,
                snapshot_slot,
                0,
                page_ids,
                Some(&mut lease),
                total_pages,
                crate::prefix_cache::StateArm::Dense,
                seq,
                hook,
                released,
            ),
            StoreOutcome::Stored,
            "the first turn stores one entry"
        );
    }
    session.previous_prompt = prompt.len();
    session.span = boundary;
    session.conversation.extend(answer);
    session
        .conversation
        .extend((0..new_len as u32).map(|i| session.cursor + i));
    session.cursor += new_len as u32;
    (span, prompt.len())
}

/// The seven-turn shape on shipped defaults: after the first turn, a
/// hit restores the previous page-whole span, and the same resident entry
/// grows through each prompt and answer. The entry never stays at the first
/// prompt's 1,664-token span.
#[test]
fn seven_growing_turns_extend_one_entry_through_prompt_and_answer() {
    let page = 128usize;
    let pool = PagePool::new(512);
    let boot = test_boot(0x11, page as u32);
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    let mut session = FakeSession::new(1_000, 1_672, 500);
    let mut spans = Vec::new();
    for _ in 0..7 {
        let (cached_tokens, prompt_tokens) = fake_session_turn(
            page,
            &pool,
            &boot,
            &mut cached,
            &mut hook,
            &mut seq,
            &mut released,
            &mut session,
            160,
            479,
        );
        spans.push(cached_tokens);
        assert!(prompt_tokens > cached_tokens);
    }
    assert_eq!(spans[0], 0, "turn 1 is a cold prefill");
    assert!(
        spans[1..].windows(2).all(|pair| pair[0] < pair[1]),
        "every later hit grows: {spans:?}"
    );
    assert_eq!(cached.len(), 1);
    assert_eq!(
        cached[0].key.span(),
        session.span,
        "the entry covers the last prompt's page boundary, not its answer"
    );
    assert!(released.is_empty());
}

/// The eight-session shape on shipped defaults: 8 conversations
/// interleaved for 22 turns. Every turn from the second restores the
/// previous prompt's page boundary, so the token-weighted hit rate clears
/// the 94 % deployment gate on conversation-sized prompts even though the
/// generated answer is not claimed (a client may re-render it without the
/// reasoning it sampled; `serve::session_prompt_span`).
#[test]
fn eight_interleaved_sessions_reach_the_94_percent_hit_rate() {
    let page = 128usize;
    let pool = PagePool::new(8_192);
    let boot = test_boot(0x11, page as u32);
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    let mut sessions: Vec<FakeSession> = (0..8)
        .map(|session| FakeSession::new(session * 1_000_000, 20_000, 10_000 + session as i64 * 100))
        .collect();
    let mut prompt_tokens = 0u64;
    let mut cached_tokens = 0u64;
    for turn in 0..22 {
        for session in sessions.iter_mut() {
            let (cached_here, prompt_here) = fake_session_turn(
                page,
                &pool,
                &boot,
                &mut cached,
                &mut hook,
                &mut seq,
                &mut released,
                session,
                400,
                560,
            );
            if turn > 0 {
                assert!(cached_here > 0, "turn {turn} must hit");
                // The cold first turn is a one-time prefill, not a cache
                // read; the deployment metric is the warm turns' fraction.
                prompt_tokens += prompt_here as u64;
                cached_tokens += cached_here as u64;
            }
        }
    }
    assert_eq!(cached.len(), 8, "one entry per conversation");
    assert!(released.is_empty());
    let rate = cached_tokens as f64 / prompt_tokens as f64;
    assert!(
        rate >= 0.94,
        "the eight-session hit rate {rate:.4} is below the deployment gate"
    );
    // The pre-fix code restored the stored span only when the whole span
    // continued; with a thinking turn that span carried the answer the
    // next render drops, so the hit was zero. Restoring the previous
    // prompt's page boundary is what keeps this rate above the gate.
    assert!(
        cached_tokens > prompt_tokens / 2,
        "prompt-boundary reuse did not happen: {cached_tokens}/{prompt_tokens}"
    );
}

/// One scripted conversation on the real batched-wave seam.
pub(crate) struct WaveSession {
    pub(crate) conversation: Vec<u32>,
    pub(crate) previous_prompt: usize,
    /// Last prompt page boundary the resident entry advertised.
    pub(crate) span: usize,
}

/// The eight-session shape on the *batched wave* path: real
/// `admit_wave` (prefix decision, pin, composed prefix+suffix page list,
/// one `lease_wave`), real `stage_batch` (the staged-list check), the launch
/// seam's page-tag capture, and the production finalizer. A hit must
/// restore the entry's tag for the prefix half and grow through its answer.
///
/// `handle_batch` takes `self.cached` out while `decode_step` runs, so a
/// launch-side tag lookup by `resume.prefix_slot` sees an empty deque and
/// captures tag 0. This test reproduces that exact window: every subsequent
/// `dense_row_tags` below runs with the cache taken, which is what the wave
/// does. The entry's real tag is what `stage_batch` verified, so a capture
/// that differs is the bug.
#[test]
fn eight_interleaved_wave_sessions_restore_entry_tags_and_grow() {
    const LANES: usize = 8;
    const TURNS: usize = 22;
    const PAGE: usize = 128;
    const FIRST_PROMPT: usize = 20_000;
    const ANSWER: usize = 400;
    const NEW: usize = 560;
    let (tokenizer, _) = replay_tokenizer();
    let mut serving = session_store_serving(PAGE);
    serving.max_tokens = 1_000_000;
    serving.max_batch = LANES;
    serving.backed = Some(BackedPages {
        pages: 16_384,
        page_bytes: 65_536,
    });
    serving.slot_lo = 1;
    // The row arithmetic: 8 lanes x (1 shared head + 16 branch checkpoints)
    // = 136 retained rows, plus a live destination per lane, inside the
    // 256-row `--mtp` ring.
    serving.slot_hi = 256;
    serving.next_slot = 1;
    serving.snapshot_row_lo = 1;
    let pool = PagePool::new(16_384);
    serving.kv_pool = Some(pool.clone());
    serving
        .prefix_boot
        .as_mut()
        .expect("prefix boot")
        .capacity_pages = Some(16_384);

    let answer = |turn: usize| -> Vec<u32> {
        let ch = (b'a' + (turn % 26) as u8) as char;
        text_tokens(&tokenizer, &ch.to_string().repeat(ANSWER))
    };
    let new_tokens = |turn: usize| -> Vec<u32> {
        let ch = (b'A' + (turn % 26) as u8) as char;
        text_tokens(&tokenizer, &ch.to_string().repeat(NEW))
    };
    let mut sessions: Vec<WaveSession> = (0..LANES)
        .map(|session| {
            let ch = (b'0' + session as u8) as char;
            WaveSession {
                conversation: text_tokens(&tokenizer, &ch.to_string().repeat(FIRST_PROMPT)),
                previous_prompt: 0,
                span: 0,
            }
        })
        .collect();
    let mut prompt_tokens = 0u64;
    let mut cached_tokens = 0u64;
    let mut extensions = 0u64;
    let mut refusals_before = serving.metrics.session_extension_refusals;
    for turn in 0..TURNS {
        let mut candidates = Vec::with_capacity(LANES);
        for (lane, session) in sessions.iter().enumerate() {
            let (conn, _client) = pair();
            let mut input = chat_input_of(ember_core::stage::Sampling::default(), 512);
            input.ids = session.conversation.clone();
            candidates.push(WaveCandidate {
                stamp: RequestStamp::now(),
                conn,
                req: serde_json::json!({}),
                reply: LaneReply::Chat,
                input,
                ownership: PrefixOwnership::Batch {
                    lane,
                    max_batch: LANES,
                    page_rebinding_measured: true,
                },
                page_base: lane as i64 * 512,
                enqueued_at: std::time::Instant::now(),
            });
        }
        let mut lives = serving
            .admit_wave(candidates)
            .unwrap_or_else(|failure| panic!("wave {turn} refused: {:#}", failure.error));
        serving
            .lease_pooled_wave(&mut lives)
            .unwrap_or_else(|e| panic!("wave {turn} lease: {e:#}"));
        for (slot, lane) in lives.iter_mut().enumerate() {
            lane.slot = slot as i64;
        }
        serving
            .stage_batch(&mut lives)
            .unwrap_or_else(|e| panic!("wave {turn} staging: {e:#}"));
        assert_eq!(lives.len(), LANES, "wave {turn} lost a lane");

        // Admission reserves the prompt plus one answer page. The scripted
        // answer is `ANSWER` tokens, so exercise the production boundary
        // growth (before the step plan) at the page boundary the real decode
        // step would cross. `pending` is a published token here, not the
        // sampler's settle sentinel.
        for lane in lives.iter_mut() {
            lane.steps = ANSWER as u32;
            lane.pending = 0;
        }
        let grown = serving.grow_planned_decode_pages(&mut lives);
        assert!(
            grown.is_empty(),
            "wave {turn}: the pool ran out of growth pages"
        );

        // The launch happens while `handle_batch` has `self.cached` taken
        // out for `decode_or_abandon`; capture tags in that same window.
        let taken = std::mem::take(&mut serving.cached);
        let tags: Vec<(u64, u64)> = lives
            .iter()
            .map(|lane| serving.dense_row_tags(lane))
            .collect();
        serving.cached = taken;
        let inflight = DenseInflight {
            sequence: turn as i64 + 1,
            frame: 0,
            slots: lives.iter().map(|lane| lane.slot).collect(),
            generations: lives.iter().map(|lane| lane.resume.generation).collect(),
            prefix_tags: tags.iter().map(|(prefix, _)| *prefix).collect(),
            lease_tags: tags.iter().map(|(_, lease)| *lease).collect(),
            event: None,
            timeline: None,
            engram: None,
            staged: None,
            plan_us: 0,
            stage_us: 0,
            build_us: 0,
            launch_us: 0,
        };
        let (checks, _) =
            collect_page_tag_checks(PAGE, &inflight, &lives).expect("launch tag checks");
        let mismatches = pool.verify_all(&checks);
        assert!(
            mismatches.is_empty(),
            "wave {turn}: {} tag mismatch(es), first {:?}",
            mismatches.len(),
            mismatches.first()
        );
        let mut commit = vec![true; lives.len()];
        serving
            .fail_tag_mismatched_rows(&inflight, &mut lives, &mut commit)
            .expect("the launch checks every row");
        assert!(commit.iter().all(|c| *c), "wave {turn} refused a row");
        assert!(
            lives.iter().all(|lane| lane.failure.is_none()),
            "wave {turn} marked a lane failed"
        );

        let turn_answer = answer(turn);
        let turn_new = new_tokens(turn);
        for (lane, session) in lives.iter_mut().zip(sessions.iter_mut()) {
            let prompt = lane.ids.len();
            assert!(prompt > lane.resume.prefix_len);
            if turn > 0 {
                assert!(lane.resume.prefix_len > 0, "wave {turn} cold-pre-filled");
                let previous_boundary = synthetic_span(session.previous_prompt, PAGE);
                assert!(
                    lane.resume.prefix_len >= previous_boundary,
                    "wave {turn}: cached {} does not reach the previous prompt \
                         boundary {previous_boundary}",
                    lane.resume.prefix_len
                );
                assert!(
                    session.span > 0 && lane.resume.prefix_len == session.span,
                    "wave {turn}: hit {} is not the entry's span {}",
                    lane.resume.prefix_len,
                    session.span
                );
                extensions += 1;
            }
            assert_eq!(lane.out.len(), 0);
            lane.out = turn_answer.clone();
            lane.cache_boundary = synthetic_span(prompt, PAGE);
            lane.session_boundary = lane.cache_boundary;
            if lane.resume.prefix_len > 0 {
                serving.prefix_finish_hit_session(
                    lane.prefix_ticket.take(),
                    lane.resume.prefix_len,
                    lane.resume.prefix_slot,
                    lane.resume.snapshot_slot,
                    &lane.ids,
                    lane.cache_boundary,
                    lane.session_boundary,
                    &lane.pages,
                    lane.pool_lease.as_mut(),
                    false,
                    false,
                    crate::prefix_cache::StateArm::Dense,
                );
            } else {
                let stored = serving.prefix_store(
                    &lane.ids,
                    lane.cache_boundary,
                    lane.session_boundary,
                    false,
                    lane.resume.snapshot_slot,
                    lane.resume.page_base,
                    &lane.pages,
                    lane.pool_lease.as_mut(),
                    lane.pages.len(),
                    crate::prefix_cache::StateArm::Dense,
                    &[],
                    false,
                );
                serving.prefix_finish_miss(
                    lane.prefix_ticket.take(),
                    stored,
                    lane.resume.snapshot_slot,
                );
            }
            let entry = serving
                .cached
                .iter()
                .find(|entry| entry.slot == lane.resume.snapshot_slot)
                .expect("the finalizer publishes the entry at the destination row");
            assert_eq!(
                entry.key.span(),
                lane.cache_boundary,
                "wave {turn}: the entry did not grow to the prompt boundary"
            );
            session.span = entry.key.span();
            session.previous_prompt = prompt;
            session.conversation.extend_from_slice(&turn_answer);
            session.conversation.extend_from_slice(&turn_new);
            if turn > 0 {
                // Warm turns only: the wave's first admission is the cold
                // prefill, not a cache read.
                prompt_tokens += prompt as u64;
                cached_tokens += lane.resume.prefix_len as u64;
            }
        }
        assert_eq!(
            serving.metrics.session_extension_refusals, refusals_before,
            "wave {turn} refused a hit extension"
        );
        refusals_before = serving.metrics.session_extension_refusals;
    }
    assert_eq!(extensions, (TURNS - 1) as u64 * LANES as u64);
    assert_eq!(
        serving.metrics.session_extensions, extensions,
        "every hit lane extended exactly once"
    );
    assert_eq!(
        serving.cached.len(),
        LANES * (CHECKPOINTS_PER_CONVERSATION + 1),
        "each conversation retains the shared head plus its branch budget of \
             {CHECKPOINTS_PER_CONVERSATION} turn boundaries"
    );
    assert_eq!(
        serving
            .cached
            .iter()
            .filter(|entry| entry.is_head())
            .count(),
        LANES,
        "each conversation keeps its immutable head"
    );
    assert_eq!(serving.metrics.errors, 0, "the wave had no request errors");
    let rate = cached_tokens as f64 / prompt_tokens as f64;
    eprintln!(
        "[session-wave] 8x22 admitted/staged on the batched path with the pool on: \
             cached {cached_tokens} / prompt {prompt_tokens} = {rate:.4}, \
             extensions {extensions}, refusals {}, errors {}",
        serving.metrics.session_extension_refusals, serving.metrics.errors
    );
    assert!(
        rate >= 0.94,
        "the eight-session wave hit rate {rate:.4} is below the deployment gate"
    );
    // A chain child owns only its tail since the parent; summing the owned
    // pages must equal the pool's live ids exactly (no page stored twice).
    let resident: u64 = serving.cached.iter().map(|entry| entry.pages(PAGE)).sum();
    assert_eq!(
        pool.in_use() as u64,
        resident,
        "the pool holds exactly the resident checkpoints' owned pages; every request \
             lease returned"
    );
}

/// A commit that fails after the SSE header is out must name the failure in
/// a typed terminal frame, not close a truncated success, and must release
/// the source entry instead of leaving a pinned/poisoned one behind.
#[test]
fn a_failed_batched_commit_writes_a_typed_frame_and_invalidates_the_entry() {
    let page = 16usize;
    let mut serving = session_store_serving(page);
    let pool = PagePool::new(64);
    serving.kv_pool = Some(pool.clone());
    let mut lease = pool.lease(4).expect("the entry's pages");
    let mut entry_lease = lease.split_prefix(2).expect("the prefix half");
    let entry_tag = entry_lease.tag();
    let entry_pages: Vec<i32> = entry_lease.pages().iter().map(|id| *id as i32).collect();
    let tokens: Vec<u32> = (0..32).collect();
    let key = identity_for(serving.prefix_boot.as_ref().expect("boot"), &tokens);
    let mut released = Vec::new();
    assert_eq!(
        insert_prefix_releasing(
            &mut serving.cached,
            page,
            None,
            key,
            5,
            0,
            entry_pages.clone(),
            Some(&mut entry_lease),
            4,
            crate::prefix_cache::StateArm::Dense,
            &mut serving.prefix_seq,
            &mut serving.prefix_hook,
            &mut released,
        ),
        StoreOutcome::Stored
    );
    serving.cached[0].claim_reader();
    assert!(serving.cached[0].in_use);

    // The launch's captured epoch is stale: the source pages still carry
    // the entry's tag, but the row expected another one. The check must
    // refuse the commit and drop the entry it can no longer vouch for.
    let suffix = pool.lease(2).expect("the lane's suffix");
    let suffix_tag = suffix.tag();
    let (conn, client) = pair();
    let mut lane = test_live(conn);
    lane.streaming = true;
    lane.slot = 0;
    lane.resume.prefix_len = 32;
    lane.resume.prefix_slot = 5;
    lane.resume.snapshot_slot = 9;
    let first_page = u64::from(entry_pages[0] as u32);
    lane.pages = entry_pages;
    lane.pages
        .extend(suffix.pages().iter().map(|page| *page as i32));
    lane.pool_lease = Some(suffix);
    lane.sink.begin_sse().expect("the SSE header is out");
    assert!(
        lane.sink.start_writer(std::time::Duration::ZERO),
        "the test lane owns a writer"
    );
    let mismatch = PageTagMismatch {
        row: 0,
        slot: 0,
        page: first_page,
        expected: entry_tag + 1,
        found: entry_tag,
    };
    lane.failure = Some(anyhow::Error::new(mismatch));
    lane.done = true;
    assert_ne!(suffix_tag, entry_tag);
    assert!(
        serving.finish_lane(lane, &mut None).is_none(),
        "no pending world fact"
    );

    let reply = read_reply(client);
    assert!(
        reply.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"),
        "the committed header is preserved: {reply:?}"
    );
    assert_eq!(
        reply.matches("HTTP/1.1").count(),
        1,
        "a started stream gets no second status line: {reply:?}"
    );
    assert!(
        !reply.contains("[DONE]"),
        "a failed commit has no success tail"
    );
    assert!(
        !reply.contains("finish_reason"),
        "a failed commit publishes no finish: {reply:?}"
    );
    let (_, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    let frame = body
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .expect("a typed terminal frame");
    let payload: serde_json::Value = serde_json::from_str(frame).expect("JSON error frame");
    assert_eq!(payload["error"]["code"], "page_tag_mismatch");
    assert_eq!(payload["error"]["type"], "server_error");
    assert_eq!(serving.metrics.errors, 1, "the failure is counted once");
    assert!(
        serving.cached.iter().all(|entry| entry.slot != 5),
        "the poisoned entry is not left resident"
    );
    assert_eq!(serving.reserved_snapshots.len(), 0, "the row is released");
}

/// A pooled entry pinned by an earlier request is handed to the next
/// continuation instead of being an `in_use` miss. While the extra reader
/// exists the entry's metadata may not move; after the earlier reader
/// leaves, the same request's finalizer can extend it.
#[test]
fn a_pinned_pooled_entry_is_shared_with_a_continuing_request() {
    let page = 16usize;
    let pool = PagePool::new(64);
    let boot = test_boot(0x11, page as u32);
    let tokens: Vec<u32> = (0..64).collect();
    let key = identity_for(&boot, &tokens);
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    let mut lease = pool.lease(4).expect("four pages");
    let page_ids: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
    assert_eq!(
        insert_prefix_releasing(
            &mut cached,
            page,
            None,
            key,
            9,
            0,
            page_ids,
            Some(&mut lease),
            4,
            crate::prefix_cache::StateArm::Dense,
            &mut seq,
            &mut hook,
            &mut released,
        ),
        StoreOutcome::Stored
    );
    cached[0].claim_reader();
    assert!(cached[0].in_use);

    let mut prompt = tokens.clone();
    prompt.extend(500..532);
    let lookup = admitted_lookup(&boot, &cached, &prompt, test_render(), 0, page);
    assert_eq!(
        lookup.index,
        Some(0),
        "a pinned same-lineage entry is a shared hit, not in_use: {:?}",
        lookup.reason
    );
    cached[0].claim_reader();
    assert_eq!(cached[0].shared_readers, 1);

    let boundary = synthetic_span(prompt.len(), page);
    assert_eq!(boundary, 80);
    let tokens2 = session_store_tokens(&prompt, boundary, boundary, page).unwrap();
    let key2 = identity_for(&boot, &tokens2);
    let mut suffix = pool.lease(1).expect("one suffix page");
    let lane_pages: Vec<i32> = cached[0]
        .pages
        .iter()
        .copied()
        .chain(suffix.pages().iter().map(|id| *id as i32))
        .collect();
    let blocked = extend_prefix_in_place(
        &mut cached,
        page,
        9,
        10,
        boundary,
        key2.clone(),
        &lane_pages,
        Some(&mut suffix),
        0..0,
        None,
        crate::prefix_cache::StateArm::Dense,
        &mut seq,
        &mut released,
    );
    assert_eq!(
        blocked.reason, "shared_reader",
        "another reader keeps the state row in place"
    );
    assert!(!blocked.extended);
    assert_eq!(cached[0].key.span(), 64);

    // The earlier reader's finalizer leaves; the current reader is now the
    // only one and may commit its extension.
    cached[0].release_reader();
    cached[0].release_reader();
    assert!(!cached[0].in_use);
    let extended = extend_prefix_in_place(
        &mut cached,
        page,
        9,
        10,
        boundary,
        key2,
        &lane_pages,
        Some(&mut suffix),
        0..0,
        None,
        crate::prefix_cache::StateArm::Dense,
        &mut seq,
        &mut released,
    );
    assert!(extended.extended, "{extended:?}");
    assert_eq!(cached[0].key.span(), boundary);
    assert_eq!(cached[0].slot, 10);
}

/// A miss reason names the entry the request actually continued, not the
/// unrelated deque tail. The matching entry here is pinned (a static source
/// cannot be shared), so the honest reason is `in_use`; the unrelated tail
/// shares no token and must not stamp `prefix` over it.
#[test]
fn a_miss_reason_comes_from_the_best_matching_entry_not_the_tail() {
    let page = 16usize;
    let boot = test_boot(0x11, page as u32);
    let live_tokens: Vec<u32> = (0..64).collect();
    let live = identity_for(&boot, &live_tokens);
    let matching = CachedPrefix {
        in_use: true,
        ..cached(&live_tokens[..16], 9, 0, 4)
    };
    let unrelated = cached(&[9_000; 16], 10, 32, 4);
    let entries = std::collections::VecDeque::from([matching, unrelated]);
    let lookup = select_prefix(
        &entries,
        &live,
        live_tokens.len(),
        8,
        page,
        ContinuationMode::Ordinary,
    );
    assert_eq!(lookup.index, None);
    assert_eq!(
        lookup.reason, "in_use",
        "the matching entry's pin must be reported, not the tail's token mismatch"
    );
}

/// A store refused after its lineage predecessor was moved aside puts the
/// predecessor back. A full-prefill miss must not also destroy the entry
/// that would serve the next turn.
#[test]
fn a_refused_store_keeps_the_resident_lineage_entry() {
    let page = 16usize;
    let mut serving = session_store_serving(page);
    serving.prefix_boot.as_mut().expect("boot").capacity_pages = Some(4);
    serving.kv_pool = Some(PagePool::new(64));
    let old_tokens: Vec<u32> = (0..64).collect();
    let old_key = serving
        .prefix_boot
        .as_ref()
        .expect("boot")
        .key(old_tokens.clone(), prefix_render(false, &serving.render));
    let mut old_lease = serving.kv_pool.as_mut().expect("pool").lease(4).unwrap();
    let old_pages: Vec<i32> = old_lease.pages().iter().map(|id| *id as i32).collect();
    let mut released = Vec::new();
    assert_eq!(
        insert_prefix_releasing(
            &mut serving.cached,
            page,
            None,
            old_key,
            5,
            0,
            old_pages,
            Some(&mut old_lease),
            4,
            crate::prefix_cache::StateArm::Dense,
            &mut serving.prefix_seq,
            &mut serving.prefix_hook,
            &mut released,
        ),
        StoreOutcome::Stored
    );
    assert_eq!(serving.cached[0].key.span(), 64);

    let ids: Vec<u32> = (0..96).collect();
    let mut new_lease = serving.kv_pool.as_mut().expect("pool").lease(5).unwrap();
    let page_ids: Vec<i32> = new_lease.pages().iter().map(|id| *id as i32).collect();
    let stored = serving.prefix_store(
        &ids,
        80,
        80,
        false,
        6,
        0,
        &page_ids,
        Some(&mut new_lease),
        5,
        crate::prefix_cache::StateArm::Dense,
        &[],
        false,
    );
    assert!(!stored, "five pages cannot fit a four-page capacity");
    assert_eq!(
        serving.cached.len(),
        1,
        "the rejected store restored the predecessor"
    );
    assert_eq!(serving.cached[0].key.span(), 64);
    assert_eq!(serving.cached[0].slot, 5);
    assert_eq!(serving.metrics.session_replaced, 0);
    assert_eq!(serving.prefix_hook.metrics().invalidations, 0);
}

/// A batched wave under page pressure: 33 one-page session stores against a
/// 32-page resident capacity evict exactly one whole unpinned entry. The
/// running lanes can still be pinned; the next store is a typed refusal
/// rather than an eviction of a lane the wave is reading.
#[test]
fn a_batched_store_under_page_pressure_evicts_one_whole_entry() {
    let page = 16usize;
    let pool = PagePool::new(64);
    let boot = test_boot(0x11, page as u32);
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    for slot in 0..33i64 {
        let tokens: Vec<u32> = (0..16u32).map(|token| (slot as u32) * 16 + token).collect();
        let key = identity_for(&boot, &tokens);
        let mut lease = pool.lease(1).expect("one page for the lane");
        let page_ids: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
        assert_eq!(
            insert_prefix_releasing(
                &mut cached,
                page,
                Some(32),
                key,
                slot,
                0,
                page_ids,
                Some(&mut lease),
                1,
                crate::prefix_cache::StateArm::Dense,
                &mut seq,
                &mut hook,
                &mut released,
            ),
            StoreOutcome::Stored,
            "batched session {slot}"
        );
        // The evicted entry's lease is returned as soon as this vector is
        // dropped; keeping it would hide the pressure from the pool.
        released.clear();
    }
    assert_eq!(cached.len(), 32, "one page per resident session");
    assert_eq!(hook.metrics().evictions, 1);
    assert!(
        cached.iter().all(|entry| entry.slot != 0),
        "the least recently used whole session left"
    );

    // Every remaining lane is running (pinned): the next finished lane's
    // store is refused, and no running lane loses its checkpoint.
    for entry in cached.iter_mut() {
        entry.in_use = true;
    }
    let tokens: Vec<u32> = (0..16u32).map(|token| 50_000 + token).collect();
    let key = identity_for(&boot, &tokens);
    let mut lease = pool.lease(1).expect("the refused store's lease");
    let page_ids: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
    let outcome = insert_prefix_releasing(
        &mut cached,
        page,
        Some(32),
        key,
        40,
        0,
        page_ids,
        Some(&mut lease),
        1,
        crate::prefix_cache::StateArm::Dense,
        &mut seq,
        &mut hook,
        &mut released,
    );
    assert!(
        matches!(
            outcome,
            StoreOutcome::Rejected(crate::prefix_cache::CacheError::PinDuringEviction { .. })
        ),
        "{outcome:?}"
    );
    assert_eq!(cached.len(), 32, "no pinned session was evicted");
}

#[test]
fn a_session_extension_refuses_a_misaligned_or_diverging_span() {
    let page = 16usize;
    let pool = PagePool::new(64);
    let boot = test_boot(0x11, page as u32);
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    let ids: Vec<u32> = (0..48).collect();
    let answer: Vec<u32> = (100..120).collect();
    let span = synthetic_span(ids.len(), page);
    assert_eq!(span, 32);
    let tokens = session_store_tokens(&ids, span, span, page).expect("two pages");
    let key = identity_for(&boot, &tokens);
    let mut lease = pool.lease(2).expect("two pages");
    let page_ids: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
    insert_prefix_releasing(
        &mut cached,
        page,
        None,
        key,
        9,
        0,
        page_ids,
        Some(&mut lease),
        3,
        crate::prefix_cache::StateArm::Dense,
        &mut seq,
        &mut hook,
        &mut released,
    );
    let mut suffix = pool.lease(2).expect("two suffix pages");
    let lane_pages: Vec<i32> = cached[0]
        .pages
        .iter()
        .copied()
        .chain(suffix.pages().iter().map(|id| *id as i32))
        .collect();
    let mut prompt = ids.clone();
    prompt.extend_from_slice(&answer);
    prompt.extend([500, 501, 502]);

    // A non-page boundary cannot be the state row's endpoint.
    let misaligned = identity_for(&boot, &prompt[..34]);
    assert_eq!(
        extend_prefix_in_place(
            &mut cached,
            page,
            9,
            10,
            34,
            misaligned,
            &lane_pages,
            Some(&mut suffix),
            0..0,
            None,
            crate::prefix_cache::StateArm::Dense,
            &mut seq,
            &mut released,
        )
        .reason,
        "not_whole"
    );
    // A token divergence before the old span is never extended through.
    let mut divergent = prompt.clone();
    divergent[20] ^= 1;
    let key = identity_for(&boot, &divergent[..48]);
    assert_eq!(
        extend_prefix_in_place(
            &mut cached,
            page,
            9,
            10,
            48,
            key,
            &lane_pages,
            Some(&mut suffix),
            0..0,
            None,
            crate::prefix_cache::StateArm::Dense,
            &mut seq,
            &mut released,
        )
        .reason,
        "prefix_mismatch"
    );
    // A span that would push the resident set past the mapped page
    // capacity is refused before a page moves.
    let capacity_key = identity_for(&boot, &prompt[..48]);
    assert_eq!(
        extend_prefix_in_place(
            &mut cached,
            page,
            9,
            10,
            48,
            capacity_key,
            &lane_pages,
            Some(&mut suffix),
            0..0,
            Some(2),
            crate::prefix_cache::StateArm::Dense,
            &mut seq,
            &mut released,
        )
        .reason,
        "capacity"
    );
    assert_eq!(
        cached[0].key.span(),
        span,
        "refusals leave the entry intact"
    );
    assert_eq!(cached[0].slot, 9);
    assert_eq!(suffix.len(), 2, "refusals move no suffix page");
}

#[test]
fn a_batched_or_continuous_session_hit_stages_the_entry_prefix_and_a_suffix_only_lease() {
    use crate::contract_stage::Resume;
    let pool = PagePool::new(32);
    let prefix = pool.lease(3).expect("three prefix pages");
    let prefix_ids: Vec<i32> = prefix.pages().iter().map(|id| *id as i32).collect();
    let suffix = pool.lease(2).expect("two suffix pages");
    let resume = Resume {
        prefix_len: 48,
        prefix_slot: 9,
        snapshot_slot: 10,
        generation: 1,
        page_base: 0,
    };
    let admission = KvPoolAdmission {
        ids: suffix.pages().iter().map(|id| *id as i32).collect(),
        lease: suffix,
    };
    let (pages, lease) =
        compose_pool_window(16, &resume, &prefix_ids, admission).expect("composed");
    assert_eq!(pages.len(), 5, "3 prefix + 2 suffix pages");
    assert_eq!(&pages[..3], &prefix_ids[..]);
    assert_eq!(lease.len(), 2, "the joiner leases only its suffix");
}

#[test]
fn session_cache_metrics_are_opt_in_and_carry_the_index_counters() {
    let boot = test_boot(0x11, 16);
    let entries = std::collections::VecDeque::new();
    let hook = ServingPrefixHook::new();
    let mut view = prefix_metrics_view_from(&entries, 16, &boot, &hook);
    let metrics = Metrics {
        session_admission_hits: 2,
        session_admission_misses: 3,
        session_hit_tokens: 768,
        session_miss_tokens: 1_024,
        session_index_builds: 5,
        ..Metrics::default()
    };
    let off = metrics_body_full(&metrics, None, Some(&view));
    assert!(!off.contains("ember_session_cache_"), "{off}");
    let off_json = metrics_json_full(&metrics, None, Some(&view));
    assert!(off_json
        .get("ember_session_cache_admission_hits_total")
        .is_none());
    view.session_cache = true;
    let on = metrics_body_full(&metrics, None, Some(&view));
    let json = metrics_json_full(&metrics, None, Some(&view));
    for (name, value) in [
        ("ember_session_cache_admission_hits_total", 2),
        ("ember_session_cache_admission_misses_total", 3),
        ("ember_session_cache_true_hits_total", 2),
        ("ember_session_cache_hit_tokens_total", 768),
        ("ember_session_cache_miss_tokens_total", 1_024),
        ("ember_session_cache_index_builds_total", 5_u64),
    ] {
        assert!(
            on.contains(&format!("\n{name} {value}\n")),
            "Prometheus is missing {name}={value}:\n{on}"
        );
        assert_eq!(json[name], value);
    }
}

#[test]
fn session_growth_metrics_report_suffix_extension_and_resident_tokens() {
    let boot = test_boot(0x11, 16);
    let mut entries = std::collections::VecDeque::new();
    entries.push_back(cached(&[1u32; 32], 21, 0, 3));
    entries.push_back(cached(&[2u32; 16], 22, 3, 2));
    let hook = ServingPrefixHook::new();
    let mut view = prefix_metrics_view_from(&entries, 16, &boot, &hook);
    assert_eq!(view.resident_tokens, 48);
    assert_eq!(view.sessions, vec![(21, 32), (22, 16)]);
    view.session_cache = true;
    let metrics = Metrics {
        session_suffix_tokens: 96,
        session_extensions: 4,
        session_extension_tokens: 512,
        session_extension_pages: 4,
        session_extension_refusals: 2,
        session_row_reuses: 7,
        session_row_reuse_invalidations: 1,
        session_shared_reads: 5,
        session_replaced: 1,
        session_evictions: 3,
        session_world_misses: 7,
        ..Metrics::default()
    };
    let body = metrics_body_full(&metrics, None, Some(&view));
    let json = metrics_json_full(&metrics, None, Some(&view));
    for (name, value) in [
        ("ember_session_cache_suffix_tokens_total", 96),
        ("ember_session_cache_extensions_total", 4),
        ("ember_session_cache_extension_tokens_total", 512),
        ("ember_session_cache_extension_pages_total", 4),
        ("ember_session_cache_extension_refusals_total", 2),
        ("ember_session_cache_row_reuses_total", 7),
        ("ember_session_cache_row_reuse_invalidations_total", 1),
        ("ember_session_cache_shared_reads_total", 5),
        ("ember_session_cache_replaced_total", 1),
        ("ember_session_cache_evictions_total", 3),
        ("ember_session_cache_world_misses_total", 7),
        ("ember_session_cache_resident_tokens", 48),
    ] {
        assert!(
            body.contains(&format!("\n{name} {value}\n")),
            "Prometheus is missing {name}={value}:\n{body}"
        );
        assert_eq!(json[name], value);
    }
    assert!(
        body.contains("ember_session_cache_session_tokens{slot=\"21\"} 32"),
        "{body}"
    );
    assert!(
        body.contains("ember_session_cache_session_tokens{slot=\"22\"} 16"),
        "{body}"
    );
    assert_eq!(
        body.matches("# TYPE ember_session_cache_session_tokens gauge")
            .count(),
        1,
        "the per-slot metric must declare its TYPE once:\n{body}"
    );
    let off = metrics_body_full(&metrics, None, None);
    assert!(!off.contains("ember_session_cache_"), "{off}");
}

#[test]
fn cache_off_keeps_the_legacy_metrics_document_and_no_prefix_work() {
    // One front snapshot for both documents: the process-global admission
    // queue depth moves under parallel tests, and comparing two live reads
    // would make this identity test flaky for a reason it does not test.
    let front = front::metrics();
    let legacy = metrics_body_with_pool_and_front(&Metrics::default(), None, front);
    assert_eq!(
        metrics_body_full_with_front(&Metrics::default(), None, None, front),
        legacy,
        "cache-off Prometheus output must be byte-identical"
    );
    let json = metrics_json_full(&Metrics::default(), None, None);
    assert!(json.get("ember_prefix_hits_total").is_none());
    assert!(json.get("ember_prefix_pages_live").is_none());

    let facts = serving_facts();
    let off = prefix_decision(PrefixRoute::ChatCompletions, &facts, false);
    assert_eq!(off.code(), "caching_disabled");
    assert_eq!(storable_span(false, false, false, 64, 16), None);
    assert_eq!(storable_span(true, false, false, 64, 16), Some(48));
}

/// The whole serving transition, in order: a cold request stores and is one
/// completed miss; a later longer prompt sharing the span is one confirmed
/// hit with the restored token count; no counter moved before confirmation.
#[test]
fn a_cold_store_then_a_confirmed_hit_move_exactly_one_transition_each() {
    let boot = test_boot(0x11, 16);
    let ids: Vec<u32> = (0..64).collect();
    let mut entries = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();

    let cold = admitted_lookup(&boot, &entries, &ids, test_render(), 12, 16);
    assert_eq!(cold.index, None);
    assert_eq!(cold.reason, "identity");
    let span = storable_span(true, false, false, ids.len(), 16).expect("whole span");
    assert_eq!(span, 48);
    let key = store_key(&boot, &ids, false, &boot_render(), span).expect("complete identity");
    let mut seq = 0;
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
            &mut hook,
        ),
        StoreOutcome::Stored
    );
    let ticket = hook.grant_fresh();
    assert_eq!(hook.metrics().hits, 0);
    let mut reserved = std::collections::BTreeSet::from([9i64]);
    finish_prefix_miss(&mut hook, &mut reserved, Some(ticket), true, 9);
    assert!(reserved.is_empty(), "the snapshot reservation returned");
    assert_eq!(hook.metrics().misses, 1);
    assert_eq!(hook.metrics().stores, 1);

    // A longer prompt continuing the same span is the one real hit.
    let warm = admitted_lookup(&boot, &entries, &ids, test_render(), 12, 16);
    assert_eq!(warm.index, Some(0));
    assert_eq!(warm.reason, "eligible");
    entries[0].in_use = true;
    let ticket = hook.grant_hit();
    assert_eq!(hook.metrics().hits, 0, "the admission is not a hit yet");
    let mut hit_reserved = std::collections::BTreeSet::from([10i64]);
    finish_prefix_hit(
        &mut hook,
        &mut entries,
        &mut hit_reserved,
        Some(ticket),
        48,
        9,
        10,
        16,
    );
    assert!(!entries[0].in_use, "the source pin returned");
    assert!(hit_reserved.is_empty());
    let m = hook.metrics();
    assert_eq!(m.hits, 1);
    assert_eq!(m.reused_tokens, 48);
    assert_eq!(m.reused_pages, 3);
    assert_eq!(m.misses, 1);
    assert_eq!(m.stores, 1);
    assert_eq!(m.open_tickets, 0);

    let view = prefix_metrics_view_from(&entries, 16, &boot, &hook);
    assert_eq!(view.entries, 1);
    assert_eq!(view.pages_live, 3);
    assert_eq!(view.tickets_live, 0);
    assert_eq!(view.cache_bytes, 3 * 65_536);
}

/// A pooled session-cache boot with a real page pool and a live ring of
/// `rows` rows: the fixture `prefix_admit` needs to restore a resident
/// entry and reserve (or not reserve) a destination row.
pub(crate) fn pooled_hit_serving(page: usize, rows: i64) -> Serving {
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = page;
    serving.prefix_cache = true;
    serving.session_cache = true;
    serving.prefix_boot = Some(test_boot(0x11, page as u32));
    serving.max_batch = 4;
    serving.slot_lo = 1;
    serving.slot_hi = rows;
    serving.next_slot = 1;
    serving.snapshot_row_lo = 1;
    serving.kv_pool = Some(PagePool::new(256));
    serving.backed = Some(BackedPages {
        pages: 256,
        page_bytes: 1024,
    });
    serving
}

/// A pooled hit fixture on a continuation-mode boot: entries keyed under
/// `#continuation` and restores that demand a row the speculative arm
/// staged.
pub(crate) fn continuation_hit_serving(page: usize, rows: i64) -> Serving {
    let mut serving = pooled_hit_serving(page, rows);
    serving.mtp = true;
    let mut boot = test_boot(0x11, page as u32);
    boot.namespace = crate::serve::cache::cache_namespace(&boot.namespace, ContinuationMode::Mtp);
    boot.mode = ContinuationMode::Mtp;
    serving.prefix_boot = Some(boot);
    serving
}

/// Store one resident pooled entry `span` tokens long at `slot`, with the
/// first `span / page` ids of a fresh lease as its prefix pages, staged by
/// `arm` (the arm whose prefill wrote the row).
pub(crate) fn store_pooled_entry(
    serving: &mut Serving,
    tokens: Vec<u32>,
    slot: i64,
    span: usize,
    lease_pages: usize,
    arm: StateArm,
) -> ember_core::PageLease {
    let page = serving.page_tokens;
    let render = prefix_render(false, &serving.render);
    let key = serving
        .prefix_boot
        .as_ref()
        .expect("prefix boot")
        .key(tokens, render);
    let mut lease = serving
        .kv_pool
        .as_ref()
        .expect("pool")
        .lease(lease_pages)
        .expect("lease pages");
    let page_ids: Vec<i32> = lease
        .pages()
        .iter()
        .take(span / page)
        .map(|id| *id as i32)
        .collect();
    let mut released = Vec::new();
    assert_eq!(
        insert_prefix_releasing(
            &mut serving.cached,
            page,
            None,
            key,
            slot,
            0,
            page_ids,
            Some(&mut lease),
            lease_pages,
            arm,
            &mut serving.prefix_seq,
            &mut serving.prefix_hook,
            &mut released,
        ),
        StoreOutcome::Stored,
        "the fixture entry stores"
    );
    assert!(released.is_empty());
    lease
}

/// An `--mtp` boot's hit keeps its checkpoint in the entry's own row, like
/// the default boot's.
///
/// `hit_reuses_entry_row` read `!self.mtp`, so every hit on an `--mtp` boot
/// reserved a second ring row and the finalizer adopted it: the row was a
/// restore source only, and the next turn restored the *same* checkpoint
/// again. `gpu-661-ttft` measures that restore on the C1 70k-cached turn
/// (465 ms default boot, 910 ms `--mtp`, `prefill_us` 307,897 against
/// 741,687). The row geometry of both boots is one ring row per checkpoint,
/// so the boot flag was the only thing keeping the speculative lane off it.
///
/// The speculative arm's finalizer must then commit the extension in that
/// row; a non-reuse hit would adopt a fresh row and leave the entry at 64.
#[test]
fn an_mtp_hit_reuses_its_entry_row_and_grows_it_in_place() {
    let page = 16usize;
    let mut serving = continuation_hit_serving(page, 2);
    declare_restore_graph(&mut serving);
    let tokens: Vec<u32> = (0..64).collect();
    let _lease = store_pooled_entry(&mut serving, tokens, 1, 64, 8, StateArm::Speculative);
    assert_eq!(serving.cached[0].slot, 1);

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
    assert_eq!(admission.resume.prefix_len, 64, "the entry's span restores");
    assert_eq!(admission.resume.prefix_slot, 1);
    assert_eq!(
        admission.checkpoint_arm,
        Some(StateArm::Speculative),
        "the continuation row is the speculative arm's"
    );
    assert_eq!(
        admission.resume.snapshot_slot, 1,
        "the hit's checkpoint stays in the entry's own row"
    );
    assert!(
        serving.reserved_snapshots.is_empty(),
        "no second ring row was reserved"
    );
    assert_eq!(serving.metrics.session_row_reuses, 1);
    assert!(
        serving.cached[0].row_reuse_inflight,
        "the row is in flight until the extension commits"
    );

    let boundary = serving.mtp_store_boundary(
        continuation.len(),
        synthetic_span(continuation.len(), page),
        64,
    );
    assert_eq!(boundary, 80, "the suffix grows one whole page");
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
        &continuation,
        boundary,
        synthetic_span(continuation.len(), page),
        &lane_pages,
        Some(&mut suffix),
        false,
        false,
        StateArm::Speculative,
    );
    assert_eq!(
        serving.cached[0].key.span(),
        80,
        "the speculative hit grew the checkpoint in place"
    );
    assert_eq!(serving.cached[0].slot, 1, "the checkpoint kept its row");
    assert_eq!(serving.cached[0].arm, StateArm::Speculative);
    assert_eq!(serving.metrics.session_extensions, 1);
    assert_eq!(
        serving.metrics.session_row_reuse_invalidations, 0,
        "the committed reuse was not invalidated"
    );
    assert!(serving.reserved_snapshots.is_empty());

    // The next turn restores the grown row, still without a second row.
    let third: Vec<u32> = (0..112).collect();
    let next = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &third,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("the next turn admits");
    assert_eq!(next.resume.prefix_len, 80);
    assert_eq!(next.resume.prefix_slot, 1);
    assert_eq!(next.resume.snapshot_slot, 1);
    assert_eq!(serving.metrics.session_row_reuses, 2);
}

/// A one-lane lane whose measured arm is dense cannot commit a
/// speculative-staged row: the row it would write is one no one-lane
/// admission may read back (`arm`). The hit keeps the resident checkpoint
/// and takes a fresh destination row instead.
///
/// The arm is chosen after admission (`mtp_speculation_arm`), so the reuse
/// decision cannot make it. Without this guard the dense write would land in
/// the entry's own row and the finalizer's refused extension would
/// invalidate a checkpoint the next speculative turn could have restored.
#[test]
fn a_dense_one_lane_prefill_keeps_a_speculative_checkpoint() {
    let page = 16usize;
    let mut serving = continuation_hit_serving(page, 4);
    declare_restore_graph(&mut serving);
    let tokens: Vec<u32> = (0..64).collect();
    let _lease = store_pooled_entry(&mut serving, tokens, 1, 64, 8, StateArm::Speculative);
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
    assert_eq!(admission.resume.snapshot_slot, 1, "the hit reuses its row");

    let mut resume = admission.resume;
    assert!(
        serving.settle_hit_destination_row(
            &mut resume,
            admission.checkpoint_arm,
            StateArm::Dense,
            &continuation,
            8,
        ),
        "the other arm's prefill moves the destination"
    );
    assert_ne!(
        resume.snapshot_slot, resume.prefix_slot,
        "the entry's row is no longer this request's destination"
    );
    assert!(
        !serving.cached[0].row_reuse_inflight,
        "the entry's row is not in flight"
    );
    assert!(
        serving.reserved_snapshots.contains(&resume.snapshot_slot),
        "the fresh destination row is reserved for this request"
    );
    // The same arm settles nothing: the rows already agree.
    let mut same = resume;
    assert!(!serving.settle_hit_destination_row(
        &mut same,
        admission.checkpoint_arm,
        StateArm::Speculative,
        &continuation,
        8,
    ));

    let boundary = serving.mtp_store_boundary(
        continuation.len(),
        synthetic_span(continuation.len(), page),
        64,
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
        resume.prefix_len,
        resume.prefix_slot,
        resume.snapshot_slot,
        &continuation,
        boundary,
        synthetic_span(continuation.len(), page),
        &lane_pages,
        Some(&mut suffix),
        false,
        false,
        StateArm::Dense,
    );
    assert_eq!(
        serving.cached[0].key.span(),
        64,
        "the speculative checkpoint keeps its span"
    );
    assert_eq!(serving.cached[0].slot, 1);
    assert_eq!(serving.cached[0].arm, StateArm::Speculative);
    assert_eq!(serving.metrics.session_extension_refusals, 1);
    assert_eq!(
        serving.metrics.session_row_reuse_invalidations, 0,
        "a kept checkpoint is not a stale reused row"
    );
    assert!(
        serving.reserved_snapshots.is_empty(),
        "the fresh row was released with the hit"
    );
}

/// A restoring hit leaves its checkpoint in the entry's own snapshot row.
/// The restore launch reads that row first and the ladder's split snapshot
/// rewrites it at the new prompt boundary, so a live hit lane costs no
/// second ring row. Reserving one is what makes the 32-row ring reclaim a
/// resident session whenever a wave has more lanes than spare rows; the
/// next turn of the reclaimed session is then a `prefix` miss even though
/// this request was a confirmed hit.
#[test]
fn a_pooled_hit_reuses_its_entry_row_and_reserves_no_second_one() {
    let page = 16usize;
    let mut serving = pooled_hit_serving(page, 2);
    let tokens: Vec<u32> = (0..64).collect();
    let _lease = store_pooled_entry(&mut serving, tokens, 1, 64, 8, StateArm::Dense);
    assert_eq!(serving.cached.len(), 1);
    assert_eq!(serving.cached[0].slot, 1);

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
    assert_eq!(admission.resume.prefix_len, 64, "the entry's span restores");
    assert_eq!(admission.resume.prefix_slot, 1);
    assert_eq!(
        admission.resume.snapshot_slot, 1,
        "the hit's checkpoint stays in the entry's own row"
    );
    assert!(
        serving.reserved_snapshots.is_empty(),
        "no second ring row was reserved"
    );
    assert_eq!(serving.metrics.session_row_reuses, 1);
    assert_eq!(
        serving.cached.len(),
        1,
        "the source entry is still resident"
    );
    assert_eq!(
        serving.prefix_hook.metrics().invalidations,
        0,
        "no resident entry was reclaimed"
    );
}

/// The ring-pressure shape the replay hit: every ring row holds a resident
/// entry, so the pre-fix hit admission has to reclaim one to get its
/// destination row. A confirmable hit must not cost another session's
/// entry; with row reuse the cache keeps both entries and invalidates none.
#[test]
fn a_hit_under_ring_pressure_does_not_reclaim_another_session_entry() {
    let page = 16usize;
    let mut serving = pooled_hit_serving(page, 2);
    let first: Vec<u32> = (0..64).collect();
    let second: Vec<u32> = (1_000..1_064).collect();
    let _first_lease = store_pooled_entry(&mut serving, first.clone(), 1, 64, 8, StateArm::Dense);
    let _second_lease = store_pooled_entry(&mut serving, second, 2, 64, 8, StateArm::Dense);
    assert_eq!(serving.cached.len(), 2, "both ring rows hold entries");

    let mut continuation = first.clone();
    continuation.extend(100..132);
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
    assert_eq!(admission.resume.prefix_slot, 1);
    assert_eq!(admission.resume.snapshot_slot, 1);
    assert_eq!(
        serving.cached.len(),
        2,
        "the other session's entry survives the hit"
    );
    assert_eq!(
        serving.prefix_hook.metrics().invalidations,
        0,
        "a confirmed hit must not invalidate a resident entry"
    );
    assert_eq!(serving.metrics.session_row_reuses, 1);
    assert!(serving.reserved_snapshots.is_empty());
}

/// A hit that already has a shared reader cannot move the row under it:
/// the second reader keeps the old endpoint and gets a fresh destination
/// row instead.
#[test]
fn a_shared_reader_hit_still_reserves_a_second_row() {
    let page = 16usize;
    let mut serving = pooled_hit_serving(page, 4);
    let tokens: Vec<u32> = (0..64).collect();
    let _lease = store_pooled_entry(&mut serving, tokens, 1, 64, 8, StateArm::Dense);
    serving.cached[0].in_use = true;
    serving.cached[0].shared_readers = 1;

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
        .expect("the shared continuation admits");
    assert_eq!(admission.resume.prefix_slot, 1);
    assert_ne!(
        admission.resume.snapshot_slot, 1,
        "a shared reader may not move the row"
    );
    assert!(
        serving
            .reserved_snapshots
            .contains(&admission.resume.snapshot_slot),
        "the fresh destination row is reserved"
    );
    assert_eq!(serving.metrics.session_row_reuses, 0);
    assert_eq!(serving.metrics.session_shared_reads, 1);
}

/// The finalizer commits the extension into the reused row: the same slot
/// survives as the entry's checkpoint and the entry grows to the new
/// prompt boundary, so the next turn restores the longer span.
#[test]
fn a_hit_extends_its_entry_in_the_reused_row() {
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
    serving.prefix_finish_hit_session(
        admission.ticket,
        admission.resume.prefix_len,
        admission.resume.prefix_slot,
        admission.resume.snapshot_slot,
        &grown,
        80,
        80,
        &lane_pages,
        Some(&mut suffix),
        false,
        false,
        crate::prefix_cache::StateArm::Dense,
    );
    assert_eq!(serving.cached.len(), 1);
    assert_eq!(serving.cached[0].slot, 1, "the checkpoint row is unchanged");
    assert_eq!(serving.cached[0].key.span(), 80);
    assert_eq!(serving.cached[0].stored_pages, 5);
    assert_eq!(serving.cached[0].pages.len(), 5);
    assert_eq!(serving.metrics.session_extensions, 1);
    assert_eq!(serving.metrics.session_extension_tokens, 16);
    assert_eq!(serving.metrics.session_extension_refusals, 0);
    assert_eq!(serving.metrics.session_row_reuse_invalidations, 0);
    assert!(!serving.cached[0].in_use, "the hit pin returned");
    assert!(serving.reserved_snapshots.is_empty());
}

/// A speculative lane's continuation stores, restores and grows.
///
/// An `--mtp` boot used to refuse a page-pool lease, so its session cache
/// fell back to the static slices and an MTP hit could never grow its entry
/// . With the pool wired through the speculative ladder the
/// whole cycle is one conversation: turn 1 snapshots the last whole prompt
/// page and stores it, turn 2 restores that row, prefills only the suffix
/// and snapshots the next page boundary, and the hit finalizer adopts the
/// row and the suffix's first page into the resident entry.
#[test]
fn an_mtp_turn_stores_restores_and_grows_one_continuation_entry() {
    let page = 16usize;
    let mut serving = continuation_hit_serving(page, 4);
    declare_restore_graph(&mut serving);
    // Turn 1: the publisher-resume ladder's single checkpoint. The
    // speculative arm is the one that stages a continuation checkpoint, so
    // it is the arm this entry records and the one its restore demands.
    let first: Vec<u32> = (0..80).collect();
    let store = serving.mtp_store_boundary(first.len(), synthetic_span(first.len(), page), 0);
    assert_eq!(store, 64, "a fresh turn stores its last whole prompt page");
    let _lease = store_pooled_entry(
        &mut serving,
        first[..store].to_vec(),
        1,
        store,
        8,
        StateArm::Speculative,
    );
    assert_eq!(serving.cached[0].key.span(), 64);
    // Turn 2: same conversation, one answer longer.
    let grown: Vec<u32> = (0..96).collect();
    let session_boundary = synthetic_span(grown.len(), page);
    assert_eq!(
        session_boundary, 80,
        "the next replay reproduces five whole pages"
    );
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
    assert_eq!(admission.resume.prefix_len, 64, "turn 1's checkpoint");
    let boundary =
        serving.mtp_store_boundary(grown.len(), session_boundary, admission.resume.prefix_len);
    assert_eq!(
        boundary, 80,
        "the resume ladder snapshots the grown boundary"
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
        session_boundary,
        &lane_pages,
        Some(&mut suffix),
        false,
        false,
        StateArm::Speculative,
    );
    assert_eq!(serving.cached.len(), 1, "one conversation, one entry");
    assert_eq!(
        serving.cached[0].key.span(),
        80,
        "the entry grew to the new boundary"
    );
    assert_eq!(serving.cached[0].stored_pages, 5);
    assert_eq!(serving.metrics.session_extensions, 1);
    assert_eq!(serving.metrics.session_extension_tokens, 16);
    assert_eq!(serving.metrics.session_extension_refusals, 0);
    assert!(!serving.cached[0].in_use, "the hit pin returned");
    assert!(serving.reserved_snapshots.is_empty());
}

/// The dense arm restores a speculative-staged entry, and only the arm that
/// staged the row may grow it.
///
/// The mode is a boot fact and the arm is policy inside one boot, so the
/// cache key (namespace included) does not move when the policy flips. The
/// safe direction survives that flip: a speculative-staged row is a
/// checkpoint the dense ladder may restore — it never consumes the draft
/// state the continuation prefill wrote — and the dense ladder plans the
/// same block base the speculative ladder would. What it may not do is move
/// the entry to its own snapshot row: the extension commits this turn's
/// snapshot, so a different arm would leave the entry advertising a row the
/// other arm staged (`extend_prefix_in_place` refuses `arm`). The staging
/// path therefore settles the destination before the ladder runs
/// (`settle_hit_destination_row`): this lane keeps the entry's row as its
/// restore source and snapshots into a fresh row. The turn completes as a
/// hit at the old span, and a later same-arm turn grows it.
#[test]
fn a_dense_arm_restores_a_speculative_entry_and_grows_it() {
    let page = 16usize;
    let mut serving = continuation_hit_serving(page, 4);
    declare_restore_graph(&mut serving);
    let first: Vec<u32> = (0..80).collect();
    let store = serving.mtp_store_boundary(first.len(), synthetic_span(first.len(), page), 0);
    let _lease = store_pooled_entry(
        &mut serving,
        first[..store].to_vec(),
        1,
        store,
        8,
        StateArm::Speculative,
    );
    let stored_key = serving.cached[0].key.domain_digest();

    // The dense arm plans the same checkpoint and the same suffix windows.
    let resumed: Vec<u32> = (0..96).collect();
    let resume = crate::contract_stage::Resume {
        prefix_len: 64,
        prefix_slot: serving.cached[0].slot,
        snapshot_slot: 2,
        generation: 1,
        page_base: 0,
    };
    let boundary = serving.mtp_store_boundary(
        resumed.len(),
        synthetic_span(resumed.len(), page),
        resume.prefix_len,
    );
    assert_eq!(
        boundary, 80,
        "the dense arm snapshots the same grown boundary"
    );
    let (dense, dense_windows) = serving
        .plan_ladder(
            resumed.len(),
            8,
            &resume,
            &[],
            None,
            true,
            true,
            80,
            false,
            true,
        )
        .expect("the dense arm plans");
    assert!(
        dense[0].starts_with("restore"),
        "the dense arm restores the speculative row: {dense:?}"
    );
    assert!(
        dense_windows
            .iter()
            .flatten()
            .all(|(start, _)| *start >= 64),
        "the dense arm prefills only the suffix: {dense_windows:?}"
    );

    // A dense-arm extension of that entry is refused: the row it would
    // commit is this turn's snapshot, not the one the entry describes.
    let admission = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &resumed,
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
    assert_eq!(admission.resume.prefix_len, 64, "turn 1's checkpoint");
    let mut suffix = serving
        .kv_pool
        .as_ref()
        .expect("pool")
        .lease(4)
        .expect("suffix pages");
    let mut lane_pages = serving.cached[0].pages.clone();
    lane_pages.extend(suffix.pages().iter().take(1).map(|page| *page as i32));
    // The staging seam the production single path runs once the dense arm
    // is chosen: the entry's row is not this turn's destination.
    let mut resume = admission.resume;
    assert!(
        serving.settle_hit_destination_row(
            &mut resume,
            admission.checkpoint_arm,
            StateArm::Dense,
            &resumed,
            8,
        ),
        "the dense lane's destination moves off the speculative row"
    );
    serving.prefix_finish_hit_session(
        admission.ticket,
        resume.prefix_len,
        resume.prefix_slot,
        resume.snapshot_slot,
        &resumed,
        boundary,
        synthetic_span(resumed.len(), page),
        &lane_pages,
        Some(&mut suffix),
        false,
        false,
        StateArm::Dense,
    );
    assert_eq!(
        serving.metrics.session_extension_refusals, 1,
        "a cross-arm extension is refused"
    );
    assert_eq!(serving.metrics.session_extensions, 0);
    assert_eq!(
        serving.cached[0].key.span(),
        64,
        "the checkpoint keeps the span its row holds"
    );
    assert_eq!(serving.cached[0].arm, StateArm::Speculative);

    // The arm that staged the row is the one that grows it.
    let grown = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &resumed,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("the next turn admits");
    assert_eq!(grown.resume.prefix_len, 64, "the entry is still readable");
    let mut suffix = serving
        .kv_pool
        .as_ref()
        .expect("pool")
        .lease(4)
        .expect("suffix pages");
    let mut lane_pages = serving.cached[0].pages.clone();
    lane_pages.extend(suffix.pages().iter().take(1).map(|page| *page as i32));
    serving.prefix_finish_hit_session(
        grown.ticket,
        grown.resume.prefix_len,
        grown.resume.prefix_slot,
        grown.resume.snapshot_slot,
        &resumed,
        boundary,
        synthetic_span(resumed.len(), page),
        &lane_pages,
        Some(&mut suffix),
        false,
        false,
        StateArm::Speculative,
    );
    assert_eq!(serving.metrics.session_extensions, 1);
    assert_eq!(serving.cached[0].key.span(), 80, "the same arm grew it");
    assert_eq!(serving.cached[0].arm, StateArm::Speculative);
    assert_eq!(
        serving.cached[0].key.domain_digest(),
        stored_key,
        "same mode, same key"
    );
    let next: Vec<u32> = (0..128).collect();
    let read_back = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &next,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("the next turn admits");
    assert_eq!(read_back.resume.prefix_len, 80);
}

/// A C4 wave's dense checkpoint is stored and grows across turns.
///
/// C1 stores a speculative checkpoint because its turns are one-lane. A
/// four-lane wave is dense by construction (`ArmReason::MultiLane`), so the
/// old `dense_arm` gate suppressed every store and every cross-arm
/// extension: the pool kept only the short C1 spans, and each C4 turn
/// re-prefilled its growing suffix. The receipt measures that as
/// 529,494 prefill tokens against the default arm's 319,958, cached 28.9 %
/// against 57.1 %, and nine `dense_arm` suppressions against zero. This is
/// the same four-lane admission shape on CPU.
#[test]
fn an_mtp_boot_stores_and_grows_a_dense_wave_checkpoint_at_c4() {
    let page = 16usize;
    let mut serving = continuation_hit_serving(page, 8);
    declare_restore_graph(&mut serving);
    let suppressed = |serving: &Serving| {
        serving
            .metrics
            .session_store_suppressed
            .get("dense_arm")
            .copied()
            .unwrap_or(0)
    };
    // C1 left one speculative checkpoint for this conversation.
    let first: Vec<u32> = (0..80).collect();
    let store = serving.mtp_store_boundary(first.len(), synthetic_span(first.len(), page), 0);
    assert_eq!(store, 64, "the fixture's first turn stores 64 tokens");
    let _lease = store_pooled_entry(
        &mut serving,
        first[..store].to_vec(),
        1,
        store,
        8,
        StateArm::Speculative,
    );

    // Turn 2 of a four-lane cohort. The admission may read the
    // speculative row; the dense prefill's extension re-stamps it.
    let second: Vec<u32> = (0..96).collect();
    let boundary =
        serving.mtp_store_boundary(second.len(), synthetic_span(second.len(), page), store);
    assert_eq!(boundary, 80);
    let admission = serving
        .prefix_admit_with_cohort(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &second,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
            4,
        )
        .expect("the C4 continuation admits");
    assert_eq!(admission.resume.prefix_len, 64, "C1's checkpoint hits");
    assert_eq!(
        admission.checkpoint_arm,
        Some(StateArm::Speculative),
        "the hit names the row's arm"
    );
    let mut suffix = serving
        .kv_pool
        .as_ref()
        .expect("pool")
        .lease(4)
        .expect("suffix pages");
    let mut lane_pages = serving.cached[0].pages.clone();
    lane_pages.extend(suffix.pages().iter().take(1).map(|page| *page as i32));
    serving.prefix_finish_hit_session_with_dense(
        admission.ticket,
        admission.resume.prefix_len,
        admission.resume.prefix_slot,
        admission.resume.snapshot_slot,
        &second,
        boundary,
        synthetic_span(second.len(), page),
        &lane_pages,
        Some(&mut suffix),
        false,
        false,
        StateArm::Dense,
        true,
    );
    assert_eq!(
        serving.cached[0].key.span(),
        80,
        "the dense wave grew the checkpoint"
    );
    assert_eq!(serving.cached[0].arm, StateArm::Dense);
    assert_eq!(suppressed(&serving), 0, "no dense-arm suppression");

    // Turn 3 is the same wave shape: the grown dense entry is a hit and
    // grows again. Before the fix this admission was an `arm` miss and the
    // store was suppressed, so the entry never moved past 64.
    let third: Vec<u32> = (0..128).collect();
    let boundary =
        serving.mtp_store_boundary(third.len(), synthetic_span(third.len(), page), boundary);
    assert_eq!(boundary, 112);
    let admission = serving
        .prefix_admit_with_cohort(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &third,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
            4,
        )
        .expect("the next C4 turn admits");
    assert_eq!(admission.resume.prefix_len, 80);
    assert_eq!(admission.checkpoint_arm, Some(StateArm::Dense));
    let mut suffix = serving
        .kv_pool
        .as_ref()
        .expect("pool")
        .lease(4)
        .expect("suffix pages");
    let mut lane_pages = serving.cached[0].pages.clone();
    lane_pages.extend(suffix.pages().iter().take(2).map(|page| *page as i32));
    serving.prefix_finish_hit_session_with_dense(
        admission.ticket,
        admission.resume.prefix_len,
        admission.resume.prefix_slot,
        admission.resume.snapshot_slot,
        &third,
        boundary,
        synthetic_span(third.len(), page),
        &lane_pages,
        Some(&mut suffix),
        false,
        false,
        StateArm::Dense,
        true,
    );
    assert_eq!(serving.cached[0].key.span(), 112);
    assert_eq!(serving.cached[0].arm, StateArm::Dense);
    assert_eq!(suppressed(&serving), 0);

    // A one-lane request restores the dense checkpoint too. Its prefill is
    // forced dense by the arm chooser (`ArmReason::DenseCheckpoint`), so a C1
    // one-lane dense probe's span is not lost to the measured pass.
    let closer: Vec<u32> = (0..144).collect();
    let hit = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &closer,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("the one-lane continuation admits");
    assert_eq!(hit.resume.prefix_len, 112, "the dense checkpoint restores");
    assert_eq!(
        hit.checkpoint_arm,
        Some(StateArm::Dense),
        "the hit names the dense row the prefill must run"
    );
    serving.prefix_finish_hit(
        hit.ticket,
        hit.resume.prefix_len,
        hit.resume.prefix_slot,
        hit.resume.snapshot_slot,
    );
}

/// The admission cohort bounds the mask. With the default limit four, an
/// eight-lane admission restores the dense-staged row, while a four-lane
/// admission must miss it: restoring would force the lane dense
/// (`ArmReason::DenseCheckpoint`) and `demote_dense_wave` would drop every
/// sibling's sidecar. One resident row proves both sides of the cap.
#[test]
fn a_bounded_mask_uses_the_admission_cohort() {
    let page = 16usize;
    let mut serving = continuation_hit_serving(page, 8);
    declare_restore_graph(&mut serving);
    serving.mtp_costs.cohort_mask_limit = crate::mtp_cohort::DEFAULT_COHORT_MASK_LIMIT;
    let first: Vec<u32> = (0..80).collect();
    let _lease = store_pooled_entry(
        &mut serving,
        first[..64].to_vec(),
        1,
        64,
        8,
        StateArm::Dense,
    );

    // Above the cap: the dense row is the prefill's own arm and restores.
    let second: Vec<u32> = (0..96).collect();
    let hit = serving
        .prefix_admit_with_cohort(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &second,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
            8,
        )
        .expect("the eight-lane continuation admits");
    assert_eq!(hit.resume.prefix_len, 64, "the full span restores");
    assert_eq!(hit.checkpoint_arm, Some(StateArm::Dense));
    serving.prefix_finish_hit(
        hit.ticket,
        hit.resume.prefix_len,
        hit.resume.prefix_slot,
        hit.resume.snapshot_slot,
    );

    // Within the cap: the same resident row is an `arm` miss, not a hit.
    let miss = serving
        .prefix_admit_with_cohort(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &second,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
            4,
        )
        .expect("the masked continuation admits on a fresh prefill");
    assert_eq!(miss.resume.prefix_len, 0, "the dense row is not restored");
    assert_eq!(miss.checkpoint_arm, None, "no dense arm was selected");
    assert_eq!(serving.cached.len(), 1, "the entry stays resident");
    assert_eq!(serving.cached[0].arm, StateArm::Dense);
    assert_eq!(serving.cached[0].key.span(), 64);
}

/// The continuation-mode namespace is part of the cache identity: the same
/// boot's ordinary namespace is not a candidate for a continuation entry,
/// and vice versa. This is the dense-vs-speculative separation hyperflare's
/// host store makes with its continuation-state byte.
#[test]
fn a_dense_namespace_does_not_restore_a_continuation_entry() {
    let page = 16usize;
    let mut serving = pooled_hit_serving(page, 4);
    declare_restore_graph(&mut serving);
    serving.mtp = true;
    let ordinary = serving
        .prefix_boot
        .as_ref()
        .expect("prefix boot")
        .namespace
        .clone();
    let continuation = crate::serve::cache::cache_namespace(&ordinary, ContinuationMode::Mtp);
    assert_ne!(ordinary, continuation, "the prefix is namespaced by mode");
    serving.prefix_boot.as_mut().expect("prefix boot").namespace = continuation.clone();
    let tokens: Vec<u32> = (0..80).collect();
    let _lease = store_pooled_entry(
        &mut serving,
        tokens[..64].to_vec(),
        1,
        64,
        8,
        StateArm::Dense,
    );
    let grown: Vec<u32> = (0..96).collect();
    let hit = serving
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
    assert_eq!(
        hit.resume.prefix_len, 64,
        "the continuation namespace reads its entry"
    );
    // A dense boot of the same package is the ordinary namespace: identical
    // tokens, no candidate.
    serving.prefix_boot.as_mut().expect("prefix boot").namespace = ordinary;
    let miss = serving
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
        .expect("the dense request admits as a miss");
    assert_eq!(
        miss.resume.prefix_len, 0,
        "the dense namespace cannot read it"
    );
    assert_eq!(
        serving.metrics.session_admission_misses, 1,
        "the dense request counted the miss"
    );
}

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
    lane.ids = continuation;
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
    lane.ids = continuation;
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
        let window = restore_destination(&entry, prompt_len, budget, 16, Some(64))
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
    assert!(restore_destination(&entry, 144, 0, 16, Some(64)).is_some());
    assert!(restore_destination(&entry, 48, 12, 16, Some(64)).is_none());
}

/// A destination that would name a page past the mapped plane is not a hit:
/// the request falls back to a full prefill the allocator can place.
#[test]
fn a_growing_destination_past_the_backing_is_not_a_hit() {
    let entry = cached(&[1; 48], 9, 60, 5);
    assert!(
        restore_destination(&entry, 128, 12, 16, Some(64)).is_none(),
        "60 + 9 > 64 backed pages"
    );
    assert!(restore_destination(&entry, 128, 12, 16, Some(69)).is_some());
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
    let window = restore_destination(&entry, 128, 12, 16, Some(64)).unwrap();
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
    let window_a = restore_destination(&entries[0], 40, 12, 16, Some(64))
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

pub(crate) fn boot_render() -> ember_core::RenderOptions {
    ember_core::RenderOptions::default()
}

/// A resume graph is a sampling launch in the writer proof, so it must be
/// one here too; otherwise a resumed request can publish a token with no
/// logprob flag staged and no row read.
#[test]
fn resume_kind_is_a_sampling_launch_like_the_writer_proof() {
    let graph = |name: &str, kind: u64| ember_core::GraphContract {
        pending_token: None,
        name: name.to_string(),
        kind,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: Vec::new(),
    };
    let pkg = crate::contract_stage::PackageContracts {
        path: std::path::PathBuf::from("/test/package"),
        model: ember_core::ModelContract {
            version: 0,
            vocabulary: 32,
            vision: Default::default(),
            cache: Default::default(),
            frontend: Default::default(),
            audio: None,
            graphs: vec![
                graph("init1", 1),
                graph("prefill128", 4),
                graph("decode1", 5),
                graph("resume1", 6),
                graph("speculative1x1", 8),
                graph("logprob64", 12),
            ],
        },
        frontend: Default::default(),
        max_sequence_tokens: 8192,
        serving_page_tokens: 0,
        serving_concurrency: 0,
        serving_model_id: String::new(),
        serving_snapshots: 0,
        prefill_chunk_size: 0,
    };
    for (name, expected) in [
        ("init1", false),
        ("prefill128", true),
        ("decode1", true),
        ("resume1", true),
        ("speculative1x1", true),
        ("logprob64", true),
    ] {
        assert_eq!(is_sampling_launch(&pkg, name), expected, "{name}");
    }
    assert_eq!(signed_vocabulary(&pkg).unwrap(), 32);
    let mut huge = pkg;
    huge.model.vocabulary = u64::MAX;
    assert!(
        signed_vocabulary(&huge).is_err(),
        "an unrepresentable signed vocabulary must fail closed"
    );
}
#[test]
fn completions_logprobs_validate_then_map_their_named_refusals() {
    let tokenizer = wire_tokenizer();
    let geometry = LogprobGeometry {
        frames: 2,
        lanes: 1,
        positions: 8,
        fields: 42,
        top_k: 20,
        selection_ids: false,
    };
    let body = serde_json::json!({
        "prompt": "hello", "max_tokens": 2, "logprobs": 3, "temperature": 0
    });
    let plan = completion_plan_with(&tokenizer, &body, true, true, false, Some(&geometry), None)
        .expect("a package with K=20 serves logprobs=3");
    assert_eq!(plan.logprobs.expect("validated plan").plan.top, 3);

    let error = completion_plan_with(&tokenizer, &body, true, true, false, None, None)
        .expect_err("no buffers is logprobs_unavailable");
    assert_eq!(error.code, Some("logprobs_unavailable"));

    let surface = crate::logprobs_claim::SurfaceError {
        code: "logprobs_writer_unproven",
        detail: "writer missing".into(),
    };
    let error = completion_plan_with(&tokenizer, &body, true, true, false, None, Some(&surface))
        .expect_err("an unproven table keeps its named code");
    assert_eq!(error.code, Some("logprobs_writer_unproven"));

    for (body, needle) in [
        (
            serde_json::json!({"prompt": ["a", "b"], "max_tokens": 2, "logprobs": 1}),
            "single-choice",
        ),
        (
            serde_json::json!({"prompt": "a", "max_tokens": 0, "logprobs": 1}),
            "max_tokens > 0",
        ),
        (
            serde_json::json!({"prompt": "a", "max_tokens": 2, "logprobs": 1, "echo": true}),
            "prompt logprobs",
        ),
    ] {
        let error =
            completion_plan_with(&tokenizer, &body, true, true, false, Some(&geometry), None)
                .expect_err("unsupported completion logprob combination");
        assert!(error.message.contains(needle), "{}", error.message);
    }

    // An explicit `prompt_logprobs:false` used to erase the
    // echo-derived control and let generation logprobs through. Both the
    // buffered and streaming shapes must refuse before any generation.
    for stream in [false, true] {
        for prompt_logprobs in [
            serde_json::json!(false),
            serde_json::json!(0),
            serde_json::json!(2),
        ] {
            let body = serde_json::json!({
                "prompt": "a",
                "max_tokens": 2,
                "logprobs": 1,
                "echo": true,
                "prompt_logprobs": prompt_logprobs,
                "stream": stream,
            });
            let error =
                completion_plan_with(&tokenizer, &body, true, true, false, Some(&geometry), None)
                    .expect_err("echo + generation logprobs must be refused");
            assert_eq!(error.code, Some("prompt_logprobs_unavailable"));
            assert!(
                error.message.contains("prompt logprobs"),
                "{}",
                error.message
            );
        }
    }
    // Echo without a logprob control keeps its established shape.
    let echo = completion_plan_with(
        &tokenizer,
        &serde_json::json!({"prompt": "a", "max_tokens": 2, "echo": true}),
        true,
        true,
        false,
        Some(&geometry),
        None,
    )
    .expect("plain echo is unchanged");
    assert!(echo.request.echo);
    assert!(echo.logprobs.is_none());

    let error = completion_plan_with(&tokenizer, &body, true, false, false, Some(&geometry), None)
        .expect_err("template replay refuses");
    assert!(error.message.contains("--contract"), "{}", error.message);

    let error = completion_plan_with(&tokenizer, &body, true, true, true, Some(&geometry), None)
        .expect_err("MTP refuses");
    assert!(error.message.contains("--no-mtp"), "{}", error.message);
}

/// The DSV41 decode shape, end to end over the real staging and the real
/// completion finalizer: a prefill publishes the first token, each decode
/// consumes the previous sample from `request_pending_token` and publishes
/// the next one, and the production `completion_choice_text` renders nine
/// tokens with `finish_reason: stop`.
#[test]
fn a_pending_page_decode_completes_nine_tokens_with_stop() {
    use crate::contract_stage::pending_page_cpu::{completions, FIRST_TOKEN};
    let completion = completions(10, &[FIRST_TOKEN + 9], 1)
        .pop()
        .expect("one completion");
    assert!(completion.stopped);
    assert_eq!(
        completion.tokens,
        (FIRST_TOKEN..FIRST_TOKEN + 9).collect::<Vec<_>>()
    );

    let (tokenizer, _) = replay_tokenizer();
    let body = serde_json::json!({"prompt": "a", "max_tokens": 10});
    let (plan, group) = completion_test_group(&tokenizer, body);
    let (conn, _client) = pair();
    let lane = completion_test_lane(
        conn,
        &group,
        &plan,
        0,
        0,
        "a",
        completion.tokens.clone(),
        completion.stopped,
        completion.tokens.len(),
    );
    let (text, finish) = completion_choice_text(&tokenizer, &lane).expect("the finalizer renders");
    assert_eq!(text, "abcdefghi", "nine sampled tokens become text");
    assert_eq!(finish, "stop", "the package stop id ends the answer");
}

/// The same path without a stop id spends its budget: nine sampled tokens
/// and `finish_reason: length`, not a silent short answer.
#[test]
fn a_pending_page_decode_reports_length_at_the_budget() {
    use crate::contract_stage::pending_page_cpu::completions;
    let completion = completions(9, &[], 1).pop().expect("one completion");
    assert!(!completion.stopped);
    assert_eq!(completion.tokens.len(), 9);

    let (tokenizer, _) = replay_tokenizer();
    let body = serde_json::json!({"prompt": "a", "max_tokens": 9});
    let (plan, group) = completion_test_group(&tokenizer, body);
    let (conn, _client) = pair();
    let lane = completion_test_lane(
        conn,
        &group,
        &plan,
        0,
        0,
        "a",
        completion.tokens.clone(),
        completion.stopped,
        completion.tokens.len(),
    );
    let (text, finish) = completion_choice_text(&tokenizer, &lane).expect("the finalizer renders");
    assert_eq!(text, "abcdefghi");
    assert_eq!(finish, "length", "no stop id means the budget ended it");
}

/// Four same-process ranks stage the same frame into independent pages. Each
/// rank's sampled token vector and its digest must be identical: this is the
/// property the world front checks before it publishes any text.
#[test]
fn a_four_rank_world_agrees_on_a_multi_token_completion() {
    use crate::contract_stage::pending_page_cpu::completions;
    use sha2::{Digest, Sha256};
    let ranks = completions(12, &[], 4);
    assert_eq!(ranks.len(), 4);
    assert!(ranks[0].tokens.len() >= 8);
    for (rank, completion) in ranks.iter().enumerate() {
        assert_eq!(
            completion, &ranks[0],
            "rank {rank} sampled a different token vector"
        );
    }
    let digest = |completion: &crate::contract_stage::pending_page_cpu::CpuCompletion| {
        let mut hasher = Sha256::new();
        for token in &completion.tokens {
            hasher.update(token.to_le_bytes());
        }
        hasher.finalize()
    };
    let first = digest(&ranks[0]);
    for (rank, completion) in ranks.iter().enumerate() {
        assert_eq!(digest(completion), first, "rank {rank} digest disagreed");
    }
}
/// Rank 0's body is the only one `world_proxy` publishes, so a follower's
/// pre-token keep-alives are rank-local bytes the comparator has to drop: a
/// follower writes none. A `--peer` rank is its own front (no same-process
/// world) and keeps the configured interval, as does a single-rank boot.
#[test]
fn a_follower_rank_writes_no_pre_token_keepalive() {
    let interval = |secs| std::time::Duration::from_secs(secs);
    assert_eq!(
        stream_keepalive_for_rank(Some(0), true, SSE_KEEPALIVE_DEFAULT_SECS),
        interval(SSE_KEEPALIVE_DEFAULT_SECS),
        "rank 0 publishes its body and must keep the front alive during prefill"
    );
    for follower in [Some(1), Some(2)] {
        assert_eq!(
            stream_keepalive_for_rank(follower, true, SSE_KEEPALIVE_DEFAULT_SECS),
            std::time::Duration::ZERO,
            "{} never reaches a client",
            follower.unwrap()
        );
    }
    assert_eq!(
        stream_keepalive_for_rank(Some(1), false, 7),
        interval(7),
        "a --peer rank is its own front"
    );
    assert_eq!(
        stream_keepalive_for_rank(None, false, 7),
        interval(7),
        "a single-rank boot is rank 0"
    );
    assert_eq!(
        stream_keepalive_for_rank(Some(0), true, 0),
        std::time::Duration::ZERO,
        "a disabled interval stays disabled"
    );
}
