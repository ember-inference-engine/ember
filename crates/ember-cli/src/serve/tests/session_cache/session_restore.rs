//! Restoring a session: the refused store and restore decisions, and
//! the batched conversation that prefills only its suffix.
use super::*;

#[test]
fn a_world_refused_host_restore_releases_pages_only_after_the_last_reader() {
    let mut serving = pooled_hit_serving(16, 8);
    let ids: Vec<_> = (0..80).collect();
    drop(store_pooled_entry(
        &mut serving,
        ids[..64].to_vec(),
        1,
        64,
        4,
        StateArm::Dense,
    ));
    let source = &mut serving.cached[0];
    source.host_origin = Some([3; 32]);
    source.link = Some(ChainLink {
        parent: None,
        reply: false,
        stored_alloc: 0,
        stored_turns: 0,
        had_child: false,
        shared_or_forked: false,
        reused: false,
    });
    let pool = serving.kv_pool.clone().unwrap();
    let occupied = pool.free_pages();
    let mut admit = |slot| {
        let admission = serving
            .prefix_admit(
                PrefixRoute::ChatCompletions,
                &[],
                slot,
                &ids,
                8,
                false,
                false,
                &[],
                false,
                PrefixOwnership::Batch {
                    lane: slot,
                    max_batch: 4,
                    page_rebinding_measured: true,
                },
                0,
                true,
            )
            .unwrap();
        assert_eq!(admission.resume.prefix_len, 64);
        let mut lane = test_live(pair().0);
        lane.resume = admission.resume;
        lane.prefix_ticket = admission.ticket;
        lane.host_origin = admission.host_origin;
        lane
    };
    let mut first = admit(0);
    let mut sibling = admit(1);
    serving.abandon_world_restore(&mut first);
    assert!(serving.cached[0].poisoned);
    assert_eq!(
        pool.free_pages(),
        occupied,
        "the sibling's pages remain leased"
    );
    serving.abandon_world_restore(&mut sibling);
    assert!(serving.cached.is_empty());
    assert_eq!(pool.free_pages(), occupied + 4);
    assert!(serving.reserved_snapshots.is_empty());
    assert_eq!(serving.prefix_hook.open_tickets(), 0);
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
