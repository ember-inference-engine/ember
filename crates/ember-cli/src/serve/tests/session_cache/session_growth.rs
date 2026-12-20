//! Growing a session entry: the interleaved growing conversations, the
//! wave-path tags, the store/eviction under pressure and extension refusal.
use super::*;

/// The #365 seven-turn shape on shipped defaults: after the first turn, a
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

/// The #365 eight-session shape on shipped defaults: 8 conversations
/// interleaved for 22 turns. Every turn from the second restores the
/// previous prompt's page boundary, so the token-weighted hit rate clears
/// the 94 % fleet gate on conversation-sized prompts even though the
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
                // read; the fleet metric is the warm turns' fraction.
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
        "the eight-session hit rate {rate:.4} is below the fleet gate"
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

/// The eight-session #369 shape on the *batched wave* path: real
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
            input.ids = session.conversation.clone().into();
            candidates.push(WaveCandidate {
                stamp: RequestStamp::now(),
                session: None,
                conn,
                req: serde_json::json!({}).into(),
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
        let mismatches = pool.verify_all(checks);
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
        "the eight-session wave hit rate {rate:.4} is below the fleet gate"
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

/// Early post-prefill shared-prefix publication on a pooled boot:
/// once the cold pioneer finishes prefill (while still decoding), its whole
/// immutable prefix pages move into a pinned `CachedPrefix` entry so
/// concurrent arrivals immediately hit and share those physical KV pages
/// without duplication, while eviction cannot touch the pinned entry,
/// `cached_tokens` (`resume.prefix_len`) stays 0 for the pioneer, and
/// launch-time `collect_page_tag_checks` passes on every lane.
#[test]
fn early_prefill_publication_shares_head_while_pioneer_still_decodes() {
    let page = 16usize;
    let mut serving = pooled_hit_serving(page, 16);
    declare_restore_graph(&mut serving);

    // Pioneer Lane 0: 70-token prompt (4 whole pages = 64 tok + 6-tok partial
    // tail page + 1 decode growth page = 6 leased pages total).
    let shared_head: Vec<u32> = (100..164).collect();
    let mut pioneer_prompt = shared_head.clone();
    pioneer_prompt.extend(200..206);
    let admit0 = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &pioneer_prompt,
            16,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Batch {
                lane: 0,
                max_batch: 16,
                page_rebinding_measured: true,
            },
            0,
            true,
        )
        .expect("pioneer admits");
    assert_eq!(admit0.resume.prefix_len, 0, "pioneer is a cold miss");

    let lease0 = serving
        .kv_pool
        .as_ref()
        .expect("pool")
        .lease(6)
        .expect("6 pages for pioneer");
    let pages0: Vec<i32> = lease0.pages().iter().map(|&p| p as i32).collect();
    let mut lane0 = test_live(pair().0);
    lane0.slot = 0;
    lane0.ids = pioneer_prompt.clone().into();
    lane0.resume = admit0.resume;
    lane0.prefix_ticket = admit0.ticket;
    lane0.cache_boundary = 64;
    lane0.session_boundary = 64;
    lane0.pages = pages0.clone();
    lane0.pool_lease = Some(lease0);
    lane0.state_arm = StateArm::Dense;

    // Prefill just finished; pioneer is still actively decoding.
    assert!(
        serving.publish_early_prefill_prefix(&mut lane0),
        "pioneer publishes its 4 whole prefix pages early"
    );
    assert_eq!(
        lane0.resume.prefix_len, 0,
        "client cached_tokens reporting remains 0 for the cold pioneer"
    );
    assert_eq!(lane0.published_prefix_pages, 4);
    assert_eq!(lane0.early_prefix_slot, Some(lane0.resume.snapshot_slot));
    assert!(lane0.prefix_ticket.is_none());
    assert_eq!(
        lane0.pool_lease.as_ref().unwrap().len(),
        2,
        "partial tail + decode suffix pages stay in pioneer's pool lease"
    );
    assert_eq!(
        live_owned_pages(&lane0, page),
        &pages0[4..],
        "live_owned_pages excludes the early-published shared head"
    );
    assert_eq!(serving.cached.len(), 1);
    assert!(
        serving.cached[0].in_use,
        "early entry is pinned against eviction"
    );
    assert_eq!(serving.cached[0].shared_readers, 0);
    assert!(serving.cached[0].may_share_reader());

    // Eviction pressure while pioneer is still decoding must NOT evict the entry.
    assert!(
        idle_victim_index(&serving.cached, u64::MAX).is_none(),
        "pinned early entry is protected from idle eviction"
    );

    // Admit 4 concurrent cold-arrival lanes sharing the 64-token head while
    // pioneer Lane 0 is still in `lives` and decoding!
    let free_before_joiners = serving.kv_pool.as_ref().unwrap().free_pages();
    let mut lives = vec![lane0];
    for i in 1..=4usize {
        let mut prompt = shared_head.clone();
        prompt.extend((1000 + i as u32 * 100)..(1000 + i as u32 * 100 + 8));
        let admit = serving
            .prefix_admit(
                PrefixRoute::ChatCompletions,
                &lives,
                i,
                &prompt,
                16,
                false,
                false,
                &[],
                false,
                PrefixOwnership::Batch {
                    lane: i,
                    max_batch: 16,
                    page_rebinding_measured: true,
                },
                0,
                true,
            )
            .expect("concurrent joiner admits");
        assert_eq!(
            admit.resume.prefix_len, 64,
            "joiner {i} immediately hits pioneer's early-published prefix"
        );
        assert_eq!(
            admit.resume.prefix_slot,
            lives[0].early_prefix_slot.unwrap()
        );
        // Joiner only leases 2 suffix pages (0 duplicate pages for the 4-page head!).
        let suffix_lease = serving
            .kv_pool
            .as_ref()
            .unwrap()
            .lease(2)
            .expect("joiner suffix lease");
        let entry = serving
            .cached
            .iter()
            .find(|e| e.slot == admit.resume.prefix_slot)
            .unwrap();
        let mut lane_pages = entry.pages.clone();
        lane_pages.extend(suffix_lease.pages().iter().map(|&p| p as i32));
        let mut lane = test_live(pair().0);
        lane.slot = i as i64;
        lane.ids = prompt.into();
        lane.resume = admit.resume;
        lane.prefix_ticket = admit.ticket;
        lane.cache_boundary = 64;
        lane.session_boundary = 64;
        lane.pages = lane_pages;
        lane.pool_lease = Some(suffix_lease);
        lane.prefix_tag = entry.lease.as_ref().unwrap().tag();
        lane.state_arm = StateArm::Dense;
        lives.push(lane);
    }
    let free_after_joiners = serving.kv_pool.as_ref().unwrap().free_pages();
    assert_eq!(
        free_before_joiners - free_after_joiners,
        4 * 2,
        "4 concurrent joiners allocated only their 2-page suffixes (0 duplicated head pages)"
    );
    assert_eq!(serving.cached[0].shared_readers, 4);

    // Launch-time page-tag verification must pass on ALL 5 lanes (pioneer + 4 joiners).
    let tags: Vec<(u64, u64)> = lives.iter().map(|l| serving.dense_row_tags(l)).collect();
    let inflight = DenseInflight {
        sequence: 0,
        frame: 0,
        slots: lives.iter().map(|l| l.slot).collect(),
        generations: lives.iter().map(|l| l.resume.generation).collect(),
        prefix_tags: tags.iter().map(|(p, _)| *p).collect(),
        lease_tags: tags.iter().map(|(_, s)| *s).collect(),
        event: None,
        timeline: None,
        engram: None,
        staged: None,
        plan_us: 0,
        stage_us: 0,
        build_us: 0,
        launch_us: 0,
    };
    let (checks, _) = collect_page_tag_checks(page, &inflight, &lives).expect("tag checks");
    let mismatches = serving.kv_pool.as_ref().unwrap().verify_all(checks);
    assert!(
        mismatches.is_empty(),
        "expected 0 page-tag mismatches across pioneer + 4 shared joiners, got {:?}",
        mismatches
    );

    // Finalize pioneer normally (unpins early pin without double-storing) and
    // finalize/abandon the 4 joiners -> refcount returns cleanly to idle.
    serving.publish_lane_prefix(&mut lives[0]);
    assert_eq!(serving.cached.len(), 1);
    assert!(serving.cached[0].in_use);
    assert_eq!(serving.cached[0].shared_readers, 3);
    for lane in &mut lives[1..4] {
        serving.publish_lane_prefix(lane);
    }
    serving.abandon_lane_prefix(&mut lives[4]);
    assert!(
        !serving.cached[0].in_use,
        "all reader pins released cleanly"
    );
    assert_eq!(serving.cached[0].shared_readers, 0);
    assert!(
        idle_victim_index(&serving.cached, u64::MAX).is_some(),
        "entry becomes cleanly evictable once all readers finish"
    );
}

/// Early chain-hit extension adopts the parent's `PagePool` tag onto the newly
/// split tail pages; `lane.prefix_tag` and `lane.published_prefix_pages` must
/// track the adopted tag and expanded boundary so subsequent decode tag checks
/// pass and `abandon_wave` (`lane_leases`) releases the child pin cleanly.
#[test]
fn early_prefill_publication_chain_hit_adopts_parent_tag_and_passes_tag_checks() {
    let page = 16usize;
    let mut serving = pooled_hit_serving(page, 16);
    declare_restore_graph(&mut serving);

    // Turn 1: real pooled `--session-cache` chain root (70 tokens -> 4 whole pages = 64 tokens).
    let root_tokens: Vec<u32> = (10..80).collect();
    let admit1 = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &root_tokens,
            16,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Batch {
                lane: 0,
                max_batch: 16,
                page_rebinding_measured: true,
            },
            0,
            true,
        )
        .expect("turn 1 admits");
    let lease1 = serving.kv_pool.as_ref().unwrap().lease(5).expect("5 pages");
    let pages1: Vec<i32> = lease1.pages().iter().map(|&p| p as i32).collect();
    let mut lane1 = test_live(pair().0);
    lane1.slot = 1;
    lane1.ids = root_tokens.clone().into();
    lane1.resume = admit1.resume;
    lane1.prefix_ticket = admit1.ticket;
    lane1.cache_boundary = 64;
    lane1.session_boundary = 64;
    lane1.pages = pages1;
    lane1.pool_lease = Some(lease1);
    lane1.state_arm = StateArm::Dense;
    serving.publish_lane_prefix(&mut lane1);
    assert_eq!(serving.cached.len(), 1);
    assert!(
        serving.cached[0].in_chain(),
        "pooled session-cache creates a chain root"
    );
    let parent_tag = serving.cached[0].lease.as_ref().unwrap().tag();

    // Turn 2: hits Turn 1 (64 tok) and prefills 2 more pages (to 96 tok + partial tail).
    let mut turn2_tokens = root_tokens[..64].to_vec();
    turn2_tokens.extend(200..238);
    let admit2 = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &turn2_tokens,
            16,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Batch {
                lane: 0,
                max_batch: 16,
                page_rebinding_measured: true,
            },
            0,
            true,
        )
        .expect("turn 2 admits");
    assert_eq!(admit2.resume.prefix_len, 64);
    assert_ne!(admit2.resume.prefix_slot, admit2.resume.snapshot_slot);

    let suffix2 = serving
        .kv_pool
        .as_ref()
        .unwrap()
        .lease(3)
        .expect("3 suffix pages (2 prefix tail + 1 decode)");
    let mut pages2 = serving.cached[0].pages.clone();
    pages2.extend(suffix2.pages().iter().map(|&p| p as i32));
    let mut lane2 = test_live(pair().0);
    lane2.slot = 2;
    lane2.ids = turn2_tokens.clone().into();
    lane2.resume = admit2.resume;
    lane2.prefix_ticket = admit2.ticket;
    lane2.cache_boundary = 96;
    lane2.session_boundary = 96;
    lane2.pages = pages2;
    lane2.pool_lease = Some(suffix2);
    lane2.prefix_tag = parent_tag;
    lane2.state_arm = StateArm::Dense;

    assert!(
        serving.publish_early_prefill_prefix(&mut lane2),
        "turn 2 publishes its 96-token chain child early"
    );
    assert_eq!(
        lane2.resume.prefix_len, 64,
        "billing cached_tokens stays 64"
    );
    assert_eq!(lane2.published_prefix_pages, 6);
    assert_eq!(
        lane2.prefix_tag, parent_tag,
        "adopted parent tag propagated"
    );
    assert_eq!(lane2.early_prefix_slot, Some(lane2.resume.snapshot_slot));
    assert_eq!(lane2.pool_lease.as_ref().unwrap().len(), 1);

    // Page-tag checks on Turn 2 must succeed (pages 4..6 adopted parent_tag!).
    let tags = [serving.dense_row_tags(&lane2)];
    let inflight = DenseInflight {
        sequence: 0,
        frame: 0,
        slots: vec![lane2.slot],
        generations: vec![lane2.resume.generation],
        prefix_tags: vec![tags[0].0],
        lease_tags: vec![tags[0].1],
        event: None,
        timeline: None,
        engram: None,
        staged: None,
        plan_us: 0,
        stage_us: 0,
        build_us: 0,
        launch_us: 0,
    };
    let lives = vec![lane2];
    let (checks, _) = collect_page_tag_checks(page, &inflight, &lives).expect("tag checks");
    let mismatches = serving.kv_pool.as_ref().unwrap().verify_all(checks);
    assert!(
        mismatches.is_empty(),
        "tag mismatches after adopt_tag: {:?}",
        mismatches
    );

    // Concurrent Turn 3 hits Turn 2's 96-token child immediately while Turn 2 decodes.
    let mut turn3_tokens = turn2_tokens[..96].to_vec();
    turn3_tokens.extend(400..410);
    let admit3 = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &lives,
            1,
            &turn3_tokens,
            16,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Batch {
                lane: 1,
                max_batch: 16,
                page_rebinding_measured: true,
            },
            0,
            true,
        )
        .expect("turn 3 admits");
    assert_eq!(admit3.resume.prefix_len, 96);
    assert_eq!(
        admit3.resume.prefix_slot,
        lives[0].early_prefix_slot.unwrap()
    );

    // Simulate wave abort via `lane_leases` + `release_lease_pairs` on Turn 2 + Turn 3.
    let leases = lane_leases(&lives);
    assert_eq!(
        leases,
        vec![(lives[0].early_prefix_slot.unwrap(), i64::MIN)]
    );
    release_lease_pairs(
        &leases,
        &mut serving.cached,
        &mut serving.reserved_snapshots,
    );
    serving.prefix_abandon(
        admit3.ticket,
        admit3.resume.prefix_slot,
        admit3.resume.snapshot_slot,
    );
    assert!(
        serving
            .cached
            .iter()
            .all(|e| !e.in_use && e.shared_readers == 0),
        "all pins returned after wave abort"
    );
}

/// A same-wave cold miss whose prompt already has a resident chain parent
/// defers publication until `finish_lane_inner` so its active `pool_lease`
/// prefix pages are not dropped out from under its running decode slot.
#[test]
fn early_prefill_publication_defers_cold_miss_with_existing_chain_parent() {
    let page = 16usize;
    let mut serving = pooled_hit_serving(page, 16);
    declare_restore_graph(&mut serving);

    let root_tokens: Vec<u32> = (10..80).collect();
    let admit0 = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &root_tokens,
            16,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Batch {
                lane: 0,
                max_batch: 16,
                page_rebinding_measured: true,
            },
            0,
            true,
        )
        .expect("root admits");
    let lease0 = serving.kv_pool.as_ref().unwrap().lease(5).expect("5 pages");
    let pages0: Vec<i32> = lease0.pages().iter().map(|&p| p as i32).collect();
    let mut root_lane = test_live(pair().0);
    root_lane.slot = 0;
    root_lane.ids = root_tokens.clone().into();
    root_lane.resume = admit0.resume;
    root_lane.prefix_ticket = admit0.ticket;
    root_lane.cache_boundary = 64;
    root_lane.session_boundary = 64;
    root_lane.pages = pages0;
    root_lane.pool_lease = Some(lease0);
    root_lane.state_arm = StateArm::Dense;
    serving.publish_lane_prefix(&mut root_lane);
    assert!(serving.cached[0].in_chain());

    // Same-wave cold miss (`resume.prefix_len == 0`) with 102-token prompt sharing root's 64-tok head.
    let mut prompt = root_tokens[..64].to_vec();
    prompt.extend(500..538);
    let lease = serving.kv_pool.as_ref().unwrap().lease(7).expect("7 pages");
    let pages: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
    let mut lane = test_live(pair().0);
    lane.slot = 3;
    lane.ids = prompt.into();
    lane.resume.prefix_len = 0;
    lane.resume.snapshot_slot = 2;
    lane.cache_boundary = 96;
    lane.session_boundary = 96;
    lane.pages = pages;
    lane.pool_lease = Some(lease);
    lane.state_arm = StateArm::Dense;

    assert!(
        !serving.publish_early_prefill_prefix(&mut lane),
        "cold miss with existing chain parent defers until finish_lane_inner"
    );
    assert_eq!(lane.early_prefix_slot, None);
    assert_eq!(lane.published_prefix_pages, 0);
    assert_eq!(
        lane.pool_lease.as_ref().unwrap().len(),
        7,
        "all 7 pages stay intact in pool_lease while decoding"
    );

    // If the parent leaves during decode, keep the private lease until finish.
    // Unrelated cache pressure must not turn the next decode tick into another
    // publication attempt. Finish still publishes from the intact lease.
    let free = serving.kv_pool.as_ref().unwrap().free_pages();
    assert_eq!(serving.evict_idle_prefixes_until(free + 1), 1);
    assert!(!serving.publish_early_prefill_prefix(&mut lane));
    assert!(serving.cached.is_empty());
    serving.publish_lane_prefix(&mut lane);
    assert_eq!(serving.cached[0].key.prefix.tokens, lane.ids[..96]);
    assert_eq!(serving.cached[0].pages, lane.pages[..6]);
    assert!(!serving.cached[0].in_use);
}

/// Per-hit source predicates (`continued_reply`, `source_chained`, source
/// sequence) must resolve through the synced `ResidentChainIndex` slot lookup
/// and, when that index is deliberately stale, produce the same chain child
/// through the linear fallback. This guards the O(1) path and its fail-safe
/// parity with the old ring scans.
#[test]
fn chain_hit_extension_uses_indexed_slot_lookup_and_unsynced_fallback() {
    const PAGE: usize = 16;
    let root_tokens: Vec<u32> = (10..80).collect();

    let prepare = |synced: bool| {
        let mut serving = pooled_hit_serving(PAGE, 16);
        let mut root_lease = serving.kv_pool.as_ref().unwrap().lease(4).expect("4 root pages");
        let root_pages: Vec<i32> = root_lease.pages().iter().map(|&p| p as i32).collect();
        assert!(serving.prefix_store_with_dense(
            &root_tokens,
            64,
            64,
            false,
            1,
            0,
            &root_pages,
            Some(&mut root_lease),
            4,
            StateArm::Dense,
            &[],
            false,
            false,
        ));
        assert!(
            serving.cached[0].in_chain(),
            "pooled session-cache store creates a chain root"
        );
        if synced {
            serving
                .resident_chain_index
                .ensure_synced(&serving.cached, PAGE);
            assert!(
                matches!(
                    serving
                        .resident_chain_index
                        .try_find_slot_deque_index(&serving.cached, 1),
                    Some(Some(_))
                ),
                "fixture prepares the indexed slot path"
            );
        } else {
            // DerefMut bumps epoch/structural_epoch without changing the ring,
            // forcing `try_find_slot_deque_index` to return `None`.
            let _: &mut std::collections::VecDeque<CachedPrefix> = &mut serving.cached;
            assert!(
                serving
                    .resident_chain_index
                    .try_find_slot_deque_index(&serving.cached, 1)
                    .is_none(),
                "fixture forces the linear fallback path"
            );
        }

        let mut turn2_tokens = root_tokens[..64].to_vec();
        turn2_tokens.extend(200..238);
        let suffix = serving
            .kv_pool
            .as_ref()
            .unwrap()
            .lease(3)
            .expect("3 suffix pages (2 prefix tail + 1 decode)");
        let mut lane_pages = serving.cached[0].pages.clone();
        lane_pages.extend(suffix.pages().iter().map(|&p| p as i32));
        (serving, turn2_tokens, lane_pages, suffix)
    };

    for synced in [true, false] {
        let (mut serving, turn2_tokens, lane_pages, mut suffix) = prepare(synced);
        let extended = serving.prefix_finish_hit_session_with_dense(
            None,
            64,
            1,
            2,
            &turn2_tokens,
            96,
            96,
            &lane_pages,
            Some(&mut suffix),
            false,
            false,
            StateArm::Dense,
            true,
        );
        assert!(
            extended,
            "chain hit grows under synced={synced} source lookup"
        );
        let root = serving
            .cached
            .iter()
            .find(|entry| entry.slot == 1)
            .expect("root checkpoint remains resident");
        let child = serving
            .cached
            .iter()
            .find(|entry| entry.slot == 2)
            .expect("child checkpoint stored at the destination row");
        assert_eq!(root.key.span(), 64);
        assert_eq!(child.key.span(), 96);
        assert_eq!(child.parent_slot(), Some(1));
        assert!(child.in_chain());
    }
}
