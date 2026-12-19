//! Session-store suppression, endpoint restores and refusal lockstep, moved out of restore.rs.
use super::*;

/// Every early gate in `prefix_store` moves the suppressed-store counter
/// once, under a stable reason. A suppressed store used to be silent, so a
/// replay could not attribute a hit-rate drop (docs/479 risk 3).
#[test]
fn a_suppressed_session_store_is_counted_by_reason() {
    let page = 16usize;
    let ids: Vec<u32> = (0..48).collect();
    let span = synthetic_span(ids.len(), page);
    assert_eq!(span, 32, "the fixture needs a whole page and a suffix");
    let count = |serving: &Serving, reason: &str| {
        serving
            .metrics
            .session_store_suppressed
            .get(reason)
            .copied()
            .unwrap_or(0)
    };

    // A scratch fallback row is not part of the snapshot ring.
    let mut serving = session_store_serving(page);
    assert!(!serving.prefix_store(
        &ids,
        span,
        span,
        false,
        0,
        0,
        &[],
        None,
        3,
        StateArm::Dense,
        &[],
        false,
    ));
    assert_eq!(count(&serving, "row_not_in_ring"), 1);
    assert!(serving.metrics.session_store_suppressed.len() == 1);

    // No accepted checkpoint.
    let mut serving = session_store_serving(page);
    assert!(!serving.prefix_store(
        &ids,
        0,
        span,
        false,
        1,
        0,
        &[],
        None,
        3,
        StateArm::Dense,
        &[],
        false,
    ));
    assert_eq!(count(&serving, "no_checkpoint"), 1);

    // A boundary that is not a whole page at or below the session end.
    let mut serving = session_store_serving(page);
    assert!(!serving.prefix_store(
        &ids,
        page + 1,
        span,
        false,
        1,
        0,
        &[],
        None,
        3,
        StateArm::Dense,
        &[],
        false,
    ));
    assert_eq!(count(&serving, "not_whole_span"), 1);

    // A pooled boot needs the lease that backs the entry.
    let mut serving = session_store_serving(page);
    serving.kv_pool = Some(PagePool::new(8));
    assert!(!serving.prefix_store(
        &ids,
        span,
        span,
        false,
        1,
        0,
        &[],
        None,
        3,
        StateArm::Dense,
        &[],
        false,
    ));
    assert_eq!(count(&serving, "lease_too_short"), 1);

    // A store whose prefix pages overlap the row's own alias.
    let mut serving = session_store_serving(page);
    serving.snapshot_pages = std::iter::once(4..6).collect();
    assert!(!serving.prefix_store(
        &ids,
        span,
        span,
        false,
        1,
        4,
        &[],
        None,
        3,
        StateArm::Dense,
        &[],
        false,
    ));
    assert_eq!(count(&serving, "alias_overlap"), 1);

    // A boot that never proved its package identity.
    let mut serving = session_store_serving(page);
    serving.prefix_boot = None;
    assert!(!serving.prefix_store(
        &ids,
        span,
        span,
        false,
        1,
        0,
        &[],
        None,
        3,
        StateArm::Dense,
        &[],
        false,
    ));
    assert_eq!(count(&serving, "no_boot"), 1);

    // An MTP boot without a restore graph publishes nothing a hit can read.
    let mut serving = session_store_serving(page);
    serving.mtp = true;
    assert!(!serving.prefix_store(
        &ids,
        span,
        span,
        false,
        1,
        0,
        &[],
        None,
        3,
        StateArm::Dense,
        &[],
        false,
    ));
    assert_eq!(count(&serving, "no_restore_graph"), 1);

    // An MTP legacy store must name exactly the row its ladder snapshotted.
    let mut serving = session_store_serving_with(page, false);
    serving.mtp = true;
    declare_restore_graph(&mut serving);
    assert!(!serving.prefix_store(
        &ids,
        span + 1,
        span,
        false,
        1,
        0,
        &[],
        None,
        3,
        StateArm::Speculative,
        &[],
        false,
    ));
    assert_eq!(count(&serving, "not_the_checkpoint"), 1);

    // The same `--mtp` boot stores a page-whole checkpoint from the
    // speculative arm: that is the shape the publisher-resume ladder
    // stages, so the gate refuses the untrimmed endpoint, not the arm.
    let mut serving = session_store_serving_with(page, false);
    serving.mtp = true;
    declare_restore_graph(&mut serving);
    assert!(
        serving.prefix_store(
            &ids,
            span,
            span,
            false,
            1,
            0,
            &[],
            None,
            3,
            StateArm::Speculative,
            &[],
            false,
        ),
        "a page-whole speculative checkpoint stores on an --mtp boot"
    );
    assert_eq!(count(&serving, "not_the_checkpoint"), 0);

    // A dense-arm checkpoint stores on that boot. A one-lane admission that
    // selects it is forced to the dense prefill (`ArmReason::DenseCheckpoint`),
    // so there is no `dense_arm` suppression to count.
    let mut serving = session_store_serving_with(page, false);
    serving.mtp = true;
    declare_restore_graph(&mut serving);
    assert!(serving.prefix_store(
        &ids,
        span,
        span,
        false,
        1,
        0,
        &[],
        None,
        3,
        StateArm::Dense,
        &[],
        false,
    ));
    assert_eq!(count(&serving, "dense_arm"), 0);
    assert_eq!(
        serving.cached.len(),
        1,
        "the dense probe's checkpoint is stored"
    );

    // An equal span: the resident entry already serves every future turn.
    let mut serving = session_store_serving(page);
    assert!(
        serving.prefix_store(
            &ids,
            span,
            span,
            false,
            1,
            0,
            &[],
            None,
            3,
            StateArm::Dense,
            &[],
            false,
        ),
        "the first store takes the span"
    );
    assert!(!serving.prefix_store(
        &ids,
        span,
        span,
        false,
        1,
        0,
        &[],
        None,
        3,
        StateArm::Dense,
        &[],
        false,
    ));
    assert_eq!(count(&serving, "equal_span"), 1);
    assert_eq!(
        serving.metrics.session_store_suppressed.len(),
        1,
        "the successful store added no suppression"
    );

    // A pinned lineage copy cannot be moved aside.
    let mut serving = session_store_serving(page);
    let boot = serving.prefix_boot.clone().expect("the fixture boot");
    let key =
        store_key(&boot, &ids[..span], false, &serving.render, span).expect("the store's key");
    let render = prefix_render(false, &serving.render);
    let mut resident = cached_for(&boot, &ids[..page], 3, 0, 1);
    resident.key = boot.key(ids[..page].to_vec(), render);
    resident.in_use = true;
    assert!(
        same_session_lineage(&resident, &key, &ids[..span]),
        "the fixture entry is the same lineage"
    );
    serving.cached.push_back(resident);
    assert!(!serving.prefix_store(
        &ids,
        span,
        span,
        false,
        1,
        0,
        &[],
        None,
        3,
        StateArm::Dense,
        &[],
        false,
    ));
    assert_eq!(count(&serving, "lineage_pinned"), 1);
}

/// The hit half of the media gate: the same token prefix is cacheable and
/// restorable for text, but a media store with those ids must leave nothing
/// a text request can restore.
#[test]
fn a_text_prompt_sharing_a_media_prompts_prefix_gets_no_hit() {
    let page = 16usize;
    let ids: Vec<u32> = (0..64).collect();
    let mut prompt = ids.clone();
    prompt.extend([900, 901]);

    let mut text = session_store_serving(page);
    assert!(
        text.prefix_store(
            &ids,
            synthetic_span(ids.len(), page),
            synthetic_span(ids.len(), page),
            false,
            1,
            0,
            &[],
            None,
            4,
            crate::prefix_cache::StateArm::Dense,
            &[],
            false,
        ),
        "a text store of the same prompt is eligible"
    );
    let text_hit = admitted_lookup(
        text.prefix_boot.as_ref().expect("boot"),
        &text.cached,
        &prompt,
        prefix_render(false, &text.render),
        8,
        page,
    );
    assert_eq!(text_hit.index, Some(0), "the control text store restores");

    let mut media = session_store_serving(page);
    let images = [vision_image(1, 4)];
    assert!(
        !media.prefix_store(
            &ids,
            synthetic_span(ids.len(), page),
            synthetic_span(ids.len(), page),
            false,
            1,
            0,
            &[],
            None,
            4,
            crate::prefix_cache::StateArm::Dense,
            &images,
            false,
        ),
        "the media miss must not store"
    );
    let media_hit = admitted_lookup(
        media.prefix_boot.as_ref().expect("boot"),
        &media.cached,
        &prompt,
        prefix_render(false, &media.render),
        8,
        page,
    );
    assert_eq!(
        media_hit.index, None,
        "a text request must not restore KV conditioned on media"
    );
}

/// The suppression counter is labelled by the first refusing gate and its
/// document is stable: one HELP/TYPE block, one series per reason in
/// `BTreeMap` order, and a flat zero when nothing was suppressed.
#[test]
fn session_store_suppression_metrics_are_labelled_and_stable() {
    let boot = test_boot(0x11, 16);
    let entries = std::collections::VecDeque::new();
    let hook = ServingPrefixHook::new();
    let mut view = prefix_metrics_view_from(&entries, 16, &boot, &hook);
    view.session_cache = true;
    let mut metrics = Metrics::default();
    metrics
        .session_store_suppressed
        .insert("pin_during_eviction", 2);
    metrics.session_store_suppressed.insert("no_checkpoint", 1);
    let body = metrics_body_full(&metrics, None, Some(&view));
    assert!(
        body.contains("ember_session_store_suppressed_total{reason=\"no_checkpoint\"} 1\n"),
        "{body}"
    );
    assert!(
        body.contains("ember_session_store_suppressed_total{reason=\"pin_during_eviction\"} 2\n"),
        "{body}"
    );
    assert_eq!(
        body.matches("ember_session_store_suppressed_total{reason=")
            .count(),
        2,
        "one series per suppressed reason:\n{body}"
    );
    assert_eq!(
        body.matches("# TYPE ember_session_store_suppressed_total counter")
            .count(),
        1,
        "the counter must declare its TYPE once:\n{body}"
    );
    assert_eq!(
        body.matches("# HELP ember_session_store_suppressed_total")
            .count(),
        1,
        "the counter must declare its HELP once:\n{body}"
    );
    let json = metrics_json_full(&metrics, None, Some(&view));
    assert_eq!(
        json["ember_session_store_suppressed_total{reason=\"no_checkpoint\"}"],
        1
    );
    assert_eq!(
        json["ember_session_store_suppressed_total{reason=\"pin_during_eviction\"}"],
        2
    );
    let empty = metrics_body_full(&Metrics::default(), None, Some(&view));
    assert!(
        empty.contains("\nember_session_store_suppressed_total 0\n"),
        "an empty map must still name the metric:\n{empty}"
    );
}

/// A turn that staged no checkpoint suppresses its store before any span
/// work, and says why.
#[test]
fn a_store_without_a_checkpoint_counts_no_checkpoint() {
    let page = 16usize;
    let ids: Vec<u32> = (0..64).collect();
    let mut serving = session_store_serving(page);
    assert!(!serving.prefix_store(
        &ids,
        0,
        0,
        false,
        1,
        0,
        &[],
        None,
        4,
        StateArm::Dense,
        &[],
        false
    ));
    assert_eq!(
        serving
            .metrics
            .session_store_suppressed
            .get("no_checkpoint"),
        Some(&1)
    );
}

/// A scratch fallback row is not part of the ring, so its store is
/// suppressed as `row_not_in_ring`.
#[test]
fn a_scratch_row_suppresses_a_session_store_by_reason() {
    let page = 16usize;
    let ids: Vec<u32> = (0..64).collect();
    let mut serving = session_store_serving(page);
    assert!(!serving.prefix_store(
        &ids,
        32,
        32,
        false,
        999,
        0,
        &[],
        None,
        2,
        StateArm::Dense,
        &[],
        false
    ));
    assert_eq!(
        serving
            .metrics
            .session_store_suppressed
            .get("row_not_in_ring"),
        Some(&1)
    );
}

/// The session row is an exact endpoint: a boundary that is not a whole
/// page cannot be advertised, so nothing is stored.
#[test]
fn a_non_page_multiple_boundary_counts_not_whole_span() {
    let page = 16usize;
    let ids: Vec<u32> = (0..64).collect();
    let mut serving = session_store_serving(page);
    assert!(!serving.prefix_store(
        &ids,
        40,
        synthetic_span(ids.len(), page),
        false,
        1,
        0,
        &[],
        None,
        2,
        crate::prefix_cache::StateArm::Dense,
        &[],
        false,
    ));
    assert_eq!(
        serving
            .metrics
            .session_store_suppressed
            .get("not_whole_span"),
        Some(&1)
    );
}

/// A pooled store larger than the whole capacity is refused by the insert
/// and reported as `entry_too_large`.
#[test]
fn an_oversized_session_store_counts_entry_too_large() {
    let page = 16usize;
    let ids: Vec<u32> = (0..33).collect();
    let mut serving = session_store_serving(page);
    serving.prefix_boot.as_mut().expect("boot").capacity_pages = Some(1);
    let pool = PagePool::new(8);
    let mut lease = pool.lease(2).expect("two pages");
    let page_ids: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
    serving.kv_pool = Some(pool);
    assert!(!serving.prefix_store(
        &ids,
        32,
        32,
        false,
        1,
        0,
        &page_ids,
        Some(&mut lease),
        2,
        crate::prefix_cache::StateArm::Dense,
        &[],
        false,
    ));
    assert_eq!(
        serving
            .metrics
            .session_store_suppressed
            .get("entry_too_large"),
        Some(&1)
    );
}

/// The control: a committed store counts nothing.
#[test]
fn a_successful_session_store_counts_no_suppression() {
    let page = 16usize;
    let ids: Vec<u32> = (0..64).collect();
    let mut serving = session_store_serving(page);
    assert!(serving.prefix_store(
        &ids,
        48,
        synthetic_span(ids.len(), page),
        false,
        1,
        0,
        &[],
        None,
        0,
        crate::prefix_cache::StateArm::Dense,
        &[],
        false,
    ));
    assert!(
        serving.metrics.session_store_suppressed.is_empty(),
        "{:?}",
        serving.metrics.session_store_suppressed
    );
}

#[test]
fn thirty_three_sessions_against_thirty_two_slots_evict_one_whole_session() {
    let page = 16usize;
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    for slot in 0..33i64 {
        let tokens: Vec<u32> = (0..16u32).map(|token| (slot as u32) * 16 + token).collect();
        let boot = test_boot(0x11, page as u32);
        let key = identity_for(&boot, &tokens);
        let outcome = insert_prefix_releasing(
            &mut cached,
            page,
            Some(32),
            key,
            slot,
            0,
            Vec::new(),
            None,
            1,
            crate::prefix_cache::StateArm::Dense,
            &mut seq,
            &mut hook,
            &mut released,
        );
        assert_eq!(outcome, StoreOutcome::Stored, "session {slot}");
    }
    assert_eq!(cached.len(), 32, "one page per session, 32 pages");
    assert_eq!(hook.metrics().evictions, 1);
    assert!(
        cached.iter().all(|entry| entry.slot != 0),
        "the least recently used whole session left"
    );

    // A running lane's entry is pinned. The next store must refuse rather
    // than evict it, even when every other entry is also pinned.
    let mut pinned = std::collections::VecDeque::new();
    let boot = test_boot(0x11, page as u32);
    for slot in 0..32i64 {
        let tokens: Vec<u32> = (0..16u32).map(|token| 7_000 + token).collect();
        let key = identity_for(&boot, &tokens);
        let mut entry = self::cached(&tokens, slot, slot * 16, 1);
        entry.key = key;
        entry.in_use = true;
        pinned.push_back(entry);
    }
    let tokens: Vec<u32> = (0..16u32).map(|token| 9_000 + token).collect();
    let key = identity_for(&boot, &tokens);
    let outcome = insert_prefix_releasing(
        &mut pinned,
        page,
        Some(32),
        key,
        40,
        0,
        Vec::new(),
        None,
        1,
        crate::prefix_cache::StateArm::Dense,
        &mut seq,
        &mut hook,
        &mut released,
    );
    assert_eq!(
        outcome,
        StoreOutcome::Rejected(crate::prefix_cache::CacheError::PinDuringEviction { slot: 40 })
    );
    assert_eq!(pinned.len(), 32, "no pinned session was evicted");
}

/// The span a turn may advertise is its prompt's last whole page strictly
/// inside the prompt, never the generated answer. A tool-call answer is the
/// sharpest case: the recipe re-renders the call with a leading blank line,
/// so the sampled call bytes are not a prefix of the next prompt at all.
/// The store refuses any boundary past the prompt instead of advertising
/// bytes the next turn will not contain.
#[test]
fn a_turn_never_advertises_the_generated_answer() {
    let (tokenizer, _) = replay_tokenizer();
    let page = 16usize;
    let prompt = text_tokens(&tokenizer, &"p".repeat(48));
    let span = synthetic_span(prompt.len(), page);
    assert_eq!(span, 32);
    let stored = session_store_tokens(&prompt, span, span, page).expect("the prompt boundary");
    assert_eq!(stored, prompt[..32].to_vec());
    for past in [span + page, prompt.len() - 1, prompt.len()] {
        assert_eq!(
            session_store_tokens(&prompt, past, span, page),
            None,
            "a boundary at {past} must not be advertised"
        );
    }
    assert_eq!(
        session_store_tokens(&prompt, span + 1, span, page),
        None,
        "a misaligned boundary is refused"
    );
}

/// Which launched rows the validator owns, and what each must report
/// (`helios/src/scheduler.rs:2377-2397`). A snapshot's endpoint is the one
/// the ladder staged, so a session-ladder checkpoint after a decode step is
/// checked at its own boundary rather than at the prompt's end; a vision
/// launch is deliberately not checked because Ember stages no request-row
/// command for it.
#[test]
fn state_transfer_facts_name_the_endpoint_each_launch_staged() {
    use crate::contract_stage::kind;
    let graphs = [
        transfer_graph("init1", kind::INIT),
        transfer_graph("restore1", kind::RESTORE),
        transfer_graph("snapshot1", kind::SNAPSHOT),
        transfer_graph("vision1", kind::VISION),
        transfer_graph("prefill64", kind::PREFILL),
    ];
    let resume = transfer_resume(160, 4);
    let facts = |name: &str, boundary: Option<usize>| {
        state_transfer_facts(&graphs, &transfer_report(name, 7, boundary), &resume, 3)
    };
    assert_eq!(
        facts("init1", None),
        Some((
            kind::INIT,
            ember_core::completion::StateTransferFacts {
                generation: 4,
                sequence: 7,
                consumed: 0,
                generated: 3,
            }
        )),
        "an init transfers no prompt and reports this request's counters"
    );
    assert_eq!(
        facts("restore1", None).map(|(_, facts)| facts.consumed),
        Some(160),
        "a restore's row must hold the restored prefix length"
    );
    assert_eq!(
        facts("snapshot1", Some(176)).map(|(_, facts)| facts.consumed),
        Some(176),
        "a snapshot is checked at the boundary the ladder staged for it"
    );
    assert_eq!(
        facts("snapshot1", None),
        None,
        "a snapshot with no staged boundary has no endpoint to check"
    );
    assert_eq!(facts("vision1", Some(0)), None, "vision stages no row");
    assert_eq!(
        facts("prefill64", None),
        None,
        "a prefill publishes a token"
    );
    assert_eq!(facts("absent", None), None, "an unknown graph owns no row");
}

/// Issue #402 row 27, at the decision the ladder makes: a restore row left
/// at another endpoint with status 2 is refused, and the refusal is a
/// re-plan (a refused hit) on a boot whose request owns its whole page
/// window, or a typed end everywhere else. Before this, only `status == 3`
/// was read, so the suffix prefilled at the wrong position.
#[test]
fn a_restore_row_at_another_endpoint_replans_the_hit_as_a_full_prefill() {
    use crate::contract_stage::kind;
    use ember_core::completion::{StateTransferFacts, StateTransferFault};
    let graphs = [transfer_graph("restore1", kind::RESTORE)];
    let resume = transfer_resume(160, 4);
    let (kind, facts) =
        state_transfer_facts(&graphs, &transfer_report("restore1", 1, None), &resume, 0)
            .expect("a restore row");
    assert_eq!(
        facts,
        StateTransferFacts {
            generation: 4,
            sequence: 1,
            consumed: 160,
            generated: 0,
        }
    );
    let accepted = ember_core::completion::RecordHeader {
        generation: 4,
        sequence: 1,
        consumed: 160,
        generated: 0,
        sampled: -1,
        status: 2,
        error: 0,
        reserved: 0,
    };
    assert!(
        accepted.validate_state_transfer(facts).is_ok(),
        "the official restore row (gen/seq/consumed/-1) is accepted"
    );
    let stale = ember_core::completion::RecordHeader {
        consumed: 128,
        ..accepted
    };
    let fault = stale
        .validate_state_transfer(facts)
        .expect_err("a status-2 row at another endpoint must be refused");
    assert_eq!(
        fault,
        StateTransferFault::Consumed {
            recorded: 128,
            expected: 160
        }
    );
    assert_eq!(
        state_transfer_refusal(kind, &resume, &stale, facts),
        Some(StateTransferRefusal::Mismatch(fault)),
        "the ladder refuses the row the validator refuses"
    );
    assert_eq!(
        state_transfer_refusal(kind, &resume, &accepted, facts),
        None,
        "the accepted row is not a refusal"
    );
    // The package's own refusal of a *restore* is refused too: the retry
    // seam would re-run the same restore against the same row. A device
    // failure on an init keeps its retry, and a restore that is not this
    // request's (no prefix) has no hit to refuse.
    let device = ember_core::completion::RecordHeader {
        status: 3,
        error: 73,
        ..accepted
    };
    assert_eq!(
        state_transfer_refusal(kind, &resume, &device, facts),
        Some(StateTransferRefusal::Device {
            status: 3,
            error: 73
        })
    );
    assert_eq!(
        state_transfer_refusal(kind::INIT, &resume, &device, facts),
        None,
        "a refused init keeps the status-3 retry"
    );
    assert_eq!(
        state_transfer_refusal(kind, &transfer_resume(0, 4), &device, facts),
        None,
        "a restore with no prefix has no hit to refuse"
    );
    assert_eq!(
        transfer_refusal_action(kind, true),
        TransferRefusal::Refill,
        "a static-slice boot re-plans the request over its own window"
    );
    assert_eq!(
        transfer_refusal_action(kind, false),
        TransferRefusal::End,
        "a pooled boot cannot take over the entry's leased ids"
    );
    assert_eq!(
        transfer_refusal_action(crate::contract_stage::kind::INIT, true),
        TransferRefusal::End,
        "an init has no hit to demote"
    );
    assert_eq!(
        transfer_refusal_action(crate::contract_stage::kind::SNAPSHOT, true),
        TransferRefusal::End,
        "the suffix has already run under a refused snapshot"
    );
}

/// A status-3 init or snapshot that still carries the previous launch's
/// generation/sequence keeps the documented status-3 retry.
///
/// This is the exact shape docs/24 records: the second request's `init1`
/// "still reports status 3 with the previous row's counters"
/// (docs/24-frame-builder.md:567) and "with a generation that never
/// advances" (`:652`). The official predicate checks attribution before the
/// status-3 exception, so `validate_state_transfer` refuses this row; the
/// ladder's policy must not, or the retry seam never runs.
#[test]
fn a_status_three_init_or_snapshot_with_stale_attribution_keeps_its_retry() {
    use crate::contract_stage::kind;
    use ember_core::completion::{StateTransferFacts, StateTransferFault};
    let graphs = [
        transfer_graph("init1", kind::INIT),
        transfer_graph("snapshot1", kind::SNAPSHOT),
        transfer_graph("restore1", kind::RESTORE),
    ];
    let resume = transfer_resume(160, 4);
    let (_, facts) = state_transfer_facts(&graphs, &transfer_report("init1", 7, None), &resume, 0)
        .expect("an init row");
    assert_eq!(
        facts,
        StateTransferFacts {
            generation: 4,
            sequence: 7,
            consumed: 0,
            generated: 0,
        }
    );
    // The previous launch's row: status 3, one generation back, another
    // sequence, and counters from that earlier request.
    let stale = ember_core::completion::RecordHeader {
        generation: 3,
        sequence: 1,
        consumed: 44,
        generated: 0,
        sampled: -1,
        status: 3,
        error: 72,
        reserved: 0,
    };
    assert_eq!(
        stale.validate_state_transfer(facts),
        Err(StateTransferFault::Generation {
            recorded: 3,
            expected: 4
        }),
        "the predicate checks attribution before the status-3 exception"
    );
    for (graph, kind) in [("init1", kind::INIT), ("snapshot1", kind::SNAPSHOT)] {
        let (_, facts) =
            state_transfer_facts(&graphs, &transfer_report(graph, 7, Some(0)), &resume, 0)
                .expect("a state row");
        assert_eq!(
            state_transfer_refusal(kind, &resume, &stale, facts),
            None,
            "{graph} at status 3 must reach the retry seam, not End"
        );
    }
    // A stale *sequence* with the right generation takes the same path.
    let stale_sequence = ember_core::completion::RecordHeader {
        generation: 4,
        sequence: 2,
        ..stale
    };
    assert_eq!(
        stale_sequence.validate_state_transfer(facts),
        Err(StateTransferFault::Sequence {
            recorded: 2,
            expected: 7
        })
    );
    assert_eq!(
        state_transfer_refusal(kind::SNAPSHOT, &resume, &stale_sequence, facts),
        None,
        "a status-3 snapshot with a stale sequence is still a retry"
    );
    // A restore is the one kind that must not retry: the same row answers
    // the same failure, and the hit would stay advertised.
    let (_, restore_facts) =
        state_transfer_facts(&graphs, &transfer_report("restore1", 7, None), &resume, 0)
            .expect("a restore row");
    assert_eq!(
        state_transfer_refusal(kind::RESTORE, &resume, &stale, restore_facts),
        Some(StateTransferRefusal::Device {
            status: 3,
            error: 72
        }),
        "a device-refused restore has no retry that can succeed"
    );
}

/// A refused restore/init row does **not** stop this rank's ladder: the
/// rank keeps running the launches the current plan names (the output is
/// discarded), so its launch sequence stays lockstep with its peers. The
/// refusal is reported in the next step plan, which retires the lane on
/// every rank before any rank decodes the refused state. The refusal takes
/// no rendezvous, so a rank cannot wait on it while a peer waits on the
/// step board.
#[test]
fn a_state_refusal_continues_the_ladder_and_the_next_step_plan_retires_it() {
    use crate::contract_stage::kind;
    use crate::launch_plan::RetireReason;

    let world = crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5))
        .expect("a two-rank test world");
    let mut serving = replay_serving(false, &[], false);
    serving.world = true;
    serving.rank = 0;
    serving.test_world = Some(Arc::clone(&world));
    serving.generation = 9;
    let mut lane = test_live(pair().0);
    lane.slot = 2;
    lane.resume = transfer_resume(160, 4);
    let report = transfer_report("restore1", 7, None);
    let decision = serving
        .apply_state_transfer_decision(
            &mut lane,
            1,
            &report,
            kind::RESTORE,
            Some(StateTransferRefusal::Device {
                status: 3,
                error: 72,
            }),
        )
        .expect("a refusal is a lane decision, not a board error");
    assert_eq!(
        decision,
        TransferDecision::Continue,
        "the refused rank keeps running the plan's launches; stopping it would \
             make its launch sequence diverge from its peers"
    );
    assert!(
        lane.sink.holds(LaneFact::RestoreRefused),
        "the fact travels with the lane, not in a serving-wide slot-keyed set"
    );
    assert_eq!(
        serving.metrics.prefix_refused_restores, 1,
        "the refused hit is counted once on the rank that read it"
    );
    assert!(lane.failure.is_none(), "the plan, not this rank, ends it");
    assert!(!lane.done, "the plan, not this rank, ends it");

    // The same refusal twice (the lane has more than one state-transfer
    // rung) is one report and one counter increment.
    let decision = serving
        .apply_state_transfer_decision(
            &mut lane,
            1,
            &report,
            kind::RESTORE,
            Some(StateTransferRefusal::Device {
                status: 3,
                error: 72,
            }),
        )
        .expect("the second rung is still a lane decision");
    assert_eq!(decision, TransferDecision::Continue);
    assert_eq!(serving.metrics.prefix_refused_restores, 1);

    let report = serving.plan_report(
        std::slice::from_ref(&lane),
        &[],
        1,
        false,
        &std::collections::BTreeSet::new(),
    );
    assert_eq!(report.restore_refused, [2].into_iter().collect());
    let plan = crate::launch_plan::plan_step(&[report]);
    assert_eq!(
        plan.retire.get(&2),
        Some(&RetireReason::RestoreRefused),
        "the step plan retires the lane on every rank"
    );
    assert!(!plan.launches_lane(2));
    // Apply the plan: the fact is spent by the retirement, which is the
    // only way this lane may leave (a held lane dropped first trips the
    // `LaneHolds` guard).
    let mut lanes = vec![lane];
    let mut first_error = None;
    serving.apply_planned_refusals(&plan, &mut lanes, &mut []);
    serving.retire_planned_lanes(&mut lanes, &mut first_error, &plan);
    assert!(lanes.is_empty(), "the retired lane left the live set");
    let error = first_error.expect("the retirement answers the lane");
    assert!(
        format!("{error:#}").contains("retired at step boundary"),
        "the plan's world refusal is the answer: {error:#}"
    );
}

/// A restore one rank reads back as not its own must not shorten that
/// rank's ladder: the peers keep launching the suffix, and a rank that
/// stopped would leave the world at the launch gate. All four ranks run
/// the same rungs, the next plan retires the lane on every rank, and every
/// rank answers the same terminal bytes for it. At `0f57fbf5` rank 2
/// stopped after the refused rung (one launch; peers three) and the plan
/// carried only a slot.
#[test]
fn a_refused_restore_keeps_every_rank_lockstep_and_answers_identically() {
    use crate::contract_stage::kind;
    use crate::launch_plan::RetireReason;
    use ember_core::completion::RecordHeader;
    use std::sync::Mutex;

    const RANKS: usize = 4;
    const LANE: i64 = 2;
    const GENERATION: u64 = 9;
    let world =
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("a four-rank test world");
    // The front stamps every rank's copy with one request identity, so a
    // terminal frame can be compared byte for byte.
    let stamp = RequestStamp::now();
    let answers = Arc::new(Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        for rank in 0..RANKS {
            let world = Arc::clone(&world);
            let answers = Arc::clone(&answers);
            let stamp = stamp.clone();
            scope.spawn(move || {
                let mut serving = replay_serving(false, &[], false);
                serving.world = true;
                serving.rank = rank;
                serving.test_world = Some(Arc::clone(&world));
                serving.generation = GENERATION;
                serving
                    .contracts
                    .model
                    .graphs
                    .push(transfer_graph("restore1", kind::RESTORE));
                let (conn, client) = pair();
                let mut lane = test_live(conn);
                lane.slot = LANE;
                lane.resume = transfer_resume(160, 4);
                lane.chunk = ChunkMeta::stamped("replay-model", &stamp);
                lane.stamp = stamp;
                let mut state = PrefillState {
                    frame: ember_core::Frame::default(),
                    local_launches: Default::default(),
                    reports: vec![
                        transfer_report("restore1", 7, None),
                        transfer_report("prefill64", 7, None),
                        transfer_report("prefill128", 7, None),
                    ],
                    next: 0,
                    first_rung: None,
                    sentinel_staged: true,
                    cohort: RANKS,
                    prearmed: None,
                    whole_ladder: true,
                    staging: Default::default(),
                    page_table_window_len: 0,
                    virtual_transfers: Default::default(),
                };
                // The wave commits the SSE header before the step-0 plan,
                // so the retirement is a streamed terminal frame, not a
                // fresh 500.
                start_batch_streams(std::slice::from_mut(&mut lane), Duration::ZERO);
                // Only rank 2 reads a row the package refused.
                if rank == 2 {
                    serving
                        .scripted
                        .as_mut()
                        .expect("a replay serving")
                        .prefill_rows
                        .push((
                            0,
                            LANE,
                            RecordHeader {
                                generation: 4,
                                sequence: 7,
                                consumed: 160,
                                generated: 0,
                                sampled: -1,
                                status: 3,
                                error: 72,
                                reserved: 0,
                            },
                        ));
                }
                let mut stops = Vec::new();
                for k in 0..3 {
                    let mut launched = false;
                    let stop = serving
                        .prefill_launch(&mut lane, &mut state, k, &mut launched)
                        .expect("the ladder runs on every rank");
                    stops.push(stop);
                    if stop {
                        break;
                    }
                }
                assert_eq!(
                    stops,
                    vec![false, false, false],
                    "rank {rank}: the refused rank must run every rung its peers run"
                );
                assert_eq!(
                    serving.metrics.prefix_refused_restores,
                    u64::from(rank == 2),
                    "rank {rank}: the refusal is counted on the rank that read it"
                );

                // The next step plan is the one ordered round that carries
                // the refusal; it retires the lane on every rank.
                let report = serving.plan_report(
                    std::slice::from_ref(&lane),
                    &[],
                    1,
                    false,
                    &std::collections::BTreeSet::new(),
                );
                let plan = world
                    .plan_step(rank, 1, report)
                    .expect("one ordered plan round");
                assert_eq!(
                    plan.retire.get(&LANE),
                    Some(&RetireReason::RestoreRefused),
                    "rank {rank}: the world retires the refused lane"
                );
                let mut lives = vec![lane];
                let mut first_error = None;
                serving.retire_planned_lanes(&mut lives, &mut first_error, &plan);
                assert!(
                    lives.is_empty(),
                    "rank {rank}: the retired lane left the live set"
                );
                let error = first_error.expect("the retirement is a lane failure");
                answers
                    .lock()
                    .unwrap()
                    .push((rank, read_reply(client), format!("{error:#}")));
            });
        }
    });
    let answers = answers.lock().unwrap();
    assert_eq!(answers.len(), RANKS, "every rank answered");
    for rank in 1..RANKS {
        assert_eq!(
            answers[rank].1, answers[0].1,
            "rank {rank} answered different terminal bytes"
        );
        assert_eq!(
            answers[rank].2, answers[0].2,
            "rank {rank} carries a different terminal error"
        );
    }
    assert!(
        answers[0].1.contains("\"type\":\"server_error\""),
        "the streamed terminal frame is the typed server error: {}",
        answers[0].1
    );
    assert!(
        answers[0].2.contains("retired at step boundary"),
        "the typed lane error names the world retirement: {}",
        answers[0].2
    );
}

/// A refused restore's suffix still launches on the refusing rank, but
/// nothing it produces is this request's answer. Two ranks drive the real
/// ladder: the refusing rank reads a refused restore row and then runs two
/// sampling suffix rungs - the first publishes nothing (the sampler's
/// fail-closed return, which leaves the suffix-local failure), the second
/// publishes a token from the refused state - while the peer publishes on
/// both. The refusing rank must publish none of it, keep running every
/// rung, and answer the same terminal bytes as the peer: the world refusal
/// replaces the suffix-local failure the settlement recorded.
///
/// At `2cf7933a` `stream_delta` published the refused state's token (the
/// comments calling it discarded were false) and `retire_planned_lanes`
/// kept the lane-local failure (`lane.failure.is_none()`), so the refusing
/// rank answered `sampling_no_publication` while its peer answered
/// `WorldRestoreRefused`. The committed four-rank test could not see it:
/// its scripted ladder returned before the suffix publication code.
#[test]
fn a_refused_restore_publishes_nothing_and_the_world_refusal_wins() {
    use crate::contract_stage::kind;
    use crate::launch_plan::RetireReason;
    use ember_core::completion::RecordHeader;
    use std::sync::Mutex;

    const RANKS: usize = 2;
    const PEER: usize = 0;
    const REFUSING: usize = 1;
    const LANE: i64 = 2;
    const GENERATION: u64 = 9;

    /// The last SSE frame a reply carries: the terminal failure frame when
    /// the stream published content before it, and the only frame when it
    /// did not.
    fn terminal_frame(reply: &str) -> &str {
        reply.rsplit("data: ").next().unwrap_or_default()
    }

    fn sampling_report(graph: &str, sequence: i64) -> crate::contract_stage::Report {
        let mut report = transfer_report(graph, sequence, None);
        report.sample = true;
        report
    }

    let world = crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5))
        .expect("a two-rank test world");
    let stamp = RequestStamp::now();
    let (tokenizer, _) = replay_tokenizer();
    let first = text_tokens(&tokenizer, "A");
    let second = text_tokens(&tokenizer, "B");
    let refused = text_tokens(&tokenizer, "Z");
    let answers = Arc::new(Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        for rank in 0..RANKS {
            let world = Arc::clone(&world);
            let answers = Arc::clone(&answers);
            let stamp = stamp.clone();
            let first = first.clone();
            let second = second.clone();
            let refused = refused.clone();
            scope.spawn(move || {
                let mut serving = replay_serving(false, &[], false);
                serving.world = true;
                serving.rank = rank;
                serving.test_world = Some(Arc::clone(&world));
                serving.generation = GENERATION;
                serving
                    .contracts
                    .model
                    .graphs
                    .push(transfer_graph("restore1", kind::RESTORE));
                let (conn, client) = pair();
                let mut lane = test_live(conn);
                lane.slot = LANE;
                lane.resume = transfer_resume(160, 4);
                lane.chunk = ChunkMeta::stamped("replay-model", &stamp);
                lane.stamp = stamp;
                let state = PrefillState {
                    frame: ember_core::Frame::default(),
                    local_launches: Default::default(),
                    reports: vec![
                        transfer_report("restore1", 7, None),
                        sampling_report("prefill64", 7),
                        sampling_report("prefill128", 7),
                    ],
                    next: 0,
                    first_rung: None,
                    sentinel_staged: true,
                    cohort: RANKS,
                    prearmed: None,
                    whole_ladder: true,
                    staging: Default::default(),
                    page_table_window_len: 0,
                    virtual_transfers: Default::default(),
                };
                // The wave commits the SSE header before the step-0 plan,
                // so the refusal is a streamed terminal frame, not a fresh
                // 500.
                start_batch_streams(std::slice::from_mut(&mut lane), Duration::ZERO);
                let script = serving.scripted.as_mut().expect("a replay serving");
                if rank == REFUSING {
                    script.prefill_rows.push((
                        0,
                        LANE,
                        RecordHeader {
                            generation: 4,
                            sequence: 7,
                            consumed: 160,
                            generated: 0,
                            sampled: -1,
                            status: 3,
                            error: 72,
                            reserved: 0,
                        },
                    ));
                    // The first suffix rung publishes nothing (the
                    // fail-closed return), which leaves the suffix-local
                    // failure the world overrides; the second produces a
                    // token from the other request's state. Both rungs
                    // must still run, and neither byte may reach this
                    // client.
                    script.prefill_publications.push((
                        2,
                        LANE,
                        refused.clone(),
                        i64::from(*refused.last().expect("a published token")),
                    ));
                } else {
                    script.prefill_publications.push((
                        1,
                        LANE,
                        first.clone(),
                        i64::from(*first.last().expect("a published token")),
                    ));
                    script.prefill_publications.push((
                        2,
                        LANE,
                        second.clone(),
                        i64::from(*second.last().expect("a published token")),
                    ));
                }
                // The real loop: a stop clears the stored ladder, so an
                // early suffix failure would end this rank's rungs while
                // its peer keeps launching.
                lane.prefill = Some(Box::new(state));
                let mut launches = 0;
                while lane.prefill.is_some() {
                    serving
                        .prefill_step(&mut lane)
                        .expect("every rank runs the rungs the plan names");
                    launches += 1;
                    assert!(
                        launches <= 3,
                        "rank {rank}: the ladder did not consume its stored launches"
                    );
                }
                assert_eq!(
                    launches, 3,
                    "rank {rank}: the refused rank must run every rung its peer runs"
                );
                assert_eq!(
                    lane.restore_refused(),
                    rank == REFUSING,
                    "rank {rank}: only the rank that read the refused row suppresses output"
                );
                if rank == REFUSING {
                    let local = lane
                        .failure
                        .as_ref()
                        .expect("the refused state's suffix published nothing");
                    assert!(
                        format!("{local:#}").contains("published no token"),
                        "the suffix-local failure is recorded before the world decides: {local:#}"
                    );
                    assert_eq!(
                        serving.metrics.prefix_refused_restores, 1,
                        "the refused hit is counted on the rank that read it"
                    );
                } else {
                    assert!(lane.failure.is_none(), "the peer's suffix published");
                    assert!(!lane.out.is_empty(), "the peer's answer has content");
                }

                // The next step plan is the one ordered round that carries
                // the refusal; it retires the lane on every rank.
                let report = serving.plan_report(
                    std::slice::from_ref(&lane),
                    &[],
                    1,
                    false,
                    &std::collections::BTreeSet::new(),
                );
                let plan = world
                    .plan_step(rank, 1, report)
                    .expect("one ordered plan round");
                assert_eq!(
                    plan.retire.get(&LANE),
                    Some(&RetireReason::RestoreRefused),
                    "rank {rank}: the world retires the lane the refusal named"
                );
                let mut lives = vec![lane];
                let mut first_error = None;
                serving.retire_planned_lanes(&mut lives, &mut first_error, &plan);
                assert!(
                    lives.is_empty(),
                    "rank {rank}: the retired lane left the live set"
                );
                let error = first_error.expect("the retirement is a lane failure");
                let error = format!("{error:#}");
                assert!(
                    error.contains("retired at step boundary"),
                    "rank {rank}: the world refusal is the answer, not the suffix: {error}"
                );
                answers
                    .lock()
                    .unwrap()
                    .push((rank, read_reply(client), error));
            });
        }
    });
    let answers = answers.lock().unwrap();
    assert_eq!(answers.len(), RANKS, "every rank answered");
    let answer = |rank: usize| {
        answers
            .iter()
            .find(|(at, _, _)| *at == rank)
            .map(|(_, reply, error)| (reply.as_str(), error.as_str()))
            .expect("rank answered")
    };
    let (peer_reply, peer_error) = answer(PEER);
    let (refusing_reply, refusing_error) = answer(REFUSING);
    assert_eq!(
        peer_error, refusing_error,
        "the ranks must answer the same terminal error"
    );
    assert!(
        peer_reply.contains("\"content\":\""),
        "the peer's valid suffix publishes: {peer_reply}"
    );
    assert!(
        !refusing_reply.contains("\"content\":\""),
        "the refusing rank published the refused state: {refusing_reply}"
    );
    assert_eq!(
        refusing_reply.matches("data: ").count(),
        1,
        "the refusing rank wrote only its terminal frame: {refusing_reply}"
    );
    assert_eq!(
        terminal_frame(peer_reply),
        terminal_frame(refusing_reply),
        "the ranks wrote different terminal frames"
    );
    assert!(
        terminal_frame(refusing_reply).contains("\"type\":\"server_error\""),
        "the terminal frame is the typed server error: {refusing_reply}"
    );
}
