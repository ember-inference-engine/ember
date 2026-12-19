//! The `completion` session tests; split out of `completion.rs` unchanged.
use super::*;

#[test]
fn an_incomplete_identity_never_restores_or_stores() {
    let ids: Vec<u32> = (0..64).collect();
    let entries = std::collections::VecDeque::from([cached(&ids[..48], 9, 0, 5)]);

    let mut missing_content = test_boot(0x11, 16);
    missing_content.content_id = None;
    let lookup = admitted_lookup(&missing_content, &entries, &ids, test_render(), 12, 16);
    assert_eq!(lookup.index, None);
    assert_eq!(lookup.reason, "package_content_id");
    assert!(!missing_content.complete());

    let mut missing_weights = test_boot(0x11, 16);
    missing_weights.weights = None;
    assert_eq!(
        admitted_lookup(&missing_weights, &entries, &ids, test_render(), 12, 16).reason,
        "weights"
    );

    let mut missing_tokenizer = test_boot(0x11, 16);
    missing_tokenizer.tokenizer = None;
    assert_eq!(
        admitted_lookup(&missing_tokenizer, &entries, &ids, test_render(), 12, 16).reason,
        "tokenizer"
    );

    let mut unsupported_adapter = test_boot(0x11, 16);
    unsupported_adapter.adapter = AdapterIdentity::Unsupported;
    assert_eq!(
        admitted_lookup(&unsupported_adapter, &entries, &ids, test_render(), 12, 16).reason,
        "adapter"
    );
    assert!(!unsupported_adapter.complete());
}

#[test]
fn a_derived_identity_is_complete_and_a_lookup_can_hit() {
    let ids: Vec<u32> = (0..64).collect();
    assert_eq!(
        test_boot(0x11, 16).identity_description(),
        "declared",
        "a signed declaration keeps its own boot line"
    );
    let mut boot = test_boot(0x11, 16);
    boot.content_origin = Some(ContentOrigin::DerivedV2 {
        bytes_hashed: 1_234_567,
        elapsed_ms: 7,
    });
    assert!(boot.complete(), "a derived content id proves the field");
    assert_eq!(
        boot.identity_description(),
        "derived-v2 (1234567 B metadata hashed in 7 ms)",
        "the boot line names the kind and its exact cost"
    );
    let entries = std::collections::VecDeque::from([cached_for(&boot, &ids[..48], 9, 0, 5)]);
    let lookup = admitted_lookup(&boot, &entries, &ids, test_render(), 12, 16);
    assert_eq!(
        lookup.index,
        Some(0),
        "a derived identity is a real PX1 fact and can hit"
    );

    // Kind is part of the key even when the 32-byte digest is identical:
    // a declared entry must never be restored under a derived identity.
    let declared = test_boot(0x11, 16);
    let derived_key = identity_for(&boot, &ids[..8]);
    let declared_key = identity_for(&declared, &ids[..8]);
    assert_eq!(derived_key.content_id, declared_key.content_id);
    assert_eq!(
        derived_key.compare(&declared_key),
        KeyCheck::Miss(KeyField::PackageContentId)
    );
    assert_ne!(derived_key.domain_digest(), declared_key.domain_digest());
    let declared_entries = std::collections::VecDeque::from([cached(&ids[..48], 9, 0, 5)]);
    assert_eq!(
        admitted_lookup(&boot, &declared_entries, &ids, test_render(), 12, 16).reason,
        "package_content_id",
        "the cache key says which identity kind it holds"
    );

    let mut missing = boot.clone();
    missing.content_id = None;
    assert_eq!(
        missing.identity_description(),
        "incomplete (package_content_id)"
    );
    let mut no_origin = boot.clone();
    no_origin.content_origin = None;
    assert!(
        !no_origin.complete(),
        "an identity whose kind is unknown is not a cache fact"
    );
    assert_eq!(
        no_origin.identity_description(),
        "incomplete (content_origin)"
    );
}

#[test]
fn the_session_index_selects_the_longest_verified_entry() {
    let ids: Vec<u32> = (0..96).collect();
    let boot = test_boot(0x11, 16);
    let entries = std::collections::VecDeque::from([
        cached(&ids[..32], 4, 0, 4),
        cached(&ids[..64], 9, 0, 8),
    ]);
    let mut index = crate::session_cache::SessionIndex::new(16, None);
    for entry in &entries {
        index
            .insert_resident(
                entry.slot as u64,
                entry.chain.clone().expect("a stored entry has a chain"),
                entry.stored_pages as u32,
                entry.in_use,
                entry.last_used,
            )
            .expect("matching block width");
    }
    let lookup = admitted_lookup_with_session(
        &boot,
        &entries,
        &ids,
        test_render(),
        12,
        16,
        Some(&mut index),
    );
    assert_eq!(lookup.index, Some(1), "the four-block entry wins");
    assert_eq!(entries[1].key.span(), 64);
    assert_eq!(lookup.reason, "eligible");
}

#[test]
fn a_pinned_index_candidate_cannot_produce_a_hit() {
    let ids: Vec<u32> = (0..64).collect();
    let boot = test_boot(0x11, 16);
    let mut entries = std::collections::VecDeque::from([cached(&ids[..48], 9, 0, 5)]);
    entries[0].in_use = true;
    let mut index = crate::session_cache::SessionIndex::new(16, None);
    index
        .insert_resident(
            9,
            entries[0].chain.clone().unwrap(),
            entries[0].stored_pages as u32,
            true,
            0,
        )
        .unwrap();
    let lookup = admitted_lookup_with_session(
        &boot,
        &entries,
        &ids,
        test_render(),
        12,
        16,
        Some(&mut index),
    );
    assert_eq!(lookup.index, None);
    assert_eq!(lookup.reason, "in_use");
}

#[test]
fn the_session_index_cannot_match_a_changed_package_domain() {
    let ids: Vec<u32> = (0..64).collect();
    let entries = std::collections::VecDeque::from([cached(&ids[..48], 9, 0, 5)]);
    let mut index = crate::session_cache::SessionIndex::new(16, None);
    index
        .insert_resident(
            9,
            entries[0].chain.clone().unwrap(),
            entries[0].stored_pages as u32,
            false,
            0,
        )
        .unwrap();
    let mut changed = test_boot(0x11, 16);
    changed.weights = Some(ContentDigest::new([0x44; 32]));
    let lookup = admitted_lookup_with_session(
        &changed,
        &entries,
        &ids,
        test_render(),
        12,
        16,
        Some(&mut index),
    );
    assert_eq!(lookup.index, None);
    assert_eq!(lookup.reason, "weights");
}

#[test]
fn media_and_audio_are_typed_refusals_with_no_hits_or_stores() {
    let image_facts = prefix_request_facts(
        64,
        true,
        1,
        false,
        false,
        16,
        4096,
        12,
        PrefixOwnership::Single,
        false,
    );
    let decision = prefix_decision(PrefixRoute::ChatCompletions, &image_facts, true);
    assert_eq!(decision.code(), "image_identity");
    assert!(matches!(decision, PolicyDecision::Refused(_)));
    assert_eq!(
        prefix_decision(PrefixRoute::Responses, &image_facts, true).code(),
        "image_identity",
        "streaming never widens a refusal"
    );

    let audio_facts = prefix_request_facts(
        64,
        false,
        0,
        true,
        false,
        16,
        4096,
        12,
        PrefixOwnership::Single,
        false,
    );
    assert_eq!(
        prefix_decision(PrefixRoute::Messages, &audio_facts, true).code(),
        "audio_unsupported"
    );

    let mut hook = ServingPrefixHook::new();
    hook.note_refusal(decision.code());
    let metrics = hook.metrics();
    assert_eq!(metrics.hits, 0);
    assert_eq!(metrics.stores, 0);
    assert_eq!(metrics.refusals.get("image_identity"), Some(&1));
    assert_eq!(
        storable_span(true, true, false, 64, 16),
        None,
        "an image request may never store a text prefix"
    );
    assert_eq!(storable_span(true, false, true, 64, 16), None);
}

#[test]
fn fixed_pool_geometry_and_opt_out_map_to_typed_reasons() {
    let mut facts = serving_facts();
    facts.kv_pool = KvPool::Fixed;
    assert_eq!(
        prefix_decision(PrefixRoute::ChatCompletions, &facts, true).code(),
        "fixed_kv_pool"
    );

    let mut facts = serving_facts();
    facts.geometry.serving_page_tokens = 0;
    assert_eq!(
        prefix_decision(PrefixRoute::ChatCompletions, &facts, true).code(),
        "page_geometry_mismatch"
    );

    let mut facts = serving_facts();
    facts.geometry.context_limit = 10;
    assert_eq!(
        prefix_decision(PrefixRoute::ChatCompletions, &facts, true).code(),
        "context_limit"
    );

    let mut facts = serving_facts();
    facts.opt_out = true;
    assert_eq!(
        prefix_decision(PrefixRoute::ChatCompletions, &facts, true).code(),
        "user_opt_out"
    );

    let mut facts = serving_facts();
    facts.ownership = PrefixOwnership::Batch {
        lane: 0,
        max_batch: 2,
        page_rebinding_measured: false,
    };
    assert_eq!(
        prefix_decision(PrefixRoute::ChatCompletions, &facts, true).code(),
        "batch_restore"
    );
    facts.ownership = PrefixOwnership::Batch {
        lane: 0,
        max_batch: 2,
        page_rebinding_measured: true,
    };
    assert!(prefix_decision(PrefixRoute::ChatCompletions, &facts, true).is_eligible());
    facts.ownership = PrefixOwnership::Batch {
        lane: 2,
        max_batch: 2,
        page_rebinding_measured: true,
    };
    assert_eq!(
        prefix_decision(PrefixRoute::ChatCompletions, &facts, true).code(),
        "no_such_lane"
    );

    // Rollout off is a bypass and can never become eligible.
    let facts = serving_facts();
    let off = prefix_decision(PrefixRoute::ChatCompletions, &facts, false);
    assert_eq!(off.code(), "caching_disabled");
    assert!(!off.is_eligible());
    assert_eq!(
        prefix_decision(PrefixRoute::ChatCompletions, &facts, true).code(),
        "eligible"
    );
}

#[test]
fn a_failed_restore_is_never_a_hit_or_completed_work() {
    let mut hook = ServingPrefixHook::new();
    let ticket = hook.grant_hit();
    hook.release(ticket).expect("an open hit ticket releases");
    let metrics = hook.metrics();
    assert_eq!(metrics.hits, 0, "admission is not a hit");
    assert_eq!(metrics.misses, 0);
    assert_eq!(metrics.stores, 0);
    assert_eq!(metrics.releases, 1);
    assert_eq!(metrics.reused_tokens, 0);
    assert_eq!(metrics.reused_pages, 0);
    assert_eq!(metrics.open_tickets, 0);

    // The same ticket cannot be confirmed after release.
    assert!(hook.hit(ticket, 32, 16).is_err());
    assert_eq!(hook.metrics().hits, 0);
    assert_eq!(hook.metrics().hook_faults, 1);
}

#[test]
fn a_failed_fresh_request_is_never_a_miss_or_store() {
    let mut hook = ServingPrefixHook::new();
    let ticket = hook.grant_fresh();
    hook.release(ticket).expect("an open fresh ticket releases");
    let metrics = hook.metrics();
    assert_eq!(metrics.misses, 0);
    assert_eq!(metrics.stores, 0);
    assert_eq!(metrics.releases, 1);
    assert_eq!(metrics.open_tickets, 0);

    // A completed miss with a suppressed store is a miss, not a store.
    let ticket = hook.grant_fresh();
    hook.miss(ticket, false).expect("fresh ticket misses once");
    let metrics = hook.metrics();
    assert_eq!(metrics.misses, 1);
    assert_eq!(metrics.stores, 0);

    let ticket = hook.grant_fresh();
    hook.miss(ticket, true).expect("fresh ticket stores once");
    assert_eq!(hook.metrics().stores, 1);
}

#[test]
fn same_prefix_concurrent_admissions_do_not_alias_or_double_count() {
    let ids: Vec<u32> = (0..64).collect();
    let boot = test_boot(0x11, 16);
    let mut entries = std::collections::VecDeque::from([CachedPrefix {
        in_use: true,
        ..cached(&ids[..48], 9, 0, 5)
    }]);
    let mut hook = ServingPrefixHook::new();

    // The first admission pinned the source. A concurrent second request
    // must not restore the same mutable lease; it is a typed in-use refusal.
    let blocked = admitted_lookup(&boot, &entries, &ids, test_render(), 12, 16);
    assert_eq!(blocked.index, None);
    assert_eq!(blocked.reason, "in_use");
    assert_eq!(hook.metrics().hits, 0);

    // Confirming the restore closes one hit and returns the pin; the entry
    // is then selectable again.
    let ticket = hook.grant_hit();
    hook.hit(ticket, 48, 16).expect("one confirmed hit");
    entries[0].in_use = false;
    assert_eq!(hook.metrics().hits, 1);
    assert_eq!(hook.metrics().reused_tokens, 48);
    assert_eq!(hook.metrics().reused_pages, 3);
    assert_eq!(
        admitted_lookup(&boot, &entries, &ids, test_render(), 12, 16).index,
        Some(0)
    );
}

#[test]
fn capacity_eviction_is_counted_and_pinned_only_stores_are_suppressed() {
    let boot = test_boot(0x11, 16);
    let mut entries = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0;
    for (slot, base) in [(9, 0), (10, 1), (11, 2)] {
        let key = identity_for(&boot, &[slot as u32; 16]);
        let outcome = insert_prefix_legacy(
            &mut entries,
            16,
            Some(2),
            key,
            slot,
            base,
            1,
            &mut seq,
            &mut hook,
        );
        assert_eq!(outcome, StoreOutcome::Stored);
    }
    assert_eq!(entries.len(), 2, "capacity is two whole pages");
    assert_eq!(hook.metrics().evictions, 1);
    assert!(
        entries.iter().all(|entry| entry.slot != 9),
        "LRU left first"
    );

    // A pinned-only candidate set refuses the store rather than evicting a
    // live restore source.
    let mut pinned = std::collections::VecDeque::from([
        CachedPrefix {
            in_use: true,
            ..cached(&[1; 16], 9, 0, 1)
        },
        CachedPrefix {
            in_use: true,
            ..cached(&[2; 16], 10, 1, 1)
        },
    ]);
    let outcome = insert_prefix_legacy(
        &mut pinned,
        16,
        Some(1),
        identity_for(&boot, &[3; 16]),
        11,
        2,
        1,
        &mut seq,
        &mut hook,
    );
    assert!(matches!(
        outcome,
        StoreOutcome::Rejected(crate::prefix_cache::CacheError::PinDuringEviction { .. })
    ));
    assert_eq!(pinned.len(), 2);

    // One entry larger than the whole cache is refused before any victim.
    let outcome = insert_prefix_legacy(
        &mut entries,
        16,
        Some(1),
        identity_for(&boot, &[4; 48]),
        12,
        3,
        3,
        &mut seq,
        &mut hook,
    );
    assert!(matches!(
        outcome,
        StoreOutcome::Rejected(crate::prefix_cache::CacheError::EntryTooLarge { .. })
    ));
}

/// C8 ownership: a store into a row that a live restore still names is
/// refused, not allowed to drop the pinned source. Allocation normally
/// prevents this; the defensive seam must fail closed too.
#[test]
fn a_pinned_entry_is_never_replaced_by_a_store_into_its_row() {
    let boot = test_boot(0x11, 16);
    let mut entries = std::collections::VecDeque::from([CachedPrefix {
        in_use: true,
        ..cached(&[1; 16], 9, 0, 1)
    }]);
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0;
    let outcome = insert_prefix_legacy(
        &mut entries,
        16,
        None,
        identity_for(&boot, &[2; 16]),
        9,
        1,
        1,
        &mut seq,
        &mut hook,
    );
    assert!(matches!(
        outcome,
        StoreOutcome::Rejected(crate::prefix_cache::CacheError::PinDuringEviction { .. })
    ));
    assert_eq!(entries.len(), 1, "the pinned source is still owned");
    assert!(entries[0].in_use);
    assert_eq!(entries[0].slot, 9);
}

#[test]
fn idle_prefix_gauges_return_to_zero() {
    let boot = test_boot(0x11, 16);
    let mut hook = ServingPrefixHook::new();
    let idle = prefix_metrics_view_from(&std::collections::VecDeque::new(), 16, &boot, &hook);
    assert_eq!(idle.entries, 0);
    assert_eq!(idle.pages_live, 0);
    assert_eq!(idle.pinned_pages, 0);
    assert_eq!(idle.cache_bytes, 0);
    assert_eq!(idle.tickets_live, 0);
    assert_eq!(idle.tickets_tracked, 0);
    assert_eq!(idle.snapshot_rows_reserved, 0);
    assert_eq!(idle.pages_capacity, Some(64));

    let mut entries = std::collections::VecDeque::new();
    let mut seq = 0;
    insert_prefix_legacy(
        &mut entries,
        16,
        Some(64),
        identity_for(&boot, &[1; 48]),
        9,
        0,
        3,
        &mut seq,
        &mut hook,
    );
    entries[0].in_use = true;
    let ticket = hook.grant_hit();
    let mut reserved = std::collections::BTreeSet::from([9i64]);
    let open = prefix_metrics_view_from(&entries, 16, &boot, &hook);
    assert_eq!(open.tickets_live, 1);
    assert_eq!(open.tickets_tracked, 1);
    assert_eq!(open.pages_live, 3);
    abandon_prefix_admission(&mut hook, &mut entries, &mut reserved, Some(ticket), 9, 9);
    assert!(reserved.is_empty());
    assert!(!entries[0].in_use);
    let closed = prefix_metrics_view_from(&entries, 16, &boot, &hook);
    assert_eq!(closed.tickets_live, 0);
    assert_eq!(closed.pages_live, 3);
}

#[test]
fn prefix_metric_names_and_values_match_across_json_and_prometheus() {
    let boot = test_boot(0x11, 16);
    let mut entries = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0;
    insert_prefix_legacy(
        &mut entries,
        16,
        Some(64),
        identity_for(&boot, &[1; 48]),
        9,
        0,
        3,
        &mut seq,
        &mut hook,
    );
    let ticket = hook.grant_hit();
    hook.hit(ticket, 32, 16).expect("confirmed hit");
    let ticket = hook.grant_fresh();
    hook.miss(ticket, false).expect("completed miss");
    hook.note_refusal("image_identity");

    let view = prefix_metrics_view_from(&entries, 16, &boot, &hook);
    let prometheus = metrics_body_full(&Metrics::default(), None, Some(&view));
    let json = metrics_json_full(&Metrics::default(), None, Some(&view));

    for name in [
        "ember_prefix_hits_total",
        "ember_prefix_misses_total",
        "ember_prefix_stores_total",
        "ember_prefix_evictions_total",
        "ember_prefix_invalidations_total",
        "ember_prefix_pages_live",
        "ember_prefix_pages_capacity",
        "ember_prefix_tickets_live",
        "ember_prefix_tickets_tracked",
        "ember_snapshot_rows_reserved",
        "ember_prefix_cache_bytes",
        "ember_prefix_cache_bytes_capacity",
        "ember_prefix_reused_tokens_total",
        "ember_prefix_refusals_total",
    ] {
        assert!(
            prometheus.contains(name),
            "Prometheus is missing {name}:\n{prometheus}"
        );
        assert!(
            json.get(name).is_some()
                || json
                    .as_object()
                    .expect("object")
                    .keys()
                    .any(|key| key.starts_with(&format!("{name}{{"))),
            "JSON is missing {name}"
        );
    }
    assert!(prometheus.contains("\nember_prefix_hits_total 1\n"));
    assert!(prometheus.contains("\nember_prefix_misses_total 1\n"));
    assert!(prometheus.contains("\nember_prefix_reused_tokens_total 32\n"));
    assert!(prometheus.contains("ember_prefix_refusals_total{reason=\"image_identity\"} 1"));
    assert_eq!(json["ember_prefix_hits_total"], 1);
    assert_eq!(json["ember_prefix_misses_total"], 1);
    assert_eq!(json["ember_prefix_reused_tokens_total"], 32);
    assert_eq!(json["ember_prefix_pages_live"], 3);
    assert_eq!(
        json["ember_prefix_refusals_total{reason=\"image_identity\"}"],
        1
    );
    assert_eq!(json["ember_prefix_tickets_live"], 0);
}

/// The new suppression counter is a labelled series: the stable reasons
/// render in sorted order in both documents, an event with no reason does
/// not invent a zero series, and a session boot always names the metric.
#[test]
fn session_store_suppression_metric_matches_across_json_and_prometheus() {
    let boot = test_boot(0x11, 16);
    let entries = std::collections::VecDeque::new();
    let hook = ServingPrefixHook::new();
    let mut view = prefix_metrics_view_from(&entries, 16, &boot, &hook);
    view.session_cache = true;
    let mut metrics = Metrics::default();
    *metrics
        .session_store_suppressed
        .entry("no_checkpoint")
        .or_insert(0) += 1;
    *metrics
        .session_store_suppressed
        .entry("equal_span")
        .or_insert(0) += 2;

    let prometheus = metrics_body_full(&metrics, None, Some(&view));
    let json = metrics_json_full(&metrics, None, Some(&view));
    assert!(prometheus.contains("# TYPE ember_session_store_suppressed_total counter\n"));
    assert!(prometheus.contains("ember_session_store_suppressed_total{reason=\"equal_span\"} 2\n"));
    assert!(
        prometheus.contains("ember_session_store_suppressed_total{reason=\"no_checkpoint\"} 1\n")
    );
    assert!(
        prometheus.find("reason=\"equal_span\"").unwrap()
            < prometheus.find("reason=\"no_checkpoint\"").unwrap(),
        "the labelled series are sorted by reason:\n{prometheus}"
    );
    assert_eq!(
        json["ember_session_store_suppressed_total{reason=\"equal_span\"}"],
        2
    );
    assert_eq!(
        json["ember_session_store_suppressed_total{reason=\"no_checkpoint\"}"],
        1
    );

    let empty = metrics_body_full(&Metrics::default(), None, Some(&view));
    assert!(
        empty.contains("\nember_session_store_suppressed_total 0\n"),
        "a session boot names the counter before its first suppression:\n{empty}"
    );
    let legacy = {
        let mut view = view.clone();
        view.session_cache = false;
        metrics_body_full(&metrics, None, Some(&view))
    };
    assert!(
        !legacy.contains("ember_session_store_suppressed_total"),
        "a legacy prefix-cache document must not gain the session series"
    );
}

/// One turn of a growing conversation: the first turn stores the last whole
/// page of the part every replay reproduces; the next turn restores it,
/// prefills the prompt tail, the replayed answer and the new user tokens,
/// and extends the same entry to its own prompt boundary. Resident tokens
/// are the latest span, not a sum.
#[test]
fn a_session_turn_stores_the_prompt_boundary_and_extends_it() {
    let page = 16usize;
    let pool = PagePool::new(128);
    let boot = test_boot(0x11, page as u32);
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();

    // Turn 1: 48 prompt tokens + a 20-token answer. A synthetic prompt has
    // no rendered header, so its whole length is replayable and the
    // boundary is the last page that leaves one token to decode from: the
    // entry covers 32 tokens (2 pages), not the prompt end.
    let ids: Vec<u32> = (0..48).collect();
    let answer: Vec<u32> = (100..120).collect();
    let boundary = session_prompt_span(ids.len(), page, ids.len());
    assert_eq!(boundary, 32);
    let tokens = session_store_tokens(&ids, boundary, boundary, page).expect("prompt page span");
    assert_eq!(tokens.len(), 32);
    let key = identity_for(&boot, &tokens);
    let mut lease = pool.lease(4).expect("four whole pages");
    let page_ids: Vec<i32> = lease.pages().iter().take(2).map(|id| *id as i32).collect();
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
            5,
            crate::prefix_cache::StateArm::Dense,
            &mut seq,
            &mut hook,
            &mut released,
        ),
        StoreOutcome::Stored
    );
    assert_eq!(cached.len(), 1);
    assert_eq!(cached[0].key.span(), 32);
    assert_eq!(cached[0].stored_pages, 2);
    assert!(released.is_empty());

    // Turn 2: the prompt is the whole previous turn plus a 5-token user
    // suffix. The restore stops at 32; the dropped prompt tail, the answer
    // and the new user tokens are prefilled.
    let mut prompt = ids.clone();
    prompt.extend_from_slice(&answer);
    prompt.extend(200..205);
    assert_eq!(prompt.len(), 73);
    let hit = admitted_lookup(&boot, &cached, &prompt, test_render(), 20, page);
    assert_eq!(hit.index, Some(0));
    let suffix = prompt.len() - cached[0].key.span();
    assert_eq!(suffix, 41, "the reserved tail, the answer and the new turn");

    // The request owns the entry's prefix pages plus a fresh suffix lease.
    // 73 prompt + 20 answer tokens = 6 pages, so the suffix needs 4.
    let mut suffix_lease = pool.lease(4).expect("four suffix pages");
    let lane_pages: Vec<i32> = cached[0]
        .pages
        .iter()
        .copied()
        .chain(suffix_lease.pages().iter().map(|id| *id as i32))
        .collect();
    assert_eq!(lane_pages.len(), 6);

    // 73 prompt tokens: the last whole page is 64.
    let boundary2 = session_prompt_span(prompt.len(), page, prompt.len());
    assert_eq!(boundary2, 64);
    let tokens2 =
        session_store_tokens(&prompt, boundary2, boundary2, page).expect("prompt page span");
    assert_eq!(tokens2.len(), 64);
    let key2 = identity_for(&boot, &tokens2);
    let outcome = extend_prefix_in_place(
        &mut cached,
        page,
        9,
        10,
        boundary2,
        key2,
        &lane_pages,
        Some(&mut suffix_lease),
        0..0,
        None,
        crate::prefix_cache::StateArm::Dense,
        &mut seq,
        &mut released,
    );
    assert!(outcome.extended, "{outcome:?}");
    assert_eq!(outcome.pages, 2, "two new whole pages are adopted");
    assert_eq!(outcome.tokens, 32);
    assert_eq!(cached.len(), 1, "one resident copy per lineage");
    assert_eq!(cached[0].key.span(), 64);
    assert_eq!(cached[0].stored_pages, 4);
    assert_eq!(cached[0].slot, 10, "the new state row is the entry's");
    assert_eq!(cached[0].pages.len(), 4);
    assert_eq!(
        suffix_lease.len(),
        2,
        "the answer tail past the boundary stays with the request"
    );
    let resident: usize = cached.iter().map(|entry| entry.key.span()).sum();
    assert_eq!(
        resident, 64,
        "resident tokens are the latest span, not a sum"
    );
    assert_eq!(released.len(), 0);
}

/// Ten turns of one conversation: one entry, growing to the latest
/// page-whole turn, and every turn after the first prefills only the
/// tokens past the previous span.
#[test]
fn a_ten_turn_session_keeps_one_entry_and_prefills_only_the_suffix() {
    let page = 16usize;
    let pool = PagePool::new(256);
    let boot = test_boot(0x11, page as u32);
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    let mut conversation: Vec<u32> = (0..48).collect();
    let mut last_span = 0usize;
    let mut next_token = 1000u32;
    let mut slot = 20i64;

    for turn in 0..10 {
        let mut prompt = conversation.clone();
        for _ in 0..5 {
            prompt.push(next_token);
            next_token += 1;
        }
        let hit = admitted_lookup(&boot, &cached, &prompt, test_render(), 24, page);
        let span = match hit.index {
            Some(index) => cached[index].key.span(),
            None => 0,
        };
        if turn == 0 {
            assert_eq!(hit.index, None, "the first turn is a cold prefill");
        } else {
            assert_eq!(hit.index, Some(0), "the same entry continues the lineage");
            assert_eq!(
                span, last_span,
                "the hit starts at the entry's previous span"
            );
        }
        let suffix = prompt.len() - span;
        assert!(suffix > 0);
        if turn > 0 {
            // The entry stops strictly inside the previous prompt, so the
            // reserved prompt tail, the previous answer and the new user
            // tokens are the suffix.
            assert!(
                suffix <= page + 20 + 5,
                "only the prompt tail, the previous answer and the new user turn \
                     are prefilled: {suffix}"
            );
        }

        let answer: Vec<u32> = (0..20)
            .map(|_| {
                next_token += 1;
                next_token - 1
            })
            .collect();
        let total_pages = (prompt.len() + answer.len()).div_ceil(page);
        let boundary = synthetic_span(prompt.len(), page);
        assert!(boundary.is_multiple_of(page));
        assert!(boundary < prompt.len(), "the prompt end is not advertised");

        if turn == 0 {
            let tokens = session_store_tokens(&prompt, boundary, boundary, page)
                .expect("the prompt page span");
            let key = identity_for(&boot, &tokens);
            let mut lease = pool.lease(total_pages).expect("the turn's pages");
            let mut page_ids: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
            page_ids.truncate(boundary / page);
            assert_eq!(
                insert_prefix_releasing(
                    &mut cached,
                    page,
                    None,
                    key,
                    slot,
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
            let old_pages = cached[0].stored_pages;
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
            slot += 1;
            let outcome = extend_prefix_in_place(
                &mut cached,
                page,
                slot - 1,
                slot,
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
            assert!(outcome.extended, "turn {turn}: {outcome:?}");
        }
        conversation = prompt;
        conversation.extend_from_slice(&answer);
        last_span = boundary;
        assert_eq!(cached.len(), 1, "turn {turn}");
        assert_eq!(cached[0].key.span(), boundary, "turn {turn}");
        assert_eq!(
            cached[0].pages.len(),
            boundary / page,
            "turn {turn}: the entry owns exactly the boundary pages"
        );
        let resident: usize = cached.iter().map(|entry| entry.key.span()).sum();
        assert_eq!(
            resident, boundary,
            "turn {turn}: resident tokens are the latest span, not a sum"
        );
    }
    assert_eq!(cached.len(), 1, "ten turns, one resident copy");
    assert_eq!(
        cached[0].key.span(),
        last_span,
        "the entry grew to the last prompt's page boundary, not the final answer's"
    );
    assert_eq!(released.len(), 0);
}

#[test]
fn two_sessions_sharing_a_system_prompt_keep_their_own_lineage() {
    let page = 16usize;
    let pool = PagePool::new(128);
    let boot = test_boot(0x11, page as u32);
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    let system: Vec<u32> = (0..32).collect();

    let mut build = |suffix: &[u32], slot: i64, start: u32| {
        let mut prompt = system.clone();
        prompt.extend_from_slice(suffix);
        let answer: Vec<u32> = (start..start + 20).collect();
        let total = (prompt.len() + answer.len()).div_ceil(page);
        let boundary = synthetic_span(prompt.len(), page);
        let tokens = session_store_tokens(&prompt, boundary, boundary, page).unwrap();
        let key = identity_for(&boot, &tokens);
        let mut lease = pool.lease(total).unwrap();
        let mut page_ids: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
        page_ids.truncate(boundary / page);
        let _ = supersede_session_lineage(&mut cached, &key, &tokens).unwrap();
        insert_prefix_releasing(
            &mut cached,
            page,
            None,
            key,
            slot,
            0,
            page_ids,
            Some(&mut lease),
            total,
            crate::prefix_cache::StateArm::Dense,
            &mut seq,
            &mut hook,
            &mut released,
        );
        (prompt, answer, boundary)
    };
    let suffix_a: Vec<u32> = (200..220).collect();
    let suffix_b: Vec<u32> = (300..320).collect();
    let (prompt_a, answer_a, span_a) = build(&suffix_a, 30, 400);
    let (prompt_b, answer_b, span_b) = build(&suffix_b, 31, 500);
    assert_eq!(span_a, 48);
    assert_eq!(span_b, 48);
    assert_eq!(
        cached.len(),
        2,
        "a shared system prompt is not a shared lineage once the entry covers the \
             different user tokens"
    );

    let mut next_a = prompt_a.clone();
    next_a.extend_from_slice(&answer_a);
    next_a.push(999);
    let hit_a = admitted_lookup(&boot, &cached, &next_a, test_render(), 24, page);
    assert_eq!(cached[hit_a.index.unwrap()].slot, 30);
    let mut next_b = prompt_b.clone();
    next_b.extend_from_slice(&answer_b);
    next_b.push(999);
    let hit_b = admitted_lookup(&boot, &cached, &next_b, test_render(), 24, page);
    assert_eq!(cached[hit_b.index.unwrap()].slot, 31);
    assert!(
        hit_a.index != hit_b.index,
        "each session restores only its own entry"
    );
}

/// One copy per lineage includes the equal-span case: a repeated store of
/// the same token prefix supersedes the resident copy instead of leaving
/// two valid entries.
#[test]
fn an_equal_span_store_supersedes_the_lineage_copy() {
    let page = 16usize;
    let boot = test_boot(0x11, page as u32);
    let tokens: Vec<u32> = (0..32).collect();
    let key = identity_for(&boot, &tokens);
    let mut cached = std::collections::VecDeque::from([self::cached(&tokens, 9, 0, 2)]);
    let released =
        supersede_session_lineage(&mut cached, &key, &tokens).expect("unpinned predecessor");
    assert_eq!(released.len(), 1, "the equal-span copy was superseded");
    assert!(cached.is_empty(), "one copy per lineage");
}

/// A `Serving` with a complete prefix boot and a live snapshot ring but no
/// CUDA session: enough to drive `prefix_store`'s early product gates.
pub(crate) fn session_store_serving(page: usize) -> Serving {
    session_store_serving_with(page, true)
}

/// The same fixture with the session switch under the caller's control: a
/// legacy `--prefix-cache` boot has `session_cache == false` and still
/// stores the checkpoint its ladder staged.
pub(crate) fn session_store_serving_with(page: usize, session_cache: bool) -> Serving {
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = page;
    serving.prefix_cache = true;
    serving.session_cache = session_cache;
    serving.prefix_boot = Some(test_boot(0x11, page as u32));
    serving
}

/// Give a replay boot a restore rung without changing any staged graph:
/// the cache store/admission seams only ask whether the declaration exists.
pub(crate) fn declare_restore_graph(serving: &mut Serving) {
    serving
        .contracts
        .model
        .graphs
        .push(ember_core::GraphContract {
            pending_token: None,
            name: "restore1".to_string(),
            kind: crate::contract_stage::kind::RESTORE,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        });
}

/// A media miss never publishes a token-only session entry, even when its
/// prompt ends on a whole page. `PrefixBoot::key` carries no image/audio
/// identity; an entry here would let a later text prompt restore KV
/// conditioned on media it never supplied.
#[test]
fn a_media_miss_with_a_page_multiple_prompt_stores_nothing() {
    let page = 16usize;
    let ids: Vec<u32> = (0..64).collect();
    let images = [vision_image(1, 4)];
    for (name, audio) in [("image", false), ("audio", true)] {
        let mut serving = session_store_serving(page);
        let media: &[ember_core::VisionInputs] = if audio { &[] } else { &images };
        let stored = serving.prefix_store(
            &ids,
            synthetic_span(ids.len(), page),
            synthetic_span(ids.len(), page),
            false,
            1,
            0,
            &[],
            None,
            ids.len() / page,
            crate::prefix_cache::StateArm::Dense,
            media,
            audio,
        );
        assert!(!stored, "{name}: media miss stored an entry");
        assert!(
            serving.cached.is_empty(),
            "{name}: media miss left a resident entry"
        );
        assert_eq!(
            serving.metrics.session_store_suppressed.get("not_storable"),
            Some(&1),
            "{name}: the media product gate is not the boundary gate"
        );
    }
}
