//! Reusing a session row: the pooled and continuation hits, the metrics
//! they publish, and the dense and namespace variants.
use super::*;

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
fn cache_off_document_has_no_prefix_series_and_no_prefix_work() {
    // One render, not two: the document also reads the process-global
    // admission counters, which parallel tests move, so a second live render
    // is a different document even with the same front snapshot.
    let front = front::metrics();
    let document = metrics_body_full_with_front(&Metrics::default(), None, None, front);
    // The fail-fast guard counter (`ember_prefix_guard_rejects_total`) is
    // unconditional (even on a cache-off boot, matching the JSON surface);
    // every PX4 prefix-cache series must still be absent when `prefix` is None.
    for line in document.lines() {
        if line.starts_with("ember_prefix_") {
            assert!(
                line.starts_with("ember_prefix_guard_rejects_total "),
                "unexpected prefix-cache series on cache-off document: {line}"
            );
        }
    }
    assert!(!document.contains("ember_prefix_hits_total"), "{document}");
    assert!(!document.contains("ember_prefix_pages_live"), "{document}");
    let json = metrics_json_full_with_front(&Metrics::default(), None, None, front);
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
        serving.prefix_exact(false),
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
/// (docs/442 §4). With the pool wired through the speculative ladder the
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
    let store = serving.mtp_store_boundary(
        first.len(),
        synthetic_span(first.len(), page),
        0,
        serving.prefix_exact(false),
    );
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
    let boundary = serving.mtp_store_boundary(
        grown.len(),
        session_boundary,
        admission.resume.prefix_len,
        serving.prefix_exact(false),
    );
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
        serving.prefix_exact(false),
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
            false,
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
/// re-prefilled its growing suffix. The receipt (c29664) measures that as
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
    let store = serving.mtp_store_boundary(
        first.len(),
        synthetic_span(first.len(), page),
        0,
        serving.prefix_exact(false),
    );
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
    let boundary = serving.mtp_store_boundary(
        second.len(),
        synthetic_span(second.len(), page),
        store,
        serving.prefix_exact(false),
    );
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
    let boundary = serving.mtp_store_boundary(
        third.len(),
        synthetic_span(third.len(), page),
        boundary,
        serving.prefix_exact(false),
    );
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
