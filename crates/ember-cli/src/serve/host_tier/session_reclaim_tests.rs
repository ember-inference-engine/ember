use super::session_purge::session_key_bytes;
use super::*;
use crate::prefix_cache::{PrefixIdentity, RenderIdentity};
use crate::serve::session_reclaim::SessionKey;

fn fake_meta(tokens: Vec<u32>, arm: StateArm, reply: bool) -> CachedPrefix {
    let key = PackageIdentity::new(PrefixIdentity {
        tokens: tokens.into(),
        render: RenderIdentity {
            style: 0,
            thinking: false,
        },
        images: Vec::new(),
        page_tokens: 128,
    });
    CachedPrefix {
        key,
        slot: 0,
        page_base: 0,
        pages: Vec::new(),
        lease: None,
        stored_pages: 0,
        page_count: 0,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: None,
        seq: 1,
        last_used: 1,
        last_active_ms: 0,
        arm,
        chain: None,
        link: Some(ChainLink {
            parent: None,
            reply,
            stored_alloc: 0,
            stored_turns: 0,
            had_child: false,
            shared_or_forked: false,
            reused: false,
        }),
        writer: Some((1, 1)),
    }
}

fn test_image(pages: usize) -> HostImage {
    // One plane of one byte/page and a one-byte row: the payload is the
    // page count plus the row, with a real shape and sealed digest.
    HostImage::test_payload(vec![0x5a; pages + 1], vec![1], 1, 1)
        .expect("a test image with valid geometry")
}

fn fake_record(origin: [u8; 32], meta: CachedPrefix, pages: usize) -> HostRecord {
    HostRecord {
        id: 0,
        origin,
        meta,
        image: Arc::new(test_image(pages)),
        pages_kind: RecordPages::Full,
        backing_key: None,
        peer_sourced: false,
        session: None,
    }
}

fn origins(tier: &HostTier) -> Vec<[u8; 32]> {
    tier.records.iter().map(|record| record.origin).collect()
}

#[test]
fn purge_session_reclaims_private_records_and_deltas_but_keeps_shared_and_referenced_bases() {
    use crate::prefix_cache::CacheSalt;

    let key: SessionKey = (
        CacheSalt::from_raw("tenant-a"),
        Arc::<str>::from("session-a"),
    );
    let other: SessionKey = (None, Arc::<str>::from("session-b"));
    let mut tier = HostTier::with_bound(64 << 20);

    let mut private = fake_record([1; 32], fake_meta(vec![1, 2, 3], StateArm::Dense, false), 4);
    private.session = Some(key.clone());
    tier.insert_record(private);

    let mut shared_meta = fake_meta(vec![4, 5, 6], StateArm::Dense, false);
    shared_meta.link.as_mut().unwrap().shared_or_forked = true;
    let mut shared = fake_record([2; 32], shared_meta, 4);
    shared.session = Some(key.clone());
    tier.insert_record(shared);

    let mut other_record = fake_record([3; 32], fake_meta(vec![7, 8], StateArm::Dense, false), 2);
    other_record.session = Some(other.clone());
    tier.insert_record(other_record);

    let mut base = fake_record([4; 32], fake_meta(vec![9, 10], StateArm::Dense, false), 2);
    base.session = Some(key.clone());
    tier.insert_record(base);
    let mut delta_meta = fake_meta(vec![9, 10, 11, 12], StateArm::Dense, false);
    delta_meta.stored_pages = 2;
    let mut delta = fake_record([5; 32], delta_meta, 2);
    delta.pages_kind = RecordPages::Delta {
        base_origin: [4; 32],
        base_span: 8,
        base_pages: 2,
    };
    delta.session = Some(key.clone());
    tier.insert_record(delta);

    // This full base belongs to the deleted session, but an undeleted
    // session's delta still references it, so it must be preserved.
    let mut base_keep = fake_record([6; 32], fake_meta(vec![20, 21], StateArm::Dense, false), 2);
    base_keep.session = Some(key.clone());
    tier.insert_record(base_keep);
    let mut other_delta_meta = fake_meta(vec![20, 21, 22, 23], StateArm::Dense, false);
    other_delta_meta.stored_pages = 2;
    let mut other_delta = fake_record([7; 32], other_delta_meta, 2);
    other_delta.pages_kind = RecordPages::Delta {
        base_origin: [6; 32],
        base_span: 8,
        base_pages: 2,
    };
    other_delta.session = Some(other);
    tier.insert_record(other_delta);
    assert_eq!(tier.records.len(), 7);

    let (purged_entries, purged_pages) = tier.purge_session(&key);
    assert_eq!(purged_entries, 3, "private full + delta + matching base");
    assert!(purged_pages > 0);
    let mut remaining = origins(&tier);
    remaining.sort_unstable();
    assert_eq!(
        remaining,
        vec![[2; 32], [3; 32], [6; 32], [7; 32]],
        "shared head, sibling records and the base used by the sibling delta survive"
    );
    assert_eq!(tier.purge_session(&key).0, 0, "session purge is idempotent");
}

#[test]
fn purge_session_with_pins_keeps_pinned_delta_and_its_base() {
    use crate::serve::cache::EvictionContext;
    use crate::serve::continuations::AnchorPinKey;
    use std::collections::HashSet;

    let key: SessionKey = (None, Arc::<str>::from("cell/pinned-delta/run-0"));
    let mut tier = HostTier::with_bound(64 << 20);
    let mut base = fake_record(
        [0x61; 32],
        fake_meta((0..256).collect(), StateArm::Dense, false),
        2,
    );
    base.meta.stored_pages = 2;
    base.session = Some(key.clone());
    assert!(tier.insert_record(base));

    let pinned_tokens: Vec<u32> = (0..512).collect();
    let mut delta_meta = fake_meta(pinned_tokens.clone(), StateArm::Dense, false);
    delta_meta.stored_pages = 4;
    let chain = Arc::new(crate::session_cache::BlockChain::new(
        128,
        delta_meta.key.domain_digest(),
        &pinned_tokens,
    ));
    let pin_key = (
        chain.domain(),
        *chain.hashes().last().expect("pinned chain tip"),
    );
    delta_meta.chain = Some(chain);
    let mut delta = fake_record([0x62; 32], delta_meta, 2);
    delta.pages_kind = RecordPages::Delta {
        base_origin: [0x61; 32],
        base_span: 256,
        base_pages: 2,
    };
    delta.session = Some(key.clone());
    tier.insert_record(delta);

    let mut sibling = fake_record(
        [0x63; 32],
        fake_meta(vec![8, 9, 10], StateArm::Dense, false),
        2,
    );
    sibling.session = Some(key.clone());
    tier.insert_record(sibling);

    let mut pins: HashSet<AnchorPinKey> = HashSet::new();
    pins.insert(pin_key);
    let ctx = EvictionContext::default().with_pinned_anchors(Some(&pins));
    let (entries, _) = tier.purge_session_with_ctx(&key, &ctx);
    assert_eq!(entries, 1, "only the unpinned sibling is reclaimed");
    let mut remaining = origins(&tier);
    remaining.sort_unstable();
    assert_eq!(remaining, vec![[0x61; 32], [0x62; 32]]);

    let (entries, _) = tier.purge_session(&key);
    assert_eq!(
        entries, 2,
        "after unpin the delta and its preserved base are reclaimed"
    );
    assert!(tier.records.is_empty());
}

#[test]
fn prepark_room_charges_session_key_bytes_without_and_with_reusable_spare() {
    let key: SessionKey = (None, Arc::<str>::from("cell/prepark/run-0"));
    let session = Some(key);
    let extra = session_key_bytes(&session);
    assert!(extra > 0);
    let payload = 2048u64;
    let meta = 128u64;
    let base = payload + meta;

    // Without the session charge the exact payload + metadata fits a
    // `bound / 4` prepark cap of exactly `base`; with the session charge it
    // must be refused instead of installing an over-cap active pre-park.
    let mut tight = HostTier::with_bound(base * 4);
    assert!(tight.ensure_prepark_room(payload, meta).is_some());
    assert!(tight
        .ensure_prepark_room(payload, meta.saturating_add(extra))
        .is_none());

    // A reusable spare is accepted only when its capacity plus the combined
    // metadata and session charge fits the cap and the tier bound.
    let mut spare_tier = HostTier::with_bound(base.saturating_add(extra).saturating_mul(4));
    spare_tier.spares.push(vec![0u8; payload as usize]);
    spare_tier.spares_bytes = payload;
    let spare = spare_tier
        .ensure_prepark_room(payload, meta.saturating_add(extra))
        .and_then(|buffer| buffer);
    assert!(spare.is_some(), "reusable spare fits with session charge");
    assert_eq!(spare.unwrap().capacity(), payload as usize);
}

#[test]
fn purge_session_reclaims_preparked_base_after_cross_store_delta() {
    let key: SessionKey = (None, Arc::<str>::from("cell/preparked/run-0"));
    let mut tier = HostTier::with_bound(64 << 20);
    let mut base = fake_record(
        [0x31; 32],
        fake_meta(vec![1, 2, 3, 4], StateArm::Dense, false),
        2,
    );
    base.session = Some(key.clone());
    tier.push_preparked_with_slot(11, 1, base);
    let mut delta_meta = fake_meta(vec![1, 2, 3, 4, 5, 6, 7, 8], StateArm::Dense, false);
    delta_meta.stored_pages = 2;
    let mut delta = fake_record([0x32; 32], delta_meta, 2);
    delta.pages_kind = RecordPages::Delta {
        base_origin: [0x31; 32],
        base_span: 8,
        base_pages: 2,
    };
    delta.session = Some(key.clone());
    tier.insert_record(delta);
    assert_eq!(tier.preparked.len(), 1);
    assert_eq!(tier.records.len(), 1);

    let (entries, pages) = tier.purge_session(&key);
    assert_eq!(entries, 2, "preparked full base plus committed delta");
    assert!(pages > 0);
    assert!(tier.preparked.is_empty());
    assert!(tier.records.is_empty());
    assert_eq!(tier.purge_session(&key), (0, 0));
}

#[test]
fn host_restore_reattaches_parked_session_ownership_for_delete() {
    use crate::serve::tests::{cached_for, replay_serving, test_boot};

    let boot = test_boot(0x11, 16);
    let tokens = (0..48).collect::<Vec<_>>();
    let source = cached_for(&boot, &tokens, 7, 10, 3);
    let origin = [0x42; 32];
    let meta = stripped_meta(&source, origin);
    let key: SessionKey = (None, Arc::<str>::from("cell/restored/run-0"));
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.kv_pool = Some(ember_core::PagePool::new(32));
    serving.host_tier = HostTier::with_bound(1 << 20);
    let image = HostImage::test_payload(vec![1; 4], vec![1], 16, 1).unwrap();
    let id = serving
        .host_tier
        .test_insert_session(origin, meta, image, Some(key));
    let pending = serving.test_build_pending_host_restore(id, -1, 5, true);
    // This synchronous ticket has already left the pending queue.
    let charged = serving.host_tier.inflight_bytes;
    assert!(charged > 0);
    assert_eq!(
        serving
            .release_session_prefix("cell/restored/run-0", None)
            .released_entries,
        0
    );
    assert_eq!(serving.host_tier.inflight_bytes, charged);
    assert!(serving.publish_fenced_host_restore(pending));
    assert!(
        serving.cached.iter().any(|entry| entry.slot == 5),
        "host restore published the resident entry"
    );
    assert_eq!(
        serving.session_owners.tracked_sessions(),
        1,
        "restore re-attached the parked session identity"
    );

    assert!(
        serving.host_tier.records.is_empty(),
        "ordinary local commit_restore drops the host copy instead of retaining a duplicate"
    );

    let outcome = serving.release_session_prefix("cell/restored/run-0", None);
    assert_eq!(
        outcome.released_entries, 1,
        "DELETE reclaimed the restored resident checkpoint (host copy already dropped on commit)"
    );
    assert!(
        serving.cached.is_empty(),
        "DELETE reclaimed the restored resident checkpoint"
    );
    assert!(
        serving.host_tier.records.is_empty(),
        "host tier stays empty after DELETE"
    );
    assert_eq!(
        serving.session_owners.seqs_for("cell/restored/run-0", None),
        None
    );
}

#[test]
fn delete_preserves_late_continuation_pin_in_both_tiers_until_unpinned() {
    use crate::serve::tests::{
        declare_restore_graph, pooled_hit_serving, run_handle_request_raw, store_pooled_entry,
    };

    let mut serving = pooled_hit_serving(16, 16);
    declare_restore_graph(&mut serving);
    serving.host_tier = HostTier::with_bound(1 << 20);
    let session = "cell/late-pin";
    let tokens: Vec<u32> = (100..164).collect();
    for (slot, ids) in [(1, tokens.clone()), (2, (500..564).collect())] {
        drop(store_pooled_entry(
            &mut serving,
            ids,
            slot,
            64,
            8,
            StateArm::Dense,
        ));
        serving.note_session_slot(Some(session), None, slot);
        let origin = [slot as u8; 32];
        let entry = serving.cached.iter().find(|e| e.slot == slot).unwrap();
        assert!(!entry.is_shared_or_forked());
        let meta = stripped_meta(entry, origin);
        let image = HostImage::test_payload(vec![1; 5], vec![1], 16, 1).unwrap();
        serving.host_tier.test_insert_session(
            origin,
            meta,
            image,
            Some((None, Arc::from(session))),
        );
    }
    let created = run_handle_request_raw(
        &mut serving,
        "POST",
        "/v1/continuations",
        serde_json::to_vec(&serde_json::json!({
            "name": "late-pin", "pinned": true, "pin_token_ids": tokens,
            "messages": [{"role": "user", "content": "anchor"}],
        }))
        .unwrap(),
        "",
    );
    assert!(created.starts_with("HTTP/1.1 201 Created"), "{created}");

    let first = serving.release_session_prefix(session, None);
    assert_eq!(first.released_entries, 2);
    assert_eq!(serving.cached.len(), 1);
    assert_eq!(serving.cached[0].slot, 1);
    assert_eq!(origins(&serving.host_tier), vec![[1; 32]]);
    assert_eq!(serving.kv_pool.as_ref().unwrap().free_pages(), 252);

    let deleted = run_handle_request_raw(
        &mut serving,
        "DELETE",
        "/v1/continuations/late-pin",
        Vec::new(),
        "",
    );
    assert!(deleted.starts_with("HTTP/1.1 200 OK"), "{deleted}");
    let second = serving.release_session_prefix(session, None);
    assert_eq!(second.released_entries, 2);
    assert!(serving.cached.is_empty());
    assert!(serving.host_tier.records.is_empty());
    assert_eq!(serving.kv_pool.as_ref().unwrap().free_pages(), 256);
}

fn resident_base_with_parked_delta(session: &str) -> (Serving, Vec<u32>) {
    use crate::serve::tests::{declare_restore_graph, pooled_hit_serving, store_pooled_entry};
    let mut serving = pooled_hit_serving(16, 16);
    declare_restore_graph(&mut serving);
    serving.host_tier = HostTier::with_bound(1 << 20);
    let tokens: Vec<u32> = (100..196).collect();
    drop(store_pooled_entry(
        &mut serving,
        tokens[..64].to_vec(),
        1,
        64,
        8,
        StateArm::Dense,
    ));
    serving.note_session_slot(Some(session), None, 1);
    let mut meta = stripped_meta(&serving.cached[0], [2; 32]);
    let mut link = meta.link.unwrap();
    link.reused = true;
    serving.cached[0].link = Some(link);
    meta.key = serving
        .prefix_boot
        .as_ref()
        .unwrap()
        .key(tokens.clone(), meta.key.prefix.render);
    meta.chain = Some(Arc::new(crate::session_cache::BlockChain::new(
        16,
        meta.key.domain_digest(),
        &tokens,
    )));
    meta.stored_pages = 6;
    meta.page_count = 6;
    let delta = HostRecord {
        id: 0,
        origin: [2; 32],
        meta,
        image: Arc::new(HostImage::test_payload(vec![1; 3], vec![1], 16, 1).unwrap()),
        pages_kind: RecordPages::Delta {
            base_origin: [1; 32],
            base_span: 64,
            base_pages: 4,
        },
        session: Some((None, Arc::from(session))),
        backing_key: None,
        peer_sourced: false,
    };
    assert!(serving.record_restorable_now(&delta));
    assert!(serving.host_tier.insert_record(delta));
    (serving, tokens)
}

#[test]
fn cancelled_delta_drops_only_its_host_dependency_before_the_fence() {
    let session = "cell/cancel-delta";
    for sibling in [false, true] {
        let (mut serving, mut tokens) = resident_base_with_parked_delta(session);
        let id = serving.host_tier.records.iter().next().unwrap().id;
        let pending = serving.test_build_pending_host_restore(id, -1, 5, true);
        let base = stripped_meta(&serving.cached[0], [1; 32]);
        let image = HostImage::test_payload(vec![1; 5], vec![1], 16, 1).unwrap();
        assert_ne!(
            serving.host_tier.test_insert_session(
                [1; 32],
                base,
                image,
                Some((None, Arc::from(session))),
            ),
            0
        );
        if sibling {
            let mut meta = stripped_meta(&pending.record.meta, [3; 32]);
            tokens[95] += 1;
            meta.key = serving
                .prefix_boot
                .as_ref()
                .unwrap()
                .key(tokens.clone(), meta.key.prefix.render);
            meta.chain = Some(Arc::new(crate::session_cache::BlockChain::new(
                16,
                meta.key.domain_digest(),
                &tokens,
            )));
            assert!(serving.host_tier.insert_record(HostRecord {
                id: 0,
                origin: [3; 32],
                meta,
                image: Arc::clone(&pending.record.image),
                pages_kind: pending.record.pages_kind,
                session: Some((None, Arc::from("cell/sibling"))),
                backing_key: None,
                peer_sourced: false,
            }));
        }
        serving
            .host_tier
            .push_pending_ticket(PendingTicket::Active(Box::new(pending)));
        let first = serving.release_session_prefix(session, None);
        assert_eq!(first.released_entries, if sibling { 1 } else { 2 });
        assert_eq!(
            serving
                .release_session_prefix(session, None)
                .released_entries,
            0
        );
        assert_eq!(serving.host_tier.has_parked_full_origin([1; 32]), sibling);
        assert!(serving.cached[0].in_use);
        assert_eq!(serving.kv_pool.as_ref().unwrap().free_pages(), 250);
        assert!(!serving.host_restore_finish_for(-1));
        assert!(!serving.cached[0].in_use);
        assert_eq!(serving.kv_pool.as_ref().unwrap().free_pages(), 252);
        assert_eq!(serving.host_tier.has_delta_referencing([1; 32]), sibling);
        assert_eq!(serving.host_tier.has_parked_full_origin([1; 32]), sibling);
    }
}

#[test]
fn pinned_parked_delta_keeps_its_only_resident_base_until_unpin() {
    use crate::serve::tests::run_handle_request_raw;

    let session = "cell/resident-base";
    let (mut serving, tokens) = resident_base_with_parked_delta(session);
    let created = run_handle_request_raw(
        &mut serving,
        "POST",
        "/v1/continuations",
        serde_json::to_vec(&serde_json::json!({
            "name": "delta-tip", "pinned": true, "pin_token_ids": tokens,
            "messages": [{"role": "user", "content": "anchor"}],
        }))
        .unwrap(),
        "",
    );
    assert!(created.starts_with("HTTP/1.1 201 Created"), "{created}");
    assert_eq!(
        serving
            .release_session_prefix(session, None)
            .released_entries,
        0
    );
    let survivor = serving.host_tier.records.iter().next().unwrap();
    assert!(serving.record_restorable_now(survivor));
    assert_eq!(serving.kv_pool.as_ref().unwrap().free_pages(), 252);
    let deleted = run_handle_request_raw(
        &mut serving,
        "DELETE",
        "/v1/continuations/delta-tip",
        Vec::new(),
        "",
    );
    assert!(deleted.starts_with("HTTP/1.1 200 OK"), "{deleted}");
    assert_eq!(
        serving
            .release_session_prefix(session, None)
            .released_entries,
        2
    );
    assert!(serving.host_tier.records.is_empty());
    assert_eq!(serving.kv_pool.as_ref().unwrap().free_pages(), 256);
}

#[test]
fn delete_cancels_matching_inflight_host_restore_without_resurrection() {
    use crate::serve::tests::{cached_for, replay_serving, test_boot};

    let boot = test_boot(0x11, 16);
    let tokens = (0..48).collect::<Vec<_>>();
    let source = cached_for(&boot, &tokens, 7, 10, 3);
    let origin = [0x43; 32];
    let meta = stripped_meta(&source, origin);
    let key: SessionKey = (None, Arc::<str>::from("cell/inflight/run-0"));
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.kv_pool = Some(ember_core::PagePool::new(32));
    serving.host_tier = HostTier::with_bound(1 << 20);
    let image = HostImage::test_payload(vec![1; 4], vec![1], 16, 1).unwrap();
    let id = serving
        .host_tier
        .test_insert_session(origin, meta, image, Some(key));
    let pending = serving.test_build_pending_host_restore(id, -1, 5, true);
    serving
        .host_tier
        .push_pending_ticket(PendingTicket::Active(Box::new(pending)));
    assert!(serving.host_tier.has_pending());

    let charged = serving.host_tier.inflight_bytes;
    let outcome = serving.release_session_prefix("cell/inflight/run-0", None);
    assert_eq!(outcome.freed_pages, 0);
    assert_eq!(serving.host_tier.inflight_bytes, charged);
    assert_eq!(
        serving
            .release_session_prefix("cell/inflight/run-0", None)
            .released_entries,
        0
    );
    assert_eq!(
        outcome.released_entries, 1,
        "DELETE accounts the cancelled in-flight restore once"
    );
    assert_eq!(
        serving.host_tier.pending.len(),
        1,
        "active paced DMA stays live and is marked cancelled, not torn down"
    );
    assert!(matches!(
        &serving.host_tier.pending[0],
        PendingTicket::Active(pending) if pending.cancelled
    ));
    assert!(
        serving.cached.is_empty(),
        "the pending restore never publishes a resident checkpoint"
    );
    // The next legal fenced boundary discards the canceled ticket without
    // resurrecting the session.
    assert!(!serving.host_restore_finish_for(-1));
    assert_eq!(serving.metrics.session_delete_pages_freed, 3);
    assert!(serving.host_tier.pending.is_empty());
    assert!(serving.host_tier.records.is_empty());
    assert_eq!(serving.host_tier.inflight_bytes, 0);
    assert!(serving.reserved_snapshots.is_empty());
    assert!(
        serving.cached.is_empty(),
        "discarding the cancelled ticket never publishes into cached"
    );
    assert_eq!(
        serving.session_owners.seqs_for("cell/inflight/run-0", None),
        None
    );
}

#[test]
fn delete_rolls_back_queued_host_restore_and_purges_its_record() {
    use crate::serve::tests::{cached_for, replay_serving, test_boot};

    let boot = test_boot(0x11, 16);
    let tokens = (0..48).collect::<Vec<_>>();
    let source = cached_for(&boot, &tokens, 7, 10, 3);
    let origin = [0x44; 32];
    let meta = stripped_meta(&source, origin);
    let key: SessionKey = (None, Arc::<str>::from("cell/queued/run-0"));
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.host_tier = HostTier::with_bound(1 << 20);
    let image = HostImage::test_payload(vec![1; 4], vec![1], 16, 1).unwrap();
    let id = serving
        .host_tier
        .test_insert_session(origin, meta, image, Some(key));
    serving.test_seed_queued_host_restore(id, -1);
    assert!(matches!(
        serving.host_tier.pending.front(),
        Some(PendingTicket::Queued(_))
    ));

    let outcome = serving.release_session_prefix("cell/queued/run-0", None);
    assert_eq!(
        outcome.released_entries, 1,
        "queued restore rolls back and is purged in the same DELETE"
    );
    assert!(serving.host_tier.pending.is_empty());
    assert!(serving.host_tier.records.is_empty());
    assert_eq!(serving.host_tier.inflight_bytes, 0);
    assert!(serving.cached.is_empty());
    assert_eq!(
        serving.session_owners.seqs_for("cell/queued/run-0", None),
        None
    );
}

#[test]
fn delete_reclaims_a_session_whose_checkpoints_are_only_parked_in_host_tier() {
    use crate::serve::tests::replay_serving;

    let key: SessionKey = (None, Arc::<str>::from("cell/parked/run-0"));
    let other: SessionKey = (None, Arc::<str>::from("cell/parked/run-1"));
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.host_tier = HostTier::with_bound(1 << 20);
    let image_a = HostImage::test_payload(vec![0x5a; 5], vec![1], 16, 1).unwrap();
    let image_b = HostImage::test_payload(vec![0x5b; 5], vec![1], 16, 1).unwrap();
    let _ = serving.host_tier.test_insert_session(
        [0x11; 32],
        fake_meta(vec![1, 2, 3], StateArm::Dense, false),
        image_a,
        Some(key),
    );
    let _ = serving.host_tier.test_insert_session(
        [0x22; 32],
        fake_meta(vec![4, 5, 6], StateArm::Dense, false),
        image_b,
        Some(other),
    );
    assert_eq!(serving.host_tier.records.len(), 2);

    let outcome = serving.release_session_prefix("cell/parked/run-0", None);
    assert_eq!(outcome.released_entries, 1);
    assert!(outcome.freed_pages > 0);
    assert_eq!(
        origins(&serving.host_tier),
        vec![[0x22; 32]],
        "only the deleted session's parked record is reclaimed"
    );
    assert_eq!(
        serving
            .release_session_prefix("cell/parked/run-0", None)
            .released_entries,
        0,
        "a repeated DELETE reports 404"
    );
    assert_eq!(
        serving
            .release_session_prefix("cell/parked/run-1", None)
            .released_entries,
        1
    );
    assert!(serving.host_tier.records.is_empty());
}
