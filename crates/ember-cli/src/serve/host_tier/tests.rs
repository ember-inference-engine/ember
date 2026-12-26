use super::*;
use crate::prefix_cache::{PrefixIdentity, RenderIdentity};

mod sync_park_gate_tests;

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
fn fenced_publication_reuses_the_parked_chain_or_builds_a_missing_one() {
    use crate::serve::tests::{cached_for, replay_serving, test_boot};

    let boot = test_boot(0x11, 16);
    let tokens = (0..48).collect::<Vec<_>>();
    for has_chain in [true, false] {
        let source = cached_for(&boot, &tokens, 7, 10, 3);
        let chain = source.chain.as_ref().unwrap();
        let origin = [0x42; 32];
        let mut meta = stripped_meta(&source, origin);
        if !has_chain {
            meta.chain = None;
        }
        let mut serving = replay_serving(false, &[], false);
        serving.page_tokens = 16;
        serving.kv_pool = Some(ember_core::PagePool::new(32));
        serving.host_tier = HostTier::with_bound(1 << 20);
        let image = HostImage::test_payload(vec![1; 4], vec![1], 16, 1).unwrap();
        let id = serving.host_tier.test_insert(origin, meta, image);
        let pending = serving.test_build_pending_host_restore(id, -1, 5, true);
        assert!(serving.publish_fenced_host_restore(pending));
        let entry = serving.cached.iter().find(|entry| entry.slot == 5).unwrap();
        assert_eq!(entry.host_origin, Some(origin));
        assert_eq!(entry.key.prefix.tokens, tokens);
        let published = entry.chain.as_ref().unwrap();
        assert_eq!(published, chain);
        assert_eq!(std::sync::Arc::ptr_eq(published, chain), has_chain);
    }
}

#[test]
fn the_origin_names_the_writer_tokens_arm_and_layout_but_no_device_id() {
    let domain = [7u8; 32];
    let tokens = vec![1, 2, 3, 128];
    let widths = vec![100u64, 200];
    let base = |writer, tokens: &[u32], arm, reply, widths: &[u64], row| {
        host_origin(domain, tokens, writer, arm, reply, 128, widths, row)
    };
    let a = base((3, 9), &tokens, StateArm::Dense, false, &widths, 4096);
    assert_eq!(
        a,
        base((3, 9), &tokens, StateArm::Dense, false, &widths, 4096),
        "the same publication produces the same origin"
    );
    assert_ne!(
        a,
        base((4, 9), &tokens, StateArm::Dense, false, &widths, 4096)
    );
    assert_ne!(
        a,
        base((3, 10), &tokens, StateArm::Dense, false, &widths, 4096)
    );
    assert_ne!(
        a,
        base((3, 9), &tokens[..3], StateArm::Dense, false, &widths, 4096)
    );
    assert_ne!(
        a,
        base((3, 9), &tokens, StateArm::Speculative, false, &widths, 4096)
    );
    assert_ne!(
        a,
        base((3, 9), &tokens, StateArm::Dense, true, &widths, 4096)
    );
    assert_ne!(
        a,
        base((3, 9), &tokens, StateArm::Dense, false, &[100, 201], 4096)
    );
    assert_ne!(
        a,
        base((3, 9), &tokens, StateArm::Dense, false, &widths, 8192)
    );
}

#[test]
fn the_world_stamp_omits_rank_weights_but_the_local_key_keeps_them() {
    fn boot(weights: u8) -> PrefixBoot {
        PrefixBoot {
            content_id: Some(ContentDigest::new([0x11; 32])),
            content_origin: Some(ContentOrigin::Declared),
            weights: Some(ContentDigest::new([weights; 32])),
            tokenizer: Some(ContentDigest::new([0x33; 32])),
            namespace: "test-namespace".to_string(),
            mode: crate::prefix_cache::ContinuationMode::Ordinary,
            context: ContextGeometry {
                context_tokens: 4096,
                page_tokens: 16,
            },
            adapter: AdapterIdentity::Base,
            engram: EngramIdentity::Legacy,
            capacity_pages: Some(64),
            page_bytes: 65_536,
        }
    }
    let local_boot = boot(0x22);
    let other_rank = boot(0x44);
    let render = RenderIdentity {
        style: 0,
        thinking: false,
    };
    let tokens = vec![1, 2, 3];
    let local = local_boot.key(tokens.clone(), render).domain_digest();
    let peer = other_rank.key(tokens.clone(), render).domain_digest();
    assert_ne!(local, peer, "the resident key names this rank's weights");
    assert_eq!(
        local_boot.world_domain_digest(render),
        other_rank.world_domain_digest(render),
        "the host stamp must be rank-neutral"
    );
    let stamp = host_origin(
        local_boot.world_domain_digest(render),
        &tokens,
        (1, 1),
        StateArm::Dense,
        false,
        16,
        &[64],
        128,
    );
    assert_eq!(
        stamp,
        host_origin(
            other_rank.world_domain_digest(render),
            &tokens,
            (1, 1),
            StateArm::Dense,
            false,
            16,
            &[64],
            128,
        ),
        "two ranks of one world agree on the parked image's origin"
    );
}

#[test]
fn the_budget_drops_the_oldest_image_first() {
    let first = fake_record(
        [0u8; 32],
        fake_meta(Vec::new(), StateArm::Dense, false),
        3_000,
    );
    let per = first.bytes();
    let bound = per * 2 + per / 2;
    let capacity = (bound / per) as usize;
    assert!(capacity >= 2);
    let mut tier = HostTier::with_bound(bound);
    for step in 0..(capacity as u8 + 2) {
        tier.insert_record(fake_record(
            [step; 32],
            fake_meta(Vec::new(), StateArm::Dense, false),
            3_000,
        ));
        assert!(
            tier.charged_bytes() <= bound,
            "step {step} holds {} B against a {bound} B bound",
            tier.charged_bytes()
        );
    }
    assert_eq!(tier.records.len(), capacity, "newest images survive");
    assert_eq!(origins(&tier)[0], [(capacity as u8 + 1); 32]);
    assert!(
        !origins(&tier).contains(&[0u8; 32]),
        "the first image is the one the newest record evicted"
    );
}

#[test]
fn an_oversize_image_evicts_nothing() {
    let per = fake_record(
        [9u8; 32],
        fake_meta(Vec::new(), StateArm::Dense, false),
        100,
    )
    .bytes();
    let mut tier = HostTier::with_bound(per * 4);
    tier.insert_record(fake_record(
        [1; 32],
        fake_meta(Vec::new(), StateArm::Dense, false),
        100,
    ));
    let kept = tier.records.len();
    assert!(tier.ensure_room(per * 5, 0).is_none());
    assert_eq!(
        tier.records.len(),
        kept,
        "an impossible image evicts nothing"
    );
}

#[test]
fn an_inflight_restore_is_charged_and_rolls_back_by_age() {
    let per = fake_record(
        [0u8; 32],
        fake_meta(Vec::new(), StateArm::Dense, false),
        500,
    )
    .bytes();
    let mut tier = HostTier::with_bound(per * 4);
    for step in 0..2u8 {
        tier.insert_record(fake_record(
            [step; 32],
            fake_meta(Vec::new(), StateArm::Dense, false),
            500,
        ));
    }
    let charged_before = tier.charged_bytes();
    let record = tier.take_for_restore(1).expect("a record to restore");
    let record_id = record.id;
    assert!(tier.inflight_bytes > 0);
    assert_eq!(
        tier.charged_bytes(),
        charged_before,
        "the tentative image stays charged"
    );
    // A nested park inserts a newer record while the restore is in flight.
    tier.insert_record(fake_record(
        [7; 32],
        fake_meta(Vec::new(), StateArm::Dense, false),
        500,
    ));
    tier.rollback_restore(record);
    assert_eq!(tier.inflight_bytes, 0);
    let ids: Vec<u64> = tier.records.iter().map(|record| record.id).collect();
    let at = ids
        .iter()
        .position(|candidate| *candidate == record_id)
        .unwrap();
    assert!(
        ids[..at].iter().all(|newer| *newer > record_id),
        "the rolled-back record keeps its age behind nested inserts"
    );
}

/// A test image whose payload allocation holds `capacity` bytes, and the
/// allocation's address.
fn image_with_capacity(pages: usize, capacity: usize) -> (HostImage, *const u8) {
    let mut payload = Vec::with_capacity(capacity);
    payload.resize(pages + 1, 0x5a);
    let ptr = payload.as_ptr();
    let image =
        HostImage::test_payload(payload, vec![1], 1, 1).expect("a test image with valid geometry");
    (image, ptr)
}

fn spare_capacities(tier: &HostTier) -> Vec<usize> {
    let mut capacities: Vec<usize> = tier.spares.iter().map(Vec::capacity).collect();
    capacities.sort_unstable();
    capacities
}

#[test]
fn a_spare_is_the_smallest_within_a_quarter_of_the_need() {
    assert!(spare_fits(100, 100));
    assert!(spare_fits(125, 100));
    assert!(!spare_fits(126, 100), "more than a quarter of slack");
    assert!(!spare_fits(99, 100), "too small");

    let mut tier = HostTier::with_bound(64 << 20);
    for capacity in [200, 126, 120, 100] {
        tier.recycle_payload(Vec::with_capacity(capacity));
    }
    assert_eq!(tier.spares_bytes, 546);
    let first = tier.take_spare(100).expect("an exact spare");
    assert_eq!(first.capacity(), 100, "the smallest fitting spare first");
    let second = tier.take_spare(100).expect("a spare within the slack");
    assert_eq!(second.capacity(), 120);
    assert!(
        tier.take_spare(100).is_none(),
        "126 and 200 exceed a quarter of slack"
    );
    assert_eq!(spare_capacities(&tier), vec![126, 200]);
    assert_eq!(tier.spares_bytes, 326, "a taken spare is no longer charged");
}

#[test]
fn spares_are_bounded_by_count_bytes_and_the_tier_bound() {
    let mut tier = HostTier::with_bound(MAX_SPARE_BYTES * 4);
    for _ in 0..MAX_SPARE_BUFFERS + 2 {
        tier.recycle_payload(Vec::with_capacity(1024));
    }
    assert_eq!(tier.spares.len(), MAX_SPARE_BUFFERS);
    tier.release_staging(false);
    assert!(tier.spares.is_empty(), "teardown frees every spare");
    assert_eq!(tier.spares_bytes, 0);

    // A spare past MAX_SPARE_BYTES is freed.
    tier.spares_bytes = MAX_SPARE_BYTES;
    tier.recycle_payload(Vec::with_capacity(1));
    assert!(tier.spares.is_empty());
    tier.spares_bytes = 0;

    let mut small = HostTier::with_bound(1000);
    small.recycle_payload(Vec::with_capacity(1001));
    assert!(small.spares.is_empty(), "a spare never exceeds the bound");
    small.recycle_payload(Vec::with_capacity(1000));
    assert_eq!(small.charged_bytes(), 1000);
}

#[test]
fn records_are_charged_by_footprint_and_spares_are_charged() {
    let (image, _) = image_with_capacity(100, 4096);
    let record = HostRecord {
        id: 0,
        origin: [1; 32],
        meta: fake_meta(Vec::new(), StateArm::Dense, false),
        image: Arc::new(image),
        pages_kind: RecordPages::Full,
        backing_key: None,
        peer_sourced: false,
        session: None,
    };
    assert_eq!(record.image_bytes(), 101, "reports keep the packed length");
    assert_eq!(record.bytes(), 4096 + metadata_bytes(&record.meta));
    let mut tier = HostTier::with_bound(64 << 20);
    let record_bytes = record.bytes();
    tier.insert_record(record);
    tier.recycle_payload(Vec::with_capacity(777));
    assert_eq!(tier.charged_bytes(), record_bytes + 777);
}

#[test]
fn room_frees_spares_before_records() {
    let per = fake_record(
        [0u8; 32],
        fake_meta(Vec::new(), StateArm::Dense, false),
        1000,
    )
    .bytes();
    let meta = metadata_bytes(&fake_meta(Vec::new(), StateArm::Dense, false));
    let mut tier = HostTier::with_bound(per * 4);
    for step in 0..2u8 {
        tier.insert_record(fake_record(
            [step; 32],
            fake_meta(Vec::new(), StateArm::Dense, false),
            1000,
        ));
    }
    // Two spares too large for the coming image fill the bound.
    tier.recycle_payload(Vec::with_capacity(per as usize));
    tier.recycle_payload(Vec::with_capacity(per as usize - 1));
    assert_eq!(tier.spares.len(), 2);
    let buffer = tier
        .ensure_room(500, meta)
        .expect("room by freeing a spare");
    assert!(buffer.is_none(), "no spare fits a 500 B image");
    assert_eq!(tier.records.len(), 2, "no record was evicted");
    assert_eq!(
        spare_capacities(&tier),
        vec![per as usize - 1],
        "the largest spare is freed first, and only as much as needed"
    );
    assert!(tier.charged_bytes() + 500 + meta <= per * 4);
}

#[test]
fn room_takes_a_fitting_spare_or_an_evicted_payload() {
    let meta = metadata_bytes(&fake_meta(Vec::new(), StateArm::Dense, false));
    let mut tier = HostTier::with_bound(64 << 20);
    let spare: Vec<u8> = Vec::with_capacity(1100);
    let spare_ptr = spare.as_ptr();
    tier.recycle_payload(spare);
    let buffer = tier
        .ensure_room(1000, meta)
        .expect("room")
        .expect("the fitting spare");
    assert_eq!(buffer.as_ptr(), spare_ptr);
    assert_eq!(tier.spares_bytes, 0);

    // A full tier: the evicted oldest record's payload carries the park.
    let (oldest, oldest_ptr) = image_with_capacity(1000, 1001);
    let per = HostRecord {
        id: 0,
        origin: [0; 32],
        meta: fake_meta(Vec::new(), StateArm::Dense, false),
        image: Arc::new(test_image(1000)),
        pages_kind: RecordPages::Full,
        backing_key: None,
        peer_sourced: false,
        session: None,
    }
    .bytes();
    let mut tier = HostTier::with_bound(per * 2);
    tier.insert_record(HostRecord {
        id: 0,
        origin: [1; 32],
        meta: fake_meta(Vec::new(), StateArm::Dense, false),
        image: Arc::new(oldest),
        pages_kind: RecordPages::Full,
        backing_key: None,
        peer_sourced: false,
        session: None,
    });
    tier.insert_record(fake_record(
        [2; 32],
        fake_meta(Vec::new(), StateArm::Dense, false),
        1000,
    ));
    assert_eq!(tier.records.len(), 2);
    let buffer = tier
        .ensure_room(1001, meta)
        .expect("room by evicting the oldest")
        .expect("the evicted payload");
    assert_eq!(buffer.as_ptr(), oldest_ptr, "the oldest payload is reused");
    assert_eq!(origins(&tier), vec![[2; 32]]);
    assert_eq!(tier.dropped, 1);
    assert!(tier.charged_bytes() + buffer.capacity() as u64 + meta <= per * 2);
}

#[test]
fn commit_restore_drops_local_clean_copy_and_preserves_peer_adoption_and_replace_spares() {
    let mut tier = HostTier::with_bound(64 << 20);
    let (image, _ptr) = image_with_capacity(500, 501);
    let image_bytes = image.bytes() as u64;
    tier.insert_record(HostRecord {
        id: 0,
        origin: [1; 32],
        meta: fake_meta(vec![10, 20, 30], StateArm::Dense, false),
        image: Arc::new(image),
        pages_kind: RecordPages::Full,
        backing_key: None,
        peer_sourced: false,
        session: None,
    });
    let record = tier.take_for_restore(0).expect("a record to restore");
    let rec_bytes = record.bytes();
    // Seed a same-origin preparked duplicate before commit_restore so the test
    // also proves `commit_restore` drops any matching preparked copy straight
    // to the OS (never into `spares`, leaving `charged_bytes() == 0`).
    let (dup_pre_img, _) = image_with_capacity(500, 501);
    tier.push_preparked(PreparkedEntry {
        seq: 77,
        record: HostRecord {
            id: 0,
            origin: [1; 32],
            meta: fake_meta(vec![10, 20, 30], StateArm::Dense, false),
            image: Arc::new(dup_pre_img),
            pages_kind: RecordPages::Full,
            backing_key: None,
            peer_sourced: false,
            session: None,
        },
    });
    assert_eq!(tier.preparked.len(), 1);
    assert!(
        !tier.commit_restore(record),
        "ordinary local restore must not re-admit a second host copy"
    );
    assert_eq!(tier.inflight_bytes, 0);
    assert_eq!(tier.restored, 1);
    assert_eq!(tier.restored_bytes_total, image_bytes);
    assert!(
        tier.records.is_empty(),
        "ordinary local restore must drop the clean host copy instead of retaining a duplicate"
    );
    assert!(
        tier.preparked.is_empty() && tier.preparked_bytes == 0,
        "ordinary local restore must drop any same-origin preparked duplicate"
    );
    assert!(
        tier.spares.is_empty(),
        "ordinary local restore must drop both record and duplicate preparked payloads to the OS, not into spares"
    );
    assert_eq!(tier.charged_bytes(), 0);
    assert!(
        !tier.touch_origin([1; 32]),
        "dropped local copy must no longer be present in records"
    );

    // Under a tight bound, an ordinary local restore also drops straight to OS
    // without touching other parked records or retaining a spare; peer-sourced
    // owner-evicted adoption still uses `adopt_clean_record_if_room` and never
    // evicts another parked record (recycling its payload into spares).
    let mut tight = HostTier::with_bound(rec_bytes + 501);
    let (img_a, ptr_a) = image_with_capacity(500, 501);
    tight.insert_record(HostRecord {
        id: 0,
        origin: [11; 32],
        meta: fake_meta(vec![1, 2, 3], StateArm::Dense, false),
        image: Arc::new(img_a),
        pages_kind: RecordPages::Full,
        backing_key: None,
        peer_sourced: false,
        session: None,
    });
    let mut taken = tight.take_for_restore(0).expect("record a");
    let (img_b, _) = image_with_capacity(500, 501);
    tight.bound = Some(rec_bytes + 501);
    tight.inflight_bytes = 0;
    tight.insert_record(HostRecord {
        id: 0,
        origin: [12; 32],
        meta: fake_meta(vec![4, 5, 6], StateArm::Dense, false),
        image: Arc::new(img_b),
        pages_kind: RecordPages::Full,
        backing_key: None,
        peer_sourced: false,
        session: None,
    });
    // Mark `taken` as a peer-sourced record whose original owner evicted
    // mid-restore so the tight-bound peer-adoption fallback is exercised.
    taken.peer_sourced = true;
    tight.inflight_bytes = taken.bytes();
    assert!(!tight.commit_restore(taken));
    assert_eq!(tight.inflight_bytes, 0);
    assert_eq!(
        origins(&tight),
        vec![[12; 32]],
        "peer adoption commit never evicts another parked record"
    );
    assert_eq!(tight.spares.len(), 1);
    assert_eq!(tight.spares[0].as_ptr(), ptr_a);

    // Replacing the same origin keeps the replaced payload as a spare.
    let (image, replaced_ptr) = image_with_capacity(500, 501);
    tier.insert_record(HostRecord {
        id: 0,
        origin: [2; 32],
        meta: fake_meta(vec![100, 200], StateArm::Dense, false),
        image: Arc::new(image),
        pages_kind: RecordPages::Full,
        backing_key: None,
        peer_sourced: false,
        session: None,
    });
    tier.insert_record(fake_record(
        [2; 32],
        fake_meta(vec![100, 200], StateArm::Dense, false),
        500,
    ));
    assert_eq!(tier.records.len(), 1);
    assert!(tier
        .spares
        .iter()
        .any(|spare| spare.as_ptr() == replaced_ptr));

    // A validation drop removes the record and recycles its payload.
    while let Some(dropped) = tier.remove_record_at(0) {
        tier.recycle_record(dropped);
    }
    assert!(tier.records.is_empty());
    assert_eq!(tier.spares.len(), 2);
    assert_eq!(tier.charged_bytes(), tier.spares_bytes);
}

#[test]
fn clean_copy_dedupe_and_linear_ancestor_suppression_preserve_shared_heads() {
    let mut tier = HostTier::with_bound(64 << 20);
    // Linear conversation: C0 (span 2) -> C1 (span 4) -> C2 (span 6).
    let c0_meta = fake_meta(vec![1, 2], StateArm::Dense, false);
    let c1_meta = fake_meta(vec![1, 2, 3, 4], StateArm::Dense, false);
    let c2_meta = fake_meta(vec![1, 2, 3, 4, 5, 6], StateArm::Dense, false);
    let unrelated_meta = fake_meta(vec![9, 9], StateArm::Dense, false);
    let other_arm_meta = fake_meta(vec![1, 2, 3, 4], StateArm::Speculative, false);
    let reply_meta = fake_meta(vec![1, 2, 3, 4, 5, 6, 7], StateArm::Dense, true);

    // A reply leaf must not suppress an exact ancestor.
    tier.insert_record(fake_record([0xaa; 32], reply_meta, 50));
    assert!(!tier.has_parked_descendant(&c2_meta));

    // Park C1 first (e.g. from an earlier turn), then park C2: C2 prunes
    // non-forked linear ancestor C1 and recycles C1's payload into spares.
    let (c1_img, c1_ptr) = image_with_capacity(200, 201);
    tier.insert_record(HostRecord {
        id: 0,
        origin: [1; 32],
        meta: fake_meta(vec![1, 2, 3, 4], StateArm::Dense, false),
        image: Arc::new(c1_img),
        pages_kind: RecordPages::Full,
        backing_key: None,
        peer_sourced: false,
        session: None,
    });
    assert!(tier.has_parked_descendant(&c0_meta));
    assert!(!tier.has_parked_descendant(&unrelated_meta));
    let mut other_domain = fake_meta(vec![1, 2], StateArm::Dense, false);
    other_domain.key.prefix.render.thinking = true;
    assert!(!tier.has_parked_descendant(&other_domain));
    assert!(!tier.has_parked_descendant(&other_arm_meta));

    tier.insert_record(fake_record(
        [2; 32],
        fake_meta(vec![1, 2, 3, 4, 5, 6], StateArm::Dense, false),
        300,
    ));
    assert!(
        !origins(&tier).contains(&[1; 32]),
        "superseded non-forked linear ancestor C1 was pruned on C2 insert"
    );
    assert!(
        tier.spares.iter().any(|s| s.as_ptr() == c1_ptr),
        "pruned ancestor payload was recycled into spares"
    );
    assert!(tier.has_parked_descendant(&c1_meta));
    assert!(tier.has_parked_descendant(&c0_meta));

    // A shared/forked system-prompt head H (span 2) is NEVER pruned by a
    // descendant insert, and touch_origin promotes it to MRU.
    let mut head_meta = fake_meta(vec![1, 2], StateArm::Dense, false);
    head_meta.link.as_mut().unwrap().shared_or_forked = true;
    tier.insert_record(fake_record([3; 32], head_meta, 100));
    let c3_meta = fake_meta(vec![1, 2, 3, 4, 5, 6, 7, 8], StateArm::Dense, false);
    tier.insert_record(fake_record([4; 32], c3_meta, 400));
    assert!(
        origins(&tier).contains(&[3; 32]),
        "shared/forked head survives descendant insert"
    );
    assert!(
        !origins(&tier).contains(&[2; 32]),
        "unshared C2 was superseded by C3"
    );
    assert!(tier.touch_origin([3; 32]));
    assert_eq!(origins(&tier)[0], [3; 32], "touch_origin promotes to MRU");
}

#[test]
fn candidates_expose_both_arms_newest_first() {
    let mut tier = HostTier::with_bound(64 << 20);
    tier.insert_record(fake_record(
        [1; 32],
        fake_meta(vec![1], StateArm::Dense, false),
        1,
    ));
    tier.insert_record(fake_record(
        [2; 32],
        fake_meta(vec![2], StateArm::Speculative, false),
        1,
    ));
    let entries: Vec<(u64, &CachedPrefix)> = tier.candidates().collect();
    assert_eq!(
        entries.len(),
        2,
        "both state arms are byte-opaque candidates"
    );
    assert_eq!(entries[0].1.key.prefix.tokens, vec![2]);
}

#[test]
fn the_upload_quantum_is_a_bounded_fraction_of_the_pinned_window() {
    assert_eq!(upload_quantum_bytes(0), 1);
    assert_eq!(upload_quantum_bytes(8), 1);
    assert_eq!(upload_quantum_bytes(64 << 20), 8 << 20);
    assert_eq!(upload_quantum_bytes(256 << 20), MAX_UPLOAD_QUANTUM_BYTES);
    assert!(
        upload_quantum_bytes(256 << 20) <= MAX_UPLOAD_QUANTUM_BYTES,
        "a slice stays bounded even with the largest staging window"
    );
}

#[test]
fn shadow_upload_quantum_matches_one_staging_half_up_to_cap() {
    assert_eq!(shadow_upload_quantum_bytes(0), 1);
    assert_eq!(shadow_upload_quantum_bytes(8), 4);
    assert_eq!(shadow_upload_quantum_bytes(64 << 20), 32 << 20);
    assert_eq!(
        shadow_upload_quantum_bytes(256 << 20),
        MAX_SHADOW_UPLOAD_QUANTUM_BYTES
    );
    for pinned in [8usize, 64, 4 << 20, 64 << 20, 128 << 20, 256 << 20] {
        let shadow = shadow_upload_quantum_bytes(pinned);
        assert!(
            shadow <= pinned / 2,
            "shadow quantum {shadow} must stay inside one staging half ({}) to avoid blocking event_sync",
            pinned / 2
        );
        assert!(
            shadow >= upload_quantum_bytes(pinned),
            "shadow quantum {shadow} must be at least the synchronous quantum"
        );
    }
    // Post-sync remainder stays capped to the synchronous quantum so a
    // short final shadow tail never triggers an unpaced >8 MiB boundary stall.
    let sync_budget = upload_quantum_bytes(64 << 20);
    assert_eq!(sync_budget.saturating_sub(32 << 20), 0);
    assert_eq!(sync_budget.saturating_sub(17 << 20), 0);
    assert_eq!(sync_budget.saturating_sub(3 << 20), 5 << 20);
}

#[test]
fn paced_and_drain_slices_are_attributed_separately() {
    let mut timing = RestoreTiming::default();
    timing.note_slice(1024, 2, 30);
    timing.note_slice(2048, 3, 50);
    timing.note_slice(512, 1, 20);
    timing.note_drain(4096, 400);
    assert_eq!(timing.slices, 3, "only paced slices count");
    assert_eq!(timing.pieces, 6);
    assert_eq!(timing.scatter_us, 500, "all active copy time is reported");
    assert_eq!(timing.worst_slice_us, 50);
    assert_eq!(timing.worst_slice_bytes, 2048);
    assert_eq!(timing.drain_us, 400);
    assert_eq!(timing.drain_bytes, 4096);
    timing.note_wait(700);
    assert_eq!(timing.inter_round_us, 700);
}

#[test]
fn the_restore_line_names_every_stage_and_the_round_span() {
    let timing = RestoreTiming {
        lookup_us: 11,
        lease_us: 22,
        evict_us: 21,
        prepare_fence_us: 33,
        plan_us: 34,
        scatter_us: 44,
        inter_round_us: 55,
        publish_us: 66,
        slices: 7,
        pieces: 8,
        peer_rounds: 9,
        worst_slice_us: 101,
        worst_slice_bytes: 202,
        drain_us: 303,
        drain_bytes: 404,
        total_us: 505,
        busy: true,
        ..RestoreTiming::default()
    };
    let line = restore_stage_fields(&timing, 70, 90, 1234, 1234);
    for field in [
        "lookup_us=11",
        "lease_us=22",
        "prepare_fence_us=33",
        "scatter_us=44",
        "inter_round_us=55",
        "publish_us=66",
        "slices=7",
        "pieces=8",
        "peer_rounds=9",
        "worst_slice_us=101",
        "worst_slice_bytes=202",
        "drain_us=303",
        "drain_bytes=404",
        "total_us=505",
        "round=90",
        "first_round=70",
        "uploaded=1234",
        "total=1234",
        "done=1",
    ] {
        assert!(line.contains(field), "the receipt lost {field}: {line}");
    }
    // The new parts come just before the terminator `tools/host-paths`
    // requires, so every older field keeps its place.
    assert!(
        line.ends_with(" total=1234 evict_us=21 plan_us=34 busy=1 done=1"),
        "{line}"
    );
    let idle = restore_stage_fields(&RestoreTiming::default(), 0, 0, 0, 0);
    assert!(
        idle.ends_with(" evict_us=0 plan_us=0 busy=0 done=1"),
        "{idle}"
    );
    // Every field is one `key=value` token.
    assert!(line.split(' ').all(|field| field
        .split_once('=')
        .is_some_and(|(key, value)| !key.is_empty() && !value.is_empty())));
}

#[test]
fn a_parked_image_needs_a_restorable_writer_and_row() {
    let mut entry = fake_meta(vec![1; 256], StateArm::Dense, false);
    entry.stored_pages = 2;
    entry.page_count = 2;
    entry.link = Some(ChainLink {
        parent: Some(9),
        reply: false,
        stored_alloc: 0,
        stored_turns: 0,
        had_child: false,
        shared_or_forked: false,
        reused: false,
    });
    assert!(park_eligible(&entry, false, true, false));
    assert!(
        park_eligible(&entry, true, true, false),
        "the arm is admission's decision, not the park's"
    );

    let mut no_writer = fake_meta(vec![1; 256], StateArm::Dense, false);
    no_writer.stored_pages = 2;
    no_writer.writer = None;
    assert!(!park_eligible(&no_writer, false, true, false));

    let mut pinned = fake_meta(vec![1; 256], StateArm::Dense, false);
    pinned.stored_pages = 2;
    pinned.in_use = true;
    assert!(!park_eligible(&pinned, false, true, false));

    let mut no_row = fake_meta(vec![1; 256], StateArm::Dense, false);
    no_row.stored_pages = 2;
    assert!(!park_eligible(&no_row, false, false, false));
}

#[test]
fn fast_host_origin_and_hex_match_reference() {
    let domain = [0x5au8; 32];
    let tokens: Vec<u32> = (0..4096u32).map(|i| i.wrapping_mul(2654435761)).collect();
    let widths = [65_536u64, 32_768u64];
    let fast = host_origin(
        domain,
        &tokens,
        (3, 19),
        StateArm::Speculative,
        true,
        128,
        &widths,
        8192,
    );
    // Byte-for-byte reference using per-token `to_le_bytes()` updates.
    let mut ref_hasher = Sha256::new();
    ref_hasher.update(b"ember-host-image-origin-v1");
    ref_hasher.update(domain);
    ref_hasher.update((tokens.len() as u64).to_le_bytes());
    for token in &tokens {
        ref_hasher.update(token.to_le_bytes());
    }
    ref_hasher.update(3i64.to_le_bytes());
    ref_hasher.update(19i64.to_le_bytes());
    ref_hasher.update([1u8]);
    ref_hasher.update([1u8]);
    ref_hasher.update(128u64.to_le_bytes());
    ref_hasher.update(2u64.to_le_bytes());
    for width in &widths {
        ref_hasher.update(width.to_le_bytes());
    }
    ref_hasher.update(8192u64.to_le_bytes());
    let mut expected = [0u8; 32];
    expected.copy_from_slice(&ref_hasher.finalize());
    assert_eq!(fast, expected);

    let mut expected_hex = String::with_capacity(64);
    for byte in fast {
        expected_hex.push_str(&format!("{byte:02x}"));
    }
    assert_eq!(origin_hex(fast), expected_hex);
}

#[test]
fn shadow_round_handshake_skips_spent_budget_and_feeds_short_tail_remainder() {
    let mut tier = HostTier::new(true);
    // No shadow recorded -> None.
    assert_eq!(tier.shadow_round.take(), None);

    // Phase 0 spent full quantum on round 7 -> Phase 1 (`1 > 0`) still allowed,
    // while duplicate Phase 0 is deduplicated.
    tier.shadow_round = Some((7, 0, 0));
    let phase0 = 0u8;
    let phase1 = 1u8;
    assert!(tier
        .shadow_round
        .is_some_and(|(r, p, _)| r == 7 && p >= phase0));
    assert!(!tier
        .shadow_round
        .is_some_and(|(r, p, _)| r == 7 && p >= phase1));
    let rem = tier
        .shadow_round
        .take()
        .and_then(|(done, _, rem)| (done == 7).then_some(rem));
    assert_eq!(rem, Some(0));
    assert!(tier.shadow_round.is_none());

    // Short final tail left 4 MiB on round 8 -> feeds exact remainder.
    tier.shadow_round = Some((8, 0, 4 << 20));
    let rem = tier
        .shadow_round
        .take()
        .and_then(|(done, _, rem)| (done == 8).then_some(rem));
    assert_eq!(rem, Some(4 << 20));

    // Stale round token clears cleanly and returns None.
    tier.shadow_round = Some((8, 1, 0));
    let rem = tier
        .shadow_round
        .take()
        .and_then(|(done, _, rem)| (done == 9).then_some(rem));
    assert_eq!(rem, None);
    assert!(tier.shadow_round.is_none());

    // Uncredited shadow remainder consumes once and returns None afterwards.
    tier.uncredited_shadow_remaining = Some(0);
    assert_eq!(tier.uncredited_shadow_remaining.take(), Some(0));
    assert_eq!(tier.uncredited_shadow_remaining.take(), None);
}

#[test]
fn victim_park_order_defers_superseded_linear_ancestors_while_preserving_mru_and_forks() {
    // Victims in raw LRU (oldest-first) order:
    //   0: A_head (span 2, shared_or_forked = true)  -> MUST stay in primary at pos 0
    //   1: A_t1   (span 4, unshared)                 -> superseded by A_t3 (idx 4) -> deferred
    //   2: B_t1   (span 4, unrelated conversation)   -> primary
    //   3: A_t2   (span 6, unshared)                 -> superseded by A_t3 (idx 4) -> deferred
    //   4: A_t3   (span 8, unshared leaf)            -> primary
    //   5: A_rep  (span 10, reply leaf)              -> reply must NOT suppress A_t3 -> primary
    //   6: C_t1   (span 4, unshared)                 -> C_t2 (idx 7) is ineligible -> primary!
    //   7: C_t2   (span 8, ineligible: writer=None)  -> primary (skipped by park_one_victim)
    let mut a_head = fake_meta(vec![1, 2], StateArm::Dense, false);
    a_head.link.as_mut().unwrap().shared_or_forked = true;
    let a_t1 = fake_meta(vec![1, 2, 3, 4], StateArm::Dense, false);
    let b_t1 = fake_meta(vec![9, 9, 9, 9], StateArm::Dense, false);
    let a_t2 = fake_meta(vec![1, 2, 3, 4, 5, 6], StateArm::Dense, false);
    let a_t3 = fake_meta(vec![1, 2, 3, 4, 5, 6, 7, 8], StateArm::Dense, false);
    let a_rep = fake_meta(vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10], StateArm::Dense, true);
    let c_t1 = fake_meta(vec![7, 7, 7, 7], StateArm::Dense, false);
    let mut c_t2 = fake_meta(vec![7, 7, 7, 7, 8, 8, 8, 8], StateArm::Dense, false);
    c_t2.writer = None;

    let victims = vec![a_head, a_t1, b_t1, a_t2, a_t3, a_rep, c_t1, c_t2];
    let order = plan_victim_park_order(&victims, |entry| entry.writer.is_some());
    // Primary keeps exact original relative order [0, 2, 4, 5, 6, 7];
    // Deferred orders longest-span-first [3 (A_t2, span 6), 1 (A_t1, span 4)].
    assert_eq!(order, vec![0, 2, 4, 5, 6, 7, 3, 1]);

    // Verify simulated park produces exact same surviving MRU records as raw
    // LRU order while eliminating ALL wasted ancestor gathers.
    let mut raw_tier = HostTier::with_bound(64 << 20);
    let mut raw_gathers = 0usize;
    for (idx, v) in victims.iter().enumerate() {
        if v.writer.is_none() {
            continue;
        }
        if v.in_chain() && !v.is_shared_or_forked() && raw_tier.has_parked_descendant(v) {
            continue;
        }
        raw_gathers += 1;
        let origin = [idx as u8; 32];
        raw_tier.insert_record(fake_record(origin, stripped_meta(v, origin), 128));
    }

    let mut opt_tier = HostTier::with_bound(64 << 20);
    let mut opt_gathers = 0usize;
    for &idx in &order {
        let v = &victims[idx];
        if v.writer.is_none() {
            continue;
        }
        if v.in_chain() && !v.is_shared_or_forked() && opt_tier.has_parked_descendant(v) {
            continue;
        }
        opt_gathers += 1;
        let origin = [idx as u8; 32];
        opt_tier.insert_record(fake_record(origin, stripped_meta(v, origin), 128));
    }

    assert_eq!(
        origins(&opt_tier),
        origins(&raw_tier),
        "lineage-ordered parking must preserve identical surviving MRU order"
    );
    assert_eq!(raw_gathers, 7);
    assert_eq!(
        opt_gathers, 5,
        "deferred linear ancestors A_t1 and A_t2 must be skipped with zero gathers"
    );
}

#[test]
fn preparked_images_are_invisible_to_candidates_bounded_and_freed_before_records() {
    let per = fake_record(
        [0u8; 32],
        fake_meta(vec![1, 2, 3], StateArm::Dense, false),
        1000,
    )
    .bytes();
    let meta = metadata_bytes(&fake_meta(vec![1, 2, 3], StateArm::Dense, false));
    // Bound holds 8 records -> prepark_cap = bound / 4 = 2 records.
    let mut tier = HostTier::with_bound(per * 8);
    for step in 0..4u8 {
        tier.insert_record(fake_record(
            [step; 32],
            fake_meta(vec![1, 2, step as u32], StateArm::Dense, false),
            1000,
        ));
    }
    assert_eq!(tier.records.len(), 4);

    // Two speculative pre-parks fit under bound / 4 and stay strictly
    // invisible to host admission `candidates()`.
    assert!(tier.ensure_prepark_room(1001, meta).is_some());
    tier.push_preparked(PreparkedEntry {
        seq: 101,
        record: fake_record(
            [0xaa; 32],
            fake_meta(vec![9, 1], StateArm::Dense, false),
            1000,
        ),
    });
    assert!(tier.ensure_prepark_room(1001, meta).is_some());
    tier.push_preparked(PreparkedEntry {
        seq: 102,
        record: fake_record(
            [0xbb; 32],
            fake_meta(vec![9, 2], StateArm::Dense, false),
            1000,
        ),
    });
    assert_eq!(tier.preparked.len(), 2);
    assert_eq!(
        tier.candidates().count(),
        4,
        "preparked images must never surface in host_candidates() admission votes"
    );
    // A third speculative pre-park exceeds bound / 4 and is refused without
    // evicting any real record or earlier pre-park.
    assert!(tier.ensure_prepark_room(1001, meta).is_none());
    assert_eq!(tier.records.len(), 4);
    assert_eq!(tier.preparked.len(), 2);

    // Fill the remaining bound with two real records, then demand room for
    // one more real record: `ensure_room` MUST free `preparked` BEFORE
    // touching any real `records` (and never increment `dropped`).
    for step in 4..6u8 {
        tier.insert_record(fake_record(
            [step; 32],
            fake_meta(vec![1, 2, step as u32], StateArm::Dense, false),
            1000,
        ));
    }
    assert_eq!(tier.records.len(), 6);
    assert_eq!(tier.preparked.len(), 2);
    assert_eq!(tier.dropped, 0);

    let room = tier.ensure_room(1001, meta);
    assert!(room.is_some(), "freeing a preparked entry makes room");
    assert_eq!(
        tier.preparked.len(),
        1,
        "the lower-priority (back) preparked entry was freed first"
    );
    assert_eq!(
        tier.preparked[0].record.origin, [0xaa; 32],
        "the #1 earliest victim stays at the front of preparked"
    );
    assert_eq!(tier.records.len(), 6, "zero real records evicted");
    assert_eq!(
        tier.dropped, 0,
        "freeing a speculative pre-park never increments dropped"
    );

    // Inserting record 7 uses the room freed above (records=7, preparked=1);
    // inserting record 8 when full frees the remaining preparked entry
    // instead of dropping any real record.
    tier.insert_record(fake_record(
        [7; 32],
        fake_meta(vec![1, 2, 7], StateArm::Dense, false),
        1000,
    ));
    assert_eq!(tier.records.len(), 7);
    assert_eq!(tier.preparked.len(), 1);
    assert_eq!(tier.dropped, 0);

    tier.insert_record(fake_record(
        [8; 32],
        fake_meta(vec![1, 2, 8], StateArm::Dense, false),
        1000,
    ));
    assert_eq!(tier.preparked.len(), 0);
    assert_eq!(tier.preparked_bytes, 0);
    assert_eq!(tier.records.len(), 8);
    assert_eq!(tier.dropped, 0);
}

#[test]
fn select_prepark_candidate_matches_eviction_order_and_promotes_in_o1() {
    use crate::serve::tests::{cached_for, replay_serving, test_boot};

    let boot = test_boot(0x22, 16);
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.prefix_boot = Some(boot.clone());
    serving.kv_planes = vec![KvPlane {
        va: 0x1000,
        page_bytes: 64,
        pages: 64,
        ..Default::default()
    }];
    serving.kv_pool = Some(ember_core::PagePool::new(10));
    serving.slot_lo = 1;
    serving.slot_hi = 16;
    serving.host_tier = HostTier::with_bound(1 << 20);

    // Pressure threshold: 10 pages total -> <= 2 free triggers pressure.
    assert!(!serving.kv_pool_under_prepark_pressure());
    let _lease_7 = serving.kv_pool.as_ref().unwrap().lease(7).unwrap();
    assert!(!serving.kv_pool_under_prepark_pressure(), "3/10 = 30% free");
    let _lease_1 = serving.kv_pool.as_ref().unwrap().lease(1).unwrap();
    assert!(serving.kv_pool_under_prepark_pressure(), "2/10 = 20% free");

    // Populate resident entries:
    // - slot 1: pinned (in_use = true), oldest -> MUST be skipped
    // - slot 2: unshared parent (tokens 0..16), seq 2, last_used 2
    // - slot 3: child of slot 2 (tokens 0..32), seq 3, last_used 3 (leaf)
    // - slot 4: reply leaf (tokens 0..16, reply=true), seq 4, last_used 10
    //           -> reply leaves evict BEFORE non-reply leaves in IdleVictimKey!
    // - slot 5: shared_or_forked parent (tokens 100..116), seq 5, last_used 5
    // - slot 6: child of slot 5 (tokens 100..132), seq 6, last_used 6
    let mut e1 = cached_for(&boot, &(0..16).collect::<Vec<_>>(), 1, 1, 1);
    e1.in_use = true;
    e1.writer = Some((1, 1));
    e1.seq = 1;
    e1.last_used = 1;

    let mut e2 = cached_for(&boot, &(10..26).collect::<Vec<_>>(), 2, 2, 1);
    e2.writer = Some((1, 2));
    e2.seq = 2;
    e2.last_used = 2;
    e2.link = Some(ChainLink {
        parent: None,
        reply: false,
        stored_alloc: 1,
        stored_turns: 1,
        had_child: true,
        shared_or_forked: false,
        reused: false,
    });

    let mut e3 = cached_for(&boot, &(10..42).collect::<Vec<_>>(), 3, 3, 2);
    e3.writer = Some((1, 3));
    e3.seq = 3;
    e3.last_used = 3;
    e3.link = Some(ChainLink {
        parent: Some(2),
        reply: false,
        stored_alloc: 2,
        stored_turns: 2,
        had_child: false,
        shared_or_forked: false,
        reused: false,
    });

    let mut e4 = cached_for(&boot, &(50..66).collect::<Vec<_>>(), 4, 4, 1);
    e4.writer = Some((1, 4));
    e4.seq = 4;
    e4.last_used = 10;
    e4.link = Some(ChainLink {
        parent: None,
        reply: true,
        stored_alloc: 1,
        stored_turns: 1,
        had_child: false,
        shared_or_forked: false,
        reused: false,
    });

    let mut e5 = cached_for(&boot, &(100..116).collect::<Vec<_>>(), 5, 5, 1);
    e5.writer = Some((1, 5));
    e5.seq = 5;
    e5.last_used = 5;
    e5.link = Some(ChainLink {
        parent: None,
        reply: false,
        stored_alloc: 1,
        stored_turns: 1,
        had_child: true,
        shared_or_forked: true,
        reused: false,
    });

    let mut e6 = cached_for(&boot, &(100..132).collect::<Vec<_>>(), 6, 6, 2);
    e6.writer = Some((1, 6));
    e6.seq = 6;
    e6.last_used = 6;
    e6.link = Some(ChainLink {
        parent: Some(5),
        reply: false,
        stored_alloc: 2,
        stored_turns: 2,
        had_child: false,
        shared_or_forked: false,
        reused: false,
    });

    *serving.cached = VecDeque::from(vec![e1, e2, e3, e4, e5, e6]);

    // 1st victim must be reply leaf e4 (not_reply=false beats all exacts).
    let (idx1, o4) = serving.select_prepark_candidate(64).unwrap();
    assert_eq!(serving.cached[idx1].slot, 4);
    let img4 = HostImage::test_payload(vec![0x44; 128], vec![64], 16, 64).unwrap();
    serving.host_tier.push_preparked(PreparkedEntry {
        seq: serving.cached[idx1].seq,
        record: HostRecord {
            id: 0,
            origin: o4,
            meta: stripped_meta(&serving.cached[idx1], o4),
            image: Arc::new(img4),
            pages_kind: RecordPages::Full,
            backing_key: None,
            peer_sourced: false,
            session: None,
        },
    });

    // 2nd victim must be leaf e3 (oldest exact leaf; e1 is pinned; e2 has child e3).
    let (idx2, o3) = serving.select_prepark_candidate(64).unwrap();
    assert_eq!(serving.cached[idx2].slot, 3);
    let img3 = HostImage::test_payload(vec![0x33; 192], vec![64], 16, 64).unwrap();
    serving.host_tier.push_preparked(PreparkedEntry {
        seq: serving.cached[idx2].seq,
        record: HostRecord {
            id: 0,
            origin: o3,
            meta: stripped_meta(&serving.cached[idx2], o3),
            image: Arc::new(img3),
            pages_kind: RecordPages::Full,
            backing_key: None,
            peer_sourced: false,
            session: None,
        },
    });

    // 3rd victim: e2 is now unlocked, but e2 is unshared and superseded by
    // its preparked descendant e3 -> MUST skip e2 and pick e6!
    let (idx3, o6) = serving.select_prepark_candidate(64).unwrap();
    assert_eq!(serving.cached[idx3].slot, 6);
    let img6 = HostImage::test_payload(vec![0x66; 192], vec![64], 16, 64).unwrap();
    serving.host_tier.push_preparked(PreparkedEntry {
        seq: serving.cached[idx3].seq,
        record: HostRecord {
            id: 0,
            origin: o6,
            meta: stripped_meta(&serving.cached[idx3], o6),
            image: Arc::new(img6),
            pages_kind: RecordPages::Full,
            backing_key: None,
            peer_sourced: false,
            session: None,
        },
    });

    // 4th victim: e5 is unlocked after e6, and e5 IS shared_or_forked ->
    // MUST pick e5!
    let (idx4, _o5) = serving.select_prepark_candidate(64).unwrap();
    assert_eq!(serving.cached[idx4].slot, 5);

    // O(1) promotion succeeds with ZERO transfer engine (proving zero
    // device DMA), moves the record into `records`, increments
    // `prepark_hits` & `parked`, and emits identical metrics.
    assert!(serving.host_tier.transfer.is_none());
    let victim_e3 = serving.cached.remove(idx2).unwrap();
    assert!(serving.try_promote_preparked_victim(&victim_e3, o3, &[], None, None));
    assert_eq!(serving.host_tier.prepark_hits, 1);
    assert_eq!(serving.host_tier.parked, 1);
    assert_eq!(serving.host_tier.records.len(), 1);
    assert_eq!(serving.host_tier.records[0].origin, o3);
    assert_eq!(serving.host_tier.preparked.len(), 2);

    // Orphan pruning removes any preparked entry whose resident entry left
    // `cached` without passing through `park_one_victim`.
    serving.cached.retain(|entry| entry.slot != 4);
    serving.host_tier.prune_orphaned_preparked(&serving.cached);
    assert_eq!(serving.host_tier.preparked.len(), 1);
    assert_eq!(serving.host_tier.preparked[0].record.origin, o6);
}

#[test]
fn select_prepark_candidate_respects_protection_tiers_and_stripped_meta_preserves_reused() {
    use crate::serve::tests::{cached_for, replay_serving, test_boot};

    let boot = test_boot(0x23, 16);
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.prefix_boot = Some(boot.clone());
    serving.kv_planes = vec![KvPlane {
        va: 0x1000,
        page_bytes: 64,
        pages: 64,
        ..Default::default()
    }];
    serving.kv_pool = Some(ember_core::PagePool::new(10));
    serving.slot_lo = 1;
    serving.slot_hi = 16;
    serving.host_tier = HostTier::with_bound(1 << 20);
    serving.cache_now_override = Some(110_000);

    // Slot 10: shared_or_forked anchor (tier 3, 90 s idle).
    let mut shared = cached_for(&boot, &(0..16).collect::<Vec<_>>(), 10, 10, 1);
    shared.writer = Some((1, 10));
    shared.seq = 1;
    shared.last_used = 1;
    shared.last_active_ms = 20_000;
    shared.link = Some(ChainLink {
        parent: None,
        reply: false,
        stored_alloc: 1,
        stored_turns: 1,
        had_child: true,
        shared_or_forked: true,
        reused: true,
    });

    // Slot 11: reused warm session leaf (tier 2, 90 s idle).
    let mut warm = cached_for(&boot, &(50..66).collect::<Vec<_>>(), 11, 11, 1);
    warm.writer = Some((1, 11));
    warm.seq = 2;
    warm.last_used = 2;
    warm.last_active_ms = 20_000;
    warm.link = Some(ChainLink {
        parent: None,
        reply: false,
        stored_alloc: 2,
        stored_turns: 2,
        had_child: false,
        shared_or_forked: false,
        reused: true,
    });

    // Slot 12: fresh probationary cold arrival (tier 0, 1 s idle).
    let mut cold = cached_for(&boot, &(100..116).collect::<Vec<_>>(), 12, 12, 1);
    cold.writer = Some((1, 12));
    cold.seq = 3;
    cold.last_used = 3;
    cold.last_active_ms = 109_000;
    cold.link = Some(ChainLink {
        parent: None,
        reply: false,
        stored_alloc: 3,
        stored_turns: 3,
        had_child: false,
        shared_or_forked: false,
        reused: false,
    });

    // Verify stripped_meta preserves `reused`.
    assert!(stripped_meta(&warm, [0x11; 32]).is_reused());
    assert!(!stripped_meta(&cold, [0x22; 32]).is_reused());

    *serving.cached = VecDeque::from(vec![shared, warm, cold]);

    // Prepark order must match idle_victim_rank: cold (12) -> warm (11) -> shared (10).
    let mut picked = Vec::new();
    for _ in 0..3 {
        let (idx, origin) = serving.select_prepark_candidate(64).expect("candidate");
        picked.push(serving.cached[idx].slot);
        let img = HostImage::test_payload(vec![0x55; 128], vec![64], 16, 64).unwrap();
        serving.host_tier.push_preparked(PreparkedEntry {
            seq: serving.cached[idx].seq,
            record: HostRecord {
                id: 0,
                origin,
                meta: stripped_meta(&serving.cached[idx], origin),
                image: Arc::new(img),
                pages_kind: RecordPages::Full,
                backing_key: None,
                peer_sourced: false,
                session: None,
            },
        });
    }
    assert_eq!(picked, vec![12, 11, 10]);
}

#[test]
fn world_host_tier_cap_scales_above_64_gib_on_256_and_512_gib_hosts() {
    let gib = 1u64 << 30;
    // Unreadable or tiny host fails closed.
    assert_eq!(resolve_per_rank_tier_bound(None, 4), None);
    assert_eq!(resolve_per_rank_tier_bound(Some(16 << 20), 4), None);

    // 128 GiB host: half = 64 GiB -> 16 GiB/rank on DP4.
    assert_eq!(
        resolve_per_rank_tier_bound(Some(128 * gib), 4),
        Some(16 * gib)
    );
    // 256 GiB host: half = 128 GiB (no longer clamped to 64 GiB!) -> 32 GiB/rank on DP4.
    assert_eq!(
        resolve_per_rank_tier_bound(Some(256 * gib), 4),
        Some(32 * gib)
    );
    // 512 GiB host: half = 256 GiB -> 64 GiB/rank on DP4 (4x previous 64 GiB world cap).
    assert_eq!(
        resolve_per_rank_tier_bound(Some(512 * gib), 4),
        Some(64 * gib)
    );
    // 1 TiB host: still guarded by WORLD_HOST_TIER_CAP_BYTES (256 GiB world / 64 GiB per rank).
    assert_eq!(
        resolve_per_rank_tier_bound(Some(1024 * gib), 4),
        Some(WORLD_HOST_TIER_CAP_BYTES / 4)
    );
    assert_eq!(
        resolve_per_rank_tier_bound(Some(1024 * gib), 1),
        Some(WORLD_HOST_TIER_CAP_BYTES)
    );
}

#[test]
fn backing_store_key_and_origin_isolate_model_config_and_user_group() {
    let domain_a = [0x11; 32];
    let domain_b = [0x22; 32];
    let widths = [100u64, 200u64];

    let k_base = BackingStoreKey::for_checkpoint(
        domain_a,
        StateArm::Speculative,
        128,
        widths.iter().copied(),
        4096,
        Some("team-alpha"),
    );
    let k_same = BackingStoreKey::for_checkpoint(
        domain_a,
        StateArm::Speculative,
        128,
        widths.iter().copied(),
        4096,
        Some("team-alpha"),
    );
    assert!(k_base.matches(&k_same));
    assert_eq!(k_base.encoded_bytes(), k_same.encoded_bytes());
    assert_eq!(k_base.format_version, HOST_BACKING_STORE_FORMAT_VERSION);
    assert_eq!(k_base.world_domain_digest, domain_a);

    // Unsupported format_version must never match, even against an identical copy.
    let mut k_bad_ver = k_base;
    k_bad_ver.format_version = HOST_BACKING_STORE_FORMAT_VERSION.wrapping_add(1);
    assert!(!k_bad_ver.matches(&k_bad_ver));
    assert!(!k_base.matches(&k_bad_ver));

    // World domain change invalidates backing key.
    let k_domain = BackingStoreKey::for_checkpoint(
        domain_b,
        StateArm::Speculative,
        128,
        widths.iter().copied(),
        4096,
        Some("team-alpha"),
    );
    assert!(!k_base.matches(&k_domain));

    // Deployment config change (arm, row stride, plane widths) invalidates backing key.
    let k_arm = BackingStoreKey::for_checkpoint(
        domain_a,
        StateArm::Dense,
        128,
        widths.iter().copied(),
        4096,
        Some("team-alpha"),
    );
    let k_stride = BackingStoreKey::for_checkpoint(
        domain_a,
        StateArm::Speculative,
        128,
        widths.iter().copied(),
        8192,
        Some("team-alpha"),
    );
    assert!(!k_base.matches(&k_arm));
    assert!(!k_base.matches(&k_stride));

    // User-group / tenant namespace change invalidates BOTH backing key and host origin.
    let k_tenant_b = BackingStoreKey::for_checkpoint(
        domain_a,
        StateArm::Speculative,
        128,
        widths.iter().copied(),
        4096,
        Some("team-beta"),
    );
    let k_unscoped = BackingStoreKey::for_checkpoint(
        domain_a,
        StateArm::Speculative,
        128,
        widths.iter().copied(),
        4096,
        None,
    );
    assert!(!k_base.matches(&k_tenant_b));
    assert!(!k_base.matches(&k_unscoped));

    let tokens = vec![10, 20, 30, 40];
    let o_none = host_origin_with_widths_and_namespace(
        domain_a,
        &tokens,
        (1, 2),
        StateArm::Speculative,
        false,
        128,
        widths.iter().copied(),
        4096,
        None,
    );
    let o_alpha = host_origin_with_widths_and_namespace(
        domain_a,
        &tokens,
        (1, 2),
        StateArm::Speculative,
        false,
        128,
        widths.iter().copied(),
        4096,
        Some("team-alpha"),
    );
    let o_beta = host_origin_with_widths_and_namespace(
        domain_a,
        &tokens,
        (1, 2),
        StateArm::Speculative,
        false,
        128,
        widths.iter().copied(),
        4096,
        Some("team-beta"),
    );
    assert_eq!(
        o_none,
        host_origin(
            domain_a,
            &tokens,
            (1, 2),
            StateArm::Speculative,
            false,
            128,
            &widths,
            4096
        ),
        "un-namespaced origin remains bit-identical to v1"
    );
    assert_ne!(o_none, o_alpha);
    assert_ne!(o_alpha, o_beta);

    // Check Serving::entry_park_origin and entry_backing_key honor PrefixBoot::namespace.
    use crate::serve::tests::{cached_for, replay_serving, test_boot};
    let mut boot_a = test_boot(0x41, 16);
    boot_a.namespace = "tenant-a".to_string();
    let mut boot_b = test_boot(0x41, 16);
    boot_b.namespace = "tenant-b".to_string();

    let mut serving_a = replay_serving(false, &[], false);
    serving_a.page_tokens = 16;
    serving_a.prefix_boot = Some(boot_a.clone());
    serving_a.kv_planes = vec![KvPlane {
        va: 0x1000,
        page_bytes: 64,
        pages: 64,
        ..Default::default()
    }];
    let mut serving_b = replay_serving(false, &[], false);
    serving_b.page_tokens = 16;
    serving_b.prefix_boot = Some(boot_b.clone());
    serving_b.kv_planes = vec![KvPlane {
        va: 0x1000,
        page_bytes: 64,
        pages: 64,
        ..Default::default()
    }];

    let mut entry_a = cached_for(&boot_a, &(0..32).collect::<Vec<_>>(), 1, 1, 2);
    entry_a.writer = Some((1, 1));
    let mut entry_b = cached_for(&boot_b, &(0..32).collect::<Vec<_>>(), 2, 1, 2);
    entry_b.writer = Some((1, 1));
    let origin_a = serving_a
        .entry_park_origin(&entry_a, 128)
        .expect("tenant-a origin");
    let origin_b = serving_b
        .entry_park_origin(&entry_b, 128)
        .expect("tenant-b origin");
    assert_ne!(origin_a, origin_b);
    let key_a = serving_a
        .entry_backing_key(&entry_a, 128)
        .expect("tenant-a backing key");
    let key_b = serving_b
        .entry_backing_key(&entry_b, 128)
        .expect("tenant-b backing key");
    assert!(!key_a.matches(&key_b));
}

#[test]
fn delta_chain_park_and_50_returning_restores_deduplicate_shared_head_in_host_and_gpu() {
    use crate::serve::tests::{replay_serving, test_boot};

    const PAGE: usize = 16;
    const SHARED_PAGES: usize = 139;
    const TAIL_PAGES: usize = 21;
    const TOTAL_PAGES: usize = SHARED_PAGES + TAIL_PAGES;
    const SESSIONS: usize = 50;
    const HEAD_SLOT: i64 = 10;

    let mut boot = test_boot(0x52, PAGE as u32);
    boot.capacity_pages = Some(2_048);
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = PAGE;
    serving.prefix_boot = Some(boot.clone());
    serving.kv_planes = vec![KvPlane {
        va: 0x1000,
        page_bytes: 1,
        pages: 2_048,
        ..Default::default()
    }];
    // Pool holds 139 shared pages + 50 * 21 tail pages + spare headroom (2,048 total):
    // standalone flattening would need 139 + 50 * 160 = 8,139 pages and OOM immediately!
    let pool = ember_core::PagePool::new(2_048);
    serving.kv_pool = Some(pool.clone());
    serving.host_tier = HostTier::with_bound(64 << 20);
    serving.slot_lo = 1;
    serving.slot_hi = 128;

    let shared_tokens: Vec<u32> = (0..(SHARED_PAGES * PAGE) as u32).collect();
    let head_lease = pool.lease(SHARED_PAGES).expect("head lease");
    let head_tag = head_lease.tag();
    let head_pages: Vec<i32> = head_lease.pages().iter().map(|&p| p as i32).collect();
    let mut head = CachedPrefix {
        key: boot.key(
            shared_tokens.clone(),
            RenderIdentity {
                style: 0,
                thinking: false,
            },
        ),
        slot: HEAD_SLOT,
        page_base: i64::from(head_pages[0]),
        pages: head_pages.clone(),
        lease: Some(head_lease),
        stored_pages: SHARED_PAGES,
        page_count: SHARED_PAGES,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: None,
        seq: 1,
        last_used: 1,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: None,
        link: Some(ChainLink {
            parent: None,
            reply: false,
            stored_alloc: 1,
            stored_turns: 1,
            had_child: true,
            shared_or_forked: true,
            reused: true,
        }),
        writer: Some((0, 1)),
    };
    head.chain = Some(std::sync::Arc::new(crate::session_cache::BlockChain::new(
        PAGE,
        head.key.domain_digest(),
        &shared_tokens,
    )));
    let head_origin = serving
        .entry_park_origin(&head, 1)
        .expect("head park origin");
    serving.cached.push_back(head);

    // 1. Verify `delta_base_for_park` selects the surviving shared head and skips
    //    it if the head is co-evicted in the same `excluded_slots` burst.
    let mut sample_tokens = shared_tokens.clone();
    sample_tokens.extend((0..(TAIL_PAGES * PAGE) as u32).map(|x| 100_000 + x));
    let sample_tail_lease = pool.lease(TAIL_PAGES).expect("sample tail lease");
    let mut sample_pages = head_pages.clone();
    sample_pages.extend(sample_tail_lease.pages().iter().map(|&p| p as i32));
    let sample_child = CachedPrefix {
        key: boot.key(
            sample_tokens.clone(),
            RenderIdentity {
                style: 0,
                thinking: false,
            },
        ),
        slot: 20,
        page_base: i64::from(sample_pages[0]),
        pages: sample_pages,
        lease: Some(sample_tail_lease),
        stored_pages: TOTAL_PAGES,
        page_count: TOTAL_PAGES,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: None,
        seq: 2,
        last_used: 2,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: None,
        link: Some(ChainLink {
            parent: Some(HEAD_SLOT),
            reply: false,
            stored_alloc: 2,
            stored_turns: 2,
            had_child: false,
            shared_or_forked: false,
            reused: true,
        }),
        writer: Some((1, 2)),
    };
    let sample_origin = serving
        .entry_park_origin(&sample_child, 1)
        .expect("child origin");
    assert_eq!(
        serving.delta_base_for_park(&sample_child, sample_origin, &[], 1),
        Some(RecordPages::Delta {
            base_origin: head_origin,
            base_span: SHARED_PAGES * PAGE,
            base_pages: SHARED_PAGES,
        })
    );
    // Co-evicting the head in the same burst falls back to standalone `Full`.
    assert_eq!(
        serving.delta_base_for_park(&sample_child, sample_origin, &[HEAD_SLOT, 20], 1),
        None
    );
    drop(sample_child);

    // 2. Park 50 returning-user delta records (only 21 tail pages each instead of 160).
    let mut ids = Vec::with_capacity(SESSIONS);
    let mut total_host_kv_pages = 0usize;
    for i in 0..SESSIONS {
        let mut tokens = shared_tokens.clone();
        let base_tok = 200_000 + (i as u32) * 10_000;
        tokens.extend((0..(TAIL_PAGES * PAGE) as u32).map(|x| base_tok + x));
        let mut origin = [0u8; 32];
        origin[0] = (i + 1) as u8;
        origin[1] = 0xD1;
        let key = boot.key(
            tokens.clone(),
            RenderIdentity {
                style: 0,
                thinking: false,
            },
        );
        let chain = std::sync::Arc::new(crate::session_cache::BlockChain::new(
            PAGE,
            key.domain_digest(),
            &tokens,
        ));
        let meta = CachedPrefix {
            key,
            slot: 0,
            page_base: 0,
            pages: Vec::new(),
            lease: None,
            stored_pages: TOTAL_PAGES,
            page_count: TOTAL_PAGES,
            snapshot_pages: 0..0,
            in_use: false,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: Some(origin),
            seq: 10 + i as u64,
            last_used: 10 + i as u64,
            last_active_ms: 0,
            arm: StateArm::Speculative,
            chain: Some(chain),
            link: Some(ChainLink {
                parent: None,
                reply: false,
                stored_alloc: 0,
                stored_turns: 0,
                had_child: false,
                shared_or_forked: false,
                reused: true,
            }),
            writer: Some((2, i as i64 + 1)),
        };
        let image = HostImage::test_payload(vec![0x5A; TAIL_PAGES + 1], vec![1], PAGE as u32, 1)
            .expect("delta image");
        total_host_kv_pages += image.pages();
        let id = serving.host_tier.test_insert_with_kind(
            origin,
            meta,
            image,
            RecordPages::Delta {
                base_origin: head_origin,
                base_span: SHARED_PAGES * PAGE,
                base_pages: SHARED_PAGES,
            },
            None,
        );
        assert_ne!(id, 0);
        ids.push((id, origin));
    }
    assert_eq!(total_host_kv_pages, SESSIONS * TAIL_PAGES);
    assert_eq!(serving.host_candidates().count(), SESSIONS);

    // 3. Restore all 50 returning users onto GPU; each attaches as a chain child
    //    of `HEAD_SLOT` with ONLY 21 newly leased pages instead of 160!
    for (idx, (id, origin)) in ids.into_iter().enumerate() {
        let dest_slot = 30 + idx as i64;
        let pending = serving.test_build_pending_host_restore(id, -1, dest_slot, true);
        assert_eq!(pending.pinned_parent, Some(HEAD_SLOT));
        assert_eq!(pending.ids_i32.len(), TAIL_PAGES);
        // While pending, the shared head is pinned (`in_use == true`).
        assert!(
            serving
                .cached
                .iter()
                .find(|e| e.slot == HEAD_SLOT)
                .unwrap()
                .in_use
        );
        assert!(serving.publish_fenced_host_restore(pending));

        let restored = serving
            .cached
            .iter()
            .find(|e| e.slot == dest_slot)
            .expect("restored child entry");
        assert_eq!(restored.parent_slot(), Some(HEAD_SLOT));
        assert_eq!(restored.host_origin, Some(origin));
        assert_eq!(restored.stored_pages, TOTAL_PAGES);
        assert_eq!(restored.pages.len(), TOTAL_PAGES);
        assert_eq!(&restored.pages[..SHARED_PAGES], head_pages.as_slice());
        let child_lease = restored.lease.as_ref().expect("tail lease");
        assert_eq!(child_lease.len(), TAIL_PAGES);
        assert_eq!(child_lease.tag(), head_tag);
        assert!(restored.is_reused());
    }

    // Shared head pin must be completely released, and total GPU pages used
    // across 1 shared head + 50 restored sessions is 139 + 50*21 = 1,189
    // (saving 6,950 duplicate GPU KV pages vs standalone flattening!).
    let head_after = serving
        .cached
        .iter()
        .find(|e| e.slot == HEAD_SLOT)
        .expect("head resident");
    assert!(!head_after.in_use);
    assert_eq!(head_after.shared_readers, 0);
    let leased_gpu_pages = pool.capacity() - pool.free_pages();
    assert_eq!(leased_gpu_pages, SHARED_PAGES + SESSIONS * TAIL_PAGES);
}

#[test]
fn full_standalone_restore_reattaches_to_resident_ancestor_and_reclaims_prefix_pages() {
    use crate::serve::tests::{replay_serving, test_boot};

    const PAGE: usize = 16;
    const SHARED_PAGES: usize = 139;
    const TAIL_PAGES: usize = 21;
    const TOTAL_PAGES: usize = SHARED_PAGES + TAIL_PAGES;
    const HEAD_SLOT: i64 = 7;
    const CHILD_SLOT: i64 = 12;

    let mut boot = test_boot(0x63, PAGE as u32);
    boot.capacity_pages = Some(512);
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = PAGE;
    serving.prefix_boot = Some(boot.clone());
    let pool = ember_core::PagePool::new(512);
    serving.kv_pool = Some(pool.clone());
    serving.host_tier = HostTier::with_bound(8 << 20);

    let shared_tokens: Vec<u32> = (0..(SHARED_PAGES * PAGE) as u32).collect();
    let head_lease = pool.lease(SHARED_PAGES).expect("head lease");
    let head_tag = head_lease.tag();
    let head_pages: Vec<i32> = head_lease.pages().iter().map(|&p| p as i32).collect();
    let head_key = boot.key(
        shared_tokens.clone(),
        RenderIdentity {
            style: 0,
            thinking: false,
        },
    );
    let head_chain = std::sync::Arc::new(crate::session_cache::BlockChain::new(
        PAGE,
        head_key.domain_digest(),
        &shared_tokens,
    ));
    serving.cached.push_back(CachedPrefix {
        key: head_key,
        slot: HEAD_SLOT,
        page_base: i64::from(head_pages[0]),
        pages: head_pages.clone(),
        lease: Some(head_lease),
        stored_pages: SHARED_PAGES,
        page_count: SHARED_PAGES,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: None,
        seq: 1,
        last_used: 1,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: Some(head_chain),
        link: Some(ChainLink {
            parent: None,
            reply: false,
            stored_alloc: 1,
            stored_turns: 1,
            had_child: false,
            shared_or_forked: true,
            reused: true,
        }),
        writer: Some((0, 1)),
    });

    // Park a `Full` standalone 160-page record whose prefix matches `HEAD_SLOT`.
    let mut full_tokens = shared_tokens.clone();
    full_tokens.extend((0..(TAIL_PAGES * PAGE) as u32).map(|x| 500_000 + x));
    let full_key = boot.key(
        full_tokens.clone(),
        RenderIdentity {
            style: 0,
            thinking: false,
        },
    );
    let full_chain = std::sync::Arc::new(crate::session_cache::BlockChain::new(
        PAGE,
        full_key.domain_digest(),
        &full_tokens,
    ));
    let origin = [0x88; 32];
    let meta = CachedPrefix {
        key: full_key,
        slot: 0,
        page_base: 0,
        pages: Vec::new(),
        lease: None,
        stored_pages: TOTAL_PAGES,
        page_count: TOTAL_PAGES,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: Some(origin),
        seq: 2,
        last_used: 2,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: Some(full_chain),
        link: Some(ChainLink {
            parent: None,
            reply: false,
            stored_alloc: 0,
            stored_turns: 0,
            had_child: false,
            shared_or_forked: false,
            reused: true,
        }),
        writer: Some((1, 2)),
    };
    let image = HostImage::test_payload(vec![0x77; TOTAL_PAGES + 1], vec![1], PAGE as u32, 1)
        .expect("full image");
    let id = serving.host_tier.test_insert(origin, meta, image);
    assert_ne!(id, 0);

    let pending = serving.test_build_pending_host_restore(id, -1, CHILD_SLOT, true);
    assert_eq!(pending.pinned_parent, None);
    assert_eq!(pending.ids_i32.len(), TOTAL_PAGES);
    let free_while_uploading = pool.free_pages();
    assert_eq!(free_while_uploading, 512 - SHARED_PAGES - TOTAL_PAGES);

    assert!(serving.publish_fenced_host_restore(pending));
    // Re-attaching onto `HEAD_SLOT` must immediately return all 139 duplicate prefix pages!
    assert_eq!(pool.free_pages(), free_while_uploading + SHARED_PAGES);
    assert_eq!(pool.capacity() - pool.free_pages(), TOTAL_PAGES);

    let entry = serving
        .cached
        .iter()
        .find(|e| e.slot == CHILD_SLOT)
        .expect("published child");
    assert_eq!(entry.parent_slot(), Some(HEAD_SLOT));
    assert_eq!(&entry.pages[..SHARED_PAGES], head_pages.as_slice());
    let tail_lease = entry.lease.as_ref().expect("tail lease");
    assert_eq!(tail_lease.len(), TAIL_PAGES);
    assert_eq!(tail_lease.tag(), head_tag);
}

#[test]
fn delta_candidate_visibility_base_protection_and_orphan_pruning() {
    use crate::serve::tests::{replay_serving, test_boot};

    const PAGE: usize = 16;
    const BASE_PAGES: usize = 4;
    const TAIL_PAGES: usize = 2;
    const HEAD_SLOT: i64 = 5;

    let boot = test_boot(0x74, PAGE as u32);
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = PAGE;
    serving.prefix_boot = Some(boot.clone());
    let pool = ember_core::PagePool::new(64);
    serving.kv_pool = Some(pool.clone());
    serving.host_tier = HostTier::with_bound(8 << 20);

    let base_tokens: Vec<u32> = (0..(BASE_PAGES * PAGE) as u32).collect();
    let mut child_tokens = base_tokens.clone();
    child_tokens.extend((100..(100 + (TAIL_PAGES * PAGE) as u32)).collect::<Vec<_>>());

    let head_lease = pool.lease(BASE_PAGES).expect("head lease");
    let head_pages: Vec<i32> = head_lease.pages().iter().map(|&p| p as i32).collect();
    let base_origin = [0xA1; 32];
    let child_origin = [0xB2; 32];

    let head_entry = CachedPrefix {
        key: boot.key(
            base_tokens.clone(),
            RenderIdentity {
                style: 0,
                thinking: false,
            },
        ),
        slot: HEAD_SLOT,
        page_base: i64::from(head_pages[0]),
        pages: head_pages,
        lease: Some(head_lease),
        stored_pages: BASE_PAGES,
        page_count: BASE_PAGES,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: Some(base_origin),
        seq: 1,
        last_used: 1,
        last_active_ms: 0,
        arm: StateArm::Dense,
        chain: None,
        link: Some(ChainLink {
            parent: None,
            reply: false,
            stored_alloc: 1,
            stored_turns: 1,
            had_child: true,
            shared_or_forked: false,
            reused: true,
        }),
        writer: Some((1, 1)),
    };
    serving.cached.push_back(head_entry);

    // Park delta child referencing `base_origin`.
    let child_meta = CachedPrefix {
        key: boot.key(
            child_tokens,
            RenderIdentity {
                style: 0,
                thinking: false,
            },
        ),
        slot: 0,
        page_base: 0,
        pages: Vec::new(),
        lease: None,
        stored_pages: BASE_PAGES + TAIL_PAGES,
        page_count: BASE_PAGES + TAIL_PAGES,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: Some(child_origin),
        seq: 2,
        last_used: 2,
        last_active_ms: 0,
        arm: StateArm::Dense,
        chain: None,
        link: Some(ChainLink {
            parent: None,
            reply: false,
            stored_alloc: 0,
            stored_turns: 0,
            had_child: false,
            shared_or_forked: false,
            reused: true,
        }),
        writer: Some((1, 2)),
    };
    let child_id = serving.host_tier.test_insert_with_kind(
        child_origin,
        child_meta,
        HostImage::test_payload(vec![0x33; TAIL_PAGES + 1], vec![1], PAGE as u32, 1).unwrap(),
        RecordPages::Delta {
            base_origin,
            base_span: BASE_PAGES * PAGE,
            base_pages: BASE_PAGES,
        },
        None,
    );
    assert_ne!(child_id, 0);
    // While head is resident on GPU, delta child IS visible in `host_candidates()`.
    assert_eq!(
        serving
            .host_candidates()
            .map(|(id, _)| id)
            .collect::<Vec<_>>(),
        vec![child_id]
    );
    assert!(serving.host_tier.has_delta_referencing(base_origin));

    // Evict head from GPU into HostTier as `Full` (depth<=1 invariant: base is
    // protected from supersede pruning while delta child references it).
    let evicted_head = serving.cached.pop_front().expect("evict head");
    assert_eq!(
        serving.delta_base_for_park(&evicted_head, base_origin, &[], 1),
        None,
        "a base referenced by a parked delta must always park as Full"
    );
    let base_meta = stripped_meta(&evicted_head, base_origin);
    let base_id = serving.host_tier.test_insert(
        base_origin,
        base_meta,
        HostImage::test_payload(vec![0x22; BASE_PAGES + 1], vec![1], PAGE as u32, 1).unwrap(),
    );
    assert_ne!(base_id, 0);
    // While head is off-GPU (in HostTier), `host_candidates()` hides delta child
    // and offers `Full` base so returning traffic restores the base first!
    assert_eq!(
        serving
            .host_candidates()
            .map(|(id, _)| id)
            .collect::<Vec<_>>(),
        vec![base_id]
    );
    // Re-inserting another child on the same lineage must NOT supersede-prune
    // `base_origin` because a parked delta depends on it!
    serving.host_tier.prune_orphaned_deltas(&serving.cached);
    assert_eq!(serving.host_tier.records.len(), 2);

    // Restore base back onto GPU -> delta child immediately becomes visible again!
    let base_pending = serving.test_build_pending_host_restore(base_id, -1, HEAD_SLOT, true);
    assert!(serving.publish_fenced_host_restore(base_pending));
    let visible: Vec<u64> = serving.host_candidates().map(|(id, _)| id).collect();
    assert!(visible.contains(&child_id));

    // If base leaves BOTH GPU and HostTier, `prune_orphaned_deltas` drops the
    // unreachable delta cleanly and recycles its buffer.
    serving.cached.clear();
    while let Some(pos) = serving
        .host_tier
        .records
        .iter()
        .position(|r| r.origin == base_origin)
    {
        let _ = serving.host_tier.take_for_restore(pos);
    }
    serving.host_tier.prune_orphaned_deltas(&serving.cached);
    assert!(serving.host_tier.records.is_empty());
}

#[test]
fn delta_restore_rollback_releases_parent_pin_without_leaking() {
    use crate::serve::tests::{replay_serving, test_boot};

    const PAGE: usize = 16;
    const BASE_PAGES: usize = 4;
    const TAIL_PAGES: usize = 2;
    const HEAD_SLOT: i64 = 9;

    let boot = test_boot(0x85, PAGE as u32);
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = PAGE;
    serving.prefix_boot = Some(boot.clone());
    let pool = ember_core::PagePool::new(32);
    serving.kv_pool = Some(pool.clone());
    serving.host_tier = HostTier::with_bound(8 << 20);

    let base_tokens: Vec<u32> = (0..(BASE_PAGES * PAGE) as u32).collect();
    let mut child_tokens = base_tokens.clone();
    child_tokens.extend((500..(500 + (TAIL_PAGES * PAGE) as u32)).collect::<Vec<_>>());
    let head_lease = pool.lease(BASE_PAGES).expect("head lease");
    let head_pages: Vec<i32> = head_lease.pages().iter().map(|&p| p as i32).collect();
    let base_origin = [0xC1; 32];
    let child_origin = [0xC2; 32];
    serving.cached.push_back(CachedPrefix {
        key: boot.key(
            base_tokens,
            RenderIdentity {
                style: 0,
                thinking: false,
            },
        ),
        slot: HEAD_SLOT,
        page_base: i64::from(head_pages[0]),
        pages: head_pages,
        lease: Some(head_lease),
        stored_pages: BASE_PAGES,
        page_count: BASE_PAGES,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: Some(base_origin),
        seq: 1,
        last_used: 1,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: None,
        link: Some(ChainLink {
            parent: None,
            reply: false,
            stored_alloc: 1,
            stored_turns: 1,
            had_child: true,
            shared_or_forked: true,
            reused: true,
        }),
        writer: Some((1, 1)),
    });

    let child_meta = CachedPrefix {
        key: boot.key(
            child_tokens,
            RenderIdentity {
                style: 0,
                thinking: false,
            },
        ),
        slot: 0,
        page_base: 0,
        pages: Vec::new(),
        lease: None,
        stored_pages: BASE_PAGES + TAIL_PAGES,
        page_count: BASE_PAGES + TAIL_PAGES,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: Some(child_origin),
        seq: 2,
        last_used: 2,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: None,
        link: Some(ChainLink {
            parent: None,
            reply: false,
            stored_alloc: 0,
            stored_turns: 0,
            had_child: false,
            shared_or_forked: false,
            reused: true,
        }),
        writer: Some((1, 2)),
    };
    let child_id = serving.host_tier.test_insert_with_kind(
        child_origin,
        child_meta,
        HostImage::test_payload(vec![0x44; TAIL_PAGES + 1], vec![1], PAGE as u32, 1).unwrap(),
        RecordPages::Delta {
            base_origin,
            base_span: BASE_PAGES * PAGE,
            base_pages: BASE_PAGES,
        },
        None,
    );

    let free_before = pool.free_pages();
    serving.test_seed_pending_host_restore(child_id, 0, 15, false);
    assert!(
        serving
            .cached
            .iter()
            .find(|e| e.slot == HEAD_SLOT)
            .unwrap()
            .in_use,
        "delta restore must pin its resident base ancestor while uploading"
    );
    assert_eq!(pool.free_pages(), free_before - TAIL_PAGES);

    serving.host_restore_abort_for(0);
    let head = serving.cached.iter().find(|e| e.slot == HEAD_SLOT).unwrap();
    assert!(!head.in_use, "abort must release the pinned base ancestor");
    assert_eq!(head.shared_readers, 0);
    assert_eq!(pool.free_pages(), free_before);
    assert_eq!(
        serving
            .host_candidates()
            .map(|(id, _)| id)
            .collect::<Vec<_>>(),
        vec![child_id]
    );
}

#[test]
fn delta_pressure_eviction_preserves_referenced_full_base_and_evicts_oldest_deltas_first() {
    const PAGE: usize = 16;
    const SHARED_PAGES: usize = 139;
    const TAIL_PAGES: usize = 21;
    const TOTAL_PAGES: usize = SHARED_PAGES + TAIL_PAGES;
    const SESSIONS: usize = 50;

    let shared_tokens: Vec<u32> = (0..(SHARED_PAGES * PAGE) as u32).collect();
    let base_origin = [0x10; 32];
    let mut base_meta = fake_meta(shared_tokens.clone(), StateArm::Speculative, false);
    base_meta.stored_pages = SHARED_PAGES;
    base_meta.page_count = SHARED_PAGES;
    base_meta.host_origin = Some(base_origin);
    let base_image =
        HostImage::test_payload(vec![0xAA; SHARED_PAGES + 1], vec![1], PAGE as u32, 1).unwrap();
    let base_record_bytes = (base_image.bytes() as u64) + metadata_bytes(&base_meta);

    let make_delta = |idx: usize| -> ([u8; 32], CachedPrefix, HostImage) {
        let mut origin = [0x20; 32];
        origin[0] = (idx + 1) as u8;
        let mut tokens = shared_tokens.clone();
        tokens.extend((0..(TAIL_PAGES * PAGE) as u32).map(|x| 50_000 + (idx as u32) * 1_000 + x));
        let mut meta = fake_meta(tokens, StateArm::Speculative, false);
        meta.slot = idx as i64 + 1;
        meta.stored_pages = TOTAL_PAGES;
        meta.page_count = TOTAL_PAGES;
        meta.host_origin = Some(origin);
        let img = HostImage::test_payload(
            vec![(idx + 1) as u8; TAIL_PAGES + 1],
            vec![1],
            PAGE as u32,
            1,
        )
        .unwrap();
        (origin, meta, img)
    };

    let (d0_origin, d0_meta, d0_img) = make_delta(0);
    let delta_record_bytes = (d0_img.bytes() as u64) + metadata_bytes(&d0_meta);
    // Size the tier so the 139-page Full base plus all 50 x 21-page Deltas fit
    // exactly, leaving zero slack for session 51.
    let exact_bound = base_record_bytes + (SESSIONS as u64) * delta_record_bytes;
    let mut tier = HostTier::with_bound(exact_bound);

    // Park the shared-head Full base FIRST so it sits at the very back (oldest)
    // of `records`, followed by 50 returning-user Deltas.
    tier.test_insert_with_kind(base_origin, base_meta, base_image, RecordPages::Full, None);
    let mut delta_origins = Vec::with_capacity(SESSIONS);
    delta_origins.push(d0_origin);
    tier.test_insert_with_kind(
        d0_origin,
        d0_meta,
        d0_img,
        RecordPages::Delta {
            base_origin,
            base_span: SHARED_PAGES * PAGE,
            base_pages: SHARED_PAGES,
        },
        None,
    );
    for idx in 1..SESSIONS {
        let (origin, meta, img) = make_delta(idx);
        delta_origins.push(origin);
        tier.test_insert_with_kind(
            origin,
            meta,
            img,
            RecordPages::Delta {
                base_origin,
                base_span: SHARED_PAGES * PAGE,
                base_pages: SHARED_PAGES,
            },
            None,
        );
    }
    assert_eq!(tier.records.len(), 1 + SESSIONS);
    assert_eq!(tier.records.back().unwrap().origin, base_origin);

    // Admit 5 additional returning-user deltas under tight pressure via both
    // `ensure_room_preserving` and `insert_record`.
    let empty_cached: VecDeque<CachedPrefix> = VecDeque::new();
    for extra in SESSIONS..(SESSIONS + 5) {
        let (origin, meta, img) = make_delta(extra);
        let payload = img.bytes() as u64;
        let meta_bytes = metadata_bytes(&meta);
        assert!(
            tier.ensure_room_preserving(payload, meta_bytes, Some(base_origin))
                .is_some(),
            "ensure_room_preserving must make room by evicting oldest cold delta, not failing"
        );
        tier.insert_record(HostRecord {
            id: 0,
            origin,
            meta,
            image: Arc::new(img),
            pages_kind: RecordPages::Delta {
                base_origin,
                base_span: SHARED_PAGES * PAGE,
                base_pages: SHARED_PAGES,
            },
            backing_key: None,
            peer_sourced: false,
            session: None,
        });
        tier.prune_orphaned_deltas(&empty_cached);
    }

    // The oldest shared-head Full base MUST survive, and all 50 retained deltas
    // must remain un-orphaned (only the 5 oldest deltas evicted one-by-one).
    assert!(
        tier.has_parked_full_origin(base_origin),
        "referenced shared-head Full base must survive pressure eviction"
    );
    assert_eq!(
        tier.records.len(),
        1 + SESSIONS,
        "all 50 delta slots must remain populated instead of cascading 50 orphans"
    );
    for &evicted in &delta_origins[..5] {
        assert!(
            !tier.records.iter().any(|r| r.origin == evicted),
            "oldest unreferenced delta must evict first"
        );
    }
    for &retained in &delta_origins[5..] {
        assert!(
            tier.records.iter().any(|r| r.origin == retained),
            "newer deltas must stay intact under pressure"
        );
    }
}

#[test]
fn preparked_full_base_preserves_dependent_delta_and_parked_dedupe_check_is_exact() {
    const PAGE: usize = 16;
    const BASE_PAGES: usize = 4;
    const TAIL_PAGES: usize = 2;

    let base_tokens: Vec<u32> = (0..(BASE_PAGES * PAGE) as u32).collect();
    let mut child_tokens = base_tokens.clone();
    child_tokens.extend((0..(TAIL_PAGES * PAGE) as u32).map(|x| 9_000 + x));

    let base_origin = [0x31; 32];
    let child_origin = [0x32; 32];
    let mut base_meta = fake_meta(base_tokens.clone(), StateArm::Speculative, false);
    base_meta.slot = 1;
    base_meta.stored_pages = BASE_PAGES;
    base_meta.page_count = BASE_PAGES;
    base_meta.host_origin = Some(base_origin);
    let mut child_meta = fake_meta(child_tokens, StateArm::Speculative, false);
    child_meta.slot = 2;
    child_meta.stored_pages = BASE_PAGES + TAIL_PAGES;
    child_meta.page_count = BASE_PAGES + TAIL_PAGES;
    child_meta.host_origin = Some(child_origin);

    let mut tier = HostTier::with_bound(16 << 20);
    // Shadow-prepark the Full base (not yet promoted into `records`).
    tier.push_preparked(PreparkedEntry {
        seq: 1,
        record: HostRecord {
            id: 0,
            origin: base_origin,
            meta: base_meta,
            image: Arc::new(
                HostImage::test_payload(vec![0x11; BASE_PAGES + 1], vec![1], PAGE as u32, 1)
                    .unwrap(),
            ),
            pages_kind: RecordPages::Full,
            backing_key: None,
            peer_sourced: false,
            session: None,
        },
    });
    // Park the dependent Delta into `records`.
    tier.test_insert_with_kind(
        child_origin,
        child_meta,
        HostImage::test_payload(vec![0x22; TAIL_PAGES + 1], vec![1], PAGE as u32, 1).unwrap(),
        RecordPages::Delta {
            base_origin,
            base_span: BASE_PAGES * PAGE,
            base_pages: BASE_PAGES,
        },
        None,
    );

    assert!(
        tier.has_full_origin(base_origin),
        "has_full_origin must recognize preparked Full bases symmetrically with has_delta_referencing"
    );
    assert!(
        !tier.has_parked_full_origin(base_origin),
        "has_parked_full_origin must stay false until the Full base is promoted into records"
    );
    assert!(tier.has_delta_referencing(base_origin));

    // Even if GPU `cached` is empty, `prune_orphaned_deltas` must retain the
    // Delta while its Full base is held in `preparked`.
    let empty_cached: VecDeque<CachedPrefix> = VecDeque::new();
    tier.prune_orphaned_deltas(&empty_cached);
    assert_eq!(tier.records.len(), 1);
    assert_eq!(tier.records[0].origin, child_origin);

    // `free_one_preparked` under pressure prefers an unreferenced prepark over
    // the referenced Full base.
    let other_origin = [0x33; 32];
    let mut other_meta = fake_meta(base_tokens, StateArm::Speculative, false);
    other_meta.slot = 3;
    tier.push_preparked(PreparkedEntry {
        seq: 3,
        record: HostRecord {
            id: 0,
            origin: other_origin,
            meta: other_meta,
            image: Arc::new(
                HostImage::test_payload(vec![0x33; BASE_PAGES + 1], vec![1], PAGE as u32, 1)
                    .unwrap(),
            ),
            pages_kind: RecordPages::Full,
            backing_key: None,
            peer_sourced: false,
            session: None,
        },
    });
    // Push the referenced base to the back (normally evicted first) by taking
    // and re-pushing it, then verify `free_one_preparked` drops `other_origin`
    // first.
    let base_rec = tier.take_preparked(base_origin).unwrap();
    tier.push_preparked(PreparkedEntry {
        seq: 1,
        record: base_rec,
    });
    assert!(tier.free_one_preparked(None).is_some());
    assert!(
        tier.has_preparked_origin(base_origin),
        "free_one_preparked must evict unreferenced preparks before a referenced Full base"
    );
    assert!(!tier.has_preparked_origin(other_origin));
}

#[test]
fn full_reattach_skips_ineligible_deepest_ancestor_matching_delta_guards() {
    use crate::serve::tests::{replay_serving, test_boot};

    const PAGE: usize = 16;
    const SHALLOW_PAGES: usize = 4;
    const DEEP_PAGES: usize = 8;
    const CHILD_PAGES: usize = 10;

    let boot = test_boot(0x81, PAGE as u32);
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = PAGE;
    serving.prefix_boot = Some(boot.clone());
    let pool = ember_core::PagePool::new(64);
    serving.kv_pool = Some(pool.clone());

    let child_tokens: Vec<u32> = (0..(CHILD_PAGES * PAGE) as u32).collect();
    let child_key = boot.key(
        child_tokens.clone(),
        RenderIdentity {
            style: 0,
            thinking: false,
        },
    );

    let make_resident = |slot: i64, pages: usize, seq: u64| -> CachedPrefix {
        let lease = pool.lease(pages).expect("resident lease");
        let ids: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
        let toks = child_tokens[..(pages * PAGE)].to_vec();
        let key = boot.key(
            toks.clone(),
            RenderIdentity {
                style: 0,
                thinking: false,
            },
        );
        let chain = std::sync::Arc::new(crate::session_cache::BlockChain::new(
            PAGE,
            key.domain_digest(),
            &toks,
        ));
        CachedPrefix {
            key,
            slot,
            page_base: i64::from(ids[0]),
            pages: ids,
            lease: Some(lease),
            stored_pages: pages,
            page_count: pages,
            snapshot_pages: 0..0,
            in_use: false,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: None,
            seq,
            last_used: seq,
            last_active_ms: 0,
            arm: StateArm::Speculative,
            chain: Some(chain),
            link: Some(ChainLink {
                parent: None,
                reply: false,
                stored_alloc: 1,
                stored_turns: 1,
                had_child: false,
                shared_or_forked: false,
                reused: true,
            }),
            writer: Some((0, seq as i64)),
        }
    };

    let shallow = make_resident(10, SHALLOW_PAGES, 1);
    let shallow_pages = shallow.pages.clone();
    let deep = make_resident(11, DEEP_PAGES, 2);
    serving.cached.push_back(shallow);
    serving.cached.push_back(deep);

    let child_chain =
        crate::session_cache::BlockChain::new(PAGE, child_key.domain_digest(), &child_tokens);

    // Healthy deep ancestor wins normally.
    assert_eq!(
        serving
            .find_resident_reattach_parent(
                &child_key,
                StateArm::Speculative,
                Some(&child_chain),
                CHILD_PAGES
            )
            .map(|(slot, _)| slot),
        Some(11)
    );

    // 1. Non-empty `snapshot_pages` makes deep ancestor ineligible -> falls back to shallow (slot 10).
    serving.cached[1].snapshot_pages = 0..1;
    assert_eq!(
        serving.find_resident_reattach_parent(
            &child_key,
            StateArm::Speculative,
            Some(&child_chain),
            CHILD_PAGES
        ),
        Some((10, shallow_pages.clone()))
    );
    serving.cached[1].snapshot_pages = 0..0;

    // 2. `row_reuse_inflight` makes deep ancestor ineligible -> falls back to shallow (slot 10).
    serving.cached[1].row_reuse_inflight = true;
    assert_eq!(
        serving.find_resident_reattach_parent(
            &child_key,
            StateArm::Speculative,
            Some(&child_chain),
            CHILD_PAGES
        ),
        Some((10, shallow_pages.clone()))
    );
    serving.cached[1].row_reuse_inflight = false;

    // 3. `in_use && !may_share_reader()` (e.g., `in_use` with `row_reuse_inflight` or `snapshot_pages`)
    //    is rejected consistently; meanwhile `in_use && may_share_reader()` stays eligible.
    serving.cached[1].in_use = true;
    assert!(serving.cached[1].may_share_reader());
    assert_eq!(
        serving
            .find_resident_reattach_parent(
                &child_key,
                StateArm::Speculative,
                Some(&child_chain),
                CHILD_PAGES
            )
            .map(|(slot, _)| slot),
        Some(11)
    );
    // Mark shallow ineligible too and verify `None` is returned cleanly.
    serving.cached[0].row_reuse_inflight = true;
    serving.cached[1].snapshot_pages = 0..2;
    assert_eq!(
        serving.find_resident_reattach_parent(
            &child_key,
            StateArm::Speculative,
            Some(&child_chain),
            CHILD_PAGES
        ),
        None
    );
}

#[test]
fn transient_delta_pin_does_not_permanently_mark_private_ancestor_shared_or_forked() {
    use crate::serve::tests::{replay_serving, test_boot};

    const PAGE: usize = 16;
    const BASE_PAGES: usize = 4;
    const SLOT: i64 = 9;

    let boot = test_boot(0x82, PAGE as u32);
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = PAGE;
    serving.prefix_boot = Some(boot.clone());
    let pool = ember_core::PagePool::new(32);
    let lease = pool.lease(BASE_PAGES).expect("lease");
    let ids: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
    let toks: Vec<u32> = (0..(BASE_PAGES * PAGE) as u32).collect();

    // Private linear ancestor already `in_use` by one active reader (`shared_or_forked == false`).
    serving.cached.push_back(CachedPrefix {
        key: boot.key(
            toks,
            RenderIdentity {
                style: 0,
                thinking: false,
            },
        ),
        slot: SLOT,
        page_base: i64::from(ids[0]),
        pages: ids,
        lease: Some(lease),
        stored_pages: BASE_PAGES,
        page_count: BASE_PAGES,
        snapshot_pages: 0..0,
        in_use: true,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: None,
        seq: 1,
        last_used: 1,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: None,
        link: Some(ChainLink {
            parent: None,
            reply: false,
            stored_alloc: 1,
            stored_turns: 1,
            had_child: false,
            shared_or_forked: false,
            reused: true,
        }),
        writer: Some((0, 1)),
    });

    assert!(serving.pin_resident_parent(SLOT));
    let pinned = serving.cached.iter().find(|e| e.slot == SLOT).unwrap();
    assert!(pinned.in_use);
    assert_eq!(pinned.shared_readers, 1);
    assert!(
        !pinned.is_shared_or_forked(),
        "transient delta restore pin must not flip a private linear ancestor to shared_or_forked"
    );

    serving.release_pinned_parent(Some(SLOT));
    let released = serving.cached.iter().find(|e| e.slot == SLOT).unwrap();
    assert!(released.in_use);
    assert_eq!(released.shared_readers, 0);
    assert!(!released.is_shared_or_forked());
}

#[test]
fn rejected_full_reattach_rollback_only_clears_still_owned_lease_pages() {
    use crate::serve::tests::{replay_serving, test_boot};

    const PAGE: usize = 16;
    const SHARED_PAGES: usize = 4;
    const TAIL_PAGES: usize = 3;
    const TOTAL_PAGES: usize = SHARED_PAGES + TAIL_PAGES;
    const HEAD_SLOT: i64 = 7;
    const CHILD_SLOT: i64 = 12;

    let mut boot = test_boot(0x83, PAGE as u32);
    boot.capacity_pages = Some(64);
    let mut serving = replay_serving(false, &[], false);
    serving.hygiene = KvHygiene::Strict;
    serving.page_tokens = PAGE;
    serving.prefix_boot = Some(boot.clone());
    serving.kv_planes = vec![KvPlane {
        va: 0x1000,
        page_bytes: 64,
        pages: 64,
        ..Default::default()
    }];
    let pool = ember_core::PagePool::new(64);
    serving.kv_pool = Some(pool.clone());
    serving.host_tier = HostTier::with_bound(8 << 20);

    // 1. Unit invariant on `lease_clear_ids`: once a lease is split or freed,
    //    `lease_clear_ids` never yields ids already returned to `PagePool`.
    let mut split_test = pool.lease(5).expect("split test lease");
    let expected_all: Vec<i32> = split_test.pages().iter().map(|&p| p as i32).collect();
    assert_eq!(Serving::lease_clear_ids(&split_test).unwrap(), expected_all);
    let prefix = split_test.split_prefix(2).expect("split prefix");
    assert_eq!(
        Serving::lease_clear_ids(&prefix).unwrap(),
        expected_all[..2]
    );
    assert_eq!(
        Serving::lease_clear_ids(&split_test).unwrap(),
        expected_all[2..]
    );
    drop(prefix);
    split_test.free().expect("free remainder");
    assert!(
        Serving::lease_clear_ids(&split_test).unwrap().is_empty(),
        "freed lease must report zero clear ids"
    );

    // 2. End-to-end rejected `Full` re-attach where `lease` is shorter than
    //    `ids_i32.len()` (triggering `LeaseTooShort` after splitting `prefix_share`
    //    in `publish_fenced_host_restore`): must NOT fall back to standalone
    //    insertion with a truncated lease, and must return every owned page cleanly.
    let shared_tokens: Vec<u32> = (0..(SHARED_PAGES * PAGE) as u32).collect();
    let head_lease = pool.lease(SHARED_PAGES).expect("head lease");
    let head_pages: Vec<i32> = head_lease.pages().iter().map(|&p| p as i32).collect();
    let head_key = boot.key(
        shared_tokens.clone(),
        RenderIdentity {
            style: 0,
            thinking: false,
        },
    );
    let head_chain = std::sync::Arc::new(crate::session_cache::BlockChain::new(
        PAGE,
        head_key.domain_digest(),
        &shared_tokens,
    ));
    serving.cached.push_back(CachedPrefix {
        key: head_key,
        slot: HEAD_SLOT,
        page_base: i64::from(head_pages[0]),
        pages: head_pages,
        lease: Some(head_lease),
        stored_pages: SHARED_PAGES,
        page_count: SHARED_PAGES,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: None,
        seq: 1,
        last_used: 1,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: Some(head_chain),
        link: Some(ChainLink {
            parent: None,
            reply: false,
            stored_alloc: 1,
            stored_turns: 1,
            had_child: false,
            shared_or_forked: true,
            reused: true,
        }),
        writer: Some((0, 1)),
    });

    let mut full_tokens = shared_tokens;
    full_tokens.extend((0..(TAIL_PAGES * PAGE) as u32).map(|x| 600_000 + x));
    let full_key = boot.key(
        full_tokens.clone(),
        RenderIdentity {
            style: 0,
            thinking: false,
        },
    );
    let full_chain = std::sync::Arc::new(crate::session_cache::BlockChain::new(
        PAGE,
        full_key.domain_digest(),
        &full_tokens,
    ));
    let origin = [0x99; 32];
    let meta = CachedPrefix {
        key: full_key,
        slot: 0,
        page_base: 0,
        pages: Vec::new(),
        lease: None,
        stored_pages: TOTAL_PAGES,
        page_count: TOTAL_PAGES,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: Some(origin),
        seq: 2,
        last_used: 2,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: Some(full_chain),
        link: Some(ChainLink {
            parent: None,
            reply: false,
            stored_alloc: 0,
            stored_turns: 0,
            had_child: false,
            shared_or_forked: false,
            reused: true,
        }),
        writer: Some((1, 2)),
    };
    let image = HostImage::test_payload(vec![0x55; TOTAL_PAGES + 1], vec![1], PAGE as u32, 1)
        .expect("full image");
    let id = serving.host_tier.test_insert(origin, meta, image);
    let mut pending = serving.test_build_pending_host_restore(id, -1, CHILD_SLOT, true);
    // Simulate a truncated tail lease so `insert_checkpoint` rejects with
    // `LeaseTooShort` while `prefix_share` owns only the prefix pages.
    let dropped_tail = pending.lease.split_prefix(1).expect("shrink lease");
    let abandoned_tail_id = dropped_tail.pages()[0] as i32;
    let expected_still_owned: Vec<i32> = pending.lease.pages().iter().map(|&p| p as i32).collect();
    drop(dropped_tail);
    assert_eq!(pending.lease.len(), TOTAL_PAGES - 1);

    #[derive(Default)]
    struct MockKvClearDevice {
        clears: std::sync::Mutex<Vec<(u64, usize)>>,
        fences: std::sync::Mutex<Vec<u64>>,
        fail_clear: bool,
    }

    impl crate::session::KvClearDevice for MockKvClearDevice {
        fn clear_bytes(&self, va: u64, len: usize) -> Result<()> {
            if self.fail_clear {
                anyhow::bail!("injected strict clear failure");
            }
            self.clears.lock().unwrap().push((va, len));
            Ok(())
        }

        fn fence_stream(&self, stream: u64) -> Result<()> {
            self.fences.lock().unwrap().push(stream);
            Ok(())
        }
    }

    serving.stream = 42;
    let mock_clear = MockKvClearDevice::default();
    let cleared_before = serving.pages_cleared_on_reuse;
    assert!(!serving.publish_fenced_host_restore_with(pending, Some(&mock_clear)));
    assert_eq!(
        serving.pages_cleared_on_reuse - cleared_before,
        (TOTAL_PAGES - 1) as u64,
        "strict rollback must clear only the still-owned lease pages, never already-returned ids"
    );
    // `strict_clear_ids_with` coalesces contiguous page runs into single memsets;
    // expand every recorded `(va, len)` clear back to exact page ids to prove
    // only the still-owned lease pages were cleared (never `abandoned_tail_id`).
    let recorded_clears = mock_clear.clears.lock().unwrap().clone();
    assert!(!recorded_clears.is_empty());
    let mut cleared_ids = Vec::new();
    for &(va, len) in &recorded_clears {
        assert!(va >= 0x1000 && (va - 0x1000) % 64 == 0);
        assert!(len > 0 && len % 64 == 0);
        let first_id = ((va - 0x1000) / 64) as i32;
        let count = (len / 64) as i32;
        for off in 0..count {
            cleared_ids.push(first_id + off);
        }
    }
    let mut expected_sorted = expected_still_owned.clone();
    expected_sorted.sort_unstable();
    cleared_ids.sort_unstable();
    assert_eq!(
        cleared_ids, expected_sorted,
        "production strict_clear_ids_with must clear exact plane VAs for still-owned lease pages only"
    );
    assert!(
        !cleared_ids.contains(&abandoned_tail_id),
        "already-returned tail page id must never be cleared on rollback"
    );
    assert_eq!(
        *mock_clear.fences.lock().unwrap(),
        vec![42, 0, 42, 0],
        "production strict_clear_ids_with must fence serving stream (42) before and default stream (0) after both prefix_share and remaining tail rollbacks"
    );
    assert_eq!(
        pool.free_pages(),
        64 - SHARED_PAGES,
        "all restore pages must return cleanly to PagePool on rejected re-attach"
    );
    assert!(
        !serving.cached.iter().any(|e| e.slot == CHILD_SLOT),
        "rejected re-attach must not publish a partial child entry"
    );

    // Clear failure must NOT inflate `pages_cleared_on_reuse` and must still
    // release the lease cleanly.
    let failing_clear = MockKvClearDevice {
        fail_clear: true,
        ..Default::default()
    };
    let lease_for_err = pool.lease(2).expect("lease for failed clear");
    let cleared_before_err = serving.pages_cleared_on_reuse;
    serving.rollback_fresh_lease_with(lease_for_err, Some(&failing_clear));
    assert_eq!(
        serving.pages_cleared_on_reuse, cleared_before_err,
        "failed strict_clear_ids_with must not increment pages_cleared_on_reuse"
    );
    assert_eq!(
        pool.free_pages(),
        64 - SHARED_PAGES,
        "lease must still drop cleanly when strict clear fails"
    );
}

#[test]
fn pending_origin_dedupe_and_committed_full_delta_base_tightening() {
    use crate::serve::tests::{replay_serving, test_boot};

    const PAGE: usize = 16;
    const BASE_PAGES: usize = 4;
    const TAIL_PAGES: usize = 2;

    let mut boot = test_boot(0x91, PAGE as u32);
    boot.capacity_pages = Some(64);
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = PAGE;
    serving.prefix_boot = Some(boot.clone());
    let pool = ember_core::PagePool::new(64);
    serving.kv_pool = Some(pool.clone());
    serving.host_tier = HostTier::with_bound(8 << 20);

    let base_tokens: Vec<u32> = (0..(BASE_PAGES * PAGE) as u32).collect();
    let mut full_tokens = base_tokens.clone();
    full_tokens.extend((0..(TAIL_PAGES * PAGE) as u32).map(|x| 700_000 + x));

    let base_origin = [0xA1; 32];
    let delta_origin = [0xA2; 32];
    let render = RenderIdentity {
        style: 0,
        thinking: false,
    };
    let base_key = boot.key(base_tokens.clone(), render);
    let base_chain = Arc::new(crate::session_cache::BlockChain::new(
        PAGE,
        base_key.domain_digest(),
        &base_tokens,
    ));
    let base_meta = CachedPrefix {
        key: base_key,
        slot: 0,
        page_base: 0,
        pages: Vec::new(),
        lease: None,
        stored_pages: BASE_PAGES,
        page_count: BASE_PAGES,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: Some(base_origin),
        seq: 1,
        last_used: 1,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: Some(base_chain),
        link: Some(ChainLink {
            parent: None,
            reply: false,
            stored_alloc: 1,
            stored_turns: 1,
            had_child: false,
            shared_or_forked: false,
            reused: false,
        }),
        writer: Some((1, 1)),
    };

    // 1. Shadow pre-parked `Full` base satisfies `has_full_origin` (retention)
    //    but NOT `has_committed_full_origin` (Note 6: new delta selection and
    //    pre-park promotion require committed `records` or `pending`).
    let pre_img =
        HostImage::test_payload(vec![0x11; BASE_PAGES + 1], vec![1], PAGE as u32, 1).unwrap();
    serving.host_tier.push_preparked(PreparkedEntry {
        seq: 99,
        record: HostRecord {
            id: 0,
            origin: base_origin,
            meta: stripped_meta(&base_meta, base_origin),
            image: Arc::new(pre_img),
            pages_kind: RecordPages::Full,
            backing_key: None,
            peer_sourced: false,
            session: None,
        },
    });
    assert!(serving.host_tier.has_full_origin(base_origin));
    assert!(!serving.host_tier.has_committed_full_origin(base_origin));

    // A pre-parked Delta whose base is only in `preparked` (and not resident on
    // GPU) must be rejected by `try_promote_preparked_victim`.
    let full_key = boot.key(full_tokens.clone(), render);
    let full_chain = Arc::new(crate::session_cache::BlockChain::new(
        PAGE,
        full_key.domain_digest(),
        &full_tokens,
    ));
    let delta_entry = CachedPrefix {
        key: full_key,
        slot: 5,
        page_base: 0,
        pages: Vec::new(),
        lease: None,
        stored_pages: BASE_PAGES + TAIL_PAGES,
        page_count: BASE_PAGES + TAIL_PAGES,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: Some(delta_origin),
        seq: 2,
        last_used: 2,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: Some(full_chain),
        link: Some(ChainLink {
            parent: None,
            reply: false,
            stored_alloc: 1,
            stored_turns: 1,
            had_child: false,
            shared_or_forked: false,
            reused: false,
        }),
        writer: Some((1, 2)),
    };
    let delta_img =
        HostImage::test_payload(vec![0x22; TAIL_PAGES + 1], vec![1], PAGE as u32, 1).unwrap();
    serving.host_tier.push_preparked(PreparkedEntry {
        seq: 2,
        record: HostRecord {
            id: 0,
            origin: delta_origin,
            meta: stripped_meta(&delta_entry, delta_origin),
            image: Arc::new(delta_img),
            pages_kind: RecordPages::Delta {
                base_origin,
                base_span: BASE_PAGES * PAGE,
                base_pages: BASE_PAGES,
            },
            backing_key: None,
            peer_sourced: false,
            session: None,
        },
    });
    assert!(
        !serving.try_promote_preparked_victim(&delta_entry, delta_origin, &[], None, None),
        "pre-parked delta must not promote when its Full base exists only as a shadow pre-park"
    );

    // 2. Pending-inclusive dedupe (Note 2): moving `base_origin` into `pending`
    //    satisfies `has_pending_origin`, `has_pending_full_origin`, and
    //    `has_committed_full_origin`, preventing redundant D2H parks while in flight.
    let base_img2 =
        HostImage::test_payload(vec![0x33; BASE_PAGES + 1], vec![1], PAGE as u32, 1).unwrap();
    let id = serving
        .host_tier
        .test_insert(base_origin, base_meta, base_img2);
    serving.test_seed_queued_host_restore(id, 4);
    assert!(serving.host_tier.has_pending_origin(base_origin));
    assert!(serving.host_tier.has_pending_full_origin(base_origin));
    assert!(serving.host_tier.has_committed_full_origin(base_origin));
}

#[test]
fn stage_b_cross_rank_dpep_shared_lookup_rebind_zero_copy_and_isolation() {
    use crate::prefix_cache::ContentDigest;
    use crate::serve::tests::{replay_serving, test_boot};

    const PAGE: usize = 16;
    const PAGES: usize = 4;
    const ROW_BYTES: usize = 32;
    const PLANE_BYTES: u64 = 64;

    let shared = Arc::new(SharedHostTier::new());
    let render = RenderIdentity {
        style: 0,
        thinking: false,
    };

    // Build two DP-EP ranks with identical signed `world_domain_digest` but
    // DIFFERENT per-rank mapped `weights` digests (matching EP expert shards).
    let mut boot_r0 = test_boot(0xA4, PAGE as u32);
    boot_r0.capacity_pages = Some(64);
    boot_r0.weights = Some(ContentDigest::new([0x10; 32]));

    let mut boot_r1 = test_boot(0xA4, PAGE as u32);
    boot_r1.capacity_pages = Some(64);
    boot_r1.weights = Some(ContentDigest::new([0x20; 32]));
    assert_eq!(
        boot_r0.world_domain_digest(render),
        boot_r1.world_domain_digest(render)
    );
    assert!(
        !boot_r0
            .key(Vec::new(), render)
            .same_domain(&boot_r1.key(Vec::new(), render)),
        "per-rank mapped weights must differ to prove cross-rank key + BlockChain rebinding"
    );

    let make_rank = |rank: usize, boot: &PrefixBoot| {
        let mut s = replay_serving(false, &[], false);
        s.rank = rank;
        s.page_tokens = PAGE;
        s.prefix_boot = Some(boot.clone());
        s.kv_planes = vec![KvPlane {
            va: 0x1000,
            page_bytes: PLANE_BYTES,
            pages: 64,
            ..Default::default()
        }];
        s.kv_pool = Some(ember_core::PagePool::new(64));
        s.host_tier = HostTier::with_bound(8 << 20);
        s.host_tier.attach_shared(Arc::clone(&shared));
        s
    };

    let mut rank0 = make_rank(0, &boot_r0);
    let mut rank1 = make_rank(1, &boot_r1);

    let tokens: Vec<u32> = (0..(PAGES * PAGE) as u32).map(|x| 900 + x).collect();
    let origin = [0xC1; 32];
    let key_r0 = boot_r0.key(tokens.clone(), render);
    let chain_r0 = Arc::new(crate::session_cache::BlockChain::new(
        PAGE,
        key_r0.domain_digest(),
        &tokens,
    ));
    let meta_r0 = CachedPrefix {
        key: key_r0,
        slot: 0,
        page_base: 0,
        pages: Vec::new(),
        lease: None,
        stored_pages: PAGES,
        page_count: PAGES,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: Some(origin),
        seq: 1,
        last_used: 1,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: Some(chain_r0),
        link: Some(ChainLink {
            parent: None,
            reply: false,
            stored_alloc: 1,
            stored_turns: 1,
            had_child: false,
            shared_or_forked: true,
            reused: true,
        }),
        writer: Some((0, 1)),
    };
    let bk_r0 = rank0
        .entry_backing_key(&meta_r0, ROW_BYTES)
        .expect("rank 0 backing key");
    let img_r0 = HostImage::test_payload(
        vec![0x77; PAGES * PLANE_BYTES as usize + ROW_BYTES],
        vec![PLANE_BYTES],
        PAGE as u32,
        ROW_BYTES,
    )
    .expect("rank 0 host image");
    let _local_id = rank0.host_tier.test_insert_with_kind(
        origin,
        meta_r0,
        img_r0,
        RecordPages::Full,
        Some(bk_r0),
    );
    assert_eq!(
        shared.len(),
        1,
        "rank 0 park must publish into SharedHostTier"
    );

    // 1. Rank 1 syncs from SharedHostTier and sees the peer candidate rebound
    //    to Rank 1's local mapped-weights key & BlockChain domain digest.
    rank1.sync_shared_host_tier_with_row_bytes(ROW_BYTES);
    let gen_after_first = rank1.host_tier.shared_synced_gen;
    rank1.sync_shared_host_tier_with_row_bytes(ROW_BYTES);
    assert_eq!(
        rank1.host_tier.shared_synced_gen, gen_after_first,
        "steady-state sync must hit O(1) generation fast path"
    );

    let (peer_id, peer_meta) = rank1
        .host_candidates()
        .next()
        .expect("rank 1 must discover rank 0's parked checkpoint via SharedHostTier");
    assert_ne!(peer_id & PEER_CANDIDATE_ID_BIT, 0);
    assert_eq!(peer_meta.host_origin, Some(origin));
    let expected_r1_key = boot_r1.key(tokens.clone(), render);
    assert!(
        peer_meta.key.same_domain(&expected_r1_key),
        "rebound peer meta must match rank 1's local PrefixBoot domain"
    );
    let expected_r1_chain =
        crate::session_cache::BlockChain::new(PAGE, expected_r1_key.domain_digest(), &tokens);
    assert_eq!(
        peer_meta.chain.as_ref().unwrap().hashes(),
        expected_r1_chain.hashes(),
        "rebound peer BlockChain must match rank 1's domain_digest"
    );
    assert!(
        Arc::ptr_eq(
            &rank0.host_tier.records[0].image,
            &rank1.host_tier.shared_candidates[0].entry.image
        ),
        "peer candidate must share the exact Arc<HostImage> zero-copy"
    );
    assert_eq!(
        rank1.host_candidate_bytes(peer_id),
        Some(rank0.host_tier.records[0].image_bytes())
    );

    // 2. End-to-end peer restore on Rank 1 commits cleanly WITHOUT duplicating
    //    host DRAM into Rank 1's local `records` while Rank 0 still owns it.
    let pending = rank1.test_build_pending_host_restore(peer_id, 2, 9, true);
    assert!(rank1.publish_fenced_host_restore(pending));
    assert_eq!(rank1.host_tier.peer_restored, 1);
    assert_eq!(rank1.host_tier.restored, 1);
    assert_eq!(rank1.host_tier.inflight_bytes, 0);
    assert!(
        rank1.host_tier.records.is_empty(),
        "peer restore must not duplicate host DRAM into rank 1 while rank 0 backs it"
    );
    assert!(
        rank1
            .cached
            .iter()
            .any(|e| e.slot == 9 && e.host_origin == Some(origin)),
        "rank 1 must publish the restored checkpoint into its GPU cache"
    );

    // 3. Failed peer restore rollback (both upload cancellation via
    //    `return_taken_pending` and rejected publish) clears `inflight_bytes`
    //    without inserting a peer clone into Rank 1's local `records`.
    let failed_pending = rank1.test_build_pending_host_restore(peer_id, 3, 10, false);
    assert!(rank1.host_tier.inflight_bytes > 0);
    rank1.return_taken_pending(failed_pending, "failed");
    assert_eq!(rank1.host_tier.inflight_bytes, 0);
    assert!(rank1.host_tier.records.is_empty());

    let mut rejected_pending = rank1.test_build_pending_host_restore(peer_id, 3, 10, true);
    let _short = rejected_pending
        .lease
        .split_prefix(1)
        .expect("shrink lease");
    assert!(!rank1.publish_fenced_host_restore(rejected_pending));
    assert_eq!(rank1.host_tier.inflight_bytes, 0);
    assert!(rank1.host_tier.records.is_empty());

    // 4. Owner eviction mid-restore: if Rank 0 drops its record while Rank 1
    //    has an in-flight peer restore, Rank 1 completes safely from its
    //    `Arc<HostImage>` and adopts ownership into Rank 1's `records` + `shared`.
    let mid_flight = rank1.test_build_pending_host_restore(peer_id, 4, 11, true);
    let evicted = rank0
        .host_tier
        .remove_record_at(0)
        .expect("evict on rank 0");
    rank0.host_tier.recycle_record(evicted);
    assert_eq!(
        shared.len(),
        0,
        "evicting sole owner must immediately clear SharedHostTier"
    );
    assert!(rank1.publish_fenced_host_restore(mid_flight));
    assert_eq!(rank1.host_tier.peer_restored, 2);
    assert_eq!(
        rank1.host_tier.records.len(),
        1,
        "rank 1 must adopt local ownership when original owner evicted mid-restore"
    );
    assert_eq!(
        shared.len(),
        1,
        "adopted record must re-publish to SharedHostTier under rank 1"
    );

    // 5. Cross-package / cross-config / cross-tenant isolation:
    //    - A rank on a different package (`content_id` 0xB5 != 0xA4) must see 0 peers.
    //    - A rank with different plane widths (128 != 64) must see 0 peers.
    let mut boot_other_pkg = test_boot(0xB5, PAGE as u32);
    boot_other_pkg.capacity_pages = Some(64);
    let mut rank2_other_pkg = make_rank(2, &boot_other_pkg);
    rank2_other_pkg.sync_shared_host_tier_with_row_bytes(ROW_BYTES);
    assert_eq!(
        rank2_other_pkg.host_candidates().count(),
        0,
        "cross-package rank must never see peers with mismatched world_domain_digest"
    );
    assert_eq!(
        rank2_other_pkg.host_tier.shared_stats().rejected_peers,
        1,
        "mismatched package entry must be counted in rejected_peers"
    );

    let mut rank3_other_plane = make_rank(3, &boot_r1);
    rank3_other_plane.kv_planes[0].page_bytes = 128;
    rank3_other_plane.sync_shared_host_tier_with_row_bytes(ROW_BYTES);
    assert_eq!(
        rank3_other_plane.host_candidates().count(),
        0,
        "cross-geometry rank must never see peers with mismatched deployment_config_digest"
    );
    assert_eq!(
        rank3_other_plane.host_tier.shared_stats().rejected_peers,
        1,
        "mismatched plane-width entry must be counted in rejected_peers"
    );

    // 6. Teardown unregisters owner rank cleanly (zero leaked SharedHostTier entries).
    drop(rank1);
    assert_eq!(
        shared.len(),
        0,
        "dropping owning HostTier must unregister its entries from SharedHostTier"
    );
}

#[test]
fn shared_tier_for_world_gates_strictly_on_dp_attention_degree_gt_1() {
    use crate::rank_group::RankWorld;
    use ember_core::ParallelismContract;
    use std::time::Duration;

    let tp4 = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
        .expect("4-rank TP world");
    assert!(
        shared_tier_for_world(&tp4).is_none(),
        "TP4 world must never attach cross-rank shared host tier"
    );

    let dp4 = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
        .expect("4-rank DP-EP world");
    dp4.install_parallelism(
        ParallelismContract::dp_ep(
            4,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .expect("DP4-EP4 contract"),
    )
    .expect("install DP4-EP4");
    let t_a = shared_tier_for_world(&dp4).expect("DP4-EP4 world must attach SharedHostTier");
    let t_b = shared_tier_for_world(&dp4).expect("same DP4-EP4 world must return same instance");
    assert!(
        Arc::ptr_eq(&t_a, &t_b),
        "all ranks in one DP4-EP4 world must share one SharedHostTier"
    );
}

#[test]
fn stage_c_same_rank_instance_owner_ids_do_not_clobber_on_drop() {
    use crate::serve::tests::{replay_serving, test_boot};

    const PAGE: usize = 16;
    const PAGES: usize = 2;
    const ROW_BYTES: usize = 32;
    const PLANE_BYTES: u64 = 64;

    let shared = Arc::new(SharedHostTier::new());
    let render = RenderIdentity {
        style: 0,
        thinking: false,
    };
    let mut boot = test_boot(0xD1, PAGE as u32);
    boot.capacity_pages = Some(64);

    let make_rank0 = || {
        let mut s = replay_serving(false, &[], false);
        s.rank = 0;
        s.page_tokens = PAGE;
        s.prefix_boot = Some(boot.clone());
        s.kv_planes = vec![KvPlane {
            va: 0x1000,
            page_bytes: PLANE_BYTES,
            pages: 64,
            ..Default::default()
        }];
        s.kv_pool = Some(ember_core::PagePool::new(64));
        s.host_tier = HostTier::with_bound(8 << 20);
        s.host_tier.attach_shared(Arc::clone(&shared));
        s
    };

    let mut inst_a = make_rank0();
    let mut inst_b = make_rank0();
    assert_ne!(
        inst_a.host_tier.owner_id, inst_b.host_tier.owner_id,
        "each HostTier instance must receive a distinct owner_id even when rank == 0"
    );

    let tokens: Vec<u32> = (0..(PAGES * PAGE) as u32).map(|x| 500 + x).collect();
    let origin = [0xD2; 32];
    let key = boot.key(tokens.clone(), render);
    let make_meta = || CachedPrefix {
        key: key.clone(),
        slot: 0,
        page_base: 0,
        pages: Vec::new(),
        lease: None,
        stored_pages: PAGES,
        page_count: PAGES,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: Some(origin),
        seq: 1,
        last_used: 1,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: Some(Arc::new(crate::session_cache::BlockChain::new(
            PAGE,
            key.domain_digest(),
            &tokens,
        ))),
        link: None,
        writer: Some((0, 1)),
    };
    let bk = inst_a
        .entry_backing_key(&make_meta(), ROW_BYTES)
        .expect("backing key");
    let make_img = || {
        HostImage::test_payload(
            vec![0x42; PAGES * PLANE_BYTES as usize + ROW_BYTES],
            vec![PLANE_BYTES],
            PAGE as u32,
            ROW_BYTES,
        )
        .expect("image")
    };

    inst_a.host_tier.test_insert_with_kind(
        origin,
        make_meta(),
        make_img(),
        RecordPages::Full,
        Some(bk),
    );
    inst_b.host_tier.test_insert_with_kind(
        origin,
        make_meta(),
        make_img(),
        RecordPages::Full,
        Some(bk),
    );
    assert_eq!(shared.len(), 1);

    // Dropping the first rank-0 instance must NOT withdraw the second rank-0
    // instance's shared-directory ownership.
    drop(inst_a);
    assert_eq!(
        shared.len(),
        1,
        "dropping one rank-0 HostTier must preserve a sibling rank-0 instance's shared slot"
    );
    drop(inst_b);
    assert_eq!(
        shared.len(),
        0,
        "dropping the final owner must clean up the shared slot"
    );
}

#[test]
fn stage_c_sync_shared_host_tier_wrapper_and_prefix_eligible_with_tokens_admission() {
    use crate::prefix_cache::{ContentDigest, ContinuationMode};
    use crate::rank_group::RankWorld;
    use crate::serve::cache::prefix_eligible_with_tokens;
    use crate::serve::tests::{replay_serving, test_boot};
    use ember_core::ParallelismContract;
    use std::time::Duration;

    const PAGE: usize = 16;
    const PAGES: usize = 4;
    const ROW_BYTES: usize = 32;
    const PLANE_BYTES: u64 = 64;

    let dp4 = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
        .expect("4-rank DP-EP world");
    dp4.install_parallelism(
        ParallelismContract::dp_ep(
            4,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .expect("DP4-EP4 contract"),
    )
    .expect("install DP4-EP4");

    let mut plan_with_state_pool = crate::serve::tests::replay_plan();
    plan_with_state_pool
        .buffers
        .push(ember_core::plan::BufferBinding {
            name: "state_pool".to_string(),
            capacity: (8 * ROW_BYTES) as u64,
            dtype: "uint8".to_string(),
            shape: vec![8, ROW_BYTES as u64],
            device: None,
            offset: Some(0),
            arena_selector: None,
        });
    let plan_without_state_pool = crate::serve::tests::replay_plan();

    let render = RenderIdentity {
        style: 0,
        thinking: false,
    };
    let make_boot = |weight_byte: u8| {
        let mut b = test_boot(0xE1, PAGE as u32);
        b.capacity_pages = Some(64);
        b.weights = Some(ContentDigest::new([weight_byte; 32]));
        b
    };

    let make_rank = |rank: usize, weight_byte: u8, vote_scope: bool, plan: ember_core::LoadPlan| {
        let boot = make_boot(weight_byte);
        let mut s = replay_serving(false, &[], false);
        s.rank = rank;
        s.page_tokens = PAGE;
        s.prefix_boot = Some(boot);
        s.kv_planes = vec![KvPlane {
            va: 0x1000,
            page_bytes: PLANE_BYTES,
            pages: 64,
            ..Default::default()
        }];
        s.kv_pool = Some(ember_core::PagePool::new(64));
        s.host_tier = HostTier::new(vote_scope);
        s.host_tier.bound = Some(8 << 20);
        s.test_world = Some(Arc::clone(&dp4));
        s.plan_override = Some(plan);
        s
    };

    let mut rank0 = make_rank(0, 0x10, true, plan_with_state_pool.clone());
    let mut rank1_no_vote = make_rank(1, 0x20, false, plan_with_state_pool.clone());
    let mut rank2_no_pool = make_rank(2, 0x30, true, plan_without_state_pool);
    let mut rank3 = make_rank(3, 0x40, true, plan_with_state_pool);

    // Lazily attach Rank 0 through the production `Serving::sync_shared_host_tier()`
    // wrapper, then park a shared-head checkpoint on Rank 0.
    rank0.sync_shared_host_tier();
    assert!(
        rank0.host_tier.shared.is_some(),
        "production sync_shared_host_tier wrapper must lazily attach SharedHostTier on DP4-EP4"
    );

    let tokens: Vec<u32> = (0..(PAGES * PAGE) as u32).map(|x| 1200 + x).collect();
    let origin = [0xE2; 32];
    let boot0 = rank0.prefix_boot.clone().unwrap();
    let key0 = boot0.key(tokens.clone(), render);
    let meta0 = CachedPrefix {
        key: key0.clone(),
        slot: 0,
        page_base: 0,
        pages: Vec::new(),
        lease: None,
        stored_pages: PAGES,
        page_count: PAGES,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: Some(origin),
        seq: 1,
        last_used: 1,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: Some(Arc::new(crate::session_cache::BlockChain::new(
            PAGE,
            key0.domain_digest(),
            &tokens,
        ))),
        link: Some(ChainLink {
            parent: None,
            reply: false,
            stored_alloc: 1,
            stored_turns: 1,
            had_child: false,
            shared_or_forked: true,
            reused: true,
        }),
        writer: Some((0, 1)),
    };
    let bk0 = rank0.entry_backing_key(&meta0, ROW_BYTES).expect("bk0");
    let img0 = HostImage::test_payload(
        vec![0x66; PAGES * PLANE_BYTES as usize + ROW_BYTES],
        vec![PLANE_BYTES],
        PAGE as u32,
        ROW_BYTES,
    )
    .expect("img0");
    rank0
        .host_tier
        .test_insert_with_kind(origin, meta0, img0, RecordPages::Full, Some(bk0));

    // Gate checks on `Serving::sync_shared_host_tier()`:
    rank1_no_vote.sync_shared_host_tier();
    assert!(
        rank1_no_vote.host_tier.shared.is_none()
            && rank1_no_vote.host_candidates().next().is_none(),
        "vote_scope == false must refuse SharedHostTier attach and sync"
    );
    rank2_no_pool.sync_shared_host_tier();
    assert!(
        rank2_no_pool.host_tier.shared.is_none()
            && rank2_no_pool.host_candidates().next().is_none(),
        "missing state_pool stride must return cleanly without attaching"
    );

    // Rank 3 syncs strictly through production `Serving::sync_shared_host_tier()`.
    rank3.sync_shared_host_tier();
    let stats3 = rank3.host_tier.shared_stats();
    assert_eq!(stats3.synced_peers, 1);
    assert_eq!(stats3.rejected_peers, 0);

    // Exercise the exact `cache_admit.rs:689-719` BlockChain prefilter +
    // `prefix_eligible_with_tokens` admission eligibility path on Rank 3's
    // rebound peer candidate.
    let mut prompt_ids = tokens.clone();
    prompt_ids.extend_from_slice(&[9999, 9998, 9997, 9996]);
    let boot3 = rank3.prefix_boot.as_ref().unwrap();
    let live_key3 = boot3.key(Vec::new(), render);
    let live_chain3 =
        crate::session_cache::BlockChain::new(PAGE, live_key3.domain_digest(), &prompt_ids);
    let exact = rank3.prefix_exact(true);

    let (peer_id, peer_meta) = rank3
        .host_candidates()
        .next()
        .expect("rank 3 must see rank 0 peer candidate via sync_shared_host_tier");
    assert_ne!(peer_id & PEER_CANDIDATE_ID_BIT, 0);

    let stored_blocks = peer_meta.chain.as_ref().unwrap().hashes();
    assert_eq!(
        live_chain3.hashes().get(stored_blocks.len() - 1),
        stored_blocks.last(),
        "rebound peer BlockChain must pass cache_admit's last-block prefilter on rank 3"
    );
    let eligible_span = prefix_eligible_with_tokens(
        peer_meta,
        &live_key3,
        &prompt_ids,
        prompt_ids.len(),
        PAGE,
        ContinuationMode::Mtp,
        false,
        exact,
    )
    .expect("rebound peer meta must pass production prefix_eligible_with_tokens on rank 3");
    assert_eq!(eligible_span, PAGES * PAGE);

    // Mismatched prompt must be rejected by `prefix_eligible_with_tokens`.
    let mut wrong_ids = prompt_ids.clone();
    wrong_ids[0] ^= 0xFFFF;
    assert!(
        prefix_eligible_with_tokens(
            peer_meta,
            &live_key3,
            &wrong_ids,
            wrong_ids.len(),
            PAGE,
            ContinuationMode::Mtp,
            false,
            exact,
        )
        .is_err(),
        "divergent prompt must fail prefix_eligible_with_tokens"
    );
}

#[test]
fn stage_c_peer_dedupe_delta_safety_inflight_claims_and_prepark_suppression() {
    use crate::serve::tests::{replay_serving, test_boot};

    const PAGE: usize = 16;
    const BASE_PAGES: usize = 4;
    const TAIL_PAGES: usize = 2;
    const TOTAL_PAGES: usize = BASE_PAGES + TAIL_PAGES;
    const ROW_BYTES: usize = 32;
    const PLANE_BYTES: u64 = 64;

    let shared = Arc::new(SharedHostTier::new());
    let render = RenderIdentity {
        style: 0,
        thinking: false,
    };
    let mut boot = test_boot(0xF1, PAGE as u32);
    boot.capacity_pages = Some(64);

    let make_rank = |rank: usize| {
        let mut s = replay_serving(false, &[], false);
        s.rank = rank;
        s.mtp = true;
        s.page_tokens = PAGE;
        s.slot_lo = 1;
        s.slot_hi = 16;
        s.prefix_boot = Some(boot.clone());
        s.kv_planes = vec![KvPlane {
            va: 0x1000,
            page_bytes: PLANE_BYTES,
            pages: 64,
            ..Default::default()
        }];
        s.kv_pool = Some(ember_core::PagePool::new(64));
        s.host_tier = HostTier::with_bound(8 << 20);
        s.host_tier.attach_shared(Arc::clone(&shared));
        s
    };

    let mut rank0 = make_rank(0);
    let mut rank1 = make_rank(1);
    let mut rank2 = make_rank(2);

    let base_tokens: Vec<u32> = (0..(BASE_PAGES * PAGE) as u32).map(|x| 2000 + x).collect();
    let mut full_tokens = base_tokens.clone();
    full_tokens.extend((0..(TAIL_PAGES * PAGE) as u32).map(|x| 9000 + x));
    let base_origin = [0xF2; 32];
    let full_origin = [0xF3; 32];

    let base_key = boot.key(base_tokens.clone(), render);
    let full_key = boot.key(full_tokens.clone(), render);
    let make_entry = |slot: i64,
                      seq: u64,
                      key: PackageIdentity,
                      pages_n: usize,
                      origin: [u8; 32],
                      pool: &ember_core::PagePool| {
        let lease = pool.lease(pages_n).expect("lease");
        let pages: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
        let chain = Arc::new(crate::session_cache::BlockChain::new(
            PAGE,
            key.domain_digest(),
            &key.prefix.tokens,
        ));
        CachedPrefix {
            key,
            slot,
            page_base: pages[0] as i64,
            pages,
            lease: Some(lease),
            stored_pages: pages_n,
            page_count: pages_n,
            snapshot_pages: 0..0,
            in_use: false,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: Some(origin),
            seq,
            last_used: seq,
            last_active_ms: 0,
            arm: StateArm::Speculative,
            chain: Some(chain),
            link: Some(ChainLink {
                parent: None,
                reply: false,
                stored_alloc: 1,
                stored_turns: 1,
                had_child: false,
                shared_or_forked: true,
                reused: true,
            }),
            writer: Some((0, seq as i64)),
        }
    };

    let delta_kind = RecordPages::Delta {
        base_origin,
        base_span: BASE_PAGES * PAGE,
        base_pages: BASE_PAGES,
    };

    let r0_full_entry = make_entry(
        1,
        1,
        full_key.clone(),
        TOTAL_PAGES,
        full_origin,
        rank0.kv_pool.as_ref().unwrap(),
    );
    let bk = rank0
        .entry_backing_key(&r0_full_entry, ROW_BYTES)
        .expect("bk");

    // 1. Peer `Delta` only: Rank 0 publishes a `Delta` for `full_origin`.
    //    - Rank 1 (NO local resident base) must NOT dedupe (would risk losing
    //      the checkpoint if Rank 0 evicts); `try_claim_or_dedupe_park` grants
    //      a claim and `select_prepark_candidate` still selects the entry.
    //    - Rank 2 (HAS compatible local resident base) safely deduplicates AND
    //      `select_prepark_candidate` skips redundant background D2H!
    let delta_img = HostImage::test_payload(
        vec![0x33; TAIL_PAGES * PLANE_BYTES as usize + ROW_BYTES],
        vec![PLANE_BYTES],
        PAGE as u32,
        ROW_BYTES,
    )
    .expect("delta img");
    rank0.host_tier.test_insert_with_kind(
        full_origin,
        stripped_meta(&r0_full_entry, full_origin),
        delta_img,
        delta_kind,
        Some(bk),
    );

    let r1_entry = make_entry(
        1,
        2,
        full_key.clone(),
        TOTAL_PAGES,
        full_origin,
        rank1.kv_pool.as_ref().unwrap(),
    );
    rank1.cached.push_back(r1_entry);
    assert!(
        rank1.select_prepark_candidate(ROW_BYTES).is_some(),
        "peer Delta without local resident base must NOT suppress pre-park"
    );
    let r1_claim = shared.try_claim_or_dedupe_park(
        rank1.host_tier.owner_id,
        bk,
        full_origin,
        RecordPages::Full,
        |base_span, base_pages| {
            has_compatible_resident_base(&rank1.cached, &rank1.cached[0], base_span, base_pages)
        },
    );
    assert!(
        r1_claim.is_some(),
        "peer Delta without local resident base must NOT suppress Full park on rank 1"
    );
    assert_eq!(shared.inflight_len(), 1);

    // 2. While Rank 1 holds an active in-flight `Full` PublishClaimGuard,
    //    Rank 2 (even without a local base) MUST dedupe lockstep D2H and skip
    //    pre-park!
    let r2_full_entry = make_entry(
        1,
        3,
        full_key.clone(),
        TOTAL_PAGES,
        full_origin,
        rank2.kv_pool.as_ref().unwrap(),
    );
    rank2.cached.push_back(r2_full_entry);
    assert!(
        shared
            .try_claim_or_dedupe_park(
                rank2.host_tier.owner_id,
                bk,
                full_origin,
                RecordPages::Full,
                |_, _| false,
            )
            .is_none(),
        "active peer Full PublishClaimGuard must suppress concurrent lockstep D2H on rank 2"
    );
    assert!(
        rank2.select_prepark_candidate(ROW_BYTES).is_none(),
        "active peer Full PublishClaimGuard must suppress shadow pre-park on rank 2"
    );

    // 3. Dropping Rank 1's claim on simulated D2H failure releases the in-flight
    //    claim cleanly so Rank 2 can claim (unless Rank 2 has a local resident
    //    base matching Rank 0's committed Delta).
    drop(r1_claim);
    assert_eq!(shared.inflight_len(), 0);

    let r2_base_entry = make_entry(
        2,
        4,
        base_key,
        BASE_PAGES,
        base_origin,
        rank2.kv_pool.as_ref().unwrap(),
    );
    rank2.cached.push_back(r2_base_entry);
    assert!(
        shared
            .try_claim_or_dedupe_park(
                rank2.host_tier.owner_id,
                bk,
                full_origin,
                RecordPages::Full,
                |base_span, base_pages| {
                    has_compatible_resident_base(
                        &rank2.cached,
                        &rank2.cached[0],
                        base_span,
                        base_pages,
                    )
                },
            )
            .is_none(),
        "peer Delta WITH compatible local resident base must safely deduplicate on rank 2"
    );
    // `r2_full_entry` (index 0) is skipped via peer Delta+resident-base dedupe,
    // so `select_prepark_candidate` skips index 0 and moves on to index 1 (`base_origin`).
    let selected = rank2.select_prepark_candidate(ROW_BYTES);
    assert_eq!(
        selected.map(|(_, o)| o),
        Some(base_origin),
        "select_prepark_candidate must skip peer-backed full_origin and select unbacked base_origin"
    );

    // 4. Unconditional claim (for a locally delta-anchored Full base) always
    //    grants a guard and deduplicates concurrent peers until dropped.
    let uncond = shared.claim_publish_unconditional(
        rank1.host_tier.owner_id,
        bk,
        base_origin,
        RecordPages::Full,
    );
    assert_eq!(shared.inflight_len(), 1);
    assert!(
        shared
            .try_claim_or_dedupe_park(
                rank2.host_tier.owner_id,
                bk,
                base_origin,
                RecordPages::Full,
                |_, _| false,
            )
            .is_none(),
        "unconditional Full claim must still deduplicate non-delta-anchored peers"
    );
    drop(uncond);
    assert_eq!(shared.inflight_len(), 0);
}

#[test]
fn stage_c_narrow_to_wide_four_rank_parallel_zero_copy_restore() {
    use crate::prefix_cache::ContentDigest;
    use crate::rank_group::RankWorld;
    use crate::serve::tests::{replay_serving, test_boot};
    use ember_core::ParallelismContract;
    use std::time::Duration;

    const PAGE: usize = 16;
    const PAGES: usize = 4;
    const ROW_BYTES: usize = 32;
    const PLANE_BYTES: u64 = 64;

    let dp4 = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
        .expect("4-rank DP-EP world");
    dp4.install_parallelism(
        ParallelismContract::dp_ep(
            4,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .expect("DP4-EP4 contract"),
    )
    .expect("install DP4-EP4");

    let mut plan = crate::serve::tests::replay_plan();
    plan.buffers.push(ember_core::plan::BufferBinding {
        name: "state_pool".to_string(),
        capacity: (8 * ROW_BYTES) as u64,
        dtype: "uint8".to_string(),
        shape: vec![8, ROW_BYTES as u64],
        device: None,
        offset: Some(0),
        arena_selector: None,
    });
    let render = RenderIdentity {
        style: 0,
        thinking: false,
    };

    let mut ranks: Vec<Serving> = (0..4usize)
        .map(|rank| {
            let mut boot = test_boot(0xF8, PAGE as u32);
            boot.capacity_pages = Some(64);
            boot.weights = Some(ContentDigest::new([0x30 + rank as u8; 32]));
            let mut s = replay_serving(false, &[], false);
            s.rank = rank;
            s.page_tokens = PAGE;
            s.prefix_boot = Some(boot);
            s.kv_planes = vec![KvPlane {
                va: 0x1000,
                page_bytes: PLANE_BYTES,
                pages: 64,
                ..Default::default()
            }];
            s.kv_pool = Some(ember_core::PagePool::new(64));
            s.host_tier = HostTier::new(true);
            s.host_tier.bound = Some(8 << 20);
            s.test_world = Some(Arc::clone(&dp4));
            s.plan_override = Some(plan.clone());
            s.sync_shared_host_tier();
            s
        })
        .collect();

    // Rank 0 parks a shared-head checkpoint (representing Narrow-mode Rank-0
    // publication before a Wide C=225 burst fan-out).
    let tokens: Vec<u32> = (0..(PAGES * PAGE) as u32).map(|x| 4400 + x).collect();
    let origin = [0xF9; 32];
    let boot0 = ranks[0].prefix_boot.clone().unwrap();
    let key0 = boot0.key(tokens.clone(), render);
    let meta0 = CachedPrefix {
        key: key0.clone(),
        slot: 0,
        page_base: 0,
        pages: Vec::new(),
        lease: None,
        stored_pages: PAGES,
        page_count: PAGES,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: Some(origin),
        seq: 1,
        last_used: 1,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: Some(Arc::new(crate::session_cache::BlockChain::new(
            PAGE,
            key0.domain_digest(),
            &tokens,
        ))),
        link: Some(ChainLink {
            parent: None,
            reply: false,
            stored_alloc: 1,
            stored_turns: 1,
            had_child: false,
            shared_or_forked: true,
            reused: true,
        }),
        writer: Some((0, 1)),
    };
    let bk0 = ranks[0].entry_backing_key(&meta0, ROW_BYTES).expect("bk0");
    let img0 = HostImage::test_payload(
        vec![0xAB; PAGES * PLANE_BYTES as usize + ROW_BYTES],
        vec![PLANE_BYTES],
        PAGE as u32,
        ROW_BYTES,
    )
    .expect("img0");
    ranks[0]
        .host_tier
        .test_insert_with_kind(origin, meta0, img0, RecordPages::Full, Some(bk0));
    let canonical_img = Arc::clone(&ranks[0].host_tier.records[0].image);

    // Ranks 1, 2, 3 all sync and launch concurrent parallel restores of the
    // exact same `Arc<HostImage>` simultaneously (zero host-DRAM duplication).
    let mut pendings = Vec::with_capacity(3);
    for (rank, peer_serving) in ranks.iter_mut().enumerate().skip(1) {
        peer_serving.sync_shared_host_tier();
        let (peer_id, _) = peer_serving
            .host_candidates()
            .next()
            .expect("peer rank must discover rank 0 Narrow publication");
        let pending = peer_serving.test_build_pending_host_restore(peer_id, rank as i64, 5, true);
        assert!(
            Arc::ptr_eq(&pending.record.image, &canonical_img),
            "rank {rank} parallel restore must share rank 0's exact Arc<HostImage> zero-copy"
        );
        pendings.push((rank, pending));
    }
    // 1 local ref (`canonical_img`) + 1 rank-0 record + 1 SharedHostEntry + 3
    // concurrent in-flight peer restores = 6 strong references to ONE allocation.
    assert_eq!(Arc::strong_count(&canonical_img), 6);

    for (rank, pending) in pendings {
        assert!(ranks[rank].publish_fenced_host_restore(pending));
        let st = ranks[rank].host_tier.shared_stats();
        assert_eq!(st.synced_peers, 1);
        assert_eq!(st.peer_restored, 1);
        assert_eq!(ranks[rank].host_tier.inflight_bytes, 0);
        assert!(
            ranks[rank].host_tier.records.is_empty(),
            "rank {rank} must not duplicate host DRAM while rank 0 owns the shared image"
        );
        assert!(ranks[rank]
            .cached
            .iter()
            .any(|e| e.slot == 5 && e.host_origin == Some(origin)));
    }
    // After all 3 parallel restores finish, strong count drops cleanly back to
    // `canonical_img` + rank-0 record + SharedHostEntry = 3 (0 leaked clones).
    assert_eq!(Arc::strong_count(&canonical_img), 3);
}

#[test]
fn cache_salt_isolates_host_tier_park_origins_and_shared_restore_keys() {
    use crate::prefix_cache::{CacheNamespace, CacheSalt, ContentDigest, RenderIdentity};
    use crate::serve::tests::{replay_serving, test_boot};

    const PAGE: usize = 16;
    const PAGES: usize = 2;
    const PLANE_BYTES: u64 = 64;
    const ROW_BYTES: usize = 128;

    let salt_a = CacheSalt::from_raw("tenant-a").expect("salt a");
    let salt_b = CacheSalt::from_raw("tenant-b").expect("salt b");
    let render = RenderIdentity {
        style: 0,
        thinking: false,
    };
    let tokens: Vec<u32> = (0..(PAGES * PAGE) as u32).map(|x| 8000 + x).collect();

    let mut boot = test_boot(0x66, PAGE as u32);
    boot.capacity_pages = Some(64);
    boot.weights = Some(ContentDigest::new([0x21; 32]));
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = PAGE;
    serving.prefix_boot = Some(boot.clone());
    serving.kv_planes = vec![KvPlane {
        va: 0x1000,
        page_bytes: PLANE_BYTES,
        pages: 64,
        ..Default::default()
    }];
    serving.kv_pool = Some(ember_core::PagePool::new(64));
    serving.host_tier = HostTier::with_bound(4 << 20);

    let make_entry = |key: PackageIdentity| CachedPrefix {
        key,
        slot: 2,
        page_base: 0,
        pages: vec![0, 1],
        lease: None,
        stored_pages: PAGES,
        page_count: PAGES,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: None,
        seq: 1,
        last_used: 1,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: None,
        link: None,
        writer: Some((0, 1)),
    };

    let entry_unsalted = make_entry(boot.key_with_salt(tokens.clone(), render, None));
    let entry_a = make_entry(boot.key_with_salt(tokens.clone(), render, Some(salt_a)));
    let entry_b = make_entry(boot.key_with_salt(tokens.clone(), render, Some(salt_b)));

    let origin_unsalted = serving
        .entry_park_origin(&entry_unsalted, ROW_BYTES)
        .expect("unsalted park origin");
    let origin_a = serving
        .entry_park_origin(&entry_a, ROW_BYTES)
        .expect("salt A park origin");
    let origin_b = serving
        .entry_park_origin(&entry_b, ROW_BYTES)
        .expect("salt B park origin");
    assert_ne!(origin_unsalted, origin_a);
    assert_ne!(origin_a, origin_b);
    assert_ne!(origin_unsalted, origin_b);

    // Foreign base namespace or forged salt suffix must be refused from parking.
    let mut foreign_key = boot.key(tokens.clone(), render);
    foreign_key.namespace = Some(CacheNamespace::new(CacheNamespace::with_cache_salt(
        "other-boot-ns",
        Some(salt_a),
    )));
    assert!(serving
        .entry_park_origin(&make_entry(foreign_key), ROW_BYTES)
        .is_none());

    let mut forged_key = boot.key(tokens.clone(), render);
    forged_key.namespace = Some(CacheNamespace::new(format!(
        "{}#salt:nothex",
        boot.namespace
    )));
    assert!(serving
        .entry_park_origin(&make_entry(forged_key), ROW_BYTES)
        .is_none());

    // BackingStoreKeys isolate unsalted vs salt A vs salt B for SharedHostTier.
    let bk_unsalted = serving
        .entry_backing_key(&entry_unsalted, ROW_BYTES)
        .expect("bk unsalted");
    let bk_a = serving
        .entry_backing_key(&entry_a, ROW_BYTES)
        .expect("bk a");
    let bk_b = serving
        .entry_backing_key(&entry_b, ROW_BYTES)
        .expect("bk b");
    assert!(!bk_unsalted.matches(&bk_a));
    assert!(!bk_a.matches(&bk_b));

    // Park salt A record and confirm host candidate lookup only matches salt A,
    // never salt B or unsalted.
    let img = HostImage::test_payload(
        vec![0x55; PAGES * PLANE_BYTES as usize + ROW_BYTES],
        vec![PLANE_BYTES],
        PAGE as u32,
        ROW_BYTES,
    )
    .expect("host image");
    let mut meta_a = stripped_meta(&entry_a, origin_a);
    meta_a.chain = Some(Arc::new(crate::session_cache::BlockChain::new(
        PAGE,
        entry_a.key.domain_digest(),
        &tokens,
    )));
    let id_a = serving.host_tier.test_insert_with_kind(
        origin_a,
        meta_a,
        img,
        RecordPages::Full,
        Some(bk_a),
    );
    let pending = serving.test_build_pending_host_restore(id_a, -1, 5, true);
    assert!(serving.publish_fenced_host_restore(pending));
    let restored = serving
        .cached
        .iter()
        .find(|e| e.slot == 5)
        .expect("restored salted entry");
    assert_eq!(restored.key.cache_salt(), Some(salt_a));
    assert!(restored
        .key
        .same_domain(&boot.key_with_salt(Vec::new(), render, Some(salt_a))));
    assert!(!restored
        .key
        .same_domain(&boot.key_with_salt(Vec::new(), render, Some(salt_b))));
    assert!(!restored
        .key
        .same_domain(&boot.key_with_salt(Vec::new(), render, None)));
}

#[test]
fn cache_salt_shared_host_peer_sync_accepts_salted_child_and_rejects_foreign_namespace() {
    use crate::prefix_cache::{CacheNamespace, CacheSalt, ContentDigest, RenderIdentity};
    use crate::rank_group::RankWorld;
    use crate::serve::tests::{replay_serving, test_boot};
    use ember_core::ParallelismContract;
    use std::time::Duration;

    const PAGE: usize = 16;
    const PAGES: usize = 2;
    const ROW_BYTES: usize = 32;
    const PLANE_BYTES: u64 = 64;

    let dp2 = RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5))
        .expect("2-rank DP-EP world");
    dp2.install_parallelism(
        ParallelismContract::dp_ep(
            2,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .expect("DP2-EP2 contract"),
    )
    .expect("install DP2-EP2");

    let mut plan = crate::serve::tests::replay_plan();
    plan.buffers.push(ember_core::plan::BufferBinding {
        name: "state_pool".to_string(),
        capacity: (8 * ROW_BYTES) as u64,
        dtype: "uint8".to_string(),
        shape: vec![8, ROW_BYTES as u64],
        device: None,
        offset: Some(0),
        arena_selector: None,
    });
    let render = RenderIdentity {
        style: 0,
        thinking: false,
    };
    let salt_a = CacheSalt::from_raw("tenant-a").expect("salt a");
    let tokens: Vec<u32> = (0..(PAGES * PAGE) as u32).map(|x| 9200 + x).collect();

    let mut ranks: Vec<Serving> = (0..2usize)
        .map(|rank| {
            let mut boot = test_boot(0xA4, PAGE as u32);
            boot.capacity_pages = Some(64);
            boot.weights = Some(ContentDigest::new([0x40 + rank as u8; 32]));
            let mut s = replay_serving(false, &[], false);
            s.rank = rank;
            s.page_tokens = PAGE;
            s.prefix_boot = Some(boot);
            s.kv_planes = vec![KvPlane {
                va: 0x1000,
                page_bytes: PLANE_BYTES,
                pages: 64,
                ..Default::default()
            }];
            s.kv_pool = Some(ember_core::PagePool::new(64));
            s.host_tier = HostTier::new(true);
            s.host_tier.bound = Some(8 << 20);
            s.test_world = Some(Arc::clone(&dp2));
            s.plan_override = Some(plan.clone());
            s.sync_shared_host_tier();
            s
        })
        .collect();

    // 1. Rank 0 publishes a valid salted child entry under `boot.namespace`.
    let boot0 = ranks[0].prefix_boot.clone().unwrap();
    let key_a = boot0.key_with_salt(tokens.clone(), render, Some(salt_a));
    let origin_a = [0xD1; 32];
    let meta_a = CachedPrefix {
        key: key_a.clone(),
        slot: 0,
        page_base: 0,
        pages: Vec::new(),
        lease: None,
        stored_pages: PAGES,
        page_count: PAGES,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: Some(origin_a),
        seq: 1,
        last_used: 1,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: Some(Arc::new(crate::session_cache::BlockChain::new(
            PAGE,
            key_a.domain_digest(),
            &tokens,
        ))),
        link: None,
        writer: Some((0, 1)),
    };
    let bk_a = ranks[0]
        .entry_backing_key(&meta_a, ROW_BYTES)
        .expect("bk_a");
    let img = HostImage::test_payload(
        vec![0x77; PAGES * PLANE_BYTES as usize + ROW_BYTES],
        vec![PLANE_BYTES],
        PAGE as u32,
        ROW_BYTES,
    )
    .expect("img");
    ranks[0]
        .host_tier
        .test_insert_with_kind(origin_a, meta_a, img, RecordPages::Full, Some(bk_a));

    // 2. Also inject a foreign-namespace peer entry directly into SharedHostTier
    //    with a matching world_domain_digest + BackingStoreKey to prove peer sync
    //    fails closed on `domain_key_for_namespace`.
    let foreign_ns = CacheNamespace::new(CacheNamespace::with_cache_salt(
        "foreign-boot-ns",
        Some(salt_a),
    ));
    let foreign_bk = BackingStoreKey::for_checkpoint(
        boot0.world_domain_digest(render),
        StateArm::Speculative,
        PAGE,
        [PLANE_BYTES].into_iter(),
        ROW_BYTES,
        Some(foreign_ns.as_str()),
    );
    let mut foreign_key = boot0.key(tokens.clone(), render);
    foreign_key.namespace = Some(foreign_ns);
    let foreign_meta = CachedPrefix {
        key: foreign_key.clone(),
        slot: 0,
        page_base: 0,
        pages: Vec::new(),
        lease: None,
        stored_pages: PAGES,
        page_count: PAGES,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: Some([0xD2; 32]),
        seq: 2,
        last_used: 2,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: None,
        link: None,
        writer: Some((0, 2)),
    };
    let foreign_img = HostImage::test_payload(
        vec![0x88; PAGES * PLANE_BYTES as usize + ROW_BYTES],
        vec![PLANE_BYTES],
        PAGE as u32,
        ROW_BYTES,
    )
    .expect("foreign img");
    ranks[0].host_tier.test_insert_with_kind(
        [0xD2; 32],
        foreign_meta,
        foreign_img,
        RecordPages::Full,
        Some(foreign_bk),
    );

    ranks[1].sync_shared_host_tier();
    let st = ranks[1].host_tier.shared_stats();
    assert_eq!(
        st.synced_peers, 1,
        "only the valid salted child under boot.namespace may sync"
    );
    assert_eq!(
        ranks[1].host_tier.peer_rejected, 1,
        "foreign-namespace peer entry must be rejected by domain_key_for_namespace"
    );
    let (peer_id, peer_meta) = ranks[1]
        .host_candidates()
        .next()
        .expect("salted child peer candidate");
    assert_eq!(peer_meta.key.cache_salt(), Some(salt_a));
    let pending = ranks[1].test_build_pending_host_restore(peer_id, 1, 5, true);
    assert!(ranks[1].publish_fenced_host_restore(pending));
    let restored = ranks[1]
        .cached
        .iter()
        .find(|e| e.slot == 5)
        .expect("restored salted peer entry");
    assert_eq!(restored.key.cache_salt(), Some(salt_a));
}

#[test]
fn active_rate_gate_skips_wasteful_full_reupload_and_selects_profitable_delta() {
    use crate::serve::tests::{cached_for, replay_serving, test_boot};

    const PAGE: usize = 4;
    const ROW_BYTES: usize = 32;
    let boot = test_boot(0x71, PAGE as u32);
    let render = RenderIdentity {
        style: 0,
        thinking: false,
    };
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = PAGE;
    serving.prefix_boot = Some(boot.clone());
    serving.host_tier = HostTier::with_bound(64 << 20);
    let pool = ember_core::PagePool::new(256);
    let base_lease = pool.lease(32).expect("base lease");

    // Seed a resident GPU base (`floor = 128` tokens, 32 pages).
    let prompt: Vec<u32> = (1..=160).collect();
    let base_tokens = &prompt[..128];
    let base_origin = [0x11; 32];
    let mut base_resident = cached_for(&boot, base_tokens, 1, 0, 32);
    base_resident.arm = StateArm::Speculative;
    base_resident.stored_pages = 32;
    base_resident.pages = base_lease.pages().iter().map(|&p| p as i32).collect();
    base_resident.lease = Some(base_lease);
    base_resident.host_origin = Some(base_origin);
    base_resident.link = Some(ChainLink {
        parent: None,
        reply: false,
        stored_alloc: 1,
        stored_turns: 1,
        had_child: false,
        shared_or_forked: true,
        reused: true,
    });
    base_resident.chain = Some(Arc::new(crate::session_cache::BlockChain::new(
        PAGE,
        base_resident.key.domain_digest(),
        base_tokens,
    )));
    serving.kv_pool = Some(pool);
    serving.cached.push_back(base_resident);

    // Candidate 1: 1 MiB Full image covering 136 tokens (saves only 8 tokens
    // past the 128-token GPU floor -> active DMA + 250 us overhead * 2 > 160 us
    // GPU suffix prefill -> MUST be cost-rejected!).
    let full_tokens = &prompt[..136];
    let full_origin = [0x22; 32];
    let mut full_meta = cached_for(&boot, full_tokens, 0, 0, 34);
    full_meta.arm = StateArm::Speculative;
    full_meta.stored_pages = 34;
    full_meta.host_origin = Some(full_origin);
    full_meta.chain = Some(Arc::new(crate::session_cache::BlockChain::new(
        PAGE,
        full_meta.key.domain_digest(),
        full_tokens,
    )));
    let full_plane = 32_768u64; // 34 * 32 KiB = 1.06 MiB Full payload
    let full_img = HostImage::test_payload(
        vec![0xAA; 34 * full_plane as usize + ROW_BYTES],
        vec![full_plane],
        PAGE as u32,
        ROW_BYTES,
    )
    .expect("full img");
    let full_id = serving.host_tier.test_insert_with_kind(
        full_origin,
        full_meta,
        full_img,
        RecordPages::Full,
        None,
    );
    assert_ne!(full_id, 0);

    // Candidate 2: compact 1-page Delta image covering 132 tokens (saves 4
    // tokens with tiny 96-byte delta upload -> MUST be selected!).
    let delta_tokens = &prompt[..132];
    let delta_origin = [0x33; 32];
    let mut delta_meta = cached_for(&boot, delta_tokens, 0, 0, 33);
    delta_meta.arm = StateArm::Speculative;
    delta_meta.stored_pages = 33;
    delta_meta.host_origin = Some(delta_origin);
    delta_meta.chain = Some(Arc::new(crate::session_cache::BlockChain::new(
        PAGE,
        delta_meta.key.domain_digest(),
        delta_tokens,
    )));
    let delta_img =
        HostImage::test_payload(vec![0xBB; 64 + ROW_BYTES], vec![64], PAGE as u32, ROW_BYTES)
            .expect("delta img");
    let delta_id = serving.host_tier.test_insert_with_kind(
        delta_origin,
        delta_meta,
        delta_img,
        RecordPages::Delta {
            base_origin,
            base_span: 128,
            base_pages: 32,
        },
        None,
    );
    assert_ne!(delta_id, 0);

    let live = boot.key(prompt.clone(), render);
    let live_chain = crate::session_cache::BlockChain::new(PAGE, live.domain_digest(), &prompt);
    let exact = serving.prefix_exact(true);

    // With resident floor = 128, Full candidate (136 tokens, 1 MiB) is rejected
    // as unprofitable and compact Delta (132 tokens) wins cleanly.
    let picked = serving
        .select_best_host_candidate(
            &live,
            &prompt,
            &live_chain,
            128,
            ContinuationMode::Mtp,
            false,
            exact,
        )
        .expect("compact delta must win after full candidate is cost-rejected");
    assert_eq!(picked.0, 132);
    assert_eq!(picked.2, delta_origin);
    assert_eq!(serving.host_tier.active_rate.cost_rejected(), 1);

    // With cold floor = 0, Full candidate (136 tokens, eliminates cold launch)
    // is strictly profitable and wins over Delta (132 tokens).
    let cold_picked = serving
        .select_best_host_candidate(
            &live,
            &prompt,
            &live_chain,
            0,
            ContinuationMode::Mtp,
            false,
            exact,
        )
        .expect("full candidate must win when floor == 0");
    assert_eq!(cold_picked.0, 136);
    assert_eq!(cold_picked.2, full_origin);
}

#[test]
fn evict_idle_prefixes_until_uses_gdsf_prepark_and_hit_counts_and_prunes_retired_hits() {
    use crate::serve::tests::{cached_for, replay_serving, test_boot};

    let boot = test_boot(0x72, 128);
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = 128;
    serving.prefix_boot = Some(boot.clone());
    let pool = ember_core::PagePool::new(256);
    serving.cache_now_override = Some(100_000);

    let tok_a: Vec<u32> = (1..=8_192).collect();
    let tok_b: Vec<u32> = (10_001..=18_192).collect();
    let tok_c: Vec<u32> = (20_001..=28_192).collect();

    let make = |tokens: &[u32], slot: i64, seq: u64| {
        let mut e = cached_for(&boot, tokens, slot, 0, 64);
        let lease = pool.lease(64).expect("lease");
        e.pages = lease.pages().iter().map(|&p| p as i32).collect();
        e.lease = Some(lease);
        e.seq = seq;
        e.last_used = seq;
        e.last_active_ms = 100_000;
        e
    };

    // seq 1 (oldest LRU): hot unbacked (8 hits) -> must survive!
    // seq 2 (middle LRU): cold unbacked (0 hits) -> evicted 2nd.
    // seq 3 (newest LRU): shadow-preparked -> evicted 1st!
    let hot = make(&tok_a, 1, 1);
    let cold = make(&tok_b, 2, 2);
    let preparked = make(&tok_c, 3, 3);
    serving.kv_pool = Some(pool);
    for _ in 0..8 {
        serving.host_tier.record_prefix_hit(1);
    }
    serving.host_tier.record_prefix_hit(3);

    let img = HostImage::test_payload(vec![0x55; 128], vec![64], 128, 64).expect("img");
    let origin = [0x99; 32];
    serving.host_tier.push_preparked(PreparkedEntry {
        seq: 3,
        record: HostRecord {
            id: 0,
            origin,
            meta: stripped_meta(&preparked, origin),
            image: Arc::new(img),
            pages_kind: RecordPages::Full,
            backing_key: None,
            peer_sourced: false,
            session: None,
        },
    });
    *serving.cached = VecDeque::from(vec![hot, cold, preparked]);

    // Pool currently has 256 - 192 = 64 free pages; request 128 free pages ->
    // needs 64 freed pages (1 victim) -> must evict preparked seq 3 (NOT oldest LRU seq 1!).
    let evicted = serving.evict_idle_prefixes_until(128);
    assert_eq!(evicted, 1);
    let remaining: Vec<u64> = serving.cached.iter().map(|e| e.seq).collect();
    assert_eq!(remaining, vec![1, 2]);
    assert_eq!(
        serving.host_tier.prefix_hits.count(3),
        0,
        "evicted entry's hit count must be pruned"
    );
    assert_eq!(serving.host_tier.prefix_hits.count(1), 8);

    // Request 192 free pages -> needs 64 more freed pages -> must evict cold seq 2,
    // protecting 8-hit hot seq 1 despite seq 1 having older `last_used`!
    let evicted2 = serving.evict_idle_prefixes_until(192);
    assert_eq!(evicted2, 1);
    let remaining2: Vec<u64> = serving.cached.iter().map(|e| e.seq).collect();
    assert_eq!(remaining2, vec![1]);
}
