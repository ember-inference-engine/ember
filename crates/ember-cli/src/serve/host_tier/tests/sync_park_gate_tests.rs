//! Tests for `[OPEN-B7-N2]` (`[CARD-B7-49]`): L2-pressure sync park gate.

use super::*;

/// `[OPEN-B7-N2]` (`[CARD-B7-49]`): synchronous `park_policy_victims` must
/// wait until L2 Host-VMM reaches `<= 20%` free before invoking
/// `host_tier_ready()` (avoiding L3 cold-start while L2 has room), drop any
/// stale preparked copy straight to the OS on early return, still protect any
/// victim referenced as a base by a parked `Delta`, and leave the
/// `allow_sync_gather == false` promotion path untouched.
#[test]
fn sync_park_waits_for_host_vmm_pressure_cleans_preparked_and_protects_delta_bases() {
    use crate::serve::tests::{cached_for, replay_plan, replay_serving, test_boot};
    use ember_core::{KvHygiene, PageAllocPolicy, PagePool, PageTier};

    const PAGE: usize = 16;
    const ROW_BYTES: usize = 32;

    let mut plan = replay_plan();
    plan.buffers.push(ember_core::plan::BufferBinding {
        name: "state_pool".to_string(),
        capacity: (8 * ROW_BYTES) as u64,
        dtype: "uint8".to_string(),
        shape: vec![8, ROW_BYTES as u64],
        device: None,
        offset: Some(0),
        arena_selector: None,
    });

    let mut boot = test_boot(0xB7, PAGE as u32);
    boot.capacity_pages = Some(12);

    let pool = PagePool::with_tiers(4, 8, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = PAGE;
    serving.prefix_cache = true;
    serving.session_cache = true;
    serving.prefix_boot = Some(boot.clone());
    serving.plan_override = Some(plan);
    serving.kv_pool = Some(pool.clone());
    serving.kv_planes = vec![KvPlane {
        va: 0x1000,
        page_bytes: 64,
        pages: 12,
        ..Default::default()
    }];
    // Place `host_tier` in deferred-activation state (`is_activation_headroom_deferred()`)
    // so any call reaching `host_tier_ready()` deterministically increments
    // `headroom_declines_total` on CPU without needing a CUDA device.
    serving.host_tier = HostTier::new(true);
    let deferred =
        serving
            .host_tier
            .resolve_bound_with(4, Instant::now(), Some(20u64 << 30), 32u64 << 30);
    assert_eq!(deferred, None);
    assert!(serving.host_tier.is_activation_headroom_deferred());
    let metrics = serving.host_tier.metrics_handle();
    assert_eq!(metrics.snapshot().headroom_declines_total, 0);

    // 1. L2 Host-VMM at 4/8 used (50% free > 20%): `kv_pool_under_prepark_pressure()`
    //    is false -> synchronous `park_policy_victims` returns BEFORE `host_tier_ready()`.
    let _l2_half = pool
        .lease_in_tier(PageTier::HostVmm, 4)
        .expect("4 L2 pages");
    assert!(!serving.kv_pool_under_prepark_pressure());

    let tokens: Vec<u32> = (1..=32).collect();
    let make_victim = || {
        let mut entry = cached_for(&boot, &tokens, 1, 0, 2);
        entry.writer = Some((1, 1));
        entry.seq = 42;
        entry
    };
    let sample_victim = make_victim();
    let victim_origin = serving
        .entry_park_origin(&sample_victim, ROW_BYTES)
        .expect("victim origin");

    // Seed a stale completed preparked copy from an earlier pressure wave.
    let pre_img = HostImage::test_payload(
        vec![0x33; 128 + ROW_BYTES],
        vec![64],
        PAGE as u32,
        ROW_BYTES,
    )
    .expect("prepark img");
    serving.host_tier.push_preparked(PreparkedEntry {
        seq: sample_victim.seq,
        record: HostRecord {
            id: 0,
            origin: victim_origin,
            meta: stripped_meta(&sample_victim, victim_origin),
            image: Arc::new(pre_img),
            pages_kind: RecordPages::Full,
            backing_key: None,
            peer_sourced: false,
            session: None,
        },
    });
    assert_eq!(serving.host_tier.preparked.len(), 1);
    assert!(serving.host_tier.preparked_bytes > 0);

    let mut victims = vec![make_victim()];
    serving.park_policy_victims(&mut victims);
    assert!(serving.host_tier.transfer.is_none());
    assert_eq!(
        metrics.snapshot().headroom_declines_total,
        0,
        "L2 with 50% free must skip host_tier_ready() on synchronous park"
    );
    assert!(
        serving.host_tier.preparked.is_empty() && serving.host_tier.preparked_bytes == 0,
        "gated early return must drop stale preparked copies for skipped victims"
    );
    assert!(
        serving.host_tier.spares.is_empty(),
        "dropped preparked copies must return to the OS, not spares"
    );

    // 2. Delta-base safety: with L2 still at 50% free, if a parked `Delta`
    //    references `victim_origin`, synchronous park must NOT early-return
    //    (it reaches `host_tier_ready()` so the delta base is never orphaned).
    let child_tokens: Vec<u32> = (1..=48).collect();
    let child_meta = cached_for(&boot, &child_tokens, 2, 0, 3);
    let delta_img =
        HostImage::test_payload(vec![0x44; 64 + ROW_BYTES], vec![64], PAGE as u32, ROW_BYTES)
            .expect("delta img");
    let delta_record = HostRecord {
        id: 1,
        origin: [0xDD; 32],
        meta: stripped_meta(&child_meta, [0xDD; 32]),
        image: Arc::new(delta_img),
        pages_kind: RecordPages::Delta {
            base_origin: victim_origin,
            base_span: 32,
            base_pages: 2,
        },
        backing_key: None,
        peer_sourced: false,
        session: None,
    };
    serving.host_tier.push_record_front(delta_record);
    assert!(serving.host_tier.has_delta_referencing(victim_origin));

    let mut delta_victims = vec![make_victim()];
    serving.park_policy_victims(&mut delta_victims);
    assert_eq!(
        metrics.snapshot().headroom_declines_total,
        1,
        "a victim referenced by a parked Delta must bypass the L2-room skip and reach host_tier_ready()"
    );
    let _ = serving.host_tier.remove_record_at(0);
    assert!(!serving.host_tier.has_delta_referencing(victim_origin));

    // 3. `allow_sync_gather == false` promotion path (`promote_preparked_policy_victims`)
    //    stays ungated when a preparked entry exists.
    let pre_img2 = HostImage::test_payload(
        vec![0x55; 128 + ROW_BYTES],
        vec![64],
        PAGE as u32,
        ROW_BYTES,
    )
    .expect("prepark img 2");
    serving.host_tier.push_preparked(PreparkedEntry {
        seq: sample_victim.seq,
        record: HostRecord {
            id: 0,
            origin: victim_origin,
            meta: stripped_meta(&sample_victim, victim_origin),
            image: Arc::new(pre_img2),
            pages_kind: RecordPages::Full,
            backing_key: None,
            peer_sourced: false,
            session: None,
        },
    });
    let mut promo_victims = vec![make_victim()];
    serving.promote_preparked_policy_victims(&mut promo_victims);
    assert_eq!(
        metrics.snapshot().headroom_declines_total,
        2,
        "allow_sync_gather == false promotion path must remain ungated"
    );
    let _ = serving.host_tier.take_preparked(victim_origin);

    // 4. Fill L2 Host-VMM to 7/8 used (1/8 = 12.5% <= 20% free): pressure opens
    //    the gate and synchronous `park_policy_victims` reaches `host_tier_ready()`.
    let _l2_pressure = pool
        .lease_in_tier(PageTier::HostVmm, 3)
        .expect("3 more L2 pages");
    assert!(serving.kv_pool_under_prepark_pressure());
    let mut pressured_victims = vec![sample_victim];
    serving.park_policy_victims(&mut pressured_victims);
    assert_eq!(
        metrics.snapshot().headroom_declines_total,
        3,
        "L2 under <=20% free pressure must open the synchronous park gate"
    );
}
