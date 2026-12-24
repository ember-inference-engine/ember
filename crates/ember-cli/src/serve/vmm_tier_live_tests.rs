use super::*;
use std::collections::{BTreeSet, HashSet};

use anyhow::bail;
use ember_core::page_pool::PageAllocPolicy;
use ember_core::{KvHygiene, PageLease};

use crate::dual_mode::digest_cache::DualModeDigestCache;
use crate::prefix_cache::{PackageIdentity, PrefixIdentity, RenderIdentity, StateArm};
use crate::serve::cache::ChainLink;
use crate::session::vmm_controller::VmmTierRuntimeConfig;
use crate::session::vmm_tier::VmmPlaneDescriptor;

/// Recording mock CUDA backend for CPU end-to-end live VMM wiring tests.
struct MockLiveVmmBackend {
    next_event: u64,
    recorded_events: Vec<u64>,
    completed_events: HashSet<u64>,
    stream_waits: Vec<(u64, u64)>,
    copy_ops: Vec<(u64, u64, u64, usize)>,
    fail_copy: bool,
    fail_stream_wait: bool,
    fail_event_sync: bool,
    sync_events: Vec<u64>,
    event_sync_recorded_counts: Vec<usize>,
    stream_syncs: Vec<u64>,
}

impl MockLiveVmmBackend {
    fn new() -> Self {
        Self {
            next_event: 100,
            recorded_events: Vec::new(),
            completed_events: HashSet::new(),
            stream_waits: Vec::new(),
            copy_ops: Vec::new(),
            fail_copy: false,
            fail_stream_wait: false,
            fail_event_sync: false,
            sync_events: Vec::new(),
            event_sync_recorded_counts: Vec::new(),
            stream_syncs: Vec::new(),
        }
    }

    fn complete_all_recorded(&mut self) {
        for ev in 100..self.next_event {
            self.completed_events.insert(ev);
        }
        for &ev in &self.recorded_events {
            self.completed_events.insert(ev);
        }
    }
}

impl VmmCopyBackend for MockLiveVmmBackend {
    fn copy_dtod_async(
        &mut self,
        stream: u64,
        dst_va: u64,
        src_va: u64,
        bytes: usize,
    ) -> anyhow::Result<()> {
        if self.fail_copy {
            bail!("injected VMM DMA error");
        }
        self.copy_ops.push((stream, dst_va, src_va, bytes));
        Ok(())
    }

    fn event_create_disable_timing(&mut self) -> anyhow::Result<u64> {
        let ev = self.next_event;
        self.next_event += 1;
        Ok(ev)
    }

    fn event_record(&mut self, event: u64, _stream: u64) -> anyhow::Result<()> {
        self.recorded_events.push(event);
        Ok(())
    }

    fn event_query(&mut self, event: u64) -> anyhow::Result<bool> {
        Ok(self.completed_events.contains(&event))
    }

    fn event_sync(&mut self, event: u64) -> anyhow::Result<()> {
        if self.fail_event_sync {
            bail!("injected event_sync error");
        }
        self.completed_events.insert(event);
        self.sync_events.push(event);
        self.event_sync_recorded_counts
            .push(self.recorded_events.len());
        Ok(())
    }

    fn event_destroy(&mut self, _event: u64) -> anyhow::Result<()> {
        Ok(())
    }

    fn stream_wait_event(&mut self, stream: u64, event: u64) -> anyhow::Result<()> {
        if self.fail_stream_wait {
            bail!("injected stream_wait_event error");
        }
        self.stream_waits.push((stream, event));
        Ok(())
    }

    fn stream_sync(&mut self, stream: u64) -> anyhow::Result<()> {
        self.stream_syncs.push(stream);
        Ok(())
    }
}

fn test_planes(vram_pages: u64, host_pages: u64) -> Vec<VmmPlaneDescriptor> {
    let total = vram_pages + host_pages;
    vec![
        VmmPlaneDescriptor {
            name: "kv_latent".to_owned(),
            va: 0x10_0000_0000,
            page_bytes: 65_536, // 64 KiB latent
            total_pages: total,
            pinned_in_vram: false,
            vmm_vram_bytes: 0,
            vmm_host_chunk_bytes: 0,
        },
        VmmPlaneDescriptor {
            name: "kv.index_page".to_owned(),
            va: 0x20_0000_0000,
            page_bytes: 8_192, // 8 KiB pinned DSA index
            total_pages: total,
            pinned_in_vram: true,
            vmm_vram_bytes: 0,
            vmm_host_chunk_bytes: 0,
        },
    ]
}

fn make_cached_entry(
    slot: i64,
    seq: u64,
    last_used: u64,
    tokens: Vec<u32>,
    pages: Vec<i32>,
    lease: PageLease,
    parent: Option<i64>,
    shared_or_forked: bool,
    reused: bool,
) -> CachedPrefix {
    let stored_pages = pages.len();
    CachedPrefix {
        key: PackageIdentity::new(PrefixIdentity {
            tokens: tokens.into(),
            render: RenderIdentity {
                style: 0,
                thinking: false,
            },
            images: Vec::new(),
            page_tokens: 16,
        }),
        slot,
        page_base: 0,
        pages,
        lease: Some(lease),
        stored_pages,
        page_count: stored_pages,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: None,
        writer: None,
        seq,
        last_used,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: None,
        link: Some(ChainLink {
            parent,
            reply: false,
            stored_alloc: seq,
            stored_turns: seq,
            had_child: false,
            shared_or_forked,
            reused,
        }),
    }
}

#[test]
fn live_vmm_demotes_cold_prefixes_propagates_descendants_and_promotes_on_recovery() {
    // 10 VRAM pages + 16 Host-VMM pages; demote at >=80% VRAM (8/10),
    // target 50% (5/10), promote when >=40% VRAM free (4/10).
    let pool = PagePool::with_tiers(10, 16, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 8_000;
    cfg.policy.demote_low_water_bps = 5_000;
    cfg.policy.promote_min_vram_free_bps = 4_000;
    cfg.policy.max_demote_bytes_per_step = 4 * 65_536;
    cfg.policy.max_promote_bytes_per_step = 4 * 65_536;
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(10, 16), 10, 16, 0xCAFE, Some(&pool), cfg)
            .expect("mock vmm runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());

    // Chain A (idle): Root slot 10 (2 VRAM pages) -> Child slot 11 (2 own VRAM pages,
    // total 4 pages).
    let root_lease = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let root_pages: Vec<i32> = root_lease.pages().iter().map(|&p| p as i32).collect();
    let child_lease = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let mut child_pages = root_pages.clone();
    child_pages.extend(child_lease.pages().iter().map(|&p| p as i32));
    let root_toks: Vec<u32> = (0..32).collect();
    let child_toks: Vec<u32> = (0..64).collect();
    serving.cached.push_back(make_cached_entry(
        10, 1, 1, root_toks, root_pages, root_lease, None, false, false,
    ));
    serving.cached.push_back(make_cached_entry(
        11,
        2,
        2,
        child_toks,
        child_pages,
        child_lease,
        Some(10),
        false,
        false,
    ));

    // Chain B (ACTIVE child!): Root slot 20 (2 VRAM pages) -> Active child slot 21 (2 VRAM).
    let act_root_lease = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let act_root_pages: Vec<i32> = act_root_lease.pages().iter().map(|&p| p as i32).collect();
    let act_child_lease = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let mut act_child_pages = act_root_pages.clone();
    act_child_pages.extend(act_child_lease.pages().iter().map(|&p| p as i32));
    let mut act_child = make_cached_entry(
        21,
        4,
        4,
        (100..164).collect(),
        act_child_pages,
        act_child_lease,
        Some(20),
        false,
        true,
    );
    act_child.in_use = true; // live reader pins ancestor 20 too!
    serving.cached.push_back(make_cached_entry(
        20,
        3,
        3,
        (100..132).collect(),
        act_root_pages.clone(),
        act_root_lease,
        None,
        false,
        true,
    ));
    serving.cached.push_back(act_child);

    // Now VRAM is 8/10 = 80% used -> triggers demotion of 3 pages from idle Chain A!
    // Chain B (slot 20 + 21) MUST remain untouched because slot 21 is `in_use`.
    let seq_before = serving.prefix_seq;
    let rep = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(rep.pages_demoted, 3, "demote 8->5 VRAM pages (3 pages)");
    assert_eq!(rep.pages_promoted, 0);
    assert!(
        !rep.compute_stream_fenced,
        "cold idle demotion must not stall compute_stream behind background PCIe D2H spills"
    );
    assert!(backend.stream_waits.is_empty());
    assert!(backend.sync_events.is_empty(), "must not stall host thread");
    assert!(serving.prefix_seq > seq_before);

    // Verify Chain B (slot 20 + 21) is 100% untouched in VRAM.
    let slot20 = serving.cached.iter().find(|e| e.slot == 20).unwrap();
    assert_eq!(slot20.pages, act_root_pages);

    // Verify Chain A: slot 10's migrated Host-VMM pages propagated identically
    // into idle descendant slot 11's prefix `pages[0..2]`!
    let slot10 = serving.cached.iter().find(|e| e.slot == 10).unwrap();
    let slot11 = serving.cached.iter().find(|e| e.slot == 11).unwrap();
    assert_eq!(
        &slot11.pages[..2],
        &slot10.pages[..],
        "descendant slot 11 must observe ancestor slot 10's migrated page IDs"
    );
    assert!(
        slot10.pages.iter().all(|&p| p >= 10),
        "older root slot 10 must demote both own pages into Host-VMM (>=10)"
    );
    assert_eq!(
        slot11.pages[2..].iter().filter(|&&p| p >= 10).count(),
        1,
        "child slot 11 must demote 1 own page to satisfy the 3-page demotion budget"
    );
    assert_eq!(
        rep.descendants_updated, 1,
        "ancestor slot 10 migration must propagate into idle descendant slot 11"
    );
    // Check `entry.pages` tail matches `entry.lease.pages()` on every entry!
    for entry in &serving.cached {
        let lease = entry.lease.as_ref().unwrap();
        let off = entry.pages.len() - lease.pages().len();
        for (i, &pid) in lease.pages().iter().enumerate() {
            assert_eq!(entry.pages[off + i], pid as i32);
        }
    }

    // Before GPU events complete, displaced VRAM leases stay withheld in queue.
    assert!(pool.tier_stats().vram_in_use == 8);
    backend.complete_all_recorded();

    // Release Chain B (drop 4 VRAM pages) + poll retirements (frees 3 displaced VRAM
    // pages) -> VRAM free becomes 9/10 = 90% >= 40% promote floor -> promotes
    // Chain A's Host-VMM pages right back to GDDR7 VRAM!
    serving.cached.retain(|e| e.slot != 20 && e.slot != 21);
    let rep2 = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert!(
        rep2.retired_leases >= 1,
        "completed displaced leases retired"
    );
    assert_eq!(
        rep2.pages_promoted, 3,
        "all 3 Host-VMM pages must promote back into free GDDR7 VRAM"
    );
    let slot10_after = serving.cached.iter().find(|e| e.slot == 10).unwrap();
    let slot11_after = serving.cached.iter().find(|e| e.slot == 11).unwrap();
    assert_eq!(&slot11_after.pages[..2], &slot10_after.pages[..]);
    assert!(slot10_after.pages.iter().all(|&p| p < 10));
    assert!(slot11_after.pages.iter().all(|&p| p < 10));

    let snap = runtime.metrics().snapshot();
    assert_eq!(snap.demoted_pages, 3);
    assert_eq!(snap.promoted_pages, 3);
    assert_eq!(snap.demoted_pcie_bytes, 3 * 65_536);
    assert_eq!(snap.promoted_pcie_bytes, 3 * 65_536);
    assert_eq!(snap.gddr7_d2d_bytes, 6 * 8_192);
    assert_eq!(snap.migration_failures, 0);
}

#[test]
fn live_vmm_respects_dual_mode_p2p_pins_and_hides_host_vmm_pages_from_digest_cache() {
    use crate::dual_mode::p2p_transfer::WidePeerHydrationPolicy;
    use crate::dual_mode::transfer::{PeerRankMemory, PeerRowPool};
    use crate::dual_mode::TransferGeometry;
    use crate::session::KvPlane;

    let world = crate::rank_group::RankWorld::new(vec![0, 1]).expect("world");
    let contract = ember_core::ParallelismContract::dp_ep(
        2,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpExpertLayout::Interleaved,
        false,
    )
    .expect("dp2 contract")
    .with_dp_ep_narrow_lanes(8)
    .expect("narrow lanes");
    world.install_parallelism(contract).expect("install dp2");
    let dm = world.dual_mode_arc().expect("dual mode installed");
    let _ = dm.observe_wave(crate::dual_mode::DualModeObservation {
        active_lanes: 32,
        active_fleet_pages: 64,
        pages_per_rank: 1024,
        min_peer_free_pages: 900,
        pending_mirror_pages: 0,
    });
    assert_eq!(dm.active_mode(), crate::dual_mode::ExecutionMode::Wide);

    // Install a minimal 2-rank PeerMemoryTable so `acquire_wide_peer_hydration`
    // acquires a real RAII BAR1 P2P reader pin on Rank 0's checkpoint.
    for r in 0..2 {
        let base = ((r + 1) as u64) << 40;
        dm.register_peer_memory(PeerRankMemory {
            rank: r,
            context: (r + 1) as u64,
            kv_planes: vec![KvPlane {
                va: base + 0x0100_0000,
                page_bytes: 65_536,
                pages: 8,
                ..Default::default()
            }],
            state_pool: PeerRowPool {
                base_va: base + 0x2000_0000,
                row_stride: 4096,
                rows: 32,
            },
            state_block_rows: 1,
            histogram_pool: None,
        })
        .expect("register peer memory");
    }
    assert!(dm.peer_memory_table().is_some());

    let pool = PagePool::with_tiers(8, 16, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 7_500; // 6/8 triggers demote
    cfg.policy.demote_low_water_bps = 2_500;
    let mut runtime = VmmTierRuntime::new_mock(test_planes(8, 16), 8, 16, 0x1111, Some(&pool), cfg)
        .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.rank = 0;
    serving.page_tokens = 16;
    serving.stream = 0x2222;
    serving.kv_pool = Some(pool.clone());
    serving.test_world = Some(world);

    // Two idle checkpoints: slot 10 (3 VRAM pages) and slot 11 (3 VRAM pages) => 6/8 = 75%.
    let l10 = pool.lease_in_tier(PageTier::Vram, 3).unwrap();
    let p10: Vec<i32> = l10.pages().iter().map(|&p| p as i32).collect();
    let l11 = pool.lease_in_tier(PageTier::Vram, 3).unwrap();
    let p11: Vec<i32> = l11.pages().iter().map(|&p| p as i32).collect();
    let toks10: Vec<u32> = (0..48).collect();
    let toks11: Vec<u32> = (500..548).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        1,
        toks10.clone(),
        p10.clone(),
        l10,
        None,
        false,
        false,
    ));
    serving.cached.push_back(make_cached_entry(
        11,
        2,
        2,
        toks11.clone(),
        p11.clone(),
        l11,
        None,
        false,
        false,
    ));

    // Publish both checkpoints to DualModeWorldState via DualModeDigestCache.
    let mut digests = DualModeDigestCache::default();
    digests.sync_vmm_tier_state(serving.vmm_vram_page_limit(), 0);
    digests.sync_parked_checkpoints_filtered(0, &serving.cached, 16, &dm, false, |_| false);
    assert_eq!(dm.parked_checkpoint_count(), 2);

    // Rank 1 acquires a real RAII BAR1 P2P reader pin on Rank 0's slot 10!
    let chain10 = crate::session_cache::BlockChain::new(16, [0u8; 32], &toks10);
    let geom = TransferGeometry {
        page_bytes: 65_536,
        page_tokens: 16,
        state_row_bytes: 4096,
        histogram_bytes: 0,
        peer_bandwidth_gb_s: 27.0,
    };
    let pol = WidePeerHydrationPolicy {
        min_gain_tokens: 16,
        min_free_pages_headroom: 0,
        max_transfer_us: 100_000,
        prefill_tokens_per_ms: 1.0,
    };
    let pinned_hydration = dm
        .acquire_wide_peer_hydration(
            1,
            15,
            chain10.hashes(),
            toks10.len(),
            Some(&toks10),
            0,
            &BTreeSet::new(),
            64,
            geom,
            pol,
            true,
        )
        .expect("acquire hydration")
        .expect("slot 10 must be acquired and pinned");
    assert!(dm.is_parked_slot_p2p_pinned(0, 10));

    // Run maintenance: slot 10 MUST be skipped (P2P-pinned), while unpinned
    // slot 11 is retired from CheckpointIndex and demoted to Host-VMM!
    let rep = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(rep.pages_demoted, 3, "only unpinned slot 11 demoted");
    let s10 = serving.cached.iter().find(|e| e.slot == 10).unwrap();
    let s11 = serving.cached.iter().find(|e| e.slot == 11).unwrap();
    assert_eq!(s10.pages, p10, "P2P-pinned slot 10 must stay in VRAM");
    assert!(
        s11.pages.iter().all(|&p| p >= 8),
        "unpinned slot 11 must move to Host-VMM (>=8)"
    );

    // Re-sync DualModeDigestCache with updated VMM migration epoch:
    // slot 11's Host-VMM pages must NOT be re-published for BAR1 P2P OR
    // returned by `lookup_cached_block_page`!
    let mig_epoch = runtime.metrics().snapshot().async_migrations_started;
    digests.sync_vmm_tier_state(serving.vmm_vram_page_limit(), mig_epoch);
    digests.sync_parked_checkpoints_filtered(0, &serving.cached, 16, &dm, false, |_| false);
    assert_eq!(
        dm.parked_checkpoint_count(),
        1,
        "only VRAM-resident slot 10 remains published; Host-VMM slot 11 excluded"
    );
    let _ = digests.refresh_cached(&serving.cached, 16);
    let s11_chain = crate::session_cache::BlockChain::new(16, [0u8; 32], &toks11);
    for &d in s11_chain.hashes() {
        assert_eq!(
            digests.lookup_cached_block_page(d),
            None,
            "Host-VMM block must never be returned as a VRAM local-D2D source"
        );
    }

    // Release P2P pin on slot 10 cleanly via RAII Drop.
    drop(pinned_hydration);
    assert!(!dm.is_parked_slot_p2p_pinned(0, 10));
}

#[test]
fn live_vmm_dma_failure_rolls_back_without_mutating_cached_pages_and_metrics_splice() {
    let pool = PagePool::with_tiers(8, 16, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 5_000;
    cfg.policy.demote_low_water_bps = 2_500;
    let mut runtime = VmmTierRuntime::new_mock(test_planes(8, 16), 8, 16, 0x3333, Some(&pool), cfg)
        .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();
    backend.fail_copy = true;

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.kv_pool = Some(pool.clone());
    let lease = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let orig_pages: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        1,
        (0..64).collect(),
        orig_pages.clone(),
        lease,
        None,
        false,
        false,
    ));

    let rep = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(rep.pages_demoted, 0);
    assert_eq!(serving.cached[0].pages, orig_pages);
    assert_eq!(runtime.metrics().snapshot().migration_failures, 1);

    // Verify Prometheus & JSON metrics rendering (counters + live tier gauges).
    let snap = runtime.metrics().snapshot();
    assert_eq!(snap.vram_capacity_pages, 8);
    assert_eq!(snap.vram_used_pages, 4);
    assert_eq!(snap.host_capacity_pages, 16);
    assert_eq!(snap.host_used_pages, 0);
    let mut prom = String::from("ember_up 1\n");
    append_vmm_metrics_text(&mut prom, snap);
    assert!(prom.contains("ember_vmm_tier_migration_failures_total 1\n"));
    assert!(prom.contains("ember_vmm_tier_demoted_pages_total 0\n"));
    assert!(prom.contains("ember_vmm_tier_vram_capacity_pages 8\n"));
    assert!(prom.contains("ember_vmm_tier_vram_used_pages 4\n"));
    assert!(prom.contains("ember_vmm_tier_host_capacity_pages 16\n"));
    assert!(prom.contains("ember_vmm_tier_host_used_pages 0\n"));

    let mut json_buf = String::from("{\"ember_up\":1");
    append_vmm_metrics_json_fields(&mut json_buf, true, snap);
    json_buf.push('}');
    let parsed: serde_json::Value = serde_json::from_str(&json_buf).expect("valid json");
    assert_eq!(parsed["ember_vmm_tier_migration_failures_total"], 1);
    assert_eq!(parsed["ember_vmm_tier_demoted_pages_total"], 0);
    assert_eq!(parsed["ember_vmm_tier_vram_capacity_pages"], 8);
    assert_eq!(parsed["ember_vmm_tier_vram_used_pages"], 4);
    assert_eq!(parsed["ember_vmm_tier_host_capacity_pages"], 16);
    assert_eq!(parsed["ember_vmm_tier_host_used_pages"], 0);

    let mut obj = serde_json::json!({"ember_up": 1});
    insert_vmm_metrics_json(&mut obj, snap);
    assert_eq!(obj["ember_vmm_tier_migration_failures_total"], 1);
    assert_eq!(obj["ember_vmm_tier_vram_capacity_pages"], 8);
    assert_eq!(obj["ember_vmm_tier_host_capacity_pages"], 16);

    // Verify `MetricsSnapshot` scrape integration (attaching vs unattached).
    let snapshot = crate::serve::front::MetricsSnapshot::default();
    snapshot.publish("ember_up 1\n".to_owned(), "{\"ember_up\":1}".to_owned());
    let plain_prom = snapshot
        .render_for_scrape(
            false,
            crate::engram_resident::EngramResidentCounters::default(),
            0,
        )
        .expect("rendered")
        .expect("ok");
    assert!(
        !plain_prom.contains("ember_vmm_tier_"),
        "single-tier pure-VRAM boot must emit zero VMM tier series"
    );
    snapshot.attach_vmm_tier_metrics(runtime.metrics());
    let vmm_prom = snapshot
        .render_for_scrape(
            false,
            crate::engram_resident::EngramResidentCounters::default(),
            0,
        )
        .expect("rendered")
        .expect("ok");
    assert!(vmm_prom.contains("ember_vmm_tier_migration_failures_total 1\n"));
    assert!(vmm_prom.contains("ember_vmm_tier_vram_capacity_pages 8\n"));
    assert!(vmm_prom.contains("ember_vmm_tier_host_capacity_pages 16\n"));
    let vmm_json = snapshot
        .render_for_scrape(
            true,
            crate::engram_resident::EngramResidentCounters::default(),
            0,
        )
        .expect("rendered")
        .expect("ok");
    let parsed_front: serde_json::Value =
        serde_json::from_str(&vmm_json).expect("front json must parse cleanly");
    assert_eq!(parsed_front["ember_vmm_tier_migration_failures_total"], 1);
    assert_eq!(parsed_front["ember_vmm_tier_vram_capacity_pages"], 8);
    assert_eq!(parsed_front["ember_vmm_tier_host_capacity_pages"], 16);
}

#[test]
fn live_vmm_mid_subtree_p2p_pin_bumps_resync_epoch_and_republishes_earlier_slots() {
    use crate::dual_mode::p2p_transfer::WidePeerHydrationPolicy;
    use crate::dual_mode::transfer::{PeerRankMemory, PeerRowPool};
    use crate::dual_mode::TransferGeometry;
    use crate::session::KvPlane;

    let world = crate::rank_group::RankWorld::new(vec![0, 1]).expect("world");
    let contract = ember_core::ParallelismContract::dp_ep(
        2,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpExpertLayout::Interleaved,
        false,
    )
    .expect("dp2 contract")
    .with_dp_ep_narrow_lanes(8)
    .expect("narrow lanes");
    world.install_parallelism(contract).expect("install dp2");
    let dm = world.dual_mode_arc().expect("dual mode installed");
    let _ = dm.observe_wave(crate::dual_mode::DualModeObservation {
        active_lanes: 32,
        active_fleet_pages: 64,
        pages_per_rank: 1024,
        min_peer_free_pages: 900,
        pending_mirror_pages: 0,
    });
    for r in 0..2 {
        let base = ((r + 1) as u64) << 40;
        dm.register_peer_memory(PeerRankMemory {
            rank: r,
            context: (r + 1) as u64,
            kv_planes: vec![KvPlane {
                va: base + 0x0100_0000,
                page_bytes: 65_536,
                pages: 8,
                ..Default::default()
            }],
            state_pool: PeerRowPool {
                base_va: base + 0x2000_0000,
                row_stride: 4096,
                rows: 32,
            },
            state_block_rows: 1,
            histogram_pool: None,
        })
        .expect("register peer");
    }

    let pool = PagePool::with_tiers(8, 16, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut runtime = VmmTierRuntime::new_mock(
        test_planes(8, 16),
        8,
        16,
        0x4444,
        Some(&pool),
        VmmTierRuntimeConfig::default(),
    )
    .expect("runtime");

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.rank = 0;
    serving.page_tokens = 16;
    serving.kv_pool = Some(pool.clone());
    serving.test_world = Some(world.clone());

    // Root slot 10 -> Child slot 11, both published in DualMode parked index.
    let l10 = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let p10: Vec<i32> = l10.pages().iter().map(|&p| p as i32).collect();
    let l11 = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let mut p11 = p10.clone();
    p11.extend(l11.pages().iter().map(|&p| p as i32));
    let toks10: Vec<u32> = (10..42).collect();
    let toks11: Vec<u32> = (10..74).collect();
    serving.cached.push_back(make_cached_entry(
        10, 1, 1, toks10, p10, l10, None, false, false,
    ));
    serving.cached.push_back(make_cached_entry(
        11,
        2,
        2,
        toks11.clone(),
        p11,
        l11,
        Some(10),
        false,
        false,
    ));

    let mut digests = crate::dual_mode::digest_cache::DualModeDigestCache::default();
    digests.sync_vmm_tier_state(Some(8), runtime.migration_epoch());
    digests.sync_parked_checkpoints_filtered(0, &serving.cached, 16, &dm, false, |_| false);
    assert_eq!(dm.parked_checkpoint_count(), 2);

    // Pin child slot 11 on rank 0 (simulating a concurrent peer pin arriving
    // after root slot 10 is already retired mid-subtree).
    let chain11 = crate::session_cache::BlockChain::new(16, [0u8; 32], &toks11);
    let geom = TransferGeometry {
        page_bytes: 65_536,
        page_tokens: 16,
        state_row_bytes: 4096,
        histogram_bytes: 0,
        peer_bandwidth_gb_s: 27.0,
    };
    let pol = WidePeerHydrationPolicy {
        min_gain_tokens: 16,
        min_free_pages_headroom: 0,
        max_transfer_us: 100_000,
        prefill_tokens_per_ms: 1.0,
    };
    let pinned_child = dm
        .acquire_wide_peer_hydration(
            1,
            15,
            chain11.hashes(),
            toks11.len(),
            Some(&toks11),
            0,
            &BTreeSet::new(),
            64,
            geom,
            pol,
            true,
        )
        .expect("acquire hydration")
        .expect("rank 1 must pin rank 0 slot 11");
    assert!(dm.is_parked_slot_p2p_pinned(0, 11));

    let epoch_before = runtime.migration_epoch();
    let status = retire_subtree_for_vmm_migration(&dm, 0, &[10, 11], &mut runtime);
    assert_eq!(status, SubtreeRetireStatus::Pinned { retired_any: true });
    assert!(
        runtime.migration_epoch() > epoch_before,
        "aborting mid-subtree after retiring slot 10 must advance resync epoch"
    );
    // Slot 10 was retired before slot 11 returned PinnedByPeer, leaving only
    // slot 11 temporarily in the index.
    assert_eq!(dm.parked_checkpoint_count(), 1);

    // Next wave's `invalidate_synced_slots` + `sync_vmm_tier_state` +
    // `sync_parked_checkpoints_filtered` must immediately re-publish slot 10
    // without waiting for any cache mutation or wiping untouched chains.
    digests.invalidate_synced_slots(&[10, 11]);
    digests.sync_vmm_tier_state(Some(8), runtime.migration_epoch());
    digests.sync_parked_checkpoints_filtered(0, &serving.cached, 16, &dm, false, |_| false);
    assert_eq!(
        dm.parked_checkpoint_count(),
        2,
        "aborted subtree's untouched root slot 10 must be re-published immediately"
    );

    drop(pinned_child);
}

#[test]
fn live_vmm_demotion_order_matches_idle_victim_rank_active_window_and_gdsf() {
    // 8 VRAM pages, 16 Host-VMM pages; demote from 8 -> 6 (exactly 2 pages = 1 entry)
    // per step so we observe exact victim priority order matching `idle_victim_rank_with`.
    let pool = PagePool::with_tiers(8, 16, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 9_000;
    cfg.policy.demote_low_water_bps = 7_500;
    cfg.policy.max_demote_bytes_per_step = 2 * 65_536;
    let mut runtime = VmmTierRuntime::new_mock(test_planes(8, 16), 8, 16, 0x5555, Some(&pool), cfg)
        .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.kv_pool = Some(pool.clone());
    let now_ms = 120_000;
    serving.cache_now_override = Some(now_ms);

    // Four 2-page idle entries with identical `protection_tier` exercising
    // coldness-first VMM tiering priority `(protection_tier, active, gdsf, !reply)`:
    // - slot 11: inactive exact boundary, 0 hits (coldest -> demotes 1st!)
    // - slot 10: active-window reply leaf, 0 hits (active, reply tie-breaks before slot 12 -> demotes 2nd!)
    // - slot 12: active-window exact boundary, 0 hits (demotes 3rd!)
    // - slot 13: active-window exact boundary, high multi-hit GDSF (stays hottest!)
    let mut e10 = {
        let l = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let p: Vec<i32> = l.pages().iter().map(|&x| x as i32).collect();
        make_cached_entry(10, 10, 99, (0..32).collect(), p, l, None, false, false)
    };
    e10.link.as_mut().unwrap().reply = true;
    e10.last_active_ms = now_ms;

    let mut e11 = {
        let l = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let p: Vec<i32> = l.pages().iter().map(|&x| x as i32).collect();
        make_cached_entry(11, 11, 50, (32..64).collect(), p, l, None, false, false)
    };
    e11.last_active_ms = 1; // far outside active window

    let mut e12 = {
        let l = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let p: Vec<i32> = l.pages().iter().map(|&x| x as i32).collect();
        make_cached_entry(12, 12, 50, (64..96).collect(), p, l, None, false, false)
    };
    e12.last_active_ms = now_ms; // inside active window, 0 extra hits

    let mut e13 = {
        let l = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let p: Vec<i32> = l.pages().iter().map(|&x| x as i32).collect();
        make_cached_entry(13, 13, 10, (96..128).collect(), p, l, None, false, false)
    };
    e13.last_active_ms = now_ms; // inside active window, 20 hits -> high GDSF band!
    for _ in 0..20 {
        serving.host_tier.prefix_hits.record_hit(13);
    }

    // Push in reverse order so deque position cannot accidentally mask ranking.
    serving.cached.push_back(e13);
    serving.cached.push_back(e12);
    serving.cached.push_back(e11);
    serving.cached.push_back(e10);

    // Step 1: 8/8 VRAM -> demotes 2 pages -> MUST pick cold inactive exact
    // boundary slot 11 BEFORE fresh active-window reply leaf slot 10!
    let r1 = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(r1.pages_demoted, 2);
    backend.complete_all_recorded();
    let _ = runtime.poll_retirements(&mut backend).unwrap();
    assert!(
        serving
            .cached
            .iter()
            .find(|e| e.slot == 11)
            .unwrap()
            .pages
            .iter()
            .all(|&p| p >= 8),
        "stale inactive exact boundary slot 11 must demote before active reply leaf slot 10"
    );
    assert!(
        serving
            .cached
            .iter()
            .find(|e| e.slot == 10)
            .unwrap()
            .pages
            .iter()
            .all(|&p| p < 8),
        "active-window reply leaf slot 10 must stay in VRAM after step 1"
    );

    // Step 2: lower threshold to demote 2 more pages (6 -> 4) -> among equally
    // active 0-hit entries, reply leaf slot 10 tie-breaks ahead of exact boundary slot 12!
    let mut cfg2 = cfg;
    cfg2.policy.demote_high_water_bps = 7_500;
    cfg2.policy.demote_low_water_bps = 5_000;
    let mut rt2 = VmmTierRuntime::new_mock(test_planes(8, 16), 8, 16, 0x5556, Some(&pool), cfg2)
        .expect("rt2");
    let r2 = serving.step_vmm_tier_maintenance_with(&mut rt2, &pool, &mut backend);
    assert_eq!(r2.pages_demoted, 2);
    backend.complete_all_recorded();
    let _ = rt2.poll_retirements(&mut backend).unwrap();
    assert!(
        serving
            .cached
            .iter()
            .find(|e| e.slot == 10)
            .unwrap()
            .pages
            .iter()
            .all(|&p| p >= 8),
        "within the same activity/GDSF band, reply leaf slot 10 must demote before exact boundary slot 12"
    );
    assert!(
        serving
            .cached
            .iter()
            .find(|e| e.slot == 12)
            .unwrap()
            .pages
            .iter()
            .all(|&p| p < 8),
        "exact boundary slot 12 stays in VRAM after step 2"
    );

    // Step 3: lower threshold to demote 2 more pages (4 -> 2) -> MUST pick
    // 0-hit active slot 12 before 20-hit GDSF-protected slot 13 (even though
    // slot 13 has older `last_used = 10 < 50`)!
    let mut cfg3 = cfg;
    cfg3.policy.demote_high_water_bps = 5_000;
    cfg3.policy.demote_low_water_bps = 2_500;
    let mut rt3 = VmmTierRuntime::new_mock(test_planes(8, 16), 8, 16, 0x5557, Some(&pool), cfg3)
        .expect("rt3");
    let r3 = serving.step_vmm_tier_maintenance_with(&mut rt3, &pool, &mut backend);
    assert_eq!(r3.pages_demoted, 2);
    backend.complete_all_recorded();
    let _ = rt3.poll_retirements(&mut backend).unwrap();
    assert!(
        serving
            .cached
            .iter()
            .find(|e| e.slot == 12)
            .unwrap()
            .pages
            .iter()
            .all(|&p| p >= 8),
        "low-GDSF active slot 12 must demote before 20-hit GDSF slot 13"
    );
    assert!(
        serving
            .cached
            .iter()
            .find(|e| e.slot == 13)
            .unwrap()
            .pages
            .iter()
            .all(|&p| p < 8),
        "20-hit GDSF active slot 13 must remain resident in GDDR7 VRAM"
    );
}

#[test]
#[ignore = "CPU release microbenchmark suite for live wave-boundary VMM maintenance"]
fn bench_vmm_tier_live_suite() {
    fn mix(h: u64, v: u64) -> u64 {
        let z = (h ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        z ^ (z >> 32)
    }

    // Case 1: 2,048 cached prefixes in depth-4 chains (512 chains × 4 turns),
    // 8 pages/entry (16,384 VRAM pages total), 25 demote steps under pressure
    // (64 pages/step -> ~8 root/child entries + descendant propagation per step).
    {
        let mut times = [0.0f64; 5];
        let mut last_ck = 0u64;
        for time_slot in &mut times {
            let vram_pages = 18_000usize;
            let host_pages = 32_000usize;
            let pool = PagePool::with_tiers(
                vram_pages,
                host_pages,
                KvHygiene::Off,
                PageAllocPolicy::Buddy,
            );
            let mut cfg = VmmTierRuntimeConfig::default();
            cfg.policy.demote_high_water_bps = 8_000;
            cfg.policy.demote_low_water_bps = 5_000;
            cfg.policy.max_demote_bytes_per_step = 64 * 65_536;
            let mut runtime = VmmTierRuntime::new_mock(
                test_planes(vram_pages as u64, host_pages as u64),
                vram_pages as u64,
                host_pages as u64,
                0x7777,
                Some(&pool),
                cfg,
            )
            .unwrap();
            let mut backend = MockLiveVmmBackend::new();
            let mut serving = crate::serve::tests::replay_serving(false, &[], false);
            serving.page_tokens = 16;
            serving.stream = 0x8888;
            serving.kv_pool = Some(pool.clone());
            serving.cache_now_override = Some(200_000);

            // Build 512 chains of depth 4 (2,048 entries, 8 pages/entry = 16,384 VRAM pages)
            let mut seq = 1u64;
            let mut slot = 10i64;
            for c in 0..512usize {
                let mut parent_slot: Option<i64> = None;
                let mut prefix_pages: Vec<i32> = Vec::new();
                for d in 0..4usize {
                    let lease = pool.lease_in_tier(PageTier::Vram, 8).unwrap();
                    prefix_pages.extend(lease.pages().iter().map(|&p| p as i32));
                    let last_used = ((c as u64).wrapping_mul(131) + d as u64) % 10_000;
                    let mut entry = make_cached_entry(
                        slot,
                        seq,
                        last_used,
                        vec![1u32; (d + 1) * 16],
                        prefix_pages.clone(),
                        lease,
                        parent_slot,
                        false,
                        d > 0,
                    );
                    entry.last_active_ms = if c % 3 == 0 { 200_000 } else { 10_000 };
                    // Make 1/16 of chains live at leaf to exercise active_subtrees propagation
                    if c % 16 == 0 && d == 3 {
                        entry.in_use = true;
                    }
                    serving.cached.push_back(entry);
                    parent_slot = Some(slot);
                    slot += 1;
                    seq += 1;
                }
            }

            let mut ck = 0u64;
            let t0 = std::time::Instant::now();
            for _ in 0..25 {
                let rep = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
                backend.complete_all_recorded();
                ck = mix(ck, rep.pages_demoted as u64);
                ck = mix(ck, rep.entries_migrated as u64);
                ck = mix(ck, rep.descendants_updated as u64);
                ck = mix(ck, rep.pcie_bytes);
            }
            *time_slot = t0.elapsed().as_secs_f64() * 1e6 / 25.0;
            for e in &serving.cached {
                ck = mix(ck, e.slot as u64);
                ck = mix(ck, *e.pages.first().unwrap_or(&0) as u64);
                ck = mix(ck, *e.pages.last().unwrap_or(&0) as u64);
            }
            last_ck = ck;
        }
        times.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH live_vmm_demote_2048entries_depth4: median={:.3} us/step runs={:.3?} ck={:#018x}",
            times[2], times, last_ck
        );
    }

    // Case 2: 4,096 cached prefixes in depth-8 chains (512 chains × 8 turns),
    // 8 pages/entry (32,768 VRAM pages total), 20 demote steps (128 pages/step).
    {
        let mut times = [0.0f64; 5];
        let mut last_ck = 0u64;
        for time_slot in &mut times {
            let vram_pages = 36_000usize;
            let host_pages = 64_000usize;
            let pool = PagePool::with_tiers(
                vram_pages,
                host_pages,
                KvHygiene::Off,
                PageAllocPolicy::Buddy,
            );
            let mut cfg = VmmTierRuntimeConfig::default();
            cfg.policy.demote_high_water_bps = 8_000;
            cfg.policy.demote_low_water_bps = 5_000;
            cfg.policy.max_demote_bytes_per_step = 128 * 65_536;
            let mut runtime = VmmTierRuntime::new_mock(
                test_planes(vram_pages as u64, host_pages as u64),
                vram_pages as u64,
                host_pages as u64,
                0x7778,
                Some(&pool),
                cfg,
            )
            .unwrap();
            let mut backend = MockLiveVmmBackend::new();
            let mut serving = crate::serve::tests::replay_serving(false, &[], false);
            serving.page_tokens = 16;
            serving.stream = 0x8889;
            serving.kv_pool = Some(pool.clone());
            serving.cache_now_override = Some(200_000);

            let mut seq = 1u64;
            let mut slot = 10i64;
            for c in 0..512usize {
                let mut parent_slot: Option<i64> = None;
                let mut prefix_pages: Vec<i32> = Vec::new();
                for d in 0..8usize {
                    let lease = pool.lease_in_tier(PageTier::Vram, 8).unwrap();
                    prefix_pages.extend(lease.pages().iter().map(|&p| p as i32));
                    let last_used = ((c as u64).wrapping_mul(257) + d as u64) % 20_000;
                    let mut entry = make_cached_entry(
                        slot,
                        seq,
                        last_used,
                        vec![1u32; (d + 1) * 16],
                        prefix_pages.clone(),
                        lease,
                        parent_slot,
                        false,
                        d > 0,
                    );
                    entry.last_active_ms = if c % 4 == 0 { 200_000 } else { 10_000 };
                    if c % 16 == 0 && d == 7 {
                        entry.in_use = true;
                    }
                    serving.cached.push_back(entry);
                    parent_slot = Some(slot);
                    slot += 1;
                    seq += 1;
                }
            }

            let mut ck = 0u64;
            let t0 = std::time::Instant::now();
            for _ in 0..20 {
                let rep = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
                backend.complete_all_recorded();
                ck = mix(ck, rep.pages_demoted as u64);
                ck = mix(ck, rep.entries_migrated as u64);
                ck = mix(ck, rep.descendants_updated as u64);
                ck = mix(ck, rep.pcie_bytes);
            }
            *time_slot = t0.elapsed().as_secs_f64() * 1e6 / 20.0;
            for e in &serving.cached {
                ck = mix(ck, e.slot as u64);
                ck = mix(ck, *e.pages.first().unwrap_or(&0) as u64);
                ck = mix(ck, *e.pages.last().unwrap_or(&0) as u64);
            }
            last_ck = ck;
        }
        times.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH live_vmm_demote_4096entries_depth8: median={:.3} us/step runs={:.3?} ck={:#018x}",
            times[2], times, last_ck
        );
    }
}

#[test]
fn live_vmm_sparse_slot_and_duplicate_slot_parity() {
    let pool = PagePool::with_tiers(12, 24, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 7_500;
    cfg.policy.demote_low_water_bps = 5_000;
    cfg.policy.max_demote_bytes_per_step = 2 * 65_536;
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(12, 24), 12, 24, 0x9991, Some(&pool), cfg).unwrap();
    let mut backend = MockLiveVmmBackend::new();
    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xaaaa;
    serving.kv_pool = Some(pool.clone());
    serving.cache_now_override = Some(100_000);

    // Include a negative sentinel slot and high slots >= LIVE_DENSE_SLOT_LIMIT (32,768)
    // to exercise the `SparseSlotGraph` fallback path, plus duplicate child slot entries.
    let l_neg = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let l_root = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let l_child1 = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let l_child2 = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let l_live_root = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let l_live_leaf = pool.lease_in_tier(PageTier::Vram, 2).unwrap();

    let root_pages: Vec<i32> = l_root.pages().iter().map(|&p| p as i32).collect();
    let mut child1_pages = root_pages.clone();
    child1_pages.extend(l_child1.pages().iter().map(|&p| p as i32));
    let mut child2_pages = root_pages.clone();
    child2_pages.extend(l_child2.pages().iter().map(|&p| p as i32));
    let live_root_pages: Vec<i32> = l_live_root.pages().iter().map(|&p| p as i32).collect();
    let mut live_leaf_pages = live_root_pages.clone();
    live_leaf_pages.extend(l_live_leaf.pages().iter().map(|&p| p as i32));

    let high_root = (LIVE_DENSE_SLOT_LIMIT as i64) + 100;
    let high_child = high_root + 1;
    let high_live_root = high_root + 2;
    let high_live_leaf = high_root + 3;

    serving.cached.push_back(make_cached_entry(
        -1,
        1,
        1,
        vec![1; 16],
        l_neg.pages().iter().map(|&p| p as i32).collect(),
        l_neg,
        None,
        false,
        false,
    ));
    serving.cached.push_back(make_cached_entry(
        high_root,
        2,
        2, // coldest eligible entry
        vec![2; 16],
        root_pages,
        l_root,
        None,
        false,
        false,
    ));
    // Two entries sharing the same descendant slot `high_child`: both must receive swaps!
    serving.cached.push_back(make_cached_entry(
        high_child,
        3,
        50,
        vec![2; 32],
        child1_pages,
        l_child1,
        Some(high_root),
        false,
        false,
    ));
    serving.cached.push_back(make_cached_entry(
        high_child,
        4,
        60,
        vec![2; 32],
        child2_pages,
        l_child2,
        Some(high_root),
        false,
        false,
    ));
    // Active leaf protects its sparse ancestor `high_live_root` even with oldest `last_used = 0`.
    serving.cached.push_back(make_cached_entry(
        high_live_root,
        5,
        0,
        vec![3; 16],
        live_root_pages,
        l_live_root,
        None,
        false,
        false,
    ));
    let mut live_leaf = make_cached_entry(
        high_live_leaf,
        6,
        0,
        vec![3; 32],
        live_leaf_pages,
        l_live_leaf,
        Some(high_live_root),
        false,
        false,
    );
    live_leaf.in_use = true;
    serving.cached.push_back(live_leaf);

    let mut graph = SparseSlotGraph::build(&serving.cached, None, 0, None, &runtime);
    let mut slots = Vec::new();
    graph.collect_subtree(high_live_leaf, &mut slots);
    assert_eq!(slots, [high_live_leaf]);
    graph.collect_subtree(high_root, &mut slots);
    assert_eq!(slots, [high_root, high_child]);
    // Add a fork after the duplicate edges and a back edge to the root.
    graph
        .children
        .get_mut(&high_root)
        .unwrap()
        .push(high_live_root);
    graph
        .children
        .insert(high_child, SlotBucket::One(high_root));
    graph.collect_subtree(high_root, &mut slots);
    assert_eq!(
        slots,
        [high_root, high_child, high_live_root, high_live_leaf]
    );
    drop(graph);

    let rep = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(rep.entries_migrated, 1);
    assert_eq!(rep.pages_demoted, 2);
    assert_eq!(
        rep.descendants_updated, 2,
        "both duplicate-slot descendant entries must be updated"
    );
    let new_root_pages = serving
        .cached
        .iter()
        .find(|e| e.slot == high_root)
        .unwrap()
        .pages
        .clone();
    assert!(new_root_pages.iter().all(|&p| p >= 12));
    for desc in serving.cached.iter().filter(|e| e.slot == high_child) {
        assert_eq!(&desc.pages[..2], &new_root_pages[..2]);
    }
    // Live ancestor must remain untouched in VRAM!
    assert!(serving
        .cached
        .iter()
        .find(|e| e.slot == high_live_root)
        .unwrap()
        .pages
        .iter()
        .all(|&p| p < 12));
}

#[test]
fn live_vmm_protects_ancestors_of_shared_readers_and_row_reuse_inflight_and_updates_page_base() {
    for &slot_base in &[10i64, (LIVE_DENSE_SLOT_LIMIT as i64) + 100] {
        let pool = PagePool::with_tiers(12, 24, KvHygiene::Off, PageAllocPolicy::Buddy);
        let mut cfg = VmmTierRuntimeConfig::default();
        cfg.policy.demote_high_water_bps = 5_000;
        cfg.policy.demote_low_water_bps = 2_500;
        cfg.policy.max_demote_bytes_per_step = 64 * 1024 * 1024;
        let mut runtime =
            VmmTierRuntime::new_mock(test_planes(12, 24), 12, 24, 0x8811, Some(&pool), cfg)
                .expect("runtime");
        let mut backend = MockLiveVmmBackend::new();

        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.page_tokens = 16;
        serving.kv_pool = Some(pool.clone());

        // 1. Ancestor protected by a descendant with `shared_readers > 0` (even if `in_use == false`).
        let l_sr_root = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let p_sr_root: Vec<i32> = l_sr_root.pages().iter().map(|&p| p as i32).collect();
        let l_sr_child = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let mut p_sr_child = p_sr_root.clone();
        p_sr_child.extend(l_sr_child.pages().iter().map(|&p| p as i32));
        serving.cached.push_back(make_cached_entry(
            slot_base,
            1,
            0,
            vec![1; 32],
            p_sr_root.clone(),
            l_sr_root,
            None,
            false,
            false,
        ));
        let mut sr_child = make_cached_entry(
            slot_base + 1,
            2,
            0,
            vec![1; 64],
            p_sr_child,
            l_sr_child,
            Some(slot_base),
            false,
            false,
        );
        sr_child.shared_readers = 1;
        serving.cached.push_back(sr_child);

        // 2. Ancestor protected by a descendant with `row_reuse_inflight == true` (`in_use == false`).
        let l_rr_root = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let p_rr_root: Vec<i32> = l_rr_root.pages().iter().map(|&p| p as i32).collect();
        let l_rr_child = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let mut p_rr_child = p_rr_root.clone();
        p_rr_child.extend(l_rr_child.pages().iter().map(|&p| p as i32));
        serving.cached.push_back(make_cached_entry(
            slot_base + 2,
            3,
            0,
            vec![2; 32],
            p_rr_root.clone(),
            l_rr_root,
            None,
            false,
            false,
        ));
        let mut rr_child = make_cached_entry(
            slot_base + 3,
            4,
            0,
            vec![2; 64],
            p_rr_child,
            l_rr_child,
            Some(slot_base + 2),
            false,
            false,
        );
        rr_child.row_reuse_inflight = true;
        serving.cached.push_back(rr_child);

        // 3. Idle root + idle descendant: must demote and keep `page_base == pages[0]`.
        let l_idle_root = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let p_idle_root: Vec<i32> = l_idle_root.pages().iter().map(|&p| p as i32).collect();
        let l_idle_child = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let mut p_idle_child = p_idle_root.clone();
        p_idle_child.extend(l_idle_child.pages().iter().map(|&p| p as i32));
        serving.cached.push_back(make_cached_entry(
            slot_base + 4,
            5,
            10,
            vec![3; 32],
            p_idle_root,
            l_idle_root,
            None,
            false,
            false,
        ));
        serving.cached.push_back(make_cached_entry(
            slot_base + 5,
            6,
            20,
            vec![3; 64],
            p_idle_child,
            l_idle_child,
            Some(slot_base + 4),
            false,
            false,
        ));

        let rep = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
        assert!(rep.pages_demoted >= 2);
        // Both protected ancestors MUST remain in VRAM untouched.
        assert_eq!(
            serving
                .cached
                .iter()
                .find(|e| e.slot == slot_base)
                .unwrap()
                .pages,
            p_sr_root,
            "shared_readers>0 descendant must protect ancestor (slot_base={slot_base})"
        );
        assert_eq!(
            serving
                .cached
                .iter()
                .find(|e| e.slot == slot_base + 2)
                .unwrap()
                .pages,
            p_rr_root,
            "row_reuse_inflight descendant must protect ancestor (slot_base={slot_base})"
        );
        // Migrated idle root AND descendant MUST both have `page_base == pages[0]`.
        let root_after = serving
            .cached
            .iter()
            .find(|e| e.slot == slot_base + 4)
            .unwrap();
        let child_after = serving
            .cached
            .iter()
            .find(|e| e.slot == slot_base + 5)
            .unwrap();
        assert!(root_after.pages.iter().all(|&p| p >= 12));
        assert_eq!(root_after.page_base, i64::from(root_after.pages[0]));
        assert_eq!(&child_after.pages[..2], &root_after.pages[..2]);
        assert_eq!(child_after.page_base, i64::from(child_after.pages[0]));
    }
}

#[test]
fn live_vmm_maintenance_immediately_resyncs_dual_mode_wide_parked_checkpoints() {
    use std::collections::BTreeSet;
    use std::time::Duration;

    use crate::dual_mode::p2p_transfer::WidePeerHydrationPolicy;
    use crate::dual_mode::transfer::{PeerRankMemory, PeerRowPool};
    use crate::dual_mode::{DualModeObservation, ExecutionMode, TransferGeometry};
    use crate::rank_group::RankWorld;
    use crate::session::KvPlane;

    let world = RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5)).unwrap();
    let contract = ember_core::ParallelismContract::dp_ep(
        2,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpExpertLayout::Interleaved,
        false,
    )
    .unwrap()
    .with_dp_ep_narrow_lanes(4)
    .unwrap();
    world.install_parallelism(contract).unwrap();
    let dm = world.dual_mode_arc().unwrap();
    let _ = dm.observe_wave(DualModeObservation {
        active_lanes: 16,
        active_fleet_pages: 0,
        pages_per_rank: 8,
        min_peer_free_pages: 8,
        pending_mirror_pages: 0,
    });
    assert_eq!(dm.active_mode(), ExecutionMode::Wide);
    for r in 0..2usize {
        let base = (r as u64 + 1) << 32;
        let _ = dm
            .register_peer_memory(PeerRankMemory {
                rank: r,
                context: (r + 1) as u64,
                kv_planes: vec![KvPlane {
                    va: base + (1 << 24),
                    pages: 8,
                    page_bytes: 65_536,
                    ..Default::default()
                }],
                state_pool: PeerRowPool {
                    base_va: base + (1 << 28),
                    row_stride: 4096,
                    rows: 32,
                },
                state_block_rows: 1,
                histogram_pool: None,
            })
            .unwrap();
    }

    let pool = PagePool::with_tiers(8, 16, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 6_000;
    cfg.policy.demote_low_water_bps = 4_000;
    cfg.policy.max_demote_bytes_per_step = 64 * 1024 * 1024;
    let mut runtime = VmmTierRuntime::new_mock(test_planes(8, 16), 8, 16, 0x2222, Some(&pool), cfg)
        .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.rank = 0;
    serving.page_tokens = 16;
    serving.session_cache = true;
    serving.kv_pool = Some(pool.clone());
    serving.test_world = Some(world);

    // Two idle 3-page checkpoints: slot 10 (older, demoted first) and slot 11 (newer, stays VRAM).
    let l10 = pool.lease_in_tier(PageTier::Vram, 3).unwrap();
    let p10: Vec<i32> = l10.pages().iter().map(|&p| p as i32).collect();
    let l11 = pool.lease_in_tier(PageTier::Vram, 3).unwrap();
    let p11: Vec<i32> = l11.pages().iter().map(|&p| p as i32).collect();
    let toks10: Vec<u32> = (100..148).collect();
    let toks11: Vec<u32> = (600..648).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        1,
        toks10.clone(),
        p10,
        l10,
        None,
        false,
        false,
    ));
    serving.cached.push_back(make_cached_entry(
        11,
        2,
        100,
        toks11.clone(),
        p11,
        l11,
        None,
        false,
        false,
    ));
    serving.sync_wide_parked_checkpoints_if_dirty();
    assert_eq!(dm.parked_checkpoint_count(), 2);

    // Run VMM maintenance: slot 10 demotes to Host-VMM (`>= 8`), and
    // `step_vmm_tier_maintenance_with` MUST immediately resync `dm` without
    // requiring any subsequent wave-end call!
    let rep = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(rep.pages_demoted, 3);
    assert_eq!(
        dm.parked_checkpoint_count(),
        1,
        "demoted slot 10 must be pruned immediately from DualModeWorldState"
    );

    let chain10 = crate::session_cache::BlockChain::new(16, [0u8; 32], &toks10);
    let chain11 = crate::session_cache::BlockChain::new(16, [0u8; 32], &toks11);
    let geom = TransferGeometry {
        page_bytes: 65_536,
        page_tokens: 16,
        state_row_bytes: 4096,
        histogram_bytes: 0,
        peer_bandwidth_gb_s: 27.0,
    };
    let pol = WidePeerHydrationPolicy {
        min_gain_tokens: 16,
        min_free_pages_headroom: 0,
        max_transfer_us: 100_000,
        prefill_tokens_per_ms: 1.0,
    };
    assert!(
        dm.acquire_wide_peer_hydration(
            1,
            15,
            chain10.hashes(),
            toks10.len(),
            Some(&toks10),
            0,
            &BTreeSet::new(),
            64,
            geom,
            pol,
            true,
        )
        .unwrap()
        .is_none(),
        "demoted slot 10 must be invisible to sibling rank immediately after VMM maintenance"
    );
    assert!(
        dm.acquire_wide_peer_hydration(
            1,
            15,
            chain11.hashes(),
            toks11.len(),
            Some(&toks11),
            0,
            &BTreeSet::new(),
            64,
            geom,
            pol,
            true,
        )
        .unwrap()
        .is_some(),
        "VRAM-resident slot 11 must remain immediately visible to sibling rank"
    );
}

#[test]
fn live_vmm_promotion_hides_unsettled_root_and_descendant_from_wide_p2p_until_gpu_event_signals() {
    use std::collections::BTreeSet;
    use std::time::Duration;

    use crate::dual_mode::p2p_transfer::WidePeerHydrationPolicy;
    use crate::dual_mode::transfer::{PeerRankMemory, PeerRowPool};
    use crate::dual_mode::{DualModeObservation, ExecutionMode, TransferGeometry};
    use crate::rank_group::RankWorld;
    use crate::session::KvPlane;

    let world = RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5)).unwrap();
    let contract = ember_core::ParallelismContract::dp_ep(
        2,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpExpertLayout::Interleaved,
        false,
    )
    .unwrap()
    .with_dp_ep_narrow_lanes(4)
    .unwrap();
    world.install_parallelism(contract).unwrap();
    let dm = world.dual_mode_arc().unwrap();
    let _ = dm.observe_wave(DualModeObservation {
        active_lanes: 16,
        active_fleet_pages: 0,
        pages_per_rank: 16,
        min_peer_free_pages: 16,
        pending_mirror_pages: 0,
    });
    assert_eq!(dm.active_mode(), ExecutionMode::Wide);
    for r in 0..2usize {
        let base = (r as u64 + 1) << 32;
        let _ = dm
            .register_peer_memory(PeerRankMemory {
                rank: r,
                context: (r + 1) as u64,
                kv_planes: vec![KvPlane {
                    va: base + (1 << 24),
                    pages: 16,
                    page_bytes: 65_536,
                    ..Default::default()
                }],
                state_pool: PeerRowPool {
                    base_va: base + (1 << 28),
                    row_stride: 4096,
                    rows: 32,
                },
                state_block_rows: 1,
                histogram_pool: None,
            })
            .unwrap();
    }

    let pool = PagePool::with_tiers(16, 16, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 9_000;
    cfg.policy.demote_low_water_bps = 7_000;
    cfg.policy.promote_min_vram_free_bps = 5_000;
    cfg.policy.max_promote_bytes_per_step = 64 * 1024 * 1024;
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(16, 16), 16, 16, 0x3333, Some(&pool), cfg)
            .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.rank = 0;
    serving.page_tokens = 16;
    serving.session_cache = true;
    serving.kv_pool = Some(pool.clone());
    serving.test_world = Some(world);

    // Idle chain: root slot 10 (2 Host-VMM pages) -> descendant slot 11 (parent 10 + 2 VRAM pages),
    // plus unrelated VRAM-resident slot 12 (2 VRAM pages).
    let l10 = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let p10: Vec<i32> = l10.pages().iter().map(|&p| p as i32).collect();
    let l11 = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let mut p11 = p10.clone();
    p11.extend(l11.pages().iter().map(|&p| p as i32));
    let l12 = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let p12: Vec<i32> = l12.pages().iter().map(|&p| p as i32).collect();

    let toks10: Vec<u32> = (100..132).collect();
    let toks11: Vec<u32> = (100..164).collect();
    let toks12: Vec<u32> = (800..832).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        50,
        toks10.clone(),
        p10,
        l10,
        None,
        false,
        false,
    ));
    serving.cached.push_back(make_cached_entry(
        11,
        2,
        60,
        toks11.clone(),
        p11,
        l11,
        Some(10),
        false,
        false,
    ));
    serving.cached.push_back(make_cached_entry(
        12,
        3,
        70,
        toks12.clone(),
        p12,
        l12,
        None,
        false,
        false,
    ));
    serving.sync_wide_parked_checkpoints_if_dirty();
    // Before promotion, only VRAM-resident slot 12 is published.
    assert_eq!(dm.parked_checkpoint_count(), 1);

    // Wave 1: VRAM free = 12/16 (75% >= 50% floor) -> promotes root slot 10
    // (and updates descendant slot 11) asynchronously on `copy_stream`.
    // The GPU copy event is NOT yet signaled!
    let rep1 = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(rep1.pages_promoted, 2);
    assert_eq!(rep1.descendants_updated, 1);
    assert!(rep1.compute_stream_fenced);
    assert!(runtime.is_slot_promotion_unsettled(10));
    assert!(runtime.is_slot_promotion_unsettled(11));
    assert!(!runtime.is_slot_promotion_unsettled(12));
    // Both promoted root AND descendant MUST remain hidden from sibling BAR1 P2P!
    assert_eq!(
        dm.parked_checkpoint_count(),
        1,
        "unsettled promoted root and descendant must stay hidden until GPU event signals"
    );

    let chain10 = crate::session_cache::BlockChain::new(16, [0u8; 32], &toks10);
    let chain11 = crate::session_cache::BlockChain::new(16, [0u8; 32], &toks11);
    let chain12 = crate::session_cache::BlockChain::new(16, [0u8; 32], &toks12);
    let geom = TransferGeometry {
        page_bytes: 65_536,
        page_tokens: 16,
        state_row_bytes: 4096,
        histogram_bytes: 0,
        peer_bandwidth_gb_s: 27.0,
    };
    let pol = WidePeerHydrationPolicy {
        min_gain_tokens: 16,
        min_free_pages_headroom: 0,
        max_transfer_us: 100_000,
        prefill_tokens_per_ms: 1.0,
    };
    let peer_sees = |toks: &[u32], chain: &crate::session_cache::BlockChain| {
        dm.acquire_wide_peer_hydration(
            1,
            15,
            chain.hashes(),
            toks.len(),
            Some(toks),
            0,
            &BTreeSet::new(),
            64,
            geom,
            pol,
            true,
        )
        .unwrap()
        .is_some()
    };
    assert!(!peer_sees(&toks10, &chain10));
    assert!(!peer_sees(&toks11, &chain11));
    assert!(peer_sees(&toks12, &chain12));

    // Even an explicit `ForceRepublishAll` must NOT leak unsettled promoted slots.
    dm.sync_rank_wide_parked_checkpoints_with_sources(
        serving.rank,
        serving.cached_head_sig(),
        (serving.cached.ring_id(), serving.cached.digest_epoch()),
        &serving.cached,
        serving.page_tokens.max(1),
        serving.mtp,
        serving.vmm_vram_page_limit(),
        runtime.migration_epoch(),
        serving.poll_wide_parked_overflow_epoch(),
        |slot| serving.wide_parked_snapshot_source_with_runtime(Some(&runtime), slot),
        crate::dual_mode::runtime::ParkedCheckpointSyncMode::ForceRepublishAll,
    );
    assert_eq!(dm.parked_checkpoint_count(), 1);
    assert!(!peer_sees(&toks10, &chain10));
    assert!(!peer_sees(&toks11, &chain11));

    // Wave 2: push VRAM utilization into the deadband (11/16 = 68.75% used,
    // 31.25% free: neither demote nor promote triggers), then mark the GPU
    // promotion event complete. `step_vmm_tier_maintenance_with` MUST settle
    // the promotion, advance `migration_epoch`, and immediately publish both
    // root slot 10 and descendant slot 11 to sibling Rank 1!
    let _deadband_hold = pool.lease_in_tier(PageTier::Vram, 5).unwrap();
    backend.complete_all_recorded();
    let rep2 = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(rep2.retired_leases, 1);
    assert_eq!(rep2.pages_promoted, 0);
    assert_eq!(rep2.pages_demoted, 0);
    assert!(!runtime.is_slot_promotion_unsettled(10));
    assert!(!runtime.is_slot_promotion_unsettled(11));
    assert_eq!(
        dm.parked_checkpoint_count(),
        3,
        "settled promoted root and descendant must publish immediately even in VRAM deadband"
    );
    assert!(peer_sees(&toks10, &chain10));
    assert!(peer_sees(&toks11, &chain11));
}

#[test]
fn vmm_blocks_active_host_prepark_leaf_and_ancestors_in_dense_and_sparse_graphs_and_clears_prepark_watch(
) {
    // Exercise both the dense (`slot < LIVE_DENSE_SLOT_LIMIT`) and sparse
    // (`slot >= LIVE_DENSE_SLOT_LIMIT`) slot graphs.
    for (slot_parent, slot_child, slot_sibling) in
        [(10i64, 11i64, 12i64), (70_000i64, 70_001i64, 70_002i64)]
    {
        // 8 VRAM pages + 16 Host-VMM pages; demote when >= 75% VRAM used (6/8)
        // down to 50% (4/8), promote while > 25% VRAM remains free (floor 2/8).
        let pool = PagePool::with_tiers(8, 16, KvHygiene::Off, PageAllocPolicy::Buddy);
        let mut cfg = VmmTierRuntimeConfig::default();
        cfg.policy.demote_high_water_bps = 7_500;
        cfg.policy.demote_low_water_bps = 5_000;
        cfg.policy.promote_min_vram_free_bps = 2_500;
        cfg.policy.max_demote_bytes_per_step = 4 * 65_536;
        cfg.policy.max_promote_bytes_per_step = 4 * 65_536;
        let mut runtime =
            VmmTierRuntime::new_mock(test_planes(8, 16), 8, 16, 0xFACE, Some(&pool), cfg)
                .expect("mock vmm runtime");
        let mut backend = MockLiveVmmBackend::new();

        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.page_tokens = 16;
        serving.stream = 0xBEEF;
        serving.kv_pool = Some(pool.clone());

        // Cold parent (`last_used=1`) -> cold child (`last_used=2`), plus
        // warmer unrelated sibling (`last_used=100`): total 6/8 = 75% VRAM.
        let p_lease = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let p_pages: Vec<i32> = p_lease.pages().iter().map(|&p| p as i32).collect();
        let c_lease = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let mut c_pages = p_pages.clone();
        c_pages.extend(c_lease.pages().iter().map(|&p| p as i32));
        let s_lease = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let s_pages: Vec<i32> = s_lease.pages().iter().map(|&p| p as i32).collect();

        serving.cached.push_back(make_cached_entry(
            slot_parent,
            1,
            1,
            (0..32).collect(),
            p_pages.clone(),
            p_lease,
            None,
            false,
            false,
        ));
        serving.cached.push_back(make_cached_entry(
            slot_child,
            2,
            2,
            (0..64).collect(),
            c_pages.clone(),
            c_lease,
            Some(slot_parent),
            false,
            false,
        ));
        serving.cached.push_back(make_cached_entry(
            slot_sibling,
            3,
            100,
            (1000..1032).collect(),
            s_pages.clone(),
            s_lease,
            None,
            false,
            false,
        ));

        // 1. Active shadow pre-park on `slot_child` MUST protect BOTH
        //    `slot_child` AND ancestor `slot_parent` even though they are
        //    colder than `slot_sibling`; only `slot_sibling` demotes, and
        //    any armed `PreparkWatch` is cleared immediately.
        serving
            .host_tier
            .test_set_active_prepark_slot(Some(slot_child));
        serving
            .host_tier
            .test_arm_prepark_watch(slot_sibling, 3, runtime.migration_epoch());
        assert!(serving.host_tier.test_has_prepark_watch());

        let rep1 = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
        assert_eq!(rep1.pages_demoted, 2, "only unpinned sibling may demote");
        assert_eq!(rep1.pages_promoted, 0);
        assert!(
            !serving.host_tier.test_has_prepark_watch(),
            "VMM demotion must clear pending PreparkWatch so unfenced read_stream cannot race"
        );
        let cur_parent = serving
            .cached
            .iter()
            .find(|e| e.slot == slot_parent)
            .unwrap();
        let cur_child = serving
            .cached
            .iter()
            .find(|e| e.slot == slot_child)
            .unwrap();
        let cur_sibling = serving
            .cached
            .iter()
            .find(|e| e.slot == slot_sibling)
            .unwrap();
        assert_eq!(
            cur_parent.pages, p_pages,
            "ancestor of active shadow pre-park must keep exact VRAM pages"
        );
        assert_eq!(
            cur_child.pages, c_pages,
            "active shadow pre-park leaf must keep exact VRAM pages"
        );
        assert!(
            cur_sibling.pages.iter().all(|&p| p >= 8),
            "unrelated idle sibling must demote to Host-VMM"
        );

        // 2. Complete the demotion retirement -> VRAM drops to 4/8 (4/8 free,
        //    2 pages above the 2/8 promote floor): sibling promotes back to
        //    VRAM and clears `PreparkWatch` on promotion too.
        backend.complete_all_recorded();
        serving
            .host_tier
            .test_arm_prepark_watch(slot_sibling, 3, runtime.migration_epoch());
        let rep2 = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
        assert_eq!(rep2.retired_leases, 1);
        assert_eq!(rep2.pages_promoted, 2);
        assert!(
            !serving.host_tier.test_has_prepark_watch(),
            "VMM promotion must clear pending PreparkWatch so unfenced read_stream cannot race"
        );
        backend.complete_all_recorded();
        let _ = runtime.poll_retirements(&mut backend).unwrap();

        // 3. Once the shadow pre-park finishes, the cold parent/child chain
        //    becomes eligible for VMM demotion immediately.
        serving.host_tier.test_set_active_prepark_slot(None);
        let rep3 = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
        assert_eq!(
            rep3.pages_demoted, 2,
            "released cold chain must demote once active shadow pre-park clears"
        );
        let demoted_parent = serving
            .cached
            .iter()
            .find(|e| e.slot == slot_parent)
            .unwrap();
        assert!(
            demoted_parent.pages.iter().all(|&p| p >= 8),
            "coldest parent must demote once unblocked"
        );
    }
}

#[test]
fn promote_cached_chain_on_hit_promotes_in_deadband_reserves_suffix_and_respects_active_siblings() {
    // 16 VRAM pages + 16 Host-VMM pages:
    // - demote_high_water = 87.5% (14/16 -> strict <87.5% cap = 13/16),
    //   demote_urgent = 87.5% here so urgent_free_floor = 3 for deterministic partial-budget checks
    // - promote_min_vram_free = 50% (8/16 free) -> when 9/16 used (7/16 free),
    //   background maintenance sits in deadband (0 demotes, 0 promotes).
    let pool = PagePool::with_tiers(16, 16, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 8_750;
    cfg.policy.demote_urgent_water_bps = 8_750;
    cfg.policy.demote_low_water_bps = 6_000;
    cfg.policy.promote_min_vram_free_bps = 5_000;
    cfg.policy.max_promote_bytes_per_step = 4 * 65_536;
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(16, 16), 16, 16, 0xCAFE, Some(&pool), cfg)
            .expect("mock vmm runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());

    // Hold 9/16 VRAM pages in unrelated live traffic -> 7/16 VRAM free (deadband).
    let _busy_vram = pool.lease_in_tier(PageTier::Vram, 9).unwrap();

    // Chain A: Root (slot 10, 2 HostVmm) -> Child (slot 11, 2 HostVmm) + ActiveSibling (slot 12, in_use).
    let r1_lease = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let r1_pages: Vec<i32> = r1_lease.pages().iter().map(|&p| p as i32).collect();
    let c1_lease = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let mut c1_pages = r1_pages.clone();
    c1_pages.extend(c1_lease.pages().iter().map(|&p| p as i32));
    let s1_lease = pool.lease_in_tier(PageTier::HostVmm, 1).unwrap();
    let mut s1_pages = r1_pages.clone();
    s1_pages.extend(s1_lease.pages().iter().map(|&p| p as i32));

    serving.cached.push_back(make_cached_entry(
        10,
        1,
        10,
        (0..32).collect(),
        r1_pages.clone(),
        r1_lease,
        None,
        false,
        false,
    ));
    serving.cached.push_back(make_cached_entry(
        11,
        2,
        20,
        (0..64).collect(),
        c1_pages.clone(),
        c1_lease,
        Some(10),
        false,
        false,
    ));
    let mut active_sib = make_cached_entry(
        12,
        3,
        30,
        (0..48).collect(),
        s1_pages,
        s1_lease,
        Some(10),
        false,
        false,
    );
    active_sib.in_use = true;
    serving.cached.push_back(active_sib);

    // Background maintenance must sit idle in the deadband.
    let bg = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(bg.pages_demoted, 0);
    assert_eq!(bg.pages_promoted, 0);

    // 1. On-demand hit on Child (deque_idx = 1) with suffix_pages = 2:
    //    - ActiveSibling blocks shared Root (slot 10) from migrating.
    //    - Child's own 2 tail pages promote into VRAM immediately!
    //    - PreparkWatch is cleared and compute stream is fenced.
    serving
        .host_tier
        .test_arm_prepark_watch(11, 2, runtime.migration_epoch());
    let rep1 = serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, 1, 2);
    assert_eq!(rep1.pages_promoted, 2);
    assert!(rep1.compute_stream_fenced);
    assert!(!serving.host_tier.test_has_prepark_watch());
    assert!(runtime.is_slot_promotion_unsettled(11));
    assert!(!runtime.is_slot_promotion_unsettled(10));
    let cur_r1 = serving.cached.iter().find(|e| e.slot == 10).unwrap();
    let cur_c1 = serving.cached.iter().find(|e| e.slot == 11).unwrap();
    assert_eq!(
        cur_r1.pages, r1_pages,
        "shared root with active sibling must stay untouched"
    );
    assert_eq!(&cur_c1.pages[0..2], &r1_pages[..]);
    assert!(
        cur_c1.pages[2..4].iter().all(|&p| p < 16),
        "idle child tail pages must promote to VRAM"
    );
    assert_eq!(
        pool.tier_stats().vram_free,
        5,
        "must preserve strict high_free_floor (3) + suffix_pages (2)"
    );
    // Even after allocating the reserved `suffix_pages = 2` (13/16 = 8,125 bps < 8,750 bps),
    // immediate follow-up maintenance must NOT trigger proactive demotion!
    let suffix_hold = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let post_hit_bg = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(post_hit_bg.pages_demoted, 0);
    assert_eq!(post_hit_bg.pages_promoted, 0);
    drop(suffix_hold);

    // Finish and release busy VRAM slightly so 7 VRAM pages are free again,
    // keeping Child1 pinned (`in_use = true`, as `cache_admit` does after a
    // hit) so no cold idle VRAM exists and step 2 exercises partial budget.
    backend.complete_all_recorded();
    let _ = runtime.poll_retirements(&mut backend).unwrap();
    serving.cached[1].in_use = true;
    drop(_busy_vram);
    let _busy_vram2 = pool.lease_in_tier(PageTier::Vram, 7).unwrap(); // 2 (child1) + 7 = 9/16 used -> 7 free.

    // Chain B: Root2 (slot 20, 2 HostVmm) -> Child2 (slot 21, 2 HostVmm), both idle.
    let r2_lease = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let r2_pages: Vec<i32> = r2_lease.pages().iter().map(|&p| p as i32).collect();
    let c2_lease = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let mut c2_pages = r2_pages.clone();
    c2_pages.extend(c2_lease.pages().iter().map(|&p| p as i32));
    serving.cached.push_back(make_cached_entry(
        20,
        4,
        40,
        (200..232).collect(),
        r2_pages,
        r2_lease,
        None,
        false,
        false,
    ));
    let c2_idx = serving.cached.len();
    serving.cached.push_back(make_cached_entry(
        21,
        5,
        50,
        (200..264).collect(),
        c2_pages,
        c2_lease,
        Some(20),
        false,
        false,
    ));

    // 2. Partial budget (`vram_free = 7`, `high_free_floor = 3`, `suffix_pages = 2` -> budget = 2):
    //    Root-to-leaf order promotes Root2 (2 pages) FIRST, updating Child2's prefix + page_base!
    let rep2 =
        serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, c2_idx, 2);
    assert_eq!(rep2.pages_promoted, 2);
    assert_eq!(rep2.descendants_updated, 1);
    assert_eq!(
        pool.tier_stats().vram_free,
        5,
        "suffix_pages + strict high_free_floor must stay strictly preserved"
    );
    let cur_c2 = serving.cached.get(c2_idx).unwrap();
    assert!(
        cur_c2.pages[0..2].iter().all(|&p| p < 16),
        "root pages promoted first and propagated to child"
    );
    assert_eq!(
        cur_c2.page_base,
        i64::from(cur_c2.pages[0]),
        "child page_base must update when logical page 0 promotes"
    );
    assert!(
        cur_c2.pages[2..4].iter().all(|&p| p >= 16),
        "child tail waits when budget exhausted"
    );

    // 3. With `suffix_pages = 0` (remaining headroom = 5 - 3 = 2), Child2's
    //    tail promotes -> 100% VRAM residency while keeping strict high_free_floor = 3 intact!
    let rep3 =
        serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, c2_idx, 0);
    assert_eq!(rep3.pages_promoted, 2);
    assert_eq!(pool.tier_stats().vram_free, 3);
    let full_c2 = serving.cached.get(c2_idx).unwrap();
    assert!(
        full_c2.pages.iter().all(|&p| p < 16),
        "entire hit chain must now reside in GDDR7 VRAM"
    );
    assert!(full_c2.page_base >= 0 && full_c2.page_base < 16);
}

#[test]
fn settle_vmm_promotions_for_peer_read_drains_unsettled_and_republishes_dual_mode_checkpoints() {
    use std::time::Duration;

    use crate::dual_mode::transfer::{PeerRankMemory, PeerRowPool};
    use crate::dual_mode::{DualModeObservation, ExecutionMode};
    use crate::rank_group::RankWorld;
    use crate::session::KvPlane;

    let world = RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5)).unwrap();
    let contract = ember_core::ParallelismContract::dp_ep(
        2,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpExpertLayout::Interleaved,
        false,
    )
    .unwrap()
    .with_dp_ep_narrow_lanes(4)
    .unwrap();
    world.install_parallelism(contract).unwrap();
    let dm = world.dual_mode_arc().unwrap();
    let _ = dm.observe_wave(DualModeObservation {
        active_lanes: 16,
        active_fleet_pages: 0,
        pages_per_rank: 16,
        min_peer_free_pages: 16,
        pending_mirror_pages: 0,
    });
    assert_eq!(dm.active_mode(), ExecutionMode::Wide);
    for r in 0..2usize {
        let base = (r as u64 + 1) << 32;
        let _ = dm
            .register_peer_memory(PeerRankMemory {
                rank: r,
                context: (r + 1) as u64,
                kv_planes: vec![KvPlane {
                    va: base + (1 << 24),
                    pages: 16,
                    page_bytes: 65_536,
                    ..Default::default()
                }],
                state_pool: PeerRowPool {
                    base_va: base + (1 << 28),
                    row_stride: 4096,
                    rows: 32,
                },
                state_block_rows: 1,
                histogram_pool: None,
            })
            .unwrap();
    }

    let pool = PagePool::with_tiers(16, 16, KvHygiene::Off, PageAllocPolicy::Buddy);
    let cfg = VmmTierRuntimeConfig::default();
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(16, 16), 16, 16, 0xD00D, Some(&pool), cfg)
            .expect("mock vmm runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.rank = 0;
    serving.page_tokens = 16;
    serving.session_cache = true;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());
    serving.test_world = Some(world);

    let r_lease = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let r_pages: Vec<i32> = r_lease.pages().iter().map(|&p| p as i32).collect();
    let c_lease = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let mut c_pages = r_pages.clone();
    c_pages.extend(c_lease.pages().iter().map(|&p| p as i32));
    let toks_r: Vec<u32> = (10..42).collect();
    let toks_c: Vec<u32> = (10..74).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        10,
        toks_r.clone(),
        r_pages,
        r_lease,
        None,
        false,
        false,
    ));
    serving.cached.push_back(make_cached_entry(
        11,
        2,
        20,
        toks_c.clone(),
        c_pages,
        c_lease,
        Some(10),
        false,
        false,
    ));

    // On-demand hit promotes both Root (10) and Child (11) to VRAM asynchronously;
    // while unsettled, DualMode hides both from Wide P2P and `has_unsettled_promotions` is true.
    let rep = serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, 1, 2);
    assert_eq!(rep.pages_promoted, 4);
    assert!(runtime.has_unsettled_promotions());
    assert!(runtime.is_slot_promotion_unsettled(10));
    assert!(runtime.is_slot_promotion_unsettled(11));
    let mut unsettled_slots = runtime.unsettled_promoted_slots();
    unsettled_slots.sort_unstable();
    assert_eq!(unsettled_slots, vec![10, 11]);
    let mut expected_promoted_pages: Vec<u32> = serving
        .cached
        .iter()
        .flat_map(|entry| entry.pages.iter())
        .filter(|&&pid| pid >= 0 && u64::try_from(pid).is_ok_and(|pid| pid < 16))
        .map(|&pid| u32::try_from(pid).unwrap())
        .collect();
    expected_promoted_pages.sort_unstable();
    expected_promoted_pages.dedup();
    assert_eq!(expected_promoted_pages.len(), 4);
    let (promoted_pages, complete) = runtime.unsettled_promoted_page_ids();
    assert!(
        complete,
        "hit-promotion events must capture exact destination pages"
    );
    assert_eq!(promoted_pages, expected_promoted_pages);
    assert_eq!(
        dm.parked_checkpoint_count(),
        0,
        "unsettled hit-promoted slots must remain hidden from Wide P2P before settling"
    );
    assert_eq!(pool.tier_stats().host_vmm_in_use, 4);

    // Cross-GPU BAR1 peer-read fence (`NarrowJoin` / `Wide->Narrow` / `wide_rebalance` /
    // `dcp_sharded`) settles the in-flight promotions, frees the displaced Host-VMM leases,
    // and immediately republishes both settled VRAM checkpoints into `DualModeWorldState`!
    let retired = serving
        .settle_vmm_promotions_for_peer_read_with(&mut runtime, &mut backend)
        .expect("settle unsettled promotions");
    assert_eq!(retired, 2);
    assert!(!runtime.has_unsettled_promotions());
    assert!(!runtime.is_slot_promotion_unsettled(10));
    assert!(!runtime.is_slot_promotion_unsettled(11));
    assert_eq!(
        pool.tier_stats().host_vmm_in_use,
        0,
        "settled peer-read fence must retire displaced Host-VMM leases back to PagePool"
    );
    assert_eq!(
        dm.parked_checkpoint_count(),
        2,
        "settled VRAM checkpoints must republish to DualModeWorldState immediately"
    );
}

fn make_live_vmm_fixture(
    vram: usize,
    host: usize,
) -> (Serving, PagePool, VmmTierRuntime, MockLiveVmmBackend) {
    let pool = PagePool::with_tiers(vram, host, KvHygiene::Off, PageAllocPolicy::Buddy);
    let cfg = VmmTierRuntimeConfig::default();
    let runtime = VmmTierRuntime::new_mock(
        test_planes(vram as u64, host as u64),
        vram as u64,
        host as u64,
        0xD00D,
        Some(&pool),
        cfg,
    )
    .expect("mock vmm runtime");
    let backend = MockLiveVmmBackend::new();
    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.rank = 0;
    serving.page_tokens = 16;
    serving.session_cache = true;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());
    (serving, pool, runtime, backend)
}

#[test]
fn step_vmm_tier_maintenance_reclaims_unpinned_peer_block_cache_before_demoting_session_cache() {
    // Replicate live Super VRAM layout: 20 VRAM pages total, 13 held by
    // `SessionCache` + 1 pinned + 4 unpinned `peer_block_cache` = 18/20
    // (90% VRAM >= default 90% demote_high_water_bps, target 82% = 16 pages).
    // Maintenance must reclaim ONLY 2 unpinned `peer_block_cache` pages
    // (18 -> 16), perform 0 PCIe demotions, preserve 100% of `SessionCache`
    // in GDDR7 VRAM (and BAR1 P2P visibility), preserve pinned peer blocks,
    // and maintain strict hysteresis (no same-step promotion swing).
    let (mut serving, pool, mut runtime, mut backend) = make_live_vmm_fixture(20, 20);
    let vram_cap = pool.tier_stats().vram_capacity as u64;

    let c_lease = pool.lease_in_tier(PageTier::Vram, 13).unwrap();
    let c_pages: Vec<i32> = c_lease.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        10,
        (10..218).collect(),
        c_pages,
        c_lease,
        None,
        false,
        false,
    ));

    // 1 pinned + 4 unpinned VRAM follower peer blocks (total 5 pages -> 18/20 = 90%).
    let mut pinned_digest = [0u8; 16];
    pinned_digest[0] = 0xAA;
    let pin_lease = pool.lease_in_tier(PageTier::Vram, 1).unwrap();
    let pin_pid = pin_lease.pages()[0] as u32;
    serving
        .peer_block_cache
        .insert(pinned_digest, pin_pid, Some(pin_lease));
    assert_eq!(serving.peer_block_cache.pin(pinned_digest), Some(pin_pid));

    for k in 1..=4u8 {
        let mut d = [0u8; 16];
        d[0] = k;
        let l = pool.lease_in_tier(PageTier::Vram, 1).unwrap();
        let pid = l.pages()[0] as u32;
        serving.peer_block_cache.insert(d, pid, Some(l));
    }

    // Also seed 1 Host-VMM cached entry to verify strict hysteresis: after
    // reclaiming peer_block_cache from 90% -> 80%, maintenance must NOT swing
    // into HostVmm -> VRAM promotion on the very same step.
    let h_lease = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let h_pages: Vec<i32> = h_lease.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        11,
        2,
        20,
        (200..232).collect(),
        h_pages,
        h_lease,
        None,
        false,
        false,
    ));

    assert_eq!(pool.tier_stats().vram_in_use, 18);
    let rep1 = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(
        rep1.pages_demoted, 0,
        "unpinned peer_block_cache must be reclaimed ahead of PCIe-demoting SessionCache"
    );
    assert_eq!(
        rep1.pages_promoted, 0,
        "must preserve strict hysteresis and not swing to promotion in the same step"
    );
    assert_eq!(
        pool.tier_stats().vram_in_use,
        16,
        "reclaiming 2 unpinned peer blocks must drop VRAM from 90% (18) to 80% (16, demote_low_water_bps)"
    );
    assert_eq!(
        serving.peer_block_cache.reclaimable_pages(),
        2,
        "must keep the 2 freshest unpinned peer blocks intact below demote_low_water_bps"
    );
    assert_eq!(
        serving.peer_block_cache.lookup_page(pinned_digest),
        Some(pin_pid),
        "pinned follower peer block must never be evicted"
    );
    assert!(
        serving.cached[0]
            .pages
            .iter()
            .all(|&p| (p as u64) < vram_cap),
        "SessionCache checkpoint must remain 100% resident in GDDR7 VRAM"
    );

    // Now add 4 more active live VRAM pages (16 + 4 = 20/20 = 100%): only 2
    // unpinned peer blocks remain, so after reclaiming those 2 (20 -> 18 = 90%),
    // VRAM is still >= 90% and maintenance cleanly proceeds to demote cold
    // SessionCache pages to HostVmm!
    let _live_hold = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    assert_eq!(pool.tier_stats().vram_in_use, 20);
    let rep2 = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(serving.peer_block_cache.reclaimable_pages(), 0);
    assert_eq!(
        serving.peer_block_cache.lookup_page(pinned_digest),
        Some(pin_pid)
    );
    assert!(
        rep2.pages_demoted > 0,
        "once unpinned peer_block_cache is exhausted and VRAM remains >= 90%, SessionCache must demote to HostVmm"
    );
}

#[test]
fn promote_cached_chain_on_hit_reclaims_unpinned_peer_block_cache_vram_to_unlock_promotion() {
    let (mut serving, pool, mut runtime, mut backend) = make_live_vmm_fixture(16, 16);
    let vram_cap = pool.tier_stats().vram_capacity as u64;

    // Seed a 3-page Host-VMM cached prefix and a 2-page VRAM cached prefix.
    let h_lease = pool.lease_in_tier(PageTier::HostVmm, 3).unwrap();
    let h_pages: Vec<i32> = h_lease.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        10,
        (10..58).collect(),
        h_pages,
        h_lease,
        None,
        false,
        false,
    ));
    let v_lease = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let v_pages: Vec<i32> = v_lease.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        11,
        2,
        20,
        (100..132).collect(),
        v_pages,
        v_lease,
        None,
        false,
        false,
    ));

    // Fill 12 more VRAM pages with unpinned peer_block_cache (14/16 used,
    // vram_free = 2, below urgent_free_floor + suffix_pages(2) + want_promote(3)).
    for k in 1..=12u8 {
        let mut d = [0u8; 16];
        d[0] = k;
        let l = pool.lease_in_tier(PageTier::Vram, 1).unwrap();
        let pid = l.pages()[0] as u32;
        serving.peer_block_cache.insert(d, pid, Some(l));
    }

    // Hitting the already-VRAM entry (index 1) must touch 0 peer_block_cache pages.
    let rep_vram =
        serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, 1, 2);
    assert_eq!(rep_vram.pages_promoted, 0);
    assert_eq!(serving.peer_block_cache.reclaimable_pages(), 12);

    // Hitting the Host-VMM entry (index 0) with suffix_pages=2 reclaims only
    // the exact VRAM deficit from peer_block_cache and promotes all 3 pages to VRAM.
    let rep_hit = serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, 0, 2);
    assert_eq!(rep_hit.pages_promoted, 3);
    assert!(
        serving.cached[0]
            .pages
            .iter()
            .all(|&p| (p as u64) < vram_cap),
        "hit entry must promote completely back into GDDR7 VRAM after reclaiming peer blocks"
    );
    assert!(
        serving.peer_block_cache.reclaimable_pages() > 0,
        "must only reclaim the exact deficit needed for reserve + promotion, keeping remaining peer blocks"
    );
}

#[test]
fn ensure_live_kv_headroom_reclaims_peer_block_vram_ahead_of_host_vmm_spill() {
    let (mut serving, pool, _runtime, _backend) = make_live_vmm_fixture(12, 16);
    let vram_cap = pool.tier_stats().vram_capacity as u64;

    // 4 VRAM pages held by SessionCache + 8 VRAM pages held by unpinned peer_block_cache
    // -> vram_free == 0 while host_vmm_free == 16 (pool.free_pages() == 16).
    let c_lease = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let c_pages: Vec<i32> = c_lease.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        10,
        (10..74).collect(),
        c_pages,
        c_lease,
        None,
        false,
        false,
    ));
    for k in 1..=8u8 {
        let mut d = [0u8; 16];
        d[0] = k;
        let l = pool.lease_in_tier(PageTier::Vram, 1).unwrap();
        let pid = l.pages()[0] as u32;
        serving.peer_block_cache.insert(d, pid, Some(l));
    }
    assert_eq!(pool.tier_stats().vram_free, 0);
    assert_eq!(pool.free_pages(), 16);

    // Live admission wants 5 pages: `ensure_live_kv_headroom(5)` must reclaim
    // exactly 5 unpinned peer_block_cache VRAM pages (leaving SessionCache and
    // the remaining 3 freshest peer blocks untouched) so `pool.lease(5)` lands
    // 100% in GDDR7 VRAM rather than spilling onto Host-NUMA VMM!
    serving.ensure_live_kv_headroom(5);
    assert_eq!(pool.tier_stats().vram_free, 5);
    assert_eq!(serving.cached.len(), 1);
    assert_eq!(serving.peer_block_cache.reclaimable_pages(), 3);
    let live_lease = pool.lease(5).expect("live request leases from VRAM");
    assert!(
        live_lease.pages().iter().all(|&pid| pid < vram_cap),
        "live request lease must land 100% in GDDR7 VRAM, not spill to HostVmm"
    );
}

#[test]
fn evict_idle_prefixes_until_reclaims_unpinned_host_vmm_peer_blocks_when_both_tiers_full() {
    let (mut serving, pool, _runtime, _backend) = make_live_vmm_fixture(8, 10);
    let vram_cap = pool.tier_stats().vram_capacity as u64;

    // Fill all 8 VRAM pages with an idle SessionCache checkpoint (4) and a
    // pinned SessionCache checkpoint (4), leaving vram_free == 0.
    let idle_lease = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let idle_pages: Vec<i32> = idle_lease.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        10,
        (10..74).collect(),
        idle_pages,
        idle_lease,
        None,
        false,
        false,
    ));
    let pin_lease = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let pin_pages: Vec<i32> = pin_lease.pages().iter().map(|&p| p as i32).collect();
    let mut pinned_cached = make_cached_entry(
        11,
        2,
        20,
        (100..164).collect(),
        pin_pages,
        pin_lease,
        None,
        false,
        false,
    );
    pinned_cached.in_use = true;
    serving.cached.push_back(pinned_cached);

    // Fill all 10 HostVmm pages with 8 unpinned + 2 pinned peer_block_cache
    // blocks (0 VRAM peer blocks), exhausting both tiers completely.
    let mut pinned_digests = Vec::new();
    for k in 1..=10u8 {
        let mut d = [0u8; 16];
        d[0] = k;
        let l = pool.lease_in_tier(PageTier::HostVmm, 1).unwrap();
        let pid = l.pages()[0] as u32;
        assert!((pid as u64) >= vram_cap);
        serving.peer_block_cache.insert(d, pid, Some(l));
        if k <= 2 {
            assert_eq!(serving.peer_block_cache.pin(d), Some(pid));
            pinned_digests.push((d, pid));
        }
    }
    assert_eq!(pool.tier_stats().vram_free, 0);
    assert_eq!(pool.tier_stats().host_vmm_free, 0);
    assert_eq!(pool.free_pages(), 0);

    // Request 5 free pages: `evict_unpinned_vram` finds 0 VRAM peer blocks,
    // and the unconditional fallback must reclaim 5 unpinned HostVmm peer
    // blocks BEFORE evicting the higher-value idle SessionCache entry.
    let evicted_cached = serving.evict_idle_prefixes_until(5);
    assert_eq!(
        evicted_cached, 0,
        "idle SessionCache entry must not be evicted while unpinned HostVmm peer blocks suffice"
    );
    assert_eq!(serving.cached.len(), 2);
    assert_eq!(pool.free_pages(), 5);
    assert_eq!(serving.peer_block_cache.reclaimable_pages(), 3);
    for &(d, pid) in &pinned_digests {
        assert_eq!(serving.peer_block_cache.lookup_page(d), Some(pid));
    }

    // Now lease those 5 pages and ask for 4 more via `ensure_live_kv_headroom`:
    // only 3 unpinned HostVmm peer blocks remain, so it must reclaim all 3
    // first and then evict the single idle SessionCache checkpoint (4 VRAM
    // pages) to satisfy `want_free = 4`, keeping pinned entries intact.
    let _live_hold = pool
        .lease(5)
        .expect("live request uses reclaimed HostVmm pages");
    assert_eq!(pool.free_pages(), 0);
    serving.ensure_live_kv_headroom(4);
    assert_eq!(serving.peer_block_cache.reclaimable_pages(), 0);
    assert_eq!(serving.cached.len(), 1);
    assert!(serving.cached[0].in_use);
    assert_eq!(pool.free_pages(), 7);
    assert_eq!(pool.tier_stats().vram_free, 4);
    for &(d, pid) in &pinned_digests {
        assert_eq!(serving.peer_block_cache.lookup_page(d), Some(pid));
    }
}

#[test]
fn wave_coalesced_live_maintenance_uses_one_event_and_separates_page_swap_epoch() {
    use crate::dual_mode::digest_cache::DualModeDigestCache;

    // 24 VRAM pages + 64 HostVmm pages: demote 17 cold single-page entries in ONE wave,
    // verify 1 single CUDA event covers all 17 displaced leases, then promote HostVmm
    // entries and verify that settling the promotion bumps `migration_epoch()` (publishing
    // parked BAR1 checkpoints) WITHOUT bumping `page_swap_epoch()` (preserving
    // `epoch.digests` hot `digest_to_page` with zero rebuilds).
    let world = crate::rank_group::RankWorld::new(vec![0, 1]).expect("world");
    let contract = ember_core::ParallelismContract::dp_ep(
        2,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpExpertLayout::Interleaved,
        false,
    )
    .expect("dp2 contract")
    .with_dp_ep_narrow_lanes(8)
    .expect("narrow lanes");
    world.install_parallelism(contract).expect("install dp2");
    let pool = PagePool::with_tiers(24, 64, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 8_000;
    cfg.policy.demote_low_water_bps = 2_000;
    cfg.policy.promote_min_vram_free_bps = 5_000;
    cfg.policy.steady_demote_bytes_per_step = 20 * 65_536;
    cfg.policy.max_demote_bytes_per_step = 20 * 65_536;
    cfg.policy.max_promote_bytes_per_step = 4 * 65_536;
    let precreated: Vec<u64> =
        (500..500 + crate::session::vmm_controller::PRECREATED_VMM_EVENTS as u64).collect();
    let mut runtime = VmmTierRuntime::new_mock_with_events(
        test_planes(24, 64),
        24,
        64,
        0xCAFE,
        precreated,
        Some(&pool),
        cfg,
    )
    .unwrap();
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.rank = 0;
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.session_cache = true;
    serving.kv_pool = Some(pool.clone());
    serving.test_world = Some(world);

    for i in 0..21usize {
        let lease = pool.lease_in_tier(PageTier::Vram, 1).unwrap();
        let pages: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
        let tok_base = (i as u32 + 1) * 100;
        serving.cached.push_back(make_cached_entry(
            10 + i as i64,
            1 + i as u64,
            10 + i as u64,
            (tok_base..tok_base + 16).collect(),
            pages,
            lease,
            None,
            false,
            false,
        ));
    }

    // 1. Demotion wave: 21/24 (87.5% >= 80%) -> demotes 17 cold entries down to 4/24 using ONE event!
    let rep = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(rep.entries_migrated, 17);
    assert_eq!(rep.pages_demoted, 17);
    assert!(
        !rep.compute_stream_fenced,
        "cold demotion defers compute_stream fencing until promotion/hit/eviction"
    );
    assert_eq!(
        runtime.retirements().in_flight_events(),
        1,
        "17 entries in one maintenance wave must coalesce onto ONE CUDA event"
    );
    assert_eq!(runtime.retirements().held_displaced_pages(), 17);
    assert_eq!(runtime.page_swap_epoch(), 17);
    assert_eq!(runtime.migration_epoch(), 17);

    // Complete the single demotion wave event -> all 17 VRAM leases retire -> 20/24 VRAM free!
    backend.complete_all_recorded();
    let rep_promo = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(rep_promo.retired_leases, 17);
    assert!(rep_promo.pages_promoted > 0);
    assert_eq!(runtime.retirements().in_flight_events(), 1);
    assert!(runtime.has_unsettled_promotions());

    // Populate `epoch.digests` synced strictly to `page_swap_epoch()`.
    let page_epoch_before_settle = runtime.page_swap_epoch();
    let mig_epoch_before_settle = runtime.migration_epoch();
    let mut epoch_digests = DualModeDigestCache::default();
    epoch_digests.sync_vmm_tier_state(Some(24), page_epoch_before_settle);
    let _ = epoch_digests.refresh_cached(&serving.cached, 16);
    let full_rebuilds_before = epoch_digests.full_index_rebuilds();

    // Now complete the promotion wave event and settle via maintenance:
    // `migration_epoch()` advances (publishing parked BAR1 checkpoints),
    // while `page_swap_epoch()` stays unchanged (keeping `epoch_digests` 100% hot!).
    backend.complete_all_recorded();
    let _ = runtime.poll_retirements(&mut backend).unwrap();
    assert!(!runtime.has_unsettled_promotions());
    assert_eq!(
        runtime.page_swap_epoch(),
        page_epoch_before_settle,
        "settling a promotion must not advance page_swap_epoch"
    );
    assert_eq!(
        runtime.migration_epoch(),
        mig_epoch_before_settle + 1,
        "settling a promotion must advance migration_epoch for parked BAR1 publication"
    );
    epoch_digests.sync_vmm_tier_state(Some(24), runtime.page_swap_epoch());
    let _ = epoch_digests.refresh_cached(&serving.cached, 16);
    assert_eq!(
        epoch_digests.full_index_rebuilds(),
        full_rebuilds_before,
        "epoch.digests must keep its hot digest_to_page index across settled promotions"
    );
}

#[test]
fn merged_interior_chain_stays_aligned_for_vmm_demotion_and_hit_promotion() {
    // Regression for `cache.rs` `merge_interior_indices` (called on every Turn 2+
    // `fold_continued_reply` and interior ring reclaim): prepending the parent
    // lease ahead of the child lease keeps `lease.pages()` aligned 1:1 with the
    // tail of `entry.pages` so VMM demotion AND on-demand hit promotion never
    // silently skip merged multi-turn conversations.
    let pool = PagePool::with_tiers(12, 16, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 7_500; // 9/12 triggers demote
    cfg.policy.demote_low_water_bps = 1_500; // target 1/12 so all 8 merged pages demote
    cfg.policy.max_demote_bytes_per_step = 16 * 65_536;
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(12, 16), 12, 16, 0xA100, Some(&pool), cfg)
            .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());

    // Chain: Root (slot 10, 2 VRAM) -> Turn1 Reply (slot 11, 4 VRAM) -> Turn2 Exact (slot 12, 4 VRAM).
    let r_lease = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let r_pages: Vec<i32> = r_lease.pages().iter().map(|&p| p as i32).collect();
    let mut t1_lease = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    t1_lease.adopt_tag(r_lease.tag()).unwrap();
    let mut t1_pages = r_pages.clone();
    t1_pages.extend(t1_lease.pages().iter().map(|&p| p as i32));
    let mut t2_lease = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    t2_lease.adopt_tag(r_lease.tag()).unwrap();
    let mut t2_pages = t1_pages.clone();
    t2_pages.extend(t2_lease.pages().iter().map(|&p| p as i32));

    let mut e_root = make_cached_entry(
        10,
        1,
        1,
        (0..32).collect(),
        r_pages,
        r_lease,
        None,
        true,
        true,
    );
    e_root.in_use = true; // Active shared root (stays pinned in VRAM).
    let mut e_t1 = make_cached_entry(
        11,
        2,
        2,
        (0..96).collect(),
        t1_pages,
        t1_lease,
        Some(10),
        false,
        false,
    );
    e_t1.link.as_mut().unwrap().reply = true;
    let e_t2 = make_cached_entry(
        12,
        3,
        3,
        (0..160).collect(),
        t2_pages,
        t2_lease,
        Some(11),
        false,
        false,
    );
    serving.cached.push_back(e_root);
    serving.cached.push_back(e_t1);
    serving.cached.push_back(e_t2);

    // Fold interior slot 11 into child slot 12 via `merge_interior_slot` (same path
    // as `fold_continued_reply` and interior reclaim).
    let mut released = Vec::new();
    assert!(
        crate::serve::cache::merge_interior_slot(&mut serving.cached, 11, &mut released),
        "interior slot 11 must merge cleanly into child slot 12"
    );
    assert_eq!(released.len(), 1);

    let merged_idx = serving.cached.iter().position(|e| e.slot == 12).unwrap();
    let merged = &serving.cached[merged_idx];
    let merged_lease_pages: Vec<i32> = merged
        .lease
        .as_ref()
        .unwrap()
        .pages()
        .iter()
        .map(|&p| p as i32)
        .collect();
    assert_eq!(
        &merged.pages[2..],
        merged_lease_pages.as_slice(),
        "merged child lease must stay aligned 1:1 with entry.pages[own_offset..]"
    );

    // 10/12 VRAM used (>= 75% high-water): `step_vmm_tier_maintenance_with` MUST
    // demote all 8 pages owned by merged slot 12 (previously skipped via `aligned = false`).
    let dem = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(
        dem.pages_demoted, 8,
        "all 8 merged pages of slot 12 must demote to HostVmm"
    );
    backend.complete_all_recorded();
    let _ = runtime.poll_retirements(&mut backend).unwrap();
    assert!(
        serving.cached[merged_idx].pages[2..]
            .iter()
            .all(|&p| p >= 12),
        "merged slot 12 tail pages must now reside in HostVmm"
    );
    assert_eq!(pool.tier_stats().vram_free, 10);

    // Returning hit on merged slot 12 MUST promote all 8 pages back into GDDR7 VRAM
    // using the urgent VRAM cushion (`urgent_free_floor = 1` at 97.5% -> 9 pages headroom >= 8)!
    let promo =
        serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, merged_idx, 0);
    assert_eq!(
        promo.pages_promoted, 8,
        "must promote all 8 merged pages using urgent cushion headroom (10 - 1 = 9 >= 8)"
    );
    assert!(promo.compute_stream_fenced);
    assert!(backend.sync_events.is_empty());
    backend.complete_all_recorded();
    let _ = runtime.poll_retirements(&mut backend).unwrap();

    // Reverse scenario: parent already in HostVmm gets merged into a VRAM child ->
    // hit promotion MUST still recognize and promote the merged HostVmm parent pages!
    let p_host = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let p_pages: Vec<i32> = p_host.pages().iter().map(|&p| p as i32).collect();
    let mut c_vram = pool.lease_in_tier(PageTier::Vram, 1).unwrap();
    c_vram.adopt_tag(p_host.tag()).unwrap();
    let mut c_pages = p_pages.clone();
    c_pages.extend(c_vram.pages().iter().map(|&p| p as i32));
    serving.cached.push_back(make_cached_entry(
        20,
        10,
        10,
        (300..332).collect(),
        p_pages,
        p_host,
        None,
        false,
        false,
    ));
    serving.cached.push_back(make_cached_entry(
        21,
        11,
        11,
        (300..348).collect(),
        c_pages,
        c_vram,
        Some(20),
        false,
        false,
    ));
    let mut rel2 = Vec::new();
    assert!(crate::serve::cache::merge_interior_slot(
        &mut serving.cached,
        20,
        &mut rel2
    ));
    // Free slot 12 so VRAM has headroom, then hit slot 21.
    serving.cached.retain(|e| e.slot != 12);
    let c21_idx = serving.cached.iter().position(|e| e.slot == 21).unwrap();
    let promo2 =
        serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, c21_idx, 0);
    assert_eq!(
        promo2.pages_promoted, 2,
        "HostVmm parent pages merged into a VRAM child must promote cleanly on hit"
    );
    assert!(
        serving.cached[c21_idx].pages.iter().all(|&p| p < 12),
        "merged entry 21 must now reside 100% in GDDR7 VRAM"
    );
}

#[test]
fn promote_cached_chain_on_hit_swaps_cold_idle_vram_when_above_high_water_and_respects_phase1_hold()
{
    // 10 VRAM pages + 16 HostVmm pages, demote_high_water = 80% (8/10 -> strict
    // cap = 7/10, high_free_floor = 3). VRAM sits at 90% (9/10 used, 1 free)
    // filled by a cold idle checkpoint (slot 10, 5 VRAM) + pinned live hold (4 VRAM).
    // A returning hot hit (slot 20, 3 HostVmm) with `suffix_pages = 2` MUST
    // swap-demote 4 cold pages (`need_swap = 3` + `suffix_shortfall = 1`) from
    // slot 10 and promote all 3 pages of slot 20 into GDDR7 while preserving
    // `suffix_pages = 2` free in VRAM and never increasing VRAM occupancy!
    let pool = PagePool::with_tiers(10, 16, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 8_000;
    cfg.policy.demote_urgent_water_bps = 9_000;
    cfg.policy.demote_low_water_bps = 6_000;
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(10, 16), 10, 16, 0xA200, Some(&pool), cfg)
            .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());
    serving.cache_now_override = Some(300_000);

    let _live_vram = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let cold_lease = pool.lease_in_tier(PageTier::Vram, 5).unwrap();
    let cold_pages: Vec<i32> = cold_lease.pages().iter().map(|&p| p as i32).collect();
    let mut cold = make_cached_entry(
        10,
        1,
        1,
        (0..80).collect(),
        cold_pages,
        cold_lease,
        None,
        false,
        false,
    );
    cold.last_active_ms = 1; // cold stale session
    serving.cached.push_back(cold);

    let hit_lease = pool.lease_in_tier(PageTier::HostVmm, 3).unwrap();
    let hit_pages: Vec<i32> = hit_lease.pages().iter().map(|&p| p as i32).collect();
    let hit = make_cached_entry(
        20,
        2,
        2,
        (100..148).collect(),
        hit_pages,
        hit_lease,
        None,
        false,
        false,
    );
    serving.cached.push_back(hit);
    assert_eq!(pool.tier_stats().vram_in_use, 9);
    assert_eq!(pool.tier_stats().vram_free, 1);

    // 1. While `phase1_source_hold` is armed (Wide -> Narrow BAR1 mirror active),
    //    swap-demotion MUST stay fail-closed and leave cold VRAM pages untouched.
    serving.phase1_source_hold.active_pages.insert(0);
    let held = serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, 1, 2);
    assert_eq!(held.pages_demoted, 0);
    assert_eq!(held.pages_promoted, 0);
    serving.phase1_source_hold.active_pages.clear();

    // 2. With Phase-1 hold clear, hit on slot 20 swap-demotes 4 cold pages from
    //    slot 10 (3 for promotion + 1 suffix shortfall), drains them, and promotes
    //    all 3 pages of slot 20 into GDDR7 VRAM!
    let rep = serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, 1, 2);
    assert_eq!(rep.pages_demoted, 4);
    assert_eq!(rep.pages_promoted, 3);
    assert!(rep.retired_leases >= 1);
    assert!(rep.compute_stream_fenced);
    assert!(
        serving.cached[1].pages.iter().all(|&p| p < 10),
        "live hit slot 20 must be 100% resident in GDDR7 VRAM"
    );
    assert_eq!(
        pool.tier_stats().vram_free,
        2,
        "suffix_pages = 2 must remain free in GDDR7 VRAM after net-zero swap"
    );
    assert_eq!(
        serving.cached[0].pages.iter().filter(|&&p| p >= 10).count(),
        4,
        "exactly 4 cold pages of slot 10 moved to HostVmm"
    );
}

#[test]
fn promote_cached_chain_on_hit_pre_drains_inflight_vram_demotions_before_extra_copy() {
    // 12 VRAM + 16 HostVmm, demote_high_water = 75% (9/12 -> strict cap = 8/12,
    // high_free_floor = 4). Start with an in-flight demotion holding 4 displaced
    // VRAM pages (so `vram_free = 4` right now, headroom = 0, but draining the
    // already-queued copy event frees 4 VRAM pages -> `vram_free = 8`, headroom = 4
    // with ZERO extra demotions!).
    let pool = PagePool::with_tiers(12, 16, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 7_500;
    cfg.policy.demote_low_water_bps = 5_000;
    cfg.policy.max_demote_bytes_per_step = 4 * 65_536;
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(12, 16), 12, 16, 0xA300, Some(&pool), cfg)
            .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());

    let _live = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let cold1_l = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let cold1_p: Vec<i32> = cold1_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        1,
        (0..64).collect(),
        cold1_p,
        cold1_l,
        None,
        false,
        false,
    ));
    let cold2_l = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let cold2_p: Vec<i32> = cold2_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        11,
        2,
        2,
        (100..164).collect(),
        cold2_p,
        cold2_l,
        None,
        false,
        false,
    ));
    let hit_l = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let hit_p: Vec<i32> = hit_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        20,
        3,
        3,
        (200..232).collect(),
        hit_p,
        hit_l,
        None,
        false,
        false,
    ));

    // Queue background demotion of slot 10 (4 pages), leaving its event uncompleted
    // so its 4 displaced VRAM pages remain held in flight (`vram_free == 0`).
    let bg = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(bg.pages_demoted, 4);
    assert_eq!(pool.tier_stats().vram_free, 0);
    assert!(runtime.has_in_flight_displaced_vram());

    // Now hit slot 20 (2 HostVmm pages, suffix_pages = 0): pre-draining the
    // in-flight demotion retires 4 VRAM pages, so slot 20 promotes with only
    // 0 additional demotions if headroom suffices (or at most 2 if still tight —
    // here 4 free vs high_free_floor 4 -> swap_demote only needs 2, wait: let's
    // drop `_live` to 2 pages so draining unlocks full headroom = 2 with 0 extra!).
    drop(_live);
    let _live2 = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    assert_eq!(pool.tier_stats().vram_free, 2); // < high_free_floor 4, headroom == 0 before drain!
    let rep = serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, 2, 0);
    assert_eq!(
        rep.pages_demoted, 0,
        "pre-draining in-flight VRAM demotions must unlock promotion with zero extra demotion DMA"
    );
    assert_eq!(rep.pages_promoted, 2);
    assert_eq!(rep.retired_leases, 1);
    assert!(serving.cached[2].pages.iter().all(|&p| p < 12));
}

#[test]
fn reclaim_vram_to_host_vmm_prevents_live_lease_spill_and_respects_phase1_hold() {
    // 8 VRAM + 16 HostVmm: all 8 VRAM pages held by cold idle SessionCache (4) +
    // live VRAM (4), so `vram_free == 0` while `pool.free_pages() == 16`.
    // Reclaiming 3 VRAM pages ahead of a live admission/decode growth must
    // demote 3 cold pages to HostVmm and drain them so `pool.lease(3)` lands
    // 100% in GDDR7 VRAM rather than spilling to PCIe HostVmm!
    let (mut serving, pool, mut runtime, mut backend) = make_live_vmm_fixture(8, 16);
    let _live = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let cold_l = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let cold_p: Vec<i32> = cold_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        1,
        (0..64).collect(),
        cold_p,
        cold_l,
        None,
        false,
        false,
    ));
    assert_eq!(pool.tier_stats().vram_free, 0);
    assert_eq!(pool.free_pages(), 16);

    // Phase-1 hold blocks synchronous VRAM demotion fail-closed.
    serving.phase1_source_hold.active_pages.insert(0);
    let held = serving.reclaim_vram_to_host_vmm_with(&mut runtime, &pool, &mut backend, 3);
    assert_eq!(held.pages_demoted, 0);
    assert_eq!(pool.tier_stats().vram_free, 0);
    serving.phase1_source_hold.active_pages.clear();

    // Reclaim 3 VRAM pages -> 3 cold pages move to HostVmm, VRAM free = 3.
    let rep = serving.reclaim_vram_to_host_vmm_with(&mut runtime, &pool, &mut backend, 3);
    assert_eq!(rep.pages_demoted, 3);
    assert_eq!(rep.retired_leases, 1);
    assert_eq!(pool.tier_stats().vram_free, 3);
    let live_suffix = pool.lease(3).expect("live suffix lease");
    assert!(
        live_suffix.pages().iter().all(|&pid| pid < 8),
        "live suffix/decode lease must land 100% in GDDR7 VRAM after reclaim"
    );
}

#[test]
fn step_vmm_tier_maintenance_proactively_evicts_cold_host_vmm_cushion_and_protects_pure_vram() {
    // 20 VRAM + 20 HostVmm: VRAM at 18/20 (90% >= 85% high water) and HostVmm
    // saturated at 20/20 (100% >= 95% L2 high water). Wave maintenance MUST:
    // 1. Evict the coldest idle HostVmm entries down to <= 92% (leaving >= 2
    //    pages cushion and enough room for the VRAM demotion step),
    // 2. Never evict pure-VRAM entries (even if older),
    // 3. Immediately demote cold VRAM pages into the freed L2 cushion so VRAM
    //    drops back toward `demote_low_water_bps` instead of stalling at 100% L2!
    let pool = PagePool::with_tiers(20, 20, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 8_500;
    cfg.policy.demote_low_water_bps = 7_000;
    cfg.policy.max_demote_bytes_per_step = 4 * 65_536;
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(20, 20), 20, 20, 0xB100, Some(&pool), cfg)
            .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());
    serving.cache_now_override = Some(600_000);

    // 14 pinned live VRAM + 4 cold idle VRAM (slot 10, oldest!) = 18/20 VRAM used.
    let _live_vram = pool.lease_in_tier(PageTier::Vram, 14).unwrap();
    let vram_l = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let vram_p: Vec<i32> = vram_l.pages().iter().map(|&p| p as i32).collect();
    let mut cold_vram = make_cached_entry(
        10,
        1,
        1,
        (0..64).collect(),
        vram_p,
        vram_l,
        None,
        false,
        false,
    );
    cold_vram.last_active_ms = 1; // older than L2 entries — pure-VRAM MUST NOT be L2-evicted!
    serving.cached.push_back(cold_vram);

    // Fill all 20 HostVmm pages with 5 entries × 4 pages (slot 20 coldest .. slot 24 warmest).
    for i in 0..5usize {
        let l = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
        let p: Vec<i32> = l.pages().iter().map(|&pid| pid as i32).collect();
        let tok_base = (i as u32 + 1) * 100;
        let mut e = make_cached_entry(
            20 + i as i64,
            10 + i as u64,
            10 + i as u64,
            (tok_base..tok_base + 64).collect(),
            p,
            l,
            None,
            false,
            false,
        );
        e.last_active_ms = 10 + i as u64;
        serving.cached.push_back(e);
    }
    assert_eq!(pool.tier_stats().vram_in_use, 18);
    assert_eq!(pool.tier_stats().host_vmm_in_use, 20);
    assert_eq!(pool.tier_stats().host_vmm_free, 0);

    let rep = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(
        rep.evicted_host_vmm_entries, 1,
        "must evict exactly 1 coldest 4-page HostVmm entry to cover cushion + 4-page demote step"
    );
    assert_eq!(
        rep.pages_demoted, 4,
        "freed L2 cushion must immediately unlock cold VRAM -> HostVmm demotion"
    );
    assert!(
        serving.cached.iter().all(|e| e.slot != 20),
        "coldest HostVmm entry (slot 20) must be evicted first"
    );
    assert!(
        serving.cached.iter().any(|e| e.slot == 10),
        "pure-VRAM entry (slot 10) must be demoted to L2, never evicted by L2 cushion"
    );
    for warm_slot in 21..=24i64 {
        assert!(
            serving.cached.iter().any(|e| e.slot == warm_slot),
            "warmer HostVmm entry {warm_slot} must survive"
        );
    }
    backend.complete_all_recorded();
    let _ = runtime.poll_retirements(&mut backend).unwrap();
    assert_eq!(
        pool.tier_stats().vram_in_use,
        14,
        "VRAM must return cleanly to 70% after L2 cushion unlocked demotion"
    );

    // Below 95% L2 occupancy (drop 2 HostVmm entries -> 12/20 = 60%): proactive L2
    // eviction MUST stay completely idle (`evicted_host_vmm_entries == 0`).
    serving.cached.retain(|e| e.slot != 21 && e.slot != 22);
    assert_eq!(pool.tier_stats().host_vmm_in_use, 12);
    let rep2 = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(rep2.evicted_host_vmm_entries, 0);
}

#[test]
fn reclaim_vram_to_host_vmm_evicts_cold_host_vmm_when_l2_full_so_live_lease_stays_in_vram() {
    // 8 VRAM + 8 HostVmm, BOTH tiers 100% full (`vram_free == 0`, `host_vmm_free == 0`).
    // `reclaim_vram_to_host_vmm_with(3)` must evict coldest idle HostVmm pages
    // FIRST, demote 3 cold VRAM pages into L2, drain them, and let `pool.lease(3)`
    // land 100% in GDDR7 VRAM rather than spilling a live lane onto PCIe!
    let (mut serving, pool, mut runtime, mut backend) = make_live_vmm_fixture(8, 8);
    serving.cache_now_override = Some(600_000);

    let _live = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let cold_vram_l = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let cold_vram_p: Vec<i32> = cold_vram_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        1,
        (0..64).collect(),
        cold_vram_p,
        cold_vram_l,
        None,
        false,
        false,
    ));

    let l2_cold_l = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
    let l2_cold_p: Vec<i32> = l2_cold_l.pages().iter().map(|&p| p as i32).collect();
    let mut l2_cold = make_cached_entry(
        20,
        2,
        2,
        (100..164).collect(),
        l2_cold_p,
        l2_cold_l,
        None,
        false,
        false,
    );
    l2_cold.last_active_ms = 5;
    serving.cached.push_back(l2_cold);

    let l2_warm_l = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
    let l2_warm_p: Vec<i32> = l2_warm_l.pages().iter().map(|&p| p as i32).collect();
    let mut l2_warm = make_cached_entry(
        21,
        3,
        30,
        (200..264).collect(),
        l2_warm_p,
        l2_warm_l,
        None,
        false,
        false,
    );
    l2_warm.last_active_ms = 595_000;
    serving.cached.push_back(l2_warm);

    assert_eq!(pool.tier_stats().vram_free, 0);
    assert_eq!(pool.tier_stats().host_vmm_free, 0);

    let rep = serving.reclaim_vram_to_host_vmm_with(&mut runtime, &pool, &mut backend, 3);
    assert_eq!(rep.evicted_host_vmm_entries, 1);
    assert_eq!(rep.pages_demoted, 3);
    assert_eq!(pool.tier_stats().vram_free, 3);
    assert!(serving.cached.iter().all(|e| e.slot != 20));
    assert!(serving.cached.iter().any(|e| e.slot == 21));

    let live_lease = pool.lease(3).expect("live request lease");
    assert!(
        live_lease.pages().iter().all(|&pid| pid < 8),
        "live allocation must land 100% in GDDR7 VRAM even when L2 started 100% full"
    );
}

#[test]
fn promote_cached_chain_on_hit_evicts_cold_l2_when_full_protects_hit_chain_and_returns_refreshed_index(
) {
    // 10 VRAM + 10 HostVmm: VRAM at 9/10 (urgent, vram_free = 1), HostVmm at
    // 10/10 (host_vmm_free = 0). Deque order:
    //   [0] cold L2 entry (slot 30, 6 HostVmm pages, oldest)
    //   [1] cold VRAM entry (slot 10, 5 VRAM pages)
    //   [2] hit chain root (slot 20, 2 HostVmm pages)
    //   [3] hit chain leaf (slot 21, parent 20, 2 HostVmm pages)
    // Calling `promote_cached_chain_on_hit_with(..., 3, 2)` MUST evict cold L2
    // slot 30 (shifting deque indices!), protect hit chain [20 -> 21], return
    // `updated_target_idx == Some(2)` pointing directly at slot 21, swap-demote
    // cold VRAM slot 10 into freed L2, and promote [20 -> 21] into GDDR7 VRAM!
    let pool = PagePool::with_tiers(10, 10, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 8_000;
    cfg.policy.demote_urgent_water_bps = 9_000;
    cfg.policy.demote_low_water_bps = 6_000;
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(10, 10), 10, 10, 0xB200, Some(&pool), cfg)
            .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());
    serving.cache_now_override = Some(600_000);

    let _live = pool.lease_in_tier(PageTier::Vram, 4).unwrap();

    // [0] cold L2 victim (6 HostVmm pages) — sits BEFORE the hit chain in `cached`.
    let l2_l = pool.lease_in_tier(PageTier::HostVmm, 6).unwrap();
    let l2_p: Vec<i32> = l2_l.pages().iter().map(|&p| p as i32).collect();
    let mut l2_cold =
        make_cached_entry(30, 1, 1, (0..96).collect(), l2_p, l2_l, None, false, false);
    l2_cold.last_active_ms = 1;
    serving.cached.push_back(l2_cold);

    // [1] cold VRAM entry (5 VRAM pages) -> 4 + 5 = 9/10 VRAM used (vram_free = 1).
    let cv_l = pool.lease_in_tier(PageTier::Vram, 5).unwrap();
    let cv_p: Vec<i32> = cv_l.pages().iter().map(|&p| p as i32).collect();
    let mut cold_vram = make_cached_entry(
        10,
        2,
        2,
        (100..180).collect(),
        cv_p,
        cv_l,
        None,
        false,
        false,
    );
    cold_vram.last_active_ms = 2;
    serving.cached.push_back(cold_vram);

    // [2] hit root (slot 20, 2 HostVmm) + [3] hit leaf (slot 21, 2 HostVmm) -> 10/10 HostVmm used.
    let hr_l = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let hr_p: Vec<i32> = hr_l.pages().iter().map(|&p| p as i32).collect();
    let hl_l = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let mut hl_p = hr_p.clone();
    hl_p.extend(hl_l.pages().iter().map(|&p| p as i32));
    serving.cached.push_back(make_cached_entry(
        20,
        3,
        3,
        (200..232).collect(),
        hr_p,
        hr_l,
        None,
        false,
        false,
    ));
    serving.cached.push_back(make_cached_entry(
        21,
        4,
        4,
        (200..264).collect(),
        hl_p,
        hl_l,
        Some(20),
        false,
        false,
    ));
    assert_eq!(pool.tier_stats().vram_free, 1);
    assert_eq!(pool.tier_stats().host_vmm_free, 0);

    let rep = serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, 3, 2);
    assert_eq!(rep.evicted_host_vmm_entries, 1);
    assert_eq!(
        rep.updated_target_idx,
        Some(2),
        "evicting index 0 must shift target leaf from deque index 3 to 2"
    );
    let refreshed = &serving.cached[rep.updated_target_idx.unwrap()];
    assert_eq!(refreshed.slot, 21);
    assert!(
        refreshed.pages.iter().all(|&p| p < 10),
        "entire protected hit chain [20 -> 21] must promote to GDDR7 VRAM"
    );
    assert_eq!(rep.pages_promoted, 4);
    assert_eq!(rep.pages_demoted, 5);
    assert_eq!(pool.tier_stats().vram_free, 2);
}

#[test]
fn promote_cached_chain_on_hit_borrows_urgent_cushion_with_zero_host_sync() {
    // 100 VRAM + 100 HostVmm, default watermarks (`demote_high_water = 90%`,
    // `demote_urgent_water = 97.5%` -> `urgent_free_floor = 3`).
    // At steady-state 90% VRAM (`vram_free = 10`), a returning 5-page HostVmm
    // hit with `suffix_pages = 2` (`reserve = 5`, headroom = 5) MUST promote
    // all 5 pages straight from the `90% -> 97.5%` urgent cushion with ZERO
    // swap-demotions and ZERO blocking `cuEventSynchronize` (`sync_events`)!
    let pool = PagePool::with_tiers(100, 100, KvHygiene::Off, PageAllocPolicy::Buddy);
    let cfg = VmmTierRuntimeConfig::default();
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(100, 100), 100, 100, 0xB300, Some(&pool), cfg)
            .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());

    let _steady_vram = pool.lease_in_tier(PageTier::Vram, 90).unwrap();
    let hit_l = pool.lease_in_tier(PageTier::HostVmm, 5).unwrap();
    let hit_p: Vec<i32> = hit_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        1,
        (0..80).collect(),
        hit_p,
        hit_l,
        None,
        false,
        false,
    ));
    assert_eq!(pool.tier_stats().vram_free, 10);

    let rep = serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, 0, 2);
    assert_eq!(rep.pages_promoted, 5);
    assert_eq!(rep.pages_demoted, 0);
    assert!(rep.compute_stream_fenced);
    assert!(
        backend.sync_events.is_empty(),
        "borrowing from the 90%->97.5% urgent cushion must require zero blocking host sync"
    );
    assert_eq!(pool.tier_stats().vram_free, 5);
    assert!(serving.cached[0].pages.iter().all(|&p| p < 100));
}

#[test]
fn pure_cold_vmm_demotion_retires_dual_mode_snapshot_and_non_snapshot_in_ok_without_full_resync() {
    use std::time::Duration;

    use crate::dual_mode::digest_cache::SnapshotPublishDisposition;
    use crate::dual_mode::p2p_transfer::{PeerStateRowSource, WidePeerHydrationPolicy};
    use crate::dual_mode::runtime::ParkedCheckpointSyncMode;
    use crate::dual_mode::transfer::{PeerRankMemory, PeerRowPool};
    use crate::dual_mode::{DualModeObservation, ExecutionMode, TransferGeometry};
    use crate::rank_group::RankWorld;
    use crate::session::KvPlane;

    let world = RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5)).unwrap();
    let contract = ember_core::ParallelismContract::dp_ep(
        2,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpExpertLayout::Interleaved,
        false,
    )
    .unwrap()
    .with_dp_ep_narrow_lanes(4)
    .unwrap();
    world.install_parallelism(contract).unwrap();
    let dm = world.dual_mode_arc().unwrap();
    let _ = dm.observe_wave(DualModeObservation {
        active_lanes: 16,
        active_fleet_pages: 0,
        pages_per_rank: 16,
        min_peer_free_pages: 16,
        pending_mirror_pages: 0,
    });
    assert_eq!(dm.active_mode(), ExecutionMode::Wide);
    for r in 0..2usize {
        let base = (r as u64 + 1) << 32;
        let _ = dm
            .register_peer_memory(PeerRankMemory {
                rank: r,
                context: (r + 1) as u64,
                kv_planes: vec![KvPlane {
                    va: base + (1 << 24),
                    pages: 16,
                    page_bytes: 65_536,
                    ..Default::default()
                }],
                state_pool: PeerRowPool {
                    base_va: base + (1 << 28),
                    row_stride: 4096,
                    rows: 32,
                },
                state_block_rows: 1,
                histogram_pool: None,
            })
            .unwrap();
    }

    // 16 VRAM + 16 HostVmm; demote when >= 75% (12/16) down to 50% (8/16 -> 4 pages).
    let pool = PagePool::with_tiers(16, 16, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 7_500;
    cfg.policy.demote_low_water_bps = 5_000;
    cfg.policy.max_demote_bytes_per_step = 4 * 65_536;
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(16, 16), 16, 16, 0xB500, Some(&pool), cfg)
            .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.rank = 0;
    serving.page_tokens = 16;
    serving.session_cache = true;
    serving.kv_pool = Some(pool.clone());
    serving.test_world = Some(world);
    serving.cache_now_override = Some(600_000);

    // 4 live VRAM pages + 4 idle 2-page VRAM checkpoints (total 12/16 = 75%):
    // - slot 10 (coldest, Snapshot)
    // - slot 11 (2nd coldest, NonSnapshot — e.g. unsettled virtual overflow row)
    // - slot 12 (warm, Snapshot)
    // - slot 13 (warmest, Snapshot)
    let _live = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let mut toks = Vec::new();
    for i in 0..4usize {
        let l = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let p: Vec<i32> = l.pages().iter().map(|&pid| pid as i32).collect();
        let base = (i as u32 + 1) * 100;
        let t: Vec<u32> = (base..base + 32).collect();
        let mut e = make_cached_entry(
            10 + i as i64,
            1 + i as u64,
            10 + i as u64,
            t.clone(),
            p,
            l,
            None,
            false,
            false,
        );
        e.last_active_ms = if i < 2 {
            10 + i as u64
        } else {
            595_000 + i as u64
        };
        serving.cached.push_back(e);
        toks.push(t);
    }

    // Initial Wide parked sync registers all 4 entries (slot 11 as NonSnapshot,
    // slots 10/12/13 as Snapshot).
    let resolve_src = |slot: i64| -> SnapshotPublishDisposition {
        if slot == 11 {
            SnapshotPublishDisposition::NonSnapshot
        } else {
            SnapshotPublishDisposition::Snapshot(PeerStateRowSource::StatePoolRow(slot as usize))
        }
    };
    dm.sync_rank_wide_parked_checkpoints_with_sources(
        0,
        serving.cached_head_sig(),
        (serving.cached.ring_id(), serving.cached.digest_epoch()),
        &serving.cached,
        16,
        serving.mtp,
        serving.vmm_vram_page_limit(),
        runtime.migration_epoch(),
        serving.poll_wide_parked_overflow_epoch(),
        resolve_src,
        ParkedCheckpointSyncMode::Incremental,
    );
    assert_eq!(dm.parked_checkpoint_count(), 4);
    let sync_calls_before = dm.wide_parked_sync_calls(0);

    // Pure cold demotion wave: demotes slot 10 (Snapshot, 2 pages) AND slot 11
    // (NonSnapshot, 2 pages) = 4 pages total!
    let rep = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(rep.pages_demoted, 4);
    assert_eq!(rep.pages_promoted, 0);

    // BOTH demoted Snapshot (slot 10) AND demoted NonSnapshot (slot 11) MUST be
    // immediately removed from `ParkedCheckpointStore` in O(k) with ZERO full
    // re-registration calls!
    assert_eq!(
        dm.parked_checkpoint_count(),
        2,
        "both demoted snapshot and non-snapshot checkpoints must retire immediately in O(k)"
    );
    assert_eq!(
        dm.wide_parked_sync_calls(0),
        sync_calls_before,
        "pure cold demotion must not trigger a full O(N) parked-checkpoint re-sync"
    );

    // Next incremental sync with the post-demotion ring_key and migration_epoch
    // MUST hit the O(1) dirty-signature fast path (`guard.0 == Some(&full_sig)`
    // with matching post-increment `prefix_seq`)!
    let fast_hits_before = dm.wide_parked_fast_path_hits(0);
    dm.sync_rank_wide_parked_checkpoints_with_sources(
        0,
        serving.cached_head_sig(),
        (serving.cached.ring_id(), serving.cached.digest_epoch()),
        &serving.cached,
        16,
        serving.mtp,
        serving.vmm_vram_page_limit(),
        runtime.migration_epoch(),
        serving.poll_wide_parked_overflow_epoch(),
        resolve_src,
        ParkedCheckpointSyncMode::Incremental,
    );
    assert_eq!(
        dm.wide_parked_fast_path_hits(0),
        fast_hits_before + 1,
        "in-place signature advance must hit the O(1) guard.0 == full_sig fast path"
    );
    assert_eq!(
        dm.wide_parked_sync_calls(0),
        sync_calls_before,
        "in-place signature advance must keep the next Wide admission sync O(1)"
    );

    // Sibling Rank 1 must see untouched warm slots 12 and 13, and MUST NOT see
    // demoted slots 10 or 11!
    let geom = TransferGeometry {
        page_bytes: 65_536,
        page_tokens: 16,
        state_row_bytes: 4096,
        histogram_bytes: 0,
        peer_bandwidth_gb_s: 27.0,
    };
    let pol = WidePeerHydrationPolicy {
        min_gain_tokens: 16,
        min_free_pages_headroom: 0,
        max_transfer_us: 100_000,
        prefill_tokens_per_ms: 1.0,
    };
    let peer_sees = |t: &[u32]| {
        let chain = crate::session_cache::BlockChain::new(16, [0u8; 32], t);
        dm.acquire_wide_peer_hydration(
            1,
            20,
            chain.hashes(),
            t.len(),
            Some(t),
            0,
            &BTreeSet::new(),
            64,
            geom,
            pol,
            true,
        )
        .unwrap()
        .is_some()
    };
    assert!(
        !peer_sees(&toks[0]),
        "demoted snapshot slot 10 must be hidden"
    );
    assert!(
        !peer_sees(&toks[1]),
        "demoted non-snapshot slot 11 must be hidden"
    );
    assert!(
        peer_sees(&toks[2]),
        "untouched warm slot 12 must stay visible"
    );
    assert!(
        peer_sees(&toks[3]),
        "untouched warm slot 13 must stay visible"
    );
}

#[test]
fn step_vmm_tier_maintenance_reclaims_host_vmm_peer_blocks_before_session_cache_l2_eviction() {
    // 10 VRAM + 10 HostVmm: HostVmm is 100% full (4 unpinned HostVmm peer_block_cache
    // blocks + 6 idle SessionCache HostVmm pages), plus 2 unpinned VRAM peer_block_cache
    // blocks. Proactive L2 cushion MUST reclaim the lower-priority unpinned HostVmm
    // peer blocks FIRST without touching the VRAM peer blocks or evicting SessionCache!
    let (mut serving, pool, mut runtime, mut backend) = make_live_vmm_fixture(10, 10);
    let vram_cap = pool.tier_stats().vram_capacity as u64;

    // 2 unpinned VRAM peer blocks (must stay untouched by L2 cushion!).
    for k in 1..=2u8 {
        let mut d = [0u8; 16];
        d[0] = k;
        let l = pool.lease_in_tier(PageTier::Vram, 1).unwrap();
        let pid = l.pages()[0] as u32;
        serving.peer_block_cache.insert(d, pid, Some(l));
    }
    // 4 unpinned HostVmm peer blocks (reclaimed FIRST by proactive L2 cushion!).
    for k in 10..=13u8 {
        let mut d = [0u8; 16];
        d[0] = k;
        let l = pool.lease_in_tier(PageTier::HostVmm, 1).unwrap();
        let pid = l.pages()[0] as u32;
        assert!(u64::from(pid) >= vram_cap);
        serving.peer_block_cache.insert(d, pid, Some(l));
    }
    // 6 SessionCache HostVmm pages (must survive when peer blocks satisfy cushion!).
    let l2_l = pool.lease_in_tier(PageTier::HostVmm, 6).unwrap();
    let l2_p: Vec<i32> = l2_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        1,
        (0..96).collect(),
        l2_p,
        l2_l,
        None,
        false,
        false,
    ));
    // Hold 6 VRAM pages so VRAM sits at 8/10 (deadband for default 85% high water?
    // make_live_vmm_fixture uses 80% high water -> use 5 live + 2 VRAM peer = 7/10 VRAM).
    let _live = pool.lease_in_tier(PageTier::Vram, 5).unwrap();
    assert_eq!(pool.tier_stats().host_vmm_in_use, 10);
    assert_eq!(pool.tier_stats().host_vmm_free, 0);

    let rep = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(
        rep.evicted_host_vmm_entries, 0,
        "SessionCache L2 checkpoint must survive when unpinned HostVmm peer blocks cover the cushion"
    );
    assert_eq!(serving.cached.len(), 1);
    assert!(
        pool.tier_stats().host_vmm_free >= 1,
        "reclaimed HostVmm peer blocks must restore the L2 free cushion"
    );
    // Both VRAM peer blocks MUST remain intact!
    for k in 1..=2u8 {
        let mut d = [0u8; 16];
        d[0] = k;
        assert!(
            serving.peer_block_cache.lookup_page(d).is_some(),
            "VRAM peer block {k} must not be touched by L2 HostVmm reclamation"
        );
    }
}

#[test]
fn promote_cached_chain_on_hit_promotes_long_context_chain_above_256_mib_without_truncation() {
    // Model a single-slab 16 MiB/page pool (`800` VRAM + `200` HostVmm) so a
    // `48`-page (`768 MiB`) returning chain exceeds the legacy `256 MiB` cap
    // (`16` pages) and matches the live `7d1f4730` `640k–815k`-token DSV41 hits
    // (`~576–725 MiB`).
    // - At steady-state `90%` VRAM (`720/800`, `80` free), the default `97.5%`
    //   urgent watermark reserves `urgent_free_floor = 21` (`+ 2` suffix = `23`),
    //   leaving `57` cushion pages -> ALL `48` pages (`768 MiB`) MUST promote
    //   in one async pass with ZERO truncation and ZERO blocking host sync.
    // - Subsequent wave-boundary maintenance at `96%` (`768/800`) MUST pace at
    //   `64 MiB` (`4` pages), and an urgent spike at `97.5%` (`780/800`) MUST
    //   open to `256 MiB` (`16` pages).
    let page_bytes = 16 * 1024 * 1024u64;
    let vram_pages = 800u64;
    let host_pages = 200u64;
    let planes = vec![VmmPlaneDescriptor {
        name: "kv_pages".to_owned(),
        va: 0x10_0000_0000,
        page_bytes,
        total_pages: vram_pages + host_pages,
        pinned_in_vram: false,
        vmm_vram_bytes: 0,
        vmm_host_chunk_bytes: 0,
    }];
    let pool = PagePool::with_tiers(
        vram_pages as usize,
        host_pages as usize,
        KvHygiene::Off,
        PageAllocPolicy::Buddy,
    );
    let cfg = VmmTierRuntimeConfig::default();
    let mut runtime =
        VmmTierRuntime::new_mock(planes, vram_pages, host_pages, 0xB600, Some(&pool), cfg)
            .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());

    // 690 live VRAM pages + 30 cold idle VRAM pages = 720/800 (90.0% steady).
    let _live_vram = pool.lease_in_tier(PageTier::Vram, 690).unwrap();
    let cold_l = pool.lease_in_tier(PageTier::Vram, 30).unwrap();
    let cold_p: Vec<i32> = cold_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        5,
        1,
        1,
        (0..480).collect(),
        cold_p,
        cold_l,
        None,
        false,
        false,
    ));

    // Long-context 2-node HostVmm chain: Root (24 pg = 384 MiB) -> Leaf (24 pg = 384 MiB) = 768 MiB.
    let root_l = pool.lease_in_tier(PageTier::HostVmm, 24).unwrap();
    let root_p: Vec<i32> = root_l.pages().iter().map(|&p| p as i32).collect();
    let leaf_l = pool.lease_in_tier(PageTier::HostVmm, 24).unwrap();
    let mut leaf_p = root_p.clone();
    leaf_p.extend(leaf_l.pages().iter().map(|&p| p as i32));
    serving.cached.push_back(make_cached_entry(
        10,
        2,
        20,
        (10_000..10_384).collect(),
        root_p,
        root_l,
        None,
        false,
        false,
    ));
    serving.cached.push_back(make_cached_entry(
        11,
        3,
        30,
        (10_000..10_768).collect(),
        leaf_p,
        leaf_l,
        Some(10),
        false,
        false,
    ));

    let rep = serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, 2, 2);
    assert_eq!(
        rep.pages_promoted, 48,
        "full 768 MiB (>256 MiB legacy cap) hit chain must promote without truncation"
    );
    assert_eq!(rep.pages_demoted, 0);
    assert_eq!(rep.pcie_bytes, 48 * page_bytes);
    assert!(
        backend.sync_events.is_empty(),
        "768 MiB hit must fit inside the 90%->97.5% cushion with zero blocking drain_all"
    );
    assert!(
        serving.cached[2]
            .pages
            .iter()
            .all(|&p| p < vram_pages as i32),
        "zero HostVmm pages may remain in the promoted long-context chain"
    );

    // Pin the promoted chain (as admission does), finish in-flight promotion,
    // and check background demotion pacing: 768/800 = 96% -> steady 64 MiB (4 pg).
    backend.complete_all_recorded();
    serving.cached[2].in_use = true;
    let steady = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(
        steady.pages_demoted, 4,
        "steady 90%..97.5% background demotion must drain 64 MiB/step (4 x 16 MiB pages)"
    );
    backend.complete_all_recorded();
    let _ = runtime.poll_retirements(&mut backend).unwrap();

    // Push VRAM to 97.5% (`780/800`) -> urgent background demotion must open to 256 MiB (16 pg).
    let _spike = pool.lease_in_tier(PageTier::Vram, 16).unwrap();
    assert_eq!(pool.tier_stats().vram_in_use, 780);
    let urgent = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(
        urgent.pages_demoted, 16,
        "urgent >=97.5% background demotion must drain 256 MiB/step (16 x 16 MiB pages)"
    );

    // Direct 2 GiB `HIT_PROMOTE_MAX_BYTES` boundary check: with ample free VRAM
    // (> 200 pages free), a 140-page (`2,240 MiB`) HostVmm entry MUST cap its
    // single-hit promotion at exactly 128 pages (`2,048 MiB == HIT_PROMOTE_MAX_BYTES`).
    backend.complete_all_recorded();
    let _ = runtime.poll_retirements(&mut backend).unwrap();
    drop(_spike);
    drop(_live_vram);
    let huge_l = pool.lease_in_tier(PageTier::HostVmm, 140).unwrap();
    let huge_p: Vec<i32> = huge_l.pages().iter().map(|&p| p as i32).collect();
    let huge_idx = serving.cached.len();
    serving.cached.push_back(make_cached_entry(
        12,
        4,
        40,
        (20_000..22_240).collect(),
        huge_p,
        huge_l,
        None,
        false,
        false,
    ));
    let cap_rep =
        serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, huge_idx, 0);
    assert_eq!(
        cap_rep.pages_promoted, 128,
        "single-hit promotion must stop cleanly at the 2 GiB HIT_PROMOTE_MAX_BYTES ceiling (128 x 16 MiB)"
    );
    assert_eq!(cap_rep.pcie_bytes, HIT_PROMOTE_MAX_BYTES);
    let rem_host = serving.cached[huge_idx]
        .pages
        .iter()
        .filter(|&&p| p >= vram_pages as i32)
        .count();
    assert_eq!(
        rem_host, 12,
        "exact 12-page tail above 2 GiB must remain in HostVmm"
    );
}

#[test]
fn promote_cached_chain_on_hit_gated_skips_partial_h2d_and_l2_eviction_when_active_vram_full() {
    // 20 VRAM + 10 HostVmm (`urgent_free_floor = 1` at default 97.5%).
    // Active lanes hold 17 VRAM pages (`vram_free = 3`); `suffix_pages = 1`
    // (`reserve = 2`, leaving only 1 page of headroom above reserve) and ZERO
    // cold idle VRAM exists. HostVmm is 100% full (`host_vmm_free = 0`) with:
    //   [0] cold L2 entry (slot 30, 6 HostVmm pages)
    //   [1] hit root (slot 20, 2 HostVmm pages)
    //   [2] hit leaf (slot 21, parent 20, 2 HostVmm pages, total 4 HostVmm pages)
    let (mut serving, pool, mut runtime, mut backend) = make_live_vmm_fixture(20, 10);
    serving.cache_now_override = Some(600_000);

    let live_a = pool.lease_in_tier(PageTier::Vram, 12).unwrap();
    let live_b = pool.lease_in_tier(PageTier::Vram, 5).unwrap();
    assert_eq!(pool.tier_stats().vram_free, 3);

    let cold_l2_l = pool.lease_in_tier(PageTier::HostVmm, 6).unwrap();
    let cold_l2_p: Vec<i32> = cold_l2_l.pages().iter().map(|&p| p as i32).collect();
    let mut cold_l2 = make_cached_entry(
        30,
        1,
        1,
        (0..96).collect(),
        cold_l2_p,
        cold_l2_l,
        None,
        false,
        false,
    );
    cold_l2.last_active_ms = 10;
    serving.cached.push_back(cold_l2);

    let root_l = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let root_p: Vec<i32> = root_l.pages().iter().map(|&p| p as i32).collect();
    let leaf_l = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let mut leaf_p = root_p.clone();
    leaf_p.extend(leaf_l.pages().iter().map(|&p| p as i32));
    serving.cached.push_back(make_cached_entry(
        20,
        2,
        20,
        (1000..1032).collect(),
        root_p,
        root_l,
        None,
        false,
        false,
    ));
    serving.cached.push_back(make_cached_entry(
        21,
        3,
        30,
        (1000..1064).collect(),
        leaf_p,
        leaf_l,
        Some(20),
        false,
        false,
    ));
    assert_eq!(pool.tier_stats().host_vmm_free, 0);

    // 1. Active VRAM full (`require_full_vram = true`): MUST skip partial H2D
    //    promotion AND skip L2 eviction (zero cold idle VRAM exists to swap).
    let blocked = serving.promote_cached_chain_on_hit_gated_with(
        &mut runtime,
        &pool,
        &mut backend,
        2,
        1,
        true,
    );
    assert_eq!(blocked.pages_promoted, 0);
    assert_eq!(blocked.pages_demoted, 0);
    assert_eq!(blocked.evicted_host_vmm_entries, 0);
    assert_eq!(blocked.pcie_bytes, 0);
    assert!(
        serving.cached.iter().any(|e| e.slot == 30),
        "warm L2 cache entry must not be evicted when zero cold idle VRAM exists"
    );
    assert_eq!(
        serving.cached[2].pages.iter().filter(|&&p| p >= 20).count(),
        4,
        "all 4 hit pages must remain untouched in HostVmm while deferred"
    );

    // 2. Blocked ancestor (`in_use = true` on root): even after releasing
    //    `live_b` (`vram_free = 8 >= 4 + 2`), `require_full_vram = true` must
    //    skip partial leaf-only promotion with zero PCIe bytes.
    drop(live_b);
    assert_eq!(pool.tier_stats().vram_free, 8);
    serving.cached[1].in_use = true;
    let ancestor_busy = serving.promote_cached_chain_on_hit_gated_with(
        &mut runtime,
        &pool,
        &mut backend,
        2,
        1,
        true,
    );
    assert_eq!(ancestor_busy.pages_promoted, 0);
    assert_eq!(ancestor_busy.pages_demoted, 0);
    assert_eq!(ancestor_busy.pcie_bytes, 0);
    serving.cached[1].in_use = false;

    // 3. Once headroom is available and ancestor is unpinned, the full 4-page
    //    chain promotes in one shot and preserves `reserve = 2` free in VRAM.
    let promoted = serving.promote_cached_chain_on_hit_gated_with(
        &mut runtime,
        &pool,
        &mut backend,
        2,
        1,
        true,
    );
    assert_eq!(promoted.pages_promoted, 4);
    assert_eq!(promoted.pages_demoted, 0);
    assert!(
        serving.cached[2].pages.iter().all(|&p| p < 20),
        "promoted hit chain must sit 100% in GDDR7 VRAM"
    );
    assert_eq!(
        pool.tier_stats().vram_free,
        4,
        "post-promotion VRAM free (4) must cover reserve (urgent_free_floor=1 + suffix=1)"
    );
    drop(live_a);
}

#[test]
fn reclaim_vram_to_host_vmm_excluding_chain_protects_target_ancestors_and_skips_l2_evict_when_active_full(
) {
    // 12 VRAM + 8 HostVmm (`host_vmm_free = 0`).
    //   - live lease: 4 VRAM pages
    //   - [0] cold L2 entry (slot 30, 4 HostVmm pages, oldest)
    //   - [1] warm L2 entry (slot 31, 4 HostVmm pages, newer)
    //   - [2] protected hit root (slot 10, 3 VRAM pages)
    //   - [3] protected hit leaf (slot 11, parent 10, 3 VRAM pages)
    //   - [4] cold idle VRAM entry (slot 12, 2 VRAM pages)
    let (mut serving, pool, mut runtime, mut backend) = make_live_vmm_fixture(12, 8);
    serving.cache_now_override = Some(600_000);
    let _live = pool.lease_in_tier(PageTier::Vram, 4).unwrap();

    let l2_cold_l = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
    let l2_cold_p: Vec<i32> = l2_cold_l.pages().iter().map(|&p| p as i32).collect();
    let mut l2_cold = make_cached_entry(
        30,
        1,
        1,
        (0..64).collect(),
        l2_cold_p,
        l2_cold_l,
        None,
        false,
        false,
    );
    l2_cold.last_active_ms = 5;
    serving.cached.push_back(l2_cold);

    let l2_warm_l = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
    let l2_warm_p: Vec<i32> = l2_warm_l.pages().iter().map(|&p| p as i32).collect();
    let mut l2_warm = make_cached_entry(
        31,
        2,
        50,
        (100..164).collect(),
        l2_warm_p,
        l2_warm_l,
        None,
        false,
        false,
    );
    l2_warm.last_active_ms = 595_000;
    serving.cached.push_back(l2_warm);

    let root_l = pool.lease_in_tier(PageTier::Vram, 3).unwrap();
    let root_p: Vec<i32> = root_l.pages().iter().map(|&p| p as i32).collect();
    let leaf_l = pool.lease_in_tier(PageTier::Vram, 3).unwrap();
    let mut leaf_p = root_p.clone();
    leaf_p.extend(leaf_l.pages().iter().map(|&p| p as i32));
    serving.cached.push_back(make_cached_entry(
        10,
        3,
        10,
        (200..248).collect(),
        root_p,
        root_l,
        None,
        false,
        false,
    ));
    serving.cached.push_back(make_cached_entry(
        11,
        4,
        11,
        (200..296).collect(),
        leaf_p,
        leaf_l,
        Some(10),
        false,
        false,
    ));

    let cold_vram_l = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let cold_vram_p: Vec<i32> = cold_vram_l.pages().iter().map(|&p| p as i32).collect();
    serving.cached.push_back(make_cached_entry(
        12,
        5,
        2,
        (400..432).collect(),
        cold_vram_p,
        cold_vram_l,
        None,
        false,
        false,
    ));
    assert_eq!(pool.tier_stats().vram_free, 0);
    assert_eq!(pool.tier_stats().host_vmm_free, 0);

    // Ask for 4 free VRAM pages while protecting leaf index 3 (slots 10 & 11).
    // Only 2 non-chain cold VRAM pages exist (slot 12): must evict 1 cold L2
    // entry (slot 30), demote ONLY slot 12 (2 pages), keep slots 10 & 11 100%
    // in GDDR7 VRAM, and return the compacted index of slot 11!
    let rep = serving.reclaim_vram_to_host_vmm_excluding_with(
        &mut runtime,
        &pool,
        &mut backend,
        4,
        Some(3),
        false,
    );
    assert_eq!(rep.evicted_host_vmm_entries, 1);
    assert_eq!(rep.pages_demoted, 2);
    assert_eq!(pool.tier_stats().vram_free, 2);
    let refreshed_leaf_idx = rep.updated_target_idx.expect("refreshed leaf index");
    assert_eq!(serving.cached[refreshed_leaf_idx].slot, 11);
    assert!(
        serving.cached[refreshed_leaf_idx]
            .pages
            .iter()
            .all(|&p| p < 12),
        "protected hit chain (root + leaf) must remain 100% in GDDR7 VRAM"
    );
    assert!(serving.cached.iter().any(|e| e.slot == 31));

    // Fill the remaining 2 free L2 pages so HostVmm is full again, then retry
    // reclaim while zero non-chain cold VRAM remains: MUST evict 0 L2 entries!
    let _fill_l2 = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    assert_eq!(pool.tier_stats().host_vmm_free, 0);
    let rep2 = serving.reclaim_vram_to_host_vmm_excluding_with(
        &mut runtime,
        &pool,
        &mut backend,
        4,
        Some(refreshed_leaf_idx),
        false,
    );
    assert_eq!(rep2.pages_demoted, 0);
    assert_eq!(
        rep2.evicted_host_vmm_entries, 0,
        "must not evict warm L2 entries when zero non-chain cold idle VRAM exists"
    );
    assert!(serving.cached.iter().any(|e| e.slot == 31));
}

#[test]
fn vmm_migrations_preserve_resident_chain_index_and_structural_epoch_with_zero_rebuilds() {
    // Verify that both cold VMM demotions (`Vram -> HostVmm`) and on-demand hit
    // promotions (`HostVmm -> Vram`) — including descendant page-table swaps —
    // mutate `self.cached` via `mutate_metadata_at_ret` so `structural_epoch`
    // stays constant and `resident_chain_index` stays synced with ZERO rebuilds.
    let (mut serving, pool, mut runtime, mut backend) = make_live_vmm_fixture(20, 20);
    serving.cache_now_override = Some(600_000);

    // Hold 15 active VRAM pages so 19/20 (95% >= 90% high-water) triggers cold demote.
    let live_vram = pool.lease_in_tier(PageTier::Vram, 15).unwrap();

    // Parent (slot 10, 2 VRAM pages) -> Child (slot 11, 2 VRAM pages) = 4 VRAM pages.
    let p_l = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let p_pages: Vec<i32> = p_l.pages().iter().map(|&p| p as i32).collect();
    let c_l = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let mut c_pages = p_pages.clone();
    c_pages.extend(c_l.pages().iter().map(|&p| p as i32));
    serving.cached.push_back(make_cached_entry(
        10,
        1,
        1,
        (0..32).collect(),
        p_pages,
        p_l,
        None,
        false,
        false,
    ));
    serving.cached.push_back(make_cached_entry(
        11,
        2,
        2,
        (0..64).collect(),
        c_pages,
        c_l,
        Some(10),
        false,
        false,
    ));

    // Prime `resident_chain_index` and snapshot `structural_epoch`.
    serving
        .resident_chain_index
        .ensure_synced(&serving.cached, 16);
    assert!(serving
        .resident_chain_index
        .is_synced_to_ring(&serving.cached));
    let struct_epoch_before = serving.cached.structural_epoch();

    // 1. Cold demotion wave (`Vram -> HostVmm`, updates both parent & descendant pages).
    let before_demote = serving.cached.epoch();
    let dem = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert!(dem.pages_demoted > 0, "expected cold VRAM demotion");
    assert_eq!(
        serving.cached.epoch() - before_demote,
        (dem.entries_migrated + dem.descendants_updated) as u64,
        "one metadata publication per owner or propagated update"
    );
    assert_eq!(
        &serving.cached[1].pages[..2],
        serving.cached[0].pages.as_slice()
    );
    assert_eq!(
        serving.cached.structural_epoch(),
        struct_epoch_before,
        "VMM demotion must not bump structural_epoch"
    );
    assert!(
        serving
            .resident_chain_index
            .is_synced_to_ring(&serving.cached),
        "resident_chain_index must remain synced across VMM demotion with zero rebuilds"
    );
    assert_eq!(
        serving
            .resident_chain_index
            .try_find_slot_deque_index(&serving.cached, 11),
        Some(Some(1))
    );

    // 2. Release active VRAM headroom and promote the chain back (`HostVmm -> Vram`).
    backend.complete_all_recorded();
    let _ = runtime.poll_retirements(&mut backend).unwrap();
    drop(live_vram);
    let before_promote = serving.cached.epoch();
    let prom = serving.promote_cached_chain_on_hit_gated_with(
        &mut runtime,
        &pool,
        &mut backend,
        1,
        1,
        true,
    );
    assert_eq!(
        prom.pages_promoted, dem.pages_demoted,
        "full demoted chain must promote back to GDDR7 VRAM"
    );
    assert_eq!(
        serving.cached.epoch() - before_promote,
        (prom.entries_migrated + prom.descendants_updated) as u64
    );
    for entry in &serving.cached {
        assert_eq!(entry.page_base, i64::from(entry.pages[0]));
        let owned = entry.lease.as_ref().unwrap().pages();
        let suffix = &entry.pages[entry.pages.len() - owned.len()..];
        assert!(suffix.iter().zip(owned).all(|(&a, &b)| a as u64 == b));
    }
    assert_eq!(
        serving.cached.structural_epoch(),
        struct_epoch_before,
        "VMM hit promotion must not bump structural_epoch"
    );
    assert!(
        serving
            .resident_chain_index
            .is_synced_to_ring(&serving.cached),
        "resident_chain_index must remain synced across VMM promotion with zero rebuilds"
    );
    assert!(
        serving.cached[1].pages.iter().all(|&p| p < 20),
        "child chain pages must all reside in GDDR7 VRAM after promotion"
    );
}

#[test]
fn unsettled_hit_promotion_and_l2_eviction_keep_wide_parked_sync_warm_in_ok_until_settled() {
    use std::time::Duration;

    use crate::dual_mode::digest_cache::SnapshotPublishDisposition;
    use crate::dual_mode::p2p_transfer::PeerStateRowSource;
    use crate::dual_mode::runtime::ParkedCheckpointSyncMode;
    use crate::dual_mode::{DualModeObservation, ExecutionMode};
    use crate::rank_group::RankWorld;

    // 32 VRAM + 20 HostVmm with DualModeWorldState attached:
    //   - [0] warm pure-VRAM checkpoint (slot 10, 23 VRAM pages = 71.9% in (70%, 90%) deadband) -> advertised in DualMode
    //   - [1] cold HostVmm L2 entry (slot 30, 16 HostVmm pages, oldest) -> evicted at >=95% L2
    //   - [2] returning HostVmm hit root (slot 20, 2 HostVmm pages)
    //   - [3] returning HostVmm hit leaf (slot 21, parent 20, 2 HostVmm pages)
    // Total HostVmm = 20/20 (100% >= 95% trigger); VRAM = 23/32 (71.9% -> 27/32 = 84.4% after
    // hit promotion, staying squarely inside the (70%, 90%) rebalance deadband).
    let (mut serving, pool, mut runtime, mut backend) = make_live_vmm_fixture(32, 20);
    serving.session_cache = true;
    serving.mtp = true;
    serving.cache_now_override = Some(600_000);
    let world = RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5)).unwrap();
    let contract = ember_core::ParallelismContract::dp_ep(
        2,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpExpertLayout::Interleaved,
        false,
    )
    .unwrap()
    .with_dp_ep_narrow_lanes(4)
    .unwrap();
    world.install_parallelism(contract).unwrap();
    let dm = world.dual_mode_arc().expect("dual mode");
    let _ = dm.observe_wave(DualModeObservation {
        active_lanes: 16,
        active_fleet_pages: 0,
        pages_per_rank: 32,
        min_peer_free_pages: 32,
        pending_mirror_pages: 0,
    });
    assert_eq!(dm.active_mode(), ExecutionMode::Wide);
    serving.test_world = Some(world);

    let warm_l = pool.lease_in_tier(PageTier::Vram, 23).unwrap();
    let warm_p: Vec<i32> = warm_l.pages().iter().map(|&p| p as i32).collect();
    let mut warm = make_cached_entry(
        10,
        1,
        100,
        (0..368).collect(),
        warm_p,
        warm_l,
        None,
        false,
        false,
    );
    warm.last_active_ms = 599_000;
    serving.cached.push_back(warm);

    let l2_l = pool.lease_in_tier(PageTier::HostVmm, 16).unwrap();
    let l2_p: Vec<i32> = l2_l.pages().iter().map(|&p| p as i32).collect();
    let mut l2 = make_cached_entry(
        30,
        2,
        1,
        (100..356).collect(),
        l2_p,
        l2_l,
        None,
        false,
        false,
    );
    l2.last_active_ms = 10;
    serving.cached.push_back(l2);

    let root_l = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let root_p: Vec<i32> = root_l.pages().iter().map(|&p| p as i32).collect();
    let leaf_l = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let mut leaf_p = root_p.clone();
    leaf_p.extend(leaf_l.pages().iter().map(|&p| p as i32));
    let mut root = make_cached_entry(
        20,
        3,
        50,
        (500..532).collect(),
        root_p,
        root_l,
        None,
        false,
        false,
    );
    root.last_active_ms = 590_000;
    let mut leaf = make_cached_entry(
        21,
        4,
        55,
        (500..564).collect(),
        leaf_p,
        leaf_l,
        Some(20),
        false,
        false,
    );
    leaf.last_active_ms = 595_000;
    serving.cached.push_back(root);
    serving.cached.push_back(leaf);

    let resolve_src = |slot: i64| {
        if let Ok(row) = usize::try_from(slot) {
            SnapshotPublishDisposition::Snapshot(PeerStateRowSource::StatePoolRow(row))
        } else {
            SnapshotPublishDisposition::NonSnapshot
        }
    };
    dm.sync_rank_wide_parked_checkpoints_with_sources(
        0,
        serving.cached_head_sig(),
        (serving.cached.ring_id(), serving.cached.digest_epoch()),
        &serving.cached,
        16,
        serving.mtp,
        serving.vmm_vram_page_limit(),
        runtime.migration_epoch(),
        serving.poll_wide_parked_overflow_epoch(),
        resolve_src,
        ParkedCheckpointSyncMode::Incremental,
    );
    assert_eq!(
        dm.parked_checkpoint_count(),
        1,
        "only pure-VRAM slot 10 must be advertised; HostVmm entries skipped with zero alloc"
    );
    let sync_calls_after_init = dm.wide_parked_sync_calls(0);

    // 1. Proactive L2 eviction (HostVmm 20/20 = 100% >= 95%): evicts slot 30 in
    //    O(k) without triggering a full O(N) parked-checkpoint re-sync.
    let maint = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(maint.evicted_host_vmm_entries, 1);
    assert_eq!(maint.pages_promoted, 0);
    assert_eq!(dm.parked_checkpoint_count(), 1);
    assert_eq!(dm.wide_parked_sync_calls(0), sync_calls_after_init);
    let fast_hits_1 = dm.wide_parked_fast_path_hits(0);
    dm.sync_rank_wide_parked_checkpoints_with_sources(
        0,
        serving.cached_head_sig(),
        (serving.cached.ring_id(), serving.cached.digest_epoch()),
        &serving.cached,
        16,
        serving.mtp,
        serving.vmm_vram_page_limit(),
        runtime.migration_epoch(),
        serving.poll_wide_parked_overflow_epoch(),
        resolve_src,
        ParkedCheckpointSyncMode::Incremental,
    );
    assert_eq!(
        dm.wide_parked_fast_path_hits(0),
        fast_hits_1 + 1,
        "O(k) L2 eviction must keep wide_parked_sync dirty signature warm"
    );

    // 2. On-demand hit promotion of slots 20 & 21 (now at indices 1 & 2):
    //    unsettled promotions stay hidden from DualMode and keep wide_parked_sync
    //    warm on the O(1) fast path without an O(N) full rescan.
    let leaf_idx = serving
        .cached
        .iter()
        .position(|e| e.slot == 21)
        .expect("leaf slot 21");
    let prom = serving.promote_cached_chain_on_hit_gated_with(
        &mut runtime,
        &pool,
        &mut backend,
        leaf_idx,
        1,
        true,
    );
    assert_eq!(prom.pages_promoted, 4);
    assert!(runtime.has_unsettled_promotions());
    assert_eq!(dm.parked_checkpoint_count(), 1);
    assert_eq!(dm.wide_parked_sync_calls(0), sync_calls_after_init);
    let fast_hits_2 = dm.wide_parked_fast_path_hits(0);
    dm.sync_rank_wide_parked_checkpoints_with_sources(
        0,
        serving.cached_head_sig(),
        (serving.cached.ring_id(), serving.cached.digest_epoch()),
        &serving.cached,
        16,
        serving.mtp,
        serving.vmm_vram_page_limit(),
        runtime.migration_epoch(),
        serving.poll_wide_parked_overflow_epoch(),
        resolve_src,
        ParkedCheckpointSyncMode::Incremental,
    );
    assert_eq!(
        dm.wide_parked_fast_path_hits(0),
        fast_hits_2 + 1,
        "unsettled hit promotion must keep wide_parked_sync warm in O(k)"
    );

    // 3. Once the promotion copy event settles, `poll_retirements` advances
    //    `parked_resync_epoch`, triggering immediate republication of slots 20 & 21!
    backend.complete_all_recorded();
    let settled = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(settled.retired_leases, 2);
    assert!(!runtime.has_unsettled_promotions());
    assert_eq!(
        dm.parked_checkpoint_count(),
        3,
        "settled promoted slots 20 & 21 must republish immediately alongside slot 10"
    );

    // 4. Batched single-lock retirement removes multiple parked slots cleanly
    //    and ignores unregistered slots.
    dm.retire_parked_slots_for_eviction_blocking(0, &[10, 20, 999]);
    assert_eq!(dm.parked_checkpoint_count(), 1);
}

#[test]
fn subtree_recency_protects_live_session_ancestors_and_hot_vram_retention_stops_pingpong() {
    // 100 VRAM pages + 100 Host-VMM pages with default watermarks:
    // demote_high = 90%, demote_low = 82%, demote_urgent = 97.5% (urgent hot trim target = 95%).
    let pool = PagePool::with_tiers(100, 100, KvHygiene::Off, PageAllocPolicy::Buddy);
    let cfg = VmmTierRuntimeConfig::default();
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(100, 100), 100, 100, 0xB100, Some(&pool), cfg)
            .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());
    let now_ms = 600_000u64; // 10 min into soak (> CACHE_PROTECTED_WINDOW_MS = 240s)
    serving.cache_now_override = Some(now_ms);

    // Hot multi-turn chain:
    // - Shared root R (slot 10, 20 VRAM pages) created at t=1s, last_used=1
    // - Interior turn M (slot 11, 20 VRAM pages) created at t=50s, last_used=10
    // - Active reply leaf L (slot 12, 5 VRAM pages) touched 5s ago, last_used=500, reused=true
    let r_lease = pool.lease_in_tier(PageTier::Vram, 20).unwrap();
    let r_pages: Vec<i32> = r_lease.pages().iter().map(|&p| p as i32).collect();
    let m_lease = pool.lease_in_tier(PageTier::Vram, 20).unwrap();
    let mut m_pages = r_pages.clone();
    m_pages.extend(m_lease.pages().iter().map(|&p| p as i32));
    let l_lease = pool.lease_in_tier(PageTier::Vram, 5).unwrap();
    let mut l_pages = m_pages.clone();
    l_pages.extend(l_lease.pages().iter().map(|&p| p as i32));

    let mut e_r = make_cached_entry(
        10,
        1,
        1,
        (0..320).collect(),
        r_pages,
        r_lease,
        None,
        false,
        false,
    );
    e_r.last_active_ms = 1_000;
    e_r.link.as_mut().unwrap().shared_or_forked = true;
    let mut e_m = make_cached_entry(
        11,
        2,
        10,
        (0..640).collect(),
        m_pages,
        m_lease,
        Some(10),
        false,
        false,
    );
    e_m.last_active_ms = 50_000;
    e_m.mark_reused();
    let mut e_l = make_cached_entry(
        12,
        3,
        500,
        (0..720).collect(),
        l_pages,
        l_lease,
        Some(11),
        false,
        false,
    );
    e_l.last_active_ms = now_ms - 5_000;
    e_l.link.as_mut().unwrap().reply = true;
    e_l.mark_reused();

    // Abandoned cold chain: C_root (slot 20, 10 VRAM) -> C_leaf (slot 21, 5 VRAM), idle > 580s.
    let cr_lease = pool.lease_in_tier(PageTier::Vram, 10).unwrap();
    let cr_pages: Vec<i32> = cr_lease.pages().iter().map(|&p| p as i32).collect();
    let cl_lease = pool.lease_in_tier(PageTier::Vram, 5).unwrap();
    let mut cl_pages = cr_pages.clone();
    cl_pages.extend(cl_lease.pages().iter().map(|&p| p as i32));
    let mut e_cr = make_cached_entry(
        20,
        4,
        200,
        (2_000..2_160).collect(),
        cr_pages,
        cr_lease,
        None,
        false,
        false,
    );
    e_cr.last_active_ms = 10_000;
    let mut e_cl = make_cached_entry(
        21,
        5,
        201,
        (2_000..2_240).collect(),
        cl_pages,
        cl_lease,
        Some(20),
        false,
        false,
    );
    e_cl.last_active_ms = 20_000;

    // Push older ancestors AFTER leaves (MRU front-to-back order) and hold 32 live VRAM pages:
    // Total VRAM used = 45 (hot) + 15 (cold) + 32 (live) = 92/100 (92% >= 90%, < 97.5%).
    serving.cached.push_back(e_l);
    serving.cached.push_back(e_m);
    serving.cached.push_back(e_r);
    serving.cached.push_back(e_cl);
    serving.cached.push_back(e_cr);
    let _live_32 = pool.lease_in_tier(PageTier::Vram, 32).unwrap();

    // 1. At 92% VRAM (`[90%, 97.5%)`): demotes 10 pages strictly from abandoned
    //    cold chain (slot 20/21), leaving stale-timestamped hot ancestors R (10)
    //    and M (11) 100% resident in GDDR7 VRAM!
    let rep1 = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(rep1.pages_demoted, 10);
    backend.complete_all_recorded();
    let _ = runtime.poll_retirements(&mut backend).unwrap();
    for hot_slot in [10, 11, 12] {
        assert!(
            serving
                .cached
                .iter()
                .find(|e| e.slot == hot_slot)
                .unwrap()
                .pages
                .iter()
                .all(|&p| p < 100),
            "hot chain slot {hot_slot} must stay 100% resident in GDDR7 VRAM"
        );
    }

    // 2. Evict remaining 5 cold pages, then allocate 17 more live VRAM pages so
    //    VRAM sits at 45 (hot chain) + 49 (live) = 94/100 (94% in `[90%, 97.5%)`)
    //    with ONLY hot active-window reused/shared sessions idle: MUST demote 0 pages!
    serving.cached.retain(|e| e.slot != 20 && e.slot != 21);
    let _live_17 = pool.lease_in_tier(PageTier::Vram, 17).unwrap();
    assert_eq!(pool.tier_stats().vram_in_use, 94);
    let rep2 = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(
        rep2.pages_demoted, 0,
        "non-urgent [90%, 97.5%) maintenance must NOT demote hot active-window reused/shared chains"
    );

    // 3. Push VRAM to 98/100 (`>= 97.5%` urgent watermark) with ONLY hot chains idle:
    //    MUST trim ONLY 3 pages (`98% -> 95%` urgent cushion), NEVER 16 pages down to 82%!
    let _live_4 = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    assert_eq!(pool.tier_stats().vram_in_use, 98);
    let rep3 = serving.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
    assert_eq!(
        rep3.pages_demoted, 3,
        "urgent hot-trim must restore the 95% cushion (3 pages) rather than draining hot sessions to 82%"
    );
    backend.complete_all_recorded();
    let _ = runtime.poll_retirements(&mut backend).unwrap();
    assert_eq!(pool.tier_stats().vram_in_use, 95);

    // 4. Sparse-graph parity (`slot >= LIVE_DENSE_SLOT_LIMIT = 32_768`):
    //    stale-timestamped sparse ancestor of a fresh reused leaf stays protected
    //    ahead of an abandoned sparse chain.
    let sparse_pool = PagePool::with_tiers(20, 20, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut sp_rt =
        VmmTierRuntime::new_mock(test_planes(20, 20), 20, 20, 0xB101, Some(&sparse_pool), cfg)
            .expect("sparse runtime");
    let mut sp_srv = crate::serve::tests::replay_serving(false, &[], false);
    sp_srv.page_tokens = 16;
    sp_srv.stream = 0xBEEF;
    sp_srv.kv_pool = Some(sparse_pool.clone());
    sp_srv.cache_now_override = Some(now_ms);
    let sr_slot = (LIVE_DENSE_SLOT_LIMIT as i64) + 10;
    let sl_slot = (LIVE_DENSE_SLOT_LIMIT as i64) + 11;
    let sc_slot = (LIVE_DENSE_SLOT_LIMIT as i64) + 20;
    let sr_lease = sparse_pool.lease_in_tier(PageTier::Vram, 6).unwrap();
    let sr_pages: Vec<i32> = sr_lease.pages().iter().map(|&p| p as i32).collect();
    let sl_lease = sparse_pool.lease_in_tier(PageTier::Vram, 2).unwrap();
    let mut sl_pages = sr_pages.clone();
    sl_pages.extend(sl_lease.pages().iter().map(|&p| p as i32));
    let sc_lease = sparse_pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let sc_pages: Vec<i32> = sc_lease.pages().iter().map(|&p| p as i32).collect();
    let mut sr_e = make_cached_entry(
        sr_slot,
        1,
        1,
        (0..96).collect(),
        sr_pages,
        sr_lease,
        None,
        false,
        false,
    );
    sr_e.last_active_ms = 1_000;
    let mut sl_e = make_cached_entry(
        sl_slot,
        2,
        500,
        (0..128).collect(),
        sl_pages,
        sl_lease,
        Some(sr_slot),
        false,
        false,
    );
    sl_e.last_active_ms = now_ms - 5_000;
    sl_e.mark_reused();
    let mut sc_e = make_cached_entry(
        sc_slot,
        3,
        100,
        (500..564).collect(),
        sc_pages,
        sc_lease,
        None,
        false,
        false,
    );
    sc_e.last_active_ms = 10_000;
    // Push parent BEFORE child to verify order-independence too.
    sp_srv.cached.push_back(sr_e);
    sp_srv.cached.push_back(sl_e);
    sp_srv.cached.push_back(sc_e);
    let _sp_live = sparse_pool.lease_in_tier(PageTier::Vram, 6).unwrap(); // 18/20 = 90%
    let sp_rep = sp_srv.step_vmm_tier_maintenance_with(&mut sp_rt, &sparse_pool, &mut backend);
    assert_eq!(sp_rep.pages_demoted, 2);
    assert!(
        sp_srv
            .cached
            .iter()
            .find(|e| e.slot == sr_slot)
            .unwrap()
            .pages
            .iter()
            .all(|&p| p < 20),
        "sparse ancestor of hot reused leaf must stay in GDDR7 VRAM"
    );
    assert_eq!(
        sp_srv
            .cached
            .iter()
            .find(|e| e.slot == sc_slot)
            .unwrap()
            .pages
            .iter()
            .filter(|&&p| p >= 20)
            .count(),
        2,
        "abandoned sparse chain must absorb the demotion instead"
    );
}

#[test]
fn hit_promotion_refreshes_last_used_and_reused_preventing_sibling_swap_livelock() {
    // 10 VRAM + 20 HostVmm; high=80%, urgent=90% (urgent_free_floor = 2).
    // Session A (slot 10 -> slot 11, 2+2 HostVmm, ancient last_used = 1, 2, last_active_ms = 1_000)
    // Session B (slot 20, 4 VRAM, newer last_used = 50, last_active_ms = now_ms - 10s, reused = true)
    // Session C (slot 30, 4 HostVmm, last_used = 3, last_active_ms = 2_000)
    // Plus 2 live VRAM pages -> 6/10 VRAM used (4 free).
    let pool = PagePool::with_tiers(10, 20, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut cfg = VmmTierRuntimeConfig::default();
    cfg.policy.demote_high_water_bps = 8_000;
    cfg.policy.demote_urgent_water_bps = 9_000;
    cfg.policy.demote_low_water_bps = 6_000;
    let mut runtime =
        VmmTierRuntime::new_mock(test_planes(10, 20), 10, 20, 0xB200, Some(&pool), cfg)
            .expect("runtime");
    let mut backend = MockLiveVmmBackend::new();

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.stream = 0xBEEF;
    serving.kv_pool = Some(pool.clone());
    serving.prefix_seq = 100;
    let now_ms = 600_000u64;
    serving.cache_now_override = Some(now_ms);

    let a_r_lease = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let a_r_pages: Vec<i32> = a_r_lease.pages().iter().map(|&p| p as i32).collect();
    let a_c_lease = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let mut a_c_pages = a_r_pages.clone();
    a_c_pages.extend(a_c_lease.pages().iter().map(|&p| p as i32));
    let mut e_ar = make_cached_entry(
        10,
        1,
        1,
        (0..32).collect(),
        a_r_pages,
        a_r_lease,
        None,
        false,
        false,
    );
    e_ar.last_active_ms = 1_000;
    let mut e_ac = make_cached_entry(
        11,
        2,
        2,
        (0..64).collect(),
        a_c_pages,
        a_c_lease,
        Some(10),
        false,
        false,
    );
    e_ac.last_active_ms = 1_000;

    let b_lease = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
    let b_pages: Vec<i32> = b_lease.pages().iter().map(|&p| p as i32).collect();
    let mut e_b = make_cached_entry(
        20,
        3,
        50,
        (200..264).collect(),
        b_pages,
        b_lease,
        None,
        false,
        false,
    );
    e_b.last_active_ms = now_ms - 10_000;
    e_b.mark_reused();

    let c_lease = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
    let c_pages: Vec<i32> = c_lease.pages().iter().map(|&p| p as i32).collect();
    let mut e_c = make_cached_entry(
        30,
        4,
        3,
        (400..464).collect(),
        c_pages,
        c_lease,
        None,
        false,
        false,
    );
    e_c.last_active_ms = 2_000;

    serving.cached.push_back(e_ar);
    serving.cached.push_back(e_ac);
    serving.cached.push_back(e_b);
    serving.cached.push_back(e_c);
    let _live = pool.lease_in_tier(PageTier::Vram, 2).unwrap(); // 6/10 used, 4 free

    // 1. Promote Session A (index 1, leaf slot 11) with suffix_pages=0; needs 4 VRAM,
    //    has 4 free (2 above urgent_free_floor=2) -> swap-demotes 2 pages of B and
    //    promotes all 4 pages of A, refreshing last_active_ms, last_used, AND reused!
    let rep_a = serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, 1, 0);
    assert_eq!(rep_a.pages_promoted, 4);
    for slot in [10, 11] {
        let entry = serving.cached.iter().find(|e| e.slot == slot).unwrap();
        assert_eq!(entry.last_active_ms, now_ms);
        assert!(
            entry.last_used > 50,
            "promoted slot {slot} must refresh last_used above older resident sibling B"
        );
        assert!(
            entry.is_reused(),
            "promoted slot {slot} must be marked reused for tier-2 protection"
        );
    }
    backend.complete_all_recorded();
    let _ = runtime.poll_retirements(&mut backend).unwrap();

    // 2. Now Session C (index 3, slot 30, 4 HostVmm) arrives while A (4 VRAM, just
    //    promoted at now_ms, last_used > 100) and B (2 remaining VRAM, older
    //    now_ms - 10s, last_used = 50) are idle. C's swap-demote MUST demote B's
    //    remaining 2 VRAM pages FIRST before touching freshly-promoted A!
    let rep_c = serving.promote_cached_chain_on_hit_with(&mut runtime, &pool, &mut backend, 3, 0);
    assert_eq!(rep_c.pages_promoted, 4);
    let b_after = serving.cached.iter().find(|e| e.slot == 20).unwrap();
    assert!(
        b_after.pages.iter().all(|&p| p >= 10),
        "older sibling B must absorb swap-demotion ahead of freshly-promoted A"
    );
}

#[path = "vmm_tier_live_fence_tests.rs"]
mod fence_tests;

#[path = "vmm_tier_live_wave1_tests.rs"]
mod wave1_tests;

#[path = "vmm_tier_live_wave2_tests.rs"]
mod wave2_tests;

#[path = "vmm_tier_live_reclaim_tests.rs"]
mod reclaim_tests;
