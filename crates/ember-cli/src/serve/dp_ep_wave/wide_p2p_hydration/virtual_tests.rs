//! Virtual overflow (`DeviceOverflowVa` / `HostOverflowVa`) Wide peer
//! hydration, stream-settled visibility, Narrow safety guard, linearizable
//! virtual eviction/drop pin-drain, and destination virtual-ring fallback tests
//! (`Refs #2516, #2479`).

use std::collections::BTreeSet;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

use anyhow::Result;

use super::tests::{
    make_mock_world, make_text_input, make_wide_serving, park_checkpoint_with_vram_pattern,
    read_kv_page, read_state_row, write_kv_page, PAGE_TOKENS, PLANE_PAGE_BYTES, POOL_PAGES,
    SNAP_ROWS, SNAP_ROW_BYTES,
};
use super::*;
use crate::dual_mode::transfer::test_vram::MockVramPeerBackend;
use crate::dual_mode::transfer::PeerMemoryTable;
use crate::serve::snapshot_overflow::{RowCopyProbe, SnapshotOverflow};

const DEV_OVF_BASE_RANK0: u64 = 0x5000_0000_0000;
const HOST_OVF_BASE_RANK0: u64 = 0x6000_0000_0000;
pub(super) const DEV_OVF_BASE_RANK1: u64 = 0x5100_0000_0000;
pub(super) const HOST_OVF_BASE_RANK1: u64 = 0x6100_0000_0000;

/// [`RowCopyProbe`] wired directly to [`MockVramPeerBackend`] so CPU tests
/// execute real byte copies between `state_pool`, device overflow, and pinned
/// host overflow (`ctx == 0`).
struct MockOverflowRowProbe {
    backend: Arc<MockVramPeerBackend>,
    ctx: u64,
    pool_base: u64,
    host_base: u64,
    host_end: u64,
}

impl MockOverflowRowProbe {
    fn ctx_for(&self, addr: u64) -> u64 {
        if addr >= self.host_base && addr < self.host_end {
            0
        } else {
            self.ctx
        }
    }
}

impl RowCopyProbe for MockOverflowRowProbe {
    fn pool_base(&self) -> u64 {
        self.pool_base
    }

    fn copy_row(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        let payload = self.backend.read_bytes(self.ctx_for(src), src, bytes);
        self.backend.write_bytes(self.ctx_for(dst), dst, &payload);
        Ok(())
    }
}

/// Attach a backed [`SnapshotOverflow`] tier (with `device_rows` device rows,
/// `host_rows` pinned host rows, and an optional carved transfer row) to
/// `serving` and register its memory regions in `backend`.
pub(super) fn attach_backed_overflow(
    serving: &mut Serving,
    table: &PeerMemoryTable,
    backend: &Arc<MockVramPeerBackend>,
    device_rows: i64,
    host_rows: i64,
    carve_transfer_row: bool,
    dev_base: u64,
    host_base: u64,
) -> (i64, Option<i64>) {
    let raw_top = (SNAP_ROWS - 1) as i64;
    let transfer = if carve_transfer_row {
        serving.slot_hi = raw_top - 1;
        serving.reserved_snapshots.insert(raw_top);
        Some(raw_top)
    } else {
        serving.slot_hi = raw_top;
        None
    };
    let scratch: Vec<i64> = transfer.into_iter().collect();
    let mut tier = SnapshotOverflow::new(
        device_rows,
        device_rows,
        raw_top,
        &scratch,
        SNAP_ROW_BYTES as u64,
    )
    .expect("overflow tier")
    .with_host_rows(host_rows)
    .expect("host rows");
    tier.attach_va(dev_base);
    if host_rows > 0 {
        tier.attach_host_va(host_base);
    }
    let rank_mem = table.rank_memory(serving.rank).expect("rank memory");
    backend.register_device_region(
        serving.rank,
        rank_mem.context,
        dev_base,
        (device_rows as usize) * SNAP_ROW_BYTES,
    );
    if host_rows > 0 {
        backend.register_host_region(host_base, (host_rows as usize) * SNAP_ROW_BYTES);
    }
    serving.row_copy_probe = Some(Rc::new(MockOverflowRowProbe {
        backend: Arc::clone(backend),
        ctx: rank_mem.context,
        pool_base: rank_mem.state_pool.base_va,
        host_base,
        host_end: host_base + (host_rows as u64) * (SNAP_ROW_BYTES as u64),
    }));
    serving.overflow = Some(tier);
    (raw_top, transfer)
}

/// Park a checkpoint directly on a virtual overflow slot (`dev` or `host`),
/// writing deterministic bit-exact patterns into `serving`'s KV planes and into
/// `backend`'s device/host overflow region.
#[allow(clippy::too_many_arguments)]
fn park_virtual_overflow_checkpoint(
    serving: &mut Serving,
    table: &PeerMemoryTable,
    backend: &MockVramPeerBackend,
    tokens: &[u32],
    virtual_slot: i64,
    pattern_seed: u8,
    sync_now: bool,
) -> (Vec<i32>, Vec<u8>) {
    let page_tokens = serving.page_tokens;
    let whole_pages = tokens.len() / page_tokens;
    let pool = serving.kv_pool.as_ref().cloned().expect("kv pool");
    let mut lease = pool.lease(whole_pages).expect("lease kv pages");
    let page_ids: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
    for (logical, &phys) in lease.pages().iter().enumerate() {
        for plane in 0..8usize {
            let mut bytes = vec![0u8; PLANE_PAGE_BYTES as usize];
            for (i, b) in bytes.iter_mut().enumerate() {
                *b = pattern_seed
                    .wrapping_add((logical as u8).wrapping_mul(19))
                    .wrapping_add((plane as u8).wrapping_mul(37))
                    .wrapping_add(i as u8);
            }
            write_kv_page(table, backend, serving.rank, plane, phys as u32, &bytes);
        }
    }
    let mut snap = vec![0u8; SNAP_ROW_BYTES];
    for (i, b) in snap.iter_mut().enumerate() {
        *b = pattern_seed ^ 0x5A ^ (i as u8);
    }
    let tier = serving.overflow.as_ref().expect("overflow tier");
    match tier
        .peer_state_row_source(virtual_slot)
        .expect("backed virtual slot")
    {
        PeerStateRowSource::HostOverflowVa(host_va) => {
            backend.write_bytes(0, host_va, &snap);
        }
        PeerStateRowSource::DeviceOverflowVa(dev_va) => {
            let ctx = table.rank_memory(serving.rank).expect("rank mem").context;
            backend.write_bytes(ctx, dev_va, &snap);
        }
        PeerStateRowSource::StatePoolRow(_) => panic!("expected virtual overflow source"),
    }

    let boot = serving.prefix_boot.as_ref().cloned().expect("prefix boot");
    let arm = StateArm::staged(serving.mtp);
    let key = store_key_with_salt(&boot, tokens, false, &serving.render, tokens.len(), None)
        .expect("store key");
    let mut released = Vec::new();
    let mut victims = Vec::new();
    let page_base = page_ids.first().copied().map_or(0, i64::from);
    let now_ms = serving.cache_now_ms();
    let out = insert_checkpoint_releasing_with_victims_and_chain(
        &mut serving.cached,
        page_tokens,
        boot.capacity_pages,
        Some(&serving.continuations),
        now_ms,
        key,
        virtual_slot,
        None,
        page_base,
        page_ids.clone(),
        Some(&mut lease),
        0,
        whole_pages,
        arm,
        CHECKPOINTS_PER_CONVERSATION,
        &mut serving.prefix_seq,
        &mut serving.prefix_hook,
        &mut released,
        &mut victims,
        None,
    );
    assert!(matches!(out, StoreOutcome::Stored));
    if sync_now {
        serving.sync_wide_parked_checkpoints_if_dirty();
    }
    (page_ids, snap)
}

#[test]
fn wide_peer_hydration_from_virtual_host_and_device_overflow_rows_is_bit_exact() {
    let (world, table, backend) = make_mock_world(4);
    let dm = world.dual_mode_arc().expect("dual mode");

    let mut r0 = make_wide_serving(0, &world, true);
    let mut r1 = make_wide_serving(1, &world, true);
    let (base, _) = attach_backed_overflow(
        &mut r0,
        &table,
        &backend,
        2,
        4,
        true,
        DEV_OVF_BASE_RANK0,
        HOST_OVF_BASE_RANK0,
    );
    let dev_slot = base + 1;
    let host_slot = base + 3;
    assert!(!r0.overflow.as_ref().unwrap().is_host(dev_slot));
    assert!(r0.overflow.as_ref().unwrap().is_host(host_slot));

    // Checkpoint A: 42-page (5,376-tok) shared system prompt in virtual HOST overflow
    // (reproducing live omp swarm snap-0816Z cross-rank subagent prompt sharing).
    let sys_prefix: Vec<u32> = (0..(42 * PAGE_TOKENS) as u32).map(|i| 10_000 + i).collect();
    let (r0_host_pages, r0_host_snap) = park_virtual_overflow_checkpoint(
        &mut r0,
        &table,
        &backend,
        &sys_prefix,
        host_slot,
        0x31,
        true,
    );

    // Checkpoint B: non-page-aligned (--reply-continue / --exact-continue) 4*128 + 37 tok
    // in virtual DEVICE overflow.
    let unaligned_prefix: Vec<u32> = (0..(4 * PAGE_TOKENS + 37) as u32)
        .map(|i| 90_000 + i)
        .collect();
    let (r0_dev_pages, r0_dev_snap) = park_virtual_overflow_checkpoint(
        &mut r0,
        &table,
        &backend,
        &unaligned_prefix,
        dev_slot,
        0x73,
        true,
    );

    // 1. Hydrate Checkpoint A (virtual host overflow -> HtoD + BAR1 P2P KV) on rank 1.
    let mut prompt_a = sys_prefix.clone();
    prompt_a.extend((0..256u32).map(|i| 500_000 + i));
    assert!(
        r1.try_hydrate_wide_peer_prefix_for_input(&make_text_input(prompt_a, None), &[]),
        "rank 1 must hydrate rank 0's settled virtual host-overflow checkpoint"
    );
    assert_eq!(
        backend.htod_copy_count(),
        1,
        "virtual host-overflow state row must copy via copy_htod_async"
    );
    let dst_a = r1
        .cached
        .iter()
        .find(|e| e.key.span() == sys_prefix.len())
        .expect("hydrated 5,376-tok checkpoint on rank 1");
    assert_eq!(dst_a.pages.len(), r0_host_pages.len());
    for (idx, (&src_p, &dst_p)) in r0_host_pages.iter().zip(dst_a.pages.iter()).enumerate() {
        for plane in 0..8usize {
            assert_eq!(
                read_kv_page(&table, &backend, 1, plane, dst_p as u32),
                read_kv_page(&table, &backend, 0, plane, src_p as u32),
                "KV page {idx} plane {plane} mismatch after host-overflow hydration"
            );
        }
    }
    assert_eq!(
        read_state_row(&table, &backend, 1, dst_a.slot as usize),
        r0_host_snap,
        "state row bytes must be bit-exact after virtual host-overflow HtoD hydration"
    );

    // 2. Hydrate Checkpoint B (virtual device overflow -> BAR1 P2P state + KV) on rank 1.
    let htod_before_b = backend.htod_copy_count();
    let peer_before_b = backend.peer_copy_count();
    let mut prompt_b = unaligned_prefix.clone();
    prompt_b.extend((0..128u32).map(|i| 600_000 + i));
    assert!(
        r1.try_hydrate_wide_peer_prefix_for_input(&make_text_input(prompt_b, None), &[]),
        "rank 1 must hydrate rank 0's unaligned virtual device-overflow checkpoint"
    );
    assert_eq!(
        backend.htod_copy_count(),
        htod_before_b,
        "device-overflow row must use copy_peer_async, not copy_htod_async"
    );
    assert!(
        backend.peer_copy_count() > peer_before_b,
        "device-overflow row must transfer via copy_peer_async"
    );
    let dst_b = r1
        .cached
        .iter()
        .find(|e| e.key.span() == unaligned_prefix.len())
        .expect("hydrated unaligned device-overflow checkpoint on rank 1");
    assert_eq!(dst_b.pages.len(), r0_dev_pages.len());
    for (idx, (&src_p, &dst_p)) in r0_dev_pages.iter().zip(dst_b.pages.iter()).enumerate() {
        for plane in 0..8usize {
            assert_eq!(
                read_kv_page(&table, &backend, 1, plane, dst_p as u32),
                read_kv_page(&table, &backend, 0, plane, src_p as u32),
                "KV page {idx} plane {plane} mismatch after device-overflow hydration"
            );
        }
    }
    assert_eq!(
        read_state_row(&table, &backend, 1, dst_b.slot as usize),
        r0_dev_snap,
        "state row bytes must be bit-exact after virtual device-overflow P2P hydration"
    );

    let stats = dm.wide_peer_hydration_stats();
    assert_eq!(stats.hits, 2);
    assert_eq!(
        stats.declines_by_reason[WidePeerHydrationDeclineReason::NoCandidate as usize],
        0
    );
    assert_eq!(stats.active_pins, 0);
}

#[test]
fn unsettled_virtual_overflow_write_is_suppressed_until_settled_without_rehash() {
    let (world, table, backend) = make_mock_world(4);
    let dm = world.dual_mode_arc().expect("dual mode");
    let mut r0 = make_wide_serving(0, &world, true);
    let mut r1 = make_wide_serving(1, &world, true);
    // Mark `r1` as an ABI-6 boot so `overflow_virtual_destinations_enabled()`
    // is active (just like production DSV41).
    let abi6 = crate::serve::sim4::SimWideSpec::rehearsal();
    assert!(abi6.catalogue.abi6());
    r1.mtp_catalog = Some(abi6.catalogue);
    let (base, _) = attach_backed_overflow(
        &mut r0,
        &table,
        &backend,
        2,
        4,
        true,
        DEV_OVF_BASE_RANK0,
        HOST_OVF_BASE_RANK0,
    );
    let host_slot = base + 3;

    // Unaligned checkpoint in host overflow, marked unsettled before syncing.
    let prefix: Vec<u32> = (0..(8 * PAGE_TOKENS + 19) as u32)
        .map(|i| 20_000 + i)
        .collect();
    let (_, expected_snap) = park_virtual_overflow_checkpoint(
        &mut r0, &table, &backend, &prefix, host_slot, 0x42, false,
    );
    r0.overflow
        .as_ref()
        .unwrap()
        .mark_slot_unsettled_for_test(host_slot);
    assert!(r0.overflow.as_ref().unwrap().has_unsettled_writes());
    r0.sync_wide_parked_checkpoints_if_dirty();

    // While unsettled, peer must NOT see it (fail-closed -> zero torn reads).
    let mut prompt = prefix.clone();
    prompt.extend((0..128u32).map(|i| 700_000 + i));
    assert!(
        !r1.try_hydrate_wide_peer_prefix_for_input(&make_text_input(prompt.clone(), None), &[]),
        "unsettled virtual overflow row must not be advertised for Wide peer hydration"
    );
    assert_eq!(dm.parked_checkpoint_count(), 0);

    // Once the stream finishes writing (`settle_writes_for_test`), `settled_epoch`
    // bumps WITHOUT modifying `r0.cached` or `r0.cached.epoch()`. Calling
    // `sync_wide_parked_checkpoints_if_dirty()` must publish it immediately.
    let cached_epoch_before = r0.cached.epoch();
    r0.overflow.as_ref().unwrap().settle_writes_for_test();
    assert!(!r0.overflow.as_ref().unwrap().has_unsettled_writes());
    assert_eq!(r0.cached.epoch(), cached_epoch_before);
    r0.sync_wide_parked_checkpoints_if_dirty();
    assert_eq!(dm.parked_checkpoint_count(), 1);

    assert!(
        r1.try_hydrate_wide_peer_prefix_for_input(&make_text_input(prompt, None), &[]),
        "settled virtual overflow row must become immediately hydratable"
    );
    let dst = r1
        .cached
        .iter()
        .find(|e| e.key.span() == prefix.len())
        .expect("hydrated settled virtual checkpoint");
    assert_eq!(
        read_state_row(&table, &backend, 1, dst.slot as usize),
        expected_snap
    );
}

#[test]
fn narrow_lookup_hydration_never_returns_virtual_overflow_snapshot_row() {
    let (world, table, backend) = make_mock_world(4);
    let dm = world.dual_mode_arc().expect("dual mode");
    let mut r0 = make_wide_serving(0, &world, true);
    let (base, _) = attach_backed_overflow(
        &mut r0,
        &table,
        &backend,
        2,
        4,
        true,
        DEV_OVF_BASE_RANK0,
        HOST_OVF_BASE_RANK0,
    );
    let dev_slot = base + 1;
    let host_slot = base + 3;
    let hot_slot = r0.slot_lo;

    // 8-page prompt with:
    //  - 4-page prefix in physical hot row `hot_slot`
    //  - 6-page prefix in virtual device overflow `dev_slot`
    //  - 8-page + 17 tok prefix in virtual host overflow `host_slot`
    let full_prompt: Vec<u32> = (0..(8 * PAGE_TOKENS + 64) as u32)
        .map(|i| 30_000 + i)
        .collect();
    let _ = park_checkpoint_with_vram_pattern(
        &mut r0,
        &table,
        &backend,
        &full_prompt[..4 * PAGE_TOKENS],
        hot_slot,
        None,
        0x11,
    );
    let _ = park_virtual_overflow_checkpoint(
        &mut r0,
        &table,
        &backend,
        &full_prompt[..6 * PAGE_TOKENS],
        dev_slot,
        0x22,
        true,
    );
    let _ = park_virtual_overflow_checkpoint(
        &mut r0,
        &table,
        &backend,
        &full_prompt[..8 * PAGE_TOKENS + 17],
        host_slot,
        0x33,
        true,
    );

    let dm_domain = CacheSalt::dual_mode_domain(None);
    let chain = crate::prompt_token_cache::PromptTokenCache::chain_for_mutex(
        &r0.prompt_tokens,
        &full_prompt,
        PAGE_TOKENS,
        dm_domain,
    );
    let prompt_blocks = chain.hashes();
    let peer_cached: Vec<BTreeSet<BlockDigest>> = (0..4).map(|_| BTreeSet::new()).collect();
    let peer_free = vec![POOL_PAGES; 4];
    let geometry = dm.transfer_geometry(PAGE_TOKENS);

    // Narrow `lookup_parked_hydration` MUST NEVER return a virtual snapshot row
    // (`>= SNAP_ROWS`), because Narrow RESTORE graphs only address physical
    // `state_pool` rows.
    let narrow_match = dm
        .lookup_parked_hydration(
            prompt_blocks,
            full_prompt.len(),
            Some(&full_prompt),
            4,
            &peer_cached,
            &peer_free,
            geometry,
            true,
        )
        .expect("narrow lookup ok");
    if let Some((_plan, Some(row))) = narrow_match {
        assert!(
            row < SNAP_ROWS,
            "Narrow lookup_hydration must never return virtual overflow slot {row}"
        );
        assert_eq!(row, hot_slot as usize);
    }

    // Meanwhile, Wide peer hydration matches the deepest virtual host-overflow
    // checkpoint (8 pages + 17 tok).
    let mut r1 = make_wide_serving(1, &world, true);
    assert!(
        r1.try_hydrate_wide_peer_prefix_for_input(&make_text_input(full_prompt.clone(), None), &[]),
        "Wide mode must hydrate the deepest virtual host-overflow checkpoint"
    );
    let hydrated = r1.cached.front().expect("hydrated entry on r1");
    assert_eq!(hydrated.key.span(), 8 * PAGE_TOKENS + 17);
}

#[test]
fn concurrent_wide_hydration_and_owner_virtual_overflow_eviction_is_linearizable() {
    let (world, table, backend) = make_mock_world(4);
    let dm = world.dual_mode_arc().expect("dual mode");
    let (entered_tx, entered_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let entered_mu = std::sync::Mutex::new(Some(entered_tx));
    let release_mu = std::sync::Mutex::new(release_rx);
    backend.set_htod_hook(Some(Box::new(move || {
        if let Some(tx) = entered_mu.lock().unwrap().take() {
            let _ = tx.send(());
        }
        let _ = release_mu.lock().unwrap().recv();
    })));

    let mut r0 = make_wide_serving(0, &world, true);
    let (base, _) = attach_backed_overflow(
        &mut r0,
        &table,
        &backend,
        2,
        4,
        true,
        DEV_OVF_BASE_RANK0,
        HOST_OVF_BASE_RANK0,
    );
    let host_slot = base + 3;
    let host_va = match r0
        .overflow
        .as_ref()
        .unwrap()
        .peer_state_row_source(host_slot)
        .unwrap()
    {
        PeerStateRowSource::HostOverflowVa(va) => va,
        other => panic!("expected HostOverflowVa, got {other:?}"),
    };

    let prefix: Vec<u32> = (0..(12 * PAGE_TOKENS) as u32).map(|i| 40_000 + i).collect();
    let (_, expected_snap) =
        park_virtual_overflow_checkpoint(&mut r0, &table, &backend, &prefix, host_slot, 0x66, true);

    let mut prompt = prefix.clone();
    prompt.extend((0..128u32).map(|i| 800_000 + i));

    // Spawn rank 1 hydrating rank 0's virtual host-overflow row; it pauses
    // mid-HtoD inside `copy_htod_async` while holding the reader pin.
    let world_r1 = Arc::clone(&world);
    let table_r1 = Arc::clone(&table);
    let backend_r1 = Arc::clone(&backend);
    let prompt_r1 = prompt.clone();
    let expected_snap_r1 = expected_snap.clone();
    let peer_thread = std::thread::spawn(move || {
        let mut r1 = make_wide_serving(1, &world_r1, true);
        assert!(
            r1.try_hydrate_wide_peer_prefix_for_input(&make_text_input(prompt_r1, None), &[]),
            "peer hydration must succeed with zero poison bytes"
        );
        let dst = r1
            .cached
            .iter()
            .find(|e| e.key.span() == 12 * PAGE_TOKENS)
            .expect("hydrated entry on r1");
        assert_eq!(
            read_state_row(&table_r1, &backend_r1, 1, dst.slot as usize),
            expected_snap_r1,
            "owner must not poison virtual host row before peer HtoD completes"
        );
    });

    // Wait until rank 1 is actively mid-HtoD with its pin held.
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("peer enters copy_htod_async");

    // Owner sees virtual slot pinned and refuses non-blocking mutation.
    assert!(
        r0.is_slot_p2p_pinned(host_slot),
        "virtual overflow slot must report pinned while peer HtoD is in flight"
    );
    assert!(
        !r0.try_retire_parked_slot_for_mutation(host_slot),
        "try_retire_parked_slot_for_mutation must refuse pinned virtual slot"
    );
    assert!(dm.wide_peer_hydration_stats().evictions_deferred_by_pin >= 1);

    // Blocking eviction on a helper thread must wait until the pin drains
    // before overwriting `host_va` with `0xDD` poison bytes.
    let dm_evict = Arc::clone(&dm);
    let backend_evict = Arc::clone(&backend);
    let evict_done = Arc::new(AtomicBool::new(false));
    let evict_done_bg = Arc::clone(&evict_done);
    let evict_thread = std::thread::spawn(move || {
        while dm_evict.try_retire_parked_slot_for_eviction(0, host_slot as usize)
            == EvictionRetireOutcome::PinnedByPeer
        {
            std::thread::yield_now();
        }
        // Only now is it legal to overwrite the virtual host row.
        backend_evict.write_bytes(0, host_va, &[0xDDu8; SNAP_ROW_BYTES]);
        evict_done_bg.store(true, Ordering::Release);
    });

    std::thread::sleep(Duration::from_millis(20));
    assert!(
        !evict_done.load(Ordering::Acquire),
        "owner eviction must remain blocked while peer holds virtual slot pin"
    );

    // Release peer HtoD -> peer completes bit-exact copy & drops pin -> owner
    // eviction unblocks and poisons `host_va`.
    release_tx.send(()).expect("release peer HtoD");
    peer_thread.join().expect("peer thread joins cleanly");
    evict_thread.join().expect("evict thread joins cleanly");

    assert!(evict_done.load(Ordering::Acquire));
    assert!(!r0.is_slot_p2p_pinned(host_slot));
    assert_eq!(
        backend.read_bytes(0, host_va, SNAP_ROW_BYTES),
        vec![0xDDu8; SNAP_ROW_BYTES]
    );
    // Subsequent peer lookup must see the retired slot gone (`NoCandidate`).
    let mut r2 = make_wide_serving(2, &world, true);
    assert!(
        !r2.try_hydrate_wide_peer_prefix_for_input(&make_text_input(prompt, None), &[]),
        "retired virtual host slot must not be visible to subsequent peers"
    );
}

#[test]
fn serving_drop_retires_virtual_host_pins_before_freeing_overflow() {
    let (world, table, backend) = make_mock_world(4);
    let dm = world.dual_mode_arc().expect("dual mode");
    let prefix: Vec<u32> = (0..(10 * PAGE_TOKENS) as u32).map(|i| 45_000 + i).collect();

    let (ready_tx, ready_rx) = mpsc::channel::<()>();
    let (drop_now_tx, drop_now_rx) = mpsc::channel::<()>();
    let dropped = Arc::new(AtomicBool::new(false));
    let dropped_bg = Arc::clone(&dropped);
    let world_owner = Arc::clone(&world);
    let table_owner = Arc::clone(&table);
    let backend_owner = Arc::clone(&backend);
    let prefix_owner = prefix.clone();

    let owner_thread = std::thread::spawn(move || {
        let mut r0 = make_wide_serving(0, &world_owner, true);
        let (base, _) = attach_backed_overflow(
            &mut r0,
            &table_owner,
            &backend_owner,
            2,
            4,
            true,
            DEV_OVF_BASE_RANK0,
            HOST_OVF_BASE_RANK0,
        );
        let host_slot = base + 3;
        let _ = park_virtual_overflow_checkpoint(
            &mut r0,
            &table_owner,
            &backend_owner,
            &prefix_owner,
            host_slot,
            0x55,
            true,
        );
        ready_tx.send(()).unwrap();
        drop_now_rx.recv().unwrap();
        // Clean drop (`stop_disposition == false`) MUST block in
        // `retire_all_parked_checkpoints_blocking` until peer pins drain.
        drop(r0);
        dropped_bg.store(true, Ordering::Release);
    });

    ready_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("owner parked virtual checkpoint");

    // Acquire a pin directly on rank 0's virtual host-overflow checkpoint.
    let dm_domain = CacheSalt::dual_mode_domain(None);
    let mut prompt = prefix.clone();
    prompt.extend((0..128u32).map(|i| 810_000 + i));
    let chain = crate::session_cache::BlockChain::new(PAGE_TOKENS, dm_domain, &prompt);
    let mut geometry = dm.transfer_geometry(PAGE_TOKENS);
    geometry.state_row_bytes = table.state_row_bytes();
    let pinned = dm
        .acquire_wide_peer_hydration(
            1,
            6,
            chain.hashes(),
            prompt.len(),
            Some(&prompt),
            0,
            &BTreeSet::new(),
            POOL_PAGES,
            geometry,
            WidePeerHydrationPolicy::default(),
            true,
        )
        .expect("acquire ok")
        .expect("pinned virtual host checkpoint");

    // Trigger owner's clean `Serving::drop` while pin is held.
    drop_now_tx.send(()).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    assert!(
        !dropped.load(Ordering::Acquire),
        "clean Serving::drop must not free SnapshotOverflow while a peer holds an active HtoD pin"
    );

    // Dropping the pin unblocks `Serving::drop` immediately.
    drop(pinned);
    owner_thread.join().expect("owner thread dropped cleanly");
    assert!(dropped.load(Ordering::Acquire));
    assert_eq!(dm.parked_checkpoint_count(), 0);
}

#[test]
fn wide_peer_hydration_falls_back_to_virtual_destination_via_transfer_row_when_hot_ring_is_pinned()
{
    let (world, table, backend) = make_mock_world(4);
    let dm = world.dual_mode_arc().expect("dual mode");
    let mut r0 = make_wide_serving(0, &world, true);
    let mut r1 = make_wide_serving(1, &world, true);
    // Mark `r1` as an ABI-6 boot so `overflow_virtual_destinations_enabled()`
    // is active (just like production DSV41).
    let abi6 = crate::serve::sim4::SimWideSpec::rehearsal();
    assert!(abi6.catalogue.abi6());
    r1.mtp_catalog = Some(abi6.catalogue);

    let (base0, _) = attach_backed_overflow(
        &mut r0,
        &table,
        &backend,
        2,
        4,
        true,
        DEV_OVF_BASE_RANK0,
        HOST_OVF_BASE_RANK0,
    );
    let (_base1, transfer1) = attach_backed_overflow(
        &mut r1,
        &table,
        &backend,
        2,
        4,
        true,
        DEV_OVF_BASE_RANK1,
        HOST_OVF_BASE_RANK1,
    );
    let transfer_row1 = transfer1.expect("carved transfer row on r1");
    assert!(r1.overflow_virtual_destinations_enabled());
    assert!(r1.reserved_snapshots.contains(&transfer_row1));

    // Park a 16-page checkpoint in rank 0's virtual host overflow.
    let peer_prefix: Vec<u32> = (0..(16 * PAGE_TOKENS) as u32).map(|i| 50_000 + i).collect();
    let (r0_pages, r0_snap) = park_virtual_overflow_checkpoint(
        &mut r0,
        &table,
        &backend,
        &peer_prefix,
        base0 + 3,
        0x79,
        true,
    );

    // Saturate 100% of rank 1's physical hot ring (`slot_lo..=slot_hi`) AND mark
    // every single hot row `in_use = true` so neither `find_free` nor
    // `demote_for_room_in` can vacate a physical hot row (C256-C1024 saturation).
    for slot in r1.slot_lo..=r1.slot_hi {
        let local_toks: Vec<u32> = (0..PAGE_TOKENS as u32)
            .map(|i| 920_000 + (slot as u32) * 512 + i)
            .collect();
        let _ = park_checkpoint_with_vram_pattern(
            &mut r1,
            &table,
            &backend,
            &local_toks,
            slot,
            None,
            (slot as u8).wrapping_mul(5),
        );
    }
    for entry in &mut r1.cached {
        entry.in_use = true;
    }

    // 1. If the carved transfer row is held by an active reply-continue store
    //    (`!scratch_available()`), virtual fallback cleanly fails closed with
    //    `SnapshotRingFull` and zero leaked reservations.
    let held_scratch = r1.overflow.as_mut().unwrap().take_scratch().unwrap();
    assert_eq!(held_scratch, transfer_row1);
    let mut prompt = peer_prefix.clone();
    prompt.extend((0..128u32).map(|i| 820_000 + i));
    assert!(
        !r1.try_hydrate_wide_peer_prefix_for_input(&make_text_input(prompt.clone(), None), &[]),
        "virtual destination fallback must decline when transfer row is busy"
    );
    assert_eq!(
        dm.wide_peer_hydration_stats().declines_by_reason
            [WidePeerHydrationDeclineReason::SnapshotRingFull as usize],
        1
    );
    r1.overflow.as_mut().unwrap().release_scratch(held_scratch);

    // 2. With transfer row idle, rank 1 hydrates directly into a virtual
    //    overflow slot via `transfer_row` with bit-exact KV pages AND state row!
    assert!(
        r1.try_hydrate_wide_peer_prefix_for_input(&make_text_input(prompt, None), &[]),
        "rank 1 must fall back to virtual destination via transfer row when all hot rows are in_use"
    );
    assert!(
        r1.reserved_snapshots.contains(&transfer_row1),
        "permanent boot reservation on carved transfer row must stay intact"
    );
    let hydrated = r1
        .cached
        .iter()
        .find(|e| e.key.span() == peer_prefix.len())
        .expect("hydrated virtual destination entry on rank 1");
    assert!(
        r1.overflow_virtual(hydrated.slot),
        "destination must be a virtual overflow slot, got {}",
        hydrated.slot
    );
    assert!(
        !r1.reserved_snapshots.contains(&hydrated.slot),
        "virtual slot reservation must be cleared after insertion into self.cached"
    );
    for (idx, (&src_p, &dst_p)) in r0_pages.iter().zip(hydrated.pages.iter()).enumerate() {
        for plane in 0..8usize {
            assert_eq!(
                read_kv_page(&table, &backend, 1, plane, dst_p as u32),
                read_kv_page(&table, &backend, 0, plane, src_p as u32),
                "KV page {idx} plane {plane} mismatch on virtual destination fallback"
            );
        }
    }
    let dst_source = r1
        .overflow
        .as_ref()
        .unwrap()
        .peer_state_row_source(hydrated.slot)
        .expect("backed virtual dst slot");
    let dst_snap = match dst_source {
        PeerStateRowSource::HostOverflowVa(va) => backend.read_bytes(0, va, SNAP_ROW_BYTES),
        PeerStateRowSource::DeviceOverflowVa(va) => {
            let ctx = table.rank_memory(1).unwrap().context;
            backend.read_bytes(ctx, va, SNAP_ROW_BYTES)
        }
        PeerStateRowSource::StatePoolRow(_) => panic!("expected virtual dst source"),
    };
    assert_eq!(
        dst_snap, r0_snap,
        "state row copied transfer_row -> virtual_slot must be bit-exact"
    );
}

#[test]
fn demoted_hot_checkpoint_stays_hydratable_cross_rank_after_demotion() {
    let (world, table, backend) = make_mock_world(4);
    let mut r0 = make_wide_serving(0, &world, true);
    let mut r1 = make_wide_serving(1, &world, true);
    attach_backed_overflow(
        &mut r0,
        &table,
        &backend,
        2,
        4,
        true,
        DEV_OVF_BASE_RANK0,
        HOST_OVF_BASE_RANK0,
    );

    // Fill rank 0's entire physical hot ring with distinct 8-page checkpoints so
    // `demote_for_room()` demotes the LRU interior/tail hot row into overflow.
    let mut parked_prefixes: Vec<(i64, Vec<u32>, Vec<u8>)> = Vec::new();
    for slot in r0.slot_lo..=r0.slot_hi {
        let toks: Vec<u32> = (0..(8 * PAGE_TOKENS) as u32)
            .map(|i| 100_000 + (slot as u32) * 4096 + i)
            .collect();
        let _ = park_checkpoint_with_vram_pattern(
            &mut r0,
            &table,
            &backend,
            &toks,
            slot,
            None,
            (slot as u8).wrapping_mul(11),
        );
        let snap = read_state_row(&table, &backend, 0, slot as usize);
        parked_prefixes.push((slot, toks, snap));
    }

    // Demote one hot row into overflow and re-sync `r0`.
    r0.demote_for_room();
    assert_eq!(r0.overflow.as_ref().unwrap().demotions, 1);
    let demoted_entry = r0
        .cached
        .iter()
        .find(|e| r0.overflow_virtual(e.slot))
        .expect("demoted entry now holds a virtual overflow slot");
    let demoted_tokens = demoted_entry.key.prefix.tokens.clone();
    let expected_snap = parked_prefixes
        .iter()
        .find(|(_, toks, _)| *toks == demoted_tokens)
        .expect("matching original parked prefix")
        .2
        .clone();
    r0.sync_wide_parked_checkpoints_if_dirty();

    // Rank 1 must hydrate the demoted virtual checkpoint bit-exactly!
    let mut prompt = demoted_tokens.to_vec();
    prompt.extend((0..128u32).map(|i| 850_000 + i));
    assert!(
        r1.try_hydrate_wide_peer_prefix_for_input(&make_text_input(prompt, None), &[]),
        "checkpoint demoted from hot ring to virtual overflow must remain hydratable cross-rank"
    );
    let dst = r1
        .cached
        .iter()
        .find(|e| e.key.span() == demoted_tokens.len())
        .expect("hydrated demoted checkpoint on rank 1");
    assert_eq!(
        read_state_row(&table, &backend, 1, dst.slot as usize),
        expected_snap,
        "demoted checkpoint state row must survive hot -> virtual -> peer hydration bit-exact"
    );
}

#[test]
fn wide_peer_hydration_fast_exits_lazily_and_dedups_resident_lookup_on_no_candidate() {
    use std::cell::OnceCell;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::session_cache::BlockChain;

    let (world, table, backend) = make_mock_world(4);
    let dm = world.dual_mode_arc().expect("dual mode");
    let mut r0 = make_wide_serving(0, &world, true);
    let mut r1 = make_wide_serving(1, &world, true);

    // Rank 0 parks a short 2-page (256-token) checkpoint.
    let short_peer: Vec<u32> = (0..(2 * PAGE_TOKENS) as u32).map(|i| 10_000 + i).collect();
    let _ =
        park_checkpoint_with_vram_pattern(&mut r0, &table, &backend, &short_peer, 8, None, 0x11);
    assert_eq!(dm.max_wide_peer_snapshot_tokens(1), 2 * PAGE_TOKENS);
    assert_eq!(dm.max_wide_peer_snapshot_tokens(0), 0);

    // Rank 1 already holds a deeper 4-page (512-token) local prefix for Session A.
    let local_prefix: Vec<u32> = (0..(4 * PAGE_TOKENS) as u32).map(|i| 20_000 + i).collect();
    let _ =
        park_checkpoint_with_vram_pattern(&mut r1, &table, &backend, &local_prefix, 8, None, 0x22);
    let mut prompt_a = local_prefix.clone();
    prompt_a.extend((0..(10 * PAGE_TOKENS) as u32).map(|i| 900_000 + i));
    let mut input_a = make_text_input(prompt_a.clone(), None);
    input_a.budget = 16;

    // Precompute `local_chain` as `dp-ep-prep` does off-rank.
    let boot = r1.prefix_boot.as_ref().expect("boot").clone();
    let render = prefix_render(input_a.reasoning_expected, &r1.render);
    let local_domain = boot
        .key_with_salt(Vec::new(), render, input_a.cache_salt)
        .domain_digest();
    let precomputed_local = Arc::new(BlockChain::new(PAGE_TOKENS, local_domain, &prompt_a));
    let (conn, _client) = crate::serve::tests::pair();
    let prepared = Box::new(crate::serve::admit::PreparedBatchJoin {
        conn,
        lane: crate::serve::BatchLane {
            input: input_a,
            session: None,
            req: Arc::new(serde_json::json!({})),
            reply: crate::serve::LaneReply::Chat,
            stamp: crate::serve::RequestStamp { fixed: None },
            precomputed_local_chain: Some(precomputed_local),
            precomputed_dm_chain: None,
        },
        internal_self_test_lane: false,
        enqueued_at: None,
    });

    // 1. Peer max snapshot (256) < local_hit (512) + min_gain (1024): must
    //    fast-exit recording NoCandidate, return `Some(cached_lookup)`, and
    //    `admit_prepared_dp_ep_join_with_lookup` must reuse that lookup so
    //    `session_index_builds` increments ONLY ONCE across both steps.
    let builds_before = r1.metrics.session_index_builds;
    let (hydrated, cached_lookup) = r1.try_hydrate_wide_peer_prefix_for_lane(&prepared.lane, &[]);
    assert!(!hydrated);
    assert!(cached_lookup.is_some());
    assert_eq!(r1.metrics.session_index_builds, builds_before + 1);
    let stats = dm.wide_peer_hydration_stats();
    assert_eq!(stats.attempts, 1);
    assert_eq!(
        stats.declines_by_reason[WidePeerHydrationDeclineReason::NoCandidate as usize],
        1
    );
    let mut lives = Vec::new();
    let admitted = r1
        .admit_prepared_dp_ep_join_with_lookup(prepared, 0, &mut lives, true, false, cached_lookup)
        .expect("admit with reused lookup");
    let lane = match admitted {
        crate::serve::admit::PreparedBatchAdmission::Lane(lane) => lane,
        _ => panic!("expected admitted lane"),
    };
    assert_eq!(lane.resume.prefix_len, local_prefix.len());
    assert_eq!(
        r1.metrics.session_index_builds,
        builds_before + 1,
        "reusing CachedResidentLookup must avoid a duplicate resident_prefix_lookup"
    );

    // 2. When a peer DOES hold a deeper checkpoint of a different session,
    //    `acquire_wide_peer_hydration_lazy` must NOT invoke `build_dst_cached`
    //    on the `no_candidate` Radix Trie miss, and MUST invoke it exactly once
    //    on a real match.
    let deep_other: Vec<u32> = (0..(12 * PAGE_TOKENS) as u32)
        .map(|i| 300_000 + i)
        .collect();
    let _ =
        park_checkpoint_with_vram_pattern(&mut r0, &table, &backend, &deep_other, 9, None, 0x33);
    assert_eq!(dm.max_wide_peer_snapshot_tokens(1), 12 * PAGE_TOKENS);

    let dm_domain = CacheSalt::dual_mode_domain(None);
    let miss_chain = BlockChain::new(PAGE_TOKENS, dm_domain, &prompt_a);
    let miss_builds = AtomicUsize::new(0);
    let miss_cell = OnceCell::new();
    let miss = dm
        .acquire_wide_peer_hydration_lazy(
            1,
            0,
            miss_chain.hashes(),
            prompt_a.len(),
            Some(&prompt_a),
            0,
            &miss_cell,
            || {
                miss_builds.fetch_add(1, Ordering::Relaxed);
                BTreeSet::new()
            },
            POOL_PAGES,
            dm.transfer_geometry(PAGE_TOKENS),
            WidePeerHydrationPolicy::default(),
            true,
        )
        .expect("lazy miss");
    assert!(miss.is_none());
    assert_eq!(
        miss_builds.load(Ordering::Relaxed),
        0,
        "no_candidate miss must never allocate dst_cached_blocks"
    );

    let mut hit_prompt = deep_other.clone();
    hit_prompt.extend((0..PAGE_TOKENS as u32).map(|i| 950_000 + i));
    let hit_chain = BlockChain::new(PAGE_TOKENS, dm_domain, &hit_prompt);
    let hit_builds = AtomicUsize::new(0);
    let hit_cell = OnceCell::new();
    let hit = dm
        .acquire_wide_peer_hydration_lazy(
            1,
            0,
            hit_chain.hashes(),
            hit_prompt.len(),
            Some(&hit_prompt),
            0,
            &hit_cell,
            || {
                hit_builds.fetch_add(1, Ordering::Relaxed);
                BTreeSet::new()
            },
            POOL_PAGES,
            dm.transfer_geometry(PAGE_TOKENS),
            WidePeerHydrationPolicy::default(),
            true,
        )
        .expect("lazy hit");
    assert!(hit.is_some());
    assert_eq!(
        hit_builds.load(Ordering::Relaxed),
        1,
        "matched peer candidate must construct dst_cached_blocks exactly once"
    );
}

#[test]
fn wide_peer_hydration_reuses_cached_resident_lookup_on_speculative_only_mtp_boot() {
    use crate::session_cache::BlockChain;

    let (world, table, backend) = make_mock_world(4);
    let dm = world.dual_mode_arc().expect("dual mode");
    let mut r0 = make_wide_serving(0, &world, true);
    let mut r1 = make_wide_serving(1, &world, true);
    // Match DSV41 speculative-only MTP production boots where
    // `requires_spec_checkpoint` returns `true` for every cohort.
    r1.dense_decode = false;
    r1.mtp_catalog = Some(
        crate::serve::sim4::SimWideSpec::rehearsal()
            .catalogue
            .with_sampler(crate::mtp_serve::SpecSampler::GatheredLogits),
    );
    assert!(r1.speculative_only());
    assert!(r1.requires_spec_checkpoint(1, false, false));

    let short_peer: Vec<u32> = (0..(2 * PAGE_TOKENS) as u32).map(|i| 10_000 + i).collect();
    let _ =
        park_checkpoint_with_vram_pattern(&mut r0, &table, &backend, &short_peer, 8, None, 0x11);
    assert_eq!(dm.max_wide_peer_snapshot_tokens(1), 2 * PAGE_TOKENS);

    let local_prefix: Vec<u32> = (0..(4 * PAGE_TOKENS) as u32).map(|i| 20_000 + i).collect();
    let _ =
        park_checkpoint_with_vram_pattern(&mut r1, &table, &backend, &local_prefix, 8, None, 0x22);
    let mut prompt_a = local_prefix.clone();
    prompt_a.extend((0..(10 * PAGE_TOKENS) as u32).map(|i| 900_000 + i));
    let mut input_a = make_text_input(prompt_a.clone(), None);
    input_a.budget = 16;

    let boot = r1.prefix_boot.as_ref().expect("boot").clone();
    let render = prefix_render(input_a.reasoning_expected, &r1.render);
    let local_domain = boot
        .key_with_salt(Vec::new(), render, input_a.cache_salt)
        .domain_digest();
    let precomputed_local = Arc::new(BlockChain::new(PAGE_TOKENS, local_domain, &prompt_a));
    let (conn, _client) = crate::serve::tests::pair();
    let prepared = Box::new(crate::serve::admit::PreparedBatchJoin {
        conn,
        lane: crate::serve::BatchLane {
            input: input_a,
            session: None,
            req: Arc::new(serde_json::json!({})),
            reply: crate::serve::LaneReply::Chat,
            stamp: crate::serve::RequestStamp { fixed: None },
            precomputed_local_chain: Some(precomputed_local),
            precomputed_dm_chain: None,
        },
        internal_self_test_lane: false,
        enqueued_at: None,
    });

    let builds_before = r1.metrics.session_index_builds;
    let (hydrated, cached_lookup) = r1.try_hydrate_wide_peer_prefix_for_lane(&prepared.lane, &[]);
    assert!(!hydrated);
    let cached_lookup = cached_lookup.expect("cached resident lookup");
    assert!(
        cached_lookup.dense_reader,
        "CachedResidentLookup must capture requires_spec_checkpoint=true on speculative-only MTP boots"
    );
    assert_eq!(r1.metrics.session_index_builds, builds_before + 1);

    let mut lives = Vec::new();
    let admitted = r1
        .admit_prepared_dp_ep_join_with_lookup(
            prepared,
            0,
            &mut lives,
            true,
            false,
            Some(cached_lookup),
        )
        .expect("admit with reused lookup");
    let lane = match admitted {
        crate::serve::admit::PreparedBatchAdmission::Lane(lane) => lane,
        _ => panic!("expected admitted lane"),
    };
    assert_eq!(lane.resume.prefix_len, local_prefix.len());
    assert_eq!(
        r1.metrics.session_index_builds,
        builds_before + 1,
        "speculative-only MTP admission must reuse CachedResidentLookup with zero duplicate resident_prefix_lookup"
    );
}

#[test]
fn virtual_wide_hydration_drains_pending_async_reply_holding_shared_scratch() {
    let (world, table, backend) = make_mock_world(4);
    let mut r1 = make_wide_serving(1, &world, true);
    r1.mtp_catalog = Some(crate::serve::sim4::SimWideSpec::rehearsal().catalogue);
    let (_ovf_base, transfer) = attach_backed_overflow(
        &mut r1,
        &table,
        &backend,
        4,
        2,
        true,
        DEV_OVF_BASE_RANK1,
        HOST_OVF_BASE_RANK1,
    );
    assert!(r1.overflow_virtual_destinations_enabled());
    let transfer_row = transfer.expect("carved transfer row");

    // Take `shared_scratch` and park it inside an in-flight `PendingAsyncReplyBurst`
    // so `tier.scratch_available()` is temporarily false.
    let held_scratch = r1
        .overflow
        .as_mut()
        .expect("overflow")
        .take_scratch()
        .expect("scratch row");
    assert!(!r1.overflow.as_ref().unwrap().scratch_available());

    let ctrl = crate::serve::reply_continue::AsyncReplyTestControl::new_deferred();
    r1.wave_ahead
        .reply_burst_mut()
        .set_async_reply_test(Arc::clone(&ctrl));
    let (conn, _client) = crate::serve::tests::pair();
    let finished = crate::serve::tests::test_live(conn);
    let ev = ctrl.record_event();
    r1.wave_ahead.reply_burst_mut().mark_unsynced();
    let pending = crate::serve::reply_continue::PendingAsyncReplyBurst::for_test_lane(finished, ev);
    r1.wave_ahead
        .reply_burst_mut()
        .install_pending_async(Box::new(pending));

    // When the pending async reply burst does NOT hold `shared_scratch`,
    // virtual destination reservation must not pay an extra blocking drain.
    assert!(
        r1.try_reserve_virtual_wide_hydration_dst(SNAP_ROWS, &[], None)
            .is_none(),
        "scratch held elsewhere must fail closed without draining unrelated async reply"
    );
    assert!(
        r1.has_pending_async_reply_snapshots(),
        "unrelated async reply burst without shared_scratch must remain in flight"
    );

    // Attach `held_scratch` to the pending async reply burst: now virtual
    // destination reservation must drain it, reclaim `shared_scratch`, and
    // return `Some(VirtualViaTransfer)` instead of declining cold with `None`.
    let mut pending = r1
        .wave_ahead
        .reply_burst_mut()
        .take_pending_async()
        .expect("pending async burst");
    pending.set_shared_scratch_for_test(held_scratch);
    r1.wave_ahead
        .reply_burst_mut()
        .install_pending_async(pending);

    let reserved = r1.try_reserve_virtual_wide_hydration_dst(SNAP_ROWS, &[], None);
    assert!(
        !r1.has_pending_async_reply_snapshots(),
        "virtual hydration must drain pending async reply holding shared_scratch"
    );
    assert!(
        matches!(
            reserved,
            Some(WideHydrationDstTarget::VirtualViaTransfer {
                transfer_row: tr,
                ..
            }) if tr == transfer_row
        ),
        "expected VirtualViaTransfer using transfer_row={transfer_row}, got {reserved:?}"
    );
}
