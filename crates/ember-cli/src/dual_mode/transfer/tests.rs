use std::collections::BTreeSet;

use super::test_vram::MockVramPeerBackend;
use super::*;
use crate::dual_mode::{
    plan_checkpoint_hydration, plan_wide_to_narrow, ParkedCheckpoint, WideLaneSnapshot,
};

fn synthetic_memory(world: usize, pages: u64, slots: usize) -> PeerMemoryTable {
    // 8 MLA planes (4 latent + 4 index), scaled down 16x for fast CPU VRAM simulation
    // while keeping exact 8-plane heterogeneity (latent != index widths).
    let plane_widths = [1024u64, 256, 1024, 256, 1024, 256, 1024, 256];
    let mut ranks = Vec::with_capacity(world);
    for r in 0..world {
        let rank_base = ((r as u64) + 1) << 36;
        let mut kv_planes = Vec::with_capacity(plane_widths.len());
        for (p_idx, &w) in plane_widths.iter().enumerate() {
            kv_planes.push(KvPlane {
                va: rank_base + ((p_idx as u64) + 1) * 0x0100_0000,
                page_bytes: w,
                pages,
                ..Default::default()
            });
        }
        ranks.push(PeerRankMemory {
            rank: r,
            context: 0xC000 + r as u64,
            kv_planes,
            state_pool: PeerRowPool {
                base_va: rank_base + 0x2000_0000,
                row_stride: 4096,
                rows: slots + 1,
            },
            state_block_rows: 1,
            histogram_pool: Some(PeerRowPool {
                base_va: rank_base + 0x3000_0000,
                row_stride: 1024,
                rows: slots,
            }),
        });
    }
    PeerMemoryTable::new(ranks).unwrap()
}

fn digest(seed: u8) -> BlockDigest {
    let mut out = [0u8; 16];
    out[0] = seed;
    out[15] = seed.wrapping_mul(17).wrapping_add(3);
    out
}

fn pattern(tag: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| tag.wrapping_mul(31).wrapping_add((i & 0xff) as u8))
        .collect()
}

#[test]
fn contiguous_page_runs_coalesce_to_one_dma_op_per_plane() {
    let memory = synthetic_memory(4, 256, 16);
    // 64 contiguous pages on rank 0 -> rank 1 should coalesce into 8 ops (1 per MLA plane),
    // NOT 64 * 8 = 512 ops!
    let copies: Vec<ResolvedPageCopy> = (0..64u32)
        .map(|i| ResolvedPageCopy {
            lane_id: 1,
            src_rank: 0,
            dst_rank: 1,
            block_index: i as usize,
            src_page_id: 10 + i,
            dst_page_id: 40 + i,
        })
        .collect();
    let ops = coalesce_peer_page_copies(&copies, &memory).unwrap();
    assert_eq!(ops.len(), 8, "64 contiguous pages across 8 planes -> 8 ops");
    let total_bytes: usize = ops.iter().map(|o| o.bytes).sum();
    assert_eq!(total_bytes, 64 * memory.total_page_bytes());
}

#[test]
fn peer_memory_table_rejects_mismatched_plane_or_state_geometry() {
    let mut ranks: Vec<PeerRankMemory> = (0..2)
        .map(|r| PeerRankMemory {
            rank: r,
            context: 0x100 + r as u64,
            kv_planes: vec![KvPlane {
                va: 0x1000_0000 * (r as u64 + 1),
                page_bytes: 1024,
                pages: 64,
                ..Default::default()
            }],
            state_pool: PeerRowPool {
                base_va: 0x2000_0000 * (r as u64 + 1),
                row_stride: 4096,
                rows: 16,
            },
            state_block_rows: 1,
            histogram_pool: None,
        })
        .collect();
    ranks[1].kv_planes[0].page_bytes = 2048;
    assert!(PeerMemoryTable::new(ranks).is_err());
}

#[test]
fn wide_to_narrow_transfer_is_bit_exact_across_4_gpus_and_abort_leaks_zero_pages() {
    let memory = synthetic_memory(4, 256, 16);
    let backend = MockVramPeerBackend::from_memory(&memory);
    let geom = memory.transfer_geometry(128);

    // Shared 2-block prefix resident in SessionCache on all 4 ranks at different physical page IDs.
    let shared = [digest(1), digest(2)];
    let mut peer_cached_pages: Vec<BTreeMap<BlockDigest, u32>> = vec![BTreeMap::new(); 4];
    let mut peer_cached_sets: Vec<BTreeSet<BlockDigest>> = vec![BTreeSet::new(); 4];
    for r in 0..4usize {
        for (b_idx, &blk) in shared.iter().enumerate() {
            let phys = 200 + (r as u32) * 10 + b_idx as u32;
            peer_cached_pages[r].insert(blk, phys);
            peer_cached_sets[r].insert(blk);
            for plane in 0..memory.plane_count() {
                let (va, ctx, len) = memory.kv_run_va(r, plane, phys, 1).unwrap();
                backend.write_bytes(ctx, va, &pattern(10 + b_idx as u8 + plane as u8, len));
            }
        }
    }

    // 4 live lanes across 4 DP ranks — ALL colliding on owner_slot == 0!
    // Lane 1 has penalties active; Lane 2 is exact page multiple (no tail page).
    let mut lanes = Vec::new();
    for (r, cached_r) in peer_cached_pages.iter().enumerate() {
        let mut digests = shared.to_vec();
        digests.push(digest(40 + r as u8));
        digests.push(digest(50 + r as u8));
        let consumed: usize = 4 * 128 + if r == 2 { 0 } else { 31 };
        let total_pages = consumed.div_ceil(128);
        let page_ids: Vec<u32> = (0..total_pages)
            .map(|b| {
                if b < 2 {
                    cached_r[&shared[b]]
                } else {
                    10 + (r as u32) * 20 + (b as u32)
                }
            })
            .collect();
        // Populate unique suffix pages + tail page + continuation row + histogram on owner rank.
        for (b, &pid) in page_ids.iter().enumerate().skip(2) {
            for plane in 0..memory.plane_count() {
                let (va, ctx, len) = memory.kv_run_va(r, plane, pid, 1).unwrap();
                backend.write_bytes(
                    ctx,
                    va,
                    &pattern(100 + (r as u8) * 13 + (b as u8) + (plane as u8), len),
                );
            }
        }
        // Populate sentinel row 0 with a guard byte and live state_pool[1 + slot] with lane bytes.
        let (z_va, z_ctx, z_len) = memory.state_row_va(r, 0).unwrap();
        backend.write_bytes(z_ctx, z_va, &vec![0x55u8; z_len]);
        let (s_va, s_ctx, s_len) = memory.live_state_row_va(r, 0).unwrap();
        backend.write_bytes(s_ctx, s_va, &pattern(200 + r as u8, s_len));
        if r == 1 {
            let (h_va, h_ctx, h_len) = memory.histogram_row_va(r, 0).unwrap().unwrap();
            backend.write_bytes(h_ctx, h_va, &pattern(230 + r as u8, h_len));
        }
        lanes.push(WideLaneSnapshot {
            lane_id: 500 + r as u64,
            owner_rank: r,
            owner_slot: 0,
            consumed_tokens: consumed,
            pending_token: Some(7_000 + r as u32),
            penalties_active: r == 1,
            block_digests: digests,
            page_ids,
        });
    }

    let plan = plan_wide_to_narrow(&lanes, 4, &peer_cached_sets, &[100; 4], 16, geom).unwrap();

    struct CountingResources<'a> {
        cached: &'a [BTreeMap<BlockDigest, u32>],
        next_page: [u32; 4],
        active_pins: usize,
        allocated_count: usize,
    }
    impl PeerMirrorResources for CountingResources<'_> {
        fn pin_cached_block(&mut self, rank: usize, digest: BlockDigest) -> Result<u32> {
            self.active_pins += 1;
            Ok(self.cached[rank][&digest])
        }
        fn unpin_cached_block(&mut self, _rank: usize, _digest: BlockDigest, _phys: u32) {
            self.active_pins -= 1;
        }
        fn alloc_page(&mut self, rank: usize) -> Result<u32> {
            let p = self.next_page[rank];
            self.next_page[rank] += 1;
            self.allocated_count += 1;
            Ok(p)
        }
        fn free_page(&mut self, _rank: usize, _phys: u32) {
            self.allocated_count -= 1;
        }
    }

    // First test clean Phase-1 abort: zero leaked pages, all pins released!
    let mut res = CountingResources {
        cached: &peer_cached_pages,
        next_page: [100; 4],
        active_pins: 0,
        allocated_count: 0,
    };
    let handle = begin_phase1_mirror(
        &plan,
        &memory,
        &[1, 2, 3, 4],
        &[11, 12, 13, 14],
        &backend,
        &mut res,
    )
    .unwrap();
    assert_eq!(res.active_pins, plan.phase1_cached_page_binds.len());
    assert_eq!(res.allocated_count, plan.phase1_page_copies.len());
    let abort = abort_phase1_mirror(handle, &[1, 2, 3, 4], &backend, &mut res).unwrap();
    assert_eq!(abort.unpinned_blocks, plan.phase1_cached_page_binds.len());
    assert_eq!(abort.freed_pages, plan.phase1_page_copies.len());
    assert_eq!(res.active_pins, 0, "abort must release every pinned block");
    assert_eq!(
        res.allocated_count, 0,
        "abort must free every allocated page"
    );

    // Now execute full Phase 1 -> Phase 2a -> barrier -> Phase 2b commit!
    let mut commit_res = CountingResources {
        cached: &peer_cached_pages,
        next_page: [100; 4],
        active_pins: 0,
        allocated_count: 0,
    };
    let handle = begin_phase1_mirror(
        &plan,
        &memory,
        &[1, 2, 3, 4],
        &[11, 12, 13, 14],
        &backend,
        &mut commit_res,
    )
    .unwrap();
    let mut barrier_hit = false;
    let committed = commit_phase2_mirror(
        handle,
        &plan,
        &memory,
        128,
        &[21, 22, 23, 24],
        &[11, 12, 13, 14],
        &backend,
        &mut commit_res,
        || {
            barrier_hit = true;
            Ok(())
        },
    )
    .unwrap();
    assert!(barrier_hit);
    assert_eq!(committed.sampler_restores.len(), 16);

    // Verify BIT-FOR-BIT VRAM equality across all 4 GPUs: every KV plane of every logical
    // block, every live continuation state row (state_pool[1 + slot]), and lane 1's penalty
    // histogram match the owner, while sentinel row state_pool[0] remains untouched!
    for r in 0..4usize {
        let (z_va, z_ctx, z_len) = memory.state_row_va(r, 0).unwrap();
        assert_eq!(
            backend.read_bytes(z_ctx, z_va, z_len),
            vec![0x55u8; z_len],
            "state_pool[0] sentinel row on rank {r} must never be overwritten"
        );
    }
    for cursor in &committed.cursors {
        let lane = lanes.iter().find(|l| l.lane_id == cursor.lane_id).unwrap();
        let (owner_s_va, owner_s_ctx, s_len) = memory
            .live_state_row_va(lane.owner_rank, cursor.narrow_slot)
            .unwrap();
        let owner_state = backend.read_bytes(owner_s_ctx, owner_s_va, s_len);
        assert_eq!(owner_state, pattern(200 + lane.owner_rank as u8, s_len));

        for rank in 0..4usize {
            if rank == lane.owner_rank {
                continue;
            }
            let peer_pages = &committed.peer_page_tables[&(rank, cursor.narrow_slot)];
            assert_eq!(peer_pages.len(), lane.page_ids.len());
            for (blk, (&owner_pid, &peer_pid)) in
                lane.page_ids.iter().zip(peer_pages.iter()).enumerate()
            {
                for plane in 0..memory.plane_count() {
                    let (o_va, o_ctx, len) = memory
                        .kv_run_va(lane.owner_rank, plane, owner_pid, 1)
                        .unwrap();
                    let (p_va, p_ctx, _) = memory.kv_run_va(rank, plane, peer_pid, 1).unwrap();
                    assert_eq!(
                        backend.read_bytes(p_ctx, p_va, len),
                        backend.read_bytes(o_ctx, o_va, len),
                        "KV byte mismatch lane={} rank={rank} blk={blk} plane={plane}",
                        lane.lane_id
                    );
                }
            }
            let (p_s_va, p_s_ctx, _) = memory.live_state_row_va(rank, cursor.narrow_slot).unwrap();
            assert_eq!(
                backend.read_bytes(p_s_ctx, p_s_va, s_len),
                owner_state,
                "state row mismatch lane={} rank={rank}",
                lane.lane_id
            );
            if lane.penalties_active {
                let (o_h_va, o_h_ctx, h_len) = memory
                    .histogram_row_va(lane.owner_rank, cursor.narrow_slot)
                    .unwrap()
                    .unwrap();
                let (p_h_va, p_h_ctx, _) = memory
                    .histogram_row_va(rank, cursor.narrow_slot)
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    backend.read_bytes(p_h_ctx, p_h_va, h_len),
                    backend.read_bytes(o_h_ctx, o_h_va, h_len),
                    "histogram mismatch lane={} rank={rank}",
                    lane.lane_id
                );
            }
        }
    }
}

#[test]
fn checkpoint_hydration_copies_only_missing_pages_and_snapshot_row_bit_exact() {
    let memory = synthetic_memory(4, 256, 16);
    let backend = MockVramPeerBackend::from_memory(&memory);
    let geom = memory.transfer_geometry(128);

    let blocks: Vec<BlockDigest> = (1u8..=8).map(digest).collect();
    let mut peer_cached_pages: Vec<BTreeMap<BlockDigest, u32>> = vec![BTreeMap::new(); 4];
    let mut peer_cached_sets: Vec<BTreeSet<BlockDigest>> = vec![BTreeSet::new(); 4];
    // First 3 blocks already resident on all 4 ranks.
    for r in 0..4usize {
        for (i, &blk) in blocks[..3].iter().enumerate() {
            let pid = 20 + i as u32;
            peer_cached_pages[r].insert(blk, pid);
            peer_cached_sets[r].insert(blk);
            for plane in 0..memory.plane_count() {
                let (va, ctx, len) = memory.kv_run_va(r, plane, pid, 1).unwrap();
                backend.write_bytes(ctx, va, &pattern(30 + i as u8 + plane as u8, len));
            }
        }
    }
    // Rank 3 owns parked checkpoint with all 8 blocks + snapshot row 11.
    let owner_pages: Vec<u32> = (0..8).map(|i| 20 + i as u32).collect();
    for (i, &pid) in owner_pages.iter().enumerate().skip(3) {
        for plane in 0..memory.plane_count() {
            let (va, ctx, len) = memory.kv_run_va(3, plane, pid, 1).unwrap();
            backend.write_bytes(ctx, va, &pattern(80 + i as u8 + plane as u8, len));
        }
    }
    let (snap_va, snap_ctx, snap_len) = memory.state_row_va(3, 11).unwrap();
    let expected_snap = pattern(0xAB, snap_len);
    backend.write_bytes(snap_ctx, snap_va, &expected_snap);

    let cp = ParkedCheckpoint {
        checkpoint_id: 77,
        owner_rank: 3,
        parked_tokens: 8 * 128,
        block_digests: blocks.clone(),
        tail_tokens: Vec::new(),
        page_ids: owner_pages.clone(),
        has_snapshot_row: true,
    };
    let mut prompt = blocks.clone();
    prompt.push(digest(99));
    let plan = plan_checkpoint_hydration(
        &prompt,
        8 * 128 + 40,
        &[cp],
        4,
        &peer_cached_sets,
        &[200; 4],
        geom,
    )
    .unwrap()
    .unwrap();

    let mut next_page = [100u32; 4];
    let dst_snaps = BTreeMap::from([(0usize, 12usize), (1, 13), (2, 14)]);
    let hydrated = execute_checkpoint_hydration(
        &plan,
        Some(11),
        &dst_snaps,
        &memory,
        &[1, 2, 3, 4],
        &backend,
        |r, d| Ok(peer_cached_pages[r][&d]),
        |r| {
            let p = next_page[r];
            next_page[r] += 1;
            Ok(p)
        },
        |_rank, _digest, _phys_page_id| {},
        |_rank, _page_id| {},
    )
    .unwrap();

    // 5 missing contiguous blocks on 3 peers -> 3 * 8 = 24 coalesced KV ops + 3 snapshot ops = 27 ops!
    assert_eq!(hydrated.dma_ops, 27);
    for peer in 0..3usize {
        let pages = &hydrated.peer_page_tables[&peer];
        assert_eq!(pages.len(), 8);
        for (b, (&o_pid, &p_pid)) in owner_pages.iter().zip(pages.iter()).enumerate() {
            for plane in 0..memory.plane_count() {
                let (o_va, o_ctx, len) = memory.kv_run_va(3, plane, o_pid, 1).unwrap();
                let (p_va, p_ctx, _) = memory.kv_run_va(peer, plane, p_pid, 1).unwrap();
                assert_eq!(
                    backend.read_bytes(p_ctx, p_va, len),
                    backend.read_bytes(o_ctx, o_va, len),
                    "hydrated KV mismatch peer={peer} block={b} plane={plane}"
                );
            }
        }
        let dst_slot = hydrated.peer_snapshot_slots[&peer];
        let (p_s_va, p_s_ctx, _) = memory.state_row_va(peer, dst_slot).unwrap();
        assert_eq!(backend.read_bytes(p_s_ctx, p_s_va, snap_len), expected_snap);
    }
}

#[test]
fn commit_phase2_mirror_live_reconciles_finished_and_page_crossing_lanes_leak_free() {
    let memory = synthetic_memory(4, 256, 16);
    let backend = MockVramPeerBackend::from_memory(&memory);
    let geom = memory.transfer_geometry(128);
    let shared = digest(1);
    let mut peer_cached_pages: Vec<BTreeMap<BlockDigest, u32>> = vec![BTreeMap::new(); 4];
    let mut peer_cached_sets: Vec<BTreeSet<BlockDigest>> = vec![BTreeSet::new(); 4];
    for r in 0..4usize {
        let pid = 200 + r as u32;
        peer_cached_pages[r].insert(shared, pid);
        peer_cached_sets[r].insert(shared);
        for plane in 0..memory.plane_count() {
            let (va, ctx, len) = memory.kv_run_va(r, plane, pid, 1).unwrap();
            backend.write_bytes(ctx, va, &pattern(11 + plane as u8, len));
        }
    }

    // Two wide lanes at Phase-1 start:
    // - lane 10 on rank 0 (2 whole blocks + 120 tail tokens -> 3 pages)
    // - lane 20 on rank 1 (2 whole blocks + 10 tail tokens -> 3 pages; finishes during Phase 1!)
    let lane0_pages = vec![peer_cached_pages[0][&shared], 10, 11];
    let lane1_pages = vec![peer_cached_pages[1][&shared], 20, 21];
    for &(r, pid, tag) in &[(0usize, 10u32, 41u8), (0, 11, 42), (1, 20, 51), (1, 21, 52)] {
        for plane in 0..memory.plane_count() {
            let (va, ctx, len) = memory.kv_run_va(r, plane, pid, 1).unwrap();
            backend.write_bytes(ctx, va, &pattern(tag + plane as u8, len));
        }
    }
    let lanes = vec![
        WideLaneSnapshot {
            lane_id: 10,
            owner_rank: 0,
            owner_slot: 0,
            consumed_tokens: 2 * 128 + 120,
            pending_token: Some(900),
            penalties_active: false,
            block_digests: vec![shared, digest(10)],
            page_ids: lane0_pages.clone(),
        },
        WideLaneSnapshot {
            lane_id: 20,
            owner_rank: 1,
            owner_slot: 0,
            consumed_tokens: 2 * 128 + 10,
            pending_token: Some(901),
            penalties_active: false,
            block_digests: vec![shared, digest(20)],
            page_ids: lane1_pages,
        },
    ];
    let plan = plan_wide_to_narrow(&lanes, 4, &peer_cached_sets, &[100; 4], 16, geom).unwrap();

    struct TrackedRes<'a> {
        cached: &'a [BTreeMap<BlockDigest, u32>],
        next_page: [u32; 4],
        pins: usize,
        allocs: usize,
    }
    impl PeerMirrorResources for TrackedRes<'_> {
        fn pin_cached_block(&mut self, rank: usize, digest: BlockDigest) -> Result<u32> {
            self.pins += 1;
            Ok(self.cached[rank][&digest])
        }
        fn unpin_cached_block(&mut self, _rank: usize, _digest: BlockDigest, _phys: u32) {
            self.pins -= 1;
        }
        fn alloc_page(&mut self, rank: usize) -> Result<u32> {
            let p = self.next_page[rank];
            self.next_page[rank] += 1;
            self.allocs += 1;
            Ok(p)
        }
        fn free_page(&mut self, _rank: usize, _phys: u32) {
            self.allocs -= 1;
        }
    }

    let mut res = TrackedRes {
        cached: &peer_cached_pages,
        next_page: [100; 4],
        pins: 0,
        allocs: 0,
    };
    let handle = begin_phase1_mirror(
        &plan,
        &memory,
        &[1, 2, 3, 4],
        &[11, 12, 13, 14],
        &backend,
        &mut res,
    )
    .unwrap();
    // Both lanes pinned 1 cached block * 3 peers = 6 pins, and copied 1 unique whole block * 3 peers = 6 allocs.
    assert_eq!(res.pins, 6);
    assert_eq!(res.allocs, 6);

    // During overlapped Phase 1:
    // - lane 20 finished and left!
    // - lane 10 generated 20 more tokens -> crossed into block 3 (consumed = 2*128 + 140 = 396 -> 4 pages)!
    let mut live_lane0_pages = lane0_pages;
    live_lane0_pages.push(12); // newly allocated block 3 on rank 0
    for plane in 0..memory.plane_count() {
        let (va, ctx, len) = memory.kv_run_va(0, plane, 12, 1).unwrap();
        backend.write_bytes(ctx, va, &pattern(77 + plane as u8, len));
    }
    let (s_va, s_ctx, s_len) = memory.live_state_row_va(0, 0).unwrap();
    let fresh_state = pattern(0xE1, s_len);
    backend.write_bytes(s_ctx, s_va, &fresh_state);

    let live_at_commit = vec![LiveCommitLane {
        lane_id: 10,
        owner_rank: 0,
        owner_slot: 0,
        consumed_tokens: 396,
        pending_token: Some(999),
        penalties_active: false,
        block_digests: std::sync::Arc::from([]),
        page_ids: live_lane0_pages.clone(),
    }];

    let committed = commit_phase2_mirror_live(
        handle,
        &plan,
        &live_at_commit,
        &memory,
        128,
        &[21, 22, 23, 24],
        &[11, 12, 13, 14],
        &backend,
        &mut res,
        || Ok(()),
    )
    .unwrap();

    // Finished lane 20 released its 3 pins and 3 Phase-1 pages; surviving lane 10 holds:
    // 3 pins (block 0) + 3 Phase-1 allocs (block 1) + 6 Phase-2b delta/tail allocs (blocks 2 & 3) = 9 allocs!
    assert_eq!(res.pins, 3);
    assert_eq!(res.allocs, 9);
    assert_eq!(committed.cursors.len(), 1);
    assert_eq!(committed.cursors[0].consumed_tokens, 396);
    assert_eq!(committed.cursors[0].pending_token, Some(999));
    for peer in 1..4usize {
        let pages = &committed.peer_page_tables[&(peer, committed.cursors[0].narrow_slot)];
        assert_eq!(pages.len(), 4);
        for (blk, (&o_pid, &p_pid)) in live_lane0_pages.iter().zip(pages.iter()).enumerate() {
            for plane in 0..memory.plane_count() {
                let (o_va, o_ctx, len) = memory.kv_run_va(0, plane, o_pid, 1).unwrap();
                let (p_va, p_ctx, _) = memory.kv_run_va(peer, plane, p_pid, 1).unwrap();
                assert_eq!(
                    backend.read_bytes(p_ctx, p_va, len),
                    backend.read_bytes(o_ctx, o_va, len),
                    "reconciled KV mismatch peer={peer} blk={blk} plane={plane}"
                );
            }
        }
        let (p_s_va, p_s_ctx, _) = memory
            .live_state_row_va(peer, committed.cursors[0].narrow_slot)
            .unwrap();
        assert_eq!(backend.read_bytes(p_s_ctx, p_s_va, s_len), fresh_state);
    }
}

#[test]
fn coalesce_local_page_copies_merges_contiguous_runs_and_skips_self_copies() {
    let memory = synthetic_memory(4, 256, 32);
    // Simulate `shared_head` (139 contiguous whole blocks) with a 1-block gap
    // and self-copies mixed in.
    let mut pairs: Vec<(u32, u32)> = (0..139u32).map(|i| (10 + i, 50 + i)).collect();
    pairs.push((7, 7)); // self-copy must be elided
    pairs.push((200, 220));
    pairs.push((201, 221));

    let ops = coalesce_local_page_copies(&pairs, 1, &memory).expect("coalesce local copies");
    let planes = memory.plane_count();
    // 2 contiguous runs (`139` blocks + `2` blocks) * 8 planes = 16 ops (vs 1,128 uncoalesced).
    assert_eq!(ops.len(), 2 * planes);
    let run0_bytes: usize = ops[..planes].iter().map(|o| o.bytes).sum();
    let run1_bytes: usize = ops[planes..].iter().map(|o| o.bytes).sum();
    assert_eq!(run0_bytes, 139 * memory.total_page_bytes());
    assert_eq!(run1_bytes, 2 * memory.total_page_bytes());
    // Verify exact VA endpoints for plane 0 of run 0.
    let (exp_src_va, _, exp_len) = memory.kv_run_va(1, 0, 10, 139).unwrap();
    let (exp_dst_va, _, _) = memory.kv_run_va(1, 0, 50, 139).unwrap();
    assert_eq!(ops[0].src_va, exp_src_va);
    assert_eq!(ops[0].dst_va, exp_dst_va);
    assert_eq!(ops[0].bytes, exp_len);

    // Pure self-copies produce zero ops.
    assert!(coalesce_local_page_copies(&[(4, 4), (9, 9)], 0, &memory)
        .unwrap()
        .is_empty());
}

/// Verbatim pre-optimization reference oracle for `coalesce_peer_page_copies`.
fn legacy_coalesce_peer_page_copies(
    copies: &[ResolvedPageCopy],
    memory: &PeerMemoryTable,
) -> Result<Vec<PeerCopyOp>> {
    if copies.is_empty() {
        return Ok(Vec::new());
    }
    let mut sorted = copies.to_vec();
    sorted.sort_by_key(|c| (c.src_rank, c.dst_rank, c.src_page_id, c.dst_page_id));
    let mut runs: Vec<(usize, usize, u32, u32, usize)> = Vec::new();
    for item in sorted {
        ensure!(
            item.src_rank != item.dst_rank,
            "peer page copy must span distinct ranks (got rank {})",
            item.src_rank
        );
        match runs.last_mut() {
            Some(last)
                if last.0 == item.src_rank
                    && last.1 == item.dst_rank
                    && u32::try_from(last.4)
                        .ok()
                        .and_then(|n| last.2.checked_add(n))
                        == Some(item.src_page_id)
                    && u32::try_from(last.4)
                        .ok()
                        .and_then(|n| last.3.checked_add(n))
                        == Some(item.dst_page_id) =>
            {
                last.4 += 1;
            }
            _ => runs.push((
                item.src_rank,
                item.dst_rank,
                item.src_page_id,
                item.dst_page_id,
                1,
            )),
        }
    }
    let planes = memory.plane_count();
    let mut ops = Vec::with_capacity(runs.len().saturating_mul(planes));
    for (src_rank, dst_rank, src_first, dst_first, run_pages) in runs {
        for plane_idx in 0..planes {
            let (src_va, src_ctx, src_bytes) =
                memory.kv_run_va(src_rank, plane_idx, src_first, run_pages)?;
            let (dst_va, dst_ctx, dst_bytes) =
                memory.kv_run_va(dst_rank, plane_idx, dst_first, run_pages)?;
            ops.push(PeerCopyOp {
                src_rank,
                dst_rank,
                dst_va,
                dst_ctx,
                src_va,
                src_ctx,
                bytes: dst_bytes,
            });
            debug_assert_eq!(src_bytes, dst_bytes);
        }
    }
    Ok(ops)
}

/// Verbatim pre-optimization reference oracle for `coalesce_local_page_copies`.
fn legacy_coalesce_local_page_copies(
    pairs: &[(u32, u32)],
    rank: usize,
    memory: &PeerMemoryTable,
) -> Result<Vec<LocalCopyOp>> {
    let mut sorted: Vec<(u32, u32)> = pairs
        .iter()
        .copied()
        .filter(|&(src, dst)| src != dst)
        .collect();
    if sorted.is_empty() {
        return Ok(Vec::new());
    }
    sorted.sort_unstable();
    let mut runs: Vec<(u32, u32, usize)> = Vec::new();
    for (src, dst) in sorted {
        match runs.last_mut() {
            Some(last)
                if u32::try_from(last.2)
                    .ok()
                    .and_then(|n| last.0.checked_add(n))
                    == Some(src)
                    && u32::try_from(last.2)
                        .ok()
                        .and_then(|n| last.1.checked_add(n))
                        == Some(dst) =>
            {
                last.2 += 1;
            }
            _ => runs.push((src, dst, 1)),
        }
    }
    let planes = memory.plane_count();
    let mut ops = Vec::with_capacity(runs.len().saturating_mul(planes));
    for (src_first, dst_first, run_pages) in runs {
        for plane_idx in 0..planes {
            let (src_va, _, src_bytes) = memory.kv_run_va(rank, plane_idx, src_first, run_pages)?;
            let (dst_va, _, dst_bytes) = memory.kv_run_va(rank, plane_idx, dst_first, run_pages)?;
            debug_assert_eq!(src_bytes, dst_bytes);
            ops.push(LocalCopyOp {
                dst_va,
                src_va,
                bytes: dst_bytes,
            });
        }
    }
    Ok(ops)
}

/// Verbatim pre-optimization reference oracle for `commit_phase2_mirror_live`
/// (`BTreeMap`/`BTreeSet`/`Vec<Option<u32>>`).
#[allow(clippy::too_many_arguments)]
fn legacy_commit_phase2_mirror_live<B, R, BarrierFn>(
    handle: Phase1MirrorHandle,
    plan: &WideToNarrowPlan,
    live_lanes: &[LiveCommitLane],
    memory: &PeerMemoryTable,
    page_tokens: usize,
    compute_streams: &[u64],
    phase1_events: &[u64],
    backend: &B,
    resources: &mut R,
    mut on_phase2a_barrier: BarrierFn,
) -> Result<CommittedNarrowBindings>
where
    B: PeerCopyBackend,
    R: PeerMirrorResources,
    BarrierFn: FnMut() -> Result<()>,
{
    let w = memory.world_size();
    let release_all = |h: Phase1MirrorHandle, res: &mut R| {
        for pinned in h.pinned_blocks {
            res.unpin_cached_block(pinned.dst_rank, pinned.block_digest, pinned.phys_page_id);
        }
        for copied in h.allocated_phase1 {
            res.free_page(copied.dst_rank, copied.dst_page_id);
        }
    };
    if page_tokens == 0 || compute_streams.len() != w || phase1_events.len() != w {
        release_all(handle, resources);
        bail!(
            "invalid Phase-2 live commit geometry (page_tokens={page_tokens}, streams={}, events={}, world={w})",
            compute_streams.len(),
            phase1_events.len()
        );
    }
    for (rank, (&stream, &event)) in compute_streams.iter().zip(phase1_events.iter()).enumerate() {
        backend.stream_wait_event(rank, stream, event)?;
        backend.stream_sync(rank, stream)?;
    }
    let plan_cursors: BTreeMap<u64, NarrowLaneCursor> = plan
        .cursors
        .iter()
        .copied()
        .map(|c| (c.lane_id, c))
        .collect();
    let mut live_by_id: BTreeMap<u64, &LiveCommitLane> = BTreeMap::new();
    for lane in live_lanes {
        if live_by_id.insert(lane.lane_id, lane).is_some() {
            release_all(handle, resources);
            bail!("duplicate live lane_id {} at Phase-2 commit", lane.lane_id);
        }
        let Some(cursor) = plan_cursors.get(&lane.lane_id) else {
            release_all(handle, resources);
            bail!(
                "lane {} arrived during Phase-1 mirror; aborting Phase-2 commit cleanly",
                lane.lane_id
            );
        };
        let needed_pages = lane.consumed_tokens.div_ceil(page_tokens);
        if lane.owner_rank != cursor.owner_rank
            || lane.consumed_tokens < cursor.consumed_tokens
            || lane.page_ids.len() < needed_pages
        {
            release_all(handle, resources);
            bail!(
                "inconsistent live lane {} state at Phase-2 commit (owner {}, consumed {} vs {}, pages {} < {})",
                lane.lane_id,
                lane.owner_rank,
                lane.consumed_tokens,
                cursor.consumed_tokens,
                lane.page_ids.len(),
                needed_pages
            );
        }
    }
    let mut surviving_pinned = Vec::with_capacity(handle.pinned_blocks.len());
    for pinned in handle.pinned_blocks {
        if live_by_id.contains_key(&pinned.lane_id) {
            surviving_pinned.push(pinned);
        } else {
            resources.unpin_cached_block(pinned.dst_rank, pinned.block_digest, pinned.phys_page_id);
        }
    }
    let mut surviving_phase1 = Vec::with_capacity(handle.allocated_phase1.len());
    for copied in handle.allocated_phase1 {
        if live_by_id.contains_key(&copied.lane_id) {
            surviving_phase1.push(copied);
        } else {
            resources.free_page(copied.dst_rank, copied.dst_page_id);
        }
    }
    let mut phase2a_ops = 0usize;
    for mv in &plan.local_slot_moves {
        let Some(live) = live_by_id.get(&mv.lane_id) else {
            continue;
        };
        let (src_va, _, row_bytes) = memory.live_state_row_va(mv.rank, mv.from_slot)?;
        let (dst_va, _, _) = memory.live_state_row_va(mv.rank, mv.to_slot)?;
        ensure!(
            mv.state_bytes == row_bytes,
            "Phase-2a state move bytes {} disagree with mapped live state_pool block {row_bytes}",
            mv.state_bytes
        );
        backend.copy_dtod_async(mv.rank, compute_streams[mv.rank], dst_va, src_va, row_bytes)?;
        phase2a_ops += 1;
        if live.penalties_active {
            if let Some((h_src, _, h_bytes)) = memory.histogram_row_va(mv.rank, mv.from_slot)? {
                let (h_dst, _, _) = memory
                    .histogram_row_va(mv.rank, mv.to_slot)?
                    .expect("same rank histogram_pool present");
                backend.copy_dtod_async(
                    mv.rank,
                    compute_streams[mv.rank],
                    h_dst,
                    h_src,
                    h_bytes,
                )?;
                phase2a_ops += 1;
            }
        }
    }
    for (rank, &stream) in compute_streams.iter().enumerate() {
        backend.stream_sync(rank, stream)?;
    }
    on_phase2a_barrier()?;
    let mut bound_blocks: std::collections::BTreeSet<(usize, u64, usize)> =
        std::collections::BTreeSet::new();
    for p in &surviving_pinned {
        bound_blocks.insert((p.dst_rank, p.lane_id, p.block_index));
    }
    for c in &surviving_phase1 {
        bound_blocks.insert((c.dst_rank, c.lane_id, c.block_index));
    }
    let mut allocated_delta: Vec<ResolvedPageCopy> = Vec::new();
    for (&lane_id, &live) in &live_by_id {
        let total_pages = live.consumed_tokens.div_ceil(page_tokens);
        for dst_rank in 0..w {
            if dst_rank == live.owner_rank {
                continue;
            }
            for block_index in 0..total_pages {
                if bound_blocks.contains(&(dst_rank, lane_id, block_index)) {
                    continue;
                }
                let dst_page_id = match resources.alloc_page(dst_rank) {
                    Ok(pid) => pid,
                    Err(err) => {
                        for c in allocated_delta {
                            resources.free_page(c.dst_rank, c.dst_page_id);
                        }
                        for p in surviving_pinned {
                            resources.unpin_cached_block(
                                p.dst_rank,
                                p.block_digest,
                                p.phys_page_id,
                            );
                        }
                        for c in surviving_phase1 {
                            resources.free_page(c.dst_rank, c.dst_page_id);
                        }
                        return Err(err).with_context(|| {
                            format!(
                                "allocating Phase-2b delta/tail page on rank {dst_rank} for lane {lane_id}"
                            )
                        });
                    }
                };
                allocated_delta.push(ResolvedPageCopy {
                    lane_id,
                    src_rank: live.owner_rank,
                    dst_rank,
                    block_index,
                    src_page_id: live.page_ids[block_index],
                    dst_page_id,
                });
            }
        }
    }
    let delta_ops = legacy_coalesce_peer_page_copies(&allocated_delta, memory)?;
    let mut phase2b_ops = 0usize;
    let mut phase2b_bytes = 0u64;
    for op in &delta_ops {
        backend.copy_peer_async(
            op.dst_rank,
            compute_streams[op.dst_rank],
            op.dst_va,
            op.dst_ctx,
            op.src_va,
            op.src_ctx,
            op.bytes,
        )?;
        phase2b_ops += 1;
        phase2b_bytes = phase2b_bytes.saturating_add(op.bytes as u64);
    }
    for copy in &plan.phase2_state_copies {
        let Some(live) = live_by_id.get(&copy.lane_id) else {
            continue;
        };
        let (src_va, src_ctx, row_bytes) =
            memory.live_state_row_va(copy.src_rank, copy.src_slot)?;
        let (dst_va, dst_ctx, _) = memory.live_state_row_va(copy.dst_rank, copy.dst_slot)?;
        ensure!(
            copy.state_bytes == row_bytes,
            "Phase-2b state copy bytes {} disagree with mapped live state_pool block {row_bytes}",
            copy.state_bytes
        );
        backend.copy_peer_async(
            copy.dst_rank,
            compute_streams[copy.dst_rank],
            dst_va,
            dst_ctx,
            src_va,
            src_ctx,
            row_bytes,
        )?;
        phase2b_ops += 1;
        phase2b_bytes = phase2b_bytes.saturating_add(row_bytes as u64);
        if live.penalties_active {
            if let Some((h_src, h_src_ctx, h_bytes)) =
                memory.histogram_row_va(copy.src_rank, copy.src_slot)?
            {
                let (h_dst, h_dst_ctx, _) = memory
                    .histogram_row_va(copy.dst_rank, copy.dst_slot)?
                    .expect("validated cross-rank histogram_pool present");
                backend.copy_peer_async(
                    copy.dst_rank,
                    compute_streams[copy.dst_rank],
                    h_dst,
                    h_dst_ctx,
                    h_src,
                    h_src_ctx,
                    h_bytes,
                )?;
                phase2b_ops += 1;
                phase2b_bytes = phase2b_bytes.saturating_add(h_bytes as u64);
            }
        }
    }
    for (rank, &stream) in compute_streams.iter().enumerate() {
        backend.stream_sync(rank, stream)?;
    }
    let mut updated_cursors: Vec<NarrowLaneCursor> = Vec::with_capacity(live_by_id.len());
    let mut updated_by_lane: BTreeMap<u64, NarrowLaneCursor> = BTreeMap::new();
    let mut staged: BTreeMap<(usize, usize), Vec<Option<u32>>> = BTreeMap::new();
    for cursor in &plan.cursors {
        let Some(live) = live_by_id.get(&cursor.lane_id) else {
            continue;
        };
        let updated = NarrowLaneCursor {
            lane_id: cursor.lane_id,
            owner_rank: cursor.owner_rank,
            narrow_slot: cursor.narrow_slot,
            consumed_tokens: live.consumed_tokens,
            pending_token: live.pending_token,
        };
        let total_pages = live.consumed_tokens.div_ceil(page_tokens);
        for dst_rank in 0..w {
            if dst_rank == cursor.owner_rank {
                continue;
            }
            staged.insert((dst_rank, cursor.narrow_slot), vec![None; total_pages]);
        }
        updated_by_lane.insert(updated.lane_id, updated);
        updated_cursors.push(updated);
    }
    let mut insert_block =
        |dst_rank: usize, lane_id: u64, block_index: usize, page_id: u32| -> Result<()> {
            let cursor = updated_by_lane
                .get(&lane_id)
                .with_context(|| format!("unknown lane_id {lane_id} in live Phase-2 commit"))?;
            let table = staged
                .get_mut(&(dst_rank, cursor.narrow_slot))
                .with_context(|| {
                    format!(
                        "unexpected binding for rank {dst_rank} narrow_slot {}",
                        cursor.narrow_slot
                    )
                })?;
            let table_len = table.len();
            let slot = table.get_mut(block_index).with_context(|| {
                format!(
                    "block_index {block_index} out of range (len={table_len}) for lane {lane_id}"
                )
            })?;
            ensure!(
                slot.is_none(),
                "duplicate block_index {block_index} binding on rank {dst_rank} narrow_slot {}",
                cursor.narrow_slot
            );
            *slot = Some(page_id);
            Ok(())
        };
    for pinned in &surviving_pinned {
        insert_block(
            pinned.dst_rank,
            pinned.lane_id,
            pinned.block_index,
            pinned.phys_page_id,
        )?;
    }
    for copied in surviving_phase1.iter().chain(allocated_delta.iter()) {
        insert_block(
            copied.dst_rank,
            copied.lane_id,
            copied.block_index,
            copied.dst_page_id,
        )?;
    }
    let mut peer_page_tables = BTreeMap::new();
    for (key, entries) in staged {
        let mut resolved = Vec::with_capacity(entries.len());
        for (idx, maybe_page) in entries.into_iter().enumerate() {
            let Some(page_id) = maybe_page else {
                bail!(
                    "incomplete live page table for rank {} narrow_slot {}: missing block {idx}",
                    key.0,
                    key.1
                );
            };
            resolved.push(page_id);
        }
        peer_page_tables.insert(key, resolved);
    }
    let updated_restores: Vec<SamplerRestoreSlot> = plan
        .phase2_sampler_restores
        .iter()
        .filter_map(|sr| {
            let live = live_by_id.get(&sr.lane_id)?;
            Some(SamplerRestoreSlot {
                rank: sr.rank,
                lane_id: sr.lane_id,
                narrow_slot: sr.narrow_slot,
                consumed_tokens: live.consumed_tokens,
                relocated_owner: sr.relocated_owner,
            })
        })
        .collect();
    Ok(CommittedNarrowBindings {
        cursors: updated_cursors,
        peer_page_tables,
        sampler_restores: updated_restores,
        phase1_ops: handle.phase1_ops,
        phase1_bytes: handle.phase1_bytes,
        phase2a_ops,
        phase2b_ops,
        phase2b_bytes,
    })
}

/// Verbatim pre-optimization reference oracle for `execute_checkpoint_hydration`.
fn legacy_execute_checkpoint_hydration<B, PinFn, AllocFn>(
    plan: &CheckpointHydrationPlan,
    src_snapshot_slot: Option<usize>,
    dst_snapshot_slots: &BTreeMap<usize, usize>,
    memory: &PeerMemoryTable,
    streams: &[u64],
    backend: &B,
    mut pin_cached_block: PinFn,
    mut alloc_page: AllocFn,
) -> Result<HydratedCheckpointBindings>
where
    B: PeerCopyBackend,
    PinFn: FnMut(usize, BlockDigest) -> Result<u32>,
    AllocFn: FnMut(usize) -> Result<u32>,
{
    let w = memory.world_size();
    ensure!(
        streams.len() == w,
        "streams length ({}) must match world_size ({w})",
        streams.len()
    );
    let mut staged: BTreeMap<usize, Vec<Option<u32>>> = BTreeMap::new();
    for dst_rank in 0..w {
        if dst_rank != plan.source_rank {
            staged.insert(dst_rank, vec![None; plan.hit_blocks]);
        }
    }
    for bind in &plan.cached_page_binds {
        let phys_page_id = pin_cached_block(bind.dst_rank, bind.block_digest)?;
        let table = staged
            .get_mut(&bind.dst_rank)
            .with_context(|| format!("unexpected hydration bind for rank {}", bind.dst_rank))?;
        let slot = table
            .get_mut(bind.block_index)
            .with_context(|| format!("block_index {} out of range", bind.block_index))?;
        ensure!(
            slot.is_none(),
            "duplicate hydration bind at block {}",
            bind.block_index
        );
        *slot = Some(phys_page_id);
    }
    let mut resolved_copies = Vec::with_capacity(plan.page_copies.len());
    for copy in &plan.page_copies {
        let dst_page_id = alloc_page(copy.dst_rank)?;
        let table = staged
            .get_mut(&copy.dst_rank)
            .with_context(|| format!("unexpected hydration copy for rank {}", copy.dst_rank))?;
        let slot = table
            .get_mut(copy.block_index)
            .with_context(|| format!("block_index {} out of range", copy.block_index))?;
        ensure!(
            slot.is_none(),
            "duplicate hydration copy at block {}",
            copy.block_index
        );
        *slot = Some(dst_page_id);
        resolved_copies.push(ResolvedPageCopy {
            lane_id: copy.lane_id,
            src_rank: copy.src_rank,
            dst_rank: copy.dst_rank,
            block_index: copy.block_index,
            src_page_id: copy.src_page_id,
            dst_page_id,
        });
    }
    let page_ops = legacy_coalesce_peer_page_copies(&resolved_copies, memory)?;
    let mut dma_ops = 0usize;
    let mut dma_bytes = 0u64;
    for op in &page_ops {
        backend.copy_peer_async(
            op.dst_rank,
            streams[op.dst_rank],
            op.dst_va,
            op.dst_ctx,
            op.src_va,
            op.src_ctx,
            op.bytes,
        )?;
        dma_ops += 1;
        dma_bytes = dma_bytes.saturating_add(op.bytes as u64);
    }
    let mut peer_snapshot_slots = BTreeMap::new();
    if plan.snapshot_copies > 0 {
        let src_slot = src_snapshot_slot
            .context("CheckpointHydrationPlan requests snapshot copy without src_snapshot_slot")?;
        let (src_va, src_ctx, row_bytes) = memory.state_row_va(plan.source_rank, src_slot)?;
        for (dst_rank, &stream) in streams.iter().enumerate() {
            if dst_rank == plan.source_rank {
                continue;
            }
            let &dst_slot = dst_snapshot_slots.get(&dst_rank).with_context(|| {
                format!("missing destination snapshot slot for peer rank {dst_rank}")
            })?;
            let (dst_va, dst_ctx, _) = memory.state_row_va(dst_rank, dst_slot)?;
            backend.copy_peer_async(
                dst_rank, stream, dst_va, dst_ctx, src_va, src_ctx, row_bytes,
            )?;
            dma_ops += 1;
            dma_bytes = dma_bytes.saturating_add(row_bytes as u64);
            peer_snapshot_slots.insert(dst_rank, dst_slot);
        }
    }
    for (rank, &stream) in streams.iter().enumerate() {
        if rank != plan.source_rank {
            backend.stream_sync(rank, stream)?;
        }
    }
    let mut peer_page_tables = BTreeMap::new();
    for (rank, entries) in staged {
        let mut pages = Vec::with_capacity(entries.len());
        for (idx, maybe_page) in entries.into_iter().enumerate() {
            let Some(page_id) = maybe_page else {
                bail!("incomplete hydrated page table for rank {rank}: missing block {idx}");
            };
            pages.push(page_id);
        }
        peer_page_tables.insert(rank, pages);
    }
    Ok(HydratedCheckpointBindings {
        checkpoint_id: plan.checkpoint_id,
        source_rank: plan.source_rank,
        hit_blocks: plan.hit_blocks,
        hit_tokens: plan.hit_tokens,
        peer_page_tables,
        peer_snapshot_slots,
        dma_ops,
        dma_bytes,
    })
}

struct NoopPeerBackend;

impl PeerCopyBackend for NoopPeerBackend {
    fn copy_peer_async(
        &self,
        _dst_rank: usize,
        _stream: u64,
        _dst_va: u64,
        _dst_ctx: u64,
        _src_va: u64,
        _src_ctx: u64,
        _bytes: usize,
    ) -> Result<()> {
        Ok(())
    }
    fn copy_dtod_async(
        &self,
        _rank: usize,
        _stream: u64,
        _dst_va: u64,
        _src_va: u64,
        _bytes: usize,
    ) -> Result<()> {
        Ok(())
    }
    fn copy_htod_async(
        &self,
        _dst_rank: usize,
        _stream: u64,
        _dst_va: u64,
        _dst_ctx: u64,
        _src_host_va: u64,
        _bytes: usize,
    ) -> Result<()> {
        Ok(())
    }
    fn event_record(&self, _rank: usize, _event: u64, _stream: u64) -> Result<()> {
        Ok(())
    }
    fn stream_wait_event(&self, _rank: usize, _stream: u64, _event: u64) -> Result<()> {
        Ok(())
    }
    fn stream_sync(&self, _rank: usize, _stream: u64) -> Result<()> {
        Ok(())
    }
}

struct FastBumpResources {
    next_page: [u32; 4],
    active_pins: usize,
    active_allocs: usize,
}

impl PeerMirrorResources for FastBumpResources {
    fn pin_cached_block(&mut self, _dst_rank: usize, digest: BlockDigest) -> Result<u32> {
        self.active_pins += 1;
        Ok(u32::from_le_bytes([digest[0], digest[1], digest[2], digest[3]]) % 4096)
    }
    fn unpin_cached_block(&mut self, _dst_rank: usize, _digest: BlockDigest, _page_id: u32) {
        self.active_pins = self.active_pins.saturating_sub(1);
    }
    fn alloc_page(&mut self, dst_rank: usize) -> Result<u32> {
        let p = self.next_page[dst_rank];
        self.next_page[dst_rank] += 1;
        self.active_allocs += 1;
        Ok(p)
    }
    fn free_page(&mut self, _dst_rank: usize, _page_id: u32) {
        self.active_allocs = self.active_allocs.saturating_sub(1);
    }
}

fn build_large_live_mirror_fixture(
    num_lanes: usize,
    blocks_per_lane: usize,
    surviving_lanes: usize,
) -> (
    PeerMemoryTable,
    WideToNarrowPlan,
    Phase1MirrorHandle,
    Vec<LiveCommitLane>,
) {
    let total_pages_per_rank = 16_384usize;
    let memory = synthetic_memory(4, total_pages_per_rank as u64, num_lanes + 8);
    let geom = memory.transfer_geometry(128);

    let shared_prefix = blocks_per_lane / 3;
    let mut peer_cached_sets: Vec<BTreeSet<BlockDigest>> = vec![BTreeSet::new(); 4];
    let mut shared_digests = Vec::with_capacity(shared_prefix);
    for b in 0..shared_prefix {
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&(b as u64 + 1).to_le_bytes());
        let d: BlockDigest = bytes;
        shared_digests.push(d);
        for set in &mut peer_cached_sets {
            set.insert(d);
        }
    }

    let mut wide_lanes = Vec::with_capacity(num_lanes);
    for i in 0..num_lanes {
        let owner_rank = i % 4;
        let owner_slot = i / 4;
        let lane_id = 1_000 + ((num_lanes - 1 - i) * 7) as u64; // deliberately unsorted lane_ids
        let mut digests = Vec::with_capacity(blocks_per_lane);
        digests.extend_from_slice(&shared_digests);
        for b in shared_prefix..blocks_per_lane {
            let mut bytes = [0u8; 16];
            bytes[..8].copy_from_slice(&lane_id.to_le_bytes());
            bytes[8..16].copy_from_slice(&(b as u64).to_le_bytes());
            digests.push(bytes);
        }
        let base_page = (owner_slot * (blocks_per_lane + 4)) as u32;
        let page_ids: Vec<u32> = (0..blocks_per_lane + 1)
            .map(|b| base_page + b as u32)
            .collect();
        wide_lanes.push(WideLaneSnapshot {
            lane_id,
            owner_rank,
            owner_slot,
            consumed_tokens: blocks_per_lane * 128 + 32,
            pending_token: Some(100 + i as u32),
            penalties_active: i % 5 == 0,
            block_digests: digests,
            page_ids,
        });
    }
    let plan = plan_wide_to_narrow(
        &wide_lanes,
        4,
        &peer_cached_sets,
        &[total_pages_per_rank; 4],
        num_lanes + 4,
        geom,
    )
    .unwrap();
    let mut res = FastBumpResources {
        next_page: [4096; 4],
        active_pins: 0,
        active_allocs: 0,
    };
    let handle = begin_phase1_mirror(
        &plan,
        &memory,
        &[1, 2, 3, 4],
        &[11, 12, 13, 14],
        &NoopPeerBackend,
        &mut res,
    )
    .unwrap();

    let mut live = Vec::with_capacity(surviving_lanes);
    for (i, wl) in wide_lanes.iter().take(surviving_lanes).enumerate() {
        let mut page_ids = wl.page_ids.clone();
        let extra_blocks = if i % 2 == 0 { 2 } else { 0 };
        for e in 0..extra_blocks {
            page_ids.push((12_000 + i * 4 + e) as u32);
        }
        live.push(LiveCommitLane {
            lane_id: wl.lane_id,
            owner_rank: wl.owner_rank,
            owner_slot: wl.owner_slot,
            consumed_tokens: wl.consumed_tokens + extra_blocks * 128 + 16,
            pending_token: Some(500 + i as u32),
            penalties_active: wl.penalties_active,
            block_digests: std::sync::Arc::from([]),
            page_ids,
        });
    }
    (memory, plan, handle, live)
}

#[test]
fn dense_transfer_staging_and_coalescing_match_legacy_oracles_across_regimes() {
    // 1. Coalescing parity across sorted, unsorted, duplicate, self-copy, and error cases.
    let mem = synthetic_memory(4, 2048, 16);
    let mut peer_sorted = Vec::new();
    for src in 0..4usize {
        for dst in 0..4usize {
            if src == dst {
                continue;
            }
            for blk in 0..40u32 {
                let gap = if blk >= 20 { 3 } else { 0 };
                peer_sorted.push(ResolvedPageCopy {
                    lane_id: 1,
                    src_rank: src,
                    dst_rank: dst,
                    block_index: blk as usize,
                    src_page_id: 10 + blk + gap,
                    dst_page_id: 100 + blk + gap,
                });
            }
        }
    }
    assert_eq!(
        coalesce_peer_page_copies(&peer_sorted, &mem).unwrap(),
        legacy_coalesce_peer_page_copies(&peer_sorted, &mem).unwrap()
    );
    let mut peer_shuffled = peer_sorted.clone();
    peer_shuffled.reverse();
    assert_eq!(
        coalesce_peer_page_copies(&peer_shuffled, &mem).unwrap(),
        legacy_coalesce_peer_page_copies(&peer_shuffled, &mem).unwrap()
    );
    // Same-rank error matches sorted-order rank even on unsorted input.
    let bad = vec![
        ResolvedPageCopy {
            lane_id: 1,
            src_rank: 3,
            dst_rank: 3,
            block_index: 0,
            src_page_id: 1,
            dst_page_id: 2,
        },
        ResolvedPageCopy {
            lane_id: 2,
            src_rank: 1,
            dst_rank: 1,
            block_index: 0,
            src_page_id: 1,
            dst_page_id: 2,
        },
    ];
    assert_eq!(
        coalesce_peer_page_copies(&bad, &mem)
            .unwrap_err()
            .to_string(),
        legacy_coalesce_peer_page_copies(&bad, &mem)
            .unwrap_err()
            .to_string()
    );

    let local_cases: &[&[(u32, u32)]] = &[
        &[],
        &[(5, 5), (9, 9)],
        &[(10, 20), (11, 21), (12, 22), (30, 40)],
        &[(10, 20), (7, 7), (11, 21), (15, 15), (30, 40)],
        &[(30, 40), (11, 21), (7, 7), (10, 20), (12, 22)],
    ];
    for pairs in local_cases {
        assert_eq!(
            coalesce_local_page_copies(pairs, 2, &mem).unwrap(),
            legacy_coalesce_local_page_copies(pairs, 2, &mem).unwrap()
        );
    }

    // 2. Live Phase-2 mirror parity across >64 blocks (multi-word bitset) with unsorted
    //    lane IDs, finished lanes, and page-crossing delta allocations.
    let (memory, plan, handle, live) = build_large_live_mirror_fixture(16, 130, 12);
    let handle_ref = Phase1MirrorHandle {
        pinned_blocks: handle.pinned_blocks.clone(),
        allocated_phase1: handle.allocated_phase1.clone(),
        mirror_streams: handle.mirror_streams.clone(),
        phase1_ops: handle.phase1_ops,
        phase1_bytes: handle.phase1_bytes,
    };
    let mut res_opt = FastBumpResources {
        next_page: [8000; 4],
        active_pins: handle.pinned_blocks.len(),
        active_allocs: handle.allocated_phase1.len(),
    };
    let mut res_ref = FastBumpResources {
        next_page: [8000; 4],
        active_pins: handle.pinned_blocks.len(),
        active_allocs: handle.allocated_phase1.len(),
    };
    let got = commit_phase2_mirror_live(
        handle,
        &plan,
        &live,
        &memory,
        128,
        &[21, 22, 23, 24],
        &[11, 12, 13, 14],
        &NoopPeerBackend,
        &mut res_opt,
        || Ok(()),
    )
    .unwrap();
    let exp = legacy_commit_phase2_mirror_live(
        handle_ref,
        &plan,
        &live,
        &memory,
        128,
        &[21, 22, 23, 24],
        &[11, 12, 13, 14],
        &NoopPeerBackend,
        &mut res_ref,
        || Ok(()),
    )
    .unwrap();
    assert_eq!(got, exp);
    assert_eq!(res_opt.active_pins, res_ref.active_pins);
    assert_eq!(res_opt.active_allocs, res_ref.active_allocs);

    // 3. Error parity on duplicate live lane, unknown lane, and missing block > 64.
    let mut dup_live = live.clone();
    dup_live.push(live[0].clone());
    let (_, plan_e, handle_e1, _) = build_large_live_mirror_fixture(4, 4, 2);
    let handle_e2 = Phase1MirrorHandle {
        pinned_blocks: handle_e1.pinned_blocks.clone(),
        allocated_phase1: handle_e1.allocated_phase1.clone(),
        mirror_streams: handle_e1.mirror_streams.clone(),
        phase1_ops: handle_e1.phase1_ops,
        phase1_bytes: handle_e1.phase1_bytes,
    };
    let mut r1 = FastBumpResources {
        next_page: [8000; 4],
        active_pins: handle_e1.pinned_blocks.len(),
        active_allocs: handle_e1.allocated_phase1.len(),
    };
    let mut r2 = FastBumpResources {
        next_page: [8000; 4],
        active_pins: handle_e2.pinned_blocks.len(),
        active_allocs: handle_e2.allocated_phase1.len(),
    };
    let mut bad_dup = vec![LiveCommitLane {
        lane_id: plan_e.cursors[0].lane_id,
        owner_rank: plan_e.cursors[0].owner_rank,
        owner_slot: 0,
        consumed_tokens: plan_e.cursors[0].consumed_tokens,
        pending_token: None,
        penalties_active: false,
        block_digests: std::sync::Arc::from([]),
        page_ids: vec![0; 6],
    }];
    bad_dup.push(bad_dup[0].clone());
    let e_opt = commit_phase2_mirror_live(
        handle_e1,
        &plan_e,
        &bad_dup,
        &memory,
        128,
        &[21, 22, 23, 24],
        &[11, 12, 13, 14],
        &NoopPeerBackend,
        &mut r1,
        || Ok(()),
    )
    .unwrap_err();
    let e_ref = legacy_commit_phase2_mirror_live(
        handle_e2,
        &plan_e,
        &bad_dup,
        &memory,
        128,
        &[21, 22, 23, 24],
        &[11, 12, 13, 14],
        &NoopPeerBackend,
        &mut r2,
        || Ok(()),
    )
    .unwrap_err();
    assert_eq!(e_opt.to_string(), e_ref.to_string());
    assert_eq!(r1.active_pins, 0);
    assert_eq!(r1.active_allocs, 0);

    // Multi-word PeerPageStage missing-block error pinpoints exact first unset bit > 64.
    let mut stage = PeerPageStage::new(140);
    for idx in 0..140usize {
        if idx != 97 {
            stage.insert(idx, idx as u32).unwrap();
        }
    }
    assert_eq!(stage.into_complete(), Err(97));

    // 4. Checkpoint hydration parity at 140 blocks (3 bitset words).
    let hyd_blocks = 140usize;
    let hyd_mem = synthetic_memory(4, 2048, 32);
    let hyd_geom = hyd_mem.transfer_geometry(128);
    let blocks: Vec<BlockDigest> = (0..hyd_blocks)
        .map(|b| {
            let mut bytes = [0u8; 16];
            bytes[..8].copy_from_slice(&(b as u64 + 1).to_le_bytes());
            bytes
        })
        .collect();
    let mut cached_sets: Vec<BTreeSet<BlockDigest>> = vec![BTreeSet::new(); 4];
    for set in &mut cached_sets {
        set.extend(&blocks[..40]);
    }
    let cp = ParkedCheckpoint {
        checkpoint_id: 901,
        owner_rank: 2,
        parked_tokens: hyd_blocks * 128,
        block_digests: blocks.clone(),
        tail_tokens: Vec::new(),
        page_ids: (0..hyd_blocks as u32).collect(),
        has_snapshot_row: true,
    };
    let hyd_plan = plan_checkpoint_hydration(
        &blocks,
        hyd_blocks * 128 + 16,
        &[cp],
        4,
        &cached_sets,
        &[1024; 4],
        hyd_geom,
    )
    .unwrap()
    .unwrap();
    let dst_snaps = BTreeMap::from([(0usize, 5usize), (1, 6), (3, 7)]);
    let mut np_opt = [500u32; 4];
    let mut np_ref = [500u32; 4];
    let h_opt = execute_checkpoint_hydration(
        &hyd_plan,
        Some(4),
        &dst_snaps,
        &hyd_mem,
        &[1, 2, 3, 4],
        &NoopPeerBackend,
        |_r, d| Ok(u32::from_le_bytes([d[0], d[1], d[2], d[3]])),
        |r| {
            let p = np_opt[r];
            np_opt[r] += 1;
            Ok(p)
        },
        |_rank, _digest, _phys_page_id| {},
        |_rank, _page_id| {},
    )
    .unwrap();
    let h_ref = legacy_execute_checkpoint_hydration(
        &hyd_plan,
        Some(4),
        &dst_snaps,
        &hyd_mem,
        &[1, 2, 3, 4],
        &NoopPeerBackend,
        |_r, d| Ok(u32::from_le_bytes([d[0], d[1], d[2], d[3]])),
        |r| {
            let p = np_ref[r];
            np_ref[r] += 1;
            Ok(p)
        },
    )
    .unwrap();
    assert_eq!(h_opt, h_ref);
}

#[test]
fn coalesce_peer_page_copies_preserves_same_rank_precedence_over_va_range_error() {
    let (memory, _, _, _) = build_large_live_mirror_fixture(4, 4, 4);
    // Sorted input where an earlier key has an out-of-range page ID and a later key
    // is a same-rank copy: same-rank validation must precede `kv_run_va` just like legacy.
    let sorted_mixed = vec![
        ResolvedPageCopy {
            lane_id: 1,
            src_rank: 0,
            dst_rank: 1,
            block_index: 0,
            src_page_id: 999_999,
            dst_page_id: 0,
        },
        ResolvedPageCopy {
            lane_id: 2,
            src_rank: 2,
            dst_rank: 2,
            block_index: 0,
            src_page_id: 0,
            dst_page_id: 1,
        },
    ];
    let opt_sorted =
        coalesce_peer_page_copies(&sorted_mixed, &memory).expect_err("same-rank copy must fail");
    let ref_sorted = legacy_coalesce_peer_page_copies(&sorted_mixed, &memory)
        .expect_err("legacy oracle must fail");
    assert_eq!(opt_sorted.to_string(), ref_sorted.to_string());
    assert!(
        opt_sorted.to_string().contains("got rank 2"),
        "unexpected sorted error: {opt_sorted}"
    );

    // Unsorted input with two same-rank copies and an out-of-range copy: must report
    // the lowest same-rank `src_rank` (rank 1) matching legacy's sort-then-validate order.
    let unsorted_mixed = vec![
        ResolvedPageCopy {
            lane_id: 3,
            src_rank: 2,
            dst_rank: 2,
            block_index: 0,
            src_page_id: 0,
            dst_page_id: 1,
        },
        ResolvedPageCopy {
            lane_id: 1,
            src_rank: 0,
            dst_rank: 1,
            block_index: 0,
            src_page_id: 999_999,
            dst_page_id: 0,
        },
        ResolvedPageCopy {
            lane_id: 4,
            src_rank: 1,
            dst_rank: 1,
            block_index: 0,
            src_page_id: 0,
            dst_page_id: 2,
        },
    ];
    let opt_unsorted = coalesce_peer_page_copies(&unsorted_mixed, &memory)
        .expect_err("unsorted same-rank copy must fail");
    let ref_unsorted = legacy_coalesce_peer_page_copies(&unsorted_mixed, &memory)
        .expect_err("legacy oracle must fail");
    assert_eq!(opt_unsorted.to_string(), ref_unsorted.to_string());
    assert!(
        opt_unsorted.to_string().contains("got rank 1"),
        "unexpected unsorted error: {opt_unsorted}"
    );
}

#[test]
fn commit_phase2_mirror_live_error_paths_match_legacy_oracle_cleanup_and_messages() {
    #[derive(Default)]
    struct TrackingAllocResources {
        fail_on_alloc_idx: usize,
        alloc_calls: usize,
        next_page: [u32; 4],
        freed_pages: Vec<(usize, u32)>,
        unpinned_blocks: Vec<(usize, BlockDigest, u32)>,
        active_pins: usize,
        active_pages: usize,
    }

    impl PeerMirrorResources for TrackingAllocResources {
        fn pin_cached_block(&mut self, _dst_rank: usize, digest: BlockDigest) -> Result<u32> {
            self.active_pins += 1;
            Ok(u32::from_le_bytes([
                digest[0], digest[1], digest[2], digest[3],
            ]))
        }
        fn unpin_cached_block(&mut self, dst_rank: usize, digest: BlockDigest, page_id: u32) {
            self.active_pins -= 1;
            self.unpinned_blocks.push((dst_rank, digest, page_id));
        }
        fn alloc_page(&mut self, dst_rank: usize) -> Result<u32> {
            let idx = self.alloc_calls;
            self.alloc_calls += 1;
            if idx == self.fail_on_alloc_idx {
                anyhow::bail!("simulated peer KV pool OOM on rank {dst_rank}");
            }
            let p = self.next_page[dst_rank];
            self.next_page[dst_rank] += 1;
            self.active_pages += 1;
            Ok(p)
        }
        fn free_page(&mut self, dst_rank: usize, page_id: u32) {
            self.active_pages -= 1;
            self.freed_pages.push((dst_rank, page_id));
        }
    }

    let (memory, plan, template_handle, live) = build_large_live_mirror_fixture(8, 8, 6);
    let clone_handle = |h: &Phase1MirrorHandle| Phase1MirrorHandle {
        pinned_blocks: h.pinned_blocks.clone(),
        allocated_phase1: h.allocated_phase1.clone(),
        mirror_streams: h.mirror_streams.clone(),
        phase1_ops: h.phase1_ops,
        phase1_bytes: h.phase1_bytes,
    };
    let streams = [10u64, 20, 30, 40];
    let events = [100u64, 200, 300, 400];

    // 1. Phase-2b delta/tail allocation failure: error chain and full cleanup
    // (allocated_delta + surviving_pinned + surviving_phase1) must match verbatim.
    let initial_pins = template_handle.pinned_blocks.len();
    let initial_pages = template_handle.allocated_phase1.len();
    let mut res_opt = TrackingAllocResources {
        fail_on_alloc_idx: 3,
        next_page: [500; 4],
        active_pins: initial_pins,
        active_pages: initial_pages,
        ..Default::default()
    };
    let mut res_ref = TrackingAllocResources {
        fail_on_alloc_idx: 3,
        next_page: [500; 4],
        active_pins: initial_pins,
        active_pages: initial_pages,
        ..Default::default()
    };
    let err_opt = commit_phase2_mirror_live(
        clone_handle(&template_handle),
        &plan,
        &live,
        &memory,
        crate::dual_mode::DEFAULT_PAGE_TOKENS,
        &streams,
        &events,
        &NoopPeerBackend,
        &mut res_opt,
        || Ok(()),
    )
    .expect_err("production must fail on simulated delta OOM");
    let err_ref = legacy_commit_phase2_mirror_live(
        clone_handle(&template_handle),
        &plan,
        &live,
        &memory,
        crate::dual_mode::DEFAULT_PAGE_TOKENS,
        &streams,
        &events,
        &NoopPeerBackend,
        &mut res_ref,
        || Ok(()),
    )
    .expect_err("legacy oracle must fail on simulated delta OOM");
    assert_eq!(format!("{err_opt:#}"), format!("{err_ref:#}"));
    assert!(
        err_opt
            .to_string()
            .contains("allocating Phase-2b delta/tail page"),
        "unexpected OOM context: {err_opt:#}"
    );
    assert_eq!(res_opt.freed_pages, res_ref.freed_pages);
    assert_eq!(res_opt.unpinned_blocks, res_ref.unpinned_blocks);
    // Must have freed all 3 newly allocated delta pages plus all Phase-1 pages and unpinned all blocks.
    assert_eq!(
        res_opt.freed_pages.len(),
        3 + template_handle.allocated_phase1.len()
    );
    assert_eq!(
        res_opt.unpinned_blocks.len(),
        template_handle.pinned_blocks.len()
    );
    assert_eq!(res_opt.active_pins, 0);
    assert_eq!(res_opt.active_pages, 0);

    // 2. Phase-2b `state_bytes != row_bytes` mismatch must fail with identical error.
    let mut bad_plan = plan.clone();
    bad_plan.phase2_state_copies[0].state_bytes =
        bad_plan.phase2_state_copies[0].state_bytes.wrapping_add(64);
    let mut ok_res_opt = TrackingAllocResources {
        fail_on_alloc_idx: usize::MAX,
        next_page: [500; 4],
        active_pins: initial_pins,
        active_pages: initial_pages,
        ..Default::default()
    };
    let mut ok_res_ref = TrackingAllocResources {
        fail_on_alloc_idx: usize::MAX,
        next_page: [500; 4],
        active_pins: initial_pins,
        active_pages: initial_pages,
        ..Default::default()
    };
    let state_err_opt = commit_phase2_mirror_live(
        clone_handle(&template_handle),
        &bad_plan,
        &live,
        &memory,
        crate::dual_mode::DEFAULT_PAGE_TOKENS,
        &streams,
        &events,
        &NoopPeerBackend,
        &mut ok_res_opt,
        || Ok(()),
    )
    .expect_err("production must reject state_bytes mismatch");
    let state_err_ref = legacy_commit_phase2_mirror_live(
        clone_handle(&template_handle),
        &bad_plan,
        &live,
        &memory,
        crate::dual_mode::DEFAULT_PAGE_TOKENS,
        &streams,
        &events,
        &NoopPeerBackend,
        &mut ok_res_ref,
        || Ok(()),
    )
    .expect_err("legacy oracle must reject state_bytes mismatch");
    assert_eq!(format!("{state_err_opt:#}"), format!("{state_err_ref:#}"));
    assert!(
        state_err_opt
            .to_string()
            .contains("Phase-2b state copy bytes"),
        "unexpected state_bytes error: {state_err_opt:#}"
    );
    assert_eq!(
        ok_res_opt.active_pins, 0,
        "failed live commit must release all cached-block pins"
    );
    assert_eq!(
        ok_res_opt.active_pages, 0,
        "failed live commit must free Phase-1 and Phase-2b delta pages"
    );
}

#[test]
fn commit_phase2_mirror_error_paths_release_all_resources() {
    use std::cell::RefCell;
    use std::rc::Rc;

    struct TrackingResources {
        next_page: [u32; 4],
        active_pins: usize,
        active_pages: usize,
        log: Rc<RefCell<Vec<String>>>,
    }

    impl PeerMirrorResources for TrackingResources {
        fn pin_cached_block(&mut self, _rank: usize, _digest: BlockDigest) -> Result<u32> {
            self.active_pins += 1;
            Ok(70)
        }
        fn unpin_cached_block(&mut self, _rank: usize, _digest: BlockDigest, _phys: u32) {
            self.active_pins -= 1;
            self.log.borrow_mut().push("release:unpin".to_string());
        }
        fn alloc_page(&mut self, rank: usize) -> Result<u32> {
            let p = self.next_page[rank];
            self.next_page[rank] += 1;
            self.active_pages += 1;
            Ok(p)
        }
        fn free_page(&mut self, _rank: usize, _phys: u32) {
            self.active_pages -= 1;
            self.log.borrow_mut().push("release:free".to_string());
        }
    }

    struct TrackingBackend {
        fail_wait_rank: Option<usize>,
        log: Rc<RefCell<Vec<String>>>,
    }

    impl PeerCopyBackend for TrackingBackend {
        fn copy_peer_async(
            &self,
            _dst_rank: usize,
            _stream: u64,
            _dst_va: u64,
            _dst_ctx: u64,
            _src_va: u64,
            _src_ctx: u64,
            _bytes: usize,
        ) -> Result<()> {
            Ok(())
        }
        fn copy_dtod_async(
            &self,
            _rank: usize,
            _stream: u64,
            _dst_va: u64,
            _src_va: u64,
            _bytes: usize,
        ) -> Result<()> {
            Ok(())
        }
        fn copy_htod_async(
            &self,
            _dst_rank: usize,
            _stream: u64,
            _dst_va: u64,
            _dst_ctx: u64,
            _src_host_va: u64,
            _bytes: usize,
        ) -> Result<()> {
            Ok(())
        }
        fn stream_sync(&self, rank: usize, stream: u64) -> Result<()> {
            self.log.borrow_mut().push(format!("sync:{rank}:{stream}"));
            Ok(())
        }
        fn event_record(&self, _rank: usize, _event: u64, _stream: u64) -> Result<()> {
            Ok(())
        }
        fn stream_wait_event(&self, rank: usize, _stream: u64, _event: u64) -> Result<()> {
            if self.fail_wait_rank == Some(rank) {
                bail!("simulated Phase-1 event wait failure on rank {rank}");
            }
            Ok(())
        }
    }

    let memory = synthetic_memory(4, 256, 16);
    let geom = memory.transfer_geometry(128);
    let digests = vec![digest(1), digest(2)];
    let mut cached_sets: Vec<BTreeSet<BlockDigest>> = vec![BTreeSet::new(); 4];
    cached_sets[1].insert(digests[0]);
    let lanes = vec![WideLaneSnapshot {
        lane_id: 77,
        owner_rank: 0,
        owner_slot: 0,
        consumed_tokens: 2 * 128 + 17,
        pending_token: Some(9),
        penalties_active: false,
        block_digests: digests,
        page_ids: vec![11, 12, 13],
    }];
    let plan = plan_wide_to_narrow(&lanes, 4, &cached_sets, &[100; 4], 8, geom).unwrap();
    assert!(!plan.phase1_cached_page_binds.is_empty());
    assert!(!plan.phase2_tail_page_copies.is_empty());

    // 1. Phase-2b state mismatch after Phase-2b copies were enqueued: the
    // guard must drain both Phase-1 mirror and Phase-2 compute streams
    // before releasing pins/pages.
    let log = Rc::new(RefCell::new(Vec::new()));
    let backend = TrackingBackend {
        fail_wait_rank: None,
        log: Rc::clone(&log),
    };
    let mut resources = TrackingResources {
        next_page: [60; 4],
        active_pins: 0,
        active_pages: 0,
        log: Rc::clone(&log),
    };
    let handle = begin_phase1_mirror(
        &plan,
        &memory,
        &[1, 2, 3, 4],
        &[11, 12, 13, 14],
        &backend,
        &mut resources,
    )
    .unwrap();
    assert!(resources.active_pins > 0);
    assert!(resources.active_pages > 0);

    let mut bad_plan = plan.clone();
    bad_plan.phase2_state_copies[0].state_bytes += 64;
    let err = commit_phase2_mirror(
        handle,
        &bad_plan,
        &memory,
        128,
        &[21, 22, 23, 24],
        &[11, 12, 13, 14],
        &backend,
        &mut resources,
        || Ok(()),
    )
    .expect_err("state_bytes mismatch must fail");
    assert!(
        err.to_string().contains("Phase-2b state copy bytes"),
        "unexpected state_bytes error: {err:#}"
    );
    assert_eq!(
        resources.active_pins, 0,
        "failed Phase-2 commit must release all cached-block pins"
    );
    assert_eq!(
        resources.active_pages, 0,
        "failed Phase-2 commit must free Phase-1 and later-allocated pages"
    );
    {
        let log = log.borrow();
        let first_release = log
            .iter()
            .position(|entry| entry.starts_with("release:"))
            .unwrap_or_else(|| panic!("expected resource release in log: {log:?}"));
        let last_sync = log
            .iter()
            .rposition(|entry| entry.starts_with("sync:"))
            .unwrap_or_else(|| panic!("expected stream drain in log: {log:?}"));
        assert!(
            last_sync < first_release,
            "all streams must drain before any release: {log:?}"
        );
        assert!(
            log[..first_release].iter().any(|e| e == "sync:0:1"),
            "Phase-1 mirror stream 0 must be drained before release: {log:?}"
        );
    }

    // 2. Early Phase-1 event-wait failure: mirror streams must still be
    // drained before Phase-1 pins/pages are released.
    let log2 = Rc::new(RefCell::new(Vec::new()));
    let backend2 = TrackingBackend {
        fail_wait_rank: Some(1),
        log: Rc::clone(&log2),
    };
    let mut resources2 = TrackingResources {
        next_page: [60; 4],
        active_pins: 0,
        active_pages: 0,
        log: Rc::clone(&log2),
    };
    let handle2 = begin_phase1_mirror(
        &plan,
        &memory,
        &[1, 2, 3, 4],
        &[11, 12, 13, 14],
        &backend2,
        &mut resources2,
    )
    .unwrap();
    let err2 = commit_phase2_mirror(
        handle2,
        &plan,
        &memory,
        128,
        &[21, 22, 23, 24],
        &[11, 12, 13, 14],
        &backend2,
        &mut resources2,
        || Ok(()),
    )
    .expect_err("simulated event wait failure must fail");
    assert!(
        err2.to_string()
            .contains("simulated Phase-1 event wait failure"),
        "unexpected event wait error: {err2:#}"
    );
    assert_eq!(resources2.active_pins, 0);
    assert_eq!(resources2.active_pages, 0);
    {
        let log = log2.borrow();
        let first_release = log
            .iter()
            .position(|entry| entry.starts_with("release:"))
            .unwrap_or_else(|| panic!("expected resource release in log: {log:?}"));
        let last_sync = log
            .iter()
            .rposition(|entry| entry.starts_with("sync:"))
            .unwrap_or_else(|| panic!("expected stream drain in log: {log:?}"));
        assert!(
            last_sync < first_release,
            "all streams must drain before any release: {log:?}"
        );
        assert!(
            log[..first_release].iter().any(|e| e == "sync:0:1"),
            "failed Phase-1 event wait must still drain mirror stream 0: {log:?}"
        );
    }
}

#[test]
#[ignore = "CPU release A/B benchmark: dense bitset staging and zero-copy coalescing in dual_mode::transfer"]
fn bench_dual_mode_transfer_dense_staging_and_coalescing_ab() {
    use std::hint::black_box;
    use std::time::Instant;

    // 1. commit_phase2_mirror_live: 32 lanes * 128 blocks * 4 ranks (~12,288 peer block bindings)
    let (memory, plan, template_handle, live) = build_large_live_mirror_fixture(32, 128, 28);
    let clone_handle = |h: &Phase1MirrorHandle| Phase1MirrorHandle {
        pinned_blocks: h.pinned_blocks.clone(),
        allocated_phase1: h.allocated_phase1.clone(),
        mirror_streams: h.mirror_streams.clone(),
        phase1_ops: h.phase1_ops,
        phase1_bytes: h.phase1_bytes,
    };
    let iters = 150usize;
    let mut base_us = Vec::with_capacity(3);
    let mut opt_us = Vec::with_capacity(3);
    for _ in 0..3 {
        let mut acc = 0usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            let mut res = FastBumpResources {
                next_page: [8000; 4],
                active_pins: template_handle.pinned_blocks.len(),
                active_allocs: template_handle.allocated_phase1.len(),
            };
            let out = legacy_commit_phase2_mirror_live(
                clone_handle(&template_handle),
                black_box(&plan),
                black_box(&live),
                &memory,
                128,
                &[21, 22, 23, 24],
                &[11, 12, 13, 14],
                &NoopPeerBackend,
                &mut res,
                || Ok(()),
            )
            .unwrap();
            acc = acc.wrapping_add(out.peer_page_tables.len() + out.phase2b_ops);
        }
        black_box(acc);
        base_us.push(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);

        let mut acc = 0usize;
        let t1 = Instant::now();
        for _ in 0..iters {
            let mut res = FastBumpResources {
                next_page: [8000; 4],
                active_pins: template_handle.pinned_blocks.len(),
                active_allocs: template_handle.allocated_phase1.len(),
            };
            let out = commit_phase2_mirror_live(
                clone_handle(&template_handle),
                black_box(&plan),
                black_box(&live),
                &memory,
                128,
                &[21, 22, 23, 24],
                &[11, 12, 13, 14],
                &NoopPeerBackend,
                &mut res,
                || Ok(()),
            )
            .unwrap();
            acc = acc.wrapping_add(out.peer_page_tables.len() + out.phase2b_ops);
        }
        black_box(acc);
        opt_us.push(t1.elapsed().as_secs_f64() * 1e6 / iters as f64);
    }
    base_us.sort_by(f64::total_cmp);
    opt_us.sort_by(f64::total_cmp);
    eprintln!(
        "AB commit_phase2_mirror_live_32x128: base={:.3}us opt={:.3}us speedup={:.2}x (base_runs={base_us:.3?} opt_runs={opt_us:.3?})",
        base_us[1],
        opt_us[1],
        base_us[1] / opt_us[1]
    );

    // 2. execute_checkpoint_hydration at 256 blocks * 3 peers
    let hyd_blocks = 256usize;
    let hyd_mem = synthetic_memory(4, 4096, 32);
    let hyd_geom = hyd_mem.transfer_geometry(128);
    let blocks: Vec<BlockDigest> = (0..hyd_blocks)
        .map(|b| {
            let mut bytes = [0u8; 16];
            bytes[..8].copy_from_slice(&(b as u64 + 1).to_le_bytes());
            bytes
        })
        .collect();
    let mut cached_sets: Vec<BTreeSet<BlockDigest>> = vec![BTreeSet::new(); 4];
    for set in &mut cached_sets {
        set.extend(&blocks[..64]);
    }
    let cp = ParkedCheckpoint {
        checkpoint_id: 902,
        owner_rank: 0,
        parked_tokens: hyd_blocks * 128,
        block_digests: blocks.clone(),
        tail_tokens: Vec::new(),
        page_ids: (0..hyd_blocks as u32).collect(),
        has_snapshot_row: true,
    };
    let hyd_plan = plan_checkpoint_hydration(
        &blocks,
        hyd_blocks * 128 + 16,
        &[cp],
        4,
        &cached_sets,
        &[2048; 4],
        hyd_geom,
    )
    .unwrap()
    .unwrap();
    let dst_snaps = BTreeMap::from([(1usize, 5usize), (2, 6), (3, 7)]);
    let hyd_iters = 2_000usize;
    let mut base_us = Vec::with_capacity(3);
    let mut opt_us = Vec::with_capacity(3);
    for _ in 0..3 {
        let mut acc = 0usize;
        let t0 = Instant::now();
        for _ in 0..hyd_iters {
            let mut np = [500u32; 4];
            let out = legacy_execute_checkpoint_hydration(
                black_box(&hyd_plan),
                Some(4),
                &dst_snaps,
                &hyd_mem,
                &[1, 2, 3, 4],
                &NoopPeerBackend,
                |_r, d| Ok(u32::from_le_bytes([d[0], d[1], d[2], d[3]])),
                |r| {
                    let p = np[r];
                    np[r] += 1;
                    Ok(p)
                },
            )
            .unwrap();
            acc = acc.wrapping_add(out.dma_ops + out.peer_page_tables.len());
        }
        black_box(acc);
        base_us.push(t0.elapsed().as_secs_f64() * 1e6 / hyd_iters as f64);

        let mut acc = 0usize;
        let t1 = Instant::now();
        for _ in 0..hyd_iters {
            let mut np = [500u32; 4];
            let out = execute_checkpoint_hydration(
                black_box(&hyd_plan),
                Some(4),
                &dst_snaps,
                &hyd_mem,
                &[1, 2, 3, 4],
                &NoopPeerBackend,
                |_r, d| Ok(u32::from_le_bytes([d[0], d[1], d[2], d[3]])),
                |r| {
                    let p = np[r];
                    np[r] += 1;
                    Ok(p)
                },
                |_rank, _digest, _phys_page_id| {},
                |_rank, _page_id| {},
            )
            .unwrap();
            acc = acc.wrapping_add(out.dma_ops + out.peer_page_tables.len());
        }
        black_box(acc);
        opt_us.push(t1.elapsed().as_secs_f64() * 1e6 / hyd_iters as f64);
    }
    base_us.sort_by(f64::total_cmp);
    opt_us.sort_by(f64::total_cmp);
    eprintln!(
        "AB execute_checkpoint_hydration_256blks: base={:.3}us opt={:.3}us speedup={:.2}x (base_runs={base_us:.3?} opt_runs={opt_us:.3?})",
        base_us[1],
        opt_us[1],
        base_us[1] / opt_us[1]
    );

    // 3. coalesce_peer_page_copies (sorted & unsorted) at 2,048 copies + local 512 copies.
    let mut peer_sorted = Vec::with_capacity(2048);
    for dst in 1..4usize {
        for blk in 0..682u32 {
            let gap = (blk / 64) * 2;
            peer_sorted.push(ResolvedPageCopy {
                lane_id: 1,
                src_rank: 0,
                dst_rank: dst,
                block_index: blk as usize,
                src_page_id: blk + gap,
                dst_page_id: 100 + blk + gap,
            });
        }
    }
    let mut peer_unsorted = peer_sorted.clone();
    peer_unsorted.reverse();
    for &(label, slice) in &[
        ("coalesce_peer_sorted_2046", peer_sorted.as_slice()),
        ("coalesce_peer_unsorted_2046", peer_unsorted.as_slice()),
    ] {
        let c_iters = 2_000usize;
        let mut base_us = Vec::with_capacity(3);
        let mut opt_us = Vec::with_capacity(3);
        for _ in 0..3 {
            let mut acc = 0usize;
            let t0 = Instant::now();
            for _ in 0..c_iters {
                acc = acc.wrapping_add(
                    legacy_coalesce_peer_page_copies(black_box(slice), &hyd_mem)
                        .unwrap()
                        .len(),
                );
            }
            black_box(acc);
            base_us.push(t0.elapsed().as_secs_f64() * 1e6 / c_iters as f64);

            let mut acc = 0usize;
            let t1 = Instant::now();
            for _ in 0..c_iters {
                acc = acc.wrapping_add(
                    coalesce_peer_page_copies(black_box(slice), &hyd_mem)
                        .unwrap()
                        .len(),
                );
            }
            black_box(acc);
            opt_us.push(t1.elapsed().as_secs_f64() * 1e6 / c_iters as f64);
        }
        base_us.sort_by(f64::total_cmp);
        opt_us.sort_by(f64::total_cmp);
        eprintln!(
            "AB {label}: base={:.3}us opt={:.3}us speedup={:.2}x (base_runs={base_us:.3?} opt_runs={opt_us:.3?})",
            base_us[1],
            opt_us[1],
            base_us[1] / opt_us[1]
        );
    }

    let local_sorted: Vec<(u32, u32)> = (0..512u32)
        .map(|i| {
            if i % 64 == 63 {
                (i, i)
            } else {
                (i + (i / 64), 100 + i + (i / 64))
            }
        })
        .collect();
    let l_iters = 5_000usize;
    let mut base_us = Vec::with_capacity(3);
    let mut opt_us = Vec::with_capacity(3);
    for _ in 0..3 {
        let mut acc = 0usize;
        let t0 = Instant::now();
        for _ in 0..l_iters {
            acc = acc.wrapping_add(
                legacy_coalesce_local_page_copies(black_box(&local_sorted), 1, &hyd_mem)
                    .unwrap()
                    .len(),
            );
        }
        black_box(acc);
        base_us.push(t0.elapsed().as_secs_f64() * 1e6 / l_iters as f64);

        let mut acc = 0usize;
        let t1 = Instant::now();
        for _ in 0..l_iters {
            acc = acc.wrapping_add(
                coalesce_local_page_copies(black_box(&local_sorted), 1, &hyd_mem)
                    .unwrap()
                    .len(),
            );
        }
        black_box(acc);
        opt_us.push(t1.elapsed().as_secs_f64() * 1e6 / l_iters as f64);
    }
    base_us.sort_by(f64::total_cmp);
    opt_us.sort_by(f64::total_cmp);
    eprintln!(
        "AB coalesce_local_sorted_512: base={:.3}us opt={:.3}us speedup={:.2}x (base_runs={base_us:.3?} opt_runs={opt_us:.3?})",
        base_us[1],
        opt_us[1],
        base_us[1] / opt_us[1]
    );
}

mod wave2_tests;
