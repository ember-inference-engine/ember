use std::sync::Arc;

use super::super::graph_index::{DpEpGraphIndex, GraphTableStamp};
use super::super::*;
use crate::dual_mode::live::{
    dual_mode_lane_id, DualModeLaneReport, DualModeRankReport, DualModeStepDecision,
    NarrowGraphMenu, NarrowSplitMenuEntry,
};
use crate::dual_mode::runtime::DualModeWorldState;
use crate::dual_mode::sharded_kv::{
    sharded_local_page_count, sharded_logical_page, sharded_page_owner, CpShardedKvGraphMenu,
};
use crate::dual_mode::transfer::test_vram::MockVramPeerBackend;
use crate::dual_mode::transfer::{PeerRankMemory, PeerRowPool};
use crate::dual_mode::{DualModePolicy, ExecutionMode, TransitionReason};
use crate::mtp_serve::{PackageEligibility, SpeculativeCatalog};
use crate::serve::dp_ep_wave::dual_mode_step::dcp_sharded::ShardedKvLaneState;
use crate::session::KvPlane;

fn make_spec_graph_contract(name: &str) -> ember_core::GraphContract {
    let mut inputs: Vec<ember_core::ContractInput> = crate::mtp_serve::REQUIRED_INPUTS
        .iter()
        .filter(|r| {
            !matches!(
                r.buffer,
                "query_lengths"
                    | "draft_page_tables"
                    | "copy_grammar_mask"
                    | "copy_grammar_mask_count"
            )
        })
        .map(|r| ember_core::ContractInput {
            name: r.buffer.to_string(),
            source: r.source,
            indexing: r.indexing,
            value_offset: 0,
            padding: r.padding,
            tensor: None,
        })
        .collect();
    inputs.push(ember_core::ContractInput {
        name: ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.to_string(),
        source: ember_core::contract::SPECULATIVE_PREFIX_LIMIT,
        indexing: 2,
        value_offset: 0,
        padding: 0,
        tensor: None,
    });
    ember_core::GraphContract {
        name: name.to_string(),
        kind: crate::contract_stage::kind::SPECULATIVE,
        state_rows_per_request: 8,
        draft_cursor_lag: None,
        pending_token: None,
        inputs,
    }
}

fn make_decode_graph_contract(name: &str) -> ember_core::GraphContract {
    ember_core::GraphContract {
        name: name.to_string(),
        kind: crate::contract_stage::kind::DECODE,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        pending_token: None,
        inputs: Vec::new(),
    }
}

fn make_prefill_graph_contract(name: &str) -> ember_core::GraphContract {
    ember_core::GraphContract {
        name: name.to_string(),
        kind: crate::contract_stage::kind::PREFILL,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        pending_token: None,
        inputs: Vec::new(),
    }
}

fn make_test_live(
    serving: &Serving,
    slot: i64,
    lane_uid: u64,
    prompt: Vec<u32>,
) -> (Live, std::net::TcpStream) {
    let (conn, client) = crate::serve::tests::deferred_pair();
    let mut live = crate::serve::tests::test_live(conn);
    live.slot = slot;
    live.state_slot = serving.live_state_slot(slot);
    live.lane_uid = lane_uid;
    live.ids = Arc::new(prompt);
    live.budget = 256;
    live.resume.generation = 1;
    (live, client)
}

fn page_pattern(plane: usize, logical_page: usize, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    for (i, b) in out.iter_mut().enumerate() {
        *b = ((plane * 53 + logical_page * 17 + i * 7 + 3) & 0xff) as u8;
    }
    out
}

fn make_sharded_test_world(world_size: usize) -> Arc<crate::rank_group::RankWorld> {
    let ranks: Vec<i32> = (0..world_size as i32).collect();
    let world = crate::rank_group::RankWorld::new(ranks).expect("world");
    let cp = ember_core::CpPrefillContract::new(16_384, &[2, 4], true).expect("cp");
    let sharded = ember_core::CpShardedKvDecodeContract::new(4, &[1, 2, 4]).expect("sharded");
    let contract = ember_core::ParallelismContract::dp_ep(
        world_size,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpExpertLayout::Interleaved,
        false,
    )
    .expect("dp_ep")
    .with_cp_prefill(Some(cp))
    .expect("cp_prefill")
    .with_dp_ep_narrow_lanes(32)
    .expect("narrow")
    .with_cp_sharded_kv_decode(Some(sharded))
    .expect("cp_sharded");
    world.install_parallelism(contract).expect("install");
    world
}

fn make_cp4_menu(min_context_tokens: usize) -> CpShardedKvGraphMenu {
    CpShardedKvGraphMenu {
        enabled: true,
        group_size: 4,
        capacities: vec![1, 2, 4],
        min_context_tokens,
        single_rank_page_table_width: 0,
        split_pairs: vec![
            NarrowSplitMenuEntry {
                batch: 1,
                proposal_width: 6,
                width: 6,
                drafts: 5,
                packed: 6,
                proposal_graph: "cp4_packed-proposal1x6-drafts5".to_string(),
                verify_graph: "cp4_packed-verify1x6-drafts5-tokens6".to_string(),
            },
            NarrowSplitMenuEntry {
                batch: 1,
                proposal_width: 6,
                width: 16,
                drafts: 5,
                packed: 16,
                proposal_graph: "cp4_packed-proposal1x6-drafts5".to_string(),
                verify_graph: "cp4_packed-verify1x16-drafts5-tokens16".to_string(),
            },
        ],
        width1_graphs: vec![
            (1, "cp4_speculative1x1".to_string()),
            (2, "cp4_speculative2x1".to_string()),
            (4, "cp4_speculative4x1".to_string()),
        ],
        dense_graphs: vec![
            (1, "cp4_decode1".to_string()),
            (2, "cp4_decode2".to_string()),
            (4, "cp4_decode4".to_string()),
        ],
    }
}

fn make_test_narrow_menu() -> NarrowGraphMenu {
    NarrowGraphMenu {
        split_pairs: vec![NarrowSplitMenuEntry {
            batch: 4,
            proposal_width: 6,
            width: 6,
            drafts: 5,
            packed: 24,
            proposal_graph: "narrow-packed-proposal4x6-drafts5".to_string(),
            verify_graph: "narrow-packed-verify4x6-drafts5-tokens24".to_string(),
        }],
        width1_graphs: vec![
            (1, "narrow-speculative1x1".to_string()),
            (4, "narrow-speculative4x1".to_string()),
        ],
        dense_graphs: vec![
            (1, "narrow-decode1".to_string()),
            (4, "narrow-decode4".to_string()),
        ],
        resume_graphs: Vec::new(),
        resume_shared_sampling: false,
        prefill_batches: Vec::new(),
        prefill_batch_require: false,
        prefill_shared_sampling: false,
        has_narrow_prefill: true,
    }
}

#[test]
fn graph_index_excludes_cp4_decode_from_wide_dense_and_catalog_classifies_both_proposal_modes() {
    let base_graphs = vec![
        make_decode_graph_contract("cp4_decode1"),
        make_decode_graph_contract("cp4_decode2"),
        make_decode_graph_contract("cp4_decode4"),
        make_decode_graph_contract("decode1"),
        make_decode_graph_contract("decode4"),
        make_decode_graph_contract("narrow-decode1"),
        make_prefill_graph_contract("cp4_prefill16384"),
        make_spec_graph_contract("speculative1x1"),
        make_spec_graph_contract("packed-proposal1x6-drafts5"),
        make_spec_graph_contract("packed-verify1x6-drafts5-tokens6"),
        make_spec_graph_contract("narrow-speculative1x1"),
        make_spec_graph_contract("narrow-packed-proposal1x6-drafts5"),
        make_spec_graph_contract("narrow-packed-verify1x6-drafts5-tokens6"),
        make_spec_graph_contract("cp4_speculative1x1"),
        make_spec_graph_contract("cp4_speculative2x1"),
        make_spec_graph_contract("cp4_speculative4x1"),
        make_spec_graph_contract("cp4_packed-verify1x16-drafts5-tokens6"),
        make_spec_graph_contract("cp4_packed-verify1x16-drafts5-tokens16"),
    ];

    // 1. DpEpGraphIndex MUST exclude `cp4_decode*` from `wide_dense_decode` even when
    //    `cp4_decode1` appears before `decode1` in the signed graph table!
    let mut idx = DpEpGraphIndex::default();
    idx.rebuild(&base_graphs, GraphTableStamp::compute(&base_graphs));
    assert_eq!(idx.dense_decode_graph(1), Some("decode1"));
    assert_eq!(idx.dense_decode_graph(2), Some("decode4"));
    assert!(idx.resolve("cp4_decode1").is_sampling_launch);
    assert!(idx.resolve("cp4_speculative1x1").is_sampling_launch);

    // 2. Wide and Narrow SpeculativeCatalogs MUST completely exclude `cp4_*` graphs.
    let mut model = ember_core::ModelContract {
        version: 6,
        vocabulary: 129_280,
        vision: Default::default(),
        cache: ember_core::CacheContract {
            page_tokens: 128,
            page_tables: vec![ember_core::PageTableView {
                buffer: "page_tables".to_string(),
                page_offset: 0,
            }],
            regions: 1,
        },
        frontend: Default::default(),
        audio: None,
        graphs: base_graphs.clone(),
    };
    let wide = match SpeculativeCatalog::classify(&model) {
        PackageEligibility::Eligible(cat) => cat,
        other => panic!("expected Eligible wide catalog, got {other:?}"),
    };
    assert!(wide
        .all_graphs()
        .all(|g| !ember_core::is_cp_decode_graph_name(&g.name)));
    let narrow = match SpeculativeCatalog::classify_narrow(&model) {
        PackageEligibility::Eligible(cat) => cat,
        other => panic!("expected Eligible narrow catalog, got {other:?}"),
    };
    assert!(narrow
        .all_graphs()
        .all(|g| !ember_core::is_cp_decode_graph_name(&g.name)));

    // 3a. Missing dedicated `cp4_packed-proposal*` MUST fail closed (never fall back
    //     to unsharded `narrow-packed-proposal*` which runs `sharded_world=1`).
    assert!(
        matches!(
            SpeculativeCatalog::classify_cp_decode(&model, 4),
            PackageEligibility::Unusable(_)
        ),
        "cp4_packed-verify* without dedicated cp4_packed-proposal* must fail closed"
    );

    // 3b. Wide `smallest_decode` MUST exclude `cp4_decode*` even when ordered before wide `decode*`.
    let cp_before_wide = ember_core::ModelContract {
        graphs: vec![
            make_decode_graph_contract("cp4_decode1"),
            make_decode_graph_contract("decode8"),
        ],
        ..model.clone()
    };
    assert_eq!(
        crate::contract_stage::smallest_decode_for_test(&cp_before_wide).as_deref(),
        Some("decode8")
    );

    // 3c. Dedicated `cp4_packed-proposal1x6-drafts5` pairs with SA-16 verifiers (`depth = 10`).
    model
        .graphs
        .push(make_spec_graph_contract("cp4_packed-proposal1x6-drafts5"));
    let cp_dedicated_prop = match SpeculativeCatalog::classify_cp_decode(&model, 4) {
        PackageEligibility::Eligible(cat) => cat,
        other => panic!("expected Eligible cp4 catalog (dedicated proposal), got {other:?}"),
    };
    assert_eq!(cp_dedicated_prop.graphs().len(), 3);
    assert_eq!(cp_dedicated_prop.split_proposals().len(), 1);
    assert_eq!(
        cp_dedicated_prop.split_proposals()[0].name,
        "cp4_packed-proposal1x6-drafts5"
    );
    assert_eq!(cp_dedicated_prop.split_verifiers().len(), 2);
    let sa16_ded = cp_dedicated_prop
        .split_verifiers()
        .iter()
        .find(|v| v.name == "cp4_packed-verify1x16-drafts5-tokens16")
        .expect("sa16 verifier");
    assert_eq!(
        sa16_ded.sa_extension_depth_for(&cp_dedicated_prop.split_proposals()[0]),
        10
    );
}

#[test]
fn sharded_page_partition_arithmetic_matches_recipes_and_keeps_skew_within_one() {
    for w in [2usize, 4] {
        for p in 0..=517 {
            let mut sum = 0usize;
            let mut min_c = usize::MAX;
            let mut max_c = 0usize;
            for r in 0..w {
                let c = sharded_local_page_count(p, w, r);
                sum += c;
                min_c = min_c.min(c);
                max_c = max_c.max(c);
                for col in 0..c {
                    let g = sharded_logical_page(col, w, r);
                    assert!(g < p);
                    assert_eq!(sharded_page_owner(g, w), r);
                }
            }
            assert_eq!(sum, p, "exact partition failed for P={p} W={w}");
            assert!(max_c - min_c <= 1, "skew > 1 for P={p} W={w}");
        }
    }
}

/// Full 4-rank threaded Row 8 lifecycle test with real `PagePool`s and
/// `MockVramPeerBackend` verifying:
/// 1. Zero-copy `0 ms` entry at 16k tokens (128 logical pages -> 32 pages/rank;
///    384 KV pages freed immediately across the 4 ranks).
/// 2. `cp4_packed-verify1x16-drafts5-tokens16` election.
/// 3. Owner-only decode page growth across 4 logical page boundaries
///    `g = 128, 129, 130, 131`: strictly 1 rank allocates per boundary, 3 ranks
///    allocate 0 pages (`max_shard_skew <= 1`).
/// 4. C256 burst triggers intercepted `WidenImmediate` -> `ReassembleShardedKv`
///    -> BAR1 P2P copy -> post-DMA world barrier -> `apply_widen_immediate`:
///    every single byte of all 132 canonical pages on `owner_rank` matches
///    bit-for-bit, `PagePool::verify_all()` passes, 0 leaked pages across all 4
///    ranks, and `/health` JSON reports exact Row 8 telemetry.
#[test]
fn four_rank_c1_long_context_sharded_entry_owner_only_growth_and_bit_exact_bar1_widen_reassembly() {
    const W: usize = 4;
    const PAGE_TOKENS: usize = 128;
    const INIT_PAGES: usize = 128; // 16,384 tokens
    const OWNER_RANK: usize = 1;
    const LANE_UID: u64 = 77;
    const NARROW_SLOT: usize = 3;

    let world = make_sharded_test_world(W);
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        W, 32,
    )));
    dm.cp_sharded_kv().install_menu(make_cp4_menu(4_096));

    // Register 4 ranks' 2-plane mock KV VRAM (latent 64 B + index 16 B, 512 pages/rank).
    let plane_sizes = [64u64, 16u64];
    for r in 0..W {
        let base = ((r as u64) + 1) << 36;
        let kv_planes = plane_sizes
            .iter()
            .enumerate()
            .map(|(p, &sz)| KvPlane {
                va: base + ((p as u64) + 1) * 0x0100_0000,
                page_bytes: sz,
                pages: 512,
                ..Default::default()
            })
            .collect();
        dm.register_peer_memory(PeerRankMemory {
            rank: r,
            context: 0xC000 + r as u64,
            kv_planes,
            state_pool: PeerRowPool {
                base_va: base + 0x2000_0000,
                row_stride: 256,
                rows: 64,
            },
            state_block_rows: 1,
            histogram_pool: None,
        })
        .expect("register peer memory");
    }
    let table = dm.peer_memory_table().expect("peer table");
    let vram = Arc::new(MockVramPeerBackend::from_memory(&table));
    dm.install_test_backend(Arc::clone(&vram));

    let lane_id = dual_mode_lane_id(OWNER_RANK, LANE_UID);
    let narrow_menu = Arc::new(make_test_narrow_menu());
    let epoch_sync = world.dp_ep_epoch_sync();

    let results: Vec<(usize, usize, usize, Vec<i32>, bool)> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for rank in 0..W {
            let world = Arc::clone(&world);
            let dm = Arc::clone(&dm);
            let table = Arc::clone(&table);
            let vram = Arc::clone(&vram);
            let narrow_menu = Arc::clone(&narrow_menu);
            let epoch_sync = Arc::clone(&epoch_sync);
            handles.push(scope.spawn(move || {
                let mut serving = crate::serve::sim4::sim::sim_serving(
                    &crate::serve::sim4::sim::SimConfig {
                        page_tokens: PAGE_TOKENS,
                        ..Default::default()
                    },
                    rank,
                    &world,
                );
                serving.page_tokens = PAGE_TOKENS;
                serving.mtp_policy.draft_tokens = 5;
                // Production default `--kv-hygiene reuse-async`: verifies BOTH newly
                // grown owner/follower shard pages AND freshly reassembled pages are
                // cleared/marked clean so `stage_batch`'s `reuse_async_clear` does
                // NOT zero-wipe any KV pages on the next Wide step!
                struct RecordingAsyncClear {
                    calls: std::sync::atomic::AtomicUsize,
                }
                impl crate::session::KvClearDevice for RecordingAsyncClear {
                    fn clear_bytes(&self, _va: u64, _len: usize) -> anyhow::Result<()> {
                        anyhow::bail!("unexpected sync clear under ReuseAsync")
                    }
                    fn fence_stream(&self, _stream: u64) -> anyhow::Result<()> {
                        anyhow::bail!("unexpected stream sync under ReuseAsync")
                    }
                    fn supports_async_clear(&self) -> bool {
                        true
                    }
                    fn clear_bytes_on(
                        &self,
                        _stream: u64,
                        _va: u64,
                        _len: usize,
                    ) -> anyhow::Result<()> {
                        self.calls
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        Ok(())
                    }
                }
                let clear_probe = std::rc::Rc::new(RecordingAsyncClear {
                    calls: std::sync::atomic::AtomicUsize::new(0),
                });
                let pool =
                    ember_core::PagePool::with_hygiene(512, ember_core::KvHygiene::ReuseAsync);
                serving.hygiene = ember_core::KvHygiene::ReuseAsync;
                serving.kv_planes = plane_sizes
                    .iter()
                    .enumerate()
                    .map(|(i, &sz)| KvPlane {
                        va: 0x2000_0000 + (i as u64) * 0x0100_0000,
                        page_bytes: sz,
                        pages: 512,
                        ..Default::default()
                    })
                    .collect();
                serving.clear_probe = Some(clear_probe.clone());
                serving.kv_pool = Some(pool.clone());

                let mut epoch = DualModeEpochState::new(Arc::clone(&dm), (*narrow_menu).clone());
                let mut lives: Vec<Live> = Vec::new();

                // Seed replicated 128 pages (16k tokens) on followers and 129 pages
                // (128 prompt + 1 extra admission-quantum page, matching production
                // `pooled_admission_pages(..., quantum = true)`) on `OWNER_RANK`!
                // Verifies canonical world-agreed `EnterShardedKvDecode` trims the
                // excess tail page cleanly so all 4 ranks start at exact `logical_pages = 128`.
                if rank == OWNER_RANK {
                    let lease = pool.lease(INIT_PAGES + 1).expect("owner lease 129");
                    let pages: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
                    for (g, &pid) in pages.iter().take(INIT_PAGES).enumerate() {
                        for (plane, &sz) in plane_sizes.iter().enumerate() {
                            let (va, ctx, len) =
                                table.kv_run_va(rank, plane, pid as u32, 1).unwrap();
                            assert_eq!(len, sz as usize);
                            vram.write_bytes(ctx, va, &page_pattern(plane, g, len));
                        }
                    }
                    let (mut lane, _client) = make_test_live(
                        &serving,
                        NARROW_SLOT as i64,
                        LANE_UID,
                        vec![11u32; INIT_PAGES * PAGE_TOKENS],
                    );
                    lane.pages = pages;
                    lane.pool_lease = Some(lease);
                    lives.push(lane);
                    epoch.narrow_slots_by_lane.insert(lane_id, NARROW_SLOT);
                    epoch.enrolled_lanes.insert(lane_id);
                    epoch.mirrored_lanes.insert(lane_id);
                } else {
                    let mut pages = Vec::with_capacity(INIT_PAGES);
                    let mut leases = Vec::with_capacity(INIT_PAGES);
                    for g in 0..INIT_PAGES {
                        let l = pool.lease(1).expect("follower lease 1");
                        let pid = l.pages()[0] as u32;
                        for (plane, &sz) in plane_sizes.iter().enumerate() {
                            let (va, ctx, len) = table.kv_run_va(rank, plane, pid, 1).unwrap();
                            assert_eq!(len, sz as usize);
                            vram.write_bytes(ctx, va, &page_pattern(plane, g, len));
                        }
                        pages.push(pid as i32);
                        leases.push(Some(l));
                    }
                    epoch.mirrors.insert(
                        lane_id,
                        LiveMirror {
                            state_slot: NARROW_SLOT as i64,
                            generation: 1,
                            ids: Arc::new(vec![11u32; INIT_PAGES * PAGE_TOKENS]),
                            sampling: ember_core::stage::Sampling::default(),
                            budget: 256,
                            eos_count: 1,
                            consumed_tokens: INIT_PAGES * PAGE_TOKENS,
                            pending_token: 42,
                            pages,
                            page_leases: leases,
                            pinned_blocks: Vec::new(),
                            prompt_blocks: Arc::from([]),
                            block_digests: (0..INIT_PAGES)
                                .map(|g| {
                                    let mut d = [0u8; 16];
                                    d[0] = (g & 0xff) as u8;
                                    d[1] = 0xA5;
                                    d
                                })
                                .collect(),
                            grammar_mask: None,
                        },
                    );
                }
                assert_eq!(
                    pool.in_use(),
                    if rank == OWNER_RANK {
                        INIT_PAGES + 1
                    } else {
                        INIT_PAGES
                    }
                );

                // Helper building a DualModeRankReport for this step.
                let make_report = |consumed: usize, deferred_burst: usize, cur_pages: usize| {
                    let mut rep = DualModeRankReport {
                        generation: 1,
                        rank,
                        active_pages: if rank == 1 { cur_pages } else { 0 },
                        free_pages: pool.free_pages(),
                        pages_per_rank: pool.capacity(),
                        page_tokens: PAGE_TOKENS,
                        lookahead_tokens: 16,
                        slot_capacity: 64,
                        deferred_joins: deferred_burst,
                        continuous: true,
                        narrow_menu: Arc::clone(&narrow_menu),
                        ..Default::default()
                    };
                    if rank == OWNER_RANK {
                        rep.owned_lane_count = 1;
                        rep.lanes.push(DualModeLaneReport {
                            lane_id,
                            owner_rank: OWNER_RANK,
                            slot: NARROW_SLOT,
                            narrow_slot: Some(NARROW_SLOT),
                            generation: 1,
                            consumed_tokens: consumed,
                            pending_token: Some(42),
                            penalties_active: false,
                            sampling: None,
                            budget: 256,
                            eos_count: 1,
                            grammar_mask: None,
                            is_prefill: false,
                            next_narrow_prefill: None,
                            next_narrow_resume: None,
                            next_wide_prefill_graph: None,
                            mirrored_on_peers: true,
                            is_spec_ready: true,
                            is_dense_ready: false,
                            spec_ceiling: 16,
                            width_one: false,
                            mask: None,
                            block_digests: Arc::from([]),
                            page_ids: Vec::new(),
                        });
                    }
                    rep
                };

                // --- Phase A: Agree & enter sharded-KV decode (0 ms, 3/4 freed) ---
                let d1 = dm
                    .agree_step(
                        rank,
                        make_report(INIT_PAGES * PAGE_TOKENS, 0, pool.in_use()),
                        Arc::clone(&epoch_sync),
                    )
                    .expect("agree step 1");
                match d1.as_ref() {
                    DualModeStepDecision::EnterShardedKvDecode {
                        group_size,
                        entries,
                        ..
                    } => {
                        assert_eq!(*group_size, W);
                        assert_eq!(entries.as_slice(), &[(lane_id, INIT_PAGES)]);
                        serving
                            .apply_enter_sharded_kv_decode(
                                &mut epoch,
                                &mut lives,
                                *group_size,
                                entries,
                            )
                            .expect("apply enter sharded");
                    }
                    other => panic!("rank {rank} expected EnterShardedKvDecode, got {other:?}"),
                }
                let in_use_after_entry = pool.in_use();
                assert_eq!(
                    in_use_after_entry,
                    INIT_PAGES / W,
                    "rank {rank} must free 3/4 pages immediately on sharded entry"
                );
                if rank == OWNER_RANK {
                    assert!(lives[0].sharded_kv_active);
                    assert_eq!(lives[0].pages.len(), INIT_PAGES / W);
                } else {
                    assert_eq!(epoch.mirrors[&lane_id].pages.len(), INIT_PAGES / W);
                }

                // --- Phase B: Verify `cp4_packed-verify1x16` selection & owner-only growth ---
                let d2 = dm
                    .agree_step(
                        rank,
                        make_report(INIT_PAGES * PAGE_TOKENS, 0, pool.in_use()),
                        Arc::clone(&epoch_sync),
                    )
                    .expect("agree step 2");
                match d2.as_ref() {
                    DualModeStepDecision::NarrowSpeculative {
                        proposal_graph,
                        verify_graph,
                        cohort,
                        ..
                    } => {
                        assert_eq!(
                            proposal_graph.as_deref(),
                            Some("cp4_packed-proposal1x6-drafts5")
                        );
                        assert_eq!(verify_graph, "cp4_packed-verify1x16-drafts5-tokens16");
                        assert_eq!(cohort.len(), 1);
                        if rank == 0 {
                            dm.cp_sharded_kv().record_step(true);
                        }
                    }
                    other => panic!("rank {rank} expected cp4 NarrowSpeculative, got {other:?}"),
                }

                // Step across 4 consecutive logical page boundaries g = 128, 129, 130, 131:
                // verify ONLY rank `g % 4` allocates 1 page on boundary `g`!
                for step in 0..4usize {
                    let g = INIT_PAGES + step;
                    let consumed = g * PAGE_TOKENS; // + lookahead (16) => needs g + 1 logical pages!
                    if rank == OWNER_RANK {
                        lives[0].generated = consumed - lives[0].ids.len();
                    } else {
                        epoch.mirrors.get_mut(&lane_id).unwrap().consumed_tokens = consumed;
                    }
                    let before = pool.in_use();
                    let exhausted = serving.grow_sharded_kv_pages(&mut epoch, &mut lives);
                    assert!(exhausted.is_empty());
                    let delta = pool.in_use() - before;
                    if g % W == rank {
                        assert_eq!(
                            delta, 1,
                            "owning shard rank {rank} must allocate exactly 1 page at logical g={g}"
                        );
                        let new_pid = if rank == OWNER_RANK {
                            *lives[0].pages.last().unwrap() as u32
                        } else {
                            *epoch.mirrors[&lane_id].pages.last().unwrap() as u32
                        };
                        for (plane, &sz) in plane_sizes.iter().enumerate() {
                            let (va, ctx, len) = table.kv_run_va(rank, plane, new_pid, 1).unwrap();
                            assert_eq!(len, sz as usize);
                            vram.write_bytes(ctx, va, &page_pattern(plane, g, len));
                        }
                    } else {
                        assert_eq!(
                            delta, 0,
                            "non-owning rank {rank} must allocate 0 pages at logical g={g}"
                        );
                    }
                }
                let in_use_after_growth = pool.in_use();
                assert_eq!(in_use_after_growth, (INIT_PAGES + 4) / W);

                // --- Phase C: C256 burst forces Widen -> intercepted by ReassembleShardedKv! ---
                let d3 = dm
                    .agree_step(
                        rank,
                        make_report((INIT_PAGES + 3) * PAGE_TOKENS, 64, pool.in_use()),
                        Arc::clone(&epoch_sync),
                    )
                    .expect("agree step 3");
                match d3.as_ref() {
                    DualModeStepDecision::ReassembleShardedKv {
                        lane_ids,
                        widen_only,
                        then_widen_reason,
                        ..
                    } => {
                        assert_eq!(lane_ids.as_slice(), &[lane_id]);
                        assert!(*widen_only);
                        assert_eq!(
                            *then_widen_reason,
                            Some(TransitionReason::LaneCountExceedsNarrowCap)
                        );
                        serving
                            .apply_reassemble_sharded_kv(
                                &mut epoch,
                                &mut lives,
                                lane_ids,
                                *widen_only,
                            )
                            .expect("BAR1 P2P reassembly");
                        let ctrl = serving
                            .apply_widen_immediate(&mut epoch, &mut lives)
                            .expect("chained WidenImmediate");
                        assert!(matches!(ctrl, DualModeLoopControl::RunWideStep));
                    }
                    other => panic!("rank {rank} expected ReassembleShardedKv, got {other:?}"),
                }

                // Verify bit-exact reconstructed VRAM on `OWNER_RANK`, cleared
                // `ReuseAsync` lease list (zero 75% wipeout!), exact sharded
                // follower `peer_block_cache` global digests, and 0 leaked pages!
                let mut bit_exact = true;
                let final_pages = if rank == OWNER_RANK {
                    // Verify `grow_sharded_kv_pages` actually ran `clear_lease_pages`
                    // on the dirty reused owner shard page before decode wrote to it.
                    assert!(
                        clear_probe.calls.load(std::sync::atomic::Ordering::Relaxed) >= 1,
                        "owner shard growth under ReuseAsync must clear reused dirty pages"
                    );
                    let calls_before_wide =
                        clear_probe.calls.load(std::sync::atomic::Ordering::Relaxed);
                    let wide_cleared = crate::serve::batch::reuse_async_clear_batch_lanes_with(
                        &*clear_probe,
                        serving.stream,
                        &serving.kv_planes,
                        &mut lives,
                    )
                    .expect("next Wide stage_batch reuse-async check");
                    assert_eq!(
                        wide_cleared, 0,
                        "Wide stage_batch must execute 0 ReuseAsync zero-wipes on reassembled lane"
                    );
                    assert_eq!(
                        clear_probe.calls.load(std::sync::atomic::Ordering::Relaxed),
                        calls_before_wide
                    );
                    let lane = &lives[0];
                    assert!(!lane.sharded_kv_active);
                    assert_eq!(lane.pages.len(), INIT_PAGES + 4);
                    let lease = lane.pool_lease.as_ref().expect("owner lease intact");
                    assert_eq!(lease.len(), INIT_PAGES + 4);
                    assert!(
                        lease.clear_list().is_empty(),
                        "reassembled owner lease must be marked cleared under ReuseAsync \
                         so stage_batch never zero-wipes 75% of BAR1-copied KV pages"
                    );
                    let tag = lease.tag();
                    assert!(pool
                        .verify_all(lease.pages().iter().map(|&page| ember_core::PageTagCheck {
                            row: 0,
                            slot: NARROW_SLOT as i64,
                            page,
                            expected: tag,
                        }))
                        .is_empty());
                    for (g, &pid) in lane.pages.iter().enumerate() {
                        for (plane, &sz) in plane_sizes.iter().enumerate() {
                            let (va, ctx, len) =
                                table.kv_run_va(rank, plane, pid as u32, 1).unwrap();
                            assert_eq!(len, sz as usize);
                            let got = vram.read_bytes(ctx, va, len);
                            if got != page_pattern(plane, g, len) {
                                bit_exact = false;
                            }
                        }
                    }
                    lane.pages.clone()
                } else {
                    // Followers harvested sharded mirrors under exact global digests
                    // `g = col * W + rank` (NEVER mislabeled under canonical `col`)!
                    assert!(epoch.mirrors.is_empty());
                    assert!(epoch.sharded_kv_lanes.is_empty());
                    for g in 0..INIT_PAGES {
                        let mut d = [0u8; 16];
                        d[0] = (g & 0xff) as u8;
                        d[1] = 0xA5;
                        let hit = serving.peer_block_cache.lookup_page(d);
                        if g % W == rank {
                            let pid = hit.unwrap_or_else(|| {
                                panic!("follower rank {rank} missing harvested logical block g={g}")
                            });
                            for (plane, &sz) in plane_sizes.iter().enumerate() {
                                let (va, ctx, len) =
                                    table.kv_run_va(rank, plane, pid, 1).unwrap();
                                assert_eq!(len, sz as usize);
                                assert_eq!(
                                    vram.read_bytes(ctx, va, len),
                                    page_pattern(plane, g, len),
                                    "follower rank {rank} peer_block_cache digest g={g} pointed to wrong KV bytes"
                                );
                            }
                        } else {
                            assert!(
                                hit.is_none(),
                                "follower rank {rank} must NOT mislabel non-owned logical digest g={g}"
                            );
                        }
                    }
                    serving.peer_block_cache.evict_unpinned(usize::MAX);
                    Vec::new()
                };
                let final_in_use = pool.in_use();
                (
                    rank,
                    in_use_after_entry,
                    final_in_use,
                    final_pages,
                    bit_exact,
                )
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("rank thread"))
            .collect()
    });

    for (rank, after_entry, final_in_use, final_pages, bit_exact) in results {
        assert_eq!(after_entry, INIT_PAGES / W);
        assert!(bit_exact, "rank {rank} VRAM mismatch after BAR1 reassembly");
        if rank == OWNER_RANK {
            assert_eq!(final_pages.len(), INIT_PAGES + 4);
            assert_eq!(final_in_use, INIT_PAGES + 4);
        } else {
            assert_eq!(
                final_in_use, 0,
                "follower rank {rank} leaked KV pages after widen"
            );
        }
    }

    assert_eq!(dm.active_mode(), ExecutionMode::Wide);
    let health = dm.health_snapshot().to_json();
    let sh = &health["cp_sharded_kv_decode"];
    assert_eq!(sh["enabled"], true);
    assert_eq!(sh["group_size"], 4);
    assert_eq!(sh["active_sharded_lanes"], 0);
    assert_eq!(sh["entries"], 1);
    assert_eq!(
        sh["pages_freed_on_entry"],
        (INIT_PAGES * 3 / 4 * W + 1) as u64
    );
    assert_eq!(sh["spec_steps"], 1);
    assert_eq!(sh["owner_only_growth_allocs"], 4);
    assert_eq!(sh["owner_only_growth_skips"], 12);
    assert_eq!(sh["reassemblies"], 1);
    let expected_p2p_bytes = ((INIT_PAGES + 4) * 3 / 4) as u64 * (64 + 16);
    assert_eq!(sh["reassembly_p2p_bytes"], expected_p2p_bytes);
}

/// Verify:
/// 1. Short prompts (`< min_context_tokens`) stay on unsharded `narrow-*`.
/// 2. When a non-shardable short lane (`128` tok `< 4 * 128 = 512`) joins an
///    already-sharded long-context cohort while staying in `Narrow`, the
///    coordinator emits `ReassembleShardedKv { widen_only: false, then_widen_reason: None }`
///    and reassembles bit-exact canonical pages onto ALL 4 ranks cleanly.
/// 3. Harvesting a retiring sharded follower mirror indexes `block_digests[col * W + rank]`
///    (never `block_digests[col]`).
#[test]
fn four_rank_short_join_reassembles_all_ranks_and_sharded_mirror_harvest_maps_global_digests() {
    const W: usize = 4;
    const PAGE_TOKENS: usize = 128;
    const LONG_PAGES: usize = 32; // 4,096 tokens

    let world = make_sharded_test_world(W);
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        W, 32,
    )));
    dm.cp_sharded_kv().install_menu(make_cp4_menu(4_096));

    for r in 0..W {
        let base = ((r as u64) + 1) << 36;
        dm.register_peer_memory(PeerRankMemory {
            rank: r,
            context: 0xD000 + r as u64,
            kv_planes: vec![KvPlane {
                va: base + 0x0100_0000,
                page_bytes: 32,
                pages: 256,
                ..Default::default()
            }],
            state_pool: PeerRowPool {
                base_va: base + 0x2000_0000,
                row_stride: 128,
                rows: 32,
            },
            state_block_rows: 1,
            histogram_pool: None,
        })
        .expect("register");
    }
    let table = dm.peer_memory_table().expect("table");
    let vram = Arc::new(MockVramPeerBackend::from_memory(&table));
    dm.install_test_backend(Arc::clone(&vram));

    let long_id = dual_mode_lane_id(0, 10);
    let short_id = dual_mode_lane_id(2, 20);
    let narrow_menu = Arc::new(make_test_narrow_menu());
    let epoch_sync = world.dp_ep_epoch_sync();

    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for rank in 0..W {
            let world = Arc::clone(&world);
            let dm = Arc::clone(&dm);
            let table = Arc::clone(&table);
            let vram = Arc::clone(&vram);
            let narrow_menu = Arc::clone(&narrow_menu);
            let epoch_sync = Arc::clone(&epoch_sync);
            handles.push(scope.spawn(move || {
                let mut serving = crate::serve::sim4::sim::sim_serving(
                    &crate::serve::sim4::sim::SimConfig {
                        page_tokens: PAGE_TOKENS,
                        ..Default::default()
                    },
                    rank,
                    &world,
                );
                serving.page_tokens = PAGE_TOKENS;
                let pool = ember_core::PagePool::new(256);
                serving.kv_pool = Some(pool.clone());
                let mut epoch = DualModeEpochState::new(Arc::clone(&dm), (*narrow_menu).clone());
                let mut lives = Vec::new();

                if rank == 0 {
                    let lease = pool.lease(LONG_PAGES).unwrap();
                    let pages: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
                    for (g, &pid) in pages.iter().enumerate() {
                        let (va, ctx, len) = table.kv_run_va(rank, 0, pid as u32, 1).unwrap();
                        vram.write_bytes(ctx, va, &page_pattern(0, g, len));
                    }
                    let (mut lane, _client) =
                        make_test_live(&serving, 0, 10, vec![7u32; LONG_PAGES * PAGE_TOKENS]);
                    lane.pages = pages;
                    lane.pool_lease = Some(lease);
                    lives.push(lane);
                } else {
                    let mut pages = Vec::new();
                    let mut leases = Vec::new();
                    for g in 0..LONG_PAGES {
                        let l = pool.lease(1).unwrap();
                        let pid = l.pages()[0] as u32;
                        let (va, ctx, len) = table.kv_run_va(rank, 0, pid, 1).unwrap();
                        vram.write_bytes(ctx, va, &page_pattern(0, g, len));
                        pages.push(pid as i32);
                        leases.push(Some(l));
                    }
                    epoch.mirrors.insert(
                        long_id,
                        LiveMirror {
                            state_slot: 0,
                            generation: 1,
                            ids: Arc::new(vec![7u32; LONG_PAGES * PAGE_TOKENS]),
                            sampling: ember_core::stage::Sampling::default(),
                            budget: 64,
                            eos_count: 1,
                            consumed_tokens: LONG_PAGES * PAGE_TOKENS,
                            pending_token: 9,
                            pages,
                            page_leases: leases,
                            pinned_blocks: Vec::new(),
                            prompt_blocks: Arc::from([]),
                            block_digests: (0..LONG_PAGES).map(|g| [g as u8; 16]).collect(),
                            grammar_mask: None,
                        },
                    );
                }

                // Enter sharded-KV decode on `long_id`.
                let rep_long = |include_short: bool| {
                    let mut rep = DualModeRankReport {
                        generation: 1,
                        rank,
                        active_pages: if rank == 0 {
                            pool.in_use()
                        } else if include_short && rank == 2 {
                            1
                        } else {
                            0
                        },
                        free_pages: pool.free_pages(),
                        pages_per_rank: pool.capacity(),
                        page_tokens: PAGE_TOKENS,
                        lookahead_tokens: 6,
                        slot_capacity: 32,
                        continuous: true,
                        narrow_menu: Arc::clone(&narrow_menu),
                        ..Default::default()
                    };
                    if rank == 0 {
                        rep.owned_lane_count = 1;
                        rep.lanes.push(DualModeLaneReport {
                            lane_id: long_id,
                            owner_rank: 0,
                            slot: 0,
                            narrow_slot: Some(0),
                            generation: 1,
                            consumed_tokens: LONG_PAGES * PAGE_TOKENS,
                            pending_token: Some(9),
                            penalties_active: false,
                            sampling: None,
                            budget: 64,
                            eos_count: 1,
                            grammar_mask: None,
                            is_prefill: false,
                            next_narrow_prefill: None,
                            next_narrow_resume: None,
                            next_wide_prefill_graph: None,
                            mirrored_on_peers: true,
                            is_spec_ready: true,
                            is_dense_ready: false,
                            spec_ceiling: 6,
                            width_one: false,
                            mask: None,
                            block_digests: Arc::from([]),
                            page_ids: Vec::new(),
                        });
                    }
                    if include_short && rank == 2 {
                        rep.owned_lane_count = 1;
                        rep.lanes.push(DualModeLaneReport {
                            lane_id: short_id,
                            owner_rank: 2,
                            slot: 1,
                            narrow_slot: Some(1),
                            generation: 1,
                            consumed_tokens: 128, // 1 page < 4 pages: non-shardable!
                            pending_token: Some(5),
                            penalties_active: false,
                            sampling: None,
                            budget: 64,
                            eos_count: 1,
                            grammar_mask: None,
                            is_prefill: false,
                            next_narrow_prefill: None,
                            next_narrow_resume: None,
                            next_wide_prefill_graph: None,
                            mirrored_on_peers: true,
                            is_spec_ready: true,
                            is_dense_ready: false,
                            spec_ceiling: 6,
                            width_one: false,
                            mask: None,
                            block_digests: Arc::from([]),
                            page_ids: Vec::new(),
                        });
                    }
                    rep
                };

                let d1 = dm
                    .agree_step(rank, rep_long(false), Arc::clone(&epoch_sync))
                    .unwrap();
                assert!(matches!(
                    d1.as_ref(),
                    DualModeStepDecision::EnterShardedKvDecode { .. }
                ));
                serving
                    .apply_enter_sharded_kv_decode(
                        &mut epoch,
                        &mut lives,
                        W,
                        &[(long_id, LONG_PAGES)],
                    )
                    .unwrap();
                assert_eq!(pool.in_use(), LONG_PAGES / W);

                // Verify owner `sharded_kv_active` suppresses incomplete early prefix caching.
                if rank == 0 {
                    assert!(!serving.publish_early_prefill_prefix(&mut lives[0]));
                }

                // Short non-shardable lane (128 tok) joins -> all 4 ranks reassemble cleanly
                // for Narrow (`widen_only == false`, `then_widen_reason == None`)!
                let d2 = dm
                    .agree_step(rank, rep_long(true), Arc::clone(&epoch_sync))
                    .unwrap();
                match d2.as_ref() {
                    DualModeStepDecision::ReassembleShardedKv {
                        lane_ids,
                        widen_only,
                        then_widen_reason,
                        ..
                    } => {
                        assert_eq!(lane_ids.as_slice(), &[long_id]);
                        assert!(!*widen_only);
                        assert_eq!(*then_widen_reason, None);
                        serving
                            .apply_reassemble_sharded_kv(&mut epoch, &mut lives, lane_ids, false)
                            .unwrap();
                    }
                    other => {
                        panic!("rank {rank} expected Narrow ReassembleShardedKv, got {other:?}")
                    }
                }

                // Every rank (owner AND all 3 followers) now holds all 32 canonical pages bit-exact!
                let pages = if rank == 0 {
                    &lives[0].pages
                } else {
                    &epoch.mirrors[&long_id].pages
                };
                assert_eq!(pages.len(), LONG_PAGES);
                for (g, &pid) in pages.iter().enumerate() {
                    let (va, ctx, len) = table.kv_run_va(rank, 0, pid as u32, 1).unwrap();
                    assert_eq!(vram.read_bytes(ctx, va, len), page_pattern(0, g, len));
                }

                // Re-enter sharded mode briefly on rank 3 and verify sharded mirror harvest
                // maps `local_col k -> BlockDigest(4*k + 3)` instead of `BlockDigest(k)`.
                if rank == 3 {
                    serving
                        .apply_enter_sharded_kv_decode(
                            &mut epoch,
                            &mut lives,
                            W,
                            &[(long_id, LONG_PAGES)],
                        )
                        .unwrap();
                    let mirror = epoch.mirrors.remove(&long_id).unwrap();
                    let mut alias_idx = None;
                    serving.harvest_retired_mirror_auto(
                        &mut epoch,
                        long_id,
                        mirror,
                        &mut alias_idx,
                    );
                    for col in 0..(LONG_PAGES / W) {
                        let g = col * W + 3;
                        let expected_digest = [g as u8; 16];
                        assert!(
                            serving
                                .peer_block_cache
                                .lookup_page(expected_digest)
                                .is_some(),
                            "rank 3 sharded harvest must store logical digest g={g}"
                        );
                    }
                    assert!(
                        serving.peer_block_cache.lookup_page([0u8; 16]).is_none(),
                        "rank 3 must NOT mislabel col 0 as logical digest 0"
                    );
                }
            }));
        }
        for h in handles {
            h.join().expect("rank thread");
        }
    });
}

#[test]
fn cp4_sharded_kv_sa_legal_phase2_ceiling_uses_logical_pages_not_local_shard() {
    use crate::mtp_serve::sa_tail::SaTailRuntime;
    use ember_core::mtp::{EosPolicy, Lane, Limits};

    const W: usize = 4;
    const PAGE_TOKENS: usize = 128;
    const PROMPT_TOKENS: usize = 16_384; // 128 logical pages -> 32 local pages/rank.
    const VERIFY_WIDTH: usize = 16;

    let world = make_sharded_test_world(W);
    let mut serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens: PAGE_TOKENS,
            ..Default::default()
        },
        0,
        &world,
    );
    serving.page_tokens = PAGE_TOKENS;
    serving.mtp_policy.draft_tokens = 5;
    let pool = ember_core::PagePool::with_hygiene(256, ember_core::KvHygiene::ReuseAsync);
    serving.kv_pool = Some(pool.clone());

    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        W, 32,
    )));
    dm.cp_sharded_kv().install_menu(make_cp4_menu(4_096));
    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), make_test_narrow_menu());

    let lane_id = dual_mode_lane_id(0, 77);
    let (mut live, _client) = make_test_live(&serving, 0, 77, vec![5u32; PROMPT_TOKENS]);
    let lease = pool.lease(PROMPT_TOKENS / PAGE_TOKENS).unwrap();
    live.pages = lease.pages().iter().map(|&p| p as i32).collect();
    live.pool_lease = Some(lease);

    let limits = Limits {
        max_new_tokens: 256,
        context_tokens: 131_072,
        eos_ids: vec![2],
        eos: EosPolicy::default(),
        lag_tokens: Some(0),
        vocab: 129_280,
    };
    let sidecar = crate::mtp_serve::ServingLane {
        lane: Lane::admit(1, PROMPT_TOKENS, 9, &limits),
        limits,
        host_stop: false,
        host_stopped: false,
        skipped: 0,
        force_width_one: false,
        ledger_committed: false,
        acceptance: Default::default(),
        forecast: Default::default(),
        survival: Default::default(),
    };
    live.mtp = Some(sidecar);
    let mut lives = vec![live];

    // Enter CP4 sharded-KV decode (`live.pages.len()` drops 128 -> 32) and grow
    // for SA-16 lookahead (`logical_pages` advances 128 -> 129, rank 0 owns g=128 -> 33 local).
    serving
        .apply_enter_sharded_kv_decode(
            &mut epoch,
            &mut lives,
            W,
            &[(lane_id, PROMPT_TOKENS / PAGE_TOKENS)],
        )
        .unwrap();
    assert!(serving
        .grow_sharded_kv_pages(&mut epoch, &mut lives)
        .is_empty());
    assert_eq!(lives[0].pages.len(), 33);
    let logical_pages = epoch.sharded_kv_lanes[&lane_id].logical_pages;
    assert_eq!(logical_pages, 129);
    let report = serving
        .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
        .expect("build report");
    assert_eq!(
        report.sharded_logical_pages.get(&lane_id).copied(),
        Some(logical_pages),
        "production report must publish grown sharded logical_pages"
    );

    let sc = lives[0].mtp.as_ref().unwrap();
    // Bug reproduced: passing sharded local `live.pages.len()` saturates `by_kv` to 0!
    assert_eq!(
        SaTailRuntime::legal_phase2_ceiling(sc, lives[0].pages.len(), PAGE_TOKENS, VERIFY_WIDTH),
        0
    );
    // Fixed path (used in `extract_narrow_sa_owned_rows`): using `sharded_kv_lanes.logical_pages`
    // restores full SA-16 ceiling (`16`)!
    let resolved_pages = epoch
        .sharded_kv_lanes
        .get(&lane_id)
        .map_or(lives[0].pages.len(), |st| st.logical_pages);
    assert_eq!(
        SaTailRuntime::legal_phase2_ceiling(sc, resolved_pages, PAGE_TOKENS, VERIFY_WIDTH),
        VERIFY_WIDTH
    );
}

#[test]
fn host_vmm_two_tier_prefix_hit_growth_and_pre_entry_host_page_exclusion() {
    const W: usize = 4;
    const PAGE_TOKENS: usize = 128;
    const VRAM_PAGES: usize = 20;
    const HOST_PAGES: usize = 32;

    let world = make_sharded_test_world(W);
    let pool = ember_core::PagePool::with_tiers(
        VRAM_PAGES,
        HOST_PAGES,
        ember_core::KvHygiene::ReuseAsync,
        ember_core::PageAllocPolicy::FirstFit,
    );
    assert!(pool.has_host_vmm_tier());

    let mut serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens: PAGE_TOKENS,
            ..Default::default()
        },
        0,
        &world,
    );
    serving.page_tokens = PAGE_TOKENS;
    serving.mtp_policy.draft_tokens = 5;
    serving.kv_pool = Some(pool.clone());

    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        W, 32,
    )));
    dm.cp_sharded_kv().install_menu(make_cp4_menu(4_096));
    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), make_test_narrow_menu());

    // 1. 100% prefix-cache-hit owned lane (`pool_lease == None`, all 16 pages in VRAM `0..16`).
    let hit_id = dual_mode_lane_id(0, 101);
    let (mut hit_live, _c1) = make_test_live(&serving, 0, 101, vec![1u32; 16 * PAGE_TOKENS]);
    let prefix_hold = pool.lease_in_tier(ember_core::PageTier::Vram, 16).unwrap();
    hit_live.pages = prefix_hold.pages().iter().map(|&p| p as i32).collect();
    hit_live.pool_lease = None; // 100% shared SessionCache prefix hit!
    let mut lives = vec![hit_live];

    assert!(!serving.any_narrow_lane_has_host_vmm_pages(&epoch, &lives));
    serving
        .apply_enter_sharded_kv_decode(&mut epoch, &mut lives, W, &[(hit_id, 16)])
        .unwrap();
    assert!(lives[0].sharded_kv_active);
    assert!(lives[0].pool_lease.is_none());
    assert_eq!(lives[0].pages.len(), 4);

    // Grow across page boundary g=16 (owned by rank 0: 16 % 4 == 0). Must allocate in
    // `PageTier::Vram` AND adopt `pool_lease = Some(...)` cleanly instead of false OOM!
    assert!(serving
        .grow_sharded_kv_pages(&mut epoch, &mut lives)
        .is_empty());
    assert_eq!(lives[0].pages.len(), 5);
    let new_pid = *lives[0].pages.last().unwrap() as u64;
    assert_eq!(pool.page_tier(new_pid), Some(ember_core::PageTier::Vram));
    assert_eq!(
        lives[0].pool_lease.as_ref().map(ember_core::PageLease::len),
        Some(1)
    );

    // 2. Follower sharded mirror growth under Host-VMM must ALSO stay strictly in VRAM
    //    and fail closed when VRAM is exhausted even though Host-VMM tier has 32 free pages.
    let fol_id = dual_mode_lane_id(1, 202);
    let fol_vram_lease = pool.lease_in_tier(ember_core::PageTier::Vram, 3).unwrap();
    // All 20 VRAM pages are now in use (16 prefix_hold + 1 owner growth + 3 follower = 20)!
    assert_eq!(pool.tier_stats().vram_free, 0);
    assert_eq!(pool.tier_stats().host_vmm_free, HOST_PAGES);
    let fol_pids: Vec<i32> = fol_vram_lease.pages().iter().map(|&p| p as i32).collect();
    epoch.mirrors.insert(
        fol_id,
        LiveMirror {
            state_slot: 1,
            generation: 1,
            ids: Arc::new(vec![2u32; 12 * PAGE_TOKENS]),
            sampling: ember_core::stage::Sampling::default(),
            budget: 64,
            eos_count: 1,
            consumed_tokens: 12 * PAGE_TOKENS,
            pending_token: 4,
            pages: fol_pids,
            page_leases: vec![None, None, None],
            pinned_blocks: Vec::new(),
            prompt_blocks: Arc::from([]),
            block_digests: Vec::new(),
            grammar_mask: None,
        },
    );
    epoch.sharded_kv_lanes.insert(
        fol_id,
        ShardedKvLaneState {
            owner_rank: 1,
            group_size: W,
            logical_pages: 12,
            saved_owner_shared_prefix: Vec::new(),
        },
    );
    // Boundary g=12 belongs to rank 0 (12 % 4 == 0), VRAM is full while Host tier has 32 free:
    // MUST report `fol_id` as exhausted (NOT spill into Host-VMM!) for graceful retirement!
    assert_eq!(
        serving.grow_sharded_kv_pages(&mut epoch, &mut lives),
        vec![fol_id]
    );
    assert_eq!(pool.tier_stats().host_vmm_free, HOST_PAGES);
    drop(fol_vram_lease);
    drop(prefix_hold);

    // 3. Pre-entry Host-VMM page guard: a lane holding a Host-tier page (`pid >= VRAM_PAGES`)
    //    sets `any_narrow_lane_has_host_vmm_pages == true`, blocks `plan_decode_step`, and is
    //    refused fail-closed by `apply_enter_sharded_kv_decode`.
    let host_id = dual_mode_lane_id(0, 303);
    let (mut host_live, _c2) = make_test_live(&serving, 2, 303, vec![3u32; 8 * PAGE_TOKENS]);
    let host_lease = pool
        .lease_in_tier(ember_core::PageTier::HostVmm, 8)
        .unwrap();
    host_live.pages = host_lease.pages().iter().map(|&p| p as i32).collect();
    host_live.pool_lease = Some(host_lease);
    let mut host_lives = vec![host_live];
    let mut host_epoch = DualModeEpochState::new(Arc::clone(&dm), make_test_narrow_menu());

    assert!(serving.any_narrow_lane_has_host_vmm_pages(&host_epoch, &host_lives));
    let rep = DualModeLaneReport {
        lane_id: host_id,
        owner_rank: 0,
        slot: 2,
        narrow_slot: Some(0),
        generation: 1,
        consumed_tokens: 8 * PAGE_TOKENS,
        pending_token: Some(1),
        penalties_active: false,
        sampling: None,
        budget: 64,
        eos_count: 1,
        grammar_mask: None,
        is_prefill: false,
        next_narrow_prefill: None,
        next_narrow_resume: None,
        next_wide_prefill_graph: None,
        mirrored_on_peers: true,
        is_spec_ready: true,
        is_dense_ready: false,
        spec_ceiling: 6,
        width_one: false,
        mask: None,
        block_digests: Arc::from([]),
        page_ids: Vec::new(),
    };
    let rank_reps = [DualModeRankReport {
        rank: 0,
        free_pages: 64,
        pages_per_rank: 128,
        page_tokens: PAGE_TOKENS,
        sharded_kv_host_vmm_blocked: true,
        ..Default::default()
    }];
    assert!(dm
        .cp_sharded_kv()
        .plan_decode_step(
            &rank_reps,
            W,
            PAGE_TOKENS,
            &[&rep],
            1,
            0,
            6,
            false,
            false,
            true,
            true,
        )
        .is_none());
    let err = serving
        .apply_enter_sharded_kv_decode(&mut host_epoch, &mut host_lives, W, &[(host_id, 8)])
        .unwrap_err();
    assert!(
        err.to_string().contains("Host-VMM"),
        "expected Host-VMM entry refusal, got: {err:#}"
    );
}

#[test]
fn four_rank_partial_reassembly_failure_rolls_back_leases_and_keeps_all_ranks_atomic() {
    const W: usize = 4;
    const PAGE_TOKENS: usize = 128;
    const LONG_PAGES: usize = 32; // 8 local pages per rank after sharding.
    const POOL_PAGES: usize = 64;

    let world = make_sharded_test_world(W);
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        W, 32,
    )));
    dm.cp_sharded_kv().install_menu(make_cp4_menu(4_096));

    let lane_id = dual_mode_lane_id(0, 88);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(W);
        for rank in 0..W {
            let world = Arc::clone(&world);
            let dm = Arc::clone(&dm);
            handles.push(scope.spawn(move || {
                let mut serving = crate::serve::sim4::sim::sim_serving(
                    &crate::serve::sim4::sim::SimConfig {
                        page_tokens: PAGE_TOKENS,
                        ..Default::default()
                    },
                    rank,
                    &world,
                );
                serving.page_tokens = PAGE_TOKENS;
                let pool = ember_core::PagePool::with_hygiene(
                    POOL_PAGES,
                    ember_core::KvHygiene::ReuseAsync,
                );
                serving.kv_pool = Some(pool.clone());
                let mut epoch = DualModeEpochState::new(Arc::clone(&dm), make_test_narrow_menu());

                let mut lives = Vec::new();
                let mut _clients = Vec::new();
                if rank == 0 {
                    let (mut l, c) =
                        make_test_live(&serving, 0, 88, vec![7u32; LONG_PAGES * PAGE_TOKENS]);
                    let lease = pool.lease(LONG_PAGES).unwrap();
                    l.pages = lease.pages().iter().map(|&p| p as i32).collect();
                    l.pool_lease = Some(lease);
                    lives.push(l);
                    _clients.push(c);
                } else {
                    let mut pages = Vec::with_capacity(LONG_PAGES);
                    let mut leases = Vec::with_capacity(LONG_PAGES);
                    for _ in 0..LONG_PAGES {
                        let l = pool.lease(1).unwrap();
                        pages.push(l.pages()[0] as i32);
                        leases.push(Some(l));
                    }
                    epoch.mirrors.insert(
                        lane_id,
                        LiveMirror {
                            state_slot: 0,
                            generation: 1,
                            ids: Arc::new(vec![7u32; LONG_PAGES * PAGE_TOKENS]),
                            sampling: ember_core::stage::Sampling::default(),
                            budget: 64,
                            eos_count: 1,
                            consumed_tokens: LONG_PAGES * PAGE_TOKENS,
                            pending_token: 9,
                            pages,
                            page_leases: leases,
                            pinned_blocks: Vec::new(),
                            prompt_blocks: Arc::from([]),
                            block_digests: Vec::new(),
                            grammar_mask: None,
                        },
                    );
                }

                // Enter sharded-KV decode (`in_use` drops 32 -> 8 on every rank).
                serving
                    .apply_enter_sharded_kv_decode(
                        &mut epoch,
                        &mut lives,
                        W,
                        &[(lane_id, LONG_PAGES)],
                    )
                    .unwrap();
                let sharded_pages_before: Vec<i32> = if rank == 0 {
                    lives[0].pages.clone()
                } else {
                    epoch.mirrors[&lane_id].pages.clone()
                };
                assert_eq!(sharded_pages_before.len(), LONG_PAGES / W);
                assert_eq!(pool.in_use(), LONG_PAGES / W);

                // Exhaust rank 2's pool so rank 2 fails destination allocation during
                // full Narrow reassembly while ranks 0, 1, 3 succeed locally!
                let _rank2_drain = (rank == 2).then(|| pool.lease(pool.free_pages()).unwrap());

                let res =
                    serving.apply_reassemble_sharded_kv(&mut epoch, &mut lives, &[lane_id], false);
                assert!(res.is_err(), "rank {rank} must fail when peer rank 2 OOMs");

                // Atomicity & zero-leak proof across ALL 4 ranks:
                assert!(
                    epoch.sharded_kv_lanes.contains_key(&lane_id),
                    "rank {rank} must keep epoch.sharded_kv_lanes intact on barrier failure"
                );
                if rank == 0 {
                    assert!(lives[0].sharded_kv_active);
                    assert_eq!(lives[0].pages, sharded_pages_before);
                    assert_eq!(pool.in_use(), LONG_PAGES / W);
                } else {
                    assert_eq!(epoch.mirrors[&lane_id].pages, sharded_pages_before);
                    if rank != 2 {
                        assert_eq!(
                            pool.in_use(),
                            LONG_PAGES / W,
                            "rank {rank} must release all fresh reassembly leases on rollback"
                        );
                    }
                }
            }));
        }
        for h in handles {
            h.join().expect("rank thread");
        }
    });
}

/// A mid-P2P copy failure during BAR1 reassembly must drain the reassembly
/// `p2p_stream` before releasing any freshly leased destination pages, then
/// roll back atomically across all ranks with zero leaked leases.
#[test]
fn four_rank_reassembly_mid_copy_failure_drains_p2p_stream_before_lease_rollback() {
    const W: usize = 4;
    const PAGE_TOKENS: usize = 128;
    const LONG_PAGES: usize = 32;
    const POOL_PAGES: usize = 64;

    let world = make_sharded_test_world(W);
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        W, 32,
    )));
    dm.cp_sharded_kv().install_menu(make_cp4_menu(4_096));

    for rank in 0..W {
        let base = ((rank as u64) + 1) << 36;
        dm.register_peer_memory(PeerRankMemory {
            rank,
            context: 0xC000 + rank as u64,
            kv_planes: vec![
                KvPlane {
                    va: base + 0x0100_0000,
                    page_bytes: 64,
                    pages: 128,
                    ..Default::default()
                },
                KvPlane {
                    va: base + 0x0200_0000,
                    page_bytes: 16,
                    pages: 128,
                    ..Default::default()
                },
            ],
            state_pool: PeerRowPool {
                base_va: base + 0x2000_0000,
                row_stride: 256,
                rows: 64,
            },
            state_block_rows: 1,
            histogram_pool: None,
        })
        .expect("register peer memory");
    }
    let table = dm.peer_memory_table().expect("peer table");
    let vram = Arc::new(MockVramPeerBackend::from_memory(&table));
    dm.install_test_backend(Arc::clone(&vram));
    // Rank 0 executes one successful copy op, then fails the second op while
    // the first P2P DMA is still queued on the reassembly stream.
    vram.fail_peer_copies_after(0, 1);

    let lane_id = dual_mode_lane_id(0, 89);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(W);
        for rank in 0..W {
            let world = Arc::clone(&world);
            let dm = Arc::clone(&dm);
            let vram = Arc::clone(&vram);
            handles.push(scope.spawn(move || {
                let mut serving = crate::serve::sim4::sim::sim_serving(
                    &crate::serve::sim4::sim::SimConfig {
                        page_tokens: PAGE_TOKENS,
                        ..Default::default()
                    },
                    rank,
                    &world,
                );
                serving.page_tokens = PAGE_TOKENS;
                let pool = ember_core::PagePool::with_hygiene(
                    POOL_PAGES,
                    ember_core::KvHygiene::ReuseAsync,
                );
                serving.kv_pool = Some(pool.clone());
                let mut epoch = DualModeEpochState::new(Arc::clone(&dm), make_test_narrow_menu());

                let mut lives = Vec::new();
                let mut _clients = Vec::new();
                if rank == 0 {
                    let (mut l, c) =
                        make_test_live(&serving, 0, 89, vec![7u32; LONG_PAGES * PAGE_TOKENS]);
                    let lease = pool.lease(LONG_PAGES).unwrap();
                    l.pages = lease.pages().iter().map(|&p| p as i32).collect();
                    l.pool_lease = Some(lease);
                    lives.push(l);
                    _clients.push(c);
                } else {
                    let mut pages = Vec::with_capacity(LONG_PAGES);
                    let mut leases = Vec::with_capacity(LONG_PAGES);
                    for _ in 0..LONG_PAGES {
                        let lease = pool.lease(1).unwrap();
                        pages.push(lease.pages()[0] as i32);
                        leases.push(Some(lease));
                    }
                    epoch.mirrors.insert(
                        lane_id,
                        LiveMirror {
                            state_slot: 0,
                            generation: 1,
                            ids: Arc::new(vec![7u32; LONG_PAGES * PAGE_TOKENS]),
                            sampling: ember_core::stage::Sampling::default(),
                            budget: 64,
                            eos_count: 1,
                            consumed_tokens: LONG_PAGES * PAGE_TOKENS,
                            pending_token: 9,
                            pages,
                            page_leases: leases,
                            pinned_blocks: Vec::new(),
                            prompt_blocks: Arc::from([]),
                            block_digests: Vec::new(),
                            grammar_mask: None,
                        },
                    );
                }

                serving
                    .apply_enter_sharded_kv_decode(
                        &mut epoch,
                        &mut lives,
                        W,
                        &[(lane_id, LONG_PAGES)],
                    )
                    .unwrap();
                let sharded_pages_before: Vec<i32> = if rank == 0 {
                    lives[0].pages.clone()
                } else {
                    epoch.mirrors[&lane_id].pages.clone()
                };

                let res =
                    serving.apply_reassemble_sharded_kv(&mut epoch, &mut lives, &[lane_id], false);
                let err = res.expect_err("rank 0 injected mid-copy failure must fail reassembly");
                if rank == 0 {
                    assert!(
                        format!("{err:#}").contains("injected peer copy failure on rank 0"),
                        "rank 0 must surface the injected copy error, got {err:#}"
                    );
                    assert!(
                        vram.peer_copy_count() >= 1,
                        "at least one P2P copy must have been enqueued before the failure"
                    );
                    assert!(
                        vram.stream_sync_count_for_rank(0) >= 1,
                        "rank 0 must drain its reassembly p2p_stream before releasing \
                         destination leases after a mid-copy failure"
                    );
                }
                assert!(
                    epoch.sharded_kv_lanes.contains_key(&lane_id),
                    "rank {rank} must keep sharded-KV state intact on reassembly failure"
                );
                if rank == 0 {
                    assert!(lives[0].sharded_kv_active);
                    assert_eq!(lives[0].pages, sharded_pages_before);
                } else {
                    assert_eq!(epoch.mirrors[&lane_id].pages, sharded_pages_before);
                }
                assert_eq!(
                    pool.in_use(),
                    LONG_PAGES / W,
                    "rank {rank} must release every fresh reassembly lease on rollback"
                );
            }));
        }
        for h in handles {
            h.join().expect("rank thread");
        }
    });
}

#[test]
fn sharded_kv_dual_checkpoint_suppression_infeasible_widen_hold_and_oom_graceful_retire() {
    use crate::contract_stage::dual_checkpoint::DualCheckpointSpec;

    const W: usize = 4;
    const PAGE_TOKENS: usize = 128;

    let world = make_sharded_test_world(W);
    let mut serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens: PAGE_TOKENS,
            ..Default::default()
        },
        0,
        &world,
    );
    serving.page_tokens = PAGE_TOKENS;
    let pool = ember_core::PagePool::with_hygiene(64, ember_core::KvHygiene::ReuseAsync);
    serving.kv_pool = Some(pool.clone());

    // 1. `publish_dual_checkpoint_early` and `publish_dual_checkpoint_final` MUST
    //    suppress publishing while `lane.sharded_kv_active == true` and cleanly
    //    release `secondary_slot` reservation!
    let (mut live, _client) = make_test_live(&serving, 0, 55, vec![9u32; 32 * PAGE_TOKENS]);
    let lease = pool.lease(8).unwrap();
    live.pages = lease.pages().iter().map(|&p| p as i32).collect();
    live.pool_lease = Some(lease);
    live.sharded_kv_active = true;
    live.cache_boundary = 32 * PAGE_TOKENS;
    serving.reserved_snapshots.insert(17);
    live.dual_checkpoint = Some(DualCheckpointSpec {
        prefix_len: 0,
        primary_boundary: 16 * PAGE_TOKENS,
        primary_slot: 16,
        secondary_boundary: 32 * PAGE_TOKENS,
        secondary_slot: 17,
    });
    assert_eq!(
        serving.publish_dual_checkpoint_early(&mut live),
        Some(false)
    );
    assert!(!serving.publish_dual_checkpoint_final(&mut live));
    assert!(live.dual_checkpoint.is_none());
    assert!(
        !serving.reserved_snapshots.contains(&17),
        "secondary snapshot reservation must be released when sharded_kv_active suppresses dual checkpoint"
    );

    // 2. Single-rank `page_table_width` overflow holds widen instead of forcing an
    //    impossible OOM/error-32 reassembly; `sharded_kv_exhausted_lanes` emits
    //    `RetireShardedKvOom` for graceful `finish_reason = "length"` retirement!
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        W, 32,
    )));
    let mut menu = make_cp4_menu(4_096);
    menu.single_rank_page_table_width = 128; // 16k single-rank reach; 32k sharded stream exceeds 1x!
    dm.cp_sharded_kv().install_menu(menu);
    let over_id = dual_mode_lane_id(0, 55);
    dm.cp_sharded_kv().mark_entered(&[over_id]);

    let make_reports = |exhausted_on_r2: bool| -> Vec<DualModeRankReport> {
        (0..W)
            .map(|r| {
                let mut rep = DualModeRankReport {
                    generation: 1,
                    rank: r,
                    active_pages: if r == 0 { 64 } else { 0 },
                    free_pages: 64,
                    pages_per_rank: 128,
                    page_tokens: PAGE_TOKENS,
                    lookahead_tokens: 16,
                    slot_capacity: 32,
                    deferred_joins: 64, // Burst would normally force `WidenImmediate`!
                    continuous: true,
                    narrow_menu: Arc::new(make_test_narrow_menu()),
                    sharded_kv_exhausted_lanes: if exhausted_on_r2 && r == 2 {
                        vec![over_id]
                    } else {
                        Vec::new()
                    },
                    ..Default::default()
                };
                if r == 0 {
                    rep.owned_lane_count = 1;
                    rep.lanes.push(DualModeLaneReport {
                        lane_id: over_id,
                        owner_rank: 0,
                        slot: 0,
                        narrow_slot: Some(0),
                        generation: 1,
                        consumed_tokens: 256 * PAGE_TOKENS, // 32k > 16k single-rank page_table_width!
                        pending_token: Some(7),
                        penalties_active: false,
                        sampling: None,
                        budget: 64,
                        eos_count: 1,
                        grammar_mask: None,
                        is_prefill: false,
                        next_narrow_prefill: None,
                        next_narrow_resume: None,
                        next_wide_prefill_graph: None,
                        mirrored_on_peers: true,
                        is_spec_ready: true,
                        is_dense_ready: false,
                        spec_ceiling: 16,
                        width_one: false,
                        mask: None,
                        block_digests: Arc::from([]),
                        page_ids: Vec::new(),
                    });
                }
                rep
            })
            .collect()
    };

    let reports_infeasible = make_reports(false);
    assert!(!dm
        .cp_sharded_kv()
        .reassembly_is_feasible(&reports_infeasible, W, PAGE_TOKENS, true));
    let epoch_sync = world.dp_ep_epoch_sync();
    std::thread::scope(|s| {
        let mut hs = Vec::new();
        for rep in reports_infeasible {
            let dm = Arc::clone(&dm);
            let es = Arc::clone(&epoch_sync);
            hs.push(s.spawn(move || dm.agree_step(rep.rank, rep, es).unwrap()));
        }
        for h in hs {
            let dec = h.join().unwrap();
            assert!(
                matches!(dec.as_ref(), DualModeStepDecision::NarrowSpeculative { verify_graph, .. } if verify_graph == "cp4_packed-verify1x16-drafts5-tokens16"),
                "infeasible >page_table_width reassembly must hold widen and keep draining on cp4_*, got {dec:?}"
            );
        }
    });

    // When rank 2 reports `sharded_kv_exhausted_lanes`, coordinator emits `RetireShardedKvOom`
    // and `apply_retire_sharded_kv_oom` cleanly retires the lane without aborting the world!
    let reports_oom = make_reports(true);
    std::thread::scope(|s| {
        let mut hs = Vec::new();
        for rep in reports_oom {
            let dm = Arc::clone(&dm);
            let es = Arc::clone(&epoch_sync);
            hs.push(s.spawn(move || dm.agree_step(rep.rank, rep, es).unwrap()));
        }
        for h in hs {
            let dec = h.join().unwrap();
            assert!(
                matches!(dec.as_ref(), DualModeStepDecision::RetireShardedKvOom { lane_ids, .. } if lane_ids == &[over_id]),
                "exhausted sharded lane must emit RetireShardedKvOom, got {dec:?}"
            );
        }
    });

    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), make_test_narrow_menu());
    epoch.sharded_kv_lanes.insert(
        over_id,
        ShardedKvLaneState {
            owner_rank: 0,
            group_size: W,
            logical_pages: 32,
            saved_owner_shared_prefix: Vec::new(),
        },
    );
    let mut lives = vec![live];
    let mut first_error = None;
    serving.apply_retire_sharded_kv_oom(&mut epoch, &mut lives, &[over_id], &mut first_error);
    assert!(first_error.is_none());
    assert!(lives.is_empty());
    assert!(epoch.sharded_kv_lanes.is_empty());
    assert!(!dm.cp_sharded_kv().has_active_lanes());
    assert_eq!(
        pool.in_use(),
        0,
        "retired sharded OOM lane must release all KV pages"
    );
}

fn make_test_mtp_sidecar(
    generation: i64,
    consumed: usize,
    vocab: u64,
) -> crate::mtp_serve::ServingLane {
    crate::mtp_serve::ServingLane {
        lane: ember_core::mtp::Lane::from_planning_state(
            generation,
            consumed,
            consumed,
            0,
            0,
            Some(42),
            None,
            false,
            Vec::new(),
            Some(3),
        ),
        limits: ember_core::mtp::Limits {
            max_new_tokens: 32,
            context_tokens: 4096,
            eos_ids: vec![1],
            eos: ember_core::mtp::EosPolicy::new(false, 0),
            lag_tokens: Some(0),
            vocab: vocab as u32,
        },
        host_stop: false,
        host_stopped: false,
        skipped: 0,
        force_width_one: false,
        ledger_committed: false,
        acceptance: Default::default(),
        forecast: Default::default(),
        survival: Default::default(),
    }
}

fn make_test_mtp_prefill_state(lane: &Live) -> Box<MtpPrefillState> {
    Box::new(MtpPrefillState {
        frame: ember_core::Frame {
            writes: Vec::new(),
            host: Vec::new(),
            launch_streams: Vec::new(),
            launches: 0,
            unresolved: Vec::new(),
        },
        local_launches: Default::default(),
        reports: Vec::new(),
        next: 0,
        last_prefill: 0,
        resume: lane.resume,
        slot: lane.slot,
        state_slot: lane.state_slot,
        execution_rows: 8,
        prompt_len: lane.ids.len(),
        budget: lane.budget,
        eos: lane.eos,
        host_stop: false,
        cache_boundary: 0,
        admission: None,
        first_token: -1,
        engram_rows: Vec::new(),
        prearmed: None,
        whole_ladder: true,
        cohort: 1,
        hit_refused: false,
        refusal: None,
        media: false,
        published: None,
        page_table_window_len: 0,
        virtual_transfers: Default::default(),
    })
}

fn make_vp_model_contract(
    vocab: u64,
    graphs: Vec<ember_core::GraphContract>,
) -> ember_core::ModelContract {
    ember_core::ModelContract {
        version: 6,
        vocabulary: vocab,
        vision: Default::default(),
        cache: ember_core::CacheContract {
            page_tokens: 128,
            page_tables: vec![ember_core::PageTableView {
                buffer: "page_tables".to_string(),
                page_offset: 0,
            }],
            regions: 1,
        },
        frontend: Default::default(),
        audio: None,
        graphs,
    }
}

#[test]
fn narrow_vp_sampling_gate_keeps_greedy_and_filtered_spec_lanes_wide_and_allows_unfiltered() {
    const VOCAB: u64 = 129_280;
    const W: usize = 4;
    let world = make_sharded_test_world(W);
    let policy = DualModePolicy::for_narrow_lanes(W, 32);
    let dm = Arc::new(DualModeWorldState::new(policy));
    dm.force_widen();

    let narrow_model = make_vp_model_contract(
        VOCAB,
        vec![
            make_spec_graph_contract("narrow-speculative1x1"),
            make_spec_graph_contract("narrow-packed-proposal1x6-drafts5"),
            make_spec_graph_contract("narrow-packed-verify1x16-drafts5-tokens6"),
            make_spec_graph_contract("narrow-packed-verify1x16-drafts5-tokens16"),
        ],
    );
    let narrow_cat_vp = match SpeculativeCatalog::classify_narrow(&narrow_model) {
        PackageEligibility::Eligible(cat) => {
            cat.with_sampler(crate::mtp_serve::SpecSampler::VocabularyUnfiltered)
        }
        other => panic!("expected Eligible narrow catalog, got {other:?}"),
    };

    let mut serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens: 128,
            ..Default::default()
        },
        0,
        &world,
    );
    serving.rank = 0;
    serving.contracts.model.vocabulary = VOCAB;
    serving.narrow_mtp_catalog = Some(narrow_cat_vp.clone());

    let unfiltered = ember_core::stage::Sampling {
        seed: 7,
        temperature: 1.0,
        top_p: 1.0,
        min_p: 0.0,
        repeat_penalty: 1.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        top_k: -1,
    };
    let mut greedy = unfiltered.clone();
    greedy.make_greedy();
    assert_eq!(greedy.top_k, 1);

    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), make_test_narrow_menu());

    // 1. Wide mode: unfiltered speculative lanes (top_k in {-1, 0, VOCAB}) may enter Narrow.
    for top_k in [-1i32, 0, VOCAB as i32] {
        let (mut live, _c) = make_test_live(&serving, 0, 10, vec![1; 32]);
        live.sampling = unfiltered.clone();
        live.sampling.top_k = top_k;
        live.mtp = Some(make_test_mtp_sidecar(1, 32, VOCAB));
        let mut lives = vec![live];
        let rep = serving
            .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
            .expect("wide unfiltered report");
        assert!(
            !rep.mask_requires_wide,
            "unfiltered top_k={top_k} must stay eligible for Narrow VP"
        );
    }

    // 2. Wide mode: `--greedy` (top_k=1), filtered top_k, top_p < 1, and min_p > 0
    //    must assert `mask_requires_wide` on speculative lanes (both `mtp` and `mtp_prefill`).
    let rejected_cases = [
        ("greedy", greedy.clone()),
        (
            "top_k=20",
            ember_core::stage::Sampling {
                top_k: 20,
                ..unfiltered.clone()
            },
        ),
        (
            "top_p=0.95",
            ember_core::stage::Sampling {
                top_p: 0.95,
                ..unfiltered.clone()
            },
        ),
        (
            "min_p=0.05",
            ember_core::stage::Sampling {
                min_p: 0.05,
                ..unfiltered.clone()
            },
        ),
    ];
    for (label, sampling) in &rejected_cases {
        let (mut live_decode, _c1) = make_test_live(&serving, 0, 11, vec![1; 32]);
        live_decode.sampling = sampling.clone();
        live_decode.mtp = Some(make_test_mtp_sidecar(1, 32, VOCAB));
        let mut lives = vec![live_decode];
        let rep = serving
            .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
            .expect("wide rejected decode report");
        assert!(
            rep.mask_requires_wide,
            "{label} decode lane must force Wide over Narrow VP"
        );

        let (mut live_prefill, _c2) = make_test_live(&serving, 0, 12, vec![1; 32]);
        live_prefill.sampling = sampling.clone();
        live_prefill.mtp_prefill = Some(make_test_mtp_prefill_state(&live_prefill));
        let mut lives = vec![live_prefill];
        let rep = serving
            .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
            .expect("wide rejected mtp_prefill report");
        assert!(
            rep.mask_requires_wide,
            "{label} mtp_prefill lane must force Wide over Narrow VP"
        );
    }

    // 3. Dense-only lanes (`mtp.is_none() && mtp_prefill.is_none()`) never execute the VP
    //    speculative verifier, so `--greedy` does not flip `mask_requires_wide`.
    let (mut dense_live, _c3) = make_test_live(&serving, 0, 13, vec![1; 32]);
    dense_live.sampling = greedy.clone();
    let mut lives = vec![dense_live];
    let dense_rep = serving
        .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
        .expect("dense report");
    assert!(
        !dense_rep.mask_requires_wide,
        "non-speculative dense lane must not be blocked by narrow_mtp_catalog VP sampler"
    );

    // 4. Narrow mode: an arriving `--greedy` speculative joiner must NOT be enrolled in
    //    `new_joins`, must assert `mask_requires_wide`, and must trigger `WidenImmediate`
    //    across the world instead of launching Narrow VP verify.
    let dm_narrow = Arc::new(DualModeWorldState::new(policy));
    assert_eq!(dm_narrow.active_mode(), ExecutionMode::Narrow);
    let mut narrow_epoch = DualModeEpochState::new(Arc::clone(&dm_narrow), make_test_narrow_menu());
    let (mut greedy_join, _c4) = make_test_live(&serving, 0, 14, vec![1; 32]);
    greedy_join.sampling = greedy.clone();
    greedy_join.mtp_prefill = Some(make_test_mtp_prefill_state(&greedy_join));
    let mut lives = vec![greedy_join];
    let r0_rep = serving
        .build_dual_mode_report(&mut narrow_epoch, &mut lives, 0, true, false, Vec::new())
        .expect("narrow greedy join report");
    assert!(
        r0_rep.mask_requires_wide,
        "Narrow mode greedy joiner must set mask_requires_wide"
    );
    assert!(
        r0_rep.new_joins.is_empty(),
        "Narrow mode greedy joiner must NOT enroll in new_joins"
    );

    let mut all_reps = vec![r0_rep];
    for r in 1..W {
        all_reps.push(DualModeRankReport {
            generation: 1,
            rank: r,
            free_pages: 64,
            pages_per_rank: 128,
            page_tokens: 128,
            slot_capacity: 32,
            continuous: true,
            narrow_menu: Arc::new(make_test_narrow_menu()),
            ..Default::default()
        });
    }
    let epoch_sync = world.dp_ep_epoch_sync();
    std::thread::scope(|s| {
        let mut hs = Vec::new();
        for rep in all_reps {
            let dm = Arc::clone(&dm_narrow);
            let es = Arc::clone(&epoch_sync);
            hs.push(s.spawn(move || dm.agree_step(rep.rank, rep, es).unwrap()));
        }
        for h in hs {
            let dec = h.join().unwrap();
            assert!(
                matches!(
                    dec.as_ref(),
                    DualModeStepDecision::WidenImmediate {
                        reason: TransitionReason::ToolMaskRequiresWide,
                        ..
                    }
                ),
                "Narrow mode must widen cleanly when a greedy lane arrives, got {dec:?}"
            );
        }
    });

    // 5. Narrow mode: an unfiltered speculative joiner enrolls cleanly; and when the narrow
    //    catalog uses `GatheredLogits`, even a `--greedy` joiner enrolls cleanly.
    let dm_narrow2 = Arc::new(DualModeWorldState::new(policy));
    assert_eq!(dm_narrow2.active_mode(), ExecutionMode::Narrow);
    let mut narrow_epoch2 =
        DualModeEpochState::new(Arc::clone(&dm_narrow2), make_test_narrow_menu());
    let (mut ok_join, _c5) = make_test_live(&serving, 0, 15, vec![1; 32]);
    ok_join.sampling = unfiltered.clone();
    ok_join.mtp_prefill = Some(make_test_mtp_prefill_state(&ok_join));
    let mut lives = vec![ok_join];
    let ok_rep = serving
        .build_dual_mode_report(&mut narrow_epoch2, &mut lives, 0, true, false, Vec::new())
        .expect("narrow unfiltered join report");
    assert!(!ok_rep.mask_requires_wide);
    assert_eq!(ok_rep.new_joins.len(), 1);

    serving.narrow_mtp_catalog =
        Some(narrow_cat_vp.with_sampler(crate::mtp_serve::SpecSampler::GatheredLogits));
    let (mut gathered_join, _c6) = make_test_live(&serving, 0, 16, vec![1; 32]);
    gathered_join.sampling = greedy;
    gathered_join.mtp_prefill = Some(make_test_mtp_prefill_state(&gathered_join));
    let mut lives = vec![gathered_join];
    let gathered_rep = serving
        .build_dual_mode_report(&mut narrow_epoch2, &mut lives, 0, true, false, Vec::new())
        .expect("narrow gathered greedy join report");
    assert!(!gathered_rep.mask_requires_wide);
    assert_eq!(gathered_rep.new_joins.len(), 1);
}

#[test]
fn cp4_sharded_kv_vp_sampling_gate_blocks_filtered_entry_even_when_narrow_is_gathered() {
    const VOCAB: u64 = 129_280;
    const PAGE_TOKENS: usize = 128;
    const W: usize = 4;

    let world = make_sharded_test_world(W);
    let policy = DualModePolicy::for_narrow_lanes(W, 32);
    let dm = Arc::new(DualModeWorldState::new(policy));
    dm.cp_sharded_kv()
        .install_menu(make_cp4_menu(4 * PAGE_TOKENS));
    assert_eq!(dm.active_mode(), ExecutionMode::Narrow);

    let narrow_model = make_vp_model_contract(
        VOCAB,
        vec![
            make_spec_graph_contract("narrow-speculative1x1"),
            make_spec_graph_contract("narrow-packed-proposal1x6-drafts5"),
            make_spec_graph_contract("narrow-packed-verify1x16-drafts5-tokens6"),
        ],
    );
    let cp_model = make_vp_model_contract(
        VOCAB,
        vec![
            make_spec_graph_contract("cp4_speculative1x1"),
            make_spec_graph_contract("cp4_packed-proposal1x6-drafts5"),
            make_spec_graph_contract("cp4_packed-verify1x16-drafts5-tokens16"),
        ],
    );
    let narrow_gathered = match SpeculativeCatalog::classify_narrow(&narrow_model) {
        PackageEligibility::Eligible(cat) => {
            cat.with_sampler(crate::mtp_serve::SpecSampler::GatheredLogits)
        }
        other => panic!("expected Eligible narrow catalog, got {other:?}"),
    };
    let cp_vp = match SpeculativeCatalog::classify_cp_decode(&cp_model, W) {
        PackageEligibility::Eligible(cat) => {
            cat.with_sampler(crate::mtp_serve::SpecSampler::VocabularyUnfiltered)
        }
        other => panic!("expected Eligible cp4 catalog, got {other:?}"),
    };

    let mut serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens: PAGE_TOKENS,
            ..Default::default()
        },
        0,
        &world,
    );
    serving.rank = 0;
    serving.page_tokens = PAGE_TOKENS;
    serving.contracts.model.vocabulary = VOCAB;
    serving.narrow_mtp_catalog = Some(narrow_gathered);
    serving.cp_decode_mtp_catalog = Some(cp_vp);

    let unfiltered = ember_core::stage::Sampling {
        seed: 7,
        temperature: 1.0,
        top_p: 1.0,
        min_p: 0.0,
        repeat_penalty: 1.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        top_k: -1,
    };
    let mut greedy = unfiltered.clone();
    greedy.make_greedy();

    let (mut live, _c) = make_test_live(&serving, 0, 21, vec![1; 8 * PAGE_TOKENS]);
    let lane_id = dual_mode_lane_id(0, live.lane_uid);
    live.pages = (0..8).collect();
    live.mtp = Some(make_test_mtp_sidecar(1, 8 * PAGE_TOKENS, VOCAB));

    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), make_test_narrow_menu());
    epoch.enrolled_lanes.insert(lane_id);
    epoch.mirrored_lanes.insert(lane_id);
    epoch.narrow_slots_by_lane.insert(lane_id, 0);

    // 1. Greedy lane: Narrow Gathered allows it, but CP4 VP blocks sharded-KV entry.
    live.sampling = greedy.clone();
    let mut lives = vec![live];
    let greedy_rep = serving
        .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
        .expect("cp4 greedy report");
    assert!(!greedy_rep.mask_requires_wide);
    assert!(
        greedy_rep.sharded_kv_host_vmm_blocked,
        "CP4 VP sampler must block greedy speculative lane from sharded-KV entry"
    );
    let rank_reps = [greedy_rep.clone()];
    let lane_refs: Vec<&DualModeLaneReport> = greedy_rep.lanes.iter().collect();
    assert_eq!(
        dm.cp_sharded_kv()
            .effective_narrow_fleet_pages(&rank_reps, W, PAGE_TOKENS, 0, 8),
        8,
        "blocked CP4 sampling must not discount narrow fleet pages"
    );
    assert!(
        dm.cp_sharded_kv()
            .plan_decode_step(
                &rank_reps,
                W,
                PAGE_TOKENS,
                &lane_refs,
                1,
                0,
                16,
                false,
                false,
                false,
                greedy_rep.sharded_kv_host_vmm_blocked,
            )
            .is_none(),
        "blocked CP4 sampling must refuse EnterShardedKvDecode"
    );

    // 2. Unfiltered lane: CP4 VP allows sharded-KV entry (`EnterShardedKvDecode`).
    lives[0].sampling = unfiltered;
    let ok_rep = serving
        .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
        .expect("cp4 unfiltered report");
    assert!(!ok_rep.mask_requires_wide);
    assert!(!ok_rep.sharded_kv_host_vmm_blocked);
    let ok_rank_reps = [ok_rep.clone()];
    let ok_lane_refs: Vec<&DualModeLaneReport> = ok_rep.lanes.iter().collect();
    assert!(
        matches!(
            dm.cp_sharded_kv().plan_decode_step(
                &ok_rank_reps,
                W,
                PAGE_TOKENS,
                &ok_lane_refs,
                1,
                0,
                16,
                false,
                false,
                false,
                ok_rep.sharded_kv_host_vmm_blocked,
            ),
            Some(crate::dual_mode::sharded_kv::CpShardedDecodeAction::Enter { group_size: 4, .. })
        ),
        "unfiltered speculative lane must enter CP4 sharded-KV decode"
    );

    // 3. Dense lane with `--greedy` is not blocked by `cp_decode_mtp_catalog`.
    lives[0].mtp = None;
    lives[0].sampling = greedy;
    assert!(
        !serving.any_narrow_lane_blocks_cp_sharded_kv_sampling(&lives),
        "dense lane must not be blocked by cp_decode_mtp_catalog VP sampler"
    );
}

/// Build a streaming [`Live`] whose background [`StreamOut`] writer has already
/// exited on `BrokenPipe`, with one unpublished token and `owes_publication()`
/// armed — deterministically triggering `cancel_gone_lane` (`done = true`,
/// `gone = true`) the instant `settle_narrow_owed_publications` runs.
fn arm_disconnected_owed_publication(live: &mut Live) {
    let mut writer = crate::serve::stream::StreamOut::spawn_with(4, |_| {
        Err(std::io::Error::new(
            std::io::ErrorKind::BrokenPipe,
            "peer closed",
        ))
    });
    writer
        .send_frame(b"data: priming\n\n".to_vec())
        .expect("prime writer");
    writer.wait_until_retired();
    assert!(writer.failed(), "primed writer must be retired with error");
    live.streaming = true;
    live.chunk.id = format!("chatcmpl-gone-{:x}", live.lane_uid);
    live.chunk.created = 1;
    live.out.push(3);
    live.sink.set_writer(writer);
    live.sink.owe_publication();
    assert!(live.sink.owes_publication());
    assert!(!live.done && !live.gone);
}

/// Regression for the `03d93e12` world abort (`0x1000000003da0`):
/// Rank 1's live streaming lane owes a deferred narrow SSE publication whose
/// client disconnected (`BrokenPipe`). All 4 ranks agree on
/// `EnterShardedKvDecode` via `dual_mode_step_turn`. Settling owed publications
/// *after* `apply_enter_sharded_kv_decode` must avoid the missing-lane world
/// abort, complete the 1/4 shard drop on all 4 ranks, mark Rank 1's lane
/// `done && gone` with `0x1000000003da0` queued in `deferred_retired_lanes`,
/// and retire owner + all 3 follower sharded mirrors cleanly on the next turn
/// with 0 leaked KV pages.
#[test]
fn enter_sharded_kv_decode_owed_pub_disconnect_does_not_world_abort_and_retires_cleanly() {
    const W: usize = 4;
    const PAGE_TOKENS: usize = 128;
    const INIT_PAGES: usize = 128; // 16,384 tokens
    const OWNER_RANK: usize = 1;
    const LANE_UID: u64 = 0x3da0;
    const NARROW_SLOT: usize = 3;

    let world = make_sharded_test_world(W);
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        W, 32,
    )));
    dm.cp_sharded_kv().install_menu(make_cp4_menu(4_096));

    let plane_sizes = [64u64, 16u64];
    for r in 0..W {
        let base = ((r as u64) + 1) << 36;
        let kv_planes = plane_sizes
            .iter()
            .enumerate()
            .map(|(p, &sz)| KvPlane {
                va: base + ((p as u64) + 1) * 0x0100_0000,
                page_bytes: sz,
                pages: 512,
                ..Default::default()
            })
            .collect();
        dm.register_peer_memory(PeerRankMemory {
            rank: r,
            context: 0xC000 + r as u64,
            kv_planes,
            state_pool: PeerRowPool {
                base_va: base + 0x2000_0000,
                row_stride: 256,
                rows: 64,
            },
            state_block_rows: 1,
            histogram_pool: None,
        })
        .expect("register peer memory");
    }
    let table = dm.peer_memory_table().expect("peer table");
    let vram = Arc::new(MockVramPeerBackend::from_memory(&table));
    dm.install_test_backend(Arc::clone(&vram));

    let lane_id = dual_mode_lane_id(OWNER_RANK, LANE_UID);
    assert_eq!(lane_id, 0x1000000003da0);
    let narrow_menu = Arc::new(make_test_narrow_menu());

    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for rank in 0..W {
            let world = Arc::clone(&world);
            let dm = Arc::clone(&dm);
            let narrow_menu = Arc::clone(&narrow_menu);
            handles.push(scope.spawn(move || {
                let mut serving = crate::serve::sim4::sim::sim_serving(
                    &crate::serve::sim4::sim::SimConfig {
                        page_tokens: PAGE_TOKENS,
                        ..Default::default()
                    },
                    rank,
                    &world,
                );
                serving.page_tokens = PAGE_TOKENS;
                serving.mtp_policy.draft_tokens = 5;
                let pool =
                    ember_core::PagePool::with_hygiene(512, ember_core::KvHygiene::ReuseAsync);
                serving.kv_pool = Some(pool.clone());

                let mut epoch = DualModeEpochState::new(Arc::clone(&dm), (*narrow_menu).clone());
                let mut lives: Vec<Live> = Vec::new();

                if rank == OWNER_RANK {
                    let lease = pool.lease(INIT_PAGES).expect("owner lease");
                    let pages: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
                    let (mut lane, _client) = make_test_live(
                        &serving,
                        NARROW_SLOT as i64,
                        LANE_UID,
                        vec![11u32; INIT_PAGES * PAGE_TOKENS],
                    );
                    lane.pages = pages;
                    lane.pool_lease = Some(lease);
                    lane.mtp = Some(make_test_mtp_sidecar(
                        1,
                        INIT_PAGES * PAGE_TOKENS,
                        serving.contracts.model.vocabulary.max(32),
                    ));
                    arm_disconnected_owed_publication(&mut lane);
                    lives.push(lane);
                    epoch.narrow_slots_by_lane.insert(lane_id, NARROW_SLOT);
                    epoch.enrolled_lanes.insert(lane_id);
                    epoch.mirrored_lanes.insert(lane_id);
                } else {
                    let mut pages = Vec::with_capacity(INIT_PAGES);
                    let mut leases = Vec::with_capacity(INIT_PAGES);
                    for _ in 0..INIT_PAGES {
                        let l = pool.lease(1).expect("follower lease");
                        pages.push(l.pages()[0] as i32);
                        leases.push(Some(l));
                    }
                    epoch.mirrors.insert(
                        lane_id,
                        LiveMirror {
                            state_slot: NARROW_SLOT as i64,
                            generation: 1,
                            ids: Arc::new(vec![11u32; INIT_PAGES * PAGE_TOKENS]),
                            sampling: ember_core::stage::Sampling::default(),
                            budget: 256,
                            eos_count: 1,
                            consumed_tokens: INIT_PAGES * PAGE_TOKENS,
                            pending_token: 42,
                            pages,
                            page_leases: leases,
                            pinned_blocks: Vec::new(),
                            prompt_blocks: Arc::from([]),
                            block_digests: Vec::new(),
                            grammar_mask: None,
                        },
                    );
                }

                let (_tx, work) = std::sync::mpsc::channel();
                let mut queue = crate::admission::Queue::new();
                let mut trace_step = 0i64;
                let mut first_error = None;

                // Turn 1: Agree `EnterShardedKvDecode`, enter sharded KV without
                // aborting, then settle the owed `BrokenPipe` publication.
                let ctrl1 = serving
                    .dual_mode_step_turn(
                        &world,
                        &mut epoch,
                        &mut lives,
                        0,
                        true,
                        &mut trace_step,
                        &mut first_error,
                        &work,
                        &mut queue,
                    )
                    .expect("EnterShardedKvDecode must not world-abort on owed BrokenPipe");
                assert!(matches!(ctrl1, DualModeLoopControl::ContinueLoop));
                assert!(first_error.is_none());
                assert!(world.abort_reason().is_none());
                assert_eq!(
                    pool.in_use(),
                    INIT_PAGES / W,
                    "rank {rank} must drop 3/4 KV pages cleanly on EnterShardedKvDecode"
                );
                assert!(epoch.sharded_kv_lanes.contains_key(&lane_id));
                if rank == OWNER_RANK {
                    assert!(lives[0].sharded_kv_active);
                    assert!(!lives[0].sink.owes_publication());
                    assert!(lives[0].done && lives[0].gone);
                    assert!(epoch.deferred_retired_lanes.contains(&lane_id));
                    // Emulate next wave's `settle_and_grow_dp_ep_lanes` -> `sweep_done_lanes`.
                    serving.sweep_done_lanes(&mut lives, &mut first_error);
                    assert!(first_error.is_none());
                    assert!(lives.is_empty());
                    assert_eq!(pool.in_use(), 0, "owner 1/4 shard pages must be freed");
                }

                // Turn 2: Owner reports `retired_lanes`, peers prune sharded mirrors,
                // world finishes cleanly with 0 leaked pages across all 4 ranks.
                let ctrl2 = serving
                    .dual_mode_step_turn(
                        &world,
                        &mut epoch,
                        &mut lives,
                        0,
                        true,
                        &mut trace_step,
                        &mut first_error,
                        &work,
                        &mut queue,
                    )
                    .expect("post-cancel retirement turn must succeed");
                assert!(matches!(ctrl2, DualModeLoopControl::BreakDone));
                assert!(first_error.is_none());
                assert!(world.abort_reason().is_none());
                assert!(epoch.mirrors.is_empty());
                assert!(epoch.sharded_kv_lanes.is_empty());
                assert_eq!(
                    pool.in_use(),
                    0,
                    "rank {rank} must have 0 leaked KV pages after sharded retirement"
                );
                assert!(
                    pool.verify_all(std::iter::empty::<ember_core::PageTagCheck>())
                        .is_empty(),
                    "pool invariants"
                );
            }));
        }
        for h in handles {
            h.join().expect("rank thread");
        }
    });
    assert!(!dm.cp_sharded_kv().has_active_lanes());
}

/// Regression for the sibling `ReassembleShardedKv` + `WidenImmediate` race:
/// a sharded-KV lane owes a deferred SSE publication on a `BrokenPipe` socket
/// when a C256 join burst forces `ReassembleShardedKv { widen_only: true,
/// then_widen_reason: Some(_) }`. Settling after the transition must keep BAR1
/// P2P reassembly lockstep, sweep the disconnected owner lane before Wide
/// resumes, leave `deferred_retired_lanes` clean, and leak 0 KV pages.
#[test]
fn reassemble_sharded_kv_and_widen_owed_pub_disconnect_does_not_world_abort() {
    const W: usize = 4;
    const PAGE_TOKENS: usize = 128;
    const INIT_PAGES: usize = 128;
    const OWNER_RANK: usize = 1;
    const LANE_UID: u64 = 0x3da1;
    const NARROW_SLOT: usize = 2;

    let world = make_sharded_test_world(W);
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        W, 32,
    )));
    dm.cp_sharded_kv().install_menu(make_cp4_menu(4_096));

    let plane_sizes = [64u64, 16u64];
    for r in 0..W {
        let base = ((r as u64) + 1) << 36;
        let kv_planes = plane_sizes
            .iter()
            .enumerate()
            .map(|(p, &sz)| KvPlane {
                va: base + ((p as u64) + 1) * 0x0100_0000,
                page_bytes: sz,
                pages: 512,
                ..Default::default()
            })
            .collect();
        dm.register_peer_memory(PeerRankMemory {
            rank: r,
            context: 0xC000 + r as u64,
            kv_planes,
            state_pool: PeerRowPool {
                base_va: base + 0x2000_0000,
                row_stride: 256,
                rows: 64,
            },
            state_block_rows: 1,
            histogram_pool: None,
        })
        .expect("register peer memory");
    }
    let table = dm.peer_memory_table().expect("peer table");
    let vram = Arc::new(MockVramPeerBackend::from_memory(&table));
    dm.install_test_backend(Arc::clone(&vram));

    let lane_id = dual_mode_lane_id(OWNER_RANK, LANE_UID);
    let narrow_menu = Arc::new(make_test_narrow_menu());

    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for rank in 0..W {
            let world = Arc::clone(&world);
            let dm = Arc::clone(&dm);
            let narrow_menu = Arc::clone(&narrow_menu);
            handles.push(scope.spawn(move || {
                let mut serving = crate::serve::sim4::sim::sim_serving(
                    &crate::serve::sim4::sim::SimConfig {
                        page_tokens: PAGE_TOKENS,
                        ..Default::default()
                    },
                    rank,
                    &world,
                );
                serving.page_tokens = PAGE_TOKENS;
                serving.mtp_policy.draft_tokens = 5;
                let pool =
                    ember_core::PagePool::with_hygiene(512, ember_core::KvHygiene::ReuseAsync);
                serving.kv_pool = Some(pool.clone());

                let mut epoch = DualModeEpochState::new(Arc::clone(&dm), (*narrow_menu).clone());
                let mut lives: Vec<Live> = Vec::new();

                if rank == OWNER_RANK {
                    let lease = pool.lease(INIT_PAGES).expect("owner lease");
                    let pages: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
                    let (mut lane, _client) = make_test_live(
                        &serving,
                        NARROW_SLOT as i64,
                        LANE_UID,
                        vec![11u32; INIT_PAGES * PAGE_TOKENS],
                    );
                    lane.pages = pages;
                    lane.pool_lease = Some(lease);
                    lane.mtp = Some(make_test_mtp_sidecar(
                        1,
                        INIT_PAGES * PAGE_TOKENS,
                        serving.contracts.model.vocabulary.max(32),
                    ));
                    lives.push(lane);
                    epoch.narrow_slots_by_lane.insert(lane_id, NARROW_SLOT);
                    epoch.enrolled_lanes.insert(lane_id);
                    epoch.mirrored_lanes.insert(lane_id);
                } else {
                    let mut pages = Vec::with_capacity(INIT_PAGES);
                    let mut leases = Vec::with_capacity(INIT_PAGES);
                    for _ in 0..INIT_PAGES {
                        let l = pool.lease(1).expect("follower lease");
                        pages.push(l.pages()[0] as i32);
                        leases.push(Some(l));
                    }
                    epoch.mirrors.insert(
                        lane_id,
                        LiveMirror {
                            state_slot: NARROW_SLOT as i64,
                            generation: 1,
                            ids: Arc::new(vec![11u32; INIT_PAGES * PAGE_TOKENS]),
                            sampling: ember_core::stage::Sampling::default(),
                            budget: 256,
                            eos_count: 1,
                            consumed_tokens: INIT_PAGES * PAGE_TOKENS,
                            pending_token: 42,
                            pages,
                            page_leases: leases,
                            pinned_blocks: Vec::new(),
                            prompt_blocks: Arc::from([]),
                            block_digests: Vec::new(),
                            grammar_mask: None,
                        },
                    );
                }

                let (_tx, work) = std::sync::mpsc::channel();
                let mut queue = crate::admission::Queue::new();
                let mut trace_step = 0i64;
                let mut first_error = None;

                // Turn 1: Enter sharded-KV decode normally while still connected.
                let ctrl1 = serving
                    .dual_mode_step_turn(
                        &world,
                        &mut epoch,
                        &mut lives,
                        0,
                        true,
                        &mut trace_step,
                        &mut first_error,
                        &work,
                        &mut queue,
                    )
                    .expect("EnterShardedKvDecode");
                assert!(matches!(ctrl1, DualModeLoopControl::ContinueLoop));
                assert_eq!(pool.in_use(), INIT_PAGES / W);

                // Client disconnects with an owed deferred publication right before
                // a C256 burst forces `ReassembleShardedKv` + `WidenImmediate`.
                if rank == OWNER_RANK {
                    arm_disconnected_owed_publication(&mut lives[0]);
                }

                // Turn 2: `deferred_joins_len = 64` forces Widen -> intercepted by
                // `ReassembleShardedKv { widen_only: true, then_widen_reason: Some(_) }`.
                let ctrl2 = serving
                    .dual_mode_step_turn(
                        &world,
                        &mut epoch,
                        &mut lives,
                        64,
                        true,
                        &mut trace_step,
                        &mut first_error,
                        &work,
                        &mut queue,
                    )
                    .expect("ReassembleShardedKv + WidenImmediate must not world-abort");
                assert!(matches!(ctrl2, DualModeLoopControl::RunWideStep));
                assert!(first_error.is_none());
                assert!(world.abort_reason().is_none());
                assert!(epoch.mirrors.is_empty());
                assert!(epoch.sharded_kv_lanes.is_empty());
                assert!(
                    epoch.deferred_retired_lanes.is_empty(),
                    "widening after ReassembleShardedKv must not leave stale deferred_retired_lanes"
                );
                if rank == OWNER_RANK {
                    assert!(
                        lives.is_empty(),
                        "cancelled owner lane must be swept immediately before entering Wide"
                    );
                }
                assert_eq!(
                    pool.in_use(),
                    0,
                    "rank {rank} must release all KV pages after reassembly + cancel sweep"
                );
                assert!(
                    pool.verify_all(std::iter::empty::<ember_core::PageTagCheck>())
                        .is_empty(),
                    "pool invariants"
                );
            }));
        }
        for h in handles {
            h.join().expect("rank thread");
        }
    });
}

/// Regression for sibling `NarrowDecode` + `collect_narrow_cohort_stage_data` +
/// `RetireShardedKvOom` when `settle_narrow_owed_publications` cancels a lane
/// between `agree_step` and `apply_dual_mode_step_decision`:
/// 1. `collect_narrow_cohort_stage_data` resolves a just-cancelled (`done && gone`)
///    owned cohort lane instead of aborting the world.
/// 2. Full 4-rank `NarrowDecode` (`dual_mode_step_turn`) settles owed `BrokenPipe`
///    before `run_narrow_decode_step`, broadcasts `finished: true` via
///    `append_deferred_retired_outcomes` so all 3 peer mirrors retire immediately,
///    and sweeps the cancelled owner lane with 0 leaked pages.
/// 3. `apply_retire_sharded_kv_oom` sweeps an already-cancelled (`done && gone`)
///    owned lane without overwriting its offline cancellation detail.
#[test]
fn narrow_decode_and_retire_oom_handle_owed_pub_disconnect_without_world_abort() {
    const W: usize = 4;
    const PAGE_TOKENS: usize = 128;
    const INIT_PAGES: usize = 4;
    const OWNER_RANK: usize = 1;
    const LANE_UID: u64 = 0x3da2;
    const NARROW_SLOT: usize = 1;

    let world = make_sharded_test_world(W);
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        W, 32,
    )));
    let lane_id = dual_mode_lane_id(OWNER_RANK, LANE_UID);
    let narrow_menu = Arc::new(NarrowGraphMenu {
        dense_graphs: vec![(1, "narrow-decode1".to_string())],
        ..Default::default()
    });

    // 1. Direct `collect_narrow_cohort_stage_data` + `apply_retire_sharded_kv_oom`
    //    defense-in-depth checks on a `done && gone` owned lane.
    {
        let mut s = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens: PAGE_TOKENS,
                ..Default::default()
            },
            OWNER_RANK,
            &world,
        );
        s.page_tokens = PAGE_TOKENS;
        let pool = ember_core::PagePool::with_hygiene(64, ember_core::KvHygiene::ReuseAsync);
        s.kv_pool = Some(pool.clone());
        let mut epoch = DualModeEpochState::new(Arc::clone(&dm), (*narrow_menu).clone());
        let lease = pool.lease(INIT_PAGES).expect("lease");
        let (mut lane, _client) = make_test_live(
            &s,
            NARROW_SLOT as i64,
            LANE_UID,
            vec![7u32; INIT_PAGES * PAGE_TOKENS],
        );
        lane.pages = lease.pages().iter().map(|&p| p as i32).collect();
        lane.pool_lease = Some(lease);
        lane.done = true;
        lane.gone = true;
        lane.stopped = true;
        lane.finish_detail = None;
        let mut lives = vec![lane];

        let cohort = [crate::dual_mode::live::NarrowCohortSlot {
            lane_id,
            owner_rank: OWNER_RANK,
            narrow_slot: NARROW_SLOT,
            desired_tokens: 1,
            width_one: false,
            mask: None,
        }];
        let (rows, _, _) = s
            .collect_narrow_cohort_stage_data(&epoch, &lives, &cohort)
            .expect("collect_narrow_cohort_stage_data must tolerate post-agree_step gone lane");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].narrow_slot, NARROW_SLOT);

        let mut first_error = None;
        s.apply_retire_sharded_kv_oom(&mut epoch, &mut lives, &[lane_id], &mut first_error);
        assert!(first_error.is_none());
        assert!(
            lives.is_empty(),
            "RetireShardedKvOom must sweep an already-cancelled owned lane immediately"
        );
        assert_eq!(pool.in_use(), 0);
    }

    // 2. Full 4-rank `dual_mode_step_turn` on `NarrowDecode` with an owed `BrokenPipe`.
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for rank in 0..W {
            let world = Arc::clone(&world);
            let dm = Arc::clone(&dm);
            let narrow_menu = Arc::clone(&narrow_menu);
            handles.push(scope.spawn(move || {
                let mut serving = crate::serve::sim4::sim::sim_serving(
                    &crate::serve::sim4::sim::SimConfig {
                        page_tokens: PAGE_TOKENS,
                        ..Default::default()
                    },
                    rank,
                    &world,
                );
                serving.generation = 1;
                serving.page_tokens = PAGE_TOKENS;
                let pool =
                    ember_core::PagePool::with_hygiene(64, ember_core::KvHygiene::ReuseAsync);
                serving.kv_pool = Some(pool.clone());

                let mut epoch = DualModeEpochState::new(Arc::clone(&dm), (*narrow_menu).clone());
                let mut lives: Vec<Live> = Vec::new();
                if rank == OWNER_RANK {
                    let lease = pool.lease(INIT_PAGES).expect("owner lease");
                    let (mut lane, _client) = make_test_live(
                        &serving,
                        NARROW_SLOT as i64,
                        LANE_UID,
                        vec![7u32; INIT_PAGES * PAGE_TOKENS],
                    );
                    lane.pages = lease.pages().iter().map(|&p| p as i32).collect();
                    lane.pool_lease = Some(lease);
                    lane.pending = 42;
                    arm_disconnected_owed_publication(&mut lane);
                    lives.push(lane);
                    epoch.narrow_slots_by_lane.insert(lane_id, NARROW_SLOT);
                    epoch.enrolled_lanes.insert(lane_id);
                    epoch.mirrored_lanes.insert(lane_id);
                } else {
                    let mut pages = Vec::with_capacity(INIT_PAGES);
                    let mut leases = Vec::with_capacity(INIT_PAGES);
                    for _ in 0..INIT_PAGES {
                        let l = pool.lease(1).expect("follower lease");
                        pages.push(l.pages()[0] as i32);
                        leases.push(Some(l));
                    }
                    epoch.mirrors.insert(
                        lane_id,
                        LiveMirror {
                            state_slot: NARROW_SLOT as i64,
                            generation: 1,
                            ids: Arc::new(vec![7u32; INIT_PAGES * PAGE_TOKENS]),
                            sampling: ember_core::stage::Sampling::default(),
                            budget: 256,
                            eos_count: 1,
                            consumed_tokens: INIT_PAGES * PAGE_TOKENS,
                            pending_token: 42,
                            pages,
                            page_leases: leases,
                            pinned_blocks: Vec::new(),
                            prompt_blocks: Arc::from([]),
                            block_digests: Vec::new(),
                            grammar_mask: None,
                        },
                    );
                }

                let (_tx, work) = std::sync::mpsc::channel();
                let mut queue = crate::admission::Queue::new();
                let mut trace_step = 0i64;
                let mut first_error = None;

                let hooks = crate::serve::sim4::Hooks {
                    world: Arc::clone(&world),
                    rank,
                    ordinal: 0,
                    launches: Arc::new(std::sync::Mutex::new(Vec::new())),
                    prefill_delay: std::time::Duration::ZERO,
                    decode_delay: Arc::new(|_| std::time::Duration::ZERO),
                    refuse_next_state: std::cell::Cell::new(false),
                    perturbation: None,
                    perturb_calls: std::cell::Cell::new(0),
                    perturb_fired: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                };
                let ctrl = crate::serve::sim4::with_hooks(hooks, || {
                    serving
                        .dual_mode_step_turn(
                            &world,
                            &mut epoch,
                            &mut lives,
                            0,
                            true,
                            &mut trace_step,
                            &mut first_error,
                            &work,
                            &mut queue,
                        )
                        .expect("NarrowDecode must survive post-agree_step owed BrokenPipe")
                });
                assert!(matches!(ctrl, DualModeLoopControl::ContinueLoop));
                assert!(first_error.is_none());
                assert!(world.abort_reason().is_none());
                assert!(
                    epoch.mirrors.is_empty(),
                    "rank {rank} peer mirror must retire on the same NarrowDecode exchange_outcomes"
                );
                assert!(
                    epoch.deferred_retired_lanes.is_empty(),
                    "deferred_retired_lanes must be drained into exchange_outcomes"
                );
                if rank == OWNER_RANK {
                    assert!(
                        lives.is_empty(),
                        "owner must sweep disconnected lane after NarrowDecode"
                    );
                }
                assert_eq!(pool.in_use(), 0, "rank {rank} must leak 0 KV pages");
                assert!(
                    pool.verify_all(std::iter::empty::<ember_core::PageTagCheck>())
                        .is_empty(),
                    "pool invariants"
                );
            }));
        }
        for h in handles {
            h.join().expect("rank thread");
        }
    });
}

#[test]
fn owed_publication_timing_defers_lockstep_transitions_after_decision() {
    use super::super::dispatch::{owed_publication_timing, OwedPublicationTiming};
    let dummy_fp = ember_cuda::BatchFingerprint::unshaped();
    assert_eq!(
        owed_publication_timing(&DualModeStepDecision::NarrowSpeculative {
            generation: 1,
            world_step: 1,
            proposal_graph: None,
            verify_graph: String::new(),
            cohort: Vec::new(),
            total_rows: 0,
            bypass_midpoint: false,
            fingerprint: dummy_fp,
        }),
        OwedPublicationTiming::DeferToSpecShadow
    );
    assert_eq!(
        owed_publication_timing(&DualModeStepDecision::EnterShardedKvDecode {
            generation: 1,
            world_step: 1,
            group_size: 4,
            entries: Vec::new(),
        }),
        OwedPublicationTiming::AfterDecision
    );
    assert_eq!(
        owed_publication_timing(&DualModeStepDecision::ReassembleShardedKv {
            generation: 1,
            world_step: 1,
            lane_ids: Vec::new(),
            widen_only: true,
            then_widen_reason: None,
        }),
        OwedPublicationTiming::AfterDecision
    );
    assert_eq!(
        owed_publication_timing(&DualModeStepDecision::NarrowDecode {
            generation: 1,
            world_step: 1,
            graph: String::new(),
            cohort: Vec::new(),
            fingerprint: dummy_fp,
        }),
        OwedPublicationTiming::BeforeDecision
    );
    assert_eq!(
        owed_publication_timing(&DualModeStepDecision::RetireShardedKvOom {
            generation: 1,
            world_step: 1,
            lane_ids: Vec::new(),
        }),
        OwedPublicationTiming::BeforeDecision
    );
}
