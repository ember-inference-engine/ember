use super::*;
use std::io::Read;
use std::net::{TcpListener, TcpStream};

use crate::dp_ep_router::DpRankAssigner;
use crate::dual_mode::rebalance::WideRebalanceReason;
use crate::dual_mode::transfer::test_vram::MockVramPeerBackend;
use crate::dual_mode::transfer::{PeerRankMemory, PeerRowPool};
use crate::dual_mode::DEFAULT_PAGE_TOKENS;
use crate::serve::tests::test_live;
use crate::session::KvPlane;

fn test_digest(seed: u64) -> BlockDigest {
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&seed.to_le_bytes());
    out[8..].copy_from_slice(&(seed ^ 0x55AA_33CC_9911_77EE).to_le_bytes());
    out
}

fn loopback_pair() -> (TcpStream, TcpStream) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let client = TcpStream::connect(addr).expect("connect loopback");
    let (server, _) = listener.accept().expect("accept loopback");
    client
        .set_read_timeout(Some(Duration::from_secs(2)))
        .expect("client timeout");
    (server, client)
}

fn make_4rank_memory() -> PeerMemoryTable {
    let ranks = (0..4)
        .map(|r| {
            let base = ((r + 1) as u64) << 40;
            let kv_planes = (0..8u64)
                .map(|p| KvPlane {
                    va: base + (p + 1) * 0x0100_0000,
                    page_bytes: 256,
                    pages: 64,
                    ..Default::default()
                })
                .collect();
            PeerRankMemory {
                rank: r,
                context: (r + 1) as u64,
                kv_planes,
                state_pool: PeerRowPool {
                    base_va: base + 0x2000_0000,
                    row_stride: 2048,
                    rows: 32,
                },
                state_block_rows: 1,
                histogram_pool: Some(PeerRowPool {
                    base_va: base + 0x3000_0000,
                    row_stride: 512,
                    rows: 16,
                }),
            }
        })
        .collect();
    PeerMemoryTable::new(ranks).expect("4-rank PeerMemoryTable")
}

fn dp4_contract() -> ember_core::ParallelismContract {
    ember_core::ParallelismContract::dp_ep(
        4,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpExpertLayout::Interleaved,
        false,
    )
    .expect("dp4 contract")
}

#[test]
fn dp_rank_assigner_migration_accounting_is_exact_under_both_drop_orderings() {
    // Case A: normal completion (MigratedRankGuard drops, then DpLaneLease drops).
    let mut router = DpRankAssigner::new(4, 16, 1000, 2, 64);
    let r0 = router.assign(Some(10), 4).expect("assign rank 0");
    assert_eq!(r0, 0);
    assert_eq!(router.active_lanes(0), 1);
    router.transfer_migrated_lane(0, 2, true);
    assert_eq!(router.active_lanes(0), 0);
    assert_eq!(router.active_lanes(2), 1);
    // Second hop 2 -> 3.
    router.transfer_migrated_lane(2, 3, false);
    assert_eq!(router.active_lanes(2), 0);
    assert_eq!(router.active_lanes(3), 1);
    // Guard drops first (3 -> origin 0), then DpLaneLease drops on origin 0.
    router.revert_migrated_lane(3, 0);
    assert_eq!(router.active_lanes(3), 0);
    assert_eq!(router.active_lanes(0), 1);
    router.release_with_hash(0, Some(10));
    assert_eq!(
        (0..4).map(|r| router.active_lanes(r)).collect::<Vec<_>>(),
        vec![0, 0, 0, 0]
    );

    // Case B: early client disconnect (DpLaneLease drops FIRST while lane still on rank 2,
    // a brand-new lane arrives on rank 0, THEN MigratedRankGuard drops!).
    let mut router2 = DpRankAssigner::new(4, 16, 1000, 2, 64);
    assert_eq!(router2.assign(Some(20), 4), Some(0));
    router2.transfer_migrated_lane(0, 2, true);
    assert_eq!(router2.active_lanes(0), 0);
    assert_eq!(router2.active_lanes(2), 1);
    // Client disconnects early: DpLaneLease(origin=0) drops while rank 0 has 0 active lanes!
    router2.release_with_hash(0, Some(20));
    assert_eq!(router2.active_lanes(0), 0);
    assert_eq!(router2.active_lanes(2), 1);
    // New Lane C with warm affinity on rank 0 arrives while Lane A is still finishing on rank 2.
    assert_eq!(router2.assign(Some(20), 4), Some(0));
    assert_eq!(router2.active_lanes(0), 1);
    assert_eq!(router2.active_lanes(2), 1);
    // MigratedRankGuard(Lane A, 2 -> 0) drops: consumes pending origin release, leaves Lane C intact!
    router2.revert_migrated_lane(2, 0);
    assert_eq!(router2.active_lanes(2), 0);
    assert_eq!(router2.active_lanes(0), 1);
    // Lane C completes cleanly.
    router2.release_with_hash(0, Some(20));
    assert_eq!(
        (0..4).map(|r| router2.active_lanes(r)).collect::<Vec<_>>(),
        vec![0, 0, 0, 0]
    );
}

#[test]
fn four_thread_in_process_live_migration_transfers_tcp_sink_and_vram_bit_exact() {
    let world = RankWorld::new(vec![0, 1, 2, 3]).expect("rank world");
    world
        .install_parallelism(dp4_contract())
        .expect("install dp4");
    world.init_dp_ep_router(64, 4096);
    let memory = Arc::new(make_4rank_memory());
    let backend = Arc::new(MockVramPeerBackend::from_memory(&memory));

    // Admit a lane on Rank 0 via the real router so MigratedRankGuard exercises live accounting.
    let lease = world
        .dp_ep_assign_lane(Some(42), 8)
        .expect("admit lane on rank 0");
    assert_eq!(lease.rank(), 0);

    // Seed 4 whole KV blocks (2 shared preamble already on Rank 1 + 2 private on Rank 0)
    // and sealed state row 20 on Rank 0 in MockVramPeerBackend.
    let digests: Vec<BlockDigest> = (0..4).map(|b| test_digest(100 + b)).collect();
    let src_pages = [4u32, 5, 6, 7];
    let dst_pages = [30u32, 31, 32, 33];
    for plane in 0..memory.plane_count() {
        for (b, &src_page) in src_pages.iter().enumerate() {
            let pat: Vec<u8> = (0..256)
                .map(|i| ((b * 41 + plane * 17 + i) & 0xFF) as u8)
                .collect();
            let (sva, sctx, _) = memory.kv_run_va(0, plane, src_page, 1).unwrap();
            backend.write_bytes(sctx, sva, &pat);
            if b < 2 {
                let (rva, rctx, _) = memory.kv_run_va(1, plane, 12 + b as u32, 1).unwrap();
                backend.write_bytes(rctx, rva, &pat);
            }
        }
    }
    let state_pat: Vec<u8> = (0..2048).map(|i| ((i * 19 + 5) & 0xFF) as u8).collect();
    let (s_st_va, s_st_ctx, _) = memory.state_row_va(0, 20).unwrap();
    backend.write_bytes(s_st_ctx, s_st_va, &state_pat);

    // Create a real loopback TCP socket carried inside `Live::sink` (created
    // on Rank 0's thread, migrated to Rank 1's thread with zero reconnect).
    let (server_sock, mut client_sock) = loopback_pair();
    let lane_uid = 777u64;
    let lane_id = dual_mode_lane_id(0, lane_uid);

    let rb = Arc::clone(world.wide_rebalance());
    let policy = WideRebalancePolicy::default();
    let buckets = vec![1, 2, 4, 8, 16, 32, 64];

    let mut sock0_opt = Some(server_sock);
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for rank in 0..4usize {
            let world = Arc::clone(&world);
            let rb = Arc::clone(&rb);
            let memory = Arc::clone(&memory);
            let backend = Arc::clone(&backend);
            let digests = digests.clone();
            let buckets = buckets.clone();
            let my_sock = if rank == 0 { sock0_opt.take() } else { None };
            handles.push(s.spawn(move || {
                let my_live = my_sock.map(|sock| {
                    let mut live0 = test_live(crate::serve::NetConn::new(sock));
                    live0.lane_uid = lane_uid;
                    live0.slot = 0;
                    live0.state_slot = 1;
                    live0.sink.set_slot(0);
                    // Pre-migration SSE chunk from Rank 0 via the real LaneSink choke point.
                    live0.sink.begin_sse().expect("begin sse");
                    live0
                        .sink
                        .send(
                            crate::serve::lane_sink::LaneReplyRoute::ChatDelta,
                            b"data: from-rank-0\n\n".as_slice(),
                        )
                        .expect("rank 0 pre-migration write");
                    live0
                });
                let aborted = || world.abort_reason().is_some();
                let snap = if rank == 0 {
                    WideRankLoadSnapshot {
                        rank: 0,
                        active_decode_lanes: 17, // Skewed into B=32!
                        queued_prefill_tokens: 0,
                        free_kv_pages: 4000,
                        total_kv_pages: 8000,
                        free_request_slots: 47,
                        request_slot_capacity: 64,
                        available_tx_rows: 8,
                        resident_digests: Arc::new(digests[..2].iter().copied().collect()),
                        candidates: vec![MigrationCandidate {
                            lane_id,
                            src_slot: 0,
                            consumed_tokens: 4 * DEFAULT_PAGE_TOKENS + 12,
                            remaining_budget: 64,
                            penalties_active: false,
                            last_migrated_step: None,
                            whole_block_digests: digests.clone(),
                            total_pages: 5,
                        }],
                    }
                } else {
                    WideRankLoadSnapshot {
                        rank,
                        active_decode_lanes: 10,
                        queued_prefill_tokens: 0,
                        free_kv_pages: 5000,
                        total_kv_pages: 8000,
                        free_request_slots: 54,
                        request_slot_capacity: 64,
                        available_tx_rows: 8,
                        resident_digests: Arc::new(digests[..2].iter().copied().collect()),
                        candidates: Vec::new(),
                    }
                };
                let plan = rb
                    .exchange_and_plan(rank, snap, &buckets, 1, 16, &policy, &aborted)
                    .expect("exchange_and_plan")
                    .expect("must emit BucketDrop 32 -> 16");
                assert_eq!(
                    plan.reason,
                    WideRebalanceReason::BucketDrop {
                        bucket_before: 32,
                        bucket_after: 16
                    }
                );
                assert_eq!(plan.moves.len(), 1);
                assert_eq!(plan.moves[0].src_rank, 0);
                assert_eq!(plan.moves[0].dst_rank, 1);

                // Barrier 1: Rank 0 publishes sealed row 20.
                let sealed = if rank == 0 {
                    vec![SealedMigrationMeta {
                        lane_id,
                        src_rank: 0,
                        src_slot: 0,
                        src_tx_snap_row: 20,
                        consumed_tokens: 4 * DEFAULT_PAGE_TOKENS + 12,
                        remaining_budget: 64,
                        eos_count: 1,
                        pending_token: Some(123),
                        sampling: ember_core::stage::Sampling::default(),
                        grammar_mask: None,
                        arm_width_one_mask: false,
                        penalties_active: false,
                        src_page_ids: src_pages.to_vec(),
                        whole_block_digests: digests.clone(),
                    }]
                } else {
                    Vec::new()
                };
                let s1 = rb
                    .exchange_stage1(
                        rank,
                        Stage1BarrierEntry {
                            ok: true,
                            sealed_outgoing: sealed,
                        },
                        &aborted,
                    )
                    .expect("stage1");
                assert!(s1.iter().all(|e| e.ok));

                // Stage 2: Rank 1 pulls deduped KV (2 local D2D + 2 remote P2P) + sealed state row!
                if rank == 1 {
                    let meta = &s1[0].sealed_outgoing[0];
                    let mut dst_res = BTreeMap::new();
                    dst_res.insert(digests[0], 12);
                    dst_res.insert(digests[1], 13);
                    let page_plan = plan_digest_deduped_lane_pages(
                        meta.lane_id,
                        0,
                        1,
                        &meta.src_page_ids,
                        &meta.whole_block_digests,
                        &dst_pages,
                        &dst_res,
                        DigestDedupMode::LocalD2dIntoLease,
                    )
                    .expect("dedup plan");
                    let tx = ResolvedMigrationTransfer {
                        lane_id: meta.lane_id,
                        src_rank: 0,
                        src_slot: 0,
                        dst_rank: 1,
                        dst_slot: 4,
                        src_tx_snap_row: 20,
                        dst_tx_snap_row: 21,
                        penalties_active: false,
                        page_plan,
                    };
                    let rep = execute_wide_rebalance_p2p(1, &[tx], &memory, 1, backend.as_ref())
                        .expect("p2p transfer");
                    assert_eq!(rep.lanes_transferred, 1);
                    assert_eq!(rep.dedup_saved_p2p_bytes, 2 * memory.total_page_bytes());
                    rb.record_transfer_bytes(
                        rep.p2p_bytes,
                        rep.local_d2d_bytes,
                        rep.dedup_saved_p2p_bytes,
                        rep.histogram_elided_bytes,
                    );
                }
                assert!(rb.exchange_stage2(rank, true, &aborted).expect("stage2"));

                // Stage 3: atomic in-process Live + TCP LaneSink handoff!
                if let Some(mut live) = my_live {
                    live.sink.record_rank_migration(&world, 0, 1);
                    rb.record_lane_migrated(live.lane_uid, 1, plan.step);
                    rb.deposit_lane(1, lane_id, live).expect("deposit");
                }
                rb.barrier_stage3(rank, &aborted).expect("stage3");
                rb.record_commit(rank, 1, plan.step, plan.reason, plan.moves.len());

                if rank == 1 {
                    let mut got = rb.take_incoming_lanes(1);
                    assert_eq!(got.len(), 1);
                    let (got_id, mut live1) = got.pop().unwrap();
                    assert_eq!(got_id, lane_id);
                    live1.slot = 4;
                    live1.sink.set_slot(4);
                    // While live1 is alive on Rank 1, router shows [0, 1, 0, 0]!
                    let snap = world.dp_ep_router_snapshot().expect("router snapshot");
                    assert_eq!(snap.active_lanes, vec![0, 1, 0, 0]);
                    // Post-migration SSE chunk directly from Rank 1 over the SAME TCP socket!
                    live1
                        .sink
                        .send(
                            crate::serve::lane_sink::LaneReplyRoute::ChatDelta,
                            b"data: from-rank-1-zero-reconnect\n\n".as_slice(),
                        )
                        .expect("rank 1 post-migration write");
                    // Dropping live1 reverts MigratedRankGuard and closes server side of socket.
                    drop(live1);
                }
            }));
        }
        for h in handles {
            h.join().expect("rank thread");
        }
        drop(lease);
    });

    // Client receives HTTP SSE header + BOTH pre-migration (Rank 0) and
    // post-migration (Rank 1) chunks seamlessly over the single TCP stream!
    let mut received = Vec::new();
    client_sock
        .read_to_end(&mut received)
        .expect("client read seamless stream");
    let text = String::from_utf8(received).expect("utf8");
    assert!(
        text.ends_with("data: from-rank-0\n\ndata: from-rank-1-zero-reconnect\n\n"),
        "unexpected seamless stream payload: {text:?}"
    );

    // Verify bit-exact VRAM on Rank 1 across all 8 planes x 4 blocks + sealed state row.
    for plane in 0..memory.plane_count() {
        for b in 0..4usize {
            let (sva, sctx, len) = memory.kv_run_va(0, plane, src_pages[b], 1).unwrap();
            let (dva, dctx, _) = memory.kv_run_va(1, plane, dst_pages[b], 1).unwrap();
            assert_eq!(
                backend.read_bytes(dctx, dva, len),
                backend.read_bytes(sctx, sva, len),
                "plane {plane} block {b} mismatch"
            );
        }
    }
    let (dst_st_va, dst_st_ctx, _) = memory.state_row_va(1, 21).unwrap();
    assert_eq!(backend.read_bytes(dst_st_ctx, dst_st_va, 2048), state_pat);

    // Verify router accounting returned cleanly to [0, 0, 0, 0] and stats recorded!
    let final_snap = world.dp_ep_router_snapshot().expect("router snapshot");
    assert_eq!(final_snap.active_lanes, vec![0, 0, 0, 0]);
    let stats = rb.stats();
    assert_eq!(stats.migrations_total, 1);
    assert_eq!(stats.aborts_total, 0);
    assert!(stats.p2p_bytes_total > 0);
    assert!(stats.dedup_saved_p2p_bytes_total > 0);
}

#[test]
fn four_thread_stage2_abort_leaves_source_live_and_router_untouched() {
    let world = RankWorld::new(vec![0, 1, 2, 3]).expect("rank world");
    world
        .install_parallelism(dp4_contract())
        .expect("install dp4");
    world.init_dp_ep_router(64, 4096);
    let lease = world.dp_ep_assign_lane(Some(99), 8).expect("admit rank 0");
    let rb = Arc::clone(world.wide_rebalance());

    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for rank in 0..4usize {
            let world = Arc::clone(&world);
            let rb = Arc::clone(&rb);
            handles.push(s.spawn(move || {
                let aborted = || world.abort_reason().is_some();
                // Simulate Rank 1 failing Stage 2 (e.g., transient CUDA/restore refusal).
                let ok = rank != 1;
                let all_ok = rb.exchange_stage2(rank, ok, &aborted).expect("stage2");
                assert!(
                    !all_ok,
                    "stage 2 must abort fleet-wide when any rank declines"
                );
            }));
        }
        for h in handles {
            h.join().expect("rank thread");
        }
    });

    assert_eq!(rb.stats().aborts_total, 1);
    assert_eq!(rb.stats().migrations_total, 0);
    assert_eq!(
        world.dp_ep_router_snapshot().unwrap().active_lanes,
        vec![1, 0, 0, 0]
    );
    drop(lease);
    assert_eq!(
        world.dp_ep_router_snapshot().unwrap().active_lanes,
        vec![0, 0, 0, 0]
    );
}

#[test]
fn dst_lease_reservation_clears_reused_pages_before_stage2_and_fails_closed_on_clear_error() {
    use std::rc::Rc;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrd};

    struct RecordingAsyncClear {
        calls: AtomicUsize,
        fail: bool,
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
        fn clear_bytes_on(&self, _stream: u64, _va: u64, _len: usize) -> anyhow::Result<()> {
            self.calls.fetch_add(1, AtomicOrd::Relaxed);
            if self.fail {
                anyhow::bail!("injected async clear failure");
            }
            Ok(())
        }
    }

    let pool = ember_core::PagePool::with_hygiene(8, ember_core::KvHygiene::ReuseAsync);
    // Dirty pages 0..4 by leasing and dropping once.
    let seed = pool.lease(4).expect("seed lease");
    drop(seed);

    let planes = vec![crate::session::KvPlane {
        va: 0x1000_0000,
        page_bytes: 4096,
        pages: 8,
        ..Default::default()
    }];

    // 1. Healthy ReuseAsync clear: Stage 1b clears dirty pages before Stage 2
    //    P2P copies, leaving clear_list() empty so stage_batch does 0 wipes.
    let ok_dev = Rc::new(RecordingAsyncClear {
        calls: AtomicUsize::new(0),
        fail: false,
    });
    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.hygiene = ember_core::KvHygiene::ReuseAsync;
    serving.kv_planes = planes.clone();
    serving.kv_pool = Some(pool.clone());
    serving.clear_probe = Some(ok_dev.clone());

    let (dst_lease, dst_pages) = serving
        .reserve_wide_rebalance_dst_lease(2, 4, 77)
        .expect("reuse-async dst reservation succeeds");
    let dst_lease = dst_lease.expect("pooled lease");
    assert_eq!(dst_pages.len(), 4);
    assert!(
        dst_lease.clear_list().is_empty(),
        "dst lease must be marked clean before Stage 2 P2P copies"
    );
    assert_eq!(serving.pages_cleared_on_reuse, 4);
    assert!(ok_dev.calls.load(AtomicOrd::Relaxed) >= 1);

    // Next stage_batch on the migrated lane must perform ZERO clears (no KV wipe!).
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("addr");
    let _client = std::net::TcpStream::connect(addr).expect("connect");
    let (server_sock, _) = listener.accept().expect("accept");
    let mut migrated = crate::serve::tests::test_live(crate::serve::NetConn::new(server_sock));
    migrated.slot = 2;
    migrated.pages = dst_pages.iter().map(|&p| p as i32).collect();
    migrated.pool_lease = Some(dst_lease);
    let calls_before = ok_dev.calls.load(AtomicOrd::Relaxed);
    let batch_cleared = crate::serve::batch::reuse_async_clear_batch_lanes_with(
        &*ok_dev,
        serving.stream,
        &planes,
        std::slice::from_mut(&mut migrated),
    )
    .expect("stage_batch reuse-async check");
    assert_eq!(
        batch_cleared, 0,
        "stage_batch must not memset over migrated KV pages"
    );
    assert_eq!(ok_dev.calls.load(AtomicOrd::Relaxed), calls_before);
    drop(migrated);

    // 2. Failing async clear: Stage 1b fails closed so Stage 2 never runs.
    let fail_dev = Rc::new(RecordingAsyncClear {
        calls: AtomicUsize::new(0),
        fail: true,
    });
    serving.clear_probe = Some(fail_dev);
    let err = serving
        .reserve_wide_rebalance_dst_lease(2, 4, 78)
        .expect_err("failed ReuseAsync clear must abort Stage 1 fail-closed");
    assert!(err.to_string().contains("failed to clear reused KV lease"));
}

#[test]
fn mtp_lane_consumed_tokens_matches_sidecar_and_commits_post_migration_round() {
    use crate::serve::dp_ep_wave::NamedSpecGraph;
    use ember_core::mtp::{EosPolicy, Lane, Limits, Record, SpecGraph};

    // Construct a live MTP lane after prompt=256 (exact 2 pages of 128) + 12
    // speculative tokens: `consumed = 268`, `generated = 13` (admitted with
    // `generated = 1`, so `ids.len() + generated == 269 != 268`!).
    let verify_named = NamedSpecGraph {
        name: "packed-verify1x8-drafts7-tokens8".to_string(),
        graph: SpecGraph {
            batch: 1,
            width: 8,
            drafts: 7,
            packed: 8,
        },
        draft_bindings: false,
        state_rows_per_request: 1,
        draft_cursor_lag: Some(0),
        device_prefix: true,
    };
    let mut limits = Limits {
        max_new_tokens: 64,
        context_tokens: 4096,
        eos_ids: vec![1],
        eos: EosPolicy::new(false, 20),
        lag_tokens: Some(0),
        vocab: 129_280,
    };
    verify_named.apply_commit_lag(&mut limits);
    let sidecar_lane = Lane::from_planning_state(
        77,
        256,
        268,
        13,
        13,
        Some(42),
        None,
        false,
        Vec::new(),
        Some(10),
    );
    let sidecar = crate::mtp_serve::ServingLane {
        lane: sidecar_lane,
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

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("addr");
    let _client = TcpStream::connect(addr).expect("connect");
    let (server_sock, _) = listener.accept().expect("accept");
    let mut live = test_live(crate::serve::NetConn::new(server_sock));
    live.ids = Arc::new(vec![9u32; 256]);
    live.generated = 13;
    live.mtp = Some(sidecar);

    // Exact consumed token count (268, NOT 269) and exact page split (2 whole + 1 tail).
    let consumed = lane_consumed_tokens(&live);
    assert_eq!(consumed, 268);
    assert_eq!(consumed / DEFAULT_PAGE_TOKENS, 2);
    assert_eq!(consumed.div_ceil(DEFAULT_PAGE_TOKENS), 3);

    // Edge case: exact page boundary `consumed = 256, generated = 1` (2 whole pages,
    // 0 tail tokens -> total_pages = 2, NOT off-by-one 3 pages!).
    let boundary_sidecar = live.mtp.as_mut().unwrap();
    boundary_sidecar.lane.consumed = 256;
    boundary_sidecar.lane.generated = 1;
    assert_eq!(lane_consumed_tokens(&live), 256);
    assert_eq!(lane_consumed_tokens(&live) / DEFAULT_PAGE_TOKENS, 2);
    assert_eq!(lane_consumed_tokens(&live).div_ceil(DEFAULT_PAGE_TOKENS), 2);

    // Restore sidecar to consumed=268, rebase as Stage 3 does, and verify the
    // first post-migration speculative round commits cleanly (no ConsumedDelta!).
    let sc = live.mtp.as_mut().unwrap();
    sc.lane.consumed = 268;
    sc.lane.generated = 13;
    sc.lane.usage = 13;
    let restored_consumed = lane_consumed_tokens(&live);
    let remaining_budget = lane_remaining_budget(&live) as usize;
    let sc = live.mtp.as_mut().unwrap();
    rebase_sidecar_after_restore(sc, remaining_budget, 78);
    assert_eq!(sc.lane.consumed, restored_consumed);

    let emitted = 4usize;
    let record = Record {
        generation: 78,
        sequence: 25,
        consumed: (restored_consumed + emitted) as i64,
        generated: emitted as i64,
        sampled: 99,
        status: 1,
        error: 0,
        width: 8,
        offered: 7,
        accepted: 3,
        emitted,
        copy_mask: 0,
        draft_cursor: (restored_consumed + emitted) as i64,
        tokens: ember_core::mtp::padded_tokens(8, &[42, 55, 66, 99]),
    };
    let outcome = sc
        .commit_plain_typed(&verify_named.graph, 8, &record, 99)
        .expect("post-migration MTP round must commit without RoundFault::ConsumedDelta");
    assert_eq!(outcome.publish.published, vec![42, 55, 66, 99]);
    assert_eq!(sc.lane.consumed, 272);
}

#[test]
fn stage2_dedup_refreshes_digest_index_after_stage1b_reclaim_and_excludes_evicted_or_dst_pages() {
    use crate::dual_mode::digest_cache::DualModeDigestCache;
    use crate::prefix_cache::{PackageIdentity, PrefixIdentity, RenderIdentity, StateArm};
    use crate::serve::CachedPrefix;
    use crate::session_cache::BlockChain;

    let page_tokens = 16usize;
    let tokens: Vec<u32> = (0..32u32).map(|i| 100 + i).collect();
    let digests = BlockChain::new(page_tokens, [0u8; 32], &tokens)
        .hashes()
        .to_vec();
    assert_eq!(digests.len(), 2);

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = page_tokens;
    serving.cached.push_back(CachedPrefix {
        key: PackageIdentity::new(PrefixIdentity {
            tokens: tokens.as_slice().into(),
            render: RenderIdentity {
                style: 0,
                thinking: false,
            },
            images: Vec::new(),
            page_tokens: page_tokens as u32,
        }),
        slot: 20,
        page_base: 0,
        pages: vec![5, 6],
        lease: None,
        stored_pages: 2,
        page_count: 2,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: None,
        writer: None,
        seq: 1,
        last_used: 1,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: None,
        link: None,
    });
    // Seed live `peer_block_cache` with digest[1] on safe page 42.
    serving.peer_block_cache.insert(digests[1], 42, None);

    let mut digest_cache = DualModeDigestCache::default();

    // Pre-Stage-1 snapshot populates `digest_cache` with cached pages 5 & 6.
    digest_cache.refresh_cached_with_peer(&serving.cached, &serving.peer_block_cache, page_tokens);
    assert_eq!(digest_cache.lookup_cached_block_page(digests[0]), Some(5));
    assert_eq!(digest_cache.lookup_cached_block_page(digests[1]), Some(6));

    // Simulate Stage 1b `reclaim_transfer_snapshot_row` evicting `self.cached[0]`
    // (its pages 5 & 6 were released/cleared and page 5 was re-leased into dst_pages!).
    serving.cached.clear();

    // Without refresh, `digest_cache` is stale (still points to evicted pages 5 & 6)!
    assert_eq!(digest_cache.lookup_cached_block_page(digests[0]), Some(5));

    // Stage 2 helper refreshes `digest_cache`, purges evicted pages 5 & 6,
    // and falls back cleanly to live `peer_block_cache` page 42 for digest[1].
    let dst_leased: BTreeSet<u32> = [5u32, 9u32].into_iter().collect();
    let resolved = serving.resolve_wide_rebalance_dst_resident_pages(
        &mut digest_cache,
        &[],
        &digests,
        &dst_leased,
        true,
    );
    assert_eq!(
        resolved.get(&digests[0]),
        None,
        "evicted cached page 5 must never be used for local D2D dedup"
    );
    assert_eq!(
        resolved.get(&digests[1]),
        Some(&42),
        "evicted cached page 6 must fall back to live peer_block_cache page 42"
    );

    // Defense-in-depth: even if a live peer page ID collides with `dst_leased`,
    // it is excluded so local D2D never self-copies a newly leased destination page.
    let colliding_dst: BTreeSet<u32> = [42u32].into_iter().collect();
    let filtered = serving.resolve_wide_rebalance_dst_resident_pages(
        &mut digest_cache,
        &[],
        &digests,
        &colliding_dst,
        false,
    );
    assert!(filtered.is_empty());
}

#[test]
fn wide_rebalance_two_tier_vmm_enforces_vram_only_summary_candidates_leases_and_dedup() {
    use crate::dual_mode::digest_cache::DualModeDigestCache;
    use crate::prefix_cache::{PackageIdentity, PrefixIdentity, RenderIdentity, StateArm};
    use crate::serve::CachedPrefix;
    use crate::session_cache::BlockChain;

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 128;
    serving.max_batch = 16;
    // Two-tier VMM pool: 8 physical BAR1 VRAM pages (0..8) + 16 Host-NUMA VMM pages (8..24).
    let tiered_pool = ember_core::PagePool::with_tiers(
        8,
        16,
        ember_core::KvHygiene::Off,
        ember_core::PageAllocPolicy::default(),
    );
    serving.kv_pool = Some(tiered_pool.clone());
    let policy = WideRebalancePolicy::default();

    // Lease 2 VRAM pages for a VRAM-only live lane and 1 VRAM + 1 Host-VMM page
    // for a Host-VMM-demoted live lane.
    let vram_lease = tiered_pool
        .lease_in_tier(ember_core::PageTier::Vram, 2)
        .expect("vram lease");
    let vram_pages: Vec<i32> = vram_lease.pages().iter().map(|&p| p as i32).collect();
    let host_lease = tiered_pool
        .lease_in_tier(ember_core::PageTier::HostVmm, 2)
        .expect("host vmm lease");
    let host_pages: Vec<i32> = host_lease.pages().iter().map(|&p| p as i32).collect();
    assert!(vram_pages.iter().all(|&p| p < 8));
    assert!(host_pages.iter().all(|&p| p >= 8));

    let (s1, _c1) = loopback_pair();
    let mut vram_lane = test_live(crate::serve::NetConn::new(s1));
    vram_lane.lane_uid = 101;
    vram_lane.slot = 0;
    vram_lane.state_slot = 1;
    vram_lane.ids = Arc::new(vec![11u32; 200]);
    vram_lane.generated = 1;
    vram_lane.budget = 64;
    vram_lane.pending = 42;
    vram_lane.pages = vram_pages;
    vram_lane.pool_lease = Some(vram_lease);

    let (s2, _c2) = loopback_pair();
    let mut host_lane = test_live(crate::serve::NetConn::new(s2));
    host_lane.lane_uid = 102;
    host_lane.slot = 1;
    host_lane.state_slot = 2;
    host_lane.ids = Arc::new(vec![12u32; 200]);
    host_lane.generated = 1;
    host_lane.budget = 64;
    host_lane.pending = 43;
    host_lane.pages = host_pages;
    host_lane.pool_lease = Some(host_lease);

    let lives = [vram_lane, host_lane];

    // 1. Summary reports VRAM-only free/total (6/8), NOT combined (20/24), and
    //    only counts the VRAM-resident lane as eligible (excluding Host-VMM lane).
    let summary = serving.build_wide_rebalance_summary(&lives, 0, 128, &policy);
    assert_eq!(summary.free_kv_pages, 6);
    assert_eq!(summary.total_kv_pages, 8);
    assert_eq!(summary.active_decode_lanes, 2);
    assert_eq!(summary.eligible_decode_lanes, 1);
    assert!(serving
        .lane_candidate_admissible(&lives[0], 128, &policy)
        .is_some());
    assert!(
        serving
            .lane_candidate_admissible(&lives[1], 128, &policy)
            .is_none(),
        "lane with Host-NUMA VMM populated pages must be excluded from BAR1 P2P rebalance"
    );

    // 2. Destination lease allocates strictly from VRAM and fails closed when
    //    VRAM headroom is exhausted, never touching the 14 free Host-VMM pages.
    let (dst_lease, dst_pages) = serving
        .reserve_wide_rebalance_dst_lease(2, 6, 555)
        .expect("6 remaining VRAM pages fit");
    assert!(dst_pages.iter().all(|&p| p < 8));
    assert_eq!(tiered_pool.tier_stats().vram_free, 0);
    assert_eq!(tiered_pool.tier_stats().host_vmm_free, 14);
    assert!(
        serving.reserve_wide_rebalance_dst_lease(3, 1, 556).is_err(),
        "VRAM-exhausted rank must fail closed even with 14 free Host-VMM pages"
    );
    assert_eq!(tiered_pool.tier_stats().host_vmm_free, 14);
    drop(dst_lease);

    // 3. Local D2D dedup excludes Host-VMM pages in both `self.cached` (via
    //    `sync_vmm_tier_state`) and `self.peer_block_cache`, while retaining VRAM pages.
    let tokens: Vec<u32> = (0..256u32).map(|i| 700 + i).collect();
    let digests = BlockChain::new(128, [0u8; 32], &tokens).hashes().to_vec();
    assert_eq!(digests.len(), 2);
    serving.cached.push_back(CachedPrefix {
        key: PackageIdentity::new(PrefixIdentity {
            tokens: tokens.as_slice().into(),
            render: RenderIdentity {
                style: 0,
                thinking: false,
            },
            images: Vec::new(),
            page_tokens: 128,
        }),
        slot: 20,
        page_base: 0,
        pages: vec![3, 10], // block 0 in VRAM (<8), block 1 in Host-VMM (>=8)
        lease: None,
        stored_pages: 2,
        page_count: 2,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: None,
        writer: None,
        seq: 1,
        last_used: 1,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: None,
        link: None,
    });
    serving.peer_block_cache.insert(digests[1], 11, None); // also Host-VMM (>=8)

    let mut digest_cache = DualModeDigestCache::default();
    let resolved = serving.resolve_wide_rebalance_dst_resident_pages(
        &mut digest_cache,
        &[],
        &digests,
        &BTreeSet::new(),
        true,
    );
    assert_eq!(resolved.get(&digests[0]), Some(&3));
    assert_eq!(
        resolved.get(&digests[1]),
        None,
        "Host-VMM pages (>= vram_limit) must never be selected for BAR1/local-D2D dedup"
    );
}

#[test]
fn wide_rebalance_excludes_chat_group_lanes_before_barrier1() {
    use std::cell::RefCell;
    use std::rc::Rc;

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    let pool = ember_core::PagePool::new(64);
    serving.kv_pool = Some(pool.clone());
    let policy = WideRebalancePolicy::default();
    let (s, _c) = loopback_pair();
    let mut lane = test_live(crate::serve::NetConn::new(s));
    let lease = pool.lease(2).expect("lease");
    lane.pages = lease.pages().iter().map(|&p| p as i32).collect();
    lane.pool_lease = Some(lease);
    lane.lane_uid = 201;
    lane.slot = 0;
    lane.state_slot = 1;
    lane.ids = Arc::new(vec![9u32; 64]);
    lane.generated = 1;
    lane.budget = 64;
    lane.pending = 42;
    assert!(serving.lane_eligible_for_wide_rebalance(&lane, &policy));

    // Multi-choice chat_group lanes are rejected by `MigratedLive::from_live`,
    // so eligibility must filter them out before Barrier 1 (zero Stage-3 aborts).
    let group = Rc::new(RefCell::new(crate::serve::chat_group::ChatGroupState::new(
        "chatcmpl-rebal".to_string(),
        1_765_000_000,
        "dsv41".to_string(),
        2,
        64,
        false,
        false,
        false,
    )));
    lane.chat_group = Some(crate::serve::chat_group::ChatChoiceLane {
        group,
        index: 0,
        is_pioneer: true,
    });
    assert!(
        !serving.lane_eligible_for_wide_rebalance(&lane, &policy),
        "chat_group lanes must be excluded before Barrier 1 to match MigratedLive::from_live"
    );
}

#[test]
fn wide_rebalance_excludes_active_dual_checkpoint_lanes() {
    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    let pool = ember_core::PagePool::new(64);
    serving.kv_pool = Some(pool.clone());
    let policy = WideRebalancePolicy::default();
    let (s, _c) = loopback_pair();
    let mut lane = test_live(crate::serve::NetConn::new(s));
    let lease = pool.lease(2).expect("lease");
    lane.pages = lease.pages().iter().map(|&p| p as i32).collect();
    lane.pool_lease = Some(lease);
    lane.lane_uid = 202;
    lane.slot = 0;
    lane.state_slot = 1;
    lane.ids = Arc::new(vec![9u32; 64]);
    lane.generated = 1;
    lane.budget = 64;
    lane.pending = 42;
    assert!(serving.lane_eligible_for_wide_rebalance(&lane, &policy));

    lane.dual_checkpoint = Some(crate::contract_stage::dual_checkpoint::DualCheckpointSpec {
        prefix_len: 0,
        primary_boundary: 32,
        primary_slot: 4,
        secondary_boundary: 64,
        secondary_slot: 5,
    });
    assert!(
        !serving.lane_eligible_for_wide_rebalance(&lane, &policy),
        "a lane with an active dual-checkpoint plan must stay on its source rank so \
         Stage 3 does not discard its deferred secondary checkpoint publication"
    );
    let summary = serving.build_wide_rebalance_summary(&[lane], 0, 128, &policy);
    assert_eq!(summary.active_decode_lanes, 1);
    assert_eq!(
        summary.eligible_decode_lanes, 0,
        "Phase-0 eligibility must not count a dual-checkpoint lane that Phase 1 cannot select"
    );
}

#[test]
fn policy_geometry_matches_single_sealed_state_row_when_state_block_rows_exceeds_one() {
    let mut ranks = Vec::with_capacity(2);
    for r in 0..2usize {
        let base = ((r as u64) + 1) << 36;
        ranks.push(PeerRankMemory {
            rank: r,
            context: 0x2000 + r as u64,
            kv_planes: vec![KvPlane {
                va: base,
                pages: 16,
                page_bytes: 1024,
                ..Default::default()
            }],
            state_pool: PeerRowPool {
                base_va: base + 0x10_0000,
                row_stride: 4096,
                rows: 16,
            },
            state_block_rows: 2, // ABI-6 multi-row live block
            histogram_pool: None,
        });
    }
    let memory = PeerMemoryTable::new(ranks).expect("2-rank multi-row peer memory");
    let backend = MockVramPeerBackend::from_memory(&memory);
    let rb = WideRebalanceWorld::new(2, Duration::from_secs(5));
    let pol = rb.policy_with_memory(&memory, DEFAULT_PAGE_TOKENS);

    // Planner geometry must reflect the single sealed snapshot row (4096 B),
    // NOT `live_state_bytes()` (8192 B), matching `execute_wide_rebalance_p2p`.
    assert_eq!(memory.live_state_bytes(), 8192);
    assert_eq!(pol.geometry.state_row_bytes, 4096);

    let page_plan = plan_digest_deduped_lane_pages(
        1,
        0,
        1,
        &[0, 1],
        &[test_digest(1), test_digest(2)],
        &[2, 3],
        &BTreeMap::new(),
        DigestDedupMode::LocalD2dIntoLease,
    )
    .unwrap();
    let tx = ResolvedMigrationTransfer {
        lane_id: 1,
        src_rank: 0,
        src_slot: 0,
        dst_rank: 1,
        dst_slot: 0,
        src_tx_snap_row: 8,
        dst_tx_snap_row: 9,
        penalties_active: false,
        page_plan,
    };
    let report = execute_wide_rebalance_p2p(1, &[tx], &memory, 1, &backend).unwrap();
    let expected_bytes = 2 * pol.geometry.page_bytes + pol.geometry.state_row_bytes;
    assert_eq!(report.p2p_bytes, expected_bytes);
}

#[test]
fn wide_rebalance_snapshot_funds_speculative_lookahead_headroom_across_page_boundaries() {
    use ember_core::mtp::{EosPolicy, Lane, Limits};

    let world = RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let rb = world.wide_rebalance();
    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 128;
    serving.max_batch = 16;
    serving.mtp_policy.draft_tokens = 5; // W = 6 (1214 production width)
    serving.kv_pool = Some(ember_core::PagePool::new(512));

    fn mk_mtp_lane(
        serving: &Serving,
        slot: i64,
        uid: u64,
        prompt_len: usize,
        consumed: usize,
    ) -> Live {
        let (server_sock, _client_sock) = loopback_pair();
        let mut live = test_live(crate::serve::NetConn::new(server_sock));
        live.lane_uid = uid;
        live.slot = slot;
        live.state_slot = slot + 1;
        live.ids = Arc::new(vec![7u32; prompt_len]);
        let emitted = consumed.saturating_sub(prompt_len).saturating_add(1);
        live.generated = emitted;
        live.budget = 2048;
        let limits = Limits {
            max_new_tokens: 2048,
            context_tokens: 65_536,
            eos_ids: vec![1],
            eos: EosPolicy::new(false, 0),
            lag_tokens: Some(0),
            vocab: 129_280,
        };
        let sidecar_lane = Lane::from_planning_state(
            1,
            prompt_len,
            consumed,
            emitted,
            emitted,
            Some(42),
            None,
            false,
            Vec::new(),
            None,
        );
        live.mtp = Some(crate::mtp_serve::ServingLane {
            lane: sidecar_lane,
            limits,
            host_stop: false,
            host_stopped: false,
            skipped: 0,
            force_width_one: false,
            ledger_committed: false,
            acceptance: Default::default(),
            forecast: Default::default(),
            survival: Default::default(),
        });
        let needed = serving.wide_rebalance_dst_pages_needed(&live, consumed, 128);
        let lease = serving
            .kv_pool
            .as_ref()
            .unwrap()
            .lease(needed)
            .expect("src lease");
        live.pages = lease.pages().iter().map(|&p| p as i32).collect();
        live.pool_lease = Some(lease);
        live
    }

    // Cover every residue that triggered `device error 32` on `5779cf51`
    // (`mod 128` in `{0, 123, 124, 125, 126, 127}` for W=6) plus interior
    // residue `122` (must NOT over-allocate).
    // Exact production receipts included: 2814 (126), 2939 (123), 2428 (124),
    // 4221 (125), 2559 (127), plus exact multiple 256 (0) and safe 2938 (122).
    let cases: &[(usize, usize, usize)] = &[
        (256, 256, 3),    // mod 128 == 0: 2 populated, needs 3 for W=6
        (2938, 2938, 23), // mod 128 == 122: 23 populated, 2938+6=2944 -> 23 pages
        (2515, 2939, 24), // mod 128 == 123: 23 populated, 2939+6=2945 -> 24 pages
        (2374, 2428, 20), // mod 128 == 124: 19 populated, 2428+6=2434 -> 20 pages
        (4116, 4221, 34), // mod 128 == 125: 33 populated, 4221+6=4227 -> 34 pages
        (2697, 2814, 23), // mod 128 == 126: 22 populated, 2814+6=2820 -> 23 pages
        (2526, 2559, 21), // mod 128 == 127: 20 populated, 2559+6=2565 -> 21 pages
    ];

    let mut epoch = DualModeEpochState::new(
        Arc::new(crate::dual_mode::runtime::DualModeWorldState::new(
            crate::dual_mode::DualModePolicy::for_narrow_lanes(4, 16),
        )),
        crate::serve::dp_ep_wave::dual_mode_step::NarrowGraphMenu::default(),
    );
    let policy = WideRebalancePolicy::default();

    for (i, &(prompt_len, consumed, want_pages)) in cases.iter().enumerate() {
        let lane = mk_mtp_lane(&serving, i as i64, 100 + i as u64, prompt_len, consumed);
        let lives = vec![lane];
        let snap =
            serving.build_wide_rebalance_snapshot(rb, &mut epoch, &lives, 8, 0, 128, &policy);
        assert_eq!(snap.candidates.len(), 1);
        let cand = &snap.candidates[0];
        assert_eq!(
            cand.total_pages,
            want_pages,
            "consumed={consumed} (mod128={}) must fund {want_pages} dst pages for W=6",
            consumed % 128
        );
        // Verify `plan_digest_deduped_lane_pages` handles `dst_pages.len() == total_pages`
        // cleanly when `dst_pages` carries the extra +1 lookahead headroom page.
        let populated_pages = consumed.div_ceil(128).max(1);
        let src_pages: Vec<u32> = (0..populated_pages as u32).collect();
        let dst_pages: Vec<u32> = (100..100 + cand.total_pages as u32).collect();
        let plan = plan_digest_deduped_lane_pages(
            cand.lane_id,
            0,
            1,
            &src_pages,
            &cand.whole_block_digests,
            &dst_pages,
            &BTreeMap::new(),
            DigestDedupMode::LocalD2dIntoLease,
        )
        .expect("dedup plan must accept extra lookahead headroom page");
        assert_eq!(plan.remote_p2p_blocks, consumed / 128);
        // Simulate `paged_batch.py:442-445` validation for next decode step (W=6):
        let end_tokens = consumed + 6;
        let pages_validated_by_device = end_tokens.div_ceil(128);
        assert!(
            cand.total_pages >= pages_validated_by_device,
            "consumed={consumed}: dst pages {} < device-validated {pages_validated_by_device}",
            cand.total_pages
        );
    }

    // SA-extended width (D=15 -> W=16): residue 113 crosses 128 on W=16!
    serving.mtp_policy.draft_tokens = 15;
    let sa_lane = mk_mtp_lane(&serving, 0, 900, 241, 241); // 241 % 128 == 113, 241 + 16 = 257 -> 3 pages
    let sa_snap =
        serving.build_wide_rebalance_snapshot(rb, &mut epoch, &[sa_lane], 8, 0, 128, &policy);
    assert_eq!(sa_snap.candidates[0].total_pages, 3);

    // SA-extended split catalog (`draft_tokens = 5`, `W_verify = 16`): even
    // when `mtp_policy.draft_tokens` stays at proposal depth 5, `mtp_catalog`
    // advertises `max_width() = 16` and must fund 16-token lookahead!
    let mut abi6_inputs: Vec<ember_core::ContractInput> = crate::mtp_serve::REQUIRED_INPUTS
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
    abi6_inputs.push(ember_core::ContractInput {
        name: "speculative_prefix_limits".into(),
        source: 40,
        indexing: 2,
        value_offset: 0,
        padding: 0,
        tensor: None,
    });
    let mk_sa_graph = |name: &str| ember_core::GraphContract {
        name: name.into(),
        kind: crate::contract_stage::kind::SPECULATIVE,
        state_rows_per_request: 16,
        draft_cursor_lag: None,
        pending_token: None,
        inputs: abi6_inputs.clone(),
    };
    let sa_model = ember_core::ModelContract {
        version: 6,
        vocabulary: 129_280,
        vision: ember_core::VisionCapacity::default(),
        cache: ember_core::CacheContract {
            page_tokens: 128,
            page_tables: vec![ember_core::PageTableView {
                buffer: "page_tables".into(),
                page_offset: 0,
            }],
            regions: 1,
        },
        frontend: ember_core::FrontendContract::default(),
        audio: None,
        graphs: vec![
            mk_sa_graph("packed-proposal16x6-drafts5"),
            mk_sa_graph("packed-verify16x16-drafts5-tokens256"),
        ],
    };
    let crate::mtp_serve::PackageEligibility::Eligible(sa_catalog) =
        crate::mtp_serve::SpeculativeCatalog::classify(&sa_model)
    else {
        panic!("SA-extended split catalog must classify as Eligible");
    };
    assert_eq!(sa_catalog.max_width(), 16);
    serving.mtp_policy.draft_tokens = 5;
    serving.mtp_catalog = Some(sa_catalog);
    let sa_split_lane = mk_mtp_lane(&serving, 0, 901, 241, 241); // 241 + 6 = 247 (2 pages), 241 + 16 = 257 (3 pages)
    let sa_split_snap =
        serving.build_wide_rebalance_snapshot(rb, &mut epoch, &[sa_split_lane], 8, 0, 128, &policy);
    assert_eq!(
        sa_split_snap.candidates[0].total_pages, 3,
        "SA-extended split catalog with W_verify=16 must fund 16-token lookahead even when draft_tokens=5"
    );
    serving.mtp_catalog = None;
    serving.mtp_policy.draft_tokens = 15;

    // `page_table_reach` guard: exclude candidate if lookahead page would overflow page_tables.
    serving.page_table_reach = 2;
    let reach_lane = mk_mtp_lane(&serving, 0, 901, 241, 241);
    let reach_snap =
        serving.build_wide_rebalance_snapshot(rb, &mut epoch, &[reach_lane], 8, 0, 128, &policy);
    assert!(
        reach_snap.candidates.is_empty(),
        "lane needing 3 pages with page_table_reach=2 must not be scheduled for migration"
    );

    // Authoritative MTP pending token: when `sidecar.lane.pending` is `None`,
    // stale `lane.pending >= 0` must NOT make the lane eligible for migration.
    serving.page_table_reach = 0;
    let mut stale_pending_lane = mk_mtp_lane(&serving, 0, 902, 200, 200);
    stale_pending_lane.pending = 999; // stale host-side token
    stale_pending_lane.mtp.as_mut().unwrap().lane.pending = None;
    assert_eq!(lane_authoritative_pending_token(&stale_pending_lane), None);
    assert!(
        !serving.lane_eligible_for_wide_rebalance(&stale_pending_lane, &policy),
        "MTP lane with sidecar.lane.pending == None must not fall back to stale lane.pending"
    );
}

#[test]
fn wide_rebalance_excludes_sharded_kv_active_lane_from_candidates_and_summary() {
    let world = RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let rb = world.wide_rebalance();
    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.max_batch = 16;
    serving.page_tokens = 128;
    let pool = ember_core::PagePool::new(256);
    serving.kv_pool = Some(pool.clone());
    let policy = WideRebalancePolicy::default();

    let mut lane = make_eligible_decode_lane(0, 501, 256, &pool);
    assert!(
        serving.lane_eligible_for_wide_rebalance(&lane, &policy),
        "canonical full-page decode lane is migratable"
    );
    lane.sharded_kv_active = true;
    assert!(
        !serving.lane_eligible_for_wide_rebalance(&lane, &policy),
        "sharded-KV lane must be excluded: MigratedLive::from_live rejects it at Stage 3"
    );

    let lives = [lane];
    let summary = serving.build_wide_rebalance_summary(&lives, 0, 128, &policy);
    assert_eq!(summary.active_decode_lanes, 1);
    assert_eq!(
        summary.eligible_decode_lanes, 0,
        "Phase 0 must not count a sharded-KV lane as an eligible migration source"
    );

    let mut epoch = DualModeEpochState::new(
        Arc::new(crate::dual_mode::runtime::DualModeWorldState::new(
            crate::dual_mode::DualModePolicy::for_narrow_lanes(4, 16),
        )),
        crate::serve::dp_ep_wave::dual_mode_step::NarrowGraphMenu::default(),
    );
    let snap = serving.build_wide_rebalance_snapshot(rb, &mut epoch, &lives, 8, 0, 128, &policy);
    assert!(
        snap.candidates.is_empty(),
        "Phase 1 must not emit a candidate for a sharded-KV lane"
    );
}

#[test]
fn wide_rebalance_slot_reservation_never_steals_held_done_lane_slots() {
    let world = RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let rb = world.wide_rebalance();
    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.max_batch = 4;
    serving.page_tokens = 128;

    let mk_lane = |slot: i64, done: bool| -> Live {
        let (server_sock, _client_sock) = loopback_pair();
        let mut live = test_live(crate::serve::NetConn::new(server_sock));
        live.slot = slot;
        live.state_slot = slot + 1;
        live.done = done;
        live
    };

    // Slots 0 (done, held in `lives`), 1 (active), and 3 (done, held in `lives`) are occupied;
    // ONLY slot 2 is genuinely free!
    let lives = vec![mk_lane(0, true), mk_lane(1, false), mk_lane(3, true)];
    let occupied = occupied_request_slots(&lives, serving.max_batch);
    assert_eq!(occupied, [0usize, 1, 3].into_iter().collect());

    // First free slot MUST match `free_slot_for_lanes` (slot 2, NOT done slot 0!).
    let next_free = (0..serving.max_batch).find(|s| !occupied.contains(s));
    assert_eq!(next_free, Some(2));
    assert_eq!(next_free, free_slot_for_lanes(&lives, serving.max_batch));

    let mut epoch = DualModeEpochState::new(
        Arc::new(crate::dual_mode::runtime::DualModeWorldState::new(
            crate::dual_mode::DualModePolicy::for_narrow_lanes(4, 16),
        )),
        crate::serve::dp_ep_wave::dual_mode_step::NarrowGraphMenu::default(),
    );
    let policy = WideRebalancePolicy::default();
    let snap = serving.build_wide_rebalance_snapshot(rb, &mut epoch, &lives, 8, 0, 128, &policy);
    assert_eq!(
        snap.free_request_slots, 1,
        "free_request_slots must count held done lanes as occupied (matching free_slot_for_lanes)"
    );
}

#[test]
fn wide_rebalance_cooldown_does_not_leak_across_dp_ep_epochs() {
    let rb = WideRebalanceWorld::new(4, Duration::from_secs(5));
    // Epoch 1 commits a rebalance at wide_step = 500 for lane_uid = 42.
    rb.record_lane_migrated(42, 1, 500);
    rb.record_commit(
        0,
        1,
        500,
        crate::dual_mode::rebalance::WideRebalanceReason::BucketDrop {
            bucket_before: 16,
            bucket_after: 8,
        },
        1,
    );

    // Within epoch 1 at step 508: cooldown is active (508 - 500 = 8 < 16).
    assert_eq!(rb.last_rebalance_step_for_epoch(1, 508), Some(500));
    assert_eq!(rb.lane_last_migrated_step_for_epoch(42, 1, 508), Some(500));

    // Epoch 2 starts with `wide_rebalance_step` reset to 8: prior epoch 1's
    // step 500 must NOT stall epoch 2 in cooldown.
    assert_eq!(rb.last_rebalance_step_for_epoch(2, 8), None);
    assert_eq!(rb.lane_last_migrated_step_for_epoch(42, 2, 8), None);
    // Even if step rolls backwards within the same epoch id, stale future steps
    // are ignored cleanly rather than saturating to 0.
    assert_eq!(rb.last_rebalance_step_for_epoch(1, 8), None);
    assert_eq!(rb.lane_last_migrated_step_for_epoch(42, 1, 8), None);
}

#[test]
fn wide_rebalance_prefill_evacuation_requires_coexec_and_ignores_deferred_joins() {
    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 128;
    serving.max_batch = 16;

    // 1. Package without `ep_coexec_prefill_max_tokens` or `coexec_prefill*`
    // graphs (e.g. 1214 `1711Z`) must NOT enable `PrefillEvacuation`.
    let world_plain = RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    world_plain
        .install_parallelism(dp4_contract())
        .expect("install plain dp4");
    assert!(
        !serving.wide_rebalance_coexec_prefill_supported(&world_plain),
        "plain 1214 package without coexec_prefill must disable PrefillEvacuation"
    );

    // 2. Contract with `ep_coexec_prefill_max_tokens > 0` alone is still
    // insufficient until a wide `coexec_prefill*` graph is declared.
    let world_coexec = RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let coexec_contract = dp4_contract()
        .with_ep_hetero_recv_tokens(4096)
        .expect("hetero")
        .with_ep_coexec_prefill_max_tokens(4096)
        .expect("coexec");
    world_coexec
        .install_parallelism(coexec_contract)
        .expect("install coexec dp4");
    assert!(
        !serving.wide_rebalance_coexec_prefill_supported(&world_coexec),
        "must require declared wide coexec_prefill* graph in addition to contract cap"
    );

    serving
        .contracts
        .model
        .graphs
        .push(ember_core::GraphContract {
            name: "coexec_prefill2048".to_string(),
            kind: crate::contract_stage::kind::PREFILL,
            inputs: Vec::new(),
            draft_cursor_lag: None,
            pending_token: None,
            state_rows_per_request: 1,
        });
    assert!(
        serving.wide_rebalance_coexec_prefill_supported(&world_coexec),
        "must enable PrefillEvacuation automatically when coexec_prefill is declared"
    );

    // 3. `build_wide_rebalance_snapshot` must NOT inflate `queued_prefill_tokens`
    // from `deferred_join_count` (prevents the `c134592` Rank-1 drain feedback loop).
    let rb = world_coexec.wide_rebalance();
    let mut epoch = DualModeEpochState::new(
        Arc::new(crate::dual_mode::runtime::DualModeWorldState::new(
            crate::dual_mode::DualModePolicy::for_narrow_lanes(4, 16),
        )),
        crate::serve::dp_ep_wave::dual_mode_step::NarrowGraphMenu::default(),
    );
    let policy = WideRebalancePolicy::default();
    let snap = serving.build_wide_rebalance_snapshot(rb, &mut epoch, &[], 8, 32, 128, &policy);
    assert_eq!(
        snap.queued_prefill_tokens, 0,
        "queued deferred_join_count must not synthesize fake queued_prefill_tokens"
    );
}

#[test]
fn wide_rebalance_stage3_preserves_cached_tokens_and_transfers_active_gauges() {
    let src_serving = crate::serve::tests::replay_serving(false, &[], false);
    let dst_serving = crate::serve::tests::replay_serving(false, &[], false);

    let (server_sock, _client_sock) = loopback_pair();
    let mut lane = test_live(crate::serve::NetConn::new(server_sock));
    lane.ids = Arc::new((0..4096).collect());
    lane.resume.prefix_len = 3584;
    let mut guard = crate::serve::ActiveRequests::enter(&src_serving.metrics);
    guard.enter_decode();
    lane.active = Some(guard);

    assert_eq!(
        src_serving.metrics.active_requests.load(Ordering::Relaxed),
        1
    );
    assert_eq!(
        src_serving
            .metrics
            .active_decode_lanes
            .load(Ordering::Relaxed),
        1
    );
    assert_eq!(
        dst_serving.metrics.active_requests.load(Ordering::Relaxed),
        0
    );
    assert_eq!(
        dst_serving
            .metrics
            .active_decode_lanes
            .load(Ordering::Relaxed),
        0
    );

    // Stage 3 handoff onto dst_serving: clears src-local `resume.prefix_len`
    // while preserving `reported_cached_tokens()` and transferring active
    // request/decode gauges cleanly from src_serving -> dst_serving.
    dst_serving.adopt_migrated_lane_telemetry(&mut lane);
    assert_eq!(lane.resume.prefix_len, 0);
    assert_eq!(lane.per_request.hydrated_cached_tokens, 3584);
    assert_eq!(lane.reported_cached_tokens(), 3584);
    assert_eq!(
        src_serving.metrics.active_requests.load(Ordering::Relaxed),
        0
    );
    assert_eq!(
        src_serving
            .metrics
            .active_decode_lanes
            .load(Ordering::Relaxed),
        0
    );
    assert_eq!(
        dst_serving.metrics.active_requests.load(Ordering::Relaxed),
        1
    );
    assert_eq!(
        dst_serving
            .metrics
            .active_decode_lanes
            .load(Ordering::Relaxed),
        1
    );

    // A second migration later on must never clobber `hydrated_cached_tokens`
    // back to 0 even though `resume.prefix_len` is already 0.
    src_serving.adopt_migrated_lane_telemetry(&mut lane);
    assert_eq!(lane.reported_cached_tokens(), 3584);
    assert_eq!(
        src_serving
            .metrics
            .active_decode_lanes
            .load(Ordering::Relaxed),
        1
    );
    assert_eq!(
        dst_serving
            .metrics
            .active_decode_lanes
            .load(Ordering::Relaxed),
        0
    );

    // Dropping the migrated lane decrements only its current owner rank.
    drop(lane);
    assert_eq!(
        src_serving.metrics.active_requests.load(Ordering::Relaxed),
        0
    );
    assert_eq!(
        src_serving
            .metrics
            .active_decode_lanes
            .load(Ordering::Relaxed),
        0
    );
    assert_eq!(
        dst_serving.metrics.active_requests.load(Ordering::Relaxed),
        0
    );
    assert_eq!(
        dst_serving
            .metrics
            .active_decode_lanes
            .load(Ordering::Relaxed),
        0
    );
}

fn make_eligible_decode_lane(
    slot: i64,
    lane_uid: u64,
    prompt_tokens: usize,
    pool: &ember_core::PagePool,
) -> Live {
    let (server_sock, _client_sock) = loopback_pair();
    let mut lane = test_live(crate::serve::NetConn::new(server_sock));
    lane.slot = slot;
    lane.state_slot = slot + 1;
    lane.lane_uid = lane_uid;
    lane.ids = Arc::new(
        (0..prompt_tokens as u32)
            .map(|i| 100 + i + (lane_uid as u32) * 17)
            .collect(),
    );
    lane.pending = 42;
    lane.budget = 256;
    lane.generated = 8;
    lane.out = vec![10, 11, 12, 13, 14, 15, 16, 17];
    let pages_needed = prompt_tokens.div_ceil(128).max(1);
    let lease = pool.lease(pages_needed).expect("lease pages");
    lane.pages = lease.pages().iter().map(|&p| p as i32).collect();
    lane.pool_lease = Some(lease);
    lane
}

#[test]
fn two_phase_balanced_wide_check_skips_digest_hashing_and_matches_full_summary() {
    let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
        .expect("4-rank world");
    let contract = dp4_contract()
        .with_dp_ep_narrow_lanes(16)
        .expect("narrow cap");
    world.install_parallelism(contract).expect("install");
    let dm = world.dual_mode_arc().expect("dual mode");
    let mem = make_4rank_memory();
    for r in 0..4 {
        let _ = dm.register_peer_memory(mem.rank_memory(r).unwrap().clone());
    }

    // Verify summary parity (including stack-bitset <=512 AND >512 fallback,
    // done lanes, prefill lanes, image lanes, and page_table_reach cap).
    let mut s_check = crate::serve::tests::replay_serving(false, &[], false);
    s_check.max_batch = 64;
    s_check.page_tokens = 128;
    s_check.page_table_reach = 8;
    let check_pool = ember_core::PagePool::new(512);
    s_check.kv_pool = Some(check_pool.clone());
    let mut mixed_lives = Vec::new();
    mixed_lives.push(make_eligible_decode_lane(0, 1, 512, &check_pool));
    // Over page_table_reach (10 pages > 8): active decode, NOT eligible.
    mixed_lives.push(make_eligible_decode_lane(1, 2, 1280, &check_pool));
    // Image lane: active decode, NOT eligible.
    let mut img_lane = make_eligible_decode_lane(2, 3, 256, &check_pool);
    img_lane.had_images = true;
    mixed_lives.push(img_lane);
    // Done lane holding slot 3: counts as occupied slot, NOT active decode.
    let mut done_lane = make_eligible_decode_lane(3, 4, 256, &check_pool);
    done_lane.done = true;
    mixed_lives.push(done_lane);
    // Prefill lane holding slot 4: counts toward queued_prefill_tokens.
    let mut prefill_lane = make_eligible_decode_lane(4, 5, 2048, &check_pool);
    prefill_lane.resume.prefix_len = 512;
    prefill_lane.prefill = Some(Box::new(Serving::scripted_prefill_ladder(&prefill_lane)));
    mixed_lives.push(prefill_lane);

    let rb = world.wide_rebalance();
    let policy = WideRebalancePolicy::default();
    let mut epoch_check = DualModeEpochState::new(
        Arc::clone(&dm),
        crate::serve::dp_ep_wave::dual_mode_step::NarrowGraphMenu::default(),
    );
    let summary = s_check.build_wide_rebalance_summary(&mixed_lives, 99, 128, &policy);
    let full_snap = s_check.build_wide_rebalance_snapshot(
        rb,
        &mut epoch_check,
        &mixed_lives,
        8,
        99,
        128,
        &policy,
    );
    assert_eq!(summary, full_snap.summary(0, &policy));
    assert_eq!(summary.active_decode_lanes, 3);
    assert_eq!(summary.eligible_decode_lanes, 1);
    assert_eq!(summary.queued_prefill_tokens, 1536);
    assert_eq!(summary.free_request_slots, 64 - 5);

    // Also check max_batch > 512 fallback matches exact occupied slots.
    s_check.max_batch = 600;
    let summary_wide = s_check.build_wide_rebalance_summary(&mixed_lives, 0, 128, &policy);
    assert_eq!(summary_wide.free_request_slots, 600 - 5);

    // Now run a balanced 4-rank `try_wide_rebalance_step` across 4 threads
    // and confirm Phase 0 short-circuits without building cached digest
    // indices or lane digest caches, while counting `checks_total == 1`.
    let handles: Vec<_> = (0..4usize)
        .map(|rank| {
            let world = Arc::clone(&world);
            let dm = Arc::clone(&dm);
            std::thread::spawn(move || {
                let mut serving = crate::serve::tests::replay_serving(false, &[], false);
                serving.rank = rank;
                serving.max_batch = 64;
                serving.page_tokens = 128;
                serving.slot_lo = 65;
                serving.slot_hi = 72;
                serving.next_slot = 65;
                serving
                    .contracts
                    .model
                    .graphs
                    .push(ember_core::GraphContract {
                        name: "restore1".to_string(),
                        kind: crate::contract_stage::kind::RESTORE,
                        inputs: Vec::new(),
                        draft_cursor_lag: None,
                        pending_token: None,
                        state_rows_per_request: 1,
                    });
                serving
                    .contracts
                    .model
                    .graphs
                    .push(ember_core::GraphContract {
                        name: "snapshot1".to_string(),
                        kind: crate::contract_stage::kind::SNAPSHOT,
                        inputs: Vec::new(),
                        draft_cursor_lag: None,
                        pending_token: None,
                        state_rows_per_request: 1,
                    });
                let pool = ember_core::PagePool::new(512);
                serving.kv_pool = Some(pool.clone());
                let mut lives: Vec<Live> = (0..16usize)
                    .map(|i| {
                        make_eligible_decode_lane(
                            i as i64,
                            ((rank as u64) << 12) + i as u64 + 1,
                            1024,
                            &pool,
                        )
                    })
                    .collect();
                let mut epoch = DualModeEpochState::new(
                    dm,
                    crate::serve::dp_ep_wave::dual_mode_step::NarrowGraphMenu::default(),
                );
                let moved = serving
                    .try_wide_rebalance_step(&world, &mut epoch, &mut lives, 8, 0)
                    .expect("try_wide_rebalance_step");
                assert_eq!(moved, 0);
                // Confirm Phase 1 never ran: `epoch.digests` cached_blocks
                // stayed empty/untouched.
                assert_eq!(epoch.digests.lookup_cached_block_page(test_digest(1)), None);
            })
        })
        .collect();
    for h in handles {
        h.join().expect("rank thread");
    }
    let st = world.wide_rebalance().stats();
    assert_eq!(st.checks_total, 1, "Phase 0 must record exactly one check");
    assert_eq!(st.plans_total, 0);
    assert_eq!(st.migrations_total, 0);
}

#[test]
fn two_phase_batched_cooldown_lock_and_selective_phase1_preserve_exact_plan() {
    let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
        .expect("4-rank world");
    let rb = world.wide_rebalance();
    let dm = Arc::new(crate::dual_mode::runtime::DualModeWorldState::new(
        crate::dual_mode::DualModePolicy::for_narrow_lanes(4, 16),
    ));
    let policy = WideRebalancePolicy::default();
    let buckets = [1usize, 2, 4, 8, 16, 32, 64];

    // Record lane_uid=101 as recently migrated at step 96 (in cooldown at step 104).
    rb.record_lane_migrated(101, 1, 96);
    assert_eq!(rb.lane_last_migrated_step_for_epoch(101, 1, 104), Some(96));
    assert_eq!(rb.lane_last_migrated_step_for_epoch(102, 1, 104), None);

    let handles: Vec<_> = (0..4usize)
        .map(|rank| {
            let world = Arc::clone(&world);
            let dm = Arc::clone(&dm);
            std::thread::spawn(move || {
                let rb = world.wide_rebalance();
                let mut serving = crate::serve::tests::replay_serving(false, &[], false);
                serving.rank = rank;
                serving.generation = 1;
                serving.max_batch = 64;
                serving.slot_lo = 65;
                serving.slot_hi = 72;
                serving.page_tokens = 128;
                let pool = ember_core::PagePool::new(512);
                serving.kv_pool = Some(pool.clone());
                let lane_count = if rank == 0 { 17usize } else { 10usize };
                let lives: Vec<Live> = (0..lane_count)
                    .map(|i| {
                        let uid = if rank == 0 && i == 0 {
                            101 // in per-lane cooldown
                        } else {
                            ((rank as u64) << 12) + i as u64 + 102
                        };
                        make_eligible_decode_lane(i as i64, uid, 512, &pool)
                    })
                    .collect();
                let mut epoch = DualModeEpochState::new(
                    dm,
                    crate::serve::dp_ep_wave::dual_mode_step::NarrowGraphMenu::default(),
                );
                let aborted = || world.abort_reason().is_some();
                let summary = rb.with_lane_last_migrated_map(|last_map| {
                    serving.build_wide_rebalance_summary_with_state_pool_rows(
                        &lives,
                        0,
                        128,
                        None,
                        last_map,
                        serving.generation,
                        104,
                        &policy,
                    )
                });
                // Lane 101 is in cooldown, so Phase 0 must count only the
                // remaining 16 eligible lanes on rank 0 (and 10 elsewhere).
                assert_eq!(
                    summary.eligible_decode_lanes,
                    if rank == 0 { 16 } else { 10 },
                    "Phase-0 eligible_decode_lanes must exclude per-lane cooldown"
                );
                let phase0 = rb
                    .exchange_summary_and_check(rank, summary, &buckets, 1, 104, &policy, &aborted)
                    .expect("phase0");
                assert!(phase0.triggered);
                // Only rank 0 is overloaded (> 16), so ranks 1..3 skip candidate builds.
                assert_eq!(phase0.is_source(rank), rank == 0);
                assert_eq!(phase0.is_dst(rank), rank != 0);

                let snap = serving.build_wide_rebalance_snapshot_for_phase0(
                    rb, &mut epoch, &lives, 104, 128, &policy, summary, phase0,
                );
                if rank != 0 {
                    assert!(snap.candidates.is_empty());
                } else {
                    assert_eq!(snap.candidates.len(), 17);
                    assert_eq!(snap.candidates[0].last_migrated_step, Some(96));
                    assert_eq!(snap.candidates[1].last_migrated_step, None);
                }
                let plan = rb
                    .exchange_and_plan_inner(rank, snap, &buckets, 1, 104, &policy, &aborted, false)
                    .expect("phase1")
                    .expect("BucketDrop 32 -> 16");
                assert_eq!(plan.moves.len(), 1);
                // Lane 101 is in cooldown so lane 103 must be chosen instead.
                assert_ne!(plan.moves[0].lane_id, dual_mode_lane_id(0, 101));
                assert_eq!(plan.moves[0].src_rank, 0);
                assert_eq!(plan.moves[0].dst_rank, 1);
            })
        })
        .collect();
    for h in handles {
        h.join().expect("rank thread");
    }
    assert_eq!(
        rb.stats().checks_total,
        1,
        "Phase 0 + Phase 1 must increment checks_total exactly once"
    );
    assert_eq!(rb.stats().plans_total, 1);
}

#[test]
#[ignore = "run with --release -- --ignored --nocapture for A/B wall-clock numbers"]
fn bench_wide_rebalance_two_phase_vs_legacy_balanced_fleet() {
    let buckets = [1usize, 2, 4, 8, 16, 32, 64, 128, 256];
    let policy = WideRebalancePolicy::default();
    let page_tokens = 128usize;

    for &(lanes_per_rank, ctx_tokens, cached_entries, iters) in &[
        (32usize, 32_768usize, 64usize, 40usize),
        (128usize, 65_536usize, 128usize, 16usize),
        (256usize, 131_072usize, 256usize, 8usize),
    ] {
        let world =
            RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(30)).expect("world");
        let dm = Arc::new(crate::dual_mode::runtime::DualModeWorldState::new(
            crate::dual_mode::DualModePolicy::for_narrow_lanes(4, 16),
        ));
        let rb = world.wide_rebalance();
        rb.record_lane_migrated(999_999, 1, 1);

        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.rank = 0;
        serving.generation = 1;
        serving.max_batch = 256;
        serving.page_tokens = page_tokens;
        let blocks_per_lane = ctx_tokens / page_tokens;
        let pool = ember_core::PagePool::new(lanes_per_rank * blocks_per_lane + 256);
        serving.kv_pool = Some(pool.clone());

        // Seed resident cached entries so `(*resident_arc).clone()` reflects
        // realistic `BTreeSet<BlockDigest>` size in steady serving.
        for c in 0..cached_entries {
            let toks: Vec<u32> = (0..(16 * page_tokens) as u32)
                .map(|i| ((c as u32) << 16) ^ i)
                .collect();
            let entry = crate::serve::cache::CachedPrefix {
                key: crate::prefix_cache::PackageIdentity::new(
                    crate::prefix_cache::PrefixIdentity {
                        tokens: toks.into(),
                        render: crate::prefix_cache::RenderIdentity {
                            style: 0,
                            thinking: false,
                        },
                        images: Vec::new(),
                        page_tokens: page_tokens as u32,
                    },
                ),
                slot: 100 + c as i64,
                page_base: 0,
                pages: (0..16).map(|p| (c * 16 + p) as i32).collect(),
                lease: None,
                stored_pages: 16,
                page_count: 16,
                snapshot_pages: 0..0,
                in_use: false,
                shared_readers: 0,
                row_reuse_inflight: false,
                poisoned: false,
                host_origin: None,
                writer: None,
                seq: (c + 1) as u64,
                last_used: (c + 1) as u64,
                last_active_ms: 0,
                arm: crate::prefix_cache::StateArm::Speculative,
                chain: None,
                link: None,
            };
            serving.cached.push_back(entry);
        }

        let lives: Vec<Live> = (0..lanes_per_rank)
            .map(|i| make_eligible_decode_lane(i as i64, i as u64 + 1, ctx_tokens, &pool))
            .collect();

        let mut epoch_legacy = DualModeEpochState::new(
            Arc::clone(&dm),
            crate::serve::dp_ep_wave::dual_mode_step::NarrowGraphMenu::default(),
        );
        let mut epoch_opt = DualModeEpochState::new(
            Arc::clone(&dm),
            crate::serve::dp_ep_wave::dual_mode_step::NarrowGraphMenu::default(),
        );

        // Warm both digest caches once so legacy measures steady-state cloning/locking,
        // not cold one-time hashing.
        let _ = serving.build_wide_rebalance_snapshot(
            rb,
            &mut epoch_legacy,
            &lives,
            8,
            0,
            page_tokens,
            &policy,
        );
        let _ = epoch_opt.digests.refresh_cached_with_peer(
            &serving.cached,
            &serving.peer_block_cache,
            page_tokens,
        );

        // Legacy per-rank check cost (snapshot build + BTreeSet clone + per-lane digest clone + locks + planner).
        let t0 = Instant::now();
        let mut legacy_sink = 0usize;
        for iter in 0..iters {
            let resident_arc = epoch_legacy.digests.refresh_cached_with_peer(
                &serving.cached,
                &serving.peer_block_cache,
                page_tokens,
            );
            let cloned_resident: BTreeSet<BlockDigest> = (*resident_arc).clone();
            let occupied = occupied_request_slots(&lives, serving.max_batch).len();
            let mut cands = Vec::with_capacity(lanes_per_rank);
            for lane in &lives {
                let Some((src_slot, consumed_tokens, total_pages)) =
                    serving.lane_candidate_admissible(lane, page_tokens, &policy)
                else {
                    continue;
                };
                let lane_id = dual_mode_lane_id(0, lane.lane_uid);
                let digs = epoch_legacy
                    .digests
                    .lane_block_digests_seeded_with_salt(
                        lane_id,
                        &lane.ids,
                        &lane.out,
                        consumed_tokens / page_tokens,
                        page_tokens,
                        &serving.cached,
                        lane.resume.prefix_slot,
                        lane.cache_salt,
                    )
                    .to_vec();
                let last =
                    rb.lane_last_migrated_step_for_epoch(lane.lane_uid, 1, 16 + (iter as u64) * 8);
                cands.push(MigrationCandidate {
                    lane_id,
                    src_slot,
                    consumed_tokens,
                    remaining_budget: lane_remaining_budget(lane),
                    penalties_active: false,
                    last_migrated_step: last,
                    whole_block_digests: digs,
                    total_pages,
                });
            }
            legacy_sink = legacy_sink.wrapping_add(cloned_resident.len() + cands.len() + occupied);
        }
        let legacy_us = (t0.elapsed().as_secs_f64() * 1.0e6) / (iters as f64);

        // New 2-phase per-rank check cost (summary build + wide_rebalance_phase0).
        let opt_iters = iters * 200;
        let t1 = Instant::now();
        let mut opt_sink = 0usize;
        for iter in 0..opt_iters {
            let sum = serving.build_wide_rebalance_summary(&lives, 0, page_tokens, &policy);
            let all = [
                sum,
                WideRankLoadSummary { rank: 1, ..sum },
                WideRankLoadSummary { rank: 2, ..sum },
                WideRankLoadSummary { rank: 3, ..sum },
            ];
            let p0 = wide_rebalance_phase0(&all, &buckets, 16 + (iter as u64) * 8, None, &policy);
            opt_sink = opt_sink.wrapping_add(usize::from(p0.triggered) + sum.free_request_slots);
        }
        let opt_us = (t1.elapsed().as_secs_f64() * 1.0e6) / (opt_iters as f64);

        eprintln!(
            "BENCH wide_rebalance C={} ({lanes_per_rank}/rank, {}k ctx, {} cached): \
             legacy={legacy_us:.1} us/check, two_phase={opt_us:.2} us/check, \
             speedup={:.1}x (sinks={legacy_sink}/{opt_sink})",
            lanes_per_rank * 4,
            ctx_tokens / 1024,
            cached_entries,
            legacy_us / opt_us.max(1e-6),
        );
    }
}

#[test]
fn wide_rebalance_reclaims_warm_vram_idle_prefixes_without_false_kv_pressure_or_stage1b_abort() {
    use crate::prefix_cache::{PackageIdentity, PrefixIdentity, RenderIdentity, StateArm};
    use crate::serve::CachedPrefix;

    // 1. Single-tier warm KV pool (`free_pages == 0`): 8 pinned `in_use` pages
    //    + 2 unpinned `peer_block_cache` pages + 118 idle `self.cached` pages.
    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.page_tokens = 128;
    serving.max_batch = 16;
    let pool = ember_core::PagePool::new(128);
    serving.kv_pool = Some(pool.clone());

    for k in 0..2u8 {
        let lease = pool.lease(1).expect("peer lease");
        let pid = lease.pages()[0] as u32;
        serving
            .peer_block_cache
            .insert([0xD0 + k; 16], pid, Some(lease));
    }
    let make_cached = |slot: i64, lease: ember_core::PageLease, in_use: bool, seq: u64| {
        let pages: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
        let count = pages.len();
        CachedPrefix {
            key: PackageIdentity::new(PrefixIdentity {
                tokens: vec![(1000 + slot) as u32; count * 128].into(),
                render: RenderIdentity {
                    style: 0,
                    thinking: false,
                },
                images: Vec::new(),
                page_tokens: 128,
            }),
            slot,
            page_base: pages[0] as i64,
            pages,
            lease: Some(lease),
            stored_pages: count,
            page_count: count,
            snapshot_pages: 0..0,
            in_use,
            shared_readers: u32::from(in_use),
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: None,
            writer: None,
            seq,
            last_used: seq,
            last_active_ms: 0,
            arm: StateArm::Speculative,
            chain: None,
            link: None,
        }
    };
    serving
        .cached
        .push_back(make_cached(10, pool.lease(8).expect("pinned"), true, 1));
    for idx in 0..5i64 {
        let pages = if idx == 4 { 22 } else { 24 };
        serving.cached.push_back(make_cached(
            11 + idx,
            pool.lease(pages).expect("idle"),
            false,
            2 + idx as u64,
        ));
    }
    assert_eq!(pool.free_pages(), 0);

    let policy = WideRebalancePolicy::default();
    let summary = serving.build_wide_rebalance_summary(&[], 0, 128, &policy);
    assert_eq!(
        summary.free_kv_pages, 120,
        "summary must include reclaimable peer_block_cache + idle SessionCache pages (excluding in_use)"
    );
    assert_eq!(summary.total_kv_pages, 128);
    assert!(
        summary.free_kv_bps() >= 9_000,
        "warm idle prefix cache must not false-trigger KvPressure (<1500 bps)"
    );

    let (_lease, dst_pages) = serving
        .reserve_wide_rebalance_dst_lease(2, 16, 777)
        .expect("Stage 1b dst lease must reclaim idle VRAM prefixes instead of aborting");
    assert_eq!(dst_pages.len(), 16);
    assert_eq!(
        pool.stats().refusals,
        0,
        "warm Stage 1b reclamation must never probe with doomed leases or increment pool refusals"
    );
    assert_eq!(
        serving.peer_block_cache.len(),
        0,
        "unpinned peer_block_cache must be reclaimed first"
    );
    assert!(
        serving.cached.iter().any(|e| e.slot == 10 && e.in_use),
        "pinned in_use prefix must never be evicted by Stage 1b reclamation"
    );

    // 2. Two-Tier VMM pool (16 VRAM + 32 Host-VMM):
    //    - OLDER idle Host-VMM `peer_block_cache` (2 pages) + OLDER idle
    //      Host-VMM `self.cached` prefix (`seq = 1`, `last_used = 1`, 14 pages)
    //    - NEWER unpinned VRAM `peer_block_cache` (2 pages) + 4 pinned VRAM
    //      + 10 idle VRAM `self.cached` prefixes (`seq = 10..12`, `last_used = 10..12`)
    //    Reclaiming VRAM for Stage 1b MUST reclaim strictly physical VRAM
    //    and leave `host_vmm_in_use` (and every older Host-VMM entry) intact.
    let mut tiered_serving = crate::serve::tests::replay_serving(false, &[], false);
    tiered_serving.page_tokens = 128;
    tiered_serving.max_batch = 16;
    let tiered_pool = ember_core::PagePool::with_tiers(
        16,
        32,
        ember_core::KvHygiene::Off,
        ember_core::PageAllocPolicy::default(),
    );
    tiered_serving.kv_pool = Some(tiered_pool.clone());
    // Insert OLDER Host-VMM peer blocks before NEWER VRAM peer blocks.
    for k in 0..2u8 {
        let hl = tiered_pool
            .lease_in_tier(ember_core::PageTier::HostVmm, 1)
            .expect("older host peer block");
        let pid = hl.pages()[0] as u32;
        assert!(pid >= 16);
        tiered_serving
            .peer_block_cache
            .insert([0xA0 + k; 16], pid, Some(hl));
    }
    for k in 0..2u8 {
        let vl = tiered_pool
            .lease_in_tier(ember_core::PageTier::Vram, 1)
            .expect("newer vram peer block");
        let pid = vl.pages()[0] as u32;
        assert!(pid < 16);
        tiered_serving
            .peer_block_cache
            .insert([0xB0 + k; 16], pid, Some(vl));
    }
    // Push OLDER idle Host-VMM cached prefix (`seq = 1`, `last_used = 1`)
    // ahead of pinned VRAM (`seq = 2`) and NEWER idle VRAM (`seq = 10..12`).
    tiered_serving.cached.push_back(make_cached(
        30,
        tiered_pool
            .lease_in_tier(ember_core::PageTier::HostVmm, 14)
            .expect("older idle host"),
        false,
        1,
    ));
    tiered_serving.cached.push_back(make_cached(
        20,
        tiered_pool
            .lease_in_tier(ember_core::PageTier::Vram, 4)
            .expect("pinned vram"),
        true,
        2,
    ));
    for (idx, pages) in [4usize, 4, 2].into_iter().enumerate() {
        tiered_serving.cached.push_back(make_cached(
            21 + idx as i64,
            tiered_pool
                .lease_in_tier(ember_core::PageTier::Vram, pages)
                .expect("newer idle vram"),
            false,
            10 + idx as u64,
        ));
    }
    assert_eq!(tiered_pool.tier_stats().vram_free, 0);
    assert_eq!(tiered_pool.tier_stats().host_vmm_in_use, 16);
    assert_eq!(tiered_pool.tier_stats().host_vmm_free, 16);

    let tsum = tiered_serving.build_wide_rebalance_summary(&[], 0, 128, &policy);
    assert_eq!(
        tsum.free_kv_pages, 12,
        "Two-Tier VMM summary must count strictly idle VRAM pages (2 peer + 10 cached, never Host-VMM)"
    );
    assert_eq!(tsum.total_kv_pages, 16);

    let host_in_use_before = tiered_pool.tier_stats().host_vmm_in_use;
    let (vram_dst, vram_pages) = tiered_serving
        .reserve_wide_rebalance_dst_lease(3, 8, 778)
        .expect(
        "8-page VRAM dst lease must reclaim newer idle VRAM pages without touching older Host-VMM",
    );
    assert!(vram_pages.iter().all(|&p| p < 16));
    assert_eq!(
        tiered_pool.tier_stats().host_vmm_in_use,
        host_in_use_before,
        "Two-Tier VMM Stage 1b reclamation must NEVER evict older Host-NUMA VMM prefixes or peer blocks"
    );
    assert!(
        tiered_serving.cached.iter().any(|e| e.slot == 30),
        "older idle Host-VMM cached prefix (slot 30, seq=1) must remain resident"
    );
    assert!(
        tiered_serving
            .peer_block_cache
            .lookup_page([0xA0; 16])
            .is_some()
            && tiered_serving
                .peer_block_cache
                .lookup_page([0xA1; 16])
                .is_some(),
        "older Host-VMM peer_block_cache entries must remain resident"
    );
    assert!(
        tiered_serving
            .peer_block_cache
            .lookup_page([0xB0; 16])
            .is_none()
            && tiered_serving
                .peer_block_cache
                .lookup_page([0xB1; 16])
                .is_none(),
        "newer VRAM peer_block_cache entries must be reclaimed first"
    );
    // Only 4 idle VRAM pages remain (2 free + 2 idle cached); requesting 8 more
    // must fail closed without touching Host-VMM.
    assert!(tiered_serving
        .reserve_wide_rebalance_dst_lease(4, 8, 779)
        .is_err());
    assert_eq!(
        tiered_pool.stats().refusals,
        0,
        "Two-Tier VMM warm reclamation and fail-closed headroom decline must never increment pool refusals"
    );
    assert_eq!(tiered_pool.tier_stats().host_vmm_in_use, host_in_use_before);
    drop(vram_dst);
}

#[test]
fn wide_rebalance_world_tracks_per_reason_plans_and_migrations() {
    let rb = WideRebalanceWorld::new(4, Duration::from_secs(1));
    rb.record_commit(
        0,
        1,
        100,
        WideRebalanceReason::BucketDrop {
            bucket_before: 16,
            bucket_after: 8,
        },
        3,
    );
    rb.record_commit(
        0,
        1,
        108,
        WideRebalanceReason::BucketDropProgress {
            bucket_before: 128,
            target_bucket: 64,
        },
        12,
    );
    rb.record_commit(
        0,
        1,
        116,
        WideRebalanceReason::PrefillEvacuation { prefill_rank: 1 },
        2,
    );
    rb.record_commit(
        0,
        1,
        124,
        WideRebalanceReason::KvPressure { pressured_rank: 2 },
        1,
    );
    let st = rb.stats();
    assert_eq!(st.migrations_total, 18);
    assert_eq!(st.migrations_by_reason, [3, 12, 2, 1]);
    assert_eq!(
        st.migrations_by_reason.iter().sum::<u64>(),
        st.migrations_total
    );
}

#[test]
fn wide_rebalance_summary_tracks_remaining_collective_prefill_tokens_across_chunks() {
    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.max_batch = 32;
    serving.page_tokens = 128;
    let pool = ember_core::PagePool::new(1024);
    serving.kv_pool = Some(pool.clone());
    let policy = WideRebalancePolicy::default();

    // 16,896-token prompt staged as init1 + 4x prefill4096 + terminal_prefill512 + snapshot1.
    let mut lane = make_eligible_decode_lane(0, 901, 16_896, &pool);
    let mk_rep = |graph: &str, start: usize, end: usize, seq: i64| crate::contract_stage::Report {
        graph: graph.to_string(),
        bytes: 64,
        skipped: Vec::new(),
        sample: graph.starts_with("terminal_"),
        pending_input: false,
        prompt_start: start,
        prompt_end: end,
        frame: 0,
        sequence: seq,
        boundary: None,
    };
    let mut prefill = Serving::scripted_prefill_ladder(&lane);
    prefill.reports = vec![
        mk_rep("init1", 0, 0, 1),
        mk_rep("prefill4096", 0, 4096, 2),
        mk_rep("prefill4096", 4096, 8192, 3),
        mk_rep("prefill4096", 8192, 12288, 4),
        mk_rep("prefill4096", 12288, 16384, 5),
        mk_rep("terminal_prefill512", 16384, 16896, 6),
        mk_rep("snapshot1", 0, 0, 7),
    ];
    prefill.next = 0;
    lane.prefill = Some(Box::new(prefill));

    // Before any chunk runs: full 16,896 collective prefill tokens remain.
    let sum0 = serving.build_wide_rebalance_summary(std::slice::from_ref(&lane), 0, 128, &policy);
    assert_eq!(sum0.queued_prefill_tokens, 16_896);

    // After 3 chunks complete (`next = 4`): 4,096 + 512 = 4,608 remain (>= 4,096).
    lane.prefill.as_mut().unwrap().next = 4;
    let sum4 = serving.build_wide_rebalance_summary(std::slice::from_ref(&lane), 0, 128, &policy);
    assert_eq!(sum4.queued_prefill_tokens, 4_608);

    // Only the 512-token terminal chunk remains (`next = 5`): 512 < 4,096 so
    // late-stage prefill no longer false-triggers PrefillEvacuation.
    lane.prefill.as_mut().unwrap().next = 5;
    let sum5 = serving.build_wide_rebalance_summary(std::slice::from_ref(&lane), 0, 128, &policy);
    assert_eq!(sum5.queued_prefill_tokens, 512);

    // Only trailing rank-local snapshot1 remains (`next = 6`): 0 collective tokens left.
    lane.prefill.as_mut().unwrap().next = 6;
    let sum6 = serving.build_wide_rebalance_summary(std::slice::from_ref(&lane), 0, 128, &policy);
    assert_eq!(sum6.queued_prefill_tokens, 0);
}

#[test]
fn wide_rebalance_summary_excludes_host_return_pending_lanes_from_demand() {
    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.max_batch = 16;
    serving.page_tokens = 128;
    let pool = ember_core::PagePool::new(256);
    serving.kv_pool = Some(pool.clone());
    let policy = WideRebalancePolicy::default();

    let decode_lane = make_eligible_decode_lane(0, 301, 256, &pool);
    let mut pending_decode = make_eligible_decode_lane(1, 302, 256, &pool);
    pending_decode.resume.prefix_slot = crate::serve::lanes::HOST_RETURN_PENDING_SLOT;
    pending_decode.resume.snapshot_slot = crate::serve::lanes::HOST_RETURN_PENDING_SLOT;
    let mut pending_prefill = make_eligible_decode_lane(2, 303, 2048, &pool);
    pending_prefill.resume.prefix_slot = crate::serve::lanes::HOST_RETURN_PENDING_SLOT;
    pending_prefill.resume.snapshot_slot = crate::serve::lanes::HOST_RETURN_PENDING_SLOT;
    pending_prefill.prefill = Some(Box::new(Serving::scripted_prefill_ladder(&pending_prefill)));

    let lives = [decode_lane, pending_decode, pending_prefill];
    let summary = serving.build_wide_rebalance_summary(&lives, 0, 128, &policy);
    assert_eq!(summary.active_decode_lanes, 1);
    assert_eq!(summary.eligible_decode_lanes, 1);
    assert_eq!(summary.queued_prefill_tokens, 0);
    // Pending host-return lanes still occupy their physical request slots.
    assert_eq!(summary.free_request_slots, 13);
}

#[test]
fn wide_rebalance_dedups_against_active_live_decode_lane_vram_blocks_and_excludes_host_vmm_and_images(
) {
    use crate::dual_mode::digest_cache::DualModeDigestCache;
    use crate::session_cache::BlockChain;

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.rank = 1;
    serving.page_tokens = 128;
    serving.max_batch = 16;
    // Two-tier VMM pool: 16 physical VRAM pages (0..16) + 16 Host-VMM pages (16..32).
    let pool = ember_core::PagePool::with_tiers(
        16,
        16,
        ember_core::KvHygiene::Off,
        ember_core::PageAllocPolicy::default(),
    );
    serving.kv_pool = Some(pool.clone());

    // Shared 4-block (512-token) system preamble held ONLY by active live decode
    // lanes on dst_rank (`self.cached` and `self.peer_block_cache` are both empty!).
    let shared_tokens: Vec<u32> = (0..512u32).map(|i| 5000 + i).collect();
    let shared_digests = BlockChain::new(128, [0u8; 32], &shared_tokens)
        .hashes()
        .to_vec();
    assert_eq!(shared_digests.len(), 4);

    // Live lane A: active text decode lane with blocks 0..2 in physical VRAM (<16)
    // and blocks 2..4 in Host-NUMA VMM (>=16).
    let vram_lease_a = pool
        .lease_in_tier(ember_core::PageTier::Vram, 2)
        .expect("vram lease a");
    let host_lease_a = pool
        .lease_in_tier(ember_core::PageTier::HostVmm, 2)
        .expect("host lease a");
    let vram_p0 = vram_lease_a.pages()[0] as u32;
    let vram_p1 = vram_lease_a.pages()[1] as u32;
    let host_p2 = host_lease_a.pages()[0] as u32;
    let host_p3 = host_lease_a.pages()[1] as u32;
    let (sa, _ca) = loopback_pair();
    let mut live_a = test_live(crate::serve::NetConn::new(sa));
    live_a.lane_uid = 801;
    live_a.slot = 0;
    live_a.state_slot = 1;
    live_a.ids = Arc::new(shared_tokens.clone());
    live_a.generated = 1;
    live_a.budget = 64;
    live_a.pending = 7;
    live_a.pages = vec![
        vram_p0 as i32,
        vram_p1 as i32,
        host_p2 as i32,
        host_p3 as i32,
    ];
    live_a.pool_lease = Some(vram_lease_a);

    // Live lane B: multimodal (`had_images = true`) lane holding block 2 in VRAM —
    // MUST be excluded so image-embedded KV pages are never aliased to text digests.
    let vram_lease_b = pool
        .lease_in_tier(ember_core::PageTier::Vram, 4)
        .expect("vram lease b");
    let (sb, _cb) = loopback_pair();
    let mut live_img = test_live(crate::serve::NetConn::new(sb));
    live_img.lane_uid = 802;
    live_img.slot = 1;
    live_img.state_slot = 2;
    live_img.ids = Arc::new(shared_tokens);
    live_img.generated = 1;
    live_img.budget = 64;
    live_img.pending = 8;
    live_img.had_images = true;
    live_img.pages = vram_lease_b.pages().iter().map(|&p| p as i32).collect();
    live_img.pool_lease = Some(vram_lease_b);

    let lives = [live_a, live_img];

    // 1. Phase-1 snapshot advertises VRAM blocks 0..2 from active text live_a,
    //    excludes Host-VMM blocks 2..4, and excludes multimodal live_img.
    let world =
        RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5)).expect("world");
    let dm = Arc::new(crate::dual_mode::runtime::DualModeWorldState::new(
        crate::dual_mode::DualModePolicy::for_narrow_lanes(4, 16),
    ));
    let mut epoch = DualModeEpochState::new(
        dm,
        crate::serve::dp_ep_wave::dual_mode_step::NarrowGraphMenu::default(),
    );
    let policy = WideRebalancePolicy::default();
    let snap = serving.build_wide_rebalance_snapshot(
        world.wide_rebalance(),
        &mut epoch,
        &lives,
        16,
        0,
        128,
        &policy,
    );
    assert!(snap.resident_digests.contains(&shared_digests[0]));
    assert!(snap.resident_digests.contains(&shared_digests[1]));
    assert!(
        !snap.resident_digests.contains(&shared_digests[2]),
        "Host-VMM block 2 on live_a and multimodal block 2 on live_img must not be advertised"
    );
    assert!(!snap.resident_digests.contains(&shared_digests[3]));

    // 2. Stage-2 resolver maps blocks 0..2 directly to live_a's VRAM pages,
    //    respects `dst_leased_pages`, and excludes Host-VMM + multimodal blocks.
    let mut digest_cache = DualModeDigestCache::default();
    let resolved = serving.resolve_wide_rebalance_dst_resident_pages(
        &mut digest_cache,
        &lives,
        &shared_digests,
        &BTreeSet::new(),
        true,
    );
    assert_eq!(resolved.get(&shared_digests[0]), Some(&vram_p0));
    assert_eq!(resolved.get(&shared_digests[1]), Some(&vram_p1));
    assert_eq!(resolved.get(&shared_digests[2]), None);
    assert_eq!(resolved.get(&shared_digests[3]), None);

    let exclude_p0: BTreeSet<u32> = [vram_p0].into_iter().collect();
    let resolved_ex = serving.resolve_wide_rebalance_dst_resident_pages(
        &mut digest_cache,
        &lives,
        &shared_digests,
        &exclude_p0,
        false,
    );
    assert_eq!(resolved_ex.get(&shared_digests[0]), None);
    assert_eq!(resolved_ex.get(&shared_digests[1]), Some(&vram_p1));
    drop(host_lease_a);
}

#[test]
fn wide_rebalance_borrows_idle_overflow_transfer_row_when_hot_ring_is_pinned_and_preserves_boot_reservation(
) {
    use crate::prefix_cache::{PackageIdentity, PrefixIdentity, RenderIdentity, StateArm};
    use crate::serve::snapshot_overflow::SnapshotOverflow;
    use crate::serve::CachedPrefix;

    // Reproduce live DSV4.1 Flash (`--max-batch 256`):
    // - live execution rows `1..=256` (`live_state_slot(256) == 257`)
    // - 7 physical hot snapshot rows `[257..=263]`
    // - 1 carved overflow transfer row `264` permanently held in `reserved_snapshots`
    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.rank = 0;
    serving.max_batch = 256;
    serving.page_tokens = 128;
    serving.slot_lo = 257;
    serving.slot_hi = 263;
    let transfer_row = 264i64;
    serving.reserved_snapshots.insert(transfer_row);
    let overflow =
        SnapshotOverflow::new(16, 16, 264, &[transfer_row], 4096).expect("overflow tier");
    serving.overflow = Some(overflow);

    // Pin all 7 physical hot snapshot rows `[257..=263]` as `in_use`
    // (matching `c4b6b40f8` under 147-191 live prefix tickets).
    for (idx, slot) in (257i64..=263i64).enumerate() {
        serving.cached.push_back(CachedPrefix {
            key: PackageIdentity::new(PrefixIdentity {
                tokens: vec![(9000 + idx) as u32; 128].into(),
                render: RenderIdentity {
                    style: 0,
                    thinking: false,
                },
                images: Vec::new(),
                page_tokens: 128,
            }),
            slot,
            page_base: idx as i64,
            pages: vec![idx as i32],
            lease: None,
            stored_pages: 1,
            page_count: 1,
            snapshot_pages: 0..0,
            in_use: true,
            shared_readers: 1,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: None,
            writer: None,
            seq: (idx + 1) as u64,
            last_used: (idx + 1) as u64,
            last_active_ms: 0,
            arm: StateArm::Speculative,
            chain: None,
            link: None,
        });
    }

    // With all 7 hot rows pinned and overflow `transfer_row` idle, available_tx_rows == 1.
    assert_eq!(
        serving.count_wide_rebalance_available_tx_rows(&[], Some(265)),
        1
    );

    let dm = Arc::new(crate::dual_mode::runtime::DualModeWorldState::new(
        crate::dual_mode::DualModePolicy::for_narrow_lanes(4, 16),
    ));
    let mut epoch = DualModeEpochState::new(
        dm,
        crate::serve::dp_ep_wave::dual_mode_step::NarrowGraphMenu::default(),
    );
    let mut reserved_tx_rows = Vec::new();
    let mut borrowed_overflow_scratch = None;

    // First allocation falls back cleanly to carved `transfer_row = 264`.
    let row = serving
        .alloc_wide_rebalance_transfer_snapshot_row(
            &[],
            &mut epoch,
            &[],
            Some(265),
            &mut reserved_tx_rows,
            &mut borrowed_overflow_scratch,
        )
        .expect("must fall back to idle carved overflow transfer_row when hot ring is pinned");
    assert_eq!(row, transfer_row as usize);
    assert_eq!(borrowed_overflow_scratch, Some(transfer_row));
    assert!(
        reserved_tx_rows.is_empty(),
        "borrowed overflow transfer_row must NOT enter reserved_tx_rows"
    );
    assert!(!serving.overflow.as_ref().unwrap().scratch_available());
    assert_eq!(
        serving.count_wide_rebalance_available_tx_rows(&[], Some(265)),
        0,
        "while transfer_row is held, available_tx_rows must report 0"
    );

    // Second concurrent allocation while transfer_row is held fails closed.
    assert!(serving
        .alloc_wide_rebalance_transfer_snapshot_row(
            &[],
            &mut epoch,
            &[],
            Some(265),
            &mut reserved_tx_rows,
            &mut borrowed_overflow_scratch,
        )
        .is_err());

    // Release restores scratch availability AND preserves permanent boot reservation.
    serving
        .release_wide_rebalance_transfer_rows(&reserved_tx_rows, borrowed_overflow_scratch.take());
    assert!(serving.overflow.as_ref().unwrap().scratch_available());
    assert!(
        serving.reserved_snapshots.contains(&transfer_row),
        "releasing borrowed overflow scratch must NEVER remove permanent boot reservation"
    );
    assert_eq!(
        serving.count_wide_rebalance_available_tx_rows(&[], Some(265)),
        1
    );
}

#[test]
fn wide_rebalance_abort_cooldown_prevents_tight_spin_abort_loop() {
    let rb = WideRebalanceWorld::new(4, Duration::from_secs(1));
    assert_eq!(rb.last_rebalance_step_for_epoch(1, 32), None);

    // Non-rank-0 calls are no-ops; rank 0 sets the epoch/step cooldown.
    rb.record_abort_cooldown(1, 1, 32);
    assert_eq!(rb.last_rebalance_step_for_epoch(1, 32), None);
    rb.record_abort_cooldown(0, 1, 32);
    assert_eq!(rb.last_rebalance_step_for_epoch(1, 40), Some(32));

    // Phase-0 evaluation at step 40 (`40 - 32 = 8 < 16`) short-circuits under cooldown.
    let policy = WideRebalancePolicy::default();
    let buckets = [1usize, 2, 4, 8, 16, 32, 64];
    let mk = |rank: usize, active: usize| WideRankLoadSummary {
        rank,
        active_decode_lanes: active,
        eligible_decode_lanes: active,
        queued_prefill_tokens: 0,
        free_kv_pages: 4000,
        total_kv_pages: 8000,
        free_request_slots: 64 - active,
        request_slot_capacity: 64,
        available_tx_rows: 1,
    };
    let summaries = [mk(0, 17), mk(1, 10), mk(2, 10), mk(3, 10)];
    assert!(
        !wide_rebalance_phase0(
            &summaries,
            &buckets,
            40,
            rb.last_rebalance_step_for_epoch(1, 40),
            &policy,
        )
        .triggered,
        "Phase 0 must respect abort cooldown within cooldown_rounds"
    );
    assert!(
        wide_rebalance_phase0(
            &summaries,
            &buckets,
            48,
            rb.last_rebalance_step_for_epoch(1, 48),
            &policy,
        )
        .triggered,
        "Phase 0 must resume once cooldown_rounds have elapsed"
    );
}

#[test]
fn wide_rebalance_fails_closed_without_kv_pool_preserving_static_windows() {
    // Regression for `device error 288 (PAGED_BATCH: validation)` in non-pooled
    // static-window mode (`self.kv_pool.is_none()`, e.g. legacy `--prefix-cache`):
    // `grow_decode_pages` is a no-op without a `PagePool`, so migrating a lane
    // whose static full-budget window is 4 pages (`prompt=328, budget=96`) at
    // `consumed=354` previously truncated `lane.pages` to 3 pages via the
    // hardcoded `dst_slot * 64` fallback and faulted on the first crossing of
    // token 384 (`page_tables[slot, 3] == -1`).
    let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_millis(200))
        .expect("4-rank world");
    let contract = dp4_contract()
        .with_dp_ep_narrow_lanes(16)
        .expect("narrow lanes");
    world.install_parallelism(contract).expect("install dp4");
    let dm = world.dual_mode_arc().expect("dual mode");
    let mem = make_4rank_memory();
    for r in 0..4 {
        let _ = dm.register_peer_memory(mem.rank_memory(r).unwrap().clone());
    }

    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.rank = 0;
    serving.max_batch = 64;
    serving.page_tokens = 128;
    serving.slot_lo = 65;
    serving.slot_hi = 72;
    serving.next_slot = 65;
    serving.kv_pool = None;
    serving
        .contracts
        .model
        .graphs
        .push(ember_core::GraphContract {
            name: "restore1".to_string(),
            kind: crate::contract_stage::kind::RESTORE,
            inputs: Vec::new(),
            draft_cursor_lag: None,
            pending_token: None,
            state_rows_per_request: 1,
        });
    serving
        .contracts
        .model
        .graphs
        .push(ember_core::GraphContract {
            name: "snapshot1".to_string(),
            kind: crate::contract_stage::kind::SNAPSHOT,
            inputs: Vec::new(),
            draft_cursor_lag: None,
            pending_token: None,
            state_rows_per_request: 1,
        });

    let (server_sock, _client_sock) = loopback_pair();
    let mut lane = test_live(crate::serve::NetConn::new(server_sock));
    lane.lane_uid = 404;
    lane.slot = 0;
    lane.state_slot = 1;
    lane.ids = Arc::new(vec![7u32; 328]);
    lane.generated = 27;
    lane.out = vec![11u32; 27];
    lane.budget = 96;
    lane.pending = 42;
    // Static full-budget window: ceil((328 + 96) / 128) = 4 pages, no pool lease.
    lane.pages = vec![0, 1, 2, 3];
    lane.pool_lease = None;

    let policy = WideRebalancePolicy::default();
    assert!(
        !serving.lane_eligible_for_wide_rebalance(&lane, &policy),
        "non-pooled lane without kv_pool must never be eligible for Wide rebalance"
    );

    let summary =
        serving.build_wide_rebalance_summary(std::slice::from_ref(&lane), 0, 128, &policy);
    assert_eq!(summary.active_decode_lanes, 1);
    assert_eq!(summary.eligible_decode_lanes, 0);
    assert_eq!(summary.free_kv_pages, 0);
    assert_eq!(summary.total_kv_pages, 0);

    let mut epoch = DualModeEpochState::new(
        Arc::clone(&dm),
        crate::serve::dp_ep_wave::dual_mode_step::NarrowGraphMenu::default(),
    );
    let snap = serving.build_wide_rebalance_snapshot(
        world.wide_rebalance(),
        &mut epoch,
        std::slice::from_ref(&lane),
        24,
        0,
        128,
        &policy,
    );
    assert!(
        snap.candidates.is_empty(),
        "Phase 1 must emit zero rebalance candidates when kv_pool is None"
    );

    let err = serving
        .reserve_wide_rebalance_dst_lease(0, 3, 404)
        .expect_err("Stage 1b reservation must fail closed without a PagePool");
    assert!(
        err.to_string().contains("PagePool"),
        "expected PagePool refusal, got: {err:#}"
    );

    // Single-rank call to `try_wide_rebalance_step` proves it short-circuits
    // BEFORE any multi-rank barrier when `kv_pool` is `None` (no 200 ms timeout)
    // and leaves the lane's 4-page static window completely untouched.
    let mut lives = vec![lane];
    let moved = serving
        .try_wide_rebalance_step(&world, &mut epoch, &mut lives, 24, 0)
        .expect("kv_pool=None must short-circuit cleanly without blocking on peers");
    assert_eq!(moved, 0);
    assert_eq!(world.wide_rebalance().stats().checks_total, 0);
    assert_eq!(lives[0].pages, vec![0, 1, 2, 3]);

    // Contrast: with a paged `PagePool` and growable `PageLease`, the same lane
    // is eligible and Stage 1b leases real pool pages cleanly.
    let pool = ember_core::PagePool::new(64);
    serving.kv_pool = Some(pool.clone());
    let lease = pool.lease(4).expect("pool lease");
    lives[0].pages = lease.pages().iter().map(|&p| p as i32).collect();
    lives[0].pool_lease = Some(lease);
    assert!(serving.lane_eligible_for_wide_rebalance(&lives[0], &policy));
    let (dst_lease, dst_pages) = serving
        .reserve_wide_rebalance_dst_lease(1, 3, 404)
        .expect("pooled Stage 1b reservation succeeds");
    assert!(dst_lease.is_some());
    assert_eq!(dst_pages.len(), 3);
}
