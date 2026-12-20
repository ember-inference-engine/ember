use super::*;

#[test]
fn abort_phase1_mirror_releases_healthy_ranks_and_withholds_unproven_rank() {
    use std::cell::RefCell;

    struct TrackingResources {
        next_page: [u32; 3],
        active_pins_by_rank: [usize; 3],
        active_pages_by_rank: [usize; 3],
    }

    impl PeerMirrorResources for TrackingResources {
        fn pin_cached_block(&mut self, rank: usize, _digest: BlockDigest) -> Result<u32> {
            self.active_pins_by_rank[rank] += 1;
            Ok(2)
        }
        fn unpin_cached_block(&mut self, rank: usize, _digest: BlockDigest, _phys: u32) {
            self.active_pins_by_rank[rank] = self.active_pins_by_rank[rank].saturating_sub(1);
        }
        fn alloc_page(&mut self, rank: usize) -> Result<u32> {
            let page = self.next_page[rank];
            self.next_page[rank] += 1;
            self.active_pages_by_rank[rank] += 1;
            Ok(page)
        }
        fn free_page(&mut self, rank: usize, _phys: u32) {
            self.active_pages_by_rank[rank] = self.active_pages_by_rank[rank].saturating_sub(1);
        }
    }

    struct FailSyncBackend {
        fail_rank: usize,
        synced_ranks: RefCell<Vec<usize>>,
    }

    impl PeerCopyBackend for FailSyncBackend {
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
        fn stream_sync(&self, rank: usize, _stream: u64) -> Result<()> {
            self.synced_ranks.borrow_mut().push(rank);
            if rank == self.fail_rank {
                bail!("simulated mirror stream sync failure on rank {rank}");
            }
            Ok(())
        }
        fn event_record(&self, _rank: usize, _event: u64, _stream: u64) -> Result<()> {
            Ok(())
        }
        fn stream_wait_event(&self, _rank: usize, _stream: u64, _event: u64) -> Result<()> {
            Ok(())
        }
    }

    let memory = synthetic_memory(3, 32, 8);
    let backend = MockVramPeerBackend::from_memory(&memory);
    let geom = memory.transfer_geometry(128);
    let cached = digest(1);
    let mut cached_sets: Vec<BTreeSet<BlockDigest>> = vec![BTreeSet::new(); 3];
    cached_sets[1].insert(cached);
    cached_sets[2].insert(cached);
    let lanes = vec![WideLaneSnapshot {
        lane_id: 77,
        owner_rank: 0,
        owner_slot: 0,
        consumed_tokens: 2 * 128,
        pending_token: None,
        penalties_active: false,
        block_digests: vec![cached, digest(2)],
        page_ids: vec![5, 6],
    }];
    let plan = plan_wide_to_narrow(&lanes, 3, &cached_sets, &[100, 100, 100], 4, geom).unwrap();

    let mut resources = TrackingResources {
        next_page: [10, 10, 10],
        active_pins_by_rank: [0, 0, 0],
        active_pages_by_rank: [0, 0, 0],
    };
    let handle = begin_phase1_mirror(
        &plan,
        &memory,
        &[1, 2, 3],
        &[11, 12, 13],
        &backend,
        &mut resources,
    )
    .unwrap();
    assert!(resources.active_pins_by_rank[1] > 0 && resources.active_pins_by_rank[2] > 0);
    assert!(resources.active_pages_by_rank[1] > 0 && resources.active_pages_by_rank[2] > 0);

    // Rank 1 fails stream_sync while ranks 0 and 2 succeed: abort must keep
    // draining rank 2, release rank 2's resources, and WITHHOLD rank 1's
    // resources fail-closed so active DMA cannot alias freed pages.
    let fail_backend = FailSyncBackend {
        fail_rank: 1,
        synced_ranks: RefCell::new(Vec::new()),
    };
    let err = abort_phase1_mirror(handle, &[1, 2, 3], &fail_backend, &mut resources)
        .expect_err("stream sync failure must be reported");
    assert_eq!(*fail_backend.synced_ranks.borrow(), vec![0, 1, 2]);
    assert!(format!("{err:#}").contains("simulated mirror stream sync failure"));
    assert_eq!(
        resources.active_pins_by_rank[2], 0,
        "healthy rank 2 must release its pins"
    );
    assert_eq!(
        resources.active_pages_by_rank[2], 0,
        "healthy rank 2 must free its allocated pages"
    );
    assert!(
        resources.active_pins_by_rank[1] > 0 && resources.active_pages_by_rank[1] > 0,
        "unproven rank 1 must withhold pins and pages when stream_sync fails"
    );
}

#[test]
fn checkpoint_hydration_error_paths_validate_before_dma_and_withhold_unproven_ranks() {
    use crate::dual_mode::{PeerCachedPageBind, PeerPageCopy};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    struct CountingBackend {
        log: Arc<Mutex<Vec<&'static str>>>,
        copies: AtomicUsize,
        fail_copy_at: Option<usize>,
        fail_sync_rank: Option<usize>,
    }
    impl PeerCopyBackend for CountingBackend {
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
            let n = self.copies.fetch_add(1, Ordering::Relaxed) + 1;
            self.log.lock().unwrap().push("copy");
            if self.fail_copy_at == Some(n) {
                bail!("injected copy failure at #{n}");
            }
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
        fn stream_sync(&self, rank: usize, _stream: u64) -> Result<()> {
            self.log.lock().unwrap().push("sync");
            if self.fail_sync_rank == Some(rank) {
                bail!("injected stream sync failure on rank {rank}");
            }
            Ok(())
        }
        fn event_record(&self, _rank: usize, _event: u64, _stream: u64) -> Result<()> {
            Ok(())
        }
        fn stream_wait_event(&self, _rank: usize, _stream: u64, _event: u64) -> Result<()> {
            Ok(())
        }
    }

    let memory = synthetic_memory(3, 16, 8);
    let plan = CheckpointHydrationPlan {
        checkpoint_id: 91,
        source_rank: 2,
        hit_blocks: 2,
        hit_tokens: 256,
        cached_page_binds: vec![
            PeerCachedPageBind {
                lane_id: 91,
                dst_rank: 0,
                block_index: 0,
                block_digest: digest(1),
            },
            PeerCachedPageBind {
                lane_id: 91,
                dst_rank: 1,
                block_index: 0,
                block_digest: digest(1),
            },
        ],
        page_copies: vec![
            PeerPageCopy {
                lane_id: 91,
                src_rank: 2,
                dst_rank: 0,
                block_index: 1,
                src_page_id: 1,
                bytes: memory.total_page_bytes(),
            },
            PeerPageCopy {
                lane_id: 91,
                src_rank: 2,
                dst_rank: 1,
                block_index: 1,
                src_page_id: 1,
                bytes: memory.total_page_bytes(),
            },
        ],
        snapshot_copies: 2,
        prefix_reused_pages: 2,
        total_bytes: 0,
        bottleneck_bytes: 0,
        estimated_us: 0,
    };

    // 1. Missing destination snapshot slot fails before any pin, alloc, or DMA.
    let log = Arc::new(Mutex::new(Vec::new()));
    let backend = CountingBackend {
        log: Arc::clone(&log),
        copies: AtomicUsize::new(0),
        fail_copy_at: None,
        fail_sync_rank: None,
    };
    let (mut pins, mut allocs) = (0usize, 0usize);
    let err = execute_checkpoint_hydration(
        &plan,
        Some(0),
        &BTreeMap::new(),
        &memory,
        &[1, 2, 3],
        &backend,
        |_r, _d| {
            pins += 1;
            Ok(1)
        },
        |_r| {
            allocs += 1;
            Ok(2)
        },
        |_r, _d, _p| {},
        |_r, _p| {},
    )
    .unwrap_err();
    assert!(format!("{err:#}").contains("missing destination snapshot slot"));
    assert_eq!(
        (pins, allocs, backend.copies.load(Ordering::Relaxed)),
        (0, 0, 0)
    );

    // 2. Mid-DMA copy failure with healthy rollback sync drains streams BEFORE
    //    releasing all allocated pages and pins.
    let log = Arc::new(Mutex::new(Vec::new()));
    let backend = CountingBackend {
        log: Arc::clone(&log),
        copies: AtomicUsize::new(0),
        fail_copy_at: Some(2),
        fail_sync_rank: None,
    };
    let active_pins = std::cell::RefCell::new([0usize; 3]);
    let active_allocs = std::cell::RefCell::new([0usize; 3]);
    let dst_snaps = BTreeMap::from([(0usize, 1usize), (1usize, 1usize)]);
    let err = execute_checkpoint_hydration(
        &plan,
        Some(0),
        &dst_snaps,
        &memory,
        &[1, 2, 3],
        &backend,
        |r, _d| {
            active_pins.borrow_mut()[r] += 1;
            Ok(3)
        },
        |r| {
            active_allocs.borrow_mut()[r] += 1;
            Ok(4)
        },
        |r, _d, _p| {
            active_pins.borrow_mut()[r] -= 1;
            log.lock().unwrap().push("unpin");
        },
        |r, _p| {
            active_allocs.borrow_mut()[r] -= 1;
            log.lock().unwrap().push("free");
        },
    )
    .unwrap_err();
    assert!(format!("{err:#}").contains("injected copy failure"));
    assert_eq!(*active_pins.borrow(), [0, 0, 0]);
    assert_eq!(*active_allocs.borrow(), [0, 0, 0]);
    let events = log.lock().unwrap().clone();
    let sync_pos = events.iter().position(|&e| e == "sync").unwrap();
    let free_pos = events.iter().position(|&e| e == "free").unwrap();
    assert!(
        sync_pos < free_pos,
        "stream must drain before freeing pages"
    );

    // 3. When stream_sync fails on rank 1 while rank 0 drained cleanly: rank 0
    //    releases its pins/pages and rank 1 withholds its unproven resources.
    let log = Arc::new(Mutex::new(Vec::new()));
    let backend = CountingBackend {
        log: Arc::clone(&log),
        copies: AtomicUsize::new(0),
        fail_copy_at: None,
        fail_sync_rank: Some(1),
    };
    let active_pins = std::cell::RefCell::new([0usize; 3]);
    let active_allocs = std::cell::RefCell::new([0usize; 3]);
    let err = execute_checkpoint_hydration(
        &plan,
        Some(0),
        &dst_snaps,
        &memory,
        &[1, 2, 3],
        &backend,
        |r, _d| {
            active_pins.borrow_mut()[r] += 1;
            Ok(3)
        },
        |r| {
            active_allocs.borrow_mut()[r] += 1;
            Ok(4)
        },
        |r, _d, _p| active_pins.borrow_mut()[r] -= 1,
        |r, _p| active_allocs.borrow_mut()[r] -= 1,
    )
    .unwrap_err();
    assert!(format!("{err:#}").contains("withheld rollback on rank 1"));
    assert_eq!(active_pins.borrow()[0], 0);
    assert_eq!(active_allocs.borrow()[0], 0);
    assert_eq!(
        (active_pins.borrow()[1], active_allocs.borrow()[1]),
        (1, 1),
        "unproven rank 1 must withhold pins and pages when rollback stream_sync fails"
    );
}
