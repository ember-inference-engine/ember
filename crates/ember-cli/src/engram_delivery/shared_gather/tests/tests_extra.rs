use super::*;

#[test]
fn take_ids_buf_reserves_full_rows_when_reusing_a_smaller_pooled_buffer() {
    let table = TableCoalescer::new(1, Arc::default());
    let mut small = table.take_ids_buf(8);
    small.extend_from_slice(&[1, 2, 3, 4]);
    table.return_ids_buf(small);

    let mut reused = table.take_ids_buf(256);
    assert_eq!(reused.len(), 0);
    assert!(
        reused.capacity() >= 256,
        "take_ids_buf(256) reused a pooled buffer with capacity {} and under-reserved; \
         extend_from_slice would allocate and copy a second time",
        reused.capacity()
    );
    reused.extend_from_slice(&[7; 256]);
    assert_eq!(reused, vec![7; 256]);
}

#[test]
fn post_publish_cancel_removes_group_from_active_table() {
    const TABLE_ROWS: usize = 512;
    const HEADS: usize = 6;
    const TOKENS: usize = 8;
    const ROWS: usize = TOKENS * HEADS;
    let dir = TempDir::new("post-publish-cancel");
    let base = mapped_source(&dir, "l1.bin", 1, TABLE_ROWS, 256, 8, 0x77);
    let key = base.shared_backing_key().unwrap();
    let coord = Arc::new(SharedEngramGather::default());
    let cat = Arc::new(synth_catalog(1, 0, TABLE_ROWS as u64, HEADS));
    let hasher = Arc::new(cat.tables[0].compile_hasher(&cat).unwrap());
    let spec_id = coord.intern_hash_spec(&cat, &cat.tables[0]);
    let (h0, _r0) = coord.register_table(key, Some(spec_id));
    let (h1, _r1) = coord.register_table(key, Some(spec_id));
    let (h0, h1) = (h0.with_min_rows(16), h1.with_min_rows(16));

    // Rendezvous after the follower joins and before the leader publishes,
    // so the leader takes the peer-present gather branch.
    let joined = Arc::new(BoundedBarrier::new(2));
    h0.table
        .test_window_hooks
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .join_before_publish = Some(Arc::clone(&joined));

    let prompt: Arc<[u32]> = Arc::from((0..TOKENS as u32).collect::<Vec<_>>());
    let entered = Arc::new(AtomicBool::new(false));
    let (leader_res, follower_res) = std::thread::scope(|scope| {
        let (e, p, c, hs, hc) = (
            Arc::clone(&entered),
            Arc::clone(&prompt),
            Arc::clone(&cat),
            Arc::clone(&hasher),
            h0.clone(),
        );
        let mut s0 = base.fork_readers().unwrap();
        let leader = scope.spawn(move || {
            let mut w = vec![0u8; ROWS * 256];
            let mut sc = vec![0u8; ROWS * 8];
            let mut scratch = Vec::new();
            // False on the post-hash check, true on the participate check
            // after the group's ids have already been published.
            let checks = AtomicUsize::new(0);
            let cancelled = || checks.fetch_add(1, Ordering::Relaxed) >= 1;
            hc.stage_window(
                &mut s0,
                1,
                &p,
                0,
                TOKENS,
                ROWS,
                &mut w,
                &mut sc,
                1,
                &cancelled,
                &mut scratch,
                |out| {
                    e.store(true, Ordering::Release);
                    hs.hash_window_u32_into_i64(&c, &c.tables[0], &p, 0, TOKENS, out)
                        .map_err(|err| Failure::Gather(err.to_string()))
                },
            )
        });
        while !entered.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        let (pf, cf, hsf, hcf) = (
            Arc::clone(&prompt),
            Arc::clone(&cat),
            Arc::clone(&hasher),
            h1.clone(),
        );
        let mut s1 = base.fork_readers().unwrap();
        let follower = scope.spawn(move || {
            let mut w = vec![0u8; ROWS * 256];
            let mut sc = vec![0u8; ROWS * 8];
            let mut scratch = Vec::new();
            hcf.stage_window(
                &mut s1,
                1,
                &pf,
                0,
                TOKENS,
                ROWS,
                &mut w,
                &mut sc,
                1,
                &|| false,
                &mut scratch,
                |out| {
                    hsf.hash_window_u32_into_i64(&cf, &cf.tables[0], &pf, 0, TOKENS, out)
                        .map_err(|err| Failure::Gather(err.to_string()))
                },
            )
        });
        (leader.join().unwrap(), follower.join().unwrap())
    });
    assert!(
        matches!(&leader_res, Err(Failure::Cancelled)),
        "{leader_res:?}"
    );
    assert!(follower_res.is_ok(), "{follower_res:?}");
    let active = h0
        .table
        .active
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert!(
        active.is_empty(),
        "cancelled post-publish group must be removed from active, still has {}",
        active.len()
    );
}

#[test]
fn helper_pool_credits_rows_read_once_and_fanned_out_when_helpers_steal_all_chunks() {
    const TABLE_ROWS: usize = 256;
    const W_ROW: usize = 32;
    const S_ROW: usize = 4;
    const ROWS: usize = 4_096;
    const RANKS: usize = 4;

    let w_src: Vec<u8> = (0..TABLE_ROWS * W_ROW)
        .map(|i| ((i.wrapping_mul(31) ^ (i >> 3)) & 0xFF) as u8)
        .collect();
    let s_src: Vec<u8> = (0..TABLE_ROWS * S_ROW)
        .map(|i| ((i.wrapping_mul(17) ^ 0x5A) & 0xFF) as u8)
        .collect();
    let ids: Vec<i64> = (0..ROWS)
        .map(|i| ((i * 19 + 3) % TABLE_ROWS) as i64)
        .collect();

    let mut w_dsts: Vec<Vec<u8>> = (0..RANKS).map(|_| vec![0xAAu8; ROWS * W_ROW]).collect();
    let mut s_dsts: Vec<Vec<u8>> = (0..RANKS).map(|_| vec![0xBBu8; ROWS * S_ROW]).collect();
    let planes = PlaneSnapshot {
        w_ptr: w_src.as_ptr() as usize,
        s_ptr: s_src.as_ptr() as usize,
        table_rows: TABLE_ROWS as u64,
        weight_row: W_ROW,
        scale_row: S_ROW,
        track_faults: false,
        populated: true,
    };

    let mut slots: Vec<SlotPtrs> = w_dsts
        .iter_mut()
        .zip(s_dsts.iter_mut())
        .map(|(w, s)| SlotPtrs::new(&planes, w, s))
        .collect();
    let leader = slots.remove(0);
    let group = Arc::new(CoopGroup::new_ids(
        1,
        1,
        ROWS,
        TABLE_ROWS as u64,
        W_ROW,
        S_ROW,
        0x1234,
        ids.clone(),
        leader,
    ));
    for slot in slots {
        assert!(group.try_join(slot).is_some(), "follower slot must join");
    }

    let counters = Arc::new(SharedGatherCounters::default());
    let pool = CoopHelperPool::new(1, 2, Arc::clone(&counters));
    pool.dispatch(&group);

    // Let helper threads steal every chunk (zero rank-thread steals).
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let claimed = group
            .mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .next_chunk;
        if claimed >= group.num_chunks {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "helpers did not claim all {} chunks (claimed={claimed})",
            group.num_chunks
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    let mut total_helper_reads = 0u64;
    for slot_idx in 0..RANKS {
        let (reads, _) = group.finish_slot_and_take_stats(slot_idx);
        total_helper_reads += reads;
    }
    drop(pool);

    assert_eq!(total_helper_reads, ROWS as u64);
    assert_eq!(
        counters.rows_read_once.load(Ordering::Relaxed),
        ROWS as u64,
        "helper-only coalesced chunks must still credit rows_read_once"
    );
    assert_eq!(
        counters.rows_fanned_out.load(Ordering::Relaxed),
        (ROWS * RANKS) as u64,
        "helper-only coalesced chunks must still credit rows_fanned_out"
    );
    for r in 0..RANKS {
        for (row_idx, &id) in ids.iter().enumerate() {
            let src_w = &w_src[id as usize * W_ROW..(id as usize + 1) * W_ROW];
            let dst_w = &w_dsts[r][row_idx * W_ROW..(row_idx + 1) * W_ROW];
            assert_eq!(dst_w, src_w, "rank {r} row {row_idx} weight mismatch");
            let src_s = &s_src[id as usize * S_ROW..(id as usize + 1) * S_ROW];
            let dst_s = &s_dsts[r][row_idx * S_ROW..(row_idx + 1) * S_ROW];
            assert_eq!(dst_s, src_s, "rank {r} row {row_idx} scale mismatch");
        }
    }
}
