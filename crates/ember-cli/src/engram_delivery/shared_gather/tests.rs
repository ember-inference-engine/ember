use std::path::PathBuf;
use std::sync::Barrier;

use ember_core::engram::{
    Encoding, EngramCatalog, EngramRowLayout, EngramTable, HashGeometry, HashMethod, PlaneRef,
    RowSource, SelectedSpan, TableBuffers,
};

use super::*;
use crate::engram_delivery::{
    process_job_with_state, process_prefetch_job, CoalesceHint, EngramGatherCounters, ErrorSlots,
    HashWindowJob, Job, JobIds, MailboxGeometry, PrefetchJob, PrefetchSlot, PrefetchWorkerSetup,
    Stats, WaitPredictor, WorkerSetup,
};

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "ember-coop-gather-{tag}-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&p).expect("create temp dir");
        Self(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn synth_planes(rows: usize, w: usize, s: usize, seed: u8) -> (Vec<u8>, Vec<u8>) {
    let mut weights = vec![0u8; rows * w];
    let mut scales = vec![0u8; rows * s];
    for r in 0..rows {
        let tag = (r as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(seed);
        let ws = &mut weights[r * w..(r + 1) * w];
        for (i, b) in ws.iter_mut().enumerate() {
            *b = ((tag >> ((i & 7) * 8)) as u8).wrapping_add(i as u8);
        }
        let ss = &mut scales[r * s..(r + 1) * s];
        for (i, b) in ss.iter_mut().enumerate() {
            *b = ((tag >> (((i + 3) & 7) * 8)) as u8) ^ 0xA5 ^ (i as u8);
        }
    }
    (weights, scales)
}

fn mapped_source(
    dir: &TempDir,
    name: &str,
    layer: u32,
    rows: usize,
    w: usize,
    s: usize,
    seed: u8,
) -> RowSource {
    let (weights, scales) = synth_planes(rows, w, s, seed);
    let path = dir.0.join(name);
    let mut bytes = Vec::with_capacity(weights.len() + scales.len());
    bytes.extend_from_slice(&weights);
    bytes.extend_from_slice(&scales);
    std::fs::write(&path, &bytes).expect("write mapped test file");
    let file = std::fs::File::open(&path).expect("open mapped test file");
    let src = RowSource::mapped(
        layer,
        rows as u64,
        w as u64,
        s as u64,
        PlaneRef {
            offset: 0,
            bytes: weights.len() as u64,
        },
        PlaneRef {
            offset: weights.len() as u64,
            bytes: scales.len() as u64,
        },
        file,
    )
    .expect("mapped source");
    src.mapped_weights().unwrap().mark_populated();
    src
}

fn synth_catalog(layer: u32, rank: u32, rows: u64, heads: usize) -> EngramCatalog {
    let token_map: Vec<u32> = (0..256u32).map(|t| (t * 7 + 3) % 199).collect();
    let per_head = rows / heads as u64;
    let primes = vec![per_head.saturating_sub(1).max(3) | 1; heads];
    let mut offsets = Vec::with_capacity(heads);
    let mut orders = Vec::with_capacity(heads);
    let mut acc = 0u64;
    for (h, &prime) in primes.iter().enumerate() {
        offsets.push(acc);
        acc += prime;
        orders.push(2 + (h * 3 / heads) as u32);
    }
    let table = EngramTable {
        layer,
        rows,
        width: 256,
        scale_block: 32,
        encoding: Encoding::Fp8E4m3E8m0,
        weights: PlaneRef {
            offset: 0,
            bytes: rows * 256,
        },
        scales: PlaneRef {
            offset: rows * 256,
            bytes: rows * 8,
        },
        hash: HashGeometry {
            method: HashMethod::XorModulo,
            orders,
            multipliers: vec![131, 257, 521, 1031],
            primes,
            offsets,
        },
        buffers: TableBuffers::default(),
        selected: SelectedSpan {
            rank,
            first_row: 0,
            rows,
        },
        global_scale: 1.0,
        row_layout: EngramRowLayout::SpanLocal,
        staged: None,
    };
    EngramCatalog {
        token_map,
        pad_token_id: 2,
        compressed_vocabulary: 199,
        tables: vec![table],
    }
}

fn test_geometry(heads: usize, tokens: usize, w: usize, s: usize) -> MailboxGeometry {
    let row_capacity = tokens * heads;
    let scale_offset = row_capacity * w;
    MailboxGeometry {
        ring_va: 0,
        ring_words: row_capacity + 1,
        weight_va: 0,
        scale_va: 0,
        row_capacity,
        heads,
        weight_row: w,
        scale_row: s,
        scale_offset,
        staging_bytes: scale_offset + row_capacity * s,
    }
}

#[test]
fn intern_hash_spec_ignores_rank_and_distinguishes_every_hash_field() {
    let coord = SharedEngramGather::default();
    let cat_r0 = synth_catalog(1, 0, 2048, 24);
    let cat_r3 = synth_catalog(1, 3, 2048, 24);
    let id0 = coord.intern_hash_spec(&cat_r0, &cat_r0.tables[0]);
    let id3 = coord.intern_hash_spec(&cat_r3, &cat_r3.tables[0]);
    assert_eq!(id0, id3, "SpanLocal selected.rank must not split spec_id");

    let mut diff_pad = cat_r0.clone();
    diff_pad.pad_token_id = 5;
    assert_ne!(id0, coord.intern_hash_spec(&diff_pad, &diff_pad.tables[0]));

    let mut diff_map = cat_r0.clone();
    diff_map.token_map[10] ^= 1;
    assert_ne!(id0, coord.intern_hash_spec(&diff_map, &diff_map.tables[0]));

    let mut diff_layout = cat_r0.clone();
    diff_layout.tables[0].row_layout = EngramRowLayout::HeadPartitioned;
    assert_ne!(
        id0,
        coord.intern_hash_spec(&diff_layout, &diff_layout.tables[0])
    );

    let mut diff_first = cat_r0.clone();
    diff_first.tables[0].selected.first_row = 64;
    assert_ne!(
        id0,
        coord.intern_hash_spec(&diff_first, &diff_first.tables[0])
    );

    let mut diff_staged = cat_r0.clone();
    diff_staged.tables[0].staged = Some(vec![0, 1, 2, 3, 4, 5].into_boxed_slice());
    assert_ne!(
        id0,
        coord.intern_hash_spec(&diff_staged, &diff_staged.tables[0])
    );

    let mut diff_offset = cat_r0.clone();
    diff_offset.tables[0].hash.offsets[0] += 1;
    assert_ne!(
        id0,
        coord.intern_hash_spec(&diff_offset, &diff_offset.tables[0])
    );
}

#[test]
fn four_ranks_coalesce_hash_window_bit_exact_with_single_backing_pass() {
    const TABLE_ROWS: usize = 4096;
    const HEADS: usize = 24;
    const TOKENS: usize = 512; // 12,288 compact rows (6 chunks of 2,048)
    const COMPACT_ROWS: usize = TOKENS * HEADS;
    let dir = TempDir::new("4rank-win");
    let base = mapped_source(&dir, "l1.bin", 1, TABLE_ROWS, 256, 8, 0x3C);
    let key = base.shared_backing_key().unwrap();
    let prompt: Arc<[u32]> = Arc::from(
        (0..TOKENS + 3)
            .map(|i| (mix64(i as u64 + 7) as u32) % 256)
            .collect::<Vec<_>>(),
    );
    let cat_ref = Arc::new(synth_catalog(1, 0, TABLE_ROWS as u64, HEADS));
    let hasher_ref = Arc::new(cat_ref.tables[0].compile_hasher(&cat_ref).unwrap());
    let mut ref_src = base.fork_readers().unwrap();
    let mut ref_ids = Vec::new();
    hasher_ref
        .hash_window_u32_into_i64(
            &cat_ref,
            &cat_ref.tables[0],
            &prompt,
            3,
            3 + TOKENS,
            &mut ref_ids,
        )
        .unwrap();
    let mut ref_w = vec![0u8; COMPACT_ROWS * 256];
    let mut ref_s = vec![0u8; COMPACT_ROWS * 8];
    ref_src
        .stage_ids_parallel_into(&ref_ids, &mut ref_w, &mut ref_s, 4, &|| false)
        .unwrap();

    let coord = Arc::new(SharedEngramGather::default());
    let geometry = test_geometry(HEADS, TOKENS, 256, 8);
    let barrier = Arc::new(Barrier::new(4));
    let mut regs = Vec::new();
    let mut handles = Vec::new();
    for r in 0..4u32 {
        let c = synth_catalog(1, r, TABLE_ROWS as u64, HEADS);
        let spec_id = coord.intern_hash_spec(&c, &c.tables[0]);
        let (h, reg) = coord.register_table(key, Some(spec_id));
        handles.push(h);
        regs.push(reg);
    }
    // Hold the leader before `publish_window_ids` until all 4 ranks have
    // joined the active `CoopGroup`, avoiding OS-preemption races under
    // parallel CI load when `num_chunks < WINDOW_SOLO_PROBE_MIN_CHUNKS`.
    handles[0]
        .table
        .test_window_hooks
        .lock()
        .unwrap()
        .join_before_publish = Some(Arc::new(BoundedBarrier::new(4)));

    let results: Vec<(u64, Vec<u8>)> = std::thread::scope(|scope| {
        handles
            .into_iter()
            .enumerate()
            .map(|(rank, handle)| {
                let b = Arc::clone(&barrier);
                let p = Arc::clone(&prompt);
                let mut src = base.fork_readers().unwrap();
                scope.spawn(move || {
                    let cat = Arc::new(synth_catalog(1, rank as u32, TABLE_ROWS as u64, HEADS));
                    let hasher = Arc::new(cat.tables[0].compile_hasher(&cat).unwrap());
                    let mut staging = vec![0xEEu8; geometry.staging_bytes];
                    let slot = Arc::new(PrefetchSlot::new(staging.as_mut_ptr() as usize));
                    assert!(slot.arm(1));
                    let mut setup = PrefetchWorkerSetup {
                        layer: 1,
                        geometry,
                        prefetch: Vec::new(),
                        gather: Arc::new(EngramGatherCounters::default()),
                        shared: Some(handle),
                        before_gather: None,
                    };
                    let job = Job {
                        sequence: 0,
                        rows: COMPACT_ROWS,
                        generation: 0,
                        frame: 0,
                        cancel_generation: 0,
                        ids: Some(JobIds::HashWindow(HashWindowJob {
                            catalog: cat,
                            hasher,
                            layer: 1,
                            tokens: p,
                            start: 3,
                            end: 3 + TOKENS,
                            expected_rows: COMPACT_ROWS,
                        })),
                        prefetch: Some(PrefetchJob {
                            slot: Arc::clone(&slot),
                            generation: 1,
                        }),
                        coalesce: CoalesceHint::Auto,
                    };
                    let mut h_sc = Vec::new();
                    b.wait();
                    process_prefetch_job(
                        &mut src,
                        &mut setup,
                        &job,
                        job.prefetch.as_ref().unwrap(),
                        &mut h_sc,
                    )
                    .expect("prefetch job ok");
                    (src.stats.row_reads, staging)
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|j| j.join().unwrap())
            .collect()
    });

    for (rank, (_, buf)) in results.iter().enumerate() {
        assert_eq!(&buf[..ref_w.len()], ref_w.as_slice(), "rank {rank} weights");
        assert_eq!(
            &buf[geometry.scale_offset..geometry.scale_offset + ref_s.len()],
            ref_s.as_slice(),
            "rank {rank} scales"
        );
    }
    let total_reads: u64 = results.iter().map(|(r, _)| *r).sum();
    assert!(
        total_reads < (COMPACT_ROWS * 4) as u64,
        "expected cooperative coalescing to cut total reads below 4x ({total_reads} vs {})",
        COMPACT_ROWS * 4
    );
    let st = coord.stats();
    assert_eq!(
        st.follower_joins, 3,
        "expected all 3 followers to join: {st:?}"
    );
    assert_eq!(st.hash_skipped, 3);
    drop(regs);
}

#[test]
fn late_captured_follower_joins_remaining_chunks_and_fills_prefix_bit_exact() {
    const TABLE_ROWS: usize = 2048;
    const ROWS: usize = COOP_CHUNK_ROWS * 4; // 8,192 rows = 4 chunks
    let dir = TempDir::new("late-cap");
    let base = mapped_source(&dir, "l1.bin", 1, TABLE_ROWS, 256, 8, 0x71);
    let key = base.shared_backing_key().unwrap();
    let ids: Vec<i64> = (0..ROWS)
        .map(|i| {
            if i % 19 == 0 {
                -1
            } else {
                (mix64(i as u64 + 1) as usize % TABLE_ROWS) as i64
            }
        })
        .collect();
    let mut ref_src = base.fork_readers().unwrap();
    let mut ref_w = vec![0u8; ROWS * 256];
    let mut ref_s = vec![0u8; ROWS * 8];
    ref_src
        .stage_ids_parallel_into(&ids, &mut ref_w, &mut ref_s, 2, &|| false)
        .unwrap();

    let coord = SharedEngramGather::default();
    let (h0, _r0) = coord.register_table(key, None);
    let (h1, _r1) = coord.register_table(key, None);

    // Manually construct a group where rank 0 already claimed chunk 0 and 1,
    // then rank 1 joins at chunk 2 and must fill prefix 0..2 locally.
    let mut s0 = base.fork_readers().unwrap();
    let mut s1 = base.fork_readers().unwrap();
    let mut w0 = vec![0xAAu8; ROWS * 256];
    let mut sc0 = vec![0xBBu8; ROWS * 8];
    let mut w1 = vec![0xCCu8; ROWS * 256];
    let mut sc1 = vec![0xDDu8; ROWS * 8];
    let p0 = snapshot_planes(&s0, ROWS, &w0, &sc0).unwrap();
    let p1 = snapshot_planes(&s1, ROWS, &w1, &sc1).unwrap();
    let group = CoopGroup::new_ids(
        99,
        1,
        ROWS,
        p0.table_rows,
        p0.weight_row,
        p0.scale_row,
        hash_i64_slice(&ids),
        ids.clone(),
        SlotPtrs::new(&p0, &mut w0, &mut sc0),
    );
    // Rank 0 executes chunks 0 and 1 solo.
    for _ in 0..2 {
        let work = group.claim_next_chunk().unwrap();
        let _ = execute_chunk(&group, &work);
        drop(work);
    }
    // Rank 1 joins late at chunk 2.
    let (slot1, joined1) = group
        .try_join(SlotPtrs::new(&p1, &mut w1, &mut sc1))
        .expect("late join succeeds");
    assert_eq!(joined1, 2);
    assert_eq!(group.missed_prefix_chunks(slot1), 0..2);
    std::thread::scope(|scope| {
        let g = &group;
        let t0 = scope.spawn(|| {
            let l = SlotLeaveGuard::new(g, 0);
            let r = h0
                .participate(g, 0, 0, &p0, &mut w0, &mut sc0, &|| false)
                .unwrap();
            l.disarm();
            r
        });
        let t1 = scope.spawn(|| {
            let l = SlotLeaveGuard::new(g, slot1);
            let r = h1
                .participate(g, slot1, joined1, &p1, &mut w1, &mut sc1, &|| false)
                .unwrap();
            l.disarm();
            r
        });
        let (r0, f0) = t0.join().unwrap();
        let (r1, f1) = t1.join().unwrap();
        s0.record_direct_gather_stats(r0, f0);
        s1.record_direct_gather_stats(r1, f1);
    });
    assert_eq!(w0, ref_w);
    assert_eq!(sc0, ref_s);
    assert_eq!(w1, ref_w);
    assert_eq!(sc1, ref_s);
    // Chunks 2 and 3 read once (4,096 rows) + rank 1 prefix 0..2 (4,096 rows)
    // = 8,192 rows during participate (plus 4,096 earlier for rank 0 = 12,288 vs 16,384).
    assert_eq!(
        s0.stats.row_reads + s1.stats.row_reads,
        (COOP_CHUNK_ROWS * 4) as u64
    );
}

#[test]
fn distinct_backings_and_single_element_diffs_never_coalesce() {
    const ROWS: usize = 64;
    let dir = TempDir::new("distinct");
    let mut src_a = mapped_source(&dir, "a.bin", 1, ROWS, 256, 8, 0x11);
    let mut src_b = mapped_source(&dir, "b.bin", 1, ROWS, 256, 8, 0x22);
    let key_a = src_a.shared_backing_key().unwrap();
    let key_b = src_b.shared_backing_key().unwrap();
    assert_ne!(key_a, key_b);

    let coord = SharedEngramGather::default();
    let (ha, _ra) = coord.register_table(key_a, None);
    let (hb, _rb) = coord.register_table(key_b, None);
    let (ha, hb) = (ha.with_min_rows(4), hb.with_min_rows(4));
    let ids: Vec<i64> = vec![0, 1, -1, 5, 7, 9, 11, 13];
    let mut wa = vec![0u8; ids.len() * 256];
    let mut sa = vec![0u8; ids.len() * 8];
    let mut wb = vec![0u8; ids.len() * 256];
    let mut sb = vec![0u8; ids.len() * 8];
    ha.stage_ids(&mut src_a, 1, &ids, &mut wa, &mut sa, 1, &|| false)
        .unwrap();
    hb.stage_ids(&mut src_b, 1, &ids, &mut wb, &mut sb, 1, &|| false)
        .unwrap();
    assert_ne!(wa, wb);
    assert_eq!(coord.stats().groups_created, 0, "sharers == 1 stays direct");

    // Shared backing, single row-ID difference (-1 vs 0).
    let (ha2, _ra2) = coord.register_table(key_a, None);
    let ha2 = ha2.with_min_rows(4);
    let mut src_a2 = src_a.fork_readers().unwrap();
    let mut ids_diff = ids.clone();
    ids_diff[2] = 0;
    let mut wa2 = vec![0u8; ids.len() * 256];
    let mut sa2 = vec![0u8; ids.len() * 8];
    ha.stage_ids(&mut src_a, 1, &ids, &mut wa, &mut sa, 1, &|| false)
        .unwrap();
    ha2.stage_ids(&mut src_a2, 1, &ids_diff, &mut wa2, &mut sa2, 1, &|| false)
        .unwrap();
    assert_eq!(&wa[2 * 256..3 * 256], &[0u8; 256]);
    assert_ne!(&wa2[2 * 256..3 * 256], &[0u8; 256]);
    assert_eq!(coord.stats().follower_joins, 0);
}

#[test]
fn wide_distinct_stage_ids_bypasses_to_direct_and_recycles_ids_pool() {
    const RANKS: usize = 4;
    const TABLE_ROWS: usize = 2048;
    const ROWS: usize = COOP_CHUNK_ROWS * 4;
    let dir = TempDir::new("wide-ids");
    let base = mapped_source(&dir, "l1.bin", 1, TABLE_ROWS, 256, 8, 0x33);
    let key = base.shared_backing_key().unwrap();

    let coord = SharedEngramGather::default();
    let mut regs = Vec::new();
    let mut handles = Vec::new();
    for _ in 0..RANKS {
        let (h, r) = coord.register_table(key, None);
        handles.push(h);
        regs.push(r);
    }

    // 1. Four distinct prompts via `stage_ids` (Wide DP4-EP4 captured
    //    fallback): every rank transitions to `SingleRank` and runs
    //    `gather_direct` without contending on `CoopHelperPool`.
    let distinct_ids: Vec<Vec<i64>> = (0..RANKS)
        .map(|r| {
            (0..ROWS)
                .map(|i| (mix64(((r as u64 + 1) << 24) ^ (i as u64)) as usize % TABLE_ROWS) as i64)
                .collect()
        })
        .collect();
    let mut ref_w = Vec::new();
    let mut ref_s = Vec::new();
    let mut ref_src = base.fork_readers().unwrap();
    for ids in &distinct_ids {
        let mut w = vec![0u8; ROWS * 256];
        let mut s = vec![0u8; ROWS * 8];
        ref_src
            .stage_ids_parallel_into(ids, &mut w, &mut s, 2, &|| false)
            .unwrap();
        ref_w.push(w);
        ref_s.push(s);
    }

    let bar = Barrier::new(RANKS);
    let wide_out: Vec<(Vec<u8>, Vec<u8>)> = std::thread::scope(|scope| {
        let mut joins = Vec::new();
        for r in 0..RANKS {
            let mut src = base.fork_readers().unwrap();
            let h = &handles[r];
            let ids = &distinct_ids[r];
            let b = &bar;
            joins.push(scope.spawn(move || {
                let mut w = vec![0xAAu8; ROWS * 256];
                let mut s = vec![0xBBu8; ROWS * 8];
                b.wait();
                h.stage_ids(&mut src, 1, ids, &mut w, &mut s, 2, &|| false)
                    .unwrap();
                (w, s)
            }));
        }
        joins.into_iter().map(|j| j.join().unwrap()).collect()
    });
    for r in 0..RANKS {
        assert_eq!(wide_out[r].0, ref_w[r], "wide rank {r} weights");
        assert_eq!(wide_out[r].1, ref_s[r], "wide rank {r} scales");
    }
    let wide_stats = coord.stats();
    assert_eq!(wide_stats.groups_created, 0);
    assert_eq!(wide_stats.follower_joins, 0);
    assert_eq!(wide_stats.direct_bypasses, RANKS as u64);

    // Force the coalescing schedule instead of relying on OS thread timing:
    // no rank can claim a chunk until every destination has joined.
    assert!(handles[0]
        .table
        .test_ids_join_barrier
        .set(Arc::new(Barrier::new(RANKS)))
        .is_ok());

    // 2. Four identical prompts via `stage_ids` (Narrow captured): ranks
    //    coalesce and recycle the `Vec<i64>` buffer back into `ids_pool`
    //    once the `CoopGroup` drops.
    handles[0]
        .table
        .ids_pool
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clear();
    let shared_ids = &distinct_ids[0];
    let bar2 = Barrier::new(RANKS);
    let narrow_out: Vec<(Vec<u8>, Vec<u8>, u64)> = std::thread::scope(|scope| {
        let mut joins = Vec::new();
        for h in &handles {
            let mut src = base.fork_readers().unwrap();
            let b = &bar2;
            joins.push(scope.spawn(move || {
                let mut w = vec![0xCCu8; ROWS * 256];
                let mut s = vec![0xDDu8; ROWS * 8];
                b.wait();
                h.stage_ids(&mut src, 1, shared_ids, &mut w, &mut s, 2, &|| false)
                    .unwrap();
                (w, s, src.stats.row_reads)
            }));
        }
        joins.into_iter().map(|j| j.join().unwrap()).collect()
    });
    let total_reads: u64 = narrow_out.iter().map(|(_, _, rd)| *rd).sum();
    for (r, (w, s, _)) in narrow_out.iter().enumerate() {
        assert_eq!(*w, ref_w[0], "narrow captured rank {r} weights");
        assert_eq!(*s, ref_s[0], "narrow captured rank {r} scales");
    }
    assert!(
        total_reads < (RANKS * ROWS) as u64,
        "expected coalesced reads < {}, got {total_reads}",
        RANKS * ROWS
    );
    // Allow helper threads that cloned `Arc<CoopGroup>` to release it.
    let mut recycled = false;
    for _ in 0..2000 {
        if !handles[0]
            .table
            .ids_pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_empty()
        {
            recycled = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(
        recycled,
        "expected CoopGroup::drop to recycle ids buffer into ids_pool"
    );
    drop(regs);
}

#[test]
fn follower_cancel_leader_cancel_leader_panic_and_oob_are_isolated() {
    const TABLE_ROWS: usize = 512;
    const HEADS: usize = 6;
    const TOKENS: usize = 8;
    const ROWS: usize = TOKENS * HEADS;
    let dir = TempDir::new("cancel-iso");
    let base = mapped_source(&dir, "l1.bin", 1, TABLE_ROWS, 256, 8, 0x55);
    let key = base.shared_backing_key().unwrap();
    let coord = Arc::new(SharedEngramGather::default());
    let cat = Arc::new(synth_catalog(1, 0, TABLE_ROWS as u64, HEADS));
    let hasher = Arc::new(cat.tables[0].compile_hasher(&cat).unwrap());
    let spec_id = coord.intern_hash_spec(&cat, &cat.tables[0]);
    let (h0, _r0) = coord.register_table(key, Some(spec_id));
    let (h1, _r1) = coord.register_table(key, Some(spec_id));
    let (h2, _r2) = coord.register_table(key, Some(spec_id));
    let (h0, h1, h2) = (
        h0.with_min_rows(16),
        h1.with_min_rows(16),
        h2.with_min_rows(16),
    );

    let ref_for = |p: &[u32]| -> Vec<u8> {
        let mut ids = Vec::new();
        hasher
            .hash_window_u32_into_i64(&cat, &cat.tables[0], p, 0, TOKENS, &mut ids)
            .unwrap();
        let mut s = base.fork_readers().unwrap();
        let mut w = vec![0u8; ROWS * 256];
        let mut sc = vec![0u8; ROWS * 8];
        s.stage_ids_parallel_into(&ids, &mut w, &mut sc, 1, &|| false)
            .unwrap();
        w
    };

    // 1) Follower 1 cancels while leader hashes; leader 0 and follower 2 succeed bit-exact.
    let p1: Arc<[u32]> = Arc::from((0..TOKENS as u32).collect::<Vec<_>>());
    let entered = Arc::new(AtomicBool::new(false));
    let release = Arc::new(AtomicBool::new(false));
    let f1_cancel = Arc::new(AtomicBool::new(false));
    let (w0, w2) = std::thread::scope(|scope| {
        let (e, rel, p, c, hs, hc) = (
            Arc::clone(&entered),
            Arc::clone(&release),
            Arc::clone(&p1),
            Arc::clone(&cat),
            Arc::clone(&hasher),
            h0.clone(),
        );
        let mut s0 = base.fork_readers().unwrap();
        let t0 = scope.spawn(move || {
            let mut w = vec![0u8; ROWS * 256];
            let mut sc = vec![0u8; ROWS * 8];
            let mut scratch = Vec::new();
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
                &|| false,
                &mut scratch,
                |out| {
                    e.store(true, Ordering::Release);
                    while !rel.load(Ordering::Acquire) {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    hs.hash_window_u32_into_i64(&c, &c.tables[0], &p, 0, TOKENS, out)
                        .map_err(|err| Failure::Gather(err.to_string()))
                },
            )
            .expect("leader succeeds");
            w
        });
        while !entered.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        let (fc, pa, hc1) = (Arc::clone(&f1_cancel), Arc::clone(&p1), h1.clone());
        let mut s1 = base.fork_readers().unwrap();
        let t1 = scope.spawn(move || {
            let mut w = vec![0u8; ROWS * 256];
            let mut sc = vec![0u8; ROWS * 8];
            let mut scratch = Vec::new();
            hc1.stage_window(
                &mut s1,
                1,
                &pa,
                0,
                TOKENS,
                ROWS,
                &mut w,
                &mut sc,
                1,
                &|| fc.load(Ordering::Acquire),
                &mut scratch,
                |_| unreachable!(),
            )
        });
        let (pb, hc2) = (Arc::clone(&p1), h2.clone());
        let mut s2 = base.fork_readers().unwrap();
        let t2 = scope.spawn(move || {
            let mut w = vec![0u8; ROWS * 256];
            let mut sc = vec![0u8; ROWS * 8];
            let mut scratch = Vec::new();
            hc2.stage_window(
                &mut s2,
                1,
                &pb,
                0,
                TOKENS,
                ROWS,
                &mut w,
                &mut sc,
                1,
                &|| false,
                &mut scratch,
                |_| unreachable!(),
            )
            .expect("follower 2 succeeds");
            w
        });
        h0.table.wait_for_active_slots(3);
        f1_cancel.store(true, Ordering::Release);
        assert!(matches!(t1.join().unwrap(), Err(Failure::Cancelled)));
        release.store(true, Ordering::Release);
        (t0.join().unwrap(), t2.join().unwrap())
    });
    let want1 = ref_for(&p1);
    assert_eq!(w0, want1);
    assert_eq!(w2, want1);

    // 2) Leader cancels during hash; waiting follower recovers cleanly.
    let p2: Arc<[u32]> = Arc::from((20..20 + TOKENS as u32).collect::<Vec<_>>());
    let entered2 = Arc::new(AtomicBool::new(false));
    let l_cancel = Arc::new(AtomicBool::new(false));
    let (l_res, f_w) = std::thread::scope(|scope| {
        let (e, lc, p, c, hs, hc) = (
            Arc::clone(&entered2),
            Arc::clone(&l_cancel),
            Arc::clone(&p2),
            Arc::clone(&cat),
            Arc::clone(&hasher),
            h0.clone(),
        );
        let mut s0 = base.fork_readers().unwrap();
        let t0 = scope.spawn(move || {
            let mut w = vec![0u8; ROWS * 256];
            let mut sc = vec![0u8; ROWS * 8];
            let mut scratch = Vec::new();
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
                &|| lc.load(Ordering::Acquire),
                &mut scratch,
                |out| {
                    e.store(true, Ordering::Release);
                    while !lc.load(Ordering::Acquire) {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    hs.hash_window_u32_into_i64(&c, &c.tables[0], &p, 0, TOKENS, out)
                        .map_err(|err| Failure::Gather(err.to_string()))
                },
            )
        });
        while !entered2.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        let (pf, cf, hsf, hcf) = (
            Arc::clone(&p2),
            Arc::clone(&cat),
            Arc::clone(&hasher),
            h1.clone(),
        );
        let mut s1 = base.fork_readers().unwrap();
        let t1 = scope.spawn(move || {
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
            .expect("follower recovers after leader cancel");
            w
        });
        h0.table.wait_for_active_slots(2);
        l_cancel.store(true, Ordering::Release);
        (t0.join().unwrap(), t1.join().unwrap())
    });
    assert!(matches!(l_res, Err(Failure::Cancelled)));
    assert_eq!(f_w, ref_for(&p2));

    // 3) Leader panics during hash; waiting follower recovers cleanly.
    let p3: Arc<[u32]> = Arc::from((40..40 + TOKENS as u32).collect::<Vec<_>>());
    let entered3 = Arc::new(AtomicBool::new(false));
    let release3 = Arc::new(AtomicBool::new(false));
    let recovered = std::thread::scope(|scope| {
        let (e, rel, p, hc) = (
            Arc::clone(&entered3),
            Arc::clone(&release3),
            Arc::clone(&p3),
            h0.clone(),
        );
        let mut s0 = base.fork_readers().unwrap();
        let t0 = scope.spawn(move || {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut w = vec![0u8; ROWS * 256];
                let mut sc = vec![0u8; ROWS * 8];
                let mut scratch = Vec::new();
                let _ = hc.stage_window(
                    &mut s0,
                    1,
                    &p,
                    0,
                    TOKENS,
                    ROWS,
                    &mut w,
                    &mut sc,
                    1,
                    &|| false,
                    &mut scratch,
                    |_| {
                        e.store(true, Ordering::Release);
                        while !rel.load(Ordering::Acquire) {
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        panic!("synthetic leader panic");
                    },
                );
            }))
        });
        while !entered3.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        let (pf, cf, hsf, hcf) = (
            Arc::clone(&p3),
            Arc::clone(&cat),
            Arc::clone(&hasher),
            h1.clone(),
        );
        let mut s1 = base.fork_readers().unwrap();
        let t1 = scope.spawn(move || {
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
            .expect("follower recovers after leader panic");
            w
        });
        h0.table.wait_for_active_slots(2);
        release3.store(true, Ordering::Release);
        assert!(t0.join().unwrap().is_err());
        t1.join().unwrap()
    });
    assert_eq!(recovered, ref_for(&p3));

    // 4) OOB row ID returns typed Failure::Gather cleanly.
    let mut bad_ids = vec![0i64; ROWS];
    bad_ids[5] = TABLE_ROWS as i64 + 3;
    let mut s0 = base.fork_readers().unwrap();
    let mut w0 = vec![0u8; ROWS * 256];
    let mut sc0 = vec![0u8; ROWS * 8];
    assert!(matches!(
        h0.stage_ids(&mut s0, 1, &bad_ids, &mut w0, &mut sc0, 1, &|| false),
        Err(Failure::Gather(_))
    ));
}

#[test]
fn gather_kdst_handles_unaligned_dsts_dead_rows_and_generic_geometry() {
    let (w_plane, s_plane) = synth_planes(128, 256, 8, 0xA9);
    let ids: Vec<i64> = (0..135)
        .map(|i| if i % 7 == 0 { -1 } else { (i * 13) % 128 })
        .collect();
    let mut dst_w_raw = [
        vec![0xFFu8; ids.len() * 256 + 64],
        vec![0xFFu8; ids.len() * 256 + 64],
        vec![0xFFu8; ids.len() * 256 + 64],
    ];
    let mut dst_s_raw = [
        vec![0xFFu8; ids.len() * 8 + 16],
        vec![0xFFu8; ids.len() * 8 + 16],
        vec![0xFFu8; ids.len() * 8 + 16],
    ];
    let aligns = [0usize, 1, 17];
    let wd: Vec<*mut u8> = dst_w_raw
        .iter_mut()
        .zip(aligns)
        // SAFETY: `a < 64` and each buffer has `ids.len() * 256 + 64` bytes.
        .map(|(b, a)| unsafe { b.as_mut_ptr().add(a) })
        .collect();
    let sd: Vec<*mut u8> = dst_s_raw
        .iter_mut()
        .zip([0usize, 3, 5])
        // SAFETY: `a < 16` and each buffer has `ids.len() * 8 + 16` bytes.
        .map(|(b, a)| unsafe { b.as_mut_ptr().add(a) })
        .collect();
    // SAFETY: all IDs `< 128`, destinations cover `ids.len() * 256` / `8`.
    unsafe {
        gather_kdst(&ids, w_plane.as_ptr(), s_plane.as_ptr(), &wd, &sd, 256, 8);
    }
    for k in 0..3 {
        let w_out = &dst_w_raw[k][aligns[k]..aligns[k] + ids.len() * 256];
        let s_off = [0usize, 3, 5][k];
        let s_out = &dst_s_raw[k][s_off..s_off + ids.len() * 8];
        for (i, &id) in ids.iter().enumerate() {
            if id < 0 {
                assert_eq!(&w_out[i * 256..(i + 1) * 256], &[0u8; 256]);
                assert_eq!(&s_out[i * 8..(i + 1) * 8], &[0u8; 8]);
            } else {
                let r = id as usize;
                assert_eq!(
                    &w_out[i * 256..(i + 1) * 256],
                    &w_plane[r * 256..(r + 1) * 256]
                );
                assert_eq!(&s_out[i * 8..(i + 1) * 8], &s_plane[r * 8..(r + 1) * 8]);
            }
        }
    }
}

#[test]
fn host_hashed_job_leaves_ring_consumed_untouched() {
    let geometry = test_geometry(4, 4, 8, 2);
    let (weights, scales) = synth_planes(32, 8, 2, 0x42);
    let mut source = RowSource::ram(1, 32, 8, 2, weights, scales).unwrap();
    let mut ring = vec![0i64; geometry.row_capacity + 1];
    let mut staging = [
        vec![0u8; geometry.staging_bytes],
        vec![0u8; geometry.staging_bytes],
    ];
    let flags = [
        std::sync::atomic::AtomicU32::new(0),
        std::sync::atomic::AtomicU32::new(0),
    ];
    let ring_consumed = Arc::new(AtomicU64::new(0));
    let mut setup = WorkerSetup {
        layer: 1,
        geometry,
        ring: ring.as_ptr() as usize,
        ring_flag: (&ring[geometry.row_capacity] as *const i64) as usize,
        staging_flag: [
            (&flags[0] as *const std::sync::atomic::AtomicU32) as usize,
            (&flags[1] as *const std::sync::atomic::AtomicU32) as usize,
        ],
        staging: Arc::new([
            AtomicUsize::new(staging[0].as_mut_ptr() as usize),
            AtomicUsize::new(staging[1].as_mut_ptr() as usize),
        ]),
        ring_consumed: Arc::clone(&ring_consumed),
        error: Arc::new(ErrorSlots::new()),
        stats: Arc::new([Stats::default(), Stats::default()]),
        prefetch: Vec::new(),
        gather: Arc::new(EngramGatherCounters::default()),
        shared: None,
        ring_timeout: Duration::from_secs(1),
        expire_ring_generation: None,
    };
    let cancel = AtomicU64::new(0);
    let mut scratch = Vec::new();
    let mut predictor = WaitPredictor::default();

    ring[..4].copy_from_slice(&[1, 2, -1, 4]);
    ring[geometry.row_capacity] = 9;
    process_job_with_state(
        &mut source,
        &mut setup,
        &Job {
            sequence: 9,
            rows: 4,
            generation: 3,
            frame: 0,
            cancel_generation: 0,
            ids: None,
            prefetch: None,
            coalesce: CoalesceHint::Auto,
        },
        &cancel,
        &mut scratch,
        &mut predictor,
        false,
    )
    .unwrap();
    assert_eq!(ring_consumed.load(Ordering::Acquire), 3);

    ring[geometry.row_capacity] = 999;
    process_job_with_state(
        &mut source,
        &mut setup,
        &Job {
            sequence: 10,
            rows: 4,
            generation: 4,
            frame: 1,
            cancel_generation: 0,
            ids: Some(JobIds::Ready(vec![5, 6, 7, -1])),
            prefetch: None,
            coalesce: CoalesceHint::Auto,
        },
        &cancel,
        &mut scratch,
        &mut predictor,
        false,
    )
    .unwrap();
    assert_eq!(ring_consumed.load(Ordering::Acquire), 3);
    assert_eq!(ring[geometry.row_capacity], 999);
}

#[test]
#[ignore = "paired release benchmark for 4-rank DP4-EP4 cold prefill gather"]
fn bench_dp4_ep4_cold_prefill_shared_gather() {
    use std::time::Instant;

    const RANKS: usize = 4;
    const TABLES: usize = 2;
    const HEADS: usize = 24;
    const TOKENS: usize = 4096;
    const COMPACT_ROWS: usize = TOKENS * HEADS; // 98,304 rows/table/rank = 24.75 MiB
                                                // 8,388,608 rows * 264 B = 2,112 MiB/table (4,224 MiB total >> 384 MiB L3).
    const TABLE_ROWS: usize = 1 << 23;
    const VOCAB: u32 = 32_768;
    const W: usize = 256;
    const S: usize = 8;
    const WORKERS: usize = 4;
    const TRIALS: usize = 12;

    let dir = PathBuf::from("/cache/scratch/work")
        .join(format!("ember-bench-coop-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");

    let mut base_sources = Vec::with_capacity(TABLES);
    let mut catalogs = Vec::with_capacity(TABLES);
    let mut hashers = Vec::with_capacity(TABLES);
    for t in 0..TABLES {
        let layer = if t == 0 { 1u32 } else { 14u32 };
        let path = dir.join(format!("layer_{layer}.bin"));
        let w_bytes = TABLE_ROWS * W;
        let s_bytes = TABLE_ROWS * S;
        let mut file_w = std::fs::File::create(&path).expect("create backing");
        use std::io::Write;
        let mut chunk = vec![0u8; 4 * 1024 * 1024];
        let total = w_bytes + s_bytes;
        let mut written = 0usize;
        while written < total {
            let n = chunk.len().min(total - written);
            for page in (0..n).step_by(4096) {
                let tag = ((written + page) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    ^ u64::from(layer);
                chunk[page..page + 8].copy_from_slice(&tag.to_le_bytes());
            }
            file_w.write_all(&chunk[..n]).expect("write chunk");
            written += n;
        }
        drop(file_w);
        let file = std::fs::File::open(&path).expect("open backing");
        let src = RowSource::mapped(
            layer,
            TABLE_ROWS as u64,
            W as u64,
            S as u64,
            PlaneRef {
                offset: 0,
                bytes: w_bytes as u64,
            },
            PlaneRef {
                offset: w_bytes as u64,
                bytes: s_bytes as u64,
            },
            file,
        )
        .expect("mapped source");
        src.mapped_weights().unwrap().mark_populated();
        let mut cat = synth_catalog(layer, 0, TABLE_ROWS as u64, HEADS);
        cat.token_map = (0..VOCAB)
            .map(|tok| tok.wrapping_mul(26_544_357) % 32_749)
            .collect();
        cat.compressed_vocabulary = 32_749;
        cat.tables[0].hash.multipliers = vec![
            0x2545_f491_4f6c_dd1d ^ u64::from(layer),
            0x9e37_79b9_7f4a_7c15,
            0xbf58_476d_1ce4_e5b9,
            0x94d0_49bb_1331_11eb,
        ];
        let cat = Arc::new(cat);
        let hasher = Arc::new(cat.tables[0].compile_hasher(&cat).expect("hasher"));
        base_sources.push(src);
        catalogs.push(cat);
        hashers.push(hasher);
    }

    let make_prompt = |seed: u64| -> Arc<[u32]> {
        let mut x = 0x1234_5678_9abc_def0u64 ^ (seed.wrapping_shl(20));
        Arc::from(
            (0..TOKENS + 3)
                .map(|_| {
                    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
                    (mix64(x) as u32) % VOCAB
                })
                .collect::<Vec<_>>(),
        )
    };

    let coord = Arc::new(SharedEngramGather::default());
    let mut regs = Vec::new();
    let mut handles: Vec<Vec<SharedTableHandle>> = vec![Vec::new(); RANKS];
    let mut srcs_a: Vec<Vec<RowSource>> = (0..RANKS).map(|_| Vec::new()).collect();
    let mut srcs_b: Vec<Vec<RowSource>> = (0..RANKS).map(|_| Vec::new()).collect();
    for r in 0..RANKS {
        for t in 0..TABLES {
            let key = base_sources[t].shared_backing_key().unwrap();
            let spec_id = coord.intern_hash_spec(&catalogs[t], &catalogs[t].tables[0]);
            let (h, reg) = coord.register_table(key, Some(spec_id));
            handles[r].push(h);
            regs.push(reg);
            srcs_a[r].push(base_sources[t].fork_readers().unwrap());
            srcs_b[r].push(base_sources[t].fork_readers().unwrap());
        }
    }
    let mut dw_a: Vec<Vec<Vec<u8>>> = (0..RANKS)
        .map(|_| (0..TABLES).map(|_| vec![0u8; COMPACT_ROWS * W]).collect())
        .collect();
    let mut ds_a: Vec<Vec<Vec<u8>>> = (0..RANKS)
        .map(|_| (0..TABLES).map(|_| vec![0u8; COMPACT_ROWS * S]).collect())
        .collect();
    let mut dw_b: Vec<Vec<Vec<u8>>> = (0..RANKS)
        .map(|_| (0..TABLES).map(|_| vec![0u8; COMPACT_ROWS * W]).collect())
        .collect();
    let mut ds_b: Vec<Vec<Vec<u8>>> = (0..RANKS)
        .map(|_| (0..TABLES).map(|_| vec![0u8; COMPACT_ROWS * S]).collect())
        .collect();
    let mut sc_a: Vec<Vec<Vec<i64>>> = (0..RANKS)
        .map(|_| {
            (0..TABLES)
                .map(|_| Vec::with_capacity(COMPACT_ROWS))
                .collect()
        })
        .collect();
    let mut sc_b: Vec<Vec<Vec<i64>>> = (0..RANKS)
        .map(|_| {
            (0..TABLES)
                .map(|_| Vec::with_capacity(COMPACT_ROWS))
                .collect()
        })
        .collect();

    let run_base_win = |prompts: &[Arc<[u32]>],
                        srcs: &mut [Vec<RowSource>],
                        dw: &mut [Vec<Vec<u8>>],
                        ds: &mut [Vec<Vec<u8>>],
                        sc: &mut [Vec<Vec<i64>>]|
     -> (f64, u64) {
        let barrier = Barrier::new(RANKS * TABLES);
        let (ms, reads) = std::thread::scope(|scope| {
            let mut joins = Vec::new();
            for (((r, rs), rdw), (rds, rsc)) in srcs
                .iter_mut()
                .enumerate()
                .zip(dw.iter_mut())
                .zip(ds.iter_mut().zip(sc.iter_mut()))
            {
                let p = &prompts[r];
                for (((t, src), w_out), (s_out, scratch)) in rs
                    .iter_mut()
                    .enumerate()
                    .zip(rdw.iter_mut())
                    .zip(rds.iter_mut().zip(rsc.iter_mut()))
                {
                    let (cat, hasher, b) = (&catalogs[t], &hashers[t], &barrier);
                    joins.push(scope.spawn(move || {
                        let before = src.stats.row_reads;
                        b.wait();
                        let t0 = Instant::now();
                        hasher
                            .hash_window_u32_into_i64(
                                cat,
                                &cat.tables[0],
                                p,
                                3,
                                3 + TOKENS,
                                scratch,
                            )
                            .unwrap();
                        src.stage_ids_parallel_into(scratch, w_out, s_out, WORKERS, &|| false)
                            .unwrap();
                        (
                            t0.elapsed().as_secs_f64() * 1e3,
                            src.stats.row_reads - before,
                        )
                    }));
                }
            }
            joins.into_iter().fold((0.0f64, 0u64), |(mx, rd), j| {
                let (m, r) = j.join().unwrap();
                (mx.max(m), rd + r)
            })
        });
        (ms, reads)
    };

    let run_cand_win = |prompts: &[Arc<[u32]>],
                        srcs: &mut [Vec<RowSource>],
                        dw: &mut [Vec<Vec<u8>>],
                        ds: &mut [Vec<Vec<u8>>],
                        sc: &mut [Vec<Vec<i64>>]|
     -> (f64, u64) {
        let barrier = Barrier::new(RANKS * TABLES);
        let (ms, reads) = std::thread::scope(|scope| {
            let mut joins = Vec::new();
            for (((r, rs), rdw), (rds, rsc)) in srcs
                .iter_mut()
                .enumerate()
                .zip(dw.iter_mut())
                .zip(ds.iter_mut().zip(sc.iter_mut()))
            {
                let p = &prompts[r];
                let rh = &handles[r];
                for (((t, src), w_out), (s_out, scratch)) in rs
                    .iter_mut()
                    .enumerate()
                    .zip(rdw.iter_mut())
                    .zip(rds.iter_mut().zip(rsc.iter_mut()))
                {
                    let layer = if t == 0 { 1u32 } else { 14u32 };
                    let (cat, hasher, handle, b) = (&catalogs[t], &hashers[t], &rh[t], &barrier);
                    joins.push(scope.spawn(move || {
                        let before = src.stats.row_reads;
                        b.wait();
                        let t0 = Instant::now();
                        handle
                            .stage_window(
                                src,
                                layer,
                                p,
                                3,
                                3 + TOKENS,
                                COMPACT_ROWS,
                                w_out,
                                s_out,
                                WORKERS,
                                &|| false,
                                scratch,
                                |out| {
                                    hasher
                                        .hash_window_u32_into_i64(
                                            cat,
                                            &cat.tables[0],
                                            p,
                                            3,
                                            3 + TOKENS,
                                            out,
                                        )
                                        .map_err(|e| Failure::Gather(e.to_string()))
                                },
                            )
                            .unwrap();
                        (
                            t0.elapsed().as_secs_f64() * 1e3,
                            src.stats.row_reads - before,
                        )
                    }));
                }
            }
            joins.into_iter().fold((0.0f64, 0u64), |(mx, rd), j| {
                let (m, r) = j.join().unwrap();
                (mx.max(m), rd + r)
            })
        });
        (ms, reads)
    };

    let med = |vals: &[f64]| -> f64 {
        let mut v = vals.to_vec();
        v.sort_by(|a, b| a.total_cmp(b));
        0.5 * (v[v.len() / 2 - 1] + v[v.len() / 2])
    };

    // Warmup thread pools and verify exact byte parity on shared prompt.
    let p_check = vec![make_prompt(0); RANKS];
    let _ = run_base_win(&p_check, &mut srcs_a, &mut dw_a, &mut ds_a, &mut sc_a);
    let _ = run_cand_win(&p_check, &mut srcs_b, &mut dw_b, &mut ds_b, &mut sc_b);
    for r in 0..RANKS {
        for t in 0..TABLES {
            assert_eq!(dw_a[r][t], dw_b[r][t], "parity w r={r} t={t}");
            assert_eq!(ds_a[r][t], ds_b[r][t], "parity s r={r} t={t}");
        }
    }

    // Separate cold random prompt seeds per arm (ABBA order) so neither arm
    // warms CPU L3 cache for the other.
    let (mut narrow_a, mut narrow_b) = (Vec::new(), Vec::new());
    let (mut nr_a, mut nr_b) = (0u64, 0u64);
    for i in 0..TRIALS {
        let pa = vec![make_prompt((i * 2 + 10) as u64); RANKS];
        let pb = vec![make_prompt((i * 2 + 11) as u64); RANKS];
        if i % 2 == 0 {
            let (ma, ra) = run_base_win(&pa, &mut srcs_a, &mut dw_a, &mut ds_a, &mut sc_a);
            let (mb, rb) = run_cand_win(&pb, &mut srcs_b, &mut dw_b, &mut ds_b, &mut sc_b);
            narrow_a.push(ma);
            narrow_b.push(mb);
            nr_a += ra;
            nr_b += rb;
        } else {
            let (mb, rb) = run_cand_win(&pb, &mut srcs_b, &mut dw_b, &mut ds_b, &mut sc_b);
            let (ma, ra) = run_base_win(&pa, &mut srcs_a, &mut dw_a, &mut ds_a, &mut sc_a);
            narrow_a.push(ma);
            narrow_b.push(mb);
            nr_a += ra;
            nr_b += rb;
        }
    }

    // Captured mailbox (`stage_ids`, identical row IDs across 4 ranks): cold seeds, ABBA.
    let (mut cap_a, mut cap_b) = (Vec::new(), Vec::new());
    let (mut cr_a, mut cr_b) = (0u64, 0u64);
    for i in 0..TRIALS {
        let gen_table_ids = |seed: u64| -> Vec<Vec<i64>> {
            let p = make_prompt(seed);
            (0..TABLES)
                .map(|t| {
                    let mut v = Vec::with_capacity(COMPACT_ROWS);
                    hashers[t]
                        .hash_window_u32_into_i64(
                            &catalogs[t],
                            &catalogs[t].tables[0],
                            &p,
                            3,
                            3 + TOKENS,
                            &mut v,
                        )
                        .unwrap();
                    v
                })
                .collect()
        };
        let ids_a = gen_table_ids(1000 + (i * 2) as u64);
        let ids_b = gen_table_ids(1001 + (i * 2) as u64);
        let run_ca = |srcs: &mut [Vec<RowSource>],
                      dw: &mut [Vec<Vec<u8>>],
                      ds: &mut [Vec<Vec<u8>>]|
         -> (f64, u64) {
            let bar = Barrier::new(RANKS * TABLES);
            std::thread::scope(|scope| {
                let mut js = Vec::new();
                for ((rs, rdw), rds) in srcs.iter_mut().zip(dw.iter_mut()).zip(ds.iter_mut()) {
                    for (((t, src), wo), so) in rs
                        .iter_mut()
                        .enumerate()
                        .zip(rdw.iter_mut())
                        .zip(rds.iter_mut())
                    {
                        let (ids, b) = (&ids_a[t], &bar);
                        js.push(scope.spawn(move || {
                            let before = src.stats.row_reads;
                            b.wait();
                            let t0 = Instant::now();
                            src.stage_ids_parallel_into(ids, wo, so, WORKERS, &|| false)
                                .unwrap();
                            (
                                t0.elapsed().as_secs_f64() * 1e3,
                                src.stats.row_reads - before,
                            )
                        }));
                    }
                }
                js.into_iter().fold((0.0f64, 0u64), |(mx, rd), j| {
                    let (m, r) = j.join().unwrap();
                    (mx.max(m), rd + r)
                })
            })
        };
        let run_cb = |srcs: &mut [Vec<RowSource>],
                      dw: &mut [Vec<Vec<u8>>],
                      ds: &mut [Vec<Vec<u8>>]|
         -> (f64, u64) {
            let bar = Barrier::new(RANKS * TABLES);
            std::thread::scope(|scope| {
                let mut js = Vec::new();
                for (((r, rs), rdw), rds) in srcs
                    .iter_mut()
                    .enumerate()
                    .zip(dw.iter_mut())
                    .zip(ds.iter_mut())
                {
                    let rh = &handles[r];
                    for (((t, src), wo), so) in rs
                        .iter_mut()
                        .enumerate()
                        .zip(rdw.iter_mut())
                        .zip(rds.iter_mut())
                    {
                        let layer = if t == 0 { 1u32 } else { 14u32 };
                        let (ids, h, b) = (&ids_b[t], &rh[t], &bar);
                        js.push(scope.spawn(move || {
                            let before = src.stats.row_reads;
                            b.wait();
                            let t0 = Instant::now();
                            h.stage_ids(src, layer, ids, wo, so, WORKERS, &|| false)
                                .unwrap();
                            (
                                t0.elapsed().as_secs_f64() * 1e3,
                                src.stats.row_reads - before,
                            )
                        }));
                    }
                }
                js.into_iter().fold((0.0f64, 0u64), |(mx, rd), j| {
                    let (m, r) = j.join().unwrap();
                    (mx.max(m), rd + r)
                })
            })
        };
        if i % 2 == 0 {
            let (ma, ra) = run_ca(&mut srcs_a, &mut dw_a, &mut ds_a);
            let (mb, rb) = run_cb(&mut srcs_b, &mut dw_b, &mut ds_b);
            cap_a.push(ma);
            cap_b.push(mb);
            cr_a += ra;
            cr_b += rb;
        } else {
            let (mb, rb) = run_cb(&mut srcs_b, &mut dw_b, &mut ds_b);
            let (ma, ra) = run_ca(&mut srcs_a, &mut dw_a, &mut ds_a);
            cap_a.push(ma);
            cap_b.push(mb);
            cr_a += ra;
            cr_b += rb;
        }
    }

    // Wide DP4-EP4 (4 distinct prompts simultaneously): cold seeds, ABBA.
    let (mut wide_a, mut wide_b) = (Vec::new(), Vec::new());
    for i in 0..TRIALS {
        let pa: Vec<Arc<[u32]>> = (0..RANKS)
            .map(|r| make_prompt(5000 + (i * 8 + r) as u64))
            .collect();
        let pb: Vec<Arc<[u32]>> = (0..RANKS)
            .map(|r| make_prompt(5000 + (i * 8 + RANKS + r) as u64))
            .collect();
        if i % 2 == 0 {
            let (ma, _) = run_base_win(&pa, &mut srcs_a, &mut dw_a, &mut ds_a, &mut sc_a);
            let (mb, _) = run_cand_win(&pb, &mut srcs_b, &mut dw_b, &mut ds_b, &mut sc_b);
            wide_a.push(ma);
            wide_b.push(mb);
        } else {
            let (mb, _) = run_cand_win(&pb, &mut srcs_b, &mut dw_b, &mut ds_b, &mut sc_b);
            let (ma, _) = run_base_win(&pa, &mut srcs_a, &mut dw_a, &mut ds_a, &mut sc_a);
            wide_a.push(ma);
            wide_b.push(mb);
        }
    }

    // Wide DP4-EP4 distinct captured `stage_ids` (4 distinct prompts): cold seeds, ABBA.
    let (mut wide_cap_a, mut wide_cap_b) = (Vec::new(), Vec::new());
    for i in 0..TRIALS {
        let gen_distinct = |base_seed: u64| -> Vec<Vec<Vec<i64>>> {
            (0..RANKS)
                .map(|r| {
                    let p = make_prompt(base_seed + r as u64);
                    (0..TABLES)
                        .map(|t| {
                            let mut v = Vec::with_capacity(COMPACT_ROWS);
                            hashers[t]
                                .hash_window_u32_into_i64(
                                    &catalogs[t],
                                    &catalogs[t].tables[0],
                                    &p,
                                    3,
                                    3 + TOKENS,
                                    &mut v,
                                )
                                .unwrap();
                            v
                        })
                        .collect()
                })
                .collect()
        };
        let ids_a = gen_distinct(9000 + (i * 8) as u64);
        let ids_b = gen_distinct(9000 + (i * 8 + RANKS) as u64);
        let run_wca = |srcs: &mut [Vec<RowSource>],
                       dw: &mut [Vec<Vec<u8>>],
                       ds: &mut [Vec<Vec<u8>>]|
         -> f64 {
            let bar = Barrier::new(RANKS * TABLES);
            std::thread::scope(|scope| {
                let mut js = Vec::new();
                for (((r, rs), rdw), rds) in srcs
                    .iter_mut()
                    .enumerate()
                    .zip(dw.iter_mut())
                    .zip(ds.iter_mut())
                {
                    for (((t, src), wo), so) in rs
                        .iter_mut()
                        .enumerate()
                        .zip(rdw.iter_mut())
                        .zip(rds.iter_mut())
                    {
                        let (ids, b) = (&ids_a[r][t], &bar);
                        js.push(scope.spawn(move || {
                            b.wait();
                            let t0 = Instant::now();
                            src.stage_ids_parallel_into(ids, wo, so, WORKERS, &|| false)
                                .unwrap();
                            t0.elapsed().as_secs_f64() * 1e3
                        }));
                    }
                }
                js.into_iter()
                    .fold(0.0f64, |mx, j| mx.max(j.join().unwrap()))
            })
        };
        let run_wcb = |srcs: &mut [Vec<RowSource>],
                       dw: &mut [Vec<Vec<u8>>],
                       ds: &mut [Vec<Vec<u8>>]|
         -> f64 {
            let bar = Barrier::new(RANKS * TABLES);
            std::thread::scope(|scope| {
                let mut js = Vec::new();
                for (((r, rs), rdw), rds) in srcs
                    .iter_mut()
                    .enumerate()
                    .zip(dw.iter_mut())
                    .zip(ds.iter_mut())
                {
                    let rh = &handles[r];
                    for (((t, src), wo), so) in rs
                        .iter_mut()
                        .enumerate()
                        .zip(rdw.iter_mut())
                        .zip(rds.iter_mut())
                    {
                        let layer = if t == 0 { 1u32 } else { 14u32 };
                        let (ids, h, b) = (&ids_b[r][t], &rh[t], &bar);
                        js.push(scope.spawn(move || {
                            b.wait();
                            let t0 = Instant::now();
                            h.stage_ids(src, layer, ids, wo, so, WORKERS, &|| false)
                                .unwrap();
                            t0.elapsed().as_secs_f64() * 1e3
                        }));
                    }
                }
                js.into_iter()
                    .fold(0.0f64, |mx, j| mx.max(j.join().unwrap()))
            })
        };
        if i % 2 == 0 {
            wide_cap_a.push(run_wca(&mut srcs_a, &mut dw_a, &mut ds_a));
            wide_cap_b.push(run_wcb(&mut srcs_b, &mut dw_b, &mut ds_b));
        } else {
            wide_cap_b.push(run_wcb(&mut srcs_b, &mut dw_b, &mut ds_b));
            wide_cap_a.push(run_wca(&mut srcs_a, &mut dw_a, &mut ds_a));
        }
    }

    let (na, nb) = (med(&narrow_a), med(&narrow_b));
    let (ca, cb) = (med(&cap_a), med(&cap_b));
    let (wa, wb) = (med(&wide_a), med(&wide_b));
    let (wca, wcb) = (med(&wide_cap_a), med(&wide_cap_b));
    println!(
        "BENCH_NARROW_WINDOW trials={TRIALS} backing_mib=4224 chunk_tok={TOKENS} heads={HEADS} \
         base_med_ms={na:.3} cand_med_ms={nb:.3} speedup={:.2}x base_reads_avg={} cand_reads_avg={} \
         base_all={narrow_a:.2?} cand_all={narrow_b:.2?}",
        na / nb,
        nr_a / TRIALS as u64,
        nr_b / TRIALS as u64,
    );
    println!(
        "BENCH_NARROW_CAPTURED trials={TRIALS} base_med_ms={ca:.3} cand_med_ms={cb:.3} \
         speedup={:.2}x base_reads_avg={} cand_reads_avg={} \
         base_all={cap_a:.2?} cand_all={cap_b:.2?}",
        ca / cb,
        cr_a / TRIALS as u64,
        cr_b / TRIALS as u64,
    );
    println!(
        "BENCH_WIDE_DISTINCT trials={TRIALS} base_med_ms={wa:.3} cand_med_ms={wb:.3} \
         ratio={:.2}x base_all={wide_a:.2?} cand_all={wide_b:.2?}",
        wb / wa,
    );
    println!(
        "BENCH_WIDE_CAPTURED_DISTINCT trials={TRIALS} base_med_ms={wca:.3} cand_med_ms={wcb:.3} \
         ratio={:.2}x base_all={wide_cap_a:.2?} cand_all={wide_cap_b:.2?}",
        wcb / wca,
    );
    println!("BENCH_STATS {:?}", coord.stats());
    drop(regs);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn stage_window_solo_probe_coalesces_skewed_siblings_and_bypasses_wide_distinct() {
    const RANKS: usize = 4;
    const TABLE_ROWS: usize = 4096;
    const HEADS: usize = 24;
    const TOKENS: usize = 1024; // 24,576 rows = 12 COOP_CHUNK_ROWS chunks (>= WINDOW_SOLO_PROBE_MIN_CHUNKS)
    const ROWS: usize = TOKENS * HEADS;
    let dir = TempDir::new("stage-window-probe");
    let base = mapped_source(&dir, "l1.bin", 1, TABLE_ROWS, 256, 8, 0x3A);
    let key = base.shared_backing_key().unwrap();
    let coord = Arc::new(SharedEngramGather::default());
    let cat = Arc::new(synth_catalog(1, 0, TABLE_ROWS as u64, HEADS));
    let hasher = Arc::new(cat.tables[0].compile_hasher(&cat).unwrap());
    let spec_id = coord.intern_hash_spec(&cat, &cat.tables[0]);
    let mut handles = Vec::new();
    let mut regs = Vec::new();
    for _ in 0..RANKS {
        let (h, r) = coord.register_table(key, Some(spec_id));
        handles.push(h);
        regs.push(r);
    }

    // 1. Distinct Wide prompts across 4 ranks: each probes chunk 0, sees no
    //    matching sibling, closes as SingleRank (`direct_bypasses == 4`,
    //    `groups_created == 0`), and finishes bit-exact via `gather_direct`.
    let distinct_prompts: Vec<Arc<[u32]>> = (0..RANKS)
        .map(|r| {
            Arc::from(
                (0..TOKENS as u32)
                    .map(|t| (r as u32) * 1000 + t + 7)
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let ref_for = |p: &[u32]| -> (Vec<u8>, Vec<u8>) {
        let mut ids = Vec::new();
        hasher
            .hash_window_u32_into_i64(&cat, &cat.tables[0], p, 0, TOKENS, &mut ids)
            .unwrap();
        let mut s = base.fork_readers().unwrap();
        let mut w = vec![0u8; ROWS * 256];
        let mut sc = vec![0u8; ROWS * 8];
        s.stage_ids_parallel_into(&ids, &mut w, &mut sc, 2, &|| false)
            .unwrap();
        (w, sc)
    };
    let wide_refs: Vec<_> = distinct_prompts.iter().map(|p| ref_for(p)).collect();
    let bar = Barrier::new(RANKS);
    let wide_out: Vec<(Vec<u8>, Vec<u8>)> = std::thread::scope(|scope| {
        let mut joins = Vec::new();
        for (r, handle) in handles.iter().enumerate() {
            let h = handle.clone();
            let mut src = base.fork_readers().unwrap();
            let p = Arc::clone(&distinct_prompts[r]);
            let c = Arc::clone(&cat);
            let hs = Arc::clone(&hasher);
            let b = &bar;
            joins.push(scope.spawn(move || {
                let mut w = vec![0xAAu8; ROWS * 256];
                let mut sc = vec![0xBBu8; ROWS * 8];
                let mut scratch = Vec::new();
                b.wait();
                h.stage_window(
                    &mut src,
                    1,
                    &p,
                    0,
                    TOKENS,
                    ROWS,
                    &mut w,
                    &mut sc,
                    2,
                    &|| false,
                    &mut scratch,
                    |out| {
                        hs.hash_window_u32_into_i64(&c, &c.tables[0], &p, 0, TOKENS, out)
                            .map_err(|err| Failure::Gather(err.to_string()))
                    },
                )
                .unwrap();
                (w, sc)
            }));
        }
        joins.into_iter().map(|j| j.join().unwrap()).collect()
    });
    for r in 0..RANKS {
        assert_eq!(wide_out[r].0, wide_refs[r].0, "wide rank {r} weights");
        assert_eq!(wide_out[r].1, wide_refs[r].1, "wide rank {r} scales");
    }
    let wide_stats = coord.stats();
    assert_eq!(wide_stats.groups_created, 0);
    assert_eq!(wide_stats.follower_joins, 0);
    assert_eq!(wide_stats.direct_bypasses, RANKS as u64);

    // 2. Skewed Narrow siblings: leader finishes `hash_fn`, publishes solo
    //    (`has_peers == false`), and completes chunk 0 BEFORE any follower
    //    even calls `stage_window`, yet followers join during the 1-chunk
    //    solo probe (`follower_joins == RANKS - 1`, `groups_created == 1`,
    //    bit-exact outputs, and fewer unique backing reads than 4x solo).
    let shared = Arc::clone(&distinct_prompts[0]);
    let solo_probe_ready = Arc::new(BoundedSignal::new());
    {
        let mut hooks = handles[0].table.test_window_hooks.lock().unwrap();
        hooks.solo_probe_ready = Some(Arc::clone(&solo_probe_ready));
        hooks.solo_probe_join = Some(Arc::new(BoundedBarrier::new(RANKS)));
    }
    let narrow_out: Vec<(Vec<u8>, Vec<u8>, u64)> = std::thread::scope(|scope| {
        let mut joins = Vec::new();
        for (r, handle) in handles.iter().enumerate() {
            let h = handle.clone();
            let mut src = base.fork_readers().unwrap();
            let p = Arc::clone(&shared);
            let c = Arc::clone(&cat);
            let hs = Arc::clone(&hasher);
            let ready = Arc::clone(&solo_probe_ready);
            joins.push(scope.spawn(move || {
                let mut w = vec![0xCCu8; ROWS * 256];
                let mut sc = vec![0xDDu8; ROWS * 8];
                let mut scratch = Vec::new();
                if r > 0 {
                    ready.wait("solo_probe_ready");
                }
                h.stage_window(
                    &mut src,
                    1,
                    &p,
                    0,
                    TOKENS,
                    ROWS,
                    &mut w,
                    &mut sc,
                    2,
                    &|| false,
                    &mut scratch,
                    |out| {
                        hs.hash_window_u32_into_i64(&c, &c.tables[0], &p, 0, TOKENS, out)
                            .map_err(|err| Failure::Gather(err.to_string()))
                    },
                )
                .unwrap();
                (w, sc, src.stats.row_reads)
            }));
        }
        joins.into_iter().map(|j| j.join().unwrap()).collect()
    });
    for (r, (w, sc, _)) in narrow_out.iter().enumerate() {
        assert_eq!(*w, wide_refs[0].0, "narrow rank {r} weights");
        assert_eq!(*sc, wide_refs[0].1, "narrow rank {r} scales");
    }
    let after = coord.stats();
    assert_eq!(
        after.follower_joins,
        (RANKS - 1) as u64,
        "expected all skewed siblings to join stage_window solo probe, stats={after:?}"
    );
    assert_eq!(
        after.groups_created, 1,
        "expected single coalesced group from solo probe, stats={after:?}"
    );
    assert_eq!(
        after.hash_skipped,
        (RANKS - 1) as u64,
        "expected all joined followers to skip hashing, stats={after:?}"
    );
    let total_reads: u64 = narrow_out.iter().map(|(_, _, rd)| *rd).sum();
    assert!(
        total_reads < (RANKS * ROWS) as u64,
        "expected coalesced reads < {}, got {total_reads}",
        RANKS * ROWS
    );
    drop(regs);
}

#[test]
fn stage_window_below_solo_probe_min_chunks_single_rank_bypasses_directly() {
    const TABLE_ROWS: usize = 2048;
    const HEADS: usize = 6;
    const TOKENS: usize = 2048;
    const ROWS: usize = TOKENS * HEADS; // 12,288 rows = 6 chunks (< WINDOW_SOLO_PROBE_MIN_CHUNKS)
    const { assert!(ROWS / COOP_CHUNK_ROWS < WINDOW_SOLO_PROBE_MIN_CHUNKS) };
    let dir = TempDir::new("below-solo-probe");
    let base = mapped_source(&dir, "l1.bin", 1, TABLE_ROWS, 256, 8, 0xA9);
    let key = base.shared_backing_key().unwrap();
    let cat = Arc::new(synth_catalog(1, 0, TABLE_ROWS as u64, HEADS));
    let hasher = Arc::new(cat.tables[0].compile_hasher(&cat).unwrap());
    let prompt: Arc<[u32]> = Arc::from(
        (0..TOKENS + 4)
            .map(|i| (mix64(i as u64 + 17) as u32) % 32_000 + 1)
            .collect::<Vec<_>>(),
    );
    let mut ref_ids = Vec::new();
    hasher
        .hash_window_u32_into_i64(&cat, &cat.tables[0], &prompt, 0, TOKENS, &mut ref_ids)
        .unwrap();
    let mut ref_src = base.fork_readers().unwrap();
    let mut ref_w = vec![0u8; ROWS * 256];
    let mut ref_s = vec![0u8; ROWS * 8];
    ref_src
        .stage_ids_parallel_into(&ref_ids, &mut ref_w, &mut ref_s, 2, &|| false)
        .unwrap();

    let coord = Arc::new(SharedEngramGather::default());
    let spec_id = coord.intern_hash_spec(&cat, &cat.tables[0]);
    let mut handles = Vec::new();
    let mut regs = Vec::new();
    for _ in 0..4 {
        let (h, reg) = coord.register_table(key, Some(spec_id));
        handles.push(h);
        regs.push(reg);
    }

    // Single rank alone at 6 chunks (< WINDOW_SOLO_PROBE_MIN_CHUNKS) closes
    // as SingleRank inside `publish_window_ids` and bypasses directly.
    for call_idx in 0..2u64 {
        let mut src = base.fork_readers().unwrap();
        let mut w = vec![0xCCu8; ROWS * 256];
        let mut sc = vec![0xDDu8; ROWS * 8];
        let mut scratch = Vec::new();
        handles[call_idx as usize]
            .stage_window(
                &mut src,
                1,
                &prompt,
                0,
                TOKENS,
                ROWS,
                &mut w,
                &mut sc,
                2,
                &|| false,
                &mut scratch,
                |out| {
                    hasher
                        .hash_window_u32_into_i64(&cat, &cat.tables[0], &prompt, 0, TOKENS, out)
                        .map_err(|err| Failure::Gather(err.to_string()))
                },
            )
            .unwrap();
        assert_eq!(w, ref_w, "call {call_idx} weights mismatch");
        assert_eq!(sc, ref_s, "call {call_idx} scales mismatch");
        let st = coord.stats();
        assert_eq!(st.direct_bypasses, call_idx + 1, "call {call_idx}: {st:?}");
        assert_eq!(st.groups_created, 0, "call {call_idx}: {st:?}");
        assert_eq!(st.follower_joins, 0, "call {call_idx}: {st:?}");
        assert_eq!(st.hash_skipped, 0, "call {call_idx}: {st:?}");
        assert_eq!(st.rows_read_once, 0, "call {call_idx}: {st:?}");
        assert!(
            handles[0].table.active.lock().unwrap().is_empty(),
            "closed SingleRank group must be removed from active list"
        );
    }
    drop(regs);
}

#[test]
fn stage_window_solo_probe_skips_ready_signal_and_aborts_hooks_when_cancelled() {
    const TABLE_ROWS: usize = 2048;
    const HEADS: usize = 6;
    const TOKENS: usize = 3072;
    const ROWS: usize = TOKENS * HEADS; // 18,432 rows = 9 chunks (>= WINDOW_SOLO_PROBE_MIN_CHUNKS)
    const { assert!(ROWS / COOP_CHUNK_ROWS >= WINDOW_SOLO_PROBE_MIN_CHUNKS) };
    let dir = TempDir::new("solo-probe-cancel");
    let base = mapped_source(&dir, "l1.bin", 1, TABLE_ROWS, 256, 8, 0xB3);
    let key = base.shared_backing_key().unwrap();
    let cat = Arc::new(synth_catalog(1, 0, TABLE_ROWS as u64, HEADS));
    let hasher = Arc::new(cat.tables[0].compile_hasher(&cat).unwrap());
    let prompt: Arc<[u32]> = Arc::from(
        (0..TOKENS + 4)
            .map(|i| (mix64(i as u64 + 91) as u32) % 32_000 + 1)
            .collect::<Vec<_>>(),
    );
    let coord = Arc::new(SharedEngramGather::default());
    let spec_id = coord.intern_hash_spec(&cat, &cat.tables[0]);
    let (h0, _reg0) = coord.register_table(key, Some(spec_id));
    let (_h1, _reg1) = coord.register_table(key, Some(spec_id));

    let solo_probe_ready = Arc::new(BoundedSignal::new());
    let solo_probe_join = Arc::new(BoundedBarrier::new(2));
    {
        let mut hooks = h0.table.test_window_hooks.lock().unwrap();
        hooks.solo_probe_ready = Some(Arc::clone(&solo_probe_ready));
        hooks.solo_probe_join = Some(Arc::clone(&solo_probe_join));
    }

    // Return `false` at the post-hash check so `publish_window_ids` enters
    // the `!has_peers` solo-probe branch, then return `true` before
    // `claim_next_chunk()` so chunk 0 is skipped.
    let cancel_checks = AtomicUsize::new(0);
    let cancelled = || cancel_checks.fetch_add(1, Ordering::Relaxed) >= 1;
    let mut src = base.fork_readers().unwrap();
    let mut w = vec![0u8; ROWS * 256];
    let mut sc = vec![0u8; ROWS * 8];
    let mut scratch = Vec::new();
    let err = h0
        .stage_window(
            &mut src,
            1,
            &prompt,
            0,
            TOKENS,
            ROWS,
            &mut w,
            &mut sc,
            2,
            &cancelled,
            &mut scratch,
            |out| {
                hasher
                    .hash_window_u32_into_i64(&cat, &cat.tables[0], &prompt, 0, TOKENS, out)
                    .map_err(|err| Failure::Gather(err.to_string()))
            },
        )
        .expect_err("cancelled solo probe must return Cancelled");
    assert!(matches!(err, Failure::Cancelled), "got {err:?}");
    let (signaled, ready_abort) = solo_probe_ready.status();
    assert!(
        !signaled,
        "solo_probe_ready must stay unsignaled when chunk 0 is skipped"
    );
    assert!(
        ready_abort
            .as_deref()
            .is_some_and(|r| r.contains("skipped solo-probe chunk 0")),
        "solo_probe_ready must record the skip trigger, got {ready_abort:?}"
    );
    let join_abort = solo_probe_join.aborted_reason();
    assert!(
        join_abort
            .as_deref()
            .is_some_and(|r| r.contains("skipped solo-probe chunk 0")),
        "solo_probe_join must abort with skip trigger so no waiter hangs on early cancellation, got {join_abort:?}"
    );
    assert_eq!(coord.stats().rows_read_once, 0);
}

#[test]
fn unpopulated_four_rank_narrow_tool_shape_coalesces_with_cold_chunks_and_warm_yield() {
    // Exact 1214 self-test `tool` shape: 271 tokens * 24 heads = 6,504 rows
    // across 4 DP4-EP4 ranks sharing one UNPOPULATED `MappedPlane` while an
    // `EngramResidentWarm` pass runs concurrently on the same mapping.
    const TABLE_ROWS: usize = 8_192;
    const HEADS: usize = 24;
    const TOKENS: usize = 271;
    const ROWS: usize = TOKENS * HEADS; // 6,504 rows -> 26 COLD_COOP_CHUNK_ROWS chunks
    const { assert!(ROWS >= SHARED_GATHER_MIN_ROWS) };
    const { assert!(ROWS.div_ceil(COLD_COOP_CHUNK_ROWS) >= WINDOW_SOLO_PROBE_MIN_CHUNKS) };

    let dir = TempDir::new("unpopulated-tool-4rank");
    let (weights, scales) = synth_planes(TABLE_ROWS, 256, 8, 0xE7);
    let path = dir.0.join("l14.bin");
    let mut bytes = Vec::with_capacity(weights.len() + scales.len());
    bytes.extend_from_slice(&weights);
    bytes.extend_from_slice(&scales);
    std::fs::write(&path, &bytes).expect("write mapped test file");

    let file = std::fs::File::open(&path).expect("open mapped test file");
    let base = RowSource::mapped(
        14,
        TABLE_ROWS as u64,
        256,
        8,
        PlaneRef {
            offset: 0,
            bytes: weights.len() as u64,
        },
        PlaneRef {
            offset: weights.len() as u64,
            bytes: scales.len() as u64,
        },
        file,
    )
    .expect("mapped source");
    assert!(
        !base.is_weights_populated(),
        "mapping must start unpopulated before warm finishes"
    );
    // Evict page cache so the gather exercises real cold page faults.
    let evict_file = std::fs::File::open(&path).expect("open for evict");
    base.mapped_weights().unwrap().evict(&evict_file).unwrap();
    drop(evict_file);

    let cat = Arc::new(synth_catalog(14, 0, TABLE_ROWS as u64, HEADS));
    let hasher = Arc::new(cat.tables[0].compile_hasher(&cat).unwrap());
    let prompt: Arc<[u32]> = Arc::from(
        (0..TOKENS)
            .map(|i| (mix64(i as u64 + 1214) as u32) % 256)
            .collect::<Vec<_>>(),
    );
    let mut ref_ids = Vec::new();
    hasher
        .hash_window_u32_into_i64(&cat, &cat.tables[0], &prompt, 0, TOKENS, &mut ref_ids)
        .unwrap();
    assert_eq!(ref_ids.len(), ROWS);

    // Reference output from sequential gather on a separate file handle.
    let mut ref_src = RowSource::mapped(
        14,
        TABLE_ROWS as u64,
        256,
        8,
        PlaneRef {
            offset: 0,
            bytes: weights.len() as u64,
        },
        PlaneRef {
            offset: weights.len() as u64,
            bytes: scales.len() as u64,
        },
        std::fs::File::open(&path).unwrap(),
    )
    .unwrap();
    let mut ref_w = vec![0u8; ROWS * 256];
    let mut ref_s = vec![0u8; ROWS * 8];
    ref_src
        .stage_ids_into(&ref_ids, &mut ref_w, &mut ref_s, &|| false)
        .unwrap();

    // Register 4 ranks against the exact same unpopulated `MappedPlane`.
    let key = base.shared_backing_key().expect("slice-backed key");
    let coord = Arc::new(SharedEngramGather::default());
    let spec_id = coord.intern_hash_spec(&cat, &cat.tables[0]);
    let mut handles = Vec::new();
    let mut regs = Vec::new();
    let mut sources = Vec::new();
    for _ in 0..4 {
        let (h, r) = coord.register_table(key, Some(spec_id));
        handles.push(h);
        regs.push(r);
        sources.push(base.fork_readers().unwrap());
    }

    // Start a concurrent `EngramResidentWarm` on the exact same mapping to
    // verify mid-warm coexistence (foreground yield + MADV_RANDOM + 4->1
    // coalesced gather).
    let warm = ember_core::engram::EngramResidentWarm::new(
        vec![ember_core::engram::resident::WarmPlane {
            file: path.clone(),
            offset: 0,
            bytes: weights.len() as u64,
            mapped: base.mapped_weights().unwrap(),
        }],
        ember_core::engram::resident::WarmPolicy {
            bytes_per_second: 0,
            chunk_bytes: 16 << 10,
            page_lock: ember_core::engram::resident::PageLock::Off,
        },
    );

    // Force deterministic 4-rank coalescing instead of relying on OS thread
    // scheduling (under heavy CI load, a single rank can finish hashing and
    // solo-probing a 256-row cold chunk before sibling threads wake up).
    handles[0]
        .table
        .test_window_hooks
        .lock()
        .unwrap()
        .join_before_publish = Some(Arc::new(BoundedBarrier::new(4)));

    let start_barrier = Arc::new(Barrier::new(4));
    let mut outs: Vec<(Vec<u8>, Vec<u8>, u64)> = Vec::new();
    let warm_report = std::thread::scope(|scope| {
        let warm_handle = scope.spawn(|| warm.run(|_| {}));
        let rank_handles: Vec<_> = handles
            .iter()
            .zip(sources.iter_mut())
            .map(|(h, src)| {
                let b = Arc::clone(&start_barrier);
                let p = Arc::clone(&prompt);
                let c = Arc::clone(&cat);
                let hr = Arc::clone(&hasher);
                scope.spawn(move || {
                    let mut w = vec![0xCCu8; ROWS * 256];
                    let mut sc = vec![0xDDu8; ROWS * 8];
                    let mut scratch = Vec::new();
                    b.wait();
                    h.stage_window(
                        src,
                        14,
                        &p,
                        0,
                        TOKENS,
                        ROWS,
                        &mut w,
                        &mut sc,
                        2,
                        &|| false,
                        &mut scratch,
                        |out| {
                            hr.hash_window_u32_into_i64(&c, &c.tables[0], &p, 0, TOKENS, out)
                                .map_err(|err| Failure::Gather(err.to_string()))
                        },
                    )
                    .expect("unpopulated 4-rank stage_window");
                    (w, sc, src.stats.row_reads)
                })
            })
            .collect();
        for rh in rank_handles {
            outs.push(rh.join().unwrap());
        }
        warm_handle.join().unwrap()
    });

    assert_eq!(warm_report.error, None, "{warm_report:?}");
    assert_eq!(
        warm_report.snapshot.state,
        ember_core::engram::resident::WarmState::Done
    );
    let mut total_reads = 0u64;
    for (rank, (w, sc, reads)) in outs.iter().enumerate() {
        assert_eq!(w, &ref_w, "rank {rank} weights mismatch");
        assert_eq!(sc, &ref_s, "rank {rank} scales mismatch");
        total_reads += *reads;
    }
    let st = coord.stats();
    assert!(
        st.groups_created >= 1 && st.follower_joins >= 1,
        "unpopulated 4-rank Narrow gather must coalesce across ranks: {st:?}"
    );
    assert!(
        total_reads < (ROWS as u64) * 4,
        "coalesced 4-rank gather must read far fewer rows than 4x ({total_reads} vs {})",
        ROWS * 4
    );
    drop(regs);

    // Also verify `stage_ids` (captured-mailbox path) coalesces 4->1 on an
    // unpopulated `MappedPlane` and produces exact bit-for-bit bytes.
    let base_ids = RowSource::mapped(
        14,
        TABLE_ROWS as u64,
        256,
        8,
        PlaneRef {
            offset: 0,
            bytes: weights.len() as u64,
        },
        PlaneRef {
            offset: weights.len() as u64,
            bytes: scales.len() as u64,
        },
        std::fs::File::open(&path).unwrap(),
    )
    .unwrap();
    assert!(!base_ids.is_weights_populated());
    let evict_file = std::fs::File::open(&path).unwrap();
    base_ids
        .mapped_weights()
        .unwrap()
        .evict(&evict_file)
        .unwrap();
    drop(evict_file);

    let key_ids = base_ids.shared_backing_key().unwrap();
    let coord_ids = Arc::new(SharedEngramGather::default());
    let mut h_ids = Vec::new();
    let mut r_ids = Vec::new();
    let mut s_ids = Vec::new();
    for _ in 0..4 {
        let (h, r) = coord_ids.register_table(key_ids, None);
        h_ids.push(h);
        r_ids.push(r);
        s_ids.push(base_ids.fork_readers().unwrap());
    }
    // Force deterministic 4-rank coalescing on `stage_ids` as well so no
    // rank claims or closes chunk 0 before all 4 ranks have joined.
    assert!(h_ids[0]
        .table
        .test_ids_join_barrier
        .set(Arc::new(Barrier::new(4)))
        .is_ok());

    let b_ids = Arc::new(Barrier::new(4));
    let mut outs_ids: Vec<(Vec<u8>, Vec<u8>, u64)> = Vec::new();
    std::thread::scope(|scope| {
        let jobs: Vec<_> = h_ids
            .iter()
            .zip(s_ids.iter_mut())
            .map(|(h, src)| {
                let b = Arc::clone(&b_ids);
                let ids_ref = ref_ids.as_slice();
                scope.spawn(move || {
                    let mut w = vec![0xAAu8; ROWS * 256];
                    let mut sc = vec![0xBBu8; ROWS * 8];
                    b.wait();
                    h.stage_ids(src, 14, ids_ref, &mut w, &mut sc, 2, &|| false)
                        .expect("unpopulated 4-rank stage_ids");
                    (w, sc, src.stats.row_reads)
                })
            })
            .collect();
        for j in jobs {
            outs_ids.push(j.join().unwrap());
        }
    });
    let mut ids_reads = 0u64;
    for (rank, (w, sc, reads)) in outs_ids.iter().enumerate() {
        assert_eq!(w, &ref_w, "stage_ids rank {rank} weights mismatch");
        assert_eq!(sc, &ref_s, "stage_ids rank {rank} scales mismatch");
        ids_reads += *reads;
    }
    let st_ids = coord_ids.stats();
    assert!(
        st_ids.groups_created >= 1 && st_ids.follower_joins >= 1,
        "unpopulated 4-rank stage_ids must coalesce across ranks: {st_ids:?}"
    );
    assert!(
        ids_reads < (ROWS as u64) * 4,
        "coalesced 4-rank stage_ids must read fewer than 4x rows ({ids_reads} vs {})",
        ROWS * 4
    );
    drop(r_ids);
}

mod tests_extra;
