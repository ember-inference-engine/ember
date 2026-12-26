use super::*;
use crate::dual_mode::{plan_checkpoint_hydration_exact_with_full_hit, DualModeError};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 16
    }
    fn range(&mut self, upper: usize) -> usize {
        (self.next() as usize) % upper.max(1)
    }
}

fn synth_digest(tag: u8) -> BlockDigest {
    let mut out = [0u8; 16];
    out[0] = tag;
    out[7] = tag.wrapping_mul(17);
    out[15] = tag.wrapping_mul(31).wrapping_add(3);
    out
}

/// Exact reference model mirroring the pre-optimization `Vec<ParkedCheckpointRecord>`
/// implementation in `DualModeLiveCoordinatorState`.
struct ReferenceStore {
    max_capacity: usize,
    records: Vec<ParkedCheckpointRecord>,
    next_id: u64,
}

impl ReferenceStore {
    fn new(max_capacity: usize) -> Self {
        Self {
            max_capacity: max_capacity.max(1),
            records: Vec::new(),
            next_id: 0,
        }
    }

    fn register(
        &mut self,
        owner_rank: usize,
        parked_tokens: usize,
        block_digests: Vec<BlockDigest>,
        tail_tokens: Vec<u32>,
        page_ids: Vec<u32>,
        snapshot_row: Option<usize>,
    ) -> u64 {
        self.next_id = self.next_id.saturating_add(1);
        let id = self.next_id;
        self.records.retain(|entry| {
            !(entry.checkpoint.owner_rank == owner_rank
                && entry.checkpoint.parked_tokens == parked_tokens
                && entry.checkpoint.block_digests == block_digests
                && entry.checkpoint.tail_tokens == tail_tokens)
        });
        if self.records.len() >= self.max_capacity {
            self.records.remove(0);
        }
        self.records.push(ParkedCheckpointRecord {
            checkpoint: ParkedCheckpoint {
                checkpoint_id: id,
                owner_rank,
                parked_tokens,
                block_digests,
                tail_tokens,
                page_ids,
                has_snapshot_row: snapshot_row.is_some(),
            },
            snapshot_row,
            snapshot_source: snapshot_row.map(PeerStateRowSource::StatePoolRow),
        });
        id
    }

    fn retain_rank_ids(&mut self, owner_rank: usize, live_ids: &HashSet<u64>) {
        self.records.retain(|entry| {
            entry.checkpoint.owner_rank != owner_rank
                || live_ids.contains(&entry.checkpoint.checkpoint_id)
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn lookup_hydration(
        &self,
        prompt_blocks: &[BlockDigest],
        prompt_tokens: usize,
        prompt_token_ids: Option<&[u32]>,
        world_size: usize,
        peer_cached_blocks: &[BTreeSet<BlockDigest>],
        peer_free_pages: &[usize],
        geometry: TransferGeometry,
        allow_exact_resume: bool,
    ) -> Result<Option<(CheckpointHydrationPlan, Option<usize>)>> {
        if self.records.is_empty() || (prompt_blocks.is_empty() && prompt_token_ids.is_none()) {
            return Ok(None);
        }
        let Some(plan) = plan_checkpoint_hydration_exact_with_full_hit(
            prompt_blocks,
            prompt_tokens,
            prompt_token_ids,
            &self.records,
            world_size,
            peer_cached_blocks,
            peer_free_pages,
            geometry,
            allow_exact_resume,
        )?
        else {
            return Ok(None);
        };
        let snap = self
            .records
            .iter()
            .find(|r| r.checkpoint.checkpoint_id == plan.checkpoint_id)
            .and_then(|r| r.snapshot_row);
        Ok(Some((plan, snap)))
    }
}

#[test]
fn store_matches_reference_vec_oracle_across_mutations_evictions_and_queries() {
    let mut rng = Lcg(0x5eed_cafe_1234_5678);
    let world_size = 4usize;
    let page_tokens = 16usize;
    let geometry = TransferGeometry {
        page_tokens,
        ..TransferGeometry::dsv41_gen4_measured()
    };
    let cap = 24usize;
    let mut store = ParkedCheckpointStore::new(cap);
    let mut oracle = ReferenceStore::new(cap);

    // Pool of 6 shared/repeated synthetic digests to deliberately trigger
    // hash ties, repeated-digest prefixes (`[A, A, A]`), and rank ties.
    let digest_pool: Vec<BlockDigest> = (1..=6u8).map(synth_digest).collect();

    for step in 0..320usize {
        let op = rng.range(10);
        if op < 6 {
            let owner_rank = rng.range(world_size);
            let has_snap = rng.range(4) != 0;
            let blocks = if has_snap && rng.range(6) == 0 {
                0
            } else {
                1 + rng.range(5)
            };
            let tail_len = if has_snap && (blocks == 0 || rng.range(3) == 0) {
                1 + rng.range(page_tokens - 1)
            } else {
                0
            };
            let parked_tokens = blocks * page_tokens + tail_len;
            let mut digests = Vec::with_capacity(blocks);
            for b in 0..blocks {
                // Mix shared head (pool[0]) and repeated digests.
                let idx = if b == 0 && rng.range(2) == 0 {
                    0
                } else {
                    rng.range(digest_pool.len())
                };
                digests.push(digest_pool[idx]);
            }
            let tail_tokens: Vec<u32> = (0..tail_len)
                .map(|t| (10 + (t % 3) + rng.range(2)) as u32)
                .collect();
            let page_ids: Vec<u32> = (0..blocks)
                .map(|p| (owner_rank as u32) * 1000 + (step as u32) * 8 + p as u32)
                .collect();
            let snap_row = has_snap.then(|| 100 + (step % 64));

            let id_fast = store.register(
                owner_rank,
                parked_tokens,
                digests.clone(),
                tail_tokens.clone(),
                page_ids.clone(),
                snap_row,
            );
            let id_ref = oracle.register(
                owner_rank,
                parked_tokens,
                digests,
                tail_tokens,
                page_ids,
                snap_row,
            );
            assert_eq!(id_fast, id_ref);
        } else if op == 6 {
            let owner_rank = rng.range(world_size);
            let mut live_ids = HashSet::new();
            for rec in &oracle.records {
                if rec.checkpoint.owner_rank == owner_rank && rng.range(3) != 0 {
                    live_ids.insert(rec.checkpoint.checkpoint_id);
                }
            }
            store.retain_rank_ids(owner_rank, &live_ids);
            oracle.retain_rank_ids(owner_rank, &live_ids);
        }

        assert_eq!(store.len(), oracle.records.len());
        store.assert_trie_invariants();
        let snap_fast: Vec<u64> = store
            .snapshot_fifo_records()
            .iter()
            .map(|r| r.checkpoint.checkpoint_id)
            .collect();
        let snap_ref: Vec<u64> = oracle
            .records
            .iter()
            .map(|r| r.checkpoint.checkpoint_id)
            .collect();
        assert_eq!(snap_fast, snap_ref, "step {step} FIFO order diverged");
        let mut maxima = vec![0; world_size + 1];
        for rec in &oracle.records {
            if rec.snapshot_source.is_some() {
                let max = &mut maxima[rec.checkpoint.owner_rank];
                *max = (*max).max(rec.checkpoint.parked_tokens);
            }
        }
        for (rank, &expected) in maxima.iter().enumerate() {
            assert_eq!(store.max_snapshot_tokens_for_rank(rank), expected);
            assert_eq!(
                store.max_snapshot_tokens_for_ranks_at_least(rank),
                *maxima[rank..].iter().max().unwrap()
            );
        }

        // Run 3 diverse hydration queries after each mutation.
        for _ in 0..3 {
            let p_blocks = rng.range(7);
            let p_tail = if p_blocks == 0 {
                rng.range(page_tokens)
            } else if rng.range(2) == 0 {
                0
            } else {
                1 + rng.range(page_tokens - 1)
            };
            let prompt_tokens = p_blocks * page_tokens + p_tail;
            let prompt_blocks: Vec<BlockDigest> = (0..p_blocks)
                .map(|b| {
                    if b == 0 && rng.range(2) == 0 {
                        digest_pool[0]
                    } else {
                        digest_pool[rng.range(digest_pool.len())]
                    }
                })
                .collect();
            let mut prompt_ids: Vec<u32> = vec![7u32; prompt_tokens];
            if p_tail > 0 {
                for (t, dst) in prompt_ids[p_blocks * page_tokens..].iter_mut().enumerate() {
                    *dst = (10 + (t % 3) + rng.range(2)) as u32;
                }
            }
            let provide_ids = rng.range(4) != 0;
            let allow_exact = rng.range(2) == 0;
            let peer_cached: Vec<BTreeSet<BlockDigest>> = (0..world_size)
                .map(|_| {
                    let mut s = BTreeSet::new();
                    for &d in &digest_pool {
                        if rng.range(2) == 0 {
                            s.insert(d);
                        }
                    }
                    s
                })
                .collect();
            let peer_free: Vec<usize> = (0..world_size)
                .map(|_| if rng.range(8) == 0 { rng.range(3) } else { 64 })
                .collect();

            let res_fast = store.lookup_hydration(
                &prompt_blocks,
                prompt_tokens,
                provide_ids.then_some(prompt_ids.as_slice()),
                world_size,
                &peer_cached,
                &peer_free,
                geometry,
                allow_exact,
            );
            let res_ref = oracle.lookup_hydration(
                &prompt_blocks,
                prompt_tokens,
                provide_ids.then_some(prompt_ids.as_slice()),
                world_size,
                &peer_cached,
                &peer_free,
                geometry,
                allow_exact,
            );
            match (res_fast, res_ref) {
                (Ok(a), Ok(b)) => assert_eq!(a, b, "step {step} Ok mismatch"),
                (Err(a), Err(b)) => {
                    let ea = a.downcast_ref::<DualModeError>();
                    let eb = b.downcast_ref::<DualModeError>();
                    assert_eq!(ea, eb, "step {step} Err mismatch");
                }
                (a, b) => panic!("step {step} Ok/Err mismatch: fast={a:?} ref={b:?}"),
            }
        }
    }
}

#[test]
fn store_preserves_exact_first_failing_validation_error_order_and_recovers() {
    let geometry = TransferGeometry {
        page_tokens: 16,
        ..TransferGeometry::dsv41_gen4_measured()
    };
    let peer_cached = vec![BTreeSet::new(); 4];
    let peer_free = vec![64; 4];
    let prompt_blocks = vec![synth_digest(1), synth_digest(2)];
    let prompt_ids = vec![1u32; 40];

    let mut store = ParkedCheckpointStore::new(16);
    // Prime cached geometry validation on a valid entry first.
    let valid_id = store.register(0, 16, vec![synth_digest(1)], Vec::new(), vec![10], Some(5));
    let hit = store
        .lookup_hydration(
            &prompt_blocks,
            40,
            Some(&prompt_ids),
            4,
            &peer_cached,
            &peer_free,
            geometry,
            false,
        )
        .unwrap()
        .expect("valid entry must hit");
    assert_eq!(hit.0.checkpoint_id, valid_id);
    assert_eq!(hit.1, Some(5));

    // Register two malformed entries (inconsistent pages first, then invalid rank).
    let bad_pages_id = store.register(1, 32, vec![synth_digest(1)], Vec::new(), vec![20], Some(6));
    let bad_rank_id = store.register(9, 16, vec![synth_digest(1)], Vec::new(), vec![30], Some(7));

    let err1 = store
        .lookup_hydration(
            &prompt_blocks,
            40,
            Some(&prompt_ids),
            4,
            &peer_cached,
            &peer_free,
            geometry,
            false,
        )
        .unwrap_err();
    assert_eq!(
        err1.downcast_ref::<DualModeError>(),
        Some(&DualModeError::InconsistentLanePages {
            lane_id: bad_pages_id,
            consumed_tokens: 32,
            expected_pages: 2,
            actual_pages: 1,
            expected_blocks: 2,
            actual_blocks: 1,
        })
    );

    // Pruning rank 1 removes `bad_pages_id`, exposing `bad_rank_id` next.
    store.retain_rank_ids(1, &HashSet::new());
    let err2 = store
        .lookup_hydration(
            &prompt_blocks,
            40,
            Some(&prompt_ids),
            4,
            &peer_cached,
            &peer_free,
            geometry,
            false,
        )
        .unwrap_err();
    assert_eq!(
        err2.downcast_ref::<DualModeError>(),
        Some(&DualModeError::InvalidOwnerRank {
            lane_id: bad_rank_id,
            owner_rank: 9,
            world_size: 4,
        })
    );

    // Pruning rank 9 restores clean O(1) validated lookups.
    store.retain_rank_ids(9, &HashSet::new());
    let recovered = store
        .lookup_hydration(
            &prompt_blocks,
            40,
            Some(&prompt_ids),
            4,
            &peer_cached,
            &peer_free,
            geometry,
            false,
        )
        .unwrap()
        .expect("valid entry must hit after pruning bad entries");
    assert_eq!(recovered.0.checkpoint_id, valid_id);
    assert_eq!(recovered.1, Some(5));

    // Changing `world_size` below an existing rank re-validates and errors fail-closed.
    let _rank3_id = store.register(3, 16, vec![synth_digest(2)], Vec::new(), vec![40], Some(8));
    let err_ws = store
        .lookup_hydration(
            &prompt_blocks,
            40,
            Some(&prompt_ids),
            2,
            &peer_cached[..2],
            &peer_free[..2],
            geometry,
            false,
        )
        .unwrap_err();
    assert!(matches!(
        err_ws.downcast_ref::<DualModeError>(),
        Some(DualModeError::InvalidOwnerRank {
            owner_rank: 3,
            world_size: 2,
            ..
        })
    ));
}

#[test]
fn store_radix_trie_high_fanout_compression_and_eviction_parity() {
    // Exercises `TrieChildren` promotion/demotion across `Empty -> One ->
    // Small -> Map -> Small -> One -> Empty` (>8 children at a shared
    // 20-block system prompt fork) together with edge splitting, bottom-up
    // path compression, `rep_slot` repair, and exact `ReferenceStore` parity.
    let mut rng = Lcg(0x9e37_79b9_7f4a_7c15);
    let world_size = 4usize;
    let page_tokens = 16usize;
    let geometry = TransferGeometry {
        page_tokens,
        ..TransferGeometry::dsv41_gen4_measured()
    };
    let cap = 64usize;
    let mut store = ParkedCheckpointStore::new(cap);
    let mut oracle = ReferenceStore::new(cap);

    let sys_prefix: Vec<BlockDigest> = (1..=20u8).map(synth_digest).collect();
    let fanout_pool: Vec<BlockDigest> = (40..60u8).map(synth_digest).collect();
    let tail_pool: Vec<BlockDigest> = (100..124u8).map(synth_digest).collect();

    let peer_cached: Vec<BTreeSet<BlockDigest>> = (0..world_size)
        .map(|r| {
            let mut s = BTreeSet::new();
            for (i, &d) in sys_prefix.iter().enumerate() {
                if (i + r) % 3 == 0 {
                    s.insert(d);
                }
            }
            s
        })
        .collect();
    let peer_free = vec![512usize; world_size];

    // Phase 1: push 20 distinct branches off the shared 20-block prefix to
    // force `Small -> Map` promotion, mixing snap and non-snap checkpoints.
    for branch in 0..20usize {
        let owner_rank = branch % world_size;
        let has_snap = branch % 2 == 0;
        let extra = 2 + (branch % 5);
        let mut digests = sys_prefix.clone();
        digests.push(fanout_pool[branch]);
        for k in 0..extra {
            digests.push(tail_pool[(branch * 3 + k) % tail_pool.len()]);
        }
        let tail_len = if has_snap && branch % 4 == 0 {
            1 + (branch % (page_tokens - 1))
        } else {
            0
        };
        let parked_tokens = digests.len() * page_tokens + tail_len;
        let tail_tokens: Vec<u32> = (0..tail_len).map(|t| (500 + branch + t) as u32).collect();
        let page_ids: Vec<u32> = (0..digests.len())
            .map(|p| (branch * 32 + p) as u32)
            .collect();
        let snap_row = has_snap.then_some(branch);

        assert_eq!(
            store.register(
                owner_rank,
                parked_tokens,
                digests.clone(),
                tail_tokens.clone(),
                page_ids.clone(),
                snap_row,
            ),
            oracle.register(
                owner_rank,
                parked_tokens,
                digests,
                tail_tokens,
                page_ids,
                snap_row,
            )
        );
        store.assert_trie_invariants();
    }
    // Confirm the shared prefix fork promoted to `TrieChildren::Map`.
    let mut fork_node = 0usize;
    let mut depth = 0usize;
    while depth < sys_prefix.len() {
        let next = store.trie.nodes[fork_node]
            .children
            .get(&sys_prefix[depth])
            .expect("shared prefix must exist in trie");
        fork_node = next;
        depth = store.trie.nodes[fork_node].depth_end;
    }
    assert!(
        matches!(store.trie.nodes[fork_node].children, TrieChildren::Map(_)),
        "20-way fork must promote to TrieChildren::Map"
    );

    // Phase 2: interleaved splits inside compressed edges, random rank
    // retention, FIFO wrap-around evictions, and exact lookup parity.
    for step in 0..240usize {
        let op = rng.range(10);
        if op < 7 {
            let owner_rank = rng.range(world_size);
            let has_snap = rng.range(2) == 0;
            let shared_len = if rng.range(4) == 0 {
                1 + rng.range(sys_prefix.len())
            } else {
                sys_prefix.len()
            };
            let mut digests = sys_prefix[..shared_len].to_vec();
            if shared_len == sys_prefix.len() {
                let b = rng.range(fanout_pool.len());
                digests.push(fanout_pool[b]);
                let extra = rng.range(6);
                for k in 0..extra {
                    digests.push(tail_pool[(b + k + rng.range(3)) % tail_pool.len()]);
                }
            }
            let tail_len = if has_snap && rng.range(3) == 0 {
                1 + rng.range(page_tokens - 1)
            } else {
                0
            };
            let parked_tokens = digests.len() * page_tokens + tail_len;
            let tail_tokens: Vec<u32> = (0..tail_len).map(|t| (900 + t) as u32).collect();
            let page_ids: Vec<u32> = (0..digests.len()).map(|p| (step * 16 + p) as u32).collect();
            let snap_row = has_snap.then_some(step % 64);

            assert_eq!(
                store.register(
                    owner_rank,
                    parked_tokens,
                    digests.clone(),
                    tail_tokens.clone(),
                    page_ids.clone(),
                    snap_row,
                ),
                oracle.register(
                    owner_rank,
                    parked_tokens,
                    digests,
                    tail_tokens,
                    page_ids,
                    snap_row,
                )
            );
        } else {
            let owner_rank = rng.range(world_size);
            let mut live_ids = HashSet::new();
            for rec in &oracle.records {
                if rec.checkpoint.owner_rank == owner_rank && rng.range(4) == 0 {
                    live_ids.insert(rec.checkpoint.checkpoint_id);
                }
            }
            store.retain_rank_ids(owner_rank, &live_ids);
            oracle.retain_rank_ids(owner_rank, &live_ids);
        }
        store.assert_trie_invariants();

        // Query matching a shared prefix branch and a cold miss.
        for q in 0..2 {
            let mut p_blocks = if q == 0 {
                let mut v = sys_prefix.clone();
                let b = rng.range(fanout_pool.len());
                v.push(fanout_pool[b]);
                for k in 0..4 {
                    v.push(tail_pool[(b + k) % tail_pool.len()]);
                }
                v
            } else {
                vec![synth_digest(250), synth_digest(251), synth_digest(252)]
            };
            if q == 0 && rng.range(3) == 0 {
                p_blocks.truncate(1 + rng.range(p_blocks.len()));
            }
            let p_tail = rng.range(page_tokens);
            let prompt_tokens = p_blocks.len() * page_tokens + p_tail;
            let mut prompt_ids = vec![1u32; prompt_tokens];
            for (t, dst) in prompt_ids[p_blocks.len() * page_tokens..]
                .iter_mut()
                .enumerate()
            {
                *dst = (900 + t) as u32;
            }
            let allow_exact = rng.range(2) == 0;
            let fast = store
                .lookup_hydration(
                    &p_blocks,
                    prompt_tokens,
                    Some(&prompt_ids),
                    world_size,
                    &peer_cached,
                    &peer_free,
                    geometry,
                    allow_exact,
                )
                .unwrap();
            let expected = oracle
                .lookup_hydration(
                    &p_blocks,
                    prompt_tokens,
                    Some(&prompt_ids),
                    world_size,
                    &peer_cached,
                    &peer_free,
                    geometry,
                    allow_exact,
                )
                .unwrap();
            assert_eq!(fast, expected, "step {step} q={q} mismatch");
        }
    }

    // Phase 3: drain every rank to empty, verifying `Map -> Small -> One -> Empty`.
    for r in 0..world_size {
        store.retain_rank_ids(r, &HashSet::new());
        oracle.retain_rank_ids(r, &HashSet::new());
        store.assert_trie_invariants();
    }
    assert_eq!(store.len(), 0);
    assert!(store.trie.nodes[0].children.is_empty());
}

fn bench_digest(seed: u64) -> BlockDigest {
    let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    let lo = x ^ (x >> 31);
    let mut y = lo.wrapping_add(0x9e37_79b9_7f4a_7c15);
    y = (y ^ (y >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    y = (y ^ (y >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    let hi = y ^ (y >> 31);
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&lo.to_le_bytes());
    out[8..].copy_from_slice(&hi.to_le_bytes());
    out
}

fn crc_mix_plan(crc: &mut u64, res: &Option<(CheckpointHydrationPlan, Option<usize>)>) {
    let mut fold = |v: u64| {
        *crc ^= v;
        *crc = crc.wrapping_mul(0x0000_0100_0000_01b3);
    };
    match res {
        None => fold(0),
        Some((plan, snap)) => {
            fold(1);
            fold(plan.checkpoint_id);
            fold(plan.source_rank as u64);
            fold(plan.hit_tokens as u64);
            fold(plan.hit_blocks as u64);
            fold(plan.page_copies.len() as u64);
            fold(plan.total_bytes);
            fold(snap.map_or(u64::MAX, |s| s as u64));
        }
    }
}

#[test]
#[ignore = "CPU A/B for publishing four ranks of snapshot bounds"]
fn bench_parked_snapshot_maxima_ab() {
    use std::hint::black_box;
    use std::time::Instant;

    let mut store = ParkedCheckpointStore::new(8192);
    for i in 0..7376 {
        let blocks = 1 + (i / 4) % 32;
        store.register(
            i % 4,
            blocks * 16,
            vec![bench_digest(i as u64); blocks],
            vec![],
            vec![1; blocks],
            Some(i),
        );
    }
    let scan = |rank: usize| {
        store.by_rank[&rank]
            .iter()
            .filter_map(|&idx| store.slots[idx].as_ref())
            .filter(|e| e.record.snapshot_source.is_some())
            .map(|e| e.record.checkpoint.parked_tokens)
            .max()
            .unwrap_or(0)
    };
    let measure = |lookup: &dyn Fn(usize) -> usize| {
        let start = Instant::now();
        let mut checksum = 0;
        for _ in 0..1000 {
            for rank in 0..4 {
                checksum += black_box(lookup(black_box(rank)));
            }
        }
        (checksum, start.elapsed())
    };
    let (before, linear) = measure(&scan);
    let (after, indexed) = measure(&|rank| store.max_snapshot_tokens_for_rank(rank));
    assert_eq!(before, after);
    eprintln!("7376 records, 1000 publications: scan={linear:?} indexed={indexed:?}");
}

#[test]
#[ignore = "off-card CPU A/B microbenchmark for ParkedCheckpointStore high-concurrency lookups"]
fn bench_checkpoint_index_high_concurrency_ab() {
    use std::time::Instant;

    let world_size = 4usize;
    let page_tokens = 16usize;
    let geometry = TransferGeometry {
        page_tokens,
        ..TransferGeometry::dsv41_gen4_measured()
    };
    let peer_cached: Vec<BTreeSet<BlockDigest>> = vec![BTreeSet::new(); world_size];
    let peer_free = vec![4096usize; world_size];

    // 1. Cold misses over 2,048 snapshot checkpoints across 256 distinct lengths.
    {
        let mut store = ParkedCheckpointStore::new(2048);
        for i in 0..2048usize {
            let blocks = 1 + (i % 256);
            let digests: Vec<BlockDigest> = (0..blocks)
                .map(|b| bench_digest((i as u64) * 1024 + b as u64))
                .collect();
            let pages: Vec<u32> = (0..blocks).map(|p| p as u32).collect();
            store.register(
                i % world_size,
                blocks * page_tokens,
                digests,
                Vec::new(),
                pages,
                Some(i % 64),
            );
        }
        let queries: Vec<Vec<BlockDigest>> = (0..2000usize)
            .map(|q| {
                (0..256usize)
                    .map(|b| bench_digest(0x7000_0000 + (q as u64) * 512 + b as u64))
                    .collect()
            })
            .collect();
        let prompt_ids = vec![1u32; 256 * page_tokens];
        let mut crc = 0xcbf2_9ce4_8422_2325u64;
        let t0 = Instant::now();
        for q in &queries {
            let res = store
                .lookup_hydration(
                    q,
                    256 * page_tokens,
                    Some(&prompt_ids),
                    world_size,
                    &peer_cached,
                    &peer_free,
                    geometry,
                    false,
                )
                .unwrap();
            crc_mix_plan(&mut crc, &res);
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!("AB cold_miss_snap_c2048_l256: {ms:.3} ms crc=0x{crc:016x}");
        assert_eq!(
            crc, 0x79b4_da79_586c_df65,
            "cold_miss_snap_c2048_l256 CRC mismatch"
        );
    }

    // 2. Shared 20-block system prompt + 64-block tenant prefix snapshot lookups (2,048 cps).
    {
        let sys: Vec<BlockDigest> = (0..20u64).map(|b| bench_digest(10_000 + b)).collect();
        let mut store = ParkedCheckpointStore::new(2048);
        for i in 0..2048usize {
            let tenant = i % 16;
            let extra = 4 + (i % 32);
            let mut digests = sys.clone();
            for b in 0..64u64 {
                digests.push(bench_digest(20_000 + (tenant as u64) * 100 + b));
            }
            for b in 0..extra {
                digests.push(bench_digest(500_000 + (i as u64) * 64 + b as u64));
            }
            let tail_len = i % 5;
            let parked_tokens = digests.len() * page_tokens + tail_len;
            let tail_tokens: Vec<u32> = (0..tail_len).map(|t| (300 + (i % 7) + t) as u32).collect();
            let pages: Vec<u32> = (0..digests.len()).map(|p| p as u32).collect();
            store.register(
                i % world_size,
                parked_tokens,
                digests,
                tail_tokens,
                pages,
                Some(i % 64),
            );
        }
        let mut queries: Vec<(Vec<BlockDigest>, usize, Vec<u32>)> = Vec::with_capacity(2000);
        for q in 0..2000usize {
            let target = (q * 13) % 2048;
            let tenant = target % 16;
            let extra = 4 + (target % 32);
            let mut digests = sys.clone();
            for b in 0..64u64 {
                digests.push(bench_digest(20_000 + (tenant as u64) * 100 + b));
            }
            for b in 0..extra {
                digests.push(bench_digest(500_000 + (target as u64) * 64 + b as u64));
            }
            // Half exact-ish hits with +1 continuation block, half diverge midway.
            if q % 2 == 0 {
                digests.push(bench_digest(9_000_000 + q as u64));
            } else {
                let cut = 20 + 64 + (q % extra);
                digests[cut] = bench_digest(8_000_000 + q as u64);
            }
            let pt = digests.len() * page_tokens + 7;
            let mut ids = vec![1u32; pt];
            let base_tail = (digests.len() - 1) * page_tokens;
            for t in 0..5 {
                ids[base_tail + t] = (300 + (target % 7) + t) as u32;
            }
            queries.push((digests, pt, ids));
        }
        let mut crc = 0xcbf2_9ce4_8422_2325u64;
        let t0 = Instant::now();
        for (digests, pt, ids) in &queries {
            let res = store
                .lookup_hydration(
                    digests,
                    *pt,
                    Some(ids),
                    world_size,
                    &peer_cached,
                    &peer_free,
                    geometry,
                    false,
                )
                .unwrap();
            crc_mix_plan(&mut crc, &res);
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!("AB shared_prefix_snap_c2048: {ms:.3} ms crc=0x{crc:016x}");
        assert_eq!(
            crc, 0x0cfd_91f9_e1cf_e297,
            "shared_prefix_snap_c2048 CRC mismatch"
        );
    }

    // 3. Shared 20-block system prompt + 40-block tenant prefix non-snapshot lookups (2,048 cps).
    {
        let sys: Vec<BlockDigest> = (0..20u64).map(|b| bench_digest(30_000 + b)).collect();
        let mut store = ParkedCheckpointStore::new(2048);
        for i in 0..2048usize {
            let tenant = i % 16;
            let extra = 8 + (i % 24);
            let mut digests = sys.clone();
            for b in 0..40u64 {
                digests.push(bench_digest(40_000 + (tenant as u64) * 100 + b));
            }
            for b in 0..extra {
                digests.push(bench_digest(700_000 + (i as u64) * 64 + b as u64));
            }
            let parked_tokens = digests.len() * page_tokens;
            let pages: Vec<u32> = (0..digests.len()).map(|p| p as u32).collect();
            store.register(
                i % world_size,
                parked_tokens,
                digests,
                Vec::new(),
                pages,
                None,
            );
        }
        let mut queries: Vec<(Vec<BlockDigest>, usize)> = Vec::with_capacity(2000);
        for q in 0..2000usize {
            let target = (q * 17) % 2048;
            let tenant = target % 16;
            let extra = 8 + (target % 24);
            let mut digests = sys.clone();
            for b in 0..40u64 {
                digests.push(bench_digest(40_000 + (tenant as u64) * 100 + b));
            }
            let match_tail = (q % extra).min(extra);
            for b in 0..match_tail {
                digests.push(bench_digest(700_000 + (target as u64) * 64 + b as u64));
            }
            digests.push(bench_digest(9_500_000 + q as u64));
            let pt = digests.len() * page_tokens + 3;
            queries.push((digests, pt));
        }
        let mut crc = 0xcbf2_9ce4_8422_2325u64;
        let t0 = Instant::now();
        for (digests, pt) in &queries {
            let res = store
                .lookup_hydration(
                    digests,
                    *pt,
                    None,
                    world_size,
                    &peer_cached,
                    &peer_free,
                    geometry,
                    false,
                )
                .unwrap();
            crc_mix_plan(&mut crc, &res);
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!("AB shared_prefix_nosnap_c2048: {ms:.3} ms crc=0x{crc:016x}");
        assert_eq!(
            crc, 0xaa37_e772_6546_3e75,
            "shared_prefix_nosnap_c2048 CRC mismatch"
        );
    }

    // 4. Churn: register + FIFO eviction + lookup across 512 capacity (3,000 steps).
    {
        let sys: Vec<BlockDigest> = (0..16u64).map(|b| bench_digest(60_000 + b)).collect();
        let mut store = ParkedCheckpointStore::new(512);
        let mut crc = 0xcbf2_9ce4_8422_2325u64;
        let t0 = Instant::now();
        for step in 0..3000usize {
            let branch = step % 32;
            let mut digests = sys.clone();
            digests.push(bench_digest(70_000 + branch as u64));
            for k in 0..15 {
                digests.push(bench_digest(800_000 + (step as u64) * 32 + k as u64));
            }
            let has_snap = step % 2 == 0;
            let parked_tokens = digests.len() * page_tokens;
            let pages: Vec<u32> = (0..digests.len()).map(|p| p as u32).collect();
            let id = store.register(
                step % world_size,
                parked_tokens,
                digests.clone(),
                Vec::new(),
                pages,
                has_snap.then_some(step % 32),
            );
            crc ^= id;
            crc = crc.wrapping_mul(0x0000_0100_0000_01b3);
            if step >= 64 && step % 3 == 0 {
                let mut q = sys.clone();
                q.push(bench_digest(70_000 + ((step - 16) % 32) as u64));
                q.push(bench_digest(9_900_000 + step as u64));
                let res = store
                    .lookup_hydration(
                        &q,
                        q.len() * page_tokens + 4,
                        None,
                        world_size,
                        &peer_cached,
                        &peer_free,
                        geometry,
                        false,
                    )
                    .unwrap();
                crc_mix_plan(&mut crc, &res);
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!("AB churn_register_evict_c512: {ms:.3} ms crc=0x{crc:016x}");
        assert_eq!(
            crc, 0x54d0_e0b4_aa2b_2797,
            "churn_register_evict_c512 CRC mismatch"
        );
    }
}

fn oracle_wide_peer_candidate(
    records: &[ParkedCheckpointRecord],
    dst_rank: usize,
    prompt_blocks: &[BlockDigest],
    prompt_tokens: usize,
    prompt_token_ids: Option<&[u32]>,
    page_tokens: usize,
    local_hit_tokens: usize,
    min_gain_tokens: usize,
    dst_cached_blocks: &BTreeSet<BlockDigest>,
    allow_exact_resume: bool,
) -> Option<WidePeerCandidate> {
    let max_snap_tokens = if allow_exact_resume {
        prompt_tokens
    } else {
        prompt_tokens.saturating_sub(1)
    };
    let min_required = local_hit_tokens.saturating_add(min_gain_tokens).max(1);
    if max_snap_tokens < min_required {
        return None;
    }
    let mut best: Option<WidePeerCandidate> = None;
    for record in records {
        let cp = &record.checkpoint;
        let Some(snapshot_row) = record.snapshot_row else {
            continue;
        };
        if !cp.has_snapshot_row || cp.owner_rank == dst_rank {
            continue;
        }
        if cp.parked_tokens < min_required || cp.parked_tokens > max_snap_tokens {
            continue;
        }
        let expected_blocks = cp.parked_tokens / page_tokens;
        if prompt_blocks.len() < expected_blocks
            || prompt_blocks[..expected_blocks] != cp.block_digests[..expected_blocks]
        {
            continue;
        }
        let expected_tail = cp.parked_tokens % page_tokens;
        if expected_tail > 0 {
            let Some(ids) = prompt_token_ids else {
                continue;
            };
            let tail_start = expected_blocks * page_tokens;
            if ids.len() < cp.parked_tokens
                || ids[tail_start..cp.parked_tokens] != cp.tail_tokens[..]
            {
                continue;
            }
        }
        let missing_whole = cp
            .block_digests
            .iter()
            .filter(|d| !dst_cached_blocks.contains(*d))
            .count();
        let missing_pages =
            missing_whole.saturating_add(usize::from(cp.page_ids.len() > expected_blocks));
        let cand = WidePeerCandidate {
            record: record.clone(),
            snapshot_row,
            hit_blocks: expected_blocks,
            hit_tokens: cp.parked_tokens,
            missing_pages,
        };
        let beats = match &best {
            None => true,
            Some(cur) => {
                cand.hit_tokens > cur.hit_tokens
                    || (cand.hit_tokens == cur.hit_tokens
                        && (cand.missing_pages < cur.missing_pages
                            || (cand.missing_pages == cur.missing_pages
                                && cand.record.checkpoint.checkpoint_id
                                    < cur.record.checkpoint.checkpoint_id)))
            }
        };
        if beats {
            best = Some(cand);
        }
    }
    best
}

#[test]
fn wide_peer_candidate_lookup_matches_bruteforce_oracle_under_random_churn() {
    let mut rng = 0x5eed_cafe_1234_5678u64;
    let next_u64 = |state: &mut u64| {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    };

    let world_size = 4usize;
    let page_tokens = 16usize;
    let pool: Vec<BlockDigest> = (0..12u64)
        .map(|i| {
            let mut d = [0u8; 16];
            d[0..8].copy_from_slice(&i.to_le_bytes());
            d
        })
        .collect();

    let mut store = ParkedCheckpointStore::new(48);
    for step in 0..220usize {
        let owner = (next_u64(&mut rng) as usize) % world_size;
        let has_snap = (next_u64(&mut rng) % 4) != 0;
        let blocks_len = (next_u64(&mut rng) as usize) % 6;
        let tail_len = if has_snap {
            (next_u64(&mut rng) as usize) % page_tokens
        } else {
            0
        };
        let parked_tokens = blocks_len * page_tokens + tail_len;
        if parked_tokens == 0 {
            continue;
        }
        let digests: Vec<BlockDigest> = (0..blocks_len)
            .map(|depth| {
                // Bias early blocks to share prefixes across ranks.
                let idx = if depth == 0 {
                    (next_u64(&mut rng) as usize) % 3
                } else {
                    (next_u64(&mut rng) as usize) % 5
                };
                pool[idx]
            })
            .collect();
        let tail_tokens: Vec<u32> = (0..tail_len)
            .map(|j| ((next_u64(&mut rng) as u32) % 3) + (j as u32) * 10)
            .collect();
        let include_tail_page = tail_len > 0 && has_snap && (next_u64(&mut rng) % 2 == 0);
        let page_count = blocks_len + usize::from(include_tail_page);
        let pages: Vec<u32> = (0..page_count)
            .map(|p| ((step * 8 + p) % 256) as u32)
            .collect();
        store.register(
            owner,
            parked_tokens,
            digests,
            tail_tokens,
            pages,
            has_snap.then_some(step % 32),
        );
        store.assert_trie_invariants();

        // Periodically prune a random rank's subset.
        if step % 23 == 0 {
            let prune_rank = (next_u64(&mut rng) as usize) % world_size;
            let keep: HashSet<u64> = store
                .snapshot_fifo_records()
                .into_iter()
                .filter(|r| {
                    r.checkpoint.owner_rank == prune_rank && (r.checkpoint.checkpoint_id % 2 == 0)
                })
                .map(|r| r.checkpoint.checkpoint_id)
                .collect();
            store.retain_rank_ids(prune_rank, &keep);
            store.assert_trie_invariants();
        }

        // Run 4 randomized differential queries against exhaustive oracle.
        let snapshot = store.snapshot_fifo_records();
        for _ in 0..4 {
            let dst_rank = (next_u64(&mut rng) as usize) % world_size;
            let q_blocks_len = ((next_u64(&mut rng) as usize) % 6) + 1;
            let q_blocks: Vec<BlockDigest> = (0..q_blocks_len)
                .map(|depth| {
                    let idx = if depth == 0 {
                        (next_u64(&mut rng) as usize) % 3
                    } else {
                        (next_u64(&mut rng) as usize) % 5
                    };
                    pool[idx]
                })
                .collect();
            let q_tail = (next_u64(&mut rng) as usize) % page_tokens;
            let q_tokens = q_blocks_len * page_tokens + q_tail;
            let q_ids: Vec<u32> = (0..q_tokens)
                .map(|pos| {
                    let in_page = pos % page_tokens;
                    ((next_u64(&mut rng) as u32) % 3) + (in_page as u32) * 10
                })
                .collect();
            let provide_ids = (next_u64(&mut rng) % 5) != 0;
            let local_hit = (next_u64(&mut rng) as usize) % (q_tokens + 1);
            let min_gain = match next_u64(&mut rng) % 4 {
                0 => 1,
                1 => 8,
                2 => page_tokens,
                _ => page_tokens * 2,
            };
            let allow_exact = (next_u64(&mut rng) % 2) == 0;
            let mut dst_cached = BTreeSet::new();
            for d in &pool {
                if (next_u64(&mut rng) % 3) == 0 {
                    dst_cached.insert(*d);
                }
            }

            let actual = store
                .lookup_wide_peer_candidate(
                    dst_rank,
                    &q_blocks,
                    q_tokens,
                    provide_ids.then_some(q_ids.as_slice()),
                    world_size,
                    page_tokens,
                    local_hit,
                    min_gain,
                    &dst_cached,
                    allow_exact,
                )
                .unwrap();
            let expected = oracle_wide_peer_candidate(
                &snapshot,
                dst_rank,
                &q_blocks,
                q_tokens,
                provide_ids.then_some(q_ids.as_slice()),
                page_tokens,
                local_hit,
                min_gain,
                &dst_cached,
                allow_exact,
            );
            assert_eq!(actual, expected, "wide peer oracle mismatch at step {step}");
        }
    }
}

#[test]
fn retire_shared_rows_and_refill_rank_without_losing_other_owners() {
    use EvictionRetireOutcome::{NotRegistered, PinnedByPeer, Retired};

    let mut store = ParkedCheckpointStore::new(32);
    let peer = store.register(1, 128, vec![[1; 16]], vec![], vec![20], Some(7));
    assert!(store.pin_checkpoint(peer).is_some());
    for _ in 0..8 {
        let mut ids = Vec::new();
        for k in 0..16u8 {
            ids.push(store.register(
                0,
                128,
                vec![[k; 16]],
                vec![],
                vec![u32::from(k)],
                Some(7 + usize::from(k % 2)),
            ));
        }
        assert!(store.pin_checkpoint(ids[4]).is_some());
        assert_eq!(store.try_retire_for_eviction(0, 7), PinnedByPeer);
        assert!(store.unpin_checkpoint(ids[4]));
        assert_eq!(store.try_retire_for_eviction(0, 7), Retired(8));
        assert_eq!(store.try_retire_for_eviction(0, 7), NotRegistered);
        for (k, id) in ids.into_iter().enumerate() {
            if k % 2 == 0 {
                assert!(store.pin_checkpoint(id).is_none());
            } else {
                assert!(store.pin_checkpoint(id).is_some());
                assert!(store.unpin_checkpoint(id));
            }
        }
        assert_eq!(store.try_retire_all_for_rank(0), Retired(8));
        assert_eq!(store.try_retire_for_eviction(0, 8), NotRegistered);
        assert_eq!(store.try_retire_for_eviction(1, 7), PinnedByPeer);
        assert_eq!(store.len(), 1);
        store.assert_trie_invariants();
    }
    assert!(store.unpin_checkpoint(peer));
    assert_eq!(store.try_retire_all_for_rank(1), Retired(1));
}

#[test]
fn peer_pin_protects_checkpoint_against_fifo_eviction_and_tracks_retired_readers() {
    let mut store = ParkedCheckpointStore::new(2);
    let mk_digest = |v: u8| [v; 16];

    let id1 = store.register(0, 128, vec![mk_digest(1)], Vec::new(), vec![10], Some(1));
    let id2 = store.register(1, 128, vec![mk_digest(2)], Vec::new(), vec![11], Some(2));
    assert_eq!(store.len(), 2);

    // Pin id1 twice (two concurrent peer readers).
    let rec1 = store.pin_checkpoint(id1).expect("id1 live");
    assert_eq!(rec1.checkpoint.checkpoint_id, id1);
    assert!(store.pin_checkpoint(id1).is_some());
    assert!(store.is_checkpoint_pinned(id1));
    assert_eq!(store.pinned_count(), 1);
    assert_eq!(
        store.pinned_checkpoint_ids_for_rank(0),
        HashSet::from([id1])
    );
    assert!(store.pinned_checkpoint_ids_for_rank(1).is_empty());

    // Inserting id3 at capacity=2 must skip pinned id1 and evict unpinned id2 instead!
    let id3 = store.register(2, 128, vec![mk_digest(3)], Vec::new(), vec![12], Some(3));
    store.assert_trie_invariants();
    let live_ids: HashSet<u64> = store
        .snapshot_fifo_records()
        .into_iter()
        .map(|r| r.checkpoint.checkpoint_id)
        .collect();
    assert_eq!(live_ids, HashSet::from([id1, id3]));

    // Pin id3 too; when ALL entries are pinned, inserting id4 preserves both pinned entries.
    assert!(store.pin_checkpoint(id3).is_some());
    let id4 = store.register(3, 128, vec![mk_digest(4)], Vec::new(), vec![13], Some(4));
    store.assert_trie_invariants();
    assert!(store.is_checkpoint_pinned(id1));
    assert!(store.is_checkpoint_pinned(id3));
    assert_eq!(store.len(), 3);

    // Retiring rank 0's live set moves pinned id1 into `pinned_retired` until both readers unpin.
    store.retain_rank_ids(0, &HashSet::new());
    store.assert_trie_invariants();
    assert!(store.is_checkpoint_pinned(id1));
    assert_eq!(
        store.pinned_checkpoint_ids_for_rank(0),
        HashSet::from([id1])
    );
    assert!(store.unpin_checkpoint(id1));
    assert!(store.is_checkpoint_pinned(id1)); // second reader still active
    assert!(store.unpin_checkpoint(id1));
    assert!(!store.is_checkpoint_pinned(id1));
    assert!(store.pinned_checkpoint_ids_for_rank(0).is_empty());
    assert!(!store.unpin_checkpoint(id1)); // idempotent false once drained

    assert!(store.unpin_checkpoint(id3));
    assert_eq!(store.pinned_count(), 0);
    // Verify unpinned id3 is now eligible for normal FIFO eviction.
    let _id5 = store.register(1, 128, vec![mk_digest(5)], Vec::new(), vec![14], Some(5));
    let _ = id2;
    let _ = id4;
    store.assert_trie_invariants();
}

#[test]
fn snapshot_maxima_follow_duplicate_lengths_pins_and_unbacked_replacement() {
    let mut store = ParkedCheckpointStore::new(16);
    let register = |s: &mut ParkedCheckpointStore, rank, tag, blocks, row| {
        s.register(
            rank,
            blocks * 16,
            vec![synth_digest(tag); blocks],
            vec![],
            vec![1; blocks],
            Some(row),
        )
    };
    register(&mut store, 0, 1, 2, 10);
    register(&mut store, 0, 2, 4, 11);
    let pinned = register(&mut store, 0, 3, 4, 12);
    register(&mut store, 7, 4, 3, 13);
    assert_eq!(store.max_snapshot_tokens_for_ranks_at_least(1), 48);
    assert!(store.pin_checkpoint(pinned).is_some());
    assert_eq!(
        store.try_retire_for_eviction(0, 11),
        EvictionRetireOutcome::Retired(1)
    );
    assert_eq!(
        store.try_retire_for_eviction(0, 12),
        EvictionRetireOutcome::PinnedByPeer
    );
    assert_eq!(store.max_snapshot_tokens_for_rank(0), 64);

    // Dedup moves the pinned record to retired storage; its replacement
    // has no source, so neither may count toward peer lookup bounds.
    store.register_with_source(
        0,
        64,
        vec![synth_digest(3); 4],
        vec![],
        vec![1; 4],
        Some(12),
        None,
    );
    assert_eq!(store.max_snapshot_tokens_for_rank(0), 32);
    assert!(store.unpin_checkpoint(pinned));
    assert_eq!(store.max_snapshot_tokens_for_ranks_at_least(0), 48);
    store.retain_rank_ids(7, &HashSet::new());
    assert_eq!(store.max_snapshot_tokens_for_ranks_at_least(1), 0);
    assert_eq!(store.max_snapshot_tokens_for_ranks_at_least(0), 32);
}

#[test]
fn try_retire_for_eviction_blocks_while_pinned_including_across_retired_readers() {
    let mut store = ParkedCheckpointStore::new(16);
    let mk_digest = |v: u8| [v; 16];

    // Unregistered slot returns NotRegistered.
    assert_eq!(
        store.try_retire_for_eviction(0, 42),
        EvictionRetireOutcome::NotRegistered
    );
    assert!(!store.is_rank_slot_pinned(0, 42));

    // Two distinct checkpoints on rank 0 referencing snapshot_row 7.
    let id_a = store.register(0, 128, vec![mk_digest(1)], Vec::new(), vec![10], Some(7));
    let id_b = store.register(
        0,
        256,
        vec![mk_digest(1), mk_digest(2)],
        Vec::new(),
        vec![10, 11],
        Some(7),
    );
    let id_other = store.register(1, 128, vec![mk_digest(3)], Vec::new(), vec![20], Some(7));

    // Pin id_a -> blocks eviction on (0, 7) ONLY, not on (1, 7).
    assert!(store.pin_checkpoint(id_a).is_some());
    assert!(store.is_rank_slot_pinned(0, 7));
    assert!(!store.is_rank_slot_pinned(1, 7));
    assert_eq!(
        store.try_retire_for_eviction(0, 7),
        EvictionRetireOutcome::PinnedByPeer
    );
    assert_eq!(
        store.try_retire_for_eviction(1, 7),
        EvictionRetireOutcome::Retired(1)
    );
    assert_eq!(store.len(), 2);

    // Even after retain_rank_ids moves pinned id_a into `pinned_retired`,
    // (0, 7) MUST stay blocked until the last reader calls unpin_checkpoint!
    store.retain_rank_ids(0, &HashSet::from([id_b]));
    assert!(store.is_rank_slot_pinned(0, 7));
    assert_eq!(
        store.try_retire_for_eviction(0, 7),
        EvictionRetireOutcome::PinnedByPeer
    );

    // Releasing the pin unblocks eviction and retires remaining live id_b cleanly.
    assert!(store.unpin_checkpoint(id_a));
    assert!(!store.is_rank_slot_pinned(0, 7));
    assert_eq!(
        store.try_retire_for_eviction(0, 7),
        EvictionRetireOutcome::Retired(1)
    );
    assert_eq!(
        store.try_retire_for_eviction(0, 7),
        EvictionRetireOutcome::NotRegistered
    );
    assert_eq!(store.len(), 0);
    let _ = id_other;
    store.assert_trie_invariants();
}

#[test]
fn pinned_snapshot_rows_snapshot_filters_rank_sorts_and_survives_retire() {
    let mut store = ParkedCheckpointStore::new(16);
    let mk_digest = |v: u8| [v; 16];
    let id_hi = store.register(0, 128, vec![mk_digest(1)], Vec::new(), vec![10], Some(9));
    let id_lo = store.register(0, 128, vec![mk_digest(2)], Vec::new(), vec![11], Some(3));
    // A second checkpoint on the same rank/snapshot row: the snapshot must
    // keep the row visible until BOTH pin holders unpin.
    let id_lo_dup = store.register(0, 128, vec![mk_digest(4)], Vec::new(), vec![13], Some(3));
    let id_other = store.register(1, 128, vec![mk_digest(3)], Vec::new(), vec![12], Some(4));
    assert!(store.pinned_snapshot_rows_for_rank(0).is_empty());
    assert!(store.pin_checkpoint(id_hi).is_some());
    assert!(store.pin_checkpoint(id_lo).is_some());
    assert!(store.pin_checkpoint(id_lo_dup).is_some());
    assert!(store.pin_checkpoint(id_other).is_some());
    fn sorted_rows(store: &ParkedCheckpointStore, rank: usize) -> Vec<usize> {
        let mut rows = store.pinned_snapshot_rows_for_rank(rank);
        rows.sort_unstable();
        rows
    }
    assert_eq!(sorted_rows(&store, 0), vec![3, 9]);
    assert_eq!(sorted_rows(&store, 1), vec![4]);
    assert!(store.pinned_snapshot_rows_for_rank(2).is_empty());

    // Retiring live rank-0 checkpoints moves them to `pinned_retired`;
    // the rank's pinned snapshot rows must stay visible to the wave-boundary
    // graph and eviction gates until every reader unpins.
    store.retain_rank_ids(0, &HashSet::new());
    assert_eq!(sorted_rows(&store, 0), vec![3, 9]);
    assert!(store.unpin_checkpoint(id_hi));
    assert_eq!(sorted_rows(&store, 0), vec![3]);
    // Releasing one of two pins on shared row 3 keeps it pinned.
    assert!(store.unpin_checkpoint(id_lo));
    assert_eq!(sorted_rows(&store, 0), vec![3]);
    assert!(store.unpin_checkpoint(id_lo_dup));
    assert!(store.pinned_snapshot_rows_for_rank(0).is_empty());
    assert_eq!(sorted_rows(&store, 1), vec![4]);
    assert!(store.unpin_checkpoint(id_other));
    assert!(store.pinned_snapshot_rows_for_rank(1).is_empty());
    store.assert_trie_invariants();
}

#[test]
fn try_retire_all_for_rank_blocks_on_pinned_snapshotless_readers_until_unpin() {
    let mut store = ParkedCheckpointStore::new(16);
    let mk_digest = |v: u8| [v; 16];

    // A KV-only parked checkpoint has no snapshot row, but its checkpoint id
    // can still be pinned by an in-flight peer hydration reader. Rank-wide
    // retirement must stay blocked until that reader unpins.
    let id = store.register(0, 128, vec![mk_digest(9)], Vec::new(), vec![10], None);
    assert!(id > 0);
    let _rec = store
        .pin_checkpoint(id)
        .expect("snapshotless checkpoint pin");
    assert!(store.is_checkpoint_pinned(id));
    assert!(!store.is_rank_slot_pinned(0, 0));

    assert_eq!(
        store.try_retire_all_for_rank(0),
        EvictionRetireOutcome::PinnedByPeer,
        "in-flight pin on a retired snapshotless checkpoint must block rank retirement"
    );
    assert_eq!(store.len(), 0);
    assert!(store.is_checkpoint_pinned(id));

    // Repeating retirement while the reader is still live must remain blocked.
    assert_eq!(
        store.try_retire_all_for_rank(0),
        EvictionRetireOutcome::PinnedByPeer
    );
    assert!(store.unpin_checkpoint(id));
    assert!(!store.is_checkpoint_pinned(id));
    assert_eq!(
        store.try_retire_all_for_rank(0),
        EvictionRetireOutcome::NotRegistered
    );
    store.assert_trie_invariants();
}

#[test]
fn rank_min_heaps_match_oracle_across_promotions_demotions_compressions_and_non_fifo_removes() {
    let world_size = 8usize;
    let page_tokens = 16usize;
    let geometry = TransferGeometry {
        page_tokens,
        ..TransferGeometry::dsv41_gen4_measured()
    };
    let cap = 320usize;
    let mut store = ParkedCheckpointStore::new(cap);
    let mut oracle = ReferenceStore::new(cap);
    let mut rng = Lcg(0xC0DE_5EED_CAFE_BABEu64);
    let peer_cached: Vec<BTreeSet<BlockDigest>> =
        (0..world_size).map(|_| BTreeSet::new()).collect();
    let peer_free = vec![64usize; world_size];

    // Shared fork preambles + 2-level sub-branches with >64 fanout to trigger
    // `rank_min_heaps` promotions (>= 64), 1-child compressions, non-FIFO
    // `retain_rank_ids` removals, dedup replacements, and demotions (<= 32).
    let shared_a = bench_digest(10_001);
    let shared_b = bench_digest(10_002);
    let mut rank_live_ids: Vec<Vec<u64>> = vec![Vec::new(); world_size];

    // Seed 80 distinct non-snapshot branches under `shared_a` so `rank_min_heaps`
    // promotes past `TRIE_HEAP_CHILDREN_MIN` (64) immediately before randomized churn.
    for i in 0..80usize {
        let rank = i % world_size;
        let blocks = vec![shared_a, bench_digest(30_000 + i as u64)];
        let pt = blocks.len() * page_tokens;
        let pages = vec![0u32, 1u32];
        let id_f = store.register(rank, pt, blocks.clone(), Vec::new(), pages.clone(), None);
        let id_r = oracle.register(rank, pt, blocks, Vec::new(), pages, None);
        assert_eq!(id_f, id_r);
        rank_live_ids[rank].push(id_f);
    }
    store.assert_trie_invariants();
    assert!(
        store.trie.nodes.iter().any(|n| n.rank_min_heaps.is_some()),
        "80-child shared fork must activate rank_min_heaps"
    );
    let mut saw_active_heap_during_churn = false;

    for step in 0..1_500usize {
        let op = rng.range(10);
        if op < 7 {
            // Register non-snapshot (75%) or snapshot (25%) across high-fanout root,
            // shared fork `shared_a` (up to 128 children), or 2-level branch.
            let rank = rng.range(world_size);
            let is_snap = rng.range(4) == 0;
            let shape = rng.range(5);
            let blocks = match shape {
                0 => vec![bench_digest(20_000 + rng.range(128) as u64)],
                1 | 2 => vec![shared_a, bench_digest(30_000 + rng.range(128) as u64)],
                3 => vec![
                    shared_a,
                    bench_digest(40_000 + rng.range(4) as u64),
                    bench_digest(50_000 + rng.range(24) as u64),
                ],
                _ => vec![
                    shared_a,
                    shared_b,
                    bench_digest(60_000 + rng.range(16) as u64),
                ],
            };
            let parked_tokens = blocks.len() * page_tokens;
            let page_ids: Vec<u32> = (0..blocks.len() as u32).collect();
            let snap_row = is_snap.then(|| rng.range(32));
            let id_fast = store.register(
                rank,
                parked_tokens,
                blocks.clone(),
                Vec::new(),
                page_ids.clone(),
                snap_row,
            );
            let id_ref =
                oracle.register(rank, parked_tokens, blocks, Vec::new(), page_ids, snap_row);
            assert_eq!(id_fast, id_ref);
            rank_live_ids[rank].push(id_fast);
        } else if op < 9 {
            // Non-FIFO mid-tree removal via `retain_rank_ids` (drops random half of one rank).
            let rank = rng.range(world_size);
            let mut keep = HashSet::new();
            for &id in &rank_live_ids[rank] {
                if rng.range(2) == 0 {
                    keep.insert(id);
                }
            }
            rank_live_ids[rank].retain(|id| keep.contains(id));
            store.retain_rank_ids(rank, &keep);
            oracle.retain_rank_ids(rank, &keep);
        } else {
            // Verify exact hydration lookup parity across all shapes.
            for query in [
                vec![shared_a, bench_digest(30_000 + rng.range(40) as u64)],
                vec![shared_a, bench_digest(40_000 + rng.range(4) as u64)],
                vec![shared_a, shared_b],
                vec![bench_digest(20_000 + rng.range(40) as u64)],
            ] {
                let pt = query.len() * page_tokens + 1;
                let fast = store
                    .lookup_hydration(
                        &query,
                        pt,
                        None,
                        world_size,
                        &peer_cached,
                        &peer_free,
                        geometry,
                        false,
                    )
                    .unwrap();
                let expected = oracle
                    .lookup_hydration(
                        &query,
                        pt,
                        None,
                        world_size,
                        &peer_cached,
                        &peer_free,
                        geometry,
                        false,
                    )
                    .unwrap();
                assert_eq!(fast, expected, "step {step} lookup mismatch");
            }
        }
        if step % 16 == 0 {
            if store.trie.nodes.iter().any(|n| n.rank_min_heaps.is_some()) {
                saw_active_heap_during_churn = true;
            }
            store.assert_trie_invariants();
        }
    }
    assert!(
        saw_active_heap_during_churn,
        "fuzz test must sustain active rank_min_heaps during randomized churn"
    );
    store.assert_trie_invariants();
    // Drain every rank to verify clean heap demotion back to 0 active heaps.
    for r in 0..world_size {
        store.retain_rank_ids(r, &HashSet::new());
        oracle.retain_rank_ids(r, &HashSet::new());
        store.assert_trie_invariants();
    }
    assert!(store.trie.nodes.iter().all(|n| n.rank_min_heaps.is_none()));

    // Also verify `lookup_wide_peer_candidate` with hoisted `missing_whole` across
    // 8 peers sharing an identical 16-block prefix matches exact manual tie-breaking.
    let mut wide = ParkedCheckpointStore::new(64);
    let shared_16: Vec<BlockDigest> = (0..16u64).map(|k| bench_digest(90_000 + k)).collect();
    let dst_cached: BTreeSet<BlockDigest> = shared_16[..6].iter().copied().collect();
    for r in 0..8usize {
        let pages: Vec<u32> = (0..16u32).collect();
        let _ = wide.register(
            r,
            16 * page_tokens,
            shared_16.clone(),
            Vec::new(),
            pages,
            Some(r),
        );
    }
    // Rank 3 adds a 17-page (partial tail) variant at the exact same 16 whole blocks.
    let mut pages17: Vec<u32> = (0..17u32).collect();
    let id_tail = wide.register(
        3,
        16 * page_tokens + 5,
        shared_16.clone(),
        vec![7, 8, 9, 10, 11],
        pages17.split_off(0),
        Some(99),
    );
    let mut prompt_ids = vec![1u32; 16 * page_tokens + 5];
    prompt_ids[16 * page_tokens..].copy_from_slice(&[7, 8, 9, 10, 11]);
    let cand_tail = wide
        .lookup_wide_peer_candidate(
            0,
            &shared_16,
            16 * page_tokens + 5,
            Some(&prompt_ids),
            8,
            page_tokens,
            0,
            1,
            &dst_cached,
            true,
        )
        .unwrap()
        .expect("peer with longer tail must win");
    assert_eq!(cand_tail.record.checkpoint.checkpoint_id, id_tail);
    assert_eq!(cand_tail.missing_pages, 10 + 1);

    // Without matching tail, lowest non-dst peer (rank 1, id=2) must win with missing_pages=10.
    let cand_whole = wide
        .lookup_wide_peer_candidate(
            0,
            &shared_16,
            16 * page_tokens + 1,
            None,
            8,
            page_tokens,
            0,
            1,
            &dst_cached,
            false,
        )
        .unwrap()
        .expect("peer whole-block match");
    assert_eq!(cand_whole.record.checkpoint.owner_rank, 1);
    assert_eq!(cand_whole.missing_pages, 10);
}

#[test]
#[ignore = "PR4 off-card CPU benchmark: high-fanout no-snap FIFO churn & hoisted wide peer lookup"]
fn bench_checkpoint_index_high_fanout_nosnap_fifo_and_wide_peer_ab() {
    use std::time::Instant;

    let world_size = 8usize;
    let page_tokens = 128usize;

    // 1. High-fanout root non-snapshot FIFO eviction churn at capacity 4,096.
    {
        const CAP: usize = 4_096;
        const CHURN: usize = 4_096;
        let mut store = ParkedCheckpointStore::new(CAP);
        for i in 0..CAP {
            let _ = store.register(
                i % world_size,
                2 * page_tokens,
                vec![
                    bench_digest(1_000_000 + i as u64),
                    bench_digest(2_000_000 + i as u64),
                ],
                Vec::new(),
                vec![0, 1],
                None,
            );
        }
        let t0 = Instant::now();
        for i in 0..CHURN {
            let k = (CAP + i) as u64;
            let _ = store.register(
                i % world_size,
                2 * page_tokens,
                vec![bench_digest(1_000_000 + k), bench_digest(2_000_000 + k)],
                Vec::new(),
                vec![0, 1],
                None,
            );
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / CHURN as f64;
        eprintln!("PR4_BENCH nosnap_root_fanout_c4096_fifo_churn us_per_evict={us:.3}");
    }

    // 2. High-fanout shared-preamble non-snapshot FIFO eviction churn at capacity 4,096.
    {
        const CAP: usize = 4_096;
        const CHURN: usize = 4_096;
        let preamble: Vec<BlockDigest> = (0..16u64).map(|k| bench_digest(500 + k)).collect();
        let mut store = ParkedCheckpointStore::new(CAP);
        for i in 0..CAP {
            let mut d = preamble.clone();
            d.push(bench_digest(5_000_000 + i as u64));
            let _ = store.register(
                i % world_size,
                d.len() * page_tokens,
                d,
                Vec::new(),
                (0..17u32).collect(),
                None,
            );
        }
        let t0 = Instant::now();
        for i in 0..CHURN {
            let mut d = preamble.clone();
            d.push(bench_digest(5_000_000 + (CAP + i) as u64));
            let _ = store.register(
                i % world_size,
                d.len() * page_tokens,
                d,
                Vec::new(),
                (0..17u32).collect(),
                None,
            );
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / CHURN as f64;
        eprintln!("PR4_BENCH nosnap_shared_preamble_c4096_fifo_churn us_per_evict={us:.3}");
    }

    // 3. `lookup_wide_peer_candidate` with 16 peer snapshots at the same 512-block node.
    {
        const BLOCKS: usize = 512;
        const QUERIES: usize = 2_000;
        let shared: Vec<BlockDigest> = (0..BLOCKS as u64)
            .map(|k| bench_digest(80_000 + k))
            .collect();
        let dst_cached: BTreeSet<BlockDigest> = (0..1_024u64)
            .map(|k| bench_digest(80_000 + k * 2))
            .collect();
        let mut store = ParkedCheckpointStore::new(64);
        for slot in 0..16usize {
            let rank = (slot % 7) + 1;
            let _ = store.register(
                rank,
                BLOCKS * page_tokens,
                shared.clone(),
                Vec::new(),
                (0..BLOCKS as u32).collect(),
                Some(slot),
            );
        }
        let t0 = Instant::now();
        let mut sum_missing = 0usize;
        for _ in 0..QUERIES {
            let cand = store
                .lookup_wide_peer_candidate(
                    0,
                    &shared,
                    BLOCKS * page_tokens + 1,
                    None,
                    8,
                    page_tokens,
                    0,
                    1,
                    &dst_cached,
                    false,
                )
                .unwrap()
                .unwrap();
            sum_missing += cand.missing_pages;
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / QUERIES as f64;
        eprintln!(
            "PR4_BENCH wide_peer_hoisted_missing_16peers_512blocks us_per_lookup={us:.3} sum_missing={sum_missing}"
        );
    }
}

#[test]
fn longest_peer_prefix_reports_deepest_sibling_including_non_snapshot_and_sub_page() {
    let page_tokens = 16usize;
    let blocks: Vec<BlockDigest> = (0..6u64).map(|k| bench_digest(91_000 + k)).collect();
    let prompt_ids: Vec<u32> = (0..104u32).collect();
    let mut store = ParkedCheckpointStore::new(32);

    // Rank 0 holds the longest prefix (6 blocks = 96 tok), but queries from
    // Rank 0 must ignore self-owned entries.
    let _ = store.register(
        0,
        6 * page_tokens,
        blocks[..6].to_vec(),
        Vec::new(),
        (0..6u32).collect(),
        Some(1),
    );
    // Rank 3 holds 3 blocks with a snapshot row (48 tok).
    let _ = store.register(
        3,
        3 * page_tokens,
        blocks[..3].to_vec(),
        Vec::new(),
        (10..13u32).collect(),
        Some(2),
    );
    // Rank 2 holds 4 blocks WITHOUT a snapshot row (64 tok) — still visible
    // to observability queries so cross-rank misses attribute truthfully.
    let _ = store.register(
        2,
        4 * page_tokens,
        blocks[..4].to_vec(),
        Vec::new(),
        (20..24u32).collect(),
        None,
    );
    // Rank 1 holds 4 blocks + 5 tail tokens = 69 tok with a snapshot row.
    let _ = store.register(
        1,
        4 * page_tokens + 5,
        blocks[..4].to_vec(),
        prompt_ids[64..69].to_vec(),
        (30..35u32).collect(),
        Some(3),
    );

    // With matching tail tokens, Rank 1's 69-token checkpoint wins for Rank 0.
    assert_eq!(
        store.longest_peer_prefix(
            0,
            &blocks,
            prompt_ids.len(),
            Some(&prompt_ids),
            page_tokens,
            true,
        ),
        Some((69, 1))
    );
    // With diverging tail tokens, Rank 1's sub-page checkpoint is rejected
    // and Rank 2's 64-token non-snapshot checkpoint wins.
    let mut diverged_ids = prompt_ids.clone();
    diverged_ids[66] = 999_999;
    assert_eq!(
        store.longest_peer_prefix(
            0,
            &blocks,
            diverged_ids.len(),
            Some(&diverged_ids),
            page_tokens,
            true,
        ),
        Some((64, 2))
    );
    // Query from Rank 1 sees Rank 0's 96-token checkpoint.
    assert_eq!(
        store.longest_peer_prefix(
            1,
            &blocks,
            prompt_ids.len(),
            Some(&prompt_ids),
            page_tokens,
            true,
        ),
        Some((96, 0))
    );
    // With `allow_exact_resume == false`, an exact-length 64-token prompt
    // cannot match 64-token checkpoints and falls back to Rank 3's 48 tokens.
    assert_eq!(
        store.longest_peer_prefix(
            0,
            &blocks[..4],
            64,
            Some(&prompt_ids[..64]),
            page_tokens,
            false,
        ),
        Some((48, 3))
    );
    // Cold prompt with unknown block 0 returns None.
    let cold = vec![bench_digest(999_999)];
    assert_eq!(
        store.longest_peer_prefix(0, &cold, 16, Some(&prompt_ids[..16]), page_tokens, true),
        None
    );
}

#[test]
fn retire_refused_checkpoint_quarantines_republish_preserves_pins_and_clears_on_slot_reuse() {
    let page_tokens = 16usize;
    let blocks_a: Vec<BlockDigest> = (0..4u64).map(|k| bench_digest(92_000 + k)).collect();
    let blocks_b: Vec<BlockDigest> = (0..4u64).map(|k| bench_digest(93_000 + k)).collect();
    let prompt_a: Vec<u32> = (0..80u32).collect();
    let prompt_b: Vec<u32> = (1000..1080u32).collect();
    let mut store = ParkedCheckpointStore::new(32);

    let cid_a = store.register(
        0,
        4 * page_tokens,
        blocks_a.clone(),
        Vec::new(),
        vec![0, 1, 2, 3],
        Some(7),
    );
    assert!(cid_a > 0);
    assert_eq!(store.len(), 1);

    // Concurrent peer DMA holds a pin on `cid_a` when another rank's
    // `restore1` refuses it.
    assert!(store.pin_checkpoint(cid_a).is_some());
    assert_eq!(store.retire_refused_checkpoint(cid_a), Some((0, Some(7))));
    assert_eq!(
        store.len(),
        0,
        "retired refused checkpoint must disappear immediately from live lookup"
    );
    assert!(
        store.is_checkpoint_pinned(cid_a),
        "in-flight peer DMA pin must move to pinned_retired without blocking"
    );
    assert!(
        store
            .lookup_wide_peer_candidate(
                1,
                &blocks_a,
                prompt_a.len(),
                Some(&prompt_a),
                4,
                page_tokens,
                0,
                page_tokens,
                &BTreeSet::new(),
                false,
            )
            .expect("lookup after retire")
            .is_none(),
        "peer rank must not re-acquire quarantined checkpoint"
    );

    // Owner `ForceRepublishAll` re-advertising the same `(owner=0, row=7,
    // prefix A)` must be suppressed by the quarantine ring.
    let blocked_id = store.register(
        0,
        4 * page_tokens,
        blocks_a.clone(),
        Vec::new(),
        vec![0, 1, 2, 3],
        Some(7),
    );
    assert_eq!(blocked_id, 0);
    assert_eq!(store.len(), 0);

    // Releasing the in-flight peer DMA pin drains `pinned_retired` cleanly.
    assert!(store.unpin_checkpoint(cid_a));
    assert!(!store.is_checkpoint_pinned(cid_a));
    assert_eq!(store.pinned_count(), 0);

    // Idempotent second retire on already-absent id returns None.
    assert_eq!(store.retire_refused_checkpoint(cid_a), None);

    // Once owner rank 0 overwrites snapshot row 7 with a genuinely new
    // prefix B, registration succeeds and clears the old row-7 quarantine.
    let cid_b = store.register(
        0,
        4 * page_tokens,
        blocks_b.clone(),
        Vec::new(),
        vec![4, 5, 6, 7],
        Some(7),
    );
    assert!(cid_b > 0);
    assert_eq!(store.len(), 1);
    let cand_b = store
        .lookup_wide_peer_candidate(
            1,
            &blocks_b,
            prompt_b.len(),
            Some(&prompt_b),
            4,
            page_tokens,
            0,
            page_tokens,
            &BTreeSet::new(),
            false,
        )
        .expect("lookup new prefix")
        .expect("reused snapshot row with fresh prefix must be visible");
    assert_eq!(cand_b.record.checkpoint.checkpoint_id, cid_b);
}

#[test]
fn wide_peer_and_longest_prefix_prune_own_rank_branches_without_edge_memcmp() {
    const PAGE_TOKENS: usize = 16;
    const DEPTH: usize = 4_096;

    let conv_r0: Vec<BlockDigest> = (0..DEPTH as u64)
        .map(|k| bench_digest(700_000 + k))
        .collect();
    let conv_r1: Vec<BlockDigest> = (0..DEPTH as u64)
        .map(|k| bench_digest(800_000 + k))
        .collect();
    let empty_cached = BTreeSet::new();

    // 1. Pure own-rank sticky continuation (live 4-rank geometry) with 80
    //    intermediate checkpoints on rank 0 (past `matched_stack[64]`) plus
    //    an unrelated 4,096-block snapshot on rank 1 so the global gate passes.
    let mut store = ParkedCheckpointStore::new(256);
    for depth in 1..=80usize {
        let pages: Vec<u32> = (0..depth as u32).collect();
        store.register(
            0,
            depth * PAGE_TOKENS,
            conv_r0[..depth].to_vec(),
            Vec::new(),
            pages,
            Some(depth),
        );
    }
    store.register(
        0,
        DEPTH * PAGE_TOKENS,
        conv_r0.clone(),
        Vec::new(),
        (0..DEPTH as u32).collect(),
        Some(1_000),
    );
    store.register(
        1,
        DEPTH * PAGE_TOKENS,
        conv_r1,
        Vec::new(),
        (0..DEPTH as u32).collect(),
        Some(2_000),
    );
    assert_eq!(store.max_snapshot_tokens_for_rank(1), DEPTH * PAGE_TOKENS);
    store.assert_trie_invariants();

    reset_trie_peer_edge_cmps();
    let wide_miss = store
        .lookup_wide_peer_candidate(
            0,
            &conv_r0,
            (DEPTH + 1) * PAGE_TOKENS,
            None,
            4,
            PAGE_TOKENS,
            PAGE_TOKENS,
            PAGE_TOKENS,
            &empty_cached,
            false,
        )
        .expect("wide peer lookup");
    assert!(wide_miss.is_none());
    assert_eq!(
        trie_peer_edge_cmps(),
        0,
        "own-rank branch must be pruned before edge BlockDigest memcmp"
    );

    reset_trie_peer_edge_cmps();
    let longest_miss = store.longest_peer_prefix(
        0,
        &conv_r0,
        (DEPTH + 1) * PAGE_TOKENS,
        None,
        PAGE_TOKENS,
        false,
    );
    assert_eq!(longest_miss, None);
    assert_eq!(
        trie_peer_edge_cmps(),
        0,
        "longest_peer_prefix must prune own-rank branch before edge memcmp"
    );

    // 2. Shared 16-block preamble on rank 1 + 4,096-block own-rank tail on rank 0.
    let shared_r0: Vec<BlockDigest> = (0..DEPTH as u64)
        .map(|k| bench_digest(900_000 + k))
        .collect();
    store.register(
        1,
        16 * PAGE_TOKENS,
        shared_r0[..16].to_vec(),
        Vec::new(),
        (0..16u32).collect(),
        Some(3_000),
    );
    store.register(
        0,
        DEPTH * PAGE_TOKENS,
        shared_r0.clone(),
        Vec::new(),
        (0..DEPTH as u32).collect(),
        Some(3_001),
    );
    store.assert_trie_invariants();

    reset_trie_peer_edge_cmps();
    let high_min = store
        .lookup_wide_peer_candidate(
            0,
            &shared_r0,
            (DEPTH + 1) * PAGE_TOKENS,
            None,
            4,
            PAGE_TOKENS,
            0,
            60_000,
            &empty_cached,
            false,
        )
        .expect("high min_gain lookup");
    assert!(high_min.is_none());
    assert!(
        trie_peer_edge_cmps() <= 15,
        "must prune 4,079-block own-rank tail, got {}",
        trie_peer_edge_cmps()
    );

    reset_trie_peer_edge_cmps();
    let shared_hit = store
        .lookup_wide_peer_candidate(
            0,
            &shared_r0,
            (DEPTH + 1) * PAGE_TOKENS,
            None,
            4,
            PAGE_TOKENS,
            0,
            128,
            &empty_cached,
            false,
        )
        .expect("shared prefix lookup")
        .expect("rank 1 shared prefix hit");
    assert_eq!(shared_hit.record.checkpoint.owner_rank, 1);
    assert_eq!(shared_hit.hit_tokens, 16 * PAGE_TOKENS);
    assert!(
        trie_peer_edge_cmps() <= 15,
        "must prune own-rank tail after rank-1 shared node, got {}",
        trie_peer_edge_cmps()
    );

    reset_trie_peer_edge_cmps();
    assert_eq!(
        store.longest_peer_prefix(
            0,
            &shared_r0,
            (DEPTH + 1) * PAGE_TOKENS,
            None,
            PAGE_TOKENS,
            false,
        ),
        Some((16 * PAGE_TOKENS, 1))
    );
    assert!(
        trie_peer_edge_cmps() <= 15,
        "longest_peer_prefix must prune own-rank tail, got {}",
        trie_peer_edge_cmps()
    );

    // 3. Overflow ranks (9 in 8..64, 70 >= 64), non-snapshot peer (rank 2),
    //    splits, evictions, and path compression checked against linear oracle.
    let chain: Vec<BlockDigest> = (0..12u64).map(|k| bench_digest(950_000 + k)).collect();
    let mut ov_store = ParkedCheckpointStore::new(64);
    let verify_oracle = |s: &mut ParkedCheckpointStore| {
        s.assert_trie_invariants();
        let live = s.snapshot_fifo_records();
        let prompt_tokens = 13 * PAGE_TOKENS;
        for dst_rank in [0usize, 1, 2, 9, 70] {
            let oracle_wide = live
                .iter()
                .filter(|r| {
                    r.checkpoint.owner_rank != dst_rank
                        && r.snapshot_row.is_some()
                        && r.snapshot_source.is_some()
                        && r.checkpoint.has_snapshot_row
                        && r.checkpoint.parked_tokens >= PAGE_TOKENS
                        && r.checkpoint.parked_tokens < prompt_tokens
                        && chain.starts_with(&r.checkpoint.block_digests)
                })
                .max_by(|a, b| {
                    a.checkpoint
                        .parked_tokens
                        .cmp(&b.checkpoint.parked_tokens)
                        .then_with(|| b.checkpoint.checkpoint_id.cmp(&a.checkpoint.checkpoint_id))
                })
                .map(|r| (r.checkpoint.owner_rank, r.checkpoint.parked_tokens));

            let got_wide = s
                .lookup_wide_peer_candidate(
                    dst_rank,
                    &chain,
                    prompt_tokens,
                    None,
                    72,
                    PAGE_TOKENS,
                    0,
                    PAGE_TOKENS,
                    &empty_cached,
                    false,
                )
                .expect("oracle wide lookup")
                .map(|c| (c.record.checkpoint.owner_rank, c.hit_tokens));
            assert_eq!(got_wide, oracle_wide, "wide parity dst_rank={dst_rank}");

            let oracle_longest = live
                .iter()
                .filter(|r| {
                    r.checkpoint.owner_rank != dst_rank
                        && r.checkpoint.parked_tokens > 0
                        && r.checkpoint.parked_tokens < prompt_tokens
                        && chain.starts_with(&r.checkpoint.block_digests)
                })
                .max_by(|a, b| {
                    a.checkpoint
                        .parked_tokens
                        .cmp(&b.checkpoint.parked_tokens)
                        .then_with(|| b.checkpoint.owner_rank.cmp(&a.checkpoint.owner_rank))
                })
                .map(|r| (r.checkpoint.parked_tokens, r.checkpoint.owner_rank));

            let got_longest =
                s.longest_peer_prefix(dst_rank, &chain, prompt_tokens, None, PAGE_TOKENS, false);
            assert_eq!(
                got_longest, oracle_longest,
                "longest_peer_prefix parity dst_rank={dst_rank}"
            );
        }
    };

    let _cid_r0 = ov_store.register(
        0,
        12 * PAGE_TOKENS,
        chain.clone(),
        Vec::new(),
        (0..12u32).collect(),
        Some(1),
    );
    verify_oracle(&mut ov_store);

    let cid_r9 = ov_store.register(
        9,
        8 * PAGE_TOKENS,
        chain[..8].to_vec(),
        Vec::new(),
        (0..8u32).collect(),
        Some(2),
    );
    verify_oracle(&mut ov_store);

    let cid_r70 = ov_store.register(
        70,
        10 * PAGE_TOKENS,
        chain[..10].to_vec(),
        Vec::new(),
        (0..10u32).collect(),
        Some(3),
    );
    verify_oracle(&mut ov_store);

    let cid_r2_ns = ov_store.register(
        2,
        6 * PAGE_TOKENS,
        chain[..6].to_vec(),
        Vec::new(),
        (0..6u32).collect(),
        None,
    );
    verify_oracle(&mut ov_store);

    let cid_r1 = ov_store.register(
        1,
        4 * PAGE_TOKENS,
        chain[..4].to_vec(),
        Vec::new(),
        (0..4u32).collect(),
        Some(4),
    );
    verify_oracle(&mut ov_store);

    assert_eq!(ov_store.remove_checkpoint_ids_for_rank(70, &[cid_r70]), 1);
    verify_oracle(&mut ov_store);
    assert_eq!(ov_store.remove_checkpoint_ids_for_rank(9, &[cid_r9]), 1);
    verify_oracle(&mut ov_store);
    assert_eq!(ov_store.remove_checkpoint_ids_for_rank(2, &[cid_r2_ns]), 1);
    verify_oracle(&mut ov_store);
    assert_eq!(ov_store.remove_checkpoint_ids_for_rank(1, &[cid_r1]), 1);
    verify_oracle(&mut ov_store);

    // After all peer checkpoints are removed and path-compressed back to a
    // single rank-0 branch, rank 0 pays 0 edge comparisons.
    reset_trie_peer_edge_cmps();
    assert!(ov_store
        .lookup_wide_peer_candidate(
            0,
            &chain,
            13 * PAGE_TOKENS,
            None,
            72,
            PAGE_TOKENS,
            0,
            PAGE_TOKENS,
            &empty_cached,
            false,
        )
        .expect("final wide miss")
        .is_none());
    assert_eq!(
        ov_store.longest_peer_prefix(0, &chain, 13 * PAGE_TOKENS, None, PAGE_TOKENS, false),
        None
    );
    assert_eq!(trie_peer_edge_cmps(), 0);
}
