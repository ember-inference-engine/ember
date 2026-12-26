use super::*;
use crate::prefix_cache::RenderIdentity;

impl Serving {
    /// Build a seeded [`PendingRestore`] for a CPU serving test without a
    /// device driver: takes the record, leases its fresh pool pages and
    /// reserves its tentative snapshot row.
    pub(super) fn test_build_pending_host_restore(
        &mut self,
        id: u64,
        lane_slot: i64,
        slot: i64,
        ready: bool,
    ) -> PendingRestore {
        let record = if id & PEER_CANDIDATE_ID_BIT != 0 {
            let peer = self
                .host_tier
                .shared_candidates
                .iter()
                .find(|peer| peer.id == id)
                .expect("seeded shared peer candidate");
            let record = HostRecord {
                id,
                origin: peer.entry.origin,
                meta: stripped_meta(&peer.meta, peer.entry.origin),
                image: Arc::clone(&peer.entry.image),
                pages_kind: peer.entry.pages_kind,
                backing_key: Some(peer.entry.backing_key),
                peer_sourced: true,
                session: peer.entry.session.clone(),
            };
            self.host_tier.inflight_bytes =
                self.host_tier.inflight_bytes.saturating_add(record.bytes());
            record
        } else {
            let index = self
                .host_tier
                .records
                .iter()
                .position(|record| record.id == id)
                .expect("seeded host record");
            self.host_tier
                .take_for_restore(index)
                .expect("record taken for restore")
        };
        let pinned_parent = match record.pages_kind {
            RecordPages::Full => None,
            RecordPages::Delta {
                base_span,
                base_pages,
                ..
            } => {
                let parent_slot = find_compatible_resident_base_slot(
                    &self.cached,
                    &record.meta,
                    base_span,
                    base_pages,
                )
                .expect("compatible resident parent for delta restore");
                assert!(
                    self.pin_resident_parent(parent_slot),
                    "resident parent slot must be pinnable"
                );
                Some(parent_slot)
            }
        };
        let lease_pages = match record.pages_kind {
            RecordPages::Full => record.meta.stored_pages,
            RecordPages::Delta { .. } => record.image.pages(),
        };
        let page_count = record.meta.page_count.max(record.meta.stored_pages);
        let lease = self
            .kv_pool
            .as_ref()
            .expect("pooled serving for host restore")
            .lease(lease_pages)
            .expect("fresh pool lease for pending host restore");
        let ids_i32: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
        self.reserved_snapshots.insert(slot);
        let total = record.image.bytes() as u64;
        let cursor = UploadCursor::test_cursor(&record.image, ready);
        let now = Instant::now();
        PendingRestore {
            id: record.id,
            lane_slot,
            origin: record.origin,
            bytes: total,
            endpoint: record.meta.key.span(),
            arm: record.meta.arm,
            reply: record.meta.link.as_ref().is_some_and(|link| link.reply),
            page_count,
            cursor,
            uploaded: if ready { total } else { 0 },
            total,
            timing: RestoreTiming::default(),
            first_round: None,
            last_round: None,
            started: now,
            journal: self
                .cache_events
                .enabled()
                .then(|| RestoreJournal::begin(&record, &self.cache_events)),
            last_touch: now,
            record,
            pinned_parent,
            lease,
            ids_i32,
            slot,
            cancelled: false,
        }
    }

    /// Seed an active pending restore ticket for `lane_slot` in a CPU serving
    /// test without a device driver.
    pub(crate) fn test_seed_pending_host_restore(
        &mut self,
        id: u64,
        lane_slot: i64,
        slot: i64,
        ready: bool,
    ) {
        let ticket = self.test_build_pending_host_restore(id, lane_slot, slot, ready);
        self.host_tier
            .pending
            .push_back(PendingTicket::Active(Box::new(ticket)));
    }

    /// Seed a queued (not yet activated) paced restore ticket for `lane_slot`
    /// in a CPU serving test without a device driver.
    pub(crate) fn test_seed_queued_host_restore(&mut self, id: u64, lane_slot: i64) {
        let index = self
            .host_tier
            .records
            .iter()
            .position(|record| record.id == id)
            .expect("seeded host record");
        let record = self
            .host_tier
            .take_for_restore(index)
            .expect("record taken for restore");
        let total = record.image_bytes();
        let now = Instant::now();
        self.host_tier
            .push_pending_ticket(PendingTicket::Queued(QueuedRestore {
                id: record.id,
                lane_slot,
                total,
                lookup_us: 0,
                started: now,
                queued_at: now,
                journal: self
                    .cache_events
                    .enabled()
                    .then(|| RestoreJournal::begin(&record, &self.cache_events)),
                record,
            }));
    }

    /// Exercise the exact synchronous ticket-drive loop of [`Self::host_restore`]
    /// on a seeded local ticket (CPU test helper for PR #1363 review notes 1–2):
    /// with `ready == false` and no transfer engine it runs the exact upload-
    /// failure rollback path without touching `failed_lanes`; with `ready == true`
    /// it drives the upload loop past completion (exercising disjointness beside
    /// any pending paced ticket).
    pub(crate) fn test_drive_sync_restore_ticket(
        &mut self,
        id: u64,
        slot: i64,
        ready: bool,
    ) -> bool {
        let busy = self.host_tier.has_pending();
        let mut ticket = self.test_build_pending_host_restore(id, -1, slot, ready);
        ticket.timing.busy = busy;
        self.drive_sync_ticket(ticket)
    }
}

fn test_dp_ep_world_and_rank(
    rank: usize,
    world: Arc<crate::rank_group::RankWorld>,
    page_tokens: usize,
    plane_bytes: u64,
    row_bytes: usize,
    bound: u64,
) -> Serving {
    use crate::prefix_cache::ContentDigest;
    use crate::serve::tests::{replay_plan, replay_serving, test_boot};

    let mut plan = replay_plan();
    plan.buffers.push(ember_core::plan::BufferBinding {
        name: "state_pool".to_string(),
        capacity: (8 * row_bytes) as u64,
        dtype: "uint8".to_string(),
        shape: vec![8, row_bytes as u64],
        device: None,
        offset: Some(0),
        arena_selector: None,
    });
    let mut boot = test_boot(0xD1, page_tokens as u32);
    boot.capacity_pages = Some(4096);
    boot.weights = Some(ContentDigest::new([0x10u8.wrapping_add(rank as u8); 32]));
    let mut s = replay_serving(false, &[], false);
    s.rank = rank;
    s.page_tokens = page_tokens;
    s.prefix_boot = Some(boot);
    s.kv_planes = vec![KvPlane {
        va: 0x1000,
        page_bytes: plane_bytes,
        pages: 4096,
        ..Default::default()
    }];
    s.kv_pool = Some(ember_core::PagePool::new(4096));
    s.host_tier = HostTier::new(true);
    s.host_tier.bound = Some(bound);
    s.test_world = Some(world);
    s.plan_override = Some(plan);
    s
}

fn test_dp_ep_world(degree: usize) -> Arc<crate::rank_group::RankWorld> {
    let world = crate::rank_group::RankWorld::with_gate_timeout(
        (0..degree as i32).collect(),
        Duration::from_secs(5),
    )
    .expect("DP-EP test world");
    world
        .install_parallelism(
            ember_core::ParallelismContract::dp_ep(
                degree,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpExpertLayout::Interleaved,
                false,
            )
            .expect("DP-EP contract"),
        )
        .expect("install DP-EP");
    world
}

fn test_cached_prefix(
    key: crate::prefix_cache::PackageIdentity,
    slot: i64,
    pages: Vec<i32>,
    lease: Option<ember_core::PageLease>,
    host_origin: Option<[u8; 32]>,
    seq: u64,
    chain: Option<Arc<crate::session_cache::BlockChain>>,
    shared_link: Option<bool>,
) -> CachedPrefix {
    let page_count = pages.len();
    CachedPrefix {
        key,
        slot,
        page_base: 0,
        pages,
        lease,
        stored_pages: page_count,
        page_count,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin,
        seq,
        last_used: seq,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain,
        link: shared_link.map(|shared| ChainLink {
            parent: None,
            reply: false,
            stored_alloc: 1,
            stored_turns: 1,
            had_child: false,
            shared_or_forked: shared,
            reused: shared,
        }),
        writer: (slot >= 0).then_some((0, seq as i64)),
    }
}

#[test]
fn host_tier_o1_index_matches_unindexed_oracle_across_churn_ties_and_deltas() {
    use crate::prefix_cache::ContinuationMode;
    use crate::serve::cache::prefix_eligible_with_tokens;
    const PAGE: usize = 4;
    const PLANE_BYTES: u64 = 64;
    const ROW_BYTES: usize = 32;
    let render = RenderIdentity {
        style: 0,
        thinking: false,
    };

    let world = test_dp_ep_world(2);
    let mut rank0 = test_dp_ep_world_and_rank(
        0,
        Arc::clone(&world),
        PAGE,
        PLANE_BYTES,
        ROW_BYTES,
        64 << 20,
    );
    let mut rank1 = test_dp_ep_world_and_rank(
        1,
        Arc::clone(&world),
        PAGE,
        PLANE_BYTES,
        ROW_BYTES,
        64 << 20,
    );
    rank0.sync_shared_host_tier();
    rank1.sync_shared_host_tier();

    let boot = rank0.prefix_boot.clone().expect("boot");
    let make_meta = |tokens: &[u32], origin: [u8; 32], with_chain: bool, seq: u64, slot: i64| {
        let key = boot.key(tokens.to_vec(), render);
        let pages = tokens.len() / PAGE;
        let chain = with_chain.then(|| {
            Arc::new(crate::session_cache::BlockChain::new(
                PAGE,
                key.domain_digest(),
                tokens,
            ))
        });
        test_cached_prefix(
            key,
            slot,
            (0..pages as i32).collect(),
            None,
            Some(origin),
            seq,
            chain,
            Some(true),
        )
    };
    let make_img = |pages: usize| {
        HostImage::test_payload(
            vec![0x5Au8; pages * PLANE_BYTES as usize + ROW_BYTES],
            vec![PLANE_BYTES],
            PAGE as u32,
            ROW_BYTES,
        )
        .expect("img")
    };

    // Unindexed verbatim baseline oracle matching `cache_admit.rs` pre-indexing.
    let unindexed_oracle = |serving: &Serving, ids: &[u32], floor: usize| {
        let live = boot.key(ids.to_vec(), render);
        let live_chain = crate::session_cache::BlockChain::new(PAGE, live.domain_digest(), ids);
        let exact = serving.prefix_exact(true);
        serving
            .host_candidates()
            .filter_map(|(id, entry)| {
                let span = entry.key.span();
                if span <= floor || span > ids.len() {
                    return None;
                }
                if entry.chain.as_ref().is_some_and(|stored| {
                    let blocks = stored.hashes();
                    !blocks.is_empty() && live_chain.hashes().get(blocks.len() - 1) != blocks.last()
                }) {
                    return None;
                }
                prefix_eligible_with_tokens(
                    entry,
                    &live,
                    ids,
                    ids.len(),
                    serving.page_tokens,
                    ContinuationMode::Mtp,
                    false,
                    exact,
                )
                .ok()
                .and_then(|s| Some((s, id, entry.host_origin?, entry.arm)))
            })
            .max_by_key(|(s, _, _, _)| *s)
    };

    // Seed one resident base on rank0 (`tokens = [100..108]`, 2 pages) for Delta testing.
    let base_tokens: Vec<u32> = (100..108).collect();
    let mut base_origin = [0u8; 32];
    base_origin[0] = 0xAA;
    let pool = Arc::new(ember_core::PagePool::new(512));
    let mut base_resident = make_meta(&base_tokens, base_origin, true, 1, 1);
    base_resident.lease = Some(pool.lease(2).expect("lease"));
    base_resident.pages = base_resident
        .lease
        .as_ref()
        .unwrap()
        .pages()
        .iter()
        .map(|&p| p as i32)
        .collect();
    rank0.cached.push_back(base_resident);

    // Build deterministic conversation families including shared-span ties,
    // chainless entries, local+peer overlaps, and depth-1 Deltas.
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    let mut prompts: Vec<Vec<u32>> = Vec::new();
    for fam in 0..24u32 {
        let len = if fam.is_multiple_of(5) {
            16
        } else {
            8 + ((fam as usize % 6) * 4)
        };
        let mut toks = if fam < 6 {
            base_tokens.clone()
        } else {
            vec![1000 + fam * 17, 2000 + fam, 3000, 4000]
        };
        while toks.len() < len {
            toks.push(5000 + fam * 100 + toks.len() as u32);
        }
        prompts.push(toks);
    }

    let mut oracle_hits = 0usize;
    let mut oracle_queries = 0usize;
    for step in 0..260u64 {
        let op = next_u64() % 10;
        let fam = (next_u64() as usize) % prompts.len();
        let toks = &prompts[fam];
        let mut origin = [0u8; 32];
        origin[..8].copy_from_slice(&(step + 1).to_le_bytes());
        origin[8] = fam as u8;
        match op {
            0..=3 => {
                // Insert local record (Full, Delta anchored on base_tokens, or chainless).
                let is_delta = fam < 6 && step.is_multiple_of(3) && toks.len() > base_tokens.len();
                let with_chain = !step.is_multiple_of(17);
                let meta = make_meta(toks, origin, with_chain, step + 10, -1);
                let bk = rank0.entry_backing_key(&meta, ROW_BYTES);
                let (kind, img_pages) = if is_delta {
                    (
                        RecordPages::Delta {
                            base_origin,
                            base_span: base_tokens.len(),
                            base_pages: base_tokens.len() / PAGE,
                        },
                        (toks.len() - base_tokens.len()) / PAGE,
                    )
                } else {
                    (RecordPages::Full, toks.len() / PAGE)
                };
                rank0
                    .host_tier
                    .test_insert_with_kind(origin, meta, make_img(img_pages), kind, bk);
            }
            4..=5 => {
                // Insert peer record on rank1 (some sharing exact span/tokens with rank0!).
                let meta = make_meta(toks, origin, !step.is_multiple_of(19), step + 10, -1);
                let bk = rank1.entry_backing_key(&meta, ROW_BYTES);
                rank1.host_tier.test_insert_with_kind(
                    origin,
                    meta,
                    make_img(toks.len() / PAGE),
                    RecordPages::Full,
                    bk,
                );
                rank0.sync_shared_host_tier();
            }
            6 => {
                // Mid-deque touch_origin + take_for_restore + rollback_restore.
                if !rank0.host_tier.records.is_empty() {
                    let mid = (next_u64() as usize) % rank0.host_tier.records.len();
                    let mid_origin = rank0.host_tier.records[mid].origin;
                    assert!(rank0.host_tier.touch_origin(mid_origin));
                    let take_idx = (next_u64() as usize) % rank0.host_tier.records.len();
                    if let Some(taken) = rank0.host_tier.take_for_restore(take_idx) {
                        rank0.host_tier.rollback_restore(taken);
                    }
                }
            }
            7 => {
                // Evict one record via pop_evictable_record + prune_orphaned_deltas.
                if rank0.host_tier.records.len() > 16 {
                    if let Some(ev) = rank0.host_tier.pop_evictable_record(Some(base_origin)) {
                        rank0.host_tier.recycle_record(ev);
                    }
                    rank0.host_tier.prune_orphaned_deltas(&rank0.cached);
                }
            }
            8 => {
                // Evict one record on peer rank1 and re-sync rank0.
                if rank1.host_tier.records.len() > 8 {
                    if let Some(ev) = rank1.host_tier.pop_evictable_record(None) {
                        rank1.host_tier.recycle_record(ev);
                    }
                    rank0.sync_shared_host_tier();
                }
            }
            _ => {
                // Toggle resident base availability (testing lazy Delta visibility).
                if let Some(front) = rank0.cached.front_mut() {
                    front.poisoned = !front.poisoned;
                }
            }
        }

        // Verify bit-exact parity across queries with multiple floors.
        for q_idx in [fam, (fam + 3) % prompts.len(), (fam + 7) % prompts.len()] {
            let mut query = prompts[q_idx].clone();
            query.push(999_999);
            for floor in [0usize, PAGE, PAGE * 2] {
                let live = boot.key(query.clone(), render);
                let live_chain =
                    crate::session_cache::BlockChain::new(PAGE, live.domain_digest(), &query);
                let exact = rank0.prefix_exact(true);
                let got = rank0.select_best_host_candidate(
                    &live,
                    &query,
                    &live_chain,
                    floor,
                    ContinuationMode::Mtp,
                    false,
                    exact,
                );
                let expected = unindexed_oracle(&rank0, &query, floor);
                assert_eq!(
                    got, expected,
                    "indexed select_best_host_candidate diverged from unindexed oracle at step={step}, q_idx={q_idx}, floor={floor}"
                );
                oracle_queries += 1;
                if expected.is_some() {
                    oracle_hits += 1;
                }
            }
        }
    }
    assert!(
        oracle_hits >= 1_000 && oracle_hits < oracle_queries,
        "oracle equivalence must exercise substantial non-vacuous hits and misses (got {oracle_hits}/{oracle_queries})"
    );
}

#[test]
fn stage_c_aborted_claim_relabel_distinct_rejections_and_pinned_slab_trim() {
    const PAGE: usize = 4;
    const PLANE_BYTES: u64 = 64;
    const ROW_BYTES: usize = 32;

    // 1. `#2226 Note 1` + `Note 2`: aborted claims increment `aborted_inflight_claims`,
    //    published claims do not, and `update_kind(Delta)` stops a peer without a local
    //    base from deduping against a claim originally opened as `Full`.
    let shared = Arc::new(SharedHostTier::new());
    let bk = BackingStoreKey::for_checkpoint(
        [0x11u8; 32],
        StateArm::Speculative,
        PAGE,
        [PLANE_BYTES].into_iter(),
        ROW_BYTES,
        None,
    );
    let origin = [0x22u8; 32];
    {
        let _aborted = shared
            .try_claim_or_dedupe_park(10, bk, origin, RecordPages::Full, |_, _| false)
            .expect("first claim succeeds");
    }
    assert_eq!(
        shared.aborted_claims(),
        1,
        "dropping an unpublished PublishClaimGuard must increment aborted_claims"
    );

    {
        let mut claim = shared
            .try_claim_or_dedupe_park(10, bk, origin, RecordPages::Full, |_, _| false)
            .expect("claim after abort succeeds");
        // While labeled `Full`, peer 20 without local base deduplicates (`None`).
        assert!(shared
            .try_claim_or_dedupe_park(20, bk, origin, RecordPages::Full, |_, _| false)
            .is_none());
        // Re-label active claim to `Delta` (`#2226 Note 2`): peer 20 without local base
        // must no longer deduplicate against it.
        claim.update_kind(RecordPages::Delta {
            base_origin: [0x33u8; 32],
            base_span: 4,
            base_pages: 1,
        });
        let mut peer_claim = shared
            .try_claim_or_dedupe_park(20, bk, origin, RecordPages::Full, |_, _| false)
            .expect("peer without local base must not dedupe after claim relabeled to Delta");
        claim.mark_published();
        peer_claim.mark_published();
    }
    assert_eq!(
        shared.aborted_claims(),
        1,
        "marked-published claims must not increment aborted_claims"
    );

    // 2. `#2226 Note 3`: a permanently mismatched peer entry increments `rejected_peers`
    //    exactly once across multiple sibling generation ticks.
    let render = RenderIdentity {
        style: 0,
        thinking: false,
    };
    let world = test_dp_ep_world(2);
    let mut rank0 =
        test_dp_ep_world_and_rank(0, Arc::clone(&world), PAGE, PLANE_BYTES, ROW_BYTES, 8 << 20);
    let mut rank1 =
        test_dp_ep_world_and_rank(1, Arc::clone(&world), PAGE, PLANE_BYTES, ROW_BYTES, 8 << 20);
    rank0.sync_shared_host_tier();
    rank1.sync_shared_host_tier();

    let boot1 = rank1.prefix_boot.clone().expect("boot1");
    let bad_toks: Vec<u32> = (10..18).collect();
    let bad_origin = [0x44u8; 32];
    let bad_meta = test_cached_prefix(
        boot1.key(bad_toks.clone(), render),
        -1,
        vec![0, 1],
        None,
        Some(bad_origin),
        1,
        None,
        None,
    );
    let wrong_bk = BackingStoreKey::for_checkpoint(
        [0xFFu8; 32],
        StateArm::Speculative,
        PAGE,
        [PLANE_BYTES].into_iter(),
        ROW_BYTES,
        None,
    );
    let img = HostImage::test_payload(
        vec![0x7Eu8; 2 * PLANE_BYTES as usize + ROW_BYTES],
        vec![PLANE_BYTES],
        PAGE as u32,
        ROW_BYTES,
    )
    .expect("img");
    rank1.host_tier.test_insert_with_kind(
        bad_origin,
        bad_meta,
        img,
        RecordPages::Full,
        Some(wrong_bk),
    );
    rank0.sync_shared_host_tier();
    assert_eq!(rank0.host_tier.shared_stats().rejected_peers, 1);

    // Publish two more valid records on rank1 (bumping generation twice); the
    // existing mismatched entry must NOT be recounted.
    for extra in 0..2u8 {
        let toks: Vec<u32> = (20 + u32::from(extra) * 10..28 + u32::from(extra) * 10).collect();
        let ok_origin = [0x50 + extra; 32];
        let ok_meta = test_cached_prefix(
            boot1.key(toks, render),
            -1,
            vec![0, 1],
            None,
            Some(ok_origin),
            2 + u64::from(extra),
            None,
            None,
        );
        let ok_bk = rank1.entry_backing_key(&ok_meta, ROW_BYTES).expect("ok_bk");
        let ok_img = HostImage::test_payload(
            vec![0x3Cu8; 2 * PLANE_BYTES as usize + ROW_BYTES],
            vec![PLANE_BYTES],
            PAGE as u32,
            ROW_BYTES,
        )
        .expect("ok_img");
        rank1.host_tier.test_insert_with_kind(
            ok_origin,
            ok_meta,
            ok_img,
            RecordPages::Full,
            Some(ok_bk),
        );
        rank0.sync_shared_host_tier();
    }
    let st = rank0.host_tier.shared_stats();
    assert_eq!(st.synced_peers, 2);
    assert_eq!(
        st.rejected_peers, 1,
        "permanently mismatched peer entry must be counted once across later syncs"
    );

    // 3. `#2232 Note 6` / `#2221 Note 3`: `HostTier` charges `pinned_pool_unleased_bytes`
    //    (without double-counting leased record bytes) and trims completely idle pinned
    //    slabs under budget pressure.
    let planes = vec![KvPlane {
        va: 0x1000,
        pages: 16,
        page_bytes: 4096,
        ..Default::default()
    }];
    const TEST_SLAB: usize = 64 * 1024;
    let transfer =
        HostTransfer::test_with_pinned_pool(&planes, 16, 4096, 8192, TEST_SLAB, 2 * TEST_SLAB)
            .expect("test transfer");
    let staging = transfer.bounded_pinned_bytes() as u64;
    let mut tier = HostTier::test_with_bound(staging + TEST_SLAB as u64 + 16 * 1024);
    tier.transfer = Some(transfer);
    fn xf(t: &HostTier) -> &HostTransfer {
        t.transfer.as_ref().unwrap()
    }
    assert_eq!(tier.charged_bytes(), staging);
    assert_eq!(xf(&tier).total_pinned_bytes(), staging as usize);
    assert_eq!(xf(&tier).pinned_pool_leased_bytes(), 0);

    // Lease one pooled image (allocates one 64 KiB slab): `unleased = 64 KiB - leased`,
    // `charged_bytes = staging + unleased`, and `reclaimable = 0` while leased.
    let pooled = xf(&tier).test_alloc_pooled_image(2).expect("pooled image");
    let leased = xf(&tier).pinned_pool_leased_bytes();
    assert!(leased > 0 && leased < TEST_SLAB);
    assert_eq!(xf(&tier).pinned_pool_unleased_bytes(), TEST_SLAB - leased);
    assert_eq!(xf(&tier).pinned_pool_reclaimable_bytes(), 0);
    assert_eq!(tier.charged_bytes(), staging + (TEST_SLAB - leased) as u64);
    assert_eq!(xf(&tier).total_pinned_bytes(), staging as usize + TEST_SLAB);

    // Drop the pooled image: the 64 KiB slab is now completely idle and reclaimable,
    // still charged against `HostTier`'s bound until trimmed.
    drop(pooled);
    assert_eq!(xf(&tier).pinned_pool_leased_bytes(), 0);
    assert_eq!(xf(&tier).pinned_pool_unleased_bytes(), TEST_SLAB);
    assert_eq!(xf(&tier).pinned_pool_reclaimable_bytes(), TEST_SLAB);
    assert_eq!(tier.charged_bytes(), staging + TEST_SLAB as u64);
    // `can_fit_park` accounts for reclaimable idle pinned slabs (`staging + 32 KiB <= bound`).
    assert!(tier.can_fit_park(32 * 1024, 128));
    assert!(!tier.can_fit_park(256 * 1024, 128));
    // Trimming idle slabs reclaims the 64 KiB slab and restores `charged_bytes` to `staging`.
    assert_eq!(tier.trim_idle_pinned(0), 0);
    assert_eq!(tier.trim_idle_pinned(1), TEST_SLAB as u64);
    assert_eq!(tier.charged_bytes(), staging);
    assert_eq!(xf(&tier).total_pinned_bytes(), staging as usize);
}

#[test]
#[ignore = "A/B microbenchmark: run with --release --ignored --nocapture --test-threads=1"]
fn bench_host_tier_o1_index_admission_sync_eviction_ab() {
    use crate::prefix_cache::ContinuationMode;
    const PAGE: usize = 128;
    const PLANE_BYTES: u64 = 64;
    const ROW_BYTES: usize = 32;
    let render = RenderIdentity {
        style: 0,
        thinking: false,
    };

    let world = test_dp_ep_world(2);

    for &(label, local_n, peer_n, cached_n) in &[
        ("C256", 512usize, 1_536usize, 2_048usize),
        ("C512", 1_024usize, 3_072usize, 4_096usize),
        ("C1024", 2_048usize, 6_144usize, 10_240usize),
    ] {
        let mut rank0 = test_dp_ep_world_and_rank(
            0,
            Arc::clone(&world),
            PAGE,
            PLANE_BYTES,
            ROW_BYTES,
            u64::MAX / 4,
        );
        let mut rank1 = test_dp_ep_world_and_rank(
            1,
            Arc::clone(&world),
            PAGE,
            PLANE_BYTES,
            ROW_BYTES,
            u64::MAX / 4,
        );
        rank0.sync_shared_host_tier();
        rank1.sync_shared_host_tier();

        let boot = rank0.prefix_boot.clone().expect("boot");
        let shared_head: Vec<u32> = (0..256u32).collect();
        let base_origin = [0xAAu8; 32];
        let pool = Arc::new(ember_core::PagePool::new(cached_n * 2 + 16));
        for i in 0..cached_n {
            let mut toks = shared_head.clone();
            if i > 0 {
                toks[0] = 1_000_000 + i as u32;
            }
            let key = boot.key(toks.clone(), render);
            let chain = Arc::new(crate::session_cache::BlockChain::new(
                PAGE,
                key.domain_digest(),
                &toks,
            ));
            let lease = pool.lease(2).expect("lease");
            let pages: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
            rank0.cached.push_back(test_cached_prefix(
                key,
                i as i64,
                pages,
                Some(lease),
                (i == 0).then_some(base_origin),
                i as u64 + 1,
                Some(chain),
                Some(true),
            ));
        }

        let make_entry = |idx: usize, peer_tag: u32| {
            let mut toks = shared_head.clone();
            let extra_blocks = 2 + (idx % 12);
            for b in 0..extra_blocks {
                for t in 0..PAGE {
                    toks.push(peer_tag * 100_000 + (idx as u32) * 16 + b as u32 + t as u32);
                }
            }
            let key = boot.key(toks.clone(), render);
            let pages = toks.len() / PAGE;
            let chain = Arc::new(crate::session_cache::BlockChain::new(
                PAGE,
                key.domain_digest(),
                &toks,
            ));
            let mut origin = [0u8; 32];
            origin[..8].copy_from_slice(&(idx as u64 + 1).to_le_bytes());
            origin[8..12].copy_from_slice(&peer_tag.to_le_bytes());
            let is_delta = idx.is_multiple_of(4);
            let kind = if is_delta {
                RecordPages::Delta {
                    base_origin,
                    base_span: shared_head.len(),
                    base_pages: shared_head.len() / PAGE,
                }
            } else {
                RecordPages::Full
            };
            let img_pages = if is_delta { pages - 2 } else { pages };
            let meta = test_cached_prefix(
                key,
                -1,
                (0..pages as i32).collect(),
                None,
                Some(origin),
                idx as u64 + 1,
                Some(chain),
                Some(false),
            );
            let img = HostImage::test_payload(
                vec![0u8; img_pages * PLANE_BYTES as usize + ROW_BYTES],
                vec![PLANE_BYTES],
                PAGE as u32,
                ROW_BYTES,
            )
            .expect("img");
            (origin, meta, img, kind, toks)
        };

        let mut query_prompts = Vec::new();
        for i in 0..local_n {
            let (origin, meta, img, kind, mut toks) = make_entry(i, 1);
            let bk = rank0.entry_backing_key(&meta, ROW_BYTES);
            rank0
                .host_tier
                .test_insert_with_kind(origin, meta, img, kind, bk);
            if i < 32 {
                toks.push(42);
                query_prompts.push(toks);
            }
        }
        for i in 0..peer_n {
            let (origin, meta, img, kind, mut toks) = make_entry(i, 2);
            let bk = rank1.entry_backing_key(&meta, ROW_BYTES);
            rank1
                .host_tier
                .test_insert_with_kind(origin, meta, img, kind, bk);
            if i < 32 {
                toks.push(42);
                query_prompts.push(toks);
            }
        }
        rank0.sync_shared_host_tier();

        let prepared_queries: Vec<_> = query_prompts
            .iter()
            .map(|ids| {
                let live = boot.key(ids.clone(), render);
                let chain = crate::session_cache::BlockChain::new(PAGE, live.domain_digest(), ids);
                (ids.as_slice(), live, chain)
            })
            .collect();
        let exact = rank0.prefix_exact(true);

        // 1. Indexed admission lookup (`select_best_host_candidate`, 64 queries:
        //    32 local + 32 peer prompts).
        let t0 = Instant::now();
        let mut idx_hits = 0usize;
        for (ids, live, chain) in &prepared_queries {
            if rank0
                .select_best_host_candidate(
                    live,
                    ids,
                    chain,
                    0,
                    ContinuationMode::Mtp,
                    false,
                    exact,
                )
                .is_some()
            {
                idx_hits += 1;
            }
        }
        let indexed_us = t0.elapsed().as_micros();

        // 2. Incremental peer sync on 1 newly published peer entry (5 reps;
        //    times `sync_shared_host_tier` only, excluding fixture construction).
        let mut sync_elapsed = std::time::Duration::ZERO;
        for rep in 0..5usize {
            let (origin, meta, img, kind, _) = make_entry(peer_n + 100 + rep, 3);
            let bk = rank1.entry_backing_key(&meta, ROW_BYTES);
            rank1
                .host_tier
                .test_insert_with_kind(origin, meta, img, kind, bk);
            let t_sync = Instant::now();
            rank0.sync_shared_host_tier();
            sync_elapsed += t_sync.elapsed();
        }
        let sync_us = sync_elapsed.as_micros();

        // 3. `prune_orphaned_deltas` (10 reps with 25% deltas resident).
        let t_prune = Instant::now();
        for _ in 0..10 {
            rank0.host_tier.prune_orphaned_deltas(&rank0.cached);
        }
        let prune_us = t_prune.elapsed().as_micros();

        // 4. `pop_evictable_record` (256 evictions under 25% Delta pressure).
        let t_evict = Instant::now();
        let mut evicted = 0usize;
        for _ in 0..256 {
            if rank0
                .host_tier
                .pop_evictable_record(Some(base_origin))
                .is_some()
            {
                evicted += 1;
            }
        }
        let evict_us = t_evict.elapsed().as_micros();

        std::hint::black_box((idx_hits, evicted));
        println!(
            "BENCH {label} local={local_n} peer={peer_n} cached={cached_n} | admit_64={indexed_us}us (hits={idx_hits}) | sync_5={sync_us}us | prune_10={prune_us}us | evict_256={evict_us}us (ev={evicted})"
        );
    }
}

#[test]
fn seeded_fast_hasher_mixes_all_key_bytes_for_digests_and_shared_record_keys() {
    use std::hash::BuildHasher;

    let bh = SeededFastBuildHasher;

    // 1. `[u8; 32]` origins differing only in bytes `16..32` must hash differently.
    let origin_a = [0x42u8; 32];
    let mut origin_b = origin_a;
    origin_b[16] ^= 0x01;
    let mut origin_c = origin_a;
    origin_c[31] ^= 0x80;
    assert_ne!(bh.hash_one(origin_a), bh.hash_one(origin_b));
    assert_ne!(bh.hash_one(origin_a), bh.hash_one(origin_c));
    assert_ne!(bh.hash_one(origin_b), bh.hash_one(origin_c));

    // 2. `SharedRecordKey = ([u8; 98], [u8; 32])` differing only in tail bytes of
    //    `BackingStoreKey::encoded_bytes()` (`[8..98]`) or `origin` (`[8..32]`)
    //    must hash differently (previously only bytes `0..8` of each field were read).
    let bk_a = [0x11u8; 98];
    let key_a: SharedRecordKey = (bk_a, origin_a);

    let mut bk_mid = bk_a;
    bk_mid[40] ^= 0x04;
    let mut bk_tail = bk_a;
    bk_tail[97] ^= 0x01;

    assert_ne!(bh.hash_one(key_a), bh.hash_one((bk_mid, origin_a)));
    assert_ne!(bh.hash_one(key_a), bh.hash_one((bk_tail, origin_a)));
    assert_ne!(bh.hash_one(key_a), bh.hash_one((bk_a, origin_b)));
    assert_ne!(bh.hash_one(key_a), bh.hash_one((bk_a, origin_c)));

    // 3. Deterministic within a process across repeated calls and distinct `BuildHasher` copies.
    assert_eq!(bh.hash_one(key_a), SeededFastBuildHasher.hash_one(key_a));
}

#[test]
fn prune_orphaned_deltas_rejects_resident_base_with_mismatched_nonstandard_chain() {
    const PAGE: usize = 4;
    const PLANE_BYTES: u64 = 64;
    const ROW_BYTES: usize = 32;
    let render = RenderIdentity {
        style: 0,
        thinking: false,
    };

    let world = test_dp_ep_world(2);
    let mut rank0 =
        test_dp_ep_world_and_rank(0, Arc::clone(&world), PAGE, PLANE_BYTES, ROW_BYTES, 8 << 20);
    let boot = rank0.prefix_boot.clone().expect("boot");

    let base_tokens: Vec<u32> = (100..108).collect();
    let mut desc_tokens = base_tokens.clone();
    desc_tokens.extend(200..208);

    // Construct a resident base with `span = 8` (`expected_blocks = 2`), but a
    // non-standard 1-block chain from different tokens so `hashes.len() != expected_blocks`.
    // Previously `prune_orphaned_deltas` bucketed it into `chainless` and skipped
    // the chain-hash check that `find_compatible_resident_base_slot` enforces.
    let base_key = boot.key(base_tokens.clone(), render);
    let mismatched_chain = Arc::new(crate::session_cache::BlockChain::new(
        PAGE,
        base_key.domain_digest(),
        &[999, 998, 997, 996],
    ));
    assert_eq!(mismatched_chain.hashes().len(), 1);

    let pool = Arc::new(ember_core::PagePool::new(64));
    let lease = pool.lease(2).expect("lease");
    let pages: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
    let base_origin = [0xAAu8; 32];
    let resident_base = test_cached_prefix(
        base_key,
        1,
        pages,
        Some(lease),
        Some(base_origin),
        1,
        Some(mismatched_chain),
        Some(true),
    );
    rank0.cached.push_back(resident_base);

    let desc_origin = [0xBBu8; 32];
    let desc_key = boot.key(desc_tokens.clone(), render);
    let desc_chain = Arc::new(crate::session_cache::BlockChain::new(
        PAGE,
        desc_key.domain_digest(),
        &desc_tokens,
    ));
    let desc_meta = test_cached_prefix(
        desc_key,
        -1,
        vec![0, 1, 2, 3],
        None,
        Some(desc_origin),
        2,
        Some(desc_chain),
        Some(false),
    );
    assert!(
        find_compatible_resident_base_slot(&rank0.cached, &desc_meta, 8, 2).is_none(),
        "find_compatible_resident_base_slot must reject mismatched chain hash"
    );

    let img = HostImage::test_payload(
        vec![0x5Au8; 2 * PLANE_BYTES as usize + ROW_BYTES],
        vec![PLANE_BYTES],
        PAGE as u32,
        ROW_BYTES,
    )
    .expect("img");
    let bk = rank0.entry_backing_key(&desc_meta, ROW_BYTES);
    rank0.host_tier.test_insert_with_kind(
        desc_origin,
        desc_meta,
        img,
        RecordPages::Delta {
            base_origin,
            base_span: 8,
            base_pages: 2,
        },
        bk,
    );
    assert_eq!(rank0.host_tier.records.len(), 1);

    // `prune_orphaned_deltas` must agree with `find_compatible_resident_base_slot`
    // and prune the un-restorable delta instead of retaining it.
    rank0.host_tier.prune_orphaned_deltas(&rank0.cached);
    assert!(
        rank0.host_tier.records.is_empty(),
        "delta anchored only on mismatched-chain resident base must be pruned"
    );
}

#[test]
fn finish_parked_record_declined_insert_does_not_mark_published_or_emit_stored_event() {
    const PAGE: usize = 4;
    const PLANE_BYTES: u64 = 64;
    const ROW_BYTES: usize = 32;
    let render = RenderIdentity {
        style: 0,
        thinking: false,
    };

    let world = test_dp_ep_world(2);
    // Tiny bound (`1` byte) forces `insert_record` to decline insertion.
    let mut rank0 =
        test_dp_ep_world_and_rank(0, Arc::clone(&world), PAGE, PLANE_BYTES, ROW_BYTES, 1);
    rank0.cache_events = crate::serve::cache_events::CacheEvents::new(true, None);
    rank0.sync_shared_host_tier();
    let shared = rank0
        .host_tier
        .shared
        .clone()
        .expect("DP-EP shared host tier");

    let boot = rank0.prefix_boot.clone().expect("boot");
    let toks: Vec<u32> = (10..18).collect();
    let origin = [0xCCu8; 32];
    let entry = test_cached_prefix(
        boot.key(toks.clone(), render),
        1,
        vec![0, 1],
        None,
        Some(origin),
        1,
        None,
        Some(false),
    );
    let bk = rank0.entry_backing_key(&entry, ROW_BYTES).expect("bk");
    let img = HostImage::test_payload(
        vec![0x5Au8; 2 * PLANE_BYTES as usize + ROW_BYTES],
        vec![PLANE_BYTES],
        PAGE as u32,
        ROW_BYTES,
    )
    .expect("img");
    let record = HostRecord {
        id: 0,
        origin,
        meta: stripped_meta(&entry, origin),
        image: Arc::new(img),
        pages_kind: RecordPages::Full,
        backing_key: Some(bk),
        peer_sourced: false,
        session: None,
    };

    // Seed an orphaned parked `Delta` whose base origin is absent from both
    // `records` and `cached`: a declined `insert_record` must still trigger
    // `prune_orphaned_deltas` before `finish_parked_record` returns `false`.
    let orphan_origin = [0xDDu8; 32];
    let orphan_base_origin = [0xEEu8; 32];
    let orphan_entry = test_cached_prefix(
        boot.key((10..22).collect(), render),
        2,
        vec![2, 3, 4],
        None,
        Some(orphan_origin),
        2,
        None,
        Some(false),
    );
    let orphan_img = HostImage::test_payload(
        vec![0x33u8; PLANE_BYTES as usize + ROW_BYTES],
        vec![PLANE_BYTES],
        PAGE as u32,
        ROW_BYTES,
    )
    .expect("orphan img");
    rank0.host_tier.bound = Some(1024 * 1024);
    assert!(rank0.host_tier.insert_record(HostRecord {
        id: 0,
        origin: orphan_origin,
        meta: stripped_meta(&orphan_entry, orphan_origin),
        image: Arc::new(orphan_img),
        pages_kind: RecordPages::Delta {
            base_origin: orphan_base_origin,
            base_span: 8,
            base_pages: 2,
        },
        backing_key: None,
        peer_sourced: false,
        session: None,
    }));
    // Set `bound = None` so `insert_record` declines immediately without
    // evicting `records`, isolating the post-decline `prune_orphaned_deltas` call.
    rank0.host_tier.bound = None;
    assert_eq!(rank0.host_tier.records.len(), 1);

    // Simulate the claim -> `finish_parked_record` -> conditional
    // `claim.mark_published()` sequence when `insert_record` declines the record.
    {
        let mut claim = shared
            .try_claim_or_dedupe_park(
                rank0.host_tier.owner_id,
                bk,
                origin,
                RecordPages::Full,
                |_, _| false,
            )
            .expect("publish claim");
        let published = rank0.finish_parked_record(
            &entry,
            entry.key.span(),
            origin,
            record,
            Some(Instant::now()),
            Some(123),
        );
        assert!(
            !published,
            "finish_parked_record must return false when insert_record declines"
        );
        if published {
            claim.mark_published();
        }
    }
    assert!(
        rank0.host_tier.records.is_empty(),
        "declined finish_parked_record must still prune orphaned deltas"
    );
    assert_eq!(
        shared.aborted_claims(),
        1,
        "declined insert_record must leave claim unpublished so aborted_inflight_claims increments"
    );
    let (events, _) = rank0.cache_events.take_maintenance();
    assert_eq!(events.len(), 1, "expected exactly one declined park event");
    assert_eq!(events[0].op, "park");
    assert_eq!(
        events[0].outcome, "declined",
        "declined insert_record must emit outcome=declined, never stored"
    );
    assert!(
        events.iter().all(|e| e.outcome != "stored"),
        "declined insert_record must never emit a stored park event"
    );
}

#[test]
#[ignore = "opt-in host-tier hot-path benchmark"]
fn host_tier_hot_path_bench() {
    use crate::prefix_cache::ContinuationMode;

    const PAGE: usize = 4;
    const PLANE_BYTES: u64 = 64;
    const ROW_BYTES: usize = 32;
    const LOCAL_N: usize = 4_096;
    const PEER_N: usize = 1_024;
    const CACHED_N: usize = 3_328;
    const SYS_BLOCKS: usize = 16;

    let render = RenderIdentity {
        style: 0,
        thinking: false,
    };
    let world = test_dp_ep_world(2);
    let mut rank0 = test_dp_ep_world_and_rank(
        0,
        Arc::clone(&world),
        PAGE,
        PLANE_BYTES,
        ROW_BYTES,
        u64::MAX / 4,
    );
    let mut rank1 = test_dp_ep_world_and_rank(
        1,
        Arc::clone(&world),
        PAGE,
        PLANE_BYTES,
        ROW_BYTES,
        u64::MAX / 4,
    );
    rank0.slot_lo = 0;
    rank0.slot_hi = (CACHED_N + 64) as i64;
    rank0.sync_shared_host_tier();
    rank1.sync_shared_host_tier();
    let boot = rank0.prefix_boot.clone().expect("boot");

    let make_origin = |tag: u64, seq: u64| -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&tag.to_le_bytes());
        out[8..16].copy_from_slice(&seq.to_le_bytes());
        out[16..24].copy_from_slice(&(tag.wrapping_mul(0x9e37_79b9_7f4a_7c15)).to_le_bytes());
        out[24..32].copy_from_slice(&(seq.wrapping_mul(0xbf58_476d_1ce4_e5b9)).to_le_bytes());
        out
    };

    // Deterministic conversation generator:
    // Shared 16-block system prompt + per-session unique blocks up to `blocks`.
    let make_tokens = |session: u32, blocks: usize| -> Vec<u32> {
        let mut toks = Vec::with_capacity(blocks * PAGE);
        for b in 0..blocks {
            for t in 0..PAGE {
                if b < SYS_BLOCKS {
                    toks.push(100 + (b * PAGE + t) as u32);
                } else {
                    toks.push(
                        10_000
                            + session
                                .wrapping_mul(265_443)
                                .wrapping_add((b * PAGE + t) as u32),
                    );
                }
            }
        }
        toks
    };

    let shared_img = Arc::new(
        HostImage::test_payload(
            vec![0x5Au8; PLANE_BYTES as usize + ROW_BYTES],
            vec![PLANE_BYTES],
            PAGE as u32,
            ROW_BYTES,
        )
        .expect("img"),
    );

    let make_meta = |toks: Vec<u32>, origin: [u8; 32], seq: u64, slot: i64, shared_head: bool| {
        let key = boot.key(toks, render);
        let pages = key.span() / PAGE;
        let chain = Arc::new(crate::session_cache::BlockChain::new(
            PAGE,
            key.domain_digest(),
            &key.prefix.tokens,
        ));
        test_cached_prefix(
            key,
            slot,
            (0..pages as i32).collect(),
            None,
            Some(origin),
            seq,
            Some(chain),
            Some(shared_head),
        )
    };

    // 1. Populate LOCAL_N records across diverse block lengths (16..=256).
    let mut session_origins: Vec<[u8; 32]> = Vec::with_capacity(LOCAL_N);
    let mut session_blocks: Vec<usize> = Vec::with_capacity(LOCAL_N);
    let mut seq_gen = 1u64;
    for i in 0..LOCAL_N {
        let blocks = SYS_BLOCKS + 1 + (i % 240); // 17..=256 blocks
        let toks = make_tokens(i as u32, blocks);
        let origin = make_origin(1, i as u64);
        let meta = make_meta(toks, origin, seq_gen, i as i64, false);
        seq_gen += 1;
        let rec = HostRecord {
            id: 0,
            origin,
            meta: stripped_meta(&meta, origin),
            image: Arc::clone(&shared_img),
            pages_kind: RecordPages::Full,
            backing_key: None,
            peer_sourced: false,
            session: None,
        };
        assert!(rank0.host_tier.insert_record(rec));
        session_origins.push(origin);
        session_blocks.push(blocks);
    }

    // Also add 1 shared system head at SYS_BLOCKS.
    {
        let toks = make_tokens(0, SYS_BLOCKS);
        let origin = make_origin(99, 0);
        let meta = make_meta(toks, origin, seq_gen, 999_999, true);
        seq_gen += 1;
        assert!(rank0.host_tier.insert_record(HostRecord {
            id: 0,
            origin,
            meta: stripped_meta(&meta, origin),
            image: Arc::clone(&shared_img),
            pages_kind: RecordPages::Full,
            backing_key: None,
            peer_sourced: false,
            session: None,
        }));
    }

    // Populate PEER_N shared peer candidates on rank1 and sync to rank0.
    for i in 0..PEER_N {
        let session = (LOCAL_N + i) as u32;
        let blocks = SYS_BLOCKS + 1 + (i % 240);
        let toks = make_tokens(session, blocks);
        let origin = make_origin(2, i as u64);
        let meta = make_meta(toks, origin, seq_gen, (LOCAL_N + i) as i64, false);
        seq_gen += 1;
        let bk = rank1.entry_backing_key(&meta, ROW_BYTES);
        let img = Arc::new(
            HostImage::test_payload(
                vec![0x5Bu8; blocks * PLANE_BYTES as usize + ROW_BYTES],
                vec![PLANE_BYTES],
                PAGE as u32,
                ROW_BYTES,
            )
            .expect("peer img"),
        );
        assert!(rank1.host_tier.insert_record(HostRecord {
            id: 0,
            origin,
            meta: stripped_meta(&meta, origin),
            image: img,
            pages_kind: RecordPages::Full,
            backing_key: bk,
            peer_sourced: false,
            session: None,
        }));
    }
    rank0.sync_shared_host_tier();
    assert_eq!(rank0.host_tier.shared_candidates.len(), PEER_N);

    // Bench 1: `has_parked_descendant` (1,000 queries: 500 hit, 500 miss).
    let mut desc_queries = Vec::with_capacity(1_000);
    for q in 0..500usize {
        let s = (q * 7) % LOCAL_N;
        let anc_blocks = (session_blocks[s] - 1).max(SYS_BLOCKS);
        let hit_toks = make_tokens(s as u32, anc_blocks);
        let hit_entry = make_meta(hit_toks, make_origin(3, q as u64), 1, 1, false);
        desc_queries.push(hit_entry);

        let miss_toks = make_tokens((LOCAL_N + PEER_N + q) as u32, SYS_BLOCKS + 8);
        let miss_entry = make_meta(miss_toks, make_origin(4, q as u64), 1, 1, false);
        desc_queries.push(miss_entry);
    }
    let t0 = Instant::now();
    let mut desc_hits = 0u64;
    for entry in &desc_queries {
        if rank0.host_tier.has_parked_descendant(entry) {
            desc_hits += 1;
        }
    }
    let desc_ns = t0.elapsed().as_nanos() as f64 / desc_queries.len() as f64;

    // Bench 2: `touch_origin` (1,000 promotions from middle/tail of LRU).
    let t0 = Instant::now();
    let mut touch_hits = 0u64;
    for q in 0..1_000usize {
        let idx = (q * 37) % LOCAL_N;
        if rank0.host_tier.touch_origin(session_origins[idx]) {
            touch_hits += 1;
        }
    }
    let touch_ns = t0.elapsed().as_nanos() as f64 / 1_000.0;

    // Bench 3: `select_best_host_candidate` (1,000 lookups on 256-block prompts:
    // 50% local deep hits, 25% peer deep hits, 25% system-head-only hits).
    struct LookupQuery {
        key: crate::prefix_cache::PackageIdentity,
        chain: crate::session_cache::BlockChain,
    }
    let mut lookup_queries = Vec::with_capacity(1_000);
    for q in 0..1_000usize {
        let toks = match q % 4 {
            0 | 1 => {
                let s = (q * 13) % LOCAL_N;
                make_tokens(s as u32, 256)
            }
            2 => {
                let s = LOCAL_N + ((q * 11) % PEER_N);
                make_tokens(s as u32, 256)
            }
            _ => make_tokens((LOCAL_N + PEER_N + 10_000 + q) as u32, 256),
        };
        let key = boot.key(toks, render);
        let chain =
            crate::session_cache::BlockChain::new(PAGE, key.domain_digest(), &key.prefix.tokens);
        lookup_queries.push(LookupQuery { key, chain });
    }
    let exact = rank0.prefix_exact(true);
    let t0 = Instant::now();
    let mut lookup_checksum = 0u64;
    for q in &lookup_queries {
        if let Some((span, _id, origin, _arm)) = rank0.select_best_host_candidate(
            &q.key,
            &q.key.prefix.tokens,
            &q.chain,
            0,
            ContinuationMode::Mtp,
            false,
            exact,
        ) {
            lookup_checksum = lookup_checksum
                .wrapping_add(span as u64)
                .wrapping_add(u64::from(origin[0]));
        }
    }
    let lookup_ns = t0.elapsed().as_nanos() as f64 / lookup_queries.len() as f64;

    // Bench 4: `insert_record` continuation churn (256 inserts superseding an existing ancestor).
    let mut churn_records = Vec::with_capacity(256);
    for i in 0..256usize {
        let s = (i * 15) % LOCAL_N;
        let next_blocks = session_blocks[s] + 2;
        let toks = make_tokens(s as u32, next_blocks);
        let origin = make_origin(5, i as u64);
        let meta = make_meta(toks, origin, seq_gen, (100_000 + i) as i64, false);
        seq_gen += 1;
        churn_records.push(HostRecord {
            id: 0,
            origin,
            meta: stripped_meta(&meta, origin),
            image: Arc::clone(&shared_img),
            pages_kind: RecordPages::Full,
            backing_key: None,
            peer_sourced: false,
            session: None,
        });
    }
    let dropped_before = rank0.host_tier.dropped;
    let t0 = Instant::now();
    for rec in churn_records {
        assert!(rank0.host_tier.insert_record(rec));
    }
    let insert_ns = t0.elapsed().as_nanos() as f64 / 256.0;
    let pruned_ancestors = rank0.host_tier.dropped - dropped_before;

    // Bench 5: `select_prepark_candidate` + `prune_orphaned_preparked` over `CACHED_N = 3,328`
    // resident entries (depth-4 chains) + 16 already-preparked top victims.
    let pool = ember_core::PagePool::new(CACHED_N * 4);
    for i in 0..CACHED_N {
        let chain_idx = i / 4;
        let depth = i % 4;
        let blocks = SYS_BLOCKS + 1 + depth;
        // First 64 chains use sessions whose longer turn is parked in host_tier.
        let session = if chain_idx < 64 {
            chain_idx as u32
        } else {
            (50_000 + chain_idx) as u32
        };
        let toks = make_tokens(session, blocks);
        let slot = i as i64;
        let seq = (i + 1) as u64;
        let mut entry = make_meta(toks, make_origin(6, seq), seq, slot, depth == 0);
        entry.host_origin = None;
        let pages_len = depth + 1;
        entry.lease = pool.lease(pages_len).ok();
        entry.stored_pages = pages_len;
        entry.page_count = pages_len;
        entry.pages = (0..pages_len).map(|p| (chain_idx * 4 + p) as i32).collect();
        entry.last_used = seq;
        entry.last_active_ms = 1_000 + seq;
        entry.link = Some(ChainLink {
            parent: (depth > 0).then_some(slot - 1),
            reply: false,
            stored_alloc: 1,
            stored_turns: (depth + 1) as u64,
            had_child: depth < 3,
            shared_or_forked: depth == 0,
            reused: depth == 0,
        });
        rank0.cached.push_back(entry);
    }
    rank0
        .resident_chain_index
        .ensure_synced(&rank0.cached, PAGE);
    // Mark first 16 eligible leaves as already preparked.
    for k in 0..MAX_PREPARKED_RECORDS {
        let leaf_idx = k * 4 + 3;
        let e = &rank0.cached[leaf_idx];
        let origin = rank0.entry_park_origin(e, ROW_BYTES).expect("origin");
        rank0.host_tier.push_preparked_with_slot(
            e.seq,
            e.slot,
            HostRecord {
                id: 0,
                origin,
                meta: stripped_meta(e, origin),
                image: Arc::clone(&shared_img),
                pages_kind: RecordPages::Full,
                backing_key: None,
                peer_sourced: false,
                session: None,
            },
        );
    }
    let t0 = Instant::now();
    let mut prepark_checksum = 0u64;
    for _ in 0..200 {
        rank0
            .host_tier
            .prune_orphaned_preparked_with_index(&rank0.cached, &rank0.resident_chain_index);
        if let Some((idx, origin)) = rank0.select_prepark_candidate(ROW_BYTES) {
            prepark_checksum = prepark_checksum
                .wrapping_add(idx as u64)
                .wrapping_add(u64::from(origin[0]));
        }
    }
    let prepark_ns = t0.elapsed().as_nanos() as f64 / 200.0;

    // Bench 6: `delta_base_for_park` + `find_compatible_resident_base_slot_fast` (500 calls).
    let t0 = Instant::now();
    let mut base_checksum = 0u64;
    for k in 0..500usize {
        let idx = ((k * 13) % (CACHED_N / 4)) * 4 + 3;
        let entry = &rank0.cached[idx];
        let origin = make_origin(7, k as u64);
        if let Some(RecordPages::Delta {
            base_span,
            base_pages,
            ..
        }) = rank0.delta_base_for_park(entry, origin, &[], ROW_BYTES)
        {
            base_checksum = base_checksum.wrapping_add(base_span as u64);
            if let Some(slot) =
                rank0.find_compatible_resident_base_slot_fast(entry, base_span, base_pages)
            {
                base_checksum = base_checksum.wrapping_add(slot as u64);
            }
        }
    }
    let base_ns = t0.elapsed().as_nanos() as f64 / 500.0;

    println!(
        "[host_tier_bench] has_parked_descendant={desc_ns:.1}ns (hits={desc_hits}) \
         touch_origin={touch_ns:.1}ns (hits={touch_hits}) \
         select_best={lookup_ns:.1}ns (ck={lookup_checksum}) \
         insert_churn={insert_ns:.1}ns (pruned={pruned_ancestors}) \
         prepark_step={prepark_ns:.1}ns (ck={prepark_checksum}) \
         delta_base={base_ns:.1}ns (ck={base_checksum})"
    );
}

#[test]
fn host_tier_radix_lru_and_prepark_10k_op_differential_oracle() {
    use crate::prefix_cache::ContinuationMode;
    use crate::serve::cache::prefix_eligible_with_tokens;

    const PAGE: usize = 4;
    const PLANE_BYTES: u64 = 64;
    const ROW_BYTES: usize = 32;
    const OPS: usize = 10_000;

    let render_a = RenderIdentity {
        style: 0,
        thinking: false,
    };
    let render_b = RenderIdentity {
        style: 1,
        thinking: true,
    };

    let world = test_dp_ep_world(2);
    let mut rank0 = test_dp_ep_world_and_rank(
        0,
        Arc::clone(&world),
        PAGE,
        PLANE_BYTES,
        ROW_BYTES,
        512 * 1024,
    );
    let mut rank1 = test_dp_ep_world_and_rank(
        1,
        Arc::clone(&world),
        PAGE,
        PLANE_BYTES,
        ROW_BYTES,
        512 * 1024,
    );
    rank0.slot_lo = 0;
    rank0.slot_hi = 128;
    rank0.sync_shared_host_tier();
    rank1.sync_shared_host_tier();
    let boot = rank0.prefix_boot.clone().expect("boot");

    let mut rng = 0x5EED_FACE_1234_ABCDu64;
    let mut next_u64 = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    // Build a diverse corpus covering:
    // - shared system prefix (2 blocks = 8 tokens) with multiple depths (2..6 blocks),
    // - partial trailing tokens (non-multiple-of-PAGE spans like 10, 14, 18),
    // - distinct render domains (`render_a`, `render_b`),
    // - both `StateArm::Dense` and `StateArm::Speculative`,
    // - both `reply = false` and `reply = true`,
    // - both `shared_or_forked = false` and `shared_or_forked = true`,
    // - both chained (`Some(BlockChain)`) and chainless (`None`) entries!
    let make_toks = |fam: u32, len: usize| -> Vec<u32> {
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            if fam < 12 && i < 8 {
                out.push(10 + i as u32);
            } else {
                out.push(500 + fam * 31 + i as u32);
            }
        }
        out
    };

    let make_meta = |toks: Vec<u32>,
                     origin: [u8; 32],
                     render: RenderIdentity,
                     arm: StateArm,
                     reply: bool,
                     shared_head: bool,
                     with_chain: bool,
                     seq: u64,
                     slot: i64| {
        let key = boot.key(toks, render);
        let pages = key.span() / PAGE;
        let chain = with_chain.then(|| {
            Arc::new(crate::session_cache::BlockChain::new(
                PAGE,
                key.domain_digest(),
                &key.prefix.tokens,
            ))
        });
        let mut cp = test_cached_prefix(
            key,
            slot,
            (0..pages as i32).collect(),
            None,
            Some(origin),
            seq,
            chain,
            Some(shared_head),
        );
        cp.arm = arm;
        if let Some(link) = cp.link.as_mut() {
            link.reply = reply;
        }
        cp
    };

    let make_img = |pages: usize| {
        Arc::new(
            HostImage::test_payload(
                vec![0x77u8; pages.max(1) * PLANE_BYTES as usize + ROW_BYTES],
                vec![PLANE_BYTES],
                PAGE as u32,
                ROW_BYTES,
            )
            .expect("img"),
        )
    };

    // Seed resident base checkpoints in `rank0.cached` for delta-base & prepark oracle checks.
    let pool = ember_core::PagePool::new(512);
    let base_toks = make_toks(0, 8);
    let base_origin = [0x01u8; 32];
    for c in 0..16usize {
        let toks = if c == 0 {
            base_toks.clone()
        } else {
            make_toks(c as u32, 8 + (c % 3) * 4)
        };
        let mut entry = make_meta(
            toks,
            if c == 0 {
                base_origin
            } else {
                [0x10u8 + c as u8; 32]
            },
            render_a,
            StateArm::Speculative,
            false,
            c < 4,
            c != 15, // include one chainless resident entry!
            (c + 1) as u64,
            c as i64,
        );
        let p = (entry.key.span() / PAGE).max(1);
        entry.lease = pool.lease(p).ok();
        entry.stored_pages = p;
        entry.page_count = p;
        entry.pages = (0..p as i32).map(|k| (c as i32) * 16 + k).collect();
        entry.last_used = (c + 1) as u64;
        entry.last_active_ms = 1_000 + c as u64;
        if (4..8).contains(&c) {
            entry.link.as_mut().unwrap().parent = Some(0);
            entry.pages[0] = rank0.cached[0].pages[0];
            entry.pages[1] = rank0.cached[0].pages[1];
        }
        rank0.cached.push_back(entry);
    }
    rank0
        .resident_chain_index
        .ensure_synced(&rank0.cached, PAGE);

    // Independent linear model mirroring `rank0.host_tier.records` MRU order.
    let mut expected_mru_origins: Vec<[u8; 32]> = Vec::new();
    let mut taken_for_rollback: Vec<HostRecord> = Vec::new();
    let mut seq = 100u64;
    let mut descendant_hits = 0usize;
    let mut descendant_misses = 0usize;
    let mut lookup_hits = 0usize;
    let mut base_hits = 0usize;

    let linear_descendant_oracle = |tier: &HostTier, entry: &CachedPrefix| -> bool {
        tier.records
            .iter()
            .any(|rec| is_strict_lineage_descendant(&rec.meta, entry))
            || tier.pending.iter().any(|t| {
                let m = match t {
                    PendingTicket::Queued(q) => &q.record.meta,
                    PendingTicket::Active(a) => &a.record.meta,
                };
                is_strict_lineage_descendant(m, entry)
            })
    };

    let linear_lookup_oracle = |serving: &Serving,
                                live: &crate::prefix_cache::PackageIdentity,
                                query: &[u32],
                                floor: usize,
                                exact: PrefixExact|
     -> Option<(usize, u64, [u8; 32], StateArm)> {
        let mut best: Option<(usize, u64, [u8; 32], StateArm)> = None;
        for (id, entry) in serving.host_candidates() {
            let span = entry.key.span();
            if span <= floor || span > query.len() {
                continue;
            }
            if let Ok(matched) = prefix_eligible_with_tokens(
                entry,
                live,
                query,
                query.len(),
                PAGE,
                ContinuationMode::Mtp,
                false,
                exact,
            ) {
                if let Some(origin) = entry.host_origin {
                    let bytes = serving.host_candidate_bytes(id).unwrap_or(0);
                    if !serving.host_tier.active_rate.worth_host_restore(
                        matched,
                        floor,
                        query.len(),
                        bytes,
                        false,
                    ) {
                        continue;
                    }
                    if best.is_none_or(|(b_span, ..)| matched >= b_span) {
                        best = Some((matched, id, origin, entry.arm));
                    }
                }
            }
        }
        best
    };

    for step in 0..OPS {
        let op = next_u64() % 10;
        let fam = (next_u64() % 18) as u32;
        let len = match next_u64() % 7 {
            0 => 8,
            1 => 10,
            2 => 12,
            3 => 14,
            4 => 16,
            5 => 20,
            _ => 24,
        };
        let render = if next_u64().is_multiple_of(5) {
            render_b
        } else {
            render_a
        };
        let arm = if next_u64().is_multiple_of(3) {
            StateArm::Dense
        } else {
            StateArm::Speculative
        };
        let reply = next_u64().is_multiple_of(4);
        let shared_head = next_u64().is_multiple_of(6);
        let with_chain = !next_u64().is_multiple_of(11);
        seq += 1;

        match op {
            0..=3 => {
                // Insert local record (possibly reusing an existing origin or superseding ancestors).
                let origin = if !expected_mru_origins.is_empty() && next_u64().is_multiple_of(7) {
                    expected_mru_origins[(next_u64() as usize) % expected_mru_origins.len()]
                } else {
                    let mut o = [0u8; 32];
                    o[..8].copy_from_slice(&seq.to_le_bytes());
                    o[8] = fam as u8;
                    o
                };
                let toks = make_toks(fam, len);
                let meta = make_meta(
                    toks,
                    origin,
                    render,
                    arm,
                    reply,
                    shared_head,
                    with_chain,
                    seq,
                    -1,
                );
                let pages = (len / PAGE).max(1);
                let rec = HostRecord {
                    id: 0,
                    origin,
                    meta: stripped_meta(&meta, origin),
                    image: make_img(pages),
                    pages_kind: RecordPages::Full,
                    backing_key: rank0.entry_backing_key(&meta, ROW_BYTES),
                    peer_sourced: false,
                    session: None,
                };
                let inserted = rank0.host_tier.insert_record(rec);
                expected_mru_origins = rank0.host_tier.records.iter().map(|r| r.origin).collect();
                if inserted && !reply {
                    let newest = &rank0.host_tier.records[0];
                    for existing in rank0.host_tier.records.iter().skip(1) {
                        let should_have_been_pruned = !existing.meta.is_shared_or_forked()
                            && newest.base_origin() != Some(existing.origin)
                            && !rank0.host_tier.has_delta_referencing(existing.origin)
                            && is_strict_lineage_descendant(&newest.meta, &existing.meta);
                        assert!(
                            !should_have_been_pruned,
                            "insert_record failed to prune strict ancestor at step {step}"
                        );
                    }
                }
            }
            4 => {
                // Insert peer record on rank1 and sync.
                let mut o = [0u8; 32];
                o[..8].copy_from_slice(&seq.to_le_bytes());
                o[8] = (fam + 100) as u8;
                let toks = make_toks(fam, len);
                let meta = make_meta(
                    toks,
                    o,
                    render,
                    arm,
                    reply,
                    shared_head,
                    with_chain,
                    seq,
                    -1,
                );
                let pages = (len / PAGE).max(1);
                let rec = HostRecord {
                    id: 0,
                    origin: o,
                    meta: stripped_meta(&meta, o),
                    image: make_img(pages),
                    pages_kind: RecordPages::Full,
                    backing_key: rank1.entry_backing_key(&meta, ROW_BYTES),
                    peer_sourced: false,
                    session: None,
                };
                let _ = rank1.host_tier.insert_record(rec);
                rank0.sync_shared_host_tier();
            }
            5 => {
                // `touch_origin` must move the MRU-most matching record to index 0.
                if !expected_mru_origins.is_empty() {
                    let pick = (next_u64() as usize) % expected_mru_origins.len();
                    let target_origin = expected_mru_origins[pick];
                    assert!(rank0.host_tier.touch_origin(target_origin));
                    let first_pos = expected_mru_origins
                        .iter()
                        .position(|&o| o == target_origin)
                        .unwrap();
                    let moved = expected_mru_origins.remove(first_pos);
                    expected_mru_origins.insert(0, moved);
                    let actual: Vec<[u8; 32]> =
                        rank0.host_tier.records.iter().map(|r| r.origin).collect();
                    assert_eq!(
                        actual, expected_mru_origins,
                        "touch_origin MRU order diverged at step {step}"
                    );
                }
            }
            6 => {
                // Take for restore and roll back later to exercise `insert_by_id_desc`
                // and `order_epoch` midpoint ordering.
                if !rank0.host_tier.records.is_empty() && taken_for_rollback.len() < 4 {
                    let idx = (next_u64() as usize) % rank0.host_tier.records.len();
                    if let Some(rec) = rank0.host_tier.take_for_restore(idx) {
                        taken_for_rollback.push(rec);
                        expected_mru_origins =
                            rank0.host_tier.records.iter().map(|r| r.origin).collect();
                    }
                } else if let Some(rec) = taken_for_rollback.pop() {
                    rank0.host_tier.rollback_restore(rec);
                    expected_mru_origins =
                        rank0.host_tier.records.iter().map(|r| r.origin).collect();
                }
            }
            7 => {
                // Verify `has_parked_descendant` bit-identical to linear oracle.
                let query_toks = make_toks(fam, len);
                let query_entry = make_meta(
                    query_toks, [0xEE; 32], render, arm, false, false, with_chain, seq, -1,
                );
                let got = rank0.host_tier.has_parked_descendant(&query_entry);
                let expected = linear_descendant_oracle(&rank0.host_tier, &query_entry);
                assert_eq!(
                    got, expected,
                    "has_parked_descendant diverged at step {step} (fam={fam}, len={len}, arm={arm:?}, with_chain={with_chain})"
                );
                if got {
                    descendant_hits += 1;
                } else {
                    descendant_misses += 1;
                }
            }
            8 => {
                // Verify `select_best_host_candidate` bit-identical to linear oracle
                // including equal-span MRU & local-vs-peer tie-breaking.
                let query_toks = make_toks(fam, len + 4);
                let live = boot.key(query_toks.clone(), render);
                let live_chain =
                    crate::session_cache::BlockChain::new(PAGE, live.domain_digest(), &query_toks);
                let floor = ((next_u64() as usize) % 3) * PAGE;
                let exact = rank0.prefix_exact(true);
                let got = rank0.select_best_host_candidate(
                    &live,
                    &query_toks,
                    &live_chain,
                    floor,
                    ContinuationMode::Mtp,
                    false,
                    exact,
                );
                let expected = linear_lookup_oracle(&rank0, &live, &query_toks, floor, exact);
                assert_eq!(
                    got, expected,
                    "select_best_host_candidate diverged at step {step} (fam={fam}, len={len}, floor={floor})"
                );
                if got.is_some() {
                    lookup_hits += 1;
                }
            }
            _ => {
                // Verify `find_compatible_resident_base_slot_fast` == linear
                // `find_compatible_resident_base_slot` AND `prune_orphaned_preparked_with_index`
                // stays synchronized across `cached` mutations.
                let query_toks = make_toks(fam % 8, 16);
                let meta = make_meta(
                    query_toks, [0xDD; 32], render_a, arm, false, false, with_chain, seq, -1,
                );
                let got = rank0.find_compatible_resident_base_slot_fast(&meta, 8, 2);
                let expected = find_compatible_resident_base_slot(&rank0.cached, &meta, 8, 2);
                assert_eq!(
                    got, expected,
                    "find_compatible_resident_base_slot_fast diverged at step {step}"
                );
                if got.is_some() {
                    base_hits += 1;
                }
                rank0.host_tier.prune_orphaned_preparked_with_index(
                    &rank0.cached,
                    &rank0.resident_chain_index,
                );
                let _ = rank0.select_prepark_candidate(ROW_BYTES);
            }
        }
    }

    // Verify `prune_orphaned_preparked_with_index`: keeps entries whose slot was
    // rekeyed (same `seq`), skips in O(1) when unchanged, and drops entries whose
    // `seq` leaves `cached`.
    {
        let e_rekey = &rank0.cached[1];
        let rekey_seq = e_rekey.seq;
        let rekey_slot = e_rekey.slot;
        let rekey_origin = [0xAA; 32];
        rank0.host_tier.push_preparked_with_slot(
            rekey_seq,
            rekey_slot,
            HostRecord {
                id: 0,
                origin: rekey_origin,
                meta: stripped_meta(e_rekey, rekey_origin),
                image: make_img(2),
                pages_kind: RecordPages::Full,
                backing_key: None,
                peer_sourced: false,
                session: None,
            },
        );
        let e_drop = &rank0.cached[2];
        let drop_seq = e_drop.seq;
        let drop_slot = e_drop.slot;
        let drop_origin = [0xBB; 32];
        rank0.host_tier.push_preparked_with_slot(
            drop_seq,
            drop_slot,
            HostRecord {
                id: 0,
                origin: drop_origin,
                meta: stripped_meta(e_drop, drop_origin),
                image: make_img(2),
                pages_kind: RecordPages::Full,
                backing_key: None,
                peer_sourced: false,
                session: None,
            },
        );
        // Rekey entry 1 to a new slot while preserving `seq`, and remove entry 2.
        rank0.cached[1].slot = 99;
        rank0.cached.remove(2);
        rank0
            .resident_chain_index
            .ensure_synced(&rank0.cached, PAGE);
        rank0
            .host_tier
            .prune_orphaned_preparked_with_index(&rank0.cached, &rank0.resident_chain_index);
        assert!(
            rank0.host_tier.has_preparked_seq(rekey_seq),
            "rekeyed resident entry keeping its seq must NOT be falsely pruned"
        );
        assert!(
            !rank0.host_tier.has_preparked_seq(drop_seq),
            "evicted resident entry must be pruned from preparked"
        );
    }

    // Drain any rolled-back records back in and verify final store invariants.
    while let Some(rec) = taken_for_rollback.pop() {
        rank0.host_tier.rollback_restore(rec);
    }
    assert!(
        descendant_hits > 10 && descendant_misses > 10,
        "fuzz oracle must cover both descendant hits and misses (hits={descendant_hits}, misses={descendant_misses})"
    );
    assert!(
        lookup_hits > 20 && base_hits > 10,
        "fuzz oracle must cover substantial lookup and base hits (lookup_hits={lookup_hits}, base_hits={base_hits})"
    );
}

#[test]
fn park_one_victim_declined_insert_leaves_claim_unpublished_and_emits_declined_event() {
    const PAGE: usize = 4;
    const PLANE_BYTES: u64 = 64;
    const ROW_BYTES: usize = 32;
    let render = RenderIdentity {
        style: 0,
        thinking: false,
    };

    let world = test_dp_ep_world(2);
    // Tiny bound (`1` byte) causes `insert_record` to decline when promoting
    // the pre-parked victim inside the real `Serving::park_one_victim` path.
    let mut rank0 =
        test_dp_ep_world_and_rank(0, Arc::clone(&world), PAGE, PLANE_BYTES, ROW_BYTES, 1);
    rank0.cache_events = crate::serve::cache_events::CacheEvents::new(true, None);
    rank0.slot_lo = 1;
    rank0.slot_hi = 8;
    if let Some(plan) = rank0.plan_override.as_mut() {
        plan.allocations.push(ember_core::plan::Allocation {
            name: "state_alloc".to_string(),
            va: 0x2000_0000,
            size: (8 * ROW_BYTES) as u64,
            declared: (8 * ROW_BYTES) as u64,
            storage: String::new(),
            extents: 1,
            stored: 0,
            arena: 0,
            memory: ember_core::manifest::Memory::Device,
        });
        if let Some(buf) = plan.buffers.iter_mut().find(|b| b.name == "state_pool") {
            buf.device = Some("state_alloc".to_string());
        }
    }
    rank0.host_tier.transfer = Some(
        HostTransfer::test_with_pinned_pool(
            &rank0.kv_planes,
            PAGE as u32,
            ROW_BYTES,
            4096,
            4096,
            8192,
        )
        .expect("test transfer"),
    );
    rank0.sync_shared_host_tier();
    let shared = rank0
        .host_tier
        .shared
        .clone()
        .expect("DP-EP shared host tier");

    let boot = rank0.prefix_boot.clone().expect("boot");
    let toks: Vec<u32> = (10..18).collect();
    let origin = [0xABu8; 32];
    let entry = test_cached_prefix(
        boot.key(toks, render),
        1,
        vec![0, 1],
        None,
        Some(origin),
        1,
        None,
        Some(false),
    );
    let bk = rank0.entry_backing_key(&entry, ROW_BYTES).expect("bk");
    let img = HostImage::test_payload(
        vec![0x5Au8; 2 * PLANE_BYTES as usize + ROW_BYTES],
        vec![PLANE_BYTES],
        PAGE as u32,
        ROW_BYTES,
    )
    .expect("img");
    rank0.host_tier.preparked.push_back(PreparkedEntry {
        seq: entry.seq,
        record: HostRecord {
            id: 0,
            origin,
            meta: stripped_meta(&entry, origin),
            image: Arc::new(img),
            pages_kind: RecordPages::Full,
            backing_key: Some(bk),
            peer_sourced: false,
            session: None,
        },
    });

    let mut burst_fence = ParkBurstFence::Pending;
    rank0
        .park_one_victim(&entry, &[], &mut burst_fence, true)
        .expect("park_one_victim must not error when insert_record declines");

    assert!(rank0.host_tier.records.is_empty());
    assert_eq!(rank0.host_tier.prepark_hits, 0);
    assert_eq!(
        shared.aborted_claims(),
        1,
        "real Serving::park_one_victim must leave PublishClaimGuard unpublished on decline"
    );
    let (events, _) = rank0.cache_events.take_maintenance();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].op, "park");
    assert_eq!(events[0].outcome, "declined");
}

#[test]
fn insert_record_prunes_indexed_ancestor_behind_superseded_chainless_delta() {
    const PAGE: usize = 4;
    const PLANE_BYTES: u64 = 64;
    const ROW_BYTES: usize = 32;

    let world = test_dp_ep_world(2);
    let mut rank0 = test_dp_ep_world_and_rank(0, world, PAGE, PLANE_BYTES, ROW_BYTES, 16 << 20);
    let boot = rank0.prefix_boot.clone().expect("boot");
    let render = RenderIdentity {
        style: 0,
        thinking: false,
    };

    let toks_a: Vec<u32> = (1..=8).collect();
    let toks_b: Vec<u32> = (1..=16).collect();
    let toks_c: Vec<u32> = (1..=24).collect();

    let key_a = boot.key(toks_a.clone(), render);
    let key_b = boot.key(toks_b.clone(), render);
    let key_c = boot.key(toks_c.clone(), render);
    let chain_a = Arc::new(crate::session_cache::BlockChain::new(
        PAGE,
        key_a.domain_digest(),
        &toks_a,
    ));
    let chain_c = Arc::new(crate::session_cache::BlockChain::new(
        PAGE,
        key_c.domain_digest(),
        &toks_c,
    ));

    let origin_a = [0x11u8; 32];
    let origin_b = [0x22u8; 32];
    let origin_c = [0x33u8; 32];

    let make_img = |pages: usize| {
        HostImage::test_payload(
            vec![0u8; pages * PLANE_BYTES as usize + ROW_BYTES],
            vec![PLANE_BYTES],
            PAGE as u32,
            ROW_BYTES,
        )
        .expect("img")
    };

    // Indexed Full ancestor A.
    let meta_a = test_cached_prefix(
        key_a,
        1,
        vec![0, 1],
        None,
        Some(origin_a),
        1,
        Some(chain_a),
        Some(false),
    );
    rank0
        .host_tier
        .test_insert_with_kind(origin_a, meta_a, make_img(2), RecordPages::Full, None);

    // Chainless Delta B referencing A (`chain = None`).
    let meta_b = test_cached_prefix(
        key_b,
        2,
        vec![0, 1, 2, 3],
        None,
        Some(origin_b),
        2,
        None,
        Some(false),
    );
    rank0.host_tier.test_insert_with_kind(
        origin_b,
        meta_b,
        make_img(2),
        RecordPages::Delta {
            base_origin: origin_a,
            base_span: 8,
            base_pages: 2,
        },
        None,
    );
    assert_eq!(rank0.host_tier.records.len(), 2);

    // Indexed Full descendant C supersedes both B and A: B must be removed first
    // so `has_delta_referencing(origin_a)` clears before A is checked.
    let meta_c = test_cached_prefix(
        key_c,
        3,
        vec![0, 1, 2, 3, 4, 5],
        None,
        Some(origin_c),
        3,
        Some(chain_c),
        Some(false),
    );
    assert!(rank0.host_tier.insert_record(HostRecord {
        id: 0,
        origin: origin_c,
        meta: meta_c,
        image: Arc::new(make_img(6)),
        pages_kind: RecordPages::Full,
        backing_key: None,
        peer_sourced: false,
        session: None,
    }));

    assert_eq!(
        rank0.host_tier.records.len(),
        1,
        "both chainless delta B and its indexed base ancestor A must be pruned immediately"
    );
    assert!(rank0.host_tier.records.has_origin(origin_c));
    assert!(!rank0.host_tier.records.has_origin(origin_b));
    assert!(!rank0.host_tier.records.has_origin(origin_a));
}

#[test]
fn find_resident_reattach_parent_indexed_matches_linear_with_unindexed_and_ties() {
    const PAGE: usize = 4;
    const PLANE_BYTES: u64 = 64;
    const ROW_BYTES: usize = 32;

    let world = test_dp_ep_world(2);
    let mut serving = test_dp_ep_world_and_rank(0, world, PAGE, PLANE_BYTES, ROW_BYTES, 16 << 20);
    let boot = serving.prefix_boot.clone().expect("boot");
    let pool = Arc::new(ember_core::PagePool::new(64));
    let render = RenderIdentity {
        style: 0,
        thinking: false,
    };

    let toks_full: Vec<u32> = (100..124).collect(); // 24 tokens = 6 pages
    let child_key = boot.key(toks_full.clone(), render);
    let child_chain =
        crate::session_cache::BlockChain::new(PAGE, child_key.domain_digest(), &toks_full);

    // Indexed shallow ancestor (2 pages, 8 tokens) at slot 10.
    let shallow_toks = toks_full[..8].to_vec();
    let shallow_key = boot.key(shallow_toks.clone(), render);
    let shallow_chain = Arc::new(crate::session_cache::BlockChain::new(
        PAGE,
        shallow_key.domain_digest(),
        &shallow_toks,
    ));
    let mut shallow = test_cached_prefix(
        shallow_key,
        10,
        vec![1, 2],
        Some(pool.lease(2).unwrap()),
        None,
        10,
        Some(shallow_chain),
        Some(false),
    );
    shallow.last_used = 50;

    // Two indexed deeper ancestors (4 pages, 16 tokens) with identical `(span, last_used, seq)`
    // so deque-order tie-breaking picks the earlier one (slot 20 over slot 21).
    let deep_toks = toks_full[..16].to_vec();
    let deep_key = boot.key(deep_toks.clone(), render);
    let deep_chain = Arc::new(crate::session_cache::BlockChain::new(
        PAGE,
        deep_key.domain_digest(),
        &deep_toks,
    ));
    let mut deep_first = test_cached_prefix(
        deep_key.clone(),
        20,
        vec![3, 4, 5, 6],
        Some(pool.lease(4).unwrap()),
        None,
        20,
        Some(Arc::clone(&deep_chain)),
        Some(false),
    );
    deep_first.last_used = 60;

    let mut deep_second = test_cached_prefix(
        deep_key,
        21,
        vec![7, 8, 9, 10],
        Some(pool.lease(4).unwrap()),
        None,
        20,
        Some(deep_chain),
        Some(false),
    );
    deep_second.last_used = 60;

    // Unindexed chainless ancestor (5 pages, 20 tokens) at slot 30 — deeper than slots 20/21.
    let chainless_toks = toks_full[..20].to_vec();
    let chainless_key = boot.key(chainless_toks, render);
    let mut chainless = test_cached_prefix(
        chainless_key,
        30,
        vec![11, 12, 13, 14, 15],
        Some(pool.lease(5).unwrap()),
        None,
        30,
        None,
        Some(false),
    );
    chainless.last_used = 70;

    serving.cached.push_back(shallow);
    serving.cached.push_back(deep_first);
    serving.cached.push_back(deep_second);
    serving.cached.push_back(chainless);

    // 1. Unindexed chainless ancestor (slot 30, 20 tokens) wins over indexed 16-token ancestors.
    assert_eq!(
        serving.find_resident_reattach_parent(
            &child_key,
            StateArm::Speculative,
            Some(&child_chain),
            6,
        ),
        Some((30, vec![11, 12, 13, 14, 15]))
    );

    // 2. Marking slot 30 ineligible falls back to indexed 16-token ancestors; tie picks slot 20.
    serving.cached[3].row_reuse_inflight = true;
    assert_eq!(
        serving.find_resident_reattach_parent(
            &child_key,
            StateArm::Speculative,
            Some(&child_chain),
            6,
        ),
        Some((20, vec![3, 4, 5, 6]))
    );

    // 3. Marking slot 20 ineligible falls back to slot 21.
    serving.cached[1].row_reuse_inflight = true;
    assert_eq!(
        serving.find_resident_reattach_parent(
            &child_key,
            StateArm::Speculative,
            Some(&child_chain),
            6,
        ),
        Some((21, vec![7, 8, 9, 10]))
    );

    // 4. Marking slot 21 ineligible descends to shallow block depth (slot 10).
    serving.cached[2].row_reuse_inflight = true;
    assert_eq!(
        serving.find_resident_reattach_parent(
            &child_key,
            StateArm::Speculative,
            Some(&child_chain),
            6,
        ),
        Some((10, vec![1, 2]))
    );
}

#[test]
fn find_resident_reattach_parent_finds_indexed_parent_in_mixed_render_domain_ring() {
    const PAGE: usize = 4;
    const PLANE_BYTES: u64 = 64;
    const ROW_BYTES: usize = 32;

    let world = test_dp_ep_world(2);
    let mut serving = test_dp_ep_world_and_rank(0, world, PAGE, PLANE_BYTES, ROW_BYTES, 16 << 20);
    let boot = serving.prefix_boot.clone().expect("boot");
    let pool = Arc::new(ember_core::PagePool::new(64));
    let render_plain = RenderIdentity {
        style: 0,
        thinking: false,
    };
    let render_think = RenderIdentity {
        style: 0,
        thinking: true,
    };

    // Identical token sequence under two different RenderIdentity domains
    // (`thinking = false` for tool-constrained turns vs `thinking = true` for
    // normal thinking turns), causing `ResidentChainIndex::cached_domain` to
    // become `None`.
    let toks_full: Vec<u32> = (200..224).collect(); // 24 tokens = 6 pages
    let parent_toks = toks_full[..16].to_vec(); // 16 tokens = 4 pages

    let plain_parent_key = boot.key(parent_toks.clone(), render_plain);
    let plain_parent_chain = Arc::new(crate::session_cache::BlockChain::new(
        PAGE,
        plain_parent_key.domain_digest(),
        &parent_toks,
    ));
    let mut plain_parent = test_cached_prefix(
        plain_parent_key,
        40,
        vec![1, 2, 3, 4],
        Some(pool.lease(4).unwrap()),
        None,
        40,
        Some(plain_parent_chain),
        Some(false),
    );
    plain_parent.last_used = 100;

    let think_parent_key = boot.key(parent_toks.clone(), render_think);
    let think_parent_chain = Arc::new(crate::session_cache::BlockChain::new(
        PAGE,
        think_parent_key.domain_digest(),
        &parent_toks,
    ));
    let mut think_parent = test_cached_prefix(
        think_parent_key,
        41,
        vec![5, 6, 7, 8],
        Some(pool.lease(4).unwrap()),
        None,
        41,
        Some(think_parent_chain),
        Some(false),
    );
    think_parent.last_used = 101;

    serving.cached.push_back(plain_parent);
    serving.cached.push_back(think_parent);

    // Lookup in `thinking = false` domain must find slot 40 (never cross-match 41).
    let plain_child_key = boot.key(toks_full.clone(), render_plain);
    let plain_child_chain =
        crate::session_cache::BlockChain::new(PAGE, plain_child_key.domain_digest(), &toks_full);
    assert_eq!(
        serving.find_resident_reattach_parent(
            &plain_child_key,
            StateArm::Speculative,
            Some(&plain_child_chain),
            6,
        ),
        Some((40, vec![1, 2, 3, 4]))
    );

    // Lookup in `thinking = true` domain must find slot 41 (never cross-match 40).
    let think_child_key = boot.key(toks_full.clone(), render_think);
    let think_child_chain =
        crate::session_cache::BlockChain::new(PAGE, think_child_key.domain_digest(), &toks_full);
    assert_eq!(
        serving.find_resident_reattach_parent(
            &think_child_key,
            StateArm::Speculative,
            Some(&think_child_chain),
            6,
        ),
        Some((41, vec![5, 6, 7, 8]))
    );
}

#[test]
fn prune_orphaned_preparked_handles_unsynced_index_batch_evictions_and_rekeys() {
    const PAGE: usize = 4;
    const PLANE_BYTES: u64 = 64;
    const ROW_BYTES: usize = 32;

    let world = test_dp_ep_world(2);
    let mut fast_srv = test_dp_ep_world_and_rank(
        0,
        Arc::clone(&world),
        PAGE,
        PLANE_BYTES,
        ROW_BYTES,
        16 << 20,
    );
    let mut oracle_srv =
        test_dp_ep_world_and_rank(1, world, PAGE, PLANE_BYTES, ROW_BYTES, 16 << 20);
    let boot = fast_srv.prefix_boot.clone().expect("boot");
    let render = RenderIdentity {
        style: 0,
        thinking: false,
    };
    let pool = Arc::new(ember_core::PagePool::new(2_048));
    let shared_img = Arc::new(
        HostImage::test_payload(
            vec![0x5Au8; 2 * PLANE_BYTES as usize + ROW_BYTES],
            vec![PLANE_BYTES],
            PAGE as u32,
            ROW_BYTES,
        )
        .expect("img"),
    );

    let make_pair_entry = |slot: i64, seq: u64| {
        let toks: Vec<u32> = (0..8u32).map(|k| (seq as u32) * 16 + k).collect();
        let key = boot.key(toks.clone(), render);
        let chain = Arc::new(crate::session_cache::BlockChain::new(
            PAGE,
            key.domain_digest(),
            &toks,
        ));
        test_cached_prefix(
            key,
            slot,
            vec![(slot * 2) as i32, (slot * 2 + 1) as i32],
            Some(pool.lease(2).expect("lease")),
            None,
            seq,
            Some(chain),
            Some(false),
        )
    };

    for i in 1..=96i64 {
        let seq = 100 + i as u64;
        fast_srv.cached.push_back(make_pair_entry(i, seq));
        oracle_srv.cached.push_back(make_pair_entry(i, seq));
    }

    // Seed 32 preparked entries across slots 1..=32.
    for i in 0..32usize {
        let e = &fast_srv.cached[i];
        let mut origin = [0u8; 32];
        origin[..8].copy_from_slice(&e.seq.to_le_bytes());
        let make_rec = || HostRecord {
            id: 0,
            origin,
            meta: stripped_meta(e, origin),
            image: Arc::clone(&shared_img),
            pages_kind: RecordPages::Full,
            backing_key: None,
            peer_sourced: false,
            session: None,
        };
        fast_srv
            .host_tier
            .push_preparked_with_slot(e.seq, e.slot, make_rec());
        oracle_srv
            .host_tier
            .push_preparked_with_slot(e.seq, e.slot, make_rec());
    }

    // 1. Leave `resident_chain_index` UNSYNCED after a batch eviction (even seqs
    //    removed) + rekey (odd seqs < 16 moved to slots 500+), exercising the
    //    O(R + P) lazy `seq_to_slot` map path across multiple misses.
    for srv in [&mut fast_srv, &mut oracle_srv] {
        srv.cached.retain(|e| e.seq % 2 == 1 || e.seq > 132);
        for e in srv.cached.iter_mut() {
            if e.seq <= 116 {
                e.slot += 500;
            }
        }
    }
    assert!(
        !fast_srv
            .resident_chain_index
            .is_synced_to_ring(&fast_srv.cached),
        "test must exercise unsynced index fallback"
    );
    fast_srv
        .host_tier
        .prune_orphaned_preparked_with_index(&fast_srv.cached, &fast_srv.resident_chain_index);
    oracle_srv
        .host_tier
        .prune_orphaned_preparked(&oracle_srv.cached);

    let fast_seqs: Vec<u64> = fast_srv.host_tier.preparked.iter().map(|p| p.seq).collect();
    let oracle_seqs: Vec<u64> = oracle_srv
        .host_tier
        .preparked
        .iter()
        .map(|p| p.seq)
        .collect();
    assert_eq!(fast_seqs, oracle_seqs);
    assert_eq!(fast_seqs.len(), 16);
    for &seq in &fast_seqs {
        let expected_slot = fast_srv
            .cached
            .iter()
            .find(|e| e.seq == seq)
            .expect("surviving entry")
            .slot;
        assert_eq!(
            fast_srv.host_tier.preparked_slot_hints.get(&seq).copied(),
            Some(expected_slot),
            "lazy seq_to_slot map must refresh slot hint for rekeyed seq {seq}"
        );
    }

    // 2. Sync index, then evict ONLY the single trailing preparked entry
    //    (`idx + 1 == preparked.len()` zero-alloc single-find path) and verify
    //    bit-identical pruning.
    let last_seq = *fast_seqs.last().expect("non-empty preparked");
    for srv in [&mut fast_srv, &mut oracle_srv] {
        srv.cached.retain(|e| e.seq != last_seq);
    }
    fast_srv
        .resident_chain_index
        .ensure_synced(&fast_srv.cached, PAGE);
    fast_srv
        .host_tier
        .prune_orphaned_preparked_with_index(&fast_srv.cached, &fast_srv.resident_chain_index);
    oracle_srv
        .host_tier
        .prune_orphaned_preparked(&oracle_srv.cached);
    let fast_after: Vec<u64> = fast_srv.host_tier.preparked.iter().map(|p| p.seq).collect();
    let oracle_after: Vec<u64> = oracle_srv
        .host_tier
        .preparked
        .iter()
        .map(|p| p.seq)
        .collect();
    assert_eq!(fast_after, oracle_after);
    assert!(!fast_after.contains(&last_seq));
    assert_eq!(fast_after.len(), 15);
}
