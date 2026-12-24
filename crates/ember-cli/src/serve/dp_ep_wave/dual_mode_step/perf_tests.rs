use super::transfer_index::*;
use super::*;
use crate::dual_mode::runtime::{DualModeWorldState, NarrowHeadKey};
use crate::dual_mode::DualModePolicy;
use crate::prefix_cache::{PackageIdentity, PrefixIdentity, RenderIdentity, StateArm};
use crate::serve::CachedPrefix;
use ember_core::PagePool;

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

fn make_cached(
    slot: i64,
    seq: u64,
    last_used: u64,
    pages: Vec<i32>,
    page_base: i64,
    stored_pages: usize,
    lease: Option<ember_core::PageLease>,
    parent: Option<i64>,
    reply: bool,
) -> CachedPrefix {
    let tokens: Vec<u32> = (0..32u32)
        .map(|k| (seq as u32).wrapping_mul(64) + k)
        .collect();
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
        page_base,
        pages,
        lease,
        stored_pages,
        page_count: stored_pages.max(1),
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
        link: Some(crate::serve::ChainLink {
            parent,
            reply,
            stored_alloc: seq,
            stored_turns: seq,
            had_child: false,
            shared_or_forked: false,
            reused: false,
        }),
    }
}

fn make_live(pages: Vec<i32>, done: bool) -> (Live, std::net::TcpStream) {
    let (conn, client) = crate::serve::tests::deferred_pair();
    let mut live = crate::serve::tests::test_live(conn);
    live.pages = pages;
    live.done = done;
    (live, client)
}

fn legacy_collect_transfer_protected_pages(
    serving: &Serving,
    lives: &[Live],
    epoch: &DualModeEpochState,
    extra_pages: &[u32],
) -> BTreeSet<u32> {
    let mut protected_pages = BTreeSet::new();
    for lane in lives {
        if lane.done {
            continue;
        }
        for &p in &lane.pages {
            if let Ok(pid) = u32::try_from(p) {
                protected_pages.insert(pid);
            }
        }
    }
    for mirror in epoch.mirrors.values() {
        for &p in &mirror.pages {
            if let Ok(pid) = u32::try_from(p) {
                protected_pages.insert(pid);
            }
        }
    }
    for &pid in extra_pages {
        protected_pages.insert(pid);
    }
    protected_pages.extend(serving.peer_block_cache.all_page_ids());
    for entry in &serving.cached {
        if !entry.pages.is_empty() {
            for &p in &entry.pages {
                if let Ok(pid) = u32::try_from(p) {
                    protected_pages.insert(pid);
                }
            }
        } else if entry.stored_pages > 0 {
            for i in 0..entry.stored_pages {
                if let Ok(pid) = u32::try_from(entry.page_base + i as i64) {
                    protected_pages.insert(pid);
                }
            }
        }
    }
    protected_pages
}

fn legacy_alloc_transfer_snapshot_row(
    serving: &mut Serving,
    lives: &[Live],
    epoch: &mut DualModeEpochState,
    extra_pages: &[u32],
    state_pool_rows: Option<usize>,
) -> Result<usize> {
    anyhow::ensure!(
        serving.has_snapshot_ring(),
        "dual-mode snapshot-sealed transfer requires an active snapshot ring [{}..={}]",
        serving.slot_lo,
        serving.slot_hi
    );
    let live_end = serving.live_state_slot(serving.max_batch as i64);
    let ring_lo = serving.slot_lo.max(live_end);
    let ring_hi = match state_pool_rows {
        Some(rows) if rows > 0 => serving.slot_hi.min((rows - 1) as i64),
        _ => serving.slot_hi,
    };
    anyhow::ensure!(
        ring_lo > 0 && ring_lo <= ring_hi,
        "dual-mode transfer snapshot ring [{ring_lo}..={ring_hi}] is empty \
         (slot_lo={}, slot_hi={}, live_end={live_end}, state_pool_rows={state_pool_rows:?})",
        serving.slot_lo,
        serving.slot_hi
    );

    let has_aliases = !serving.snapshot_pages.iter().all(std::ops::Range::is_empty);
    let alias_guard = has_aliases.then(|| {
        let protected = legacy_collect_transfer_protected_pages(serving, lives, epoch, extra_pages);
        (
            serving.snapshot_row_lo,
            serving.snapshot_pages.clone(),
            protected,
        )
    });
    let row_alias_safe = |row: i64| -> bool {
        match &alias_guard {
            Some((row_lo, aliases, protected)) => {
                match crate::serve::pages::snapshot_alias_at(*row_lo, aliases, row) {
                    Some(alias) => protected.range(alias.start..alias.end).next().is_none(),
                    None => true,
                }
            }
            None => true,
        }
    };

    let mut chosen = (ring_lo..=ring_hi).find(|&row| {
        !serving.reserved_snapshots.contains(&row)
            && !serving.cached.iter().any(|e| e.slot == row)
            && row_alias_safe(row)
    });
    let mut cached_mutated = false;

    if chosen.is_none() {
        let pinned_slots: BTreeSet<i64> = serving
            .cached
            .iter()
            .filter(|e| e.in_use || e.shared_readers > 0 || e.row_reuse_inflight)
            .map(|e| e.slot)
            .collect();

        let before_demote = serving.cached.len();
        if let Some(demoted_row) = serving.demote_for_room_in(ring_lo, ring_hi, |row| {
            !pinned_slots.contains(&row) && row_alias_safe(row)
        }) {
            cached_mutated = true;
            if !serving.reserved_snapshots.contains(&demoted_row)
                && !serving.cached.iter().any(|e| e.slot == demoted_row)
                && row_alias_safe(demoted_row)
            {
                chosen = Some(demoted_row);
            }
        } else if serving.cached.len() != before_demote {
            cached_mutated = true;
        }

        if chosen.is_none() {
            let before = serving.cached.len();
            let mut cursor = ring_lo;
            let mut released = Vec::new();
            let mut victims = Vec::new();
            let reclaimed = crate::serve::pages::allocate_snapshot_slot_where_releasing(
                ring_lo,
                ring_hi,
                &mut cursor,
                &mut serving.cached,
                &mut serving.reserved_snapshots,
                |row| !pinned_slots.contains(&row) && row_alias_safe(row),
                &mut released,
                &mut victims,
            );
            let removed = before.saturating_sub(serving.cached.len());
            if !victims.is_empty() || !released.is_empty() || removed > 0 {
                cached_mutated = true;
            }
            serving.note_reply_releases(&victims, "ring");
            serving.note_reply_releases(&released, "ring");
            serving.park_policy_victims(&mut victims);
            serving.clear_released_entries_caused(victims, "dual-mode-transfer");
            serving.clear_released_entries_caused(released, "dual-mode-transfer");
            if removed > 0 {
                serving.prefix_hook.invalidated(removed as u64);
            }
            chosen = reclaimed;
        }
    }

    if cached_mutated {
        serving.sync_parked_checkpoints_to_dual_mode(epoch);
    }

    let row = chosen.with_context(|| {
        let protected_count = alias_guard.as_ref().map_or_else(
            || legacy_collect_transfer_protected_pages(serving, lives, epoch, extra_pages).len(),
            |(_, _, protected)| protected.len(),
        );
        format!(
            "no conflict-free transfer snapshot row available in [{ring_lo}..={ring_hi}] \
             (reserved={}, cached={}, protected_pages={protected_count})",
            serving.reserved_snapshots.len(),
            serving.cached.len(),
        )
    })?;
    serving.reserved_snapshots.insert(row);
    usize::try_from(row).context("transfer snapshot row overflows usize")
}

fn legacy_unique_active_lane_pages(lives: &[Live]) -> usize {
    lives
        .iter()
        .filter(|l| !l.done && !l.host_return_pending())
        .flat_map(|l| l.pages.iter().copied().filter(|&p| p >= 0))
        .collect::<std::collections::HashSet<i32>>()
        .len()
}

fn build_transfer_fixture(
    rng: &mut SplitMix64,
    ring_lo: i64,
    ring_span: usize,
    alias_base: u32,
    alias_stride: u32,
    alias_width: u32,
    cached_fill: usize,
) -> (
    Serving,
    Vec<Live>,
    Vec<std::net::TcpStream>,
    DualModeEpochState,
    Vec<u32>,
) {
    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let mut serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens: 16,
            ..Default::default()
        },
        0,
        &world,
    );
    serving.page_tokens = 16;
    serving.max_batch = 64;
    serving.state_block_rows = 1;
    serving.slot_lo = ring_lo;
    serving.slot_hi = ring_lo + ring_span as i64 - 1;
    serving.snapshot_row_lo = ring_lo - 2;
    serving.snapshot_pages = (0..ring_span + 4)
        .map(|i| {
            if i % 7 == 0 {
                0..0
            } else {
                let s = alias_base + (i as u32) * alias_stride;
                s..(s + alias_width)
            }
        })
        .collect();

    let mut lives = Vec::new();
    let mut clients = Vec::new();
    for lane_idx in 0..16 {
        let done = lane_idx % 5 == 0;
        let mut pages = vec![-1];
        for _ in 0..6 {
            let p = if rng.next_usize(3) == 0 {
                (alias_base + rng.next_usize((ring_span * alias_stride as usize).max(1)) as u32)
                    as i32
            } else {
                rng.next_usize(50_000) as i32
            };
            pages.push(p);
        }
        let (live, client) = make_live(pages, done);
        lives.push(live);
        clients.push(client);
    }

    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 24,
    )));
    let mut epoch = DualModeEpochState::new(dm, NarrowGraphMenu::default());
    epoch.mirrors.insert(
        77,
        LiveMirror {
            state_slot: 1,
            generation: 1,
            ids: Arc::new(vec![1, 2, 3]),
            sampling: Default::default(),
            budget: 8,
            eos_count: 0,
            consumed_tokens: 0,
            pending_token: -1,
            pages: vec![-2, (alias_base + alias_stride * 3) as i32, 42],
            page_leases: vec![None, None, None],
            pinned_blocks: Vec::new(),
            prompt_blocks: Arc::from([]),
            block_digests: Vec::new(),
            grammar_mask: None,
        },
    );

    let mut extra_pages = Vec::new();
    for _ in 0..8 {
        extra_pages
            .push(alias_base + rng.next_usize((ring_span * alias_stride as usize).max(1)) as u32);
    }
    serving
        .peer_block_cache
        .insert([1u8; 16], alias_base + alias_stride * 5, None);

    let mut seq = 1u64;
    for i in 0..cached_fill.min(ring_span) {
        let slot = ring_lo + ((i * 13 + rng.next_usize(3)) % ring_span) as i64;
        if serving.cached.iter().any(|e| e.slot == slot) {
            continue;
        }
        let use_contiguous = i % 3 == 0;
        let (pages, page_base, stored_pages) = if use_contiguous {
            let base = if i % 9 == 0 {
                -3i64
            } else if i % 6 == 0 {
                i64::from(alias_base) + (i as i64) * i64::from(alias_stride)
            } else {
                100 + (i as i64) * 4
            };
            (Vec::new(), base, 5)
        } else {
            let p = if i % 5 == 0 {
                (alias_base + (i as u32) * alias_stride) as i32
            } else {
                200 + i as i32
            };
            (vec![p, p + 1], 0, 2)
        };
        let mut entry = make_cached(
            slot,
            seq,
            seq * 7,
            pages,
            page_base,
            stored_pages,
            None,
            None,
            i % 4 == 0,
        );
        match i % 11 {
            0 => entry.in_use = true,
            1 => entry.shared_readers = 1,
            2 => entry.row_reuse_inflight = true,
            _ => {}
        }
        serving.cached.push_back(entry);
        seq += 1;
    }

    for _ in 0..4 {
        let r = ring_lo + rng.next_usize(ring_span) as i64;
        serving.reserved_snapshots.insert(r);
    }

    (serving, lives, clients, epoch, extra_pages)
}

#[test]
fn bitset_range_helpers_match_scalar_oracle_across_word_boundaries() {
    for &start in &[0usize, 1, 62, 63, 64, 65, 127, 128, 129, 191, 192] {
        for &end in &[start, start + 1, start + 2, 63, 64, 65, 128, 130, 192, 200] {
            if end < start {
                continue;
            }
            let mut bits = [0u64; 4];
            let mut oracle = [false; 256];
            bitset_set_range(&mut bits, start, end);
            for slot in &mut oracle[start..end] {
                *slot = true;
            }
            for i in 0..256 {
                let got = (bits[i >> 6] & (1u64 << (i & 63))) != 0;
                assert_eq!(got, oracle[i], "set mismatch at bit {i} for {start}..{end}");
            }
            for q_start in [
                0usize,
                1,
                63,
                64,
                65,
                127,
                128,
                191,
                start.saturating_sub(1),
                start,
                end,
            ] {
                for q_end in [q_start, q_start + 1, 64, 65, 128, 192, end.min(255), 200] {
                    if q_end < q_start || q_end > 256 {
                        continue;
                    }
                    let expected = oracle[q_start..q_end].iter().any(|&b| b);
                    let got = bitset_any_set_in_range(&bits, q_start, q_end);
                    assert_eq!(
                        got, expected,
                        "any mismatch for set={start}..{end}, query={q_start}..{q_end}"
                    );
                }
            }
        }
    }
}

#[test]
fn alloc_dual_mode_transfer_snapshot_row_matches_legacy_oracle_across_dense_batch_and_sparse() {
    // 1. Multi-seed dense + reclamation + exhaustion parity for BOTH single-call and batch-cached paths.
    for seed in 1u64..=24 {
        let mut rng_a = SplitMix64::new(seed * 0x1000_0003);
        let mut rng_b = SplitMix64::new(seed * 0x1000_0003);
        let mut rng_c = SplitMix64::new(seed * 0x1000_0003);
        let ring_span = 32 + (seed as usize % 48);
        let cached_fill = if seed % 3 == 0 {
            ring_span
        } else {
            (ring_span * 3) / 4
        };
        let (mut s_legacy, lives_a, _ca, mut ep_a, extra_a) =
            build_transfer_fixture(&mut rng_a, 65, ring_span, 90_000, 4, 3, cached_fill);
        let (mut s_single, lives_b, _cb, mut ep_b, extra_b) =
            build_transfer_fixture(&mut rng_b, 65, ring_span, 90_000, 4, 3, cached_fill);
        let (mut s_batch, lives_c, _cc, mut ep_c, extra_c) =
            build_transfer_fixture(&mut rng_c, 65, ring_span, 90_000, 4, 3, cached_fill);

        let mut batch_cache: Option<TransferRowBatchCache> = None;
        for step in 0..(ring_span + 6) {
            let r_leg = legacy_alloc_transfer_snapshot_row(
                &mut s_legacy,
                &lives_a,
                &mut ep_a,
                &extra_a,
                Some(65 + ring_span),
            );
            let r_sin = s_single.alloc_dual_mode_transfer_snapshot_row(
                &lives_b,
                &mut ep_b,
                &extra_b,
                Some(65 + ring_span),
            );
            let r_bat = s_batch.alloc_dual_mode_transfer_snapshot_row_with_cache(
                &lives_c,
                &mut ep_c,
                &extra_c,
                Some(65 + ring_span),
                Some(&mut batch_cache),
            );
            match (&r_leg, &r_sin, &r_bat) {
                (Ok(a), Ok(b), Ok(c)) => {
                    assert_eq!((a, b, c), (a, a, a), "seed={seed} step={step}");
                }
                (Err(ea), Err(eb), Err(ec)) => {
                    assert_eq!(
                        format!("{ea:#}"),
                        format!("{eb:#}"),
                        "single err seed={seed}"
                    );
                    assert_eq!(
                        format!("{ea:#}"),
                        format!("{ec:#}"),
                        "batch err seed={seed}"
                    );
                    break;
                }
                _ => panic!(
                    "seed={seed} step={step}: mismatch leg={r_leg:?} sin={r_sin:?} bat={r_bat:?}"
                ),
            }
            assert_eq!(s_legacy.reserved_snapshots, s_single.reserved_snapshots);
            assert_eq!(s_legacy.reserved_snapshots, s_batch.reserved_snapshots);
            assert_eq!(s_legacy.cached.len(), s_single.cached.len());
            assert_eq!(s_legacy.cached.len(), s_batch.cached.len());
        }
    }

    // 2. Sparse alias page-span fallback (`page_span > TRANSFER_ALIAS_PAGE_DENSE_LIMIT`).
    {
        let mut rng_a = SplitMix64::new(0xBEEF);
        let mut rng_b = SplitMix64::new(0xBEEF);
        let (mut s_leg, lives_a, _ca, mut ep_a, mut extra_a) =
            build_transfer_fixture(&mut rng_a, 65, 8, 100, 100_000, 10, 2);
        let (mut s_opt, lives_b, _cb, mut ep_b, mut extra_b) =
            build_transfer_fixture(&mut rng_b, 65, 8, 100, 100_000, 10, 2);
        extra_a.push(100_105);
        extra_b.push(100_105);
        for _ in 0..10 {
            let a = legacy_alloc_transfer_snapshot_row(
                &mut s_leg,
                &lives_a,
                &mut ep_a,
                &extra_a,
                Some(73),
            );
            let b = s_opt.alloc_dual_mode_transfer_snapshot_row(
                &lives_b,
                &mut ep_b,
                &extra_b,
                Some(73),
            );
            assert_eq!(a.ok(), b.ok());
        }
    }

    // 3. Sparse ring-span fallback (`ring_span > TRANSFER_RING_DENSE_LIMIT`).
    {
        let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
        let mk = || {
            let mut s = crate::serve::sim4::sim::sim_serving(
                &crate::serve::sim4::sim::SimConfig::default(),
                0,
                &world,
            );
            s.max_batch = 64;
            s.state_block_rows = 1;
            s.slot_lo = 65;
            s.slot_hi = 65 + TRANSFER_RING_DENSE_LIMIT as i64 + 10;
            s.snapshot_row_lo = 65;
            s.snapshot_pages = vec![500..504, 600..604, 700..704];
            s.reserved_snapshots.insert(65);
            let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
                4, 24,
            )));
            let ep = DualModeEpochState::new(dm, NarrowGraphMenu::default());
            (s, ep)
        };
        let (mut s_leg, mut ep_leg) = mk();
        let (mut s_opt, mut ep_opt) = mk();
        let a = legacy_alloc_transfer_snapshot_row(&mut s_leg, &[], &mut ep_leg, &[602], None)
            .expect("legacy sparse ring");
        let b = s_opt
            .alloc_dual_mode_transfer_snapshot_row(&[], &mut ep_opt, &[602], None)
            .expect("opt sparse ring");
        assert_eq!(a, 67);
        assert_eq!(b, 67);
    }
}

#[test]
fn alloc_dual_mode_transfer_snapshot_row_heap_bitset_ring_matches_legacy_oracle() {
    // Exercise `SmallBitset::Heap` (`4_097..=TRANSFER_RING_DENSE_LIMIT`): direct bitset
    // boundary checks, single-call + batch-cached free-row scan past bit 4,096, reclamation
    // through Heap alias/pinned predicates, exhaustion, and `LivePhysicalSlotIndex::Heap`.
    let ring_lo = 65i64;
    let ring_span = INLINE_BITSET_WORDS * 64 + 104; // 4,200 rows -> 66 u64 words (Heap)
    assert!(ring_span > INLINE_BITSET_WORDS * 64 && ring_span <= TRANSFER_RING_DENSE_LIMIT);

    // 1. Direct `SmallBitset::Heap` operations across the 4,096-bit boundary and tail partial word.
    let mut bs = SmallBitset::new(ring_span);
    assert!(matches!(bs, SmallBitset::Heap(_)));
    for idx in 0..ring_span {
        if idx != 4_095 && idx != 4_096 && idx != ring_span - 1 {
            bs.set(idx);
        }
    }
    assert!(!bs.contains(4_095));
    assert!(!bs.contains(4_096));
    assert!(!bs.contains(ring_span - 1));
    assert!(bs.contains(4_094));
    assert_eq!(bs.first_clear_from(0, ring_span), Some(4_095));
    bs.set(4_095);
    assert_eq!(bs.first_clear_from(63, ring_span), Some(4_096));
    bs.set(4_096);
    assert_eq!(bs.first_clear_from(64, ring_span), Some(ring_span - 1));
    bs.set(ring_span - 1);
    assert_eq!(bs.first_clear_from(0, ring_span), None);

    // 2. Differential parity against `legacy_alloc_transfer_snapshot_row` on a 4,200-row ring.
    let mk_heap_ring = || {
        let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
        let mut s = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens: 16,
                ..Default::default()
            },
            0,
            &world,
        );
        s.page_tokens = 16;
        s.max_batch = 64;
        s.state_block_rows = 1;
        s.slot_lo = ring_lo;
        s.slot_hi = ring_lo + ring_span as i64 - 1;
        s.snapshot_row_lo = ring_lo;
        // Assign disjoint 2-page aliases to every row across all 4,200 slots.
        s.snapshot_pages = (0..ring_span)
            .map(|i| {
                let base = 10_000 + (i as u32) * 2;
                base..(base + 2)
            })
            .collect();

        // Reserve 0..4_185 so the first free rows sit strictly past bit 4,096 (in Heap words 65+).
        for off in 0..4_185i64 {
            s.reserved_snapshots.insert(ring_lo + off);
        }
        // Row +4_186 is alias-unsafe via `extra_pages` (page 10_000 + 4_186*2 = 18_372).
        // Row +4_187 is free.
        // Rows +4_188..4_195 are cached: +4_188 pinned (`in_use`), +4_189 alias-unsafe,
        // +4_190..+4_193 reclaimable leaves, +4_194 pinned (`shared_readers`), +4_195 pinned.
        // Row +4_196 is free, +4_197..+4_199 reserved (leaving exact known free + reclaim counts).
        for off in 4_197..ring_span as i64 {
            s.reserved_snapshots.insert(ring_lo + off);
        }
        let pool = PagePool::new(64);
        for (i, off) in (4_188..=4_195i64).enumerate() {
            let mut entry = make_cached(
                ring_lo + off,
                (i + 1) as u64,
                (i + 1) as u64 * 10,
                vec![500 + i as i32],
                0,
                1,
                pool.lease(1).ok(),
                None,
                false,
            );
            if off == 4_188 {
                entry.in_use = true;
            } else if off == 4_194 {
                entry.shared_readers = 1;
            } else if off == 4_195 {
                entry.row_reuse_inflight = true;
            }
            s.cached.push_back(entry);
        }
        let extra = vec![10_000 + 4_186 * 2, 10_000 + 4_189 * 2];
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 24,
        )));
        let ep = DualModeEpochState::new(dm, NarrowGraphMenu::default());
        (s, ep, extra)
    };

    let (mut s_leg, mut ep_leg, extra) = mk_heap_ring();
    let (mut s_sin, mut ep_sin, _) = mk_heap_ring();
    let (mut s_bat, mut ep_bat, _) = mk_heap_ring();
    let mut batch_cache: Option<TransferRowBatchCache> = None;

    // Steps 0..=2 hit free rows (+4_185, +4_187, +4_196) in Heap words; steps 3..=6 reclaim
    // (+4_190..+4_193) through `SmallBitset::Heap` predicates; step 7 exhausts cleanly.
    for step in 0..10 {
        let r_leg = legacy_alloc_transfer_snapshot_row(
            &mut s_leg,
            &[],
            &mut ep_leg,
            &extra,
            Some((ring_lo as usize) + ring_span),
        );
        let r_sin = s_sin.alloc_dual_mode_transfer_snapshot_row(
            &[],
            &mut ep_sin,
            &extra,
            Some((ring_lo as usize) + ring_span),
        );
        let r_bat = s_bat.alloc_dual_mode_transfer_snapshot_row_with_cache(
            &[],
            &mut ep_bat,
            &extra,
            Some((ring_lo as usize) + ring_span),
            Some(&mut batch_cache),
        );
        if step == 0 {
            let cache = batch_cache
                .as_ref()
                .expect("fast-path step 0 must populate TransferRowBatchCache");
            assert!(matches!(cache.unavailable, SmallBitset::Heap(_)));
            assert!(matches!(cache.alias_unsafe, SmallBitset::Heap(_)));
            assert!(matches!(cache.pinned, SmallBitset::Heap(_)));
        }
        match (&r_leg, &r_sin, &r_bat) {
            (Ok(a), Ok(b), Ok(c)) => {
                assert_eq!((a, b, c), (a, a, a), "heap ring mismatch at step={step}");
            }
            (Err(ea), Err(eb), Err(ec)) => {
                assert!(format!("{ea:#}").contains("no conflict-free transfer snapshot row"));
                assert!(format!("{eb:#}").contains("no conflict-free transfer snapshot row"));
                assert!(format!("{ec:#}").contains("no conflict-free transfer snapshot row"));
                assert_eq!(
                    step, 7,
                    "expected exhaustion immediately after 3 free + 4 reclaimable rows"
                );
                break;
            }
            _ => {
                panic!("heap ring step={step} mismatch: leg={r_leg:?} sin={r_sin:?} bat={r_bat:?}")
            }
        }
        assert_eq!(s_leg.reserved_snapshots, s_sin.reserved_snapshots);
        assert_eq!(s_leg.reserved_snapshots, s_bat.reserved_snapshots);
        assert_eq!(s_leg.cached.len(), s_sin.cached.len());
        assert_eq!(s_leg.cached.len(), s_bat.cached.len());
    }

    // 3. `LivePhysicalSlotIndex` on the same 4,200-row ring (`SmallBitset::Heap` + `extra` set).
    let (mut s_idx, _, _) = mk_heap_ring();
    let pool = PagePool::new(16);
    s_idx.cached.push_back(make_cached(
        ring_lo + ring_span as i64 + 5, // out-of-span -> lands in `extra`
        99,
        99,
        vec![900],
        0,
        1,
        pool.lease(1).ok(),
        None,
        false,
    ));
    let live_idx = LivePhysicalSlotIndex::build(
        &s_idx.cached,
        ring_lo,
        ring_lo + ring_span as i64 - 1,
        |_| false,
    );
    assert!(live_idx.contains(ring_lo + 4_188)); // in_use but still live, non-poisoned, leased
    assert!(live_idx.contains(ring_lo + 4_190)); // live in Heap tail
    assert!(!live_idx.contains(ring_lo + 4_195)); // row_reuse_inflight -> excluded
    assert!(!live_idx.contains(ring_lo + 4_185)); // absent in Heap tail
    assert!(live_idx.contains(ring_lo + ring_span as i64 + 5)); // present in `extra`
}

#[test]
fn transfer_row_batch_cache_clear_after_release_reuses_released_row() {
    let mut rng_a = SplitMix64::new(0x4242);
    let mut rng_b = SplitMix64::new(0x4242);
    let (mut s_leg, lives_a, _ca, mut ep_a, extra_a) =
        build_transfer_fixture(&mut rng_a, 65, 32, 90_000, 4, 3, 4);
    let (mut s_bat, lives_b, _cb, mut ep_b, extra_b) =
        build_transfer_fixture(&mut rng_b, 65, 32, 90_000, 4, 3, 4);
    let mut batch_cache: Option<TransferRowBatchCache> = None;

    let r0_leg =
        legacy_alloc_transfer_snapshot_row(&mut s_leg, &lives_a, &mut ep_a, &extra_a, Some(97))
            .expect("leg r0");
    let r0_bat = s_bat
        .alloc_dual_mode_transfer_snapshot_row_with_cache(
            &lives_b,
            &mut ep_b,
            &extra_b,
            Some(97),
            Some(&mut batch_cache),
        )
        .expect("bat r0");
    assert_eq!(r0_leg, r0_bat);

    // Releasing rows and clearing `batch_cache = None` immediately makes `r0` re-allocatable.
    s_leg.release_dual_mode_transfer_snapshot_rows(&[r0_leg]);
    s_bat.release_dual_mode_transfer_snapshot_rows(&[r0_bat]);
    batch_cache = None;

    let r1_leg =
        legacy_alloc_transfer_snapshot_row(&mut s_leg, &lives_a, &mut ep_a, &extra_a, Some(97))
            .expect("leg r1");
    let r1_bat = s_bat
        .alloc_dual_mode_transfer_snapshot_row_with_cache(
            &lives_b,
            &mut ep_b,
            &extra_b,
            Some(97),
            Some(&mut batch_cache),
        )
        .expect("bat r1");
    assert_eq!(r1_leg, r0_leg);
    assert_eq!(r1_bat, r0_bat);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "TransferRowBatchCache reused across out-of-band reserved_snapshots")]
fn transfer_row_batch_cache_debug_asserts_on_mid_batch_release() {
    let mut rng = SplitMix64::new(0x4343);
    let (mut s, lives, _c, mut ep, extra) =
        build_transfer_fixture(&mut rng, 65, 32, 90_000, 4, 3, 4);
    let mut batch_cache: Option<TransferRowBatchCache> = None;
    let r0 = s
        .alloc_dual_mode_transfer_snapshot_row_with_cache(
            &lives,
            &mut ep,
            &extra,
            Some(97),
            Some(&mut batch_cache),
        )
        .expect("r0");
    assert!(batch_cache.is_some());
    // Violate the monotonic-batch invariant: release without clearing `batch_cache`.
    s.release_dual_mode_transfer_snapshot_rows(&[r0]);
    let _ = s.alloc_dual_mode_transfer_snapshot_row_with_cache(
        &lives,
        &mut ep,
        &extra,
        Some(97),
        Some(&mut batch_cache),
    );
}

#[test]
fn unique_active_lane_pages_matches_hashset_oracle_wrap_and_hysteresis_shrink() {
    let mut rng = SplitMix64::new(0x51A7_9901);
    for case in 0..40 {
        let mut lives = Vec::new();
        let mut clients = Vec::new();
        let lane_count = rng.next_usize(24);
        for _ in 0..lane_count {
            let done = rng.next_usize(4) == 0;
            let mut pages = Vec::new();
            let n = rng.next_usize(32);
            for _ in 0..n {
                let p = match rng.next_usize(6) {
                    0 => -1,
                    1 => -100,
                    2 => (UNIQUE_PAGE_DENSE_LIMIT - 1) as i32,
                    3 => UNIQUE_PAGE_DENSE_LIMIT as i32 + rng.next_usize(16) as i32,
                    4 => i32::MAX,
                    _ => rng.next_usize(512) as i32,
                };
                pages.push(p);
            }
            let (live, client) = make_live(pages, done);
            lives.push(live);
            clients.push(client);
        }
        assert_eq!(
            unique_active_lane_pages(&lives),
            legacy_unique_active_lane_pages(&lives),
            "parity failed on case {case}"
        );
    }

    // Exercise u32::MAX generation wrap explicitly with no stale collisions.
    UNIQUE_PAGE_SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        s.cur_gen = u32::MAX;
    });
    let (l1, _c1) = make_live(vec![0, 1, 2, 1, 255, -5], false);
    let (l2, _c2) = make_live(vec![2, 3, 255, 256], false);
    assert_eq!(unique_active_lane_pages(&[l1, l2]), 6);

    // A high-ID Host-VMM working set spans many words but fits the bitmap.
    let (high, _client) = make_live((700_000..747_000).chain(700_063..700_129).collect(), false);
    let (edges, _client2) = make_live(vec![63, 64, 127, 128, 700_000, 746_999], false);
    UNIQUE_PAGE_SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        s.overflow = Default::default();
    });
    let mixed = [high, edges];
    for _ in 0..2 {
        assert_eq!(unique_active_lane_pages(&mixed), 47_004);
    }
    UNIQUE_PAGE_SCRATCH.with(|cell| assert_eq!(cell.borrow().overflow.capacity(), 0));

    // Exercise hysteresis shrink on bitmap words and immediate shrink on overflow.
    let (spike_dense, _cs) = make_live(vec![100_000, 100_001, 100_000], false);
    assert_eq!(unique_active_lane_pages(&[spike_dense]), 2);
    let cap_after_spike = UNIQUE_PAGE_SCRATCH.with(|c| c.borrow().words.capacity() * 64);
    assert!(cap_after_spike >= 100_001);

    let (small_lane, _csm) = make_live(vec![1, 2, 3, 4], false);
    for _ in 0..(UNIQUE_PAGE_SHRINK_STREAK - 1) {
        assert_eq!(
            unique_active_lane_pages(std::slice::from_ref(&small_lane)),
            4
        );
    }
    let cap_before_threshold = UNIQUE_PAGE_SCRATCH.with(|c| c.borrow().words.capacity() * 64);
    assert!(
        cap_before_threshold >= 100_001,
        "must stay warm before streak completes"
    );
    assert_eq!(
        unique_active_lane_pages(std::slice::from_ref(&small_lane)),
        4
    );
    let cap_after_shrink = UNIQUE_PAGE_SCRATCH.with(|c| c.borrow().words.capacity() * 64);
    assert!(
        cap_after_shrink > 0 && cap_after_shrink <= UNIQUE_PAGE_RETAIN_CAP * 2,
        "bitmap must shrink into bounded retention range: got {cap_after_shrink} pages"
    );

    // Overflow HashSet spike shrinks back to bounded retention.
    let overflow_pages: Vec<i32> = (0..5_000)
        .map(|i| UNIQUE_PAGE_DENSE_LIMIT as i32 + i)
        .collect();
    let (ov_lane, _cov) = make_live(overflow_pages, false);
    assert_eq!(unique_active_lane_pages(&[ov_lane]), 5_000);
    let ov_cap = UNIQUE_PAGE_SCRATCH.with(|c| c.borrow().overflow.capacity());
    assert!(
        ov_cap <= UNIQUE_PAGE_OVERFLOW_RETAIN_CAP * 2,
        "overflow HashSet must shrink after high-ID spike: got {ov_cap}"
    );
}

#[test]
fn sync_parked_checkpoints_to_dual_mode_prunes_identically_to_linear_oracle() {
    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let pool = PagePool::new(512);
    let mut serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens: 16,
            ..Default::default()
        },
        0,
        &world,
    );
    serving.page_tokens = 16;
    serving.slot_lo = 65;
    serving.slot_hi = 164;

    // Populate a mix of valid physical slots, poisoned, inflight, no-lease, and out-of-range slots.
    let mut expected_live = BTreeSet::new();
    for slot in 65..=170i64 {
        let mut entry = make_cached(
            slot,
            slot as u64,
            slot as u64,
            vec![(slot - 65) as i32],
            0,
            1,
            if slot % 5 != 0 {
                pool.lease(1).ok()
            } else {
                None
            },
            None,
            false,
        );
        if slot % 7 == 0 {
            entry.poisoned = true;
        }
        if slot % 11 == 0 {
            entry.row_reuse_inflight = true;
        }
        if !entry.poisoned && !entry.row_reuse_inflight && entry.lease.is_some() {
            expected_live.insert(slot);
        }
        serving.cached.push_back(entry);
    }

    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 24,
    )));
    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
    let mut keys: Vec<(i64, NarrowHeadKey)> = Vec::new();
    for slot in 65..=180i64 {
        let key: NarrowHeadKey = (slot as usize, slot as u64 * 17, true, false);
        dm.note_narrow_published_head(0, slot, key);
        keys.push((slot, key));
    }
    let other_rank_key: NarrowHeadKey = (999, 0xABCD, true, false);
    dm.note_narrow_published_head(1, 999, other_rank_key);

    serving.sync_parked_checkpoints_to_dual_mode(&mut epoch);

    for (slot, key) in keys {
        assert_eq!(
            dm.has_narrow_published_head(key),
            expected_live.contains(&slot),
            "published head pruning mismatch at slot {slot}"
        );
    }
    assert!(
        dm.has_narrow_published_head(other_rank_key),
        "other rank's published head must remain untouched"
    );
}

#[test]
#[ignore]
fn bench_dual_mode_step_transfer_unique_and_sync() {
    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let pool = PagePool::new(4_096);

    // Build a C512-scale Serving fixture: 512 physical ring rows (65..=576),
    // 460 occupied hot rows + 1,536 overflow rows + 32,768 protected pages across
    // 128 active lanes + aliased snapshot_pages.
    let mut serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens: 16,
            ..Default::default()
        },
        0,
        &world,
    );
    serving.page_tokens = 16;
    serving.max_batch = 64;
    serving.state_block_rows = 1;
    serving.slot_lo = 65;
    serving.slot_hi = 576;
    serving.snapshot_row_lo = 65;
    serving.snapshot_pages = (0..512usize)
        .map(|i| {
            let s = 90_000 + (i as u32) * 4;
            s..(s + 4)
        })
        .collect();

    let mut lives = Vec::with_capacity(256);
    for lane in 0..256usize {
        let mut pages = Vec::with_capacity(64);
        for k in 0..32usize {
            pages.push((k + (lane % 8) * 32) as i32);
        }
        for k in 0..32usize {
            pages.push((1_024 + lane * 32 + k) as i32);
        }
        let (l, _client) = make_live(pages, false);
        lives.push(l);
    }
    for i in 0..460usize {
        let slot = 65 + i as i64;
        let p = (20_000 + i * 8) as i32;
        let lease = pool.lease(1).ok();
        serving.cached.push_back(make_cached(
            slot,
            (i + 1) as u64,
            (i + 1) as u64 * 10,
            vec![p, p + 1, p + 2, p + 3],
            0,
            4,
            lease,
            None,
            false,
        ));
    }
    for i in 0..1_536usize {
        let slot = 2_000 + i as i64;
        serving.cached.push_back(make_cached(
            slot,
            (500 + i) as u64,
            (500 + i) as u64 * 10,
            Vec::new(),
            30_000 + (i as i64) * 8,
            8,
            None,
            None,
            true,
        ));
    }
    // Block first 16 free rows (525..=540) via alias overlap in extra_pages.
    let extra_pages: Vec<u32> = (460..476u32).map(|i| 90_000 + i * 4 + 1).collect();

    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 24,
    )));
    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());

    // 1. Single-call transfer row alloc (400 iters)
    let mut chk_single = 0u64;
    let t0 = std::time::Instant::now();
    for _ in 0..400 {
        let row = serving
            .alloc_dual_mode_transfer_snapshot_row(&lives, &mut epoch, &extra_pages, Some(577))
            .expect("single transfer row");
        chk_single = chk_single.wrapping_mul(31).wrapping_add(row as u64);
        serving.release_dual_mode_transfer_snapshot_rows(&[row]);
    }
    let single_us = t0.elapsed().as_secs_f64() * 1e6 / 400.0;

    // 2. 32-lane batch transfer row alloc (100 batches of 32 lanes)
    let mut chk_batch = 0u64;
    let t1 = std::time::Instant::now();
    for _ in 0..100 {
        let mut batch_cache: Option<TransferRowBatchCache> = None;
        let mut rows = Vec::with_capacity(32);
        for _ in 0..32 {
            let row = serving
                .alloc_dual_mode_transfer_snapshot_row_with_cache(
                    &lives,
                    &mut epoch,
                    &extra_pages,
                    Some(577),
                    Some(&mut batch_cache),
                )
                .expect("batch transfer row");
            chk_batch = chk_batch.wrapping_mul(31).wrapping_add(row as u64);
            rows.push(row);
        }
        serving.release_dual_mode_transfer_snapshot_rows(&rows);
    }
    let batch32_us = t1.elapsed().as_secs_f64() * 1e6 / 100.0;

    // 3. unique_active_lane_pages DP4 C1024 (256 lanes/rank x 64p, 1,000 iters)
    //    and DP4 C2048 (512 lanes/rank x 96p = 49,152 page entries, 400 iters).
    //    Drop the first 256-lane vec before allocating 512 lanes so open FDs stay <= 512
    //    under default `ulimit -n = 1024`.
    let mut chk_u256 = 0u64;
    let t2 = std::time::Instant::now();
    for _ in 0..1_000 {
        chk_u256 = chk_u256
            .wrapping_mul(31)
            .wrapping_add(unique_active_lane_pages(&lives) as u64);
    }
    let u256_us = t2.elapsed().as_secs_f64() * 1e6 / 1_000.0;
    drop(lives);

    let mut lives512 = Vec::with_capacity(512);
    for lane in 0..512usize {
        let mut pages = Vec::with_capacity(96);
        for k in 0..48usize {
            pages.push((k + (lane % 16) * 48) as i32);
        }
        for k in 0..48usize {
            pages.push((1_024 + lane * 48 + k) as i32);
        }
        let (l, _client) = make_live(pages, false);
        lives512.push(l);
    }
    let mut chk_u512 = 0u64;
    let t3 = std::time::Instant::now();
    for _ in 0..400 {
        chk_u512 = chk_u512
            .wrapping_mul(31)
            .wrapping_add(unique_active_lane_pages(&lives512) as u64);
    }
    let u512_us = t3.elapsed().as_secs_f64() * 1e6 / 400.0;
    drop(lives512);

    // 4. sync_parked_checkpoints_to_dual_mode with 256 published heads & 1,996 cached entries (300 iters)
    for h in 0..256i64 {
        let key: NarrowHeadKey = (h as usize, h as u64 * 13 + 7, true, false);
        dm.note_narrow_published_head(0, 65 + (h % 460), key);
    }
    let mut chk_sync = 0u64;
    let t4 = std::time::Instant::now();
    for _ in 0..300 {
        serving.sync_parked_checkpoints_to_dual_mode(&mut epoch);
        chk_sync = chk_sync
            .wrapping_mul(31)
            .wrapping_add(dm.parked_checkpoint_count() as u64);
    }
    let sync_us = t4.elapsed().as_secs_f64() * 1e6 / 300.0;

    println!(
        "BENCH_DUAL_MODE_STEP single_us={single_us:.3} batch32_us={batch32_us:.3} \
         u256_us={u256_us:.3} u512_96p_us={u512_us:.3} sync256_us={sync_us:.3} \
         chk=({chk_single:#x},{chk_batch:#x},{chk_u256:#x},{chk_u512:#x},{chk_sync:#x})"
    );
}

#[test]
fn steady_wide_high_concurrency_report_elides_lane_reports_and_preserves_decisions() {
    use crate::dual_mode::live::{DualModeRankReport, DualModeStepDecision, NarrowGraphMenu};
    use crate::dual_mode::{DualModeObservation, DualModePolicy, ExecutionMode, TransitionReason};

    let policy = DualModePolicy {
        world_size: 4,
        enter_max_lanes: 8,
        leave_above_lanes: 16,
        enter_dwell_rounds: 2,
        ..DualModePolicy::for_narrow_lanes(4, 16)
    };
    let dm = Arc::new(DualModeWorldState::new(policy));
    dm.force_widen();
    assert_eq!(dm.active_mode(), ExecutionMode::Wide);

    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens: 128,
            ..Default::default()
        },
        0,
        &world,
    );
    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());

    // 1. Low-concurrency Wide (`local_active == 4 <= enter_max_lanes`):
    //    `lanes` stays populated and every lane shares the same static empty
    //    `Arc<[BlockDigest]>` (zero per-lane `Arc::from([])` heap allocations).
    let mut low_lives = Vec::new();
    let mut low_clients = Vec::new();
    for i in 0..4usize {
        let (mut l, c) = make_live(vec![(i * 4) as i32, (i * 4 + 1) as i32], false);
        l.lane_uid = 100 + i as u64;
        l.slot = i as i64;
        low_lives.push(l);
        low_clients.push(c);
    }
    let low_rep = serving
        .build_dual_mode_report(&mut epoch, &mut low_lives, 0, true, false, Vec::new())
        .expect("low wide report");
    assert_eq!(low_rep.owned_lane_count(), 4);
    assert_eq!(low_rep.lanes.len(), 4);
    for l in &low_rep.lanes[1..] {
        assert!(
            Arc::ptr_eq(&low_rep.lanes[0].block_digests, &l.block_digests),
            "steady wide lanes must share the static empty block_digests Arc"
        );
    }

    // 2. High-concurrency Wide (`local_active == 24 > enter_max_lanes = 8`, plus
    //    2 done lanes and 1 cache-bypass lane): `lanes` is elided (`len == 0`)
    //    while `owned_lane_count()` is exact and `agree_step` returns `RunWideStep`.
    let mut high_lives = Vec::new();
    let mut high_clients = Vec::new();
    for i in 0..26usize {
        let done = i >= 24;
        let (mut l, c) = make_live((0..16).map(|k| (i * 16 + k) as i32).collect(), done);
        l.lane_uid = 200 + i as u64;
        l.slot = i as i64;
        high_lives.push(l);
        high_clients.push(c);
    }
    let high_rep = serving
        .build_dual_mode_report(&mut epoch, &mut high_lives, 0, true, false, Vec::new())
        .expect("high wide report");
    assert!(
        high_rep.lanes.is_empty(),
        "steady high-concurrency Wide report must elide per-lane Vec allocation"
    );
    assert_eq!(high_rep.owned_lane_count(), 24);
    assert_eq!(high_rep.active_pages, 24 * 16);
    assert!(!high_rep.mask_requires_wide);

    // Coordinate across a 4-rank world using the elided report on rank 0:
    // total active = 24 > enter_max_lanes -> RunWideStep.
    let epoch_sync = world.dp_ep_epoch_sync();
    let decisions: Vec<_> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for r in 0..4usize {
            let dm_r = Arc::clone(&dm);
            let sync_r = Arc::clone(&epoch_sync);
            let rep = if r == 0 {
                high_rep.clone()
            } else {
                DualModeRankReport {
                    rank: r,
                    free_pages: 4096,
                    pages_per_rank: 8192,
                    page_tokens: 128,
                    slot_capacity: 64,
                    continuous: true,
                    narrow_menu: Arc::clone(&epoch.narrow_menu),
                    ..Default::default()
                }
            };
            hs.push(s.spawn(move || dm_r.agree_step(r, rep, sync_r).expect("agree_step")));
        }
        hs.into_iter().map(|h| h.join().expect("join")).collect()
    });
    assert!(matches!(
        decisions[0].as_ref(),
        DualModeStepDecision::RunWideStep { .. }
    ));

    // 3. Burst arrival while a Phase-1 mirror is in flight: elided high-concurrency
    //    report (`owned_lane_count == 24 > enter_max_lanes`) must still trigger
    //    `AbortPhase1Mirror { reason: BurstResumedDuringMirror }` identically.
    let dm_abort = Arc::new(DualModeWorldState::new(policy));
    dm_abort.force_widen();
    for _ in 0..2 {
        let _ = dm_abort.observe_wave(DualModeObservation {
            active_lanes: 2,
            active_fleet_pages: 4,
            pages_per_rank: 8192,
            min_peer_free_pages: 4096,
            pending_mirror_pages: 1,
        });
    }
    assert!(dm_abort.mirror_in_flight());
    let mut abort_epoch =
        DualModeEpochState::new(Arc::clone(&dm_abort), NarrowGraphMenu::default());
    let burst_rep = serving
        .build_dual_mode_report(
            &mut abort_epoch,
            &mut high_lives,
            0,
            true,
            false,
            Vec::new(),
        )
        .expect("burst wide report");
    assert!(burst_rep.lanes.is_empty());
    assert_eq!(burst_rep.owned_lane_count(), 24);
    let abort_sync = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3])
        .expect("abort world")
        .dp_ep_epoch_sync();
    let abort_decisions: Vec<_> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for r in 0..4usize {
            let dm_r = Arc::clone(&dm_abort);
            let sync_r = Arc::clone(&abort_sync);
            let rep = if r == 0 {
                burst_rep.clone()
            } else {
                DualModeRankReport {
                    rank: r,
                    free_pages: 4096,
                    pages_per_rank: 8192,
                    page_tokens: 128,
                    slot_capacity: 64,
                    continuous: true,
                    narrow_menu: Arc::clone(&abort_epoch.narrow_menu),
                    ..Default::default()
                }
            };
            hs.push(s.spawn(move || dm_r.agree_step(r, rep, sync_r).expect("agree_step")));
        }
        hs.into_iter().map(|h| h.join().expect("join")).collect()
    });
    assert!(matches!(
        abort_decisions[0].as_ref(),
        DualModeStepDecision::AbortPhase1Mirror {
            reason: TransitionReason::BurstResumedDuringMirror,
            ..
        }
    ));
}

#[test]
#[ignore = "CPU release microbenchmark: run with --release -- --ignored --nocapture"]
fn bench_build_dual_mode_report_wide_steady_c128_to_c1024() {
    use crate::dual_mode::live::{DualModeLaneReport, NarrowGraphMenu};
    use crate::dual_mode::{DualModePolicy, ExecutionMode};
    use std::hint::black_box;
    use std::time::Instant;

    for (fleet_c, per_rank, pages_per_lane, iters) in [
        (128usize, 32usize, 64usize, 1_500usize),
        (512usize, 128usize, 256usize, 400usize),
        (1024usize, 256usize, 512usize, 200usize),
    ] {
        let policy = DualModePolicy {
            world_size: 4,
            enter_max_lanes: 8,
            leave_above_lanes: 16,
            ..DualModePolicy::for_narrow_lanes(4, 16)
        };
        let dm = Arc::new(DualModeWorldState::new(policy));
        dm.force_widen();
        assert_eq!(dm.active_mode(), ExecutionMode::Wide);

        let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
        let mut serving = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens: 128,
                ..Default::default()
            },
            0,
            &world,
        );
        let pool = ember_core::PagePool::new(16_384);
        let mut epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());

        let mut lives = Vec::with_capacity(per_rank);
        let mut clients = Vec::with_capacity(per_rank);
        for i in 0..per_rank {
            let pages: Vec<i32> = (0..pages_per_lane)
                .map(|k| ((i * pages_per_lane + k) % 16_384) as i32)
                .collect();
            let (mut l, c) = make_live(pages, false);
            l.lane_uid = 1_000 + i as u64;
            l.slot = i as i64;
            l.pool_lease = Some(pool.lease(1).expect("lease 1 marker page"));
            lives.push(l);
            clients.push(c);
        }
        serving.kv_pool = Some(pool);

        // Legacy reference: 4 passes + per-lane DualModeLaneReport + Arc::from([]) +
        // unique_active_lane_pages second scan when KV budget threshold is crossed.
        let t_leg = Instant::now();
        let mut leg_sink = 0usize;
        for _ in 0..iters {
            let local_active = lives
                .iter()
                .filter(|l| !l.done && !l.host_return_pending())
                .count();
            let _cb = lives.iter().any(|l| !l.done && l.cache_bypass());
            let _im = lives.iter().any(|l| !l.done && l.had_images);
            let _mk = lives
                .iter()
                .any(|l| !l.done && l.native.as_ref().and_then(|n| n.mask.as_deref()).is_some());
            let mut lane_reps = Vec::with_capacity(local_active);
            let mut active_pages = 0usize;
            for lane in &lives {
                if lane.done || lane.host_return_pending() {
                    continue;
                }
                let lane_id = dual_mode_lane_id(serving.rank, lane.lane_uid);
                active_pages += lane.pages.iter().filter(|&&p| p >= 0).count();
                let mirrored = epoch.mirrored_lanes.contains(&lane_id);
                let narrow_slot = epoch.narrow_slots_by_lane.get(&lane_id).copied();
                lane_reps.push(DualModeLaneReport {
                    lane_id,
                    owner_rank: serving.rank,
                    slot: usize::try_from(lane.slot).unwrap_or(0),
                    narrow_slot,
                    generation: lane.resume.generation,
                    consumed_tokens: lane.ids.len().saturating_add(lane.generated).max(1),
                    pending_token: u32::try_from(lane.pending).ok(),
                    penalties_active: false,
                    sampling: None,
                    budget: lane.budget,
                    eos_count: serving.eos.len(),
                    grammar_mask: None,
                    is_prefill: false,
                    next_narrow_prefill: None,
                    next_narrow_resume: None,
                    next_wide_prefill_graph: None,
                    mirrored_on_peers: mirrored,
                    is_spec_ready: false,
                    is_dense_ready: true,
                    spec_ceiling: 1,
                    width_one: false,
                    mask: None,
                    block_digests: Arc::from([]),
                    page_ids: Vec::new(),
                });
            }
            if dm.policy().kv_budget_exceeded(active_pages * 4, 16_384) {
                active_pages = unique_active_lane_pages(&lives);
            }
            leg_sink = leg_sink
                .wrapping_add(lane_reps.len())
                .wrapping_add(active_pages);
            black_box(&lane_reps);
        }
        let leg_us = t_leg.elapsed().as_secs_f64() * 1e6 / iters as f64;

        // New steady Wide fast path (`build_dual_mode_report`).
        let t_new = Instant::now();
        let mut new_sink = 0usize;
        for _ in 0..iters {
            let rep = serving
                .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
                .expect("steady wide report");
            new_sink = new_sink
                .wrapping_add(rep.owned_lane_count())
                .wrapping_add(rep.active_pages);
            black_box(&rep);
        }
        let new_us = t_new.elapsed().as_secs_f64() * 1e6 / iters as f64;

        eprintln!(
            "BENCH build_dual_mode_report_wide C={fleet_c:>4} ({per_rank}/rank, {pages_per_lane}p): \
             legacy={leg_us:>7.2} us/step | fast={new_us:>6.2} us/step | speedup={:.1}x (sinks={leg_sink}/{new_sink})",
            leg_us / new_us.max(1e-9),
        );
        drop(lives);
        drop(clients);
    }
}

fn make_pooled_cached_with_blocks(
    slot: i64,
    seq: u64,
    page_tokens: usize,
    blocks: usize,
    page_start: i32,
    token_salt: u32,
) -> CachedPrefix {
    let mut tokens = Vec::with_capacity(blocks * page_tokens);
    for b in 0..blocks {
        let base = token_salt
            .wrapping_mul(1_000_003)
            .wrapping_add((b as u32).wrapping_mul(97));
        for t in 0..page_tokens {
            tokens.push(base.wrapping_add(t as u32));
        }
    }
    let pages: Vec<i32> = (0..blocks).map(|b| page_start + b as i32).collect();
    CachedPrefix {
        key: PackageIdentity::new(PrefixIdentity {
            tokens: tokens.into(),
            render: RenderIdentity {
                style: 0,
                thinking: false,
            },
            images: Vec::new(),
            page_tokens: page_tokens as u32,
        }),
        slot,
        page_base: 0,
        pages,
        lease: None,
        stored_pages: blocks,
        page_count: blocks.max(1),
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: None,
        writer: None,
        seq,
        last_used: seq,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: None,
        link: Some(crate::serve::ChainLink {
            parent: None,
            reply: false,
            stored_alloc: seq,
            stored_turns: seq,
            had_child: false,
            shared_or_forked: false,
            reused: false,
        }),
    }
}

#[test]
#[ignore = "CPU release microbenchmark: run with --release -- --ignored --nocapture"]
fn bench_dual_mode_pin_release_harvest_narrow_and_phase2() {
    use crate::dual_mode::{
        DualModePolicy, ExecutionMode, LocalSlotMove, NarrowLaneCursor, PeerCachedPageBind,
        PeerStateCopy, SamplerRestoreSlot, WideToNarrowPlan,
    };
    use std::hint::black_box;
    use std::time::Instant;

    let world = crate::rank_group::RankWorld::new(vec![0]).expect("world");

    // -------------------------------------------------------------------------
    // Bench 1: pin_cached_block + release_pinned_blocks + release_cached_pins
    //          at N=512..1024 cached entries, B=256..1024 blocks/prefix.
    // -------------------------------------------------------------------------
    for (n_entries, target_blocks, iters) in [(512usize, 256usize, 40usize), (1024, 1024, 10)] {
        let page_tokens = 128usize;
        let mut serving = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens,
                ..Default::default()
            },
            0,
            &world,
        );
        serving.page_tokens = page_tokens;
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            1, 16,
        )));
        let mut epoch = DualModeEpochState::new(dm, NarrowGraphMenu::default());

        // Populate N-1 short entries + 1 long target entry at the tail (worst-case ring position).
        for i in 0..(n_entries - 1) {
            serving.cached.push_back(make_pooled_cached_with_blocks(
                100 + i as i64,
                (i + 1) as u64,
                page_tokens,
                4,
                (i * 4) as i32,
                (i + 1) as u32,
            ));
        }
        let target_slot = 100 + (n_entries - 1) as i64;
        let target_entry = make_pooled_cached_with_blocks(
            target_slot,
            n_entries as u64,
            page_tokens,
            target_blocks,
            100_000,
            999_983,
        );
        let target_chain = crate::session_cache::BlockChain::new(
            page_tokens,
            [0u8; 32],
            &target_entry.key.prefix.tokens,
        );
        let target_digests: Vec<BlockDigest> = target_chain.hashes().to_vec();
        serving.cached.push_back(target_entry);
        serving
            .resident_chain_index
            .ensure_synced(&serving.cached, page_tokens);
        let _ = epoch.digests.refresh_cached(&serving.cached, page_tokens);

        // Warm once
        let mut pins_buf = Vec::with_capacity(target_blocks);
        let mut slots_buf = Vec::with_capacity(target_blocks);
        for &d in &target_digests {
            let (pid, slot) = serving.pin_cached_block(&epoch, d).expect("pin");
            pins_buf.push(PinnedBlockSource::CacheSlot(slot));
            slots_buf.push(slot);
            black_box(pid);
        }
        serving.release_pinned_blocks(&pins_buf);

        // Re-sync index before timed loop (old code desynced it on warmup!)
        serving
            .resident_chain_index
            .ensure_synced(&serving.cached, page_tokens);

        let t_pin = Instant::now();
        let mut pin_checksum = 0u64;
        for _ in 0..iters {
            for &d in &target_digests {
                let (pid, slot) = serving.pin_cached_block(&epoch, d).expect("pin");
                pin_checksum = pin_checksum
                    .wrapping_add(u64::from(pid))
                    .wrapping_add(slot as u64);
            }
            serving.release_pinned_blocks(&pins_buf);
        }
        let pin_rel_us = t_pin.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let synced_after = serving
            .resident_chain_index
            .is_synced_to_ring(&serving.cached);

        // Measure pure pin_cached_block (synced start) and pure release_pinned_blocks / release_cached_pins
        serving
            .resident_chain_index
            .ensure_synced(&serving.cached, page_tokens);
        let mut pure_pin_ns = 0u128;
        let mut pure_rel_pins_ns = 0u128;
        let mut pure_rel_slots_ns = 0u128;
        for _ in 0..iters {
            let t0 = Instant::now();
            for &d in &target_digests {
                let (pid, slot) = serving.pin_cached_block(&epoch, d).expect("pin");
                pin_checksum = pin_checksum
                    .wrapping_add(u64::from(pid))
                    .wrapping_add(slot as u64);
            }
            pure_pin_ns += t0.elapsed().as_nanos();
            let t1 = Instant::now();
            serving.release_pinned_blocks(&pins_buf);
            pure_rel_pins_ns += t1.elapsed().as_nanos();

            for &d in &target_digests {
                let _ = serving.pin_cached_block(&epoch, d).expect("pin");
            }
            let t2 = Instant::now();
            serving.release_cached_pins(&slots_buf);
            pure_rel_slots_ns += t2.elapsed().as_nanos();
        }
        let final_in_use = serving.cached.back().map(|e| (e.in_use, e.shared_readers));
        assert_eq!(final_in_use, Some((false, 0)));

        // Unsynced batch release (simulating direct test mutation / desynced index)
        let mut unsynced_rel_ns = 0u128;
        for _ in 0..iters {
            let _ = &mut *serving.cached; // force desync via DerefMut
            for &d in &target_digests {
                let _ = serving.pin_cached_block(&epoch, d).expect("pin");
            }
            let t0 = Instant::now();
            serving.release_pinned_blocks(&pins_buf);
            unsynced_rel_ns += t0.elapsed().as_nanos();
        }
        assert_eq!(
            serving.cached.back().map(|e| (e.in_use, e.shared_readers)),
            Some((false, 0))
        );

        eprintln!(
            "BENCH pin_release N={n_entries:>4} B={target_blocks:>4}: \
             pin+rel={pin_rel_us:>8.2} us | pin={:>8.2} us | rel_pins={:>7.2} us | \
             rel_slots={:>7.2} us | unsynced_rel={:>7.2} us | synced_after={synced_after} | chk={pin_checksum}",
            (pure_pin_ns as f64 / 1e3) / iters as f64,
            (pure_rel_pins_ns as f64 / 1e3) / iters as f64,
            (pure_rel_slots_ns as f64 / 1e3) / iters as f64,
            (unsynced_rel_ns as f64 / 1e3) / iters as f64,
        );
    }

    // -------------------------------------------------------------------------
    // Bench 2: clear_all_mirrors(..., harvest=true) / harvest_mirror_blocks
    //          M=16 mirrors x B=256 blocks = 4,096 blocks, snapshot_pages=512.
    // -------------------------------------------------------------------------
    for (case_name, aliased) in [
        ("empty_snapshot_pages", false),
        ("aliased_512_ranges", true),
    ] {
        let page_tokens = 128usize;
        let mirrors_n = 16usize;
        let blocks_per_mirror = 256usize;
        let iters = 40usize;
        let pool = PagePool::new(8_192);
        let mut serving = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens,
                ..Default::default()
            },
            0,
            &world,
        );
        serving.page_tokens = page_tokens;
        serving.snapshot_pages = if aliased {
            (0..512u32)
                .map(|i| {
                    let s = 4_000 + i * 4;
                    s..(s + 2)
                })
                .collect()
        } else {
            vec![0..0; 512]
        };
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            1, 16,
        )));
        let mut epoch = DualModeEpochState::new(dm, NarrowGraphMenu::default());

        let mut total_harvest_ns = 0u128;
        let mut harvest_chk = 0u64;
        for iter_i in 0..iters {
            serving.peer_block_cache =
                crate::dual_mode::peer_block_cache::DualModePeerBlockCache::default();
            for m in 0..mirrors_n {
                let mut pages = Vec::with_capacity(blocks_per_mirror);
                let mut leases = Vec::with_capacity(blocks_per_mirror);
                let mut digests = Vec::with_capacity(blocks_per_mirror);
                for b in 0..blocks_per_mirror {
                    let lease = pool.lease(1).expect("lease 1");
                    let pid = lease.pages()[0] as i32;
                    pages.push(pid);
                    leases.push(Some(lease));
                    let mut d = [0u8; 16];
                    d[0..8].copy_from_slice(&((m as u64) << 32 | b as u64).to_le_bytes());
                    d[8..16].copy_from_slice(&(iter_i as u64).to_le_bytes());
                    digests.push(d);
                }
                epoch.mirrors.insert(
                    1000 + m as u64,
                    LiveMirror {
                        state_slot: m as i64,
                        generation: 1,
                        ids: Arc::new(Vec::new()),
                        sampling: Default::default(),
                        budget: 8,
                        eos_count: 0,
                        consumed_tokens: blocks_per_mirror * page_tokens,
                        pending_token: -1,
                        pages,
                        page_leases: leases,
                        pinned_blocks: Vec::new(),
                        prompt_blocks: Arc::from([]),
                        block_digests: digests,
                        grammar_mask: None,
                    },
                );
            }
            let t0 = Instant::now();
            serving.clear_all_mirrors(&mut epoch, true);
            total_harvest_ns += t0.elapsed().as_nanos();
            harvest_chk = harvest_chk.wrapping_add(serving.peer_block_cache.len() as u64);
            serving.peer_block_cache =
                crate::dual_mode::peer_block_cache::DualModePeerBlockCache::default();
        }
        eprintln!(
            "BENCH harvest_mirrors {case_name:>22} (16x256b, 512 snap): {:>8.2} us/batch | chk={harvest_chk}",
            (total_harvest_ns as f64 / 1e3) / iters as f64,
        );
    }

    // -------------------------------------------------------------------------
    // Bench 3: Steady Narrow build_dual_mode_report with N=1024..2560 cached
    //          entries (tests cached_idle_reclaimable_pages + refresh_cached_with_peer).
    // -------------------------------------------------------------------------
    for (n_entries, iters) in [(1024usize, 500usize), (2560usize, 200usize)] {
        let page_tokens = 128usize;
        let pool = PagePool::new(16_384);
        let mut serving = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens,
                ..Default::default()
            },
            0,
            &world,
        );
        serving.page_tokens = page_tokens;
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 16,
        )));
        dm.reset_to_narrow_on_idle();
        assert_eq!(dm.active_mode(), ExecutionMode::Narrow);
        let mut epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());

        for i in 0..n_entries {
            let mut e = make_pooled_cached_with_blocks(
                100 + i as i64,
                (i + 1) as u64,
                page_tokens,
                8,
                (i * 8) as i32,
                (i + 1) as u32,
            );
            e.lease = Some(pool.lease(1).expect("lease 1"));
            serving.cached.push_back(e);
        }
        serving.kv_pool = Some(pool);

        let mut lives = Vec::new();
        let mut clients = Vec::new();
        for i in 0..8usize {
            let (mut l, c) = make_live(vec![(i * 4) as i32, (i * 4 + 1) as i32], false);
            l.lane_uid = 500 + i as u64;
            l.slot = i as i64;
            let lid = dual_mode_lane_id(0, l.lane_uid);
            epoch.enrolled_lanes.insert(lid);
            epoch.mirrored_lanes.insert(lid);
            epoch.narrow_slots_by_lane.insert(lid, i);
            lives.push(l);
            clients.push(c);
        }

        // Warm once so digest cache and reclaimable cache are populated
        let _ = serving
            .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
            .expect("warm narrow report");

        let t0 = Instant::now();
        let mut chk = 0u64;
        for _ in 0..iters {
            let rep = serving
                .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
                .expect("steady narrow report");
            chk = chk
                .wrapping_add(rep.reclaimable_pages as u64)
                .wrapping_add(rep.cached_blocks.len() as u64)
                .wrapping_add(rep.active_pages as u64);
            black_box(&rep);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!(
            "BENCH narrow_steady_report N={n_entries:>4} cached (8 lanes): {us:>8.2} us/step | chk={chk}"
        );
        drop(lives);
        drop(clients);
    }

    // -------------------------------------------------------------------------
    // Bench 4: begin_rank_phase1 + commit_rank_phase2 (32 lanes x 128 blocks,
    //          cached binds + delta pages + local_slot_moves + sampler_restores).
    // -------------------------------------------------------------------------
    {
        let page_tokens = 128usize;
        let n_owned = 16usize;
        let n_peer = 16usize;
        let blocks_per_lane = 128usize;
        let iters = 30usize;

        let mut serving = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens,
                ..Default::default()
            },
            0,
            &world,
        );
        serving.page_tokens = page_tokens;
        serving.max_batch = 64;
        serving.state_block_rows = 1;
        serving.slot_lo = 64;
        serving.slot_hi = 1023;
        serving.contracts.model.graphs.clear();

        // Populate 256 cached entries including 4 shared-prefix entries backing peer binds
        let mut shared_digests = Vec::new();
        for i in 0..256usize {
            let blocks = if i >= 252 { blocks_per_lane } else { 4 };
            let entry = make_pooled_cached_with_blocks(
                200 + i as i64,
                (i + 1) as u64,
                page_tokens,
                blocks,
                (i * 128) as i32,
                (i + 10) as u32,
            );
            if i >= 252 {
                let ch = crate::session_cache::BlockChain::new(
                    page_tokens,
                    [0u8; 32],
                    &entry.key.prefix.tokens,
                );
                shared_digests.push(ch.hashes().to_vec());
            }
            serving.cached.push_back(entry);
        }
        serving
            .resident_chain_index
            .ensure_synced(&serving.cached, page_tokens);

        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            1, 32,
        )));
        let mut epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());

        let mut lives = Vec::with_capacity(n_owned);
        let mut clients = Vec::with_capacity(n_owned);
        let mut live_lanes = Vec::with_capacity(n_owned + n_peer);
        let mut sampler_meta = Vec::with_capacity(n_owned + n_peer);
        let mut cursors = Vec::with_capacity(n_owned + n_peer);
        let mut local_slot_moves = Vec::with_capacity(n_owned);
        let mut phase2_state_copies = Vec::with_capacity(n_peer);
        let mut phase2_sampler_restores = Vec::with_capacity(n_owned + n_peer);
        let mut phase1_cached_page_binds = Vec::with_capacity(n_peer * (blocks_per_lane / 2));

        for i in 0..n_owned {
            let (mut l, c) = make_live(
                (0..blocks_per_lane).map(|b| (i * 256 + b) as i32).collect(),
                false,
            );
            l.lane_uid = 100 + i as u64;
            l.slot = i as i64;
            l.state_slot = serving.live_state_slot(i as i64);
            l.resume.generation = 10 + i as i64;
            l.budget = 64;
            let lid = dual_mode_lane_id(0, l.lane_uid);
            live_lanes.push(LiveCommitLane {
                lane_id: lid,
                owner_rank: 0,
                owner_slot: i,
                consumed_tokens: blocks_per_lane * page_tokens + 17,
                pending_token: Some(42),
                penalties_active: false,
                page_ids: (0..blocks_per_lane + 1)
                    .map(|b| (i * 256 + b) as u32)
                    .collect(),
                block_digests: Arc::from([]),
            });
            sampler_meta.push(NarrowSamplerMeta {
                lane_id: lid,
                generation: 100 + i as i64,
                sampling: Default::default(),
                budget: 64,
                eos_count: 0,
                grammar_mask: None,
            });
            cursors.push(NarrowLaneCursor {
                lane_id: lid,
                owner_rank: 0,
                narrow_slot: i + n_peer,
                consumed_tokens: blocks_per_lane * page_tokens + 17,
                pending_token: Some(42),
            });
            local_slot_moves.push(LocalSlotMove {
                lane_id: lid,
                rank: 0,
                from_slot: i,
                to_slot: i + n_peer,
                state_bytes: 0,
                histogram_bytes: 0,
            });
            phase2_sampler_restores.push(SamplerRestoreSlot {
                lane_id: lid,
                rank: 0,
                narrow_slot: i + n_peer,
                consumed_tokens: blocks_per_lane * page_tokens + 17,
                relocated_owner: true,
            });
            lives.push(l);
            clients.push(c);
        }

        for j in 0..n_peer {
            let lid = dual_mode_lane_id(1, 200 + j as u64);
            let digests = &shared_digests[j % shared_digests.len()];
            for (b, &d) in digests.iter().enumerate().take(blocks_per_lane / 2) {
                phase1_cached_page_binds.push(PeerCachedPageBind {
                    lane_id: lid,
                    dst_rank: 0,
                    block_index: b,
                    block_digest: d,
                });
            }
            live_lanes.push(LiveCommitLane {
                lane_id: lid,
                owner_rank: 1,
                owner_slot: j,
                consumed_tokens: blocks_per_lane * page_tokens + 17,
                pending_token: Some(77),
                penalties_active: false,
                page_ids: (0..blocks_per_lane + 1)
                    .map(|b| (10_000 + j * 256 + b) as u32)
                    .collect(),
                block_digests: Arc::from(digests.as_slice()),
            });
            sampler_meta.push(NarrowSamplerMeta {
                lane_id: lid,
                generation: 200 + j as i64,
                sampling: Default::default(),
                budget: 64,
                eos_count: 0,
                grammar_mask: None,
            });
            cursors.push(NarrowLaneCursor {
                lane_id: lid,
                owner_rank: 1,
                narrow_slot: j,
                consumed_tokens: blocks_per_lane * page_tokens + 17,
                pending_token: Some(77),
            });
            phase2_state_copies.push(PeerStateCopy {
                lane_id: lid,
                src_rank: 1,
                dst_rank: 0,
                src_slot: j,
                dst_slot: j,
                state_bytes: 0,
                histogram_bytes: 0,
            });
            phase2_sampler_restores.push(SamplerRestoreSlot {
                lane_id: lid,
                rank: 0,
                narrow_slot: j,
                consumed_tokens: blocks_per_lane * page_tokens + 17,
                relocated_owner: false,
            });
        }

        let plan = Arc::new(WideToNarrowPlan {
            phase1_cached_page_binds,
            phase1_page_copies: Vec::new(),
            phase1_page_copy_digests: Vec::new(),
            phase2_tail_page_copies: Vec::new(),
            phase2_state_copies,
            local_slot_moves,
            phase2_sampler_restores,
            cursors,
            prefix_reused_pages: 0,
            peer_pages_allocated: vec![0],
            phase1_total_bytes: 0,
            phase1_bottleneck_bytes: 0,
            phase1_estimated_us: 0,
            phase2_total_bytes: 0,
            phase2_bottleneck_bytes: 0,
            phase2_estimated_us: 0,
        });

        let mut total_ns = 0u128;
        let mut p2_chk = 0u64;
        for _ in 0..iters {
            // Reset owned slots and mirrors cleanly for each iteration
            serving.clear_all_mirrors(&mut epoch, false);
            for (i, l) in lives.iter_mut().enumerate() {
                l.slot = i as i64;
                l.state_slot = serving.live_state_slot(i as i64);
                l.resume.generation = 10 + i as i64;
            }
            serving
                .resident_chain_index
                .ensure_synced(&serving.cached, page_tokens);
            let t0 = Instant::now();
            let p1 = serving
                .begin_rank_phase1(&mut epoch, Arc::clone(&plan))
                .expect("phase1");
            serving
                .commit_rank_phase2(
                    &mut epoch,
                    Some(p1),
                    &plan,
                    &live_lanes,
                    &sampler_meta,
                    &mut lives,
                )
                .expect("phase2");
            total_ns += t0.elapsed().as_nanos();
            p2_chk = p2_chk
                .wrapping_add(epoch.mirrors.len() as u64)
                .wrapping_add(
                    epoch
                        .mirrors
                        .values()
                        .map(|m| m.pages.iter().map(|&p| p as u64).sum::<u64>())
                        .sum::<u64>(),
                );
        }
        serving.clear_all_mirrors(&mut epoch, false);
        eprintln!(
            "BENCH phase1_and_phase2_commit (32 lanes x 128b, 256 cached): {:>8.2} us/commit | chk={p2_chk}",
            (total_ns as f64 / 1e3) / iters as f64,
        );
        drop(lives);
        drop(clients);
    }
}

fn legacy_pin_cached_block(
    serving: &mut Serving,
    epoch: &DualModeEpochState,
    digest: BlockDigest,
) -> Option<(u32, i64)> {
    let (pid, slot) = epoch
        .digests
        .lookup_cached_block_page_and_slot_with(&serving.cached, digest)?;
    let entry = serving.cached.iter_mut().find(|e| {
        !e.poisoned && !e.row_reuse_inflight && e.slot == slot && e.owns_page(i64::from(pid))
    })?;
    entry.claim_reader();
    Some((pid, slot))
}

fn legacy_release_cached_pins(serving: &mut Serving, slots: &[i64]) {
    for &slot in slots {
        if let Some(entry) = serving.cached.iter_mut().find(|e| e.slot == slot) {
            entry.release_reader();
        }
    }
}

fn legacy_release_pinned_blocks(serving: &mut Serving, pins: &[PinnedBlockSource]) {
    for &pin in pins {
        match pin {
            PinnedBlockSource::CacheSlot(slot) => {
                if let Some(entry) = serving.cached.iter_mut().find(|e| e.slot == slot) {
                    entry.release_reader();
                }
            }
            PinnedBlockSource::PeerBlock(digest) => {
                serving.peer_block_cache.unpin(digest);
            }
        }
    }
}

#[test]
fn snapshot_page_alias_index_matches_linear_scan_across_all_variants() {
    let mut rng = SplitMix64::new(0x5a17_a11a_5e55_0001);
    let cases: Vec<(&str, Vec<std::ops::Range<u32>>)> = vec![
        ("empty_vec", vec![]),
        (
            "all_empty_and_inverted",
            vec![
                0..0,
                5..5,
                std::ops::Range { start: 20, end: 10 },
                u32::MAX..u32::MAX,
            ],
        ),
        (
            "inline_bitset_dense",
            vec![100..104, 102..110, 0..0, 500..565, 4090..4195],
        ),
        (
            "heap_bitset_medium",
            vec![
                1_000..1_010,
                50_000..50_128,
                120_000..120_001,
                200_000..200_064,
            ],
        ),
        (
            "sorted_intervals_sparse_and_max",
            vec![
                500_000..500_100,
                10..20,
                15..30,
                30..35,
                10_000_000..10_000_005,
                (u32::MAX - 3)..u32::MAX,
                0..0,
                std::ops::Range { start: 99, end: 50 },
            ],
        ),
    ];
    for (name, ranges) in cases {
        let idx = SnapshotPageAliasIndex::from_ranges(&ranges);
        let mut probes = vec![0u32, 1, u32::MAX - 4, u32::MAX - 1, u32::MAX];
        for r in &ranges {
            probes.push(r.start.saturating_sub(1));
            probes.push(r.start);
            probes.push(r.start.saturating_add(1));
            probes.push(r.end.saturating_sub(1));
            probes.push(r.end);
            probes.push(r.end.saturating_add(1));
        }
        for _ in 0..512 {
            probes.push(rng.next_u64() as u32);
        }
        for pid in probes {
            let expected = ranges.iter().any(|r| r.contains(&pid));
            assert_eq!(
                idx.contains(pid),
                expected,
                "SnapshotPageAliasIndex mismatch on case {name} pid={pid}"
            );
        }
    }
}

#[test]
fn bound_block_set_matches_btreeset_across_inline_and_heap_boundaries() {
    let mut rng = SplitMix64::new(0x00b0_000d_b10c_0001);
    let mut fast = BoundBlockSet::with_lane_capacity(8);
    let mut oracle: BTreeSet<(u64, usize)> = BTreeSet::new();
    let edge_blocks = [
        0usize, 1, 63, 64, 65, 255, 256, 257, 511, 512, 1023, 1024, 4095,
    ];
    let lanes = [1u64, 2, 17, 1024, u64::MAX - 7];

    for (i, &lane) in lanes.iter().enumerate() {
        for &b in &edge_blocks {
            if (i + b) % 2 == 0 {
                fast.insert(lane, b);
                oracle.insert((lane, b));
            }
        }
    }
    for _ in 0..300 {
        let lane = lanes[rng.next_usize(lanes.len())];
        let b = rng.next_usize(2048);
        fast.insert(lane, b);
        oracle.insert((lane, b));
    }
    for &lane in &lanes {
        for b in 0..2048usize {
            assert_eq!(
                fast.contains(lane, b),
                oracle.contains(&(lane, b)),
                "BoundBlockSet mismatch at lane={lane} block={b}"
            );
        }
        for &b in &edge_blocks {
            assert_eq!(
                fast.contains(lane, b),
                oracle.contains(&(lane, b)),
                "BoundBlockSet edge mismatch at lane={lane} block={b}"
            );
        }
        assert!(!fast.contains(999_999, 0));
    }
}

#[test]
fn pin_and_release_cached_blocks_differential_matches_legacy_oracle() {
    let world = crate::rank_group::RankWorld::new(vec![0]).expect("world");
    let page_tokens = 16usize;

    // Test all three structural modes:
    // 0 = synced ResidentChainIndex (asserts sync & structural_epoch preserved!)
    // 1 = unsynced ResidentChainIndex (direct DerefMut)
    // 2 = duplicate slots (poisoned/inflight/disjoint-page duplicates in ring)
    for mode in 0..3usize {
        let mut rng = SplitMix64::new(0x9100_0000 + mode as u64);
        let mut fast = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens,
                ..Default::default()
            },
            0,
            &world,
        );
        let mut oracle = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens,
                ..Default::default()
            },
            0,
            &world,
        );
        fast.page_tokens = page_tokens;
        oracle.page_tokens = page_tokens;

        let mut all_digests: Vec<BlockDigest> = Vec::new();
        let mut all_slots: Vec<i64> = Vec::new();

        // Populate pooled, contiguous, poisoned, and in-flight entries
        for i in 0..18usize {
            let slot = if mode == 2 && i == 5 {
                104 // duplicate slot with entry 4!
            } else if mode == 2 && i == 9 {
                108 // duplicate slot with entry 8!
            } else {
                100 + i as i64
            };
            let blocks = 4 + (i % 6);
            let mut e_fast = make_pooled_cached_with_blocks(
                slot,
                (i + 1) as u64,
                page_tokens,
                blocks,
                (i * 32) as i32,
                (i + 1) as u32,
            );
            // Make every 4th entry contiguous (pages.is_empty())
            if i % 4 == 0 {
                e_fast.pages.clear();
                e_fast.page_base = (i * 32) as i64;
            }
            if mode == 2 && i == 4 {
                e_fast.poisoned = true;
            }
            if mode == 2 && i == 8 {
                e_fast.row_reuse_inflight = true;
            }
            let ch = crate::session_cache::BlockChain::new(
                page_tokens,
                [0u8; 32],
                &e_fast.key.prefix.tokens,
            );
            all_digests.extend_from_slice(ch.hashes());
            all_slots.push(slot);

            let e_oracle = CachedPrefix {
                key: e_fast.key.clone(),
                slot: e_fast.slot,
                page_base: e_fast.page_base,
                pages: e_fast.pages.clone(),
                lease: None,
                stored_pages: e_fast.stored_pages,
                page_count: e_fast.page_count,
                snapshot_pages: e_fast.snapshot_pages.clone(),
                in_use: e_fast.in_use,
                shared_readers: e_fast.shared_readers,
                row_reuse_inflight: e_fast.row_reuse_inflight,
                poisoned: e_fast.poisoned,
                host_origin: None,
                writer: None,
                seq: e_fast.seq,
                last_used: e_fast.last_used,
                last_active_ms: 0,
                arm: e_fast.arm,
                chain: None,
                link: e_fast.link,
            };
            fast.cached.push_back(e_fast);
            oracle.cached.push_back(e_oracle);
        }
        // Unknown digest + absent slot for miss paths
        all_digests.push([0xde; 16]);
        all_slots.push(9_999);

        // Seed 4 peer blocks into both peer_block_cache instances
        let mut peer_digests = Vec::new();
        for p in 0..4u8 {
            let d = [0xab + p; 16];
            fast.peer_block_cache.insert(d, 50_000 + u32::from(p), None);
            oracle
                .peer_block_cache
                .insert(d, 50_000 + u32::from(p), None);
            peer_digests.push(d);
        }

        let dm_f = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 16,
        )));
        let dm_o = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 16,
        )));
        let mut ep_f = DualModeEpochState::new(dm_f, NarrowGraphMenu::default());
        let mut ep_o = DualModeEpochState::new(dm_o, NarrowGraphMenu::default());

        let _ = ep_f.digests.refresh_cached(&fast.cached, page_tokens);
        let _ = ep_o.digests.refresh_cached(&oracle.cached, page_tokens);

        if mode == 0 {
            fast.resident_chain_index
                .ensure_synced(&fast.cached, page_tokens);
            assert!(fast.resident_chain_index.is_synced_to_ring(&fast.cached));
        }
        let initial_struct_epoch = fast.cached.structural_epoch();

        let mut slot_hint: Option<(i64, usize)> = None;
        for step in 0..250usize {
            match rng.next_usize(4) {
                0 => {
                    // Single pin_cached_block
                    let d = all_digests[rng.next_usize(all_digests.len())];
                    let rf = fast.pin_cached_block(&ep_f, d);
                    let ro = legacy_pin_cached_block(&mut oracle, &ep_o, d);
                    assert_eq!(rf, ro, "mode={mode} step={step} pin_cached_block mismatch");
                }
                1 => {
                    // Batch pin_dual_mode_block_with_slot_hint (mix of cached + peer + miss)
                    for _ in 0..6 {
                        let d = if rng.next_usize(5) == 0 {
                            peer_digests[rng.next_usize(peer_digests.len())]
                        } else {
                            all_digests[rng.next_usize(all_digests.len())]
                        };
                        let rf = fast.pin_dual_mode_block_with_slot_hint(&ep_f, d, &mut slot_hint);
                        let ro = if let Some((pid, slot)) =
                            legacy_pin_cached_block(&mut oracle, &ep_o, d)
                        {
                            Some((pid, PinnedBlockSource::CacheSlot(slot)))
                        } else {
                            oracle
                                .peer_block_cache
                                .pin(d)
                                .map(|pid| (pid, PinnedBlockSource::PeerBlock(d)))
                        };
                        assert_eq!(
                            rf, ro,
                            "mode={mode} step={step} pin_dual_mode_block_with_slot_hint mismatch"
                        );
                    }
                }
                2 => {
                    // release_cached_pins (single-slot burst OR interleaved multi-slot)
                    let mut batch = Vec::new();
                    if rng.next_usize(2) == 0 {
                        let s = all_slots[rng.next_usize(all_slots.len())];
                        let n = 1 + rng.next_usize(8);
                        batch.resize(n, s);
                    } else {
                        let n = rng.next_usize(12);
                        for _ in 0..n {
                            batch.push(all_slots[rng.next_usize(all_slots.len())]);
                        }
                    }
                    fast.release_cached_pins(&batch);
                    legacy_release_cached_pins(&mut oracle, &batch);
                }
                _ => {
                    // release_pinned_blocks (mixed CacheSlot + PeerBlock)
                    let n = rng.next_usize(14);
                    let mut batch = Vec::with_capacity(n);
                    for _ in 0..n {
                        if rng.next_usize(3) == 0 {
                            let d = peer_digests[rng.next_usize(peer_digests.len())];
                            batch.push(PinnedBlockSource::PeerBlock(d));
                        } else {
                            let s = all_slots[rng.next_usize(all_slots.len())];
                            batch.push(PinnedBlockSource::CacheSlot(s));
                        }
                    }
                    fast.release_pinned_blocks(&batch);
                    legacy_release_pinned_blocks(&mut oracle, &batch);
                }
            }

            if mode == 0 {
                assert!(
                    fast.resident_chain_index.is_synced_to_ring(&fast.cached),
                    "mode=0 step={step}: ResidentChainIndex must stay synced!"
                );
                assert_eq!(
                    fast.cached.structural_epoch(),
                    initial_struct_epoch,
                    "mode=0 step={step}: structural_epoch must not bump on pin/release!"
                );
            }

            for (idx, (ef, eo)) in fast.cached.iter().zip(oracle.cached.iter()).enumerate() {
                assert_eq!(
                    (
                        ef.slot,
                        ef.in_use,
                        ef.shared_readers,
                        ef.is_shared_or_forked()
                    ),
                    (
                        eo.slot,
                        eo.in_use,
                        eo.shared_readers,
                        eo.is_shared_or_forked()
                    ),
                    "mode={mode} step={step} entry {idx} state diverged"
                );
            }
            assert_eq!(
                fast.peer_block_cache.reclaimable_pages(),
                oracle.peer_block_cache.reclaimable_pages(),
                "mode={mode} step={step} peer_block_cache reclaimable diverged"
            );
        }
    }
}

#[test]
fn cached_idle_reclaimable_pages_versioned_invalidates_on_every_ring_mutation() {
    let world = crate::rank_group::RankWorld::new(vec![0]).expect("world");
    let pool = PagePool::new(256);
    let mut serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens: 16,
            ..Default::default()
        },
        0,
        &world,
    );
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 16,
    )));
    let mut epoch = DualModeEpochState::new(dm, NarrowGraphMenu::default());

    assert_eq!(epoch.cached_idle_reclaimable_pages(&serving), 0);

    // Push idle entry owning 3 pages
    let mut e0 = make_cached(
        10,
        1,
        1,
        vec![1, 2, 3],
        0,
        3,
        Some(pool.lease(3).unwrap()),
        None,
        false,
    );
    e0.in_use = false;
    serving.cached.push_back(e0);
    assert_eq!(epoch.cached_idle_reclaimable_pages(&serving), 3);
    // Repeat unchanged -> fast O(1) hit
    assert_eq!(epoch.cached_idle_reclaimable_pages(&serving), 3);

    serving
        .resident_chain_index
        .ensure_synced(&serving.cached, 16);
    let general = serving.cached.epoch();
    let reclaim = serving.cached.reclaim_epoch();
    let key = epoch.reclaimable_ring_key;
    serving
        .cached
        .mutate_metadata_at(0, &mut serving.resident_chain_index, |e| {
            e.last_active_ms = 123;
        });
    assert_ne!(serving.cached.epoch(), general);
    assert_eq!(serving.cached.reclaim_epoch(), reclaim);
    assert_eq!(epoch.cached_idle_reclaimable_pages(&serving), 3);
    assert_eq!(epoch.reclaimable_ring_key, key);

    serving
        .cached
        .mutate_metadata_at(0, &mut serving.resident_chain_index, |e| e.claim_reader());
    assert_ne!(serving.cached.reclaim_epoch(), reclaim);
    assert_eq!(epoch.cached_idle_reclaimable_pages(&serving), 0);
    assert_eq!(epoch.cached_idle_reclaimable_pages(&serving), 0);

    // Release via mutate_metadata_at -> returns to 3
    let claimed = serving.cached.reclaim_epoch();
    serving
        .cached
        .mutate_metadata_at(0, &mut serving.resident_chain_index, |e| {
            e.release_reader();
        });
    assert_eq!(epoch.cached_idle_reclaimable_pages(&serving), 3);

    assert_ne!(serving.cached.reclaim_epoch(), claimed);

    // Replace CachedRing wholesale via std::mem::take -> new ring_id must invalidate!
    let _old = std::mem::take(&mut serving.cached);
    assert_eq!(epoch.cached_idle_reclaimable_pages(&serving), 0);
}

#[test]
fn harvest_mirror_blocks_differential_matches_legacy_oracle() {
    let world = crate::rank_group::RankWorld::new(vec![0]).expect("world");
    let page_tokens = 16usize;
    let alias_cases: Vec<(&str, Vec<std::ops::Range<u32>>)> = vec![
        ("all_empty", vec![0..0; 64]),
        ("inline_dense", vec![4..8, 12..16, 0..0]),
        ("sparse_wide", vec![2..5, 400_000..400_010, 10..12]),
    ];
    for (name, snap_pages) in alias_cases {
        let pool = PagePool::new(512);
        let mut serving = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens,
                ..Default::default()
            },
            0,
            &world,
        );
        serving.page_tokens = page_tokens;
        serving.snapshot_pages = snap_pages.clone();
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 16,
        )));
        let mut epoch = DualModeEpochState::new(dm, NarrowGraphMenu::default());

        let mut expected_digests = BTreeSet::new();
        for m in 0..4usize {
            let mut pages = Vec::new();
            let mut leases = Vec::new();
            let mut digests = Vec::new();
            for b in 0..8usize {
                let mut d = [0u8; 16];
                d[0] = m as u8;
                d[1] = b as u8;
                digests.push(d);
                if b == 6 {
                    // Shared/unowned block (lease == None)
                    pages.push(100 + b as i32);
                    leases.push(None);
                } else {
                    let lease = pool.lease(1).expect("lease 1");
                    let pid = lease.pages()[0] as u32;
                    let page_val = if b == 7 { -1 } else { pid as i32 };
                    pages.push(page_val);
                    leases.push(Some(lease));
                    if b < 6 && page_val >= 0 && !snap_pages.iter().any(|r| r.contains(&pid)) {
                        expected_digests.insert(d);
                    }
                }
            }
            epoch.mirrors.insert(
                500 + m as u64,
                LiveMirror {
                    state_slot: m as i64,
                    generation: 1,
                    ids: Arc::new(Vec::new()),
                    sampling: Default::default(),
                    budget: 8,
                    eos_count: 0,
                    consumed_tokens: 6 * page_tokens + 5, // 6 complete blocks, 7th & 8th incomplete
                    pending_token: -1,
                    pages,
                    page_leases: leases,
                    pinned_blocks: Vec::new(),
                    prompt_blocks: Arc::from([]),
                    block_digests: digests,
                    grammar_mask: None,
                },
            );
        }
        serving.clear_all_mirrors(&mut epoch, true);
        let actual: BTreeSet<BlockDigest> = serving.peer_block_cache.digests().collect();
        assert_eq!(actual, expected_digests, "harvest mismatch on case {name}");
    }
}

#[test]
fn anchor_ttl_invalidates_transfer_headroom_without_ring_mutation() {
    use ember_core::{KvHygiene, PageAllocPolicy, PageTier};

    let world = crate::rank_group::RankWorld::new(vec![0]).unwrap();
    let mut serving = crate::serve::sim4::sim::sim_serving(&Default::default(), 0, &world);
    let pool = PagePool::with_tiers(1, 4, KvHygiene::Off, PageAllocPolicy::FirstFit);
    serving.kv_pool = Some(pool.clone());
    serving.cache_now_override = Some(100);
    let mut epoch = DualModeEpochState::new(
        Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            2, 4,
        ))),
        NarrowGraphMenu::default(),
    );
    let chain = Arc::new(crate::session_cache::BlockChain::new(16, [7; 32], &[3; 32]));
    let key = (chain.domain(), *chain.hashes().last().unwrap());
    for (slot, parent, tier) in [
        (10, None, PageTier::Vram),
        (70_000, Some(10), PageTier::HostVmm),
    ] {
        let lease = pool.lease_in_tier(tier, 1).unwrap();
        let mut entry = make_cached(
            slot,
            1,
            1,
            vec![lease.pages()[0] as i32],
            0,
            1,
            Some(lease),
            parent,
            false,
        );
        if parent.is_some() {
            entry.chain = Some(Arc::clone(&chain));
        }
        serving.cached.push_back(entry);
    }
    assert_eq!(epoch.cached_idle_reclaimable_pages(&serving), 1);
    serving
        .continuations
        .create_or_append(
            &serde_json::json!({
                "messages": [{"role": "user", "content": "anchor"}],
                "pinned": true, "ttl_secs": 1
            }),
            None,
            "scope",
            "",
            100,
            |_, _, _, _, _| crate::serve::continuations::PinBasis {
                token_count: 32,
                pin_keys: vec![key],
            },
        )
        .unwrap();
    assert_eq!(epoch.cached_idle_reclaimable_pages(&serving), 0);
    assert_eq!(serving.wide_vram_headroom_pages(&pool, None), 0);
    assert_eq!(serving.evict_idle_vram_prefixes_until(1), 0);
    assert_eq!(pool.tier_stats().vram_free, 0);
    // Transfer fallback calls the physical row allocator directly, without
    // SnapshotRing. Neither the pinned leaf nor its parent may be reclaimed.
    for slot in [10, 70_000] {
        assert_eq!(
            serving.reclaim_transfer_snapshot_row(slot, slot, |_| true, |_| true),
            (None, false)
        );
    }

    serving.cache_now_override = Some(1_101);
    assert_eq!(epoch.cached_idle_reclaimable_pages(&serving), 1);
    assert_eq!(serving.wide_vram_headroom_pages(&pool, None), 1);
    assert_eq!(serving.evict_idle_vram_prefixes_until(1), 2);
    assert_eq!(pool.tier_stats().vram_free, 1);
}

#[test]
fn vram_eviction_reprices_direct_leaves_then_peels_aliases_and_protects_live_forks() {
    use ember_core::{KvHygiene, PageAllocPolicy, PageTier};

    let world = crate::rank_group::RankWorld::new(vec![0]).unwrap();
    let mut serving = crate::serve::sim4::sim::sim_serving(&Default::default(), 0, &world);
    let pool = PagePool::with_tiers(4, 12, KvHygiene::Off, PageAllocPolicy::FirstFit);
    serving.kv_pool = Some(pool.clone());
    let mut add = |slot, parent, tier, seq, active| {
        let lease = pool.lease_in_tier(tier, 1).unwrap();
        let mut e = make_cached(
            slot,
            seq,
            seq,
            vec![lease.pages()[0] as i32],
            0,
            1,
            Some(lease),
            parent,
            false,
        );
        e.in_use = active;
        serving.cached.push_back(e);
    };
    // Both aliases must be removed before the parent becomes a direct leaf.
    add(70_000, Some(10), PageTier::HostVmm, 1, false);
    add(10, None, PageTier::Vram, 2, false);
    add(70_000, Some(10), PageTier::HostVmm, 3, false);
    add(20, None, PageTier::Vram, 4, false);
    add(21, Some(20), PageTier::HostVmm, 5, true);
    add(22, Some(20), PageTier::HostVmm, 6, false);
    add(30, None, PageTier::Vram, 7, false);
    add(31, None, PageTier::Vram, 8, false);

    assert_eq!(serving.evict_idle_vram_prefixes_until(1), 1);
    assert_eq!(
        serving.cached.iter().map(|e| e.slot).collect::<Vec<_>>(),
        [70_000, 10, 70_000, 20, 21, 22, 31]
    );
    assert_eq!(serving.evict_idle_vram_prefixes_until(4), 3);
    assert_eq!(pool.tier_stats().vram_free, 3);
    assert_eq!(
        serving.cached.iter().map(|e| e.slot).collect::<Vec<_>>(),
        [20, 21, 22]
    );
}

#[test]
fn two_tier_vmm_alloc_rank_mirror_page_enforces_vram_and_evicts_vram_only() {
    use ember_core::{KvHygiene, PageAllocPolicy, PagePool, PageTier};

    let world = crate::rank_group::RankWorld::new(vec![0]).expect("world");
    let page_tokens = 16usize;
    let pool = PagePool::with_tiers(4, 16, KvHygiene::Off, PageAllocPolicy::FirstFit);
    let mut serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens,
            ..Default::default()
        },
        0,
        &world,
    );
    serving.page_tokens = page_tokens;
    serving.kv_pool = Some(pool.clone());

    // Exhaust all 4 VRAM pages across one live in_use prefix (2 pages) and one idle VRAM prefix (2 pages),
    // plus one idle Host-VMM-only prefix (4 pages), leaving 12 Host-VMM pages free.
    let live_vram = pool.lease_in_tier(PageTier::Vram, 2).expect("live vram");
    let idle_vram = pool.lease_in_tier(PageTier::Vram, 2).expect("idle vram");
    let idle_host = pool.lease_in_tier(PageTier::HostVmm, 4).expect("idle host");
    assert_eq!(pool.tier_stats().vram_free, 0);
    assert_eq!(pool.free_pages(), 12);

    let mk_prefix = |slot: i64, seq: u64, in_use: bool, lease: ember_core::PageLease| {
        let pages: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
        let stored_pages = lease.len();
        let mut entry = make_cached(
            slot,
            seq,
            seq,
            pages,
            0,
            stored_pages,
            Some(lease),
            None,
            false,
        );
        entry.key.prefix.tokens = (0..stored_pages * page_tokens)
            .map(|i| (slot as u32) * 1000 + i as u32)
            .collect();
        entry.in_use = in_use;
        entry
    };

    serving.cached.push_back(mk_prefix(1, 1, true, live_vram));
    serving.cached.push_back(mk_prefix(2, 2, false, idle_vram));
    serving.cached.push_back(mk_prefix(3, 3, false, idle_host));

    // Even with 12 free HostVmm pages, `alloc_rank_mirror_page` must evict ONLY
    // the idle VRAM prefix (slot 2), preserve the live VRAM prefix (slot 1) and
    // the idle HostVmm prefix (slot 3), and return a VRAM page (`pid < 4`).
    let mut fallback = 900u32;
    let (pid1, lease1) = serving
        .alloc_rank_mirror_page(&mut fallback)
        .expect("vram mirror page 1");
    assert!(pid1 < 4, "mirror page must be in VRAM, got {pid1}");
    assert!(lease1.is_some());
    let surviving_slots: Vec<i64> = serving.cached.iter().map(|e| e.slot).collect();
    assert_eq!(surviving_slots, vec![1, 3]);

    // Take the 2nd freed VRAM page; VRAM is now 100% pinned by live slot 1 while
    // 12 HostVmm pages remain free.
    let (pid2, lease2) = serving
        .alloc_rank_mirror_page(&mut fallback)
        .expect("vram mirror page 2");
    assert!(pid2 < 4, "mirror page 2 must be in VRAM, got {pid2}");
    assert_eq!(pool.tier_stats().vram_free, 0);
    assert_eq!(pool.free_pages(), 12);

    // Next allocation MUST fail closed rather than leaking a HostVmm page (`>= 4`).
    assert!(
        serving.alloc_rank_mirror_page(&mut fallback).is_err(),
        "alloc_rank_mirror_page must refuse HostVmm fallback when VRAM is exhausted"
    );
    // Idle HostVmm prefix (slot 3) must remain untouched after failed VRAM eviction.
    let surviving_after: Vec<i64> = serving.cached.iter().map(|e| e.slot).collect();
    assert_eq!(surviving_after, vec![1, 3]);
    drop((lease1, lease2));
}

#[test]
fn tiered_live_alias_blocks_both_vram_parents_and_avoids_useless_host_peeling() {
    use ember_core::{KvHygiene, PageAllocPolicy, PageTier};
    let world = crate::rank_group::RankWorld::new(vec![0]).unwrap();
    for alias in [30, 70_000] {
        let mut serving = crate::serve::sim4::sim::sim_serving(&Default::default(), 0, &world);
        let pool = PagePool::with_tiers(2, 8, KvHygiene::Off, PageAllocPolicy::FirstFit);
        serving.kv_pool = Some(pool.clone());
        let mut epoch = DualModeEpochState::new(
            Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
                2, 4,
            ))),
            NarrowGraphMenu::default(),
        );
        for (slot, parent) in [
            (10, None),
            (20, None),
            (alias, Some(10)),
            (alias, Some(20)),
            (40, Some(20)),
        ] {
            let tier = if parent.is_none() {
                PageTier::Vram
            } else {
                PageTier::HostVmm
            };
            let lease = pool.lease_in_tier(tier, 1).unwrap();
            let seq = serving.cached.len() as u64 + 1;
            let entry = make_cached(
                slot,
                seq,
                seq,
                vec![lease.pages()[0] as i32],
                0,
                1,
                Some(lease),
                parent,
                false,
            );
            serving.cached.push_back(entry);
        }
        assert_eq!(serving.wide_vram_headroom_pages(&pool, Some(alias)), 0);
        for live in [2, 3] {
            serving.cached[live].in_use = true;
            assert_eq!(epoch.cached_idle_reclaimable_pages(&serving), 0);
            assert_eq!(serving.wide_vram_headroom_pages(&pool, None), 0);
            assert_eq!(serving.evict_idle_vram_prefixes_until(1), 0);
            assert_eq!(serving.cached.len(), 5);
            serving.cached[live].in_use = false;
        }
        assert_eq!(epoch.cached_idle_reclaimable_pages(&serving), 2);
    }
}

#[test]
fn two_tier_vmm_evict_peels_host_vmm_child_to_reclaim_idle_vram_parent() {
    use ember_core::{KvHygiene, PageAllocPolicy, PagePool, PageTier};

    let world = crate::rank_group::RankWorld::new(vec![0]).expect("world");
    let page_tokens = 16usize;
    let pool = PagePool::with_tiers(2, 12, KvHygiene::Off, PageAllocPolicy::FirstFit);
    let mut serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens,
            ..Default::default()
        },
        0,
        &world,
    );
    serving.page_tokens = page_tokens;
    serving.kv_pool = Some(pool.clone());

    // Parent slot 10 owns the 2 VRAM pages; child slot 11 owns 2 HostVmm pages;
    // unrelated root slot 12 owns 2 HostVmm pages (must stay untouched).
    let parent_vram = pool.lease_in_tier(PageTier::Vram, 2).expect("parent vram");
    let child_host = pool
        .lease_in_tier(PageTier::HostVmm, 2)
        .expect("child host");
    let other_host = pool
        .lease_in_tier(PageTier::HostVmm, 2)
        .expect("other host");
    assert_eq!(pool.tier_stats().vram_free, 0);

    let parent_pages: Vec<i32> = parent_vram.pages().iter().map(|&p| p as i32).collect();
    let mut parent = make_cached(
        10,
        1,
        1,
        parent_pages.clone(),
        0,
        2,
        Some(parent_vram),
        None,
        false,
    );
    parent.key.prefix.tokens = vec![1; 32].into();

    let mut child_pages = parent_pages;
    child_pages.extend(child_host.pages().iter().map(|&p| p as i32));
    let mut child = make_cached(
        11,
        2,
        2,
        child_pages,
        0,
        4,
        Some(child_host),
        Some(10),
        false,
    );
    child.key.prefix.tokens = vec![1; 64].into();

    let other_pages: Vec<i32> = other_host.pages().iter().map(|&p| p as i32).collect();
    let mut other = make_cached(12, 3, 3, other_pages, 0, 2, Some(other_host), None, false);
    other.key.prefix.tokens = vec![9; 32].into();

    serving.cached.push_back(parent);
    serving.cached.push_back(child);
    serving.cached.push_back(other);

    let mut fallback = 900u32;
    let (pid, _lease) = serving
        .alloc_rank_mirror_page(&mut fallback)
        .expect("peeling HostVmm child exposes idle VRAM parent");
    assert!(
        pid < 2,
        "must allocate from reclaimed VRAM parent, got {pid}"
    );
    let remaining: Vec<i64> = serving.cached.iter().map(|e| e.slot).collect();
    assert_eq!(
        remaining,
        vec![12],
        "unrelated HostVmm root slot 12 must not be evicted"
    );
}

#[test]
fn two_tier_vmm_report_headroom_live_pages_and_interior_demotion_coherence() {
    use ember_core::{KvHygiene, PageAllocPolicy, PagePool, PageTier};

    let world = crate::rank_group::RankWorld::new(vec![0]).expect("world");
    let page_tokens = 16usize;
    let pool = PagePool::with_tiers(8, 32, KvHygiene::Off, PageAllocPolicy::FirstFit);
    let mut serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens,
            ..Default::default()
        },
        0,
        &world,
    );
    serving.page_tokens = page_tokens;
    serving.kv_pool = Some(pool.clone());

    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 16,
    )));
    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());

    // 1. Seed a 4-block cached prefix `[0, 1, 2, 3]` in VRAM plus a 4-page HostVmm prefix.
    let vram_lease = pool.lease_in_tier(PageTier::Vram, 4).expect("vram lease");
    let host_lease = pool
        .lease_in_tier(PageTier::HostVmm, 4)
        .expect("host lease");
    let vram_pages: Vec<i32> = vram_lease.pages().iter().map(|&p| p as i32).collect();
    let host_pages: Vec<i32> = host_lease.pages().iter().map(|&p| p as i32).collect();
    let vram_tokens: Vec<u32> = (0..4 * page_tokens).map(|i| 100 + i as u32).collect();
    let host_tokens: Vec<u32> = (0..4 * page_tokens).map(|i| 500 + i as u32).collect();
    let mut e_vram = make_cached(
        1,
        1,
        1,
        vram_pages.clone(),
        0,
        4,
        Some(vram_lease),
        None,
        false,
    );
    e_vram.key.prefix.tokens = vram_tokens.as_slice().into();
    let mut e_host = make_cached(
        2,
        2,
        2,
        host_pages.clone(),
        0,
        4,
        Some(host_lease),
        None,
        false,
    );
    e_host.key.prefix.tokens = host_tokens.as_slice().into();
    serving.cached.push_back(e_vram);
    serving.cached.push_back(e_host);

    // Narrow mode forces full cached_blocks refresh and headroom reporting.
    dm.reset_to_narrow_on_idle();
    assert_eq!(dm.active_mode(), ExecutionMode::Narrow);
    let mut empty_lives = Vec::new();
    let rep = serving
        .build_dual_mode_report(&mut epoch, &mut empty_lives, 0, true, false, Vec::new())
        .expect("narrow report");
    assert_eq!(rep.pages_per_rank, 8, "pages_per_rank must be VRAM-only");
    assert_eq!(rep.free_pages, 4, "free_pages must be VRAM-only");
    assert_eq!(
        rep.reclaimable_pages, 4,
        "reclaimable_pages must count only idle VRAM pages, not HostVmm"
    );

    let domain = crate::prefix_cache::CacheSalt::dual_mode_domain(None);
    let vram_chain = crate::session_cache::BlockChain::new(page_tokens, domain, &vram_tokens);
    let host_chain = crate::session_cache::BlockChain::new(page_tokens, domain, &host_tokens);
    let vram_digests = vram_chain.hashes();
    let host_digests = host_chain.hashes();
    for &d in vram_digests {
        assert!(rep.cached_blocks.contains(&d));
    }
    for &d in host_digests {
        assert!(
            !rep.cached_blocks.contains(&d),
            "HostVmm cached blocks must never be advertised for BAR1 P2P"
        );
    }

    // 2. Simulate an in-place interior-page VMM demotion: `pages[1..3]` become HostVmm (`>= 8`)
    // while `first_page` and `last_page` stay unchanged (`CachedEntrySig` identical).
    let demoted_a = pool.lease_in_tier(PageTier::HostVmm, 2).expect("demoted");
    let d0 = demoted_a.pages()[0] as i32;
    let d1 = demoted_a.pages()[1] as i32;
    {
        let entry = &mut serving.cached[0];
        entry.pages[1] = d0;
        entry.pages[2] = d1;
    }
    // Advance `epoch.digests` VMM epoch as `step_vmm_tier_maintenance` does on live boots.
    epoch.digests.sync_vmm_tier_state(Some(8), 1);
    let blocks_after = epoch.digests.refresh_cached_with_peer_versioned(
        &serving.cached,
        (serving.cached.ring_id(), serving.cached.epoch()),
        &serving.peer_block_cache,
        page_tokens,
    );
    assert!(blocks_after.contains(&vram_digests[0]));
    assert!(
        !blocks_after.contains(&vram_digests[1]),
        "interior demoted block 1 must be invalidated immediately"
    );
    assert!(
        !blocks_after.contains(&vram_digests[2]),
        "interior demoted block 2 must be invalidated immediately"
    );
    assert!(blocks_after.contains(&vram_digests[3]));
    assert!(serving.pin_cached_block(&epoch, vram_digests[1]).is_none());
    assert!(serving.pin_cached_block(&epoch, vram_digests[2]).is_none());
    let (pinned0, _) = serving
        .pin_cached_block(&epoch, vram_digests[0])
        .expect("surviving VRAM block 0");
    assert!(pinned0 < 8);
    serving.release_pinned_blocks(&[PinnedBlockSource::CacheSlot(1)]);

    // 3. Defense-in-depth: `harvest_mirror_blocks_with_alias_index` must never insert HostVmm pids.
    let mut alias_index = None;
    let mirror_host_lease = pool
        .lease_in_tier(PageTier::HostVmm, 1)
        .expect("mirror host");
    let mirror_host_pid = mirror_host_lease.pages()[0] as i32;
    serving.harvest_mirror_blocks_with_alias_index(
        LiveMirror {
            state_slot: 0,
            generation: 1,
            ids: Arc::new(Vec::new()),
            sampling: Default::default(),
            budget: 8,
            eos_count: 0,
            consumed_tokens: page_tokens,
            pending_token: -1,
            pages: vec![mirror_host_pid],
            page_leases: vec![Some(mirror_host_lease)],
            pinned_blocks: Vec::new(),
            prompt_blocks: Arc::from([]),
            block_digests: vec![[0xee; 16]],
            grammar_mask: None,
        },
        &mut alias_index,
    );
    assert!(
        serving.peer_block_cache.pin([0xee; 16]).is_none(),
        "HostVmm mirror page must not be harvested into peer_block_cache"
    );

    // 4. Live lane holding a HostVmm page must set `mask_requires_wide` and emit empty `page_ids`
    // in Wide/unmirrored Narrow reports, and emit empty `owner_local_prefix_pages` on NarrowJoin.
    let (mut live_lane, _client) = make_live(vec![0, d0], false);
    live_lane.lane_uid = 42;
    live_lane.slot = 0;
    live_lane.ids = Arc::new((0..2 * page_tokens as u32).collect());
    live_lane.resume.prefix_len = 2 * page_tokens;
    let mut lives_narrow_join = vec![live_lane];
    let join_rep = serving
        .build_dual_mode_report(
            &mut epoch,
            &mut lives_narrow_join,
            0,
            true,
            false,
            Vec::new(),
        )
        .expect("narrow join report");
    assert_eq!(join_rep.new_joins.len(), 1);
    assert!(
        join_rep.new_joins[0].owner_local_prefix_pages.is_empty(),
        "NarrowJoin must withhold owner_local_prefix_pages when any prefix page is in HostVmm"
    );

    // Enrolled unmirrored Narrow lane with a HostVmm page triggers `need_transfer_meta`:
    let lid = dual_mode_lane_id(0, 42);
    epoch.enrolled_lanes.insert(lid);
    let unmirrored_rep = serving
        .build_dual_mode_report(
            &mut epoch,
            &mut lives_narrow_join,
            0,
            true,
            false,
            Vec::new(),
        )
        .expect("unmirrored narrow report");
    assert!(
        unmirrored_rep.mask_requires_wide,
        "live lane holding a HostVmm page must set mask_requires_wide"
    );
    assert_eq!(unmirrored_rep.lanes.len(), 1);
    assert!(
        unmirrored_rep.lanes[0].page_ids.is_empty(),
        "live lane holding a HostVmm page must not leak HostVmm pids in page_ids"
    );
    drop(demoted_a);
}

#[test]
fn build_dual_mode_report_gates_host_vmm_sharded_kv_scan_across_modes_and_tiers() {
    use ember_core::PageTier;

    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let page_tokens = 16usize;
    let pool = PagePool::with_tiers(
        32,
        32,
        ember_core::KvHygiene::Off,
        ember_core::PageAllocPolicy::FirstFit,
    );
    let mut serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens,
            ..Default::default()
        },
        0,
        &world,
    );
    serving.page_tokens = page_tokens;
    serving.mtp_policy.draft_tokens = 5;
    serving.kv_pool = Some(pool.clone());
    assert_eq!(
        serving.vmm_vram_page_limit(),
        Some(32),
        "lock-free vmm_vram_page_limit must match PagePool::vram_boundary"
    );

    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 16,
    )));
    dm.cp_sharded_kv()
        .install_menu(crate::dual_mode::sharded_kv::CpShardedKvGraphMenu {
            enabled: true,
            group_size: 4,
            capacities: vec![1, 2, 4],
            min_context_tokens: 4 * page_tokens,
            single_rank_page_table_width: 0,
            split_pairs: vec![crate::dual_mode::live::NarrowSplitMenuEntry {
                batch: 4,
                width: 6,
                proposal_width: 6,
                drafts: 5,
                packed: 24,
                proposal_graph: "cp4_packed-proposal4x6-drafts5".into(),
                verify_graph: "cp4_packed-verify4x6-drafts5-tokens24".into(),
            }],
            width1_graphs: Vec::new(),
            dense_graphs: Vec::new(),
        });

    let mut narrow_menu = NarrowGraphMenu::default();
    narrow_menu
        .split_pairs
        .push(crate::dual_mode::live::NarrowSplitMenuEntry {
            batch: 16,
            width: 16,
            proposal_width: 6,
            drafts: 5,
            packed: 64,
            proposal_graph: "narrow-packed-proposal16x6-drafts5".into(),
            verify_graph: "narrow-packed-verify16x16-drafts5-tokens64".into(),
        });
    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), narrow_menu);
    assert_eq!(epoch.lookahead_tokens(5), 16);

    let vram_lease = pool.lease_in_tier(PageTier::Vram, 4).expect("vram lease");
    let vram_pages: Vec<i32> = vram_lease.pages().iter().map(|&p| p as i32).collect();
    let (mut lane, _client) = make_live(vram_pages.clone(), false);
    lane.lane_uid = 77;
    lane.slot = 0;
    lane.pool_lease = Some(vram_lease);
    let lid = dual_mode_lane_id(0, lane.lane_uid);
    epoch.enrolled_lanes.insert(lid);
    epoch.mirrored_lanes.insert(lid);
    epoch.narrow_slots_by_lane.insert(lid, 0);
    let mut lives = vec![lane];

    // 1. Narrow mode, `host_vmm_in_use == 0`: fast O(1) skip -> `false`, exact pooled `active_pages`.
    let rep_vram = serving
        .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
        .expect("narrow vram report");
    assert!(!rep_vram.sharded_kv_host_vmm_blocked);
    assert_eq!(rep_vram.active_pages, 4);
    assert_eq!(rep_vram.lookahead_tokens, 16);

    // 2. Host-VMM page leased ONLY by an idle cached prefix (not any live lane or mirror):
    //    `host_vmm_in_use > 0` triggers the page scan and still returns `false`.
    let idle_host_lease = pool.lease_in_tier(PageTier::HostVmm, 2).expect("idle host");
    let rep_idle_host = serving
        .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
        .expect("narrow idle-host report");
    assert!(!rep_idle_host.sharded_kv_host_vmm_blocked);

    // 3. Narrow mode with a Host-VMM page on a follower `LiveMirror`: MUST block (`true`).
    let mirror_host_pid = idle_host_lease.pages()[0] as i32;
    epoch.mirrors.insert(
        999,
        LiveMirror {
            state_slot: 1,
            generation: 1,
            ids: Arc::new(Vec::new()),
            sampling: Default::default(),
            budget: 8,
            eos_count: 0,
            consumed_tokens: page_tokens,
            pending_token: 1,
            pages: vec![mirror_host_pid],
            page_leases: Vec::new(),
            pinned_blocks: Vec::new(),
            prompt_blocks: Arc::from([]),
            block_digests: Vec::new(),
            grammar_mask: None,
        },
    );
    let rep_mirror_host = serving
        .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
        .expect("narrow mirror-host report");
    assert!(
        rep_mirror_host.sharded_kv_host_vmm_blocked,
        "Narrow follower mirror holding a HostVmm page must block sharded-KV entry"
    );
    epoch.mirrors.remove(&999);

    // 4. Narrow mode with a Host-VMM page on an owned `Live` lane: MUST block (`true`).
    lives[0].pages.push(mirror_host_pid);
    let rep_live_host = serving
        .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
        .expect("narrow live-host report");
    assert!(
        rep_live_host.sharded_kv_host_vmm_blocked,
        "Narrow live lane holding a HostVmm page must block sharded-KV entry"
    );

    // 5. Wide mode with the exact same Host-VMM live lane: skipped (`false`).
    let _ = dm.observe_wave(crate::dual_mode::DualModeObservation {
        active_lanes: 64,
        active_fleet_pages: 4096,
        pages_per_rank: 32,
        min_peer_free_pages: 16,
        pending_mirror_pages: 0,
    });
    assert_eq!(dm.active_mode(), ExecutionMode::Wide);
    let rep_wide_host = serving
        .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
        .expect("wide host report");
    assert!(
        !rep_wide_host.sharded_kv_host_vmm_blocked,
        "Wide mode never reads sharded_kv_host_vmm_blocked and must elide the Host-VMM scan"
    );
    drop(idle_host_lease);
}

#[test]
fn collect_narrow_cohort_stage_data_borrows_page_slices_zero_copy() {
    let world = crate::rank_group::RankWorld::new(vec![0, 1]).expect("world");
    let serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens: 16,
            ..Default::default()
        },
        0,
        &world,
    );
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 16,
    )));
    let mut epoch = DualModeEpochState::new(dm, NarrowGraphMenu::default());

    let (mut owned, _client) = make_live((0..256).collect(), false);
    owned.lane_uid = 11;
    let owned_id = dual_mode_lane_id(0, owned.lane_uid);
    let mirror_id = dual_mode_lane_id(1, 22);
    epoch.mirrors.insert(
        mirror_id,
        LiveMirror {
            state_slot: 1,
            generation: 2,
            ids: Arc::new(Vec::new()),
            sampling: Default::default(),
            budget: 16,
            eos_count: 1,
            consumed_tokens: 256 * 16,
            pending_token: 42,
            pages: (1000..1256).collect(),
            page_leases: Vec::new(),
            pinned_blocks: Vec::new(),
            prompt_blocks: Arc::from([]),
            block_digests: Vec::new(),
            grammar_mask: None,
        },
    );
    let lives = vec![owned];
    let cohort = vec![
        NarrowCohortSlot {
            lane_id: owned_id,
            owner_rank: 0,
            narrow_slot: 0,
            desired_tokens: 1,
            width_one: true,
            mask: None,
        },
        NarrowCohortSlot {
            lane_id: mirror_id,
            owner_rank: 1,
            narrow_slot: 1,
            desired_tokens: 1,
            width_one: true,
            mask: None,
        },
    ];
    let (rows, _, _) = serving
        .collect_narrow_cohort_stage_data(&epoch, &lives, &cohort)
        .expect("stage rows");
    assert_eq!(rows.len(), 2);
    assert!(
        std::ptr::eq(rows[0].pages.as_ptr(), lives[0].pages.as_ptr()),
        "owned NarrowStageRow must borrow lane.pages directly without cloning"
    );
    assert!(
        std::ptr::eq(
            rows[1].pages.as_ptr(),
            epoch.mirrors.get(&mirror_id).unwrap().pages.as_ptr()
        ),
        "follower NarrowStageRow must borrow mirror.pages directly without cloning"
    );
}

#[test]
fn wide_prefill_and_hetero_decisions_populate_fleet_live_lanes_for_steady_wide_bypass() {
    use crate::rank_group::{
        decide_dp_ep_step, DpEpPrefillCandidate, DpEpRankStepReport, DpEpStepKind,
    };

    let policy = DualModePolicy::for_narrow_lanes(4, 16);
    let dm = Arc::new(DualModeWorldState::new(policy));
    let epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
    let _ = dm.observe_wave(crate::dual_mode::DualModeObservation {
        active_lanes: 36,
        active_fleet_pages: 4096,
        pages_per_rank: 65536,
        min_peer_free_pages: 60000,
        pending_mirror_pages: 0,
    });
    assert_eq!(dm.active_mode(), ExecutionMode::Wide);

    let mk_reports = |spec_per_rank: usize, hetero_cap: usize| -> Vec<DpEpRankStepReport> {
        (0..4)
            .map(|rank| {
                let mut r = DpEpRankStepReport::default();
                r.generation = 1;
                r.world_step = 5;
                r.spec_lanes = spec_per_rank;
                r.spec_batch = 16;
                r.spec_width = 6;
                r.spec_packed = 48;
                r.spec_graph = Some("packed-verify16x6-drafts5-tokens48".into());
                r.spec_width_one_graph = Some("speculative16x1".into());
                r.zero_live_full_main_graph = Some("decode1".into());
                r.zero_live_encoder_graph = Some("prefill256".into());
                r.ep_hetero_recv_tokens = hetero_cap;
                r.continuous = true;
                if rank == 0 {
                    r.prefill_waited = 4;
                    r.prefill_bypassed = crate::dp_ep_schedule::DP_EP_PREFILL_BYPASS_CAP;
                    r.prefill_candidates.push(DpEpPrefillCandidate {
                        graph: "terminal_prefill1024".into(),
                        tokens: 1024,
                        capacity: 1024,
                        native: true,
                        complete: true,
                    });
                }
                r
            })
            .collect()
    };

    // 1. Wide C36 (`9 * 4 = 36 > 24 = 1.5 * 16`) with HeteroMain prefill+decode:
    let hetero_dec = decide_dp_ep_step(&mk_reports(9, 16_384));
    assert_eq!(hetero_dec.kind, DpEpStepKind::HeteroMain);
    assert_eq!(hetero_dec.fleet_live_lanes, 36);
    let lb = wide_decision_fleet_lane_lower_bound(&hetero_dec, 6);
    assert_eq!(lb, 36);
    assert!(
        can_skip_steady_wide_dual_mode_turn(&epoch, lb),
        "C36 HeteroMain must keep steady-wide dual-mode barrier bypass active"
    );

    // 2. Wide C36 homogeneous Prefill (hetero disabled):
    let prefill_dec = decide_dp_ep_step(&mk_reports(9, 0));
    assert_eq!(prefill_dec.kind, DpEpStepKind::Prefill);
    assert_eq!(prefill_dec.fleet_live_lanes, 36);
    let lb_p = wide_decision_fleet_lane_lower_bound(&prefill_dec, 6);
    assert_eq!(lb_p, 36);
    assert!(
        can_skip_steady_wide_dual_mode_turn(&epoch, lb_p),
        "C36 homogeneous Prefill must keep steady-wide dual-mode barrier bypass active"
    );

    // 3. Low-load Wide C16 (`4 * 4 = 16 <= 24`): must NOT skip dual_mode_step_turn!
    let low_dec = decide_dp_ep_step(&mk_reports(4, 0));
    assert_eq!(low_dec.kind, DpEpStepKind::Prefill);
    assert_eq!(low_dec.fleet_live_lanes, 16);
    assert!(
        !can_skip_steady_wide_dual_mode_turn(
            &epoch,
            wide_decision_fleet_lane_lower_bound(&low_dec, 6)
        ),
        "C16 <= 24 must still enter dual_mode_step_turn for Wide->Narrow dwell"
    );
}

#[test]
#[ignore = "A/B microbenchmark: run with --release -- --ignored --nocapture --test-threads=1"]
fn bench_dual_mode_vmm_sharded_and_reclaimable_hot_paths() {
    use std::hint::black_box;
    use std::time::Instant;

    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let page_tokens = 128usize;
    let pool = PagePool::with_tiers(
        93_451,
        32_768,
        ember_core::KvHygiene::Off,
        ember_core::PageAllocPolicy::FirstFit,
    );
    let mut serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens,
            ..Default::default()
        },
        0,
        &world,
    );
    serving.page_tokens = page_tokens;
    serving.mtp_policy.draft_tokens = 5;
    serving.kv_pool = Some(pool.clone());

    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 16,
    )));
    dm.cp_sharded_kv()
        .install_menu(crate::dual_mode::sharded_kv::CpShardedKvGraphMenu {
            enabled: true,
            group_size: 4,
            capacities: vec![1, 2, 4],
            min_context_tokens: 49_152,
            single_rank_page_table_width: 0,
            split_pairs: vec![crate::dual_mode::live::NarrowSplitMenuEntry {
                batch: 4,
                width: 16,
                proposal_width: 6,
                drafts: 5,
                packed: 64,
                proposal_graph: "cp4_packed-proposal4x6-drafts5".into(),
                verify_graph: "cp4_packed-verify4x16-drafts5-tokens64".into(),
            }],
            width1_graphs: Vec::new(),
            dense_graphs: Vec::new(),
        });
    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());

    // A. Wide C256 (64 lanes/rank * 1,024 pages = 65,536 pages/rank) under Two-Tier VMM:
    let mut wide_lives: Vec<Live> = (0..64usize)
        .map(|i| {
            let lease = pool
                .lease_in_tier(ember_core::PageTier::Vram, 1_024)
                .expect("lease 1024");
            let pages: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
            let (mut l, _c) = make_live(pages, false);
            l.lane_uid = i as u64 + 1;
            l.slot = i as i64;
            l.pool_lease = Some(lease);
            l
        })
        .collect();
    let _ = dm.observe_wave(crate::dual_mode::DualModeObservation {
        active_lanes: 256,
        active_fleet_pages: 65_536,
        pages_per_rank: 93_451,
        min_peer_free_pages: 20_000,
        pending_mirror_pages: 0,
    });
    let iters = 2_000usize;
    let t_legacy_vmm = Instant::now();
    for _ in 0..iters {
        let lim = pool.tier_stats().vram_capacity as u32;
        let blocked = wide_lives.iter().any(|l| {
            !l.done
                && !l.host_return_pending()
                && l.pages.iter().any(|&p| p >= 0 && (p as u32) >= lim)
        });
        black_box(blocked);
    }
    let legacy_wide_vmm_ns = t_legacy_vmm.elapsed().as_nanos() as f64 / iters as f64;
    let t_new_wide = Instant::now();
    for _ in 0..iters {
        let rep = serving
            .build_dual_mode_report(&mut epoch, &mut wide_lives, 0, true, false, Vec::new())
            .expect("wide report");
        black_box(rep);
    }
    let new_wide_report_ns = t_new_wide.elapsed().as_nanos() as f64 / iters as f64;

    // B. Wide 512-entry ring: legacy sort+bsearch vs direct count vs router cache hit.
    let small_pool = PagePool::new(4096);
    let mut ring = crate::serve::cache::CachedRing::new();
    for i in 0..512i64 {
        let lease = small_pool.lease(2).expect("lease");
        let mut entry = crate::serve::tests::cached(&[1, 2, 3, 4], i, 0, 2);
        entry.lease = Some(lease);
        entry.in_use = i % 16 == 15;
        entry.link = Some(crate::serve::cache::ChainLink {
            parent: (i % 4 != 0).then_some(i - 1),
            reply: false,
            stored_alloc: 0,
            stored_turns: 0,
            had_child: false,
            shared_or_forked: false,
            reused: false,
        });
        ring.push_back(entry);
    }
    let iters_r = 20_000usize;
    let t_legacy_rec = Instant::now();
    for _ in 0..iters_r {
        let mut blocked = crate::serve::cache::slots_with_live_subtree(&ring);
        blocked.sort_unstable();
        let sum: usize = ring
            .iter()
            .filter(|e| blocked.binary_search(&e.slot).is_err())
            .filter_map(|e| e.lease.as_ref().map(ember_core::PageLease::len))
            .sum();
        black_box(sum);
    }
    let legacy_rec_ns = t_legacy_rec.elapsed().as_nanos() as f64 / iters_r as f64;

    let t_new_rec = Instant::now();
    for _ in 0..iters_r {
        black_box(crate::serve::cache::idle_cached_reclaimable_pages_fast(
            &ring,
        ));
    }
    let new_rec_ns = t_new_rec.elapsed().as_nanos() as f64 / iters_r as f64;

    let mut cache = crate::serve::dp_ep_wave::IdlePrefixPages::default();
    let t_cached_rec = Instant::now();
    for _ in 0..iters_r {
        black_box(cache.get(&ring, None));
    }
    let cached_rec_ns = t_cached_rec.elapsed().as_nanos() as f64 / iters_r as f64;

    // C. Narrow steady decode C8 `CpShardedKvCoordinator` path:
    let eight_lanes: Vec<DualModeLaneReport> = (0..8)
        .map(|i| DualModeLaneReport {
            lane_id: 200 + i as u64,
            owner_rank: i % 4,
            slot: i,
            narrow_slot: Some(i),
            generation: 1,
            consumed_tokens: 24_000,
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
        })
        .collect();
    let eight_refs: Vec<&DualModeLaneReport> = eight_lanes.iter().collect();
    let r0 = DualModeRankReport {
        lanes: eight_lanes.clone(),
        ..Default::default()
    };
    let reps_c8 = [
        r0,
        DualModeRankReport::default(),
        DualModeRankReport::default(),
        DualModeRankReport::default(),
    ];
    let iters_s = 100_000usize;
    let t_sharded = Instant::now();
    for _ in 0..iters_s {
        let eff = dm
            .cp_sharded_kv()
            .effective_narrow_fleet_pages(&reps_c8, 4, 128, 0, 1600);
        dm.cp_sharded_kv().prune_to_live_lanes(&eight_refs);
        let act = dm.cp_sharded_kv().plan_decode_step(
            &reps_c8,
            4,
            128,
            &eight_refs,
            8,
            0,
            48,
            false,
            false,
            false,
            false,
        );
        black_box((eff, act));
    }
    let sharded_c8_ns = t_sharded.elapsed().as_nanos() as f64 / iters_s as f64;

    eprintln!(
        "BENCH wide_c256_vmm: legacy_scan_alone={legacy_wide_vmm_ns:.1}ns vs new_full_build_dual_mode_report={new_wide_report_ns:.1}ns"
    );
    eprintln!(
        "BENCH wide_reclaimable_512: legacy_sort_bsearch={legacy_rec_ns:.1}ns -> live_subtree_presence={new_rec_ns:.1}ns -> epoch_memoized={cached_rec_ns:.2}ns"
    );
    eprintln!("BENCH narrow_c8_sharded_kv_lockfree (eff+prune+plan): {sharded_c8_ns:.1}ns/step");
}

#[test]
fn sync_parked_checkpoints_published_only_avoids_epoch_digest_rebuilds_and_preserves_publication() {
    use crate::prefix_cache::CacheSalt;
    use crate::session_cache::BlockChain;
    use ember_core::{EpCodec, EpExpertLayout, ParallelismContract};

    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let contract = ParallelismContract::dp_ep(
        4,
        EpCodec::Mxfp8,
        EpCodec::Mxfp8,
        EpExpertLayout::Interleaved,
        false,
    )
    .expect("DP4-EP4 contract")
    .with_dp_ep_narrow_lanes(8)
    .expect("dual-mode narrow cap");
    world
        .install_parallelism(contract)
        .expect("install dual-mode parallelism");
    let dm = world.dual_mode_arc().expect("dual-mode world");

    let pool = PagePool::new(512);
    let mut serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens: 16,
            ..Default::default()
        },
        0,
        &world,
    );
    serving.page_tokens = 16;
    serving.slot_lo = 65;
    serving.slot_hi = 164;
    serving.session_cache = true;

    for idx in 0..6i64 {
        let slot = 65 + idx;
        let seq = (idx + 1) as u64;
        let p0 = (idx * 2) as i32;
        serving.prefix_seq = seq;
        serving.cached.push_back(make_cached(
            slot,
            seq,
            seq,
            vec![p0, p0 + 1],
            i64::from(p0),
            2,
            pool.lease(2).ok(),
            None,
            false,
        ));
    }

    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());

    // 1. Initial epoch published-only sync publishes every parked checkpoint into
    //    `DualModeWorldState` without building `epoch.digests`.
    serving.sync_parked_checkpoints_published_only(&mut epoch);
    assert_eq!(dm.parked_checkpoint_count(), 6);
    assert_eq!(
        epoch.digests.cached_rebuilds(),
        0,
        "published-only sync must not eagerly rebuild epoch.digests"
    );
    assert_eq!(
        epoch.last_synced_cached_sig,
        Some(serving.cached_head_sig())
    );

    // 2. Simulate Wide step front-insertion (`insert_checkpoint` uses `push_front`)
    //    followed by mutator `sync_wide_parked_checkpoints_if_dirty()` and end-of-step
    //    `sync_parked_checkpoints_published_only`: zero `epoch.digests` rebuilds and
    //    an O(1) fast-path hit inside `wide_parked_sync`.
    let slot_71_tokens: Vec<u32> = (0..32u32).map(|k| 7u32.wrapping_mul(64) + k).collect();
    serving.prefix_seq = 7;
    serving.cached.push_front(make_cached(
        71,
        7,
        7,
        vec![20, 21],
        20,
        2,
        pool.lease(2).ok(),
        None,
        true,
    ));
    let fast_hits_before = dm.wide_parked_fast_path_hits(0);
    serving.sync_wide_parked_checkpoints_if_dirty();
    serving.sync_parked_checkpoints_published_only(&mut epoch);
    assert_eq!(dm.parked_checkpoint_count(), 7);
    assert_eq!(
        epoch.digests.cached_rebuilds(),
        0,
        "Wide post-step sync must not duplicate digest rebuilds in epoch.digests"
    );
    assert!(
        dm.wide_parked_fast_path_hits(0) > fast_hits_before,
        "post-step sync must hit wide_parked_sync O(1) fast path when already synced"
    );

    // 3. `sync_parked_checkpoints_if_dirty` also publishes newly inserted entries
    //    without rebuilding `epoch.digests`.
    let slot_72_tokens: Vec<u32> = (0..32u32).map(|k| 8u32.wrapping_mul(64) + k).collect();
    serving.prefix_seq = 8;
    serving.cached.push_front(make_cached(
        72,
        8,
        8,
        vec![22, 23],
        22,
        2,
        pool.lease(2).ok(),
        None,
        true,
    ));
    serving.sync_parked_checkpoints_if_dirty(&mut epoch);
    assert_eq!(dm.parked_checkpoint_count(), 8);
    assert_eq!(
        epoch.digests.cached_rebuilds(),
        0,
        "dirty published sync must keep epoch.digests lazy"
    );

    // 4. Lock-free `has_narrow_published_heads` fast path preserves exact
    //    empty -> published -> rank-pruned -> empty transitions.
    let key_r0: NarrowHeadKey = (32, 0x1111, true, false);
    let key_r1: NarrowHeadKey = (32, 0x2222, true, false);
    assert!(!dm.has_narrow_published_head(key_r0));
    dm.note_narrow_published_head(0, 72, key_r0);
    dm.note_narrow_published_head(1, 90, key_r1);
    assert!(dm.has_narrow_published_head(key_r0));
    assert!(dm.has_narrow_published_head(key_r1));

    // Evict slot 72; published-only sync prunes both parked checkpoint and rank-0
    // published head without touching rank 1 or rebuilding `epoch.digests`.
    serving.cached.retain(|e| e.slot != 72);
    serving.sync_parked_checkpoints_published_only(&mut epoch);
    assert_eq!(dm.parked_checkpoint_count(), 7);
    assert!(!dm.has_narrow_published_head(key_r0));
    assert!(dm.has_narrow_published_head(key_r1));
    assert_eq!(epoch.digests.cached_rebuilds(), 0);

    dm.prune_narrow_published_heads(1, |_| false);
    assert!(!dm.has_narrow_published_head(key_r1));

    // 5. On-demand `epoch.digests` consumer (`refresh_cached_with_peer_versioned` +
    //    `pin_cached_block`) still resolves surviving blocks and rejects evicted ones.
    serving.sync_epoch_digests_vmm_state(&mut epoch);
    let _ = epoch.digests.refresh_cached_with_peer_versioned(
        &serving.cached,
        (serving.cached.ring_id(), serving.cached.epoch()),
        &serving.peer_block_cache,
        16,
    );
    let dm_domain = CacheSalt::dual_mode_domain(None);
    let d_71 = BlockChain::new(16, dm_domain, &slot_71_tokens).hashes()[0];
    let d_72 = BlockChain::new(16, dm_domain, &slot_72_tokens).hashes()[0];
    assert_eq!(serving.pin_cached_block(&epoch, d_71), Some((20, 71)));
    assert_eq!(serving.pin_cached_block(&epoch, d_72), None);
    serving.release_cached_pins(&[71]);
}

#[test]
fn steady_wide_skip_prunes_retired_digest_lanes_and_drops_prompt_arcs() {
    use ember_core::{EpCodec, EpExpertLayout, ParallelismContract};

    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let contract = ParallelismContract::dp_ep(
        4,
        EpCodec::Mxfp8,
        EpCodec::Mxfp8,
        EpExpertLayout::Interleaved,
        false,
    )
    .expect("DP4-EP4 contract")
    .with_dp_ep_narrow_lanes(32)
    .expect("dual-mode narrow cap");
    world
        .install_parallelism(contract)
        .expect("install dual-mode parallelism");
    let dm = world.dual_mode_arc().expect("dual-mode world");
    let serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens: 16,
            ..Default::default()
        },
        0,
        &world,
    );
    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
    let _ = dm.observe_wave(crate::dual_mode::DualModeObservation {
        active_lanes: 128,
        active_fleet_pages: 4096,
        pages_per_rank: 65536,
        min_peer_free_pages: 60000,
        pending_mirror_pages: 0,
    });
    assert_eq!(dm.active_mode(), ExecutionMode::Wide);
    // Steady Wide mode above the 48-lane skip floor (`32 + 16`).
    assert!(can_skip_steady_wide_dual_mode_turn(&epoch, 128));

    let page_tokens = 16usize;
    let mut retired_arcs: Vec<Arc<Vec<u32>>> = Vec::new();
    let mut next_uid = 1u64;

    // 1. Stack fast path (<= 64 active lanes): simulate 80 sequential Wide
    //    requests retiring while steady-wide skip stays active.
    for wave in 0..80u32 {
        let prompt: Vec<u32> = (0..64u32).map(|i| 10_000 + wave * 64 + i).collect();
        let (mut live, _peer) = make_live(vec![0, 1, 2, 3], false);
        live.lane_uid = next_uid;
        live.ids = Arc::new(prompt);
        let ids_handle = Arc::clone(&live.ids);
        let lid = dual_mode_lane_id(serving.rank, live.lane_uid);
        let _ = epoch.digests.lane_block_digests_seeded_with_salt(
            lid,
            &live.ids,
            &live.out,
            4,
            page_tokens,
            &serving.cached,
            -1,
            None,
        );
        assert_eq!(Arc::strong_count(&ids_handle), 3);
        assert_eq!(epoch.digests.lane_count(), 1);

        // Live lane stays retained while `!lane.done`.
        serving.prune_retired_wide_digest_lanes(&mut epoch, std::slice::from_ref(&live));
        assert_eq!(epoch.digests.lane_count(), 1);

        // Marking `done` immediately drops the digest entry and releases
        // `ids: Arc<Vec<u32>>`.
        live.done = true;
        serving.prune_retired_wide_digest_lanes(&mut epoch, std::slice::from_ref(&live));
        assert_eq!(epoch.digests.lane_count(), 0);
        drop(live);
        assert_eq!(
            Arc::strong_count(&ids_handle),
            1,
            "wave {wave}: retired prompt Arc must be released immediately"
        );
        retired_arcs.push(ids_handle);
        next_uid += 1;
    }
    assert_eq!(retired_arcs.len(), 80);

    // 2. Heap fallback path (> 64 active lanes): 70 live + 10 retired lanes.
    let mut lives = Vec::new();
    let mut _peers = Vec::new();
    let mut large_retired = Vec::new();
    for i in 0..80u32 {
        let prompt: Vec<u32> = (0..32u32).map(|k| 50_000 + i * 32 + k).collect();
        let (mut live, peer) = make_live(vec![0, 1], false);
        live.lane_uid = next_uid;
        live.ids = Arc::new(prompt);
        let ids_handle = Arc::clone(&live.ids);
        let lid = dual_mode_lane_id(serving.rank, live.lane_uid);
        let _ = epoch.digests.lane_block_digests_seeded_with_salt(
            lid,
            &live.ids,
            &live.out,
            2,
            page_tokens,
            &serving.cached,
            -1,
            None,
        );
        if i >= 70 {
            live.done = true;
            large_retired.push(ids_handle);
        }
        lives.push(live);
        _peers.push(peer);
        next_uid += 1;
    }
    assert_eq!(epoch.digests.lane_count(), 80);
    serving.prune_retired_wide_digest_lanes(&mut epoch, &lives);
    assert_eq!(epoch.digests.lane_count(), 70);
    lives.retain(|l| !l.done);
    for (idx, h) in large_retired.into_iter().enumerate() {
        assert_eq!(
            Arc::strong_count(&h),
            1,
            "retired lane {idx} in >64 batch must drop its prompt Arc"
        );
    }
}

#[test]
fn narrow_published_head_residency_matches_live_index_fast_and_fallback_paths() {
    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let mut serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens: 16,
            ..Default::default()
        },
        0,
        &world,
    );
    serving.page_tokens = 16;
    serving.slot_lo = 65;
    serving.slot_hi = 200;
    serving.session_cache = true;

    let pool = PagePool::new(512);
    for idx in 0..8i64 {
        let slot = 65 + idx;
        let seq = (idx + 1) as u64;
        let p0 = (idx * 2) as i32;
        let lease = if slot == 68 {
            None
        } else {
            Some(pool.lease(2).expect("cached lease"))
        };
        serving.cached.push_back(make_cached(
            slot,
            seq,
            seq,
            vec![p0, p0 + 1],
            i64::from(p0),
            2,
            lease,
            None,
            false,
        ));
    }
    // Excluded by the exact LivePhysicalSlotIndex predicate.
    serving.cached.get_mut(1).expect("slot 66").poisoned = true;
    serving
        .cached
        .get_mut(2)
        .expect("slot 67")
        .row_reuse_inflight = true;
    serving.cached.get_mut(3).expect("slot 68").lease = None;

    // Synced resident index: every query is O(1) and never builds the fallback.
    serving
        .resident_chain_index
        .ensure_synced(&serving.cached, serving.page_tokens);
    let oracle =
        LivePhysicalSlotIndex::build(&serving.cached, serving.slot_lo, serving.slot_hi, |s| {
            serving.overflow_virtual(s)
        });
    for slot in [65i64, 66, 67, 68, 69, 70, 71, 72, 73, 199, 999, -1] {
        let mut fallback = None;
        let got = serving.narrow_published_head_resident(slot, &mut fallback);
        assert_eq!(got, oracle.contains(slot), "synced parity at slot {slot}");
        assert!(
            fallback.is_none(),
            "synced path must not build the scan fallback at slot {slot}"
        );
    }

    // Stale resident index: the one-shot fallback matches the old scan and is
    // reused across all queried slots in this sync.
    let lease80 = pool.lease(2).expect("slot 80 lease");
    serving.cached.push_back(make_cached(
        80,
        100,
        100,
        vec![40, 41],
        40,
        2,
        Some(lease80),
        None,
        false,
    ));
    let oracle_stale =
        LivePhysicalSlotIndex::build(&serving.cached, serving.slot_lo, serving.slot_hi, |s| {
            serving.overflow_virtual(s)
        });
    let mut fallback = None;
    for slot in [65i64, 66, 68, 70, 80, 81, 999] {
        let got = serving.narrow_published_head_resident(slot, &mut fallback);
        assert_eq!(
            got,
            oracle_stale.contains(slot),
            "stale-index fallback parity at slot {slot}"
        );
    }
    assert!(
        fallback.is_some(),
        "stale resident index must use the one-shot fallback"
    );

    // Duplicate slots disable the O(1) slot map; the fallback must still match
    // the union semantics of LivePhysicalSlotIndex.
    let lease_dup = pool.lease(2).expect("duplicate lease");
    serving.cached.push_back(make_cached(
        65,
        101,
        101,
        vec![42, 43],
        42,
        2,
        Some(lease_dup),
        None,
        false,
    ));
    serving
        .resident_chain_index
        .ensure_synced(&serving.cached, serving.page_tokens);
    assert!(serving.resident_chain_index.has_duplicate_slots());
    let oracle_dup =
        LivePhysicalSlotIndex::build(&serving.cached, serving.slot_lo, serving.slot_hi, |s| {
            serving.overflow_virtual(s)
        });
    let mut fallback = None;
    for slot in [65i64, 66, 68, 70, 80, 81, 999] {
        let got = serving.narrow_published_head_resident(slot, &mut fallback);
        assert_eq!(
            got,
            oracle_dup.contains(slot),
            "duplicate-slot fallback parity at slot {slot}"
        );
    }
    assert!(
        fallback.is_some(),
        "duplicate-slot resident index must use the one-shot fallback"
    );

    // Distinguish the union rule from first-write/last-write-wins maps: poison
    // either alias of duplicate slot 65 and add an eligible alias for the
    // already-poisoned slot 66.
    let lease_dup_66 = pool.lease(2).expect("duplicate slot 66 lease");
    serving.cached.push_back(make_cached(
        66,
        102,
        102,
        vec![44, 45],
        44,
        2,
        Some(lease_dup_66),
        None,
        false,
    ));
    serving
        .resident_chain_index
        .ensure_synced(&serving.cached, serving.page_tokens);
    assert!(serving.resident_chain_index.has_duplicate_slots());
    let check_dup = |serving: &Serving, slot: i64, expected: bool, label: &str| {
        let oracle =
            LivePhysicalSlotIndex::build(&serving.cached, serving.slot_lo, serving.slot_hi, |s| {
                serving.overflow_virtual(s)
            });
        assert_eq!(oracle.contains(slot), expected, "oracle {label}");
        let mut fallback = None;
        assert_eq!(
            serving.narrow_published_head_resident(slot, &mut fallback),
            expected,
            "duplicate-slot union {label}"
        );
        assert!(fallback.is_some(), "duplicate-slot fallback {label}");
    };

    // Slot 66: poisoned first alias + eligible last alias -> true.
    check_dup(&serving, 66, true, "poisoned-then-live");
    // Slot 65: eligible first alias + poisoned last alias -> still true.
    serving
        .cached
        .get_mut(9)
        .expect("duplicate slot 65")
        .poisoned = true;
    check_dup(&serving, 65, true, "live-then-poisoned");
    // Invert slot 65: poisoned first alias + eligible last alias -> true.
    serving.cached.get_mut(0).expect("first slot 65").poisoned = true;
    serving
        .cached
        .get_mut(9)
        .expect("duplicate slot 65")
        .poisoned = false;
    check_dup(&serving, 65, true, "poisoned-then-live-inverted");
    // Both duplicate aliases ineligible -> false.
    serving
        .cached
        .get_mut(9)
        .expect("duplicate slot 65")
        .poisoned = true;
    check_dup(&serving, 65, false, "both-poisoned");
    serving
        .cached
        .get_mut(10)
        .expect("duplicate slot 66")
        .poisoned = true;
    check_dup(&serving, 66, false, "both-poisoned-66");
}
