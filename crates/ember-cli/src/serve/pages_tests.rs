//! The alias check is the hot part of ring allocation; its bitmap/hash
//! form must answer exactly what the old per-page range walk answered.

use super::*;
use crate::serve::tests::{cached_for, test_boot};

fn fixture(high_page: Option<i32>) -> std::collections::VecDeque<CachedPrefix> {
    let boot = test_boot(0x11, 16);
    let mut cached = std::collections::VecDeque::new();
    for slot in 1..=12 {
        let tokens: Vec<u32> = (0..32).map(|at| (slot as u32) * 100 + at).collect();
        let mut entry = cached_for(&boot, &tokens, slot, 0, 8);
        if slot % 3 == 0 {
            // A legacy entry: a contiguous range, not an id list.
            entry.pages.clear();
            entry.page_base = slot * 50;
            entry.stored_pages = 4;
        } else {
            entry.pages = vec![slot as i32 * 3, slot as i32 * 3 + 1, slot as i32 * 3 + 1];
        }
        if slot == 12 {
            if let Some(page) = high_page {
                entry.pages = vec![page];
            }
        }
        cached.push_back(entry);
    }
    cached
}

fn brute(cached: &std::collections::VecDeque<CachedPrefix>, alias: &std::ops::Range<u32>) -> bool {
    cached.iter().any(|entry| {
        if entry.pages.is_empty() {
            range_overlaps_alias(entry.page_base, entry.stored_pages, alias)
        } else {
            entry.pages.iter().any(|page| {
                u32::try_from(*page).is_ok_and(|page| page >= alias.start && page < alias.end)
            })
        }
    })
}

fn aliases() -> Vec<std::ops::Range<u32>> {
    let mut aliases: Vec<_> = (0..40)
        .map(|at| (at as u32 * 7)..(at as u32 * 7 + 11))
        .collect();
    aliases.push(0..0);
    aliases.push(1_000..2_000);
    aliases.push(4_000_000..4_000_100);
    // The fixture's high page falls outside the bitmap and into the sparse
    // set; this alias must ask the sparse branch, not only the bitmap.
    aliases.push(70_000_000..70_000_010);
    aliases
}

#[test]
fn the_resident_page_index_matches_a_page_by_page_walk() {
    for high in [None, Some(70_000_003)] {
        let cached = fixture(high);
        let pages = ResidentPages::build(&cached);
        for alias in aliases() {
            assert_eq!(
                pages.overlaps_alias(&alias),
                brute(&cached, &alias),
                "alias {alias:?} disagreed (high={high:?})"
            );
        }
    }
}

fn naive_free_page_base(
    cached: &std::collections::VecDeque<CachedPrefix>,
    active: &[(i64, usize)],
    mut base: i64,
    pages: usize,
    ceiling: Option<u64>,
) -> Option<i64> {
    base = base.max(0);
    loop {
        if ceiling.is_some_and(|end| base.saturating_add(pages as i64) > end as i64) {
            return None;
        }
        let mut next: Option<i64> = None;
        for entry in cached {
            if page_ranges_overlap(base, pages, entry.page_base, entry.stored_pages) {
                next = Some(
                    next.unwrap_or(i64::MIN)
                        .max(entry.page_base.saturating_add(entry.stored_pages as i64)),
                );
            }
            if range_overlaps_alias(base, pages, &entry.snapshot_pages) {
                next = Some(
                    next.unwrap_or(i64::MIN)
                        .max(entry.snapshot_pages.end as i64),
                );
            }
        }
        for &(other_base, other_pages) in active {
            if page_ranges_overlap(base, pages, other_base, other_pages) {
                next = Some(
                    next.unwrap_or(i64::MIN)
                        .max(other_base.saturating_add(other_pages as i64)),
                );
            }
        }
        match next {
            Some(next) => base = next.max(base + 1),
            None => return Some(base),
        }
    }
}

#[test]
fn free_page_base_avoiding_matches_naive_oracle_across_aliases_gaps_and_ceilings() {
    let boot = test_boot(0x33, 16);
    let mut cached = std::collections::VecDeque::new();
    let specs = [
        (-5i64, 9usize, 0u32..0u32),
        (0, 6, 10..15),
        (4, 8, 22..26),
        (18, 0, 25..31),
        (40, 12, 55..60),
        (52, 4, 0..0),
        (90, 10, 98..105),
    ];
    for (idx, &(pbase, stored, ref alias)) in specs.iter().enumerate() {
        let tokens = vec![(idx as u32) + 1; 32];
        let mut entry = cached_for(&boot, &tokens, (idx as i64) + 1, pbase, stored);
        entry.pages.clear();
        entry.page_base = pbase;
        entry.stored_pages = stored;
        entry.snapshot_pages = alias.clone();
        cached.push_back(entry);
    }
    let active = [(-2i64, 5usize), (31, 9), (60, 7), (105, 0)];
    for &base in &[-10i64, 0, 1, 5, 11, 14, 15, 21, 30, 39, 50, 88, 104, 120] {
        for &pages in &[0usize, 1, 3, 5, 10, 20, 45] {
            for &ceiling in &[None, Some(0u64), Some(15), Some(68), Some(110), Some(160)] {
                let got = free_page_base_avoiding(&cached, &active, base, pages, ceiling);
                let want = naive_free_page_base(&cached, &active, base, pages, ceiling);
                assert_eq!(
                    got, want,
                    "mismatch for base={base} pages={pages} ceiling={ceiling:?}"
                );
            }
        }
    }
}

#[test]
fn hit_destination_skips_kv_checks_only_for_an_entirely_dedicated_ring() {
    let boot = test_boot(0x44, 16);
    for (last_alias, expected) in [(u32::MAX..u32::MAX, Some(12)), (40..41, None)] {
        let mut source = cached_for(&boot, &[1; 32], 10, 0, 2);
        source.pages = vec![40, 90];
        source.in_use = true;
        let mut cached = std::collections::VecDeque::from([source]);
        let mut next_slot = 10;
        let mut reserved = std::collections::BTreeSet::from([11]);
        let aliases = [0..0, 0..0, last_alias];
        let mut ring = SnapshotRing {
            slot_lo: 10,
            slot_hi: 12,
            snapshot_row_lo: 10,
            page_tokens: 16,
            max_batch: 1,
            snapshot_pages: &aliases,
            next_slot: &mut next_slot,
            cached: &mut cached,
            reserved_snapshots: &mut reserved,
            released: &mut Vec::new(),
            park_victims: &mut Vec::new(),
        };
        assert_eq!(ring.alloc_for(&[], &[1; 48], 8, 0, None), (expected, 0));
        assert!(ring.cached[0].in_use);
        assert!(ring.reserved_snapshots.contains(&11));
        assert_eq!(ring.reserved_snapshots.contains(&12), expected.is_some());
    }
}

#[test]
fn snapshot_ring_alloc_preserves_early_conflict_refusal_and_eviction_order() {
    let boot = test_boot(0x44, 16);
    let slot_lo = 10i64;
    let slot_hi = 17i64;
    let aliases: Vec<std::ops::Range<u32>> = (0..8u32)
        .map(|i| (100 + i * 20)..(100 + i * 20 + 10))
        .collect();
    let mut cached = std::collections::VecDeque::new();
    for i in 0..8i64 {
        let tokens = vec![(i as u32) + 1; 32];
        let mut e = cached_for(&boot, &tokens, slot_lo + i, i * 16, 4);
        e.pages.clear();
        e.page_base = i * 16;
        e.stored_pages = 4;
        e.in_use = i == 0;
        e.last_used = (8 - i) as u64;
        e.seq = i as u64;
        cached.push_back(e);
    }
    // Existing live lane 0's snapshot alias (100..110) overlaps candidate
    // window (104..112): must return None without mutating cached/reserved.
    let mut next_slot = slot_lo;
    let mut reserved = std::collections::BTreeSet::new();
    let mut released = Vec::new();
    let mut victims = Vec::new();
    let mut ring = SnapshotRing {
        slot_lo,
        slot_hi,
        snapshot_row_lo: slot_lo,
        page_tokens: 16,
        max_batch: 4,
        snapshot_pages: &aliases,
        next_slot: &mut next_slot,
        cached: &mut cached,
        reserved_snapshots: &mut reserved,
        released: &mut released,
        park_victims: &mut victims,
    };
    let refused = ring.alloc_with_windows(vec![(0, 4, slot_lo)], 104, 8);
    assert_eq!(refused, None);
    assert_eq!(ring.cached.len(), 8);
    assert!(ring.reserved_snapshots.is_empty());
    assert!(ring.park_victims.is_empty());

    // Non-conflicting candidate on a full ring must pick the lowest
    // `(last_used, seq, slot)` safe leaf (slot 17 has last_used=1, alias
    // 240..250 disjoint from cached and live windows).
    let picked = ring.alloc_with_windows(vec![(500, 8, slot_lo + 1)], 600, 8);
    assert_eq!(picked, Some(17));
    assert_eq!(ring.park_victims.len(), 1);
    assert_eq!(ring.park_victims[0].slot, 17);
}

fn legacy_leaf_row_victim(
    cached: &std::collections::VecDeque<CachedPrefix>,
    slot_lo: i64,
    slot_hi: i64,
    reserved: &std::collections::BTreeSet<i64>,
    usable: &mut impl FnMut(i64) -> bool,
    reply_only: bool,
) -> Option<usize> {
    if reply_only
        && !cached.iter().any(|entry| {
            entry.is_reply() && !entry.in_use && (slot_lo..=slot_hi).contains(&entry.slot)
        })
    {
        return None;
    }
    let children = crate::serve::cache::slots_with_children(cached);
    let mut best: Option<((bool, u64, u64, i64), usize)> = None;
    for (index, entry) in cached.iter().enumerate() {
        if (reply_only && !entry.is_reply())
            || entry.in_use
            || entry.shared_readers > 0
            || entry.row_reuse_inflight
            || entry.slot < slot_lo
            || entry.slot > slot_hi
        {
            continue;
        }
        let key = (!entry.is_reply(), entry.last_used, entry.seq, entry.slot);
        if best.is_some_and(|(best_key, _)| key >= best_key) {
            continue;
        }
        if !reserved.contains(&entry.slot) && !children.contains(&entry.slot) && usable(entry.slot)
        {
            best = Some((key, index));
        }
    }
    best.map(|(_, index)| index)
}

fn legacy_outside_reply_pair(
    cached: &std::collections::VecDeque<CachedPrefix>,
    slot_lo: i64,
    slot_hi: i64,
    reserved: &std::collections::BTreeSet<i64>,
    usable: &mut impl FnMut(i64) -> bool,
) -> Option<(usize, i64)> {
    if !cached.iter().any(|entry| {
        entry.is_reply() && !entry.in_use && !(slot_lo..=slot_hi).contains(&entry.slot)
    }) {
        return None;
    }
    let mut child_counts: std::collections::HashMap<i64, usize> =
        std::collections::HashMap::with_capacity(cached.len());
    let mut idle_ring_slots: std::collections::HashSet<i64> = std::collections::HashSet::new();
    for entry in cached {
        if let Some(parent) = entry.parent_slot() {
            *child_counts.entry(parent).or_default() += 1;
        }
        if !entry.in_use
            && entry.shared_readers == 0
            && !entry.row_reuse_inflight
            && (slot_lo..=slot_hi).contains(&entry.slot)
        {
            idle_ring_slots.insert(entry.slot);
        }
    }
    let mut best: Option<(u64, u64, usize, i64)> = None;
    for (index, entry) in cached.iter().enumerate() {
        if !entry.is_reply()
            || entry.in_use
            || entry.shared_readers > 0
            || entry.row_reuse_inflight
            || (slot_lo..=slot_hi).contains(&entry.slot)
            || child_counts.contains_key(&entry.slot)
        {
            continue;
        }
        let Some(parent) = entry.parent_slot() else {
            continue;
        };
        if best.is_some_and(|(used, seq, _, _)| (entry.last_used, entry.seq) >= (used, seq)) {
            continue;
        }
        if idle_ring_slots.contains(&parent)
            && !reserved.contains(&parent)
            && child_counts.get(&parent).copied() == Some(1)
            && usable(parent)
        {
            best = Some((entry.last_used, entry.seq, index, parent));
        }
    }
    best.map(|(_, _, index, parent)| (index, parent))
}

#[test]
fn ring_reclaim_dense_and_sparse_match_legacy_hashset_oracle() {
    let boot = test_boot(0x45, 16);
    let mut rng = 0xABCD_EF01_2345_6789u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let mut dense_trials = 0usize;
    let mut dense_some_pairs = 0usize;
    let mut sparse_trials = 0usize;
    let mut sparse_some_pairs = 0usize;

    for &(slot_lo, slot_hi, overflow_base, inject_out_of_range_parent) in &[
        (10i64, 41i64, 1000i64, false),
        (10i64, 41i64, 1000i64, true),
        (-20i64, 11i64, 500i64, false),
        (10_000i64, 10_031i64, 21_000i64, false), // C1024/C2048 dense virtual slots (< 32_768)
        (32_756i64, 32_787i64, 35_000i64, false), // straddling DENSE_SLOT_LIMIT = 32_768
        (40_000i64, 40_031i64, 50_000i64, false), // fully above DENSE_SLOT_LIMIT = 32_768
    ] {
        let span = (slot_hi - slot_lo + 1) as u64;
        for trial in 0..24u64 {
            let mut cached = std::collections::VecDeque::new();
            let mut reserved = std::collections::BTreeSet::new();
            for s in slot_lo..=slot_hi {
                if (next_u64() % 6) == 0 {
                    reserved.insert(s);
                    continue;
                }
                let mut e = cached_for(&boot, &[s as u32; 32], s, 0, 2);
                e.in_use = (next_u64() % 4) == 0;
                e.last_used = next_u64() % 100;
                e.seq = (s - slot_lo) as u64 + 1;
                if (next_u64() % 5) == 0 {
                    e.link = Some(ChainLink {
                        parent: None,
                        reply: true,
                        stored_alloc: 0,
                        stored_turns: 0,
                        had_child: false,
                        shared_or_forked: false,
                        reused: false,
                    });
                }
                cached.push_back(e);
            }
            // Add overflow children (some single-child reply leaves, some multi-child).
            for k in 0..40i64 {
                let slot = overflow_base + k;
                let parent = if inject_out_of_range_parent && k == 0 {
                    if trial % 2 == 0 {
                        -5
                    } else {
                        DENSE_SLOT_LIMIT as i64 + 7
                    }
                } else {
                    slot_lo + (next_u64() % span) as i64
                };
                let mut e = cached_for(&boot, &[slot as u32; 32], slot, 0, 2);
                e.in_use = (next_u64() % 6) == 0;
                e.last_used = next_u64() % 100;
                e.seq = 100 + k as u64;
                e.link = Some(ChainLink {
                    parent: Some(parent),
                    reply: (next_u64() % 2) == 0,
                    stored_alloc: 0,
                    stored_turns: 0,
                    had_child: false,
                    shared_or_forked: false,
                    reused: false,
                });
                cached.push_back(e);
            }

            for reply_only in [false, true] {
                let actual = leaf_row_victim(
                    &cached,
                    slot_lo,
                    slot_hi,
                    &reserved,
                    &mut |_| true,
                    reply_only,
                );
                let expected = legacy_leaf_row_victim(
                    &cached,
                    slot_lo,
                    slot_hi,
                    &reserved,
                    &mut |_| true,
                    reply_only,
                );
                assert_eq!(actual, expected, "trial={trial} reply_only={reply_only}");
            }

            let dense_eligible = cached.iter().all(|entry| {
                let parent_ok = entry
                    .parent_slot()
                    .is_none_or(|p| usize::try_from(p).is_ok_and(|u| u < DENSE_SLOT_LIMIT));
                let idle_ring_entry = !entry.in_use
                    && entry.shared_readers == 0
                    && !entry.row_reuse_inflight
                    && (slot_lo..=slot_hi).contains(&entry.slot);
                let idle_ring_ok = !idle_ring_entry
                    || usize::try_from(entry.slot).is_ok_and(|u| u < DENSE_SLOT_LIMIT);
                parent_ok && idle_ring_ok
            });

            let actual_pair =
                outside_reply_pair(&cached, slot_lo, slot_hi, &reserved, &mut |_| true);
            let expected_pair =
                legacy_outside_reply_pair(&cached, slot_lo, slot_hi, &reserved, &mut |_| true);
            assert_eq!(
                actual_pair, expected_pair,
                "trial={trial} dense={dense_eligible} outside_reply_pair"
            );
            if dense_eligible {
                dense_trials += 1;
                if actual_pair.is_some() {
                    dense_some_pairs += 1;
                }
            } else {
                sparse_trials += 1;
                if actual_pair.is_some() {
                    sparse_some_pairs += 1;
                }
            }

            let legacy_full = {
                let in_use: std::collections::HashSet<i64> =
                    cached.iter().filter(|e| e.in_use).map(|e| e.slot).collect();
                let children: std::collections::HashSet<i64> =
                    cached.iter().filter_map(|e| e.parent_slot()).collect();
                (slot_lo..=slot_hi).all(|slot| {
                    reserved.contains(&slot) || in_use.contains(&slot) || children.contains(&slot)
                })
            };
            let mut next_slot = slot_lo;
            let mut released = Vec::new();
            let mut victims = Vec::new();
            let ring = SnapshotRing {
                slot_lo,
                slot_hi,
                snapshot_row_lo: slot_lo.max(1),
                page_tokens: 16,
                max_batch: 4,
                snapshot_pages: &[],
                next_slot: &mut next_slot,
                cached: &mut cached,
                reserved_snapshots: &mut reserved,
                released: &mut released,
                park_victims: &mut victims,
            };
            assert_eq!(ring.is_full(None), legacy_full, "trial={trial} is_full");
        }
    }
    assert_eq!(
        dense_trials, 48,
        "both small (10..=41) and C1024/C2048 (10_000..=10_031) shapes must exercise outside_reply_pair's dense path"
    );
    assert!(
        dense_some_pairs > 0,
        "dense outside_reply_pair trials must select real reply/parent pairs"
    );
    assert!(
        sparse_trials >= 72,
        "negative, out-of-range-parent, straddling-32768, and high-slot shapes must exercise sparse fallback"
    );
    assert!(
        sparse_some_pairs > 0,
        "sparse outside_reply_pair trials must select real reply/parent pairs"
    );

    // Exercise the wide-ring (`span > DENSE_SLOT_LIMIT`) `is_full` fallback
    // against the legacy HashSet oracle.
    let wide_lo = 100i64;
    let wide_hi = wide_lo + crate::serve::cache::DENSE_SLOT_LIMIT as i64 + 64;
    let mut wide_cached = std::collections::VecDeque::new();
    let mut e = cached_for(&boot, &[1u32; 32], wide_lo, 0, 2);
    e.in_use = true;
    wide_cached.push_back(e);
    let mut wide_reserved = std::collections::BTreeSet::new();
    let mut next_slot = wide_lo;
    let mut released = Vec::new();
    let mut victims = Vec::new();
    let wide_ring = SnapshotRing {
        slot_lo: wide_lo,
        slot_hi: wide_hi,
        snapshot_row_lo: wide_lo,
        page_tokens: 16,
        max_batch: 4,
        snapshot_pages: &[],
        next_slot: &mut next_slot,
        cached: &mut wide_cached,
        reserved_snapshots: &mut wide_reserved,
        released: &mut released,
        park_victims: &mut victims,
    };
    assert!(
        !wide_ring.is_full(None),
        "wide sparse ring must not report full"
    );
}

#[test]
fn snapshot_ring_is_full_word_boundaries_match_legacy_hashset_oracle() {
    let boot = test_boot(0x47, 16);
    let legacy_is_full = |slot_lo: i64,
                          slot_hi: i64,
                          cached: &std::collections::VecDeque<CachedPrefix>,
                          reserved: &std::collections::BTreeSet<i64>|
     -> bool {
        let in_use: std::collections::HashSet<i64> =
            cached.iter().filter(|e| e.in_use).map(|e| e.slot).collect();
        let parents: std::collections::HashSet<i64> =
            cached.iter().filter_map(|e| e.parent_slot()).collect();
        (slot_lo..=slot_hi).all(|slot| {
            reserved.contains(&slot) || in_use.contains(&slot) || parents.contains(&slot)
        })
    };

    let check_ring = |slot_lo: i64,
                      slot_hi: i64,
                      cached: &mut std::collections::VecDeque<CachedPrefix>,
                      reserved: &mut std::collections::BTreeSet<i64>,
                      label: &str| {
        let expected = legacy_is_full(slot_lo, slot_hi, cached, reserved);
        let mut next_slot = slot_lo;
        let mut released = Vec::new();
        let mut victims = Vec::new();
        let ring = SnapshotRing {
            slot_lo,
            slot_hi,
            snapshot_row_lo: slot_lo.max(1),
            page_tokens: 16,
            max_batch: 4,
            snapshot_pages: &[],
            next_slot: &mut next_slot,
            cached,
            reserved_snapshots: reserved,
            released: &mut released,
            park_victims: &mut victims,
        };
        assert_eq!(ring.is_full(None), expected, "{label}");
    };

    // Cover every 64-bit word boundary (partial tail, exact multiple, +1,
    // C1024/C2048 spans, and the DENSE_SLOT_LIMIT edge 32_767/32_768/32_769)
    // across negative, 64-aligned, non-64-aligned, dense-crossing, and sparse `slot_lo`.
    let spans = [
        1usize, 2, 63, 64, 65, 127, 128, 129, 255, 256, 257, 8191, 8192, 8193, 32_767, 32_768,
        32_769,
    ];
    let starts = [-50i64, 0, 1, 10, 63, 65, 21_000, 32_756, 100_000];
    for &span in &spans {
        for &slot_lo in &starts {
            let slot_hi = slot_lo + span as i64 - 1;
            // Keep large spans fast by blocking bulk rows via `reserved`
            // while still mixing `in_use` and `parent_slot()` at the first,
            // word-boundary, and last offsets.
            let mut reserved: std::collections::BTreeSet<i64> = (slot_lo..=slot_hi).collect();
            let mut cached = std::collections::VecDeque::new();
            let mut mix_offsets = vec![0usize, span - 1];
            for &off in &[1usize, 62, 63, 64, 65, 127, 128, span / 2] {
                if off < span && !mix_offsets.contains(&off) {
                    mix_offsets.push(off);
                }
            }
            for (k, &off) in mix_offsets.iter().enumerate() {
                let s = slot_lo + off as i64;
                match k % 3 {
                    0 => {} // keep in `reserved`
                    1 => {
                        reserved.remove(&s);
                        let mut e = cached_for(&boot, &[k as u32 + 1; 32], s, 0, 2);
                        e.in_use = true;
                        cached.push_back(e);
                    }
                    _ => {
                        reserved.remove(&s);
                        let child_slot = slot_hi + 100 + k as i64;
                        let mut e = cached_for(&boot, &[k as u32 + 101; 32], child_slot, 0, 2);
                        e.link = Some(ChainLink {
                            parent: Some(s),
                            reply: false,
                            stored_alloc: 0,
                            stored_turns: 0,
                            had_child: false,
                            shared_or_forked: false,
                            reused: false,
                        });
                        cached.push_back(e);
                    }
                }
            }
            // Out-of-range reserved / cached entries must not pollute the ring bitset.
            reserved.insert(slot_lo - 1);
            reserved.insert(slot_hi + 1);
            let mut idle_unblocking =
                cached_for(&boot, &[0xEEu32; 32], slot_lo + (span / 2) as i64, 0, 2);
            idle_unblocking.in_use = false;
            cached.push_back(idle_unblocking);

            check_ring(
                slot_lo,
                slot_hi,
                &mut cached,
                &mut reserved,
                &format!("all-blocked span={span} lo={slot_lo}"),
            );
            assert!(
                legacy_is_full(slot_lo, slot_hi, &cached, &reserved),
                "fixture sanity: span={span} lo={slot_lo} should start full"
            );

            // Punch one single-slot hole at boundary offsets (start, bit 63,
            // bit 64, end) and verify `is_full()` flips to `false`.
            let mut holes = vec![0usize];
            if span > 1 {
                holes.push(span - 1);
            }
            for &off in &[63usize, 64, 127, 128, span / 2] {
                if off < span && !holes.contains(&off) {
                    holes.push(off);
                }
            }
            for hole_off in holes {
                let hole_slot = slot_lo + hole_off as i64;
                let mut hole_reserved = reserved.clone();
                hole_reserved.remove(&hole_slot);
                let mut hole_cached: std::collections::VecDeque<CachedPrefix> = cached
                    .iter()
                    .filter(|e| {
                        !(e.in_use && e.slot == hole_slot) && e.parent_slot() != Some(hole_slot)
                    })
                    .map(|e| {
                        let mut copy = cached_for(&boot, &e.key.prefix.tokens, e.slot, 0, 2);
                        copy.in_use = e.in_use;
                        copy.link = e.link;
                        copy
                    })
                    .collect();
                check_ring(
                    slot_lo,
                    slot_hi,
                    &mut hole_cached,
                    &mut hole_reserved,
                    &format!("hole@{hole_off} span={span} lo={slot_lo}"),
                );
                assert!(
                    !legacy_is_full(slot_lo, slot_hi, &hole_cached, &hole_reserved),
                    "fixture sanity: hole@{hole_off} span={span} lo={slot_lo} must be non-full"
                );
            }
        }
    }
}

#[test]
fn outside_reply_scratch_rollover_past_max_gen_matches_legacy_oracle() {
    let boot = test_boot(0x47, 16);
    let slot_lo = 10i64;
    let slot_hi = 41i64;
    let reserved = std::collections::BTreeSet::new();
    let make_ring = |variant: usize| {
        let mut cached = std::collections::VecDeque::new();
        for s in slot_lo..=slot_hi {
            let mut e = cached_for(&boot, &[s as u32; 32], s, 0, 2);
            e.in_use = (s as usize + variant).is_multiple_of(3);
            e.last_used = ((s - slot_lo) as u64) * 5;
            e.seq = (s - slot_lo) as u64 + 1;
            cached.push_back(e);
        }
        let target_parent = slot_lo + ((variant * 7 + 1) % 32) as i64;
        let multi_parent = slot_lo + ((variant * 7 + 2) % 32) as i64;
        // Ensure `target_parent` is idle and has a single reply child,
        // while `multi_parent` has two reply children (must NOT be chosen).
        if let Some(p) = cached.iter_mut().find(|e| e.slot == target_parent) {
            p.in_use = false;
        }
        if let Some(p) = cached.iter_mut().find(|e| e.slot == multi_parent) {
            p.in_use = false;
        }
        let mut child = cached_for(&boot, &[901u32; 32], 12_000 + variant as i64, 0, 2);
        child.last_used = 10;
        child.seq = 100;
        child.link = Some(ChainLink {
            parent: Some(target_parent),
            reply: true,
            stored_alloc: 0,
            stored_turns: 0,
            had_child: false,
            shared_or_forked: false,
            reused: false,
        });
        cached.push_back(child);
        for k in 0..2i64 {
            let mut dup = cached_for(&boot, &[902u32 + k as u32; 32], 12_500 + k, 0, 2);
            dup.last_used = 1 + k as u64;
            dup.seq = 50 + k as u64;
            dup.link = Some(ChainLink {
                parent: Some(multi_parent),
                reply: true,
                stored_alloc: 0,
                stored_turns: 0,
                had_child: false,
                shared_or_forked: false,
                reused: false,
            });
            cached.push_back(dup);
        }
        cached
    };

    reset_outside_reply_scratch();
    let rings: Vec<_> = (0..4).map(make_ring).collect();
    let expected: Vec<_> = rings
        .iter()
        .map(|r| legacy_outside_reply_pair(r, slot_lo, slot_hi, &reserved, &mut |_| true))
        .collect();
    for (v, exp) in expected.iter().enumerate() {
        assert!(exp.is_some(), "fixture variant {v} must yield a pair");
    }

    // Drive past `OutsideReplyScratch::MAX_GEN` (8,191) to verify the
    // 13-bit generation rollover clears `cells` without stale-tag aliasing.
    let total_calls = usize::from(OutsideReplyScratch::MAX_GEN) + 64;
    for step in 0..total_calls {
        let v = step & 3;
        let got = outside_reply_pair(&rings[v], slot_lo, slot_hi, &reserved, &mut |_| true);
        assert_eq!(
            got, expected[v],
            "rollover mismatch at step={step} variant={v}"
        );
    }

    reset_outside_reply_scratch();
    OUTSIDE_REPLY_SCRATCH.with(|cell| {
        let s = cell.borrow();
        assert_eq!(s.cells.capacity(), 0);
        assert_eq!(s.gen, 0);
    });
    assert_eq!(
        outside_reply_pair(&rings[0], slot_lo, slot_hi, &reserved, &mut |_| true),
        expected[0]
    );
}

#[test]
fn pages_optimizations_match_legacy_oracles_bit_for_bit() {
    let boot = test_boot(0x53, 16);
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    // 1. Differential parity for `validate_wave_aliases` (including exact error string).
    let legacy_validate = |windows: &[(i64, usize, i64)],
                           row_lo: i64,
                           aliases: &[std::ops::Range<u32>]|
     -> Result<()> {
        for &(base, pages, _) in windows {
            for &(_, _, snapshot) in windows {
                if let Some(alias) = snapshot_alias_at(row_lo, aliases, snapshot) {
                    if range_overlaps_alias(base, pages, &alias) {
                        anyhow::bail!("live KV pages overlap snapshot row {snapshot}");
                    }
                }
            }
        }
        Ok(())
    };
    let row_lo = 10i64;
    let aliases: Vec<std::ops::Range<u32>> = (0..128u32)
        .map(|i| {
            if i % 11 == 0 {
                0..0
            } else {
                (500 + i * 8)..(500 + i * 8 + 4)
            }
        })
        .collect();
    let mut conflict_cases = 0usize;
    let mut ok_cases = 0usize;
    for &n in &[0usize, 1, 7, 8, 9, 32, 128, 300] {
        for trial in 0..16usize {
            let mut windows = Vec::with_capacity(n);
            for k in 0..n {
                let base = if trial % 4 == 0 && k % 5 == 0 {
                    -((next_u64() % 10) as i64)
                } else if trial % 3 == 0 {
                    (next_u64() % 1600) as i64
                } else {
                    (k as i64) * 32 + 5000
                };
                let pages = if k % 13 == 0 {
                    0usize
                } else {
                    ((next_u64() % 12) + 1) as usize
                };
                let snapshot = row_lo + ((next_u64() % 140) as i64) - 5;
                windows.push((base, pages, snapshot));
            }
            let got = validate_wave_aliases(&windows, row_lo, &aliases);
            let want = legacy_validate(&windows, row_lo, &aliases);
            match (&got, &want) {
                (Ok(()), Ok(())) => ok_cases += 1,
                (Err(ge), Err(we)) => {
                    assert_eq!(
                        ge.to_string(),
                        we.to_string(),
                        "error mismatch n={n} trial={trial}"
                    );
                    conflict_cases += 1;
                }
                _ => panic!(
                    "validate_wave_aliases mismatch n={n} trial={trial}: got={got:?} want={want:?}"
                ),
            }
        }
    }
    assert!(ok_cases > 0 && conflict_cases > 0);

    // 2. Differential parity for `allocate_snapshot_slot_where_releasing` across all
    //    64-bit word boundaries, wrap offsets, negative/positive starts, and interior reclaim.
    fn legacy_alloc(
        slot_lo: i64,
        slot_hi: i64,
        next_slot: &mut i64,
        cached: &mut std::collections::VecDeque<CachedPrefix>,
        reserved: &mut std::collections::BTreeSet<i64>,
        mut usable: impl FnMut(i64) -> bool,
        released: &mut Vec<CachedPrefix>,
        park_victims: &mut Vec<CachedPrefix>,
    ) -> Option<i64> {
        if slot_hi >= slot_lo {
            let span = slot_hi - slot_lo + 1;
            let mut occupied: std::collections::HashSet<i64> = cached
                .iter()
                .map(|e| e.slot)
                .filter(|s| (slot_lo..=slot_hi).contains(s))
                .collect();
            let mut merged = false;
            loop {
                let mut slot = (*next_slot).clamp(slot_lo, slot_hi);
                for _ in 0..span {
                    if !reserved.contains(&slot) && !occupied.contains(&slot) && usable(slot) {
                        *next_slot = if slot >= slot_hi { slot_lo } else { slot + 1 };
                        reserved.insert(slot);
                        return Some(slot);
                    }
                    slot = if slot >= slot_hi { slot_lo } else { slot + 1 };
                }
                if !merged {
                    if let Some(at) =
                        leaf_row_victim(cached, slot_lo, slot_hi, reserved, &mut usable, true)
                    {
                        return Some(take_leaf_row(
                            at,
                            slot_lo,
                            slot_hi,
                            next_slot,
                            cached,
                            reserved,
                            park_victims,
                        ));
                    }
                }
                let released_before = released.len();
                if merged
                    || !crate::serve::cache::reclaim_interior_row(
                        cached,
                        slot_lo,
                        slot_hi,
                        reserved,
                        &mut usable,
                        released,
                    )
                {
                    break;
                }
                for entry in &released[released_before..] {
                    if !cached.iter().any(|other| other.slot == entry.slot) {
                        occupied.remove(&entry.slot);
                    }
                }
                merged = true;
            }
        }
        if let Some(at) = leaf_row_victim(cached, slot_lo, slot_hi, reserved, &mut usable, false) {
            return Some(take_leaf_row(
                at,
                slot_lo,
                slot_hi,
                next_slot,
                cached,
                reserved,
                park_victims,
            ));
        }
        None
    }

    let clone_deque = |src: &std::collections::VecDeque<CachedPrefix>| {
        src.iter()
            .map(|e| {
                let mut c = cached_for(
                    &boot,
                    &e.key.prefix.tokens,
                    e.slot,
                    e.page_base,
                    e.stored_pages,
                );
                c.pages = e.pages.clone();
                c.snapshot_pages = e.snapshot_pages.clone();
                c.in_use = e.in_use;
                c.last_used = e.last_used;
                c.seq = e.seq;
                c.link = e.link;
                c
            })
            .collect::<std::collections::VecDeque<_>>()
    };

    for &(slot_lo, span) in &[
        (10i64, 1i64),
        (10, 2),
        (10, 63),
        (10, 64),
        (10, 65),
        (10, 127),
        (10, 128),
        (10, 129),
        (-30, 70),
        (100, 260),
    ] {
        let slot_hi = slot_lo + span - 1;
        for trial in 0..8usize {
            let mut cached_a = std::collections::VecDeque::new();
            let mut reserved_a = std::collections::BTreeSet::new();
            for off in 0..span {
                let s = slot_lo + off;
                let roll = next_u64() % 10;
                if trial == 7 && off == span / 2 {
                    // Leave one free hole in nearly-full ring.
                    continue;
                }
                if roll < 2 {
                    reserved_a.insert(s);
                } else if roll < 8 || trial == 7 {
                    let mut e = cached_for(&boot, &[(off as u32) + 1; 16], s, 0, 2);
                    e.last_used = (next_u64() % 50) + 1;
                    e.seq = off as u64 + 1;
                    e.in_use = roll == 2;
                    cached_a.push_back(e);
                }
            }
            // Include out-of-range reserved and cached slots to verify bounds clamping.
            reserved_a.insert(slot_lo - 3);
            reserved_a.insert(slot_hi + 3);
            cached_a.push_back(cached_for(&boot, &[999u32; 16], slot_hi + 5, 0, 2));

            let mut cached_b = clone_deque(&cached_a);
            let mut reserved_b = reserved_a.clone();
            let start_cursor = match trial % 5 {
                0 => slot_lo - 2,
                1 => slot_lo,
                2 => slot_lo + (span / 2),
                3 => slot_hi,
                _ => slot_hi + 4,
            };
            let mut next_a = start_cursor;
            let mut next_b = start_cursor;
            let mut rel_a = Vec::new();
            let mut rel_b = Vec::new();
            let mut vic_a = Vec::new();
            let mut vic_b = Vec::new();
            let skip_mod = if trial % 2 == 0 { 3i64 } else { 1i64 };
            let mut visited_a = Vec::new();
            let mut visited_b = Vec::new();
            let got_a = allocate_snapshot_slot_where_releasing(
                slot_lo,
                slot_hi,
                &mut next_a,
                &mut cached_a,
                &mut reserved_a,
                |s| {
                    visited_a.push(s);
                    skip_mod == 1 || (s - slot_lo) % skip_mod != 0
                },
                &mut rel_a,
                &mut vic_a,
            );
            let got_b = legacy_alloc(
                slot_lo,
                slot_hi,
                &mut next_b,
                &mut cached_b,
                &mut reserved_b,
                |s| {
                    visited_b.push(s);
                    skip_mod == 1 || (s - slot_lo) % skip_mod != 0
                },
                &mut rel_b,
                &mut vic_b,
            );
            assert_eq!(
                got_a, got_b,
                "slot mismatch lo={slot_lo} span={span} trial={trial}"
            );
            assert_eq!(
                next_a, next_b,
                "next_slot mismatch lo={slot_lo} span={span} trial={trial}"
            );
            assert_eq!(reserved_a, reserved_b);
            assert_eq!(visited_a, visited_b, "usable probe order must be identical");
            assert_eq!(
                vic_a.iter().map(|e| e.slot).collect::<Vec<_>>(),
                vic_b.iter().map(|e| e.slot).collect::<Vec<_>>()
            );
        }
    }

    // Verify repeated allocations on a nearly-full ring stay exact.
    {
        let slot_lo = 10i64;
        let slot_hi = 73i64;
        let mut cached = std::collections::VecDeque::new();
        for s in slot_lo..slot_hi {
            cached.push_back(cached_for(&boot, &[s as u32; 16], s, 0, 2));
        }
        let mut reserved = std::collections::BTreeSet::new();
        let mut next_slot = slot_lo;
        let mut rel = Vec::new();
        let mut vic = Vec::new();
        for step in 0..64usize {
            let got = allocate_snapshot_slot_where_releasing(
                slot_lo,
                slot_hi,
                &mut next_slot,
                &mut cached,
                &mut reserved,
                |_| true,
                &mut rel,
                &mut vic,
            );
            assert_eq!(got, Some(slot_hi), "nearly-full mismatch at step={step}");
            reserved.remove(&slot_hi);
        }
    }

    // 3. Differential parity for `ResidentPages::build`, `ResidentOwnedPages::build_with_extra_capacity`,
    //    `released_entry_pages_with`, and `append_released_entry_pages_into` across dense,
    //    sparse-spillover, negative-id, wide-alias, high-u32-alias, and unsorted/duplicate inputs.
    for &sparse_mode in &[false, true] {
        let mut cached = std::collections::VecDeque::new();
        // Pooled normal entry with small snapshot alias
        let mut e0 = cached_for(&boot, &[1u32; 16], 10, 0, 0);
        e0.pages = vec![5, 10, 63, 64, 65, 500];
        e0.snapshot_pages = 800..804;
        cached.push_back(e0);
        // Pooled entry with negative page id and wide (> 64) snapshot alias
        let mut e1 = cached_for(&boot, &[2u32; 16], 11, 0, 0);
        e1.pages = vec![-3, 128, 256];
        e1.snapshot_pages = 1000..1100;
        cached.push_back(e1);
        // Legacy non-pooled entry with high (> i32::MAX) snapshot alias
        let mut e2 = cached_for(&boot, &[3u32; 16], 12, 300, 12);
        e2.pages.clear();
        e2.page_base = 300;
        e2.stored_pages = 12;
        e2.snapshot_pages = (u32::MAX - 5)..(u32::MAX - 1);
        cached.push_back(e2);
        if sparse_mode {
            let mut e_big = cached_for(&boot, &[4u32; 16], 13, 0, 0);
            e_big.pages = vec![70_000_000, 70_000_064];
            e_big.snapshot_pages = 900..904;
            cached.push_back(e_big);
        }

        let rp = ResidentPages::build(&cached);
        let rop = ResidentOwnedPages::build_with_extra_capacity(&cached, &[]);

        let legacy_rp_overlaps = |alias: &std::ops::Range<u32>| -> bool {
            if alias.is_empty() {
                return false;
            }
            cached.iter().any(|entry| {
                if entry.pages.is_empty() {
                    entry.stored_pages != 0
                        && range_overlaps_alias(entry.page_base, entry.stored_pages, alias)
                } else {
                    entry.pages.iter().any(|&p| {
                        if let Ok(u) = u32::try_from(p) {
                            u >= alias.start && u < alias.end
                        } else {
                            alias.start == 0 && alias.end > 0
                        }
                    })
                }
            })
        };
        let legacy_rop_contains = |id: i32| -> bool {
            cached.iter().any(|entry| {
                let in_prefix = if entry.pages.is_empty() {
                    let lo = entry.page_base;
                    let hi = lo.saturating_add(entry.stored_pages as i64);
                    i64::from(id) >= lo && i64::from(id) < hi
                } else {
                    entry.pages.contains(&id)
                };
                let in_alias = entry.snapshot_pages.start < entry.snapshot_pages.end
                    && (id as u32) >= entry.snapshot_pages.start
                    && (id as u32) < entry.snapshot_pages.end;
                in_prefix || in_alias
            })
        };

        for alias in [
            0..0,
            0..1,
            1..5,
            5..6,
            63..65,
            299..300,
            300..301,
            311..315,
            312..320,
            499..501,
            69_999_999..70_000_001,
            70_000_001..70_000_064,
            70_000_064..70_000_065,
        ] {
            assert_eq!(
                rp.overlaps_alias(&alias),
                legacy_rp_overlaps(&alias),
                "ResidentPages mismatch sparse={sparse_mode} alias={alias:?}"
            );
        }
        for id in [
            -5i32, -4, -3, -2, -1, 0, 5, 6, 10, 63, 64, 65, 128, 299, 300, 311, 312, 500, 799, 800,
            803, 804, 900, 903, 904, 999, 1000, 1099, 1100, 70_000_000, 70_000_001,
        ] {
            assert_eq!(
                rop.contains(id),
                legacy_rop_contains(id),
                "ResidentOwnedPages mismatch sparse={sparse_mode} id={id}"
            );
        }

        // Test unsorted + duplicate + negative + sorted entries in `released_entry_pages_with`
        // and `append_released_entry_pages_into`.
        let mut ev_unsorted = cached_for(&boot, &[5u32; 16], 20, 0, 0);
        ev_unsorted.pages = vec![900, 10, 42, 42, -7, 7, 500, 7];
        ev_unsorted.snapshot_pages = 802..806;
        let (p_vec, a_vec) = released_entry_pages_with(&ev_unsorted, &rop);
        let mut flat = Vec::new();
        let (p_len, a_len, any_neg) =
            append_released_entry_pages_into(&ev_unsorted, &rop, &mut flat);
        assert_eq!(p_len, p_vec.len());
        assert_eq!(a_len, a_vec.len());
        assert!(any_neg);
        assert_eq!(&flat[..p_len], p_vec.as_slice());
        assert_eq!(&flat[p_len..], a_vec.as_slice());
        assert_eq!(
            p_vec,
            if sparse_mode {
                vec![-7, 7, 42]
            } else {
                vec![-7, 7, 42, 900]
            }
        );
        assert_eq!(a_vec, vec![804, 805]);

        let mut ev_sorted = cached_for(&boot, &[6u32; 16], 21, 0, 0);
        ev_sorted.pages = vec![1, 5, 8, 9, 10, 20];
        ev_sorted.snapshot_pages = 798..801;
        let (p_s, a_s) = released_entry_pages_with(&ev_sorted, &rop);
        let mut flat_s = Vec::new();
        let (p_sl, a_sl, neg_s) = append_released_entry_pages_into(&ev_sorted, &rop, &mut flat_s);
        assert!(!neg_s);
        assert_eq!(p_sl, p_s.len());
        assert_eq!(a_sl, a_s.len());
        assert_eq!(&flat_s[..p_sl], p_s.as_slice());
        assert_eq!(&flat_s[p_sl..], a_s.as_slice());
        assert_eq!(p_s, vec![1, 8, 9, 20]);
        assert_eq!(a_s, vec![798, 799]);
    }
}

#[test]
fn wrapped_vecdeque_as_slices_walks_match_contiguous_and_legacy() {
    let boot = test_boot(0x55, 16);

    // Construct a wrapped VecDeque whose `as_slices()` has two non-empty slices (`s0` and `s1`)
    // to pin every `[s0, s1]` walk (`ResidentPages::build`, `ResidentOwnedPages::build_with_extra_capacity`,
    // and `allocate_snapshot_slot_where_releasing`).
    let make_entry = |i: usize| -> CachedPrefix {
        let mut e = cached_for(&boot, &[i as u32 + 1; 16], 10 + i as i64, 0, 0);
        if i == 9 {
            e.pages.clear();
            e.page_base = 320;
            e.stored_pages = 8;
        } else if i < 6 {
            e.pages = vec![(i * 4) as i32, (i * 4 + 1) as i32];
        } else {
            e.pages = vec![(i * 4) as i32, (i * 4 + 2) as i32];
        }
        e.snapshot_pages = (500 + (i as u32) * 4)..(500 + (i as u32) * 4 + 4);
        e
    };

    let mut wrapped = std::collections::VecDeque::with_capacity(8);
    for i in 0..6usize {
        wrapped.push_back(make_entry(i));
    }
    for _ in 0..3 {
        wrapped.pop_front();
    }
    for i in 6..11usize {
        wrapped.push_back(make_entry(i));
    }
    let (ws0, ws1) = wrapped.as_slices();
    assert!(
        !ws0.is_empty() && !ws1.is_empty(),
        "test fixture must wrap across both VecDeque slices (len0={}, len1={})",
        ws0.len(),
        ws1.len()
    );

    let mut contig: std::collections::VecDeque<CachedPrefix> =
        (3..11usize).map(&make_entry).collect();
    let (cs0, cs1) = contig.as_slices();
    assert!(!cs0.is_empty() && cs1.is_empty());

    let rp_w = ResidentPages::build(&wrapped);
    let rp_c = ResidentPages::build(&contig);
    let rop_w = ResidentOwnedPages::build_with_extra_capacity(&wrapped, &[]);
    let rop_c = ResidentOwnedPages::build_with_extra_capacity(&contig, &[]);
    for alias in [
        0..4,
        12..14,
        24..26,
        32..34,
        40..44,
        319..321,
        327..329,
        328..332,
    ] {
        assert_eq!(
            rp_w.overlaps_alias(&alias),
            rp_c.overlaps_alias(&alias),
            "wrapped ResidentPages mismatch for alias={alias:?}"
        );
    }
    for id in [
        0, 11, 12, 13, 24, 26, 36, 40, 42, 319, 320, 327, 328, 511, 512, 515, 516, 540, 543, 544,
    ] {
        assert_eq!(
            rop_w.contains(id),
            rop_c.contains(id),
            "wrapped ResidentOwnedPages mismatch for id={id}"
        );
    }

    // Pin `allocate_snapshot_slot_where_releasing` on the wrapped VecDeque across slots `10..=23`
    // (slots 13..=20 occupied across s0 & s1, slots 10..=12 and 21..=23 free).
    let slot_lo = 10i64;
    let slot_hi = 23i64;
    let occupied: std::collections::BTreeSet<i64> = wrapped.iter().map(|e| e.slot).collect();
    let mut next_w = 14i64;
    let mut next_c = 14i64;
    let mut res_w = std::collections::BTreeSet::from([11i64, 22i64]);
    let mut res_c = res_w.clone();
    let mut rel_w = Vec::new();
    let mut rel_c = Vec::new();
    let mut vic_w = Vec::new();
    let mut vic_c = Vec::new();
    for _ in 0..4 {
        let got_w = allocate_snapshot_slot_where_releasing(
            slot_lo,
            slot_hi,
            &mut next_w,
            &mut wrapped,
            &mut res_w,
            |_| true,
            &mut rel_w,
            &mut vic_w,
        )
        .expect("wrapped ring must find free slot");
        let got_c = allocate_snapshot_slot_where_releasing(
            slot_lo,
            slot_hi,
            &mut next_c,
            &mut contig,
            &mut res_c,
            |_| true,
            &mut rel_c,
            &mut vic_c,
        )
        .expect("contiguous ring must find free slot");
        assert_eq!(got_w, got_c);
        assert!(
            !occupied.contains(&got_w),
            "allocator returned occupied slot {got_w}"
        );
    }
    assert_eq!(next_w, next_c);
    assert_eq!(res_w, res_c);
}

#[test]
#[ignore]
fn bench_ring_reclaim_dense_vs_legacy_hashset() {
    use std::hint::black_box;
    use std::time::Instant;

    let boot = test_boot(0x46, 16);
    let slot_lo = 10i64;
    let slot_hi = 521i64; // 512 hot ring rows
    let reserved = std::collections::BTreeSet::new();
    println!("| entries | op | legacy_hashset_ns | dense_ns | speedup |");
    println!("|---:|---|---:|---:|---:|");

    for &n in &[512usize, 2048, 3328, 4096] {
        let mut cached = std::collections::VecDeque::with_capacity(n);
        for i in 0..n {
            let slot = slot_lo + i as i64;
            let mut e = cached_for(&boot, &[i as u32 + 1; 32], slot, 0, 2);
            e.last_used = (n - i) as u64;
            e.seq = i as u64 + 1;
            if i >= 512 {
                let parent = slot_lo + (i % 512) as i64;
                e.link = Some(ChainLink {
                    parent: Some(parent),
                    reply: true,
                    stored_alloc: 0,
                    stored_turns: 0,
                    had_child: false,
                    shared_or_forked: false,
                    reused: false,
                });
            } else if i % 2 == 1 {
                e.link = Some(ChainLink {
                    parent: Some(slot - 1),
                    reply: false,
                    stored_alloc: 0,
                    stored_turns: 0,
                    had_child: false,
                    shared_or_forked: false,
                    reused: false,
                });
            }
            cached.push_back(e);
        }
        let iters = if n >= 3000 { 1_000 } else { 2_000 };

        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(legacy_leaf_row_victim(
                &cached,
                slot_lo,
                slot_hi,
                &reserved,
                &mut |_| true,
                false,
            ));
        }
        let leg_leaf = t0.elapsed().as_nanos() as f64 / iters as f64;
        let t1 = Instant::now();
        for _ in 0..iters {
            black_box(leaf_row_victim(
                &cached,
                slot_lo,
                slot_hi,
                &reserved,
                &mut |_| true,
                false,
            ));
        }
        let new_leaf = t1.elapsed().as_nanos() as f64 / iters as f64;
        println!(
            "| {n} | leaf_row_victim | {leg_leaf:.1} | {new_leaf:.1} | {:.1}x |",
            leg_leaf / new_leaf.max(0.1),
        );

        let t2 = Instant::now();
        for _ in 0..iters {
            black_box(legacy_outside_reply_pair(
                &cached,
                slot_lo,
                slot_hi,
                &reserved,
                &mut |_| true,
            ));
        }
        let leg_pair = t2.elapsed().as_nanos() as f64 / iters as f64;
        let t3 = Instant::now();
        for _ in 0..iters {
            black_box(outside_reply_pair(
                &cached,
                slot_lo,
                slot_hi,
                &reserved,
                &mut |_| true,
            ));
        }
        let new_pair = t3.elapsed().as_nanos() as f64 / iters as f64;
        println!(
            "| {n} | outside_reply_pair | {leg_pair:.1} | {new_pair:.1} | {:.1}x |",
            leg_pair / new_pair.max(0.1),
        );

        let t4 = Instant::now();
        for _ in 0..iters {
            let in_use: std::collections::HashSet<i64> =
                cached.iter().filter(|e| e.in_use).map(|e| e.slot).collect();
            let children = crate::serve::cache::slots_with_children(&cached);
            black_box((slot_lo..=slot_hi).all(|slot| {
                reserved.contains(&slot) || in_use.contains(&slot) || children.contains(&slot)
            }));
        }
        let leg_full = t4.elapsed().as_nanos() as f64 / iters as f64;
        let mut next_slot = slot_lo;
        let mut released = Vec::new();
        let mut victims = Vec::new();
        let mut reserved_mut = reserved.clone();
        let ring = SnapshotRing {
            slot_lo,
            slot_hi,
            snapshot_row_lo: slot_lo.max(1),
            page_tokens: 16,
            max_batch: 4,
            snapshot_pages: &[],
            next_slot: &mut next_slot,
            cached: &mut cached,
            reserved_snapshots: &mut reserved_mut,
            released: &mut released,
            park_victims: &mut victims,
        };
        let t5 = Instant::now();
        for _ in 0..iters {
            black_box(ring.is_full(None));
        }
        let new_full = t5.elapsed().as_nanos() as f64 / iters as f64;
        println!(
            "| {n} | SnapshotRing::is_full | {leg_full:.1} | {new_full:.1} | {:.1}x |",
            leg_full / new_full.max(0.1),
        );
    }
}

#[test]
#[ignore = "CPU release A/B benchmark: validate_wave_aliases, allocate_snapshot_slot_where_releasing, ResidentPages/ResidentOwnedPages build, and strict released-entry filtering"]
fn bench_serve_pages_high_concurrency_ab() {
    use std::hint::black_box;
    use std::time::Instant;

    let boot = test_boot(0x52, 16);

    // 1 & 2: validate_wave_aliases at C256 and C512 (non-overlapping live windows)
    // with verbatim legacy nested O(B^2) reference timing and parity check.
    let legacy_validate_wave_aliases =
        |windows: &[(i64, usize, i64)], row_lo: i64, aliases: &[std::ops::Range<u32>]| -> bool {
            for &(base, pages, _) in windows {
                if pages == 0 {
                    continue;
                }
                for &(_, _, snapshot) in windows {
                    if let Some(alias) = snapshot_alias_at(row_lo, aliases, snapshot) {
                        if range_overlaps_alias(base, pages, &alias) {
                            return false;
                        }
                    }
                }
            }
            true
        };
    for &(case_name, lanes, iters) in &[
        ("validate_wave_aliases_c256", 256usize, 400usize),
        ("validate_wave_aliases_c512", 512usize, 150usize),
    ] {
        let row_lo = 10i64;
        let aliases: Vec<std::ops::Range<u32>> = (0..4096u32)
            .map(|i| (100_000 + i * 4)..(100_000 + i * 4 + 4))
            .collect();
        let windows: Vec<(i64, usize, i64)> = (0..lanes)
            .map(|i| ((i as i64) * 32, 24usize, row_lo + ((i * 7) % 4096) as i64))
            .collect();
        assert!(validate_wave_aliases(&windows, row_lo, &aliases).is_ok());
        assert!(legacy_validate_wave_aliases(&windows, row_lo, &aliases));

        let tl = Instant::now();
        let mut leg_ok = 0usize;
        for _ in 0..iters {
            if black_box(legacy_validate_wave_aliases(
                black_box(&windows),
                row_lo,
                black_box(&aliases),
            )) {
                leg_ok += 1;
            }
        }
        let leg_us = (tl.elapsed().as_nanos() as f64 / iters as f64) / 1_000.0;

        let t0 = Instant::now();
        let mut ok_count = 0usize;
        for _ in 0..iters {
            if black_box(validate_wave_aliases(
                black_box(&windows),
                row_lo,
                black_box(&aliases),
            ))
            .is_ok()
            {
                ok_count += 1;
            }
        }
        let us = (t0.elapsed().as_nanos() as f64 / iters as f64) / 1_000.0;
        assert_eq!(ok_count, leg_ok);
        println!(
            "BENCH {case_name} us={us:.3} legacy_us={leg_us:.3} speedup={:.2}x iters={iters} checksum={ok_count}",
            leg_us / us.max(1e-6)
        );
    }

    // 3 & 4: allocate_snapshot_slot_where_releasing on 98-99% full 4096- and 16384-row rings
    // with inline legacy per-call `HashSet<i64>` occupancy scan reference.
    let legacy_alloc_free_slot = |slot_lo: i64,
                                  slot_hi: i64,
                                  next_slot: &mut i64,
                                  cached: &std::collections::VecDeque<CachedPrefix>,
                                  reserved: &mut std::collections::BTreeSet<i64>|
     -> Option<i64> {
        let count = slot_hi - slot_lo + 1;
        let occupied: std::collections::HashSet<i64> = cached.iter().map(|e| e.slot).collect();
        let start = if *next_slot < slot_lo || *next_slot > slot_hi {
            slot_lo
        } else {
            *next_slot
        };
        for step in 0..count {
            let candidate = slot_lo + ((start - slot_lo) + step) % count;
            if !reserved.contains(&candidate) && !occupied.contains(&candidate) {
                *next_slot = slot_lo + ((candidate - slot_lo) + 1) % count;
                reserved.insert(candidate);
                return Some(candidate);
            }
        }
        None
    };
    for &(case_name, span, reserved_cnt, iters) in &[
        ("alloc_slot_nearly_full_4096", 4096i64, 128i64, 400usize),
        ("alloc_slot_nearly_full_16384", 16384i64, 256i64, 150usize),
    ] {
        let slot_lo = 10i64;
        let slot_hi = slot_lo + span - 1;
        let free_every = 64i64;
        let mut cached = std::collections::VecDeque::with_capacity(span as usize);
        let mut reserved = std::collections::BTreeSet::new();
        for off in 0..span {
            let s = slot_lo + off;
            if off % free_every == free_every - 1 {
                continue;
            }
            if off < reserved_cnt {
                reserved.insert(s);
            } else {
                let mut e = cached_for(&boot, &[(off as u32) + 1; 16], s, 0, 2);
                e.last_used = off as u64;
                e.seq = off as u64 + 1;
                cached.push_back(e);
            }
        }
        let mut leg_next = slot_lo;
        let mut leg_reserved = reserved.clone();
        let mut leg_checksum = 0i64;
        let tl = Instant::now();
        for _ in 0..iters {
            let slot =
                legacy_alloc_free_slot(slot_lo, slot_hi, &mut leg_next, &cached, &mut leg_reserved)
                    .expect("legacy free slot must exist");
            leg_checksum = leg_checksum.wrapping_add(slot);
            leg_reserved.remove(&slot);
        }
        let leg_us = (tl.elapsed().as_nanos() as f64 / iters as f64) / 1_000.0;

        let mut next_slot = slot_lo;
        let mut released = Vec::new();
        let mut victims = Vec::new();
        let mut checksum = 0i64;

        let t0 = Instant::now();
        for _ in 0..iters {
            let got = allocate_snapshot_slot_where_releasing(
                slot_lo,
                slot_hi,
                &mut next_slot,
                &mut cached,
                &mut reserved,
                |_| true,
                &mut released,
                &mut victims,
            );
            let slot = got.expect("free slot must exist");
            checksum = checksum.wrapping_add(slot);
            reserved.remove(&slot);
        }
        let us = (t0.elapsed().as_nanos() as f64 / iters as f64) / 1_000.0;
        assert_eq!(checksum, leg_checksum);
        println!(
            "BENCH {case_name} us={us:.3} legacy_us={leg_us:.3} speedup={:.2}x iters={iters} checksum={checksum}",
            leg_us / us.max(1e-6)
        );
    }

    // 5: ResidentPages::build + ResidentOwnedPages::build_with_extra_capacity + released_entry_pages_with
    // at 1024 pooled entries x 32 pages each + 64 evicted entries, with verbatim legacy HashSet reference.
    {
        let n_cached = 1024usize;
        let n_evicted = 64usize;
        let pages_per_entry = 32usize;
        let iters = 300usize;
        let mut cached = std::collections::VecDeque::with_capacity(n_cached);
        for i in 0..n_cached {
            let mut e = cached_for(&boot, &[(i as u32) + 1; 16], 10 + i as i64, 0, 0);
            e.pages = (0..pages_per_entry).map(|p| (i * 24 + p) as i32).collect();
            e.page_count = pages_per_entry;
            e.stored_pages = pages_per_entry;
            e.snapshot_pages = (50_000 + (i as u32) * 4)..(50_000 + (i as u32) * 4 + 4);
            cached.push_back(e);
        }
        let mut evicted = Vec::with_capacity(n_evicted);
        for j in 0..n_evicted {
            let mut e = cached_for(&boot, &[(10_000 + j as u32); 16], 2000 + j as i64, 0, 0);
            e.pages = (0..pages_per_entry)
                .map(|p| (j * 24 + p + if p >= 16 { 30_000 } else { 0 }) as i32)
                .collect();
            e.page_count = pages_per_entry;
            e.stored_pages = pages_per_entry;
            e.snapshot_pages = (60_000 + (j as u32) * 4)..(60_000 + (j as u32) * 4 + 4);
            evicted.push(e);
        }

        let tl = Instant::now();
        let mut leg_checksum = 0usize;
        for _ in 0..iters {
            let mut rp_set: std::collections::HashSet<u32> = std::collections::HashSet::new();
            for e in black_box(&cached) {
                for &p in &e.pages {
                    rp_set.insert(p.max(0) as u32);
                }
            }
            leg_checksum =
                leg_checksum.wrapping_add(usize::from((100u32..104).any(|p| rp_set.contains(&p))));
            leg_checksum = leg_checksum.wrapping_add(usize::from(
                (99_000u32..99_004).any(|p| rp_set.contains(&p)),
            ));

            let mut owned_set: std::collections::HashSet<i32> = std::collections::HashSet::new();
            for e in black_box(&cached) {
                owned_set.extend(e.pages.iter().copied());
                for p in e.snapshot_pages.clone() {
                    owned_set.insert(p as i32);
                }
            }
            for ev in &evicted {
                let mut prefix: Vec<i32> = ev
                    .pages
                    .iter()
                    .copied()
                    .filter(|p| !owned_set.contains(p))
                    .collect();
                prefix.sort_unstable();
                prefix.dedup();
                let alias_len = ev
                    .snapshot_pages
                    .clone()
                    .filter(|p| !owned_set.contains(&(*p as i32)))
                    .count();
                leg_checksum = leg_checksum.wrapping_add(prefix.len() + alias_len);
            }
        }
        let leg_us = (tl.elapsed().as_nanos() as f64 / iters as f64) / 1_000.0;

        let t0 = Instant::now();
        let mut checksum = 0usize;
        for _ in 0..iters {
            let rp = ResidentPages::build(black_box(&cached));
            checksum = checksum.wrapping_add(usize::from(rp.overlaps_alias(&(100..104))));
            checksum = checksum.wrapping_add(usize::from(rp.overlaps_alias(&(99_000..99_004))));
            let rop = ResidentOwnedPages::build_with_extra_capacity(black_box(&cached), &evicted);
            for ev in &evicted {
                let (prefix, alias) = released_entry_pages_with(ev, &rop);
                checksum = checksum.wrapping_add(prefix.len() + alias.len());
            }
        }
        let us = (t0.elapsed().as_nanos() as f64 / iters as f64) / 1_000.0;
        assert_eq!(checksum, leg_checksum);
        println!(
            "BENCH resident_build_and_filter_c1024_32p us={us:.3} legacy_us={leg_us:.3} speedup={:.2}x iters={iters} checksum={checksum}",
            leg_us / us.max(1e-6)
        );
    }
}

#[test]
fn free_slot_for_lanes_matches_linear_oracle_across_widths_and_edges() {
    fn oracle_slots(slots: &[i64], max_batch: usize) -> Option<usize> {
        let used: Vec<bool> = (0..max_batch)
            .map(|slot| slots.contains(&(slot as i64)))
            .collect();
        free_lane_slot(&used)
    }
    // Exhaustive bitset oracle across inline (<= 512) and heap (> 512)
    // widths, word boundaries, negative/duplicate/out-of-range slots.
    for max_batch in [0usize, 1, 2, 3, 63, 64, 65, 128, 256, 512, 513, 600] {
        let mut full_slots: Vec<i64> = (0..max_batch as i64).collect();
        assert_eq!(
            free_slot_in_slots(full_slots.iter().copied(), max_batch),
            None
        );
        assert_eq!(oracle_slots(&full_slots, max_batch), None);

        full_slots.extend([-1, -99, max_batch as i64, max_batch as i64 + 7]);
        assert_eq!(
            free_slot_in_slots(full_slots.iter().copied(), max_batch),
            None
        );

        if max_batch > 0 {
            for hole in [0usize, max_batch / 2, max_batch - 1] {
                let filtered: Vec<i64> = (0..max_batch as i64)
                    .filter(|&s| s != hole as i64)
                    .chain(
                        [-1, max_batch as i64, 0]
                            .into_iter()
                            .filter(|&s| s != hole as i64),
                    )
                    .collect();
                assert_eq!(
                    free_slot_in_slots(filtered.iter().copied(), max_batch),
                    oracle_slots(&filtered, max_batch),
                    "mismatch for max_batch={max_batch} hole={hole}"
                );
                assert_eq!(
                    free_slot_in_slots(filtered.iter().copied(), max_batch),
                    Some(hole)
                );
            }
        }
    }
    // Real `Live` slice parity across word boundaries without exhausting `ulimit -n`.
    let mut live_pool: Vec<(Live, std::net::TcpStream)> = (0..66)
        .map(|i| {
            let (conn, peer) = crate::serve::tests::pair();
            let mut lane = crate::serve::tests::test_live(conn);
            lane.slot = i;
            (lane, peer)
        })
        .collect();
    let mut lives: Vec<Live> = live_pool.drain(..).map(|(l, _)| l).collect();
    assert_eq!(free_slot_for_lanes(&lives[..65], 65), None);
    lives[64].slot = -1;
    assert_eq!(free_slot_for_lanes(&lives[..65], 65), Some(64));
    lives[0].slot = 999;
    assert_eq!(free_slot_for_lanes(&lives[..65], 65), Some(0));
}

#[test]
#[ignore = "timed release microbenchmark: run with --release --ignored --nocapture"]
fn bench_free_slot_for_lanes_ab() {
    use std::hint::black_box;
    use std::time::Instant;

    fn legacy_free_slot_slots(slots: &[i64], max_batch: usize) -> Option<usize> {
        let used: Vec<bool> = (0..max_batch)
            .map(|slot| slots.contains(&(slot as i64)))
            .collect();
        free_lane_slot(&used)
    }

    for &(label, max_batch, iters) in &[
        ("b64_hole63", 64usize, 50_000usize),
        ("b256_hole255", 256, 20_000),
        ("b512_hole511", 512, 10_000),
    ] {
        let slots: Vec<i64> = (0..(max_batch - 1) as i64).collect();
        let t0 = Instant::now();
        let mut sum_leg = 0usize;
        for _ in 0..iters {
            sum_leg += legacy_free_slot_slots(black_box(&slots), max_batch).unwrap_or(0);
        }
        let leg_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

        let t1 = Instant::now();
        let mut sum_opt = 0usize;
        for _ in 0..iters {
            sum_opt +=
                free_slot_in_slots(black_box(&slots).iter().copied(), max_batch).unwrap_or(0);
        }
        let opt_ns = t1.elapsed().as_nanos() as f64 / iters as f64;
        assert_eq!(sum_leg, sum_opt);
        println!(
            "BENCH_FREE_SLOT {label}: legacy={leg_ns:.1}ns opt={opt_ns:.1}ns speedup={:.1}x",
            leg_ns / opt_ns.max(1e-6)
        );
    }

    // Also benchmark real `Live` structs at `b256_hole255` (fits inside ulimit -n=1024).
    let max_batch = 256usize;
    let iters = 10_000usize;
    let mut pairs: Vec<(Live, std::net::TcpStream)> = (0..(max_batch - 1) as i64)
        .map(|s| {
            let (conn, peer) = crate::serve::tests::pair();
            let mut lane = crate::serve::tests::test_live(conn);
            lane.slot = s;
            (lane, peer)
        })
        .collect();
    let lives: Vec<Live> = pairs.drain(..).map(|(l, _)| l).collect();
    let legacy_live = |lanes: &[Live]| {
        let used: Vec<bool> = (0..max_batch)
            .map(|slot| lanes.iter().any(|lane| lane.slot == slot as i64))
            .collect();
        free_lane_slot(&used)
    };
    let t0 = Instant::now();
    let mut s_leg = 0usize;
    for _ in 0..iters {
        s_leg += legacy_live(black_box(&lives)).unwrap_or(0);
    }
    let leg_ns = t0.elapsed().as_nanos() as f64 / iters as f64;
    let t1 = Instant::now();
    let mut s_opt = 0usize;
    for _ in 0..iters {
        s_opt += free_slot_for_lanes(black_box(&lives), max_batch).unwrap_or(0);
    }
    let opt_ns = t1.elapsed().as_nanos() as f64 / iters as f64;
    assert_eq!(s_leg, s_opt);
    println!(
        "BENCH_FREE_SLOT_LIVE b256_hole255: legacy={leg_ns:.1}ns opt={opt_ns:.1}ns speedup={:.1}x",
        leg_ns / opt_ns.max(1e-6)
    );
}

#[test]
fn evict_write_pages_fresh_and_free_base_match_reference_oracles() {
    use crate::serve::cache::ChainLink;
    use crate::serve::tests::{pair, test_live};

    fn legacy_evict_write(
        cached: &mut std::collections::VecDeque<CachedPrefix>,
        base: i64,
        pages: usize,
        restore_source: i64,
        snapshot_write: bool,
        released: &mut Vec<CachedPrefix>,
    ) -> Result<usize> {
        if pages == 0 {
            return Ok(0);
        }
        let conflicts = |entry: &CachedPrefix| {
            let kv = entry.owns_range(base, pages);
            let alias = range_overlaps_alias(base, pages, &entry.snapshot_pages);
            if snapshot_write {
                kv
            } else if entry.slot == restore_source {
                alias
            } else {
                kv || alias
            }
        };
        let blocked = slots_with_live_subtree(cached);
        if cached
            .iter()
            .any(|entry| conflicts(entry) && blocked.contains(&entry.slot))
        {
            anyhow::bail!("write overlaps a pinned restore source or its snapshot");
        }
        let dropped = take_matching(cached, |entry| !entry.in_use && conflicts(entry));
        let removed = dropped.len();
        released.extend(dropped);
        Ok(removed)
    }

    fn legacy_evict_pages_releasing(
        cached: &mut std::collections::VecDeque<CachedPrefix>,
        base: i64,
        pages: usize,
        released: &mut Vec<CachedPrefix>,
    ) -> usize {
        if pages == 0 {
            return 0;
        }
        let blocked = slots_with_live_subtree(cached);
        let dropped = take_matching(cached, |entry| {
            !entry.in_use
                && !blocked.contains(&entry.slot)
                && entry_conflicts_with_write(entry, base, pages)
        });
        let removed = dropped.len();
        released.extend(dropped);
        removed
    }

    fn legacy_evict_fresh_pages_releasing(
        cached: &mut std::collections::VecDeque<CachedPrefix>,
        base: i64,
        pages: usize,
        released: &mut Vec<CachedPrefix>,
    ) -> Result<usize> {
        let blocked = slots_with_live_subtree(cached);
        if cached.iter().any(|entry| {
            entry_conflicts_with_write(entry, base, pages) && blocked.contains(&entry.slot)
        }) {
            anyhow::bail!("write overlaps a pinned restore source or its snapshot");
        }
        Ok(legacy_evict_pages_releasing(cached, base, pages, released))
    }

    fn legacy_free_page_base_avoiding(
        cached: &std::collections::VecDeque<CachedPrefix>,
        active: &[(i64, usize)],
        mut base: i64,
        pages: usize,
        ceiling: Option<u64>,
    ) -> Option<i64> {
        base = base.max(0);
        if ceiling.is_some_and(|end| base.saturating_add(pages as i64) > end as i64) {
            return None;
        }
        if pages == 0 {
            return Some(base);
        }
        let mut cur = base as u64;
        let want = pages as u64;
        let mut intervals: Vec<(u64, u64)> =
            Vec::with_capacity(cached.len().saturating_mul(2).saturating_add(active.len()));
        for entry in cached {
            if entry.stored_pages != 0 {
                let lo = entry.page_base.max(0) as u64;
                let hi = lo.saturating_add(entry.stored_pages as u64);
                if hi > cur {
                    intervals.push((lo, hi));
                }
            }
            if entry.snapshot_pages.start < entry.snapshot_pages.end {
                let lo = u64::from(entry.snapshot_pages.start);
                let hi = u64::from(entry.snapshot_pages.end);
                if hi > cur {
                    intervals.push((lo, hi));
                }
            }
        }
        for &(other_base, other_pages) in active {
            if other_pages != 0 {
                let lo = other_base.max(0) as u64;
                let hi = lo.saturating_add(other_pages as u64);
                if hi > cur {
                    intervals.push((lo, hi));
                }
            }
        }
        if intervals.is_empty() {
            return Some(base);
        }
        intervals.sort_unstable_by_key(|&(lo, _)| lo);
        for (lo, hi) in intervals {
            if lo >= cur.saturating_add(want) {
                break;
            }
            if hi > cur {
                cur = hi;
                let cur_i64 = i64::try_from(cur).unwrap_or(i64::MAX);
                if ceiling.is_some_and(|end| cur_i64.saturating_add(pages as i64) > end as i64) {
                    return None;
                }
            }
        }
        Some(i64::try_from(cur).unwrap_or(i64::MAX))
    }

    let boot = test_boot(0x67, 16);
    let tok = [1u32; 32];
    let build_ring = || {
        let mut q = std::collections::VecDeque::new();
        // Pinned subtree: 0 (pages 10..14, alias 100..102) -> 1 (pages 14..18, in_use=true)
        let mut e0 = cached_for(&boot, &tok, 0, 10, 4);
        e0.snapshot_pages = 100..102;
        e0.link = Some(ChainLink {
            parent: None,
            reply: false,
            stored_alloc: 0,
            stored_turns: 0,
            had_child: true,
            shared_or_forked: false,
            reused: false,
        });
        let mut e1 = cached_for(&boot, &tok, 1, 14, 4);
        e1.in_use = true;
        e1.link = Some(ChainLink {
            parent: Some(0),
            reply: false,
            stored_alloc: 0,
            stored_turns: 1,
            had_child: false,
            shared_or_forked: false,
            reused: false,
        });
        // Unpinned chain: 2 (pages 30..34, alias 200..203) -> 3 (pages 34..38)
        let mut e2 = cached_for(&boot, &tok, 2, 30, 4);
        e2.snapshot_pages = 200..203;
        e2.link = Some(ChainLink {
            parent: None,
            reply: false,
            stored_alloc: 0,
            stored_turns: 0,
            had_child: true,
            shared_or_forked: false,
            reused: false,
        });
        let mut e3 = cached_for(&boot, &tok, 3, 34, 4);
        e3.link = Some(ChainLink {
            parent: Some(2),
            reply: false,
            stored_alloc: 0,
            stored_turns: 1,
            had_child: false,
            shared_or_forked: false,
            reused: false,
        });
        // Pooled unpinned leaf: 4 (pages [50, 55, 60])
        let mut e4 = cached_for(&boot, &tok, 4, 50, 3);
        e4.pages = vec![50, 55, 60];
        // Unpinned leaf: 5 (pages 70..75, alias 250..252)
        let mut e5 = cached_for(&boot, &tok, 5, 70, 5);
        e5.snapshot_pages = 250..252;

        q.push_back(e0);
        q.push_back(e1);
        q.push_back(e2);
        q.push_back(e3);
        q.push_back(e4);
        q.push_back(e5);
        q
    };

    // 1. Differential parity for `evict_write`, `evict_pages_releasing`, `evict_fresh_pages_releasing`
    let cases = [
        (0i64, 0usize, 0i64, false),
        (500, 4, 0, false),  // zero conflict
        (10, 2, 0, false),   // restore_source=0 KV allowed
        (100, 1, 0, false),  // restore_source=0 alias -> Err
        (10, 2, 99, false),  // overlaps pinned ancestor 0 -> Err
        (10, 2, 0, true),    // snapshot_write overlaps pinned ancestor 0 KV -> Err
        (100, 2, 0, true),   // snapshot_write ignores alias -> Ok(0)
        (30, 2, 99, false),  // evicts unpinned chain 2 + descendant 3
        (201, 2, 99, false), // alias conflict evicts 2 + 3
        (55, 1, 99, false),  // pooled page hit evicts 4
        (25, 60, 99, false), // multi-entry unpinned conflict (2, 3, 4, 5)
    ];
    for &(base, pages, source, snap) in &cases {
        let mut q_opt = build_ring();
        let mut q_ref = build_ring();
        let mut r_opt = Vec::new();
        let mut r_ref = Vec::new();
        let res_opt = evict_write(&mut q_opt, base, pages, source, snap, &mut r_opt);
        let res_ref = legacy_evict_write(&mut q_ref, base, pages, source, snap, &mut r_ref);
        assert_eq!(
            res_opt.ok(),
            res_ref.ok(),
            "evict_write({base},{pages},{source},{snap})"
        );
        assert_eq!(
            r_opt.iter().map(|e| e.slot).collect::<Vec<_>>(),
            r_ref.iter().map(|e| e.slot).collect::<Vec<_>>()
        );
        assert_eq!(
            q_opt.iter().map(|e| e.slot).collect::<Vec<_>>(),
            q_ref.iter().map(|e| e.slot).collect::<Vec<_>>()
        );

        let mut qp_opt = build_ring();
        let mut qp_ref = build_ring();
        let mut rp_opt = Vec::new();
        let mut rp_ref = Vec::new();
        let np_opt = evict_pages_releasing(&mut qp_opt, base, pages, &mut rp_opt);
        let np_ref = legacy_evict_pages_releasing(&mut qp_ref, base, pages, &mut rp_ref);
        assert_eq!(np_opt, np_ref, "evict_pages_releasing({base},{pages})");
        assert_eq!(
            rp_opt.iter().map(|e| e.slot).collect::<Vec<_>>(),
            rp_ref.iter().map(|e| e.slot).collect::<Vec<_>>()
        );

        let mut qf_opt = build_ring();
        let mut qf_ref = build_ring();
        let mut rf_opt = Vec::new();
        let mut rf_ref = Vec::new();
        let nf_opt = evict_fresh_pages_releasing(&mut qf_opt, base, pages, &mut rf_opt);
        let nf_ref = legacy_evict_fresh_pages_releasing(&mut qf_ref, base, pages, &mut rf_ref);
        assert_eq!(
            nf_opt.ok(),
            nf_ref.ok(),
            "evict_fresh_pages_releasing({base},{pages})"
        );
        assert_eq!(
            rf_opt.iter().map(|e| e.slot).collect::<Vec<_>>(),
            rf_ref.iter().map(|e| e.slot).collect::<Vec<_>>()
        );
    }

    // 2. Differential parity for `evict_fresh_lane_pages_releasing` across 0, 1, multi & Err conflicts
    let make_lanes = |specs: &[(usize, i64, usize)]| -> (Vec<Live>, Vec<std::net::TcpStream>) {
        let mut lives = Vec::new();
        let mut peers = Vec::new();
        for &(prefix_len, base, npages) in specs {
            let (conn, peer) = pair();
            let mut lane = test_live(conn);
            lane.resume.prefix_len = prefix_len;
            lane.resume.page_base = base;
            lane.pages = (0..npages as i32).collect();
            lives.push(lane);
            peers.push(peer);
        }
        (lives, peers)
    };
    let lane_scenarios: &[(&str, &[(usize, i64, usize)])] = &[
        (
            "no_conflicts",
            &[(0, 400, 4), (0, 404, 4), (0, 500, 8), (128, 10, 4)],
        ),
        (
            "single_leaf_pooled",
            &[(0, 400, 4), (0, 55, 2), (0, 500, 4)],
        ),
        ("single_pinned_err", &[(0, 400, 4), (0, 11, 2), (0, 500, 4)]),
        ("multi_evict_order", &[(0, 72, 2), (0, 31, 2), (0, 55, 1)]),
        ("evict_then_err_partial", &[(0, 72, 2), (0, 100, 2)]),
        ("negative_base_fallback", &[(0, -4, 6), (0, 72, 2)]),
    ];
    for &(label, specs) in lane_scenarios {
        let (lives, _peers) = make_lanes(specs);
        let mut q_opt = build_ring();
        let mut q_ref = build_ring();
        let mut r_opt = Vec::new();
        let mut r_ref = Vec::new();
        let res_opt = evict_fresh_lane_pages_releasing(&mut q_opt, &lives, &mut r_opt);
        let res_ref = (|| -> Result<usize> {
            let mut inv = 0usize;
            for lane in lives.iter().filter(|l| l.resume.prefix_len == 0) {
                inv += legacy_evict_fresh_pages_releasing(
                    &mut q_ref,
                    lane.resume.page_base,
                    lane.pages.len(),
                    &mut r_ref,
                )?;
            }
            Ok(inv)
        })();
        assert_eq!(res_opt.ok(), res_ref.ok(), "fresh_lanes({label})");
        assert_eq!(
            r_opt.iter().map(|e| e.slot).collect::<Vec<_>>(),
            r_ref.iter().map(|e| e.slot).collect::<Vec<_>>(),
            "fresh_lanes({label}) released order"
        );
        assert_eq!(
            q_opt.iter().map(|e| e.slot).collect::<Vec<_>>(),
            q_ref.iter().map(|e| e.slot).collect::<Vec<_>>(),
            "fresh_lanes({label}) surviving order"
        );
    }

    // 3. Differential parity for `free_page_base_avoiding` (unblocked, sorted, unsorted, ceilings)
    let ring = build_ring();
    let active_sets: &[&[(i64, usize)]] =
        &[&[], &[(0, 10), (18, 12)], &[(75, 25), (0, 5), (203, 5)]];
    let ceilings = [
        None,
        Some(0),
        Some(15),
        Some(40),
        Some(120),
        Some(300),
        Some(u64::MAX),
    ];
    for &active in active_sets {
        for &base in &[-5i64, 0, 10, 25, 45, 99, 300] {
            for &pages in &[0usize, 1, 4, 12, 30] {
                for &ceiling in &ceilings {
                    let opt = free_page_base_avoiding(&ring, active, base, pages, ceiling);
                    let leg = legacy_free_page_base_avoiding(&ring, active, base, pages, ceiling);
                    assert_eq!(
                        opt, leg,
                        "free_page_base_avoiding(base={base}, pages={pages}, ceiling={ceiling:?})"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "timed release microbenchmark: run with --release --ignored --nocapture"]
fn bench_pages_eviction_and_free_base_ab() {
    use std::hint::black_box;
    use std::time::Instant;

    use crate::serve::cache::ChainLink;
    use crate::serve::tests::{pair, test_live};

    fn legacy_evict_fresh(
        cached: &mut std::collections::VecDeque<CachedPrefix>,
        base: i64,
        pages: usize,
        released: &mut Vec<CachedPrefix>,
    ) -> Result<usize> {
        let blocked = slots_with_live_subtree(cached);
        if cached.iter().any(|entry| {
            entry_conflicts_with_write(entry, base, pages) && blocked.contains(&entry.slot)
        }) {
            anyhow::bail!("write overlaps a pinned restore source or its snapshot");
        }
        if pages == 0 {
            return Ok(0);
        }
        let blocked2 = slots_with_live_subtree(cached);
        let dropped = take_matching(cached, |entry| {
            !entry.in_use
                && !blocked2.contains(&entry.slot)
                && entry_conflicts_with_write(entry, base, pages)
        });
        let n = dropped.len();
        released.extend(dropped);
        Ok(n)
    }

    fn legacy_free_base(
        cached: &std::collections::VecDeque<CachedPrefix>,
        active: &[(i64, usize)],
        mut base: i64,
        pages: usize,
        ceiling: Option<u64>,
    ) -> Option<i64> {
        base = base.max(0);
        if ceiling.is_some_and(|end| base.saturating_add(pages as i64) > end as i64) {
            return None;
        }
        if pages == 0 {
            return Some(base);
        }
        let mut cur = base as u64;
        let want = pages as u64;
        let mut intervals: Vec<(u64, u64)> =
            Vec::with_capacity(cached.len().saturating_mul(2).saturating_add(active.len()));
        for entry in cached {
            if entry.stored_pages != 0 {
                let lo = entry.page_base.max(0) as u64;
                let hi = lo.saturating_add(entry.stored_pages as u64);
                if hi > cur {
                    intervals.push((lo, hi));
                }
            }
            if entry.snapshot_pages.start < entry.snapshot_pages.end {
                let lo = u64::from(entry.snapshot_pages.start);
                let hi = u64::from(entry.snapshot_pages.end);
                if hi > cur {
                    intervals.push((lo, hi));
                }
            }
        }
        for &(other_base, other_pages) in active {
            if other_pages != 0 {
                let lo = other_base.max(0) as u64;
                let hi = lo.saturating_add(other_pages as u64);
                if hi > cur {
                    intervals.push((lo, hi));
                }
            }
        }
        if intervals.is_empty() {
            return Some(base);
        }
        intervals.sort_unstable_by_key(|&(lo, _)| lo);
        for (lo, hi) in intervals {
            if lo >= cur.saturating_add(want) {
                break;
            }
            if hi > cur {
                cur = hi;
                let cur_i64 = i64::try_from(cur).unwrap_or(i64::MAX);
                if ceiling.is_some_and(|end| cur_i64.saturating_add(pages as i64) > end as i64) {
                    return None;
                }
            }
        }
        Some(i64::try_from(cur).unwrap_or(i64::MAX))
    }

    let boot = test_boot(0x68, 16);
    let tok = [1u32; 32];
    let ring_len = 10_768usize;
    let mut ring = std::collections::VecDeque::with_capacity(ring_len);
    for i in 0..ring_len {
        let slot = i as i64;
        let depth = i % 4;
        let mut e = cached_for(&boot, &tok, slot, (i * 4) as i64, 3);
        e.snapshot_pages = ((ring_len * 4 + i * 2) as u32)..((ring_len * 4 + i * 2 + 1) as u32);
        e.link = Some(ChainLink {
            parent: if depth == 0 { None } else { Some(slot - 1) },
            reply: false,
            stored_alloc: 0,
            stored_turns: depth as u64,
            had_child: depth < 3,
            shared_or_forked: false,
            reused: false,
        });
        if i < 512 * 4 && depth == 3 {
            e.in_use = true;
        }
        ring.push_back(e);
    }

    // 1. `evict_fresh_pages_releasing` zero-conflict hot path (R=10768, 512 pinned chains)
    let mut released = Vec::new();
    let iters = 150usize;
    let mut lr = [0.0f64; 5];
    let mut or = [0.0f64; 5];
    for r in 0..5 {
        let t0 = Instant::now();
        let mut s0 = 0usize;
        for _ in 0..iters {
            s0 += legacy_evict_fresh(black_box(&mut ring), 900_000, 4, &mut released).unwrap();
        }
        lr[r] = t0.elapsed().as_nanos() as f64 / iters as f64;

        let t1 = Instant::now();
        let mut s1 = 0usize;
        for _ in 0..iters {
            s1 += evict_fresh_pages_releasing(black_box(&mut ring), 900_000, 4, &mut released)
                .unwrap();
        }
        or[r] = t1.elapsed().as_nanos() as f64 / iters as f64;
        assert_eq!(s0, s1);
    }
    lr.sort_by(|a, b| a.total_cmp(b));
    or.sort_by(|a, b| a.total_cmp(b));
    println!(
        "BENCH_EVICT_FRESH_0CONFLICT r10768: legacy_med={:.1}us opt_med={:.1}us speedup={:.2}x",
        lr[2] / 1e3,
        or[2] / 1e3,
        lr[2] / or[2].max(1e-6)
    );

    // 2. `evict_fresh_lane_pages_releasing` (128 fresh lanes x R=10768, 0-conflict wave recheck)
    let mut pairs: Vec<(Live, std::net::TcpStream)> = (0..128)
        .map(|i| {
            let (conn, peer) = pair();
            let mut lane = test_live(conn);
            lane.resume.prefix_len = 0;
            lane.resume.page_base = 800_000 + (i as i64) * 8;
            lane.pages = vec![0; 8];
            (lane, peer)
        })
        .collect();
    let lives: Vec<Live> = pairs.drain(..).map(|(l, _)| l).collect();
    let lane_iters = 10usize;
    let mut ll = [0.0f64; 5];
    let mut ol = [0.0f64; 5];
    for r in 0..5 {
        let t0 = Instant::now();
        let mut s0 = 0usize;
        for _ in 0..lane_iters {
            for lane in lives.iter().filter(|l| l.resume.prefix_len == 0) {
                s0 += legacy_evict_fresh(
                    black_box(&mut ring),
                    lane.resume.page_base,
                    lane.pages.len(),
                    &mut released,
                )
                .unwrap();
            }
        }
        ll[r] = t0.elapsed().as_nanos() as f64 / lane_iters as f64;

        let t1 = Instant::now();
        let mut s1 = 0usize;
        for _ in 0..lane_iters {
            s1 += evict_fresh_lane_pages_releasing(
                black_box(&mut ring),
                black_box(&lives),
                &mut released,
            )
            .unwrap();
        }
        ol[r] = t1.elapsed().as_nanos() as f64 / lane_iters as f64;
        assert_eq!(s0, s1);
    }
    ll.sort_by(|a, b| a.total_cmp(b));
    ol.sort_by(|a, b| a.total_cmp(b));
    println!(
        "BENCH_EVICT_FRESH_128LANES r10768: legacy_med={:.1}us opt_med={:.1}us speedup={:.2}x",
        ll[2] / 1e3,
        ol[2] / 1e3,
        ll[2] / ol[2].max(1e-6)
    );

    // 3. `free_page_base_avoiding` (R=10768: blocked, unblocked-ahead w/ 21k intervals, unblocked-past-all)
    let mut shifted_ring = std::collections::VecDeque::with_capacity(ring_len);
    for i in 0..ring_len {
        let mut e = cached_for(&boot, &tok, i as i64, (100 + i * 4) as i64, 3);
        e.snapshot_pages =
            ((100 + ring_len * 4 + i * 2) as u32)..((100 + ring_len * 4 + i * 2 + 1) as u32);
        shifted_ring.push_back(e);
    }
    let active: Vec<(i64, usize)> = (0..128).map(|i| (100 + i * 4, 3)).collect();
    for &(flabel, base, ceiling) in &[
        ("blocked_base100_ceil", 100i64, Some(100_000u64)),
        ("unblocked_ahead_21k", 0i64, Some(100_000u64)),
        ("unblocked_past_all", 500_000i64, Some(600_000u64)),
    ] {
        let mut lf = [0.0f64; 5];
        let mut of = [0.0f64; 5];
        for r in 0..5 {
            let t0 = Instant::now();
            let mut s0 = 0i64;
            for _ in 0..iters {
                s0 = s0.wrapping_add(
                    legacy_free_base(
                        black_box(&shifted_ring),
                        black_box(&active),
                        base,
                        4,
                        ceiling,
                    )
                    .unwrap_or(-1),
                );
            }
            lf[r] = t0.elapsed().as_nanos() as f64 / iters as f64;

            let t1 = Instant::now();
            let mut s1 = 0i64;
            for _ in 0..iters {
                s1 = s1.wrapping_add(
                    free_page_base_avoiding(
                        black_box(&shifted_ring),
                        black_box(&active),
                        base,
                        4,
                        ceiling,
                    )
                    .unwrap_or(-1),
                );
            }
            of[r] = t1.elapsed().as_nanos() as f64 / iters as f64;
            assert_eq!(s0, s1);
        }
        lf.sort_by(|a, b| a.total_cmp(b));
        of.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH_FREE_BASE_{flabel} r10768: legacy_med={:.1}us opt_med={:.1}us speedup={:.2}x",
            lf[2] / 1e3,
            of[2] / 1e3,
            lf[2] / of[2].max(1e-6)
        );
    }
}

#[test]
fn pages_zero_alloc_bitset_and_admission_match_legacy_oracles() {
    use crate::serve::cache::ChainLink;
    use crate::serve::tests::{pair, test_live};

    // 1. Differential parity for packed u64 `allocate_snapshot_slot_where_releasing`
    //    across word boundaries (1..=4097), wrap-around `next_slot`, reserved overlap,
    //    `reclaim_interior_row` (including reserved-slot retention), and usable filters.
    fn legacy_allocate_slot(
        slot_lo: i64,
        slot_hi: i64,
        next_slot: &mut i64,
        cached: &mut std::collections::VecDeque<CachedPrefix>,
        reserved: &mut std::collections::BTreeSet<i64>,
        mut usable: impl FnMut(i64) -> bool,
        released: &mut Vec<CachedPrefix>,
        park_victims: &mut Vec<CachedPrefix>,
    ) -> Option<i64> {
        if slot_hi >= slot_lo {
            let span = slot_hi - slot_lo + 1;
            let mut bits = vec![false; span as usize];
            for entry in cached.iter() {
                if entry.slot >= slot_lo && entry.slot <= slot_hi {
                    bits[(entry.slot - slot_lo) as usize] = true;
                }
            }
            let mut merged = false;
            loop {
                let mut slot = (*next_slot).clamp(slot_lo, slot_hi);
                for _ in 0..span {
                    if !bits[(slot - slot_lo) as usize] && !reserved.contains(&slot) && usable(slot)
                    {
                        *next_slot = if slot >= slot_hi { slot_lo } else { slot + 1 };
                        reserved.insert(slot);
                        return Some(slot);
                    }
                    slot = if slot >= slot_hi { slot_lo } else { slot + 1 };
                }
                if !merged {
                    if let Some(at) = legacy_leaf_row_victim(
                        cached,
                        slot_lo,
                        slot_hi,
                        reserved,
                        &mut usable,
                        true,
                    ) {
                        let entry = cached.remove(at).unwrap();
                        let slot = entry.slot;
                        park_victims.push(entry);
                        *next_slot = if slot >= slot_hi { slot_lo } else { slot + 1 };
                        reserved.insert(slot);
                        return Some(slot);
                    }
                }
                let released_before = released.len();
                if merged
                    || !crate::serve::cache::reclaim_interior_row(
                        cached,
                        slot_lo,
                        slot_hi,
                        reserved,
                        &mut usable,
                        released,
                    )
                {
                    break;
                }
                for entry in &released[released_before..] {
                    if !cached.iter().any(|other| other.slot == entry.slot)
                        && entry.slot >= slot_lo
                        && entry.slot <= slot_hi
                    {
                        bits[(entry.slot - slot_lo) as usize] = false;
                    }
                }
                merged = true;
            }
        }
        if let Some(at) =
            legacy_leaf_row_victim(cached, slot_lo, slot_hi, reserved, &mut usable, false)
        {
            let entry = cached.remove(at).unwrap();
            let slot = entry.slot;
            park_victims.push(entry);
            *next_slot = if slot >= slot_hi { slot_lo } else { slot + 1 };
            reserved.insert(slot);
            return Some(slot);
        }
        None
    }

    let boot = test_boot(0x91, 16);
    let tok = [3u32; 32];
    for &span in &[1i64, 2, 63, 64, 65, 127, 128, 129, 1023, 1024, 1025, 2050] {
        let slot_lo = 17i64;
        let slot_hi = slot_lo + span - 1;
        // Leave strategic holes (near start, middle word boundary, and end).
        let holes = [
            slot_lo,
            slot_lo + (span / 2),
            slot_lo + (span - 1).min(63),
            slot_hi,
        ];
        let make_cached = || {
            let mut q = std::collections::VecDeque::new();
            for off in 0..span {
                let slot = slot_lo + off;
                if holes.contains(&slot) || off % 7 == 0 {
                    continue;
                }
                q.push_back(cached_for(&boot, &tok, slot, off * 2, 2));
            }
            // Test out-of-range cached entries too.
            q.push_back(cached_for(&boot, &tok, slot_lo - 3, 900_000, 2));
            q.push_back(cached_for(&boot, &tok, slot_hi + 5, 900_004, 2));
            q
        };
        let mut base_reserved = std::collections::BTreeSet::new();
        for off in 0..span {
            let slot = slot_lo + off;
            if !holes.contains(&slot) && off % 7 == 0 {
                base_reserved.insert(slot);
            }
        }
        base_reserved.insert(slot_lo - 1);
        base_reserved.insert(slot_hi + 2);

        let starts = [
            slot_lo - 5,
            slot_lo,
            slot_lo + 1,
            slot_lo + (span / 2),
            slot_lo + (span - 1).min(64),
            slot_hi,
            slot_hi + 9,
        ];
        for &start in &starts {
            for &mod_reject in &[0i64, 2, 3] {
                let mut c_opt = make_cached();
                let mut c_ref = make_cached();
                let mut r_opt = base_reserved.clone();
                let mut r_ref = base_reserved.clone();
                let mut n_opt = start;
                let mut n_ref = start;
                let mut rel_opt = Vec::new();
                let mut rel_ref = Vec::new();
                let mut pv_opt = Vec::new();
                let mut pv_ref = Vec::new();
                let mut probes_opt = Vec::new();
                let mut probes_ref = Vec::new();

                let got_opt = allocate_snapshot_slot_where_releasing(
                    slot_lo,
                    slot_hi,
                    &mut n_opt,
                    &mut c_opt,
                    &mut r_opt,
                    |s| {
                        probes_opt.push(s);
                        mod_reject == 0 || (s - slot_lo) % mod_reject != 0
                    },
                    &mut rel_opt,
                    &mut pv_opt,
                );
                let got_ref = legacy_allocate_slot(
                    slot_lo,
                    slot_hi,
                    &mut n_ref,
                    &mut c_ref,
                    &mut r_ref,
                    |s| {
                        probes_ref.push(s);
                        mod_reject == 0 || (s - slot_lo) % mod_reject != 0
                    },
                    &mut rel_ref,
                    &mut pv_ref,
                );
                assert_eq!(
                    got_opt, got_ref,
                    "span={span} start={start} mod={mod_reject}"
                );
                assert_eq!(n_opt, n_ref, "next_slot span={span} start={start}");
                assert_eq!(r_opt, r_ref, "reserved span={span} start={start}");
                assert_eq!(
                    probes_opt, probes_ref,
                    "usable probe order span={span} start={start} mod={mod_reject}"
                );
            }
        }
    }

    // 2. `leaf_row_victim` tiered bitset parity across <=1024, <=4096, <=8192, and inverted range.
    assert_eq!(
        leaf_row_victim(
            &std::collections::VecDeque::new(),
            10,
            5,
            &std::collections::BTreeSet::new(),
            &mut |_| true,
            false
        ),
        None
    );
    for &span in &[32i64, 1024, 1500, 4160] {
        let slot_lo = 100i64;
        let slot_hi = slot_lo + span - 1;
        let mut ring = std::collections::VecDeque::new();
        let mut reserved = std::collections::BTreeSet::new();
        for i in 0..120i64 {
            let slot = slot_lo + ((i * 31) % span);
            let mut e = cached_for(&boot, &tok, slot, i * 4, 2);
            e.last_used = (i % 19) as u64;
            e.seq = i as u64;
            e.in_use = i % 11 == 0;
            e.shared_readers = if i % 13 == 0 { 1 } else { 0 };
            e.row_reuse_inflight = i % 17 == 0;
            if i % 3 == 0 {
                e.link = Some(ChainLink {
                    parent: if i > 0 {
                        Some(slot_lo + (((i - 1) * 31) % span))
                    } else {
                        None
                    },
                    reply: i % 6 == 0,
                    stored_alloc: 0,
                    stored_turns: 1,
                    had_child: false,
                    shared_or_forked: false,
                    reused: false,
                });
            }
            if i % 5 == 0 {
                reserved.insert(slot);
            }
            ring.push_back(e);
        }
        // Make VecDeque wrapped to exercise [s0, s1] chain.
        for _ in 0..17 {
            if let Some(front) = ring.pop_front() {
                ring.push_back(front);
            }
        }
        for &reply_only in &[false, true] {
            let mut p_opt = Vec::new();
            let mut p_ref = Vec::new();
            let got_opt = leaf_row_victim(
                &ring,
                slot_lo,
                slot_hi,
                &reserved,
                &mut |s| {
                    p_opt.push(s);
                    s % 4 != 0
                },
                reply_only,
            );
            let got_ref = legacy_leaf_row_victim(
                &ring,
                slot_lo,
                slot_hi,
                &reserved,
                &mut |s| {
                    p_ref.push(s);
                    s % 4 != 0
                },
                reply_only,
            );
            assert_eq!(
                got_opt, got_ref,
                "leaf_row_victim span={span} reply={reply_only}"
            );
            assert_eq!(p_opt, p_ref, "leaf_row_victim probe order span={span}");
        }
    }

    // 3. `SnapshotRing::is_full` pigeonhole boundary (single cached entry blocking 2 rows!)
    //    and tiered stack sizes (<=1024, <=4096, >4096).
    for &span in &[2usize, 64, 65, 1024, 1025, 4096, 4097] {
        let slot_lo = 10i64;
        let slot_hi = slot_lo + span as i64 - 1;
        // Fill half via `in_use` + `parent_slot` (so cached.len() == span/2 blocks all `span` rows!).
        let mut cached = std::collections::VecDeque::new();
        let mut reserved = std::collections::BTreeSet::new();
        let pairs_cnt = span / 2;
        for k in 0..pairs_cnt {
            let parent = slot_lo + (2 * k) as i64;
            let child = parent + 1;
            let mut e = cached_for(&boot, &tok, child, k as i64 * 2, 1);
            e.in_use = true;
            e.link = Some(ChainLink {
                parent: Some(parent),
                reply: false,
                stored_alloc: 0,
                stored_turns: 1,
                had_child: false,
                shared_or_forked: false,
                reused: false,
            });
            cached.push_back(e);
        }
        if span % 2 == 1 {
            reserved.insert(slot_hi);
        }
        let mut next_slot = slot_lo;
        let mut released = Vec::new();
        let mut park_victims = Vec::new();
        let ring = SnapshotRing {
            slot_lo,
            slot_hi,
            snapshot_row_lo: slot_lo,
            page_tokens: 16,
            max_batch: 4,
            snapshot_pages: &[],
            next_slot: &mut next_slot,
            cached: &mut cached,
            reserved_snapshots: &mut reserved,
            released: &mut released,
            park_victims: &mut park_victims,
        };
        assert!(
            ring.is_full(None),
            "span={span} must be full via 2-per-entry blocking"
        );
        // Unpin one row -> must immediately report not full.
        ring.cached.front_mut().unwrap().in_use = false;
        assert!(
            !ring.is_full(None),
            "span={span} with 1 unpinned row must not be full"
        );
    }

    // 4. `scratch_snapshot_row_for_lane` parity against O(B^2) oracle across <=1024 and >1024.
    fn oracle_scratch_row(lives: &[Live], index: usize, batch_cap: usize) -> i64 {
        let lane = if lives[index].slot > 0 {
            lives[index].slot as usize
        } else {
            index
        };
        let preferred = scratch_snapshot_row(batch_cap, lane);
        let used = |row: i64| {
            lives
                .iter()
                .enumerate()
                .any(|(at, l)| at != index && l.resume.snapshot_slot == row)
        };
        if !used(preferred) {
            return preferred;
        }
        for l in 0..batch_cap.max(1) {
            let cand = scratch_snapshot_row(batch_cap, l);
            if !used(cand) {
                return cand;
            }
        }
        preferred
    }
    for &(batch_cap, n_lanes) in &[(4usize, 4usize), (65, 70), (256, 130), (1030, 68)] {
        let mut live_pairs: Vec<(Live, std::net::TcpStream)> = (0..n_lanes)
            .map(|i| {
                let (conn, peer) = pair();
                let mut l = test_live(conn);
                l.slot = if i == 0 { 0 } else { (i % batch_cap) as i64 };
                l.resume.snapshot_slot = scratch_snapshot_row(batch_cap, i % batch_cap);
                (l, peer)
            })
            .collect();
        let mut lives: Vec<Live> = live_pairs
            .iter_mut()
            .map(|(l, _)| {
                let (c2, _p2) = pair();
                let mut copy = test_live(c2);
                copy.slot = l.slot;
                copy.resume.snapshot_slot = l.resume.snapshot_slot;
                copy
            })
            .collect();
        for idx in [0usize, 1, n_lanes / 2, n_lanes - 1] {
            assert_eq!(
                scratch_snapshot_row_for_lane(&lives, idx, batch_cap),
                oracle_scratch_row(&lives, idx, batch_cap),
                "scratch_snapshot_row_for_lane cap={batch_cap} idx={idx}"
            );
        }
        // Saturate every scratch row for batch_cap=4 to test fallback-to-preferred.
        if batch_cap == 4 {
            for (i, l) in lives.iter_mut().enumerate() {
                l.resume.snapshot_slot = scratch_snapshot_row(batch_cap, i);
            }
            lives[0].slot = 0;
            lives[0].resume.snapshot_slot = scratch_snapshot_row(batch_cap, 2);
            lives[2].resume.snapshot_slot = scratch_snapshot_row(batch_cap, 0);
            assert_eq!(
                scratch_snapshot_row_for_lane(&lives, 0, batch_cap),
                oracle_scratch_row(&lives, 0, batch_cap),
                "saturated scratch_snapshot_row_for_lane"
            );
        }
    }

    // 5. `lease_admission_with` parity with 0, 1, 8, and 12 (> inline 8) conflicting snapshots.
    for &n_conflicts in &[0usize, 1, 8, 12] {
        let n_lanes = n_conflicts + 2;
        let aliases: Vec<std::ops::Range<u32>> = (0..n_lanes as u32)
            .map(|i| {
                if (i as usize) < n_conflicts {
                    500..504
                } else {
                    (800 + i * 4)..(804 + i * 4)
                }
            })
            .collect();
        let make_lives = || -> Vec<(Live, std::net::TcpStream)> {
            (0..n_lanes)
                .map(|i| {
                    let (c, p) = pair();
                    let mut l = test_live(c);
                    l.slot = i as i64;
                    l.resume.page_base = (i as i64) * 10;
                    l.pages = vec![(i * 10) as i32; 4];
                    l.resume.snapshot_slot = 100 + i as i64;
                    (l, p)
                })
                .collect()
        };
        let mut lp_opt = make_lives();
        let mut lives_opt: Vec<Live> = lp_opt.drain(..).map(|(l, _)| l).collect();
        let mut cached_opt = std::collections::VecDeque::new();
        cached_opt.push_back(cached_for(&boot, &tok, 100, 0, 4));
        let mut reserved_opt: std::collections::BTreeSet<i64> =
            (100..100 + n_lanes as i64).collect();
        let mut released_opt = Vec::new();
        let mut resume_opt = crate::contract_stage::Resume {
            prefix_slot: 0,
            prefix_len: 0,
            page_base: 500,
            snapshot_slot: 100 + n_lanes as i64,
            generation: 1,
        };
        let ids = vec![1u32; 32];
        let inv = lease_admission_with(
            LeaseState {
                page_tokens: 16,
                snapshot_row_lo: 100,
                snapshot_pages: &aliases,
                scratch_width: Some(32),
                cached: &mut cached_opt,
                reserved_snapshots: &mut reserved_opt,
                released: &mut released_opt,
            },
            &mut lives_opt,
            &ids,
            16,
            &mut resume_opt,
            Some(2000),
        )
        .expect("lease_admission_with");
        assert_eq!(inv, 0);
        // Every conflicting lane must have been moved onto a unique scratch row >= 33 and unreserved.
        let mut seen_scratch = std::collections::BTreeSet::new();
        for (i, lane) in lives_opt.iter().enumerate().take(n_conflicts) {
            let s = lane.resume.snapshot_slot;
            assert!(s >= 33, "conflict lane {i} must move to scratch, got {s}");
            assert!(seen_scratch.insert(s), "duplicate scratch slot {s}");
            assert!(!reserved_opt.contains(&(100 + i as i64)));
        }
        for (i, lane) in lives_opt.iter().enumerate().skip(n_conflicts) {
            assert_eq!(lane.resume.snapshot_slot, 100 + i as i64);
        }
    }

    // 6. `ResidentOwnedPages::insert_entry` word-boundary alias fills (len 1..=65, cross-word)
    //    and pooled batching vs naive reference set.
    let mut rop = ResidentOwnedPages::build(&std::collections::VecDeque::new());
    let mut ref_set = std::collections::HashSet::<i32>::new();
    let alias_cases = [
        0u32..1,
        0..64,
        1..65,
        62..66,
        63..127,
        128..193, // len == 65 -> aliases vec path
        511..575, // len == 64 crossing word 7 -> 8
    ];
    for (idx, alias) in alias_cases.iter().enumerate() {
        let mut e = cached_for(&boot, &tok, idx as i64 + 1, 0, 0);
        e.snapshot_pages = alias.clone();
        e.pages = vec![
            (idx as i32) * 100 + 3,
            (idx as i32) * 100 + 63,
            (idx as i32) * 100 + 64,
            -5 - idx as i32,
        ];
        e.stored_pages = e.pages.len();
        for p in alias.clone() {
            ref_set.insert(p as i32);
        }
        for &p in &e.pages {
            ref_set.insert(p);
        }
        rop.insert_entry(&e);
    }
    for probe in -20i32..750 {
        assert_eq!(
            rop.contains(probe),
            ref_set.contains(&probe),
            "ResidentOwnedPages::insert_entry mismatch at probe={probe}"
        );
    }
    // Also verify `ResidentPages::rebuild_from` across shrink + grow + sparse cycles.
    let mut rp_reused = ResidentPages::build(&std::collections::VecDeque::new());
    for high in [None, Some(500i32), Some(200_000_000i32), Some(32i32)] {
        let q = fixture(high);
        rp_reused.rebuild_from(&q);
        let rp_fresh = ResidentPages::build(&q);
        for alias in aliases() {
            assert_eq!(
                rp_reused.overlaps_alias(&alias),
                rp_fresh.overlaps_alias(&alias),
                "rebuild_from mismatch high={high:?} alias={alias:?}"
            );
        }
    }

    // 7. `clear_lease_pages` across inline stack fast path (len=1, 64) and TLS scratch
    //    path (len=65, 160) under both ReuseAsync and Strict, plus sequential release.
    struct RecordingClear {
        async_mode: bool,
        ranges: std::cell::RefCell<Vec<(u64, usize)>>,
        fences: std::cell::Cell<usize>,
    }
    impl crate::session::KvClearDevice for RecordingClear {
        fn clear_bytes(&self, va: u64, len: usize) -> Result<()> {
            self.ranges.borrow_mut().push((va, len));
            Ok(())
        }
        fn fence_stream(&self, _stream: u64) -> Result<()> {
            self.fences.set(self.fences.get() + 1);
            Ok(())
        }
        fn supports_async_clear(&self) -> bool {
            self.async_mode
        }
        fn clear_bytes_on(&self, _stream: u64, va: u64, len: usize) -> Result<()> {
            self.ranges.borrow_mut().push((va, len));
            Ok(())
        }
    }
    for &hygiene in &[KvHygiene::ReuseAsync, KvHygiene::Strict] {
        for &count in &[1usize, 64, 65, 160] {
            let pool = ember_core::PagePool::with_hygiene(256, hygiene);
            let dev = std::rc::Rc::new(RecordingClear {
                async_mode: true,
                ranges: std::cell::RefCell::new(Vec::new()),
                fences: std::cell::Cell::new(0),
            });
            let mut serving = crate::serve::tests::replay_serving(false, &[], false);
            serving.stream = 7;
            serving.hygiene = hygiene;
            serving.kv_planes = vec![crate::session::KvPlane {
                va: 0x10_0000,
                page_bytes: 16,
                pages: 256,
                ..Default::default()
            }];
            serving.kv_pool = Some(pool.clone());
            serving.clear_probe = Some(dev.clone());

            // Lease & release to mark `count` pages dirty.
            let initial = pool.lease(count).expect("initial lease");
            drop(initial);
            let mut reused = pool.lease(count).expect("reused lease");
            assert_eq!(reused.clear_list().len(), count);
            serving.clear_lease_pages(&mut reused);
            assert!(
                reused.clear_list().is_empty(),
                "clear_list must be marked cleared"
            );
            assert_eq!(serving.pages_cleared_on_reuse, count as u64);
            let cleared_bytes: usize = dev.ranges.borrow().iter().map(|&(_, len)| len).sum();
            assert_eq!(cleared_bytes, count * 16);
            assert_eq!(dev.fences.get(), usize::from(hygiene == KvHygiene::Strict));
        }
    }
}

#[test]
#[ignore = "timed release microbenchmark: run with --release --ignored --nocapture"]
fn bench_pages_zero_alloc_admission_ab() {
    use std::hint::black_box;
    use std::time::Instant;

    use crate::serve::cache::ChainLink;
    use crate::serve::tests::{pair, test_live};

    let boot = test_boot(0x92, 16);
    let tok = [5u32; 32];

    // 1. `allocate_snapshot_slot_where_releasing` on C256 (span=1024) & C1024 (span=4096)
    //    comparing upstream Vec<bool>+BTreeSet scan vs packed u64 bitset + tzcnt.
    fn legacy_alloc_vec_bool(
        slot_lo: i64,
        slot_hi: i64,
        next_slot: &mut i64,
        cached: &std::collections::VecDeque<CachedPrefix>,
        reserved: &mut std::collections::BTreeSet<i64>,
    ) -> Option<i64> {
        let span = slot_hi - slot_lo + 1;
        let mut bits = vec![false; span as usize];
        let (s0, s1) = cached.as_slices();
        for slice in [s0, s1] {
            for entry in slice {
                if entry.slot >= slot_lo && entry.slot <= slot_hi {
                    bits[(entry.slot - slot_lo) as usize] = true;
                }
            }
        }
        let mut slot = (*next_slot).clamp(slot_lo, slot_hi);
        for _ in 0..span {
            if !bits[(slot - slot_lo) as usize] && !reserved.contains(&slot) {
                *next_slot = if slot >= slot_hi { slot_lo } else { slot + 1 };
                reserved.insert(slot);
                return Some(slot);
            }
            slot = if slot >= slot_hi { slot_lo } else { slot + 1 };
        }
        None
    }

    for &(label, span, iters) in &[
        ("c256_span1024", 1024i64, 8000usize),
        ("c1024_span4096", 4096i64, 3000usize),
    ] {
        let slot_lo = 10i64;
        let slot_hi = slot_lo + span - 1;
        let hole = slot_hi - 5;
        let mut cached = std::collections::VecDeque::new();
        let mut reserved = std::collections::BTreeSet::new();
        for off in 0..span {
            let s = slot_lo + off;
            if s == hole {
                continue;
            }
            if off % 3 == 0 {
                reserved.insert(s);
            } else {
                cached.push_back(cached_for(&boot, &tok, s, off * 2, 2));
            }
        }
        let mut released = Vec::new();
        let mut park_victims = Vec::new();
        let mut lt = [0.0f64; 5];
        let mut ot = [0.0f64; 5];
        for r in 0..5 {
            let t0 = Instant::now();
            let mut s0 = 0i64;
            for _ in 0..iters {
                let mut next = slot_lo;
                let got =
                    legacy_alloc_vec_bool(slot_lo, slot_hi, &mut next, &cached, &mut reserved)
                        .unwrap();
                reserved.remove(&got);
                s0 = s0.wrapping_add(got);
            }
            lt[r] = t0.elapsed().as_nanos() as f64 / iters as f64;

            let t1 = Instant::now();
            let mut s1 = 0i64;
            for _ in 0..iters {
                let mut next = slot_lo;
                let got = allocate_snapshot_slot_where_releasing(
                    slot_lo,
                    slot_hi,
                    &mut next,
                    &mut cached,
                    &mut reserved,
                    |_| true,
                    &mut released,
                    &mut park_victims,
                )
                .unwrap();
                reserved.remove(&got);
                s1 = s1.wrapping_add(got);
            }
            ot[r] = t1.elapsed().as_nanos() as f64 / iters as f64;
            assert_eq!(s0, s1);
        }
        lt.sort_by(|a, b| a.total_cmp(b));
        ot.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH_ALLOC_SLOT_{label}: legacy_med={:.0}ns opt_med={:.0}ns speedup={:.2}x",
            lt[2],
            ot[2],
            lt[2] / ot[2].max(1e-6)
        );
    }

    // 2. `leaf_row_victim` on full C256 (span=1024) & C1024 (span=4096) rings
    //    comparing SlotPresence::from_parents + BTreeSet::contains vs tight bitset.
    fn legacy_leaf_slot_presence(
        cached: &std::collections::VecDeque<CachedPrefix>,
        slot_lo: i64,
        slot_hi: i64,
        reserved: &std::collections::BTreeSet<i64>,
    ) -> Option<usize> {
        let children = crate::serve::cache::SlotPresence::from_parents(cached);
        let mut best: Option<((bool, u64, u64, i64), usize)> = None;
        for (index, entry) in cached.iter().enumerate() {
            if entry.in_use
                || entry.shared_readers > 0
                || entry.row_reuse_inflight
                || entry.slot < slot_lo
                || entry.slot > slot_hi
            {
                continue;
            }
            let key = (!entry.is_reply(), entry.last_used, entry.seq, entry.slot);
            if best.is_some_and(|(best_key, _)| key >= best_key) {
                continue;
            }
            if !reserved.contains(&entry.slot) && !children.contains(entry.slot) {
                best = Some((key, index));
            }
        }
        best.map(|(_, index)| index)
    }

    for &(label, span, iters) in &[
        ("c256_span1024", 1024i64, 5000usize),
        ("c1024_span4096", 4096i64, 1500usize),
    ] {
        let slot_lo = 10i64;
        let slot_hi = slot_lo + span - 1;
        let mut cached = std::collections::VecDeque::with_capacity(span as usize);
        let mut reserved = std::collections::BTreeSet::new();
        for off in 0..span {
            let s = slot_lo + off;
            let mut e = cached_for(&boot, &tok, s, off * 2, 2);
            e.last_used = (span - off) as u64; // decreasing so every unblocked leaf beats previous best
            e.seq = off as u64;
            if off % 2 == 1 {
                e.link = Some(ChainLink {
                    parent: Some(s - 1),
                    reply: false,
                    stored_alloc: 0,
                    stored_turns: 1,
                    had_child: false,
                    shared_or_forked: false,
                    reused: false,
                });
            }
            if off % 4 == 3 {
                reserved.insert(s);
            }
            cached.push_back(e);
        }
        let mut lt = [0.0f64; 5];
        let mut ot = [0.0f64; 5];
        for r in 0..5 {
            let t0 = Instant::now();
            let mut s0 = 0usize;
            for _ in 0..iters {
                s0 += legacy_leaf_slot_presence(black_box(&cached), slot_lo, slot_hi, &reserved)
                    .unwrap_or(0);
            }
            lt[r] = t0.elapsed().as_nanos() as f64 / iters as f64;

            let t1 = Instant::now();
            let mut s1 = 0usize;
            for _ in 0..iters {
                s1 += leaf_row_victim(
                    black_box(&cached),
                    slot_lo,
                    slot_hi,
                    &reserved,
                    &mut |_| true,
                    false,
                )
                .unwrap_or(0);
            }
            ot[r] = t1.elapsed().as_nanos() as f64 / iters as f64;
            assert_eq!(s0, s1);
        }
        lt.sort_by(|a, b| a.total_cmp(b));
        ot.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH_LEAF_VICTIM_{label}: legacy_med={:.0}ns opt_med={:.0}ns speedup={:.2}x",
            lt[2],
            ot[2],
            lt[2] / ot[2].max(1e-6)
        );
    }

    // 3. `SnapshotRing::alloc_for` (C256: 64 lives, 512 cached pooled prefixes, non-empty aliases)
    let mut ring_cached = std::collections::VecDeque::with_capacity(512);
    for i in 0..512i64 {
        let mut e = cached_for(&boot, &tok, 10 + i, 0, 0);
        e.pages = (0..16).map(|p| (i * 16 + p) as i32).collect();
        e.stored_pages = 16;
        ring_cached.push_back(e);
    }
    let aliases: Vec<std::ops::Range<u32>> = (0..1024u32)
        .map(|i| (50_000 + i * 2)..(50_000 + i * 2 + 2))
        .collect();
    let mut live_pairs: Vec<(Live, std::net::TcpStream)> = (0..64)
        .map(|i| {
            let (c, p) = pair();
            let mut l = test_live(c);
            l.slot = i as i64;
            l.resume.page_base = (i as i64) * 32;
            l.pages = vec![0; 16];
            l.resume.snapshot_slot = 10 + i as i64;
            (l, p)
        })
        .collect();
    let lives: Vec<Live> = live_pairs.drain(..).map(|(l, _)| l).collect();
    let mut reserved = std::collections::BTreeSet::new();
    let mut next_slot;
    let mut released = Vec::new();
    let mut park_victims = Vec::new();
    let ids = vec![1u32; 64];
    let alloc_iters = 1500usize;
    let mut lt = [0.0f64; 5];
    let mut ot = [0.0f64; 5];
    for r in 0..5 {
        let t0 = Instant::now();
        let mut s0 = 0i64;
        for _ in 0..alloc_iters {
            let wins = live_windows_for(16, black_box(&lives));
            let live_spans = coalesce_page_windows(
                wins.iter()
                    .map(|&(b, p, _)| (b, p))
                    .chain(std::iter::once((20_000, 8))),
            );
            let mut ok = true;
            for &(_, _, es) in &wins {
                if let Some(a) = snapshot_alias_at(10, &aliases, es) {
                    if spans_overlap_alias(&live_spans, &a) {
                        ok = false;
                        break;
                    }
                }
            }
            let got = if ok {
                let occ = ResidentPages::build(&ring_cached);
                let mut ns = 10i64;
                let g =
                    legacy_alloc_vec_bool(10, 1033, &mut ns, &ring_cached, &mut reserved).unwrap();
                let a = snapshot_alias_at(10, &aliases, g).unwrap();
                assert!(!occ.overlaps_alias(&a) && !spans_overlap_alias(&live_spans, &a));
                reserved.remove(&g);
                g
            } else {
                0
            };
            s0 = s0.wrapping_add(got);
        }
        lt[r] = t0.elapsed().as_nanos() as f64 / alloc_iters as f64;

        let t1 = Instant::now();
        let mut s1 = 0i64;
        for _ in 0..alloc_iters {
            next_slot = 10;
            let mut ring = SnapshotRing {
                slot_lo: 10,
                slot_hi: 1033,
                snapshot_row_lo: 10,
                page_tokens: 16,
                max_batch: 64,
                snapshot_pages: &aliases,
                next_slot: &mut next_slot,
                cached: &mut ring_cached,
                reserved_snapshots: &mut reserved,
                released: &mut released,
                park_victims: &mut park_victims,
            };
            let (got, _) = ring.alloc_for(black_box(&lives), &ids, 64, 20_000, None);
            let g = got.unwrap();
            reserved.remove(&g);
            s1 = s1.wrapping_add(g);
        }
        ot[r] = t1.elapsed().as_nanos() as f64 / alloc_iters as f64;
        assert_eq!(s0, s1);
    }
    lt.sort_by(|a, b| a.total_cmp(b));
    ot.sort_by(|a, b| a.total_cmp(b));
    println!(
        "BENCH_RING_ALLOC_FOR c256_r512: legacy_med={:.0}ns opt_med={:.0}ns speedup={:.2}x",
        lt[2],
        ot[2],
        lt[2] / ot[2].max(1e-6)
    );

    // 4. `scratch_snapshot_row_for_lane` (batch_cap=256, collision fallback)
    let mut sp_pairs: Vec<(Live, std::net::TcpStream)> = (0..256)
        .map(|i| {
            let (c, p) = pair();
            let mut l = test_live(c);
            l.slot = i as i64;
            l.resume.snapshot_slot = if i == 255 {
                scratch_snapshot_row(256, 0)
            } else {
                scratch_snapshot_row(256, i)
            };
            (l, p)
        })
        .collect();
    let mut sp_lives: Vec<Live> = sp_pairs.drain(..).map(|(l, _)| l).collect();
    sp_lives[0].slot = 0;
    sp_lives[0].resume.snapshot_slot = scratch_snapshot_row(256, 0);
    let sp_iters = 10_000usize;
    for r in 0..5 {
        let t0 = Instant::now();
        let mut s0 = 0i64;
        for _ in 0..sp_iters {
            let lives_ref = black_box(&sp_lives);
            let preferred = scratch_snapshot_row(256, 0);
            let used = |row: i64| {
                lives_ref
                    .iter()
                    .enumerate()
                    .any(|(at, l)| at != 0 && l.resume.snapshot_slot == row)
            };
            let mut got = preferred;
            if used(preferred) {
                for l in 0..256 {
                    let c = scratch_snapshot_row(256, l);
                    if !used(c) {
                        got = c;
                        break;
                    }
                }
            }
            s0 = s0.wrapping_add(got);
        }
        lt[r] = t0.elapsed().as_nanos() as f64 / sp_iters as f64;

        let t1 = Instant::now();
        let mut s1 = 0i64;
        for _ in 0..sp_iters {
            s1 = s1.wrapping_add(scratch_snapshot_row_for_lane(black_box(&sp_lives), 0, 256));
        }
        ot[r] = t1.elapsed().as_nanos() as f64 / sp_iters as f64;
        assert_eq!(s0, s1);
    }
    lt.sort_by(|a, b| a.total_cmp(b));
    ot.sort_by(|a, b| a.total_cmp(b));
    println!(
        "BENCH_SCRATCH_ROW_COLLISION b256: legacy_med={:.0}ns opt_med={:.0}ns speedup={:.2}x",
        lt[2],
        ot[2],
        lt[2] / ot[2].max(1e-6)
    );

    // 5. `ResidentOwnedPages::insert_entry` + flat `append_released_entry_pages_into` (K=64 entries)
    let evicted: Vec<CachedPrefix> = (0..64i64)
        .map(|i| {
            let mut e = cached_for(&boot, &tok, 1000 + i, 0, 0);
            e.pages = (0..32).map(|p| (30_000 + i * 32 + p) as i32).collect();
            e.stored_pages = 32;
            e.snapshot_pages = ((80_000 + i * 16) as u32)..((80_000 + i * 16 + 16) as u32);
            e
        })
        .collect();
    let seq_iters = 500usize;
    for r in 0..5 {
        let t0 = Instant::now();
        let mut s0 = 0usize;
        for _ in 0..seq_iters {
            let mut rop = ResidentOwnedPages::build_with_extra_capacity(&ring_cached, &evicted);
            let mut per_entry: Vec<(Vec<i32>, Vec<i32>)> =
                vec![(Vec::new(), Vec::new()); evicted.len()];
            for (idx, e) in evicted.iter().enumerate().rev() {
                per_entry[idx] = released_entry_pages_with(e, &rop);
                for p in e.snapshot_pages.clone() {
                    rop.insert_u32(p);
                }
                for &p in &e.pages {
                    if let Ok(u) = u32::try_from(p) {
                        rop.insert_u32(u);
                    }
                }
            }
            s0 += per_entry
                .iter()
                .map(|(p, a)| p.len() + a.len())
                .sum::<usize>();
        }
        lt[r] = t0.elapsed().as_nanos() as f64 / seq_iters as f64;

        let t1 = Instant::now();
        let mut s1 = 0usize;
        for _ in 0..seq_iters {
            let mut rop = ResidentOwnedPages::build_with_extra_capacity(&ring_cached, &evicted);
            let mut rev_ids: Vec<i32> = Vec::new();
            let mut ranges = vec![(0usize, 0usize, 0usize); evicted.len()];
            for (idx, e) in evicted.iter().enumerate().rev() {
                let start = rev_ids.len();
                let (pl, al, _) = append_released_entry_pages_into(e, &rop, &mut rev_ids);
                ranges[idx] = (start, pl, al);
                rop.insert_entry(e);
            }
            s1 += rev_ids.len();
        }
        ot[r] = t1.elapsed().as_nanos() as f64 / seq_iters as f64;
        assert_eq!(s0, s1);
    }
    lt.sort_by(|a, b| a.total_cmp(b));
    ot.sort_by(|a, b| a.total_cmp(b));
    println!(
        "BENCH_SEQ_RELEASE_FLAT k64: legacy_med={:.1}us opt_med={:.1}us speedup={:.2}x",
        lt[2] / 1e3,
        ot[2] / 1e3,
        lt[2] / ot[2].max(1e-6)
    );

    // 6. `SnapshotRing::is_full` on C256 (span=1024): partial (pigeonhole) & near-full (128B stack vs 4KiB)
    fn legacy_is_full(
        slot_lo: i64,
        slot_hi: i64,
        cached: &std::collections::VecDeque<CachedPrefix>,
        reserved: &std::collections::BTreeSet<i64>,
    ) -> bool {
        let span = (slot_hi - slot_lo + 1) as usize;
        let mut blocked = [0u64; crate::serve::cache::DENSE_WORDS];
        for &slot in reserved.range(slot_lo..=slot_hi) {
            let off = (slot - slot_lo) as usize;
            blocked[off >> 6] |= 1u64 << (off & 63);
        }
        let (s0, s1) = cached.as_slices();
        for entry in s0.iter().chain(s1.iter()) {
            if entry.in_use && entry.slot >= slot_lo && entry.slot <= slot_hi {
                let off = (entry.slot - slot_lo) as usize;
                blocked[off >> 6] |= 1u64 << (off & 63);
            }
            if let Some(parent) = entry.parent_slot() {
                if parent >= slot_lo && parent <= slot_hi {
                    let off = (parent - slot_lo) as usize;
                    blocked[off >> 6] |= 1u64 << (off & 63);
                }
            }
        }
        let full_words = span >> 6;
        if blocked[..full_words].iter().any(|&w| w != u64::MAX) {
            return false;
        }
        let rem = span & 63;
        rem == 0 || (blocked[full_words] & ((1u64 << rem) - 1)) == ((1u64 << rem) - 1)
    }

    for &(label, n_res, is_full_iters) in &[
        ("partial_256_of_1024", 256i64, 30_000usize),
        ("full_1024_of_1024", 1024i64, 15_000usize),
    ] {
        let slot_lo = 10i64;
        let slot_hi = slot_lo + 1023;
        let mut empty_cached = std::collections::VecDeque::new();
        let mut res_set: std::collections::BTreeSet<i64> = (slot_lo..slot_lo + n_res).collect();
        let mut ns = slot_lo;
        let mut rel = Vec::new();
        let mut pv = Vec::new();
        for r in 0..5 {
            let t0 = Instant::now();
            let mut s0 = 0usize;
            for _ in 0..is_full_iters {
                s0 += usize::from(legacy_is_full(
                    slot_lo,
                    slot_hi,
                    black_box(&empty_cached),
                    black_box(&res_set),
                ));
            }
            lt[r] = t0.elapsed().as_nanos() as f64 / is_full_iters as f64;

            let t1 = Instant::now();
            let mut s1 = 0usize;
            for _ in 0..is_full_iters {
                let ring = SnapshotRing {
                    slot_lo,
                    slot_hi,
                    snapshot_row_lo: slot_lo,
                    page_tokens: 16,
                    max_batch: 64,
                    snapshot_pages: &[],
                    next_slot: &mut ns,
                    cached: &mut empty_cached,
                    reserved_snapshots: &mut res_set,
                    released: &mut rel,
                    park_victims: &mut pv,
                };
                s1 += usize::from(ring.is_full(None));
            }
            ot[r] = t1.elapsed().as_nanos() as f64 / is_full_iters as f64;
            assert_eq!(s0, s1);
        }
        lt.sort_by(|a, b| a.total_cmp(b));
        ot.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH_IS_FULL_{label}: legacy_med={:.0}ns opt_med={:.0}ns speedup={:.2}x",
            lt[2],
            ot[2],
            lt[2] / ot[2].max(1e-6)
        );
    }

    // 7. `lease_admission_with` (64 live lanes, 512 cached entries, restore & fresh admission)
    let mut la_pairs: Vec<(Live, std::net::TcpStream)> = (0..64)
        .map(|i| {
            let (c, p) = pair();
            let mut l = test_live(c);
            l.slot = i as i64;
            l.resume.page_base = (i as i64) * 32;
            l.pages = vec![0; 16];
            l.resume.snapshot_slot = 10 + i as i64;
            (l, p)
        })
        .collect();
    let mut la_lives: Vec<Live> = la_pairs.drain(..).map(|(l, _)| l).collect();
    let la_iters = 1_000usize;
    let la_ids = vec![1u32; 64];
    for &(la_label, prefix_len) in &[("restore_b64_r512", 64usize), ("fresh_b64_r512", 0usize)] {
        for r in 0..5 {
            let t0 = Instant::now();
            let mut s0 = 0usize;
            for _ in 0..la_iters {
                let mut res = crate::contract_stage::Resume {
                    prefix_slot: 10,
                    prefix_len,
                    page_base: 20_000,
                    snapshot_slot: 500,
                    generation: 1,
                };
                let pages = page_count_for(16, la_ids.len(), 64);
                let active = live_windows_for(16, black_box(&la_lives));
                if res.prefix_len == 0 {
                    let occ: Vec<(i64, usize)> = active.iter().map(|&(b, p, _)| (b, p)).collect();
                    res.page_base = free_page_base_avoiding(
                        &ring_cached,
                        &occ,
                        res.page_base,
                        pages,
                        Some(100_000),
                    )
                    .unwrap_or(res.page_base);
                }
                let conflicts =
                    conflicting_live_snapshots(&active, res.page_base, pages, 10, &aliases);
                assign_replacement_scratch_rows(&mut la_lives, conflicts, Some(64), &mut reserved)
                    .unwrap();
                let mut inv = lease_pages_releasing(
                    &mut ring_cached,
                    active.iter().map(|&(b, p, _)| (b, p)),
                    res.page_base,
                    pages,
                    res.prefix_len == 0,
                    &mut released,
                )
                .unwrap();
                if res.prefix_len > 0 {
                    let restored = res.prefix_len / 16;
                    inv += evict_restore_suffix_releasing(
                        &mut ring_cached,
                        res.page_base + restored as i64,
                        pages.saturating_sub(restored),
                        res.prefix_slot,
                        &mut released,
                    )
                    .unwrap();
                }
                if let Some(a) = snapshot_alias_at(10, &aliases, res.snapshot_slot) {
                    inv += evict_snapshot_write_releasing(
                        &mut ring_cached,
                        a.start as i64,
                        a.end.saturating_sub(a.start) as usize,
                        &mut released,
                    )
                    .unwrap();
                }
                s0 += inv + (res.page_base as usize);
            }
            lt[r] = t0.elapsed().as_nanos() as f64 / la_iters as f64;

            let t1 = Instant::now();
            let mut s1 = 0usize;
            for _ in 0..la_iters {
                let mut res = crate::contract_stage::Resume {
                    prefix_slot: 10,
                    prefix_len,
                    page_base: 20_000,
                    snapshot_slot: 500,
                    generation: 1,
                };
                let inv = lease_admission_with(
                    LeaseState {
                        page_tokens: 16,
                        snapshot_row_lo: 10,
                        snapshot_pages: &aliases,
                        scratch_width: Some(64),
                        cached: &mut ring_cached,
                        reserved_snapshots: &mut reserved,
                        released: &mut released,
                    },
                    &mut la_lives,
                    &la_ids,
                    64,
                    &mut res,
                    Some(100_000),
                )
                .unwrap();
                s1 += inv + (res.page_base as usize);
            }
            ot[r] = t1.elapsed().as_nanos() as f64 / la_iters as f64;
            assert_eq!(s0, s1);
        }
        lt.sort_by(|a, b| a.total_cmp(b));
        ot.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH_LEASE_ADMISSION_{la_label}: legacy_med={:.0}ns opt_med={:.0}ns speedup={:.2}x",
            lt[2],
            ot[2],
            lt[2] / ot[2].max(1e-6)
        );
    }
}

#[test]
fn snapshot_ring_pinned_slots_survive_ring_pressure_and_unpin_allows_reclaim() {
    let boot = test_boot(0x67, 16);
    let slot_lo = 10i64;
    let slot_hi = 11i64;
    let aliases: Vec<std::ops::Range<u32>> = vec![0..0, 0..0];
    let mut cached = std::collections::VecDeque::from([
        cached_for(&boot, &[1; 32], 10, 0, 1),
        cached_for(&boot, &[2; 32], 11, 0, 1),
    ]);
    let mut next_slot = slot_lo;
    let mut reserved = std::collections::BTreeSet::new();
    let mut released = Vec::new();
    let mut victims = Vec::new();
    let protected = [10i64].into_iter().collect();
    let mut ring = SnapshotRing {
        slot_lo,
        slot_hi,
        snapshot_row_lo: slot_lo,
        page_tokens: 16,
        max_batch: 1,
        snapshot_pages: &aliases,
        next_slot: &mut next_slot,
        cached: &mut cached,
        reserved_snapshots: &mut reserved,
        released: &mut released,
        park_victims: &mut victims,
    };

    // The older pinned anchor leaf (slot 10) is protected; the unpinned
    // sibling slot 11 is the only legal ring victim.
    let (slot, removed) = ring.alloc_for(&[], &[1; 32], 1, 0, Some(&protected));
    assert_eq!(slot, Some(11));
    assert_eq!(removed, 1);
    assert_eq!(
        ring.cached
            .iter()
            .map(|entry| entry.slot)
            .collect::<Vec<_>>(),
        vec![10]
    );

    // With only the pinned anchor remaining, ring pressure refuses to evict it.
    let (slot, removed) = ring.alloc_for(&[], &[1; 32], 1, 0, Some(&protected));
    assert_eq!(slot, None);
    assert_eq!(removed, 0);
    assert_eq!(ring.cached.len(), 1);
    assert_eq!(ring.cached[0].slot, 10);

    // Full, not an alias conflict: do not silently return a scratch row.
    assert_eq!(
        ring.fresh_slot(&[], 0, &[1; 32], 1, 0, Some(&protected)),
        (None, 0)
    );

    // Exercise the sparse fullness fallback with one unreserved row.
    ring.slot_hi = 70_000;
    ring.reserved_snapshots.extend(12..=ring.slot_hi);
    assert!(ring.is_full(Some(&protected)));
    assert!(!ring.is_full(None));
    ring.slot_hi = slot_hi;

    // Once the anchor pin is gone the same ring pass reclaims it normally.
    let (slot, removed) = ring.alloc_for(&[], &[1; 32], 1, 0, None);
    assert_eq!(slot, Some(10));
    assert_eq!(removed, 1);
    assert!(ring.cached.is_empty());
}

#[test]
fn pinned_anchor_protected_slots_includes_anchor_and_parent_lineage() {
    use crate::serve::continuations::PinBasis;
    use crate::serve::tests::replay_serving;
    use crate::session_cache::BlockChain;

    let boot = test_boot(0x68, 16);
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = 16;
    serving.prefix_boot = Some(boot.clone());
    let domain = [0x5Au8; 32];
    let tokens: Vec<u32> = (0..64).collect();
    let root_chain = std::sync::Arc::new(BlockChain::new(16, domain, &tokens[..32]));
    let child_chain = std::sync::Arc::new(BlockChain::new(16, domain, &tokens));
    let pin_key = (
        child_chain.domain(),
        *child_chain.hashes().last().expect("child chain tip"),
    );
    let mut root = cached_for(&boot, &tokens[..32], 10, 0, 2);
    root.chain = Some(std::sync::Arc::clone(&root_chain));
    let mut child = cached_for(&boot, &tokens, 11, 0, 2);
    child.chain = Some(std::sync::Arc::clone(&child_chain));
    child.link = Some(ChainLink {
        parent: Some(10),
        reply: false,
        stored_alloc: 2,
        stored_turns: 2,
        had_child: false,
        shared_or_forked: false,
        reused: false,
    });
    let sibling = cached_for(&boot, &[9; 32], 12, 0, 2);
    *serving.cached = std::collections::VecDeque::from([root, child, sibling]);

    assert_eq!(serving.pinned_anchor_protected_slots(), None);
    serving
        .continuations
        .create_or_append(
            &serde_json::json!({
                "name": "ring-pinned-anchor",
                "messages": [{"role": "user", "content": "pinned"}],
                "pinned": true,
            }),
            None,
            "",
            "",
            serving.cache_now_ms(),
            |_, _, _, _, _| PinBasis {
                token_count: tokens.len(),
                pin_keys: vec![pin_key],
            },
        )
        .expect("create pinned continuation");
    let protected = serving
        .pinned_anchor_protected_slots()
        .expect("pinned slots");
    assert!(
        protected.contains(&11),
        "pinned anchor tip must be protected"
    );
    assert!(
        protected.contains(&10),
        "pinned anchor parent/ancestor must be protected"
    );
    assert!(
        !protected.contains(&12),
        "unrelated sibling must stay reclaimable"
    );

    serving
        .continuations
        .delete("ring-pinned-anchor", "", serving.cache_now_ms())
        .expect("delete pinned continuation");
    assert_eq!(serving.pinned_anchor_protected_slots(), None);
}

#[test]
fn release_lane_pages_releases_sa_tail_slot_and_updates_host_ram_gauges() {
    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    serving.metrics.phase.arm_sa_tail();

    // Seed a large unshared prompt into slot 2 (generation 17) so both
    // `prefix_cache_bytes` and `slot_table_bytes` become non-zero (> 2 MiB).
    let base: Vec<u32> = (0..2_048u32).map(|i| i + 100).collect();
    serving.mtp_split_depth.sa_tail.sync_lane(0, 1, &base, &[]);
    let mut spike = base.clone();
    spike.extend((0..32_000u32).map(|i| (i.wrapping_mul(2654435761) >> 18) + 50_000));
    serving
        .mtp_split_depth
        .sa_tail
        .sync_lane(2, 17, &spike, &[]);
    serving.sync_sa_tail_memory_metrics();

    let snap_before = serving.metrics.phase.snapshot().sa_tail.expect("SA armed");
    assert!(snap_before.prefix_cache_bytes > 0);
    assert!(
        snap_before.slot_table_bytes
            > crate::dp_ep_spec_policy::hybrid::SLOT_SAM_MAX_RETAIN_BYTES as u64,
        "expected slot table bytes > 2 MiB before release, got {}",
        snap_before.slot_table_bytes
    );

    // Retiring the lane via `release_lane_pages` (even on dense/non-SA/cancel
    // exit where `sa_tail::observe_commit` never ran) releases slot 2, shrinks
    // its oversized SAM buffer, and refreshes the live `/metrics` gauge.
    let (conn, _client) = crate::serve::tests::deferred_pair();
    let mut lane = crate::serve::tests::test_live(conn);
    lane.slot = 2;
    lane.resume.generation = 17;
    serving.release_lane_pages(&mut lane);

    let snap_after = serving.metrics.phase.snapshot().sa_tail.expect("SA armed");
    assert_eq!(
        snap_after.prefix_cache_bytes,
        snap_before.prefix_cache_bytes
    );
    assert!(
        snap_after.slot_table_bytes < snap_before.slot_table_bytes / 2,
        "release_lane_pages must shrink oversized SA slot buffer (before={}, after={})",
        snap_before.slot_table_bytes,
        snap_after.slot_table_bytes
    );
}
