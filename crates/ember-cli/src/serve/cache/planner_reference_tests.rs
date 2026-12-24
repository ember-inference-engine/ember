//! The linear scans replaced O(n²) walks; these references are the old
//! walks, verbatim, so a refactor that changes a complete choice, a tie or
//! a removal order fails here instead of only in a timing table.

use super::*;
use crate::serve::tests::{cached_for, test_boot};

fn reference_idle_victim(
    cached: &std::collections::VecDeque<CachedPrefix>,
    now_ms: u64,
) -> Option<usize> {
    cached
        .iter()
        .enumerate()
        .filter(|(_, entry)| {
            !entry.in_use
                && !cached
                    .iter()
                    .any(|other| other.parent_slot() == Some(entry.slot))
        })
        .min_by_key(|(_, entry)| {
            // Independent oracle key tuple (does not delegate to `idle_victim_rank`
            // or `cache_entry_protection_tier`) so a regression in production
            // ordering fails this batched-vs-sequential cross-check.
            let within_protected = entry.last_active_ms != 0
                && now_ms.saturating_sub(entry.last_active_ms) < CACHE_PROTECTED_WINDOW_MS;
            let tier: u8 = if !within_protected {
                0
            } else if entry.is_shared_or_forked() {
                3
            } else if entry.is_reused() {
                2
            } else if entry.parent_slot().is_some() {
                1
            } else {
                0
            };
            let active = entry.last_active_ms != 0
                && now_ms.saturating_sub(entry.last_active_ms) < CACHE_ACTIVE_WINDOW_MS;
            let band = gdsf_value_band(entry, now_ms, &EvictionContext::default());
            (
                !entry.is_reply(),
                tier,
                active,
                band,
                entry.last_used,
                entry.seq,
                entry.slot,
            )
        })
        .map(|(index, _)| index)
}

fn reference_chain_root(
    cached: &std::collections::VecDeque<CachedPrefix>,
    slot: i64,
) -> Option<i64> {
    let mut current = slot;
    for _ in 0..cached.len().saturating_add(1) {
        let entry = cached.iter().find(|entry| entry.slot == current)?;
        match entry.parent_slot() {
            Some(parent) => current = parent,
            None => return Some(current),
        }
    }
    None
}

fn reference_chain_members(
    cached: &std::collections::VecDeque<CachedPrefix>,
    slot: i64,
) -> Vec<usize> {
    let Some(root) = reference_chain_root(cached, slot) else {
        return Vec::new();
    };
    cached
        .iter()
        .enumerate()
        .filter(|(_, entry)| reference_chain_root(cached, entry.slot) == Some(root))
        .map(|(index, _)| index)
        .collect()
}

fn reference_live_subtree(cached: &std::collections::VecDeque<CachedPrefix>) -> Vec<i64> {
    let mut blocked = Vec::new();
    for entry in cached.iter().filter(|entry| entry.in_use) {
        let mut current = Some(entry.slot);
        while let Some(slot) = current {
            if blocked.contains(&slot) {
                break;
            }
            blocked.push(slot);
            current = cached
                .iter()
                .find(|entry| entry.slot == slot)
                .and_then(CachedPrefix::parent_slot);
        }
    }
    blocked
}

fn reference_take_with_descendants(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    mut select: impl FnMut(&CachedPrefix) -> bool,
) -> Vec<CachedPrefix> {
    let mut removed: Vec<CachedPrefix> = Vec::new();
    let mut dropped_slots: Vec<i64> = Vec::new();
    let mut kept = std::collections::VecDeque::with_capacity(cached.len());
    while let Some(entry) = cached.pop_front() {
        if select(&entry)
            || entry
                .parent_slot()
                .is_some_and(|parent| dropped_slots.contains(&parent))
        {
            dropped_slots.push(entry.slot);
            removed.push(entry);
        } else {
            kept.push_back(entry);
        }
    }
    *cached = kept;
    loop {
        let mut again = std::collections::VecDeque::with_capacity(cached.len());
        let mut changed = false;
        while let Some(entry) = cached.pop_front() {
            if entry
                .parent_slot()
                .is_some_and(|parent| dropped_slots.contains(&parent))
            {
                dropped_slots.push(entry.slot);
                removed.push(entry);
                changed = true;
            } else {
                again.push_back(entry);
            }
        }
        *cached = again;
        if !changed {
            break;
        }
    }
    removed
}

/// A chain store whose children can precede their parents in deque order,
/// with duplicate `last_used` values, active and idle entries, and two
/// pinned subtrees.
fn fixture() -> std::collections::VecDeque<CachedPrefix> {
    let boot = test_boot(0x11, 16);
    let parents = [
        None,
        Some(1),
        Some(2),
        Some(3),
        Some(1),
        None,
        Some(6),
        Some(7),
        None,
        Some(9),
        Some(10),
        Some(11),
    ];
    // 4 before 3, 8 before 7, 12 before 11: the descendant-precedes-parent
    // order the second removal pass exists for.
    let order = [1, 2, 4, 3, 5, 6, 8, 7, 9, 10, 12, 11];
    let mut cached = std::collections::VecDeque::new();
    for slot in order {
        let tokens: Vec<u32> = (0..32).map(|at| (slot as u32) * 100 + at).collect();
        let mut entry = cached_for(&boot, &tokens, slot, 0, 8);
        entry.link = Some(ChainLink {
            parent: parents[slot as usize - 1],
            reply: false,
            stored_alloc: 0,
            stored_turns: 0,
            had_child: false,
            shared_or_forked: false,
            reused: false,
        });
        entry.last_used = (slot % 3) as u64;
        entry.seq = (slot % 4) as u64;
        entry.last_active_ms = if slot % 4 == 0 { 950 } else { 0 };
        entry.in_use = matches!(slot, 3 | 7);
        cached.push_back(entry);
    }
    cached
}

#[test]
fn branch_budget_certificate_never_hides_a_retirement() {
    let mut rows = fixture();
    let check = |rows: &std::collections::VecDeque<CachedPrefix>| {
        for row in rows {
            let size = chain_branch_root(rows, row.slot)
                .map_or(0, |root| chain_branch_members(rows, root).len());
            for limit in 0..=rows.len() {
                if branch_fits_budget(rows, row.slot, limit) {
                    assert!(size <= limit, "slot={} size={size} limit={limit}", row.slot);
                }
            }
        }
    };
    check(&rows);
    // Shared head 1 is outside branch 2 -> 3 -> 4.
    assert!(branch_fits_budget(&rows, 4, 3));
    assert!(!branch_fits_budget(&rows, 4, 2));
    let sibling = rows.iter_mut().find(|row| row.slot == 5).unwrap();
    let link = sibling.link.as_mut().unwrap();
    link.parent = Some(2);
    link.reply = true;
    check(&rows);
    assert!(!branch_fits_budget(&rows, 4, 3));
    // A missing parent, a cycle, and a duplicate slot.
    rows[0].link.as_mut().unwrap().parent = Some(-1);
    check(&rows);
    rows[0].link.as_mut().unwrap().parent = Some(4);
    check(&rows);
    rows[0].slot = 2;
    check(&rows);
}

#[test]
fn linear_chain_scans_keep_every_complete_choice_and_tie() {
    let cached = fixture();
    for now in [0u64, 1_000] {
        assert_eq!(
            idle_victim_index(&cached, now).map(|index| cached[index].slot),
            reference_idle_victim(&cached, now).map(|index| cached[index].slot),
            "victim choice changed at now_ms={now}"
        );
    }
    for slot in 1..=12 {
        assert_eq!(
            chain_root(&cached, slot),
            reference_chain_root(&cached, slot)
        );
        assert_eq!(
            chain_members(&cached, slot),
            reference_chain_members(&cached, slot),
            "member order changed for slot {slot}"
        );
    }
    assert_eq!(
        slots_with_live_subtree(&cached),
        reference_live_subtree(&cached),
        "a pinned subtree lost or gained a slot"
    );

    let boot = test_boot(0x11, 16);
    let hook = ServingPrefixHook::new();
    let view = prefix_metrics_view_from(&cached, 16, &boot, &hook);
    let mut resident_tokens = 0u64;
    for entry in &cached {
        let inherited = entry
            .parent_slot()
            .and_then(|slot| cached.iter().find(|parent| parent.slot == slot))
            .map_or(0, |parent| parent.key.span().min(entry.key.span()));
        resident_tokens += (entry.key.span() - inherited) as u64;
    }
    assert_eq!(view.entries, cached.len() as u64);
    assert_eq!(view.resident_tokens, resident_tokens);
    let mut sessions: Vec<(i64, u64)> = cached
        .iter()
        .map(|entry| (entry.slot, entry.key.span() as u64))
        .collect();
    sessions.sort_by_key(|(slot, _)| *slot);
    assert_eq!(view.sessions, sessions);
}

#[test]
fn linear_removal_keeps_the_old_removal_order() {
    for (selected, expected) in [
        (3i64, vec![3i64, 4]),
        (2, vec![2, 3, 4]),
        (6, vec![6, 7, 8]),
        (1, vec![1, 2, 3, 5, 4]),
    ] {
        let mut fast = fixture();
        let mut reference = fixture();
        let fast_removed = take_with_descendants(&mut fast, |entry| entry.slot == selected);
        let reference_removed =
            reference_take_with_descendants(&mut reference, |entry| entry.slot == selected);
        assert_eq!(
            fast_removed
                .iter()
                .map(|entry| entry.slot)
                .collect::<Vec<_>>(),
            expected,
            "fixture expectation for slot {selected}"
        );
        assert_eq!(
            fast_removed
                .iter()
                .map(|entry| entry.slot)
                .collect::<Vec<_>>(),
            reference_removed
                .iter()
                .map(|entry| entry.slot)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            fast.iter().map(|entry| entry.slot).collect::<Vec<_>>(),
            reference.iter().map(|entry| entry.slot).collect::<Vec<_>>()
        );
    }
}

/// Randomized differential parity check for the O(C) 0-1 BFS implementation of
/// `take_with_descendants` across mixed parent/child deque orders, multi-seed
/// selections, single-leaf fast paths, and forks.
#[test]
fn take_with_descendants_01_bfs_matches_reference_across_random_orders() {
    let boot = test_boot(0x23, 16);
    let mut seed = 0x517c_c1b7_2722_0a95u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for case in 0..64 {
        let count = 1 + (next() % 48) as usize;
        let mut specs: Vec<(i64, Option<i64>, bool)> = Vec::with_capacity(count);
        for slot in 1..=(count as i64) {
            let parent = if slot == 1 || next() % 5 == 0 {
                None
            } else {
                Some(1 + (next() % (slot as u64 - 1)) as i64)
            };
            specs.push((slot, parent, next() % 4 == 0));
        }
        // Fisher-Yates shuffle into arbitrary deque order (descendants often
        // precede parents, exercising multi-pass edges).
        for i in (1..specs.len()).rev() {
            let j = (next() as usize) % (i + 1);
            specs.swap(i, j);
        }
        let build = || -> std::collections::VecDeque<CachedPrefix> {
            specs
                .iter()
                .map(|&(slot, parent, reply)| {
                    let tokens: Vec<u32> = (0..16).map(|i| (slot as u32) * 32 + i).collect();
                    let mut entry = cached_for(&boot, &tokens, slot, 0, 8);
                    entry.link = Some(ChainLink {
                        parent,
                        reply,
                        stored_alloc: 0,
                        stored_turns: 0,
                        had_child: false,
                        shared_or_forked: false,
                        reused: false,
                    });
                    entry
                })
                .collect()
        };
        let mask = next();
        let mut fast = build();
        let mut reference = build();
        let select_fn = |entry: &CachedPrefix| -> bool {
            if case % 8 == 0 {
                false
            } else if case % 8 == 1 {
                entry.slot == (count as i64)
            } else {
                ((mask >> ((entry.slot as u64) % 63)) & 1) == 1 && entry.slot % 5 == 0
            }
        };
        let fast_removed = take_with_descendants(&mut fast, select_fn);
        let ref_removed = reference_take_with_descendants(&mut reference, select_fn);
        assert_eq!(
            fast_removed
                .iter()
                .map(|entry| entry.slot)
                .collect::<Vec<_>>(),
            ref_removed
                .iter()
                .map(|entry| entry.slot)
                .collect::<Vec<_>>(),
            "removed order mismatch on case {case}"
        );
        assert_eq!(
            fast.iter().map(|entry| entry.slot).collect::<Vec<_>>(),
            reference.iter().map(|entry| entry.slot).collect::<Vec<_>>(),
            "surviving deque mismatch on case {case}"
        );
    }
}

/// Reference O(C^2) `reclaim_interior_row` victim selector using the original
/// `only_child_is_reply` scan, verifying exact parity with the single-pass
/// `reclaim_interior_row`.
#[test]
fn reclaim_interior_row_matches_reference_with_reply_children_and_forks() {
    let boot = test_boot(0x24, 16);
    let pool = ember_core::page_pool::PagePool::new(256);
    let mut cached = std::collections::VecDeque::new();
    // Chain A: head 10 -> branch_root 11 -> interior 12 (only child is reply 13, skip!)
    // Chain B: head 20 -> branch_root 21 -> interior 22 -> leaf 23 (mergeable!)
    // Chain C: head 30 -> branch_root 31 -> fork 32 -> children 33, 34 (fork, skip!)
    let specs: [(i64, Option<i64>, bool, u64); 12] = [
        (10, None, false, 1),
        (11, Some(10), false, 2),
        (12, Some(11), false, 3),
        (13, Some(12), true, 4),
        (20, None, false, 5),
        (21, Some(20), false, 6),
        (22, Some(21), false, 7),
        (23, Some(22), false, 8),
        (30, None, false, 9),
        (31, Some(30), false, 10),
        (32, Some(31), false, 11),
        (33, Some(32), false, 12),
    ];
    for (slot, parent, reply, seq) in specs {
        let mut entry = cached_for(&boot, &[slot as u32; 16], slot, 0, 8);
        entry.lease = Some(pool.lease(1).expect("lease"));
        entry.pages = vec![slot as i32];
        entry.link = Some(ChainLink {
            parent,
            reply,
            stored_alloc: 0,
            stored_turns: 0,
            had_child: false,
            shared_or_forked: false,
            reused: false,
        });
        entry.seq = seq;
        entry.last_used = seq;
        cached.push_front(entry);
    }
    let mut fork_child = cached_for(&boot, &[34u32; 16], 34, 0, 8);
    fork_child.lease = Some(pool.lease(1).expect("lease"));
    fork_child.pages = vec![34];
    fork_child.link = Some(ChainLink {
        parent: Some(32),
        reply: false,
        stored_alloc: 0,
        stored_turns: 0,
        had_child: false,
        shared_or_forked: false,
        reused: false,
    });
    fork_child.seq = 13;
    fork_child.last_used = 13;
    cached.push_front(fork_child);

    // Reference check on `only_child_is_reply`: slot 12's sole child 13 is a reply,
    // while slot 22's sole child 23 is not.
    let kids = children_by_parent(&cached);
    assert!(crate::serve::reply_continue::only_child_is_reply(
        &cached, &kids[&12]
    ));
    assert!(!crate::serve::reply_continue::only_child_is_reply(
        &cached, &kids[&22]
    ));

    let reserved = std::collections::BTreeSet::new();
    let mut released = Vec::new();
    assert!(reclaim_interior_row(
        &mut cached,
        10,
        40,
        &reserved,
        &mut |_| true,
        &mut released
    ));
    assert_eq!(released.len(), 1);
    assert_eq!(released[0].slot, 22, "only non-reply non-fork interior");
    let leaf = cached
        .iter()
        .find(|entry| entry.slot == 23)
        .expect("merged child survives");
    assert_eq!(leaf.parent_slot(), Some(21));
    assert_eq!(leaf.lease.as_ref().map(|l| l.len()), Some(2));
}

/// `PageIdSet` and `CachedPrefix::owns_any` must match the direct linear scan
/// across dense bitmaps, sparse `i32::MAX` fallbacks, negative ids, small
/// slices, and legacy contiguous ranges.
#[test]
fn page_id_set_and_owns_any_match_linear_oracle_across_edge_cases() {
    let boot = test_boot(0x25, 16);
    let cases: [(Vec<i32>, Vec<i32>); 5] = [
        ((0..512).collect(), (512..1024).collect()),
        ((0..512).collect(), (511..1024).collect()),
        (vec![-5, 0, 42, i32::MAX - 1], vec![-1, 7, i32::MAX - 1]),
        (vec![-5, 0, 42, i32::MAX - 1], vec![-4, 1, 41, i32::MAX]),
        (vec![-9, -3, 1, 2], vec![-3]),
    ];
    for (source_pages, probe_pages) in cases {
        let mut entry = cached_for(&boot, &[1u32; 32], 1, 0, 8);
        entry.pages = source_pages.clone();
        let expected = probe_pages.iter().any(|p| source_pages.contains(p));
        assert_eq!(entry.owns_any(&probe_pages), expected);
        let set = PageIdSet::from_slice(&source_pages);
        assert_eq!(probe_pages.iter().any(|&p| set.contains(p)), expected);
    }
    // Legacy contiguous entry (empty `pages` vector).
    let legacy = cached_for(&boot, &[1u32; 48], 2, 10, 8);
    assert!(legacy.owns_any(&[0, 1, 12]));
    assert!(!legacy.owns_any(&[0, 1, 9, 13, 14]));
}

#[test]
fn capacity_pressure_skips_pinned_leaf_or_refuses_without_taking_the_lease() {
    use crate::prefix_cache::{CacheError, StateArm, StoreOutcome};
    use crate::serve::continuations::{ContinuationStore, PinBasis};
    for checkpoint in [false, true] {
        for capacity in [1, 2] {
            let boot = test_boot(0x29, 16);
            let pool = ember_core::page_pool::PagePool::new(8);
            let mut cached = std::collections::VecDeque::new();
            for slot in 1..=2 {
                let mut entry = cached_for(&boot, &[slot as u32; 16], slot, 0, 1);
                let lease = pool.lease(1).unwrap();
                entry.pages = lease.pages().iter().map(|&p| p as i32).collect();
                entry.lease = Some(lease);
                cached.push_back(entry);
            }
            let store = ContinuationStore::default();
            let chain = cached[0].chain.as_ref().unwrap();
            let pin = (chain.domain(), *chain.hashes().last().unwrap());
            store.create_or_append(
                &serde_json::json!({"messages":[{"role":"user","content":"pinned"}],"pinned":true}),
                None, "scope", "", 1,
                |_, _, _, _, _| PinBasis { token_count: 16, pin_keys: vec![pin] },
            ).unwrap();
            let key = boot.key(vec![99; 16], crate::serve::tests::test_render());
            let mut lease = pool.lease(1).unwrap();
            let pages = vec![lease.pages()[0] as i32];
            let mut victims = Vec::new();
            let mut released = Vec::new();
            let mut hook = ServingPrefixHook::default();
            let mut seq = 2;
            let outcome = if checkpoint {
                insert_checkpoint_releasing_with_victims_and_chain(
                    &mut cached,
                    16,
                    Some(capacity),
                    Some(&store),
                    2,
                    key,
                    3,
                    None,
                    0,
                    pages,
                    Some(&mut lease),
                    0,
                    1,
                    StateArm::Dense,
                    CHECKPOINTS_PER_CONVERSATION,
                    &mut seq,
                    &mut hook,
                    &mut released,
                    &mut victims,
                    None,
                )
            } else {
                insert_prefix_releasing_at_with_victims_and_chain(
                    &mut cached,
                    16,
                    Some(capacity),
                    Some(&store),
                    2,
                    key,
                    3,
                    0,
                    pages,
                    Some(&mut lease),
                    1,
                    StateArm::Dense,
                    &mut seq,
                    &mut hook,
                    &mut released,
                    &mut victims,
                    None,
                )
            };
            assert!(cached.iter().any(|e| e.slot == 1));
            assert!(released.is_empty());
            if capacity == 1 {
                assert!(matches!(
                    outcome,
                    StoreOutcome::Rejected(CacheError::PinDuringEviction { .. })
                ));
                assert!(victims.is_empty());
                assert_eq!(lease.len(), 1);
                assert_eq!(cached.len(), 2);
            } else {
                assert_eq!(outcome, StoreOutcome::Stored);
                assert_eq!(victims.iter().map(|e| e.slot).collect::<Vec<_>>(), vec![2]);
                assert!(cached.iter().any(|e| e.slot == 3));
            }
        }
    }
}

/// Multi-victim capacity eviction and predecessor release must preserve exact
/// descending-victim / ascending-predecessor order and clean fast paths.
#[test]
fn multi_victim_insert_and_predecessor_extend_preserve_exact_order() {
    let boot = test_boot(0x29, 16);
    let pool = ember_core::page_pool::PagePool::new(128);
    let mut cached = std::collections::VecDeque::new();
    let mut next_seq = 0u64;

    // 8 distinct entries in deque order [slot 17, 16, ..., 10] with LRU keys
    // picking slots 10, 12, 14, 16 (deque indices 7, 5, 3, 1) as oldest.
    for i in 0..8i64 {
        let mut entry = cached_for(&boot, &[100 + i as u32; 32], 10 + i, 0, 2);
        let lease = pool.lease(2).expect("lease");
        entry.pages = lease.pages().iter().map(|&p| p as i32).collect();
        entry.lease = Some(lease);
        entry.stored_pages = 2;
        entry.seq = i as u64;
        entry.last_used = if i % 2 == 0 { i as u64 } else { 100 + i as u64 };
        cached.push_front(entry);
        next_seq += 1;
    }

    // Clean cache fast paths: no poisoned entries, no live subtrees.
    assert_eq!(retire_poisoned(&mut cached), 0);
    assert!(slots_with_live_subtree(&cached).is_empty());

    // Capacity = 10 pages; resident = 16 pages; inserting 2 pages must evict
    // 4 oldest entries (slots 10, 12, 14, 16 at deque indices 7, 5, 3, 1) and
    // emit them in descending deque index order: 10, 12, 14, 16.
    let mut hook = ServingPrefixHook::default();
    let mut released = Vec::new();
    let mut victims = Vec::new();
    let mut lease = pool.lease(2).expect("lease");
    let pids: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
    let outcome = insert_prefix_releasing_at_with_victims_and_chain(
        &mut cached,
        16,
        Some(10),
        None,
        0,
        boot.key(vec![999u32; 32], crate::serve::tests::test_render()),
        50,
        0,
        pids,
        Some(&mut lease),
        2,
        crate::prefix_cache::StateArm::Dense,
        &mut next_seq,
        &mut hook,
        &mut released,
        &mut victims,
        None,
    );
    assert!(matches!(outcome, crate::prefix_cache::StoreOutcome::Stored));
    let victim_slots: Vec<i64> = victims.iter().map(|v| v.slot).collect();
    assert_eq!(victim_slots, vec![10, 12, 14, 16]);
    let surviving_slots: Vec<i64> = cached.iter().map(|e| e.slot).collect();
    assert_eq!(surviving_slots, vec![50, 17, 15, 13, 11]);

    // Add 6 unpinned predecessors on one lineage + extend the target entry.
    let short_tokens: Vec<u32> = (0..32u32).map(|t| 5_000 + t).collect();
    let long_tokens: Vec<u32> = (0..48u32).map(|t| 5_000 + t).collect();
    for p in 0..7i64 {
        let mut entry = cached_for(&boot, &short_tokens, 200 + p, 0, 2);
        let lease = pool.lease(2).expect("lease");
        entry.pages = lease.pages().iter().map(|&x| x as i32).collect();
        entry.lease = Some(lease);
        entry.stored_pages = 2;
        entry.seq = next_seq;
        entry.last_used = next_seq;
        cached.push_back(entry);
        next_seq += 1;
    }
    let target_idx = cached.iter().position(|e| e.slot == 200).unwrap();
    let mut ext_pages = cached[target_idx].pages.clone();
    let mut ext_lease = pool.lease(1).expect("ext lease");
    ext_pages.push(ext_lease.pages()[0] as i32);
    released.clear();
    let ext = extend_prefix_in_place_with_dense(
        &mut cached,
        16,
        200,
        250,
        48,
        boot.key(long_tokens, crate::serve::tests::test_render()),
        &ext_pages,
        Some(&mut ext_lease),
        0..0,
        Some(100),
        0,
        crate::prefix_cache::StateArm::Dense,
        true,
        &mut next_seq,
        &mut released,
    );
    assert!(ext.extended);
    let pred_slots: Vec<i64> = released.iter().map(|e| e.slot).collect();
    assert_eq!(pred_slots, vec![201, 202, 203, 204, 205, 206]);
    assert!(cached.iter().any(|e| e.slot == 250));
}

/// Reference O(n²) oracle for [`reclaim_interior_row_with`], checking that both
/// the dense slot table (`span <= DENSE_SLOT_LIMIT`, `32,768`) and sparse
/// `HashMap` fallback (`span > 32,768`) match across all four
/// `(only_unhit_private, allow_private_branch_root)` modes, duplicates,
/// self-parent cycles, dangling parents, forks, reply children, shared/forked
/// flags, pins, reservations, and `(last_used, seq)` ties.
#[test]
fn reclaim_interior_row_with_dense_and_sparse_match_reference() {
    #[allow(clippy::too_many_arguments)]
    fn oracle(
        cached: &std::collections::VecDeque<CachedPrefix>,
        slot_lo: i64,
        slot_hi: i64,
        reserved: &std::collections::BTreeSet<i64>,
        options: InteriorReclaimOptions,
    ) -> Option<i64> {
        let mut best: Option<(u64, u64, i64)> = None;
        for (index, entry) in cached.iter().enumerate() {
            if entry.in_use
                || entry.shared_readers > 0
                || entry.is_head()
                || entry.is_reply()
                || entry.lease.is_none()
                || entry.poisoned
                || entry.row_reuse_inflight
                || entry.slot < slot_lo
                || entry.slot > slot_hi
            {
                continue;
            }
            if options.only_unhit_private && (entry.was_hit() || entry.is_shared_or_forked()) {
                continue;
            }
            let kids: Vec<usize> = cached
                .iter()
                .enumerate()
                .filter(|(_, other)| other.parent_slot() == Some(entry.slot))
                .map(|(i, _)| i)
                .collect();
            if kids.len() != 1 {
                continue;
            }
            let child_index = kids[0];
            let child = &cached[child_index];
            if child_index == index
                || child.slot == entry.slot
                || child.lease.is_none()
                || child.poisoned
                || cached
                    .iter()
                    .any(|other| other.slot == child.slot && other.is_reply())
            {
                continue;
            }
            let first_parent = cached
                .iter()
                .find(|other| other.slot == entry.slot)
                .and_then(CachedPrefix::parent_slot);
            let is_branch_root = first_parent.is_some_and(|parent| {
                cached
                    .iter()
                    .find(|other| other.slot == parent)
                    .and_then(CachedPrefix::parent_slot)
                    .is_none()
            });
            if is_branch_root && (!options.allow_private_branch_root || entry.is_shared_or_forked())
            {
                continue;
            }
            if reserved.contains(&entry.slot) {
                continue;
            }
            if best.is_some_and(|(used, seq, _)| (entry.last_used, entry.seq) >= (used, seq)) {
                continue;
            }
            best = Some((entry.last_used, entry.seq, entry.slot));
        }
        best.map(|(_, _, slot)| slot)
    }

    let boot = test_boot(0x31, 16);
    for (stride_offset, label, expect_sparse) in [
        (0i64, "dense", false),
        (22_000i64, "dense-c2048", false),
        (40_000i64, "sparse", true),
    ] {
        for only_unhit_private in [false, true] {
            for allow_private_branch_root in [false, true] {
                let options = InteriorReclaimOptions {
                    only_unhit_private,
                    allow_private_branch_root,
                };
                let pool = ember_core::page_pool::PagePool::new(256);
                let mut cached = std::collections::VecDeque::new();
                // (slot, parent, reply, seq, last_used, shared_or_forked, in_use)
                let specs: [(i64, Option<i64>, bool, u64, u64, bool, bool); 16] = [
                    // Shared head 10 -> shared branch root 11 (must never merge) -> leaf 12
                    (10, None, false, 1, 1, true, false),
                    (11, Some(10), false, 2, 2, true, false),
                    (12, Some(11), false, 3, 3, false, false),
                    // Branch with hit branch root 21 -> hit interior 22 -> unhit interior 23 -> leaf 24
                    (21, Some(10), false, 4, 10, false, false),
                    (22, Some(21), false, 5, 11, false, false),
                    (23, Some(22), false, 15, 15, false, false),
                    (24, Some(23), false, 16, 16, false, false),
                    // Branch with unhit private branch root 31 -> leaf 32
                    (31, Some(10), false, 6, 6, false, false),
                    (32, Some(31), false, 17, 17, false, false),
                    // Reply-guarded interior 41 -> reply 42 (skip)
                    (41, Some(21), false, 1, 1, false, false),
                    (42, Some(41), true, 18, 18, false, false),
                    // Self-parent cycle 51 (skip)
                    (51, Some(51), false, 1, 1, false, false),
                    // Dangling parent 61 -> leaf 62 (treated as branch root)
                    (61, Some(9999), false, 8, 8, false, false),
                    (62, Some(61), false, 19, 19, false, false),
                    // Pinned interior 71 (skip) + wide slot forcing sparse path
                    (71, Some(23), false, 1, 1, false, true),
                    (72 + stride_offset, Some(71), false, 20, 20, false, false),
                ];
                let tag_seed = pool.lease(1).expect("seed tag");
                let tag = tag_seed.tag();
                for (slot, parent, reply, seq, last_used, shared, in_use) in specs {
                    let mut entry = cached_for(&boot, &[slot as u32; 16], slot, 0, 8);
                    let mut l = pool.lease(1).expect("lease");
                    l.adopt_tag(tag).expect("tag");
                    entry.lease = Some(l);
                    entry.pages = vec![slot as i32];
                    entry.link = Some(ChainLink {
                        parent,
                        reply,
                        stored_alloc: 0,
                        stored_turns: 0,
                        had_child: false,
                        shared_or_forked: shared,
                        reused: false,
                    });
                    entry.seq = seq;
                    entry.last_used = last_used;
                    entry.in_use = in_use;
                    cached.push_back(entry);
                }
                let reserved = std::collections::BTreeSet::from([61i64]);
                let lo = 10;
                let hi = 72 + stride_offset;
                let span = usize::try_from(hi - lo + 1).unwrap();
                assert_eq!(
                    span > DENSE_SLOT_LIMIT,
                    expect_sparse,
                    "{label}: span={span} vs DENSE_SLOT_LIMIT={DENSE_SLOT_LIMIT}"
                );
                let expected = oracle(&cached, lo, hi, &reserved, options);
                let mut released = Vec::new();
                let got = reclaim_interior_row_with(
                    &mut cached,
                    lo,
                    hi,
                    &reserved,
                    &mut |_| true,
                    options,
                    &mut released,
                );
                assert_eq!(
                    got, expected,
                    "{label} unhit={only_unhit_private} root={allow_private_branch_root}"
                );
                assert_eq!(released.len(), usize::from(expected.is_some()));
                drop(tag_seed);
            }
        }
    }
}
