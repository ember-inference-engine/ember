use super::*;

#[test]
fn a_lease_owns_exactly_the_pages_it_asked_for_and_returns_them() {
    let pool = PagePool::new(8);
    let mut lease = pool.lease(3).expect("three of eight pages");
    assert_eq!(lease.pages(), &[0, 1, 2], "first-fit takes the lowest ids");
    assert_eq!(pool.in_use(), 3);
    assert_eq!(pool.free_pages(), 5);
    assert_eq!(pool.watermark(), 3);
    lease.free().expect("the first free returns the pages");
    assert_eq!(pool.in_use(), 0);
    assert_eq!(pool.free_pages(), 8);
    assert_eq!(pool.watermark(), 3, "watermark is a high-water mark");
}

/// #563: a stop that abandons a launch it cannot prove complete must not
/// let that launch's pages reach another owner. A frozen pool ignores
/// returns, so a dropped lease keeps its ids and its tag.
#[test]
fn a_frozen_pool_keeps_the_ids_its_leases_still_name() {
    let pool = PagePool::new(8);
    let mut lease = pool.lease(3).expect("three of eight pages");
    let dropped = pool.lease(2).expect("two more pages");
    assert_eq!(pool.free_pages(), 3);
    pool.freeze();
    assert!(pool.frozen());
    drop(dropped);
    assert_eq!(
        pool.free_pages(),
        3,
        "a dropped lease returns nothing after the freeze"
    );
    lease
        .free()
        .expect("an explicit free still reports success");
    assert_eq!(pool.free_pages(), 3);
    assert_eq!(pool.in_use(), 5, "the frozen ids stay owned");
    assert_eq!(
        pool.lease(4)
            .expect_err("the frozen ids are not re-leasable"),
        KvPoolExhausted {
            wanted: 4,
            available: 3
        }
    );
}

#[test]
fn exhaustion_is_typed_names_the_shortfall_and_takes_nothing() {
    let pool = PagePool::new(4);
    let err = pool.lease(6).expect_err("six pages do not fit four");
    assert_eq!(
        err,
        KvPoolExhausted {
            wanted: 6,
            available: 4
        }
    );
    assert_eq!(err.shortfall(), 2);
    assert!(err.to_string().contains("short by 2"), "{err}");
    assert_eq!(pool.free_pages(), 4, "a refused lease takes no pages");
    assert_eq!(pool.in_use(), 0);
    let lease = pool.lease(4).expect("the whole pool is still free");
    assert_eq!(lease.pages(), &[0, 1, 2, 3]);
}

#[test]
fn a_double_free_is_a_typed_error_and_returns_pages_once() {
    let pool = PagePool::new(4);
    let mut lease = pool.lease(2).expect("two pages");
    assert_eq!(lease.pages(), &[0, 1]);
    lease.free().expect("first free");
    assert_eq!(pool.free_pages(), 4);
    assert_eq!(lease.free(), Err(PagePoolError::AlreadyFreed));
    assert_eq!(pool.free_pages(), 4, "the second free changed nothing");
}

#[test]
fn dropping_a_cancelled_lease_returns_every_page() {
    let pool = PagePool::new(16);
    let lease = pool.lease(7).expect("seven pages");
    assert_eq!(pool.in_use(), 7);
    drop(lease);
    assert_eq!(pool.free_pages(), 16);
    assert_eq!(pool.in_use(), 0);
}

#[test]
fn a_thousand_cancel_and_complete_cycles_do_not_leak() {
    let pool = PagePool::new(32);
    for cycle in 0..1_000usize {
        let pages = 1 + (cycle * 7) % 12;
        let lease = pool.lease(pages).expect("the previous cycle freed");
        if cycle % 3 == 0 {
            drop(lease); // cancel
        } else {
            // complete: an explicit free, then another lease in the same
            // cycle so the two return paths interleave.
            let mut lease = lease;
            lease.free().expect("complete");
            let second = pool.lease(pages / 2 + 1).expect("freed pages reuse");
            drop(second);
        }
        if cycle % 100 == 0 {
            assert_eq!(pool.free_pages(), pool.capacity(), "cycle {cycle} leaked");
        }
    }
    assert_eq!(pool.free_pages(), pool.capacity());
    assert_eq!(pool.in_use(), 0);
}

#[test]
fn page_ids_are_deterministic_for_the_same_request_order() {
    let run = || {
        let pool = PagePool::new(12);
        let mut a = pool.lease(4).expect("a");
        let b = pool.lease(3).expect("b");
        let first_a = a.pages().to_vec();
        let first_b = b.pages().to_vec();
        a.free().expect("a back");
        let c = pool.lease(2).expect("c reuses a's lowest ids");
        let c_pages = c.pages().to_vec();
        drop(b);
        drop(c);
        (first_a, first_b, c_pages)
    };
    let first = run();
    let second = run();
    assert_eq!(first, second, "same order must yield the same page ids");
    assert_eq!(first.0, vec![0, 1, 2, 3]);
    assert_eq!(first.1, vec![4, 5, 6]);
    assert_eq!(first.2, vec![0, 1]);
}

#[test]
fn the_watermark_is_monotonic_and_tracks_peak_use() {
    let pool = PagePool::new(10);
    let a = pool.lease(3).expect("three pages");
    assert_eq!(pool.watermark(), 3);
    let b = pool.lease(5).expect("five more pages");
    assert_eq!(pool.watermark(), 8);
    let mut c = pool.lease(1).expect("a ninth page");
    assert_eq!(pool.watermark(), 9);
    c.free().expect("free the ninth page");
    assert_eq!(pool.watermark(), 9, "freeing never lowers the watermark");
    let mut d = pool.lease(2).expect("the freed page plus one");
    assert_eq!(pool.watermark(), 10);
    d.free().expect("free two");
    drop(a);
    drop(b);
    assert_eq!(pool.watermark(), 10);
    assert_eq!(pool.free_pages(), 10);
}

#[test]
fn leases_do_not_overlap_and_freed_gaps_are_reused_first_fit() {
    let pool = PagePool::new(8);
    let mut first = pool.lease(2).expect("first");
    let second = pool.lease(2).expect("second");
    assert_eq!(first.pages(), &[0, 1]);
    assert_eq!(second.pages(), &[2, 3]);
    first.free().expect("free the low pages");
    let third = pool.lease(3).expect("three free ids are 0,1,4");
    assert_eq!(third.pages(), &[0, 1, 4], "first-fit fills the low hole");
    let mut seen = BTreeSet::new();
    for p in first
        .pages()
        .iter()
        .chain(second.pages())
        .chain(third.pages())
    {
        assert!(seen.insert(*p), "page {p} was leased twice");
    }
    drop(second);
    drop(third);
    assert_eq!(pool.free_pages(), 8);
}

#[test]
fn a_split_moves_the_prefix_without_freeing_or_duplicating_a_page() {
    let pool = PagePool::new(16);
    let mut lease = pool.lease(7).expect("seven pages");
    assert_eq!(lease.pages(), &[0, 1, 2, 3, 4, 5, 6]);
    let mut prefix = lease.split_prefix(3).expect("three-prefix split");
    assert_eq!(prefix.pages(), &[0, 1, 2], "the head keeps token order");
    assert_eq!(
        lease.pages(),
        &[3, 4, 5, 6],
        "the tail stays with the request"
    );
    assert_eq!(pool.in_use(), 7, "splitting frees nothing");
    assert_eq!(pool.free_pages(), 9);

    // Both halves return exactly once; a second free is typed.
    prefix.free().expect("prefix complete");
    lease.free().expect("suffix complete");
    assert_eq!(prefix.free(), Err(PagePoolError::AlreadyFreed));
    assert_eq!(lease.free(), Err(PagePoolError::AlreadyFreed));
    assert_eq!(pool.free_pages(), 16, "every id came back exactly once");
    assert_eq!(pool.in_use(), 0);
}

#[test]
fn an_out_of_range_split_changes_nothing() {
    let pool = PagePool::new(8);
    let mut lease = pool.lease(4).expect("four pages");
    assert!(matches!(
        lease.split_prefix(5),
        Err(PagePoolError::SplitOutOfRange { wanted: 5, len: 4 })
    ));
    assert_eq!(
        lease.pages(),
        &[0, 1, 2, 3],
        "the refused split kept every id"
    );
    assert_eq!(pool.in_use(), 4);
    let mut empty = lease.split_prefix(0).expect("zero-prefix split");
    assert!(empty.is_empty());
    assert_eq!(lease.pages(), &[0, 1, 2, 3]);
    empty.free().expect("empty lease returns");
    assert_eq!(pool.free_pages(), 4, "the empty lease returned no page");
}

#[test]
fn a_thousand_split_store_evict_cycles_keep_the_pool_exact() {
    let pool = PagePool::new(64);
    let mut held: Vec<PageLease> = Vec::new();
    for cycle in 0..1_000usize {
        let wanted = 1 + cycle % 4;
        let mut lease = pool.lease(wanted).expect("the previous cycle returned");
        let prefix = 1 + cycle % wanted;
        let entry = lease.split_prefix(prefix).expect("prefix fits");
        held.push(entry);
        if cycle % 3 == 0 {
            // A cache eviction returns the prefix, the request returns its tail.
            drop(held.remove(0));
            lease.free().expect("the request's suffix completes");
        } else {
            held.push(lease);
        }
        // Keep the resident set bounded so the next lease has room; this is
        // the cache's own capacity eviction, oldest first.
        while held.iter().map(PageLease::len).sum::<usize>() > 24 {
            drop(held.remove(0));
        }
        let resident: usize = held.iter().map(PageLease::len).sum();
        assert_eq!(pool.in_use(), resident, "cycle {cycle} accounting");
        assert_eq!(
            pool.free_pages(),
            pool.capacity() - resident,
            "cycle {cycle}"
        );
    }
    drop(held);
    assert_eq!(pool.free_pages(), pool.capacity());
    assert_eq!(pool.in_use(), 0);
}

#[test]
fn a_zero_page_lease_is_valid_and_does_not_move_the_watermark() {
    let pool = PagePool::new(4);
    let mut lease = pool.lease(0).expect("zero pages");
    assert!(lease.is_empty());
    assert_eq!(pool.watermark(), 0);
    assert_eq!(pool.stats().leases, 1);
    lease.free().expect("zero-page lease frees");
    assert_eq!(lease.free(), Err(PagePoolError::AlreadyFreed));
    assert_eq!(pool.free_pages(), 4);
}

#[test]
fn a_wave_lease_takes_every_request_or_none() {
    let pool = PagePool::new(4);
    let mut wave = pool
        .lease_wave(&[2, 2])
        .expect("two lanes of two pages fit four");
    assert_eq!(wave.len(), 2, "one lease per entry, in input order");
    assert_eq!(wave[0].pages(), &[0, 1]);
    assert_eq!(wave[1].pages(), &[2, 3]);
    assert_eq!(pool.in_use(), 4);
    assert_eq!(pool.free_pages(), 0);
    wave.clear();
    assert_eq!(pool.free_pages(), 4, "dropping the wave returns every page");

    let err = pool
        .lease_wave(&[2, 3])
        .expect_err("five pages do not fit four");
    assert_eq!(
        err,
        KvPoolExhausted {
            wanted: 5,
            available: 4
        }
    );
    assert_eq!(err.shortfall(), 1);
    assert_eq!(pool.in_use(), 0, "a refused wave takes nothing");
    assert_eq!(pool.free_pages(), 4, "a refused wave changes no page");

    let wave = pool
        .lease_wave(&[1, 1, 1, 1])
        .expect("four lanes of one page fit");
    assert_eq!(wave.len(), 4);
    let ids: Vec<u64> = wave
        .iter()
        .flat_map(|lease| lease.pages().iter().copied())
        .collect();
    assert_eq!(ids, vec![0, 1, 2, 3], "lanes take the lowest free ids");
    assert_eq!(pool.in_use(), 4);
}

#[test]
fn a_32_lane_wave_against_31_pages_is_one_typed_refusal() {
    let pool = PagePool::new(31);
    let err = pool
        .lease_wave(&[1; 32])
        .expect_err("thirty-two lanes do not fit thirty-one pages");
    assert_eq!(
        err,
        KvPoolExhausted {
            wanted: 32,
            available: 31
        }
    );
    assert_eq!(err.shortfall(), 1);
    assert_eq!(pool.in_use(), 0, "the refused wave holds zero pages");
    assert_eq!(pool.free_pages(), 31, "the free set is untouched");
    assert_eq!(pool.watermark(), 0, "no page was ever in use");
    let stats = pool.stats();
    assert_eq!(stats.refusals, 1, "one wave is one refusal");
    assert_eq!(stats.leases, 0, "a refused wave grants no lease");
    assert_eq!(stats.pages_leased, 0);
    assert_eq!(stats.last_lease_pages, 0);
    assert_eq!(stats.max_lease_pages, 0);
}

#[test]
fn a_wave_lease_tracks_the_largest_group_not_only_the_last() {
    let pool = PagePool::new(4);
    let wave = pool.lease_wave(&[3, 1]).expect("four pages fit");
    let stats = pool.stats();
    assert_eq!(stats.last_lease_pages, 1, "the last group is one page");
    assert_eq!(
        stats.max_lease_pages, 3,
        "the largest group in the wave is three pages"
    );
    drop(wave);
    assert_eq!(pool.free_pages(), 4);
}

#[test]
fn an_empty_wave_is_ok_and_moves_no_counter() {
    let pool = PagePool::new(4);
    // Give the counters a nonzero history so an accidental reset shows.
    let held = pool.lease_wave(&[1, 2]).expect("three of four pages");
    let before = pool.stats();
    assert_eq!(before.leases, 2);

    let wave = pool.lease_wave(&[]).expect("an empty wave always fits");
    assert!(wave.is_empty(), "no entry means no lease");
    assert_eq!(pool.stats(), before, "an empty wave changes no counter");
    assert_eq!(pool.in_use(), 3);

    drop(held);
    assert_eq!(pool.free_pages(), 4);
}

#[test]
fn a_lease_stamps_every_page_and_verify_all_reports_a_wrong_tag() {
    let pool = PagePool::new(8);
    let lease = pool.lease(3).expect("three pages");
    let tag = lease.tag();
    assert_ne!(tag, 0, "a live lease always has a nonzero tag");
    let checks: Vec<PageTagCheck> = lease
        .pages()
        .iter()
        .map(|&page| PageTagCheck {
            row: 0,
            slot: 0,
            page,
            expected: tag,
        })
        .collect();
    assert!(
        pool.verify_all(&checks).is_empty(),
        "every leased page carries the lease tag"
    );

    let wrong = tag + 1;
    let checks = vec![
        PageTagCheck {
            row: 0,
            slot: 0,
            page: 0,
            expected: tag,
        },
        PageTagCheck {
            row: 3,
            slot: 7,
            page: 2,
            expected: wrong,
        },
    ];
    let mismatches = pool.verify_all(&checks);
    assert_eq!(
        mismatches,
        vec![PageTagMismatch {
            row: 3,
            slot: 7,
            page: 2,
            expected: wrong,
            found: tag,
        }],
        "only the wrong check is reported, with its own coords"
    );
    assert_eq!(
        mismatches[0].to_string(),
        format!("page tag mismatch at row 3 slot 7: page 2 expected tag {wrong}, found {tag}")
    );
}

#[test]
fn a_child_lease_adopts_its_parents_lineage_tag() {
    let pool = PagePool::new(8);
    let parent = pool.lease(2).expect("the head's pages");
    let lineage = parent.tag();
    let mut tail = pool.lease(2).expect("the child's tail");
    assert_ne!(tail.tag(), lineage, "a fresh lease has its own epoch");
    tail.adopt_tag(lineage).expect("a live lineage tag");
    assert_eq!(tail.tag(), lineage);
    let checks: Vec<PageTagCheck> = parent
        .pages()
        .iter()
        .chain(tail.pages())
        .map(|&page| PageTagCheck {
            row: 0,
            slot: 0,
            page,
            expected: lineage,
        })
        .collect();
    assert!(
        pool.verify_all(&checks).is_empty(),
        "the composed span carries one ownership epoch"
    );
    assert_eq!(tail.adopt_tag(0), Err(PagePoolError::InvalidTag));
    drop(tail);
    let freed = checks
        .iter()
        .filter(|check| !parent.pages().contains(&check.page))
        .map(|check| PageTagCheck {
            expected: lineage,
            ..*check
        })
        .collect::<Vec<_>>();
    assert_eq!(
        pool.verify_all(&freed).len(),
        freed.len(),
        "dropping the child frees its pages"
    );
}

#[test]
fn a_split_keeps_the_tag_and_a_dropped_prefix_leaves_free_pages() {
    let pool = PagePool::new(8);
    let mut lease = pool.lease(4).expect("four pages");
    let tag = lease.tag();
    let prefix = lease.split_prefix(2).expect("half splits");
    assert_eq!(prefix.tag(), tag, "the prefix half inherits the tag");
    assert_eq!(lease.tag(), tag, "the tail keeps the tag");
    assert_eq!(prefix.pages(), &[0, 1]);
    assert_eq!(lease.pages(), &[2, 3]);

    drop(prefix);
    let free_checks: Vec<PageTagCheck> = [0u64, 1]
        .iter()
        .map(|&page| PageTagCheck {
            row: 0,
            slot: 0,
            page,
            expected: tag,
        })
        .collect();
    let mismatches = pool.verify_all(&free_checks);
    assert_eq!(mismatches.len(), 2, "the dropped prefix pages are free");
    for mismatch in &mismatches {
        assert_eq!(mismatch.found, 0, "a free page reports tag zero");
        assert_eq!(mismatch.expected, tag);
    }

    let tail_checks: Vec<PageTagCheck> = lease
        .pages()
        .iter()
        .map(|&page| PageTagCheck {
            row: 1,
            slot: 0,
            page,
            expected: tag,
        })
        .collect();
    assert!(
        pool.verify_all(&tail_checks).is_empty(),
        "the tail still carries the tag"
    );
}

#[test]
fn a_returned_page_released_under_a_new_tag_fails_a_stale_check() {
    let pool = PagePool::new(2);
    let mut lease = pool.lease(1).expect("one page");
    let first_tag = lease.tag();
    let page = lease.pages()[0];
    let stale = PageTagCheck {
        row: 1,
        slot: 2,
        page,
        expected: first_tag,
    };
    assert!(pool.verify_all([stale]).is_empty());
    lease.free().expect("return the page");

    let second = pool.lease(1).expect("the freed page is reusable");
    let fresh_tag = second.tag();
    assert_eq!(second.pages(), &[page], "first-fit reuses the same page");
    eprintln!("[page-tag] test3: first_tag={first_tag} fresh_tag={fresh_tag}");
    assert_ne!(fresh_tag, first_tag, "a re-lease gets a new tag");
    assert_eq!(
        pool.verify_all([stale]),
        vec![PageTagMismatch {
            row: 1,
            slot: 2,
            page,
            expected: first_tag,
            found: fresh_tag,
        }]
    );
}

#[test]
fn a_wave_gives_each_lane_a_distinct_tag() {
    let pool = PagePool::new(4);
    let wave = pool.lease_wave(&[1, 1]).expect("two one-page lanes");
    let (lane0, lane1) = (&wave[0], &wave[1]);
    assert_ne!(lane0.tag(), lane1.tag(), "each lane's tag is fresh");
    let checks: Vec<PageTagCheck> = lane0
        .pages()
        .iter()
        .map(|&page| PageTagCheck {
            row: 0,
            slot: 0,
            page,
            expected: lane1.tag(),
        })
        .collect();
    let mismatches = pool.verify_all(&checks);
    assert_eq!(mismatches.len(), 1);
    assert_eq!(mismatches[0].page, lane0.pages()[0]);
    assert_eq!(mismatches[0].expected, lane1.tag());
    assert_eq!(mismatches[0].found, lane0.tag());
}

#[test]
fn verifying_a_full_wave_checks_through_the_last_page() {
    let pool = PagePool::new(32 * 1010);
    let wave = pool.lease_wave(&[1010; 32]).expect("a full pool wave");
    let mut checks = Vec::with_capacity(32 * 1010);
    for (lane, lease) in wave.iter().enumerate() {
        for &page in lease.pages() {
            checks.push(PageTagCheck {
                row: lane,
                slot: lane as i64,
                page,
                expected: lease.tag(),
            });
        }
    }
    assert_eq!(checks.len(), 32 * 1010);

    assert!(pool.verify_all(&checks).is_empty(), "every tag must match");

    let last = checks.last_mut().expect("full wave");
    let mismatch = PageTagMismatch {
        row: last.row,
        slot: last.slot,
        page: last.page,
        expected: 0,
        found: last.expected,
    };
    last.expected = 0; // A leased page cannot have the free-page tag.
    assert_eq!(pool.verify_all(&checks), [mismatch]);
}

#[test]
fn strict_never_leases_page_zero_and_reports_the_cost() {
    let pool = PagePool::with_hygiene(4, KvHygiene::Strict);
    assert_eq!(pool.hygiene(), KvHygiene::Strict);
    assert_eq!(pool.free_pages(), 3, "page 0 is withheld");
    assert_eq!(pool.stats().reserved_pages, 1);
    assert_eq!(pool.in_use(), 0, "the reserved page is not a lease");
    let mut lease = pool.lease(3).expect("the three non-reserved pages");
    assert_eq!(lease.pages(), &[1, 2, 3], "first-fit starts at id 1");
    assert_eq!(pool.in_use(), 3);
    assert!(
        lease.clear_list().is_empty(),
        "boot made the first use clean"
    );
    lease.free().expect("return the pages");
    assert_eq!(pool.free_pages(), 3);
    assert!(
        pool.lease(4).is_err(),
        "the reserved page is not a fourth usable page"
    );
}

#[test]
fn strict_clear_on_reuse_is_reported_until_the_caller_clears() {
    let pool = PagePool::with_hygiene(8, KvHygiene::Strict);
    let mut first = pool.lease(2).expect("two pages");
    assert_eq!(first.pages(), &[1, 2]);
    assert!(first.clear_list().is_empty());
    first.free().expect("release the first owner");
    let mut second = pool.lease(2).expect("reuse the same ids");
    assert_eq!(second.pages(), &[1, 2]);
    assert_eq!(
        second.clear_list(),
        &[1, 2],
        "a reused page must be cleared"
    );
    second.mark_cleared();
    assert!(second.clear_list().is_empty());
    assert_eq!(pool.stats().pages_cleared_on_reuse, 2);
    second.free().expect("release the second owner");
    let third = pool.lease(2).expect("reuse again");
    assert_eq!(
        third.clear_list(),
        &[1, 2],
        "a released page is dirty for its next owner"
    );
}

#[test]
fn a_release_clear_consumes_the_dirty_set_after_the_lease_is_dropped() {
    let pool = PagePool::with_hygiene(8, KvHygiene::Strict);
    let mut lease = pool.lease(2).expect("two pages");
    let ids = lease.pages().to_vec();
    lease.free().expect("return the pages");
    drop(lease);
    pool.note_cleared(&ids);
    let next = pool.lease(2).expect("the same ids");
    assert_eq!(next.pages(), &ids);
    assert!(
        next.clear_list().is_empty(),
        "note_cleared records the release-time clear"
    );
    assert_eq!(pool.stats().pages_cleared_on_reuse, 2);
}

#[test]
fn strict_alias_release_returns_pages_and_counts_the_clear() {
    let pool = PagePool::with_hygiene(8, KvHygiene::Strict);
    let hold = pool.lease(2).expect("hold the lowest ids");
    assert_eq!(hold.pages(), &[1, 2]);
    assert_eq!(pool.release_alias(&[3, 4]), vec![3, 4]);
    pool.alias_cleared(&[3, 4]);
    let lease = pool.lease(2).expect("the alias pages are now free");
    assert_eq!(lease.pages(), &[3, 4]);
    assert!(
        lease.clear_list().is_empty(),
        "the alias clear covered them"
    );
    let stats = pool.stats();
    assert_eq!(stats.alias_pages_cleared, 2);
    assert_eq!(stats.pages_cleared_on_reuse, 2);
}

#[test]
fn restoring_pool_statistics_preserves_post_window_clear_obligations() {
    let pool = PagePool::with_hygiene(3, KvHygiene::Strict);
    drop(pool.lease(1).unwrap());
    pool.note_cleared(&[1]);
    pool.alias_cleared(&pool.release_alias(&[2]));
    let baseline = pool.stats();
    assert_eq!(baseline.pages_cleared_on_reuse, 2);
    assert_eq!(baseline.alias_pages_cleared, 1);

    // The self-test window returns both pages, but only page 2 is cleared.
    drop(pool.lease(2).unwrap());
    pool.alias_cleared(&pool.release_alias(&[2]));
    pool.restore_statistics(&baseline);

    assert_eq!(pool.stats(), baseline);
    assert_eq!(pool.lease(2).unwrap().clear_list(), &[1]);
}

#[test]
fn an_append_moves_the_tail_pages_into_one_lease_and_retags_them() {
    let pool = PagePool::new(8);
    let mut prefix = pool.lease(2).expect("two prefix pages");
    let mut suffix = pool.lease(2).expect("two suffix pages");
    let prefix_tag = prefix.tag();
    assert_ne!(prefix_tag, suffix.tag(), "a second lease is a new epoch");
    prefix.append(&mut suffix).expect("both leases are live");
    assert_eq!(prefix.pages(), &[0, 1, 2, 3]);
    assert!(suffix.pages().is_empty(), "the tail lease keeps no ids");
    assert_eq!(pool.in_use(), 4, "no page was freed or duplicated");
    let checks: Vec<PageTagCheck> = prefix
        .pages()
        .iter()
        .map(|&page| PageTagCheck {
            row: 0,
            slot: 0,
            page,
            expected: prefix_tag,
        })
        .collect();
    assert!(
        pool.verify_all(&checks).is_empty(),
        "the appended pages carry the prefix's ownership epoch"
    );
    drop(prefix);
    assert_eq!(
        pool.in_use(),
        0,
        "dropping the merged lease returns all four"
    );
}

#[test]
fn a_prepend_places_parent_pages_before_child_pages_and_retags_them() {
    let pool = PagePool::new(8);
    let mut parent = pool.lease(2).expect("two parent pages");
    let mut child = pool.lease(2).expect("two child pages");
    let child_tag = child.tag();
    assert_eq!(parent.pages(), &[0, 1]);
    assert_eq!(child.pages(), &[2, 3]);
    assert_ne!(parent.tag(), child_tag);

    child.prepend(&mut parent).expect("both leases are live");
    assert_eq!(
        child.pages(),
        &[0, 1, 2, 3],
        "prepended parent pages must stay in logical token order before child tail"
    );
    assert!(parent.pages().is_empty(), "the parent lease keeps no ids");
    assert_eq!(pool.in_use(), 4, "no page was freed or duplicated");
    let checks: Vec<PageTagCheck> = child
        .pages()
        .iter()
        .map(|&page| PageTagCheck {
            row: 0,
            slot: 0,
            page,
            expected: child_tag,
        })
        .collect();
    assert!(
        pool.verify_all(&checks).is_empty(),
        "prepended parent pages carry the child lease's ownership epoch"
    );

    let other = PagePool::new(8);
    let mut foreign = other.lease(1).expect("foreign page");
    assert_eq!(
        child.prepend(&mut foreign),
        Err(PagePoolError::ForeignLease)
    );
    assert_eq!(child.pages(), &[0, 1, 2, 3]);
    assert_eq!(foreign.pages(), &[0]);

    assert_eq!(child.prepend(&mut parent), Err(PagePoolError::AlreadyFreed));
    assert_eq!(child.pages(), &[0, 1, 2, 3]);

    drop(child);
    assert_eq!(pool.in_use(), 0, "dropping merged lease returns all four");
}

#[test]
fn an_append_refuses_a_freed_or_foreign_lease_without_changing_either() {
    let pool = PagePool::new(8);
    let other = PagePool::new(8);
    let mut prefix = pool.lease(2).expect("two pages");
    let mut foreign = other.lease(2).expect("two pages in the other pool");
    assert_eq!(
        prefix.append(&mut foreign),
        Err(PagePoolError::ForeignLease)
    );
    assert_eq!(prefix.pages(), &[0, 1]);
    assert_eq!(foreign.pages(), &[0, 1], "the refused tail is unchanged");

    let mut freed = pool.lease(1).expect("one page");
    freed.free().expect("return the page");
    assert_eq!(prefix.append(&mut freed), Err(PagePoolError::AlreadyFreed));
    assert_eq!(prefix.pages(), &[0, 1]);
}

#[test]
fn bitset_first_fit_wave_split_and_error_rollback_preserve_pool_invariants() {
    // Cross multiple 64-bit word boundaries (200 pages = 4 words, last partial).
    let pool = PagePool::new(200);
    assert_eq!(pool.free_ids(), (0u64..200).collect::<Vec<_>>());

    let mut a = pool.lease(65).expect("spans word 0 into word 1");
    let mut b = pool.lease(64).expect("spans word 1 into word 2");
    let mut c = pool
        .lease(71)
        .expect("drains the pool to the last partial word");
    assert_eq!(pool.free_pages(), 0);
    assert!(pool.free_ids().is_empty());

    // Free two holes in different words; first-fit must hand them back ascending.
    let hole_a = a.split_prefix(3).expect("pages 0..3");
    let hole_b = b.split_prefix(5).expect("pages 65..70");
    drop(hole_b);
    drop(hole_a);
    assert_eq!(pool.free_ids(), vec![0, 1, 2, 65, 66, 67, 68, 69]);

    let wave = pool.lease_wave(&[2, 4, 2]).expect("fits exact holes");
    assert_eq!(wave[0].pages(), &[0, 1]);
    assert_eq!(wave[1].pages(), &[2, 65, 66, 67]);
    assert_eq!(wave[2].pages(), &[68, 69]);
    assert_eq!(pool.free_pages(), 0);

    // Return-page rollback: a corrupt return naming an already-free or
    // out-of-range page must leave the pool bitset completely unchanged.
    drop(wave);
    let free_before = pool.free_ids();
    {
        let mut inner = pool.lock();
        assert_eq!(
            inner.return_pages(&[3, 4, 3]),
            Err(PagePoolError::DuplicatePage { page: 3 })
        );
        assert_eq!(
            inner.return_pages(&[3, 4, 200]),
            Err(PagePoolError::PageOutOfRange {
                page: 200,
                capacity: 200,
            })
        );
        assert_eq!(
            inner.return_pages(&[3, 0]),
            Err(PagePoolError::DuplicatePage { page: 0 })
        );
    }
    assert_eq!(pool.free_ids(), free_before);

    a.free().unwrap();
    b.free().unwrap();
    c.free().unwrap();
    assert_eq!(pool.free_pages(), 200);
    assert_eq!(pool.free_ids(), (0u64..200).collect::<Vec<_>>());

    // Strict mode: dirty bitset across word boundaries + two-pointer split_prefix.
    let strict = PagePool::with_hygiene(140, KvHygiene::Strict);
    let first = strict.lease(139).expect("all non-reserved pages");
    assert!(first.clear_list().is_empty());
    drop(first);
    let mut second = strict.lease(139).expect("all dirty on second use");
    assert_eq!(second.clear_list().len(), 139);
    let prefix = second.split_prefix(70).expect("cross-word split");
    assert_eq!(prefix.clear_list(), &(1u64..=70).collect::<Vec<_>>()[..]);
    assert_eq!(second.clear_list(), &(71u64..=139).collect::<Vec<_>>()[..]);
}

fn count_runs(ids: &[u64]) -> usize {
    if ids.is_empty() {
        return 0;
    }
    let mut runs = 1usize;
    for w in ids.windows(2) {
        if w[1] != w[0] + 1 {
            runs += 1;
        }
    }
    runs
}

fn assert_buddy_matches_bitset(pool: &PagePool) {
    let free_ids = pool.free_ids();
    let inner = pool.lock();
    let buddy = inner.buddy.as_ref().expect("buddy free lists present");
    let mut covered = BTreeSet::new();
    for (order, set) in buddy.orders.iter().enumerate() {
        let bit = 1u64 << order;
        assert_eq!(
            (buddy.non_empty_mask & bit) != 0,
            !set.is_empty(),
            "non_empty_mask out of sync at order {order}"
        );
        // Verify summary bitset and min_summary invariant against raw `bits`.
        let mut count = 0usize;
        let mut first_nz_summary = set.summary.len();
        for (w, &word) in set.bits.iter().enumerate() {
            count += word.count_ones() as usize;
            let sw = w >> 6;
            let sbit = (set.summary[sw] >> (w & 63)) & 1;
            assert_eq!(
                sbit != 0,
                word != 0,
                "summary bit mismatch at order={order} word={w}"
            );
            if word != 0 && first_nz_summary == set.summary.len() {
                first_nz_summary = sw;
            }
        }
        assert_eq!(set.len, count, "len mismatch at order={order}");
        assert!(
            set.min_summary <= first_nz_summary,
            "min_summary ({}) passed first nonzero summary word ({first_nz_summary}) at order={order}",
            set.min_summary
        );
        let block_len = 1u64 << order;
        let starts = set.iter_starts(order);
        for &start in &starts {
            assert_eq!(
                start & (block_len - 1),
                0,
                "unaligned buddy block {start} at order {order}"
            );
            if order < buddy.max_order() {
                let sib = start ^ block_len;
                assert!(
                    !set.contains((sib >> order) as usize),
                    "unmerged sibling pair ({start}, {sib}) at order {order}"
                );
            }
            for p in start..start + block_len {
                assert!(
                    covered.insert(p),
                    "overlapping buddy coverage for page {p} at order {order}"
                );
            }
        }
    }
    let expected: BTreeSet<u64> = free_ids.into_iter().collect();
    assert_eq!(
        covered, expected,
        "buddy free lists diverged from free_bits"
    );
}

#[test]
fn buddy_policy_extends_after_last_page_and_preserves_exact_invariants() {
    for (cap, hygiene) in [
        (1, KvHygiene::Off),
        (1, KvHygiene::Strict),
        (8, KvHygiene::Strict),
        (200, KvHygiene::Off),
        (200, KvHygiene::Strict),
    ] {
        let pool = PagePool::with_hygiene_and_policy(cap, hygiene, PageAllocPolicy::Buddy);
        assert_eq!(pool.policy(), PageAllocPolicy::Buddy);
        assert_buddy_matches_bitset(&pool);
    }

    let pool = PagePool::with_hygiene_and_policy(64, KvHygiene::Off, PageAllocPolicy::Buddy);
    let mut a = pool.lease(5).expect("5 pages");
    assert_eq!(a.pages(), &[0, 1, 2, 3, 4]);
    assert_buddy_matches_bitset(&pool);

    // `lease_after(Some(4), 3)` must extend contiguously with [5, 6, 7]
    // instead of jumping to another block.
    let mut grow = pool.lease_after(Some(4), 3).expect("contiguous extend");
    assert_eq!(grow.pages(), &[5, 6, 7]);
    a.append(&mut grow).expect("append");
    assert_eq!(a.pages(), &[0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(count_runs(a.pages()), 1);
    assert_buddy_matches_bitset(&pool);

    // Create two fragmented 1-page holes at 0 and 2, plus a large free region [8..64).
    let p0 = a.split_prefix(1).unwrap();
    let p1 = a.split_prefix(1).unwrap();
    let p2 = a.split_prefix(1).unwrap();
    drop(p0);
    drop(p2);
    assert_buddy_matches_bitset(&pool);

    // Requesting 16 pages under Buddy must take one single contiguous run
    // [16..32) instead of shredding into 0, 2, 8..22 like FirstFit.
    let big = pool.lease(16).expect("16 pages");
    assert_eq!(
        count_runs(big.pages()),
        1,
        "expected 1 contiguous run, got {:?}",
        big.pages()
    );
    assert_buddy_matches_bitset(&pool);

    // Free everything and confirm complete buddy coalescing back to one order-6 block [0..64).
    drop(p1);
    drop(a);
    drop(big);
    assert_eq!(pool.free_pages(), 64);
    assert_buddy_matches_bitset(&pool);
    let inner = pool.lock();
    let buddy = inner.buddy.as_ref().unwrap();
    assert_eq!(buddy.non_empty_mask, 1u64 << 6);
    assert_eq!(buddy.orders[6].iter_starts(6), vec![0]);
}

#[test]
fn buddy_policy_collapses_page_runs_under_multiturn_churn_vs_first_fit() {
    // Simulate a 4,096-page rank under mixed 139-page cold prompts + 1..6-page
    // decode growths and steady eviction churn, measuring total PageRuns across
    // 800 allocations.
    let run_churn = |policy: PageAllocPolicy| -> (usize, usize) {
        let pool = PagePool::with_hygiene_and_policy(4_096, KvHygiene::Strict, policy);
        let mut active: Vec<PageLease> = Vec::new();
        let mut total_runs = 0usize;
        let mut large_runs = 0usize;
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..800usize {
            let want = if step % 5 == 0 {
                139 // ~17,792-token cold prompt at 128 tok/page
            } else {
                1 + (next_u64() as usize % 6) // 1..6 page turn suffix / decode growth
            };
            while pool.free_pages() < want + 64 && !active.is_empty() {
                let victim = next_u64() as usize % active.len();
                active.swap_remove(victim);
            }
            let lease = if want <= 6 && !active.is_empty() && (step % 2 == 1) {
                let target = next_u64() as usize % active.len();
                let last = active[target].pages().last().copied();
                let mut tail = pool.lease_after(last, want).expect("tail lease");
                active[target].append(&mut tail).expect("append");
                if step % 20 == 0 && policy == PageAllocPolicy::Buddy {
                    assert_buddy_matches_bitset(&pool);
                }
                continue;
            } else {
                pool.lease(want).expect("fresh lease")
            };
            let runs = count_runs(lease.pages());
            total_runs += runs;
            if want == 139 {
                large_runs += runs;
            }
            active.push(lease);
            if step % 20 == 0 && policy == PageAllocPolicy::Buddy {
                assert_buddy_matches_bitset(&pool);
            }
        }
        drop(active);
        assert_eq!(pool.free_pages(), 4_095);
        if policy == PageAllocPolicy::Buddy {
            assert_buddy_matches_bitset(&pool);
        }
        (total_runs, large_runs)
    };

    let (ff_total, ff_large) = run_churn(PageAllocPolicy::FirstFit);
    let (bd_total, bd_large) = run_churn(PageAllocPolicy::Buddy);
    eprintln!(
        "[buddy-churn] FirstFit total_runs={ff_total} large139_runs={ff_large} | \
         Buddy total_runs={bd_total} large139_runs={bd_large}"
    );
    assert!(
        bd_large * 2 <= ff_large,
        "expected Buddy to cut 139-page run fragmentation >=2x (ff={ff_large}, buddy={bd_large})"
    );
    assert!(
        bd_total < ff_total,
        "expected Buddy to cut total run fragmentation (ff={ff_total}, buddy={bd_total})"
    );
}

/// Independent verbatim `BTreeSet`-backed buddy reference used to verify
/// bit-for-bit identical deterministic page assignments across arbitrary
/// lease, `lease_after`, `lease_wave`, split, append, and out-of-order
/// return sequences.
struct RefBuddyPool {
    capacity: usize,
    free_bits: Vec<u64>,
    free_count: usize,
    orders: Vec<BTreeSet<u64>>,
    non_empty_mask: u64,
}

impl RefBuddyPool {
    fn new(capacity: usize, reserved: Option<u64>) -> Self {
        let words = capacity.div_ceil(64);
        let mut free_bits = vec![u64::MAX; words];
        let rem = capacity & 63;
        if rem != 0 {
            free_bits[words - 1] = (1u64 << rem) - 1;
        }
        let mut free_count = capacity;
        if let Some(r) = reserved {
            let idx = r as usize;
            if idx < capacity {
                free_bits[idx >> 6] &= !(1u64 << (idx & 63));
                free_count -= 1;
            }
        }
        let max_order = if capacity == 0 {
            0
        } else {
            capacity.next_power_of_two().trailing_zeros().min(62) as usize
        };
        let mut this = Self {
            capacity,
            free_bits,
            free_count,
            orders: if capacity == 0 {
                Vec::new()
            } else {
                vec![BTreeSet::new(); max_order + 1]
            },
            non_empty_mask: 0,
        };
        if capacity > 0 {
            match reserved {
                Some(r) if (r as usize) < capacity => {
                    if r > 0 {
                        this.insert_range(0, r);
                    }
                    let after = r + 1;
                    if (after as usize) < capacity {
                        this.insert_range(after, capacity as u64 - after);
                    }
                }
                _ => this.insert_range(0, capacity as u64),
            }
        }
        this
    }

    fn max_order(&self) -> usize {
        self.orders.len().saturating_sub(1)
    }

    fn insert_block(&mut self, mut start: u64, mut order: usize) {
        let max_order = self.max_order();
        while order < max_order {
            let buddy = start ^ (1u64 << order);
            if self.orders[order].remove(&buddy) {
                if self.orders[order].is_empty() {
                    self.non_empty_mask &= !(1u64 << order);
                }
                start &= !(1u64 << order);
                order += 1;
            } else {
                break;
            }
        }
        self.orders[order].insert(start);
        self.non_empty_mask |= 1u64 << order;
    }

    fn insert_range(&mut self, mut start: u64, mut len: u64) {
        let max_order = self.max_order();
        while len > 0 {
            let align_order = if start == 0 {
                max_order
            } else {
                (start.trailing_zeros() as usize).min(max_order)
            };
            let len_order = (63 - len.leading_zeros()) as usize;
            let order = align_order.min(len_order).min(max_order);
            let block_len = 1u64 << order;
            self.insert_block(start, order);
            start += block_len;
            len -= block_len;
        }
    }

    fn pop_lowest(&mut self, order: usize) -> Option<u64> {
        let start = self.orders[order].pop_first()?;
        if self.orders[order].is_empty() {
            self.non_empty_mask &= !(1u64 << order);
        }
        Some(start)
    }

    fn claim_contiguous_run(&mut self, mut cur: u64, end: u64) {
        while cur < end {
            let mut mask = self.non_empty_mask;
            while mask != 0 {
                let order = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let block_len = 1u64 << order;
                let base = cur & !(block_len - 1);
                if self.orders[order].remove(&base) {
                    if self.orders[order].is_empty() {
                        self.non_empty_mask &= !(1u64 << order);
                    }
                    let block_end = base + block_len;
                    let take_end = end.min(block_end);
                    if cur > base {
                        self.insert_range(base, cur - base);
                    }
                    if take_end < block_end {
                        self.insert_range(take_end, block_end - take_end);
                    }
                    cur = take_end;
                    break;
                }
            }
        }
    }

    fn contiguous_free_from(&self, start: u64, limit: usize) -> usize {
        let mut taken = 0usize;
        while taken < limit && (start as usize + taken) < self.capacity {
            let p = start as usize + taken;
            if (self.free_bits[p >> 6] & (1u64 << (p & 63))) == 0 {
                break;
            }
            taken += 1;
        }
        taken
    }

    fn clear_range(&mut self, start: u64, len: usize) {
        for p in start as usize..start as usize + len {
            self.free_bits[p >> 6] &= !(1u64 << (p & 63));
        }
    }

    fn lease_after(&mut self, after: Option<u64>, count: usize) -> Vec<u64> {
        let mut dst = Vec::with_capacity(count);
        let mut remaining = count;
        if let Some(last) = after {
            if let Some(next) = last.checked_add(1) {
                let contig = self.contiguous_free_from(next, remaining);
                if contig > 0 {
                    self.claim_contiguous_run(next, next + contig as u64);
                    self.clear_range(next, contig);
                    dst.extend(next..next + contig as u64);
                    remaining -= contig;
                }
            }
        }
        if remaining > 0 {
            let mut runs = Vec::new();
            while remaining > 0 {
                let max_order = self.max_order();
                let target_k =
                    (remaining.next_power_of_two().trailing_zeros() as usize).min(max_order);
                let ge_mask = self.non_empty_mask & (!0u64 << target_k);
                let (base, take) = if ge_mask != 0 {
                    let k = ge_mask.trailing_zeros() as usize;
                    let base = self.pop_lowest(k).unwrap();
                    let block_len = 1usize << k;
                    let take = remaining.min(block_len);
                    if take < block_len {
                        self.insert_range(base + take as u64, (block_len - take) as u64);
                    }
                    (base, take)
                } else {
                    let k = (63 - self.non_empty_mask.leading_zeros()) as usize;
                    let base = self.pop_lowest(k).unwrap();
                    (base, 1usize << k)
                };
                self.clear_range(base, take);
                let mut run_len = take;
                remaining -= take;
                if remaining > 0 {
                    let next = base + run_len as u64;
                    let extra = self.contiguous_free_from(next, remaining);
                    if extra > 0 {
                        self.claim_contiguous_run(next, next + extra as u64);
                        self.clear_range(next, extra);
                        run_len += extra;
                        remaining -= extra;
                    }
                }
                runs.push((base, run_len));
            }
            if runs.len() > 1 {
                runs.sort_unstable_by_key(|&(b, _)| b);
            }
            for (b, l) in runs {
                dst.extend(b..b + l as u64);
            }
        }
        self.free_count -= count;
        dst
    }

    fn return_pages(&mut self, pages: &[u64]) {
        for &p in pages {
            self.free_bits[p as usize >> 6] |= 1u64 << (p as usize & 63);
        }
        self.free_count += pages.len();
        if pages.is_empty() {
            return;
        }
        let mut sorted = pages.to_vec();
        sorted.sort_unstable();
        let mut start = sorted[0];
        let mut len = 1u64;
        for &p in &sorted[1..] {
            if p == start + len {
                len += 1;
            } else {
                self.insert_range(start, len);
                start = p;
                len = 1;
            }
        }
        self.insert_range(start, len);
    }
}

#[test]
fn hierarchical_bitset_buddy_matches_btreeset_reference_oracle_bit_for_bit() {
    for &(cap, hygiene) in &[
        (0usize, KvHygiene::Off),
        (1, KvHygiene::Off),
        (1, KvHygiene::Strict),
        (63, KvHygiene::Off),
        (64, KvHygiene::Strict),
        (65, KvHygiene::Off),
        (4_096, KvHygiene::Strict),
        (8_300, KvHygiene::Off),   // spans > 2 summary words at order 0
        (279_889, KvHygiene::Off), // production C1024/C2048 scale (69 summary words at order 0)
    ] {
        let pool = PagePool::with_hygiene_and_policy(cap, hygiene, PageAllocPolicy::Buddy);
        let reserved = (hygiene == KvHygiene::Strict && cap > 0).then_some(0);
        let mut oracle = RefBuddyPool::new(cap, reserved);
        assert_buddy_matches_bitset(&pool);
        if cap <= 1 {
            continue;
        }

        let mut rng = 0xD1B5_4A32_D192_ED03u64 ^ (cap as u64);
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut live: Vec<(PageLease, Vec<u64>)> = Vec::new();
        let steps = if cap >= 100_000 {
            800
        } else if cap >= 4_096 {
            2_000
        } else {
            400
        };
        let audit_stride = if cap >= 100_000 { 200 } else { 100 };
        for step in 0..steps {
            let op = next_u64() % 10;
            if op < 3 && !live.is_empty() {
                // Return an arbitrary lease (possibly built by append/split out of order).
                let idx = next_u64() as usize % live.len();
                let (mut lease, pages) = live.swap_remove(idx);
                lease.free().unwrap();
                oracle.return_pages(&pages);
            } else if op == 3 && !live.is_empty() {
                // Split a prefix and return the tail (tests partial/unsorted returns).
                let idx = next_u64() as usize % live.len();
                let len = live[idx].1.len();
                if len > 1 {
                    let split = 1 + (next_u64() as usize % (len - 1));
                    let prefix_lease = live[idx].0.split_prefix(split).unwrap();
                    let tail_pages = live[idx].1.split_off(split);
                    let old_tail = std::mem::replace(&mut live[idx].0, prefix_lease);
                    drop(old_tail);
                    oracle.return_pages(&tail_pages);
                }
            } else if op == 4 && live.len() >= 2 {
                // Append a lower-id lease onto a higher-id lease so later drop exercises unsorted >1-run returns.
                let a = next_u64() as usize % live.len();
                let b = (a + 1) % live.len();
                let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                let (mut tail_lease, tail_pages) = live.swap_remove(hi);
                live[lo].0.append(&mut tail_lease).unwrap();
                live[lo].1.extend(tail_pages);
            } else if op == 5 && pool.free_pages() >= 4 {
                // Multi-lane wave lease.
                let lanes = 2 + (next_u64() as usize % 4);
                let mut reqs = Vec::with_capacity(lanes);
                let mut rem = pool.free_pages();
                for _ in 0..lanes {
                    if rem == 0 {
                        break;
                    }
                    let w = 1 + (next_u64() as usize % rem.min(32));
                    reqs.push(w);
                    rem -= w;
                }
                let leases = pool.lease_wave(&reqs).unwrap();
                for (lease, &w) in leases.into_iter().zip(&reqs) {
                    let expected = oracle.lease_after(None, w);
                    assert_eq!(
                        lease.pages(),
                        expected.as_slice(),
                        "cap={cap} step={step} wave"
                    );
                    live.push((lease, expected));
                }
            } else if pool.free_pages() > 0 {
                // Lease or lease_after (decode growth / cold prompt / >16-fragment worst case).
                let max_want = pool.free_pages().min(if cap >= 100_000 {
                    if step % 5 == 0 {
                        8_192
                    } else {
                        256
                    }
                } else if step % 9 == 0 {
                    180
                } else {
                    19
                });
                let want = 1 + (next_u64() as usize % max_want);
                let after = if !live.is_empty() && (next_u64() % 2 == 0) {
                    let t = next_u64() as usize % live.len();
                    live[t].1.last().copied()
                } else {
                    None
                };
                let lease = pool.lease_after(after, want).unwrap();
                let expected = oracle.lease_after(after, want);
                assert_eq!(
                    lease.pages(),
                    expected.as_slice(),
                    "cap={cap} step={step} after={after:?} want={want}"
                );
                live.push((lease, expected));
            }
            assert_eq!(pool.free_pages(), oracle.free_count);
            if step % audit_stride == 0 {
                assert_buddy_matches_bitset(&pool);
            }
        }
        for (mut lease, pages) in live {
            lease.free().unwrap();
            oracle.return_pages(&pages);
        }
        assert_eq!(pool.free_pages(), oracle.free_count);
        assert_buddy_matches_bitset(&pool);
    }
}

#[test]
#[ignore]
fn bench_buddy_page_pool_280k_c1024_churn() {
    use std::hint::black_box;
    use std::time::Instant;

    // C1024/C2048 279,889-page rank pool under continuous churn:
    // (a) moderate fragmentation (~800 holes, 139-page cold prompts + 1..3-page decode growth)
    // (b) heavy C2048 fragmentation (~20,000 fragmented holes across 280k pages, stressing
    //     deep buddy trees, `lease_after` contiguous claims, and multi-order coalescing).
    const CAP: usize = 279_889;

    // Scenario 1: C1024 mixed cold-prompt + decode-growth churn.
    {
        const STEPS: usize = 40_000;
        let pool = PagePool::with_hygiene_and_policy(CAP, KvHygiene::Off, PageAllocPolicy::Buddy);
        let mut live: Vec<PageLease> = Vec::with_capacity(2_500);
        let mut rng = 0x5EED_CAFE_BABE_1234u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        while pool.free_pages() > CAP / 6 {
            let want = if (next_u64() % 5) == 0 {
                139
            } else {
                1 + (next_u64() as usize % 32)
            };
            if want > pool.free_pages() {
                break;
            }
            live.push(pool.lease(want).unwrap());
        }
        for _ in 0..800 {
            if !live.is_empty() {
                let idx = next_u64() as usize % live.len();
                live.swap_remove(idx);
            }
        }
        let t0 = Instant::now();
        let mut ops = 0usize;
        for step in 0..STEPS {
            let want = if step % 8 == 0 {
                139
            } else if step % 4 == 0 {
                16
            } else {
                1 + (next_u64() as usize % 3)
            };
            while pool.free_pages() < want + 256 && !live.is_empty() {
                let idx = next_u64() as usize % live.len();
                let dropped = live.swap_remove(idx);
                drop(black_box(dropped));
                ops += 1;
            }
            if want <= 3 && !live.is_empty() {
                let idx = next_u64() as usize % live.len();
                let after = live[idx].pages().last().copied();
                let mut tail = pool.lease_after(after, want).unwrap();
                live[idx].append(&mut tail).unwrap();
            } else {
                let lease = pool.lease(want).unwrap();
                live.push(black_box(lease));
            }
            ops += 1;
        }
        let elapsed_ns = t0.elapsed().as_nanos() as f64;
        println!(
            "BENCH_PAGE_POOL_BUDDY_C1024 cap={CAP} ops={ops} total_ms={:.3} ns_per_op={:.1}",
            elapsed_ns / 1e6,
            elapsed_ns / ops as f64,
        );
        drop(live);
        assert_eq!(pool.free_pages(), CAP);
    }

    // Scenario 2: Heavy C2048 fragmentation (~20,000 scattered 1..8-page holes across 280k
    // pages) with continuous 1..4-page decode-growth `lease_after` and 1..16-page churn.
    {
        const STEPS: usize = 60_000;
        let pool = PagePool::with_hygiene_and_policy(CAP, KvHygiene::Off, PageAllocPolicy::Buddy);
        let mut live: Vec<PageLease> = Vec::with_capacity(60_000);
        let mut rng = 0xCAFE_BABE_9E37_79B9u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        while pool.free_pages() >= 8 {
            let want = 1 + (next_u64() as usize % 7);
            live.push(pool.lease(want).unwrap());
        }
        // Release every second lease to create ~30k fragmented buddy blocks across orders 0..3.
        let mut kept = Vec::with_capacity(live.len() / 2 + 1);
        for (i, lease) in live.into_iter().enumerate() {
            if i % 2 == 0 {
                kept.push(lease);
            }
        }
        let mut live = kept;
        let t0 = Instant::now();
        let mut ops = 0usize;
        for step in 0..STEPS {
            let want = if step % 16 == 0 {
                13
            } else if step % 4 == 0 {
                5
            } else {
                1 + (next_u64() as usize % 3)
            };
            if (step % 2 == 0) && !live.is_empty() {
                let idx = next_u64() as usize % live.len();
                let dropped = live.swap_remove(idx);
                drop(black_box(dropped));
                ops += 1;
            }
            if want <= 3 && !live.is_empty() && (step % 3 != 0) {
                let idx = next_u64() as usize % live.len();
                let after = live[idx].pages().last().copied();
                let mut tail = pool.lease_after(after, want).unwrap();
                live[idx].append(&mut tail).unwrap();
            } else {
                let lease = pool.lease(want).unwrap();
                live.push(black_box(lease));
            }
            ops += 1;
        }
        let elapsed_ns = t0.elapsed().as_nanos() as f64;
        println!(
            "BENCH_PAGE_POOL_BUDDY_FRAG20K cap={CAP} ops={ops} total_ms={:.3} ns_per_op={:.1}",
            elapsed_ns / 1e6,
            elapsed_ns / ops as f64,
        );
        drop(live);
        assert_eq!(pool.free_pages(), CAP);
    }
}

#[test]
fn tiered_pool_strictly_prefers_vram_before_host_vmm_under_first_fit_and_buddy() {
    for policy in [PageAllocPolicy::FirstFit, PageAllocPolicy::Buddy] {
        for hygiene in [KvHygiene::Off, KvHygiene::Strict] {
            let pool = PagePool::with_tiers(32, 64, hygiene, policy);
            let reserved = usize::from(hygiene.reserves_page_zero());
            assert_eq!(pool.vram_boundary(), 32);
            assert_eq!(pool.capacity(), 96);
            let ts0 = pool.tier_stats();
            assert_eq!(ts0.vram_capacity, 32);
            assert_eq!(ts0.vram_free, 32 - reserved);
            assert_eq!(ts0.vram_in_use, 0);
            assert_eq!(ts0.vram_reserved, reserved);
            assert_eq!(
                ts0.vram_in_use + ts0.vram_free + ts0.vram_reserved,
                ts0.vram_capacity
            );
            assert_eq!(ts0.host_vmm_capacity, 64);
            assert_eq!(ts0.host_vmm_free, 64);
            assert_eq!(ts0.host_vmm_in_use, 0);
            assert_eq!(ts0.host_vmm_reserved, 0);
            assert_eq!(
                ts0.host_vmm_in_use + ts0.host_vmm_free + ts0.host_vmm_reserved,
                ts0.host_vmm_capacity
            );

            // Fragment VRAM into two non-contiguous halves; a lease requesting
            // all remaining VRAM MUST still stay 100% inside VRAM (never jump
            // to a larger contiguous Host-VMM buddy block while VRAM has room).
            let l1 = pool.lease(8).unwrap();
            let l2 = pool.lease(8).unwrap();
            let l3 = pool.lease(8).unwrap();
            let l4 = pool.lease(8 - reserved).unwrap();
            assert_eq!(pool.tier_stats().vram_free, 0);
            assert_eq!(pool.tier_stats().host_vmm_in_use, 0);
            assert!(l1.pages().iter().all(|&p| !pool.is_host_vmm_page(p)));
            assert!(l4.pages().iter().all(|&p| !pool.is_host_vmm_page(p)));

            // Free l1 and l3 (two disjoint 8-page VRAM holes = 16 free VRAM pages).
            drop(l1);
            drop(l3);
            assert_eq!(pool.tier_stats().vram_free, 16);

            // Requesting 16 pages MUST take both VRAM holes, 0 Host-VMM pages!
            let big_vram = pool.lease(16).unwrap();
            assert!(
                big_vram.pages().iter().all(|&p| !pool.is_host_vmm_page(p)),
                "policy={policy:?} hygiene={hygiene:?} leaked into Host-VMM while VRAM had 16 free pages: {:?}",
                big_vram.pages()
            );
            assert_eq!(pool.tier_stats().vram_free, 0);
            assert_eq!(pool.tier_stats().host_vmm_in_use, 0);

            // Now VRAM is full; next lease spills cleanly into Host-VMM (`>= 32`).
            let spill = pool.lease(20).unwrap();
            assert!(spill.pages().iter().all(|&p| pool.is_host_vmm_page(p)));
            let ts_spill = pool.tier_stats();
            assert_eq!(ts_spill.vram_free, 0);
            assert_eq!(ts_spill.host_vmm_in_use, 20);
            assert_eq!(ts_spill.host_vmm_free, 44);
            assert_eq!(
                ts_spill.vram_in_use + ts_spill.host_vmm_in_use,
                pool.in_use()
            );

            // Free 6 VRAM pages and request 10 -> MUST take 6 VRAM + 4 Host-VMM.
            drop(l2);
            let mixed = pool.lease_after(spill.pages().last().copied(), 10).unwrap();
            let vram_in_mixed = mixed
                .pages()
                .iter()
                .filter(|&&p| !pool.is_host_vmm_page(p))
                .count();
            let host_in_mixed = mixed
                .pages()
                .iter()
                .filter(|&&p| pool.is_host_vmm_page(p))
                .count();
            assert_eq!(vram_in_mixed, 8);
            assert_eq!(host_in_mixed, 2);
            assert_eq!(pool.tier_stats().vram_free, 0);
            assert_eq!(pool.tier_stats().host_vmm_in_use, 22);

            drop(mixed);
            drop(spill);
            drop(big_vram);
            drop(l4);
            assert_eq!(pool.tier_stats(), ts0);
        }
    }
}

#[test]
fn tiered_pool_preserves_tier_invariants_under_randomized_churn() {
    let mut rng = 0x1337_beef_cafe_9999u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    for hygiene in [KvHygiene::Off, KvHygiene::Strict] {
        let reserved = usize::from(hygiene.reserves_page_zero());
        for policy in [PageAllocPolicy::FirstFit, PageAllocPolicy::Buddy] {
            let pool = PagePool::with_tiers(64, 128, hygiene, policy);
            let mut live: Vec<PageLease> = Vec::new();
            for step in 0..500 {
                if !live.is_empty() && (next() % 3 == 0) {
                    let idx = (next() as usize) % live.len();
                    drop(live.swap_remove(idx));
                } else {
                    let want = 1 + ((next() as usize) % 24);
                    let after = if !live.is_empty() && (next() % 2 == 0) {
                        live[(next() as usize) % live.len()].pages().last().copied()
                    } else {
                        None
                    };
                    if let Ok(lease) = pool.lease_after(after, want) {
                        // Invariant: if any page in this lease is Host-VMM, VRAM must now be 100% full!
                        if lease.pages().iter().any(|&p| pool.is_host_vmm_page(p)) {
                            assert_eq!(
                                pool.tier_stats().vram_free,
                                0,
                                "hygiene={hygiene:?} policy={policy:?} step={step}: allocated Host-VMM page while VRAM had free pages"
                            );
                        }
                        live.push(lease);
                    }
                }
                let ts = pool.tier_stats();
                assert_eq!(ts.vram_capacity + ts.host_vmm_capacity, pool.capacity());
                assert_eq!(ts.vram_free + ts.host_vmm_free, pool.free_pages());
                assert_eq!(ts.vram_in_use + ts.host_vmm_in_use, pool.in_use());
                assert_eq!(
                    ts.vram_reserved + ts.host_vmm_reserved,
                    pool.stats().reserved_pages
                );
                assert_eq!(
                    ts.vram_in_use + ts.vram_free + ts.vram_reserved,
                    ts.vram_capacity
                );
                assert_eq!(
                    ts.host_vmm_in_use + ts.host_vmm_free + ts.host_vmm_reserved,
                    ts.host_vmm_capacity
                );
            }
            drop(live);
            assert_eq!(pool.free_pages(), 192 - reserved);
            assert_eq!(pool.tier_stats().vram_free, 64 - reserved);
            assert_eq!(pool.tier_stats().vram_reserved, reserved);
            assert_eq!(pool.tier_stats().host_vmm_free, 128);
            assert_eq!(pool.tier_stats().host_vmm_reserved, 0);

            // Also verify pure-Host-VMM edge case (`vram_pages == 0`) reconciles
            // reserved page 0 inside the host tier under `Strict`.
            let host_only = PagePool::with_tiers(0, 16, hygiene, policy);
            let hts = host_only.tier_stats();
            assert_eq!(hts.vram_capacity, 0);
            assert_eq!(hts.vram_reserved, 0);
            assert_eq!(hts.host_vmm_capacity, 16);
            assert_eq!(hts.host_vmm_reserved, reserved);
            assert_eq!(hts.host_vmm_free, 16 - reserved);
            let hlease = host_only.lease(4).unwrap();
            assert!(hlease
                .pages()
                .iter()
                .all(|&p| host_only.is_host_vmm_page(p)));
            let hts2 = host_only.tier_stats();
            assert_eq!(
                hts2.host_vmm_in_use + hts2.host_vmm_free + hts2.host_vmm_reserved,
                hts2.host_vmm_capacity
            );
        }
    }
}

#[test]
fn lease_in_tier_enforces_strict_tier_isolation_across_unaligned_boundaries() {
    // Non-64-aligned `vram_boundary = 70` and `host_vmm = 90` exercises
    // partial bitset word masks on both start and end boundaries.
    for policy in [PageAllocPolicy::FirstFit, PageAllocPolicy::Buddy] {
        for hygiene in [KvHygiene::Off, KvHygiene::ReuseAsync, KvHygiene::Strict] {
            let pool = PagePool::with_tiers(70, 90, hygiene, policy);
            let reserved = usize::from(matches!(hygiene, KvHygiene::Strict));
            assert!(pool.has_host_vmm_tier());
            assert_eq!(pool.page_tier(0), Some(PageTier::Vram));
            assert_eq!(pool.page_tier(69), Some(PageTier::Vram));
            assert_eq!(pool.page_tier(70), Some(PageTier::HostVmm));
            assert_eq!(pool.page_tier(159), Some(PageTier::HostVmm));
            assert_eq!(pool.page_tier(160), None);

            // Lease directly from HostVmm even while VRAM is 100% free.
            let host_a = pool.lease_in_tier(PageTier::HostVmm, 75).unwrap();
            assert_eq!(host_a.tier_counts(), (0, 75));
            assert!(host_a
                .pages()
                .iter()
                .all(|&p| pool.page_tier(p) == Some(PageTier::HostVmm)));
            assert_eq!(pool.tier_stats().vram_free, 70 - reserved);
            assert_eq!(pool.tier_stats().host_vmm_free, 15);

            // Exceeding remaining HostVmm fails closed without touching VRAM.
            let err = pool.lease_in_tier(PageTier::HostVmm, 16).unwrap_err();
            assert_eq!(
                err,
                KvPoolExhausted {
                    wanted: 16,
                    available: 15
                }
            );
            assert_eq!(pool.tier_stats().vram_free, 70 - reserved);

            // Lease directly from Vram until full, then verify fail-closed.
            let vram_a = pool.lease_in_tier(PageTier::Vram, 70 - reserved).unwrap();
            assert_eq!(vram_a.tier_counts(), (70 - reserved, 0));
            assert!(vram_a
                .pages()
                .iter()
                .all(|&p| pool.page_tier(p) == Some(PageTier::Vram)));
            let verr = pool.lease_in_tier(PageTier::Vram, 1).unwrap_err();
            assert_eq!(
                verr,
                KvPoolExhausted {
                    wanted: 1,
                    available: 0
                }
            );

            // Freeing returns every page cleanly to its exact originating tier.
            drop(host_a);
            drop(vram_a);
            let ts = pool.tier_stats();
            assert_eq!(ts.vram_free, 70 - reserved);
            assert_eq!(ts.host_vmm_free, 90);
            assert_eq!(pool.free_ids().len(), 160 - reserved);
        }
    }
}

#[test]
fn swap_migrated_pages_demotes_and_promotes_preserving_tags_and_rollback() {
    for policy in [PageAllocPolicy::FirstFit, PageAllocPolicy::Buddy] {
        let pool = PagePool::with_tiers(32, 64, KvHygiene::ReuseAsync, policy);
        let mut prefix = pool.lease(12).unwrap();
        let orig_tag = prefix.tag();
        assert_eq!(prefix.tier_counts(), (12, 0));

        // Demote the first 8 pages from VRAM to HostVmm while keeping the
        // trailing 4 hot pages in VRAM.
        let mut host_dst = pool.lease_in_tier(PageTier::HostVmm, 8).unwrap();
        host_dst.mark_cleared();
        let positions: Vec<usize> = (0..8).collect();
        let displaced = prefix.swap_migrated_pages(&positions, host_dst).unwrap();
        assert_eq!(prefix.tier_counts(), (4, 8));
        assert_eq!(displaced.tier_counts(), (8, 0));
        assert_eq!(prefix.tag(), orig_tag);

        // Every page in `prefix` (both migrated HostVmm and untouched VRAM)
        // must verify under `orig_tag`, and `displaced` under its own tag.
        let checks: Vec<PageTagCheck> = prefix
            .pages()
            .iter()
            .enumerate()
            .map(|(i, &page)| PageTagCheck {
                row: 0,
                slot: i as i64,
                page,
                expected: orig_tag,
            })
            .collect();
        assert!(pool.verify_all(&checks).is_empty());

        // Dropping `displaced` immediately frees those 8 VRAM pages.
        drop(displaced);
        assert_eq!(pool.tier_stats().vram_in_use, 4);
        assert_eq!(pool.tier_stats().vram_free, 28);
        assert_eq!(pool.tier_stats().host_vmm_in_use, 8);

        // Promote 4 of those HostVmm pages back to VRAM.
        let vram_dst = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
        let old_host = prefix.swap_migrated_pages(&[0, 2, 4, 6], vram_dst).unwrap();
        assert_eq!(prefix.tier_counts(), (8, 4));
        assert_eq!(old_host.tier_counts(), (0, 4));
        drop(old_host);
        assert_eq!(pool.tier_stats().vram_in_use, 8);
        assert_eq!(pool.tier_stats().host_vmm_in_use, 4);

        // Fail-closed error cases must leave `prefix` completely untouched.
        let snapshot = prefix.pages().to_vec();
        let bad_len = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
        assert_eq!(
            prefix.swap_migrated_pages(&[0], bad_len).unwrap_err(),
            PagePoolError::InvalidMigration {
                expected: 1,
                got: 2
            }
        );
        let bad_dup = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
        assert_eq!(
            prefix.swap_migrated_pages(&[1, 1], bad_dup).unwrap_err(),
            PagePoolError::DuplicateMigrationIndex { index: 1 }
        );
        let bad_oob = pool.lease_in_tier(PageTier::HostVmm, 1).unwrap();
        assert_eq!(
            prefix.swap_migrated_pages(&[12], bad_oob).unwrap_err(),
            PagePoolError::MigrationIndexOutOfRange { index: 12, len: 12 }
        );
        let foreign_pool = PagePool::with_tiers(8, 8, KvHygiene::Off, policy);
        let foreign_dst = foreign_pool.lease_in_tier(PageTier::HostVmm, 1).unwrap();
        assert_eq!(
            prefix.swap_migrated_pages(&[0], foreign_dst).unwrap_err(),
            PagePoolError::ForeignLease
        );
        assert_eq!(prefix.pages(), snapshot.as_slice());

        drop(prefix);
        assert_eq!(pool.tier_stats().vram_free, 32);
        assert_eq!(pool.tier_stats().host_vmm_free, 64);
    }
}

#[test]
fn swap_migrated_pages_reuses_storage_and_preserves_first_error_and_order() {
    let pool = PagePool::with_tiers(16, 16, KvHygiene::Off, PageAllocPolicy::FirstFit);
    let mut source = pool.lease(8).unwrap();
    let before = source.pages().to_vec();
    for (positions, expected) in [
        (
            [3, 1, 3, 8],
            PagePoolError::DuplicateMigrationIndex { index: 3 },
        ),
        (
            [0, 2, 8, 9],
            PagePoolError::MigrationIndexOutOfRange { index: 8, len: 8 },
        ),
        (
            [8, 1, 1, 2],
            PagePoolError::MigrationIndexOutOfRange { index: 8, len: 8 },
        ),
    ] {
        let dst = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
        assert_eq!(
            source.swap_migrated_pages(&positions, dst).unwrap_err(),
            expected
        );
        assert_eq!(source.pages(), before);
        assert_eq!(pool.tier_stats().host_vmm_in_use, 0);
    }
    for positions in [[0, 2, 4, 6], [7, 1, 5, 3]] {
        let dst = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
        let storage = dst.pages().as_ptr();
        let incoming = dst.pages().to_vec();
        let tag = dst.tag();
        let displaced = source.swap_migrated_pages(&positions, dst).unwrap();
        assert_eq!(displaced.pages().as_ptr(), storage);
        assert_eq!(displaced.tag(), tag);
        for (i, pos) in positions.into_iter().enumerate() {
            assert_eq!(source.pages()[pos], incoming[i]);
            assert_eq!(displaced.pages()[i], before[pos]);
        }
    }
    assert_eq!(source.tier_counts(), (0, 8));
    assert_eq!(pool.tier_stats().vram_in_use, 0);
}

#[test]
fn swap_migrated_pages_preserves_pending_clear_entries_on_displaced_lease() {
    let pool = PagePool::with_tiers(16, 16, KvHygiene::ReuseAsync, PageAllocPolicy::FirstFit);
    // Dirty VRAM pages 0..6 by leasing and freeing once under ReuseAsync.
    let initial = pool.lease(6).unwrap();
    drop(initial);

    // Re-lease 6 dirty VRAM pages without calling `mark_cleared()`.
    let mut prefix = pool.lease(6).unwrap();
    assert_eq!(prefix.clear_list().len(), 6);
    let displaced_expected = vec![prefix.pages()[1], prefix.pages()[4]];
    let retained_expected = vec![
        prefix.pages()[0],
        prefix.pages()[2],
        prefix.pages()[3],
        prefix.pages()[5],
    ];

    // Lease 2 fresh HostVmm destination pages (clean on first use).
    let host_dst = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    assert!(host_dst.clear_list().is_empty());

    let displaced = prefix.swap_migrated_pages(&[1, 4], host_dst).unwrap();
    assert_eq!(displaced.clear_list(), displaced_expected.as_slice());
    assert_eq!(prefix.clear_list(), retained_expected.as_slice());

    // Now dirty two HostVmm pages and migrate them into `prefix`: their
    // pending clear entries transfer onto `prefix.clear_list()`.
    let dirty_host_seed = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    drop(dirty_host_seed);
    let dirty_host_dst = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
    let dirty_host_ids = dirty_host_dst.clear_list().to_vec();
    assert_eq!(dirty_host_ids.len(), 2);

    let displaced2 = prefix.swap_migrated_pages(&[0, 5], dirty_host_dst).unwrap();
    assert_eq!(
        displaced2.clear_list(),
        &[retained_expected[0], retained_expected[3]]
    );
    let mut expected_prefix_clear = vec![retained_expected[1], retained_expected[2]];
    expected_prefix_clear.extend_from_slice(&dirty_host_ids);
    assert_eq!(prefix.clear_list(), expected_prefix_clear.as_slice());
}

#[test]
fn buddy_zero_alloc_return_matches_sorted_oracle_across_orders_and_two_tier() {
    // 1. Verify BuddyFreeLists order-independence bit-for-bit across every order
    //    on sorted, reversed, multi-run, and pseudo-random shuffled inputs.
    const CAP: usize = 512;
    let mut base_pages: Vec<u64> = (0..CAP as u64).filter(|p| p % 5 != 0).collect();
    let mut sorted_buddy = BuddyFreeLists::new(CAP);
    sorted_buddy.insert_pages(&base_pages);

    let mut rev_pages = base_pages.clone();
    rev_pages.reverse();
    let mut rev_buddy = BuddyFreeLists::new(CAP);
    rev_buddy.insert_pages(&rev_pages);

    let mut shuffled = base_pages.clone();
    let mut state = 0x5EED_1234_5678_9ABCu64;
    for i in (1..shuffled.len()).rev() {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let j = (state >> 33) as usize % (i + 1);
        shuffled.swap(i, j);
    }
    let mut shuf_buddy = BuddyFreeLists::new(CAP);
    shuf_buddy.insert_pages(&shuffled);

    for order in 0..=sorted_buddy.max_order() {
        assert_eq!(
            rev_buddy.orders[order].iter_starts(order),
            sorted_buddy.orders[order].iter_starts(order),
            "reversed insert diverged at order {order}"
        );
        assert_eq!(
            shuf_buddy.orders[order].iter_starts(order),
            sorted_buddy.orders[order].iter_starts(order),
            "shuffled insert diverged at order {order}"
        );
    }
    assert_eq!(rev_buddy.non_empty_mask, sorted_buddy.non_empty_mask);
    assert_eq!(shuf_buddy.non_empty_mask, sorted_buddy.non_empty_mask);
    let _ = &mut base_pages;

    // 2. Two-tier mixed VRAM + Host-VMM return coalesces back to full capacity
    //    with zero leaks and exact order bitset restoration.
    let pool = PagePool::with_tiers(128, 256, KvHygiene::Strict, PageAllocPolicy::Buddy);
    // Hold `pool.inner` mutex on the SAME thread and verify all 7 lock-free
    // immutable accessors return exact values without deadlocking!
    {
        let _guard = pool.inner.lock().unwrap();
        assert_eq!(pool.capacity(), 384);
        assert_eq!(pool.vram_boundary(), 128);
        assert_eq!(pool.policy(), PageAllocPolicy::Buddy);
        assert_eq!(pool.hygiene(), KvHygiene::Strict);
        assert!(pool.has_host_vmm_tier());
        assert!(!pool.is_host_vmm_page(0));
        assert!(!pool.is_host_vmm_page(127));
        assert!(pool.is_host_vmm_page(128));
        assert!(pool.is_host_vmm_page(383));
        assert!(!pool.is_host_vmm_page(384));
        assert_eq!(pool.page_tier(1), Some(PageTier::Vram));
        assert_eq!(pool.page_tier(128), Some(PageTier::HostVmm));
        assert_eq!(pool.page_tier(384), None);
    }

    // Interleave VRAM and Host-VMM pages inside one mixed lease via append + swap,
    // then drop and verify both tier buddy trees coalesce cleanly.
    let mut mixed = pool.lease_in_tier(PageTier::Vram, 32).unwrap();
    let mut host_a = pool.lease_in_tier(PageTier::HostVmm, 24).unwrap();
    let mut vram_b = pool.lease_in_tier(PageTier::Vram, 16).unwrap();
    let mut host_b = pool.lease_in_tier(PageTier::HostVmm, 40).unwrap();
    mixed.append(&mut host_a).unwrap();
    mixed.append(&mut vram_b).unwrap();
    mixed.append(&mut host_b).unwrap();
    assert_eq!(mixed.tier_counts(), (48, 64));
    drop(mixed);
    assert_eq!(pool.tier_stats().vram_free, 127); // page 0 reserved under Strict
    assert_eq!(pool.tier_stats().host_vmm_free, 256);
    let pure_host = pool.lease_in_tier(PageTier::HostVmm, 128).unwrap();
    drop(pure_host);
    assert_eq!(pool.tier_stats().host_vmm_free, 256);
}

#[test]
#[ignore = "PR4 off-card CPU benchmark: two-tier Buddy return & lock-free PagePool accessors"]
fn bench_page_pool_two_tier_return_and_lockfree_accessors() {
    use std::time::Instant;

    let pool = PagePool::with_tiers(16_384, 32_768, KvHygiene::Off, PageAllocPolicy::Buddy);

    // 1. Two-tier mixed VRAM + Host-VMM Buddy lease+return churn (zero-alloc return).
    {
        const ITERS: usize = 8_192;
        let t0 = Instant::now();
        for _ in 0..ITERS {
            let mut l = pool.lease_in_tier(PageTier::Vram, 32).unwrap();
            let mut h = pool.lease_in_tier(PageTier::HostVmm, 32).unwrap();
            l.append(&mut h).unwrap();
            drop(l);
        }
        let ns = t0.elapsed().as_secs_f64() * 1e9 / ITERS as f64;
        eprintln!("PR4_BENCH page_pool_two_tier_mixed64_lease_return ns_per_op={ns:.1}");
    }

    // 2. 8-thread concurrent immutable accessor queries (lock-free vs Mutex).
    {
        const THREADS: usize = 8;
        const QUERIES: usize = 500_000;
        let barrier = Arc::new(std::sync::Barrier::new(THREADS));
        let t0 = Instant::now();
        let mut sum = 0usize;
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..THREADS)
                .map(|tid| {
                    let p = pool.clone();
                    let b = Arc::clone(&barrier);
                    s.spawn(move || {
                        b.wait();
                        let mut local = 0usize;
                        for i in 0..QUERIES {
                            let pid = ((i + tid * 97) % 49_152) as u64;
                            local += usize::from(p.is_host_vmm_page(pid));
                            local += usize::from(p.page_tier(pid) == Some(PageTier::Vram));
                            local += usize::from(p.has_host_vmm_tier());
                        }
                        local
                    })
                })
                .collect();
            for h in handles {
                sum += h.join().unwrap();
            }
        });
        let total_q = THREADS * QUERIES * 3;
        let ns = t0.elapsed().as_secs_f64() * 1e9 / total_q as f64;
        eprintln!(
            "PR4_BENCH page_pool_8t_immutable_accessors queries={total_q} ns_per_query={ns:.2} sum={sum}"
        );
    }
}

#[test]
fn partition_by_index_and_append_ordered_preserve_tags_clear_lists_and_pool_invariants() {
    let pool = PagePool::with_hygiene(64, KvHygiene::Strict);
    // Dirty all pages once so `to_clear` propagation is exercised.
    {
        let dirty = pool.lease(32).expect("seed dirty");
        drop(dirty);
    }
    let mut lease = pool.lease(16).expect("lease 16 logical pages");
    let original_tag = lease.tag();
    let original_pages: Vec<u64> = lease.pages().to_vec();
    assert_eq!(pool.in_use(), 16);

    // Rank 1 keeps g % 4 == 1 (4 pages), atomically moving 12 pages to `dropped`.
    let dropped = lease
        .partition_by_index(|idx, _| idx % 4 == 1)
        .expect("partition succeeds");
    assert_eq!(lease.len(), 4);
    assert_eq!(dropped.len(), 12);
    assert_eq!(
        lease.pages(),
        &[
            original_pages[1],
            original_pages[5],
            original_pages[9],
            original_pages[13]
        ]
    );
    assert_eq!(lease.clear_list().len(), 4);
    assert_eq!(dropped.clear_list().len(), 12);
    assert_eq!(
        pool.in_use(),
        16,
        "no page freed before dropped is released"
    );

    drop(dropped);
    assert_eq!(pool.in_use(), 4, "3/4 of pages immediately freed to pool");
    assert!(pool
        .verify_all(lease.pages().iter().map(|&page| PageTagCheck {
            row: 0,
            slot: 0,
            page,
            expected: original_tag,
        }))
        .is_empty());

    // Reassemble 12 fresh pages into canonical logical order `[0..16)`.
    let mut fresh = pool.lease(12).expect("lease 12 replacement pages");
    let mut canonical = vec![0u64; 16];
    let mut fresh_idx = 0usize;
    for (g, slot) in canonical.iter_mut().enumerate() {
        if g % 4 == 1 {
            *slot = lease.pages()[g / 4];
        } else {
            *slot = fresh.pages()[fresh_idx];
            fresh_idx += 1;
        }
    }
    // Reject non-permutation without mutating either lease.
    let mut bad_order = canonical.clone();
    bad_order[0] = bad_order[1];
    assert!(lease.append_ordered(&mut fresh, &bad_order).is_err());
    assert_eq!(lease.len(), 4);
    assert_eq!(fresh.len(), 12);

    lease
        .append_ordered(&mut fresh, &canonical)
        .expect("append_ordered succeeds");
    assert_eq!(lease.pages(), canonical.as_slice());
    assert_eq!(pool.in_use(), 16);
    assert!(pool
        .verify_all(lease.pages().iter().map(|&page| PageTagCheck {
            row: 0,
            slot: 0,
            page,
            expected: original_tag,
        }))
        .is_empty());
    drop(fresh);
    assert_eq!(pool.in_use(), 16, "empty moved tail drop frees nothing");
    drop(lease);
    assert_eq!(pool.in_use(), 0, "final release returns 100% of pages");
}

#[test]
fn mixed_lease_splits_preserve_vram_headroom_at_each_cut() {
    for policy in [PageAllocPolicy::FirstFit, PageAllocPolicy::Buddy] {
        let pool = PagePool::with_tiers(8, 8, KvHygiene::Off, policy);
        for cut in 0..=8 {
            let mut tail = pool.lease_in_tier(PageTier::Vram, 4).unwrap();
            let mut host = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
            tail.append(&mut host).unwrap();
            let prefix = tail.split_prefix(cut).unwrap();
            for limit in [0, 7, 8, 9, 16, u64::MAX] {
                for lease in [&prefix, &tail, &host] {
                    assert_eq!(
                        lease.pages_below(limit),
                        lease.pages().iter().filter(|&&id| id < limit).count()
                    );
                }
            }
            assert_eq!(prefix.pages_below(8) + tail.pages_below(8), 4);
        }
    }
}

#[test]
fn lease_tier_counts_are_cached_and_track_every_page_list_mutation() {
    for policy in [PageAllocPolicy::FirstFit, PageAllocPolicy::Buddy] {
        let pool = PagePool::with_tiers(32, 64, KvHygiene::Off, policy);
        let boundary = pool.vram_boundary() as u64;
        let total = pool.capacity() as u64;

        let mut vram = pool.lease_in_tier(PageTier::Vram, 12).unwrap();
        let mut host = pool.lease_in_tier(PageTier::HostVmm, 8).unwrap();
        assert_eq!(vram.tier_counts(), (12, 0));
        assert_eq!(host.tier_counts(), (0, 8));
        assert_eq!(vram.host_vmm_pages_in_range(boundary, total), 0);
        assert_eq!(host.host_vmm_pages_in_range(boundary, total), 8);

        // split_prefix moves the leading pages into a new lease.
        let mut prefix = vram.split_prefix(5).unwrap();
        assert_eq!(prefix.tier_counts(), (5, 0));
        assert_eq!(vram.tier_counts(), (7, 0));

        // append and prepend merge counts and clear the moved source.
        prefix.append(&mut host).unwrap();
        assert_eq!(prefix.tier_counts(), (5, 8));
        assert_eq!(host.tier_counts(), (0, 0));
        assert_eq!(prefix.host_vmm_pages_in_range(boundary, total), 8);

        let mut head = vram.split_prefix(2).unwrap();
        prefix.prepend(&mut head).unwrap();
        assert_eq!(prefix.tier_counts(), (7, 8));
        assert_eq!(head.tier_counts(), (0, 0));
        assert_eq!(prefix.host_vmm_pages_in_range(boundary, total), 8);

        // partition_by_index splits both tier counts between kept and dropped.
        let before: Vec<u64> = prefix.pages().to_vec();
        let expected_kept_vram = before
            .iter()
            .enumerate()
            .filter(|(idx, p)| idx % 2 == 0 && **p < boundary)
            .count();
        let expected_kept_host = before
            .iter()
            .enumerate()
            .filter(|(idx, p)| idx % 2 == 0 && **p >= boundary)
            .count();
        let dropped = prefix.partition_by_index(|idx, _| idx % 2 == 0).unwrap();
        assert_eq!(
            prefix.tier_counts(),
            (expected_kept_vram, expected_kept_host)
        );
        assert_eq!(
            dropped.tier_counts(),
            (7 - expected_kept_vram, 8 - expected_kept_host)
        );

        // append_ordered changes page order but preserves exact counts.
        let mut fresh = pool.lease(4).unwrap();
        let fresh_counts = fresh.tier_counts();
        let prefix_counts = prefix.tier_counts();
        let mut canonical = prefix.pages().to_vec();
        canonical.extend_from_slice(fresh.pages());
        canonical.reverse();
        prefix.append_ordered(&mut fresh, &canonical).unwrap();
        assert_eq!(prefix.pages(), canonical.as_slice());
        assert_eq!(
            prefix.tier_counts(),
            (
                prefix_counts.0 + fresh_counts.0,
                prefix_counts.1 + fresh_counts.1
            )
        );
        assert_eq!(fresh.tier_counts(), (0, 0));

        // lease_wave caches each lane's counts on construction.
        let wave = pool.lease_wave(&[2, 3]).unwrap();
        for (lease, count) in wave.iter().zip([2usize, 3usize]) {
            let expected_vram = lease.pages().iter().filter(|&&p| p < boundary).count();
            assert_eq!(lease.tier_counts(), (expected_vram, count - expected_vram));
        }

        // Synthetic mismatched bounds keep the exact page-id scan.
        let pages_after: Vec<u64> = prefix.pages().to_vec();
        let shifted_boundary = boundary + 1;
        let expected_shifted = pages_after
            .iter()
            .filter(|&&p| p >= shifted_boundary && p < total)
            .count();
        assert_eq!(
            prefix.host_vmm_pages_in_range(shifted_boundary, total),
            expected_shifted
        );
        let expected_truncated = pages_after
            .iter()
            .filter(|&&p| p >= boundary && p < total - 1)
            .count();
        assert_eq!(
            prefix.host_vmm_pages_in_range(boundary, total - 1),
            expected_truncated
        );

        // swap_migrated_pages updates both source and displaced counts.
        let swap_pool = PagePool::with_tiers(16, 16, KvHygiene::Off, policy);
        let mut source = swap_pool.lease_in_tier(PageTier::Vram, 4).unwrap();
        let dst = swap_pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
        assert_eq!(source.tier_counts(), (4, 0));
        assert_eq!(dst.tier_counts(), (0, 2));
        let displaced = source.swap_migrated_pages(&[0, 2], dst).unwrap();
        assert_eq!(source.tier_counts(), (2, 2));
        assert_eq!(displaced.tier_counts(), (2, 0));
    }
}

#[test]
fn verify_i32_slices_matches_verify_all_across_hits_free_oob_and_negative_ids() {
    let pool = PagePool::new(16);
    let lease_a = pool.lease(4).expect("lease a");
    let lease_b = pool.lease(4).expect("lease b");
    let lease_free = pool.lease(2).expect("lease free");
    let a_pages: Vec<i32> = lease_a.pages().iter().map(|&p| p as i32).collect();
    let b_pages: Vec<i32> = lease_b.pages().iter().map(|&p| p as i32).collect();
    let free_pages: Vec<i32> = lease_free.pages().iter().map(|&p| p as i32).collect();
    let tag_a = lease_a.tag();
    let tag_b = lease_b.tag();
    let tag_free = lease_free.tag();
    drop(lease_free);

    let mixed_oob = [a_pages[0], 16, 999, -1, -7, i32::MIN, b_pages[0]];
    let negative_only = [-1, i32::MIN, 32];
    let empty: [i32; 0] = [];
    let spans: [(usize, i64, &[i32], u64); 7] = [
        (0, 10, &empty, tag_a),
        (1, 11, &a_pages, tag_a),
        (2, 12, &b_pages, tag_b),
        (3, 13, &b_pages, tag_a),
        (4, 14, &free_pages, tag_free),
        (5, 15, &mixed_oob, tag_a),
        (6, 16, &negative_only, u64::MAX),
    ];

    let checks: Vec<PageTagCheck> = spans
        .iter()
        .flat_map(|&(row, slot, pages, expected)| {
            pages.iter().map(move |&page| PageTagCheck {
                row,
                slot,
                page: page as u64,
                expected,
            })
        })
        .collect();

    let got = pool.verify_i32_slices(spans);
    let want = pool.verify_all(&checks);
    assert_eq!(got, want);
    assert!(!got.is_empty());
    // Healthy-only subset returns empty mismatches.
    assert!(pool
        .verify_i32_slices([
            (0, 10, a_pages.as_slice(), tag_a),
            (1, 11, b_pages.as_slice(), tag_b)
        ])
        .is_empty());
}
