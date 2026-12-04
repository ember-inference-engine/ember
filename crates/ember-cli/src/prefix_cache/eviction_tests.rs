//! The eviction policy's unit tests. Moved out of `prefix_cache.rs` unchanged.
use super::*;

const PAGE: u32 = 128;
const PAGE_BYTES: u64 = 65_536;
const RING: (i64, i64) = (2, 10);

fn text(len: usize, seed: u32) -> Prompt {
    Prompt {
        tokens: (0..len)
            .map(|i| seed.wrapping_mul(131).wrapping_add((i as u32 * 7) % 977))
            .collect(),
        render: RenderIdentity {
            style: 0,
            thinking: false,
        },
        images: Vec::new(),
        images_unknown: false,
        page_tokens: PAGE,
    }
}

fn fixture(pages: u64) -> (SoundTable, Sim) {
    (
        SoundTable::new(RING.0, RING.1, RowAliasing::PerSlot)
            .with_capacity(Capacity::new(pages, PAGE_BYTES)),
        Sim::new(PAGE, Some(64)),
    )
}

fn record_at(
    table: &mut SoundTable,
    sim: &mut Sim,
    slot: i64,
    generation: i64,
    prompt: &Prompt,
) -> StoreOutcome {
    let consumed = (prompt.tokens.len() - 1) / PAGE as usize * PAGE as usize;
    sim.snapshot(slot, consumed as i64, generation);
    table.record(
        prompt,
        slot,
        generation,
        Endpoint::Split { consumed },
        Request::default(),
        crate::prefix_cache::StateArm::Dense,
        &Capabilities::default(),
        sim,
    )
}

/// A 129-token prompt leaves the whole first page as its split span.
fn store(
    table: &mut SoundTable,
    sim: &mut Sim,
    slot: i64,
    generation: i64,
    seed: u32,
) -> StoreOutcome {
    record_at(table, sim, slot, generation, &text(129, seed))
}

fn hit(slot: i64, prefix_seq: u64) -> Hit {
    Hit {
        prefix_len: 128,
        prefix_slot: slot,
        prefix_seq,
        snapshot_slot: 2,
        state_slot: 1,
        generation: 999,
        page_tokens: PAGE,
    }
}

fn slots(table: &SoundTable) -> Vec<i64> {
    let mut slots: Vec<i64> = table.entries().iter().map(|e| e.slot).collect();
    slots.sort_unstable();
    slots
}

/// A pin is not advisory: capacity admission skips it, reports the skip, and
/// the pinned entry stays restorable through all the pressure.
#[test]
fn a_pin_survives_eviction_pressure_until_it_is_released() {
    let (mut table, mut sim) = fixture(2);
    assert_eq!(store(&mut table, &mut sim, 2, 1, 1), StoreOutcome::Stored);
    assert_eq!(store(&mut table, &mut sim, 3, 2, 2), StoreOutcome::Stored);
    table.pin(2).expect("a resident entry pins");
    for i in 0..6 {
        assert_eq!(
            store(&mut table, &mut sim, 4 + i, 3 + i, (10 + i) as u32),
            StoreOutcome::Stored
        );
        assert!(slots(&table).contains(&2), "the pin survives pressure {i}");
    }
    let m = table.metrics();
    assert_eq!(m.entries, 2);
    assert_eq!(m.evictions_capacity, 6);
    assert_eq!(m.pinned_avoided, 6);
    assert_eq!(m.bytes, 2 * PAGE_BYTES);
    assert_eq!((m.capacity_pages, m.capacity_bytes), (Some(2), Some(2 * PAGE_BYTES)));
    let source_seq = table.entries().iter().find(|e| e.slot == 2).unwrap().seq;
    table.restore(&hit(2, source_seq)).expect("the pinned source is restorable");
    table.unpin(2);
    assert_eq!(store(&mut table, &mut sim, 10, 20, 99), StoreOutcome::Stored);
    assert!(!slots(&table).contains(&2), "released, it is a normal victim");

    // Ownership invalidation drops the pin with the entry, so a reused row
    // is not skipped forever by a stale pin.
    let live = *slots(&table).last().unwrap();
    table.pin(live).unwrap();
    table.note_snapshot_write(live);
    assert!(table.entries().iter().all(|e| e.slot != live));
    assert_eq!(table.pin(live), Err(CacheError::EvictedPrefix { slot: live }));
    assert_eq!(store(&mut table, &mut sim, live, 30, 123), StoreOutcome::Stored);
    assert!(table.evict(live).is_ok(), "the reused row is explicitly evictable");
}

/// The same operations evict the same rows in the same order, and the order
/// is least-recently-used.
#[test]
fn eviction_order_is_deterministic_lru() {
    fn sequence() -> (Vec<i64>, CacheMetrics) {
        let (mut table, mut sim) = fixture(2);
        for i in 0..4 {
            assert_eq!(
                store(&mut table, &mut sim, 2 + i, i + 1, i as u32 + 1),
                StoreOutcome::Stored
            );
        }
        (slots(&table), table.metrics())
    }
    assert_eq!(sequence(), sequence(), "same operations, same victims");
    let (remaining, metrics) = sequence();
    assert_eq!(remaining, vec![4, 5]);
    assert_eq!((metrics.evictions_capacity, metrics.evictions_explicit), (2, 0));

    // Prove usage, not insertion, is the order: touch the older entry.
    let (mut table, mut sim) = fixture(2);
    sim.prefill(0, 2);
    let older = text(129, 7);
    let newer = text(129, 8);
    assert_eq!(record_at(&mut table, &mut sim, 8, 1, &older), StoreOutcome::Stored);
    assert_eq!(record_at(&mut table, &mut sim, 9, 2, &newer), StoreOutcome::Stored);
    let touched = table
        .admit(
            &text(257, 7),
            16,
            Path::Single,
            Request::default(),
            &Capabilities::default(),
            &sim,
        )
        .expect("the older entry is a hit");
    assert_eq!(touched.prefix_slot, 8);
    assert_eq!((table.metrics().hits, table.metrics().misses), (1, 0));
    assert_eq!(store(&mut table, &mut sim, 10, 3, 9), StoreOutcome::Stored);
    assert_eq!(slots(&table), vec![8, 10], "the newer is the victim");
}

/// The three refusals by name: restore of an evicted prefix, pin while
/// evicting, and one entry larger than the whole capacity.
#[test]
fn the_three_typed_eviction_refusals_are_named() {
    let (mut table, mut sim) = fixture(2);
    store(&mut table, &mut sim, 2, 1, 1);
    store(&mut table, &mut sim, 3, 2, 2);
    assert_eq!(table.select_victim(), Some(2));
    assert_eq!(table.pin(2), Err(CacheError::PinDuringEviction { slot: 2 }));
    assert_eq!(table.pin(2).unwrap_err().code(), "pin_during_eviction");
    let evicted = table.commit_eviction(EvictionReason::Capacity).unwrap();
    assert_eq!(
        (evicted.slot, evicted.reason, evicted.pages, evicted.bytes),
        (2, EvictionReason::Capacity, 1, PAGE_BYTES)
    );
    assert_eq!(evicted.reason.code(), "capacity");
    assert_eq!(table.pin(2), Err(CacheError::EvictedPrefix { slot: 2 }));
    assert_eq!(table.restore(&hit(2, 0)), Err(CacheError::EvictedPrefix { slot: 2 }));
    assert_eq!(
        table.restore(&hit(2, 0)).unwrap_err().code(),
        "evicted_prefix"
    );
    assert_eq!(table.metrics().evictions(), 1);

    let (mut small, mut large_sim) = fixture(1);
    let large = text(257, 42);
    large_sim.snapshot(2, 256, 1);
    assert_eq!(
        small.record(
            &large,
            2,
            1,
            Endpoint::Split { consumed: 256 },
            Request::default(),
            crate::prefix_cache::StateArm::Dense,
            &Capabilities::default(),
            &large_sim
        ),
        StoreOutcome::Rejected(CacheError::EntryTooLarge {
            pages: 2,
            capacity_pages: 1
        })
    );
    assert_eq!(
        CacheError::EntryTooLarge {
            pages: 2,
            capacity_pages: 1
        }
        .code(),
        "entry_too_large"
    );
    assert_eq!(small.metrics().entries, 0);
    assert_eq!(small.metrics().bytes, 0);
    assert_eq!(small.metrics().evictions(), 0);

    // Capacity admission refuses *before* evicting when the pinned pages
    // already leave no room: the unpinned victim must survive the refusal.
    let (mut capped, mut capped_sim) = fixture(4);
    assert_eq!(record_at(&mut capped, &mut capped_sim, 2, 1, &text(257, 60)), StoreOutcome::Stored);
    capped.pin(2).unwrap();
    assert_eq!(store(&mut capped, &mut capped_sim, 3, 2, 61), StoreOutcome::Stored);
    assert_eq!(
        record_at(&mut capped, &mut capped_sim, 4, 3, &text(385, 62)),
        StoreOutcome::Rejected(CacheError::PinDuringEviction { slot: 2 })
    );
    assert_eq!(slots(&capped), vec![2, 3], "no victim was spent on a failed store");
    assert_eq!(capped.metrics().evictions(), 0);
}

/// A restore it could not serve is refused, and nothing rebuilds the entry.
#[test]
fn an_evicted_entry_is_never_silently_rebuilt() {
    let (mut table, mut sim) = fixture(2);
    let prompt = text(129, 5);
    assert_eq!(record_at(&mut table, &mut sim, 2, 1, &prompt), StoreOutcome::Stored);
    table.pin(2).unwrap();
    assert_eq!(table.evict(2), Err(CacheError::PinDuringEviction { slot: 2 }));
    table.unpin(2);
    assert_eq!(table.evict(2).unwrap().reason, EvictionReason::Explicit);
    assert_eq!(table.metrics().evictions_explicit, 1);
    table.unpin(2); // the release path is idempotent after an error
    assert_eq!(table.restore(&hit(2, 0)), Err(CacheError::EvictedPrefix { slot: 2 }));

    sim.snapshot(3, 128, 2);
    assert_eq!(
        table.record(
            &prompt,
            3,
            2,
            Endpoint::Split { consumed: 128 },
            Request {
                resumed: true,
                mode: ContinuationMode::Ordinary
            },
            crate::prefix_cache::StateArm::Dense,
            &Capabilities::default(),
            &sim
        ),
        StoreOutcome::Resumed
    );
    assert!(table.entries().is_empty(), "nothing was silently rebuilt");
    assert_eq!(table.metrics().bytes, 0);
    let misses = table.metrics().misses;
    assert!(matches!(
        table.admit(
            &prompt,
            16,
            Path::Single,
            Request::default(),
            &Capabilities::default(),
            &sim
        ),
        Err(Refusal::Identity)
    ));
    assert_eq!(table.metrics().misses, misses + 1);
    assert_eq!(table.metrics().hits, 0);

    // Same row and same span, different prefix: the granted hit must not
    // pass just because the lengths match.
    let (mut reused, mut reused_sim) = fixture(2);
    let first = text(129, 11);
    let second = text(129, 12);
    assert_eq!(record_at(&mut reused, &mut reused_sim, 2, 1, &first), StoreOutcome::Stored);
    let first_seq = reused.entries().iter().find(|e| e.slot == 2).unwrap().seq;
    assert_eq!(record_at(&mut reused, &mut reused_sim, 2, 2, &second), StoreOutcome::Stored);
    assert_eq!(
        reused.restore(&hit(2, first_seq)),
        Err(CacheError::EvictedPrefix { slot: 2 })
    );
}

/// 1,000 insert/evict cycles: after every operation `bytes` equals the sum
/// over resident entries, and the final drain is the zero-byte baseline.
#[test]
fn a_thousand_insert_evict_cycles_keep_the_accounting_exact() {
    const CYCLES: usize = 1_000;
    let (mut table, mut sim) = fixture(4);
    assert_eq!((table.metrics().entries, table.metrics().bytes), (0, 0));
    for cycle in 0..CYCLES {
        let slot = RING.0 + (cycle as i64 % 9);
        assert_eq!(
            store(&mut table, &mut sim, slot, cycle as i64 + 1, cycle as u32),
            StoreOutcome::Stored,
            "cycle {cycle}"
        );
        let m = table.metrics();
        let manual: u64 = table.entries().iter().map(|e: &Entry| e.pages() * PAGE_BYTES).sum();
        assert_eq!((m.bytes, m.entries as usize, m.pages), (manual, table.entries().len(), manual / PAGE_BYTES));
        assert!(m.pages <= 4);
        assert_eq!(m.pinned_avoided, 0);
        assert_eq!(table.pages_used, m.pages, "the incremental gauge agrees");
    }
    assert_eq!(table.metrics().evictions(), CYCLES as u64 - 4);

    // A three-page entry over two one-page entries: two victims, three
    // pages charged, and the byte figure follows the page count.
    let (mut multi, mut multi_sim) = fixture(3);
    assert_eq!(store(&mut multi, &mut multi_sim, 2, 1, 1), StoreOutcome::Stored);
    assert_eq!(store(&mut multi, &mut multi_sim, 3, 2, 2), StoreOutcome::Stored);
    let big = text(385, 77);
    multi_sim.snapshot(4, 384, 3);
    assert_eq!(
        multi.record(
            &big,
            4,
            3,
            Endpoint::Split { consumed: 384 },
            Request::default(),
            crate::prefix_cache::StateArm::Dense,
            &Capabilities::default(),
            &multi_sim
        ),
        StoreOutcome::Stored
    );
    assert_eq!(slots(&multi), vec![4]);
    assert_eq!(
        (multi.metrics().pages, multi.metrics().bytes, multi.metrics().evictions_capacity),
        (3, 3 * PAGE_BYTES, 2)
    );
    for slot in table.entries().iter().map(|e| e.slot).collect::<Vec<_>>() {
        assert_eq!(table.evict(slot).unwrap().reason, EvictionReason::Explicit);
    }
    let d = table.metrics();
    assert_eq!(
        (d.entries, d.pages, d.bytes, d.evictions_capacity, d.evictions_explicit),
        (0, 0, 0, CYCLES as u64 - 4, 4)
    );
    assert_eq!(d.evictions(), CYCLES as u64);
}

#[test]
fn indexed_sound_table_preserves_lru_touch_pins_and_admit_precedence() {
    let (mut table, mut sim) = fixture(3);
    sim.prefill(0, 8);
    let p_a = text(129, 1);
    let p_b = text(129, 2);
    let p_c = text(129, 3);
    assert_eq!(record_at(&mut table, &mut sim, 2, 1, &p_a), StoreOutcome::Stored);
    assert_eq!(record_at(&mut table, &mut sim, 3, 2, &p_b), StoreOutcome::Stored);
    assert_eq!(record_at(&mut table, &mut sim, 4, 3, &p_c), StoreOutcome::Stored);

    // Pinning slot 2 makes slot 3 the LRU victim and counts pinned_avoided.
    table.pin(2).unwrap();
    assert_eq!(table.select_victim(), Some(3));
    assert_eq!(table.metrics().pinned_avoided, 1);
    // Unpinning slot 2 returns it to unpinned_lru; once pending victim 3 is
    // evicted, slot 2 becomes the next LRU victim.
    assert_eq!(
        table.commit_eviction(EvictionReason::Capacity).unwrap().slot,
        3
    );
    table.unpin(2);
    // Touching slot 2 via a hit bumps its last_used past slot 4.
    let hit_a = table
        .admit(
            &p_a,
            8,
            Path::Single,
            Request::default(),
            &Capabilities::default(),
            &sim,
        )
        .expect("slot 2 hits");
    assert_eq!(hit_a.prefix_slot, 2);
    assert_eq!(table.select_victim(), Some(4));

    // Mode > Arm > Identity refusal precedence in admit_inner even with
    // pre-filtering before `continues(prompt)`.
    let mut mode_table = SoundTable::new(2, 10, RowAliasing::PerSlot);
    let mut mode_sim = Sim::new(PAGE, Some(32));
    mode_sim.prefill(0, 8);
    let long_p = text(257, 9);
    mode_sim.snapshot(2, 256, 1);
    assert_eq!(
        mode_table.record(
            &long_p,
            2,
            1,
            Endpoint::Split { consumed: 256 },
            Request {
                mode: ContinuationMode::Ordinary,
                resumed: false,
            },
            crate::prefix_cache::StateArm::Dense,
            &Capabilities::default(),
            &mode_sim,
        ),
        StoreOutcome::Stored
    );
    let short_p = text(129, 9);
    mode_sim.snapshot(3, 128, 2);
    assert_eq!(
        mode_table.record(
            &short_p,
            3,
            2,
            Endpoint::Split { consumed: 128 },
            Request {
                mode: ContinuationMode::Mtp,
                resumed: false,
            },
            crate::prefix_cache::StateArm::Dense,
            &Capabilities::default(),
            &mode_sim,
        ),
        StoreOutcome::Stored
    );
    let mtp_req = Request {
        mode: ContinuationMode::Mtp,
        resumed: false,
    };
    assert_eq!(
        mode_table.admit(
            &long_p,
            8,
            Path::Single,
            mtp_req,
            &Capabilities::default(),
            &mode_sim,
        ),
        Err(Refusal::Mode)
    );
    // Remove the Ordinary entry -> remaining Mtp+Dense entry triggers Refusal::Arm.
    mode_table.forget(2);
    assert_eq!(
        mode_table.admit(
            &long_p,
            8,
            Path::Single,
            mtp_req,
            &Capabilities::default(),
            &mode_sim,
        ),
        Err(Refusal::Arm)
    );
}
