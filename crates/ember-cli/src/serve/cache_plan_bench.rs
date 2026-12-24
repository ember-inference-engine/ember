//! CPU cost of the resident checkpoint planner.
//!
//! The ticket this harness answers is "snapshot planning must not be
//! super-linear in the number of resident checkpoints". The serving store is
//! bounded today by the package's snapshot ring (192 rows in the DSV41
//! package), but the planner must stay honest if a package declares more. The
//! harness builds the real geometry (128-token pages, eight checkpoints per
//! conversation, each checkpoint a parent-linked child) at 100, 1,000, 5,000
//! and 20,000 entries and times every planner call on the request path:
//! admission (index rebuild + lookup), restore choice, publish (parent search +
//! checkpoint insert), ring allocation, eviction and the per-wave metrics view.
//!
//! Run with:
//!
//! ```text
//! RUST_MIN_STACK=33554432 cargo test --bin ember --release \
//!     cache_planning_cost_at_four_store_sizes -- --ignored --nocapture
//! ```
//!
//! The rows print as CSV; each call is repeated and the smallest sample is
//! reported, because the harness itself allocates between samples and a cold
//! page fault is not a planner cost. `publish`/`slot` mutate the store, so they
//! are timed once per size. No assertion is made on wall time: the test asserts
//! the fixture is the shape the numbers claim (entry count, chain depth, pages)
//! and prints the table for the ticket.

use std::collections::{BTreeSet, VecDeque};
use std::time::Instant;

use super::cache::{
    chain_parent_slot, idle_victim_index, insert_checkpoint_releasing, prefix_metrics_view_from,
    take_with_descendants, CachedPrefix, ChainLink, PrefixBoot, CHECKPOINTS_PER_CONVERSATION,
};
use super::pages::SnapshotRing;
use super::tests::{test_boot, test_render};
use crate::prefix_cache::{StateArm, StoreOutcome};
use crate::prefix_hook::ServingPrefixHook;
use crate::session_cache::{BlockChain, SessionIndex};
use ember_core::page_pool::PagePool;

const PAGE_TOKENS: usize = 128;
const SYSTEM_TOKENS: usize = 512;
const CHAIN_LEN: usize = CHECKPOINTS_PER_CONVERSATION;
const TURN_TOKENS: usize = 384;
const SIZES: [usize; 4] = [100, 1_000, 5_000, 20_000];

struct Fixture {
    cached: VecDeque<CachedPrefix>,
    boot: PrefixBoot,
    hook: ServingPrefixHook,
    pool: PagePool,
    next_seq: u64,
    miss: Vec<u32>,
    hit: Vec<u32>,
    hit_slot: i64,
    last_slot: i64,
}

fn page_ids(lease: &ember_core::page_pool::PageLease) -> Vec<i32> {
    lease
        .pages()
        .iter()
        .map(|page| i32::try_from(*page).expect("bench page id fits i32"))
        .collect()
}

/// Build `n` checkpoints as `ceil(n / CHAIN_LEN)` conversations. Every
/// conversation shares the 512-token system prefix, then has its own marker;
/// each later checkpoints extends the previous one by `TURN_TOKENS`, which is
/// the shape the chain store expects (a child's span strictly contains its
/// parent's). Each checkpoint owns only the pages since its parent, while
/// `pages` names the whole composed span, exactly as
/// `insert_checkpoint_releasing` stores it.
fn build(n: usize) -> Fixture {
    build_with_chain(n, CHAIN_LEN)
}

/// [`build`] with an explicit conversation length, so a harness can time a
/// branch that still fits the per-conversation budget
/// ([`CHECKPOINTS_PER_CONVERSATION`]) instead of one that must retire.
fn build_with_chain(n: usize, chain_len: usize) -> Fixture {
    assert!(n >= chain_len, "at least one whole conversation");
    let boot = test_boot(0x11, PAGE_TOKENS as u32);
    let page = PAGE_TOKENS;
    let system: Vec<u32> = (0..SYSTEM_TOKENS as u32).collect();
    let conversations = n.div_ceil(chain_len);
    let pool = PagePool::new(
        conversations
            .saturating_mul(chain_len)
            .saturating_mul(TURN_TOKENS / page + 1)
            .saturating_add(1024),
    );
    let mut cached = VecDeque::with_capacity(n);
    let mut next_seq = 0u64;
    let mut slot = 1_000i64;
    let mut last_slot = slot;
    let mut hit_slot = slot;
    let mut hit: Vec<u32> = Vec::new();
    let mut built = 0usize;
    for group in 0..conversations {
        let marker: u32 = 0x1000_0000 + (group as u32) * 0x100;
        let mut tokens = system.clone();
        tokens.extend((0..TURN_TOKENS as u32).map(|at| marker.wrapping_add(at)));
        let mut composed_pages: Vec<i32> = Vec::new();
        let mut parent: Option<i64> = None;
        let mut previous_span = 0usize;
        for turn in 0..chain_len {
            if built == n {
                break;
            }
            if turn > 0 {
                let at = tokens.len() as u32;
                tokens.extend(
                    (0..TURN_TOKENS as u32)
                        .map(|offset| marker.wrapping_add(at).wrapping_add(offset)),
                );
            }
            let span = tokens.len();
            let owned = span.div_ceil(page) - previous_span.div_ceil(page);
            let lease = pool
                .lease(owned)
                .expect("bench page pool is sized for every checkpoint");
            composed_pages.extend(page_ids(&lease));
            let key = boot.key(tokens.clone(), test_render());
            let domain = key.domain_digest();
            let entry_slot = slot;
            slot += 1;
            let pages = composed_pages.clone();
            cached.push_front(CachedPrefix {
                key,
                slot: entry_slot,
                page_base: 0,
                pages,
                lease: Some(lease),
                stored_pages: span / page,
                page_count: span / page,
                snapshot_pages: 0..0,
                in_use: false,
                shared_readers: 0,
                row_reuse_inflight: false,
                poisoned: false,
                host_origin: None,
                writer: None,
                seq: next_seq,
                last_used: next_seq,
                last_active_ms: 0,
                arm: StateArm::Dense,
                chain: Some(std::sync::Arc::new(BlockChain::new(page, domain, &tokens))),
                link: Some(ChainLink {
                    parent,
                    reply: false,
                    stored_alloc: 0,
                    stored_turns: 0,
                    had_child: false,
                    shared_or_forked: false,
                    reused: false,
                }),
            });
            next_seq += 1;
            previous_span = span;
            parent = Some(entry_slot);
            last_slot = entry_slot;
            if turn == chain_len - 1 {
                hit_slot = entry_slot;
                hit = tokens.clone();
                hit.extend((0..1024u32).map(|at| 0x7000_0000u32.wrapping_add(at)));
            }
            built += 1;
        }
    }
    assert_eq!(cached.len(), n);
    // The miss shares only the system prefix with every checkpoint, so every
    // candidate is refused and the refusal-score scan runs.
    let mut miss = system.clone();
    miss.extend((0..4_096u32).map(|at| 0x5000_0000u32.wrapping_add(at)));
    let fixture = Fixture {
        cached,
        boot,
        hook: ServingPrefixHook::new(),
        pool,
        next_seq,
        miss,
        hit,
        hit_slot,
        last_slot,
    };
    assert_eq!(
        fixture.cached.front().expect("entries").slot,
        fixture.last_slot,
        "deque order is newest first, as serving stores it"
    );
    fixture
}

fn session_index(cached: &VecDeque<CachedPrefix>, page_tokens: usize) -> SessionIndex {
    let mut index = SessionIndex::new(page_tokens, None);
    for entry in cached {
        let Some(chain) = entry.chain.as_ref() else {
            continue;
        };
        let pages = u32::try_from(entry.pages(page_tokens)).unwrap_or(u32::MAX);
        let inserted = match entry.parent_slot() {
            Some(parent) => index.insert_resident_child(
                entry.slot as u64,
                parent as u64,
                std::sync::Arc::clone(chain),
                pages,
                entry.in_use,
                entry.last_used,
            ),
            None => index.insert_resident(
                entry.slot as u64,
                std::sync::Arc::clone(chain),
                pages,
                entry.in_use,
                entry.last_used,
            ),
        };
        let _ = inserted;
    }
    index
}

/// The smallest of `samples` timings, in microseconds.
fn best_us(mut run: impl FnMut(), samples: usize) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..samples {
        let started = Instant::now();
        run();
        best = best.min(started.elapsed().as_secs_f64() * 1_000_000.0);
    }
    best
}

fn lookup_us(fixture: &mut Fixture, ids: &[u32]) -> f64 {
    best_us(
        || {
            let mut index = session_index(&fixture.cached, PAGE_TOKENS);
            let lookup = super::cache::admitted_lookup_with_session_for(
                &fixture.boot,
                &fixture.cached,
                &fixture.boot.key(ids.to_vec(), test_render()),
                0,
                PAGE_TOKENS,
                false,
                super::cache::PrefixExact::Off,
                Some(&mut index),
                None,
            );
            assert!(lookup.index.is_some(), "the fixture must admit a hit");
        },
        5,
    )
}

fn miss_lookup_us(fixture: &mut Fixture) -> f64 {
    let mut index = session_index(&fixture.cached, PAGE_TOKENS);
    let lookup = super::cache::admitted_lookup_with_session_for(
        &fixture.boot,
        &fixture.cached,
        &fixture.boot.key(fixture.miss.clone(), test_render()),
        0,
        PAGE_TOKENS,
        false,
        super::cache::PrefixExact::Off,
        Some(&mut index),
        None,
    );
    assert!(lookup.index.is_none(), "the miss fixture must not hit");
    best_us(
        || {
            let mut index = session_index(&fixture.cached, PAGE_TOKENS);
            let _ = super::cache::admitted_lookup_with_session_for(
                &fixture.boot,
                &fixture.cached,
                &fixture.boot.key(fixture.miss.clone(), test_render()),
                0,
                PAGE_TOKENS,
                false,
                super::cache::PrefixExact::Off,
                Some(&mut index),
                None,
            );
        },
        5,
    )
}

/// Publish one new checkpoint under the last conversation's tail. This is the
/// production sequence: parent search, then the chain insert (which also
/// retires the ninth checkpoint through the per-conversation budget).
fn publish_us(fixture: &mut Fixture) -> f64 {
    let new_span = fixture.hit.len() + TURN_TOKENS;
    let mut lease = fixture
        .pool
        .lease(new_span / PAGE_TOKENS)
        .expect("bench page pool has a tail lease");
    let started = Instant::now();
    let parent = chain_parent_slot(
        &fixture.cached,
        &fixture.boot.key(fixture.hit.clone(), test_render()),
        &fixture.hit,
        StateArm::Dense,
    );
    assert_eq!(parent, Some(fixture.hit_slot), "the tail is the parent");
    let parent_pages = fixture
        .cached
        .iter()
        .find(|entry| entry.slot == fixture.hit_slot)
        .map_or(0, |entry| entry.stored_pages);
    let mut tokens = fixture.hit.clone();
    tokens.extend((0..TURN_TOKENS as u32).map(|at| 0x6000_0000u32.wrapping_add(at)));
    let new_pages = tokens.len() / PAGE_TOKENS;
    let owned = new_pages - parent_pages;
    let mut page_ids: Vec<i32> = vec![0; parent_pages];
    page_ids.extend(page_ids_from_lease(&lease, parent_pages, owned));
    let key = fixture.boot.key(tokens, test_render());
    let mut released = Vec::new();
    let outcome = insert_checkpoint_releasing(
        &mut fixture.cached,
        PAGE_TOKENS,
        None,
        u64::MAX,
        key,
        fixture.next_seq as i64 + 1_000_000,
        parent,
        0,
        page_ids,
        Some(&mut lease),
        parent_pages,
        new_pages,
        StateArm::Dense,
        CHECKPOINTS_PER_CONVERSATION,
        &mut fixture.next_seq,
        &mut fixture.hook,
        &mut released,
    );
    let elapsed = started.elapsed().as_secs_f64() * 1_000_000.0;
    assert_eq!(outcome, StoreOutcome::Stored);
    assert!(
        !released.is_empty(),
        "the ninth checkpoint retires through the budget"
    );
    elapsed
}

fn page_ids_from_lease(
    lease: &ember_core::page_pool::PageLease,
    offset: usize,
    len: usize,
) -> Vec<i32> {
    lease.pages()[offset..offset + len]
        .iter()
        .map(|page| i32::try_from(*page).expect("bench page id fits i32"))
        .collect()
}

fn slot_alloc_us(fixture: &mut Fixture, reserved_all: bool) -> f64 {
    let ring_len = 192usize;
    let slot_lo = 500i64;
    let slot_hi = slot_lo + ring_len as i64 - 1;
    let aliases: Vec<std::ops::Range<u32>> = (0..ring_len)
        .map(|at| (2_000_000 + at as u32 * 256)..(2_000_000 + at as u32 * 256 + 82))
        .collect();
    let mut next_slot = slot_lo;
    let mut reserved: BTreeSet<i64> = if reserved_all {
        (slot_lo..=slot_hi).collect()
    } else {
        BTreeSet::new()
    };
    let mut released = Vec::new();
    let mut victims = Vec::new();
    let mut ring = SnapshotRing {
        slot_lo,
        slot_hi,
        snapshot_row_lo: slot_lo,
        page_tokens: PAGE_TOKENS,
        max_batch: 1,
        snapshot_pages: &aliases,
        next_slot: &mut next_slot,
        cached: &mut fixture.cached,
        reserved_snapshots: &mut reserved,
        released: &mut released,
        park_victims: &mut victims,
    };
    let started = Instant::now();
    let slot = ring.alloc_with_windows(Vec::new(), 900_000, 64);
    let elapsed = started.elapsed().as_secs_f64() * 1_000_000.0;
    if reserved_all {
        assert!(slot.is_none());
    } else {
        assert!(slot.is_some());
    }
    elapsed
}

fn metrics_us(fixture: &Fixture) -> f64 {
    best_us(
        || {
            let view = prefix_metrics_view_from(
                &fixture.cached,
                PAGE_TOKENS,
                &fixture.boot,
                &fixture.hook,
            );
            assert_eq!(view.entries as usize, fixture.cached.len());
        },
        5,
    )
}

#[test]
#[ignore = "CPU planner-cost table; run explicitly with --ignored --nocapture"]
fn cache_planning_cost_at_four_store_sizes() {
    println!(
        "entries,admission_us,restore_us,miss_us,publish_us,slot_alloc_us,slot_reclaim_us,\
         evict_index_us,evict_take_us,metrics_us"
    );
    for size in SIZES {
        let mut fixture = build(size);
        let miss = miss_lookup_us(&mut fixture);
        let hit = fixture.hit.clone();
        let restore = lookup_us(&mut fixture, &hit);
        let admission = restore;
        let metrics = metrics_us(&fixture);
        let evict_index = best_us(
            || {
                let victim = idle_victim_index(&fixture.cached, 0);
                assert!(victim.is_some());
            },
            5,
        );
        let slot_alloc = slot_alloc_us(&mut fixture, false);
        let slot_reclaim = slot_alloc_us(&mut fixture, true);
        let publish = publish_us(&mut fixture);
        let evict_take = best_us(
            || {
                let slot = fixture.cached.back().expect("entries").slot;
                let removed =
                    take_with_descendants(&mut fixture.cached, |entry| entry.slot == slot);
                assert!(!removed.is_empty(), "the deque tail is a leaf");
            },
            1,
        );
        println!(
            "{size},{admission:.1},{restore:.1},{miss:.1},{publish:.1},{slot_alloc:.1},\
             {slot_reclaim:.1},{evict_index:.1},{evict_take:.1},{metrics:.1}"
        );
        drop(fixture);
    }
}

/// Store one checkpoint under a branch that still fits
/// [`CHECKPOINTS_PER_CONVERSATION`]: the production sequence's per-branch
/// budget check must prove fit without building the retirement graph. The
/// lease and key are built outside the timer and the inserted child is popped
/// again (returning its pages) so every sample starts from the same store; the
/// smallest of five samples filters the allocator's first-touch cost.
fn fitting_publish_us(fixture: &mut Fixture) -> f64 {
    let (parent_slot, parent_pages, mut tokens) = {
        let parent = fixture.cached.front().expect("a conversation tip");
        (
            parent.slot,
            parent.stored_pages,
            parent.key.prefix.tokens.to_vec(),
        )
    };
    let parent_span = tokens.len();
    tokens.extend((0..TURN_TOKENS as u32).map(|at| 0x9100_0000u32.wrapping_add(at)));
    let new_pages = tokens.len() / PAGE_TOKENS;
    assert_eq!(parent_span / PAGE_TOKENS, parent_pages);
    let owned = new_pages - parent_pages;
    let key_tokens = tokens.clone();
    let mut best = f64::INFINITY;
    for sample in 0..5u64 {
        let mut lease = fixture
            .pool
            .lease(new_pages)
            .expect("bench page pool has a fitting-tail lease");
        let mut page_ids: Vec<i32> = vec![0; parent_pages];
        page_ids.extend(page_ids_from_lease(&lease, parent_pages, owned));
        let key = fixture.boot.key(key_tokens.clone(), test_render());
        let mut released = Vec::new();
        let started = Instant::now();
        let outcome = insert_checkpoint_releasing(
            &mut fixture.cached,
            PAGE_TOKENS,
            None,
            u64::MAX,
            key,
            fixture.next_seq as i64 + 2_000_000 + sample as i64,
            Some(parent_slot),
            0,
            page_ids,
            Some(&mut lease),
            parent_pages,
            new_pages,
            StateArm::Dense,
            CHECKPOINTS_PER_CONVERSATION,
            &mut fixture.next_seq,
            &mut fixture.hook,
            &mut released,
        );
        best = best.min(started.elapsed().as_secs_f64() * 1_000_000.0);
        assert_eq!(outcome, StoreOutcome::Stored);
        assert!(
            released.is_empty(),
            "a branch inside the budget retires nothing"
        );
        // The insert pushes the child to the front; drop it so the next
        // sample stores under the same parent and returns its pages.
        let child = fixture.cached.pop_front().expect("the inserted child");
        assert_eq!(
            child.slot,
            fixture.next_seq as i64 - 1 + 2_000_000 + sample as i64
        );
    }
    best
}

/// The cost of a store on a branch that fills the budget exactly (sixteen
/// checkpoints, the head excluded), which is the longest committed agent
/// session: the parent walk plus the fit proof, and nothing else.
const FITTING_CHAIN: usize = CHECKPOINTS_PER_CONVERSATION;

#[test]
#[ignore = "CPU planner-cost table; run explicitly with --ignored --nocapture"]
fn cache_fitting_branch_store_cost() {
    println!("entries,fitting_publish_us");
    for size in SIZES {
        let mut fixture = build_with_chain(size, FITTING_CHAIN);
        let fitting = fitting_publish_us(&mut fixture);
        println!("{size},{fitting:.2}");
        drop(fixture);
    }
}
