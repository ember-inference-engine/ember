//! `--snapshot-overflow` (david/ember#998, docs/1112-snapshot-overflow.md):
//! the reply-leaf half of the CPU battery, carried over from #1106's reply
//! ring (docs/1106-reply-ring.md §3). The boot carves the transfer rows and
//! keys reply leaves on virtual rows above the pre-carve top; these tests
//! hold the two invariants that make the replies safe beside a full package
//! ring:
//!
//! - an exact allocator never grants a virtual id or a carved transfer row,
//!   and a reply leaf never holds a package row, so the two rings cannot
//!   displace each other's rows;
//! - every device-facing use of a virtual id translates through a transfer
//!   row (the staged `prefix_slot` is the scratch, never the virtual id), and
//!   a busy scratch degrades exactly as the design says: the exact-P parent
//!   serves the turn, the store skips as `no_scratch`.
//!
//! The fixtures reuse `reply_continue.rs`'s helpers (`publish_reply`,
//! `finish_hit`, `fill_ring`) so the stores and finishes run the production
//! paths; only the device copies are absent, as on every CPU replay.

use super::exact_resume::{admit, spans};
use super::reply_continue::{
    chain_below_head, fill_ring, finish_hit, lease, prompt, publish_reply, reply_continue_serving,
    store_chain_entry,
};
use super::*;
use crate::serve::snapshot_overflow::{pending_host_pin_bytes, DeferredHostRows};

/// The synthetic page every cache fixture here boots with.
const PAGE: usize = 128;

/// The state-pool row stride the tier books its bytes against. The probe
/// tests below size their host models with it.
pub(super) const ROW_BYTES: u64 = 16;

/// Install the tier the production boot builds (`serve/run.rs`): when the
/// boot keeps reply rows, [`TRANSFER_ROWS`] rows off the declared top,
/// reserved for the boot's life; `device` virtual ids above the pre-carve
/// top, then `host` pinned-host ids above those. The gate is the production
/// one (`reply_continue_allowed`), not the raw flag: the boot carves only
/// where a reply store can run.
/// Returns the pre-carve top (the virtual ids' base).
/// `serve/tests/snapshot_overflow_ladder.rs` reuses this to boot its arms at
/// a modelled size.
pub(super) fn install_overflow(serving: &mut Serving, device: i64, host: i64) -> i64 {
    let top = serving.slot_hi;
    let transfer: Vec<i64> = if serving.reply_continue_allowed() {
        ((top - TRANSFER_ROWS + 1)..=top).collect()
    } else {
        Vec::new()
    };
    serving.slot_hi = top - transfer.len() as i64;
    serving.reserved_snapshots.extend(transfer.iter().copied());
    serving.overflow = Some(
        SnapshotOverflow::new(device, device, top, &transfer, ROW_BYTES)
            .and_then(|tier| tier.with_host_rows(host))
            .expect("an in-range tier"),
    );
    top
}

/// The reply-continue boot with the ring on: `rows` Ember rows.
fn ring_serving(rows: i64) -> (Serving, i64) {
    let mut serving = reply_continue_serving();
    let base = install_overflow(&mut serving, rows, 0);
    (serving, base)
}

#[test]
fn overflow_bitset_inline_and_heap_tiers_match_btreeset_reference() {
    for rows in [256i64, 300i64] {
        let (mut serving, base) = ring_serving(rows);
        let (_slot0, _) = store_chain_entry(&mut serving, &prompt(PAGE), None, 16);
        let template_key = serving.cached.front().unwrap().key.clone();
        serving.cached.clear();
        let make_entry = |slot: i64, reply: bool| CachedPrefix {
            key: template_key.clone(),
            slot,
            page_base: 0,
            pages: Vec::new(),
            lease: None,
            stored_pages: 0,
            page_count: 1,
            snapshot_pages: 0..0,
            in_use: false,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: None,
            writer: None,
            seq: slot as u64,
            last_used: slot as u64,
            last_active_ms: 0,
            arm: crate::prefix_cache::StateArm::Speculative,
            chain: None,
            link: Some(ChainLink {
                parent: Some(1),
                reply,
                stored_alloc: 0,
                stored_turns: 0,
                had_child: false,
                shared_or_forked: false,
                reused: false,
            }),
        };
        // Empty tier: lowest free row is base + 1.
        assert_eq!(serving.overflow_resident(), 0);
        assert_eq!(serving.free_overflow_row(), Some(base + 1));

        // Fill every row except rows 195 and `rows` (last row), reserving 195.
        for i in 1..=rows {
            if i == 195 || i == rows {
                continue;
            }
            serving.cached.push_back(make_entry(base + i, i % 3 == 0));
        }
        // Include a non-virtual slot and a duplicate virtual slot to verify exact dedup.
        serving.cached.push_back(make_entry(1, false));
        serving.cached.push_back(make_entry(base + 1, false));
        serving.reserved_snapshots.insert(base + 195);

        assert_eq!(serving.overflow_resident(), rows - 2);
        assert_eq!(serving.free_overflow_row(), Some(base + rows));
        let gauge = serving.overflow_gauge().expect("gauge");
        let expected_replies = (1..=rows)
            .filter(|&i| i != 195 && i != rows && i % 3 == 0)
            .count() as i64;
        assert_eq!(gauge.resident_reply, expected_replies);
        assert_eq!(gauge.resident_exact, (rows - 2) - expected_replies);

        // Filling the last row leaves no free row.
        serving.cached.push_back(make_entry(base + rows, false));
        assert_eq!(serving.free_overflow_row(), None);
        // Releasing reservation on 195 makes base + 195 free.
        serving.reserved_snapshots.remove(&(base + 195));
        assert_eq!(serving.free_overflow_row(), Some(base + 195));
    }
}

/// Store one conversation's exact end — the shared head's tokens plus a tail
/// only this conversation fed — and publish its reply `g`. Returns the exact
/// end's slot, the leaf's slot, and the turn that continues the reply. The
/// tails differ per conversation, so the keys never collide.
fn converse(
    serving: &mut Serving,
    head: i64,
    head_tokens: &[u32],
    tail: std::ops::Range<u32>,
    reply: &[u32],
) -> (i64, i64, Vec<u32>) {
    let tokens: Vec<u32> = head_tokens.iter().copied().chain(tail).collect();
    let (exact, _) = store_chain_entry(serving, &tokens, Some(head), 16);
    let mut lane = lease(serving, 2);
    let mut lane_pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == exact)
        .expect("the exact end is resident")
        .pages
        .clone();
    lane_pages.extend(lane.pages().iter().map(|page| *page as i32));
    let leaf = publish_reply(serving, &tokens, reply, &lane_pages, &mut lane);
    let mut continuing = tokens.clone();
    continuing.extend_from_slice(reply);
    continuing.extend(9_000_000..9_000_020);
    (exact, leaf, continuing)
}

/// The row account the card's counters close (docs/1049 §Row account): every
/// stored leaf is resident, was continued (fold; the takeover is gone with
/// the ring on), or was released by a named path or `other`.
pub(super) fn assert_row_account(serving: &Serving) {
    let hook = serving.prefix_hook.metrics();
    assert_eq!(
        serving.metrics.reply_rows_stored,
        serving
            .cached
            .iter()
            .filter(|entry| entry.is_reply())
            .count() as u64
            + serving.metrics.reply_rows_taken_over
            + serving.metrics.reply_rows_folded
            + hook.reply_released,
        "stored = resident + taken over + folded + released"
    );
}

/// The exact allocators grant exactly the carved package ring: never a
/// virtual id (above the pre-carve top) and never a carved transfer row.
/// Once every package row is held the hit allocator refuses and a fresh
/// admission degrades to its lane's scratch row instead of a 503.
#[test]
fn exact_allocators_never_grant_a_virtual_or_transfer_row() {
    for allocator in ["fresh", "hit"] {
        let (mut serving, base) = ring_serving(8);
        let hi = serving.slot_hi;
        assert_eq!(hi, base - TRANSFER_ROWS, "the carve took the transfer rows");
        let mut granted = Vec::new();
        for _ in 0..=(hi - serving.slot_lo) {
            let row = match allocator {
                "fresh" => serving
                    .fresh_snapshot_slot(&[], 0, &prompt(PAGE), 8, 0)
                    .expect("a package ring row"),
                _ => serving
                    .alloc_slot_for(&[], &prompt(PAGE), 8, 0)
                    .expect("a package ring row"),
            };
            assert!(
                (serving.slot_lo..=hi).contains(&row),
                "the {allocator} allocator granted {row}, outside the carved ring"
            );
            granted.push(row);
            // The production admission holds its row until the store lands.
            serving.reserved_snapshots.insert(row);
        }
        let unique: std::collections::BTreeSet<i64> = granted.into_iter().collect();
        assert_eq!(
            unique,
            (serving.slot_lo..=hi).collect(),
            "the {allocator} allocator grants exactly the carved package ring"
        );
        assert!(
            serving.alloc_slot_for(&[], &prompt(PAGE), 8, 0).is_none(),
            "the {allocator} boot's hit allocator refuses a full package ring"
        );
        let scratch = serving
            .fresh_snapshot_slot(&[], 0, &prompt(PAGE), 8, 0)
            .expect("a full package ring degrades, never a 503");
        assert_eq!(
            scratch,
            crate::serve::pages::scratch_snapshot_row(serving.max_batch, 0),
            "the degrade runs on lane 0's scratch row"
        );
        assert_eq!(
            serving
                .overflow_gauge()
                .expect("the tier")
                .scratch_admissions,
            1
        );
    }
}

#[test]
fn abi6_full_hot_ring_never_lends_another_lanes_live_state_as_scratch() {
    let mut serving = reply_continue_serving();
    let wide = crate::serve::sim4::SimWideSpec::rehearsal();
    let execution = wide.catalogue.execution_rows();
    assert!(wide.catalogue.abi6());
    wide.install(&mut serving);
    serving.max_batch = 32;
    serving.state_block_rows = execution as i64;
    let (lo, hi) = snapshot_ring_for_boot(true, 5, serving.max_batch, Some(execution)).unwrap();
    serving.slot_lo = lo;
    serving.slot_hi = hi;
    serving.snapshot_row_lo = lo;
    serving.next_slot = lo;
    let transfer = install_overflow(&mut serving, 8, 0);
    assert_eq!(transfer, hi);
    assert_eq!(serving.slot_hi, hi - 1);
    // Four active turns hold all four hot rows. There's room for another
    // request slot and no idle checkpoint the overflow tier can demote.
    let ids = prompt(PAGE);
    for lane in 1..=4 {
        let row = serving
            .fresh_snapshot_slot(&[], lane, &ids, 8, 0)
            .expect("a free hot row");
        assert!((lo..hi).contains(&row));
        assert!(serving.reserved_snapshots.contains(&row));
    }
    assert_eq!(
        crate::serve::pages::scratch_snapshot_row(32, 0),
        serving.live_state_slot(4),
        "the legacy fallback would snapshot over slot 4's live row"
    );
    assert!(serving.fresh_snapshot_slot(&[], 0, &ids, 8, 0).is_err());
    assert_eq!(serving.overflow_gauge().unwrap().scratch_admissions, 0);
    serving.reserved_snapshots.remove(&lo);
    assert_eq!(serving.fresh_snapshot_slot(&[], 0, &ids, 8, 0).unwrap(), lo);
}

#[test]
fn c64_abi6_simultaneous_snapshot_destinations_stay_above_the_last_live_block() {
    const LANES: usize = 64;
    let mut serving = reply_continue_serving();
    let wide = crate::serve::sim4::SimWideSpec::rehearsal();
    let execution = wide.catalogue.execution_rows();
    assert!(wide.catalogue.abi6());
    assert_eq!(execution, 8);
    wide.install(&mut serving);
    serving.max_batch = LANES;
    serving.state_block_rows = execution as i64;
    assert_eq!(serving.live_state_slot(63), 505);
    assert_eq!(serving.snapshot_scratch_width(), None);

    let rows = cache_state_rows_for(true, LANES, 256, 256, true, Some(execution))
        .unwrap()
        .unwrap();
    assert_eq!((rows.execution, rows.rows, rows.aliased), (513, 769, false));
    let (lo, hi) = snapshot_ring_for_boot(true, 256, LANES, Some(execution)).unwrap();
    assert_eq!((lo, hi), (513, 768));
    // Model a mapper that backed 65 of the declared destinations. Overflow
    // holds the last one for transfers, leaving exactly one hot row per lane.
    serving.slot_lo = lo;
    serving.snapshot_row_lo = lo;
    serving.next_slot = lo;
    serving.slot_hi = backed_snapshot_hi(lo, hi, Some(65));
    let transfer = install_overflow(&mut serving, 8, 0);
    assert_eq!(transfer, 577);
    let ids = prompt(PAGE);
    for lane in 0..LANES {
        let row = serving.fresh_snapshot_slot(&[], lane, &ids, 8, 0).unwrap();
        assert_eq!(row, lo + lane as i64);
    }
    assert_eq!(serving.reserved_snapshots, (lo..=transfer).collect());
    assert!(matches!(
        serving.fresh_snapshot_slot(&[], 63, &ids, 8, 0),
        Err(PrefixNoRow)
    ));
    assert_eq!(serving.overflow_gauge().unwrap().scratch_admissions, 0);
    assert!(serving.reserved_snapshots.remove(&(transfer - 1)));
    assert_eq!(
        serving.fresh_snapshot_slot(&[], 63, &ids, 8, 0).unwrap(),
        transfer - 1
    );
}

#[test]
fn abi6_static_alias_conflict_keeps_the_survivors_reserved_row() {
    let mut serving = reply_continue_serving();
    let wide = crate::serve::sim4::SimWideSpec::rehearsal();
    let execution = wide.catalogue.execution_rows();
    wide.install(&mut serving);
    serving.kv_pool = None;
    serving.max_batch = 32;
    let (lo, _) = snapshot_ring_for_boot(true, 5, serving.max_batch, Some(execution)).unwrap();
    serving.snapshot_row_lo = lo;
    serving.snapshot_pages = std::iter::once(100..104).collect();
    let mut survivor = test_live(pair().0);
    survivor.resume.page_base = 0;
    survivor.pages = vec![0];
    survivor.resume.snapshot_slot = lo;
    serving.reserved_snapshots.insert(lo);
    let mut candidate = survivor.resume;
    candidate.page_base = 100;
    candidate.snapshot_slot = lo + 1;
    let err = serving
        .lease_admission(
            std::slice::from_mut(&mut survivor),
            &[1],
            1,
            &mut candidate,
            None,
        )
        .unwrap_err();
    assert!(err.is::<PageLeaseBusy>());
    assert_eq!(survivor.resume.snapshot_slot, lo);
    assert!(serving.reserved_snapshots.contains(&lo));
}

#[test]
fn abi6_cache_off_without_a_backed_row_only_admits_a_snapshotless_ladder() {
    let mut serving = reply_continue_serving();
    crate::serve::sim4::SimWideSpec::rehearsal().install(&mut serving);
    serving.prefix_cache = false;
    serving.session_cache = false;
    serving.max_batch = 32;
    serving.slot_lo = 257;
    serving.slot_hi = 256;
    let ids = prompt(PAGE);
    let row = serving.fresh_snapshot_slot(&[], 0, &ids, 8, 0).unwrap();
    assert_eq!(row, 0);
    let resume = crate::contract_stage::Resume {
        prefix_len: 0,
        prefix_slot: 0,
        snapshot_slot: row,
        generation: 1,
        page_base: 0,
    };
    let (names, _) = serving
        .plan_ladder(
            ids.len(),
            8,
            &resume,
            &[],
            None,
            false,
            true,
            0,
            false,
            false,
            false,
            true,
        )
        .unwrap();
    assert!(!names.iter().any(|name| name.starts_with("snapshot")));
    serving.prefill_split = 64;
    assert!(serving.fresh_snapshot_slot(&[], 0, &ids, 8, 0).is_err());
}

/// With the ring on, a stored reply leaf holds a virtual row above the
/// pre-carve top: no reply entry ever names a package row or a transfer row.
#[test]
fn a_reply_leaf_holds_a_virtual_row_never_a_package_row() {
    let (mut serving, base) = ring_serving(8);
    let (_, _, exact) = chain_below_head(&mut serving, 400);
    let mut lane = lease(&serving, 2);
    let mut lane_pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == exact)
        .expect("P is resident")
        .pages
        .clone();
    lane_pages.extend(lane.pages().iter().map(|page| *page as i32));
    let p = prompt(400);
    let g: Vec<u32> = (1_000_000..1_000_200).collect();
    let leaf = publish_reply(&mut serving, &p, &g, &lane_pages, &mut lane);

    assert!(serving.overflow_virtual(leaf), "the leaf's row is virtual");
    assert!(leaf > base, "the virtual ids sit above the pre-carve top");
    assert_eq!(
        serving
            .cached
            .iter()
            .filter(|entry| entry.is_reply())
            .map(|entry| entry.slot)
            .collect::<Vec<_>>(),
        vec![leaf],
        "the reply leaf is the one entry the store added"
    );
    assert!(
        !serving
            .cached
            .iter()
            .filter(|entry| entry.is_reply())
            .any(|entry| entry.slot <= serving.slot_hi),
        "no reply entry holds a package row or a transfer row"
    );
    assert_eq!(serving.metrics.reply_rows_skipped, 0);
    assert_row_account(&serving);
}

/// A full package ring of exact rows no longer refuses the reply: the leaf
/// stores into the Ember ring (`no_free_row` is gone), and no exact entry
/// moved.
#[test]
fn a_full_package_ring_of_exact_rows_stores_into_the_ember_ring() {
    let (mut serving, _) = ring_serving(4);
    let (_, _, exact) = chain_below_head(&mut serving, 400);
    let exacts: Vec<(usize, i64)> = serving
        .cached
        .iter()
        .filter(|entry| !entry.is_reply())
        .map(|entry| (entry.key.span(), entry.slot))
        .collect();
    fill_ring(&mut serving);
    let mut lane = lease(&serving, 2);
    let mut lane_pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == exact)
        .expect("P is resident")
        .pages
        .clone();
    lane_pages.extend(lane.pages().iter().map(|page| *page as i32));
    let p = prompt(400);
    let g: Vec<u32> = (1_000_000..1_000_200).collect();
    let leaf = publish_reply(&mut serving, &p, &g, &lane_pages, &mut lane);

    assert!(
        serving.overflow_virtual(leaf),
        "the store took an Ember row"
    );
    assert_eq!(serving.metrics.reply_rows_skipped, 0, "no no_free_row");
    assert_eq!(
        serving
            .cached
            .iter()
            .filter(|entry| !entry.is_reply())
            .map(|entry| (entry.key.span(), entry.slot))
            .collect::<Vec<_>>(),
        exacts,
        "no exact entry moved or left"
    );
    assert_row_account(&serving);
}

/// A full Ember ring reuses the least-recently used reply leaf's virtual row:
/// the eviction is pure bookkeeping (`reason = ring`), the touched leaf
/// survives, and the row account still closes.
#[test]
fn a_full_ember_ring_reuses_the_lru_reply_leafs_virtual_row() {
    let (mut serving, _) = ring_serving(2);
    let (head, _) = store_chain_entry(&mut serving, &prompt(PAGE), None, 16);
    let head_tokens = prompt(PAGE);
    let g: Vec<u32> = (1_000_000..1_000_100).collect();
    let (_, leaf_a, continuing_a) = converse(&mut serving, head, &head_tokens, 10_000..10_172, &g);
    let (_, leaf_b, _) = converse(&mut serving, head, &head_tokens, 20_000..20_172, &g);
    assert_ne!(leaf_a, leaf_b, "two conversations, two Ember rows");

    // Touch A's leaf the way a live turn does — an admission restores from it
    // — then the client is gone before the finish: the pin releases with no
    // fold, so the leaf stays resident with a fresh `last_used`.
    let admission = admit(&mut serving, &continuing_a);
    assert_eq!(
        admission.resume.prefix_slot, leaf_a,
        "the hit restores A's leaf"
    );
    serving.release_prefix(leaf_a);
    let (exact_c, leaf_c, _) = converse(&mut serving, head, &head_tokens, 30_000..30_172, &g);
    assert_eq!(leaf_c, leaf_b, "the LRU leaf's virtual row is reused");
    assert!(
        serving.cached.iter().any(|entry| entry.slot == leaf_a),
        "the touched leaf survives"
    );
    assert_eq!(
        serving
            .cached
            .iter()
            .filter(|entry| entry.is_reply())
            .count(),
        2,
        "A's and C's leaves are the resident reply rows: B's left, its row now C's"
    );
    assert!(
        serving
            .cached
            .iter()
            .find(|entry| entry.slot == leaf_c)
            .is_some_and(|entry| entry.parent_slot() == Some(exact_c)),
        "the reused row holds C's leaf under C's exact end"
    );
    let hook = serving.prefix_hook.metrics();
    assert_eq!(
        hook.reply_evictions.get("ring").copied(),
        Some(1),
        "the eviction names the Ember ring"
    );
    assert_eq!(serving.metrics.reply_rows_skipped, 0);
    assert_row_account(&serving);
}

/// A continued leaf folds, never takes over: with the ring on no package row
/// is freed by merging the parent, the turn's exact end hangs from the leaf
/// and the finish folds it, releasing the Ember row back to the ring.
#[test]
fn a_continued_leaf_folds_and_releases_its_ember_row() {
    let (mut serving, _) = ring_serving(4);
    let (_, _, exact) = chain_below_head(&mut serving, 400);
    let mut lane = lease(&serving, 2);
    let mut lane_pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == exact)
        .expect("P is resident")
        .pages
        .clone();
    lane_pages.extend(lane.pages().iter().map(|page| *page as i32));
    let p = prompt(400);
    let g: Vec<u32> = (1_000_000..1_000_200).collect();
    let leaf = publish_reply(&mut serving, &p, &g, &lane_pages, &mut lane);
    let mut continuing = p.clone();
    continuing.extend_from_slice(&g);
    continuing.extend(2_000_000..2_000_060);

    let admission = admit(&mut serving, &continuing);
    assert_eq!(
        admission.resume.prefix_slot, leaf,
        "the hit restores the leaf"
    );
    assert_eq!(admission.resume.prefix_len, p.len() + g.len());
    assert_eq!(
        serving.metrics.reply_rows_taken_over, 0,
        "no takeover with the ring on"
    );
    let rows_before = serving.cached.len();

    finish_hit(&mut serving, &admission, &continuing);
    assert_eq!(serving.metrics.reply_rows_folded, 1, "the leaf folds");
    assert_eq!(
        serving.cached.len(),
        rows_before,
        "the fold merges the leaf into the turn's exact end"
    );
    assert_eq!(spans(&serving), [PAGE, 2 * PAGE, p.len(), continuing.len()]);
    assert!(
        serving
            .cached
            .iter()
            .find(|entry| entry.key.span() == continuing.len())
            .is_some_and(|entry| entry.parent_slot() == Some(exact)),
        "the exact end hangs from P again once the leaf folded"
    );
    assert_eq!(
        serving.overflow_gauge().expect("the tier").resident_reply,
        0,
        "the fold released the Ember row"
    );
    assert_row_account(&serving);
}

/// A restore of a virtual leaf stages through the turn's own destination
/// row: the admission's `snapshot_slot` — a package row the exact allocator
/// granted — receives the Ember row's bytes and the ladder's `prefix_slot`
/// points there, never at the virtual id. No transfer row is taken or held
/// (the destination is written only at the turn's end-of-prefill snapshot),
/// so no wave can contend; the carve's one row serves stores only, and a
/// store that finds it held skips as `no_scratch`.
#[test]
fn a_virtual_leaf_restore_stages_through_the_destinations_row() {
    let (mut serving, _) = ring_serving(4);
    let (_, _, exact) = chain_below_head(&mut serving, 400);
    let mut lane = lease(&serving, 2);
    let mut lane_pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == exact)
        .expect("P is resident")
        .pages
        .clone();
    lane_pages.extend(lane.pages().iter().map(|page| *page as i32));
    let p = prompt(400);
    let g: Vec<u32> = (1_000_000..1_000_200).collect();
    let leaf = publish_reply(&mut serving, &p, &g, &lane_pages, &mut lane);
    let mut continuing = p.clone();
    continuing.extend_from_slice(&g);
    continuing.extend(2_000_000..2_000_060);

    let admission = admit(&mut serving, &continuing);
    assert_eq!(
        admission.resume.prefix_slot, leaf,
        "the hit restores the leaf"
    );
    let destination = admission.resume.snapshot_slot;
    assert!(
        (serving.slot_lo..=serving.slot_hi).contains(&destination),
        "the admission granted a package destination row ({destination})"
    );
    assert_ne!(destination, leaf);
    let mut staged = admission.resume;
    serving.stage_overflow_restore(&mut staged);
    assert_eq!(
        staged.prefix_slot, destination,
        "the ladder stages with the destination row as its source"
    );
    assert_ne!(staged.prefix_slot, leaf, "never the virtual id");
    assert!(
        !serving.overflow_virtual(staged.prefix_slot),
        "no transfer row was taken: no gate, no hold, no settle"
    );
    finish_hit(&mut serving, &admission, &continuing);
    assert_row_account(&serving);

    // The carve's one row is stores-only: with it held, a store skips as
    // `no_scratch`, and a freed row serves the next store.
    let (mut serving, _) = ring_serving(4);
    let (head, _) = store_chain_entry(&mut serving, &prompt(PAGE), None, 16);
    let head_tokens = prompt(PAGE);
    let g: Vec<u32> = (1_000_000..1_000_100).collect();
    converse(&mut serving, head, &head_tokens, 30_000..30_172, &g);
    let row = serving.reply_row(Some(head)).expect("a virtual row");
    assert!(serving.overflow_virtual(row));
    let held = serving
        .overflow
        .as_mut()
        .expect("the tier")
        .take_scratch()
        .expect("the carve's one transfer row");
    assert_eq!(
        serving.overflow_scratch_for_store(row),
        None,
        "the transfer row is held: the store must skip"
    );
    assert_eq!(
        serving
            .overflow_gauge()
            .expect("the tier")
            .no_scratch_stores,
        1
    );
    serving.overflow_release_scratch(held);
    assert_eq!(
        serving.overflow_scratch_for_store(row),
        Some(held),
        "the freed transfer row serves the next store"
    );
}

/// The exact side cannot see the flag: the entries resident after the same
/// exact traffic — spans, rows and parents — are identical ring on and off.
#[test]
fn exact_entries_match_the_flag_off_boot_under_the_same_traffic() {
    let traffic = |ring: bool| -> Vec<(usize, i64, Option<i64>)> {
        let mut serving = reply_continue_serving();
        if ring {
            install_overflow(&mut serving, 8, 0);
        }
        let (head, _) = store_chain_entry(&mut serving, &prompt(PAGE), None, 16);
        let mid: Vec<u32> = prompt(PAGE)
            .into_iter()
            .chain(3_000..3_000 + PAGE as u32)
            .collect();
        let (mid_slot, _) = store_chain_entry(&mut serving, &mid, Some(head), 16);
        let turn: Vec<u32> = mid.into_iter().chain(4_000..4_064).collect();
        let admission = admit(&mut serving, &turn);
        assert_eq!(admission.resume.prefix_slot, mid_slot, "the hit restores P");
        finish_hit(&mut serving, &admission, &turn);
        let next: Vec<u32> = prompt(PAGE)
            .into_iter()
            .chain(3_000..3_000 + PAGE as u32)
            .chain(5_000..5_064)
            .collect();
        let _ = store_chain_entry(&mut serving, &next, Some(head), 16);
        serving
            .cached
            .iter()
            .map(|entry| (entry.key.span(), entry.slot, entry.parent_slot()))
            .collect()
    };
    let off = traffic(false);
    let on = traffic(true);
    assert_eq!(
        off, on,
        "the exact entries (span, row, parent) are identical ring on and off"
    );
}

/// A store that took a virtual row and stored nothing holds nothing: every
/// exit of `keep_lane_reply` after `reply_row` — no transfer row, a refused
/// or failed snapshot launch, a `store_reply_row` refusal — leaves the row
/// free for the next reply. More failed stores than the ring has rows must
/// not empty it, and the next store still lands.
#[test]
fn a_failed_reply_store_strands_no_ember_row() {
    const ROWS: i64 = 2;
    let (mut serving, base) = ring_serving(ROWS);
    let (_, _, exact) = chain_below_head(&mut serving, 400);
    let mut lane = lease(&serving, 2);
    let mut lane_pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == exact)
        .expect("P is resident")
        .pages
        .clone();
    lane_pages.extend(lane.pages().iter().map(|page| *page as i32));
    let p = prompt(400);
    let g: Vec<u32> = (1_000_000..1_000_200).collect();
    let turn = crate::serve::reply_continue::ReplyTurn {
        prompt: &p,
        reply: &g,
        reasoning_expected: false,
        cache_salt: None,
        page_base: 0,
        pages: &lane_pages,
    };
    for attempt in 0..=ROWS {
        // The snapshot exits (no transfer row, a refused or failed launch)
        // drop the row before any store.
        let row = serving
            .reply_row(None)
            .expect("a virtual row after a failed store");
        assert_eq!(row, base + 1, "attempt {attempt}: the lowest row again");
        // A store refusal (`no_lease` here; `page_capacity`, `budget` and a
        // non-store insert outcome exit the same way) after the snapshot.
        let plan = serving
            .reply_plan(&turn, p.len())
            .expect("the exact-P parent");
        assert_eq!(
            serving.store_reply_row(row, &turn, plan, None),
            Err("no_lease")
        );
        let gauge = serving.overflow_gauge().expect("the tier");
        assert_eq!(
            gauge.resident_exact + gauge.resident_reply,
            0,
            "attempt {attempt}: no entry holds a row, so none is resident"
        );
    }
    let leaf = publish_reply(&mut serving, &p, &g, &lane_pages, &mut lane);
    assert_eq!(leaf, base + 1, "the next store lands in the freed row");
    assert_eq!(
        serving.overflow_gauge().expect("the tier").resident_reply,
        1
    );
    assert_row_account(&serving);
}

/// A `--snapshot-overflow` count whose bytes wrap `u64` must not size the
/// device buffer from the wrapped product (review of #1112 at 1390b4a9):
/// `6,060,352,736,580 × 3,043,840` B wraps to 2,115,584 B, under any room, so
/// an unchecked product skipped the clamp and booted ~6e12 rows over a buffer
/// shorter than one row. With a free-memory reading the count clamps to the
/// room; without one the tier refuses to build.
#[test]
fn an_overflowing_tier_count_clamps_or_refuses_never_wraps() {
    const STRIDE: u64 = 3_043_840;
    const DECLARED: u64 = 6_060_352_736_580;
    assert_eq!(
        DECLARED.wrapping_mul(STRIDE),
        2_115_584,
        "the fixture is the wrapping count"
    );
    let room = 64 << 30;
    let rows = overflow_rows(DECLARED, STRIDE, Some(room));
    assert_eq!(
        rows,
        room / STRIDE,
        "an overflowing count clamps to the room"
    );
    let tier = SnapshotOverflow::new(DECLARED as i64, rows as i64, 512, &[], STRIDE)
        .expect("the clamped tier builds");
    assert_eq!(tier.rows() as u64, rows);
    assert_eq!(tier.bytes(), rows * STRIDE, "the buffer covers every row");
    assert!(tier.bytes() <= room);
    assert!(tier.is_virtual(512 + rows as i64) && !tier.is_virtual(513 + rows as i64));

    assert_eq!(
        overflow_rows(DECLARED, STRIDE, None),
        DECLARED,
        "no room reading leaves the count to the tier's own check"
    );
    assert!(
        SnapshotOverflow::new(DECLARED as i64, DECLARED as i64, 512, &[], STRIDE).is_err(),
        "a tier whose bytes overflow is refused"
    );
    assert!(
        SnapshotOverflow::new(1, i64::MAX, 512, &[], 1).is_err(),
        "a tier whose top virtual id overflows is refused"
    );
    assert_eq!(
        overflow_rows(256, STRIDE, Some(room)),
        256,
        "a count that fits stands"
    );
}

/// The promoted 256-row default is a boot decision: it applies only where
/// this boot keeps reply rows and its hot ring can carve the one transfer row.
/// Every other boot keeps the ordinary exact/page path and allocates no tier.
#[test]
fn the_default_tier_needs_a_boot_that_keeps_reply_rows() {
    for (reply_rows, hot_rows, expected) in [
        (false, 0, 0),
        (false, 512, 0),
        (true, TRANSFER_ROWS, 0),
        (true, TRANSFER_ROWS + 1, 256),
    ] {
        assert_eq!(
            snapshot_overflow_rows(reply_rows, hot_rows),
            expected,
            "default: reply rows {reply_rows}, hot ring {hot_rows}"
        );
    }
}

/// Covers the widened 48-word inline bitset at the default 256 device + 2,560
/// host = 2,816-row tier and the heap fallback above 3,072 rows (`3,200` rows).
#[test]
fn overflow_bitset_2816_inline_and_3200_heap_host_gauge_exact() {
    for (device, host) in [(256i64, 2560i64), (256i64, 2944i64)] {
        let rows = device + host;
        let mut serving = reply_continue_serving();
        let base = install_overflow(&mut serving, device, host);
        let (_slot0, _) = store_chain_entry(&mut serving, &prompt(PAGE), None, 16);
        let template_key = serving.cached.front().unwrap().key.clone();
        serving.cached.clear();
        let make_entry = |slot: i64, reply: bool| CachedPrefix {
            key: template_key.clone(),
            slot,
            page_base: 0,
            pages: Vec::new(),
            lease: None,
            stored_pages: 0,
            page_count: 1,
            snapshot_pages: 0..0,
            in_use: false,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: None,
            writer: None,
            seq: slot as u64,
            last_used: slot as u64,
            last_active_ms: 0,
            arm: crate::prefix_cache::StateArm::Speculative,
            chain: None,
            link: Some(ChainLink {
                parent: Some(1),
                reply,
                stored_alloc: 0,
                stored_turns: 0,
                had_child: false,
                shared_or_forked: false,
                reused: false,
            }),
        };

        let hole_a = device + 17;
        let hole_b = rows;
        for i in 1..=rows {
            if i == hole_a || i == hole_b {
                continue;
            }
            serving.cached.push_back(make_entry(base + i, i % 5 == 0));
        }
        // Duplicate host virtual row must count once in `resident_host` and `resident_exact + resident_reply`.
        serving
            .cached
            .push_back(make_entry(base + device + 1, false));
        serving.reserved_snapshots.insert(base + hole_a);

        assert_eq!(serving.overflow_resident(), rows - 2);
        assert_eq!(serving.free_overflow_row(), Some(base + hole_b));
        let gauge = serving.overflow_gauge().expect("gauge");
        let expected_replies = (1..=rows)
            .filter(|&i| i != hole_a && i != hole_b && i % 5 == 0)
            .count() as i64;
        assert_eq!(gauge.resident_reply, expected_replies);
        assert_eq!(gauge.resident_exact, (rows - 2) - expected_replies);
        assert_eq!(gauge.resident_host, host - 2);
        assert_eq!(gauge.rows, rows);
        assert_eq!(gauge.host_rows, host);

        serving.cached.push_back(make_entry(base + hole_b, false));
        assert_eq!(serving.free_overflow_row(), None);
        serving.reserved_snapshots.remove(&(base + hole_a));
        assert_eq!(serving.free_overflow_row(), Some(base + hole_a));
    }
}

/// Out-of-order chain edges (a child stored before its virtual parent in
/// `cached`) and self-parent edges trigger the reverse-pass `need_rescan`
/// fallback and still protect parents while matching forward `min_by_key`
/// tie-breaking.
#[test]
fn overflow_out_of_order_child_before_parent_and_ties_protect_parents() {
    let mut serving = reply_continue_serving();
    serving.slot_lo = 1;
    serving.slot_hi = 4; // 1..=3 usable hot + 4 transfer
    serving.next_slot = 1;
    serving.reserved_snapshots.clear();
    let base = install_overflow(&mut serving, 4, 0);
    let (_slot0, _) = store_chain_entry(&mut serving, &prompt(PAGE), None, 16);
    let template_key = serving.cached.front().unwrap().key.clone();
    serving.cached.clear();
    let make =
        |slot: i64, parent: Option<i64>, reply: bool, seq: u64, last_used: u64, in_use: bool| {
            CachedPrefix {
                key: template_key.clone(),
                slot,
                page_base: 0,
                pages: Vec::new(),
                lease: None,
                stored_pages: 0,
                page_count: 1,
                snapshot_pages: 0..0,
                in_use,
                shared_readers: 0,
                row_reuse_inflight: false,
                poisoned: false,
                host_origin: None,
                writer: None,
                seq,
                last_used,
                last_active_ms: 0,
                arm: crate::prefix_cache::StateArm::Speculative,
                chain: None,
                link: Some(ChainLink {
                    parent,
                    reply,
                    stored_alloc: seq,
                    stored_turns: 1,
                    had_child: false,
                    shared_or_forked: false,
                    reused: false,
                }),
            }
        };

    // Fill hot ring 1..=3 completely.
    serving
        .cached
        .push_back(make(1, None, false, 10, 100, false));
    serving
        .cached
        .push_back(make(2, Some(1), false, 11, 200, false));
    serving
        .cached
        .push_back(make(3, Some(1), false, 12, 300, false));

    // Virtual rows base+1..=base+4:
    // - Child at base+2 (index 3) sits BEFORE its parent at base+1 (index 5)!
    // - base+3 is a self-parent (must also be protected).
    // - base+1 has the OLDEST last_used (1), so a broken pass without rescan
    //   would illegally evict base+1.
    // - base+4 is the oldest unprotected reply leaf (last_used=50), while
    //   base+2 is a newer reply leaf (last_used=60).
    serving
        .cached
        .push_back(make(base + 2, Some(base + 1), true, 20, 60, false));
    serving
        .cached
        .push_back(make(base + 3, Some(base + 3), true, 21, 5, false));
    serving
        .cached
        .push_back(make(base + 1, None, true, 22, 1, false));
    serving
        .cached
        .push_back(make(base + 4, None, true, 23, 50, false));

    // Reply allocation must skip base+1 (parent of earlier child base+2) and
    // base+3 (self-parent), and evict base+4 (last_used=50 < 60).
    let chosen = serving.overflow_reply_row(None);
    assert_eq!(chosen, Some(base + 4));
    assert!(serving.cached.iter().any(|e| e.slot == base + 1));
    assert!(serving.cached.iter().any(|e| e.slot == base + 3));

    // Re-fill base+4 with a newer reply (last_used=70) so base+2 (last_used=60)
    // is the only older unprotected leaf, then test `demote_for_room` with the
    // same out-of-order parent edge AND hot parent re-keying (slot 1 has
    // hot children 2 and 3).
    serving
        .cached
        .push_back(make(base + 4, None, true, 24, 70, false));
    serving.demote_for_room();
    // Hot slot 1 (last_used=100) was demoted into virtual slot base+2 (evicted),
    // and both children (slots 2 and 3) must now point to parent base+2.
    assert!(serving
        .cached
        .iter()
        .any(|e| e.slot == base + 2 && e.seq == 10));
    assert!(serving.cached.iter().any(|e| e.slot == base + 1));
    assert_eq!(
        serving
            .cached
            .iter()
            .filter(|e| e.parent_slot() == Some(base + 2))
            .count(),
        2
    );
}

/// Verifies `demote_for_room` preserves exact precedence across all three
/// virtual-eviction modes (`saw_reply` with primary, `saw_reply` with all
/// replies pinned falling back to hit exact, and `!saw_reply` plain LRU where
/// an older hit exact beats a newer never-hit exact) plus reserved-victim
/// safety and O(1) leaf re-keying.
#[test]
fn demote_for_room_eviction_modes_and_reserved_victim_safety() {
    let setup = |entries: &[(i64, Option<i64>, bool, u64, u64, bool)]| -> (Serving, i64) {
        let mut s = reply_continue_serving();
        s.slot_lo = 1;
        s.slot_hi = 3; // 1..=2 usable hot + 3 transfer
        s.next_slot = 1;
        s.reserved_snapshots.clear();
        let base = install_overflow(&mut s, 3, 0);
        let (_slot0, _) = store_chain_entry(&mut s, &prompt(PAGE), None, 16);
        let key = s.cached.front().unwrap().key.clone();
        s.cached.clear();
        for &(slot, parent, reply, seq, last_used, in_use) in entries {
            s.cached.push_back(CachedPrefix {
                key: key.clone(),
                slot,
                page_base: 0,
                pages: Vec::new(),
                lease: None,
                stored_pages: 0,
                page_count: 1,
                snapshot_pages: 0..0,
                in_use,
                shared_readers: 0,
                row_reuse_inflight: false,
                poisoned: false,
                host_origin: None,
                writer: None,
                seq,
                last_used,
                last_active_ms: 0,
                arm: crate::prefix_cache::StateArm::Speculative,
                chain: None,
                link: Some(ChainLink {
                    parent,
                    reply,
                    stored_alloc: seq,
                    stored_turns: 1,
                    had_child: false,
                    shared_or_forked: false,
                    reused: false,
                }),
            });
        }
        (s, base)
    };

    // Case 1: `saw_reply == true` with a pinned reply -> falls back to hit exact.
    let base_val = 3i64;
    let (mut s1, base1) = setup(&[
        (1, None, false, 1, 50, false),            // hot leaf victim
        (2, None, false, 2, 60, false),            // hot leaf
        (base_val + 1, None, true, 3, 10, true),   // pinned reply (forces saw_reply=true)
        (base_val + 2, None, false, 4, 20, false), // hit exact (last_used=20 > seq=4)
        (base_val + 3, None, false, 5, 30, false), // newer hit exact
    ]);
    assert_eq!(base1, base_val);
    s1.demote_for_room();
    assert!(s1.cached.iter().any(|e| e.slot == base1 + 2 && e.seq == 1));
    assert_eq!(s1.overflow_gauge().unwrap().evicted_exact, 1);

    // Case 2: `saw_reply == false` -> plain LRU over ALL exact leaves: older hit
    // exact (last_used=15) MUST beat newer never-hit exact (last_used=40).
    let (mut s2, base2) = setup(&[
        (1, None, false, 1, 50, false),             // hot leaf victim
        (2, None, false, 2, 60, false),             // hot leaf
        (base_val + 1, None, false, 3, 15, false),  // older hit exact (15 > 3)
        (base_val + 2, None, false, 40, 40, false), // newer never-hit exact (40 == 40)
        (base_val + 3, None, false, 45, 45, false), // newest never-hit exact
    ]);
    s2.demote_for_room();
    assert!(s2.cached.iter().any(|e| e.slot == base2 + 1 && e.seq == 1));
    assert!(s2.cached.iter().any(|e| e.slot == base2 + 2 && e.seq == 40));

    // Case 3: `saw_reply == true` with unpinned reply -> reply/never-hit beats
    // older hit exact even when hit exact has much older last_used.
    let (mut s3, base3) = setup(&[
        (1, None, false, 1, 50, false),             // hot leaf victim
        (2, None, false, 2, 60, false),             // hot leaf
        (base_val + 1, None, false, 3, 10, false),  // older hit exact (10 > 3)
        (base_val + 2, None, false, 40, 40, false), // never-hit exact (40 == 40)
        (base_val + 3, None, true, 45, 45, false),  // reply (45)
    ]);
    s3.demote_for_room();
    // Never-hit exact at base+2 (last_used=40) beats reply (last_used=45) and
    // takes precedence over older hit exact (last_used=10) because saw_reply=true.
    assert!(s3.cached.iter().any(|e| e.slot == base3 + 2 && e.seq == 1));
    assert!(s3.cached.iter().any(|e| e.slot == base3 + 1 && e.seq == 3));

    // Case 4: If the chosen evicted virtual row is ALSO in `reserved_snapshots`,
    // `overflow_reply_row` must NOT hand it out (returns `None`).
    let (mut s4, base4) = setup(&[
        (1, None, false, 1, 50, false),
        (2, None, false, 2, 60, false),
        (base_val + 1, None, true, 3, 10, false),
        (base_val + 2, None, true, 4, 20, true),
        (base_val + 3, None, true, 5, 30, true),
    ]);
    s4.reserved_snapshots.insert(base4 + 1);
    assert_eq!(s4.overflow_reply_row(None), None);
}

/// Serializes the tests that register deferred host rows: the pending sum is
/// process-wide, so two of them at once would read each other's bytes.
static PENDING_PIN_TESTS: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Hold [`PENDING_PIN_TESTS`] for one test.
fn pending_pin_lock() -> std::sync::MutexGuard<'static, ()> {
    PENDING_PIN_TESTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// A host with room for any fixture's deferred pin, so the tests do not
/// depend on this machine's memory or cgroup.
fn roomy_host() -> ember_core::engram::resident::HostMemory {
    ember_core::engram::resident::HostMemory {
        available: Some(1 << 40),
        cgroup: ember_core::engram::resident::CgroupHeadroom::Unlimited,
        lock_limit: None,
        locked_vm: None,
    }
}

/// `EMBER_ENGRAM_PLACEMENT=cards` (#998 R2, L1): the boot registers the host
/// rows, so the host session tier's budget counts them before they pin; the
/// tier serves on its device rows alone until the pin lands, and the next
/// safe point adopts them, after the warm or at the warm wait's timeout.
#[test]
fn a_deferred_host_pin_counts_as_pending_and_lands_at_the_next_safe_point() {
    let _lock = pending_pin_lock();
    for warm_ended in [true, false] {
        let before = pending_host_pin_bytes();
        let mut serving = reply_continue_serving();
        let base = install_overflow(&mut serving, 4, 0);
        serving.reserved_snapshots.extend(base + 1..=base + 4);
        let deferred = DeferredHostRows::register(serving.overflow.as_ref().expect("the tier"), 3)
            .expect("rows in range");
        assert_eq!((deferred.rows(), deferred.bytes()), (3, 3 * ROW_BYTES));
        assert_eq!(
            pending_host_pin_bytes(),
            before + 3 * ROW_BYTES,
            "the rows count against the host budget before they pin"
        );
        // SAFETY: a CPU replay has no session, so the job binds no context;
        // the guard still drops before `serving`.
        let (guard, job) = unsafe { serving.defer_host_pin(deferred) }.expect("the tier exists");

        assert!(
            !serving.deferred_host_rows_landed(),
            "an idle rank sleeps on"
        );
        serving.adopt_deferred_host_rows();
        let tier = serving.overflow.as_ref().expect("the tier");
        assert_eq!(
            (tier.rows(), tier.host_rows()),
            (4, 0),
            "nothing landed yet"
        );
        assert_eq!(
            serving.free_overflow_row(),
            None,
            "full device rows have no host row behind them before the pin"
        );

        job.run(|| warm_ended, roomy_host);
        assert_eq!(
            pending_host_pin_bytes(),
            before,
            "pinned rows no longer count as pending"
        );
        assert!(
            serving.deferred_host_rows_landed(),
            "the pin wakes an idle rank"
        );
        serving.adopt_deferred_host_rows();
        let tier = serving.overflow.as_ref().expect("the tier");
        assert_eq!(
            (tier.rows(), tier.host_rows(), tier.host_bytes()),
            (7, 3, 3 * ROW_BYTES),
            "warm ended: {warm_ended}"
        );
        assert!(!tier.is_host(base + 4) && (base + 5..=base + 7).all(|slot| tier.is_host(slot)));
        assert!(!tier.is_virtual(base + 8));
        assert!(
            tier.row_va(base + 7).is_some(),
            "the host rows have an alias"
        );
        assert_eq!(serving.free_overflow_row(), Some(base + 5));
        assert_eq!(serving.overflow_gauge().expect("the gauge").host_rows, 3);

        assert!(!serving.deferred_host_rows_landed(), "and only once");
        serving.adopt_deferred_host_rows();
        assert_eq!(
            serving.overflow.as_ref().expect("the tier").rows(),
            7,
            "a pin is adopted once"
        );
        drop(guard);
    }
}

/// A rank that tears down before its pin ran withdraws the rows from the
/// pending sum at once, and its helper, once the warm ends, pins nothing:
/// the rank's context may already be gone.
#[test]
fn a_torn_down_rank_withdraws_its_rows_and_its_late_helper_pins_nothing() {
    let _lock = pending_pin_lock();
    let before = pending_host_pin_bytes();
    let mut serving = reply_continue_serving();
    let base = install_overflow(&mut serving, 4, 0);
    let deferred = DeferredHostRows::register(serving.overflow.as_ref().expect("the tier"), 3)
        .expect("rows in range");
    // SAFETY: a CPU replay has no session, so the job binds no context; the
    // guard drops before `serving`.
    let (guard, job) = unsafe { serving.defer_host_pin(deferred) }.expect("the tier exists");
    drop(guard);
    assert_eq!(
        pending_host_pin_bytes(),
        before,
        "the teardown withdraws the rows"
    );
    job.run(|| true, roomy_host);
    assert!(!serving.deferred_host_rows_landed());
    serving.adopt_deferred_host_rows();
    let tier = serving.overflow.as_ref().expect("the tier");
    assert_eq!((tier.rows(), tier.host_rows()), (4, 0));
    assert!(!tier.is_virtual(base + 5));
}

/// A registration the ids cannot hold fails the boot as an immediate pin
/// would, and one with no tier to land in is withdrawn rather than leaking
/// out of the host budget.
#[test]
fn a_deferred_registration_is_refused_or_withdrawn_never_leaked() {
    let _lock = pending_pin_lock();
    let before = pending_host_pin_bytes();
    let tier = SnapshotOverflow::new(4, 4, i64::MAX - 6, &[], ROW_BYTES).expect("in range");
    assert!(
        DeferredHostRows::register(&tier, 3).is_err(),
        "host ids past i64::MAX are refused"
    );
    assert_eq!(pending_host_pin_bytes(), before);

    let tier = SnapshotOverflow::new(4, 4, 512, &[], ROW_BYTES).expect("in range");
    let deferred = DeferredHostRows::register(&tier, 3).expect("rows in range");
    let mut serving = reply_continue_serving();
    assert!(
        serving.overflow.is_none(),
        "the fixture boots without a tier"
    );
    // SAFETY: no tier, so no job is made and nothing binds a context.
    assert!(unsafe { serving.defer_host_pin(deferred) }.is_none());
    assert_eq!(
        pending_host_pin_bytes(),
        before,
        "the registration is withdrawn"
    );
}

/// A late adoption the tier cannot take leaves it exactly as it served:
/// rows, host rows, host bytes and the virtual id range.
#[test]
fn a_refused_host_adoption_leaves_the_tier_as_it_was() {
    let base = 512;
    let mut tier = SnapshotOverflow::new(4, 4, base, &[], ROW_BYTES).expect("in range");
    let pinned = |rows: u64| {
        ember_cuda::Pinned::new_mapped((rows * ROW_BYTES) as usize).expect("a stub pin")
    };
    let unchanged = |tier: &SnapshotOverflow| {
        assert_eq!(
            (tier.rows(), tier.host_rows(), tier.host_bytes()),
            (4, 0, 0)
        );
        assert!(tier.is_virtual(base + 4) && !tier.is_virtual(base + 5));
    };
    assert!(
        tier.adopt_host_rows(3, pinned(2)).is_err(),
        "a pinned buffer short of the rows is refused"
    );
    unchanged(&tier);
    assert!(
        tier.adopt_host_rows(i64::MAX, pinned(1)).is_err(),
        "rows whose bytes overflow are refused"
    );
    unchanged(&tier);
    tier.adopt_host_rows(3, pinned(3)).expect("the rows fit");
    assert_eq!(
        (tier.rows(), tier.host_rows(), tier.host_bytes()),
        (7, 3, 3 * ROW_BYTES)
    );
    assert!(
        tier.adopt_host_rows(3, pinned(3)).is_err(),
        "a tier adopts its host rows once"
    );
    assert_eq!((tier.rows(), tier.host_rows()), (7, 3));
}

/// The deferred pin checks the host the warm left, not the boot's reading:
/// a pin that would eat the warm's reserve, or a limited cgroup's last
/// headroom, is refused (the tier keeps its device rows) rather than pushing
/// the host into the OOM killer; no reading pins nothing.
#[test]
fn a_deferred_pin_is_refused_when_the_warm_left_no_room() {
    use crate::serve::snapshot_overflow::host_pin_room;
    use ember_core::engram::resident::{CgroupHeadroom, HostMemory};
    const GIB: u64 = 1 << 30;
    let host = |available: Option<u64>, cgroup| HostMemory {
        available,
        cgroup,
        lock_limit: None,
        locked_vm: None,
    };
    // 64 GiB available keeps a 16 GiB reserve: 48 GiB of rows fit, 49 do not.
    assert!(host_pin_room(48 * GIB, host(Some(64 * GIB), CgroupHeadroom::Unlimited)).is_ok());
    assert!(host_pin_room(49 * GIB, host(Some(64 * GIB), CgroupHeadroom::Unlimited)).is_err());
    // The reserve grows with the host: an eighth of 256 GiB.
    assert!(host_pin_room(224 * GIB, host(Some(256 * GIB), CgroupHeadroom::Unknown)).is_ok());
    assert!(host_pin_room(225 * GIB, host(Some(256 * GIB), CgroupHeadroom::Unknown)).is_err());
    // A limited cgroup caps what the host reports.
    assert!(host_pin_room(
        8 * GIB,
        host(Some(256 * GIB), CgroupHeadroom::Limited(20 * GIB))
    )
    .is_err());
    assert!(host_pin_room(GIB, host(None, CgroupHeadroom::Unlimited)).is_err());
}

/// On host-backed boots where `device_rows` shrinks to `2` beside pinned
/// boot-seed host rows, hot-ring demotion pressure (both the unsynced full-scan
/// path and the synced fast path) must measure against total live overflow
/// capacity (`device_rows + boot_seed_host_rows`), not `device_rows` alone.
#[test]
fn boot_seed_demotion_pressure_tracks_live_overflow_capacity_across_both_paths() {
    use crate::serve::snapshot_overflow::record_host_pin_pressures;

    let _lock = pending_pin_lock();
    let mut serving = reply_continue_serving();
    serving.slot_lo = 1;
    serving.slot_hi = 16 + TRANSFER_ROWS;
    serving.next_slot = 1;
    serving.reserved_snapshots.clear();
    let base = install_overflow(&mut serving, 2, 18);
    let deferred = DeferredHostRows::register(serving.overflow.as_ref().expect("the tier"), 4)
        .expect("rows in range");
    // SAFETY: CPU replay has no CUDA context; `guard` drops before `serving`.
    let (guard, job) = unsafe { serving.defer_host_pin(deferred) }.expect("the tier exists");

    // Pending deferred pin activates the serving pause guard.
    assert!(
        serving.enter_host_pin_serve_pause_if_pending().is_some(),
        "pending deferred pin must return a serve-pause guard"
    );

    // Grab a valid template `CachedPrefix` key once, then clear.
    let (_slot0, _) = store_chain_entry(&mut serving, &prompt(PAGE), None, 16);
    let template_key = serving.cached.front().unwrap().key.clone();
    serving.cached.clear();

    let push_hot = |serving: &mut Serving, slot: i64, seq: u64| {
        serving.cached.push_back(CachedPrefix {
            key: template_key.clone(),
            slot,
            page_base: 0,
            pages: Vec::new(),
            lease: None,
            stored_pages: 0,
            page_count: 1,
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
            arm: crate::prefix_cache::StateArm::Speculative,
            chain: None,
            link: Some(ChainLink {
                parent: None,
                reply: false,
                stored_alloc: 0,
                stored_turns: 0,
                had_child: false,
                shared_or_forked: false,
                reused: true,
            }),
        });
    };

    // Seed 15 hot entries (`1..=15`) first. Demotion #1 exercises the unsynced
    // full-scan path (`1/20`); pushing slot 16 invalidates `sync_cache` so
    // demotion #2 exercises the unsynced full-scan path right at the old
    // `device_rows == 2` boundary (`2/20`); demotions #3..=#15 exercise the
    // synced fast path consecutively without invalidating `sync_cache`.
    for i in 1..=15i64 {
        push_hot(&mut serving, i, i as u64);
    }
    let ((), pressures) = record_host_pin_pressures(|| {
        assert_eq!(serving.demote_for_room_in(1, 16, |_| true), Some(1));
        push_hot(&mut serving, 16, 16);
        for expected in 2..=15i64 {
            assert_eq!(
                serving.demote_for_room_in(1, 16, |_| true),
                Some(expected),
                "demotion #{expected} must free hot slot {expected}"
            );
        }
    });
    assert_eq!(pressures.len(), 15);
    assert!(
        pressures[..9].iter().all(|&p| p == 0),
        "demotions 1..=9 of 20 live overflow rows (past device_rows=2) must stay Idle (0), got {pressures:?}"
    );
    assert!(
        pressures[9..14].iter().all(|&p| p == 1),
        "demotions 10..=14 of 20 live overflow rows (50%..70%) must be Paced (1), got {pressures:?}"
    );
    assert_eq!(
        pressures[14], 2,
        "demotion 15 of 20 live overflow rows (75%) must escalate to Critical (2), got {pressures:?}"
    );
    assert_eq!(serving.cached.iter().filter(|e| e.slot > base).count(), 15);

    // Once the deferred slabs adopt, serving pause drops to a no-op and
    // subsequent demotions emit no host-pin pressure escalations.
    job.run(|| true, roomy_host);
    serving.adopt_deferred_host_rows();
    assert!(serving.enter_host_pin_serve_pause_if_pending().is_none());
    let ((), after_adopt) = record_host_pin_pressures(|| {
        assert_eq!(serving.demote_for_room_in(1, 16, |_| true), Some(16));
    });
    assert!(
        after_adopt.is_empty(),
        "no host-pin pressure calls should fire after deferred rows adopt, got {after_adopt:?}"
    );
    drop(guard);
}

/// Exact DP-EP host-backed geometry (`device_rows = 2`, `boot_seed_host_rows = 594`,
/// `ovf_rows = 596`): verifies `demotion_host_pin_pressure` tracks live occupancy
/// across both device and boot-seed host rows, counts reserved host rows without
/// double-counting, and preserves exact legacy no-boot-seed thresholds.
#[test]
fn demotion_host_pin_pressure_uses_total_live_overflow_capacity_with_boot_seed_host_rows() {
    use crate::serve::snapshot_overflow::demotion_host_pin_pressure_for_test;

    const OVF_FIRST: i64 = 1_000;
    const OVF_ROWS: usize = 596;
    let mut occupied = vec![0u64; OVF_ROWS.div_ceil(64)];
    let mut reserved = std::collections::BTreeSet::new();
    let set_bit = |words: &mut [u64], idx: usize| {
        words[idx >> 6] |= 1u64 << (idx & 63);
    };

    // Demotion #1 (0 -> 1 / 596) and #3 (both device rows 0..2 full -> 3 / 596)
    // must stay Idle (0) rather than tripping Paced/Critical against `device_rows = 2`.
    assert_eq!(
        demotion_host_pin_pressure_for_test(&occupied, OVF_ROWS, OVF_FIRST, &reserved),
        0
    );
    set_bit(&mut occupied, 0);
    set_bit(&mut occupied, 1);
    assert_eq!(
        demotion_host_pin_pressure_for_test(&occupied, OVF_ROWS, OVF_FIRST, &reserved),
        0,
        "filling both GPU device overflow rows must stay Idle while 594 boot-seed host rows are free"
    );

    // Fill up to 296 live rows (296 + 1 = 297 < 298 = 50% of 596): still Idle (0).
    for i in 2..296 {
        set_bit(&mut occupied, i);
    }
    assert_eq!(
        demotion_host_pin_pressure_for_test(&occupied, OVF_ROWS, OVF_FIRST, &reserved),
        0
    );

    // A reserved boot-seed host slot (not yet in `occupied`) pushes count to 297 ->
    // next demotion hits 298 / 596 (50%): Paced (1). Duplicate reserved slot on
    // already-occupied row 1 must not double-count.
    reserved.insert(OVF_FIRST + 400);
    reserved.insert(OVF_FIRST + 1);
    assert_eq!(
        demotion_host_pin_pressure_for_test(&occupied, OVF_ROWS, OVF_FIRST, &reserved),
        1
    );

    // Fill to 445 live rows (445 + 1 = 446 < 447 = 75% of 596): still Paced (1).
    reserved.clear();
    for i in 296..445 {
        set_bit(&mut occupied, i);
    }
    assert_eq!(
        demotion_host_pin_pressure_for_test(&occupied, OVF_ROWS, OVF_FIRST, &reserved),
        1
    );

    // 446 + 1 = 447 / 596 (75%): Critical (2).
    set_bit(&mut occupied, 445);
    assert_eq!(
        demotion_host_pin_pressure_for_test(&occupied, OVF_ROWS, OVF_FIRST, &reserved),
        2
    );

    // Legacy no-boot-seed tier (`ovf_rows == device_rows == 128`) keeps exact
    // 50% / 75% thresholds and fails closed on zero capacity.
    let mut legacy = vec![0u64; 2];
    for i in 0..63 {
        set_bit(&mut legacy, i);
    }
    assert_eq!(
        demotion_host_pin_pressure_for_test(&legacy, 128, OVF_FIRST, &reserved),
        1
    );
    assert_eq!(
        demotion_host_pin_pressure_for_test(&legacy, 0, OVF_FIRST, &reserved),
        2
    );
}
