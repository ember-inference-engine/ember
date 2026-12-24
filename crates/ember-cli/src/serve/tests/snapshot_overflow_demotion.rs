//! `--snapshot-overflow` (david/ember#998, docs/1112-snapshot-overflow.md):
//! the demotion battery. A full hot tier moves its least-recently used
//! movable exact checkpoint into the Ember tier before the package ring
//! evicts or merges one. These tests drive the production call sites —
//! `alloc_slot_for` and `fresh_snapshot_slot` (through a real admission),
//! the reply-row allocator, the restore staging and the finalizer — on a
//! boot whose package ring is shrunk to a few rows, with a host model of the
//! two row spaces a copy touches installed as the [`RowCopyProbe`], so the
//! battery checks the bytes a restore stages against the bytes the demotion
//! took:
//!
//! - a demoted checkpoint restores to the same bytes, through the turn's
//!   own destination package row;
//! - the hot tier never loses a row a restore pinned (`in_use`,
//!   `shared_readers`), and with nothing left to move the allocator refuses
//!   exactly as without the tier — no virtual id is ever a destination;
//! - one LRU order over the tier: a demotion retires a reply leaf before a
//!   demoted chain head, a reply store takes a never-hit demoted exact leaf
//!   but never a hit one or a chain interior, and a full tier of exact
//!   leaves evicts its LRU demoted leaf, releasing its KV pages;
//! - chain links follow a demotion, and a restore through the child still
//!   walks to the head;
//! - the row account closes over a mixed sequence;
//! - without `--reply-continue` nothing is carved and demotion still works;
//! - a row-reuse hit never targets a virtual row, and an in-place extension
//!   from a virtual source returns the row to the tier.

use super::exact_resume::admit;
use super::reply_continue::{
    chain_below_head, finish_hit, lease, prompt, publish_reply, reply_continue_serving,
    store_chain_entry,
};
use super::snapshot_overflow::{assert_row_account, install_overflow, ROW_BYTES};
use super::store_pooled_entry;
use super::*;
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::rc::Rc;

/// The synthetic page every cache fixture here boots with.
const PAGE: usize = 128;

/// The host model's fake addresses: the state pool, the tier's device rows
/// and its pinned host rows sit at disjoint ranges, so each end of a copy
/// resolves into exactly one of them.
const POOL_VA: u64 = 0x10_0000;
const TIER_VA: u64 = 0x20_0000;
const HOST_VA: u64 = 0x30_0000;

/// The pattern salt: a pool row's bytes are `row ^ SALT` everywhere, so a
/// row's bytes name their row and no two rows share bytes.
const SALT: u8 = 0x5a;

/// The CPU battery's host model of the row spaces a copy touches: the
/// package state pool at `POOL_VA` (rows `0..=base`, the carved transfer row
/// included), the overflow tier's device rows at `TIER_VA` and its pinned
/// host rows at `HOST_VA`. Installed as the boot's [`RowCopyProbe`] it is the
/// only way bytes move, so the battery can check what a demotion took and
/// what a restore gave back.
struct HostRows {
    /// `[pool, device rows, host rows]`, each at its base address.
    spaces: [(u64, RefCell<Vec<u8>>); 3],
    device_rows: i64,
}

impl HostRows {
    /// `pool_rows` state-pool rows, `device_rows` device and `host_rows`
    /// host virtual rows, zeroed.
    fn new(pool_rows: i64, device_rows: i64, host_rows: i64) -> Self {
        let stride = ROW_BYTES as usize;
        let space = |rows: i64| RefCell::new(vec![0; rows as usize * stride]);
        Self {
            spaces: [
                (POOL_VA, space(pool_rows)),
                (TIER_VA, space(device_rows)),
                (HOST_VA, space(host_rows)),
            ],
            device_rows,
        }
    }

    fn pool(&self) -> &RefCell<Vec<u8>> {
        &self.spaces[0].1
    }

    /// Fill pool `row` with its checkpoint pattern: every byte `row ^ salt`.
    fn fill_pool_row(&self, row: i64, salt: u8) {
        let stride = ROW_BYTES as usize;
        let at = row as usize * stride;
        let byte = (row as u8) ^ salt;
        self.pool().borrow_mut()[at..at + stride].fill(byte);
    }

    /// Pool `row`'s current bytes.
    fn pool_row(&self, row: i64) -> Vec<u8> {
        let stride = ROW_BYTES as usize;
        let at = row as usize * stride;
        self.pool().borrow()[at..at + stride].to_vec()
    }

    /// Virtual row `slot`'s current bytes in whichever home holds it (`base`
    /// is the virtual ids' base).
    fn tier_row(&self, slot: i64, base: i64) -> Vec<u8> {
        let stride = ROW_BYTES as usize;
        let index = slot - base - 1;
        let (space, index) = if index < self.device_rows {
            (&self.spaces[1].1, index)
        } else {
            (&self.spaces[2].1, index - self.device_rows)
        };
        let at = index as usize * stride;
        space.borrow()[at..at + stride].to_vec()
    }

    /// Resolve one end of a copy into (space, byte offset), refusing any
    /// address outside the modelled spaces — the copy the production code
    /// asked for must name a row the boot actually maps.
    fn locate(&self, addr: u64, bytes: usize) -> Result<(usize, usize)> {
        let stride = ROW_BYTES as usize;
        for (index, (base, space)) in self.spaces.iter().enumerate() {
            if let Some(at) = addr.checked_sub(*base) {
                if at as usize + bytes <= space.borrow().len() {
                    return Ok((index, at as usize));
                }
            }
        }
        anyhow::bail!(
            "address {addr:#x} (+{bytes}, stride {stride}) is neither the state pool nor an \
             overflow row"
        );
    }
}

impl RowCopyProbe for HostRows {
    fn pool_base(&self) -> u64 {
        POOL_VA
    }

    fn copy_row(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        let (dst_space, dst_at) = self.locate(dst, bytes)?;
        let (src_space, src_at) = self.locate(src, bytes)?;
        if dst_space == src_space {
            self.spaces[dst_space]
                .1
                .borrow_mut()
                .copy_within(src_at..src_at + bytes, dst_at);
        } else {
            let from = self.spaces[src_space].1.borrow();
            let mut to = self.spaces[dst_space].1.borrow_mut();
            to[dst_at..dst_at + bytes].copy_from_slice(&from[src_at..src_at + bytes]);
        }
        Ok(())
    }
}

/// The demotion battery's boot: the reply-continue fixture with the package
/// ring shrunk to `hot` rows (before any carve) and the tier of `tier_rows`
/// device rows installed the way the production boot builds it. The host
/// model is attached as the row-copy probe and `attach_va` names the tier's
/// rows, so every demotion and restore copy resolves and moves bytes.
/// Returns the serving, the virtual ids' base and the model.
fn tier_serving(hot: i64, tier_rows: i64, reply: bool) -> (Serving, i64, Rc<HostRows>) {
    tiered_serving(hot, tier_rows, 0, reply)
}

/// [`tier_serving`] with `host` pinned host rows above the `device` rows,
/// their model attached at `HOST_VA`.
fn tiered_serving(hot: i64, device: i64, host: i64, reply: bool) -> (Serving, i64, Rc<HostRows>) {
    let mut serving = reply_continue_serving();
    serving.reply_continue = reply;
    serving.slot_hi = serving.slot_lo + hot - 1;
    let base = install_overflow(&mut serving, device, host);
    let model = Rc::new(HostRows::new(base + 1, device, host));
    serving.row_copy_probe = Some(model.clone());
    let tier = serving.overflow.as_mut().expect("the tier is installed");
    tier.attach_va(TIER_VA);
    tier.attach_host_va(HOST_VA);
    (serving, base, model)
}

/// Force one demotion the way a production exact allocation does: the ring is
/// full, so `alloc_slot_for`'s `demote_for_room` moves the LRU movable exact
/// checkpoint out before the allocator grants the row it freed. The granted
/// row stays reserved (the production admission holds it until its store
/// lands); return it with [`release_probe_row`].
fn force_demotion(serving: &mut Serving, ids: &[u32]) -> i64 {
    serving
        .alloc_slot_for(&[], ids, 8, 0)
        .expect("the demotion freed a package row for the allocator")
}

/// Return a probe allocation's row, the way an admission that never stored
/// (an abandoned turn) returns its reservation.
fn release_probe_row(serving: &mut Serving, row: i64) {
    assert!(
        serving.reserved_snapshots.remove(&row),
        "the probe allocation held row {row}"
    );
}

/// [`force_demotion`] with the granted row's reservation returned: the
/// demotion stays (the entry keeps its virtual row) and the package row is
/// free for the next turn's destination.
fn demote_and_release(serving: &mut Serving, ids: &[u32]) {
    let row = force_demotion(serving, ids);
    release_probe_row(serving, row);
}

/// The slot of the resident exact entry at `span`.
fn slot_at_span(serving: &Serving, span: usize) -> i64 {
    serving
        .cached
        .iter()
        .find(|entry| entry.key.span() == span)
        .unwrap_or_else(|| panic!("an entry at span {span}"))
        .slot
}

/// The parent link of the resident entry at `span`.
fn parent_of(serving: &Serving, span: usize) -> Option<i64> {
    serving
        .cached
        .iter()
        .find(|entry| entry.key.span() == span)
        .unwrap_or_else(|| panic!("an entry at span {span}"))
        .parent_slot()
}

/// Publish one reply leaf under the resident exact-P checkpoint at
/// `tokens`' span, the way a finished lane's finalizer does (`publish_reply`
/// with the lane's page window). Returns the leaf's virtual slot.
fn publish_leaf_on(serving: &mut Serving, tokens: &[u32], reply: &[u32]) -> i64 {
    let parent = serving
        .cached
        .iter()
        .find(|entry| {
            entry.in_chain()
                && !entry.poisoned
                && entry.lease.is_some()
                && entry.arm == StateArm::Speculative
                && entry.key.span() == tokens.len()
        })
        .expect("the exact-P parent is resident")
        .slot;
    let mut lane = lease(serving, 2);
    let mut lane_pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == parent)
        .expect("the parent is resident")
        .pages
        .clone();
    lane_pages.extend(lane.pages().iter().map(|page| *page as i32));
    publish_reply(serving, tokens, reply, &lane_pages, &mut lane)
}

/// The tier's row account: no two entries share a slot, no entry holds a
/// carved transfer row, and the gauge's kinds sum to the entries holding
/// virtual rows.
fn assert_tier_account(serving: &Serving, base: i64) {
    let slots: BTreeSet<i64> = serving.cached.iter().map(|entry| entry.slot).collect();
    assert_eq!(
        slots.len(),
        serving.cached.len(),
        "no two entries share a slot"
    );
    let virtuals = serving
        .cached
        .iter()
        .filter(|entry| serving.overflow_virtual(entry.slot))
        .count() as i64;
    let carved: BTreeSet<i64> = if serving.reply_continue {
        ((base - TRANSFER_ROWS + 1)..=base).collect()
    } else {
        BTreeSet::new()
    };
    assert!(
        slots.is_disjoint(&carved),
        "no entry holds a carved transfer row ({carved:?} against {slots:?})"
    );
    let gauge = serving.overflow_gauge().expect("the tier");
    assert_eq!(
        gauge.resident_exact + gauge.resident_reply,
        virtuals,
        "the gauge's kinds sum to the entries holding virtual rows"
    );
}

/// An overflowed exact checkpoint restores to the same bytes: the demotion
/// moves the LRU entry's row into a virtual row through the probe (the only
/// way bytes move), the freed package row is overwritten by its new owner,
/// and a later hit on the demoted tokens stages the restore into the
/// admission's own destination row — the checkpoint's original bytes come
/// back in a package row, with the gauge naming one demotion and one exact
/// restore.
#[test]
fn an_overflowed_exact_checkpoint_restores_to_the_same_bytes() {
    let (mut serving, base, model) = tier_serving(4, 8, true);
    assert_eq!(
        serving.slot_hi,
        base - TRANSFER_ROWS,
        "the carve took the transfer rows off the top"
    );
    let (head, root, exact) = chain_below_head(&mut serving, 400);
    for row in [head, root, exact] {
        model.fill_pool_row(row, SALT);
    }
    let head_pattern = model.pool_row(head);

    // The ring is full; a fresh request's exact allocation demotes the LRU
    // movable checkpoint — the head — into a free virtual row and grants the
    // row it freed.
    let miss = admit(&mut serving, &(5_000_000..5_000_600).collect::<Vec<u32>>());
    assert_eq!(miss.resume.prefix_len, 0, "a distinct prompt is a miss");
    assert_eq!(
        miss.resume.snapshot_slot, head,
        "the allocation took the row the demotion freed"
    );
    let tier_slot = slot_at_span(&serving, PAGE);
    assert!(
        serving.overflow_virtual(tier_slot),
        "the head now holds a virtual row ({tier_slot})"
    );
    assert_eq!(
        model.tier_row(tier_slot, base),
        head_pattern,
        "the virtual row holds the demoted row's bytes"
    );
    assert_eq!(
        serving.overflow_gauge().expect("the tier").demotions,
        1,
        "one demotion, no eviction"
    );

    // The freed row's new owner overwrites it; the reservation the admission
    // held is returned the way an abandoned turn returns it.
    model.fill_pool_row(head, !SALT);
    assert_ne!(model.pool_row(head), head_pattern);
    release_probe_row(&mut serving, head);

    let hit = admit(&mut serving, &prompt(PAGE));
    assert_eq!(hit.resume.prefix_len, PAGE, "the head's span restores");
    assert_eq!(
        hit.resume.prefix_slot, tier_slot,
        "the hit's source is the virtual row"
    );
    let destination = hit.resume.snapshot_slot;
    assert!(
        (serving.slot_lo..=serving.slot_hi).contains(&destination),
        "the destination is a package row ({destination})"
    );
    let mut staged = hit.resume;
    serving.stage_overflow_restore(&mut staged);
    assert_eq!(
        staged.prefix_slot, destination,
        "the ladder stages with the destination row"
    );
    assert_eq!(
        model.pool_row(destination),
        head_pattern,
        "the destination row holds the checkpoint's original bytes"
    );
    let gauge = serving.overflow_gauge().expect("the tier");
    assert_eq!(gauge.demotions, 1);
    assert_eq!(gauge.restores_exact, 1);
    assert_eq!(gauge.restores_reply, 0);
    assert_eq!(
        gauge.resident_exact, 1,
        "the head still holds its virtual row"
    );
    serving.release_prefix(tier_slot);
}

/// A checkpoint demoted past the device rows lands in a pinned host row and
/// restores to the same bytes (#998 "the snapshot-row cliff"): with the one
/// device row held by an in-flight store, the demotion copies the head's row
/// into the first host row, the park paths address it at the host alias, and
/// a hit stages it back into the admission's own package row, with the gauge
/// naming one host demotion, one host restore and one host-resident row.
#[test]
fn a_host_row_checkpoint_restores_to_the_same_bytes() {
    let (mut serving, base, model) = tiered_serving(4, 1, 4, true);
    let device_row = base + 1;
    serving.reserved_snapshots.insert(device_row);
    let (head, root, exact) = chain_below_head(&mut serving, 400);
    for row in [head, root, exact] {
        model.fill_pool_row(row, SALT);
    }
    let head_pattern = model.pool_row(head);

    let miss = admit(&mut serving, &(5_000_000..5_000_600).collect::<Vec<u32>>());
    assert_eq!(
        miss.resume.snapshot_slot, head,
        "the demotion freed the head's row"
    );
    let tier_slot = slot_at_span(&serving, PAGE);
    let tier = serving.overflow.as_ref().expect("the tier");
    assert_eq!(
        tier_slot,
        base + 2,
        "the held device row sent the head to the first host row"
    );
    assert!(tier.is_host(tier_slot) && !tier.is_host(device_row));
    assert_eq!(
        tier.row_va(tier_slot),
        Some(HOST_VA),
        "the park paths read a host row at its alias"
    );
    assert_eq!(
        model.tier_row(tier_slot, base),
        head_pattern,
        "the host row holds the demoted row's bytes"
    );

    model.fill_pool_row(head, !SALT);
    release_probe_row(&mut serving, head);
    let hit = admit(&mut serving, &prompt(PAGE));
    assert_eq!(
        hit.resume.prefix_slot, tier_slot,
        "the hit's source is the host row"
    );
    let destination = hit.resume.snapshot_slot;
    let mut staged = hit.resume;
    serving.stage_overflow_restore(&mut staged);
    assert_eq!(staged.prefix_slot, destination);
    assert_eq!(
        model.pool_row(destination),
        head_pattern,
        "the destination row holds the checkpoint's original bytes"
    );
    let gauge = serving.overflow_gauge().expect("the tier");
    assert_eq!((gauge.rows, gauge.host_rows), (5, 4));
    assert_eq!((gauge.demotions, gauge.host_demotions), (1, 1));
    assert_eq!((gauge.restores_exact, gauge.host_restores), (1, 1));
    assert_eq!(gauge.resident_host, 1, "the head still holds its host row");
    serving.release_prefix(tier_slot);
    serving.reserved_snapshots.remove(&device_row);
}

/// The hot tier never loses a row a restore pinned: the admission pins its
/// source before its destination allocation runs (`in_use`; a second reader
/// adds `shared_readers`), so the LRU demotion skips it and takes the next
/// movable entry instead. Once every movable entry is pinned or demoted the
/// row allocator refuses (no panic, no virtual id granted as a destination)
/// and the admission degrades to the lane's scratch row instead of a 503.
#[test]
fn the_hot_tier_never_loses_a_row_a_restore_pinned() {
    let (mut serving, _base, model) = tier_serving(4, 8, true);
    let (head, root, exact) = chain_below_head(&mut serving, 400);
    for row in [head, root, exact] {
        model.fill_pool_row(row, SALT);
    }
    let head_pattern = model.pool_row(head);

    let first = admit(&mut serving, &prompt(PAGE));
    assert_eq!(
        first.resume.prefix_slot, head,
        "the pinned head keeps its package row"
    );
    assert_eq!(
        first.resume.snapshot_slot, root,
        "the destination is the row the demotion freed"
    );
    assert!(
        serving.overflow_virtual(slot_at_span(&serving, 2 * PAGE)),
        "the demotion took the next LRU entry (the root), not the pinned head"
    );
    assert_eq!(
        model.pool_row(head),
        head_pattern,
        "the pinned row's bytes are untouched"
    );
    assert_eq!(serving.overflow_gauge().expect("the tier").demotions, 1);

    // A second reader on the same source pins it through `shared_readers`.
    let second = admit(&mut serving, &prompt(PAGE));
    let head_entry = serving
        .cached
        .iter()
        .find(|entry| entry.slot == head)
        .expect("the head is resident");
    assert!(
        head_entry.in_use && head_entry.shared_readers == 1,
        "two readers hold the head"
    );
    assert_eq!(
        second.resume.snapshot_slot, exact,
        "the second demotion freed the exact end's row for the destination"
    );
    assert!(serving.overflow_virtual(slot_at_span(&serving, 400)));
    assert_eq!(serving.overflow_gauge().expect("the tier").demotions, 2);
    assert_eq!(model.pool_row(head), head_pattern);

    // Every movable entry is pinned or demoted: the row allocator refuses,
    // nothing moves, and the admission degrades to the lane's scratch row
    // (no checkpoint stored) rather than refusing the request.
    assert_eq!(
        serving
            .fresh_snapshot_slot(&[], 0, &prompt(PAGE), 8, 0)
            .ok(),
        Some(crate::serve::pages::scratch_snapshot_row(
            serving.max_batch,
            0
        )),
        "a full pinned ring degrades to the scratch row"
    );
    assert_eq!(
        serving
            .overflow_gauge()
            .expect("the tier")
            .scratch_admissions,
        1
    );
    assert_eq!(
        serving.alloc_slot_for(&[], &prompt(PAGE), 8, 0),
        None,
        "no destination row is granted"
    );
    assert_eq!(slot_at_span(&serving, PAGE), head, "nothing moved");
    assert_eq!(
        serving.overflow_gauge().expect("the tier").demotions,
        2,
        "nothing could move"
    );
    assert_eq!(model.pool_row(head), head_pattern);
    serving.release_prefix(head);
    serving.release_prefix(head);
    assert!(
        !serving
            .cached
            .iter()
            .find(|entry| entry.slot == head)
            .expect("the head is resident")
            .in_use
    );
}

/// A demotion into a full tier retires the reply leaf, not a demoted chain
/// head (its descendants name its pages): the eviction names the Ember ring
/// (`ring`) and the demotion reuses the leaf's row; no demoted exact
/// checkpoint is evicted.
#[test]
fn a_demotion_retires_the_reply_leaf_before_a_demoted_chain_head() {
    let (mut serving, base, _model) = tier_serving(4, 2, true);
    let (_, _, exact) = chain_below_head(&mut serving, 400);
    assert_eq!(
        exact, serving.slot_hi,
        "the exact end holds the ring's top row"
    );
    let p = prompt(400);
    let g: Vec<u32> = (1_000_000..1_000_200).collect();
    let leaf = publish_leaf_on(&mut serving, &p, &g);
    assert!(serving.overflow_virtual(leaf));

    // The head demotes into the tier's last free row.
    force_demotion(&mut serving, &prompt(PAGE));
    assert!(serving.overflow_virtual(slot_at_span(&serving, PAGE)));
    assert_eq!(
        serving
            .cached
            .iter()
            .filter(|entry| entry.is_reply())
            .count(),
        1,
        "the leaf is untouched while a free row exists"
    );

    // The tier is full: the next demotion must retire the reply leaf, not
    // evict the demoted exact row.
    force_demotion(&mut serving, &prompt(PAGE));
    assert_eq!(
        serving
            .cached
            .iter()
            .filter(|entry| entry.is_reply())
            .count(),
        0,
        "the leaf was retired"
    );
    let hook = serving.prefix_hook.metrics();
    assert_eq!(
        hook.reply_evictions.get("ring").copied(),
        Some(1),
        "the eviction names the Ember ring"
    );
    assert_eq!(
        slot_at_span(&serving, PAGE),
        base + 2,
        "the demoted exact row survived on its virtual row"
    );
    assert_eq!(
        slot_at_span(&serving, 2 * PAGE),
        leaf,
        "the root reused the leaf's virtual row"
    );
    assert_eq!(
        slot_at_span(&serving, 400),
        exact,
        "the exact end keeps its package row"
    );
    let gauge = serving.overflow_gauge().expect("the tier");
    assert_eq!(gauge.demotions, 2);
    assert_eq!(gauge.evicted_exact, 0);
    assert_eq!((gauge.resident_exact, gauge.resident_reply), (2, 0));
    assert_row_account(&serving);
}

/// A reply never displaces a demoted chain interior: with the tier full of
/// demoted parents, the production reply-row allocator (`reply_row`, the
/// store's row source — `keep_lane_reply` turns its `None` into the
/// `no_free_row` skip) finds no row, and no exact entry moved or left for
/// the attempt.
#[test]
fn a_reply_never_displaces_a_demoted_chain_interior() {
    let (mut serving, _base, _model) = tier_serving(4, 2, true);
    let (_, _, exact) = chain_below_head(&mut serving, 400);
    force_demotion(&mut serving, &prompt(PAGE));
    force_demotion(&mut serving, &prompt(PAGE));
    assert_eq!(
        serving.overflow_gauge().expect("the tier").resident_exact,
        2,
        "the tier is full of exact rows"
    );

    assert_eq!(
        serving.reply_row(Some(exact)),
        None,
        "no row for a reply leaf"
    );
    assert!(
        serving.overflow_virtual(slot_at_span(&serving, PAGE))
            && serving.overflow_virtual(slot_at_span(&serving, 2 * PAGE)),
        "both demoted exact entries stayed"
    );
    assert_eq!(
        slot_at_span(&serving, 400),
        exact,
        "the undemoted exact end keeps its row"
    );
    let gauge = serving.overflow_gauge().expect("the tier");
    assert_eq!(
        (gauge.evicted_exact, gauge.no_scratch_stores),
        (0, 0),
        "nothing was evicted for the reply, and the skip is no_free_row, not no_scratch"
    );
}

/// A reply takes the least-recently used demoted exact leaf no restore ever
/// came back for, never one that has been hit (docs/1049 §3): with the tier
/// full of two childless demoted heads, the older one hit, `reply_row`
/// evicts the younger never-hit one and hands out its row; with both hit it
/// finds nothing (`no_free_row`).
#[test]
fn a_reply_takes_a_never_hit_demoted_leaf_never_a_hit_one() {
    let full_tier = || {
        let (mut serving, base, _model) = tier_serving(4, 2, true);
        for index in 0..3u32 {
            let span = PAGE as u32 * (index + 1);
            let tokens: Vec<u32> = (index * 1_000_000..index * 1_000_000 + span).collect();
            store_chain_entry(&mut serving, &tokens, None, 16);
        }
        force_demotion(&mut serving, &prompt(PAGE));
        force_demotion(&mut serving, &prompt(PAGE));
        assert_eq!(
            (
                slot_at_span(&serving, PAGE),
                slot_at_span(&serving, 2 * PAGE)
            ),
            (base + 1, base + 2),
            "the two oldest heads hold the tier"
        );
        serving
    };
    // A hit is a restore admitted since the store (`was_hit`).
    let hit = |serving: &mut Serving, span: usize| {
        let entry = serving
            .cached
            .iter_mut()
            .find(|entry| entry.key.span() == span)
            .expect("the head is resident");
        entry.last_used = entry.seq + 1;
    };

    let mut serving = full_tier();
    hit(&mut serving, PAGE);
    let row = slot_at_span(&serving, 2 * PAGE);
    assert_eq!(
        serving.reply_row(Some(row)),
        None,
        "a child cannot take its parent's row"
    );
    assert_eq!(
        serving.reply_row(None),
        Some(row),
        "the never-hit leaf gave the reply its row"
    );
    assert!(
        !serving
            .cached
            .iter()
            .any(|entry| entry.key.span() == 2 * PAGE),
        "the never-hit leaf left the cache"
    );
    assert!(
        serving.overflow_virtual(slot_at_span(&serving, PAGE)),
        "the hit leaf kept its virtual row although it is older"
    );
    assert_eq!(serving.overflow_gauge().expect("the tier").evicted_exact, 1);
    assert_eq!(serving.reply_row_displacements, 0);

    let mut serving = full_tier();
    hit(&mut serving, PAGE);
    hit(&mut serving, 2 * PAGE);
    assert_eq!(serving.reply_row(None), None, "no row for a reply leaf");
    assert_eq!(serving.overflow_gauge().expect("the tier").evicted_exact, 0);
    assert_eq!(
        serving.overflow_gauge().expect("the tier").resident_exact,
        2
    );
}

/// A full tier of exact leaves gives up its LRU demoted exact leaf for a
/// newer demotion: the tier's own eviction (`evicted_exact`) releases the
/// entry and returns its KV pages to the pool, and the row-eviction account
/// names the released head.
#[test]
fn a_full_tier_of_exact_leaves_evicts_its_lru_demoted_leaf() {
    let (mut serving, base, _model) = tier_serving(4, 2, true);
    // Three conversations of one head entry each: childless, so the tier's
    // own LRU eviction may take them (a chain interior never moves).
    for index in 0..3u32 {
        let span = PAGE as u32 * (index + 1);
        let tokens: Vec<u32> = (index * 1_000_000..index * 1_000_000 + span).collect();
        let (row, _) = store_chain_entry(&mut serving, &tokens, None, 16);
        assert_eq!(row, serving.slot_lo + index as i64);
    }
    force_demotion(&mut serving, &prompt(PAGE));
    force_demotion(&mut serving, &prompt(PAGE));
    let free_before = serving.kv_pool.as_ref().expect("the pool").free_pages();
    let invalidations = serving.prefix_hook.metrics().invalidations;

    force_demotion(&mut serving, &prompt(PAGE));

    let gauge = serving.overflow_gauge().expect("the tier");
    assert_eq!(
        gauge.evicted_exact, 1,
        "the tier evicted its LRU exact leaf"
    );
    assert_eq!(gauge.demotions, 3);
    assert!(
        !serving.cached.iter().any(|entry| entry.key.span() == PAGE),
        "the evicted leaf is gone"
    );
    assert_eq!(
        slot_at_span(&serving, 2 * PAGE),
        base + 2,
        "the younger demoted leaf keeps its virtual row"
    );
    assert_eq!(
        slot_at_span(&serving, 3 * PAGE),
        base + 1,
        "the newest demotion took the evicted leaf's virtual row"
    );
    assert!(
        serving.kv_pool.as_ref().expect("the pool").free_pages() > free_before,
        "the evicted leaf's KV pages returned to the pool"
    );
    assert_eq!(
        serving.prefix_hook.metrics().invalidations,
        invalidations + 1,
        "the eviction is visible, never silent"
    );
    assert_eq!(
        serving
            .prefix_hook
            .metrics()
            .row_evictions
            .get("shared_head")
            .copied(),
        Some(1),
        "the row account names the released head"
    );
}

/// Chain links follow a demotion: demoting a chain interior rewrites its
/// children's `parent` onto the virtual row, the ancestor protection
/// (`slots_with_children`) follows, and a restore admitted through the child
/// still walks to the head across the virtual hops.
#[test]
fn chain_links_follow_a_demotion() {
    let (mut serving, _base, model) = tier_serving(4, 8, true);
    let (head, root, exact) = chain_below_head(&mut serving, 400);
    for row in [head, root, exact] {
        model.fill_pool_row(row, SALT);
    }
    let first = force_demotion(&mut serving, &prompt(PAGE));
    let head_slot = slot_at_span(&serving, PAGE);
    assert!(serving.overflow_virtual(head_slot));
    assert_eq!(
        slot_at_span(&serving, 2 * PAGE),
        root,
        "the root keeps its row"
    );
    assert_eq!(
        parent_of(&serving, 2 * PAGE),
        Some(head_slot),
        "the root names the head's virtual row"
    );
    let second = force_demotion(&mut serving, &prompt(PAGE));
    let root_slot = slot_at_span(&serving, 2 * PAGE);
    assert!(serving.overflow_virtual(root_slot));
    assert_eq!(
        parent_of(&serving, 400),
        Some(root_slot),
        "the exact end names the root's virtual row"
    );
    assert_eq!(
        parent_of(&serving, PAGE),
        None,
        "the head is still the head"
    );
    let protected = crate::serve::cache::slots_with_children(&serving.cached);
    assert!(
        protected.contains(&head_slot) && protected.contains(&root_slot),
        "the demoted interiors stay ancestor-protected on their virtual rows"
    );
    release_probe_row(&mut serving, first);
    release_probe_row(&mut serving, second);

    // A restore through the child finds its ancestors: the hit on the exact
    // end finishes into a child of it, and the stored chain walks
    // child → exact end → root → head with every hop resident.
    let turn: Vec<u32> = prompt(400).into_iter().chain(7_000..7_064).collect();
    let admission = admit(&mut serving, &turn);
    assert_eq!(admission.resume.prefix_len, 400, "the exact end restores");
    assert_eq!(admission.resume.prefix_slot, exact);
    finish_hit(&mut serving, &admission, &turn);
    let mut hop = parent_of(&serving, turn.len());
    let mut hops = 0;
    while let Some(slot) = hop {
        let entry = serving
            .cached
            .iter()
            .find(|entry| entry.slot == slot)
            .unwrap_or_else(|| panic!("ancestor {slot} is resident"));
        hop = entry.parent_slot();
        hops += 1;
    }
    assert_eq!(
        (hops, parent_of(&serving, 400)),
        (3, Some(root_slot)),
        "the walk crossed the exact end, the root and the head"
    );
}

/// The row account closes over a mixed sequence — demotions, a reply store,
/// a staged reply restore and the fold: the tier's resident count equals the
/// entries holding virtual rows, no two entries share a slot, no entry holds
/// the carved transfer row, and the gauge's kinds sum to the resident count.
#[test]
fn the_row_account_closes_over_a_mixed_sequence() {
    let (mut serving, base, _model) = tier_serving(4, 3, true);
    chain_below_head(&mut serving, 400);
    let p = prompt(400);
    let g: Vec<u32> = (1_000_000..1_000_200).collect();
    let leaf = publish_leaf_on(&mut serving, &p, &g);
    assert!(serving.overflow_virtual(leaf));
    let first = force_demotion(&mut serving, &prompt(PAGE));
    let second = force_demotion(&mut serving, &prompt(PAGE));
    release_probe_row(&mut serving, first);
    release_probe_row(&mut serving, second);
    assert_tier_account(&serving, base);

    let mut continuing = p.clone();
    continuing.extend_from_slice(&g);
    continuing.extend(9_000..9_060);
    let admission = admit(&mut serving, &continuing);
    assert_eq!(
        admission.resume.prefix_slot, leaf,
        "the hit restores the reply leaf"
    );
    let mut staged = admission.resume;
    serving.stage_overflow_restore(&mut staged);
    assert!(
        !serving.overflow_virtual(staged.prefix_slot),
        "the staged restore names a package row"
    );
    finish_hit(&mut serving, &admission, &continuing);
    assert_eq!(
        serving.metrics.reply_rows_folded, 1,
        "the continued leaf folds"
    );
    assert_tier_account(&serving, base);
    assert_row_account(&serving);

    let gauge = serving.overflow_gauge().expect("the tier");
    assert_eq!((gauge.demotions, gauge.restores_reply), (2, 1));
    assert_eq!(gauge.restores_exact, 0);
    assert_eq!((gauge.resident_exact, gauge.resident_reply), (2, 0));
}

/// Without `--reply-continue` nothing is carved: `install_overflow` leaves
/// the declared ring untouched (no transfer rows, no reservations) and the
/// demotion and restore still work over the full ring.
#[test]
fn without_reply_continue_nothing_is_carved() {
    let (mut serving, base, model) = tier_serving(4, 8, false);
    assert_eq!(
        (serving.slot_hi, base),
        (serving.slot_lo + 3, serving.slot_lo + 3),
        "the declared top is the virtual ids' base, nothing carved"
    );
    assert!(
        serving.reserved_snapshots.is_empty(),
        "no transfer row is reserved"
    );
    assert_eq!(
        serving.overflow_gauge().expect("the tier").rows,
        8,
        "the tier itself is unaffected"
    );

    // A fourth entry fills the four-row ring, so the next allocation
    // demotes the LRU entry exactly as with replies kept.
    let (head, _, exact) = chain_below_head(&mut serving, 400);
    let tokens: Vec<u32> = prompt(400).into_iter().chain(6_000..6_112).collect();
    let (fourth, _) = store_chain_entry(&mut serving, &tokens, Some(exact), 16);
    assert_eq!(fourth, base);
    for row in [head, fourth] {
        model.fill_pool_row(row, SALT);
    }
    let head_pattern = model.pool_row(head);
    demote_and_release(&mut serving, &prompt(PAGE));
    let tier_slot = slot_at_span(&serving, PAGE);
    assert!(serving.overflow_virtual(tier_slot), "the head demoted");
    assert_eq!(
        model.tier_row(tier_slot, base),
        head_pattern,
        "the virtual row holds the demoted bytes"
    );
    model.fill_pool_row(head, !SALT);
    let admission = admit(&mut serving, &prompt(PAGE));
    assert_eq!(admission.resume.prefix_slot, tier_slot);
    let mut staged = admission.resume;
    serving.stage_overflow_restore(&mut staged);
    assert_eq!(
        model.pool_row(staged.prefix_slot),
        head_pattern,
        "the restore staged the original bytes into a package row"
    );
    assert_eq!(
        serving.overflow_gauge().expect("the tier").restores_exact,
        1
    );
    serving.release_prefix(tier_slot);
}

/// A row-reuse hit never targets a virtual row: the same non-chain entry
/// whose package row a hit reuses (`snapshot_slot == prefix_slot`) loses the
/// reuse once demoted — the hit takes a package destination and restores
/// through it — and the committed in-place extension re-keys the entry onto
/// that row, returning the virtual row to the tier.
#[test]
fn a_row_reuse_hit_never_targets_a_virtual_row() {
    // The control: on its own package row the entry's row is its own reuse
    // destination. The continuation ends on a whole page — the in-place
    // extension commits only whole-page boundaries.
    let (mut serving, _base, _model) = tier_serving(3, 8, true);
    store_pooled_entry(
        &mut serving,
        prompt(PAGE),
        1,
        PAGE,
        8,
        StateArm::Speculative,
    );
    let continuation = prompt(2 * PAGE);
    let admission = admit(&mut serving, &continuation);
    assert_eq!(admission.resume.prefix_slot, 1);
    assert_eq!(
        admission.resume.snapshot_slot, 1,
        "a package row is its own reuse destination"
    );
    assert_eq!(serving.metrics.session_row_reuses, 1);
    finish_hit(&mut serving, &admission, &continuation);
    assert_eq!(
        slot_at_span(&serving, 2 * PAGE),
        1,
        "the control's in-place extension grew the entry in its row"
    );

    // The demoted entry: the same fixture shape on a one-row ring, demoted
    // into the tier before the turn.
    let (mut serving, base, _model) = tier_serving(2, 8, true);
    store_pooled_entry(
        &mut serving,
        prompt(PAGE),
        1,
        PAGE,
        8,
        StateArm::Speculative,
    );
    demote_and_release(&mut serving, &prompt(PAGE));
    let tier_slot = slot_at_span(&serving, PAGE);
    assert!(serving.overflow_virtual(tier_slot));
    let admission = admit(&mut serving, &continuation);
    assert_eq!(
        admission.resume.prefix_slot, tier_slot,
        "the demoted entry restores from its virtual row"
    );
    assert_eq!(
        admission.resume.snapshot_slot, 1,
        "the hit takes a package destination, never the virtual row"
    );
    assert_ne!(
        admission.resume.snapshot_slot, admission.resume.prefix_slot,
        "no row reuse"
    );
    assert_eq!(serving.metrics.session_row_reuses, 0);
    let mut staged = admission.resume;
    serving.stage_overflow_restore(&mut staged);
    assert_eq!(staged.prefix_slot, 1);

    finish_hit(&mut serving, &admission, &continuation);
    let entry = serving
        .cached
        .iter()
        .find(|entry| entry.key.span() == continuation.len())
        .expect("the grown entry");
    assert_eq!(
        entry.slot, 1,
        "the in-place extension re-keyed the entry onto its package destination"
    );
    assert_eq!(
        serving.free_overflow_row(),
        Some(tier_slot),
        "the virtual row {tier_slot} is free again (base {base})"
    );
    assert_eq!(
        serving.overflow_gauge().expect("the tier").resident_exact,
        0
    );
}

/// A removal that bypasses the release funnel frees its virtual row too:
/// `invalidate_prefix_entry` (a refused restore) and `retire_poisoned` (the
/// last reader of a poisoned entry releasing it) both drop entries straight
/// out of `take_with_descendants`. The row is free again and the next
/// demotion reuses it.
#[test]
fn an_invalidated_or_poisoned_tier_entry_frees_its_virtual_row() {
    let (mut serving, base, _model) = tier_serving(2, 1, true);
    store_pooled_entry(
        &mut serving,
        prompt(PAGE),
        1,
        PAGE,
        8,
        StateArm::Speculative,
    );
    demote_and_release(&mut serving, &prompt(PAGE));
    let tier_slot = slot_at_span(&serving, PAGE);
    assert_eq!(tier_slot, base + 1, "the tier's one row");
    assert_eq!(serving.overflow_resident(), 1);
    assert_eq!(serving.free_overflow_row(), None, "the one row is held");

    serving.invalidate_prefix_entry(tier_slot, "a refused restore");
    assert!(serving.cached.iter().all(|entry| entry.slot != tier_slot));
    assert_eq!(
        serving.overflow_resident(),
        0,
        "the invalidation freed the row"
    );
    assert_eq!(serving.free_overflow_row(), Some(tier_slot));
    assert_tier_account(&serving, base);

    // The same row takes the next demotion, then a poisoned retirement frees
    // it: the entry's last reader releases it (`release_prefix` →
    // `unpin_prefix` → `retire_poisoned`).
    store_pooled_entry(
        &mut serving,
        prompt(2 * PAGE),
        1,
        2 * PAGE,
        8,
        StateArm::Speculative,
    );
    demote_and_release(&mut serving, &prompt(2 * PAGE));
    assert_eq!(
        slot_at_span(&serving, 2 * PAGE),
        tier_slot,
        "the next demotion reuses the freed row"
    );
    let entry = serving
        .cached
        .iter_mut()
        .find(|entry| entry.slot == tier_slot)
        .expect("the demoted entry");
    entry.in_use = true;
    entry.poisoned = true;
    serving.release_prefix(tier_slot);
    assert!(serving.cached.iter().all(|entry| entry.slot != tier_slot));
    assert_eq!(
        serving.overflow_resident(),
        0,
        "the retirement freed the row"
    );
    assert_eq!(serving.free_overflow_row(), Some(tier_slot));
    assert_tier_account(&serving, base);
}

/// On a `reply_continue` boot, a full hot ring folds an idle, never-hit,
/// private non-root exact interior directly into its sole exact child with zero
/// overflow copy, keeping the child's lease and bytes intact; once that
/// interior has been hit (`was_hit`) or marked `shared_or_forked`, it demotes
/// to the overflow tier instead of folding.
#[test]
fn unhit_private_hot_interior_folds_before_overflow_demotion_on_reply_boot() {
    // Unhit private non-root interior `exact` (head -> root -> exact -> leaf).
    let (mut serving, base, model) = tier_serving(5, 4, true);
    let (head, root, exact) = chain_below_head(&mut serving, 400);
    let leaf_tokens: Vec<u32> = prompt(400).into_iter().chain(6_000..6_160).collect();
    let (leaf, _) = store_chain_entry(&mut serving, &leaf_tokens, Some(exact), 16);
    model.fill_pool_row(leaf, SALT);
    let leaf_pattern = model.pool_row(leaf);
    let pages_before: u64 = serving.cached.iter().map(|e| e.pages(PAGE)).sum();

    let freed = force_demotion(&mut serving, &prompt(PAGE));
    assert_eq!(freed, exact, "the never-hit non-root interior folded");
    assert_eq!(
        serving.overflow_gauge().expect("tier").demotions,
        0,
        "folding needed zero overflow copy"
    );
    assert!(serving.cached.iter().all(|e| e.key.span() != 400));
    assert_eq!(
        parent_of(&serving, leaf_tokens.len()),
        Some(root),
        "leaf re-linked directly to the branch root"
    );
    assert_eq!(
        serving.cached.iter().map(|e| e.pages(PAGE)).sum::<u64>(),
        pages_before,
        "folding drops zero KV pages"
    );
    assert_eq!(model.pool_row(leaf), leaf_pattern);
    assert!(serving.cached.iter().any(|e| e.slot == head && e.is_head()));
    release_probe_row(&mut serving, freed);
    assert_tier_account(&serving, base);
    assert_row_account(&serving);

    // Hit interior: must demote LRU (`head`), not fold `exact`.
    let (mut serving, base, _model) = tier_serving(5, 4, true);
    let (head, _root, exact) = chain_below_head(&mut serving, 400);
    let leaf_tokens: Vec<u32> = prompt(400).into_iter().chain(6_000..6_160).collect();
    store_chain_entry(&mut serving, &leaf_tokens, Some(exact), 16);
    let entry = serving.cached.iter_mut().find(|e| e.slot == exact).unwrap();
    entry.last_used = entry.seq + 1;
    let freed = force_demotion(&mut serving, &prompt(PAGE));
    assert_eq!(freed, head, "hit interior did not fold; LRU head demoted");
    assert_eq!(serving.overflow_gauge().expect("tier").demotions, 1);
    assert!(serving.cached.iter().any(|e| e.slot == exact));
    release_probe_row(&mut serving, freed);
    assert_tier_account(&serving, base);
}

/// With host rows attached, demoting a never-hit private parent steers it into
/// a free host row so fast device overflow rows remain open for hot reply
/// leaves, returning exact leaves, shared heads, and hit entries.
#[test]
fn unhit_private_hot_parent_demotes_to_host_row_preserving_device_rows() {
    let (mut serving, base, _model) = tiered_serving(4, 2, 4, true);
    let (head, root, exact) = chain_below_head(&mut serving, 400);
    // Keep head hot so `root` (never-hit private branch root with exact child
    // `exact`) is the LRU hot victim.
    {
        let h = serving.cached.iter_mut().find(|e| e.slot == head).unwrap();
        h.last_used = 1_000;
    }
    let freed = force_demotion(&mut serving, &prompt(PAGE));
    assert_eq!(freed, root);
    let root_slot = slot_at_span(&serving, 2 * PAGE);
    let tier = serving.overflow.as_ref().expect("tier");
    assert!(
        tier.is_host(root_slot),
        "never-hit private parent went to host row ({root_slot}), preserving device rows"
    );
    release_probe_row(&mut serving, freed);

    // Reply leaf lands in the preserved first device row (`base + 1`).
    let reply_slot = publish_leaf_on(&mut serving, &prompt(400), &[9_000; 32]);
    assert_eq!(reply_slot, base + 1);
    assert!(!serving.overflow.as_ref().unwrap().is_host(reply_slot));
    assert_eq!(slot_at_span(&serving, 400), exact);
    assert_tier_account(&serving, base);
    assert_row_account(&serving);
}

/// When the overflow tier is full, `demote_for_room` folds a demoted non-root
/// Full overflow tier eviction/fold ordering (`demote_for_room_in`):
/// 1. A never-hit private non-root interior folds before retiring a live reply leaf.
/// 2. A previously-hit non-root interior survives ahead of a dead reply leaf
///    (protecting matched `--replicate` replay and forks when overflow is full).
/// 3. Without a reply leaf victim, a previously-hit non-root interior folds before
///    evicting an exact leaf, and a private branch root folds to break an all-parent wedge.
#[test]
fn full_overflow_tier_folds_demoted_interior_and_private_branch_root_before_evicting_leaves() {
    // 1. Never-hit demoted non-root interior folds before retiring a live reply leaf.
    let (mut serving, base, model) = tier_serving(5, 3, true);
    let (head, root, exact) = chain_below_head(&mut serving, 400);
    let leaf_tokens: Vec<u32> = prompt(400).into_iter().chain(6_000..6_160).collect();
    let (leaf, _) = store_chain_entry(&mut serving, &leaf_tokens, Some(exact), 16);
    {
        // Keep `exact` unhit (`last_used == seq`) and oldest; temporarily disable
        // `reply_continue` while moving `exact` into overflow so hot-ring folding
        // does not merge it early.
        let e = serving.cached.iter_mut().find(|e| e.slot == exact).unwrap();
        e.last_used = e.seq;
        let h = serving.cached.iter_mut().find(|e| e.slot == head).unwrap();
        h.last_used = 10_000;
        let r = serving.cached.iter_mut().find(|e| e.slot == root).unwrap();
        r.last_used = 20_000;
        let l = serving.cached.iter_mut().find(|e| e.slot == leaf).unwrap();
        l.last_used = 30_000;
    }
    let reply = publish_leaf_on(&mut serving, &leaf_tokens, &[7_777; 32]);
    model.fill_pool_row(head, SALT);
    let head_pattern = model.pool_row(head);
    serving.reply_continue = false;
    let f1 = force_demotion(&mut serving, &prompt(PAGE));
    assert_eq!(f1, exact);
    release_probe_row(&mut serving, f1);
    serving.reply_continue = true;
    let b2: Vec<u32> = (8_000_000..8_000_000 + PAGE as u32).collect();
    let (b2_slot, _) = store_chain_entry(&mut serving, &b2, None, 16);
    serving
        .cached
        .iter_mut()
        .find(|e| e.slot == b2_slot)
        .unwrap()
        .last_used = 40_000;
    let f2 = force_demotion(&mut serving, &prompt(PAGE));
    assert_eq!(f2, head);
    release_probe_row(&mut serving, f2);
    let b3: Vec<u32> = (9_000_000..9_000_000 + PAGE as u32).collect();
    let (b3_slot, _) = store_chain_entry(&mut serving, &b3, None, 16);
    serving
        .cached
        .iter_mut()
        .find(|e| e.slot == b3_slot)
        .unwrap()
        .last_used = 50_000;
    // Overflow tier now full: [reply, exact (unhit non-root interior), head].
    let pages_before: u64 = serving.cached.iter().map(|e| e.pages(PAGE)).sum();
    let f3 = force_demotion(&mut serving, &prompt(PAGE));
    assert_eq!(f3, root);
    release_probe_row(&mut serving, f3);
    assert!(
        serving
            .cached
            .iter()
            .any(|e| e.slot == reply && e.is_reply()),
        "live reply leaf survived because unhit demoted non-root interior folded"
    );
    assert!(
        serving.cached.iter().all(|e| e.key.span() != 400),
        "unhit demoted non-root interior merged into leaf"
    );
    assert_eq!(
        serving.cached.iter().map(|e| e.pages(PAGE)).sum::<u64>(),
        pages_before,
        "zero pages dropped"
    );
    assert_eq!(serving.overflow_gauge().expect("tier").evicted_exact, 0);
    let head_ovf = serving
        .cached
        .iter()
        .find(|e| e.key.prefix.tokens.as_slice() == prompt(PAGE).as_slice())
        .expect("head resident")
        .slot;
    assert_eq!(model.tier_row(head_ovf, base), head_pattern);
    assert_tier_account(&serving, base);
    assert_row_account(&serving);

    // 2. Previously-hit demoted non-root interior survives ahead of a dead reply
    //    leaf, and then folds once no reply leaf remains (before evicting an exact leaf).
    let (mut serving, base, _model) = tier_serving(5, 3, true);
    let (head, root, exact) = chain_below_head(&mut serving, 400);
    let leaf_tokens: Vec<u32> = prompt(400).into_iter().chain(6_000..6_160).collect();
    let (leaf, _) = store_chain_entry(&mut serving, &leaf_tokens, Some(exact), 16);
    {
        let e = serving.cached.iter_mut().find(|e| e.slot == exact).unwrap();
        e.last_used = e.seq + 1; // previously hit!
        let h = serving.cached.iter_mut().find(|e| e.slot == head).unwrap();
        h.last_used = 10_000;
        let r = serving.cached.iter_mut().find(|e| e.slot == root).unwrap();
        r.last_used = 20_000;
        let l = serving.cached.iter_mut().find(|e| e.slot == leaf).unwrap();
        l.last_used = 30_000;
    }
    let reply = publish_leaf_on(&mut serving, &leaf_tokens, &[7_777; 32]);
    let f1 = force_demotion(&mut serving, &prompt(PAGE));
    assert_eq!(f1, exact);
    release_probe_row(&mut serving, f1);
    let b2: Vec<u32> = (8_000_000..8_000_000 + PAGE as u32).collect();
    let (b2_slot, _) = store_chain_entry(&mut serving, &b2, None, 16);
    serving
        .cached
        .iter_mut()
        .find(|e| e.slot == b2_slot)
        .unwrap()
        .last_used = 40_000;
    let f2 = force_demotion(&mut serving, &prompt(PAGE));
    assert_eq!(f2, head);
    release_probe_row(&mut serving, f2);
    let b3: Vec<u32> = (9_000_000..9_000_000 + PAGE as u32).collect();
    let (b3_slot, _) = store_chain_entry(&mut serving, &b3, None, 16);
    serving
        .cached
        .iter_mut()
        .find(|e| e.slot == b3_slot)
        .unwrap()
        .last_used = 50_000;
    // Overflow tier full: [reply, exact (HIT non-root interior), head].
    // Demoting `root` must retire `reply` and keep the hit `exact` interior!
    let f3 = force_demotion(&mut serving, &prompt(PAGE));
    assert_eq!(f3, root);
    release_probe_row(&mut serving, f3);
    assert!(
        serving.cached.iter().all(|e| !e.is_reply()),
        "dead reply leaf retired before folding a previously-hit exact interior"
    );
    assert!(
        serving
            .cached
            .iter()
            .any(|e| e.slot == reply && !e.is_reply()),
        "demoted root reused the retired reply leaf's overflow slot"
    );
    assert!(
        serving.cached.iter().any(|e| e.key.span() == 400),
        "previously-hit non-root interior survived ahead of reply leaf"
    );
    // Overflow now holds [root, exact (HIT non-root interior), head] — zero reply leaves.
    // Next demotion folds hit `exact` before evicting any exact leaf or wedging.
    let b4: Vec<u32> = (10_000_000..10_000_000 + PAGE as u32).collect();
    let (b4_slot, _) = store_chain_entry(&mut serving, &b4, None, 16);
    serving
        .cached
        .iter_mut()
        .find(|e| e.slot == b4_slot)
        .unwrap()
        .last_used = 60_000;
    let f4 = force_demotion(&mut serving, &prompt(PAGE));
    assert_eq!(f4, leaf);
    release_probe_row(&mut serving, f4);
    assert!(
        serving.cached.iter().all(|e| e.key.span() != 400),
        "hit non-root interior folded once no reply leaf remained"
    );
    assert_eq!(serving.overflow_gauge().expect("tier").evicted_exact, 0);
    assert_tier_account(&serving, base);
    assert_row_account(&serving);

    // 3. Full overflow tier of ONLY parents (`head` + private branch root `root`):
    //    folding `root` breaks the wedge so demotion succeeds with zero leaf loss.
    let (mut serving, base, _model) = tier_serving(4, 2, true);
    let (_head, _root, exact) = chain_below_head(&mut serving, 400);
    let d1 = force_demotion(&mut serving, &prompt(PAGE));
    let d2 = force_demotion(&mut serving, &prompt(PAGE));
    release_probe_row(&mut serving, d1);
    release_probe_row(&mut serving, d2);
    // Refill hot ring with two fresh heads; tier holds only [head, root].
    let other1: Vec<u32> = (4_000_000..4_000_000 + PAGE as u32).collect();
    let other2: Vec<u32> = (5_000_000..5_000_000 + PAGE as u32).collect();
    store_chain_entry(&mut serving, &other1, None, 16);
    store_chain_entry(&mut serving, &other2, None, 16);
    let d3 = force_demotion(&mut serving, &prompt(PAGE));
    assert_eq!(
        d3, exact,
        "branch root folded in full overflow, breaking wedge"
    );
    assert!(serving.cached.iter().all(|e| e.key.span() != 2 * PAGE));
    assert!(serving.cached.iter().any(|e| e.key.span() == 400));
    assert_eq!(serving.overflow_gauge().expect("tier").evicted_exact, 0);
    release_probe_row(&mut serving, d3);
    assert_tier_account(&serving, base);
    assert_row_account(&serving);
}

/// `overflow_reply_row` folds a never-hit private non-root interior in a full
/// tier with zero hit displacement (`reply_row_displacements == 0`,
/// `evicted_exact == 0`), while never touching a hit interior, branch root, or
/// its own prospective parent.
#[test]
fn overflow_reply_row_folds_unhit_private_nonroot_interior_without_hit_displacement() {
    let (mut serving, base, _model) = tier_serving(5, 3, true);
    let (head, root, exact) = chain_below_head(&mut serving, 400);
    let leaf_tokens: Vec<u32> = prompt(400).into_iter().chain(6_000..6_160).collect();
    let (leaf, _) = store_chain_entry(&mut serving, &leaf_tokens, Some(exact), 16);
    // Temporarily disable reply_continue so `exact` demotes into overflow unhit.
    serving.reply_continue = false;
    let d1 = force_demotion(&mut serving, &prompt(PAGE));
    let d2 = force_demotion(&mut serving, &prompt(PAGE));
    let d3 = force_demotion(&mut serving, &prompt(PAGE));
    for d in [d1, d2, d3] {
        release_probe_row(&mut serving, d);
    }
    serving.reply_continue = true;
    let exact_ovf = slot_at_span(&serving, 400);
    assert!(serving.overflow_virtual(exact_ovf));
    assert_eq!(
        (d1, d2, d3),
        (head, root, exact),
        "head, root, and unhit non-root exact all occupy the 3-row tier"
    );

    // Must not take its own prospective parent.
    assert_eq!(serving.reply_row(Some(exact_ovf)), None);
    // For the child `leaf`, folds unhit non-root interior `exact_ovf`.
    assert_eq!(serving.reply_row(Some(leaf)), Some(exact_ovf));
    assert!(serving.cached.iter().all(|e| e.key.span() != 400));
    assert_eq!(serving.reply_row_displacements, 0);
    assert_eq!(serving.overflow_gauge().expect("tier").evicted_exact, 0);
    // Only head + root remain in overflow: fill the freed slot with a pinned
    // head and confirm branch root is still never displaced by a reply.
    assert_eq!(
        parent_of(&serving, leaf_tokens.len()),
        Some(slot_at_span(&serving, 2 * PAGE))
    );
    assert_tier_account(&serving, base);
}

/// An ABI-6 hot ring whose every unpinned row is a private branch root whose
/// exact child resides outside `[slot_lo, slot_hi]` (in a full overflow tier)
/// folds the LRU private branch root instead of returning `None` (503).
#[test]
fn abi6_full_hot_ring_of_private_branch_roots_folds_instead_of_refusing() {
    let (mut serving, base, _model) = tier_serving(5, 2, true);
    let (head, root, exact) = chain_below_head(&mut serving, 400);
    // Move `exact` onto virtual slot `base + 1`, freeing its hot row for a
    // second branch root whose exact child moves onto `base + 2`.
    serving
        .cached
        .iter_mut()
        .find(|e| e.slot == exact)
        .unwrap()
        .slot = base + 1;
    let root2_tokens: Vec<u32> = prompt(PAGE).into_iter().chain(7_000..7_160).collect();
    let (root2, _) = store_chain_entry(&mut serving, &root2_tokens, Some(head), 16);
    let exact2_tokens: Vec<u32> = root2_tokens.iter().copied().chain(8_000..8_160).collect();
    let (tmp, _) = store_chain_entry(&mut serving, &exact2_tokens, Some(root2), 16);
    serving
        .cached
        .iter_mut()
        .find(|e| e.slot == tmp)
        .unwrap()
        .slot = base + 2;
    // Shrink the visible hot window to exactly the three occupied rows
    // `[head, root, root2]` and pin `head`. Zero free rows, zero reply leaves,
    // zero non-root interiors, zero childless hot leaves.
    serving.slot_hi = head.max(root).max(root2);
    serving
        .cached
        .iter_mut()
        .find(|e| e.slot == head)
        .unwrap()
        .in_use = true;
    // Hot ring [1..=3] now holds ONLY: head (pinned), root (parent of base+1),
    // root2 (parent of base+2). Zero free rows, zero reply leaves, zero
    // non-root interiors, zero childless hot leaves.
    let mut next_slot = serving.slot_lo;
    let mut released = Vec::new();
    let mut victims = Vec::new();
    let got = crate::serve::pages::allocate_snapshot_slot_where_releasing(
        serving.slot_lo,
        serving.slot_hi,
        &mut next_slot,
        &mut serving.cached,
        &mut serving.reserved_snapshots,
        |_| true,
        &mut released,
        &mut victims,
    );
    assert_eq!(
        got,
        Some(root),
        "LRU private branch root folded instead of 503"
    );
    assert_eq!(released.len(), 1);
    assert!(victims.is_empty());
    assert_eq!(parent_of(&serving, 400), Some(head));
    serving.reserved_snapshots.remove(&root);
    serving.release_prefix(head);
    serving.clear_released_entries(released);
    assert_tier_account(&serving, base);
}

/// Unproven/backed-off speculative reply rows steer into pinned host overflow
/// rows so GPU device overflow rows remain free for hot exact prompt-boundary
/// checkpoints; falls back to device rows if host rows are full, returns to
/// device rows once recurring reply hits prove hot, and stays strictly lowest-
/// index under `deterministic = true`.
#[test]
fn unproven_reply_rows_steer_to_host_preserving_device_rows_for_exact_demotions() {
    let (mut serving, base, _model) = tiered_serving(4, 2, 2, true);
    let (_head, root, _exact) = chain_below_head(&mut serving, 400);
    // Keep head & root hit so an exact demotion prefers a device row.
    {
        for entry in serving.cached.iter_mut() {
            entry.last_used = entry.seq + 100;
        }
    }

    // 1st reply store uses the single initial device-row credit -> `base + 1`.
    let r1 = publish_leaf_on(&mut serving, &prompt(400), &[10_001; 32]);
    serving.reply_continue_gate.record_store();
    assert_eq!(r1, base + 1);
    assert!(!serving.overflow.as_ref().unwrap().is_host(r1));
    assert!(serving.reply_continue_gate.prefers_host_overflow());

    // 2nd reply store (credit depleted) steers to host row `base + 3`, leaving
    // device row `base + 2` free for hot exact demotions!
    let r2 = publish_leaf_on(&mut serving, &prompt(PAGE), &[10_002; 32]);
    serving.reply_continue_gate.record_store();
    assert_eq!(r2, base + 3);
    assert!(
        serving.overflow.as_ref().unwrap().is_host(r2),
        "unproven reply row must steer to pinned host overflow"
    );

    // Exact demotion of a hit checkpoint claims the preserved GPU device row
    // `base + 2` (0 host demotions).
    {
        for entry in serving.cached.iter_mut() {
            entry.last_used = if entry.slot == root {
                entry.seq + 1
            } else {
                10_000
            };
        }
    }
    let freed = force_demotion(&mut serving, &prompt(PAGE));
    assert_eq!(freed, root);
    let root_slot = slot_at_span(&serving, 2 * PAGE);
    assert_eq!(
        root_slot,
        base + 2,
        "demoted hit exact checkpoint must land in the preserved GPU device row"
    );
    assert!(!serving.overflow.as_ref().unwrap().is_host(root_slot));
    let gauge = serving.overflow_gauge().expect("gauge");
    assert_eq!(gauge.host_demotions, 0);
    release_probe_row(&mut serving, freed);
    assert_tier_account(&serving, base);
    assert_row_account(&serving);

    // On a fresh tier with 2 device rows and 2 host rows, verify in-flight
    // sub-burst pending-credit accounting, host-full fallback to device rows,
    // hot-hit promotion back to device rows, and deterministic bypass.
    let (mut s2, b2, _m2) = tiered_serving(4, 2, 2, true);
    // Fresh gate has `device_credit == 1`: lane 0 (`pending == 0`) gets device
    // row `b2 + 1`, while lane 1 (`pending == 1`) in the same unflushed burst
    // steers directly to host row `b2 + 3` before `record_store()` runs.
    assert_eq!(s2.overflow_reply_row_with_pending(None, 0), Some(b2 + 1));
    assert_eq!(s2.overflow_reply_row_with_pending(None, 1), Some(b2 + 3));
    s2.reply_continue_gate.record_store();
    assert!(s2.reply_continue_gate.prefers_host_overflow());
    // Free host row preferred when unproven:
    assert_eq!(s2.overflow_reply_row(None), Some(b2 + 3));
    // When all host rows are occupied/reserved, fall back to free device row:
    s2.reserved_snapshots.insert(b2 + 3);
    s2.reserved_snapshots.insert(b2 + 4);
    assert_eq!(
        s2.overflow_reply_row(None),
        Some(b2 + 1),
        "host-full reply allocation must fall back to free device row"
    );
    s2.reserved_snapshots.remove(&(b2 + 3));
    s2.reserved_snapshots.remove(&(b2 + 4));

    // Recurring reply hits restore device-row placement.
    s2.reply_continue_gate.note_hit();
    s2.reply_continue_gate.note_hit();
    assert!(!s2.reply_continue_gate.prefers_host_overflow());
    assert_eq!(
        s2.overflow_reply_row(None),
        Some(b2 + 1),
        "hot reply workload resumes taking free device overflow rows"
    );

    // Deterministic mode bypasses host steering even when credit is 0.
    while !s2.reply_continue_gate.prefers_host_overflow() {
        s2.reply_continue_gate.record_store();
    }
    assert_eq!(s2.overflow_reply_row(None), Some(b2 + 3));
    s2.deterministic = true;
    assert_eq!(
        s2.overflow_reply_row(None),
        Some(b2 + 1),
        "deterministic mode must always pick lowest free overflow row"
    );
}

#[test]
fn overflow_churn_scan_resistance_evicts_unhit_cold_before_reply_and_hit_and_steers_cold_roots_to_host(
) {
    // 1. 4-tier overflow victim precedence when `saw_reply == true`:
    //    private unhit exact -> reply -> private hit exact -> shared/forked exact,
    //    verified on BOTH the fast reverse pass (`need_rescan == false`) and the
    //    out-of-order parent fallback (`need_rescan == true`).
    let build_tier = |out_of_order_parent: bool,
                      include_unhit_private: bool,
                      include_reply: bool,
                      include_private_hit: bool| {
        let mut s = reply_continue_serving();
        s.slot_lo = 1;
        s.slot_hi = 3; // hot 1..=2 + transfer 3
        s.next_slot = 1;
        s.reserved_snapshots.clear();
        let base = install_overflow(&mut s, 5, 0);
        let (_s0, _) = store_chain_entry(&mut s, &prompt(PAGE), None, 16);
        let key = s.cached.front().unwrap().key.clone();
        s.cached.clear();
        let mk = |slot: i64,
                  parent: Option<i64>,
                  reply: bool,
                  seq: u64,
                  last_used: u64,
                  shared_or_forked: bool| CachedPrefix {
            key: key.clone(),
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
                shared_or_forked,
                reused: last_used > seq,
            }),
        };
        // Hot ring (full): slot 1 shared head (older last_used=10), slot 2 private leaf (newer last_used=50).
        // Hot-ring demotion MUST protect slot 1 (`shared_or_forked`) and demote slot 2.
        s.cached.push_back(mk(1, None, false, 1, 10, true));
        s.cached.push_back(mk(2, None, false, 2, 50, false));
        // Overflow rows `base+1..=base+5`:
        // - base+1: shared/forked anchor (oldest last_used=5, hit)
        // - base+2: pinned parent (protected by child base+3)
        // - base+3: child of base+2 (when `out_of_order_parent`, inserted BEFORE base+2 to force `need_rescan`)
        // - base+4: reply leaf (last_used=20) or private hit exact
        // - base+5: newest private unhit cold arrival (last_used=90) or private hit exact
        s.cached.push_back(mk(base + 1, None, false, 3, 5, true));
        if out_of_order_parent {
            // Child before parent triggers `need_rescan = true` in the reverse pass.
            let c_reply = include_reply;
            s.cached
                .push_back(mk(base + 3, Some(base + 2), c_reply, 4, 20, false));
            s.cached.push_back(mk(base + 2, None, false, 5, 1, true));
        } else {
            s.cached.push_back(mk(base + 2, None, false, 5, 1, true));
            let c_reply = include_reply;
            s.cached
                .push_back(mk(base + 3, Some(base + 2), c_reply, 4, 20, false));
        }
        if include_private_hit {
            s.cached.push_back(mk(base + 4, None, false, 6, 15, false));
        } else {
            // Pinned reply so `saw_reply` stays true while private hit is absent.
            let mut pinned = mk(base + 4, None, true, 6, 15, false);
            pinned.in_use = true;
            s.cached.push_back(pinned);
        }
        if include_unhit_private {
            s.cached.push_back(mk(base + 5, None, false, 90, 90, false));
        } else {
            // Unhit but shared/forked anchor: must NOT be treated as a disposable cold leaf.
            s.cached.push_back(mk(base + 5, None, false, 90, 90, true));
        }
        (s, base)
    };

    for out_of_order in [false, true] {
        // Tier 0: newest private unhit exact (`base+5`, lu=90) evicts BEFORE older
        // reply (`base+3`, lu=20), older private hit (`base+4`, lu=15), and shared (`base+1`, lu=5).
        let (mut s, base) = build_tier(out_of_order, true, true, true);
        s.demote_for_room();
        assert!(
            s.cached
                .iter()
                .any(|e| e.slot == 1 && e.is_shared_or_forked()),
            "hot-ring demotion must keep shared head in hot VRAM (out_of_order={out_of_order})"
        );
        assert!(
            s.cached.iter().any(|e| e.slot == base + 5 && e.seq == 2),
            "newest private unhit cold leaf must be evicted first (out_of_order={out_of_order})"
        );
        assert!(s.cached.iter().any(|e| e.slot == base + 3 && e.is_reply()));
        assert!(s.cached.iter().any(|e| e.slot == base + 4 && e.was_hit()));
        assert!(s
            .cached
            .iter()
            .any(|e| e.slot == base + 1 && e.is_shared_or_forked()));

        // Tier 1: with no private unhit leaf (`base+5` is shared_or_forked), reply (`base+3`, lu=20)
        // evicts BEFORE older private hit (`base+4`, lu=15) and shared (`base+1`, lu=5).
        let (mut s, base) = build_tier(out_of_order, false, true, true);
        s.demote_for_room();
        assert!(
            s.cached.iter().any(|e| e.slot == base + 3 && e.seq == 2),
            "reply leaf must evict before private hit and shared anchors (out_of_order={out_of_order})"
        );
        assert!(s.cached.iter().any(|e| e.slot == base + 4 && e.was_hit()));
        assert!(s
            .cached
            .iter()
            .any(|e| e.slot == base + 1 && e.is_shared_or_forked()));

        // Tier 2: with no private unhit and no unpinned reply, private hit (`base+4`, lu=15)
        // evicts BEFORE older shared/forked anchor (`base+1`, lu=5).
        let (mut s, base) = build_tier(out_of_order, false, false, true);
        // Mark base+3 as pinned reply so saw_reply=true and only base+4/base+1/base+5 are unpinned.
        if let Some(r) = s.cached.iter_mut().find(|e| e.slot == base + 3) {
            r.link.as_mut().unwrap().reply = true;
            r.in_use = true;
        }
        s.demote_for_room();
        assert!(
            s.cached.iter().any(|e| e.slot == base + 4 && e.seq == 2),
            "private hit exact must evict before older shared/forked anchor (out_of_order={out_of_order})"
        );
        assert!(s
            .cached
            .iter()
            .any(|e| e.slot == base + 1 && e.is_shared_or_forked()));

        // Tier 0 vs reused multi-turn continuation (`was_hit == false, reused == true`):
        // a brand-new Turn-K leaf of a reused warm session (`base+5` with `reused=true`)
        // must NOT be treated as a disposable cold leaf; reply (`base+3`) evicts first.
        let (mut s, base) = build_tier(out_of_order, true, true, true);
        if let Some(cont) = s.cached.iter_mut().find(|e| e.slot == base + 5) {
            cont.link.as_mut().unwrap().reused = true;
        }
        s.demote_for_room();
        assert!(
            s.cached.iter().any(|e| e.slot == base + 3 && e.seq == 2),
            "reply leaf must evict before a reused multi-turn continuation (out_of_order={out_of_order})"
        );
        assert!(
            s.cached.iter().any(|e| e.slot == base + 5 && e.is_reused()),
            "reused multi-turn continuation must survive reply-tier eviction (out_of_order={out_of_order})"
        );
    }

    // 2. Unproven one-shot cold root steering: hot demotion steers a never-hit,
    //    unshared, childless root directly to pinned host overflow so fast GPU
    //    device overflow rows remain free for returning warm checkpoints.
    let (mut s, base, _model) = tiered_serving(4, 2, 2, true);
    let cold_root = store_chain_entry(&mut s, &prompt(2 * PAGE), None, 16).0;
    let warm_a = store_chain_entry(&mut s, &prompt(3 * PAGE), None, 16).0;
    let warm_b = store_chain_entry(&mut s, &prompt(4 * PAGE), None, 16).0;
    // Mark warm_a/warm_b as recently hit so `cold_root` is the LRU hot victim.
    for entry in s.cached.iter_mut() {
        if entry.slot == warm_a || entry.slot == warm_b {
            entry.last_used = entry.seq + 100;
        }
    }
    let freed = force_demotion(&mut s, &prompt(PAGE));
    assert_eq!(freed, cold_root);
    let demoted_cold_slot = slot_at_span(&s, 2 * PAGE);
    assert!(
        s.overflow.as_ref().unwrap().is_host(demoted_cold_slot),
        "unproven one-shot cold root must steer to host overflow (got slot {demoted_cold_slot}, base={base})"
    );
    // Next demotion (a hit warm checkpoint) takes the preserved fast GPU device overflow row!
    for entry in s.cached.iter_mut() {
        if entry.slot == warm_a {
            entry.last_used = entry.seq + 1;
        } else if entry.slot != demoted_cold_slot {
            entry.last_used = 10_000;
        }
    }
    let freed_warm = force_demotion(&mut s, &prompt(PAGE));
    assert_eq!(freed_warm, warm_a);
    let demoted_warm_slot = slot_at_span(&s, 3 * PAGE);
    assert!(
        !s.overflow.as_ref().unwrap().is_host(demoted_warm_slot),
        "returning hit warm checkpoint must land in preserved GPU device overflow row"
    );
    release_probe_row(&mut s, freed);
    release_probe_row(&mut s, freed_warm);
    assert_tier_account(&s, base);
    assert_row_account(&s);
}

#[test]
#[ignore = "off-card CPU overflow churn survival microbenchmark"]
fn bench_overflow_churn_survival() {
    // Post-#2184 host-backed GPU overflow geometry (`16` GPU device overflow rows)
    // paired with `48` host overflow rows and `16` hot GPU rows (`80` total rows).
    // Seed 32 warm multi-turn sessions (marked hit/reused) + 4 reply leaves, then
    // stream 160 unique one-shot cold-churn Turn-0 roots (`2x` total capacity).
    let (mut s, base, _model) = tiered_serving(16, 16, 48, true);
    let mut warm_tags: Vec<u32> = Vec::new();
    let mut warm_prompts: Vec<Vec<u32>> = Vec::new();
    for i in 0..32usize {
        let tag = 10_000 + i as u32;
        let mut ids = prompt(PAGE + i);
        ids[0] = tag;
        s.demote_for_room();
        let (slot, _) = store_chain_entry(&mut s, &ids, None, 16);
        if let Some(entry) = s.cached.iter_mut().find(|e| e.slot == slot) {
            entry.last_used = entry.seq + 50;
            if let Some(link) = entry.link.as_mut() {
                link.reused = true;
            }
        }
        warm_tags.push(tag);
        warm_prompts.push(ids);
    }
    // Seed 4 reply leaves so `saw_reply == true` (standard `--reply-continue` boot).
    // Use 40-token replies so reply spans (168..=171) stay disjoint from `warm_prompts` (128..=159).
    for (i, warm_prompt) in warm_prompts.iter().enumerate().take(4) {
        let _ = publish_leaf_on(&mut s, warm_prompt, &[900 + i as u32; 40]);
    }
    // Stream 160 unique one-shot cold-churn Turn-0 roots (`was_hit == false, reused == false`).
    for c in 0..160usize {
        let mut ids = prompt(PAGE);
        ids[0] = 50_000 + c as u32;
        s.demote_for_room();
        let _ = store_chain_entry(&mut s, &ids, None, 16);
    }
    let tier = s.overflow.as_ref().unwrap();
    let warm_retained = warm_tags
        .iter()
        .filter(|&&tag| {
            s.cached
                .iter()
                .any(|e| e.key.prefix.tokens.first() == Some(&tag) && !e.is_reply())
        })
        .count();
    let mut dev_ovf_warm = 0usize;
    let mut dev_ovf_cold = 0usize;
    let mut host_ovf_cold = 0usize;
    for e in &s.cached {
        if tier.is_virtual(e.slot) && !e.is_reply() {
            let is_warm = e
                .key
                .prefix
                .tokens
                .first()
                .is_some_and(|t| warm_tags.contains(t));
            if tier.is_host(e.slot) {
                if !is_warm {
                    host_ovf_cold += 1;
                }
            } else if is_warm {
                dev_ovf_warm += 1;
            } else {
                dev_ovf_cold += 1;
            }
        }
    }
    println!(
        "EMBER_BENCH_OVERFLOW_CHURN warm_retained={warm_retained}/32 \
         dev_ovf_warm={dev_ovf_warm} dev_ovf_cold={dev_ovf_cold} host_ovf_cold={host_ovf_cold} \
         evicted_exact={}",
        tier.evicted_exact
    );
    assert_eq!(
        warm_retained, 32,
        "all 32 warm sessions must survive 160-root cold churn"
    );
    assert_eq!(
        dev_ovf_cold, 0,
        "cold one-shot roots must steer away from fast GPU device overflow"
    );
    assert_tier_account(&s, base);
    assert_row_account(&s);
}

#[test]
fn overflow_victim_selection_protects_reused_and_shared_in_reply_and_no_reply_modes() {
    for out_of_order in [false, true] {
        // 1. `reply_row` (`!allow_hit_exact`): refuses to displace reused or
        //    shared/forked exact leaves even when `was_hit() == false`, in both
        //    fast reverse scan and out-of-order `find_overflow_victim` rescan.
        let (mut s, base, _model) = tier_serving(2, 3, true);
        let (_seed, _) = store_chain_entry(&mut s, &prompt(PAGE), None, 16);
        let base_key = s.cached.front().unwrap().key.clone();
        s.cached.clear();
        let mk = |slot: i64,
                  parent: Option<i64>,
                  seq: u64,
                  last_used: u64,
                  reused: bool,
                  shared_or_forked: bool| CachedPrefix {
            key: base_key.clone(),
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
            last_used,
            last_active_ms: 0,
            arm: crate::prefix_cache::StateArm::Speculative,
            chain: None,
            link: Some(ChainLink {
                parent,
                reply: false,
                stored_alloc: seq,
                stored_turns: 1,
                had_child: false,
                shared_or_forked,
                reused,
            }),
        };
        let parent_entry = mk(base + 1, None, 1, 1, false, true);
        let child_reused = mk(base + 2, Some(base + 1), 2, 2, true, false);
        let shared_leaf = mk(base + 3, None, 3, 3, false, true);
        if out_of_order {
            s.cached.push_back(child_reused);
            s.cached.push_back(parent_entry);
            s.cached.push_back(shared_leaf);
        } else {
            s.cached.push_back(parent_entry);
            s.cached.push_back(child_reused);
            s.cached.push_back(shared_leaf);
        }
        assert_eq!(
            s.reply_row(None),
            None,
            "reply_row must not evict reused or shared/forked exact leaves (out_of_order={out_of_order})"
        );

        // A late parent bit only requires a rescan if the parent was the
        // provisional winner. Test both policies against both occupancy paths.
        use crate::serve::snapshot_overflow::OVERFLOW_VICTIM_RESCANS;
        for synced in [false, true] {
            for virtual_dest in [false, true] {
                for shared_parent in [false, true] {
                    let (mut ring, top, _) = tiered_serving(2, 2, 1, true);
                    let parent = mk(top + 1, None, 1, 1, false, shared_parent);
                    let child = mk(top + 2, Some(top + 1), 2, 10, true, false);
                    if out_of_order {
                        ring.cached.push_back(child);
                        ring.cached.push_back(parent);
                    } else {
                        ring.cached.push_back(parent);
                        ring.cached.push_back(child);
                    }
                    ring.cached.push_back(mk(top + 3, None, 3, 3, false, false));
                    if synced {
                        assert_eq!(
                            ring.demote_for_room_in(ring.slot_lo, ring.slot_hi, |_| false),
                            None
                        );
                    }
                    assert_eq!(ring.overflow_sync_is_occupancy_synced(), synced);
                    OVERFLOW_VICTIM_RESCANS.with(|n| n.set(0));
                    let freed = if virtual_dest {
                        ring.mtp_catalog =
                            Some(crate::serve::sim4::SimWideSpec::rehearsal().catalogue);
                        ring.alloc_virtual_snapshot_slot()
                    } else {
                        ring.overflow_reply_row(None)
                    };
                    assert_eq!(freed, Some(top + 3));
                    assert!(ring.cached.iter().any(|e| e.slot == top + 1));
                    OVERFLOW_VICTIM_RESCANS.with(|n| {
                        assert_eq!(n.get(), usize::from(out_of_order && !shared_parent));
                    });
                }
            }
        }

        // 2. `demote_for_room` with ZERO reply leaves (`saw_reply == false`):
        //    private leaves still compete in strict LRU order, while an older
        //    `is_shared_or_forked()` leaf MUST be protected behind any newer
        //    private leaf in both fast reverse scan and out-of-order rescan.
        let (mut s2, base2, _model2) = tier_serving(2, 4, false);
        let hot_keep = mk(1, None, 1, 1, false, true);
        let hot_demote = mk(2, None, 2, 2, false, false);
        let ovf_parent = mk(base2 + 1, None, 3, 3, false, true);
        let ovf_child_shared = mk(base2 + 2, Some(base2 + 1), 4, 4, false, true);
        let ovf_shared_old = mk(base2 + 3, None, 5, 5, false, true);
        let ovf_private_new = mk(base2 + 4, None, 90, 90, false, false);
        s2.cached.push_back(hot_keep);
        s2.cached.push_back(hot_demote);
        if out_of_order {
            s2.cached.push_back(ovf_child_shared);
            s2.cached.push_back(ovf_parent);
            s2.cached.push_back(ovf_shared_old);
            s2.cached.push_back(ovf_private_new);
        } else {
            s2.cached.push_back(ovf_parent);
            s2.cached.push_back(ovf_child_shared);
            s2.cached.push_back(ovf_shared_old);
            s2.cached.push_back(ovf_private_new);
        }
        OVERFLOW_VICTIM_RESCANS.with(|n| n.set(0));
        s2.demote_for_room();
        OVERFLOW_VICTIM_RESCANS.with(|n| assert_eq!(n.get(), 0));
        assert!(
            !s2.cached.iter().any(|e| e.seq == 90),
            "no-reply demote_for_room must evict newer private leaf before older shared/forked leaves (out_of_order={out_of_order})"
        );
        assert!(s2
            .cached
            .iter()
            .any(|e| e.seq == 4 && e.is_shared_or_forked()));
        assert!(s2
            .cached
            .iter()
            .any(|e| e.seq == 5 && e.is_shared_or_forked()));
    }
}

#[test]
fn synced_hot_room_probe_skips_wide_ring_allocation_and_honors_reservations_and_aliases() {
    // More than 256 rows forces the scanning oracle's bitmap onto the heap.
    let (mut s, _, model) = tiered_serving(259, 8, 0, false);
    let (held, _) = store_chain_entry(&mut s, &prompt(PAGE), None, 16);
    model.fill_pool_row(held, SALT);
    let (lo, hi) = (s.slot_lo, s.slot_hi);
    assert_eq!(s.demote_for_room_in(lo, hi, |_| false), None);
    assert!(s.overflow_sync_is_occupancy_synced());

    // Leave just one dedicated slot free, past a reserved and an aliased row.
    let mut holes = (lo..=hi).filter(|&row| row != held);
    let alias = holes.next().unwrap();
    let free = holes.next_back().unwrap();
    s.reserved_snapshots.extend(holes);
    s.snapshot_pages
        .resize((hi - s.snapshot_row_lo + 1) as usize, 0..0);
    s.snapshot_pages[(alias - s.snapshot_row_lo) as usize] = 1..2;
    assert_eq!(s.free_ring_row(), Some(free));
    let (cost, ()) = super::alloc_probe::count_allocations(|| s.demote_for_room());
    assert_eq!(cost.allocations, 0);
    assert_eq!(s.overflow_gauge().unwrap().demotions, 0);

    // Reservations are live, not part of the cached structural epoch.
    s.reserved_snapshots.insert(free);
    assert_eq!(s.free_ring_row(), None);
    s.demote_for_room();
    assert_eq!(s.overflow_gauge().unwrap().demotions, 1);
    assert_eq!(s.free_ring_row(), Some(held));
    s.invalidate_overflow_sync_cache();
    s.demote_for_room();
    assert_eq!(s.overflow_gauge().unwrap().demotions, 1);
}

#[test]
fn demote_burst_and_sync_cache_preserve_chain_index_and_match_unsynced_oracle() {
    let build_fixture = || {
        let (mut s, base, model) = tiered_serving(8, 8, 16, true);
        let page = s.page_tokens;
        let mut parent_slot: Option<i64> = None;

        // Fill the hot ring (slot_lo..=slot_hi has 7 hot rows + 1 carved transfer row = 8 -> 7 hot).
        let hot_rows = (s.slot_hi - s.slot_lo + 1) as usize;
        for i in 0..hot_rows {
            let mut ids = if i == 2 {
                prompt(2 * PAGE)
            } else {
                prompt(PAGE + i)
            };
            ids[0] = if i == 2 { 20_001 } else { 20_000 + i as u32 };
            let p = if i == 2 { parent_slot } else { None };
            let (slot, _) = store_chain_entry(&mut s, &ids, p, 16);
            model.fill_pool_row(slot, SALT);
            if i == 1 {
                parent_slot = Some(slot);
            }
            // Mark even entries hit so we exercise both warm (device) and cold (host) steering.
            if i % 2 == 0 {
                if let Some(entry) = s.cached.iter_mut().find(|e| e.slot == slot) {
                    entry.last_used = entry.seq + 50;
                    if let Some(link) = entry.link.as_mut() {
                        link.reused = true;
                    }
                }
            }
        }

        // Prime `resident_chain_index` via an admission lookup.
        s.resident_chain_index.ensure_synced(&s.cached, page);
        assert!(s.resident_chain_index.is_synced_to_ring(&s.cached));

        // Reserve the very first virtual device row and first host row so the synced
        // fast path MUST skip reserved virtual rows without polluting `sync_cache`.
        let dev_first = base + 1;
        let host_first = base + 1 + 8;
        s.reserved_snapshots.insert(dev_first);
        s.reserved_snapshots.insert(host_first);
        (s, base, model, dev_first, host_first)
    };

    let (mut s, base, model, dev_first, host_first) = build_fixture();
    let (mut oracle, _, _, _, _) = build_fixture();

    // Perform 4 consecutive non-evicting demotions on BOTH `s` (synced fast path)
    // and `oracle` (forced unsynced full-tier scan before every call) and assert
    // bit-identical victims, free rows, reply rows, and gauges at every step.
    let mut demoted_rows = Vec::new();
    for step in 0..4 {
        let freed = s
            .demote_for_room_in(s.slot_lo, s.slot_hi, |_| true)
            .expect("free overflow row should allow demotion");
        oracle.invalidate_overflow_sync_cache();
        let oracle_freed = oracle
            .demote_for_room_in(oracle.slot_lo, oracle.slot_hi, |_| true)
            .expect("oracle free overflow row should allow demotion");
        assert_eq!(
            freed, oracle_freed,
            "synced demotion victim must match unsynced oracle at step {step}"
        );
        demoted_rows.push(freed);
        assert!(
            s.resident_chain_index.is_synced_to_ring(&s.cached),
            "demotion step {step} must preserve resident_chain_index sync without rebuild"
        );
        assert!(
            s.overflow_sync_is_occupancy_synced(),
            "demotion step {step} must preserve overflow sync_cache"
        );
        // Neither reserved virtual row may be granted.
        assert!(
            !s.cached
                .iter()
                .any(|e| e.slot == dev_first || e.slot == host_first),
            "reserved virtual rows must remain untouched at step {step}"
        );
        // Synced `free_overflow_row`, `reply_row`, and `overflow_gauge` must match
        // the forced-unsynced oracle bit-for-bit.
        let got_free = s.free_overflow_row();
        oracle.invalidate_overflow_sync_cache();
        assert_eq!(
            got_free,
            oracle.free_overflow_row(),
            "free_overflow_row must match unsynced oracle at step {step}"
        );
        assert_ne!(got_free, Some(dev_first));
        assert_ne!(got_free, Some(host_first));

        let got_reply = s.reply_row(None);
        oracle.invalidate_overflow_sync_cache();
        assert_eq!(
            got_reply,
            oracle.reply_row(None),
            "reply_row must match unsynced oracle at step {step}"
        );

        let gauge = s.overflow_gauge().expect("tier installed");
        oracle.invalidate_overflow_sync_cache();
        let oracle_gauge = oracle.overflow_gauge().expect("oracle tier installed");
        assert_eq!(
            (
                gauge.resident_exact,
                gauge.resident_reply,
                gauge.resident_host
            ),
            (
                oracle_gauge.resident_exact,
                oracle_gauge.resident_reply,
                oracle_gauge.resident_host
            ),
            "overflow_gauge must match unsynced oracle at step {step}"
        );
        let fast_slots: Vec<i64> = s.cached.iter().map(|e| e.slot).collect();
        let oracle_slots: Vec<i64> = oracle.cached.iter().map(|e| e.slot).collect();
        assert_eq!(
            fast_slots, oracle_slots,
            "resident slot table must match unsynced oracle at step {step}"
        );
    }

    // Releasing the reserved virtual slots immediately exposes them to synced
    // `free_overflow_row` and `reply_row` without rebuilding `sync_cache`.
    s.reserved_snapshots.remove(&dev_first);
    s.reserved_snapshots.remove(&host_first);
    oracle.reserved_snapshots.remove(&dev_first);
    oracle.reserved_snapshots.remove(&host_first);
    assert_eq!(s.free_overflow_row(), Some(dev_first));
    oracle.invalidate_overflow_sync_cache();
    assert_eq!(s.free_overflow_row(), oracle.free_overflow_row());
    assert_eq!(s.reply_row(None), Some(dev_first));
    oracle.invalidate_overflow_sync_cache();
    assert_eq!(s.reply_row(None), oracle.reply_row(None));
    s.reserved_snapshots.insert(dev_first);
    oracle.reserved_snapshots.insert(dev_first);
    oracle.invalidate_overflow_sync_cache();
    assert_eq!(s.reply_row(None), oracle.reply_row(None));
    assert_ne!(s.reply_row(None), Some(dev_first));
    s.reserved_snapshots.remove(&dev_first);
    oracle.reserved_snapshots.remove(&dev_first);

    // Verify `stage_overflow_restore` O(1) `is_reply` accounting matches for both
    // an exact demoted row and a reply virtual row while `resident_chain_index` is synced.
    let exact_vslot = s
        .cached
        .iter()
        .find(|e| s.overflow.as_ref().unwrap().is_virtual(e.slot) && !e.is_reply())
        .expect("demoted exact virtual row")
        .slot;
    let dst_row = demoted_rows[0];
    let before_exact = s.overflow.as_ref().unwrap().restores_exact;
    let mut resume = crate::contract_stage::Resume {
        prefix_len: 16,
        prefix_slot: exact_vslot,
        snapshot_slot: dst_row,
        generation: 1,
        page_base: 0,
    };
    assert!(s.resident_chain_index.is_synced_to_ring(&s.cached));
    s.stage_overflow_restore(&mut resume);
    assert_eq!(
        s.overflow.as_ref().unwrap().restores_exact,
        before_exact + 1
    );
    assert_eq!(model.pool_row(dst_row), model.tier_row(exact_vslot, base));

    // Synced full-tier `reply_row` with out-of-order child-before-parent MUST
    // still detect `need_rescan` and protect the parent!
    let (mut s_full, base_full, _model_full) = tier_serving(2, 3, true);
    let (_seed, _) = store_chain_entry(&mut s_full, &prompt(PAGE), None, 16);
    let key = s_full.cached.front().unwrap().key.clone();
    s_full.cached.clear();
    let mk = |slot: i64, parent: Option<i64>, reply: bool, seq: u64, lu: u64| CachedPrefix {
        key: key.clone(),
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
        last_used: lu,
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
    };
    // Fill only 2 of 3 rows first so `reply_row` populates `sync_cache`.
    // Both entries are unhit (`lu == seq`); child (`base_full + 2`, lu=20)
    // precedes older parent (`base_full + 1`, lu=1) so only `need_rescan` protects parent!
    s_full
        .cached
        .push_back(mk(base_full + 2, Some(base_full + 1), false, 20, 20));
    s_full
        .cached
        .push_back(mk(base_full + 1, None, false, 1, 1));
    assert_eq!(s_full.reply_row(None), Some(base_full + 3));
    // Now reserve `base_full + 3` (leaving `sync_cache` synced!) so all 3 rows are unavailable
    // and `reply_row` enters the `synced == true` full-tier scan with child before parent!
    s_full.reserved_snapshots.insert(base_full + 3);
    // Child (`base_full + 2`) precedes older parent (`base_full + 1`, lu=5); victim MUST be child `base_full + 2`!
    assert_eq!(
        s_full.reply_row(None),
        Some(base_full + 2),
        "synced full-tier reply_row must detect child-before-parent and never evict parent"
    );
    assert!(
        s_full.cached.iter().any(|e| e.slot == base_full + 1),
        "parent row must survive synced full-tier reply_row scan"
    );
}

#[test]
fn interleaved_store_promote_release_demote_sync_cache_matches_unsynced_oracle() {
    let build = || {
        let (mut s, base, model) = tiered_serving(12, 16, 48, true);
        let hot_rows = (s.slot_hi - s.slot_lo + 1) as usize;
        for i in 0..hot_rows {
            let mut ids = prompt(PAGE);
            ids[0] = 30_000 + i as u32;
            let (slot, _) = store_chain_entry(&mut s, &ids, None, 256);
            model.fill_pool_row(slot, SALT);
        }
        // Prime `sync_cache` once via `reply_row`.
        let _ = s.reply_row(None);
        assert!(s.overflow_sync_is_occupancy_synced());
        (s, base, model)
    };

    let (mut fast, base, fast_model) = build();
    let (mut oracle, _, oracle_model) = build();

    let mut rng = 0xD1B5_4A32_D192_ED03u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let mut next_prompt_id = 40_000u32;
    let mut active_pinned_slots: Vec<i64> = Vec::new();
    let dev_reserved = base + 3;
    let host_reserved = base + 1 + 16 + 2;
    let mut non_evicting_stores_kept_sync = 0usize;
    let mut promotes_kept_sync = 0usize;
    let mut releases_kept_sync = 0usize;
    let mut metadata_kept_sync = 0usize;
    let mut demotes_kept_sync = 0usize;

    // 180 interleaved production operations: store (push_front), promote_hit_to_front
    // (idx == 0 and mid/back ring), mutate_metadata_at/by_slot, reader release,
    // reserved-slot toggles, demote_for_room_in, free_overflow_row, reply_row, gauge.
    for step in 0..180usize {
        let op = (next_u64() % 10) as usize;
        match op {
            0..=2 => {
                // Production store->demote alternation: demote one hot row when full,
                // then store a fresh checkpoint into the freed hot slot through the
                // real `prefix_store_inner` (`cache_glue.rs`) path.
                let pre_len = fast.cached.len();
                let fast_freed = fast.demote_for_room_in(fast.slot_lo, fast.slot_hi, |_| true);
                oracle.invalidate_overflow_sync_cache();
                let oracle_freed =
                    oracle.demote_for_room_in(oracle.slot_lo, oracle.slot_hi, |_| true);
                assert_eq!(
                    fast_freed, oracle_freed,
                    "interleaved demote mismatch at step {step}"
                );
                if fast_freed.is_some() && fast.cached.len() == pre_len {
                    assert!(
                        fast.overflow_sync_is_occupancy_synced(),
                        "non-evicting demote must keep overflow sync_cache synced at step {step}"
                    );
                    demotes_kept_sync += 1;
                }
                if let Some(freed_slot) = fast_freed {
                    let pre_store_synced = fast.overflow_sync_is_occupancy_synced();
                    let pre_store_len = fast.cached.len();
                    let mut ids = prompt(PAGE);
                    ids[0] = next_prompt_id;
                    next_prompt_id += 1;
                    let page = fast.page_tokens;
                    let mut fl = lease(&fast, 1);
                    let mut ol = lease(&oracle, 1);
                    let f_ids = vec![fl.pages()[0] as i32];
                    let o_ids = vec![ol.pages()[0] as i32];
                    let f_stored = fast.prefix_store(
                        &ids[..page],
                        page,
                        page,
                        false,
                        freed_slot,
                        0,
                        &f_ids,
                        Some(&mut fl),
                        1,
                        crate::prefix_cache::StateArm::Speculative,
                        &[],
                        false,
                    );
                    let o_stored = oracle.prefix_store(
                        &ids[..page],
                        page,
                        page,
                        false,
                        freed_slot,
                        0,
                        &o_ids,
                        Some(&mut ol),
                        1,
                        crate::prefix_cache::StateArm::Speculative,
                        &[],
                        false,
                    );
                    assert_eq!(f_stored, o_stored, "store outcome mismatch at step {step}");
                    if f_stored {
                        fast_model.fill_pool_row(freed_slot, SALT);
                        oracle_model.fill_pool_row(freed_slot, SALT);
                        // Core NOTE 2 invariant: a non-evicting store push_front
                        // MUST keep `OverflowSyncCache` synced!
                        if pre_store_synced && fast.cached.len() == pre_store_len + 1 {
                            assert!(
                                fast.overflow_sync_is_occupancy_synced(),
                                "prefix_store push_front must keep OverflowSyncCache synced at step {step}"
                            );
                            non_evicting_stores_kept_sync += 1;
                        }
                    }
                }
            }
            3..=5 => {
                // Promote a live entry (index 0, mid-ring, or back-ring) via
                // `promote_hit_to_front`, pinning a reader so we also exercise
                // `try_release_unpoisoned_reader`.
                let len = fast.cached.len();
                if len > 0 {
                    let was_synced = fast.overflow_sync_is_occupancy_synced();
                    let idx = if step % 3 == 0 {
                        0
                    } else {
                        (next_u64() as usize) % len
                    };
                    let seq = fast.prefix_seq + 1;
                    fast.prefix_seq = seq;
                    oracle.prefix_seq = seq;
                    let f_slot = fast.cached.promote_hit_to_front(
                        idx,
                        &mut fast.resident_chain_index,
                        |e| {
                            e.claim_reader();
                            e.mark_reused();
                            e.last_used = seq;
                            e.slot
                        },
                    );
                    let o_slot = oracle.cached.promote_hit_to_front(
                        idx,
                        &mut oracle.resident_chain_index,
                        |e| {
                            e.claim_reader();
                            e.mark_reused();
                            e.last_used = seq;
                            e.slot
                        },
                    );
                    assert_eq!(f_slot, o_slot);
                    active_pinned_slots.push(f_slot);
                    assert_eq!(
                        fast.overflow_sync_is_occupancy_synced(),
                        was_synced,
                        "promote_hit_to_front must preserve occupancy sync state at step {step}"
                    );
                    if was_synced {
                        promotes_kept_sync += 1;
                    }
                }
            }
            6 => {
                // Release a previously pinned reader via `try_release_unpoisoned_reader`.
                if let Some(slot) = active_pinned_slots.pop() {
                    let was_synced = fast.overflow_sync_is_occupancy_synced();
                    let f_rel = fast
                        .cached
                        .try_release_unpoisoned_reader(slot, &mut fast.resident_chain_index);
                    let o_rel = oracle
                        .cached
                        .try_release_unpoisoned_reader(slot, &mut oracle.resident_chain_index);
                    assert_eq!(f_rel, o_rel);
                    assert_eq!(
                        fast.overflow_sync_is_occupancy_synced(),
                        was_synced,
                        "try_release_unpoisoned_reader must preserve occupancy sync state at step {step}"
                    );
                    if was_synced {
                        releases_kept_sync += 1;
                    }
                }
            }
            7 => {
                // In-place metadata mutation via `mutate_metadata_at` and `mutate_metadata_by_slot`.
                if !fast.cached.is_empty() {
                    let was_synced = fast.overflow_sync_is_occupancy_synced();
                    let idx = (next_u64() as usize) % fast.cached.len();
                    let slot = fast.cached[idx].slot;
                    fast.cached
                        .mutate_metadata_at(idx, &mut fast.resident_chain_index, |e| {
                            e.last_active_ms = step as u64;
                        });
                    oracle
                        .cached
                        .mutate_metadata_at(idx, &mut oracle.resident_chain_index, |e| {
                            e.last_active_ms = step as u64;
                        });
                    fast.cached.mutate_metadata_by_slot(
                        slot,
                        &mut fast.resident_chain_index,
                        |e| {
                            e.writer = Some((slot, step as i64));
                        },
                    );
                    oracle.cached.mutate_metadata_by_slot(
                        slot,
                        &mut oracle.resident_chain_index,
                        |e| {
                            e.writer = Some((slot, step as i64));
                        },
                    );
                    assert_eq!(
                        fast.overflow_sync_is_occupancy_synced(),
                        was_synced,
                        "metadata mutations must preserve occupancy sync state at step {step}"
                    );
                    if was_synced {
                        metadata_kept_sync += 1;
                    }
                }
            }
            8 => {
                // Toggle reserved virtual rows.
                for &rslot in &[dev_reserved, host_reserved] {
                    if fast.reserved_snapshots.contains(&rslot) {
                        fast.reserved_snapshots.remove(&rslot);
                        oracle.reserved_snapshots.remove(&rslot);
                    } else if (next_u64() & 1) == 0 {
                        fast.reserved_snapshots.insert(rslot);
                        oracle.reserved_snapshots.insert(rslot);
                    }
                }
            }
            _ => {
                // Burst >16 consecutive mid-ring promotes to exercise the bounded
                // `RECENT_PROMOTE_LOG_CAP` fallback cleanly into a full rebuild.
                let len = fast.cached.len();
                if len > 2 {
                    for p in 0..20usize {
                        let idx = 1 + ((p + step) % (len - 1));
                        let seq = fast.prefix_seq + 1;
                        fast.prefix_seq = seq;
                        oracle.prefix_seq = seq;
                        fast.cached.promote_hit_to_front(
                            idx,
                            &mut fast.resident_chain_index,
                            |e| {
                                e.last_used = seq;
                            },
                        );
                        oracle.cached.promote_hit_to_front(
                            idx,
                            &mut oracle.resident_chain_index,
                            |e| {
                                e.last_used = seq;
                            },
                        );
                    }
                }
            }
        }

        // Release all pins occasionally so demotions stay active across the whole run.
        if active_pinned_slots.len() > 6 {
            for slot in active_pinned_slots.drain(..) {
                let _ = fast
                    .cached
                    .try_release_unpoisoned_reader(slot, &mut fast.resident_chain_index);
                let _ = oracle
                    .cached
                    .try_release_unpoisoned_reader(slot, &mut oracle.resident_chain_index);
            }
        }

        // Assert bit-identical `free_overflow_row`, `reply_row`, and `overflow_gauge`
        // against the forced-unsynced oracle after every single operation!
        oracle.invalidate_overflow_sync_cache();
        assert_eq!(
            fast.free_overflow_row(),
            oracle.free_overflow_row(),
            "free_overflow_row mismatch at step {step}"
        );
        oracle.invalidate_overflow_sync_cache();
        assert_eq!(
            fast.reply_row(None),
            oracle.reply_row(None),
            "reply_row mismatch at step {step}"
        );
        oracle.invalidate_overflow_sync_cache();
        let fg = fast.overflow_gauge().unwrap();
        let og = oracle.overflow_gauge().unwrap();
        assert_eq!(
            (fg.resident_exact, fg.resident_reply, fg.resident_host),
            (og.resident_exact, og.resident_reply, og.resident_host),
            "overflow_gauge mismatch at step {step}"
        );
    }

    assert!(
        demotes_kept_sync >= 25
            && non_evicting_stores_kept_sync >= 25
            && promotes_kept_sync >= 25
            && releases_kept_sync >= 5
            && metadata_kept_sync >= 5,
        "expected continuous sync preservation across interleaved ops: demotes={demotes_kept_sync} stores={non_evicting_stores_kept_sync} promotes={promotes_kept_sync} releases={releases_kept_sync} metadata={metadata_kept_sync}"
    );
}

/// Storing a child directly under a resident overflow reply leaf (without any
/// intervening removal or fold) must transition `parent_was_reply` in place via
/// `OverflowSyncCache::on_push_front`: `resident_reply` decrements to 0,
/// `resident_exact` increments, the hot grandparent's `hot_exact_parents` bit
/// flips on, and `free_overflow_row` / `overflow_gauge` match the unsynced
/// oracle without invalidating `sync_cache`.
#[test]
fn on_push_front_reply_parent_transition_updates_gauge_and_hot_exact_parents_without_rebuild() {
    let (mut serving, _base, _model) = tier_serving(6, 4, true);
    // `chain_below_head` populates 3 hot entries: head (PAGE), root (2*PAGE), exact (400).
    chain_below_head(&mut serving, 400);
    let gp_slot = slot_at_span(&serving, 400);
    assert!(
        gp_slot >= serving.slot_lo && gp_slot <= serving.slot_hi,
        "grandparent exact checkpoint must reside in the hot ring"
    );

    // Publish one reply leaf in overflow under `gp_slot` (`400` prompt + `200` reply = 600).
    let p = prompt(400);
    let g: Vec<u32> = (1_000_000..1_000_200).collect();
    let leaf = publish_leaf_on(&mut serving, &p, &g);
    assert!(
        serving.overflow_virtual(leaf),
        "reply leaf must sit in overflow"
    );

    // Prime `sync_cache` cleanly via `reply_row(None)` and verify pre-transition state.
    assert!(serving.reply_row(None).is_some());
    assert!(
        serving.overflow_sync_is_occupancy_synced(),
        "sync_cache must be synced before storing child under reply leaf"
    );
    let gp_idx = (gp_slot - serving.slot_lo) as usize;
    let (pre_hp, pre_hexp) = serving
        .overflow_sync_hot_parent_bitsets()
        .expect("overflow tier present");
    assert_ne!(
        pre_hp[gp_idx >> 6] & (1u64 << (gp_idx & 63)),
        0,
        "hot grandparent must be marked in hot_parents while reply leaf is its child"
    );
    assert_eq!(
        pre_hexp[gp_idx >> 6] & (1u64 << (gp_idx & 63)),
        0,
        "hot grandparent must not yet be marked in hot_exact_parents before reply->exact transition"
    );
    let pre_gauge = serving.overflow_gauge().expect("overflow gauge");
    assert_eq!((pre_gauge.resident_exact, pre_gauge.resident_reply), (0, 1));

    // Store an exact child directly under the overflow reply leaf into a free
    // hot slot (`slot_lo..=slot_hi` has 5 usable rows after carving transfer,
    // 3 occupied -> 2 free hot slots, so zero evictions/removals occur).
    let mut child_tokens = p.clone();
    child_tokens.extend_from_slice(&g);
    child_tokens.extend(9_000..9_168);
    let child_slot = (serving.slot_lo..=serving.slot_hi)
        .find(|&slot| {
            !serving.reserved_snapshots.contains(&slot)
                && !serving.cached.iter().any(|entry| entry.slot == slot)
        })
        .expect("free hot slot for exact child");
    let child_page_count = child_tokens.len() / PAGE;
    let mut child_lease = lease(&serving, child_page_count);
    let child_page_ids: Vec<i32> = child_lease.pages().iter().map(|&pg| pg as i32).collect();
    let pre_len = serving.cached.len();
    let stored = serving.prefix_store(
        &child_tokens,
        child_tokens.len(),
        child_tokens.len(),
        false,
        child_slot,
        0,
        &child_page_ids,
        Some(&mut child_lease),
        child_page_ids.len(),
        StateArm::Speculative,
        &[],
        false,
    );
    assert!(stored, "exact child store under reply leaf must succeed");
    assert_eq!(
        serving.cached.len(),
        pre_len + 1,
        "no removal or fold may happen between store and sync_cache reads"
    );
    assert_eq!(
        parent_of(&serving, child_tokens.len()),
        Some(leaf),
        "stored child must parent directly under the overflow reply leaf"
    );
    assert!(
        !serving
            .cached
            .iter()
            .find(|entry| entry.slot == leaf)
            .expect("leaf still resident")
            .is_reply(),
        "attaching exact child must clear link.reply on the overflow parent"
    );

    // Core assertion: `on_push_front` kept `sync_cache` synced without rebuilding,
    // updated `resident_reply` -> 0 / `resident_exact` -> 1, flipped the hot
    // grandparent's `hot_exact_parents` bit on, and agrees with the unsynced oracle.
    assert!(
        serving.overflow_sync_is_occupancy_synced(),
        "non-evicting child store under reply leaf must keep sync_cache synced"
    );
    let fast_gauge = serving.overflow_gauge().expect("fast gauge");
    let fast_free = serving.free_overflow_row();
    let (fast_hp, fast_hexp) = serving
        .overflow_sync_hot_parent_bitsets()
        .expect("fast bitsets");
    assert_eq!(
        (fast_gauge.resident_exact, fast_gauge.resident_reply),
        (1, 0),
        "fast synced gauge must reflect reply->exact transition immediately"
    );
    assert_ne!(
        fast_hexp[gp_idx >> 6] & (1u64 << (gp_idx & 63)),
        0,
        "fast synced hot_exact_parents must mark hot grandparent after reply->exact transition"
    );

    // Compare against freshly invalidated unsynced oracle (`overflow_gauge`,
    // `free_overflow_row`, and full-ring rebuild bitsets via `reply_row(None)`).
    serving.invalidate_overflow_sync_cache();
    let oracle_gauge = serving.overflow_gauge().expect("oracle gauge");
    let oracle_free = serving.free_overflow_row();
    assert_eq!(
        (
            fast_gauge.resident_exact,
            fast_gauge.resident_reply,
            fast_gauge.resident_host
        ),
        (
            oracle_gauge.resident_exact,
            oracle_gauge.resident_reply,
            oracle_gauge.resident_host
        ),
        "fast synced gauge must match unsynced oracle"
    );
    assert_eq!(
        fast_free, oracle_free,
        "fast synced free_overflow_row must match unsynced oracle"
    );
    assert!(serving.reply_row(None).is_some());
    let (oracle_hp, oracle_hexp) = serving
        .overflow_sync_hot_parent_bitsets()
        .expect("oracle bitsets");
    assert_eq!(fast_hp, oracle_hp, "hot_parents must match full rebuild");
    assert_eq!(
        fast_hexp, oracle_hexp,
        "hot_exact_parents must match full rebuild"
    );
}

/// `OverflowSyncCache::on_push_front` must fail closed (invalidate) if any
/// extra `structural_epoch` bump occurs between `reconcile_sync_before_store`
/// and `notify_push_front`, and `IntoIterator for &mut CachedRing` must bump
/// `structural_epoch` just like `DerefMut`.
#[test]
fn on_push_front_fails_closed_on_extra_structural_epoch_bump_and_iter_mut_bumps_epoch() {
    let (mut serving, _base, _model) = tier_serving(5, 4, true);
    chain_below_head(&mut serving, 400);
    assert!(serving.reply_row(None).is_some());
    assert!(serving.overflow_sync_is_occupancy_synced());

    // 1. `&mut CachedRing` IntoIterator must bump `structural_epoch` so it
    //    cannot silently bypass `OverflowSyncCache` staleness detection.
    let epoch_before_iter = serving.cached.structural_epoch();
    for entry in &mut serving.cached {
        let _ = entry.slot;
    }
    assert_eq!(
        serving.cached.structural_epoch(),
        epoch_before_iter.wrapping_add(1),
        "&mut CachedRing IntoIterator must bump structural_epoch"
    );
    assert!(
        !serving.overflow_sync_is_occupancy_synced(),
        "structural_epoch bump via IntoIterator must invalidate sync_cache view"
    );

    // 2. Re-sync, capture `pre_epoch`, perform TWO `DerefMut` bumps (`pre_epoch + 2`),
    //    and verify `notify_push_front` fails closed by invalidating `sync_cache`.
    assert!(serving.reply_row(None).is_some());
    assert!(serving.overflow_sync_is_occupancy_synced());
    let pre_epoch = serving
        .overflow
        .as_mut()
        .expect("overflow tier")
        .reconcile_sync_before_store(&serving.cached, serving.slot_lo, serving.slot_hi)
        .expect("reconcile must succeed when synced");
    let _ = serving.cached.front_mut();
    let _ = serving.cached.front_mut();
    assert_eq!(serving.cached.structural_epoch(), pre_epoch.wrapping_add(2));
    serving
        .overflow
        .as_mut()
        .expect("overflow tier")
        .notify_push_front(
            &serving.cached,
            serving.slot_lo,
            serving.slot_hi,
            pre_epoch,
            None,
        );
    assert!(
        !serving.overflow_sync_is_occupancy_synced(),
        "notify_push_front must fail closed when structural_epoch != pre_epoch + 1"
    );
}

/// Demoting a hot child whose parent stays in the hot ring preserves the
/// parent's `hot_parents`/`hot_exact_parents` bits identically to a full-ring
/// reverse rebuild because the demoted child remains resident in `cached` with
/// the same `link.parent` and `link.reply`.
#[test]
fn on_demote_hot_to_overflow_matches_rebuild_hot_parent_bitsets_for_demoted_child() {
    let (mut serving, _base, _model) = tier_serving(5, 4, true);
    // Stores 3 hot entries in chain: head (PAGE) -> root (2*PAGE) -> exact (400).
    chain_below_head(&mut serving, 400);
    let root_slot = slot_at_span(&serving, 2 * PAGE);
    let exact_slot = slot_at_span(&serving, 400);
    assert_eq!(parent_of(&serving, 400), Some(root_slot));
    assert!(serving.reply_row(None).is_some());
    assert!(serving.overflow_sync_is_occupancy_synced());

    // Demote only the hot leaf (`exact_slot`), leaving its parent (`root_slot`) in hot.
    let demoted = serving
        .demote_for_room_in(serving.slot_lo, serving.slot_hi, |slot| slot == exact_slot)
        .expect("demoting hot child must succeed");
    assert_eq!(demoted, exact_slot);
    assert!(
        serving.overflow_sync_is_occupancy_synced(),
        "non-evicting child demotion must keep sync_cache synced"
    );
    let (synced_hp, synced_hexp) = serving
        .overflow_sync_hot_parent_bitsets()
        .expect("synced bitsets");

    // Invalidate and force full reverse rebuild via `reply_row(None)`; verify
    // `hot_parents` and `hot_exact_parents` match bit-for-bit.
    serving.invalidate_overflow_sync_cache();
    assert!(serving.reply_row(None).is_some());
    let (rebuilt_hp, rebuilt_hexp) = serving
        .overflow_sync_hot_parent_bitsets()
        .expect("rebuilt bitsets");
    assert_eq!(
        synced_hp, rebuilt_hp,
        "synced hot_parents after child demotion must match full rebuild bit-for-bit"
    );
    assert_eq!(
        synced_hexp, rebuilt_hexp,
        "synced hot_exact_parents after child demotion must match full rebuild bit-for-bit"
    );
    let root_idx = (root_slot - serving.slot_lo) as usize;
    assert_ne!(
        rebuilt_hp[root_idx >> 6] & (1u64 << (root_idx & 63)),
        0,
        "hot parent of demoted child must remain set in hot_parents"
    );
    assert_ne!(
        rebuilt_hexp[root_idx >> 6] & (1u64 << (root_idx & 63)),
        0,
        "hot parent of demoted exact child must remain set in hot_exact_parents"
    );
}

/// A no-pool (`kv_pool = None`, `session_cache = true`) front-landing store with
/// no same-lineage predecessors must skip `take_lineage_predecessors` so the ring's
/// `structural_epoch` advances by exactly 1 and `OverflowSyncCache` stays synced
/// through `notify_push_front` instead of desyncing on an empty-slice `as_mut_deque`
/// bump. A subsequent same-lineage extension must still supersede its predecessor
/// cleanly.
#[test]
fn on_push_front_no_pool_legacy_store_stays_synced_when_lineage_predecessors_empty() {
    let (mut serving, _base, _model) = tier_serving(8, 4, true);
    serving.kv_pool = None;
    serving.session_cache = true;
    serving.mtp = false;

    let slot0 = serving.slot_lo;
    let slot1 = serving.slot_lo + 1;
    let slot2 = serving.slot_lo + 2;
    let slot3 = serving.slot_lo + 3;

    let mut toks_a = vec![10_000u32; PAGE + 1];
    toks_a[0] = 1;
    let mut toks_b = vec![20_000u32; PAGE + 1];
    toks_b[0] = 2;
    let mut toks_c = vec![30_000u32; PAGE + 1];
    toks_c[0] = 3;

    // Seed initial resident entry and prime the overflow sync cache.
    assert!(
        serving.prefix_store(
            &toks_a,
            PAGE,
            PAGE,
            false,
            slot0,
            0,
            &[],
            None,
            1,
            crate::prefix_cache::StateArm::Speculative,
            &[],
            false,
        ),
        "initial no-pool store must succeed"
    );
    assert!(
        serving.reply_row(None).is_some(),
        "reply_row must prime the overflow sync cache"
    );
    assert!(
        serving.overflow_sync_is_occupancy_synced(),
        "overflow sync cache must be synced before front-landing store"
    );

    // Distinct conversation: `session_lineage_predecessors_with_chain` returns empty
    // `positions`, so `structural_epoch` must advance by exactly 1 and stay synced.
    let epoch0 = serving.cached.structural_epoch();
    assert!(
        serving.prefix_store(
            &toks_b,
            PAGE,
            PAGE,
            false,
            slot1,
            2,
            &[],
            None,
            1,
            crate::prefix_cache::StateArm::Speculative,
            &[],
            false,
        ),
        "second distinct no-pool store must succeed"
    );
    assert_eq!(serving.cached.front().map(|e| e.slot), Some(slot1));
    assert_eq!(
        serving.cached.structural_epoch(),
        epoch0.wrapping_add(1),
        "empty lineage predecessors must not bump structural_epoch before insert"
    );
    assert!(
        serving.overflow_sync_is_occupancy_synced(),
        "no-pool front-landing store with empty lineage predecessors must keep overflow sync cache synced"
    );

    // Third distinct conversation confirms sustained incremental sync across stores.
    assert!(
        serving.prefix_store(
            &toks_c,
            PAGE,
            PAGE,
            false,
            slot2,
            4,
            &[],
            None,
            1,
            crate::prefix_cache::StateArm::Speculative,
            &[],
            false,
        ),
        "third distinct no-pool store must succeed"
    );
    assert_eq!(serving.cached.front().map(|e| e.slot), Some(slot2));
    assert_eq!(
        serving.cached.structural_epoch(),
        epoch0.wrapping_add(2),
        "consecutive distinct no-pool front-landing stores must each advance structural_epoch by 1"
    );
    assert!(
        serving.overflow_sync_is_occupancy_synced(),
        "overflow sync cache must remain synced across consecutive no-pool stores"
    );

    // Same-lineage extension of `toks_b` still supersedes `slot1` cleanly.
    let mut toks_b_turn2 = toks_b[..PAGE].to_vec();
    toks_b_turn2.extend(vec![20_001u32; PAGE + 1]);
    assert!(
        serving.prefix_store(
            &toks_b_turn2,
            2 * PAGE,
            2 * PAGE,
            false,
            slot3,
            6,
            &[],
            None,
            2,
            crate::prefix_cache::StateArm::Speculative,
            &[],
            false,
        ),
        "same-lineage no-pool extension must supersede predecessor cleanly"
    );
    assert!(
        !serving.cached.iter().any(|e| e.slot == slot1),
        "superseded predecessor slot1 must be removed"
    );
    assert!(
        serving.cached.iter().any(|e| e.slot == slot3),
        "new lineage head slot3 must be resident"
    );
}

#[test]
#[ignore = "off-card CPU overflow O(1) rekey, interleaved store-demote sync, and restore staging benchmark"]
fn bench_overflow_c512_c1024_c2048_hotpaths() {
    use std::sync::Arc;
    use std::time::Instant;

    let cases: &[(&str, i64, i64, i64, usize)] = &[
        ("C512_2816ovf", 512, 256, 2_560, 2_100),
        ("C1024_10256ovf", 512, 16, 10_240, 7_680),
        ("C2048_20496ovf", 512, 16, 20_480, 15_360),
    ];

    for &(label, hot_total, dev_rows, host_rows, ovf_pop) in cases {
        let (mut s, base, _model) = tiered_serving(hot_total, dev_rows, host_rows, true);
        let hot_rows = (s.slot_hi - s.slot_lo + 1) as usize;
        let page = s.page_tokens;
        let (_seed_slot, _) = store_chain_entry(&mut s, &prompt(PAGE), None, 16);
        let template_key = s.cached.front().unwrap().key.clone();
        let domain = template_key.domain_digest();
        s.cached.clear();
        s.reserved_snapshots.clear();

        let mk_entry = |slot: i64, seq: u64, reply: bool, toks: &[u32]| CachedPrefix {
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
            chain: Some(Arc::new(crate::session_cache::BlockChain::new(
                page, domain, toks,
            ))),
            link: Some(ChainLink {
                parent: None,
                reply,
                stored_alloc: seq,
                stored_turns: 1,
                had_child: false,
                shared_or_forked: false,
                reused: true,
            }),
        };

        // Populate `hot_rows` physical hot entries + `ovf_pop` virtual overflow entries
        // with distinct BlockChains (`toks.len() == page == template_key.span()`) so
        // `ResidentChainIndex::by_endpoint` indexes every entry identically to production.
        let bench_pool = ember_core::page_pool::PagePool::new(16);
        let mut seq = 1u64;
        for h in 0..hot_rows {
            let mut toks = vec![10_000 + h as u32; page];
            toks[page - 1] = h as u32;
            let mut e = mk_entry(s.slot_lo + h as i64, seq, false, &toks);
            e.key.prefix.tokens = toks.into();
            s.cached.push_back(e);
            seq += 1;
        }
        let ovf_first = base + 1;
        let query_ovf_idx = ovf_pop / 2;
        for o in 0..ovf_pop {
            let mut toks = vec![100_000 + o as u32; page];
            toks[page - 1] = o as u32;
            let mut e = mk_entry(ovf_first + o as i64, seq, (o % 8) == 0, &toks);
            e.key.prefix.tokens = toks.into();
            if o == query_ovf_idx {
                e.lease = Some(bench_pool.lease(1).expect("bench page lease"));
                e.pages = vec![0];
                e.stored_pages = 1;
            }
            s.cached.push_back(e);
            seq += 1;
        }

        // Prime index and sync_cache once outside timing and verify the probe hits.
        let mut query_toks = vec![100_000 + query_ovf_idx as u32; page];
        query_toks[page - 1] = query_ovf_idx as u32;
        query_toks.push(999_999);
        let query_chain = Arc::new(crate::session_cache::BlockChain::new(
            page,
            domain,
            &query_toks,
        ));
        let query_meta = template_key.clone();
        let boot = s.prefix_boot.as_ref().expect("prefix_boot").clone();
        let warm_probe = s.resident_chain_index.admitted_lookup_with_tokens_for(
            &boot,
            &s.cached,
            &query_meta,
            &query_toks,
            (page * 4) as u32,
            page,
            false,
            crate::serve::cache::PrefixExact::Off,
            true,
            Some(query_chain.clone()),
        );
        assert_eq!(
            warm_probe.index,
            Some(hot_rows + query_ovf_idx),
            "benchmark query must hit the backed overflow entry"
        );
        let _ = s.reply_row(None);

        // 1. Per-burst demote + admission lookup + free_overflow_row + gauge (`N=256`, no interleaved stores).
        let demote_iters = 256usize;
        let t0 = Instant::now();
        let mut checksum = 0i64;
        for _ in 0..demote_iters {
            let freed = s
                .demote_for_room_in(s.slot_lo, s.slot_hi, |_| true)
                .expect("demotion must succeed");
            let hit = s.resident_chain_index.admitted_lookup_with_tokens_for(
                &boot,
                &s.cached,
                &query_meta,
                &query_toks,
                (page * 4) as u32,
                page,
                false,
                crate::serve::cache::PrefixExact::Off,
                true,
                Some(query_chain.clone()),
            );
            let f = s.free_overflow_row().unwrap_or(0);
            let g = s.overflow_gauge().unwrap().resident_exact;
            checksum = checksum
                .wrapping_add(freed)
                .wrapping_add(hit.index.unwrap_or(0) as i64)
                .wrapping_add(f)
                .wrapping_add(g);
        }
        let burst_demote_us = t0.elapsed().as_secs_f64() * 1e6 / demote_iters as f64;

        // 2. Per-burst free-slot `reply_row(None)` (`N=2,000`, no interleaved stores).
        let reply_iters = 2_000usize;
        let t1 = Instant::now();
        for _ in 0..reply_iters {
            checksum = checksum.wrapping_add(s.reply_row(None).unwrap_or(0));
        }
        let burst_reply_us = t1.elapsed().as_secs_f64() * 1e6 / reply_iters as f64;

        // 3. `stage_overflow_restore` lookup + copy on alternating deep virtual slots (`N=2,000`).
        let restore_iters = 2_000usize;
        let targets = [
            ovf_first + (ovf_pop as i64 - 1),
            ovf_first + (ovf_pop as i64 - 2),
        ];
        let dst_row = s.slot_lo;
        let t2 = Instant::now();
        for i in 0..restore_iters {
            let mut resume = crate::contract_stage::Resume {
                prefix_len: 16,
                prefix_slot: targets[i & 1],
                snapshot_slot: dst_row,
                generation: 1,
                page_base: 0,
            };
            s.stage_overflow_restore(&mut resume);
            checksum = checksum.wrapping_add(resume.prefix_slot);
        }
        let restore_us = t2.elapsed().as_secs_f64() * 1e6 / restore_iters as f64;

        // 4. Production-realistic interleaved `demote -> prefix_store (push_front) ->
        //    promote_hit_to_front -> release_reader -> reply_row -> free_overflow_row -> gauge`
        //    (`N=128`), measuring true per-store alternation across `2,100..15,360` overflow rows.
        let (mut s_int, base_int, _model_int) =
            tiered_serving(hot_total, dev_rows, host_rows, true);
        s_int.cached.clear();
        s_int.reserved_snapshots.clear();
        let mut seq_i = 1u64;
        for h in 0..hot_rows {
            let mut toks = vec![20_000 + h as u32; page];
            toks[page - 1] = h as u32;
            let mut e = mk_entry(s_int.slot_lo + h as i64, seq_i, false, &toks);
            e.key.prefix.tokens = toks.into();
            s_int.cached.push_back(e);
            seq_i += 1;
        }
        let ovf_first_i = base_int + 1;
        for o in 0..ovf_pop {
            let mut toks = vec![200_000 + o as u32; page];
            toks[page - 1] = o as u32;
            let mut e = mk_entry(ovf_first_i + o as i64, seq_i, (o % 8) == 0, &toks);
            e.key.prefix.tokens = toks.into();
            s_int.cached.push_back(e);
            seq_i += 1;
        }
        s_int
            .resident_chain_index
            .ensure_synced(&s_int.cached, page);
        let _ = s_int.reply_row(None);

        let interleave_iters = 128usize;
        let mut interleave_toks: Vec<Vec<u32>> = (0..interleave_iters)
            .map(|k| {
                let mut t = vec![500_000 + k as u32; page];
                t[page - 1] = k as u32;
                t
            })
            .collect();
        let mut interleave_leases: Vec<ember_core::PageLease> =
            (0..interleave_iters).map(|_| lease(&s_int, 1)).collect();

        let t3 = Instant::now();
        let mut ovf_elapsed = std::time::Duration::ZERO;
        let mut interleave_checksum = 0i64;
        for k in 0..interleave_iters {
            let td = Instant::now();
            let freed = s_int
                .demote_for_room_in(s_int.slot_lo, s_int.slot_hi, |_| true)
                .expect("interleaved demotion must succeed");
            ovf_elapsed += td.elapsed();
            let lease_k = &mut interleave_leases[k];
            let pid = lease_k.pages()[0] as i32;
            let pids = [pid];
            let stored = s_int.prefix_store(
                &interleave_toks[k],
                page,
                page,
                false,
                freed,
                0,
                &pids,
                Some(lease_k),
                1,
                crate::prefix_cache::StateArm::Speculative,
                &[],
                false,
            );
            assert!(stored, "interleaved store must succeed");
            // Simulate a mid-ring warm hit promotion + reader release before the next reply/demote.
            let promote_idx = (hot_rows / 2).min(s_int.cached.len() - 1);
            let p_slot = s_int.cached.promote_hit_to_front(
                promote_idx,
                &mut s_int.resident_chain_index,
                |e| {
                    e.claim_reader();
                    e.mark_reused();
                    e.slot
                },
            );
            let _ = s_int
                .cached
                .try_release_unpoisoned_reader(p_slot, &mut s_int.resident_chain_index);
            let tr = Instant::now();
            let r = s_int.reply_row(None).unwrap_or(0);
            let f = s_int.free_overflow_row().unwrap_or(0);
            let g = s_int.overflow_gauge().unwrap().resident_exact;
            ovf_elapsed += tr.elapsed();
            interleave_checksum = interleave_checksum
                .wrapping_add(freed)
                .wrapping_add(r)
                .wrapping_add(f)
                .wrapping_add(g);
        }
        let interleaved_total_us = t3.elapsed().as_secs_f64() * 1e6 / interleave_iters as f64;
        let interleaved_ovf_us = ovf_elapsed.as_secs_f64() * 1e6 / interleave_iters as f64;
        interleave_toks.clear();

        println!(
            "OVERFLOW_HOTPATH_BENCH {label} burst_demote_admit_us={burst_demote_us:.2} burst_reply_row_us={burst_reply_us:.3} stage_restore_us={restore_us:.3} interleaved_ovf_us={interleaved_ovf_us:.2} interleaved_total_us={interleaved_total_us:.2} checksum={checksum}:{interleave_checksum}"
        );
    }
}

fn pin_oldest_virtual_leaf(device: i64, host: i64) -> Serving {
    let (mut serving, _base, _model) = tiered_serving(4, device, host, true);
    for index in 0..3u32 {
        let start = index * 1_000_000;
        let tokens: Vec<u32> = (start..start + PAGE as u32 * (index + 1)).collect();
        store_chain_entry(&mut serving, &tokens, None, 16);
    }
    for _ in 0..device + host {
        force_demotion(&mut serving, &prompt(PAGE));
    }
    assert!(serving.overflow_virtual(slot_at_span(&serving, PAGE)));
    let reply = run_handle_request_raw(
        &mut serving,
        "POST",
        "/v1/continuations",
        serde_json::to_vec(&serde_json::json!({
            "name": "virtual-leaf",
            "messages": [{"role": "user", "content": "anchor"}],
            "pinned": true,
            "pin_token_ids": prompt(PAGE),
        }))
        .unwrap(),
        "",
    );
    assert!(reply.starts_with("HTTP/1.1 201 Created\r\n"), "{reply}");
    serving
}

#[test]
fn full_overflow_skips_pinned_lru_for_the_next_eligible_leaf() {
    for synced in [false, true] {
        for allocation in ["reply", "virtual", "demote"] {
            let mut serving = pin_oldest_virtual_leaf(1, 1);
            let pinned = slot_at_span(&serving, PAGE);
            let sibling = slot_at_span(&serving, 2 * PAGE);
            assert!(serving.overflow_virtual(sibling));
            if synced {
                assert_eq!(
                    serving.demote_for_room_in(serving.slot_lo, serving.slot_hi, |_| false),
                    None
                );
            } else {
                // DerefMut invalidates the structural epoch without changing LRU order.
                serving.cached.make_contiguous();
            }
            assert_eq!(serving.overflow_sync_is_occupancy_synced(), synced);
            let row = match allocation {
                "reply" => serving.overflow_reply_row(None),
                "virtual" => {
                    serving.mtp_catalog =
                        Some(crate::serve::sim4::SimWideSpec::rehearsal().catalogue);
                    serving.alloc_virtual_snapshot_slot()
                }
                _ => {
                    force_demotion(&mut serving, &prompt(PAGE));
                    Some(slot_at_span(&serving, 3 * PAGE))
                }
            };
            assert_eq!(row, Some(sibling), "{allocation}, synced={synced}");
            assert_eq!(slot_at_span(&serving, PAGE), pinned);
            assert!(!serving.cached.iter().any(|e| e.key.span() == 2 * PAGE));
            assert_eq!(serving.overflow_gauge().unwrap().evicted_exact, 1);
        }
    }
}

#[test]
fn pin_after_demotion_excludes_virtual_leaf_until_deleted() {
    let mut serving = pin_oldest_virtual_leaf(1, 0);
    let pinned = slot_at_span(&serving, PAGE);
    assert_eq!(serving.overflow_reply_row(None), None);
    assert_eq!(
        serving.demote_for_room_in(serving.slot_lo, serving.slot_hi, |_| true),
        None
    );
    assert_eq!(slot_at_span(&serving, PAGE), pinned);
    assert_eq!(serving.overflow_gauge().unwrap().evicted_exact, 0);
    let reply = run_handle_request_raw(
        &mut serving,
        "DELETE",
        "/v1/continuations/virtual-leaf",
        Vec::new(),
        "",
    );
    assert!(reply.starts_with("HTTP/1.1 200 OK\r\n"), "{reply}");
    assert!(serving
        .demote_for_room_in(serving.slot_lo, serving.slot_hi, |_| true)
        .is_some());
    assert_eq!(serving.overflow_gauge().unwrap().evicted_exact, 1);
}

/// A pinned Brain Anchor leaf protects its own hot snapshot row AND its full
/// `parent_slot()` ancestor lineage from hot-VRAM -> `SnapshotOverflow`
/// demotion, while an unrelated unpinned sibling still demotes normally.
#[test]
fn pinned_brain_anchor_lineage_survives_hot_to_overflow_demotion() {
    let (mut serving, _base, model) = tier_serving(4, 8, true);
    let (a_root, _) = store_chain_entry(&mut serving, &prompt(PAGE), None, 16);
    let (a_leaf, _) = store_chain_entry(&mut serving, &prompt(2 * PAGE), Some(a_root), 16);
    let b_tokens: Vec<u32> = (10_000..10_000 + PAGE as u32).collect();
    let (b_root, _) = store_chain_entry(&mut serving, &b_tokens, None, 16);
    for row in [a_root, a_leaf, b_root] {
        model.fill_pool_row(row, SALT);
    }

    // Pin the leaf of chain A through the real HTTP continuation route: its
    // pin key matches only `a_leaf`, so protecting `a_root` exercises the
    // ancestor-lineage walk.
    let reply = run_handle_request_raw(
        &mut serving,
        "POST",
        "/v1/continuations",
        serde_json::to_vec(&serde_json::json!({
            "name": "pinned-leaf",
            "messages": [{"role": "user", "content": "anchor"}],
            "pinned": true,
            "pin_token_ids": prompt(2 * PAGE),
        }))
        .unwrap(),
        "",
    );
    assert!(
        reply.starts_with("HTTP/1.1 201 Created\r\n"),
        "got: {reply}"
    );
    assert_eq!(response_body(&reply)["pinned"], true);

    // The full hot ring demotes only the unpinned sibling `b_root`; the pinned
    // leaf and its ancestor root both stay on physical hot rows.
    let granted = force_demotion(&mut serving, &(5_000_000..5_000_600).collect::<Vec<u32>>());
    release_probe_row(&mut serving, granted);
    assert!(
        serving
            .cached
            .iter()
            .any(|entry| entry.slot == a_leaf && !serving.overflow_virtual(entry.slot)),
        "pinned leaf must remain in the hot ring"
    );
    assert!(
        serving
            .cached
            .iter()
            .any(|entry| entry.slot == a_root && !serving.overflow_virtual(entry.slot)),
        "pinned leaf's ancestor root must remain in the hot ring"
    );
    assert!(serving.cached.iter().all(|entry| entry.slot != b_root));
    assert_eq!(
        serving
            .cached
            .iter()
            .filter(|entry| serving.overflow_virtual(entry.slot))
            .count(),
        1,
        "exactly the unpinned sibling demoted into the overflow tier"
    );
    assert_eq!(serving.overflow_gauge().expect("the tier").demotions, 1);
}

/// With every hot entry covered by one pinned anchor (the tip and all its
/// ancestors), demotion refuses instead of moving a protected checkpoint;
/// deleting the continuation unpins the chain and re-enables demotion.
#[test]
fn pinned_only_hot_ring_refuses_demotion_until_unpinned() {
    let (mut serving, _base, _model) = tier_serving(4, 8, true);
    let (head, root, exact) = chain_below_head(&mut serving, 400);
    let reply = run_handle_request_raw(
        &mut serving,
        "POST",
        "/v1/continuations",
        serde_json::to_vec(&serde_json::json!({
            "name": "pinned-tip",
            "messages": [{"role": "user", "content": "anchor"}],
            "pinned": true,
            "pin_token_ids": prompt(400),
        }))
        .unwrap(),
        "",
    );
    assert!(
        reply.starts_with("HTTP/1.1 201 Created\r\n"),
        "got: {reply}"
    );
    assert_eq!(
        serving.demote_for_room_in(serving.slot_lo, serving.slot_hi, |_| true),
        None,
        "a fully pinned chain must not demote out of hot VRAM"
    );
    assert!(serving
        .cached
        .iter()
        .all(|entry| !serving.overflow_virtual(entry.slot)));
    assert!(
        serving.cached.iter().any(|entry| entry.slot == head)
            && serving.cached.iter().any(|entry| entry.slot == root)
            && serving.cached.iter().any(|entry| entry.slot == exact),
        "the whole pinned chain stays on its hot rows"
    );

    let del = run_handle_request_raw(
        &mut serving,
        "DELETE",
        "/v1/continuations/pinned-tip",
        Vec::new(),
        "",
    );
    assert!(del.starts_with("HTTP/1.1 200 OK\r\n"), "got: {del}");
    assert!(
        serving
            .demote_for_room_in(serving.slot_lo, serving.slot_hi, |_| true)
            .is_some(),
        "after unpinning, the LRU hot row demotes again"
    );
    assert_eq!(
        serving
            .cached
            .iter()
            .filter(|entry| serving.overflow_virtual(entry.slot))
            .count(),
        1
    );
}

/// Regression: when a virtual overflow hit arrives with `snapshot_slot == 0`
/// ("no snapshot row granted") or a negative sentinel, `stage_overflow_restore`
/// must degrade fail-closed to a full prefill (`prefix_len = 0`) instead of
/// copying into live row `0` (`RowAt::Pool(0)`) and staging `prefix_slot = 0`.
#[test]
fn stage_overflow_restore_rejects_zero_and_negative_destination_without_clobbering_row_zero() {
    let (mut serving, base, model) = tier_serving(2, 4, true);
    let (head, _) = store_chain_entry(&mut serving, &prompt(PAGE), None, 16);
    model.fill_pool_row(head, SALT);
    // Demote `head` into the overflow tier so it holds a virtual slot.
    serving.demote_for_room();
    let tier_slot = serving
        .cached
        .iter()
        .find(|entry| serving.overflow_virtual(entry.slot))
        .expect("head demoted into overflow tier")
        .slot;
    assert_ne!(
        model.tier_row(tier_slot, base),
        vec![0xA5; ROW_BYTES as usize]
    );
    // Sentinel pattern in live row 0 must survive completely untouched.
    model.fill_pool_row(0, 0xA5);
    let row0_before = model.pool_row(0);

    for bad_dst in [0i64, -1i64] {
        let mut resume = crate::contract_stage::Resume {
            prefix_len: PAGE,
            prefix_slot: tier_slot,
            snapshot_slot: bad_dst,
            generation: 1,
            page_base: 0,
        };
        serving.stage_overflow_restore(&mut resume);
        assert_eq!(
            resume.prefix_len, 0,
            "destination={bad_dst} must degrade virtual restore fail-closed to full prefill"
        );
        assert_eq!(
            resume.prefix_slot, tier_slot,
            "destination={bad_dst} must not rewrite prefix_slot to {bad_dst}"
        );
        assert_eq!(
            model.pool_row(0),
            row0_before,
            "destination={bad_dst} must never clobber live RowAt::Pool(0)"
        );
        let gauge = serving.overflow_gauge().expect("overflow tier present");
        assert_eq!(gauge.restores_exact, 0);
        assert_eq!(gauge.restores_reply, 0);
    }
}
