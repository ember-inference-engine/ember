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

    assert_eq!(serving.reply_row(), None, "no row for a reply leaf");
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
        serving.reply_row(),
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
    assert_eq!(serving.reply_row(), None, "no row for a reply leaf");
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
