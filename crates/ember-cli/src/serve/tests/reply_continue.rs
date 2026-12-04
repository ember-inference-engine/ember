use super::exact_resume::{admit, declare_resume_graph, spans};
use super::*;
use crate::serve::reply_continue::normalise_replayed_replies;
use serde_json::json;

const PAGE: usize = 128;
const BUDGET: u32 = 8;
/// Ring rows: one per stored turn plus the reply leaves and the hits'
/// destinations.
const ROWS: i64 = 32;

/// The synthetic-token boot of the cache tests: an MTP continuation fixture
/// with the restore and resume rungs `--exact-continue` needs, and
/// `--reply-continue` on. `capacity` names the page budget the stores see.
fn reply_cache_serving(capacity_pages: Option<u64>) -> Serving {
    let mut serving = continuation_hit_serving(PAGE, ROWS);
    declare_restore_graph(&mut serving);
    declare_resume_graph(&mut serving);
    // The fixture's 4096-token context and 64-page cache hold no chain of
    // real-agent turns; the pool's 256 pages do.
    serving.max_tokens = 32_768;
    serving
        .prefix_boot
        .as_mut()
        .expect("prefix boot")
        .capacity_pages = capacity_pages;
    serving
}

/// The boot with every `--reply-continue` flag: it needs everything
/// `--exact-continue` needs (`full_hit_allowed`) plus a speculative boot.
pub(super) fn reply_continue_serving() -> Serving {
    let mut serving = reply_cache_serving(Some(256));
    serving.exact_resume = true;
    serving.exact_continue = true;
    serving.reply_continue = true;
    serving
}

pub(super) fn prompt(len: usize) -> Vec<u32> {
    (0..len as u32).collect()
}

pub(super) fn lease(serving: &Serving, pages: usize) -> ember_core::PageLease {
    serving
        .kv_pool
        .as_ref()
        .expect("pool")
        .lease(pages)
        .expect("the request window")
}

fn window_pages(prompt_len: usize) -> usize {
    crate::serve::kv_boot::page_count_for(PAGE, prompt_len, BUDGET)
}

/// The slot of the resident entry at `span`.
fn slot_at(serving: &Serving, span: usize) -> i64 {
    serving
        .cached
        .iter()
        .find(|entry| entry.key.span() == span)
        .unwrap_or_else(|| panic!("an entry at {span}: {:?}", spans(serving)))
        .slot
}

/// Store one exact-span chain entry directly, the way a finished lane's
/// finalizer does: `tokens` continue `parent`'s span (a fresh chain head when
/// `None`), the entry owns only the whole pages past the parent, funded by a
/// fresh suffix lease, and the row is a speculative row. `budget` is the
/// per-conversation checkpoint budget the store enforces. Returns the new
/// slot and the slots the store retired.
pub(super) fn store_chain_entry(
    serving: &mut Serving,
    tokens: &[u32],
    parent: Option<i64>,
    budget: usize,
) -> (i64, Vec<i64>) {
    let render = prefix_render(false, &serving.render);
    let key = serving
        .prefix_boot
        .as_ref()
        .expect("prefix boot")
        .key(tokens.to_vec(), render);
    let capacity = serving
        .prefix_boot
        .as_ref()
        .expect("prefix boot")
        .capacity_pages;
    let now_ms = serving.cache_now_ms();
    let parent_pages = parent.map_or(0, |slot| {
        serving
            .cached
            .iter()
            .find(|entry| entry.slot == slot)
            .unwrap_or_else(|| panic!("the parent {slot} is resident"))
            .stored_pages
    });
    let whole = tokens.len() / PAGE;
    let owned = whole - parent_pages;
    // One spare page keeps the zero-owned case (`lease(0)`) out of the pool.
    let mut suffix = lease(serving, owned + 1);
    let mut page_ids = parent.map_or(Vec::new(), |slot| {
        serving
            .cached
            .iter()
            .find(|entry| entry.slot == slot)
            .expect("the parent is resident")
            .pages
            .clone()
    });
    page_ids.extend(suffix.pages().iter().take(owned).map(|page| *page as i32));
    let row = (serving.slot_lo..=serving.slot_hi)
        .find(|row| {
            !serving.cached.iter().any(|entry| entry.slot == *row)
                && !serving.reserved_snapshots.contains(row)
        })
        .expect("a free ring row");
    let mut released = Vec::new();
    let outcome = insert_checkpoint_releasing(
        &mut serving.cached,
        serving.page_tokens,
        capacity,
        now_ms,
        key,
        row,
        parent,
        0,
        page_ids,
        Some(&mut suffix),
        0,
        whole,
        StateArm::Speculative,
        budget,
        &mut serving.prefix_seq,
        &mut serving.prefix_hook,
        &mut released,
    );
    let retired = released.iter().map(|entry| entry.slot).collect();
    serving.clear_released_entries(released);
    assert_eq!(
        outcome,
        StoreOutcome::Stored,
        "the chain entry at {} stores",
        tokens.len()
    );
    (row, retired)
}

/// Publish one finished turn's decode-end reply row the way `publish_lane_reply`
/// does without the device snapshot: the plan (its key and exact-P parent),
/// the stale retirement, a fresh ring row and the store itself, taking the
/// reply's tail pages out of the lane's `lease`. Returns the leaf's slot.
pub(super) fn publish_reply(
    serving: &mut Serving,
    prompt: &[u32],
    reply: &[u32],
    lane_pages: &[i32],
    lease: &mut ember_core::PageLease,
) -> i64 {
    let turn = crate::serve::reply_continue::ReplyTurn {
        prompt,
        reply,
        reasoning_expected: false,
        page_base: 0,
        pages: lane_pages,
    };
    let plan = serving
        .reply_plan(&turn)
        .expect("the exact-P entry parents the reply row");
    // `ReplyPlan` keeps its facts private; the parent is the resident
    // speculative chain checkpoint at the prompt's span, the entry
    // `reply_plan` just matched.
    let parent = serving
        .cached
        .iter()
        .find(|entry| {
            entry.in_chain()
                && !entry.poisoned
                && entry.lease.is_some()
                && entry.arm == StateArm::Speculative
                && entry.key.span() == prompt.len()
        })
        .expect("the exact-P parent is resident")
        .slot;
    let stale = crate::serve::reply_continue::stale_reply_leaves(&serving.cached, parent);
    serving.retire_reply_slots(&stale, "superseded");
    let row = serving.reply_row().expect("a ring row for the reply leaf");
    serving
        .store_reply_row(row, &turn, plan, Some(lease))
        .unwrap_or_else(|reason| panic!("the reply leaf stores: {reason}"));
    row
}

#[test]
fn replayed_tool_call_replies_normalise_exactly_once() {
    let message = |role: &str, content: &str, calls: usize| ember_core::Message {
        role: role.into(),
        content: content.into(),
        reasoning: None,
        tool_calls: (0..calls)
            .map(|call| ember_core::chat::ToolCallMessage {
                id: Some(format!("call-{call}")),
                name: "bash".into(),
                arguments: json!({"command": "true"}),
            })
            .collect(),
        tool_call_id: None,
    };
    let mut messages = vec![
        message("system", "preamble\n\n", 0),
        message("user", ".\n\n", 0),
        message("tool", ".\n\n", 0),
        // Assistant turns with calls: the two recorded rewrites.
        message("assistant", ".", 2),
        message("assistant", "done.\n\n", 1),
        message("assistant", "done.\n\n\n\n", 1),
        // Assistant turns without calls have no placeholder or separator.
        message("assistant", ".", 0),
        message("assistant", "text\n\n", 0),
    ];
    let expected = [
        "preamble\n\n",
        ".\n\n",
        ".\n\n",
        "",
        "done.",
        "done.\n\n",
        ".",
        "text\n\n",
    ];
    assert_eq!(
        normalise_replayed_replies(&mut messages),
        3,
        "only the tool-call assistant turns change"
    );
    for (message, expected) in messages.iter().zip(expected) {
        assert_eq!(message.content, expected);
    }
    assert_eq!(
        normalise_replayed_replies(&mut messages),
        1,
        "a once-stripped separator strips again: replays feed the recorded \
         content, never the rewrite"
    );
    assert_eq!(
        messages[4].content, "done.",
        "the recorded double separator"
    );
}

/// The store cycle: after a speculative turn stores its exact prompt end P,
/// `reply_plan` + `reply_row` + `store_reply_row` keep the decode end P + G − 1
/// as a reply leaf whose parent is that exact-P entry; the next turn that
/// re-renders the reply admits at the decode end (its partial page included,
/// through the production admission), a next turn that diverges inside the
/// reply admits at P (the exact-P fallback), and the turn that continues the
/// leaf stores its own exact end under it, clearing the reply flag.
#[test]
fn a_reply_leaf_restores_the_decode_end_and_falls_back_to_exact_p() {
    let mut serving = reply_continue_serving();
    assert!(
        serving.reply_continue_allowed(),
        "the boot allows reply rows"
    );

    // Turn 1: a fresh speculative lane checkpoints its exact prompt end.
    let p_len = 300;
    let p = prompt(p_len);
    let session = synthetic_span(p_len, PAGE);
    let store = serving.mtp_store_boundary(p_len, session, 0, serving.prefix_exact(true));
    assert_eq!(store, p_len, "a fresh turn with evidence checkpoints P");
    let total = window_pages(p_len);
    let mut lane = lease(&serving, total);
    let lane_pages: Vec<i32> = lane.pages().iter().map(|page| *page as i32).collect();
    assert!(
        serving.prefix_store(
            &p,
            store,
            session,
            false,
            1,
            0,
            &lane_pages,
            Some(&mut lane),
            total,
            StateArm::Speculative,
            &[],
            false,
        ),
        "the fresh store at {store}"
    );
    let parent = slot_at(&serving, p_len);
    let parent_entry = serving
        .cached
        .iter()
        .find(|entry| entry.slot == parent)
        .unwrap();
    assert_eq!(
        parent_entry.arm,
        StateArm::Speculative,
        "a speculative lane"
    );
    assert_eq!(parent_entry.stored_pages, p_len / PAGE);

    // The finished lane's decode end: the reply row the finalizer publishes.
    let fed = 100;
    let g: Vec<u32> = (1_000_000..1_000_000 + fed as u32).collect();
    let row = publish_reply(&mut serving, &p, &g, &lane_pages, &mut lane);
    let leaf = serving
        .cached
        .iter()
        .find(|entry| entry.slot == row)
        .unwrap();
    assert_eq!(leaf.key.span(), p_len + fed, "the leaf holds P + G − 1");
    assert_eq!(leaf.parent_slot(), Some(parent), "under the exact-P entry");
    assert!(leaf.is_reply(), "a decode-end reply leaf");
    assert_eq!(leaf.arm, StateArm::Speculative);
    assert_eq!(
        (
            serving.metrics.reply_rows_stored,
            serving.metrics.reply_tokens_stored
        ),
        (1, fed as u64),
        "the metrics name the row and its reply tokens"
    );

    // A next turn that re-renders the reply restores the decode end whole,
    // partial page included.
    let mut continuing = p.clone();
    continuing.extend_from_slice(&g);
    let fresh: Vec<u32> = (2_000_000..2_000_060).collect();
    continuing.extend_from_slice(&fresh);
    let admission = admit(&mut serving, &continuing);
    assert_eq!(
        admission.resume.prefix_len,
        p_len + fed,
        "the next turn restores the decode end ({} tokens, partial page included)",
        p_len + fed
    );
    serving.release_prefix(admission.resume.prefix_slot);

    // A next turn that re-renders the reply differently falls back to P.
    let mut diverging = p.clone();
    let rewrite: Vec<u32> = (3_000_000..3_000_000 + fed as u32).collect();
    diverging.extend_from_slice(&rewrite);
    diverging.extend_from_slice(&fresh);
    let admission = admit(&mut serving, &diverging);
    assert_eq!(
        admission.resume.prefix_len, p_len,
        "a reply the next turn does not reproduce restores the exact-P entry"
    );
    serving.release_prefix(admission.resume.prefix_slot);

    // The continuing turn stores its own exact end under the reply leaf, and
    // the leaf folds into it once the hit's pin is returned.
    let admission = admit(&mut serving, &continuing);
    assert_eq!(admission.resume.prefix_len, p_len + fed);
    let prefix_len = admission.resume.prefix_len;
    let next_session = synthetic_span(continuing.len(), PAGE);
    let next_store = serving.mtp_store_boundary(
        continuing.len(),
        next_session,
        prefix_len,
        serving.prefix_exact(true),
    );
    assert_eq!(next_store, continuing.len(), "the hit checkpoints its end");
    let mut suffix = lease(&serving, window_pages(continuing.len()) - prefix_len / PAGE);
    let mut hit_pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == admission.resume.prefix_slot)
        .unwrap()
        .pages
        .clone();
    hit_pages.extend(suffix.pages().iter().map(|page| *page as i32));
    serving.prefix_finish_hit_session(
        admission.ticket,
        prefix_len,
        admission.resume.prefix_slot,
        admission.resume.snapshot_slot,
        &continuing,
        next_store,
        next_session,
        &hit_pages,
        Some(&mut suffix),
        false,
        false,
        StateArm::Speculative,
    );
    assert!(
        !serving.cached.iter().any(|entry| entry.is_reply()),
        "a continued reply leaf is no reply leaf"
    );
    assert_eq!(
        spans(&serving),
        [p_len, continuing.len()],
        "one chain: P, then the next exact end; the decode end folded into it"
    );
    assert_eq!(
        serving
            .cached
            .iter()
            .find(|entry| entry.key.span() == continuing.len())
            .and_then(|entry| entry.parent_slot()),
        Some(parent),
        "the next exact end hangs from the exact-P entry"
    );
    assert!(
        !serving.cached.iter().any(|entry| entry.slot == row),
        "the folded leaf's row is free"
    );
    assert_eq!(
        (
            serving.metrics.reply_rows_taken_over,
            serving.metrics.reply_rows_folded
        ),
        (0, 1),
        "a head parent stays (the takeover's head rule); the leaf folds at finish"
    );
    let hook = serving.prefix_hook.metrics();
    assert_eq!(
        (
            hook.reply_evictions.values().sum::<u64>(),
            hook.reply_released
        ),
        (0, 0),
        "a folded leaf is no reply eviction"
    );
    let admission = admit(&mut serving, &continuing);
    assert_eq!(
        admission.resume.prefix_len,
        continuing.len(),
        "a replay of the next turn restores its exact end"
    );
    serving.release_prefix(admission.resume.prefix_slot);
}

/// One chain of turn checkpoints below a shared head: the head (one page),
/// the branch root (two pages) and the exact end `P` at `p_len`. Returns the
/// three slots.
pub(super) fn chain_below_head(serving: &mut Serving, p_len: usize) -> (i64, i64, i64) {
    let (head, _) = store_chain_entry(serving, &prompt(PAGE), None, 16);
    let (root, _) = store_chain_entry(serving, &prompt(2 * PAGE), Some(head), 16);
    let (exact, _) = store_chain_entry(serving, &prompt(p_len), Some(root), 16);
    (head, root, exact)
}

/// Finish a hit admitted at `admission` for `ids` the way the finalizer does:
/// the lane's window is the source's pages and a fresh suffix lease, and the
/// turn checkpoints its own exact end.
pub(super) fn finish_hit(serving: &mut Serving, admission: &PrefixAdmission, ids: &[u32]) {
    let prefix_len = admission.resume.prefix_len;
    let session = synthetic_span(ids.len(), PAGE);
    let store =
        serving.mtp_store_boundary(ids.len(), session, prefix_len, serving.prefix_exact(true));
    assert_eq!(store, ids.len(), "the hit checkpoints its end");
    let mut suffix = lease(serving, window_pages(ids.len()) - prefix_len / PAGE);
    let mut pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == admission.resume.prefix_slot)
        .expect("the hit's source is resident")
        .pages
        .clone();
    pages.extend(suffix.pages().iter().map(|page| *page as i32));
    serving.prefix_finish_hit_session(
        admission.ticket,
        prefix_len,
        admission.resume.prefix_slot,
        admission.resume.snapshot_slot,
        ids,
        store,
        session,
        &pages,
        Some(&mut suffix),
        false,
        false,
        StateArm::Speculative,
    );
}

/// Hold every free ring row for live requests, so the ring is full.
pub(super) fn fill_ring(serving: &mut Serving) {
    let free: Vec<i64> = (serving.slot_lo..=serving.slot_hi)
        .filter(|row| !serving.cached.iter().any(|entry| entry.slot == *row))
        .collect();
    serving.reserved_snapshots.extend(free);
}

/// A conversation below the shared head with its exact end P (400 tokens)
/// and a 200-token reply leaf, and the next turn that continues it.
/// Returns `(serving, root, leaf, continuing)`.
fn continued_reply() -> (Serving, i64, i64, Vec<u32>) {
    let mut serving = reply_continue_serving();
    let p = prompt(400);
    let (_, root, exact) = chain_below_head(&mut serving, p.len());
    let mut lane = lease(&serving, 2);
    let mut lane_pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == exact)
        .expect("P is resident")
        .pages
        .clone();
    lane_pages.extend(lane.pages().iter().map(|page| *page as i32));
    let g: Vec<u32> = (1_000_000..1_000_200).collect();
    let leaf = publish_reply(&mut serving, &p, &g, &lane_pages, &mut lane);
    let mut continuing = p;
    continuing.extend_from_slice(&g);
    continuing.extend(2_000_000..2_000_060);
    (serving, root, leaf, continuing)
}

/// A continued reply costs no row: on a full ring the turn admitted from the
/// reply leaf merges the exact end the leaf extends into it before it takes
/// its own destination row, so during the turn the conversation holds the
/// source and the destination, the rows `--exact-continue` holds. The leaf is
/// then the conversation's exact boundary at P + G − 1, the turn's exact end
/// hangs from it, and nothing folds or evicts.
#[test]
fn a_continued_reply_leaf_takes_over_its_exact_parents_row() {
    let (mut serving, root, leaf, continuing) = continued_reply();
    let (p_len, fed) = (400, 200);
    fill_ring(&mut serving);
    let rows_before = serving.cached.len();
    let free_before = serving.kv_pool.as_ref().expect("pool").free_pages();

    let admission = admit(&mut serving, &continuing);
    assert_eq!(
        admission.resume.prefix_slot, leaf,
        "the hit restores the leaf"
    );
    assert_eq!(admission.resume.prefix_len, p_len + fed);
    assert_eq!(serving.metrics.reply_rows_taken_over, 1);
    assert_eq!(
        serving.cached.len(),
        rows_before - 1,
        "P merged into the leaf at admission"
    );
    let taken = serving
        .cached
        .iter()
        .find(|entry| entry.slot == leaf)
        .expect("the leaf is resident");
    assert!(!taken.is_reply(), "the leaf is an exact boundary now");
    assert_eq!(taken.parent_slot(), Some(root), "under P's parent");
    assert_eq!(
        serving.kv_pool.as_ref().expect("pool").free_pages(),
        free_before,
        "no page moved: the leaf's lease absorbed P's"
    );

    finish_hit(&mut serving, &admission, &continuing);
    assert_eq!(
        spans(&serving),
        [PAGE, 2 * PAGE, p_len + fed, continuing.len()],
        "the chain keeps the decode end and the next exact end"
    );
    assert_eq!(
        serving
            .cached
            .iter()
            .find(|entry| entry.key.span() == continuing.len())
            .and_then(|entry| entry.parent_slot()),
        Some(leaf)
    );
    assert_eq!(serving.metrics.reply_rows_folded, 0, "nothing left to fold");
    let hook = serving.prefix_hook.metrics();
    assert_eq!(
        (
            hook.reply_evictions.values().sum::<u64>(),
            hook.reply_released
        ),
        (0, 0),
        "a takeover is no reply eviction"
    );
    // A replay of either turn still restores a boundary in the chain: the
    // continued turn its exact end, the first turn's prompt the branch root.
    let replay = admit(&mut serving, &continuing);
    assert_eq!(replay.resume.prefix_len, continuing.len());
    serving.release_prefix(replay.resume.prefix_slot);
}

/// While the ring has a free row the continued leaf keeps its parent: the
/// extra row costs no other entry anything, the leaf folds into the turn's
/// exact end at finish, and a re-send of the first turn still restores its
/// exact end P.
#[test]
fn a_free_row_keeps_the_exact_end_and_the_reply_folds() {
    let (mut serving, _, leaf, continuing) = continued_reply();
    let p = prompt(400);
    let admission = admit(&mut serving, &continuing);
    assert_eq!(admission.resume.prefix_slot, leaf);
    assert_eq!(serving.metrics.reply_rows_taken_over, 0, "P stays");
    finish_hit(&mut serving, &admission, &continuing);
    assert_eq!(serving.metrics.reply_rows_folded, 1);
    assert_eq!(spans(&serving), [PAGE, 2 * PAGE, p.len(), continuing.len()]);
    let resend = admit(&mut serving, &p);
    assert_eq!(resend.resume.prefix_len, p.len());
    serving.release_prefix(resend.resume.prefix_slot);
}

/// The takeover keeps a boundary a later request may need: with the branch
/// root as the leaf's parent (a ladder's warm pass replays first turns) the
/// parent stays and the leaf folds into the turn's exact end at finish.
#[test]
fn a_branch_root_parent_stays_and_the_reply_folds_at_finish() {
    let mut serving = reply_continue_serving();
    let (head, _) = store_chain_entry(&mut serving, &prompt(PAGE), None, 16);
    let p_len = 300;
    let p = prompt(p_len);
    let (root, _) = store_chain_entry(&mut serving, &p, Some(head), 16);
    let root_pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == root)
        .expect("the root is resident")
        .pages
        .clone();
    let mut lane = lease(&serving, 2);
    let mut lane_pages = root_pages;
    lane_pages.extend(lane.pages().iter().map(|page| *page as i32));
    let g: Vec<u32> = (1_000_000..1_000_200).collect();
    let leaf = publish_reply(&mut serving, &p, &g, &lane_pages, &mut lane);
    let mut continuing = p.clone();
    continuing.extend_from_slice(&g);
    continuing.extend(2_000_000..2_000_060);
    let admission = admit(&mut serving, &continuing);
    assert_eq!(admission.resume.prefix_slot, leaf);
    assert_eq!(serving.metrics.reply_rows_taken_over, 0, "the root stays");
    finish_hit(&mut serving, &admission, &continuing);
    assert_eq!(serving.metrics.reply_rows_folded, 1);
    assert_eq!(spans(&serving), [PAGE, p_len, continuing.len()]);
    assert!(!serving.cached.iter().any(|entry| entry.slot == leaf));
}

/// Every reply leaf that leaves the cache is named by the path that took it,
/// and the named paths sum to the leaves released.
#[test]
fn reply_evictions_name_their_path() {
    let mut serving = reply_continue_serving();
    let p_len = 400;
    let p = prompt(p_len);
    let (_, _, exact) = chain_below_head(&mut serving, p_len);
    let exact_pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == exact)
        .expect("P is resident")
        .pages
        .clone();
    let reply_lane = |serving: &Serving| {
        let lane = lease(serving, 2);
        let mut pages = exact_pages.clone();
        pages.extend(lane.pages().iter().map(|page| *page as i32));
        (lane, pages)
    };
    let (mut lane, pages) = reply_lane(&serving);
    let g: Vec<u32> = (1_000_000..1_000_200).collect();
    let first = publish_reply(&mut serving, &p, &g, &pages, &mut lane);
    // The same turn finishes again with another reply: the first leaf is
    // superseded.
    let (mut lane, pages) = reply_lane(&serving);
    let g: Vec<u32> = (3_000_000..3_000_200).collect();
    let second = publish_reply(&mut serving, &p, &g, &pages, &mut lane);
    assert!(!serving.cached.iter().any(|entry| entry.slot == first));
    serving.invalidate_prefix_entry(second, "a refused restore");
    assert!(!serving.cached.iter().any(|entry| entry.slot == second));
    let hook = serving.prefix_hook.metrics();
    assert_eq!(
        hook.reply_evictions,
        [("invalidated", 1), ("superseded", 1)]
            .into_iter()
            .collect(),
    );
    assert_eq!(hook.reply_released, 2, "every named leaf was released");
}

/// Under pressure the reply leaf is the first victim, ahead of an older exact
/// leaf: the idle-victim order, the per-conversation budget's retirement and
/// the page-capacity eviction all rank it first.
#[test]
fn reply_leaves_retire_first_under_every_pressure() {
    // The idle victim: an older exact leaf loses to a newer reply leaf.
    let mut serving = reply_continue_serving();
    let p = prompt(300);
    let (head, _) = store_chain_entry(&mut serving, &p, None, 16);
    let older: Vec<u32> = p.iter().copied().chain(4_000_000..4_000_170).collect();
    let (exact, _) = store_chain_entry(&mut serving, &older, Some(head), 16);
    let reply: Vec<u32> = (1_000_000..1_000_100).collect();
    let mut leaf_lease = lease(&serving, 2);
    let mut lane_pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == head)
        .unwrap()
        .pages
        .clone();
    lane_pages.extend(leaf_lease.pages().iter().map(|page| *page as i32));
    let leaf = publish_reply(&mut serving, &p, &reply, &lane_pages, &mut leaf_lease);
    let victim = crate::serve::cache::idle_victim_index(&serving.cached, 0)
        .map(|index| serving.cached[index].slot);
    assert_eq!(
        victim,
        Some(leaf),
        "the reply leaf goes before the exact leaf"
    );
    assert_ne!(victim, Some(exact));
    assert!(
        serving
            .cached
            .iter()
            .find(|entry| entry.slot == exact)
            .is_some(),
        "the older exact leaf stays"
    );

    // The per-conversation budget: a new child retires the branch's reply leaf
    // before its older exact leaf.
    let mut serving = reply_cache_serving(Some(256));
    let head_tokens = prompt(256);
    let (head, _) = store_chain_entry(&mut serving, &head_tokens, None, 16);
    let branch: Vec<u32> = head_tokens
        .iter()
        .copied()
        .chain(5_000_000..5_000_064)
        .collect();
    let (branch_entry, _) = store_chain_entry(&mut serving, &branch, Some(head), 16);
    let older: Vec<u32> = branch.iter().copied().chain(4_000_000..4_000_140).collect();
    let (exact, _) = store_chain_entry(&mut serving, &older, Some(branch_entry), 16);
    let reply: Vec<u32> = (1_000_000..1_000_100).collect();
    let mut leaf_lease = lease(&serving, 2);
    let mut lane_pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == branch_entry)
        .unwrap()
        .pages
        .clone();
    lane_pages.extend(leaf_lease.pages().iter().map(|page| *page as i32));
    let leaf = publish_reply(&mut serving, &branch, &reply, &lane_pages, &mut leaf_lease);
    let newer: Vec<u32> = branch.iter().copied().chain(6_000_000..6_000_180).collect();
    let budget = 3;
    let (_, retired) = store_chain_entry(&mut serving, &newer, Some(branch_entry), budget);
    assert_eq!(
        retired,
        [leaf],
        "the budget retires the reply leaf, not the older exact leaf at {exact}"
    );

    // The page capacity: a store over the budget displaces the reply leaf
    // first, keeping the older exact leaf.
    let mut serving = reply_cache_serving(Some(4));
    let head_tokens = prompt(256);
    let (head, _) = store_chain_entry(&mut serving, &head_tokens, None, 16);
    let branch: Vec<u32> = head_tokens
        .iter()
        .copied()
        .chain(5_000_000..5_000_064)
        .collect();
    let (branch_entry, _) = store_chain_entry(&mut serving, &branch, Some(head), 16);
    let older: Vec<u32> = branch.iter().copied().chain(4_000_000..4_000_140).collect();
    let (exact, _) = store_chain_entry(&mut serving, &older, Some(branch_entry), 16);
    let reply: Vec<u32> = (1_000_000..1_000_100).collect();
    let mut leaf_lease = lease(&serving, 2);
    let mut lane_pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == branch_entry)
        .unwrap()
        .pages
        .clone();
    lane_pages.extend(leaf_lease.pages().iter().map(|page| *page as i32));
    let leaf = publish_reply(&mut serving, &branch, &reply, &lane_pages, &mut leaf_lease);
    let over: Vec<u32> = branch.iter().copied().chain(6_000_000..6_000_180).collect();
    let (_, evicted) = store_chain_entry(&mut serving, &over, Some(branch_entry), 16);
    assert_eq!(
        evicted,
        [leaf],
        "capacity displaces the reply leaf before the older exact leaf at {exact}"
    );
}

/// A row merge never folds an exact-P interior into its only child when that
/// child is a reply leaf (the interior is the fallback a diverging next turn
/// restores), while the same shape with an exact child still merges.
#[test]
fn an_exact_interior_never_merges_into_its_reply_leaf() {
    let mut serving = reply_continue_serving();
    let head_tokens = prompt(256);
    let (head, _) = store_chain_entry(&mut serving, &head_tokens, None, 16);
    // The guarded branch: head → branch root → interior → reply leaf. The
    // interior is the guarded one (a child of the head alone would be a
    // branch root and never merge).
    let root_tokens: Vec<u32> = head_tokens
        .iter()
        .copied()
        .chain(5_000_000..5_000_064)
        .collect();
    let (root, _) = store_chain_entry(&mut serving, &root_tokens, Some(head), 16);
    let interior_tokens: Vec<u32> = root_tokens
        .iter()
        .copied()
        .chain(5_100_000..5_100_064)
        .collect();
    let (interior, _) = store_chain_entry(&mut serving, &interior_tokens, Some(root), 16);
    let reply: Vec<u32> = (1_000_000..1_000_100).collect();
    let mut leaf_lease = lease(&serving, 2);
    let mut lane_pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == interior)
        .unwrap()
        .pages
        .clone();
    lane_pages.extend(leaf_lease.pages().iter().map(|page| *page as i32));
    let leaf = publish_reply(
        &mut serving,
        &interior_tokens,
        &reply,
        &lane_pages,
        &mut leaf_lease,
    );
    // The control branch: head → branch root → interior → exact leaf, stored
    // after the guarded one so the guarded interior is the older (without the
    // guard it would merge first).
    let control_root_tokens: Vec<u32> = head_tokens
        .iter()
        .copied()
        .chain(7_000_000..7_000_096)
        .collect();
    let (control_root, _) = store_chain_entry(&mut serving, &control_root_tokens, Some(head), 16);
    let control_interior_tokens: Vec<u32> = control_root_tokens
        .iter()
        .copied()
        .chain(7_100_000..7_100_096)
        .collect();
    let (control_interior, _) = store_chain_entry(
        &mut serving,
        &control_interior_tokens,
        Some(control_root),
        16,
    );
    let control_leaf_tokens: Vec<u32> = control_interior_tokens
        .iter()
        .copied()
        .chain(8_000_000..8_000_052)
        .collect();
    let (control_leaf, _) = store_chain_entry(
        &mut serving,
        &control_leaf_tokens,
        Some(control_interior),
        16,
    );
    // The guarded interior is the older one, so without the guard it would
    // merge first.
    let mut released = Vec::new();
    let merged = crate::serve::cache::reclaim_interior_row(
        &mut serving.cached,
        serving.slot_lo,
        serving.slot_hi,
        &serving.reserved_snapshots,
        &mut |_| true,
        &mut released,
    );
    assert!(merged, "the control interior merges");
    assert_eq!(
        released.iter().map(|entry| entry.slot).collect::<Vec<_>>(),
        [control_interior],
        "the reply-guarded interior is not the merge victim"
    );
    serving.clear_released_entries(released);
    let mut released = Vec::new();
    assert!(
        !crate::serve::cache::reclaim_interior_row(
            &mut serving.cached,
            serving.slot_lo,
            serving.slot_hi,
            &serving.reserved_snapshots,
            &mut |_| true,
            &mut released,
        ),
        "nothing else merges: the only interior left guards a reply leaf"
    );
    assert!(released.is_empty());
    let leaf_entry = serving
        .cached
        .iter()
        .find(|entry| entry.slot == leaf)
        .unwrap();
    assert!(leaf_entry.is_reply());
    assert_eq!(
        leaf_entry.parent_slot(),
        Some(interior),
        "the guarded interior stays resident as the fallback"
    );
    assert!(
        serving
            .cached
            .iter()
            .any(|entry| entry.slot == control_leaf),
        "the control branch's leaf keeps its pages"
    );
}

/// A full ring of two conversations: head → root → mid → exact leaf (mid is
/// mergeable), stored first, and head → root2 → reply leaf; the returned
/// range is exactly the used rows. Returns `(serving, mid, exact, leaf, lo,
/// hi)`.
fn full_ring_with_a_reply() -> (Serving, i64, i64, i64, i64, i64) {
    let mut serving = reply_continue_serving();
    let head_tokens = prompt(256);
    let (head, _) = store_chain_entry(&mut serving, &head_tokens, None, 16);
    let root: Vec<u32> = head_tokens
        .iter()
        .copied()
        .chain(5_000_000..5_000_064)
        .collect();
    let (root_slot, _) = store_chain_entry(&mut serving, &root, Some(head), 16);
    let mid: Vec<u32> = root.iter().copied().chain(5_100_000..5_100_064).collect();
    let (mid_slot, _) = store_chain_entry(&mut serving, &mid, Some(root_slot), 16);
    let exact: Vec<u32> = mid.iter().copied().chain(5_200_000..5_200_064).collect();
    let (exact_slot, _) = store_chain_entry(&mut serving, &exact, Some(mid_slot), 16);
    let root2: Vec<u32> = head_tokens
        .iter()
        .copied()
        .chain(7_000_000..7_000_096)
        .collect();
    let (root2_slot, _) = store_chain_entry(&mut serving, &root2, Some(head), 16);
    let reply: Vec<u32> = (1_000_000..1_000_100).collect();
    let mut leaf_lease = lease(&serving, 2);
    let mut lane_pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == root2_slot)
        .unwrap()
        .pages
        .clone();
    lane_pages.extend(leaf_lease.pages().iter().map(|page| *page as i32));
    let leaf = publish_reply(&mut serving, &root2, &reply, &lane_pages, &mut leaf_lease);
    let rows: Vec<i64> = serving.cached.iter().map(|entry| entry.slot).collect();
    let (lo, hi) = (*rows.iter().min().unwrap(), *rows.iter().max().unwrap());
    assert_eq!(
        hi - lo + 1,
        rows.len() as i64,
        "the range is exactly the used rows"
    );
    (serving, mid_slot, exact_slot, leaf, lo, hi)
}

fn allocate_full(serving: &mut Serving, lo: i64, hi: i64) -> (Option<i64>, Vec<i64>) {
    let mut next_slot = lo;
    let mut released = Vec::new();
    let mut victims = Vec::new();
    let row = crate::serve::pages::allocate_snapshot_slot_where_releasing(
        lo,
        hi,
        &mut next_slot,
        &mut serving.cached,
        &mut serving.reserved_snapshots,
        |_| true,
        &mut released,
        &mut victims,
    );
    released.extend(victims);
    let slots = released.iter().map(|entry| entry.slot).collect();
    serving.clear_released_entries(released);
    if let Some(row) = row {
        serving.reserved_snapshots.remove(&row);
    }
    (row, slots)
}

/// A reply never costs an exact checkpoint: a full ring gives up the reply
/// leaf's row before it merges a mergeable exact interior, and a reply whose
/// pages only an exact leaf's eviction would free is refused, not stored.
#[test]
fn a_reply_never_displaces_an_exact_checkpoint() {
    let (mut serving, mid_slot, exact_slot, leaf, lo, hi) = full_ring_with_a_reply();
    assert_eq!(
        allocate_full(&mut serving, lo, hi),
        (Some(leaf), vec![leaf]),
        "the full ring gives up the reply leaf's row, no interior merges"
    );
    assert!(serving.cached.iter().any(|entry| entry.slot == mid_slot));
    assert!(serving.cached.iter().any(|entry| entry.slot == exact_slot));

    let head_tokens = prompt(256);
    let reply: Vec<u32> = (1_000_000..1_000_100).collect();
    // The page budget: head 2 + exact leaf 1 resident pages of 3; the reply
    // would own one more, which only the exact leaf's eviction frees.
    let mut serving = reply_cache_serving(Some(3));
    serving.exact_resume = true;
    serving.exact_continue = true;
    serving.reply_continue = true;
    let (head, _) = store_chain_entry(&mut serving, &head_tokens, None, 16);
    let branch: Vec<u32> = head_tokens
        .iter()
        .copied()
        .chain(5_000_000..5_000_064)
        .collect();
    let (branch_slot, _) = store_chain_entry(&mut serving, &branch, Some(head), 16);
    let older: Vec<u32> = branch.iter().copied().chain(4_000_000..4_000_140).collect();
    let (older_slot, _) = store_chain_entry(&mut serving, &older, Some(branch_slot), 16);
    let mut leaf_lease = lease(&serving, 2);
    let mut lane_pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == branch_slot)
        .unwrap()
        .pages
        .clone();
    lane_pages.extend(leaf_lease.pages().iter().map(|page| *page as i32));
    let turn = crate::serve::reply_continue::ReplyTurn {
        prompt: &branch,
        reply: &reply,
        reasoning_expected: false,
        page_base: 0,
        pages: &lane_pages,
    };
    let plan = serving.reply_plan(&turn).expect("the exact-P parent");
    let row = serving.reply_row().expect("a free ring row");
    assert_eq!(
        serving.store_reply_row(row, &turn, plan, Some(&mut leaf_lease)),
        Err("page_capacity")
    );
    assert!(
        serving.cached.iter().any(|entry| entry.slot == older_slot),
        "the exact leaf keeps its pages"
    );
    assert!(!serving.cached.iter().any(|entry| entry.is_reply()));
}

/// `stale_reply_leaves` names this conversation's earlier, non-continued reply
/// leaf (the one a new decode-end row under a deeper parent supersedes) and
/// never another conversation's leaf hanging off the shared head.
#[test]
fn stale_reply_leaves_stay_inside_their_own_conversation() {
    let mut serving = reply_continue_serving();
    let head_tokens = prompt(256);
    let (head, _) = store_chain_entry(&mut serving, &head_tokens, None, 16);

    // Session A: a turn, its reply leaf, then a next turn that diverges inside
    // that reply and stores its own exact end under the turn.
    let a: Vec<u32> = head_tokens
        .iter()
        .copied()
        .chain(1_000_000..1_000_064)
        .collect();
    let (a_turn, _) = store_chain_entry(&mut serving, &a, Some(head), 16);
    let a_reply: Vec<u32> = (2_000_000..2_000_100).collect();
    let mut a_lease = lease(&serving, 2);
    let mut a_pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == a_turn)
        .unwrap()
        .pages
        .clone();
    a_pages.extend(a_lease.pages().iter().map(|page| *page as i32));
    let a_leaf = publish_reply(&mut serving, &a, &a_reply, &a_pages, &mut a_lease);

    // Session B shares the head and keeps its own reply leaf.
    let b: Vec<u32> = head_tokens
        .iter()
        .copied()
        .chain(3_000_000..3_000_096)
        .collect();
    let (b_turn, _) = store_chain_entry(&mut serving, &b, Some(head), 16);
    let b_reply: Vec<u32> = (4_000_000..4_000_108).collect();
    let mut b_lease = lease(&serving, 2);
    let mut b_pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == b_turn)
        .unwrap()
        .pages
        .clone();
    b_pages.extend(b_lease.pages().iter().map(|page| *page as i32));
    let b_leaf = publish_reply(&mut serving, &b, &b_reply, &b_pages, &mut b_lease);

    // Session A's next turn diverges inside A's reply and checkpoints further
    // down its own branch; the reply row it would publish supersedes A's
    // earlier leaf, not B's.
    let a_next: Vec<u32> = a.iter().copied().chain(5_000_000..5_000_180).collect();
    let (a_next_entry, _) = store_chain_entry(&mut serving, &a_next, Some(a_turn), 16);
    assert_eq!(
        crate::serve::reply_continue::stale_reply_leaves(&serving.cached, a_next_entry),
        vec![a_leaf],
        "the walk stops at the shared head and keeps session B's leaf"
    );
    assert_ne!(
        crate::serve::reply_continue::stale_reply_leaves(&serving.cached, a_next_entry),
        vec![b_leaf]
    );
    // A replay of session B's own turn supersedes B's leaf: the walk from B's
    // turn sees it, the walk from A does not.
    assert_eq!(
        crate::serve::reply_continue::stale_reply_leaves(&serving.cached, b_turn),
        vec![b_leaf]
    );
    // Retiring the stale set clears the bytes and returns the pages.
    let baseline = serving.kv_pool.as_ref().expect("pool").free_pages();
    serving.retire_reply_slots(&[a_leaf], "superseded");
    assert!(
        !serving.cached.iter().any(|entry| entry.slot == a_leaf),
        "the stale leaf retired"
    );
    assert!(
        serving.cached.iter().any(|entry| entry.slot == b_leaf),
        "the other conversation's leaf stays"
    );
    assert_eq!(
        serving.kv_pool.as_ref().expect("pool").free_pages(),
        baseline + 1,
        "the retired leaf's page returns"
    );
}

#[test]
fn a_reply_row_never_displaces_a_prefix_row_that_has_been_hit() {
    // A re-send of turn k restored P exactly, so P carries a hit.
    let (mut serving, _root, leaf, continuing) = continued_reply();
    let p = prompt(400);
    let resend = admit(&mut serving, &p);
    assert_eq!(resend.resume.prefix_slot, slot_at(&serving, p.len()));
    serving.release_prefix(resend.resume.prefix_slot);
    assert!(
        serving
            .cached
            .iter()
            .find(|entry| entry.key.span() == p.len())
            .expect("P is resident")
            .was_hit(),
        "the re-send restored P"
    );
    // Another conversation's childless exact leaf, which a normal exact store
    // may evict on a full ring.
    let head = serving
        .cached
        .iter()
        .find(|entry| entry.is_head())
        .expect("the shared head")
        .slot;
    let mut other = prompt(2 * PAGE);
    other.extend(9_000_000..9_000_064);
    let (other, _) = store_chain_entry(&mut serving, &other, Some(head), 16);
    fill_ring(&mut serving);

    // The continuing turn restores the leaf, does not take the hit parent's
    // row over, and funds its destination from the other conversation's leaf.
    let admission = admit(&mut serving, &continuing);
    assert_eq!(admission.resume.prefix_slot, leaf, "the leaf restores");
    assert_eq!(serving.metrics.reply_rows_taken_over, 0, "P was hit");
    assert!(
        serving.cached.iter().any(|entry| entry.slot == leaf),
        "the leaf is resident"
    );
    assert!(
        !serving.cached.iter().any(|entry| entry.slot == other),
        "an ordinary exact leaf funded the destination row"
    );
    assert_eq!(serving.reply_row_displacements, 0);
    assert!(
        serving
            .cached
            .iter()
            .any(|entry| entry.key.span() == p.len()),
        "the hit parent P stays restorable"
    );

    // The fold is the fallback, and a re-send of turn k still restores P.
    finish_hit(&mut serving, &admission, &continuing);
    assert_eq!(serving.metrics.reply_rows_folded, 1);
    let again = admit(&mut serving, &p);
    assert_eq!(again.resume.prefix_len, p.len(), "P still restores");
    serving.release_prefix(again.resume.prefix_slot);
    assert_eq!(serving.reply_row_displacements, 0);

    // A hit older than the leaf does not block the takeover: P restored
    // before turn k's reply row existed is history `reclaim_interior_row`
    // ignores too, so the continued leaf still takes P's row on a full ring.
    let mut serving = reply_continue_serving();
    let (_, _, exact) = chain_below_head(&mut serving, p.len());
    let early = admit(&mut serving, &p);
    assert_eq!(
        early.resume.prefix_slot, exact,
        "an early re-send restores P"
    );
    serving.release_prefix(early.resume.prefix_slot);
    let mut lane = lease(&serving, 2);
    let mut lane_pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == exact)
        .expect("P is resident")
        .pages
        .clone();
    lane_pages.extend(lane.pages().iter().map(|page| *page as i32));
    let g: Vec<u32> = (1_000_000..1_000_200).collect();
    let leaf = publish_reply(&mut serving, &p, &g, &lane_pages, &mut lane);
    let mut continuing = p.clone();
    continuing.extend_from_slice(&g);
    continuing.extend(2_000_000..2_000_060);
    fill_ring(&mut serving);
    let admission = admit(&mut serving, &continuing);
    assert_eq!(admission.resume.prefix_slot, leaf, "the leaf restores");
    assert_eq!(
        serving.metrics.reply_rows_taken_over, 1,
        "P's only hit predates the leaf"
    );
    assert_eq!(serving.reply_row_displacements, 0);

    // A branch already over its budget (a continued leaf whose fold was
    // refused stays an exact boundary) refuses the reply store rather than
    // retire an exact entry for the leaf.
    let mut serving = reply_continue_serving();
    let (head, _, _) = chain_below_head(&mut serving, 3 * PAGE);
    let mut tokens = prompt(3 * PAGE);
    let mut parent = slot_at(&serving, 3 * PAGE);
    for _ in 0..14 {
        tokens.extend(6_000_000..6_000_064);
        parent = store_chain_entry(&mut serving, &tokens, Some(parent), 16).0;
    }
    // The fold-refused residue: one member over the 16-checkpoint budget.
    tokens.extend(6_100_000..6_100_064);
    parent = store_chain_entry(&mut serving, &tokens, Some(parent), 17).0;
    let reply: Vec<u32> = (3_000_000..3_000_050).collect();
    let mut lease = lease(&serving, 4);
    let mut lane_pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == parent)
        .expect("the branch tail is resident")
        .pages
        .clone();
    lane_pages.extend(lease.pages().iter().map(|page| *page as i32));
    let turn = crate::serve::reply_continue::ReplyTurn {
        prompt: &tokens,
        reply: &reply,
        reasoning_expected: false,
        page_base: 0,
        pages: &lane_pages,
    };
    let plan = serving.reply_plan(&turn).expect("the exact parent plans");
    let row = serving.reply_row().expect("a free ring row");
    assert_eq!(
        serving.store_reply_row(row, &turn, plan, Some(&mut lease)),
        Err("budget"),
        "an over-budget branch keeps no reply leaf"
    );
    assert_eq!(serving.reply_row_displacements, 0);
    let _ = head;
}

/// A spent output budget keeps the reply span its state row actually holds:
/// the row may be one token short of the published reply (the pending last
/// sample), and that prefix is still a prefix of the next turn's render. A
/// host stop string or bare device finish stores nothing, and a row that
/// reaches past the published text stores nothing (the next render cannot
/// carry that span).
#[test]
fn a_length_capped_reply_keeps_the_span_its_state_row_holds() {
    use crate::serve::reply_continue::{reply_end_keeps_row, reply_row_span};
    use ember_core::mtp::End;

    assert!(
        reply_end_keeps_row(Some(End::Length), false),
        "a spent budget is a published end"
    );
    assert!(reply_end_keeps_row(Some(End::Stop), true));
    assert!(
        !reply_end_keeps_row(Some(End::Stop), false),
        "a host stop string committed past the published text"
    );
    assert!(!reply_end_keeps_row(Some(End::Grammar), false));
    assert!(!reply_end_keeps_row(Some(End::Device), true));
    assert!(!reply_end_keeps_row(None, true));

    assert_eq!(
        reply_row_span(410, 300, 111, PAGE),
        Ok(110),
        "the pending last sample is clipped to the state row"
    );
    assert_eq!(reply_row_span(410, 300, 110, PAGE), Ok(110));
    assert_eq!(
        reply_row_span(410, 300, 109, PAGE),
        Ok(109),
        "a draft accepted past the text keeps the valid prefix"
    );
    assert_eq!(
        reply_row_span(520, 300, 200, PAGE),
        Err("snapshot_boundary"),
        "the short prefix is in the page the cursor already left"
    );
    assert_eq!(
        reply_row_span(520, 300, 212, PAGE),
        Ok(212),
        "a page-aligned prefix needs no partial page"
    );
    assert_eq!(
        reply_row_span(300, 300, 1, PAGE),
        Ok(0),
        "an admission-time length cap holds no reply token"
    );
    assert_eq!(
        reply_row_span(299, 300, 0, PAGE),
        Err("text_is_not_the_fed_reply")
    );
}

/// A row whose span is short of the device cursor still restores its
/// published prefix: the next turn re-sends three drafts the verification
/// round accepted past the terminal, restores the 100 tokens the row holds,
/// and prefills only those three plus the new message. Before the row was
/// keyed at the cursor, the whole reply was re-prefilled.
#[test]
fn a_row_short_of_the_device_cursor_restores_its_published_prefix() {
    let mut serving = reply_continue_serving();
    let p_len = 300;
    let p = prompt(p_len);
    let session = synthetic_span(p_len, PAGE);
    let store = serving.mtp_store_boundary(p_len, session, 0, serving.prefix_exact(true));
    assert_eq!(store, p_len, "a fresh turn with evidence checkpoints P");
    let total = window_pages(p_len);
    let mut lane = lease(&serving, total);
    let lane_pages: Vec<i32> = lane.pages().iter().map(|page| *page as i32).collect();
    assert!(
        serving.prefix_store(
            &p,
            store,
            session,
            false,
            1,
            0,
            &lane_pages,
            Some(&mut lane),
            total,
            StateArm::Speculative,
            &[],
            false,
        ),
        "the exact-P store"
    );

    // The device cursor is three tokens past the reply the client received:
    // a verification round accepted drafts after the terminal.
    let published = 100;
    let cursor = 103;
    let g: Vec<u32> = (1_000_000..1_000_000 + cursor as u32).collect();
    let row = publish_reply(&mut serving, &p, &g[..published], &lane_pages, &mut lane);
    assert_eq!(
        serving
            .cached
            .iter()
            .find(|entry| entry.slot == row)
            .expect("the reply leaf")
            .key
            .span(),
        p_len + published,
        "the row is keyed at the published prefix, not the cursor"
    );

    // The next turn re-sends the reply's full generated stream: the row
    // restores its prefix, and only the accepted-past-EOS tail plus the new
    // message are prefilled.
    let mut next = p.clone();
    next.extend_from_slice(&g);
    next.extend(2_000_000..2_000_040);
    let admission = admit(&mut serving, &next);
    assert_eq!(
        admission.resume.prefix_len,
        p_len + published,
        "the row restores its published prefix"
    );
    assert_eq!(
        next.len() - admission.resume.prefix_len,
        (cursor - published) + 40,
        "the three past-EOS drafts and the new message are the only prefill"
    );
}
