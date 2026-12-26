//! `--reply-continue` (david/ember#998, PR #1049, docs/1049-reply-continue.md):
//! carry the reply forward. A turn's next prompt is its own prompt P, the
//! reply G the model generated as the template re-renders it from the
//! client's history, and the new messages. `--exact-continue` checkpoints P;
//! this ticket also keeps the decode end (P + G − 1, the terminal EOS is
//! never fed) as a chain reply leaf under that checkpoint, and normalises
//! replayed assistant tool-call replies in the production `chat_input` so the
//! next turn's render reproduces what the model emitted.
//!
//! The recorded replies come from the committed trace pool through the
//! production gate (`chat_input`), with G reconstructed the way the divergence
//! report does (`reply_divergence.rs`); the cache side runs on synthetic
//! tokens at the same geometry `exact_continue.rs` uses, storing through the
//! production `reply_plan`/`reply_row`/`store_reply_row` the finalizer calls.

use super::exact_continue_ladder::{trace_inputs, trace_reply_streams};
use super::exact_resume::{admit, declare_resume_graph, spans};
use super::*;
use crate::serve::agent_conformance::trace_serving_at_dsv41;
use crate::serve::reply_continue::normalise_replayed_replies;
use serde_json::json;

/// The production page (`cached_tokens` in the receipts is a multiple of it).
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

/// The trace boot: the DSV41 fixture frontend and tokenizer, with the reply
/// flags on (`on`) or only `--exact-continue` (`off`).
fn reply_trace_serving(on: bool) -> Serving {
    let (mut serving, _) = trace_serving_at_dsv41(PAGE);
    declare_restore_graph(&mut serving);
    declare_resume_graph(&mut serving);
    serving.exact_resume = true;
    serving.exact_continue = true;
    serving.mtp = true;
    serving.reply_continue = on;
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
        cache_salt: None,
        page_base: 0,
        pages: lane_pages,
    };
    let plan = serving
        .reply_plan(&turn, prompt.len())
        .expect("the exact-P entry parents the reply row");
    let stale = crate::serve::reply_continue::stale_reply_leaves(&serving.cached, plan.parent);
    serving.retire_reply_slots(&stale, "superseded");
    let row = serving
        .reply_row(Some(plan.parent))
        .expect("a ring row for the reply leaf");
    serving
        .store_reply_row(row, &turn, plan, Some(lease))
        .unwrap_or_else(|reason| panic!("the reply leaf stores: {reason}"));
    row
}

#[test]
fn cold_shared_head_needs_render_evidence_and_its_own_checkpoint() {
    let mut serving = reply_continue_serving();
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.ids = prompt(300).into();
    lane.session_boundary = PAGE;
    lane.cache_boundary = PAGE;
    lane.state_arm = StateArm::Speculative;
    let mut sidecar = mtp_test_sidecar();
    sidecar.lane.end = Some(ember_core::mtp::End::Length);
    sidecar.lane.consumed = 350;
    sidecar.lane.text = vec![7; 50];
    lane.mtp = Some(sidecar);
    // Same resident head and same length, but no evidence about the render.
    let (head, _) = store_chain_entry(&mut serving, &lane.ids[..PAGE], None, 16);
    serving.publish_lane_reply(&mut lane);
    assert_eq!(
        serving
            .metrics
            .reply_skips_by_reason
            .get("no_render_evidence"),
        Some(&1)
    );
    assert_eq!(serving.metrics.reply_rows_stored, 0);
    lane.cold_reply_head = true;
    assert_eq!(serving.reply_endpoint(&lane), Ok((350, PAGE)));
    lane.cache_boundary = 0;
    assert_eq!(serving.reply_endpoint(&lane), Err("no_render_evidence"));
    // A shorter row of the same token lineage is insufficient: only the
    // immutable head, not another conversation's turn boundary, can parent
    // a cold reply.
    store_chain_entry(&mut serving, &lane.ids[..2 * PAGE], Some(head), 16);
    let turn = crate::serve::reply_continue::ReplyTurn {
        prompt: &lane.ids,
        reply: &[7; 50],
        reasoning_expected: false,
        cache_salt: None,
        page_base: 0,
        pages: &[],
    };
    assert!(serving.reply_plan(&turn, 2 * PAGE).is_err());
    assert_eq!(serving.reply_plan(&turn, PAGE).unwrap().parent, head);
}

/// omp's placeholder and Ember's kept separator, once each and only on
/// assistant turns that carry calls: a replayed reply re-renders as the model
/// emitted it, and nothing else moves.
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

/// The production gate: with `--reply-continue` on, every recorded next turn's
/// prompt opens with P followed by the generated reply short of its terminal
/// EOS, so the decode-end row's span is a prefix of the render; with the flag
/// off no recorded reply re-renders byte-exactly (the first difference sits
/// inside the reply, at the `"."` placeholder or the doubled `"\n\n"`
/// separator the recording kept).
#[test]
fn the_next_prompt_opens_with_the_generated_reply_only_when_normalised() {
    let ids = ["real-01", "real-03", "real-05"];
    for on in [true, false] {
        let serving = reply_trace_serving(on);
        assert_eq!(
            serving.reply_continue_allowed(),
            on,
            "the boot keeps decode-end rows exactly on the flag"
        );
        let turns: Vec<Vec<ChatInput>> = ids.iter().map(|id| trace_inputs(&serving, id)).collect();
        // The flag-on boot's `chat_input` normalises the recorded replies
        // itself, so the reconstruction renders the recorded content; the
        // flag-off boot needs the recording-side rewrite inverted by hand.
        let replies = trace_reply_streams(&serving, &ids, &turns, !on);
        let mut pairs = 0;
        for (trace, record) in turns.iter().enumerate() {
            let id = ids[trace];
            for turn in 0..record.len() - 1 {
                let Some(g) = &replies[trace][turn] else {
                    continue;
                };
                pairs += 1;
                let p = &record[turn].ids;
                let next = &record[turn + 1].ids;
                let mut endpoint = p.to_vec();
                endpoint.extend_from_slice(g);
                if on {
                    let at = next
                        .iter()
                        .zip(&endpoint)
                        .position(|(left, right)| left != right);
                    assert!(
                        next.starts_with(&endpoint),
                        "{id} turn {turn}: the normalised render carries P + G − 1 (difference \
                         {at:?} of P + G − 1 at {}..{}, |N| {})",
                        p.len(),
                        endpoint.len(),
                        next.len()
                    );
                } else {
                    let difference = next
                        .iter()
                        .zip(&endpoint)
                        .position(|(left, right)| left != right);
                    assert!(
                        difference.is_some_and(|at| at >= p.len() && at < endpoint.len()),
                        "{id} turn {turn}: the as-recorded re-render diverges inside the reply \
                         (difference {difference:?} of G at {}..{})",
                        p.len(),
                        endpoint.len()
                    );
                }
            }
        }
        assert!(pairs > 0, "the sample traces carry recorded replies");
    }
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
        cache_salt: None,
        page_base: 0,
        pages: &lane_pages,
    };
    let plan = serving
        .reply_plan(&turn, branch.len())
        .expect("the exact-P parent");
    let row = serving
        .reply_row(Some(plan.parent))
        .expect("a free ring row");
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

/// Base-red: sharing the single read-only `InsertPrecheck` between
/// `store_reply_row`'s capacity guard and checkpoint insertion removes the
/// redundant full-ring `entry.pages()` sum without changing spare-leaf
/// acceptance or `page_capacity` vs `budget` refusal precedence.
#[test]
fn stored_reply_scans_ring_once_and_accepted_spare_is_preserved() {
    // 1. Accepted-spare behavior: resident = head 2 + exact parent 1 +
    //    other conversation head 2 + its reply leaf 1 = 6 pages, capacity 6.
    //    The new reply owns 1 page -> 7 > 6, but the spare leaf frees 1 page,
    //    so the store is accepted and evicts only that reply leaf.
    let mut serving = reply_cache_serving(Some(6));
    serving.exact_resume = true;
    serving.exact_continue = true;
    serving.reply_continue = true;
    let head_tokens = prompt(256);
    let (head, _) = store_chain_entry(&mut serving, &head_tokens, None, 16);
    let parent_tokens: Vec<u32> = head_tokens
        .iter()
        .copied()
        .chain(5_000_000..5_000_128)
        .collect();
    let (parent_slot, _) = store_chain_entry(&mut serving, &parent_tokens, Some(head), 16);
    let other_tokens: Vec<u32> = (2_000_000..2_000_000 + 256).collect();
    let (other_head, _) = store_chain_entry(&mut serving, &other_tokens, None, 16);
    let other_reply: Vec<u32> = (3_000_000..3_000_000 + PAGE as u32).collect();
    let mut other_lease = lease(&serving, 1);
    let mut other_lane_pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == other_head)
        .unwrap()
        .pages
        .clone();
    other_lane_pages.push(other_lease.pages()[0] as i32);
    let other_leaf = publish_reply(
        &mut serving,
        &other_tokens,
        &other_reply,
        &other_lane_pages,
        &mut other_lease,
    );
    assert_eq!(
        serving
            .cached
            .iter()
            .map(|entry| entry.pages(PAGE))
            .sum::<u64>(),
        6
    );
    let reply: Vec<u32> = (4_000_000..4_000_000 + PAGE as u32).collect();
    let mut leaf_lease = lease(&serving, 1);
    let mut lane_pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == parent_slot)
        .unwrap()
        .pages
        .clone();
    lane_pages.push(leaf_lease.pages()[0] as i32);
    let turn = crate::serve::reply_continue::ReplyTurn {
        prompt: &parent_tokens,
        reply: &reply,
        reasoning_expected: false,
        cache_salt: None,
        page_base: 0,
        pages: &lane_pages,
    };
    let plan = serving.reply_plan(&turn, parent_tokens.len()).unwrap();
    let row = serving.reply_row(Some(plan.parent)).unwrap();
    assert_eq!(
        serving.store_reply_row(row, &turn, plan, Some(&mut leaf_lease)),
        Ok(())
    );
    assert!(serving.cached.iter().any(|entry| entry.slot == parent_slot));
    assert!(serving
        .cached
        .iter()
        .any(|entry| entry.slot == row && entry.is_reply()));
    assert!(!serving.cached.iter().any(|entry| entry.slot == other_leaf));
    assert_eq!(
        serving
            .cached
            .iter()
            .map(|entry| entry.pages(PAGE))
            .sum::<u64>(),
        6
    );

    // 2. Visit-count bound on a large ring with headroom (no capacity/spare
    //    branch): fixed visits each entry once in the shared precheck; base
    //    visits N in the inline sum plus N in insertion precheck.
    let mut serving = reply_continue_serving();
    serving
        .prefix_boot
        .as_mut()
        .expect("prefix boot")
        .capacity_pages = Some(1_000_000);
    let head_tokens = prompt(256);
    let (head, _) = store_chain_entry(&mut serving, &head_tokens, None, 16);
    let fillers: Vec<_> = {
        let boot = serving.prefix_boot.as_ref().expect("prefix boot");
        (0..64i64)
            .map(|i| crate::serve::tests::cached_for(boot, &[], 10_000 + i, 0, 0))
            .collect()
    };
    for entry in fillers {
        serving.cached.push_front(entry);
    }
    let reply: Vec<u32> = (9_000_000..9_000_000 + PAGE as u32).collect();
    let mut leaf_lease = lease(&serving, 1);
    let mut lane_pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == head)
        .unwrap()
        .pages
        .clone();
    lane_pages.push(leaf_lease.pages()[0] as i32);
    let turn = crate::serve::reply_continue::ReplyTurn {
        prompt: &head_tokens,
        reply: &reply,
        reasoning_expected: false,
        cache_salt: None,
        page_base: 0,
        pages: &lane_pages,
    };
    let plan = serving.reply_plan(&turn, head_tokens.len()).unwrap();
    let row = serving.reply_row(Some(plan.parent)).unwrap();
    let n = serving.cached.len();
    assert!(n >= 65);
    crate::serve::cache::reset_prefix_pages_visits();
    assert_eq!(
        serving.store_reply_row(row, &turn, plan, Some(&mut leaf_lease)),
        Ok(())
    );
    let visits = crate::serve::cache::prefix_pages_visits();
    assert!(
        visits >= n,
        "the single precheck must count every entry once: {visits} < {n}"
    );
    assert!(
        visits < 2 * n,
        "base visits each entry twice (inline sum + precheck = at least {}), \
         fixed visits once ({visits}, n={n})",
        2 * n
    );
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

/// The invariant (docs/1049-reply-continue.md §3): a reply row never
/// displaces a prefix row that has been hit. Two production paths can: the
/// takeover would merge a hit exact-P parent into its continued leaf (a
/// re-send of turn k then restores the leaf and prefills turn k's new
/// messages), and a reply store on an over-budget branch would retire an
/// exact entry to fund the leaf. Both refuse instead; the finish-time fold is
/// the fallback and the displacement counter never moves.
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
        cache_salt: None,
        page_base: 0,
        pages: &lane_pages,
    };
    let plan = serving
        .reply_plan(&turn, tokens.len())
        .expect("the exact parent plans");
    let row = serving
        .reply_row(Some(plan.parent))
        .expect("a free ring row");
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
        "the pending last sample is clipped to the exact snapshotted cursor"
    );
    assert_eq!(reply_row_span(410, 300, 110, PAGE), Ok(110));
    assert_eq!(
        reply_row_span(410, 300, 109, PAGE),
        Err("snapshot_boundary"),
        "restore* requires strict endpoint == consumed (even in the same page)"
    );
    assert_eq!(
        reply_row_span(520, 300, 200, PAGE),
        Err("snapshot_boundary"),
        "the short prefix is in the page the cursor already left"
    );
    assert_eq!(
        reply_row_span(520, 300, 212, PAGE),
        Err("snapshot_boundary"),
        "restore* checks endpoint == consumed unconditionally, even for page-aligned spans"
    );
    assert_eq!(
        reply_row_span(305, 300, 0, PAGE),
        Err("snapshot_boundary"),
        "empty published text behind a non-zero fed cursor cannot restore"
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

/// When a verification round commits drafts past the published text
/// (`consumed > prompt + text.len()`), `reply_row_span` refuses to store an
/// unrestorable reply leaf whose `key.span() < Consumed[row]` (which GPU
/// `restore*` rejects with `status 3, error 72`). Turn 2 instead falls back
/// cleanly to the exact-P parent checkpoint without triggering a device
/// refusal or dual-mode world abort.
#[test]
fn a_row_short_of_the_device_cursor_is_skipped_and_next_turn_uses_parent() {
    use crate::serve::reply_continue::reply_row_span;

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
    // snapshotting at `p_len + cursor` and keying at `p_len + published` would
    // fail `restore*`'s strict `endpoint == Consumed[row]` check (error 72).
    let published = 100;
    let cursor = 103;
    assert_eq!(
        reply_row_span(p_len + cursor, p_len, published, PAGE),
        Err("snapshot_boundary"),
        "short published text behind device cursor must be skipped before snapshot"
    );

    // End-to-end `reply_endpoint` gate (shared by single-lane `publish_lane_reply`
    // and batched `publish_lane_replies`): rejects both same-page and page-aligned
    // `text < fed` mismatches while accepting exact `text == fed` and budget-capped
    // `text == fed + 1`.
    let (conn, _client) = pair();
    let mut live = test_live(conn);
    live.ids = p.clone().into();
    live.exact_end_ok = true;
    live.state_arm = StateArm::Speculative;
    let mut sidecar = mtp_test_sidecar();
    sidecar.lane.end = Some(ember_core::mtp::End::Length);
    sidecar.lane.consumed = p_len + cursor;
    sidecar.lane.text = vec![7; published];
    live.mtp = Some(sidecar);
    assert_eq!(
        serving.reply_endpoint(&live),
        Err("snapshot_boundary"),
        "same-page text < fed must be rejected before snapshot1"
    );
    // Page-aligned `prompt + text == 384 < consumed == 403` must also be rejected.
    live.mtp.as_mut().unwrap().lane.text = vec![7; 84];
    assert_eq!(
        serving.reply_endpoint(&live),
        Err("snapshot_boundary"),
        "page-aligned text < fed must also be rejected before snapshot1"
    );
    // Exact `text == fed` and length-capped `text == fed + 1` still store cleanly.
    live.mtp.as_mut().unwrap().lane.text = vec![7; cursor];
    assert_eq!(serving.reply_endpoint(&live), Ok((p_len + cursor, p_len)));
    live.mtp.as_mut().unwrap().lane.text = vec![7; cursor + 1];
    assert_eq!(serving.reply_endpoint(&live), Ok((p_len + cursor, p_len)));

    assert_eq!(
        serving.cached.len(),
        1,
        "only the valid exact-P parent checkpoint stays resident"
    );

    // The next turn hits the intact exact-P parent (`p_len`) cleanly with zero
    // refused restore risk.
    let g: Vec<u32> = (1_000_000..1_000_000 + cursor as u32).collect();
    let mut next = p.clone();
    next.extend_from_slice(&g);
    next.extend(2_000_000..2_000_040);
    let admission = admit(&mut serving, &next);
    assert_eq!(
        admission.resume.prefix_len, p_len,
        "next turn restores the intact exact-P parent cleanly"
    );
}

#[test]
fn reply_continue_gate_backs_off_when_unhit_and_recovers_immediately_on_hit() {
    use crate::serve::reply_continue::ReplyContinueGate;

    let mut gate = ReplyContinueGate::new();
    // Initial full-store window: all 32 turns store.
    for i in 0..ReplyContinueGate::FULL_WINDOW {
        assert_eq!(gate.probe_stride(), 1, "turn {i} stays in full window");
        assert!(gate.should_store());
        gate.record_store();
    }
    assert_eq!(gate.stored_since_hit(), ReplyContinueGate::FULL_WINDOW);

    // Tier 1 (8 probes at 1/8 stride): 64 eligible turns -> 8 stores.
    assert_eq!(gate.probe_stride(), 8);
    let mut tier1_stores = 0u64;
    for _ in 0..64 {
        if gate.should_store() {
            gate.record_store();
            tier1_stores += 1;
        }
    }
    assert_eq!(tier1_stores, 8);

    // Tier 2 (8 probes at 1/32 stride): 256 eligible turns -> 8 stores.
    assert_eq!(gate.probe_stride(), 32);
    let mut tier2_stores = 0u64;
    for _ in 0..256 {
        if gate.should_store() {
            gate.record_store();
            tier2_stores += 1;
        }
    }
    assert_eq!(tier2_stores, 8);

    // Steady-state Tier 3 (1/64 stride): 640 eligible turns -> 10 stores.
    assert_eq!(gate.probe_stride(), 64);
    let mut tier3_stores = 0u64;
    for _ in 0..640 {
        if gate.should_store() {
            gate.record_store();
            tier3_stores += 1;
        }
    }
    assert_eq!(tier3_stores, 10);

    // A single reply-row hit resets immediately to 100% storage.
    gate.note_hit();
    assert_eq!(gate.stored_since_hit(), 0);
    assert_eq!(gate.probe_stride(), 1);
    for _ in 0..ReplyContinueGate::FULL_WINDOW {
        assert!(gate.should_store());
        gate.record_store();
    }
}

#[test]
fn reply_continue_admission_hit_resets_serving_gate_and_deterministic_bypasses() {
    let mut serving = reply_continue_serving();
    let p_len = 2 * PAGE + 20;
    let p = prompt(p_len);
    let session = synthetic_span(p_len, PAGE);
    let total = window_pages(p_len);
    let mut lane = lease(&serving, total);
    let lane_pages: Vec<i32> = lane.pages().iter().map(|page| *page as i32).collect();
    assert!(serving.prefix_store(
        &p,
        p_len,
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
    ));
    // Push the gate deep into backoff as if 48 consecutive unhit turns had stored.
    for _ in 0..48 {
        serving.reply_continue_gate.record_store();
    }
    assert_eq!(serving.reply_continue_gate.probe_stride(), 64);

    // Deterministic mode bypasses backoff when `keep_lane_reply` runs.
    let g: Vec<u32> = (1_000_000..1_000_100).collect();
    let row = publish_reply(&mut serving, &p, &g, &lane_pages, &mut lane);
    assert!(serving
        .cached
        .iter()
        .any(|entry| entry.slot == row && entry.is_reply()));
    assert_eq!(serving.reply_continue_gate.probe_stride(), 64);

    // Admitting a next turn that hits that reply row immediately resets the gate to 100%.
    let mut next = p.clone();
    next.extend_from_slice(&g);
    next.extend(2_000_000..2_000_040);
    let admission = admit(&mut serving, &next);
    assert_eq!(admission.resume.prefix_len, p_len + g.len());
    assert_eq!(serving.reply_continue_gate.stored_since_hit(), 0);
    assert_eq!(serving.reply_continue_gate.probe_stride(), 1);
}

#[test]
fn publish_lane_reply_skips_quietly_under_unused_backoff_and_deterministic_bypasses() {
    let mut serving = reply_continue_serving();
    let p_len = 2 * PAGE + 20;
    let p = prompt(p_len);
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.ids = p.clone().into();
    lane.exact_end_ok = true;
    lane.state_arm = StateArm::Speculative;
    let mut sidecar = mtp_test_sidecar();
    sidecar.lane.end = Some(ember_core::mtp::End::Length);
    sidecar.lane.consumed = p_len + 50;
    sidecar.lane.text = vec![7; 50];
    lane.mtp = Some(sidecar);

    for _ in 0..48 {
        serving.reply_continue_gate.record_store();
    }
    assert_eq!(serving.reply_continue_gate.probe_stride(), 64);

    // Non-deterministic: skipped before planning/launch with reason `"unused_backoff"`.
    serving.publish_lane_reply(&mut lane);
    assert_eq!(
        serving.metrics.reply_skips_by_reason.get("unused_backoff"),
        Some(&1)
    );
    assert_eq!(serving.metrics.reply_rows_stored, 0);

    // Deterministic: bypasses the adaptive gate and proceeds to reply planning
    // (here failing at `"no_exact_parent"` since no parent row was installed).
    serving.deterministic = true;
    let (conn2, _client2) = pair();
    lane.sink = crate::serve::LaneSink::new(conn2);
    serving.publish_lane_reply(&mut lane);
    assert_eq!(
        serving.metrics.reply_skips_by_reason.get("unused_backoff"),
        Some(&1),
        "deterministic mode must not trip unused_backoff"
    );
    assert_eq!(
        serving.metrics.reply_skips_by_reason.get("no_exact_parent"),
        Some(&1),
        "deterministic mode proceeds past the gate into reply_plan"
    );
}

#[test]
fn reply_continue_gate_device_credit_steers_unproven_replies_to_host_and_promotes_hot_workloads() {
    let mut gate = crate::serve::reply_continue::ReplyContinueGate::new();
    // Fresh server grants one initial GPU device-row credit so single-turn
    // and immediate-hit workloads keep their first reply row on device.
    assert_eq!(gate.device_credit(), 1);
    assert!(!gate.prefers_host_overflow());

    // After the first unhit store, unproven replies steer to pinned host overflow.
    gate.record_store();
    assert_eq!(gate.device_credit(), 0);
    assert!(gate.prefers_host_overflow());

    // Deep backoff (40 unhit stores) + one isolated stray hit grants only 1
    // credit so sporadic 1-3% fold hits cannot fill GPU device overflow rows.
    for _ in 0..40 {
        gate.record_store();
    }
    assert!(gate.prefers_host_overflow());
    gate.note_hit();
    assert_eq!(gate.device_credit(), 1);
    assert!(!gate.prefers_host_overflow());
    gate.record_store();
    assert_eq!(gate.device_credit(), 0);
    assert!(gate.prefers_host_overflow());

    // A genuinely hot workload hitting within HOT_HIT_WINDOW (< 8 stores)
    // rapidly ramps credit up to MAX_DEVICE_CREDIT (128), sustaining full
    // GPU device placement across 128-lane concurrent bursts.
    for _ in 0..40 {
        gate.note_hit();
    }
    assert_eq!(gate.device_credit(), 128);
    assert!(!gate.prefers_host_overflow());
    for _ in 0..127 {
        gate.record_store();
        assert!(
            !gate.prefers_host_overflow(),
            "hot burst must stay in device overflow while credit > 0"
        );
    }
    gate.record_store();
    assert!(gate.prefers_host_overflow());
}

/// Dogfood 2026-12-12 (`c118889`): when a 16-turn linear conversation hits its
/// reply leaf `R_16` while another reader also pins `R_16` (`shared_reads`),
/// `prefix_finish_hit_session` inserts Turn 17 (`P_17`) with `effective_budget
/// = 17` expecting `fold_continued_reply(R_16)` to collapse `17 -> 16`. Because
/// `R_16` stayed pinned, `fold_continued_reply` could not merge it. Re-enforcing
/// `CHECKPOINTS_PER_CONVERSATION` immediately retires the oldest unpinned
/// interior (`17 -> 16`) so Turn 17's decode-end `store_reply_row` succeeds
/// instead of skipping with `Err("budget")`.
#[test]
fn pinned_unfolded_continued_reply_re_enforces_budget_so_decode_end_reply_stores() {
    let mut serving = reply_continue_serving();
    // Build a full 16-checkpoint linear branch below `head`: `P_1 .. P_16`.
    let head_tokens = prompt(2 * PAGE);
    let (head, _) = store_chain_entry(&mut serving, &head_tokens, None, 16);
    let mut tokens = head_tokens;
    let mut parent = head;
    let mut branch_slots = Vec::new();
    for turn in 0..16u32 {
        let base = 6_000_000 + turn * 1_000;
        tokens.extend(base..base + PAGE as u32);
        let (slot, retired) = store_chain_entry(&mut serving, &tokens, Some(parent), 16);
        assert!(
            retired.is_empty(),
            "turn {turn} fits the 16-checkpoint budget"
        );
        branch_slots.push(slot);
        parent = slot;
    }
    assert_eq!(
        cache::chain_branch_members(&serving.cached, branch_slots[0]).len(),
        16
    );

    // Store decode-end reply leaf `R_16` under `P_16` (`16 + 1 = 17` entries).
    let reply16: Vec<u32> = (7_000_000..7_000_000 + PAGE as u32 + 24).collect();
    let mut leaf_lease = lease(&serving, 3);
    let mut lane_pages = serving
        .cached
        .iter()
        .find(|e| e.slot == parent)
        .unwrap()
        .pages
        .clone();
    lane_pages.extend(leaf_lease.pages().iter().map(|&p| p as i32));
    let leaf16 = publish_reply(
        &mut serving,
        &tokens,
        &reply16,
        &lane_pages,
        &mut leaf_lease,
    );
    assert_eq!(
        cache::chain_branch_members(&serving.cached, branch_slots[0]).len(),
        17
    );

    // Turn 17 continues `R_16` with a new user suffix.
    let mut turn17_prompt = tokens.clone();
    turn17_prompt.extend_from_slice(&reply16);
    turn17_prompt.extend(8_000_000..8_000_000 + PAGE as u32 + 17);
    let admission = admit(&mut serving, &turn17_prompt);
    assert_eq!(
        admission.resume.prefix_slot, leaf16,
        "Turn 17 must restore reply leaf R_16"
    );

    // Simulate a concurrent shared reader pinning `R_16` (`shared_readers == 1`),
    // preventing `fold_continued_reply(leaf16)` from merging `R_16` into `P_17`.
    serving
        .cached
        .iter_mut()
        .find(|e| e.slot == leaf16)
        .expect("R_16 is resident")
        .claim_reader();

    // Finish Turn 17's prefill hit through production `prefix_finish_hit_session`.
    let whole17 = turn17_prompt.len() / PAGE;
    let leaf16_pages = serving
        .cached
        .iter()
        .find(|e| e.slot == leaf16)
        .unwrap()
        .pages
        .clone();
    let delta_pages = whole17 - leaf16_pages.len();
    let mut suffix17 = lease(&serving, delta_pages + 2);
    let mut pages17 = leaf16_pages;
    pages17.extend(suffix17.pages().iter().map(|&p| p as i32));
    let snap17 = admission.resume.snapshot_slot;
    let extended = serving.prefix_finish_hit_session(
        admission.ticket,
        admission.resume.prefix_len,
        leaf16,
        snap17,
        &turn17_prompt,
        turn17_prompt.len(),
        0,
        &pages17,
        Some(&mut suffix17),
        false,
        false,
        StateArm::Speculative,
    );
    assert!(extended, "Turn 17 must extend the cache chain");
    assert_eq!(
        serving.metrics.reply_rows_folded, 0,
        "pinned R_16 must not fold while another reader holds it"
    );
    let leaf16_entry = serving
        .cached
        .iter()
        .find(|e| e.slot == leaf16)
        .expect("pinned R_16 stays resident");
    assert!(leaf16_entry.in_use, "second reader still pins R_16");
    assert!(!leaf16_entry.is_reply(), "continued R_16 is now exact");
    assert_eq!(
        cache::chain_branch_members(&serving.cached, branch_slots[0]).len(),
        16,
        "unfolded continued reply must re-enforce the 16-checkpoint exact budget"
    );
    assert!(
        serving.metrics.session_replaced >= 1,
        "oldest unpinned interior was merged to restore the 16-checkpoint budget"
    );

    // Turn 17 finishes decode and stores its decode-end reply leaf `R_17`:
    // before the fix, this returned `Err("budget")` and threw away the reply.
    let reply17: Vec<u32> = (9_000_000..9_000_000 + PAGE as u32 + 40).collect();
    let mut lease17 = lease(&serving, 4);
    let mut reply_pages17 = serving
        .cached
        .iter()
        .find(|e| e.slot == snap17)
        .expect("P_17 is resident")
        .pages
        .clone();
    reply_pages17.extend(lease17.pages().iter().map(|&p| p as i32));
    let turn17 = crate::serve::reply_continue::ReplyTurn {
        prompt: &turn17_prompt,
        reply: &reply17,
        reasoning_expected: false,
        cache_salt: None,
        page_base: 0,
        pages: &reply_pages17,
    };
    let plan17 = serving
        .reply_plan(&turn17, turn17_prompt.len())
        .expect("P_17 plans reply leaf R_17");
    let row17 = serving.reply_row(Some(plan17.parent)).expect("free row");
    assert_eq!(
        serving.store_reply_row(row17, &turn17, plan17, Some(&mut lease17)),
        Ok(()),
        "Turn 17 decode-end reply leaf must store cleanly instead of budget-skipping"
    );
    assert_eq!(
        cache::chain_branch_members(&serving.cached, branch_slots[0]).len(),
        17
    );
    // Releasing the second reader leaves the branch intact.
    serving.release_prefix(leaf16);
    assert!(
        !serving
            .cached
            .iter()
            .find(|e| e.slot == leaf16)
            .unwrap()
            .in_use
    );
}

#[test]
fn continued_reply_fold_uses_front_child_adjacency_without_ring_scans() {
    // On the free ring with overflow unset, `take_over_continued_reply` returns
    // false and the extension store evicts nothing, so the only fold is the
    // adjacent `[child, leaf, ...]` fold at finish time.
    let (mut serving, _root, leaf, continuing) = continued_reply();
    let admission = admit(&mut serving, &continuing);
    assert_eq!(admission.resume.prefix_slot, leaf);
    crate::serve::reply_continue::reset_fold_scan_entries();
    finish_hit(&mut serving, &admission, &continuing);
    assert_eq!(serving.metrics.reply_rows_folded, 1);
    assert_eq!(
        crate::serve::reply_continue::fold_scan_entries(),
        0,
        "adjacent continued-reply fold must be O(1): base scans the whole ring"
    );
    assert!(!serving.cached.iter().any(|entry| entry.slot == leaf));
    assert_eq!(spans(&serving), [PAGE, 2 * PAGE, 400, continuing.len()]);
}

#[test]
fn non_adjacent_continued_reply_fold_falls_back_to_one_guarded_scan() {
    let (mut serving, _root, leaf, continuing) = continued_reply();
    let admission = admit(&mut serving, &continuing);
    assert_eq!(admission.resume.prefix_slot, leaf);
    // Insert a valid PAGE=128 in-domain unrelated entry via production
    // `store_chain_entry` so the extension's `push_front` leaves
    // `[child, unrelated, leaf, ...]` and forces the single-pass fallback.
    let (_unrelated, _) = store_chain_entry(&mut serving, &[777_777; PAGE], None, 16);
    let entries_before = serving.cached.len();
    crate::serve::reply_continue::reset_fold_scan_entries();
    finish_hit(&mut serving, &admission, &continuing);
    assert_eq!(serving.metrics.reply_rows_folded, 1);
    assert_eq!(
        crate::serve::reply_continue::fold_scan_entries(),
        entries_before + 1,
        "extension adds one entry; fused fallback visits each entry once (base: pre-check + full merge scan)"
    );
    assert_eq!(
        serving.cached.len(),
        entries_before,
        "capacity 256 holds chain + one 1-page unrelated entry: no eviction, child added, leaf folded"
    );
    assert!(!serving.cached.iter().any(|entry| entry.slot == leaf));
    let merged = serving
        .cached
        .iter()
        .find(|entry| entry.slot == admission.resume.snapshot_slot)
        .expect("the extended child replaced the reply leaf");
    let parent_span = merged
        .parent_slot()
        .and_then(|parent| serving.cached.iter().find(|entry| entry.slot == parent))
        .map(|entry| entry.key.span());
    assert_eq!(
        parent_span,
        Some(400),
        "child hangs from the exact-P checkpoint that parented the reply leaf"
    );
}

#[test]
fn two_child_continued_reply_fold_refuses_when_parent_flags_were_reset() {
    let (mut serving, _root, leaf, continuing) = continued_reply();
    // Add a hidden child R under the reply leaf via production `store_chain_entry`,
    // then restore the parent's `(had_child, shared_or_forked)` flags the way
    // `store_reply_row` does after storing a reply child. R's span exceeds
    // `continuing` so admission still hits `leaf`.
    let leaf_tokens = serving
        .cached
        .iter()
        .find(|entry| entry.slot == leaf)
        .expect("leaf resident")
        .key
        .prefix
        .tokens
        .as_slice()
        .to_vec();
    let mut hidden_tokens = leaf_tokens;
    hidden_tokens.resize(hidden_tokens.len() + 2 * PAGE, 0u32);
    let (hidden, _) = store_chain_entry(&mut serving, &hidden_tokens, Some(leaf), 16);
    for entry in serving.cached.iter_mut() {
        if entry.slot == leaf {
            let link = entry.link.as_mut().expect("leaf link");
            link.had_child = false;
            link.shared_or_forked = false;
            link.reply = true;
        }
        if entry.slot == hidden {
            entry.link.as_mut().expect("hidden link").reply = true;
        }
    }
    let admission = admit(&mut serving, &continuing);
    assert_eq!(admission.resume.prefix_slot, leaf);
    finish_hit(&mut serving, &admission, &continuing);
    assert_eq!(
        serving.metrics.reply_rows_folded, 0,
        "two children: fold refuses"
    );
    for slot in [leaf, hidden, admission.resume.snapshot_slot] {
        assert!(
            serving.cached.iter().any(|entry| entry.slot == slot),
            "slot {slot} must survive; fast path must not orphan the hidden child"
        );
    }
    let leaf_link = serving
        .cached
        .iter()
        .find(|entry| entry.slot == leaf)
        .and_then(|entry| entry.link)
        .expect("leaf link survives");
    assert!(
        !leaf_link.shared_or_forked,
        "non-policy fold probe must leave base ChainLink::shared_or_forked eviction policy unchanged"
    );
}

/// Regression for `#2186 rev=8471` Note 1: `store_reply_row` inserts a *reply*
/// row (`is_reply() == true`), which does not add an exact child under
/// `plan.parent`. In an over-budget exact branch (`17 > 16`, with no reply
/// victim), storing a reply under a non-root interior node that has only 1
/// exact child + grandchild (or 2 exact leaf children with no grandchild) must
/// still return `Err("budget")` instead of skipping the budget refusal and
/// retiring an exact interior checkpoint. By contrast, when `plan.parent`
/// already has `had_child = true` and `>= 2` exact children with a grandchild
/// (so flipping `shared_or_forked = true` promotes `plan.parent` to a genuine
/// non-root shared head), `store_reply_row` succeeds without retiring any exact
/// checkpoint.
#[test]
fn reply_store_under_non_shared_parent_in_over_budget_branch_returns_budget_and_preserves_exact() {
    // Case A: non-root interior parent with 1 exact child + grandchild in an
    // over-budget 17-exact-entry branch -> must return `Err("budget")` and keep
    // all 17 exact entries intact.
    {
        let mut serving = reply_continue_serving();
        let head_tokens = prompt(2 * PAGE);
        let (head, _) = store_chain_entry(&mut serving, &head_tokens, None, 32);
        let mut tokens = head_tokens;
        let mut parent = head;
        let mut prompts = Vec::new();
        let mut slots = Vec::new();
        for turn in 0..17u32 {
            let base = 11_000_000 + turn * 1_000;
            tokens.extend(base..base + PAGE as u32);
            let (slot, _) = store_chain_entry(&mut serving, &tokens, Some(parent), 32);
            prompts.push(tokens.clone());
            slots.push(slot);
            parent = slot;
        }
        // `slots[14]` (turn 15) has `had_child = true`, `shared_or_forked = false`,
        // 1 exact child (`slots[15]`), and grandchild (`slots[16]`).
        let interior_idx = 14;
        let interior_slot = slots[interior_idx];
        let interior_prompt = &prompts[interior_idx];
        let before_exact = serving.cached.iter().filter(|e| !e.is_reply()).count();
        assert_eq!(before_exact, 18); // head + 17 branch entries

        let reply: Vec<u32> = (12_000_000..12_000_000 + PAGE as u32 + 12).collect();
        let mut lease_a = lease(&serving, 3);
        let mut pages_a = serving
            .cached
            .iter()
            .find(|e| e.slot == interior_slot)
            .unwrap()
            .pages
            .clone();
        pages_a.extend(lease_a.pages().iter().map(|&p| p as i32));
        let turn_a = crate::serve::reply_continue::ReplyTurn {
            prompt: interior_prompt,
            reply: &reply,
            reasoning_expected: false,
            cache_salt: None,
            page_base: 0,
            pages: &pages_a,
        };
        let plan_a = serving
            .reply_plan(&turn_a, interior_prompt.len())
            .expect("interior node plans reply");
        assert_eq!(plan_a.parent, interior_slot);
        let row_a = serving.reply_row(Some(plan_a.parent)).expect("free row");
        assert_eq!(
            serving.store_reply_row(row_a, &turn_a, plan_a, Some(&mut lease_a)),
            Err("budget"),
            "1 exact child + grandchild cannot become a shared head from a reply row"
        );
        assert_eq!(
            serving.cached.iter().filter(|e| !e.is_reply()).count(),
            before_exact,
            "refusing the reply must not retire any exact checkpoint"
        );
    }

    // Case B: non-root parent with 2 exact *leaf* children (no grandchild) in
    // an over-budget 17-exact-entry branch -> must return `Err("budget")` and
    // preserve all exact checkpoints.
    {
        let mut serving = reply_continue_serving();
        let head_tokens = prompt(2 * PAGE);
        let (head, _) = store_chain_entry(&mut serving, &head_tokens, None, 32);
        let mut tokens = head_tokens;
        let mut parent = head;
        let mut fork_prompt = Vec::new();
        let mut fork_slot = -1;
        for turn in 0..15u32 {
            let base = 13_000_000 + turn * 1_000;
            tokens.extend(base..base + PAGE as u32);
            let (slot, _) = store_chain_entry(&mut serving, &tokens, Some(parent), 32);
            if turn == 14 {
                fork_prompt = tokens.clone();
                fork_slot = slot;
            }
            parent = slot;
        }
        // Attach 2 exact leaf children directly under `fork_slot` (`15 + 2 = 17`
        // exact entries in the branch) and clear `shared_or_forked` on `fork_slot`
        // while keeping `had_child = true` to test the exact pre-fork boundary.
        let mut leaf_a = fork_prompt.clone();
        leaf_a.extend(14_000_000..14_000_000 + PAGE as u32);
        let (leaf_a_slot, _) = store_chain_entry(&mut serving, &leaf_a, Some(fork_slot), 32);
        let mut leaf_b = fork_prompt.clone();
        leaf_b.extend(14_100_000..14_100_000 + PAGE as u32);
        store_chain_entry(&mut serving, &leaf_b, Some(fork_slot), 32);
        serving
            .cached
            .iter_mut()
            .find(|e| e.slot == fork_slot)
            .unwrap()
            .link
            .as_mut()
            .unwrap()
            .shared_or_forked = false;
        let before_exact = serving.cached.iter().filter(|e| !e.is_reply()).count();
        assert_eq!(before_exact, 18);

        let reply: Vec<u32> = (14_500_000..14_500_000 + PAGE as u32 + 12).collect();
        let mut lease_b = lease(&serving, 3);
        let mut pages_b = serving
            .cached
            .iter()
            .find(|e| e.slot == fork_slot)
            .unwrap()
            .pages
            .clone();
        pages_b.extend(lease_b.pages().iter().map(|&p| p as i32));
        let turn_b = crate::serve::reply_continue::ReplyTurn {
            prompt: &fork_prompt,
            reply: &reply,
            reasoning_expected: false,
            cache_salt: None,
            page_base: 0,
            pages: &pages_b,
        };
        let plan_b = serving
            .reply_plan(&turn_b, fork_prompt.len())
            .expect("2-leaf parent plans reply");
        assert_eq!(plan_b.parent, fork_slot);
        let row_b = serving.reply_row(Some(plan_b.parent)).expect("free row");
        assert_eq!(
            serving.store_reply_row(row_b, &turn_b, plan_b, Some(&mut lease_b)),
            Err("budget"),
            "2 exact leaf children without a grandchild cannot become a shared head from a reply row"
        );
        assert_eq!(
            serving.cached.iter().filter(|e| !e.is_reply()).count(),
            before_exact,
            "refusing the reply must preserve all 17 exact entries"
        );

        // Positive control: adding 1 grandchild under `leaf_a` makes `fork_slot`
        // have `exact_children == 2 && exact_child_has_child == true`. Reset
        // `shared_or_forked = false` so the reply store itself flips it and
        // promotes `fork_slot` to a shared head: `store_reply_row` now succeeds
        // cleanly without retiring any exact entry!
        let mut grand = leaf_a;
        grand.extend(14_200_000..14_200_000 + PAGE as u32);
        store_chain_entry(&mut serving, &grand, Some(leaf_a_slot), 32);
        serving
            .cached
            .iter_mut()
            .find(|e| e.slot == fork_slot)
            .unwrap()
            .link
            .as_mut()
            .unwrap()
            .shared_or_forked = false;
        let before_pos = serving.cached.iter().filter(|e| !e.is_reply()).count();
        let mut lease_c = lease(&serving, 3);
        let mut pages_c = serving
            .cached
            .iter()
            .find(|e| e.slot == fork_slot)
            .unwrap()
            .pages
            .clone();
        pages_c.extend(lease_c.pages().iter().map(|&p| p as i32));
        let turn_c = crate::serve::reply_continue::ReplyTurn {
            prompt: &fork_prompt,
            reply: &reply,
            reasoning_expected: false,
            cache_salt: None,
            page_base: 0,
            pages: &pages_c,
        };
        let plan_c = serving
            .reply_plan(&turn_c, fork_prompt.len())
            .expect("2-child+grandchild parent plans reply");
        let row_c = serving.reply_row(Some(plan_c.parent)).expect("free row");
        assert_eq!(
            serving.store_reply_row(row_c, &turn_c, plan_c, Some(&mut lease_c)),
            Ok(()),
            "2 exact children + grandchild genuinely becomes a shared head on reply fork"
        );
        assert_eq!(
            serving.cached.iter().filter(|e| !e.is_reply()).count(),
            before_pos,
            "promoting parent to shared head must keep all exact entries intact"
        );
    }
}

#[test]
fn cache_salt_isolates_reply_continue_leaves() {
    use crate::prefix_cache::CacheSalt;

    let salt_a = CacheSalt::from_raw("tenant-a").expect("salt a");
    let salt_b = CacheSalt::from_raw("tenant-b").expect("salt b");
    let mut serving = reply_continue_serving();

    let p_len = 300;
    let p = prompt(p_len);
    let session = synthetic_span(p_len, PAGE);
    let total = window_pages(p_len);
    let mut lane = lease(&serving, total);
    let lane_pages: Vec<i32> = lane.pages().iter().map(|page| *page as i32).collect();

    assert!(serving.prefix_store_with_dense_and_salt(
        &p,
        p_len,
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
        false,
        Some(salt_a),
    ));

    let g: Vec<u32> = (1_000_000..1_000_040u32).collect();
    // ReplyTurn with wrong salt or unsalted cannot plan under salt A's parent.
    let turn_b = crate::serve::reply_continue::ReplyTurn {
        prompt: &p,
        reply: &g,
        reasoning_expected: false,
        cache_salt: Some(salt_b),
        page_base: 0,
        pages: &lane_pages,
    };
    assert!(serving.reply_plan(&turn_b, p_len).is_err());

    let turn_a = crate::serve::reply_continue::ReplyTurn {
        prompt: &p,
        reply: &g,
        reasoning_expected: false,
        cache_salt: Some(salt_a),
        page_base: 0,
        pages: &lane_pages,
    };
    let plan_a = serving
        .reply_plan(&turn_a, p_len)
        .expect("matching salt A plans reply leaf");
    let row_a = serving.reply_row(Some(plan_a.parent)).expect("free row");
    assert_eq!(
        serving.store_reply_row(row_a, &turn_a, plan_a, Some(&mut lane)),
        Ok(())
    );

    // Turn 2 continues P + G: salt A hits P + G; salt B and unsalted miss completely.
    let mut next_turn = p.clone();
    next_turn.extend_from_slice(&g);
    next_turn.extend_from_slice(&[9991, 9992, 9993]);
    let sampling = ember_core::stage::Sampling::default();

    let hit_a = serving
        .prefix_admit_single_with_salt(
            PrefixRoute::ChatCompletions,
            &next_turn,
            8,
            false,
            false,
            &[],
            false,
            false,
            false,
            PrefixOwnership::Single,
            true,
            TestControls::default(),
            &sampling,
            Some(salt_a),
        )
        .expect("admit salt A reply continuation");
    assert_eq!(hit_a.resume.prefix_len, p_len + g.len());
    serving.prefix_abandon(
        hit_a.ticket,
        hit_a.resume.prefix_slot,
        hit_a.resume.snapshot_slot,
    );

    for other in [Some(salt_b), None] {
        let miss = serving
            .prefix_admit_single_with_salt(
                PrefixRoute::ChatCompletions,
                &next_turn,
                8,
                false,
                false,
                &[],
                false,
                false,
                false,
                PrefixOwnership::Single,
                true,
                TestControls::default(),
                &sampling,
                other,
            )
            .expect("admit isolated reply continuation");
        assert_eq!(
            miss.resume.prefix_len, 0,
            "salt A reply leaf must never hit for {other:?}"
        );
        serving.prefix_abandon(
            miss.ticket,
            miss.resume.prefix_slot,
            miss.resume.snapshot_slot,
        );
    }
}

#[test]
fn reply_plan_equal_span_uses_endpoint_index_and_preserves_stale_fallback() {
    let mut serving = reply_continue_serving();
    let page = serving.page_tokens.max(1);
    let prompt: Vec<u32> = (0..page as u32).collect();
    let reply: Vec<u32> = (page as u32..2 * page as u32).collect();
    let full: Vec<u32> = prompt.iter().chain(reply.iter()).copied().collect();
    let render = prefix_render(false, &serving.render);
    let base_key = serving
        .prefix_boot
        .as_ref()
        .expect("prefix boot")
        .key(prompt.clone(), render);
    let domain = base_key.domain_digest();
    let parent_slot = 1i64;
    let parent_lease = lease(&serving, 1);
    let mk = |slot: i64, tokens: Vec<u32>, lease: Option<ember_core::PageLease>| {
        let pages = tokens.len() / page;
        let page_ids: Vec<i32> = lease
            .as_ref()
            .map(|lease| lease.pages().iter().map(|&p| p as i32).collect())
            .unwrap_or_default();
        let chain = crate::session_cache::BlockChain::new(page, domain, &tokens);
        let mut key = base_key.clone();
        key.prefix.tokens = tokens.into();
        CachedPrefix {
            key,
            slot,
            page_base: 0,
            pages: page_ids,
            lease,
            stored_pages: pages,
            page_count: pages,
            snapshot_pages: 0..0,
            in_use: false,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: None,
            writer: None,
            seq: slot as u64 + 1,
            last_used: slot as u64 + 1,
            last_active_ms: 0,
            arm: StateArm::Speculative,
            chain: Some(std::sync::Arc::new(chain)),
            link: Some(ChainLink {
                parent: None,
                reply: false,
                stored_alloc: 0,
                stored_turns: 0,
                had_child: false,
                shared_or_forked: false,
                reused: false,
            }),
        }
    };
    let mut entries = Vec::with_capacity(4097);
    entries.push(mk(parent_slot, prompt.clone(), Some(parent_lease)));
    for i in 0..4096i64 {
        let toks: Vec<u32> = (0..page as i64)
            .map(|j| 10_000u32 + (i * page as i64 + j) as u32)
            .collect();
        entries.push(mk(1000 + i, toks, None));
    }
    serving.cached = entries
        .into_iter()
        .collect::<crate::serve::cache::CachedRing>();
    serving.resident_chain_index = crate::serve::cache::ResidentChainIndex::new();
    serving
        .resident_chain_index
        .ensure_synced(&serving.cached, page);

    let mut lane_pages = serving.cached[0].pages.clone();
    let reply_lease = lease(&serving, 1);
    lane_pages.extend(reply_lease.pages().iter().map(|&p| p as i32));
    let turn = crate::serve::reply_continue::ReplyTurn {
        prompt: &prompt,
        reply: &reply,
        reasoning_expected: false,
        cache_salt: None,
        page_base: 0,
        pages: &lane_pages,
    };

    // (1) Synced unique index: indexed probe, no full equal-span scan.
    crate::serve::reply_continue::reset_reply_plan_visits();
    let plan = serving
        .reply_plan(&turn, prompt.len())
        .expect("parent plan");
    assert_eq!(plan.parent, parent_slot);
    assert!(
        crate::serve::reply_continue::reply_plan_visits() <= 2,
        "synced equal-span probe must inspect O(bucket), not the 4,096-entry ring"
    );
    assert_eq!(
        crate::serve::reply_continue::reply_plan_chain_extensions(),
        1,
        "synced path extends the verified parent chain once"
    );
    assert_eq!(
        crate::serve::reply_continue::reply_plan_indexed_probes(),
        1,
        "synced path enters the endpoint probe once"
    );

    // (2) Stale tail equal-span: push_back via DerefMut bumps the ring epoch.
    // Fixed code must skip chain extension/hashing and run base's exact `.any`.
    serving.cached.push_back(mk(99999, full, None));
    assert!(!serving
        .resident_chain_index
        .is_synced_to_ring(&serving.cached));
    crate::serve::reply_continue::reset_reply_plan_visits();
    assert_eq!(
        serving.reply_plan(&turn, prompt.len()).err(),
        Some("equal_span")
    );
    assert!(
        crate::serve::reply_continue::reply_plan_visits() > 4_096,
        "stale equal-span check must fall back to the base full-ring scan"
    );
    assert_eq!(
        crate::serve::reply_continue::reply_plan_chain_extensions(),
        0,
        "stale index must skip parent_chain.extend/fed_slice hashing entirely"
    );
    assert_eq!(
        crate::serve::reply_continue::reply_plan_indexed_probes(),
        0,
        "stale index must not enter the indexed probe"
    );

    // (3) Synced equal-span: indexed probe returns the tail duplicate.
    serving
        .resident_chain_index
        .ensure_synced(&serving.cached, page);
    crate::serve::reply_continue::reset_reply_plan_visits();
    assert_eq!(
        serving.reply_plan(&turn, prompt.len()).err(),
        Some("equal_span")
    );
    assert!(crate::serve::reply_continue::reply_plan_visits() <= 2);
    assert_eq!(
        crate::serve::reply_continue::reply_plan_chain_extensions(),
        1
    );
    assert_eq!(crate::serve::reply_continue::reply_plan_indexed_probes(), 1);
}

#[test]
fn reply_plan_after_store_reply_row_stale_fallback_pays_no_chain_extension() {
    let mut serving = reply_continue_serving();
    let page = serving.page_tokens.max(1);
    let prompt = prompt(page);
    let (parent_slot, _) = store_chain_entry(&mut serving, &prompt, None, 16);
    serving
        .resident_chain_index
        .ensure_synced(&serving.cached, page);
    let reply: Vec<u32> = (1_000_000..1_000_000 + page as u32).collect();
    let mut reply_lease = lease(&serving, 1);
    let mut lane_pages = serving
        .cached
        .iter()
        .find(|entry| entry.slot == parent_slot)
        .expect("parent is resident")
        .pages
        .clone();
    lane_pages.extend(reply_lease.pages().iter().map(|&p| p as i32));
    let turn = crate::serve::reply_continue::ReplyTurn {
        prompt: &prompt,
        reply: &reply,
        reasoning_expected: false,
        cache_salt: None,
        page_base: 0,
        pages: &lane_pages,
    };
    crate::serve::reply_continue::reset_reply_plan_visits();
    let plan = serving
        .reply_plan(&turn, prompt.len())
        .expect("parent plan");
    assert_eq!(plan.parent, parent_slot);
    assert_eq!(crate::serve::reply_continue::reply_plan_visits(), 1);
    assert_eq!(
        crate::serve::reply_continue::reply_plan_chain_extensions(),
        1
    );
    assert_eq!(crate::serve::reply_continue::reply_plan_indexed_probes(), 1);

    let row = serving.reply_row(Some(plan.parent)).expect("free ring row");
    assert_eq!(
        serving.store_reply_row(row, &turn, plan, Some(&mut reply_lease)),
        Ok(()),
        "real reply store under the speculative parent"
    );
    assert_eq!(serving.cached[0].slot, row, "reply leaf pushed to front");
    let stale_after_store = !serving
        .resident_chain_index
        .is_synced_to_ring(&serving.cached);

    crate::serve::reply_continue::reset_reply_plan_visits();
    assert_eq!(
        serving.reply_plan(&turn, prompt.len()).err(),
        Some("equal_span"),
        "the stored reply leaf is the equal-span duplicate"
    );
    assert_eq!(
        crate::serve::reply_continue::reply_plan_visits(),
        3,
        "parent scan (front reply leaf skipped, parent found) + equal-span match at front leaf"
    );
    if stale_after_store {
        assert_eq!(
            crate::serve::reply_continue::reply_plan_chain_extensions(),
            0,
            "base stale store->plan must pay zero extend/hash"
        );
        assert_eq!(
            crate::serve::reply_continue::reply_plan_indexed_probes(),
            0,
            "base stale store->plan must skip the indexed probe"
        );
    } else {
        // store_reply_row preserves sync, so the
        // next plan takes the indexed probe at the same 3-visit result.
        assert_eq!(
            crate::serve::reply_continue::reply_plan_chain_extensions(),
            1
        );
        assert_eq!(crate::serve::reply_continue::reply_plan_indexed_probes(), 1);
    }
}

#[test]
fn reply_plan_parent_lookup_uses_endpoint_index_and_falls_back_exactly() {
    let mut serving = reply_continue_serving();
    let page = serving.page_tokens.max(1);
    let base_prompt = prompt(page);
    let reply: Vec<u32> = (1_000_000..1_000_000 + page as u32).collect();
    let render = prefix_render(false, &serving.render);
    let base_key = serving
        .prefix_boot
        .as_ref()
        .expect("prefix boot")
        .key(base_prompt.clone(), render);
    let domain = base_key.domain_digest();
    let parent_slot = 54242i64;
    let parent_lease = lease(&serving, 1);
    let mk = |slot: i64, tokens: Vec<u32>, lease: Option<ember_core::PageLease>| -> CachedPrefix {
        let pages = tokens.len() / page;
        let page_ids: Vec<i32> = lease
            .as_ref()
            .map(|l| l.pages().iter().map(|&p| p as i32).collect())
            .unwrap_or_default();
        let chain = crate::session_cache::BlockChain::new(page, domain, &tokens);
        let mut key = base_key.clone();
        key.prefix.tokens = tokens.into();
        CachedPrefix {
            key,
            slot,
            page_base: 0,
            pages: page_ids,
            lease,
            stored_pages: pages,
            page_count: pages,
            snapshot_pages: 0..0,
            in_use: false,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: None,
            writer: None,
            seq: slot as u64 + 1,
            last_used: slot as u64 + 1,
            last_active_ms: 0,
            arm: StateArm::Speculative,
            chain: Some(std::sync::Arc::new(chain)),
            link: Some(ChainLink {
                parent: None,
                reply: false,
                stored_alloc: 0,
                stored_turns: 0,
                had_child: false,
                shared_or_forked: false,
                reused: false,
            }),
        }
    };

    // 4,096 unrelated indexed entries in front, matching parent at the tail.
    let mut entries = Vec::with_capacity(4097);
    for i in 0..4096i64 {
        let toks: Vec<u32> = (0..page as i64)
            .map(|j| 10_000u32 + (i * page as i64 + j) as u32)
            .collect();
        entries.push(mk(1000 + i, toks, None));
    }
    entries.push(mk(parent_slot, base_prompt.clone(), Some(parent_lease)));
    serving.cached = entries
        .into_iter()
        .collect::<crate::serve::cache::CachedRing>();
    serving.resident_chain_index = crate::serve::cache::ResidentChainIndex::new();
    serving
        .resident_chain_index
        .ensure_synced(&serving.cached, page);
    let lane_pages: Vec<i32> = serving
        .cached
        .iter()
        .find(|e| e.slot == parent_slot)
        .unwrap()
        .pages
        .clone();
    let turn = crate::serve::reply_continue::ReplyTurn {
        prompt: &base_prompt,
        reply: &reply,
        reasoning_expected: false,
        cache_salt: None,
        page_base: 0,
        pages: &lane_pages,
    };

    // (1) Synced unique index: O(bucket), not 4,097 probes.
    crate::serve::reply_continue::reset_reply_parent_scan_visits();
    let plan = serving
        .reply_plan(&turn, base_prompt.len())
        .expect("parent plan");
    assert_eq!(plan.parent, parent_slot);
    assert!(
        crate::serve::reply_continue::reply_parent_scan_visits() <= 2,
        "synced parent lookup must inspect O(bucket), got {} visits",
        crate::serve::reply_continue::reply_parent_scan_visits()
    );

    // (2) Synced `no_exact_parent` miss also finishes in O(bucket), not O(N).
    let missing_prompt: Vec<u32> = (9_000_000..9_000_000 + page as u32).collect();
    let missing_turn = crate::serve::reply_continue::ReplyTurn {
        prompt: &missing_prompt,
        reply: &reply,
        reasoning_expected: false,
        cache_salt: None,
        page_base: 0,
        pages: &lane_pages,
    };
    crate::serve::reply_continue::reset_reply_parent_scan_visits();
    assert_eq!(
        serving
            .reply_plan(&missing_turn, missing_prompt.len())
            .err(),
        Some("no_exact_parent")
    );
    assert!(
        crate::serve::reply_continue::reply_parent_scan_visits() <= 2,
        "synced missing-parent lookup must not fall back to O(N) scan, got {}",
        crate::serve::reply_continue::reply_parent_scan_visits()
    );

    // (3) Stale epoch (DerefMut push_back): must fall back to the exact ring scan.
    serving.cached.push_back(mk(
        99999,
        (2_000_000..2_000_000 + page as u32).collect(),
        None,
    ));
    assert!(!serving
        .resident_chain_index
        .is_synced_to_ring(&serving.cached));
    crate::serve::reply_continue::reset_reply_parent_scan_visits();
    let plan = serving
        .reply_plan(&turn, base_prompt.len())
        .expect("stale parent plan");
    assert_eq!(plan.parent, parent_slot);
    assert!(crate::serve::reply_continue::reply_parent_scan_visits() > 4_096);

    // (4) Multiple matching parents in the same endpoint bucket: must return
    //     the minimum deque index, preserving `.find` first-match semantics.
    let earlier_slot = 6161i64;
    let earlier_lease = lease(&serving, 1);
    serving.cached[2048] = mk(earlier_slot, base_prompt.clone(), Some(earlier_lease));
    serving
        .resident_chain_index
        .ensure_synced(&serving.cached, page);
    crate::serve::reply_continue::reset_reply_parent_scan_visits();
    let plan = serving
        .reply_plan(&turn, base_prompt.len())
        .expect("multi-parent bucket plan");
    assert_eq!(plan.parent, earlier_slot);
    assert!(crate::serve::reply_continue::reply_parent_scan_visits() <= 3);

    // (5) Cold shared-head fallback (`parent_span < prompt.len()`): exact head match.
    let long_prompt = prompt(2 * page);
    let head_tokens = long_prompt[..page].to_vec();
    let head_key = serving
        .prefix_boot
        .as_ref()
        .expect("prefix boot")
        .key(long_prompt.clone(), render);
    let head_domain = head_key.domain_digest();
    let head_lease = lease(&serving, 1);
    let head_chain = crate::session_cache::BlockChain::new(page, head_domain, &head_tokens);
    let mut head_key_mut = head_key;
    head_key_mut.prefix.tokens = head_tokens.into();
    let page_ids: Vec<i32> = head_lease.pages().iter().map(|&p| p as i32).collect();
    let head_entry = CachedPrefix {
        key: head_key_mut,
        slot: 5555,
        page_base: 0,
        pages: page_ids,
        lease: Some(head_lease),
        stored_pages: 1,
        page_count: 1,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: None,
        writer: None,
        seq: 6000,
        last_used: 6000,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: Some(std::sync::Arc::new(head_chain)),
        link: Some(ChainLink {
            parent: None,
            reply: false,
            stored_alloc: 0,
            stored_turns: 0,
            had_child: false,
            shared_or_forked: false,
            reused: false,
        }),
    };
    serving.cached = std::iter::once(head_entry).collect::<crate::serve::cache::CachedRing>();
    serving.resident_chain_index = crate::serve::cache::ResidentChainIndex::new();
    serving
        .resident_chain_index
        .ensure_synced(&serving.cached, page);
    let head_turn = crate::serve::reply_continue::ReplyTurn {
        prompt: &long_prompt,
        reply: &reply,
        reasoning_expected: false,
        cache_salt: None,
        page_base: 0,
        pages: &lane_pages,
    };
    crate::serve::reply_continue::reset_reply_parent_scan_visits();
    let plan = serving
        .reply_plan(&head_turn, page)
        .expect("head parent plan");
    assert_eq!(plan.parent, 5555);
    assert!(crate::serve::reply_continue::reply_parent_scan_visits() <= 2);
}

#[test]
fn expected_endpoint_skips_suppress_repeat_logs_while_preserving_exact_metrics() {
    let mut serving = reply_continue_serving();
    assert!(Serving::reply_skip_is_expected("no_render_evidence"));
    assert!(Serving::reply_skip_is_expected("host_stop"));
    assert!(Serving::reply_skip_is_expected("ended_early"));
    assert!(!Serving::reply_skip_is_expected("pipeline_busy"));
    assert!(!Serving::reply_skip_is_expected("no_ring"));
    assert!(!Serving::reply_skip_is_expected("device"));

    // First expected skip emits one diagnostic line; repeats stay quiet
    // while keeping exact counter totals.
    assert!(serving.reply_skip_endpoint(0, "no_render_evidence"));
    for slot in 1..64i64 {
        assert!(!serving.reply_skip_endpoint(slot, "no_render_evidence"));
    }
    assert_eq!(
        serving
            .metrics
            .reply_skips_by_reason
            .get("no_render_evidence"),
        Some(&64)
    );
    assert_eq!(serving.metrics.reply_rows_skipped, 64);

    // Unexpected runtime skips always emit a warning.
    assert!(serving.reply_skip_endpoint(0, "pipeline_busy"));
    assert!(serving.reply_skip_endpoint(1, "pipeline_busy"));
    assert_eq!(
        serving.metrics.reply_skips_by_reason.get("pipeline_busy"),
        Some(&2)
    );
    assert_eq!(serving.metrics.reply_rows_skipped, 66);
}

#[test]
fn burst_skips_thinking_lanes_without_render_evidence_and_preserves_clocks_and_metrics() {
    let mut serving = reply_continue_serving();
    let mut lanes: Vec<Live> = (0..4)
        .map(|slot| {
            let (conn, _client) = pair();
            let mut lane = test_live(conn);
            lane.slot = slot;
            lane.ids = prompt(300).into();
            lane.state_arm = StateArm::Speculative;
            lane.exact_end_ok = false;
            let mut sidecar = mtp_test_sidecar();
            sidecar.lane.end = Some(ember_core::mtp::End::Length);
            sidecar.lane.consumed = 350;
            sidecar.lane.text = vec![7; 50];
            lane.mtp = Some(sidecar);
            lane
        })
        .collect();
    let clock_before = serving.turn_clock;
    serving.publish_lane_replies_batch(&mut lanes);
    assert_eq!(serving.turn_clock, clock_before + 4);
    assert_eq!(serving.metrics.reply_rows_stored, 0);
    assert_eq!(serving.metrics.reply_rows_skipped, 4);
    assert_eq!(
        serving
            .metrics
            .reply_skips_by_reason
            .get("no_render_evidence"),
        Some(&4)
    );
}
