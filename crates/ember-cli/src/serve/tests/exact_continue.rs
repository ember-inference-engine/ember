//! `--exact-continue` (docs/998 turnover 2): a turn whose render evidence
//! holds checkpoints its prompt's exact end, inside a page too, and the next
//! turn of the same conversation restores that span and prefills only its new
//! tokens. The prompt lengths are a recorded conversation; the tokens are
//! synthetic, each turn extending the previous prompt as a client that keeps
//! its history does.
use super::exact_resume::{admit, declare_resume_graph, spans};
use super::*;

/// The production page (`cached_tokens` in the receipts is a multiple of it).
const PAGE: usize = 128;
const BUDGET: u32 = 8;
const FIRST_ROW: i64 = 1;

/// `real-47` at C8 in the TRACE-REAL-AGENT receipt (c48761): prompt tokens of
/// turns 0-6. Without the switch each next turn reported `cached_tokens` at
/// the whole-page floor of the previous prompt (18432 for turn 2 after an
/// 18478-token turn 1), and the rest was prefilled again.
const REAL_47: [usize; 7] = [17_948, 18_478, 19_237, 19_935, 20_780, 21_084, 21_664];

/// A boot with the restore, resume and snapshot rungs. The session ladder is
/// the dense one (`default_ladder_session`); the MTP publisher ladder takes
/// the same `mtp_store_boundary`.
fn continue_serving(on: bool) -> Serving {
    // One state row per stored turn plus the readers' destinations: a 7-turn
    // chain outgrows the 8-row fixture's ring, whose row reuse would
    // invalidate the oldest checkpoints.
    let mut serving = continuation_hit_serving(PAGE, 32);
    serving.mtp = false;
    declare_restore_graph(&mut serving);
    declare_resume_graph(&mut serving);
    serving
        .contracts
        .model
        .graphs
        .push(ember_core::GraphContract {
            pending_token: None,
            name: "snapshot1".to_string(),
            kind: crate::contract_stage::kind::SNAPSHOT,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        });
    // The fixture's 4096-token context and 64-page cache hold no real agent
    // prompt (~140 pages); the pool's 256 pages do.
    serving.max_tokens = 32_768;
    serving
        .prefix_boot
        .as_mut()
        .expect("prefix boot")
        .capacity_pages = Some(256);
    serving.exact_resume = true;
    serving.exact_continue = on;
    serving
}

fn prompt(len: usize) -> Vec<u32> {
    (0..len as u32).collect()
}

fn free_pages(serving: &Serving) -> usize {
    serving.kv_pool.as_ref().expect("pool").free_pages()
}

fn lease(serving: &Serving, pages: usize) -> ember_core::PageLease {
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

/// The session ladder one turn plans, as (names, prefill windows).
fn ladder(
    serving: &Serving,
    prompt_len: usize,
    resume: &crate::contract_stage::Resume,
    exact_end_ok: bool,
) -> (Vec<String>, Vec<(usize, usize)>) {
    let (names, windows) = serving
        .plan_ladder(
            prompt_len,
            BUDGET,
            resume,
            &[],
            None,
            false,
            true,
            synthetic_span(prompt_len, PAGE),
            exact_end_ok,
            false,
            false,
            true,
        )
        .expect("the turn ladders");
    (names, windows.into_iter().flatten().collect())
}

/// One checkpoint, staged before the first decode launch.
fn assert_one_snapshot_before_decode(names: &[String]) {
    let snapshots: Vec<usize> = names
        .iter()
        .enumerate()
        .filter(|(_, name)| name.starts_with("snapshot"))
        .map(|(index, _)| index)
        .collect();
    let first_decode = names
        .iter()
        .position(|name| name.starts_with("decode"))
        .expect("the turn decodes");
    assert_eq!(snapshots.len(), 1, "one checkpoint per turn: {names:?}");
    assert!(
        snapshots[0] < first_decode,
        "the checkpoint precedes the first decode: {names:?}"
    );
}

/// The prefill windows tile `start..end` with no gap and no overlap.
fn assert_tiles(windows: &[(usize, usize)], start: usize, end: usize, names: &[String]) {
    let mut at = start;
    for (window_start, window_end) in windows {
        assert_eq!(*window_start, at, "windows {windows:?} for {names:?}");
        at = *window_end;
    }
    assert_eq!(at, end, "windows {windows:?} for {names:?}");
}

/// A fresh turn: the production store at `mtp_store_boundary`. Returns the
/// boundary and the request's lease (still holding its non-entry pages).
fn fresh_turn(
    serving: &mut Serving,
    ids: &[u32],
    exact_end_ok: bool,
) -> (usize, ember_core::PageLease) {
    fresh_turn_at(serving, ids, exact_end_ok, FIRST_ROW)
}

fn fresh_turn_at(
    serving: &mut Serving,
    ids: &[u32],
    exact_end_ok: bool,
    snapshot_slot: i64,
) -> (usize, ember_core::PageLease) {
    let session = synthetic_span(ids.len(), PAGE);
    let store =
        serving.mtp_store_boundary(ids.len(), session, 0, serving.prefix_exact(exact_end_ok));
    let total = window_pages(ids.len());
    let mut request = lease(serving, total);
    let page_ids: Vec<i32> = request.pages().iter().map(|id| *id as i32).collect();
    let stored = serving.prefix_store(
        ids,
        store,
        session,
        false,
        snapshot_slot,
        0,
        &page_ids,
        Some(&mut request),
        total,
        StateArm::Dense,
        &[],
        false,
    );
    assert!(
        stored,
        "the fresh store at {store}: {:?}",
        serving.metrics.session_store_suppressed
    );
    (store, request)
}

struct HitTurn {
    prefix_len: usize,
    snapshot_slot: i64,
    store: usize,
    lane_pages: Vec<i32>,
    suffix: ember_core::PageLease,
}

/// A hit turn: restore the deepest resident prefix, lease the suffix window
/// (the partial page of an unaligned prefix included) and finish through the
/// production session store.
fn hit_turn(serving: &mut Serving, ids: &[u32], exact_end_ok: bool) -> HitTurn {
    let admission = admit(serving, ids);
    let prefix_len = admission.resume.prefix_len;
    assert!(
        prefix_len > 0,
        "turn of {} tokens is a hit over {:?}: {:?}",
        ids.len(),
        spans(serving),
        serving.prefix_hook.metrics()
    );
    let session = synthetic_span(ids.len(), PAGE);
    let store = serving.mtp_store_boundary(
        ids.len(),
        session,
        prefix_len,
        serving.prefix_exact(exact_end_ok),
    );
    let entry = serving
        .cached
        .iter()
        .find(|entry| entry.slot == admission.resume.prefix_slot)
        .expect("the restored entry");
    assert_eq!(
        entry.pages.len(),
        prefix_len / PAGE,
        "entries own floor pages"
    );
    let mut lane_pages = entry.pages.clone();
    let mut suffix = lease(serving, window_pages(ids.len()) - prefix_len / PAGE);
    lane_pages.extend(suffix.pages().iter().map(|page| *page as i32));
    serving.prefix_finish_hit_session(
        admission.ticket,
        prefix_len,
        admission.resume.prefix_slot,
        admission.resume.snapshot_slot,
        ids,
        store,
        session,
        &lane_pages,
        Some(&mut suffix),
        false,
        false,
        StateArm::Dense,
    );
    HitTurn {
        prefix_len,
        snapshot_slot: admission.resume.snapshot_slot,
        store,
        lane_pages,
        suffix,
    }
}

fn owned_pages(serving: &Serving, span: usize) -> usize {
    serving
        .cached
        .iter()
        .find(|entry| entry.key.span() == span)
        .unwrap_or_else(|| panic!("an entry at {span}: {:?}", spans(serving)))
        .lease
        .as_ref()
        .map_or(0, ember_core::PageLease::len)
}

/// The recorded conversation: every turn after the first restores exactly
/// the previous prompt, prefills only `P_prev..P` with no page split, and
/// checkpoints its own exact end once, before decoding. Without evidence the
/// same admission splits at the whole-page floor, as today.
#[test]
fn a_recorded_conversation_resumes_at_each_previous_prompt_end() {
    let mut serving = continue_serving(true);
    let first = prompt(REAL_47[0]);
    let fresh = admit(&mut serving, &first);
    assert_eq!(fresh.resume.prefix_len, 0);
    let (names, windows) = ladder(&serving, first.len(), &fresh.resume, true);
    assert_one_snapshot_before_decode(&names);
    assert_tiles(&windows, 0, first.len(), &names);
    let (store, _first_lease) = fresh_turn(&mut serving, &first, true);
    assert_eq!(store, REAL_47[0], "a fresh turn checkpoints its exact end");

    let mut leases = Vec::new();
    for pair in REAL_47.windows(2) {
        let (previous, now) = (pair[0], pair[1]);
        let ids = prompt(now);
        let admission = admit(&mut serving, &ids);
        assert_eq!(
            admission.resume.prefix_len, previous,
            "turn of {now} restores the previous prompt whole"
        );
        let (names, windows) = ladder(&serving, now, &admission.resume, true);
        assert_eq!(names[0], "restore1", "{names:?}");
        assert_one_snapshot_before_decode(&names);
        assert_tiles(&windows, previous, now, &names);

        // No evidence: the same restore, but the checkpoint is the
        // whole-page floor and the prefill splits there.
        let floor = synthetic_span(now, PAGE);
        let (split_names, split) = ladder(&serving, now, &admission.resume, false);
        assert_tiles(&split, previous, now, &split_names);
        assert!(
            split.iter().any(|(_, end)| *end == floor),
            "without evidence the prefill splits at {floor}: {split:?}"
        );
        serving.release_prefix(admission.resume.prefix_slot);

        let turn = hit_turn(&mut serving, &ids, true);
        assert_eq!(turn.prefix_len, previous);
        assert_eq!(turn.store, now, "the checkpoint is the exact prompt end");
        leases.push(turn.suffix);
    }
    assert_eq!(spans(&serving), REAL_47, "one chain, one entry per turn");
}

/// Entries own whole pages only: a chain child owns
/// `[floor(P_prev / page), floor(P / page))`, the partial tail page stays in
/// the snapshot row, a child that adds no whole page owns none, the reader's
/// strict clear starts at the partial page, and dropping the cache and the
/// request leases returns every page.
#[test]
fn exact_entries_own_floor_pages_and_return_them() {
    let mut serving = continue_serving(true);
    let baseline = free_pages(&serving);
    let mut requests = Vec::new();
    let (_, first_lease) = fresh_turn(&mut serving, &prompt(REAL_47[0]), true);
    requests.push(first_lease);
    assert_eq!(owned_pages(&serving, REAL_47[0]), REAL_47[0] / PAGE);
    let mut window = Vec::new();
    for pair in REAL_47[..3].windows(2) {
        let turn = hit_turn(&mut serving, &prompt(pair[1]), true);
        assert_eq!(
            owned_pages(&serving, pair[1]),
            pair[1] / PAGE - pair[0] / PAGE,
            "the child of {} at {} owns only its new whole pages",
            pair[0],
            pair[1]
        );
        window = turn.lane_pages;
        requests.push(turn.suffix);
    }
    let last = REAL_47[2];
    assert_eq!(
        crate::serve::cache::strict_window_ids(last, PAGE, &window),
        &window[last / PAGE..],
        "the strict clear starts at the partial page the reader staged"
    );

    // A turn that adds tokens but no whole page: a zero-owned chain child.
    let short = last + 9;
    assert_eq!(short / PAGE, last / PAGE);
    let turn = hit_turn(&mut serving, &prompt(short), true);
    assert_eq!(turn.prefix_len, last);
    assert_eq!(turn.store, short);
    assert!(spans(&serving).contains(&short), "{:?}", spans(&serving));
    assert_eq!(owned_pages(&serving, short), 0);
    requests.push(turn.suffix);

    let owned: usize = serving
        .cached
        .iter()
        .map(|entry| entry.lease.as_ref().map_or(0, ember_core::PageLease::len))
        .sum();
    assert_eq!(owned, short / PAGE, "the chain owns each whole page once");
    drop(requests);
    assert_eq!(free_pages(&serving), baseline - owned);
    serving.cached.clear();
    assert_eq!(free_pages(&serving), baseline, "every page returns");
}

/// Whole blocks cannot distinguish these forks: only one token inside the
/// partial page differs. Capacity can hold two child rows' KV pages. Holding
/// a reader on the older child makes the middle fork the sole eviction
/// candidate; its next request must fall back to the common head, not restore
/// the surviving sibling's row at the same span.
#[test]
fn exact_forks_restore_the_right_row_after_a_pinned_sibling_eviction() {
    let mut serving = continue_serving(true);
    serving.prefix_boot.as_mut().unwrap().capacity_pages = Some(2);
    let head = prompt(79);
    drop(fresh_turn(&mut serving, &head, true));
    let forks = [10_001, 10_002, 10_003].map(|marker| {
        let mut ids = prompt(PAGE + 71);
        ids[PAGE + 23] = marker; // neither the midpoint nor the last token
        ids
    });

    let store_fork = |serving: &mut Serving, ids: &[u32]| {
        let turn = hit_turn(serving, ids, true);
        assert_eq!((turn.prefix_len, turn.store), (head.len(), ids.len()));
        turn.snapshot_slot
    };
    let first = store_fork(&mut serving, &forks[0]);
    let held = admit(&mut serving, &forks[0]);
    assert_eq!(held.resume.prefix_slot, first);
    let middle = store_fork(&mut serving, &forks[1]);
    let check = |serving: &mut Serving, ids: &[u32], expected: (usize, i64)| {
        let a = admit(serving, ids);
        let r = a.resume;
        assert_eq!(
            (r.prefix_len, r.prefix_slot),
            expected,
            "fork {}, query length {}",
            ids[PAGE + 23],
            ids.len()
        );
        serving.prefix_finish_hit(a.ticket, r.prefix_len, r.prefix_slot, r.snapshot_slot);
    };
    check(&mut serving, &forks[1], (forks[1].len(), middle));
    let last = store_fork(&mut serving, &forks[2]);
    let r = held.resume;
    serving.prefix_finish_hit(held.ticket, r.prefix_len, r.prefix_slot, r.snapshot_slot);

    // A transcript ledger, not a scan of the implementation's cached keys.
    // Check truncated, exact and continued prompts for every fork. Length
    // alone cannot catch selecting a sibling: compare the source row too.
    let survivors = [(&head, FIRST_ROW), (&forks[0], first), (&forks[2], last)];
    for fork in &forks {
        let mut query = fork.clone();
        query.push(99_999);
        for len in [fork.len() - 1, fork.len(), query.len()] {
            let ids = &query[..len];
            let expected = survivors
                .iter()
                .filter(|(tokens, _)| ids.starts_with(tokens))
                .map(|(tokens, row)| (tokens.len(), *row))
                .max()
                .expect("every query continues the head");
            check(&mut serving, ids, expected);
        }
    }
}

/// The failed restore still owns a read lease, not a reusable snapshot. A
/// full prefill that finishes before that reader releases can publish the
/// same span at its own row. Retiring the failed row must leave the new hit.
#[test]
fn a_poisoned_reader_does_not_suppress_a_fresh_exact_checkpoint() {
    let mut serving = continue_serving(true);
    let ids = prompt(PAGE + 71);
    drop(fresh_turn(&mut serving, &ids, true));

    let reader = admit(&mut serving, &ids);
    let old = reader.resume;
    assert_eq!((old.prefix_len, old.prefix_slot), (ids.len(), FIRST_ROW));
    serving.invalidate_prefix_entry(old.prefix_slot, "refused restore completion record");

    let fresh = admit(&mut serving, &ids);
    assert_eq!(fresh.resume.prefix_len, 0);
    let new_row = fresh.resume.snapshot_slot;
    assert_ne!(new_row, old.prefix_slot);
    drop(fresh_turn_at(&mut serving, &ids, true, new_row));
    serving.prefix_finish_miss(fresh.ticket, true, new_row);
    serving.finish_prefix_refused(reader.ticket, old.prefix_slot, old.snapshot_slot);

    let replay = admit(&mut serving, &ids);
    let r = replay.resume;
    assert_eq!((r.prefix_len, r.prefix_slot), (ids.len(), new_row));
    serving.prefix_finish_hit(replay.ticket, r.prefix_len, r.prefix_slot, r.snapshot_slot);
}

/// A client that re-renders the previous prompt's last token differently (a
/// rewritten history, a mode switch) misses the exact entry: the lookup takes
/// the deepest resident prefix, and the new checkpoint is a second child that
/// leaves the first resident.
#[test]
fn a_changed_last_token_falls_back_to_the_deepest_prefix() {
    let mut serving = continue_serving(true);
    let (_, _first) = fresh_turn(&mut serving, &prompt(REAL_47[0]), true);
    let second = hit_turn(&mut serving, &prompt(REAL_47[1]), true);
    let mut changed = prompt(REAL_47[2]);
    changed[REAL_47[1] - 1] += 1_000_000;
    let third = hit_turn(&mut serving, &changed, true);
    assert_eq!(third.prefix_len, REAL_47[0], "the deepest matching entry");
    assert_eq!(third.store, REAL_47[2]);
    assert_eq!(spans(&serving), [REAL_47[0], REAL_47[1], REAL_47[2]]);
    drop((second, third));
}

/// Without render evidence (dropped reasoning, a forced tool choice) a turn
/// keeps the whole-page store and the split ladder, even on a switched-on
/// boot.
#[test]
fn no_evidence_keeps_the_floor_store() {
    let mut serving = continue_serving(true);
    let ids = prompt(REAL_47[0]);
    let session = synthetic_span(ids.len(), PAGE);
    assert_eq!(
        serving.mtp_store_boundary(ids.len(), session, 0, serving.prefix_exact(false)),
        session
    );
    let (store, _first) = fresh_turn(&mut serving, &ids, false);
    assert_eq!(store, session);
    let next = prompt(REAL_47[1]);
    let admission = admit(&mut serving, &next);
    assert_eq!(admission.resume.prefix_len, session);
    let (names, windows) = ladder(&serving, next.len(), &admission.resume, false);
    let floor = synthetic_span(next.len(), PAGE);
    assert!(
        windows.iter().any(|(_, end)| *end == floor),
        "{names:?} {windows:?}"
    );
    serving.release_prefix(admission.resume.prefix_slot);
    let turn = hit_turn(&mut serving, &next, false);
    assert_eq!(turn.store, floor);
    assert_eq!(spans(&serving), [session, floor]);
}

/// Off (the default) the policy is `--exact-resume`'s: an unaligned entry
/// has no restore window, and a fresh turn stores its whole-page floor.
#[test]
fn switched_off_nothing_is_unaligned() {
    let mut serving = continue_serving(true);
    let (_, _first) = fresh_turn(&mut serving, &prompt(REAL_47[0]), true);
    serving.exact_continue = false;
    assert_eq!(serving.prefix_exact(true), PrefixExact::Resume);
    let entry = serving.cached.front().expect("the exact entry");
    assert_eq!(entry.key.span(), REAL_47[0]);
    assert!(
        restore_destination(entry, REAL_47[1], BUDGET, PAGE, None, PrefixExact::Resume).is_none()
    );
    let window = restore_destination(entry, REAL_47[1], BUDGET, PAGE, None, PrefixExact::Continue)
        .expect("on, the unaligned entry restores");
    assert_eq!(window.restored_pages, REAL_47[0] / PAGE);
    assert_eq!(
        admit(&mut serving, &prompt(REAL_47[1])).resume.prefix_len,
        0,
        "off, the unaligned entry is never a hit"
    );
    let session = synthetic_span(REAL_47[0], PAGE);
    assert_eq!(
        serving.mtp_store_boundary(REAL_47[0], session, 0, serving.prefix_exact(true)),
        session
    );
}

/// An identical re-send of an unaligned prompt restores it whole and samples
/// with `resume`: no prefill, no checkpoint.
#[test]
fn an_unaligned_identical_resend_resumes_whole() {
    let mut serving = continue_serving(true);
    let ids = prompt(REAL_47[0]);
    let (_, _first) = fresh_turn(&mut serving, &ids, true);
    let admission = admit(&mut serving, &ids);
    assert_eq!(admission.resume.prefix_len, ids.len());
    let (names, windows) = ladder(&serving, ids.len(), &admission.resume, true);
    assert_eq!(names[..2], ["restore1".to_string(), "resume1".to_string()]);
    assert!(
        names
            .iter()
            .all(|name| !name.contains("prefill") && !name.starts_with("snapshot")),
        "{names:?}"
    );
    assert!(windows.is_empty());
    assert_eq!(
        serving.mtp_store_boundary(
            ids.len(),
            synthetic_span(ids.len(), PAGE),
            ids.len(),
            serving.prefix_exact(true)
        ),
        0,
        "a full hit stores nothing"
    );
}

/// #1032 card (c52980): `turn_continue_check`'s 79-token opener and the tools
/// probe's 17-token chat turn restored nothing on an `--exact-continue` boot.
/// The exact store ends inside page 0, so the entry owns no whole page (its
/// row carries that page) and the lookup and the restore window both refused
/// a zero-page entry. The next turn now restores the whole short prompt, and
/// an identical re-send of it is a full hit.
#[test]
fn a_prompt_inside_its_first_page_restores_on_the_next_turn() {
    // (opener, next turn): the check's turn 2 adds an assistant reply and a
    // GSM8K question to its 79-token opener [the next lengths are synthetic].
    for (first, next) in [(79, 215), (17, 40)] {
        let mut serving = continue_serving(true);
        let baseline = free_pages(&serving);
        let (store, opener) = fresh_turn(&mut serving, &prompt(first), true);
        assert_eq!(store, first, "the exact end is the checkpoint");
        let entry = serving.cached.front().expect("the opener's entry");
        assert_eq!((entry.stored_pages, entry.pages.len()), (0, 0));
        drop(opener);

        let ids = prompt(next);
        let admission = admit(&mut serving, &ids);
        assert_eq!(admission.resume.prefix_len, first, "{first} -> {next}");
        let (names, windows) = ladder(&serving, next, &admission.resume, true);
        assert_eq!(names[0], "restore1", "{names:?}");
        assert_tiles(&windows, first, next, &names);
        serving.release_prefix(admission.resume.prefix_slot);

        let turn = hit_turn(&mut serving, &ids, true);
        assert_eq!((turn.prefix_len, turn.store), (first, next));
        assert_eq!(
            crate::serve::cache::strict_window_ids(first, PAGE, &turn.lane_pages),
            &turn.lane_pages[..],
            "the reader staged page 0 from its own lease and clears it"
        );
        let resend = admit(&mut serving, &ids);
        assert_eq!(resend.resume.prefix_len, next, "an identical re-send");
        serving.release_prefix(resend.resume.prefix_slot);
        drop(turn.suffix);
        serving.cached.clear();
        assert_eq!(free_pages(&serving), baseline, "every page returns");
    }
}

/// Without render-continuation evidence (e.g. a plain no-tools chat prompt),
/// an `--exact-continue` boot still checkpoints a sub-page prompt (`< PAGE`)
/// at its exact end because no whole-page split exists, and allows concurrent
/// shared readers on that zero-whole-page pooled entry (`may_share_reader`).
#[test]
fn no_evidence_subpage_prompt_checkpoints_and_shares_concurrent_readers() {
    let mut serving = continue_serving(true);
    let ids = prompt(91);
    assert_eq!(
        serving.prefix_exact(false),
        PrefixExact::ResumeUnaligned,
        "continue boot without render evidence runs ResumeUnaligned"
    );
    assert_eq!(
        serving.mtp_store_boundary(ids.len(), 0, 0, serving.prefix_exact(false)),
        ids.len(),
        "sub-page prompt with no whole-page split checkpoints its exact end"
    );

    let fresh_resume = crate::contract_stage::Resume {
        prefix_len: 0,
        prefix_slot: 0,
        snapshot_slot: FIRST_ROW,
        generation: 1,
        page_base: 0,
    };
    let (names, windows) = ladder(&serving, ids.len(), &fresh_resume, false);
    assert_one_snapshot_before_decode(&names);
    assert_tiles(&windows, 0, ids.len(), &names);

    let (store, opener) = fresh_turn(&mut serving, &ids, false);
    assert_eq!(store, ids.len());
    assert_eq!(serving.cached.len(), 1);
    assert_eq!(serving.cached[0].stored_pages, 0);
    assert!(serving.cached[0].pages.is_empty());
    assert!(serving.cached[0].lease.is_some());
    drop(opener);

    // Admit four concurrent identical readers against the zero-page entry: all
    // four must hit exact-resume via `may_share_reader()` instead of `in_use`.
    let mut admissions = Vec::new();
    for _ in 0..4 {
        let admission = admit(&mut serving, &ids);
        assert_eq!(admission.resume.prefix_len, ids.len());
        assert_eq!(admission.resume.prefix_slot, FIRST_ROW);
        assert!(serving.cached[0].may_share_reader());
        admissions.push(admission);
    }
    assert_eq!(serving.cached[0].shared_readers, 3);
    for admission in admissions {
        serving.release_prefix(admission.resume.prefix_slot);
    }
    assert!(!serving.cached[0].in_use);
}

/// Without render evidence on a multi-page prompt (`16,381`-token analogue),
/// a normal turn keeps the whole-page floor on Turn 1, captures the unaligned
/// prompt end as a zero-new-page chain child on Turn 2, and exact-resumes on
/// Turn 3; a `budget == 1` non-shared-head scout captures the exact end on
/// Turn 1 directly while a cold `shared_head` turn still keeps the shared head.
#[test]
fn no_evidence_multipage_repeat_and_budget_one_scout_reach_exact_resume() {
    let mut serving = continue_serving(true);
    let ids = prompt(PAGE * 3 + 125); // analogue of 16,381 = 127*128 + 125
    let floor = synthetic_span(ids.len(), PAGE);
    assert_eq!(floor, PAGE * 3);

    // Turn 1 (`budget = 8`, no evidence): keeps whole-page floor.
    let (store1, lease1) = fresh_turn(&mut serving, &ids, false);
    assert_eq!(store1, floor);
    drop(lease1);

    // Turn 2 (identical prompt, restores `floor`): no new whole-page boundary
    // remains past `floor`, so `ResumeUnaligned` checkpoints `ids.len()`.
    assert_eq!(
        serving.mtp_store_boundary(ids.len(), floor, floor, serving.prefix_exact(false)),
        ids.len()
    );
    let turn2 = hit_turn(&mut serving, &ids, false);
    assert_eq!((turn2.prefix_len, turn2.store), (floor, ids.len()));
    assert_eq!(spans(&serving), [floor, ids.len()]);
    drop(turn2);

    // Turn 3: exact full-prompt hit -> `restore1` + `resume1`, zero prefill.
    let turn3 = admit(&mut serving, &ids);
    assert_eq!(turn3.resume.prefix_len, ids.len());
    let (names, windows) = ladder(&serving, ids.len(), &turn3.resume, false);
    assert_eq!(names[..2], ["restore1".to_string(), "resume1".to_string()]);
    assert!(windows.is_empty());
    serving.release_prefix(turn3.resume.prefix_slot);

    // `budget == 1` scout (cold, `!cold_reply_head`): checkpoints exact end directly.
    assert_eq!(
        serving.prefix_exact_for_budget(false, 1, false),
        PrefixExact::Continue
    );
    assert_eq!(
        serving.mtp_store_boundary(
            ids.len(),
            floor,
            0,
            serving.prefix_exact_for_budget(false, 1, false),
        ),
        ids.len()
    );
    // Cold `shared_head` (`cold_reply_head == true`) never skips its shared head.
    assert_eq!(
        serving.prefix_exact_for_budget(false, 1, true),
        PrefixExact::ResumeUnaligned
    );
    assert_eq!(
        serving.mtp_store_boundary(
            ids.len(),
            floor,
            0,
            serving.prefix_exact_for_budget(false, 1, true),
        ),
        floor
    );
}

/// Run one admitted thinking-mode turn through `resolve_admission_checkpoint`,
/// `mtp_store_boundary`, `prefix_store` / `prefix_finish_hit_session`,
/// `stamp_snapshot_writer`, and `note_trailing_anchor_committed`.
#[allow(clippy::too_many_arguments)]
fn run_thinking_turn(
    serving: &mut Serving,
    ids: &[u32],
    shared_session_boundary: usize,
    own_session_boundary: usize,
    replay_anchor: usize,
    shared_head: bool,
    exact_end_ok: bool,
    budget: u32,
) -> (
    usize,
    usize,
    crate::serve::plan::AdmissionCheckpointPlan,
    ember_core::PageLease,
) {
    let admission = admit(serving, ids);
    let prefix_len = admission.resume.prefix_len;
    let matched_slot = (prefix_len > 0).then_some(admission.resume.prefix_slot);
    let plan = serving.resolve_admission_checkpoint(
        ids,
        budget,
        shared_session_boundary,
        own_session_boundary,
        replay_anchor,
        shared_head,
        exact_end_ok,
        matched_slot,
        prefix_len,
        false,
    );
    let exact = serving.prefix_exact_for_budget(
        plan.exact_end_ok,
        budget,
        plan.cold_reply_head || plan.cold_shared_head,
    );
    let store = serving.mtp_store_boundary(ids.len(), plan.session_boundary, prefix_len, exact);
    let snapshot_slot = admission.resume.snapshot_slot;
    let lease_out = if prefix_len == 0 {
        let total = window_pages(ids.len());
        let mut request = lease(serving, total);
        let page_ids: Vec<i32> = request.pages().iter().map(|id| *id as i32).collect();
        let stored = serving.prefix_store(
            ids,
            store,
            plan.session_boundary,
            false,
            snapshot_slot,
            0,
            &page_ids,
            Some(&mut request),
            total,
            StateArm::Dense,
            &[],
            false,
        );
        assert!(
            stored,
            "fresh thinking turn store at {store} (boundary={}) suppressed: {:?}",
            plan.session_boundary, serving.metrics.session_store_suppressed
        );
        serving.prefix_finish_miss(admission.ticket, true, snapshot_slot);
        serving.stamp_snapshot_writer(snapshot_slot, 0, admission.resume.generation);
        serving.note_trailing_anchor_committed(
            snapshot_slot,
            ids,
            plan.probed_trailing_anchor,
            plan.suppressed_trailing_anchor,
        );
        request
    } else {
        let entry_pages = serving
            .cached
            .iter()
            .find(|entry| entry.slot == admission.resume.prefix_slot)
            .expect("restored entry")
            .pages
            .clone();
        let mut lane_pages = entry_pages;
        let mut suffix = lease(serving, window_pages(ids.len()) - prefix_len / PAGE);
        lane_pages.extend(suffix.pages().iter().map(|page| *page as i32));
        let extended = serving.prefix_finish_hit_session(
            admission.ticket,
            prefix_len,
            admission.resume.prefix_slot,
            snapshot_slot,
            ids,
            store,
            plan.session_boundary,
            &lane_pages,
            Some(&mut suffix),
            false,
            false,
            StateArm::Dense,
        );
        if extended {
            serving.stamp_snapshot_writer(snapshot_slot, 0, admission.resume.generation);
            serving.note_trailing_anchor_committed(
                snapshot_slot,
                ids,
                plan.probed_trailing_anchor,
                plan.suppressed_trailing_anchor,
            );
        }
        suffix
    };
    (prefix_len, store, plan, lease_out)
}

/// Regression test for the thinking-mode multi-turn prefix bug (Refs #2334):
/// - Cold Turn 1 with `shared_head = true` still checkpoints `shared_boundary`
///   (`#1032` invariant).
/// - Warm Turn 1 (restoring `shared_boundary = 1280`) with `exact_end_ok = false`
///   promotes out of the warm shared head to its exact interior `replay_anchor`
///   (`2534`, right before `<think>\n`) instead of falling through to
///   `prompt_len = 2537` past `<think>\n`.
/// - Stripped Turn 2 (diverging at `2534`) restores all `2534` tokens instead
///   of falling back to `1280` (or page-floored `2432`).
/// - Without `--exact-continue`, warm Turn 1 still promotes to whole-page
///   `own_session_boundary = 2432`.
#[test]
fn warm_shared_head_thinking_turn_promotes_to_replay_anchor_and_preserves_turn2_reuse() {
    let mut serving = continue_serving(true);
    let shared_boundary = PAGE * 10; // 1280
    let own_boundary = PAGE * 19; // 2432
    let replay_anchor = 2534usize; // unaligned interior anchor before <think>\n
    let prompt_len = 2537usize;

    // Shared system preamble (0..1280), distinct task A vs B (1280..2534), <think>\n (2534..2537).
    let shared: Vec<u32> = (10_000..10_000 + shared_boundary as u32).collect();
    let mut turn1_a = shared.clone();
    turn1_a.extend(20_000..20_000 + (replay_anchor - shared_boundary) as u32);
    turn1_a.extend([99_001, 99_002, 99_003]);
    assert_eq!(turn1_a.len(), prompt_len);

    // Cold Turn 1A: must still publish `shared_boundary = 1280` (#1032).
    let (pf1a, store1a, plan1a, lease1a) = run_thinking_turn(
        &mut serving,
        &turn1_a,
        shared_boundary,
        own_boundary,
        replay_anchor,
        true,
        false,
        64,
    );
    assert_eq!(pf1a, 0);
    assert!(plan1a.cold_shared_head);
    assert_eq!(plan1a.session_boundary, shared_boundary);
    assert_eq!(plan1a.probed_trailing_anchor, None);
    assert_eq!(store1a, shared_boundary);
    drop(lease1a);

    // Warm Turn 1B: same shared preamble, distinct task, thinking suffix `<think>\n`.
    let mut turn1_b = shared.clone();
    turn1_b.extend(30_000..30_000 + (replay_anchor - shared_boundary) as u32);
    turn1_b.extend([99_001, 99_002, 99_003]);
    assert_eq!(turn1_b.len(), prompt_len);

    // Dense session ladder also splits cleanly at the unaligned replay_anchor.
    let warm_resume = crate::contract_stage::Resume {
        prefix_len: shared_boundary,
        prefix_slot: FIRST_ROW,
        snapshot_slot: FIRST_ROW + 1,
        generation: 2,
        page_base: 0,
    };
    let (names, windows) = serving
        .plan_ladder(
            prompt_len,
            64,
            &warm_resume,
            &[],
            None,
            false,
            true,
            replay_anchor,
            false,
            false,
            false,
            true,
        )
        .expect("dense session ladder at unaligned replay_anchor");
    let flat_windows: Vec<(usize, usize)> = windows.into_iter().flatten().collect();
    assert_one_snapshot_before_decode(&names);
    assert_tiles(&flat_windows, shared_boundary, prompt_len, &names);
    assert!(
        flat_windows.iter().any(|&(_, end)| end == replay_anchor),
        "dense ladder must split at exact replay_anchor {replay_anchor}: {flat_windows:?}"
    );

    let (pf1b, store1b, plan1b, lease1b) = run_thinking_turn(
        &mut serving,
        &turn1_b,
        shared_boundary,
        own_boundary,
        replay_anchor,
        true,
        false,
        64,
    );
    assert_eq!(pf1b, shared_boundary);
    assert!(!plan1b.cold_shared_head);
    assert!(!plan1b.exact_end_ok);
    assert_eq!(plan1b.session_boundary, replay_anchor);
    assert_eq!(plan1b.probed_trailing_anchor, Some(replay_anchor));
    assert_eq!(store1b, replay_anchor);
    drop(lease1b);

    // Stripped Turn 2B: matches 0..2534, diverges at 2534 (client stripped `<think>\n`),
    // adds answer + user turn 2 + new `<think>\n` at 3097..3100.
    let mut turn2_b = turn1_b[..replay_anchor].to_vec();
    let turn2_anchor = 3097usize;
    turn2_b.extend(40_000..40_000 + (turn2_anchor - replay_anchor) as u32);
    turn2_b.extend([99_001, 99_002, 99_003]);
    let (pf2b, store2b, plan2b, lease2b) = run_thinking_turn(
        &mut serving,
        &turn2_b,
        (turn2_anchor / PAGE) * PAGE,
        (turn2_anchor / PAGE) * PAGE,
        turn2_anchor,
        false,
        false,
        64,
    );
    assert_eq!(
        pf2b, replay_anchor,
        "stripped Turn 2 must restore 100% of Turn 1's pre-<think> prompt ({replay_anchor}), not fall back to {shared_boundary}"
    );
    assert_eq!(store2b, turn2_anchor);
    assert_eq!(plan2b.probed_trailing_anchor, Some(turn2_anchor));
    assert_eq!(
        serving.trailing_anchor_gate.probe_stride(),
        1,
        "stripped continuation must keep probe stride pinned at 1"
    );
    drop(lease2b);

    // Non-`--exact-continue` boot: warm shared head still promotes to whole-page
    // `own_session_boundary = 2432` instead of staying stuck at `1280`.
    let mut non_continue = continue_serving(false);
    let (_, store_cold, _, lease_c) = run_thinking_turn(
        &mut non_continue,
        &turn1_a,
        shared_boundary,
        own_boundary,
        replay_anchor,
        true,
        false,
        64,
    );
    assert_eq!(store_cold, shared_boundary);
    drop(lease_c);
    let (pf_warm, store_warm, plan_warm, lease_w) = run_thinking_turn(
        &mut non_continue,
        &turn1_b,
        shared_boundary,
        own_boundary,
        replay_anchor,
        true,
        false,
        64,
    );
    assert_eq!(pf_warm, shared_boundary);
    assert_eq!(plan_warm.session_boundary, own_boundary);
    assert_eq!(store_warm, own_boundary);
    drop(lease_w);
}

/// Regression test for the `#2343` live Aider primer incident (`c133137` /
/// `c133156` / `c133204`, Refs #2334):
/// - A cold primer (`prefix_len == 0`, `shared_head == false`, `budget > 1`)
///   such as `[system + few-shot (1,408 tok), user("Reply OK") (16 tok), <think>\n]`
///   MUST checkpoint its whole-page floor (`1,408`), slicing off its private
///   sub-page tail and seeding the reusable preamble (and `cold_shared_head_key`
///   must coalesce concurrent cold arrivals on `1,408`, not private `1,424`).
/// - Warm Turn-1 exercises hit `1,408` (`prefix_len > 0`) and promote to their
///   exact unaligned `replay_anchor` (`2,533`) as chain children of `1,408`,
///   leaving `1,408` resident in the cache tree.
/// - Aider Turn 2 with a mutated file block before Turn 1's end hits `1,408`
///   (instead of `0` cold miss).
/// - Aider Turn 2 with preserved Turn 1 and stripped `<think>\n` hits `2,533`
///   (preserving 100% of `#2343`'s unaligned Turn-2 reuse).
/// - Identical Copy #2 (`r1..r4`) hits `2,533` and extends `2,533 -> 2,534`,
///   while Copy #3 full-hits `2,534`.
/// - A cold sub-page prompt (`own_boundary == 0`, `prompt_len < page`) still
///   checkpoints its exact pre-`<think>` `replay_anchor` directly.
#[test]
fn aider_primer_cold_miss_seeds_whole_page_preamble_for_exercises_and_turn2() {
    let mut serving = continue_serving(true);
    let preamble_len = PAGE * 11; // 1,408 tokens (exact live Aider preamble floor)
    let preamble: Vec<u32> = (10_000..10_000 + preamble_len as u32).collect();

    // 1. Cold Aider primer: 1,408-tok preamble + 16-tok dummy user ("Reply OK") + 1-tok <think>\n.
    let mut primer = preamble.clone();
    primer.extend(20_000..20_016);
    let primer_anchor = primer.len(); // 1,424
    primer.push(99_001); // <think>\n -> prompt_len = 1,425
    assert_eq!(primer_anchor, 1_424);
    assert_eq!(primer.len(), 1_425);

    let (pf_primer, store_primer, plan_primer, lease_primer) = run_thinking_turn(
        &mut serving,
        &primer,
        preamble_len,
        preamble_len,
        primer_anchor,
        false,
        false,
        16,
    );
    assert_eq!(pf_primer, 0);
    assert_eq!(plan_primer.session_boundary, preamble_len);
    assert_eq!(plan_primer.probed_trailing_anchor, None);
    assert_eq!(store_primer, preamble_len);
    drop(lease_primer);

    // 2. Exercise A Turn 1 (2,534 tok): hits `1,408` and extends to unaligned
    //    `replay_anchor = 2,533` as a chain child, preserving `1,408`.
    let mut ex_a = preamble.clone();
    ex_a.extend(30_000..31_125); // 1,125 exercise tokens -> anchor 2,533
    let ex_a_anchor = ex_a.len();
    ex_a.push(99_001); // prompt_len = 2,534
    let ex_a_floor = (ex_a_anchor / PAGE) * PAGE; // 2,432
    let (pf_a1, store_a1, plan_a1, lease_a1) = run_thinking_turn(
        &mut serving,
        &ex_a,
        ex_a_floor,
        ex_a_floor,
        ex_a_anchor,
        false,
        false,
        64,
    );
    assert_eq!(
        pf_a1, preamble_len,
        "Exercise A Turn 1 must hit primer's whole-page preamble {preamble_len}"
    );
    assert_eq!(plan_a1.session_boundary, ex_a_anchor);
    assert_eq!(plan_a1.probed_trailing_anchor, Some(ex_a_anchor));
    assert_eq!(store_a1, ex_a_anchor);
    drop(lease_a1);

    // 3. Distinct Exercise B Turn 1: also hits `1,408` and promotes to its own replay_anchor.
    let mut ex_b = preamble.clone();
    ex_b.extend(40_000..40_950);
    let ex_b_anchor = ex_b.len();
    ex_b.push(99_001);
    let ex_b_floor = (ex_b_anchor / PAGE) * PAGE;
    let (pf_b1, store_b1, _, lease_b1) = run_thinking_turn(
        &mut serving,
        &ex_b,
        ex_b_floor,
        ex_b_floor,
        ex_b_anchor,
        false,
        false,
        64,
    );
    assert_eq!(pf_b1, preamble_len);
    assert_eq!(store_b1, ex_b_anchor);
    drop(lease_b1);

    // 4. Exercise A Turn 2 with MUTATED file block (diverges right after `1,408`):
    //    must hit `1,408` (fixing the 0/344 Turn-2 miss regression in c133156).
    let mut ex_a_t2_mutated = preamble.clone();
    ex_a_t2_mutated.extend(50_000..51_250);
    let ex_a_t2_mut_anchor = ex_a_t2_mutated.len();
    ex_a_t2_mutated.push(99_001);
    let ex_a_t2_mut_floor = (ex_a_t2_mut_anchor / PAGE) * PAGE;
    let (pf_a2_mut, store_a2_mut, _, lease_a2_mut) = run_thinking_turn(
        &mut serving,
        &ex_a_t2_mutated,
        ex_a_t2_mut_floor,
        ex_a_t2_mut_floor,
        ex_a_t2_mut_anchor,
        false,
        false,
        64,
    );
    assert_eq!(
        pf_a2_mut, preamble_len,
        "mutated-file Turn 2 must still hit primer's {preamble_len}-token preamble, not miss cold"
    );
    assert_eq!(store_a2_mut, ex_a_t2_mut_anchor);
    drop(lease_a2_mut);

    // 5. Exercise A Turn 2 with PRESERVED Turn 1 and stripped `<think>\n`:
    //    must hit exact unaligned `ex_a_anchor = 2,533`.
    let mut ex_a_t2_preserved = ex_a[..ex_a_anchor].to_vec();
    ex_a_t2_preserved.extend(60_000..60_400);
    let ex_a_t2_pres_anchor = ex_a_t2_preserved.len();
    ex_a_t2_preserved.push(99_001);
    let ex_a_t2_pres_floor = (ex_a_t2_pres_anchor / PAGE) * PAGE;
    let (pf_a2_pres, store_a2_pres, _, lease_a2_pres) = run_thinking_turn(
        &mut serving,
        &ex_a_t2_preserved,
        ex_a_t2_pres_floor,
        ex_a_t2_pres_floor,
        ex_a_t2_pres_anchor,
        false,
        false,
        64,
    );
    assert_eq!(
        pf_a2_pres, ex_a_anchor,
        "preserved-prefix Turn 2 with stripped <think> must hit exact replay_anchor {ex_a_anchor}"
    );
    assert_eq!(store_a2_pres, ex_a_t2_pres_anchor);
    drop(lease_a2_pres);

    // 6. Identical Copy #2 and Copy #3 of Exercise A Turn 1 (`r1..r4` fan-out):
    //    Copy #2 hits `2,533` and extends `2,533 -> 2,534`; Copy #3 full-hits `2,534`.
    let (pf_a_dup2, store_a_dup2, _, lease_a_dup2) = run_thinking_turn(
        &mut serving,
        &ex_a,
        ex_a_floor,
        ex_a_floor,
        ex_a_anchor,
        false,
        false,
        64,
    );
    assert_eq!(pf_a_dup2, ex_a_anchor);
    assert_eq!(store_a_dup2, ex_a.len());
    drop(lease_a_dup2);

    let adm_a_dup3 = admit(&mut serving, &ex_a);
    assert_eq!(adm_a_dup3.resume.prefix_len, ex_a.len());
    serving.release_prefix(adm_a_dup3.resume.prefix_slot);

    // 7. Cold sub-page prompt (`own_boundary == 0`, `prompt_len = 80 < PAGE`):
    //    no whole-page floor exists, so cold miss stores exact `replay_anchor = 79`.
    let mut subpage_serving = continue_serving(true);
    let mut short: Vec<u32> = (70_000..70_079).collect();
    let short_anchor = short.len(); // 79
    short.push(99_001); // prompt_len = 80
    let (pf_short, store_short, plan_short, lease_short) = run_thinking_turn(
        &mut subpage_serving,
        &short,
        0,
        0,
        short_anchor,
        false,
        false,
        64,
    );
    assert_eq!(pf_short, 0);
    assert_eq!(plan_short.session_boundary, short_anchor);
    assert_eq!(store_short, short_anchor);
    drop(lease_short);
}

/// Identical Turn-1 retries (`query_len == prompt_len`, e.g. `r1..r4` duplicate
/// fan-out) must never advance `TrailingAnchorGate` backoff: a cold miss seeds
/// its whole-page floor (`own_boundary`), Copy #2 promotes to `replay_anchor`,
/// Copy #3 extends to `prompt_len` without advancing backoff, and Copies #4..#7
/// hit `pf = 0` exact resume.
#[test]
fn identical_retry_does_not_advance_trailing_anchor_backoff_and_reaches_exact_resume() {
    let mut serving = continue_serving(true);
    let replay_anchor = 2534usize;
    let prompt_len = 2537usize;
    let own_boundary = (replay_anchor / PAGE) * PAGE;
    let ids = prompt(prompt_len);

    // Copy #1 (cold): checkpoints whole-page `own_boundary = 2432` first.
    let (pf1, store1, plan1, lease1) = run_thinking_turn(
        &mut serving,
        &ids,
        own_boundary,
        own_boundary,
        replay_anchor,
        false,
        false,
        64,
    );
    assert_eq!(pf1, 0);
    assert_eq!(store1, own_boundary);
    assert_eq!(plan1.probed_trailing_anchor, None);
    drop(lease1);

    // Copy #2 (warm on `2432`): promotes to interior `replay_anchor = 2534`.
    let (pf2, store2, plan2, lease2) = run_thinking_turn(
        &mut serving,
        &ids,
        own_boundary,
        own_boundary,
        replay_anchor,
        false,
        false,
        64,
    );
    assert_eq!(pf2, own_boundary);
    assert_eq!(store2, replay_anchor);
    assert_eq!(plan2.probed_trailing_anchor, Some(replay_anchor));
    assert_eq!(serving.trailing_anchor_gate.probe_stride(), 1);
    drop(lease2);

    // Copy #3 (identical prompt): restores `2534`, does NOT advance backoff,
    // and checkpoints `prompt_len = 2537` as a zero-new-page child.
    let (pf3, store3, plan3, lease3) = run_thinking_turn(
        &mut serving,
        &ids,
        own_boundary,
        own_boundary,
        replay_anchor,
        false,
        false,
        64,
    );
    assert_eq!(pf3, replay_anchor);
    assert_eq!(store3, prompt_len);
    assert_eq!(plan3.probed_trailing_anchor, None);
    assert_eq!(serving.trailing_anchor_gate.probe_stride(), 1);
    drop(lease3);

    // Copies #4..#7 (identical prompt): full exact-resume hits (`prefix_len == prompt_len`)
    // and stride stays pinned at `1`.
    for _ in 0..4 {
        let adm = admit(&mut serving, &ids);
        assert_eq!(adm.resume.prefix_len, prompt_len);
        let plan = serving.resolve_admission_checkpoint(
            &ids,
            64,
            own_boundary,
            own_boundary,
            replay_anchor,
            false,
            false,
            Some(adm.resume.prefix_slot),
            adm.resume.prefix_len,
            false,
        );
        assert!(!plan.exact_end_ok);
        assert_eq!(serving.trailing_anchor_gate.probe_stride(), 1);
        serving.release_prefix(adm.resume.prefix_slot);
    }
}

/// Adaptive `TrailingAnchorGate`:
/// - After 4 consecutive strict unstripped continuations, backs off to stride 2
///   and checkpoints `prompt_len` directly in 1 wave while keeping
///   `exact_end_ok == false` (no false render evidence for `reply_continue`).
/// - A single stripped continuation diverging at the skipped anchor resets
///   stride immediately back to `1`.
/// - On a lockstep TP world (`world = true`, non-DP-EP), backoff never suppresses
///   interior anchors so ranks never diverge on ladder shape.
#[test]
fn trailing_anchor_gate_backs_off_for_unstripped_and_instantly_resets_on_stripped_divergence() {
    let mut serving = continue_serving(true);
    let mut history: Vec<u32> = (50_000..50_500).collect(); // 500 tokens

    // Cold Turn 0 seeds the whole-page floor (`384`) so subsequent warm turns
    // probe interior `replay_anchor`s.
    let cold_anchor = history.len();
    history.extend([88_001, 88_002, 88_003]);
    let cold_floor = (cold_anchor / PAGE) * PAGE;
    let (pf0, store0, plan0, lease0) = run_thinking_turn(
        &mut serving,
        &history,
        cold_floor,
        cold_floor,
        cold_anchor,
        false,
        false,
        64,
    );
    assert_eq!(pf0, 0);
    assert_eq!(store0, cold_floor);
    assert_eq!(plan0.probed_trailing_anchor, None);
    drop(lease0);
    history.extend(59_000..59_180);

    // Drive 4 warm turns (3 strict unstripped continuations): stride stays 1 through turn 3.
    for turn in 0..4 {
        let anchor = history.len();
        history.extend([88_001, 88_002, 88_003]); // <think>\n kept verbatim in next turn
        let own_floor = (anchor / PAGE) * PAGE;
        let (pf, store, plan, lease_out) = run_thinking_turn(
            &mut serving,
            &history,
            own_floor,
            own_floor,
            anchor,
            false,
            false,
            64,
        );
        assert!(pf > 0, "warm turn {turn} must hit seeded ancestor");
        assert_eq!(
            store, anchor,
            "turn {turn} still probes anchor before backoff"
        );
        assert_eq!(plan.probed_trailing_anchor, Some(anchor));
        assert!(!plan.exact_end_ok);
        drop(lease_out);
        // Next turn keeps `<think>\n` verbatim and appends assistant+user tokens.
        history.extend((60_000 + turn as u32 * 200)..(60_000 + turn as u32 * 200 + 180));
    }
    assert_eq!(
        serving.trailing_anchor_gate.probe_stride(),
        1,
        "3 strict unstripped continuations keep stride 1 until the 4th arrives"
    );

    // Turn 5 is the 4th strict unstripped continuation: `observe_admission`
    // engages stride-2 backoff on this very turn, skipping the interior split,
    // checkpointing `prompt_len` in 1 wave, keeping `exact_end_ok == false`,
    // and recording the suppressed endpoint.
    let suppressed_anchor = history.len();
    let mut turn6 = history.clone();
    turn6.extend([88_001, 88_002, 88_003]);
    let turn6_len = turn6.len();
    let turn6_floor = (suppressed_anchor / PAGE) * PAGE;
    let (pf6, store6, plan6, lease6) = run_thinking_turn(
        &mut serving,
        &turn6,
        turn6_floor,
        turn6_floor,
        suppressed_anchor,
        false,
        false,
        64,
    );
    assert_eq!(
        serving.trailing_anchor_gate.probe_stride(),
        2,
        "4th strict unstripped continuation must engage stride-2 backoff"
    );
    assert!(pf6 < suppressed_anchor);
    assert!(
        !plan6.exact_end_ok,
        "backoff must never fabricate render evidence"
    );
    assert_eq!(plan6.probed_trailing_anchor, None);
    assert_eq!(plan6.suppressed_trailing_anchor, Some(suppressed_anchor));
    assert_eq!(
        store6, turn6_len,
        "suppressed interior split checkpoints prompt_len directly in 1 wave"
    );
    drop(lease6);

    // Turn 7 switches to a STRIPPED client: matches Turn 6 through
    // `suppressed_anchor`, diverges right at `suppressed_anchor`, so it misses
    // Turn 6's `turn6_len` checkpoint and restores an earlier ancestor.
    // `TrailingAnchorGate` must detect the skipped-anchor digest and reset
    // stride back to `1` immediately, preserving Turn 7's own replay anchor!
    let mut turn7 = turn6[..suppressed_anchor].to_vec();
    turn7.extend(77_000..77_190); // stripped answer + user turn
    let turn7_anchor = turn7.len();
    turn7.extend([88_001, 88_002, 88_003]);
    let turn7_floor = (turn7_anchor / PAGE) * PAGE;
    let (pf7, store7, plan7, lease7) = run_thinking_turn(
        &mut serving,
        &turn7,
        turn7_floor,
        turn7_floor,
        turn7_anchor,
        false,
        false,
        64,
    );
    assert!(pf7 < suppressed_anchor);
    assert_eq!(
        serving.trailing_anchor_gate.probe_stride(),
        1,
        "single stripped miss against a skipped anchor must reset stride to 1"
    );
    assert_eq!(plan7.probed_trailing_anchor, Some(turn7_anchor));
    assert_eq!(store7, turn7_anchor);
    drop(lease7);

    // Lockstep TP world (`world = true`, non-DP-EP): must never back off on warm
    // turns even after repeated unstripped continuations.
    let mut tp = continue_serving(true);
    tp.world = true;
    for _ in 0..8 {
        tp.trailing_anchor_gate.note_unstripped();
    }
    let tp_ids = prompt(515);
    let tp_plan = tp.resolve_admission_checkpoint(
        &tp_ids,
        64,
        384,
        384,
        512,
        false,
        false,
        Some(1),
        384,
        false,
    );
    assert_eq!(tp_plan.session_boundary, 512);
    assert_eq!(tp_plan.probed_trailing_anchor, Some(512));
    assert_eq!(tp_plan.suppressed_trailing_anchor, None);
}

/// Cross-rank Narrow hydration of a cold `shared_head` thinking lane promotes
/// `session_boundary` out of the shared head to `replay_anchor` (or
/// `own_session_boundary` when `--exact-continue` is off) while keeping
/// `exact_end_ok == false`.
#[test]
fn narrow_cross_rank_hydration_promotes_cold_shared_head_thinking_lane() {
    let mut serving = continue_serving(true);
    let shared_boundary = PAGE * 10; // 1280
    let own_boundary = PAGE * 19; // 2432
    let replay_anchor = 2534usize;
    let ids = prompt(2537);
    let mut lane = test_live(pair().0);
    lane.ids = Arc::new(ids);
    lane.budget = 64;
    lane.session_boundary = shared_boundary;
    lane.own_session_boundary = own_boundary;
    lane.replay_anchor = replay_anchor;
    lane.cold_shared_head = true;
    lane.exact_end_ok = false;
    lane.cold_reply_head = false;

    serving.promote_hydrated_shared_head_lane(&mut lane, shared_boundary);
    assert!(!lane.cold_shared_head);
    assert!(!lane.exact_end_ok);
    assert_eq!(lane.session_boundary, replay_anchor);
    assert_eq!(lane.probed_trailing_anchor, Some(replay_anchor));
    assert_eq!(lane.suppressed_trailing_anchor, None);

    // Without `--exact-continue`, promotes to whole-page `own_session_boundary`.
    let mut non_continue = continue_serving(false);
    let mut lane2 = test_live(pair().0);
    lane2.ids = Arc::new(prompt(2537));
    lane2.budget = 64;
    lane2.session_boundary = shared_boundary;
    lane2.own_session_boundary = own_boundary;
    lane2.replay_anchor = replay_anchor;
    lane2.cold_shared_head = true;
    lane2.exact_end_ok = false;
    lane2.cold_reply_head = false;

    non_continue.promote_hydrated_shared_head_lane(&mut lane2, shared_boundary);
    assert!(!lane2.cold_shared_head);
    assert!(!lane2.exact_end_ok);
    assert_eq!(lane2.session_boundary, own_boundary);
    assert_eq!(lane2.probed_trailing_anchor, None);
}
