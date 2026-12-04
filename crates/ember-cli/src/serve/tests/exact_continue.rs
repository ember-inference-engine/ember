use super::exact_resume::{admit, declare_resume_graph, spans};
use super::*;

const PAGE: usize = 128;
const BUDGET: u32 = 8;
const FIRST_ROW: i64 = 1;

const TURN_LENGTHS: [usize; 7] = [17_948, 18_478, 19_237, 19_935, 20_780, 21_084, 21_664];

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
    let first = prompt(TURN_LENGTHS[0]);
    let fresh = admit(&mut serving, &first);
    assert_eq!(fresh.resume.prefix_len, 0);
    let (names, windows) = ladder(&serving, first.len(), &fresh.resume, true);
    assert_one_snapshot_before_decode(&names);
    assert_tiles(&windows, 0, first.len(), &names);
    let (store, _first_lease) = fresh_turn(&mut serving, &first, true);
    assert_eq!(store, TURN_LENGTHS[0], "a fresh turn checkpoints its exact end");

    let mut leases = Vec::new();
    for pair in TURN_LENGTHS.windows(2) {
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
    assert_eq!(spans(&serving), TURN_LENGTHS, "one chain, one entry per turn");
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
    let (_, first_lease) = fresh_turn(&mut serving, &prompt(TURN_LENGTHS[0]), true);
    requests.push(first_lease);
    assert_eq!(owned_pages(&serving, TURN_LENGTHS[0]), TURN_LENGTHS[0] / PAGE);
    let mut window = Vec::new();
    for pair in TURN_LENGTHS[..3].windows(2) {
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
    let last = TURN_LENGTHS[2];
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
    let (_, _first) = fresh_turn(&mut serving, &prompt(TURN_LENGTHS[0]), true);
    let second = hit_turn(&mut serving, &prompt(TURN_LENGTHS[1]), true);
    let mut changed = prompt(TURN_LENGTHS[2]);
    changed[TURN_LENGTHS[1] - 1] += 1_000_000;
    let third = hit_turn(&mut serving, &changed, true);
    assert_eq!(third.prefix_len, TURN_LENGTHS[0], "the deepest matching entry");
    assert_eq!(third.store, TURN_LENGTHS[2]);
    assert_eq!(spans(&serving), [TURN_LENGTHS[0], TURN_LENGTHS[1], TURN_LENGTHS[2]]);
    drop((second, third));
}

/// Without render evidence (dropped reasoning, a forced tool choice) a turn
/// keeps the whole-page store and the split ladder, even on a switched-on
/// boot.
#[test]
fn no_evidence_keeps_the_floor_store() {
    let mut serving = continue_serving(true);
    let ids = prompt(TURN_LENGTHS[0]);
    let session = synthetic_span(ids.len(), PAGE);
    assert_eq!(
        serving.mtp_store_boundary(ids.len(), session, 0, serving.prefix_exact(false)),
        session
    );
    let (store, _first) = fresh_turn(&mut serving, &ids, false);
    assert_eq!(store, session);
    let next = prompt(TURN_LENGTHS[1]);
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
    let (_, _first) = fresh_turn(&mut serving, &prompt(TURN_LENGTHS[0]), true);
    serving.exact_continue = false;
    assert_eq!(serving.prefix_exact(true), PrefixExact::Resume);
    let entry = serving.cached.front().expect("the exact entry");
    assert_eq!(entry.key.span(), TURN_LENGTHS[0]);
    assert!(
        restore_destination(entry, TURN_LENGTHS[1], BUDGET, PAGE, None, PrefixExact::Resume).is_none()
    );
    let window = restore_destination(entry, TURN_LENGTHS[1], BUDGET, PAGE, None, PrefixExact::Continue)
        .expect("on, the unaligned entry restores");
    assert_eq!(window.restored_pages, TURN_LENGTHS[0] / PAGE);
    assert_eq!(
        admit(&mut serving, &prompt(TURN_LENGTHS[1])).resume.prefix_len,
        0,
        "off, the unaligned entry is never a hit"
    );
    let session = synthetic_span(TURN_LENGTHS[0], PAGE);
    assert_eq!(
        serving.mtp_store_boundary(TURN_LENGTHS[0], session, 0, serving.prefix_exact(true)),
        session
    );
}

/// An identical re-send of an unaligned prompt restores it whole and samples
/// with `resume`: no prefill, no checkpoint.
#[test]
fn an_unaligned_identical_resend_resumes_whole() {
    let mut serving = continue_serving(true);
    let ids = prompt(TURN_LENGTHS[0]);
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
