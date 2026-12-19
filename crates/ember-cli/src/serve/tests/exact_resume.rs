//! `--exact-resume` (docs/998): an identical page-aligned prompt is stored at
//! its exact end and then restored whole, so the repeat runs `restore` +
//! `resume` and prefills nothing. Off, every seam keeps its old answer.
use super::*;

const PAGE: usize = 16;
/// A four-page prompt: the session boundary leaves its last page to prefill.
const PROMPT: usize = 64;

/// Give a replay boot the resume rung a full hit samples with.
pub(super) fn declare_resume_graph(serving: &mut Serving) {
    serving
        .contracts
        .model
        .graphs
        .push(ember_core::GraphContract {
            pending_token: Some("request_pending_token".to_string()),
            name: "resume1".to_string(),
            kind: crate::contract_stage::kind::RESUME,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        });
}

fn exact_resume_serving(on: bool) -> Serving {
    let mut serving = continuation_hit_serving(PAGE, 8);
    declare_restore_graph(&mut serving);
    declare_resume_graph(&mut serving);
    serving.exact_resume = on;
    serving
}

pub(super) fn admit(serving: &mut Serving, ids: &[u32]) -> PrefixAdmission {
    serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            ids,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("the request admits")
}

/// Turn 1 of an identical prompt: the fresh request stores its session page
/// (48) through the production store, a chain head, exactly as without the
/// flag.
fn first_turn(serving: &mut Serving, ids: &[u32]) -> ember_core::PageLease {
    let session_boundary = synthetic_span(ids.len(), PAGE);
    let store =
        serving.mtp_store_boundary(ids.len(), session_boundary, 0, serving.prefix_exact(false));
    assert_eq!(store, 48, "a fresh turn stores its last session page");
    let mut lease = serving
        .kv_pool
        .as_ref()
        .expect("pool")
        .lease(5)
        .expect("the request window");
    let page_ids: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
    assert!(serving.prefix_store(
        ids,
        store,
        session_boundary,
        false,
        1,
        0,
        &page_ids,
        Some(&mut lease),
        5,
        StateArm::Speculative,
        &[],
        false,
    ));
    assert!(
        serving.cached[0].in_chain(),
        "a pooled session store is a chain head"
    );
    lease
}

/// Turn 2: a hit at 48 that prefills the last page and, with the flag, stores
/// the prompt's exact end as a chain child.
fn second_turn(serving: &mut Serving, ids: &[u32]) -> ember_core::PageLease {
    let admission = admit(serving, ids);
    assert_eq!(admission.resume.prefix_len, 48, "turn 1's checkpoint");
    let session_boundary = synthetic_span(ids.len(), PAGE);
    let boundary =
        serving.mtp_store_boundary(ids.len(), session_boundary, 48, serving.prefix_exact(false));
    let mut suffix = serving
        .kv_pool
        .as_ref()
        .expect("pool")
        .lease(4)
        .expect("suffix pages");
    let mut lane_pages = serving.cached[0].pages.clone();
    lane_pages.extend(suffix.pages().iter().take(1).map(|page| *page as i32));
    serving.prefix_finish_hit_session(
        admission.ticket,
        admission.resume.prefix_len,
        admission.resume.prefix_slot,
        admission.resume.snapshot_slot,
        ids,
        boundary,
        session_boundary,
        &lane_pages,
        Some(&mut suffix),
        false,
        false,
        StateArm::Speculative,
    );
    suffix
}

pub(super) fn spans(serving: &Serving) -> Vec<usize> {
    let mut spans: Vec<usize> = serving
        .cached
        .iter()
        .map(|entry| entry.key.span())
        .collect();
    spans.sort_unstable();
    spans
}

/// Off (the default) a hit that leaves no new session page stores nothing,
/// and a whole-prompt entry is never admitted: the repeat keeps prefilling
/// its last page. On, the exact page-aligned end is the store boundary.
#[test]
fn the_store_boundary_is_unchanged_without_the_flag() {
    let off = exact_resume_serving(false);
    let on = exact_resume_serving(true);
    let session = synthetic_span(PROMPT, PAGE);
    for serving in [&off, &on] {
        assert_eq!(
            serving.mtp_store_boundary(PROMPT, session, 0, serving.prefix_exact(false)),
            48,
            "a fresh turn stores its session page either way"
        );
        assert_eq!(
            serving.mtp_store_boundary(
                PROMPT + 16,
                synthetic_span(PROMPT + 16, PAGE),
                48,
                serving.prefix_exact(false),
            ),
            64,
            "a grown conversation stores its new session page either way"
        );
    }
    assert_eq!(
        off.mtp_store_boundary(PROMPT, session, 48, off.prefix_exact(false)),
        0
    );
    assert_eq!(
        on.mtp_store_boundary(PROMPT, session, 48, on.prefix_exact(false)),
        PROMPT,
        "the exact repeat stores the prompt's own end"
    );
    assert_eq!(
        on.mtp_store_boundary(PROMPT, session, PROMPT, on.prefix_exact(false)),
        0,
        "a full hit has nothing left to store"
    );
    assert_eq!(
        on.mtp_store_boundary(
            PROMPT - 3,
            synthetic_span(PROMPT - 3, PAGE),
            48,
            on.prefix_exact(false),
        ),
        0,
        "a prompt ending inside a page keeps today's page-rounded behaviour"
    );

    // The flag is inert without the resume graph or under the legacy arm.
    let mut no_resume = exact_resume_serving(true);
    no_resume
        .contracts
        .model
        .graphs
        .retain(|graph| graph.kind != crate::contract_stage::kind::RESUME);
    assert!(!no_resume.full_hit_allowed());
    assert_eq!(
        no_resume.mtp_store_boundary(PROMPT, session, 48, no_resume.prefix_exact(false)),
        0
    );
    let mut legacy = exact_resume_serving(true);
    legacy.session_cache = false;
    assert!(!legacy.full_hit_allowed());
}

/// The whole cycle on one identical prompt: turn 1 stores 48, turn 2
/// restores 48, prefills one page and stores 64 beside it, turn 3 restores
/// all 64 tokens and its ladder is `restore` + `resume`.
#[test]
fn an_identical_prompt_resumes_whole_on_the_third_turn() {
    let mut serving = exact_resume_serving(true);
    let ids: Vec<u32> = (0..PROMPT as u32).collect();
    let _first = first_turn(&mut serving, &ids);
    let _second = second_turn(&mut serving, &ids);
    assert_eq!(
        spans(&serving),
        [48, PROMPT],
        "the prompt-end checkpoint is a chain child; the session page survives"
    );
    let end = serving
        .cached
        .iter()
        .find(|entry| entry.key.span() == PROMPT)
        .expect("the prompt-end entry");
    let live = serving
        .prefix_boot
        .as_ref()
        .expect("prefix boot")
        .key(ids.clone(), prefix_render(false, &serving.render));
    assert_eq!(
        end.key.compare(&live),
        KeyCheck::Match,
        "the entry holds exactly the prompt, no generated token"
    );
    assert_eq!(end.stored_pages, PROMPT / PAGE);

    let admission = admit(&mut serving, &ids);
    assert_eq!(
        admission.resume.prefix_len, PROMPT,
        "the whole prompt is cached (usage reports {PROMPT}/{PROMPT})"
    );
    let (names, windows) = serving
        .plan_ladder(
            ids.len(),
            3,
            &admission.resume,
            &[],
            None,
            false,
            true,
            synthetic_span(ids.len(), PAGE),
            false,
            false,
            false,
            true,
        )
        .expect("the full hit ladders");
    assert_eq!(names[..2], ["restore1".to_string(), "resume1".to_string()]);
    assert!(
        names
            .iter()
            .all(|name| !name.contains("prefill") && !name.starts_with("snapshot")),
        "a full hit prefills nothing and stores nothing: {names:?}"
    );
    assert!(windows.iter().all(Option::is_none));

    // A simultaneous identical request reads the same checkpoint while the
    // first still pins it: both restore the whole prompt from one row, each
    // into its own lane, and each resume samples under its own admission.
    let twin = admit(&mut serving, &ids);
    assert_eq!(twin.resume.prefix_len, PROMPT);
    assert_eq!(twin.resume.prefix_slot, admission.resume.prefix_slot);
    assert_ne!(
        twin.resume.snapshot_slot, admission.resume.snapshot_slot,
        "two readers never share a destination row"
    );

    // A longer prompt over the same tokens still continues the 64 entry.
    serving.release_prefix(twin.resume.prefix_slot);
    serving.release_prefix(admission.resume.prefix_slot);
    let longer: Vec<u32> = (0..(PROMPT + 20) as u32).collect();
    assert_eq!(admit(&mut serving, &longer).resume.prefix_len, PROMPT);
}

/// The same cache without the flag never admits a whole-prompt entry: the
/// repeat restores the session page and prefills the rest, as today.
#[test]
fn a_whole_prompt_entry_is_refused_without_the_flag() {
    let mut serving = exact_resume_serving(true);
    let ids: Vec<u32> = (0..PROMPT as u32).collect();
    let _first = first_turn(&mut serving, &ids);
    let _second = second_turn(&mut serving, &ids);
    assert_eq!(spans(&serving), [48, PROMPT]);
    serving.exact_resume = false;
    assert_eq!(
        admit(&mut serving, &ids).resume.prefix_len,
        48,
        "off, the exact-end entry is not a hit for its own prompt"
    );
}

/// A prompt that differs only in its last page must not take the exact-end
/// entry: the key compare is exact, so it falls back to the shared page.
#[test]
fn a_different_last_page_falls_back_to_the_shared_prefix() {
    let mut serving = exact_resume_serving(true);
    let ids: Vec<u32> = (0..PROMPT as u32).collect();
    let _first = first_turn(&mut serving, &ids);
    let _second = second_turn(&mut serving, &ids);
    let mut other = ids.clone();
    *other.last_mut().expect("a token") += 1000;
    assert_eq!(admit(&mut serving, &other).resume.prefix_len, 48);
}

/// A dense lane (a logprob request, a route the arm policy forces dense, a
/// boot without `--mtp`) plans its hit through `default_ladder_session`, not
/// the MTP publisher ladder. With the flag, the turn that leaves no new
/// session page keeps the prompt-end snapshot, so the boundary its snapshot
/// reports is the prompt end, the dense finalizer stores that entry and the
/// next identical prompt restores it whole. Off, the dense hit snapshots
/// nothing and stores nothing, as before.
#[test]
fn a_dense_hit_checkpoints_the_prompt_end() {
    for on in [false, true] {
        let mut serving = exact_resume_serving(on);
        serving.mtp = false;
        // The dense ladder checkpoints through the package's snapshot rung.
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
        let ids: Vec<u32> = (0..PROMPT as u32).collect();
        let _first = first_turn(&mut serving, &ids);
        let admission = admit(&mut serving, &ids);
        assert_eq!(admission.resume.prefix_len, 48, "turn 1's checkpoint");
        let session_boundary = synthetic_span(ids.len(), PAGE);
        let (names, windows) = serving
            .plan_ladder(
                ids.len(),
                3,
                &admission.resume,
                &[],
                None,
                false,
                true,
                session_boundary,
                false,
                false,
                false,
                true,
            )
            .expect("the dense hit ladders");
        assert_eq!(names.first().map(String::as_str), Some("restore1"));
        let snapshots: Vec<usize> = names
            .iter()
            .enumerate()
            .filter(|(_, name)| name.starts_with("snapshot"))
            .map(|(at, _)| at)
            .collect();
        let first_decode = names
            .iter()
            .position(|name| name.starts_with("decode"))
            .expect("the hit samples");
        if !on {
            assert!(
                snapshots.is_empty(),
                "off, a dense hit stores nothing: {names:?}"
            );
            continue;
        }
        assert_eq!(snapshots.len(), 1, "one row, one checkpoint: {names:?}");
        assert!(
            snapshots[0] < first_decode,
            "the checkpoint precedes every generated token: {names:?}"
        );
        // The snapshot's reported boundary is the consumed count after the
        // prefill before it: the prompt's end.
        let boundary = windows[..snapshots[0]]
            .iter()
            .flatten()
            .map(|window| window.1)
            .max()
            .expect("the suffix prefill");
        assert_eq!(boundary, PROMPT);
        let mut suffix = serving
            .kv_pool
            .as_ref()
            .expect("pool")
            .lease(4)
            .expect("suffix pages");
        let mut lane_pages = serving.cached[0].pages.clone();
        lane_pages.extend(suffix.pages().iter().take(1).map(|page| *page as i32));
        serving.prefix_finish_hit_session(
            admission.ticket,
            admission.resume.prefix_len,
            admission.resume.prefix_slot,
            admission.resume.snapshot_slot,
            &ids,
            boundary,
            session_boundary,
            &lane_pages,
            Some(&mut suffix),
            false,
            false,
            StateArm::Dense,
        );
        assert_eq!(spans(&serving), [48, PROMPT], "the dense prompt-end entry");
        assert_eq!(
            admit(&mut serving, &ids).resume.prefix_len,
            PROMPT,
            "the next identical prompt restores the dense entry whole"
        );
    }
}

#[test]
fn a_full_hit_restore_window_owns_a_decode_page() {
    let ids: Vec<u32> = (0..PROMPT as u32).collect();
    let entry = cached(&ids, 1, 0, PROMPT / PAGE);
    assert!(
        restore_destination(&entry, PROMPT, 8, PAGE, None, PrefixExact::Off).is_none(),
        "off, a whole-prompt entry has no restore window"
    );
    let window = restore_destination(&entry, PROMPT, 8, PAGE, None, PrefixExact::Resume)
        .expect("a full hit restores every prompt page");
    assert_eq!(window.restored_pages, PROMPT / PAGE);
    assert!(
        window.total_pages > window.restored_pages,
        "the decode budget writes a fresh page, never a restored one"
    );
}

#[test]
fn the_exact_end_store_names_only_prompt_tokens() {
    let ids: Vec<u32> = (0..PROMPT as u32).collect();
    let session = synthetic_span(PROMPT, PAGE);
    assert_eq!(
        session_store_tokens_at(&ids, PROMPT, session, PAGE, PrefixExact::Off),
        None
    );
    assert_eq!(
        session_store_tokens_at(&ids, PROMPT, session, PAGE, PrefixExact::Resume).as_deref(),
        Some(&ids[..])
    );
    assert_eq!(
        session_store_tokens_at(
            &ids[..PROMPT - 3],
            PROMPT - 3,
            session,
            PAGE,
            PrefixExact::Resume
        ),
        None,
        "an unaligned end is not a store boundary"
    );
    assert_eq!(
        session_store_tokens_at(&ids, 48, session, PAGE, PrefixExact::Resume),
        session_store_tokens(&ids, 48, session, PAGE),
        "a page store is unchanged"
    );
}

/// A capacity victim must never be a chain parent. A child's composed page
/// list names every ancestor's pages, and the parent's lease drop returns
/// those ids to the pool (zeroing their tags, `page_pool.rs`'s
/// `return_pages`), so evicting the parent leaves the surviving child naming
/// pages a later lease can rewrite: its next restore fails `PageTagMismatch`
/// or reads another owner's bytes.
///
/// Order: turn 1 stores the three-page chain head at 48; turn 2 restores it
/// and stores the one-page exact-end child at 64. The boot's capacity is then
/// the four resident pages, so the one-page insert through
/// `insert_prefix_releasing_at` (`warm.rs:162`) must find exactly one victim.
/// Before the fix that insert's victim filter tested only `!in_use`, so the
/// older head was the LRU victim: it left the cache, its three pages returned
/// to the pool, and the surviving child named pages whose tags were zero.
/// After the fix the leaf child is the victim and the head keeps its pages at
/// its epoch.
#[test]
fn a_capacity_insert_never_evicts_a_chain_parent() {
    let mut serving = exact_resume_serving(true);
    let ids: Vec<u32> = (0..PROMPT as u32).collect();
    let _first = first_turn(&mut serving, &ids);
    let _second = second_turn(&mut serving, &ids);
    assert_eq!(spans(&serving), [48, PROMPT], "the head and its child");

    let (head_slot, head_pages, head_tag) = {
        let head = serving
            .cached
            .iter()
            .find(|entry| entry.key.span() == 48)
            .expect("the chain head");
        (
            head.slot,
            head.pages.clone(),
            head.lease.as_ref().expect("the head's lease").tag(),
        )
    };
    let (child_slot, child_pages, child_tag) = {
        let child = serving
            .cached
            .iter()
            .find(|entry| entry.key.span() == PROMPT)
            .expect("the exact-end child");
        assert_eq!(child.parent_slot(), Some(head_slot), "head -> child link");
        (
            child.slot,
            child.pages.clone(),
            child.lease.as_ref().expect("the child's lease").tag(),
        )
    };
    assert_eq!(
        (head_pages.len(), child_pages.len()),
        (3, 4),
        "the child's list is the head's pages plus its own tail"
    );
    assert_eq!(
        child_tag, head_tag,
        "a child adopts its parent's ownership epoch"
    );
    serving.prefix_boot.as_mut().expect("boot").capacity_pages = Some(4);

    // A one-page restore: one page leased, inserted through the same capacity
    // path `warm.rs:162` uses.
    let tokens: Vec<u32> = (10_000..10_000 + PAGE as u32).collect();
    let key = serving
        .prefix_boot
        .as_ref()
        .expect("boot")
        .key(tokens, prefix_render(false, &serving.render));
    let mut lease = serving
        .kv_pool
        .as_ref()
        .expect("pool")
        .lease(1)
        .expect("one page");
    let page_ids: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
    let evictions_before = serving.prefix_hook.metrics().evictions;
    let mut released = Vec::new();
    let outcome = insert_prefix_releasing(
        &mut serving.cached,
        PAGE,
        Some(4),
        key,
        99,
        0,
        page_ids,
        Some(&mut lease),
        1,
        StateArm::Dense,
        &mut serving.prefix_seq,
        &mut serving.prefix_hook,
        &mut released,
    );
    assert_eq!(
        outcome,
        StoreOutcome::Stored,
        "a leaf victim makes room for the restore"
    );
    assert_eq!(released.len(), 1, "exactly one capacity victim");
    serving.clear_released_entries(released);
    assert_eq!(
        serving.prefix_hook.metrics().evictions - evictions_before,
        1,
        "one capacity eviction"
    );

    // Before the fix this is the head, and the surviving child keeps naming
    // its three pages while the pool has already returned them.
    assert!(
        serving.cached.iter().any(|entry| entry.slot == head_slot),
        "capacity eviction took the chain head; its child still names pages {:?}",
        head_pages
    );

    // Every surviving entry's whole composed list must hold the tag of the
    // lease that owns it (a child's list inherits the head's epoch).
    let pool = serving.kv_pool.as_ref().expect("pool");
    let checks: Vec<ember_core::PageTagCheck> = serving
        .cached
        .iter()
        .flat_map(|entry| {
            let tag = entry.lease.as_ref().map_or(0, |lease| lease.tag());
            entry
                .pages
                .iter()
                .map(move |page| ember_core::PageTagCheck {
                    row: 0,
                    slot: entry.slot,
                    page: u64::from(*page as u32),
                    expected: tag,
                })
        })
        .collect();
    let mismatches = pool.verify_all(&checks);
    assert!(
        mismatches.is_empty(),
        "a surviving checkpoint names pages the pool no longer holds at its tag: {:?}",
        mismatches.first()
    );

    // Control: the evictable victim is the leaf child, its tail page returns
    // to the pool, and the head's list stays leased at the head epoch.
    assert!(
        serving.cached.iter().all(|entry| entry.slot != child_slot),
        "the leaf child must be the victim, not the parent"
    );
    let head = serving
        .cached
        .iter()
        .find(|entry| entry.slot == head_slot)
        .expect("the head survived");
    assert_eq!(head.pages, head_pages);
    let returned: Vec<ember_core::PageTagCheck> = child_pages[head_pages.len()..]
        .iter()
        .map(|page| ember_core::PageTagCheck {
            row: 0,
            slot: child_slot,
            page: u64::from(*page as u32),
            expected: 0,
        })
        .collect();
    assert!(
        pool.verify_all(&returned).is_empty(),
        "the evicted leaf's tail page returns to the pool"
    );
}

#[test]
fn prefix_admit_hit_marks_resident_entry_reused_end_to_end() {
    let mut serving = exact_resume_serving(true);
    serving.cache_now_override = Some(10_000);
    let ids: Vec<u32> = (0..PROMPT as u32).collect();

    // Fresh store via production `prefix_store` starts probationary (`reused = false`).
    let _lease = first_turn(&mut serving, &ids);
    assert_eq!(serving.cached.len(), 1);
    assert!(
        !serving.cached[0].is_reused(),
        "initial session store must start unreused"
    );
    assert_eq!(cache_entry_protection_tier(&serving.cached[0], 10_000), 0);

    // Returning turn hits via production `prefix_admit` (`cache_admit.rs`) and
    // marks the resident entry reused without any manual `mark_reused()` stamp.
    serving.cache_now_override = Some(15_000);
    let admission = admit(&mut serving, &ids);
    assert_eq!(admission.resume.prefix_len, 48);
    let hit_entry = serving
        .cached
        .iter()
        .find(|e| e.slot == admission.resume.prefix_slot)
        .expect("admitted prefix entry");
    assert!(
        hit_entry.is_reused(),
        "production prefix_admit hit must mark the resident checkpoint reused"
    );
    assert_eq!(cache_entry_protection_tier(hit_entry, 15_000), 2);
}

#[test]
fn redundant_equal_span_store_marks_resident_entry_reused_end_to_end() {
    let mut serving = exact_resume_serving(false);
    serving.cache_now_override = Some(10_000);
    let ids: Vec<u32> = (0..PROMPT as u32).collect();

    // Initial store via production `prefix_store` starts unreused.
    let _lease1 = first_turn(&mut serving, &ids);
    assert_eq!(serving.cached.len(), 1);
    let head_slot = serving.cached[0].slot;
    assert!(!serving.cached[0].is_reused());

    // A second equal-span store hits `cache_glue.rs`'s redundant-store path,
    // suppresses the duplicate store, and marks the resident checkpoint reused.
    serving.cache_now_override = Some(20_000);
    let session_boundary = synthetic_span(ids.len(), PAGE);
    let store =
        serving.mtp_store_boundary(ids.len(), session_boundary, 0, serving.prefix_exact(false));
    let mut lease2 = serving
        .kv_pool
        .as_ref()
        .expect("pool")
        .lease(5)
        .expect("second request window");
    let page_ids: Vec<i32> = lease2.pages().iter().map(|id| *id as i32).collect();
    let stored = serving.prefix_store(
        &ids,
        store,
        session_boundary,
        false,
        2,
        0,
        &page_ids,
        Some(&mut lease2),
        5,
        StateArm::Speculative,
        &[],
        false,
    );
    assert!(
        !stored,
        "redundant equal-span store must be suppressed by cache_glue"
    );
    let resident = serving
        .cached
        .iter()
        .find(|e| e.slot == head_slot)
        .expect("resident head");
    assert!(
        resident.is_reused(),
        "redundant equal-span store must mark the resident checkpoint reused"
    );
    assert_eq!(resident.last_active_ms, 20_000);
    assert_eq!(cache_entry_protection_tier(resident, 20_000), 2);
}
