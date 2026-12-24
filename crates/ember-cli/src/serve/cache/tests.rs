//! The checkpoint store's tests: trace-schedule restores, chain parents by
//! arm, capacity and branch-budget eviction order, shared-head budgets.

use super::*;
use crate::prefix_cache::ContinuationMode;
use crate::serve::agent_conformance::{
    repro_c1_pass, repro_c4_pass, trace_prompts, trace_serving_mtp, ReproRow, TRACE_BUDGET,
};
use crate::serve::tests::{
    cached, continuation_hit_serving, declare_restore_graph, identity_for, pair,
    store_pooled_entry, synthetic_span, test_boot, test_live,
};

/// A measured replay restores at least 99 % of its prompt, except the first
/// turns of the four traces that share the 17,408-token system + tool schema
/// head: the shared-head rule stores the preamble and the turn restores
/// exactly that (98.4–98.7 % of a ~17.7k-token prompt), as the real agent
/// traces do.
fn assert_measured_restore(row: &ReproRow) {
    let shared_head_turn = [
        "omp-05-session-head#t1",
        "omp-06-session-head2#t1",
        "omp-07-startup-tools#t1",
        "omp-08-two-calls#t1",
    ]
    .iter()
    .any(|name| row.label.ends_with(name));
    if shared_head_turn {
        assert_eq!(row.cached, 17_408, "{} restores the preamble", row.label);
        return;
    }
    let pct = 100.0 * row.cached as f64 / row.prompt as f64;
    assert!(
        pct >= 99.0,
        "{} restored {}/{} = {pct:.2}%",
        row.label,
        row.cached,
        row.prompt
    );
}

/// The C4 arrival order the scoreboard uses: four conversations at once,
/// a warm pass then a measured pass. The two session-head traces share a
/// 17,664-token head, so a cold wave's second exact-span store is an
/// `equal_span` suppression; every measured turn must still restore its
/// checkpoint ([`assert_measured_restore`]).
#[test]
fn the_c4_shared_head_schedule_caches_every_later_turn() {
    const PAGE: usize = 128;
    let (mut serving, pool) = trace_serving_mtp(PAGE, 16_384);
    serving.cache_now_override = Some(1_000);
    let warm = repro_c4_pass(&mut serving, &pool, false, &[]);
    assert!(warm.is_empty(), "the warm pass reports no measured rows");
    assert!(
        serving
            .metrics
            .session_store_suppressed
            .get("equal_span")
            .copied()
            .unwrap_or(0)
            >= 1,
        "two conversations sharing a head suppress the second exact-span store: {:?}",
        serving.metrics.session_store_suppressed
    );
    assert_eq!(
        serving
            .metrics
            .session_store_suppressed
            .get("dense_arm")
            .copied()
            .unwrap_or(0),
        0,
        "a C4 wave's dense checkpoint stores"
    );

    serving.cache_now_override = Some(2_000);
    let rows = repro_c4_pass(&mut serving, &pool, true, &[]);
    assert_eq!(rows.len(), 25, "the trace set's 25 C4 turns");
    for row in &rows {
        assert_measured_restore(row);
        assert!(row.hit, "{} measured as a miss", row.label);
    }
    for needle in [
        "omp-05-session-head#t2",
        "omp-06-session-head2#t1",
        "omp-06-session-head2#t3",
    ] {
        let row = rows
            .iter()
            .find(|row| row.label == format!("C4 {needle}"))
            .unwrap_or_else(|| panic!("{needle} is in the C4 trace set"));
        assert_measured_restore(row);
    }
}

/// One admitted but unfinished turn of the timed C4 schedule.
///
/// The live `Live` a later admission sees carries the same `resume` and
/// composed page list production stages. The suffix lease is kept here, not
/// in the lane, so the finalizer receives the exact window the admission
/// pinned; dropping it returns the suffix to the pool.
struct TimedTurn {
    ids: Vec<u32>,
    boundary: usize,
    admission: PrefixAdmission,
    lease: ember_core::PageLease,
    pages: Vec<i32>,
    dense_structural: bool,
}

fn timed_admit(
    serving: &mut Serving,
    pool: &PagePool,
    slot: usize,
    prompt: &crate::serve::agent_conformance::TracePrompt,
    lives: &[Live],
    dense_structural: bool,
    allow_hit: bool,
) -> (Live, TimedTurn) {
    let admission = serving
        .prefix_admit_with_cohort(
            PrefixRoute::ChatCompletions,
            lives,
            slot,
            &prompt.ids,
            TRACE_BUDGET,
            false,
            true,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            allow_hit,
            if dense_structural { 2 } else { 1 },
        )
        .unwrap_or_else(|PrefixNoRow| panic!("the trace turn is admitted"));
    let restored = admission.resume.prefix_len;
    let page = serving.page_tokens.max(1);
    let total = page_count_for(page, prompt.ids.len(), TRACE_BUDGET);
    let restored_pages = restored / page;
    let lease = pool
        .lease(total - restored_pages)
        .expect("the turn's suffix pages");
    let mut pages = if restored == 0 {
        Vec::new()
    } else {
        serving
            .cached
            .iter()
            .find(|entry| entry.slot == admission.resume.prefix_slot)
            .expect("the admitted hit's source is resident")
            .pages
            .clone()
    };
    pages.extend(lease.pages().iter().map(|id| *id as i32));
    let (conn, _client) = pair();
    let mut live = test_live(conn);
    live.ids = prompt.ids.clone().into();
    live.budget = TRACE_BUDGET;
    live.resume = admission.resume;
    live.pages = pages.clone();
    live.slot = slot as i64;
    live.cache_boundary = restored;
    live.session_boundary = prompt.boundary;
    let turn = TimedTurn {
        ids: prompt.ids.clone(),
        boundary: prompt.boundary,
        admission,
        lease,
        pages,
        dense_structural,
    };
    (live, turn)
}

fn timed_finish(serving: &mut Serving, turn: TimedTurn) {
    let TimedTurn {
        ids,
        boundary,
        admission,
        mut lease,
        pages,
        dense_structural,
    } = turn;
    let restored = admission.resume.prefix_len;
    if restored == 0 {
        let stored = serving.prefix_store_with_dense(
            &ids,
            boundary,
            boundary,
            true,
            admission.resume.snapshot_slot,
            admission.resume.page_base,
            &pages,
            Some(&mut lease),
            pages.len(),
            crate::prefix_cache::StateArm::Dense,
            &[],
            false,
            dense_structural,
        );
        serving.prefix_finish_miss(admission.ticket, stored, admission.resume.snapshot_slot);
    } else {
        serving.prefix_finish_hit_session_with_dense(
            admission.ticket,
            restored,
            admission.resume.prefix_slot,
            admission.resume.snapshot_slot,
            &ids,
            boundary,
            boundary,
            &pages,
            Some(&mut lease),
            true,
            false,
            crate::prefix_cache::StateArm::Dense,
            dense_structural,
        );
    }
}

/// The replay's measured C4 start and end times (c33161): `omp-06`/`omp-07`
/// turn 2 start at 7.05 s and `omp-08` turn 1 at 7.60 s, so the second
/// conversation is admitted while two lanes decode from the same
/// 17,664-token head. Its later turns overlap the same lanes' turn 3.
///
/// The warm pass fills each conversation's own boundary checkpoint first,
/// exactly as the replay's warm invocation does. Every admission must then
/// restore at least 99 % of its prompt; before the read-only-window fix the
/// second lane's composed page list (the source's prefix ids plus its own
/// suffix lease) was mistaken for its owned window, so the admission
/// refused the shared head as `window_overlap` and every turn of that
/// conversation missed.
#[test]
fn the_c4_overlapped_schedule_restores_every_shared_head_turn() {
    const PAGE: usize = 128;
    let (mut serving, pool) = trace_serving_mtp(PAGE, 16_384);
    serving.cache_now_override = Some(1_000);
    let warm = repro_c4_pass(&mut serving, &pool, false, &[]);
    assert!(warm.is_empty(), "the warm pass reports no measured rows");

    let names = [
        "omp-06-session-head2",
        "omp-07-startup-tools",
        "omp-08-two-calls",
    ];
    let prompts: Vec<Vec<crate::serve::agent_conformance::TracePrompt>> = names
        .iter()
        .map(|name| trace_prompts(&serving, name))
        .collect();

    serving.cache_now_override = Some(2_000);
    // (start ms, start?, lane key). A key is unique for its whole life;
    // ends sort before starts at the same millisecond.
    let schedule = [
        (7_050, true, 1usize),
        (7_050, true, 2),
        (7_600, true, 3),
        (10_948, false, 3),
        (10_948, true, 4),
        (14_308, false, 1),
        (14_308, false, 2),
        (14_308, true, 5),
        (14_308, true, 6),
        (15_266, false, 4),
        (15_266, true, 7),
        (18_109, false, 5),
        (18_400, false, 6),
        (19_439, false, 7),
    ];
    let turn_for = |key: usize| match key {
        1 => (0, 1),
        5 => (0, 2),
        2 => (1, 1),
        6 => (1, 2),
        3 => (2, 0),
        4 => (2, 1),
        7 => (2, 2),
        _ => unreachable!("the schedule's lane keys"),
    };
    let mut lives: Vec<Live> = Vec::new();
    let mut live_keys: Vec<usize> = Vec::new();
    let mut pending: std::collections::BTreeMap<usize, TimedTurn> =
        std::collections::BTreeMap::new();
    for (at_ms, start, key) in schedule {
        let label = format!("lane {key} at {at_ms} ms");
        if start {
            let (trace, turn) = turn_for(key);
            let prompt = &prompts[trace][turn];
            let (live, timed) = timed_admit(&mut serving, &pool, key, prompt, &lives, true, true);
            let restored = timed.admission.resume.prefix_len;
            let shared_head_turn = turn == 0
                && matches!(
                    names[trace],
                    "omp-06-session-head2" | "omp-07-startup-tools" | "omp-08-two-calls"
                );
            if shared_head_turn {
                assert_eq!(
                    restored, 17_408,
                    "{label}: {} restores the preamble",
                    names[trace]
                );
            } else {
                let pct = 100.0 * restored as f64 / prompt.ids.len() as f64;
                assert!(
                    pct >= 99.0,
                    "{label}: {} restored {restored}/{} = {pct:.2}% ({:?})",
                    names[trace],
                    prompt.ids.len(),
                    timed.admission.view.as_ref().map(|view| view.reason),
                );
            }
            lives.push(live);
            live_keys.push(key);
            pending.insert(key, timed);
        } else {
            let position = live_keys
                .iter()
                .position(|live| *live == key)
                .unwrap_or_else(|| panic!("{label}: the lane is live"));
            lives.remove(position);
            live_keys.remove(position);
            let turn = pending
                .remove(&key)
                .unwrap_or_else(|| panic!("{label}: the lane is pending"));
            timed_finish(&mut serving, turn);
        }
    }
    assert!(lives.is_empty(), "every scheduled lane finished");
    assert!(pending.is_empty(), "every scheduled turn finished");
}

/// A pinned pooled checkpoint is read-only: a second conversation that
/// continues the same stored head owns a disjoint suffix lease, so it
/// restores the same pages instead of paying a full prefill. The entry
/// keeps both readers until the last one releases.
#[test]
fn a_second_conversation_reads_a_pinned_shared_head() {
    const PAGE: usize = 128;
    let (mut serving, pool) = trace_serving_mtp(PAGE, 16_384);
    serving.cache_now_override = Some(1_000);
    let first = trace_prompts(&serving, "omp-05-session-head");
    let second = trace_prompts(&serving, "omp-06-session-head2");
    let third = trace_prompts(&serving, "omp-08-two-calls");
    // The shared head comes from a completed first turn.
    let (head, seeded) = timed_admit(&mut serving, &pool, 1, &first[0], &[], false, true);
    drop(head);
    timed_finish(&mut serving, seeded);
    let head_span = serving
        .cached
        .iter()
        .find(|entry| entry.is_head())
        .expect("the first turn stored the head")
        .key
        .span();

    // The first reader pins the head. The second conversation's turn is a
    // different lineage with the same stored span.
    let (first_reader, first_turn) =
        timed_admit(&mut serving, &pool, 2, &first[1], &[], true, true);
    let first_lives = vec![first_reader];
    let (second_reader, second_turn) =
        timed_admit(&mut serving, &pool, 3, &second[1], &first_lives, true, true);
    assert_eq!(
        second_turn.admission.resume.prefix_len, head_span,
        "the second reader restores the shared head"
    );
    assert!(
        serving.metrics.session_shared_reads >= 1,
        "the second reader is counted as a shared read"
    );
    drop(second_reader);
    timed_finish(&mut serving, second_turn);
    drop(first_lives);
    timed_finish(&mut serving, first_turn);

    // A third conversation restores the same head after both readers left.
    let (third_reader, third_turn) =
        timed_admit(&mut serving, &pool, 4, &third[0], &[], true, true);
    drop(third_reader);
    timed_finish(&mut serving, third_turn);
}

/// A refused restore still leaves the conversation its own checkpoint.
///
/// The miss path prefills the whole prompt and the chain store takes the
/// resident shared head as its parent. That parent may be pinned by another
/// lane; the child owns only the tail after the head, so the store neither
/// waits for the reader nor copies the head. A replay of the refused turn
/// then restores the child at 99 %+.
#[test]
fn a_refused_restore_stores_its_later_boundary_under_a_pinned_head() {
    const PAGE: usize = 128;
    let (mut serving, pool) = trace_serving_mtp(PAGE, 16_384);
    serving.cache_now_override = Some(1_000);
    let first = trace_prompts(&serving, "omp-05-session-head");
    let target = trace_prompts(&serving, "omp-08-two-calls");
    let (head, seeded) = timed_admit(&mut serving, &pool, 1, &first[0], &[], false, true);
    drop(head);
    timed_finish(&mut serving, seeded);
    let head_span = serving
        .cached
        .iter()
        .find(|entry| entry.is_head())
        .expect("the first turn stored the head")
        .key
        .span();

    // Another lane pins the head while the target turn is refused. The
    // refusal is the plan's demotion (`allow_hit = false`); the completed
    // miss runs the same store path a `window_overlap` refusal takes.
    let (reader, reader_turn) = timed_admit(&mut serving, &pool, 2, &first[1], &[], true, true);
    let (refused, refused_turn) = timed_admit(&mut serving, &pool, 3, &target[1], &[], true, false);
    assert_eq!(
        refused_turn.admission.resume.prefix_len, 0,
        "the plan demoted the hit to a full prefill"
    );
    drop(refused);
    timed_finish(&mut serving, refused_turn);

    let boundary = target[1].boundary;
    assert!(
        serving
            .cached
            .iter()
            .any(|entry| entry.in_chain() && entry.key.span() == boundary),
        "the refused turn stored its own boundary {boundary}"
    );
    // A replay of the same turn (no live lanes) restores the child.
    let (retry, retry_turn) = timed_admit(&mut serving, &pool, 4, &target[1], &[], true, true);
    assert_eq!(
        retry_turn.admission.resume.prefix_len, boundary,
        "the refused turn's own checkpoint is restorable"
    );
    let pct = 100.0 * boundary as f64 / target[1].ids.len() as f64;
    assert!(pct >= 99.0, "the replay restored {pct:.2}%");
    drop(retry);
    timed_finish(&mut serving, retry_turn);
    assert!(
        head_span < boundary,
        "the child extends the pinned head {head_span} to {boundary}"
    );
    drop(reader);
    timed_finish(&mut serving, reader_turn);
}

/// The C1 one-lane schedule: the first turn of a conversation is the dense
/// calibration sample. Its checkpoint must store, and the measured pass
/// must restore it even though that turn is served speculatively then.
#[test]
fn the_c1_dense_probe_turn_restores_its_checkpoint() {
    const PAGE: usize = 128;
    let (mut serving, pool) = trace_serving_mtp(PAGE, 16_384);
    serving.cache_now_override = Some(1_000);
    let _ = repro_c1_pass(
        &mut serving,
        &pool,
        false,
        &[("omp-03-short-calls", 1), ("omp-05-session-head", 1)],
    );
    assert_eq!(
        serving
            .metrics
            .session_store_suppressed
            .get("dense_arm")
            .copied()
            .unwrap_or(0),
        0,
        "a one-lane dense probe's checkpoint stores"
    );

    serving.cache_now_override = Some(2_000);
    let rows = repro_c1_pass(
        &mut serving,
        &pool,
        true,
        &[("omp-02-parallel-calls", 3), ("omp-07-startup-tools", 3)],
    );
    assert_eq!(rows.len(), 25, "the trace set's 25 C1 turns");
    let probe = rows
        .iter()
        .find(|row| row.label == "C1 omp-03-short-calls#t1")
        .expect("the 70k dense probe is in the trace set");
    let pct = 100.0 * probe.cached as f64 / probe.prompt as f64;
    assert!(
        pct >= 99.0,
        "the dense probe's measured replay restored {}/{} = {pct:.2}%",
        probe.cached,
        probe.prompt
    );
    for row in &rows {
        assert_measured_restore(row);
    }
}

/// A speculative store must not choose a dense-staged checkpoint as its
/// chain parent.
///
/// The row a speculative prefill stages is the speculative block base; a
/// dense row's draft regions were never written. Linking the two trips
/// `insert_checkpoint_releasing`'s arm invariant, so the parent search must
/// skip a dense row for a speculative store. A dense store may still
/// continue either arm: it consumes only the ordinary-execution bytes both
/// rows hold.
#[test]
fn a_speculative_store_never_chains_under_a_dense_row() {
    const PAGE: usize = 16;
    #[allow(clippy::too_many_arguments)]
    fn store(
        cached: &mut std::collections::VecDeque<CachedPrefix>,
        pool: &PagePool,
        boot: &PrefixBoot,
        tokens: &[u32],
        slot: i64,
        parent: Option<i64>,
        arm: crate::prefix_cache::StateArm,
        seq: &mut u64,
        hook: &mut ServingPrefixHook,
        released: &mut Vec<CachedPrefix>,
    ) {
        assert!(tokens.len().is_multiple_of(PAGE));
        let mut lease = pool.lease(tokens.len() / PAGE).expect("the window lease");
        let page_ids: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
        let offset = parent
            .and_then(|slot| cached.iter().find(|entry| entry.slot == slot))
            .map_or(0, |entry| entry.stored_pages);
        let key = boot.key(
            tokens.to_vec(),
            prefix_render(false, &ember_core::RenderOptions::default()),
        );
        assert_eq!(
            insert_checkpoint_releasing(
                cached,
                PAGE,
                None,
                0,
                key,
                slot,
                parent,
                0,
                page_ids,
                Some(&mut lease),
                offset,
                tokens.len(),
                arm,
                CHECKPOINTS_PER_CONVERSATION,
                seq,
                hook,
                released,
            ),
            StoreOutcome::Stored
        );
    }

    let pool = PagePool::new(16);
    let boot = test_boot(0x11, PAGE as u32);
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    let dense_head: Vec<u32> = (0..32).collect();
    let dense_child: Vec<u32> = (0..48).collect();
    let spec_head: Vec<u32> = (0..16).collect();
    store(
        &mut cached,
        &pool,
        &boot,
        &dense_head,
        1,
        None,
        crate::prefix_cache::StateArm::Dense,
        &mut seq,
        &mut hook,
        &mut released,
    );
    store(
        &mut cached,
        &pool,
        &boot,
        &dense_child,
        2,
        Some(1),
        crate::prefix_cache::StateArm::Dense,
        &mut seq,
        &mut hook,
        &mut released,
    );
    store(
        &mut cached,
        &pool,
        &boot,
        &spec_head,
        3,
        None,
        crate::prefix_cache::StateArm::Speculative,
        &mut seq,
        &mut hook,
        &mut released,
    );
    let next: Vec<u32> = (0..64).collect();
    let key = boot.key(
        next.clone(),
        prefix_render(false, &ember_core::RenderOptions::default()),
    );
    assert_eq!(
        chain_parent_slot(&cached, &key, &next, crate::prefix_cache::StateArm::Dense),
        Some(2),
        "a dense store takes the longest predecessor, whatever its arm"
    );
    assert_eq!(
        chain_parent_slot(
            &cached,
            &key,
            &next,
            crate::prefix_cache::StateArm::Speculative
        ),
        Some(3),
        "a speculative store skips the longer dense row for its own arm"
    );
    released.extend(cached.drain(..).filter(|entry| entry.slot == 3));
    assert_eq!(
        chain_parent_slot(
            &cached,
            &key,
            &next,
            crate::prefix_cache::StateArm::Speculative
        ),
        None,
        "with no same-arm predecessor a speculative store starts its own chain"
    );
}

/// A capacity eviction takes a checkpoint outside the active window before
/// one a conversation touched a moment ago, even when the LRU clock says
/// the cold entry is newer.
#[test]
fn a_capacity_eviction_takes_a_cold_checkpoint_before_a_hot_one() {
    const PAGE: usize = 16;
    let pool = PagePool::new(8);
    let boot = test_boot(0x11, PAGE as u32);
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    let mut store = |tokens: &[u32], slot: i64, now_ms: u64| {
        let key = boot.key(
            tokens.to_vec(),
            prefix_render(false, &ember_core::RenderOptions::default()),
        );
        let mut lease = pool.lease(1).expect("one page");
        let pages: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
        assert_eq!(
            insert_checkpoint_releasing(
                &mut cached,
                PAGE,
                None,
                now_ms,
                key,
                slot,
                None,
                0,
                pages,
                Some(&mut lease),
                0,
                1,
                crate::prefix_cache::StateArm::Dense,
                CHECKPOINTS_PER_CONVERSATION,
                &mut seq,
                &mut hook,
                &mut released,
            ),
            StoreOutcome::Stored
        );
    };
    store(&(0..16).collect::<Vec<u32>>(), 1, 1_000);
    store(&(100..116).collect::<Vec<u32>>(), 2, 99_500);
    // `cached[0]` is the hot entry and `cached[1]` the cold one. The hot
    // entry is older in the LRU clock; only the activity window
    // distinguishes them, and the cold one must be the victim.
    cached[0].last_used = 1;
    cached[1].last_used = 100;
    assert!(cache_entry_active(&cached[0], 100_000));
    assert!(!cache_entry_active(&cached[1], 100_000));

    let now_ms = 100_000;
    let key = boot.key(
        (200..216).collect::<Vec<u32>>(),
        prefix_render(false, &ember_core::RenderOptions::default()),
    );
    let mut lease = pool.lease(1).expect("one page");
    let pages: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
    released.clear();
    assert_eq!(
        insert_checkpoint_releasing(
            &mut cached,
            PAGE,
            Some(2),
            now_ms,
            key,
            3,
            None,
            0,
            pages,
            Some(&mut lease),
            0,
            1,
            crate::prefix_cache::StateArm::Dense,
            CHECKPOINTS_PER_CONVERSATION,
            &mut seq,
            &mut hook,
            &mut released,
        ),
        StoreOutcome::Stored
    );
    assert_eq!(
        released.iter().map(|entry| entry.slot).collect::<Vec<_>>(),
        vec![1],
        "the cold checkpoint is the victim, not the hot one"
    );
    let slots: Vec<i64> = cached.iter().map(|entry| entry.slot).collect();
    assert!(
        slots.contains(&2),
        "the recently active checkpoint survives"
    );
}

/// The per-branch budget merges a cold interior checkpoint before a hot
/// one, even when the hot interior is older in the LRU clock, and never
/// touches a sibling branch under the same shared head.
#[test]
fn the_branch_budget_merges_a_cold_interior_before_a_hot_one() {
    const PAGE: usize = 16;
    const BUDGET: usize = 4;
    let pool = PagePool::new(64);
    let boot = test_boot(0x11, PAGE as u32);
    let mut cached: std::collections::VecDeque<CachedPrefix> = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    #[allow(clippy::too_many_arguments)]
    fn store(
        cached: &mut std::collections::VecDeque<CachedPrefix>,
        pool: &PagePool,
        boot: &PrefixBoot,
        tokens: &[u32],
        slot: i64,
        parent: Option<i64>,
        now_ms: u64,
        budget: usize,
        seq: &mut u64,
        hook: &mut ServingPrefixHook,
        released: &mut Vec<CachedPrefix>,
    ) {
        let key = boot.key(
            tokens.to_vec(),
            prefix_render(false, &ember_core::RenderOptions::default()),
        );
        let mut lease = pool.lease(tokens.len() / PAGE).expect("the span's pages");
        let pages: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
        let offset = parent
            .and_then(|slot| cached.iter().find(|entry| entry.slot == slot))
            .map_or(0, |entry| entry.stored_pages);
        assert_eq!(
            insert_checkpoint_releasing(
                cached,
                PAGE,
                None,
                now_ms,
                key,
                slot,
                parent,
                0,
                pages,
                Some(&mut lease),
                offset,
                tokens.len() / PAGE,
                crate::prefix_cache::StateArm::Dense,
                budget,
                seq,
                hook,
                released,
            ),
            StoreOutcome::Stored
        );
    }
    let head: Vec<u32> = (0..16).collect();
    let span = |extra: u32, pages: u32| {
        let mut tokens = head.clone();
        tokens.extend(extra..extra + pages * 16);
        tokens
    };
    let a0 = span(0, 1);
    let a1 = span(0, 2);
    let a2 = span(0, 3);
    let a3 = span(0, 4);
    let a4 = span(0, 5);
    let b0 = span(100, 1);
    let b1 = span(100, 2);
    store(
        &mut cached,
        &pool,
        &boot,
        &head,
        1,
        None,
        1_000,
        BUDGET,
        &mut seq,
        &mut hook,
        &mut released,
    );
    for (tokens, slot, parent) in [
        (&a0, 2, 1),
        (&a1, 3, 2),
        (&a2, 4, 3),
        (&a3, 5, 4),
        (&b0, 6, 1),
        (&b1, 7, 6),
    ] {
        store(
            &mut cached,
            &pool,
            &boot,
            tokens,
            slot,
            Some(parent),
            1_000,
            BUDGET,
            &mut seq,
            &mut hook,
            &mut released,
        );
    }
    // Branch A is slots 2..=5 (four members, at its budget); branch B is
    // 6..=7. Slot 3 is hot, slot 4 is cold, slot 5 is hot. The next A store
    // leaves A one over budget, so the cold interior merges into its only
    // child. Branch B is a sibling and is not a candidate.
    for (slot, last_used) in [(3, 100), (4, 1), (5, 50)] {
        let at = cached
            .iter()
            .position(|entry| entry.slot == slot)
            .expect("the branch slot is resident");
        cached[at].last_used = last_used;
    }
    released.clear();
    store(
        &mut cached,
        &pool,
        &boot,
        &a4,
        8,
        Some(5),
        99_900,
        BUDGET,
        &mut seq,
        &mut hook,
        &mut released,
    );
    assert_eq!(cached.len(), BUDGET + 3, "head + A's four + B's two");
    assert_eq!(
        released.iter().map(|entry| entry.slot).collect::<Vec<_>>(),
        vec![4],
        "the cold interior in A merges; hot A and sibling B survive"
    );
    for slot in [2, 3, 5, 6, 7, 8] {
        assert!(
            cached.iter().any(|entry| entry.slot == slot),
            "slot {slot} survives"
        );
    }
}

/// A shared preamble's budget grows with its branches: four sessions that
/// adopt one 4,096-token head each keep three turn checkpoints, where the
/// flat eight-checkpoint budget would evict most of them.
#[test]
fn a_shared_preamble_keeps_each_branch_checkpoint() {
    const PAGE: usize = 128;
    const HEAD: usize = 4_096;
    const BUDGET: usize = 8;
    let pool = PagePool::new(512);
    let boot = test_boot(0x11, PAGE as u32);
    let mut cached: std::collections::VecDeque<CachedPrefix> = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    let head: Vec<u32> = (0..HEAD as u32).collect();
    let mut store = |tokens: &[u32], slot: i64, parent: Option<i64>, now_ms: u64| {
        let key = boot.key(
            tokens.to_vec(),
            prefix_render(false, &ember_core::RenderOptions::default()),
        );
        let mut lease = pool.lease(tokens.len() / PAGE).expect("the span's pages");
        let pages: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
        let offset = parent
            .and_then(|slot| cached.iter().find(|entry| entry.slot == slot))
            .map_or(0, |entry| entry.stored_pages);
        assert_eq!(
            insert_checkpoint_releasing(
                &mut cached,
                PAGE,
                None,
                now_ms,
                key,
                slot,
                parent,
                0,
                pages,
                Some(&mut lease),
                offset,
                tokens.len() / PAGE,
                crate::prefix_cache::StateArm::Dense,
                BUDGET,
                &mut seq,
                &mut hook,
                &mut released,
            ),
            StoreOutcome::Stored
        );
    };
    store(&head, 1, None, 1_000);
    let mut last_slots = Vec::new();
    for branch in 0..4i64 {
        let base = HEAD as u32 + (branch as u32) * 1_000;
        for turn in 0..3i64 {
            let slot = 10 + branch * 3 + turn;
            let parent = if turn == 0 { Some(1) } else { Some(slot - 1) };
            let mut tokens = head.clone();
            tokens.extend(base..base + (turn as u32 + 1) * PAGE as u32);
            store(&tokens, slot, parent, 2_000 + turn as u64);
            if turn == 2 {
                last_slots.push(slot);
            }
        }
    }
    assert_eq!(
        cached.len(),
        13,
        "the shared preamble keeps four branches of three checkpoints"
    );
    for slot in last_slots {
        assert!(
            cached.iter().any(|entry| entry.slot == slot),
            "branch checkpoint {slot} survives the budget"
        );
    }
}

/// A shorter store beside a longer resident checkpoint is a new reusable
/// boundary, not an equal-span duplicate.
///
/// The C4 warm pass can have a conversation's later-boundary checkpoint
/// resident when an earlier turn's store runs (a replay, a fork, or the
/// other lane's turn). The old `entry.span() >= stored` test suppressed the
/// shorter store, so the earlier prompt had no checkpoint even though its
/// span was cached; `omp-05#t2` after `omp-05#t3` is that case. A prompt
/// ending at the shorter span must restore it, while a longer prompt still
/// takes the longer checkpoint.
#[test]
fn a_shorter_store_beside_a_longer_checkpoint_is_kept() {
    const PAGE: usize = 16;
    let (mut serving, _pool) = trace_serving_mtp(PAGE, 16_384);
    let boot = serving.prefix_boot.clone().expect("prefix boot");
    let render = prefix_render(false, &serving.render);
    let long: Vec<u32> = (0..64).collect();
    let long_key = boot.key(long[..48].to_vec(), render);
    let mut long_lease = serving
        .kv_pool
        .as_ref()
        .expect("pool")
        .lease(4)
        .expect("long pages");
    let long_pages: Vec<i32> = long_lease
        .pages()
        .iter()
        .take(3)
        .map(|id| *id as i32)
        .collect();
    let mut released = Vec::new();
    assert_eq!(
        insert_checkpoint_releasing(
            &mut serving.cached,
            PAGE,
            None,
            0,
            long_key,
            1,
            None,
            0,
            long_pages,
            Some(&mut long_lease),
            0,
            4,
            StateArm::Dense,
            8,
            &mut serving.prefix_seq,
            &mut serving.prefix_hook,
            &mut released,
        ),
        StoreOutcome::Stored
    );
    assert_eq!(serving.cached[0].key.span(), 48);

    let mut short_lease = serving
        .kv_pool
        .as_ref()
        .expect("pool")
        .lease(4)
        .expect("short pages");
    let short_pages: Vec<i32> = short_lease
        .pages()
        .iter()
        .take(2)
        .map(|id| *id as i32)
        .collect();
    assert!(
        serving.prefix_store(
            &long,
            32,
            32,
            false,
            2,
            0,
            &short_pages,
            Some(&mut short_lease),
            4,
            StateArm::Dense,
            &[],
            false,
        ),
        "the shorter span stored beside the longer checkpoint"
    );
    assert_eq!(
        serving
            .metrics
            .session_store_suppressed
            .get("equal_span")
            .copied()
            .unwrap_or(0),
        0,
        "only an exact-span store is an equal-span duplicate"
    );
    assert_eq!(serving.cached.len(), 2, "the longer checkpoint survived");

    let short_prompt: Vec<u32> = (0..40).collect();
    let short_hit = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &short_prompt,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("the short prompt admits");
    assert_eq!(short_hit.resume.prefix_len, 32);
    serving.prefix_finish_hit(
        short_hit.ticket,
        short_hit.resume.prefix_len,
        short_hit.resume.prefix_slot,
        short_hit.resume.snapshot_slot,
    );

    let long_prompt: Vec<u32> = (0..64).collect();
    let long_hit = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &long_prompt,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("the long prompt admits");
    assert_eq!(long_hit.resume.prefix_len, 48);
}

/// A dense-staged checkpoint is restored under the dense arm.
///
/// The continuation namespace is a boot fact, so both arms of one `--mtp`
/// boot key the same entry — and the default one-lane schedule serves the
/// first turn dense and the second speculative. What they stage differs: the
/// dense arm runs ordinary execution (`Placement::execution_rows = 1`, no
/// draft state), and the speculative restore reads the row as the
/// continuation prefill wrote it. The admission therefore names the row's
/// arm (`checkpoint_arm`), and the arm chooser forces the prefill dense
/// (`ArmReason::DenseCheckpoint`) instead of refusing the checkpoint.
#[test]
fn a_dense_arm_checkpoint_restores_under_the_dense_checkpoint_arm() {
    let page = 16usize;
    let mut serving = continuation_hit_serving(page, 4);
    declare_restore_graph(&mut serving);
    let first: Vec<u32> = (0..80).collect();
    let store = serving.mtp_store_boundary(
        first.len(),
        synthetic_span(first.len(), page),
        0,
        PrefixExact::Off,
    );
    let _lease = store_pooled_entry(
        &mut serving,
        first[..store].to_vec(),
        1,
        store,
        8,
        StateArm::Dense,
    );
    let next: Vec<u32> = (0..96).collect();
    let hit = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &next,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("the dense continuation admits");
    assert_eq!(hit.resume.prefix_len, store, "the dense row restores");
    assert_eq!(
        hit.checkpoint_arm,
        Some(StateArm::Dense),
        "the hit names the arm the prefill must run"
    );
    serving.prefix_finish_hit(
        hit.ticket,
        hit.resume.prefix_len,
        hit.resume.prefix_slot,
        hit.resume.snapshot_slot,
    );

    // The same span staged by the speculative arm is a second candidate.
    // Selection keeps the first on a tie, and the freshly stored entry is
    // at the head of the deque, so a speculative admission now names it.
    let _lease = store_pooled_entry(
        &mut serving,
        first[..store].to_vec(),
        2,
        store,
        8,
        StateArm::Speculative,
    );
    let hit = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &next,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("the continuation admits");
    assert_eq!(hit.resume.prefix_len, store);
    assert_eq!(
        hit.resume.prefix_slot, 2,
        "the speculative-staged entry is the first same-span candidate"
    );
    assert_eq!(hit.checkpoint_arm, Some(StateArm::Speculative));
}

/// An `--mtp` boot stores a one-lane dense probe's checkpoint.
///
/// The row holds ordinary-execution bytes; a one-lane admission that
/// selects it is forced to the dense prefill (`ArmReason::DenseCheckpoint`),
/// so the probe's span is not lost. The dense store attaches as a child of
/// the shorter speculative entry (the conversation's head), not as a
/// replacement for it.
#[test]
fn a_dense_arm_store_is_kept_for_the_dense_checkpoint_arm() {
    let page = 16usize;
    let ids: Vec<u32> = (0..64).collect();
    let span = synthetic_span(ids.len(), page);
    assert_eq!(span, 48, "the fixture needs a whole page and a suffix");
    let suppressed = |serving: &Serving, reason: &str| {
        serving
            .metrics
            .session_store_suppressed
            .get(reason)
            .copied()
            .unwrap_or(0)
    };
    let mut serving = continuation_hit_serving(page, 4);
    declare_restore_graph(&mut serving);
    // The conversation's head is a chain checkpoint: the dense probe must
    // attach under it, not replace it.
    let key = serving
        .prefix_boot
        .as_ref()
        .expect("prefix boot")
        .key(ids[..32].to_vec(), prefix_render(false, &serving.render));
    let mut head_lease = serving
        .kv_pool
        .as_ref()
        .expect("pool")
        .lease(8)
        .expect("head pages");
    let head_pages: Vec<i32> = head_lease
        .pages()
        .iter()
        .take(2)
        .map(|id| *id as i32)
        .collect();
    let mut released = Vec::new();
    assert_eq!(
        insert_checkpoint_releasing(
            &mut serving.cached,
            page,
            None,
            0,
            key,
            1,
            None,
            0,
            head_pages,
            Some(&mut head_lease),
            0,
            8,
            StateArm::Speculative,
            8,
            &mut serving.prefix_seq,
            &mut serving.prefix_hook,
            &mut released,
        ),
        StoreOutcome::Stored,
        "the conversation's speculative head stores"
    );
    assert_eq!(serving.cached[0].key.span(), 32);
    let mut lease = serving
        .kv_pool
        .as_ref()
        .expect("pool")
        .lease(4)
        .expect("suffix pages");
    let pages: Vec<i32> = lease.pages().iter().take(3).map(|id| *id as i32).collect();
    let dense = serving.prefix_store(
        &ids,
        span,
        span,
        false,
        2,
        0,
        &pages,
        Some(&mut lease),
        4,
        StateArm::Dense,
        &[],
        false,
    );
    assert!(dense, "a one-lane dense probe stores its checkpoint");
    assert_eq!(suppressed(&serving, "dense_arm"), 0);
    assert_eq!(
        serving.cached.len(),
        2,
        "the shorter head and the dense child"
    );
    assert_eq!(serving.cached[0].key.span(), 48);
    assert_eq!(serving.cached[0].arm, StateArm::Dense);

    // A one-lane admission reads the dense checkpoint and names the arm
    // its prefill must run.
    let next: Vec<u32> = (0..80).collect();
    let hit = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &next,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("the continuation admits");
    assert_eq!(hit.resume.prefix_len, 48);
    assert_eq!(hit.checkpoint_arm, Some(StateArm::Dense));
    serving.prefix_finish_hit(
        hit.ticket,
        hit.resume.prefix_len,
        hit.resume.prefix_slot,
        hit.resume.snapshot_slot,
    );

    // The speculative arm's own store at the same span is a second
    // checkpoint under the same head: the dense row cannot serve a
    // speculative prefill without forcing it dense, so the chain keeps one
    // child per arm.
    let mut lease = serving
        .kv_pool
        .as_ref()
        .expect("pool")
        .lease(4)
        .expect("suffix pages");
    let pages: Vec<i32> = lease.pages().iter().take(3).map(|id| *id as i32).collect();
    let spec = serving.prefix_store(
        &ids,
        span,
        span,
        false,
        3,
        0,
        &pages,
        Some(&mut lease),
        4,
        StateArm::Speculative,
        &[],
        false,
    );
    assert!(spec, "the speculative arm stores its own span");
    assert_eq!(serving.cached.len(), 3, "head plus one child per arm");
    assert_eq!(serving.cached[0].key.span(), 48);
    assert_eq!(serving.cached[0].arm, StateArm::Speculative);
}

/// A checkpoint longer than the prompt is skipped, not scored as the miss
/// reason. Its common prefix is the whole prompt, so `refusal_rank` would
/// let its generic `prefix` out-rank the pinned entry the request actually
/// continues.
#[test]
fn a_longer_checkpoint_does_not_stamp_the_miss_reason() {
    let page = 16usize;
    let boot = test_boot(0x11, page as u32);
    let live_tokens: Vec<u32> = (0..32).collect();
    let live = identity_for(&boot, &live_tokens);
    let longer = cached(&(0..48).collect::<Vec<u32>>(), 9, 0, 4);
    let matching = CachedPrefix {
        in_use: true,
        ..cached(&live_tokens[..16], 10, 32, 4)
    };
    let entries = std::collections::VecDeque::from([longer, matching]);
    let lookup = select_prefix(
        &entries,
        &live,
        live_tokens.len(),
        8,
        page,
        ContinuationMode::Ordinary,
    );
    assert_eq!(lookup.index, None);
    assert_eq!(
        lookup.reason, "in_use",
        "the longer checkpoint's whole-prompt common prefix must not out-rank the pin"
    );
}

#[test]
fn same_domain_matches_domain_digest_across_every_field() {
    use crate::prefix_cache::{AdapterIdentity, ContentDigest, ContextGeometry, EngramIdentity};
    use crate::serve::tests::test_render;
    let boot = test_boot(0x11, 16);
    let base = boot.key(vec![1, 2, 3], test_render());
    let diff_tokens = boot.key(vec![9, 8, 7, 6], test_render());
    assert!(base.same_domain(&diff_tokens));
    assert_eq!(base.domain_digest(), diff_tokens.domain_digest());

    let mut variants: Vec<PackageIdentity> = Vec::new();
    let mut k = base.clone();
    k.content_id = Some(ContentDigest::new([0x22; 32]));
    variants.push(k);
    let mut k = base.clone();
    k.content_kind = None;
    variants.push(k);
    let mut k = base.clone();
    k.weights = Some(ContentDigest::new([0x33; 32]));
    variants.push(k);
    let mut k = base.clone();
    k.tokenizer = Some(ContentDigest::new([0x44; 32]));
    variants.push(k);
    let mut k = base.clone();
    k.namespace = Some(crate::prefix_cache::CacheNamespace::new("other"));
    variants.push(k);
    let mut k = base.clone();
    k.context = Some(ContextGeometry {
        context_tokens: 8192,
        page_tokens: 16,
    });
    variants.push(k);
    let mut k = base.clone();
    k.adapter = AdapterIdentity::lora(ContentDigest::new([0x55; 32]));
    variants.push(k);
    let mut k = base.clone();
    k.engram = EngramIdentity::Full;
    variants.push(k);
    let mut k = base.clone();
    k.images_unknown = true;
    variants.push(k);
    let mut k = base.clone();
    k.prefix.render.thinking = !k.prefix.render.thinking;
    variants.push(k);
    let mut k = base.clone();
    k.prefix.page_tokens = 32;
    variants.push(k);
    let mut k = base.clone();
    k.prefix.images.push(crate::prefix_cache::ImageSpan {
        start: 0,
        len: 4,
        image: crate::prefix_cache::ImageIdentity {
            patches: 4,
            digest: [0x66; 16],
        },
    });
    variants.push(k);

    for (idx, variant) in variants.iter().enumerate() {
        assert_eq!(
            base.same_domain(variant),
            base.domain_digest() == variant.domain_digest(),
            "variant {idx} disagreed with domain_digest()"
        );
        assert!(!base.same_domain(variant), "variant {idx} should differ");
    }
}

#[test]
fn preferred_chain_match_and_borrowed_lookup_match_session_index_on_hits_and_misses() {
    use crate::serve::tests::test_render;
    let page = 16usize;
    let boot = test_boot(0x11, page as u32);
    let shared_sys: Vec<u32> = (0..64).collect();
    let mut cached = std::collections::VecDeque::new();
    let mut slot = 100i64;
    let mut seq = 1u64;
    let mut conv0_tail = Vec::new();
    for conv in 0..12u32 {
        let mut tokens = shared_sys.clone();
        for turn in 0..4usize {
            let base = 0x1000_0000 + conv * 0x10_000 + (turn as u32) * 64;
            tokens.extend((0..32u32).map(|o| base + o));
            let mut entry = cached_entry(&tokens, slot, seq);
            entry.last_used = seq;
            if conv == 1 && turn == 2 {
                entry.in_use = true;
            }
            if conv == 2 && turn == 2 {
                entry.arm = StateArm::Dense;
            }
            cached.push_front(entry);
            if conv == 0 && turn == 3 {
                conv0_tail = tokens.clone();
            }
            slot += 1;
            seq += 1;
        }
    }

    let build_index = |entries: &std::collections::VecDeque<CachedPrefix>| {
        let mut index = crate::session_cache::SessionIndex::new(page, None);
        for entry in entries {
            let chain = entry.chain.clone().expect("chain");
            let _ = index.insert_resident(
                entry.slot as u64,
                chain,
                entry.stored_pages as u32,
                entry.in_use,
                entry.last_used,
            );
        }
        index
    };

    // 1. Warm hit continuing conv 0's longest checkpoint (with 3 shorter ancestors resident).
    let mut warm = conv0_tail.clone();
    warm.extend(0x9000..0x9020);
    // 2. Exact-continue full prompt hit.
    let exact_prompt = conv0_tail.clone();
    // 3. Cold miss sharing only the 64-token system prefix.
    let mut cold_miss = shared_sys.clone();
    cold_miss.extend(0x8000..0x8080);
    // 4. Pinned continuation miss (conv 1 turn 2 has in_use = true, shorter turn 1 is free).
    let mut pinned_miss = shared_sys.clone();
    for turn in 0..3usize {
        let base = 0x1000_0000 + 0x10_000 + (turn as u32) * 64;
        pinned_miss.extend((0..32u32).map(|o| base + o));
    }
    pinned_miss.push(0x9999);
    // 5. Dense-arm refusal when dense_reader = true (conv 2 turn 2).
    let mut arm_query = shared_sys.clone();
    for turn in 0..3usize {
        let base = 0x1000_0000 + 2 * 0x10_000 + (turn as u32) * 64;
        arm_query.extend((0..32u32).map(|o| base + o));
    }
    arm_query.push(0x9998);

    for (name, ids, dense_reader, exact) in [
        ("warm", &warm, false, PrefixExact::Off),
        ("exact_full", &exact_prompt, false, PrefixExact::Continue),
        ("cold_miss", &cold_miss, false, PrefixExact::Off),
        ("pinned", &pinned_miss, false, PrefixExact::Off),
        ("arm", &arm_query, true, PrefixExact::Off),
    ] {
        let live_owned = boot.key(ids.clone(), test_render());
        let live_meta = boot.key(Vec::new(), test_render());
        let chain = std::sync::Arc::new(crate::session_cache::BlockChain::new(
            page,
            live_meta.domain_digest(),
            ids,
        ));
        let mut idx_ref = build_index(&cached);
        let expected_pref = idx_ref
            .match_longest(&chain, 0)
            .and_then(|hit| cached.iter().position(|e| e.slot == hit.id as i64));
        let got_pref = preferred_chain_match(&cached, &chain);
        assert_eq!(got_pref, expected_pref, "{name}: preferred_chain_match");

        let mut idx_ref = build_index(&cached);
        let expected = admitted_lookup_with_session_for(
            &boot,
            &cached,
            &live_owned,
            0,
            page,
            dense_reader,
            exact,
            Some(&mut idx_ref),
            Some(std::sync::Arc::clone(&chain)),
        );
        let got = admitted_lookup_with_tokens_for(
            &boot,
            &cached,
            &live_meta,
            ids,
            0,
            page,
            dense_reader,
            exact,
            true,
            Some(chain),
        );
        assert_eq!(got.index, expected.index, "{name}: lookup index");
        assert_eq!(got.reason, expected.reason, "{name}: lookup reason");
    }
}

#[test]
fn preferred_chain_match_distinguishes_a_tie_from_one_more_block() {
    use crate::session_cache::BlockChain;
    let ids: Vec<u32> = (0..97).collect();
    let domain = identity_for(&test_boot(0x11, 16), &[]).domain_digest();
    let chain = BlockChain::new(16, domain, &ids);
    let mut rows = std::collections::VecDeque::new();
    // Equal shared heads use recency, then deque index; one more matched
    // block wins even with a lower clock. A shorter row can also win a tie.
    for (blocks, used, want) in [(3, 8, 0), (2, 9, 0), (3, 7, 0), (3, 8, 3), (4, 1, 4)] {
        let mut other = ids.clone();
        other[blocks * 16] ^= 1;
        rows.push_back(cached_entry(&other, rows.len() as i64, used));
        assert_eq!(preferred_chain_match(&rows, &chain), Some(want));
    }
    rows.push_back(cached_entry(&ids[..64], 5, 2));
    assert_eq!(preferred_chain_match(&rows, &chain), Some(5));
}

fn cached_entry(tokens: &[u32], slot: i64, seq: u64) -> CachedPrefix {
    let mut entry = super::tests::cached(tokens, slot, 0, tokens.len() / 16);
    entry.seq = seq;
    entry.last_used = seq;
    entry
}

#[test]
fn mixed_refusal_ties_keep_the_preferred_entry_or_first_in_order() {
    let boot = test_boot(0x11, 16);
    let ids: Vec<_> = (0..33).collect();
    let live = identity_for(&boot, &ids);
    let rows = std::collections::VecDeque::from([
        CachedPrefix {
            poisoned: true,
            ..cached(&ids[..16], 1, 0, 1)
        },
        CachedPrefix {
            stored_pages: 0,
            ..cached(&ids[..16], 2, 0, 1)
        },
        cached(&ids, 3, 0, 3), // silently ineligible, not a third reason
    ]);
    for (preferred, want) in [(None, "invalidated"), (Some(1), "identity")] {
        let got = select_prefix_preferred_for(
            &rows,
            &live,
            ids.len(),
            0,
            16,
            ContinuationMode::Ordinary,
            false,
            PrefixExact::Off,
            preferred,
        );
        assert_eq!((got.index, got.reason), (None, want));
    }
}

/// Distinguish warm returns from returns whose private checkpoint no longer
/// resides in the ring. The requests (second -> third turn) are recorded;
/// residency is a controlled input, not a claim about fleet hit rates.
#[test]
#[ignore = "release CPU measurement on recorded agent tool returns"]
fn recorded_return_resident_lookup_cost() {
    use crate::serve::agent_conformance::trace_bodies;
    use crate::session_cache::BlockChain;
    use std::{collections::VecDeque, hint::black_box, sync::Arc, time::Instant};

    const PAGE: usize = 128;
    const N: usize = 16;
    let (serving, _) = trace_serving_mtp(PAGE, 16_384);
    let boot = test_boot(0x11, PAGE as u32);
    let live = identity_for(&boot, &[]);
    let domain = live.domain_digest();
    let mut rows = VecDeque::new();
    let mut queries = Vec::new();
    for session in 1..=N {
        let bodies = trace_bodies(&format!("real-{session:02}"));
        let admit = |turn: usize| {
            crate::serve::chat_input(
                &serving,
                &serving.tokenizer,
                &bodies[turn],
                "/v1/chat/completions",
            )
            .unwrap()
        };
        let parent = admit(1);
        let next = admit(2);
        let span = &parent.ids[..parent.session_boundary];
        assert!(next.ids.starts_with(span));
        let pages = span.len().div_ceil(PAGE);
        let mut row = cached(span, session as i64, 0, pages);
        row.key = identity_for(&boot, span);
        row.chain = Some(Arc::new(BlockChain::new(PAGE, domain, span)));
        row.stored_pages = pages;
        rows.push_back(row);
        queries.push((Arc::new(BlockChain::new(PAGE, domain, &next.ids)), next.ids));
    }
    for resident in [N, N / 2] {
        rows.truncate(resident);
        let lookup = |i: usize| {
            let (chain, ids) = &queries[i];
            admitted_lookup_with_tokens_for(
                &boot,
                &rows,
                &live,
                ids,
                0,
                PAGE,
                false,
                PrefixExact::Continue,
                true,
                Some(Arc::clone(chain)),
            )
        };
        let expected: Vec<_> = queries
            .iter()
            .map(|(_, ids)| {
                let hit = rows
                    .iter()
                    .enumerate()
                    .filter(|(_, row)| ids.starts_with(&row.key.prefix.tokens))
                    .max_by_key(|(_, row)| row.key.span())
                    .map(|(i, _)| i);
                let reason = if hit.is_some() {
                    "eligible"
                } else if rows.iter().any(|row| row.key.span() <= ids.len()) {
                    "prefix"
                } else {
                    "identity"
                };
                (hit, reason)
            })
            .collect();
        for (i, want) in expected.iter().enumerate() {
            let got = lookup(i);
            assert_eq!(&(got.index, got.reason), want);
        }
        let mut samples = Vec::new();
        for _ in 0..9 {
            let start = Instant::now();
            for _ in 0..128 {
                for i in 0..N {
                    black_box(lookup(black_box(i)));
                }
            }
            samples.push(start.elapsed().as_nanos() / 128);
        }
        samples.sort_unstable();
        let hits = expected.iter().filter(|(hit, _)| hit.is_some()).count();
        println!("resident={resident} verified={N} hits={hits} wave_ns={samples:?}");
    }
}

#[test]
fn a_parent_chain_cannot_extend_beyond_the_compared_token_span() {
    let page = 16;
    let boot = test_boot(0x11, page as u32);
    let ids: Vec<_> = (0..64).collect();
    let key = identity_for(&boot, &ids);
    let mut sibling = ids[..48].to_vec();
    sibling[32] += 1;
    let parent = crate::session_cache::BlockChain::new(page, key.domain_digest(), &sibling);
    let chain = build_or_extend_chain(page, &key, Some((32, &parent)), None);
    let fresh = crate::session_cache::BlockChain::new(page, key.domain_digest(), &ids);
    assert_eq!(chain.hashes(), fresh.hashes());
    assert_eq!(chain.hashed_blocks(), fresh.blocks());
}

#[test]
fn checkpoint_and_in_place_extend_reuse_parent_chain_byte_identically() {
    use crate::serve::tests::test_render;
    let page = 16usize;
    let boot = test_boot(0x11, page as u32);
    let pool = ember_core::page_pool::PagePool::new(128);
    let mut cached = std::collections::VecDeque::new();
    let mut next_seq = 0u64;
    let mut hook = ServingPrefixHook::new();
    let mut released = Vec::new();
    let mut victims = Vec::new();

    // Turn 1: 64 tokens (4 blocks)
    let turn1: Vec<u32> = (0..64).collect();
    let mut lease1 = pool.lease(4).expect("4 pages");
    let pages1: Vec<i32> = lease1.pages().iter().map(|&p| p as i32).collect();
    let outcome = insert_checkpoint_releasing_with_victims(
        &mut cached,
        page,
        None,
        10,
        boot.key(turn1.clone(), test_render()),
        10,
        None,
        0,
        pages1.clone(),
        Some(&mut lease1),
        0,
        4,
        StateArm::Speculative,
        CHECKPOINTS_PER_CONVERSATION,
        &mut next_seq,
        &mut hook,
        &mut released,
        &mut victims,
    );
    assert_eq!(outcome, StoreOutcome::Stored);

    // Turn 2: 96 tokens (6 blocks -> only 2 new delta blocks past turn 1!)
    let turn2: Vec<u32> = (0..96).collect();
    let mut lease2 = pool.lease(2).expect("2 delta pages");
    let mut pages2 = pages1.clone();
    pages2.extend(lease2.pages().iter().map(|&p| p as i32));
    let key2 = boot.key(turn2.clone(), test_render());
    let expected_chain2 = crate::session_cache::BlockChain::new(page, key2.domain_digest(), &turn2);
    let mut store_child = |key, pages| {
        insert_checkpoint_releasing_with_victims(
            &mut cached,
            page,
            None,
            20,
            key,
            11,
            Some(10),
            0,
            pages,
            Some(&mut lease2),
            0,
            6,
            StateArm::Speculative,
            CHECKPOINTS_PER_CONVERSATION,
            &mut next_seq,
            &mut hook,
            &mut released,
            &mut victims,
        )
    };
    let mut fork = turn2.clone();
    fork[17] += 1;
    assert_eq!(
        store_child(boot.key(fork, test_render()), pages2.clone()),
        StoreOutcome::Rejected(crate::prefix_cache::CacheError::ChainLink)
    );
    assert_eq!(store_child(key2, pages2), StoreOutcome::Stored);
    let stored_chain2 = cached[0].chain.as_ref().expect("stored chain");
    assert_eq!(stored_chain2.hashes(), expected_chain2.hashes());
    assert_eq!(stored_chain2.tokens(), expected_chain2.tokens());
    assert_eq!(
        stored_chain2.hashed_blocks(),
        2,
        "checkpoint insert must extend parent chain and hash only the 2 delta blocks"
    );

    // In-place extend from 64 tokens to 112 tokens (7 blocks -> 3 new delta blocks).
    let mut legacy = std::collections::VecDeque::new();
    let mut lease_a = pool.lease(4).expect("4 pages");
    let pages_a: Vec<i32> = lease_a.pages().iter().map(|&p| p as i32).collect();
    let _ = insert_prefix_releasing_at_with_victims(
        &mut legacy,
        page,
        None,
        10,
        boot.key(turn1.clone(), test_render()),
        20,
        0,
        pages_a.clone(),
        Some(&mut lease_a),
        4,
        StateArm::Dense,
        &mut next_seq,
        &mut hook,
        &mut released,
        &mut victims,
    );
    let turn3: Vec<u32> = (0..112).collect();
    let mut lease_b = pool.lease(3).expect("3 delta pages");
    let mut pages_b = pages_a;
    pages_b.extend(lease_b.pages().iter().map(|&p| p as i32));
    let key3 = boot.key(turn3.clone(), test_render());
    let expected_chain3 = crate::session_cache::BlockChain::new(page, key3.domain_digest(), &turn3);
    let ext = extend_prefix_in_place_with_dense(
        &mut legacy,
        page,
        20,
        20,
        turn3.len(),
        key3,
        &pages_b,
        Some(&mut lease_b),
        0..0,
        None,
        30,
        StateArm::Dense,
        false,
        &mut next_seq,
        &mut released,
    );
    assert!(ext.extended, "in-place extend should succeed");
    let stored_chain3 = legacy[0].chain.as_ref().expect("extended chain");
    assert_eq!(stored_chain3.hashes(), expected_chain3.hashes());
    assert_eq!(stored_chain3.tokens(), expected_chain3.tokens());
    assert_eq!(
        stored_chain3.hashed_blocks(),
        3,
        "in-place extend must hash only the 3 new blocks"
    );
    assert!(
        legacy[0].is_reused() || legacy[0].link.is_none(),
        "in-place extension on chained entries marks reuse"
    );
}

#[test]
fn scan_resistant_eviction_prefers_probationary_cold_arrival_over_reused_warm_session() {
    const PAGE: usize = 16;
    let pool = PagePool::new(8);
    let boot = test_boot(0x31, PAGE as u32);
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    let store = |cached: &mut std::collections::VecDeque<CachedPrefix>,
                 seq: &mut u64,
                 hook: &mut ServingPrefixHook,
                 released: &mut Vec<CachedPrefix>,
                 tokens: &[u32],
                 slot: i64,
                 now_ms: u64,
                 cap: Option<u64>|
     -> StoreOutcome {
        let key = boot.key(
            tokens.to_vec(),
            prefix_render(false, &ember_core::RenderOptions::default()),
        );
        let mut lease = pool.lease(1).expect("one page");
        let pages: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
        insert_checkpoint_releasing(
            cached,
            PAGE,
            cap,
            now_ms,
            key,
            slot,
            None,
            0,
            pages,
            Some(&mut lease),
            0,
            1,
            crate::prefix_cache::StateArm::Dense,
            CHECKPOINTS_PER_CONVERSATION,
            seq,
            hook,
            released,
        )
    };

    // Warm session stored at t = 10 s and genuinely hit at t = 15 s.
    assert_eq!(
        store(
            &mut cached,
            &mut seq,
            &mut hook,
            &mut released,
            &(0..16).collect::<Vec<u32>>(),
            1,
            10_000,
            None,
        ),
        StoreOutcome::Stored
    );
    cached[0].mark_reused();
    cached[0].last_active_ms = 15_000;
    cached[0].last_used = 1;

    // Brand-new one-shot cold arrival stored at t = 104.5 s (inside 60 s active window).
    assert_eq!(
        store(
            &mut cached,
            &mut seq,
            &mut hook,
            &mut released,
            &(100..116).collect::<Vec<u32>>(),
            2,
            104_500,
            None,
        ),
        StoreOutcome::Stored
    );
    assert!(!cached[0].is_reused());

    // At t = 105 s: warm session (slot 1) is 90 s idle (> 60 s active window,
    // < 240 s protected window), while cold arrival (slot 2) is 0.5 s fresh.
    // Scan-resistant eviction must take the probationary cold arrival first.
    let now_ms = 105_000;
    assert!(!cache_entry_active(&cached[1], now_ms));
    assert!(cache_entry_active(&cached[0], now_ms));
    assert_eq!(cache_entry_protection_tier(&cached[1], now_ms), 2);
    assert_eq!(cache_entry_protection_tier(&cached[0], now_ms), 0);
    let idx = idle_victim_index(&cached, now_ms).expect("victim");
    assert_eq!(
        cached[idx].slot, 2,
        "probationary cold arrival must evict before reused warm session within protected window"
    );

    // Capacity eviction on the next store also evicts slot 2 and retains warm slot 1.
    released.clear();
    assert_eq!(
        store(
            &mut cached,
            &mut seq,
            &mut hook,
            &mut released,
            &(200..216).collect::<Vec<u32>>(),
            3,
            now_ms,
            Some(2),
        ),
        StoreOutcome::Stored
    );
    assert!(
        released.iter().any(|e| e.slot == 2),
        "capacity eviction must take probationary slot 2"
    );
    assert!(
        cached.iter().any(|e| e.slot == 1),
        "reused warm session slot 1 must survive cold-arrival churn"
    );

    // Once the warm session passes CACHE_PROTECTED_WINDOW_MS (15 s + 240 s = 255 s),
    // it demotes back to tier 0 and evicts before the newer active arrival (slot 3).
    let stale_now = 15_000 + CACHE_PROTECTED_WINDOW_MS;
    assert_eq!(
        cache_entry_protection_tier(
            cached.iter().find(|e| e.slot == 1).expect("slot 1"),
            stale_now
        ),
        0
    );
    let stale_idx = idle_victim_index(&cached, stale_now).expect("stale victim");
    assert_eq!(
        cached[stale_idx].slot, 1,
        "abandoned warm session past protected window must demote and reclaim cleanly"
    );
}

#[test]
fn reused_protection_inherits_along_private_linear_chain_not_under_shared_root() {
    const PAGE: usize = 16;
    let pool = PagePool::new(16);
    let boot = test_boot(0x32, PAGE as u32);
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    let render = prefix_render(false, &ember_core::RenderOptions::default());

    let store = |cached: &mut std::collections::VecDeque<CachedPrefix>,
                 seq: &mut u64,
                 hook: &mut ServingPrefixHook,
                 released: &mut Vec<CachedPrefix>,
                 tokens: &[u32],
                 slot: i64,
                 parent: Option<i64>,
                 now_ms: u64| {
        let key = boot.key(tokens.to_vec(), render);
        let parent_pages = parent
            .and_then(|p| cached.iter().find(|e| e.slot == p))
            .map_or(0, |e| e.pages.len());
        let total_pages = tokens.len() / PAGE;
        let delta_pages = total_pages - parent_pages;
        let mut lease = pool.lease(delta_pages).expect("delta lease");
        let mut page_ids = parent
            .and_then(|p| cached.iter().find(|e| e.slot == p))
            .map(|e| e.pages.clone())
            .unwrap_or_default();
        page_ids.extend(lease.pages().iter().map(|&p| p as i32));
        assert_eq!(
            insert_checkpoint_releasing(
                cached,
                PAGE,
                None,
                now_ms,
                key,
                slot,
                parent,
                0,
                page_ids,
                Some(&mut lease),
                0,
                total_pages,
                crate::prefix_cache::StateArm::Dense,
                CHECKPOINTS_PER_CONVERSATION,
                seq,
                hook,
                released,
            ),
            StoreOutcome::Stored
        );
    };

    // Shared system prompt root H (slot 10).
    let head: Vec<u32> = (0..16).collect();
    store(
        &mut cached,
        &mut seq,
        &mut hook,
        &mut released,
        &head,
        10,
        None,
        1_000,
    );
    cached[0].mark_reused();

    // Two concurrent Turn-0 sessions under H mark H as shared_or_forked.
    let mut sess_a0 = head.clone();
    sess_a0.extend(100..116);
    store(
        &mut cached,
        &mut seq,
        &mut hook,
        &mut released,
        &sess_a0,
        11,
        Some(10),
        2_000,
    );
    let mut sess_b0 = head.clone();
    sess_b0.extend(200..216);
    store(
        &mut cached,
        &mut seq,
        &mut hook,
        &mut released,
        &sess_b0,
        12,
        Some(10),
        3_000,
    );

    let h = cached.iter().find(|e| e.slot == 10).expect("H");
    assert!(h.is_shared_or_forked());
    assert_eq!(cache_entry_protection_tier(h, 10_000), 3);
    // Brand-new Turn-0 churn arrival C0 under shared H stays unreused (tier 1,
    // below reused sessions at tier 2 and above standalone cold scans at tier 0).
    let mut sess_c0 = head.clone();
    sess_c0.extend(300..316);
    store(
        &mut cached,
        &mut seq,
        &mut hook,
        &mut released,
        &sess_c0,
        13,
        Some(10),
        4_000,
    );
    let c0 = cached.iter().find(|e| e.slot == 13).expect("C0");
    assert!(
        !c0.is_reused(),
        "Turn-0 arrival under shared root must stay probationary"
    );
    assert_eq!(cache_entry_protection_tier(c0, 10_000), 1);

    // Session B returns for Turn 1: hit marks B0 reused, then B1 inherits reused = true,
    // and Turn 2 B2 inherits reused = true too.
    cached
        .iter_mut()
        .find(|e| e.slot == 12)
        .expect("B0")
        .mark_reused();
    let mut sess_b1 = sess_b0.clone();
    sess_b1.extend(216..232);
    store(
        &mut cached,
        &mut seq,
        &mut hook,
        &mut released,
        &sess_b1,
        14,
        Some(12),
        5_000,
    );
    assert!(
        cached
            .iter()
            .find(|e| e.slot == 14)
            .expect("B1")
            .is_reused(),
        "private linear continuation from reused parent must inherit protection"
    );
    let mut sess_b2 = sess_b1.clone();
    sess_b2.extend(232..248);
    store(
        &mut cached,
        &mut seq,
        &mut hook,
        &mut released,
        &sess_b2,
        15,
        Some(14),
        6_000,
    );
    assert!(
        cached
            .iter()
            .find(|e| e.slot == 15)
            .expect("B2")
            .is_reused(),
        "Turn 2 private linear continuation must inherit protection"
    );

    // Merging reused interior B1 into B2 preserves reused = true.
    assert!(merge_interior_slot(&mut cached, 14, &mut released));
    assert!(cached
        .iter()
        .find(|e| e.slot == 15)
        .expect("B2")
        .is_reused());

    // Among leaves (A0=11, C0=13, B2=15): C0 (probationary chain child, tier 1)
    // must evict before B2 (reused, tier 2) even when B2 is older than C0.
    cached
        .iter_mut()
        .find(|e| e.slot == 15)
        .expect("B2")
        .last_active_ms = 20_000;
    cached
        .iter_mut()
        .find(|e| e.slot == 13)
        .expect("C0")
        .last_active_ms = 109_000;
    // Mark A0 reused so C0 is the only probationary leaf.
    cached
        .iter_mut()
        .find(|e| e.slot == 11)
        .expect("A0")
        .mark_reused();
    cached
        .iter_mut()
        .find(|e| e.slot == 11)
        .expect("A0")
        .last_active_ms = 20_000;
    let victim = take_idle_victims_for_pages(&mut cached, 1, 110_000).expect("batch victim");
    assert_eq!(victim.len(), 1);
    assert_eq!(
        victim[0].slot, 13,
        "take_idle_victims_for_pages must evict fresh probationary C0 before older reused sessions"
    );
}

/// `c118780` regression: when a shorter prompt `A` (`17,393`-like, `parent=None`)
/// stores before a longer shared preamble `H` (`17,792`-like, `parent=Some(A)`),
/// concurrent sessions under `H` must each receive their own independent
/// per-branch checkpoint budget instead of collapsing into one 16-checkpoint cap.
#[test]
fn non_root_shared_head_below_shorter_prompt_gives_each_session_independent_budget() {
    let page = 16usize;
    let boot = test_boot(0x61, page as u32);
    let pool = ember_core::page_pool::PagePool::new(2048);
    let mut cached: std::collections::VecDeque<CachedPrefix> = std::collections::VecDeque::new();
    let mut seq = 0u64;
    let mut hook = ServingPrefixHook::new();
    let mut next_slot = 10i64;

    let store_entry = |cached: &mut std::collections::VecDeque<CachedPrefix>,
                       seq: &mut u64,
                       hook: &mut ServingPrefixHook,
                       next_slot: &mut i64,
                       tokens: &[u32],
                       parent: Option<i64>,
                       budget: usize|
     -> (i64, Vec<CachedPrefix>) {
        let parent_pages = parent.map_or(0, |p| {
            cached
                .iter()
                .find(|e| e.slot == p)
                .expect("parent resident")
                .stored_pages
        });
        let whole = tokens.len() / page;
        let owned = whole - parent_pages;
        let mut lease = pool.lease(owned).expect("pool pages");
        let mut page_ids = parent.map_or(Vec::new(), |p| {
            cached
                .iter()
                .find(|e| e.slot == p)
                .expect("parent resident")
                .pages
                .clone()
        });
        page_ids.extend(lease.pages().iter().map(|&p| p as i32));
        let slot = *next_slot;
        *next_slot += 1;
        let key = boot.key(tokens.to_vec(), crate::serve::tests::test_render());
        let mut released = Vec::new();
        let out = insert_checkpoint_releasing(
            cached,
            page,
            Some(2048),
            100_000,
            key,
            slot,
            parent,
            0,
            page_ids,
            Some(&mut lease),
            0,
            whole,
            StateArm::Speculative,
            budget,
            seq,
            hook,
            &mut released,
        );
        assert_eq!(out, StoreOutcome::Stored);
        (slot, released)
    };

    // 1. Shorter prompt `A` (32 tokens, parent=None) stores before shared head `H` (48 tokens).
    let a_tokens: Vec<u32> = (0..32).collect();
    let (slot_a, rel) = store_entry(
        &mut cached,
        &mut seq,
        &mut hook,
        &mut next_slot,
        &a_tokens,
        None,
        6,
    );
    assert!(rel.is_empty());

    let mut h_tokens = a_tokens.clone();
    h_tokens.extend(32..48);
    let (slot_h, rel) = store_entry(
        &mut cached,
        &mut seq,
        &mut hook,
        &mut next_slot,
        &h_tokens,
        Some(slot_a),
        6,
    );
    assert!(rel.is_empty());

    // 2. Two long multi-turn sessions under `H` (6 turns each = 12 > budget 6):
    //    once S1 has a child and S2 attaches under `H`, `H` promotes to a
    //    shared-head boundary and neither session evicts the other.
    let mut s1_tokens = h_tokens.clone();
    let mut s1_parent = slot_h;
    let mut s1_root = 0i64;
    for t in 0..6u32 {
        let base = 10_000 + t * 100;
        s1_tokens.extend(base..base + 16);
        let (slot, rel) = store_entry(
            &mut cached,
            &mut seq,
            &mut hook,
            &mut next_slot,
            &s1_tokens,
            Some(s1_parent),
            6,
        );
        if t == 0 {
            s1_root = slot;
        }
        // Only while S1 is the sole child under H does H count in A's branch (len 7 -> retires 0 on t<=4,
        // wait: H + S1_0..S1_4 = 6 entries; on t=5 len=7 retires oldest interior S1_0 unless S2 already forked).
        if t < 5 {
            assert!(rel.is_empty(), "S1 turn {t} fits budget 6");
        }
        s1_parent = slot;
        if t == 2 {
            // S2 arrives while S1 already has multi-turn children!
            let mut s2_tokens = h_tokens.clone();
            let mut s2_parent = slot_h;
            let mut s2_root = 0i64;
            for t2 in 0..6u32 {
                let base2 = 20_000 + t2 * 100;
                s2_tokens.extend(base2..base2 + 16);
                let (s2_slot, rel2) = store_entry(
                    &mut cached,
                    &mut seq,
                    &mut hook,
                    &mut next_slot,
                    &s2_tokens,
                    Some(s2_parent),
                    6,
                );
                if t2 == 0 {
                    s2_root = s2_slot;
                }
                assert!(
                    rel2.is_empty(),
                    "S2 turn {t2} must not evict S1 or itself under shared head H"
                );
                s2_parent = s2_slot;
            }
            assert_eq!(chain_branch_root(&cached, s2_parent), Some(s2_root));
            assert_eq!(chain_branch_members(&cached, s2_root).len(), 6);
            assert_eq!(chain_branch_root(&cached, slot_h), None);
        }
    }
    assert_eq!(chain_branch_root(&cached, s1_parent), Some(s1_root));
    assert_eq!(chain_branch_members(&cached, s1_root).len(), 6);

    // 3. Add sessions S3 and S4 (6 turns each): total 24 branch checkpoints + H + A = 26 entries,
    //    zero cross-session evictions, and `H` stays resident.
    for sess in 3..=4u32 {
        let mut st = h_tokens.clone();
        let mut sp = slot_h;
        let mut root = 0i64;
        for t in 0..6u32 {
            let base = sess * 10_000 + t * 100;
            st.extend(base..base + 16);
            let (s, rel) = store_entry(
                &mut cached,
                &mut seq,
                &mut hook,
                &mut next_slot,
                &st,
                Some(sp),
                6,
            );
            if t == 0 {
                root = s;
            }
            assert!(
                rel.is_empty(),
                "S{sess} turn {t} must keep independent budget"
            );
            sp = s;
        }
        assert_eq!(chain_branch_root(&cached, sp), Some(root));
        assert_eq!(chain_branch_members(&cached, root).len(), 6);
    }
    assert!(
        cached.iter().any(|e| e.slot == slot_h),
        "shared head H survives"
    );
    assert_eq!(cached.len(), 2 + 4 * 6);

    // 4. `reclaim_interior_row_with` treats each session's Turn 0 below non-root
    //    shared head `H` as a branch root (protected when `allow_private_branch_root = false`).
    let mut reclaimed = Vec::new();
    let reserved = std::collections::BTreeSet::new();
    let mut usable = |slot: i64| slot == s1_root;
    let freed = reclaim_interior_row_with(
        &mut cached,
        0,
        i64::MAX,
        &reserved,
        &mut usable,
        InteriorReclaimOptions {
            only_unhit_private: false,
            allow_private_branch_root: false,
        },
        &mut reclaimed,
    );
    assert_eq!(
        freed, None,
        "Turn 0 below non-root shared head H is a branch root and must not reclaim when disallowed"
    );
}

/// Negative guard: a single linear conversation whose interior entry acquired
/// `shared_or_forked = true` via a concurrent reader (`claim_reader`) still has
/// only 1 child and must NOT split its per-conversation checkpoint budget.
#[test]
fn shared_or_forked_linear_interior_with_single_child_does_not_split_budget() {
    let page = 16usize;
    let boot = test_boot(0x62, page as u32);
    let pool = ember_core::page_pool::PagePool::new(512);
    let mut cached: std::collections::VecDeque<CachedPrefix> = std::collections::VecDeque::new();
    let mut seq = 0u64;
    let mut hook = ServingPrefixHook::new();

    let mut tokens: Vec<u32> = (0..32).collect();
    let mut parent: Option<i64> = None;
    let mut all_pages: Vec<i32> = Vec::new();
    let budget = 5usize;

    for step in 0..10i64 {
        if step > 0 {
            let base = 50_000 + (step as u32) * 100;
            tokens.extend(base..base + 16);
        }
        let whole = tokens.len() / page;
        let owned = whole - all_pages.len();
        let mut lease = pool.lease(owned).unwrap();
        all_pages.extend(lease.pages().iter().map(|&p| p as i32));
        let key = boot.key(tokens.clone(), crate::serve::tests::test_render());
        let mut released = Vec::new();
        let out = insert_checkpoint_releasing(
            &mut cached,
            page,
            Some(512),
            100_000,
            key,
            100 + step,
            parent,
            0,
            all_pages.clone(),
            Some(&mut lease),
            0,
            whole,
            StateArm::Speculative,
            budget,
            &mut seq,
            &mut hook,
            &mut released,
        );
        assert_eq!(out, StoreOutcome::Stored);
        // Simulate a concurrent reader on Turn 3 (`slot = 103`), flipping
        // `shared_or_forked = true` on a single-child linear interior.
        if step == 4 {
            let entry = cached.iter_mut().find(|e| e.slot == 103).unwrap();
            entry.claim_reader();
            entry.claim_reader();
            entry.release_reader();
            entry.release_reader();
            assert!(entry.is_shared_or_forked());
        }
        parent = Some(100 + step);
    }

    // Head (100) + at most `budget` (5) branch entries = 6 total resident entries.
    assert_eq!(
        cached.len(),
        1 + budget,
        "a single-child shared_or_forked interior must not split the branch budget"
    );
    assert_eq!(chain_branch_root(&cached, 109), Some(101));
    assert_eq!(chain_branch_members(&cached, 101).len(), budget);
}

/// Independent `HashMap`/`BinaryHeap`/`mem::take` reference oracle for
/// `take_idle_victims_for_pages` (the `#2217` benchmark baseline, with its own
/// inline victim-rank specification independent of production `SlotPresence`,
/// `idle_victim_rank`, and dense-slot eviction helpers), used in both always-on
/// differential parity tests and the `#[ignore]` release benchmark.
fn legacy_take_idle_victims_hashmap_oracle(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    need_pages: usize,
    now_ms: u64,
) -> Option<Vec<CachedPrefix>> {
    use std::cmp::Reverse;
    use std::collections::{BinaryHeap, HashMap};

    fn reference_rank(entry: &CachedPrefix, now_ms: u64) -> (bool, u8, bool, u8, u64, u64, i64) {
        let protected_tier = if entry.last_active_ms == 0
            || now_ms.saturating_sub(entry.last_active_ms) >= CACHE_PROTECTED_WINDOW_MS
        {
            0
        } else if entry.is_shared_or_forked() {
            3
        } else if entry.is_reused() {
            2
        } else if entry.parent_slot().is_some() {
            1
        } else {
            0
        };
        let active = entry.last_active_ms != 0
            && now_ms.saturating_sub(entry.last_active_ms) < CACHE_ACTIVE_WINDOW_MS;
        let band = gdsf_value_band(entry, now_ms, &EvictionContext::default());
        (
            !entry.is_reply(),
            protected_tier,
            active,
            band,
            entry.last_used,
            entry.seq,
            entry.slot,
        )
    }

    let len = cached.len();
    if need_pages == 0 || len == 0 {
        return Some(Vec::new());
    }
    let mut slot_to_idx: HashMap<i64, usize> = HashMap::with_capacity(len);
    for (index, entry) in cached.iter().enumerate() {
        if slot_to_idx.insert(entry.slot, index).is_some() {
            return None;
        }
    }
    let mut child_count = vec![0u32; len];
    let mut parent_idx = vec![usize::MAX; len];
    for (index, entry) in cached.iter().enumerate() {
        if let Some(parent_slot) = entry.parent_slot() {
            if let Some(&pidx) = slot_to_idx.get(&parent_slot) {
                parent_idx[index] = pidx;
                child_count[pidx] = child_count[pidx].saturating_add(1);
            }
        }
    }
    let mut heap: BinaryHeap<Reverse<((bool, u8, bool, u8, u64, u64, i64), usize)>> =
        BinaryHeap::with_capacity(len);
    for (index, entry) in cached.iter().enumerate() {
        if !entry.in_use && child_count[index] == 0 {
            heap.push(Reverse((reference_rank(entry, now_ms), index)));
        }
    }
    let mut rank = vec![usize::MAX; len];
    let mut removed_count = 0usize;
    let mut sole_removed = usize::MAX;
    let mut freed_pages = 0usize;
    while freed_pages < need_pages {
        let Some(Reverse((_, idx))) = heap.pop() else {
            break;
        };
        rank[idx] = removed_count;
        sole_removed = idx;
        removed_count += 1;
        freed_pages = freed_pages.saturating_add(
            cached[idx]
                .lease
                .as_ref()
                .map_or(0, ember_core::PageLease::len),
        );
        let pidx = parent_idx[idx];
        if pidx != usize::MAX {
            child_count[pidx] -= 1;
            if child_count[pidx] == 0 && !cached[pidx].in_use {
                let parent = &cached[pidx];
                heap.push(Reverse((reference_rank(parent, now_ms), pidx)));
            }
        }
    }
    if removed_count == 0 {
        return Some(Vec::new());
    }
    if removed_count == 1 {
        return Some(vec![cached.remove(sole_removed).unwrap()]);
    }
    let old = std::mem::take(cached);
    cached.reserve(len - removed_count);
    let mut slots: Vec<Option<CachedPrefix>> = (0..removed_count).map(|_| None).collect();
    for (idx, entry) in old.into_iter().enumerate() {
        let r = rank[idx];
        if r == usize::MAX {
            cached.push_back(entry);
        } else {
            slots[r] = Some(entry);
        }
    }
    Some(slots.into_iter().map(Option::unwrap).collect())
}

#[test]
fn take_idle_victims_for_pages_dense_and_sparse_match_reference_oracle() {
    let page = 16usize;
    let mut rng = 0xD1CE_CAFE_1234_5678u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    for trial in 0..64u64 {
        let count = 12 + (next_u64() % 28) as usize;
        let pool_a = ember_core::page_pool::PagePool::new(2048);
        let pool_b = ember_core::page_pool::PagePool::new(2048);
        let mut specs: Vec<(i64, Option<i64>, usize, bool, bool, u64, u64, bool, bool)> =
            Vec::with_capacity(count);
        let mut used_slots = std::collections::HashSet::new();
        for i in 0..count {
            let slot = loop {
                let candidate = match trial % 3 {
                    0 => 1 + (next_u64() % 4_000) as i64,
                    1 => 8_192 + (next_u64() % 24_576) as i64, // C1024/C2048 dense virtual overflow (`8192..32768`)
                    _ => {
                        let raw = (next_u64() % 60_000) as i64 - 500;
                        if raw == 0 {
                            35_000 + i as i64
                        } else {
                            raw
                        }
                    }
                };
                if used_slots.insert(candidate) {
                    break candidate;
                }
            };
            let parent = match next_u64() % 100 {
                0..=59 if !specs.is_empty() => {
                    let p_idx = (next_u64() as usize) % specs.len();
                    Some(specs[p_idx].0)
                }
                // Exercise non-resident, negative, C2048 dense-edge, and >32768 out-of-range parent slots.
                60..=64 => Some(-7),
                65..=69 => Some(32_767),
                70..=74 => Some(40_000),
                _ => None,
            };
            // Include zero-page (`lease == None`) entries alongside normal leases.
            let lease_pages = if (next_u64() % 10) == 0 {
                0
            } else {
                1 + (next_u64() % 5) as usize
            };
            let in_use = (next_u64() % 5) == 0;
            let is_reply = (next_u64() % 4) == 0;
            let last_used = next_u64() % 50;
            let last_active_ms = if (next_u64() % 3) == 0 {
                0
            } else {
                100_000 + (next_u64() % 300_000)
            };
            let shared_or_forked = (next_u64() % 4) == 0;
            let reused = (next_u64() % 3) == 0;
            specs.push((
                slot,
                parent,
                lease_pages,
                in_use,
                is_reply,
                last_used,
                last_active_ms,
                shared_or_forked,
                reused,
            ));
        }

        let build = |pool: &ember_core::page_pool::PagePool| {
            let mut deque = std::collections::VecDeque::with_capacity(specs.len());
            for (
                idx,
                &(
                    slot,
                    parent,
                    lease_pages,
                    in_use,
                    is_reply,
                    last_used,
                    last_active_ms,
                    shared_or_forked,
                    reused,
                ),
            ) in specs.iter().enumerate()
            {
                let tokens = vec![(trial as u32) * 1000 + idx as u32; page];
                let mut e = cached_entry(&tokens, slot, idx as u64 + 1);
                e.stored_pages = lease_pages;
                e.lease = (lease_pages > 0).then(|| pool.lease(lease_pages).unwrap());
                e.in_use = in_use;
                e.last_used = last_used;
                e.last_active_ms = last_active_ms;
                e.link = Some(ChainLink {
                    parent,
                    reply: is_reply,
                    stored_alloc: 0,
                    stored_turns: 0,
                    had_child: false,
                    shared_or_forked,
                    reused,
                });
                deque.push_back(e);
            }
            deque
        };

        let now_ms = 350_000;
        for &need in &[0usize, 1, 2, 4, 18, 500] {
            let mut actual_deque = build(&pool_a);
            let mut oracle_deque = build(&pool_b);
            let actual = take_idle_victims_for_pages(&mut actual_deque, need, now_ms).unwrap();
            let expected =
                legacy_take_idle_victims_hashmap_oracle(&mut oracle_deque, need, now_ms).unwrap();
            let a_slots: Vec<(i64, u64)> = actual.iter().map(|e| (e.slot, e.seq)).collect();
            let e_slots: Vec<(i64, u64)> = expected.iter().map(|e| (e.slot, e.seq)).collect();
            assert_eq!(a_slots, e_slots, "trial={trial} need={need} victim order");
            let a_rem: Vec<(i64, u64)> = actual_deque.iter().map(|e| (e.slot, e.seq)).collect();
            let e_rem: Vec<(i64, u64)> = oracle_deque.iter().map(|e| (e.slot, e.seq)).collect();
            assert_eq!(a_rem, e_rem, "trial={trial} need={need} remaining order");
        }
    }

    // Explicit compaction-direction and TLS scratch reset parity:
    // front-clustered victims (backward shift), back-clustered victims
    // (forward shift), full-ring eviction (`removed_count == len`), and
    // `reset_dense_scratch()` followed by re-growth.
    for (label, reverse_ages, need) in [
        ("front_cluster", false, 20usize),
        ("back_cluster", true, 20usize),
        ("full_drain", false, 10_000usize),
    ] {
        let pool_a = ember_core::page_pool::PagePool::new(256);
        let pool_b = ember_core::page_pool::PagePool::new(256);
        let make = |pool: &ember_core::page_pool::PagePool| {
            let mut d = std::collections::VecDeque::new();
            for i in 0..48usize {
                let slot = 10_000 + i as i64;
                let parent = if i % 4 == 0 { None } else { Some(slot - 1) };
                let tokens = vec![i as u32 + 1; page];
                let mut e = cached_entry(&tokens, slot, i as u64 + 1);
                e.stored_pages = 2;
                e.lease = Some(pool.lease(2).unwrap());
                e.last_used = if reverse_ages {
                    (48 - i) as u64 * 10
                } else {
                    (i + 1) as u64 * 10
                };
                e.last_active_ms = 200_000;
                e.link = Some(ChainLink {
                    parent,
                    reply: false,
                    stored_alloc: 0,
                    stored_turns: 0,
                    had_child: false,
                    shared_or_forked: false,
                    reused: false,
                });
                d.push_back(e);
            }
            d
        };
        index::reset_dense_scratch();
        let front_before = eviction::eviction_front_compactions();
        let back_before = eviction::eviction_back_compactions();
        let mut actual_deque = make(&pool_a);
        let mut oracle_deque = make(&pool_b);
        let actual = take_idle_victims_for_pages(&mut actual_deque, need, 350_000).unwrap();
        let expected =
            legacy_take_idle_victims_hashmap_oracle(&mut oracle_deque, need, 350_000).unwrap();
        let a_slots: Vec<(i64, u64)> = actual.iter().map(|e| (e.slot, e.seq)).collect();
        let e_slots: Vec<(i64, u64)> = expected.iter().map(|e| (e.slot, e.seq)).collect();
        assert_eq!(a_slots, e_slots, "{label} victim order");
        let a_rem: Vec<(i64, u64)> = actual_deque.iter().map(|e| (e.slot, e.seq)).collect();
        let e_rem: Vec<(i64, u64)> = oracle_deque.iter().map(|e| (e.slot, e.seq)).collect();
        assert_eq!(a_rem, e_rem, "{label} remaining order");
        if label == "front_cluster" {
            assert!(
                eviction::eviction_front_compactions() > front_before,
                "front_cluster must exercise the front-shift compaction arm"
            );
        } else if label == "back_cluster" {
            assert!(
                eviction::eviction_back_compactions() > back_before,
                "back_cluster must exercise the back-shift compaction arm"
            );
        }
        index::reset_dense_scratch();
    }

    // IdleVictimKey::pack_flags must preserve strict lexicographical order across
    // all valid tiers (0..=7) and saturate tiers > 7 at the 3-bit ceiling 7.
    let mut prev: Option<u8> = None;
    for not_reply in [false, true] {
        for tier in 0u8..=7 {
            for active in [false, true] {
                let flags = eviction::IdleVictimKey::pack_flags(not_reply, tier, active);
                if let Some(p) = prev {
                    assert!(
                        flags > p,
                        "pack_flags not strictly monotonic at ({not_reply}, {tier}, {active}): {flags} <= {p}"
                    );
                }
                prev = Some(flags);
            }
        }
        // Out-of-range tiers clamp to 7 instead of wrapping to 0 or flipping `not_reply`.
        for overflow_tier in [8u8, 15, 255] {
            for active in [false, true] {
                assert_eq!(
                    eviction::IdleVictimKey::pack_flags(not_reply, overflow_tier, active),
                    eviction::IdleVictimKey::pack_flags(not_reply, 7, active),
                    "tier={overflow_tier} must clamp cleanly to 7"
                );
            }
        }
    }

    // Duplicate slots must return `None` across small dense, C1024/C2048 dense, and >32768 sparse rings.
    for dup_slots in [
        &[7i64, 7][..],
        &[10_768, 10_768],
        &[32_767, 32_767],
        &[40_000, 40_000],
        &[40_000, 7, 7],
    ] {
        let pool = ember_core::page_pool::PagePool::new(64);
        let mut deque = std::collections::VecDeque::new();
        for (idx, &slot) in dup_slots.iter().enumerate() {
            let tokens = vec![idx as u32 + 1; page];
            let mut e = cached_entry(&tokens, slot, idx as u64 + 1);
            e.lease = Some(pool.lease(1).unwrap());
            deque.push_back(e);
        }
        assert!(
            take_idle_victims_for_pages(&mut deque, 1, 100_000).is_none(),
            "duplicate slots {dup_slots:?} must return None"
        );
        assert!(
            legacy_take_idle_victims_hashmap_oracle(&mut deque, 1, 100_000).is_none(),
            "oracle parity on duplicate slots {dup_slots:?}"
        );
    }
}

#[test]
#[ignore]
fn bench_take_idle_victims_dense_vs_legacy_hashmap() {
    use std::hint::black_box;
    use std::time::Instant;

    let legacy_hashmap = legacy_take_idle_victims_hashmap_oracle;

    let page = 16usize;
    println!("| entries | scenario | legacy_hashmap_ns | dense_ns | speedup |");
    println!("|---:|---|---:|---:|---:|");

    for &n in &[512usize, 2048, 3328, 4096] {
        let pool = ember_core::page_pool::PagePool::new(n * 4 + 64);
        let mut base = std::collections::VecDeque::with_capacity(n);
        for i in 0..n {
            let slot = (i as i64) + 1;
            let parent = if i % 2 == 1 { Some(slot - 1) } else { None };
            let tokens = vec![i as u32 + 1; page];
            let mut e = cached_entry(&tokens, slot, i as u64 + 1);
            e.stored_pages = 2;
            e.lease = Some(pool.lease(2).unwrap());
            e.last_used = (i as u64) * 3;
            e.last_active_ms = 200_000;
            e.link = Some(ChainLink {
                parent,
                reply: false,
                stored_alloc: 0,
                stored_turns: 0,
                had_child: false,
                shared_or_forked: false,
                reused: i % 3 == 0,
            });
            base.push_back(e);
        }

        let now_ms = 210_000;
        for (label, need) in [
            ("single_victim (need=2)", 2usize),
            ("multi_victim (need=32)", 32),
        ] {
            let iters = if n >= 3000 { 400 } else { 1_000 };
            let t0 = Instant::now();
            for _ in 0..iters {
                let removed = legacy_hashmap(&mut base, need, now_ms).unwrap();
                black_box(removed.len());
                for entry in removed {
                    base.push_back(entry);
                }
            }
            let legacy_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

            let t1 = Instant::now();
            for _ in 0..iters {
                // Re-insert popped entries so each iteration measures an identical ring size.
                let removed = take_idle_victims_for_pages(&mut base, need, now_ms).unwrap();
                black_box(removed.len());
                for entry in removed {
                    base.push_back(entry);
                }
            }
            let dense_ns = t1.elapsed().as_nanos() as f64 / iters as f64;
            println!(
                "| {n} | {label} | {legacy_ns:.1} | {dense_ns:.1} | {:.1}x |",
                legacy_ns / dense_ns.max(0.1),
            );
        }
    }
}

#[test]
#[ignore]
fn bench_serve_cache_c256_c1024_c2048_dense_scaling() {
    use std::hint::black_box;
    use std::time::Instant;

    let page = 16usize;
    let now_ms = 210_000u64;

    // Exercise C256 (`max_slot=1024`), C1024 (`max_slot=10768`), and C2048 (`max_slot=21008`)
    // virtual-overflow slot geometries across:
    //  1) single-victim eviction (`take_idle_victims_for_pages(..., need=2)`)
    //  2) multi-victim eviction (`take_idle_victims_for_pages(..., need=32)`)
    //  3) chain walks (`chain_root`, `chain_branch_root`, `chain_ancestors`, `slots_with_live_subtree`)
    //  4) `SlotPresence::from_parents` + `prefix_metrics_view_from` (`resident_tokens_fast`)
    for &(label, n, slot_base) in &[
        ("C256_512", 512usize, 1i64),
        ("C1024_4096", 4_096usize, 6_672i64), // slots 6_672..10_768 (C1024 virtual overflow)
        ("C2048_8192", 8_192usize, 12_816i64), // slots 12_816..21_008 (C2048 virtual overflow)
    ] {
        let pool = ember_core::page_pool::PagePool::new(n * 3 + 64);
        let mut ring = std::collections::VecDeque::with_capacity(n);
        for i in 0..n {
            let slot = slot_base + i as i64;
            let parent = if i % 4 == 0 { None } else { Some(slot - 1) };
            let tokens = vec![i as u32 + 1; page];
            let mut e = cached_entry(&tokens, slot, i as u64 + 1);
            e.stored_pages = 2;
            e.lease = Some(pool.lease(2).unwrap());
            e.in_use = i % 16 == 0;
            e.last_used = (i as u64) * 3;
            e.last_active_ms = 200_000;
            e.link = Some(ChainLink {
                parent,
                reply: false,
                stored_alloc: 0,
                stored_turns: 0,
                had_child: false,
                shared_or_forked: i % 32 == 0,
                reused: i % 3 == 0,
            });
            ring.push_back(e);
        }

        let iters = if n >= 8_192 {
            150
        } else if n >= 4_096 {
            300
        } else {
            2_000
        };

        let t0 = Instant::now();
        for _ in 0..iters {
            let removed = take_idle_victims_for_pages(&mut ring, 2, now_ms).unwrap();
            black_box(removed.len());
            for entry in removed {
                ring.push_back(entry);
            }
        }
        let single_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            let removed = take_idle_victims_for_pages(&mut ring, 32, now_ms).unwrap();
            black_box(removed.len());
            for entry in removed {
                ring.push_back(entry);
            }
        }
        let multi_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let probe_slot = slot_base + (n as i64) - 1;
        let t2 = Instant::now();
        for _ in 0..iters {
            black_box(chain_root(&ring, probe_slot));
            black_box(chain_branch_root(&ring, probe_slot));
            black_box(chain_ancestors(&ring, probe_slot).len());
            black_box(slots_with_live_subtree(&ring).len());
        }
        let chain_us = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let mut sessions: Vec<(i64, u64)> = ring
            .iter()
            .map(|e| (e.slot, (e.stored_pages * page) as u64))
            .collect();
        sessions.sort_by_key(|&(slot, _)| slot);
        let t3 = Instant::now();
        for _ in 0..iters {
            let p = SlotPresence::from_parents(&ring);
            black_box(p.contains(probe_slot));
            black_box(index::resident_tokens_fast(&ring, &sessions));
        }
        let metrics_us = t3.elapsed().as_secs_f64() * 1e6 / iters as f64;

        println!(
            "BENCH_SERVE_CACHE_{label} single_victim_us={single_us:.2} multi_victim_us={multi_us:.2} chain_ops_us={chain_us:.2} presence_metrics_us={metrics_us:.2}"
        );
    }
}

#[test]
fn cache_salt_isolates_resident_prefix_and_preserves_unsalted_identity() {
    use crate::prefix_cache::{CacheNamespace, CacheSalt, RenderIdentity, StateArm};
    use crate::serve::lanes::{digest_shared_head_tokens, digest_shared_head_tokens_with_salt};
    use crate::serve::{PrefixOwnership, PrefixRoute, TestControls};

    const PAGE: usize = 16;
    let salt_a = CacheSalt::from_raw("tenant-alpha").expect("salt a");
    let salt_b = CacheSalt::from_raw("tenant-beta").expect("salt b");
    let render = RenderIdentity {
        style: 0,
        thinking: false,
    };

    // Class A identity on PrefixBoot keys and shared-head digests when unsalted.
    let boot = test_boot(0x31, PAGE as u32);
    let tokens: Vec<u32> = (0..(PAGE * 4) as u32).map(|i| 100 + i).collect();
    let k_with_none = boot.key_with_salt(tokens.clone(), render, None);
    let k_plain = boot.key(tokens.clone(), render);
    assert_eq!(k_with_none.domain_digest(), k_plain.domain_digest());
    assert_eq!(k_with_none.namespace, k_plain.namespace);
    assert_eq!(k_with_none.prefix.tokens, k_plain.prefix.tokens);
    assert_eq!(
        digest_shared_head_tokens_with_salt(&tokens, None),
        digest_shared_head_tokens(&tokens)
    );
    assert_ne!(
        digest_shared_head_tokens_with_salt(&tokens, Some(salt_a)),
        digest_shared_head_tokens(&tokens)
    );
    assert_ne!(
        digest_shared_head_tokens_with_salt(&tokens, Some(salt_a)),
        digest_shared_head_tokens_with_salt(&tokens, Some(salt_b))
    );

    // domain_key_for_namespace accepts base + valid salted children and rejects foreign namespaces.
    let child_ns = CacheNamespace::new(CacheNamespace::with_cache_salt(
        &boot.namespace,
        Some(salt_a),
    ));
    let foreign_ns = CacheNamespace::new(CacheNamespace::with_cache_salt(
        "foreign-base",
        Some(salt_a),
    ));
    let malformed_ns = CacheNamespace::new(format!("{}#salt:bad", boot.namespace));
    assert!(boot
        .domain_key_for_namespace(render, Some(&child_ns))
        .is_some());
    assert!(boot
        .domain_key_for_namespace(render, Some(&foreign_ns))
        .is_none());
    assert!(boot
        .domain_key_for_namespace(render, Some(&malformed_ns))
        .is_none());

    // Live resident cache isolation via prefix_store_with_dense_and_salt + prefix_admit_single_with_salt.
    let (mut serving, pool) = trace_serving_mtp(PAGE, 256);
    let mut prompt: Vec<u32> = (0..(PAGE * 3 + 5) as u32).map(|i| 200 + i).collect();
    let boundary = PAGE * 3;
    let sampling = ember_core::stage::Sampling::default();

    // 1. Cold admit & store under salt A.
    let admit_a0 = serving
        .prefix_admit_single_with_salt(
            PrefixRoute::ChatCompletions,
            &prompt,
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
        .expect("admit salt A cold");
    assert_eq!(admit_a0.resume.prefix_len, 0);
    let mut lease_a = pool.lease(4).expect("lease A");
    let pages_a: Vec<i32> = lease_a.pages().iter().map(|&p| p as i32).collect();
    let stored_a = serving.prefix_store_with_dense_and_salt(
        &prompt,
        boundary,
        boundary,
        false,
        admit_a0.resume.snapshot_slot,
        admit_a0.resume.page_base,
        &pages_a,
        Some(&mut lease_a),
        pages_a.len(),
        StateArm::Speculative,
        &[],
        false,
        false,
        Some(salt_a),
    );
    assert!(stored_a, "salted A checkpoint must store");
    serving.prefix_finish_miss(admit_a0.ticket, stored_a, admit_a0.resume.snapshot_slot);

    // 2. Matching salt A hits full 3-page prefix.
    prompt.push(999);
    let admit_a1 = serving
        .prefix_admit_single_with_salt(
            PrefixRoute::ChatCompletions,
            &prompt,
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
        .expect("admit salt A warm");
    assert_eq!(admit_a1.resume.prefix_len, boundary);
    serving.prefix_abandon(
        admit_a1.ticket,
        admit_a1.resume.prefix_slot,
        admit_a1.resume.snapshot_slot,
    );

    // 3. Different salt B and unsalted None MUST miss the salt A entry.
    for other_salt in [Some(salt_b), None] {
        let admit_other = serving
            .prefix_admit_single_with_salt(
                PrefixRoute::ChatCompletions,
                &prompt,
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
                other_salt,
            )
            .expect("admit isolated salt");
        assert_eq!(
            admit_other.resume.prefix_len, 0,
            "entry stored under salt A must not hit for {other_salt:?}"
        );
        serving.prefix_abandon(
            admit_other.ticket,
            admit_other.resume.prefix_slot,
            admit_other.resume.snapshot_slot,
        );
    }

    // 4. Unsalted store hits unsalted and misses salt B.
    let admit_u0 = serving
        .prefix_admit_single_with_salt(
            PrefixRoute::ChatCompletions,
            &prompt,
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
            None,
        )
        .expect("admit unsalted cold");
    assert_eq!(admit_u0.resume.prefix_len, 0);
    let mut lease_u = pool.lease(4).expect("lease U");
    let pages_u: Vec<i32> = lease_u.pages().iter().map(|&p| p as i32).collect();
    let stored_u = serving.prefix_store_with_dense_and_salt(
        &prompt,
        boundary,
        boundary,
        false,
        admit_u0.resume.snapshot_slot,
        admit_u0.resume.page_base,
        &pages_u,
        Some(&mut lease_u),
        pages_u.len(),
        StateArm::Speculative,
        &[],
        false,
        false,
        None,
    );
    assert!(stored_u, "unsalted checkpoint must store");
    serving.prefix_finish_miss(admit_u0.ticket, stored_u, admit_u0.resume.snapshot_slot);

    let admit_u1 = serving
        .prefix_admit_single_with_salt(
            PrefixRoute::ChatCompletions,
            &prompt,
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
            None,
        )
        .expect("admit unsalted warm");
    assert_eq!(admit_u1.resume.prefix_len, boundary);
    serving.prefix_abandon(
        admit_u1.ticket,
        admit_u1.resume.prefix_slot,
        admit_u1.resume.snapshot_slot,
    );

    let admit_b_after_u = serving
        .prefix_admit_single_with_salt(
            PrefixRoute::ChatCompletions,
            &prompt,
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
            Some(salt_b),
        )
        .expect("admit salt B after unsalted store");
    assert_eq!(
        admit_b_after_u.resume.prefix_len, 0,
        "unsalted checkpoint must not hit for salt B"
    );
    serving.prefix_abandon(
        admit_b_after_u.ticket,
        admit_b_after_u.resume.prefix_slot,
        admit_b_after_u.resume.snapshot_slot,
    );
}

#[test]
fn gdsf_eviction_prefers_offload_backed_and_low_density_leaves_in_dense_and_sparse_ranges() {
    use crate::serve::tests::cached_for;
    use std::collections::VecDeque;

    let boot = test_boot(0x66, 128);
    let now_ms = 100_000;
    let tok_16k: Vec<u32> = (1..=16_384).collect();
    let tok_32k: Vec<u32> = (1..=32_768).collect();

    for slot_base in [1i64, 100_000i64] {
        let pool = std::sync::Arc::new(ember_core::PagePool::new(1024));
        let make = |tokens: &[u32], offset: i64, seq: u64, pages: usize| {
            let mut e = cached_for(&boot, tokens, slot_base + offset, 0, pages);
            let lease = pool.lease(pages).expect("lease");
            e.pages = lease.pages().iter().map(|&p| p as i32).collect();
            e.lease = Some(lease);
            e.seq = seq;
            e.last_used = 100 + seq;
            e.last_active_ms = now_ms;
            e
        };

        // Five active-window unpinned leaves of equal protection tier (tier 0),
        // ordered so pure LRU would evict in seq order 10, 11, 12, 13, 14:
        // - seq 10: unbacked compact 2-page 32k delta (highest GDSF density -> must survive!)
        // - seq 11: unbacked 8-hit hot 16k leaf (high GDSF density -> evicted 4th)
        // - seq 12: unbacked 0-hit bloated 16k leaf (medium density -> evicted 3rd)
        // - seq 13: host-restored 16k leaf (`host_origin.is_some()` -> evicted 1st/2nd)
        // - seq 14: shadow-preparked 16k leaf (`preparked_seqs` -> evicted 1st/2nd)
        let compact = make(&tok_32k, 0, 10, 2);
        let hot = make(&tok_16k, 1, 11, 128);
        let bloated = make(&tok_16k, 2, 12, 128);
        let mut restored = make(&tok_16k, 3, 13, 128);
        restored.host_origin = Some([0xAB; 32]);
        let preparked = make(&tok_16k, 4, 14, 128);

        let mut cached = VecDeque::from(vec![compact, hot, bloated, restored, preparked]);
        let mut hits = PrefixHitCounts::default();
        for _ in 0..8 {
            hits.record_hit(11);
        }
        let ctx = EvictionContext::new(&[14], Some(&hits));

        // Evict 512 pages (4 x 128-page leaves), leaving only the 2-page compact delta.
        let victims =
            take_idle_victims_for_pages_with(&mut cached, 512, now_ms, &ctx).expect("victims");
        let evicted_seqs: Vec<u64> = victims.iter().map(|e| e.seq).collect();
        assert_eq!(
            evicted_seqs,
            vec![13, 14, 12, 11],
            "slot_base={slot_base}: host-backed (13, 14) must evict before bloated unbacked (12) before 8-hit hot (11)"
        );
        assert_eq!(cached.len(), 1);
        assert_eq!(
            cached[0].seq, 10,
            "slot_base={slot_base}: compact 2-page 32k delta (10) must survive"
        );
    }
}

#[test]
fn chain_insert_shares_token_backing_across_ancestors_without_pinning_shared_head() {
    use std::sync::Arc;

    const PAGE: usize = 128;
    let boot = test_boot(0x77, PAGE as u32);
    let render = ember_core::RenderOptions::default();
    let pool = Arc::new(ember_core::PagePool::new(4096));
    let mut cached = std::collections::VecDeque::new();
    let mut next_seq = 0u64;
    let mut hook = crate::serve::ServingPrefixHook::default();
    let mut released = Vec::new();

    // Shared 45-page (5,760-token) system head on slot 1.
    let full_tokens: Vec<u32> = (1..=40_960u32).collect();
    let head_pages = 45usize;
    let head_span = head_pages * PAGE;
    let mut head_lease = pool.lease(head_pages).expect("head lease");
    let head_pids: Vec<i32> = head_lease.pages().iter().map(|&p| p as i32).collect();
    let head_key =
        store_key_with_salt(&boot, &full_tokens, false, &render, head_span, None).expect("head");
    assert!(matches!(
        insert_checkpoint_releasing(
            &mut cached,
            PAGE,
            Some(4096),
            1_000,
            head_key,
            1,
            None,
            0,
            head_pids.clone(),
            Some(&mut head_lease),
            0,
            head_pages,
            StateArm::Speculative,
            CHECKPOINTS_PER_CONVERSATION,
            &mut next_seq,
            &mut hook,
            &mut released,
        ),
        StoreOutcome::Stored
    ));

    // Attach 5 extending turns (`20,480 -> 40,960` tokens, all within 2x of the
    // final turn), with the final turn built via `store_key_with_salt_shared`
    // over an `Arc<Vec<u32>>` simulating `Live::ids` from `PromptTokenCache`.
    let turn_pages = [160usize, 200, 240, 280, 320];
    let mut parent_slot = 1i64;
    let mut composed_pids = head_pids;
    let final_arc = Arc::new(full_tokens.clone());

    for (idx, &total_pages) in turn_pages.iter().enumerate() {
        let owned = total_pages - composed_pids.len();
        let mut lease = pool.lease(owned).expect("turn lease");
        composed_pids.extend(lease.pages().iter().map(|&p| p as i32));
        let span = total_pages * PAGE;
        let slot = (idx + 2) as i64;
        let key = if idx + 1 == turn_pages.len() {
            store_key_with_salt_shared(&boot, &final_arc, false, &render, span, None)
                .expect("shared leaf key")
        } else {
            store_key_with_salt(&boot, &full_tokens, false, &render, span, None).expect("turn key")
        };
        assert!(matches!(
            insert_checkpoint_releasing(
                &mut cached,
                PAGE,
                Some(4096),
                2_000 + idx as u64 * 100,
                key,
                slot,
                Some(parent_slot),
                0,
                composed_pids.clone(),
                Some(&mut lease),
                0,
                total_pages,
                StateArm::Speculative,
                CHECKPOINTS_PER_CONVERSATION,
                &mut next_seq,
                &mut hook,
                &mut released,
            ),
            StoreOutcome::Stored
        ));
        parent_slot = slot;
    }

    let head = cached.iter().find(|e| e.slot == 1).expect("head");
    let leaf = cached.iter().find(|e| e.slot == 6).expect("leaf");
    assert!(
        leaf.key.prefix.tokens.shares_arc(&final_arc),
        "store_key_with_salt_shared must share Live::ids Arc with zero copy"
    );
    assert!(
        !head
            .key
            .prefix
            .tokens
            .shares_backing_with(&leaf.key.prefix.tokens),
        "5,760-token shared head must never pin the 40,960-token child buffer"
    );
    assert!(head.key.prefix.tokens.backing_capacity() <= head_span * 2);

    // Every non-head turn (`slot 2..=6`, spans `20,480..=40,960`) must share the
    // exact same single `Arc<Vec<u32>>` backing allocation while preserving
    // exact per-checkpoint spans and token contents.
    for (idx, &total_pages) in turn_pages.iter().enumerate() {
        let slot = (idx + 2) as i64;
        let entry = cached.iter().find(|e| e.slot == slot).expect("turn entry");
        let expected_span = total_pages * PAGE;
        assert_eq!(entry.key.span(), expected_span);
        assert_eq!(
            entry.key.prefix.tokens.as_slice(),
            &full_tokens[..expected_span]
        );
        assert!(
            entry.key.prefix.tokens.shares_arc(&final_arc),
            "turn slot {slot} ({expected_span} tokens) must share the single leaf Arc"
        );
    }
}
