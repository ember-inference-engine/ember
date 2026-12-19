//! The `session_cache` serve tests; moved out of `serve.rs` unchanged (wave 3).
use super::*;
#[rustfmt::skip]
mod cut_prefill;
#[rustfmt::skip]
mod session_restore;
#[rustfmt::skip]
mod session_growth;
#[rustfmt::skip]
mod session_reuse;
#[rustfmt::skip]
mod session_ownership;
#[rustfmt::skip]
mod session_sampling;
/// A snapshot row one rank refuses is a world checkpoint decision, not a
/// silently adopted row: every rank learns it, none stores the entry, and
/// the request continues (only that turn's checkpoint is lost).
///
/// Four real rank threads drive `prefill_launch` itself with a bad row on
/// rank 2. The control store proves the harness would publish the same span
/// if the boundary had survived. `session_cache` selects the store path:
/// `true` is `--session-cache`, `false` the legacy `--prefix-cache` boot
/// that ignores `session_boundary` and derives its span from the prompt.
pub(crate) fn refused_snapshot_world(session_cache: bool) {
    use crate::contract_stage::kind;
    use ember_core::completion::RecordHeader;
    use std::sync::{Arc, Mutex};

    let path = if session_cache {
        "session cache"
    } else {
        "legacy prefix cache"
    };

    const PAGE: usize = 16;
    // The legacy ladder splits strictly inside the prompt (a checkpoint at
    // the prompt's end leaves no token to decode from), so the fixture's
    // prompt is one page longer than the staged endpoint.
    const PROMPT: usize = 64;
    const BOUNDARY: usize = 48;
    const LANE: i64 = 2;
    const SEQUENCE: i64 = 7;
    const GENERATION: i64 = 4;
    let world =
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(10))
            .expect("a four-rank test world");
    let (tokenizer, _) = replay_tokenizer();
    let ids = text_tokens(&tokenizer, &"p".repeat(PROMPT));
    assert_eq!(ids.len(), PROMPT);
    let answers = Arc::new(Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        for rank in 0..4usize {
            let world = Arc::clone(&world);
            let ids = ids.clone();
            let answers = Arc::clone(&answers);
            scope.spawn(move || {
                let mut serving = session_store_serving_with(PAGE, session_cache);
                serving.world = true;
                serving.rank = rank;
                serving.test_world = Some(Arc::clone(&world));
                serving.generation = 9;
                serving.slot_lo = 1;
                serving.slot_hi = 8;
                serving.next_slot = 1;
                serving
                    .contracts
                    .model
                    .graphs
                    .push(transfer_graph("snapshot1", kind::SNAPSHOT));

                let (conn, client) = pair();
                let mut lane = test_live(conn);
                lane.slot = LANE;
                lane.state_slot = 1;
                lane.ids = ids.clone().into();
                // A hit that reused its own row: the refused split snapshot
                // moved the only checkpoint it could advertise. The entry
                // must stay pinned while the lane decodes and be dropped
                // when it retires, identically on every rank.
                lane.resume = transfer_resume(PROMPT, GENERATION);
                lane.resume.prefix_slot = 1;
                lane.resume.snapshot_slot = 1;
                serving.cached.push_back(CachedPrefix {
                    in_use: true,
                    row_reuse_inflight: true,
                    ..cached(&[7u32; 16], 1, 0, 4)
                });
                let mut state = PrefillState {
                    frame: ember_core::Frame::default(),
                    local_launches: Default::default(),
                    reports: vec![
                        transfer_report("init1", SEQUENCE, None),
                        transfer_report("snapshot1", SEQUENCE, Some(BOUNDARY)),
                    ],
                    next: 2,
                    first_rung: None,
                    sentinel_staged: true,
                    cohort: 1,
                    prearmed: None,
                    whole_ladder: true,
                    staging: Default::default(),
                    page_table_window_len: 0,
                    virtual_transfers: Default::default(),
                };
                // Only rank 2 reads a row that does not hold the staged
                // endpoint; every peer's row is this request's.
                let consumed = if rank == 2 {
                    (BOUNDARY - PAGE) as i64
                } else {
                    BOUNDARY as i64
                };
                serving
                    .scripted
                    .as_mut()
                    .expect("a replay serving")
                    .prefill_rows
                    .push((
                        1,
                        LANE,
                        RecordHeader {
                            generation: GENERATION,
                            sequence: SEQUENCE,
                            consumed,
                            generated: 0,
                            sampled: -1,
                            status: 2,
                            error: 0,
                            reserved: 0,
                        },
                    ));

                let mut launched = false;
                let stop = serving
                    .prefill_launch(&mut lane, &mut state, 1, &mut launched)
                    .expect("a refused checkpoint continues the ladder");
                assert!(!stop, "{path} rank {rank}: the ladder continues");
                assert!(
                    lane.failure.is_none() && !lane.done,
                    "{path} rank {rank}: the request is not refused"
                );
                // The refusing rank drops its own boundary immediately; the
                // peers learn the refusal from the next step plan, which is
                // the one ordered round every rank enters.
                if rank == 2 {
                    assert_eq!(
                        lane.cache_boundary, 0,
                        "{path} rank {rank}: the refused row names no checkpoint"
                    );
                }
                let report = serving.plan_report(
                    std::slice::from_ref(&lane),
                    &[],
                    1,
                    false,
                    &std::collections::BTreeSet::new(),
                );
                let plan = world
                    .plan_step(rank, 1, report)
                    .expect("one step plan carries the checkpoint refusal");
                serving.apply_planned_refusals(&plan, std::slice::from_mut(&mut lane), &mut []);
                assert_eq!(
                    lane.cache_boundary, 0,
                    "{path} rank {rank}: no checkpoint may name the row"
                );
                // The entry still owns this lane's staged prefix pages.
                // Releasing it at the decision would return those pages to
                // the pool under a live lane; every rank holds it until the
                // lane retires.
                assert_eq!(
                    serving.cached.len(),
                    1,
                    "{path} rank {rank}: the reused row stays pinned while the lane lives"
                );
                assert!(
                    serving.cached[0].in_use
                        && serving.cached[0].row_reuse_inflight
                        && serving.cached[0].poisoned,
                    "{path} rank {rank}: the entry is still this lane's inadmissible source"
                );
                assert_eq!(
                    serving.metrics.session_row_reuse_invalidations, 1,
                    "{path} rank {rank}: the refusal marks the entry once"
                );

                // The finalizer is the only store path. Finish the lane so
                // the answer is written, then assert the entry is dropped
                // and nothing was published.
                lane.done = true;
                let mut first_error = None;
                assert!(
                    serving.finish_lane(lane, &mut first_error).is_none(),
                    "no pending world fact"
                );
                assert!(first_error.is_none(), "{path} rank {rank} answered");
                assert!(
                    serving.cached.is_empty(),
                    "{path} rank {rank} stored an entry naming the refused checkpoint"
                );
                assert_eq!(
                    serving.metrics.session_row_reuse_invalidations, 1,
                    "{path} rank {rank}: every rank invalidates exactly once at retirement"
                );
                assert_eq!(
                    serving.metrics.prefix_refused_snapshots, 1,
                    "{path} rank {rank} counts the checkpoint it suppressed"
                );
                let line = serving
                    .prefix_refusal_log
                    .last()
                    .expect("a refused checkpoint logs a warn line");
                assert!(
                    line.contains("snapshot checkpoint")
                        && line.contains("ember_prefix_refused_snapshots_total=1"),
                    "{path} rank {rank}: {line}"
                );

                // The control: the same store with the staged boundary
                // publishes, so a boundary that survived would be caught.
                let mut control = session_store_serving_with(PAGE, session_cache);
                assert!(
                    control.prefix_store(
                        &ids,
                        BOUNDARY,
                        BOUNDARY,
                        false,
                        5,
                        0,
                        &[],
                        None,
                        0,
                        crate::prefix_cache::StateArm::Dense,
                        &[],
                        false,
                    ),
                    "the control store publishes the same span"
                );
                answers.lock().unwrap().push((rank, read_reply(client)));
            });
        }
    });
    let answers = answers.lock().unwrap();
    assert_eq!(answers.len(), 4, "every rank answered");
    for (rank, reply) in answers.iter() {
        assert!(
            !reply.is_empty(),
            "{path} rank {rank} must answer the request it did not refuse"
        );
    }
}

/// One scripted client conversation for the fake serving world.
pub(crate) struct FakeSession {
    pub(crate) conversation: Vec<u32>,
    pub(crate) cursor: u32,
    /// Last prompt page boundary the resident entry covered.
    pub(crate) span: usize,
    /// Previous prompt's length, for the boundary assertion.
    pub(crate) previous_prompt: usize,
    /// Fresh snapshot row per turn, as the ring would allocate.
    pub(crate) next_slot: i64,
}

impl FakeSession {
    pub(crate) fn new(base: u32, first_prompt: usize, next_slot: i64) -> Self {
        Self {
            conversation: (0..first_prompt as u32).map(|i| base + i).collect(),
            cursor: base + first_prompt as u32,
            span: 0,
            previous_prompt: 0,
            next_slot,
        }
    }
}

/// Play one turn on the fake world: admit, restore or prefill, then either
/// extend the resident entry through this turn's page boundary or store a
/// first one. This is the production growth path (`admitted_lookup`,
/// `session_store_tokens`, `extend_prefix_in_place`,
/// `insert_prefix_releasing`) with a page pool standing in for the device.
///
/// Returns `(cached_tokens, prompt_tokens)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fake_session_turn(
    page: usize,
    pool: &PagePool,
    boot: &PrefixBoot,
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    hook: &mut ServingPrefixHook,
    seq: &mut u64,
    released: &mut Vec<CachedPrefix>,
    session: &mut FakeSession,
    answer_len: usize,
    new_len: usize,
) -> (usize, usize) {
    let prompt = session.conversation.clone();
    let answer: Vec<u32> = (0..answer_len as u32).map(|i| session.cursor + i).collect();
    session.cursor += answer_len as u32;
    let hit = admitted_lookup(boot, cached, &prompt, test_render(), 0, page);
    let (span, index) = match hit.index {
        Some(index) => (cached[index].key.span(), Some(index)),
        None => (0, None),
    };
    if session.span > 0 {
        assert_eq!(
            span, session.span,
            "turn restores exactly the previous prompt boundary"
        );
        let previous_boundary = synthetic_span(session.previous_prompt, page);
        assert!(
            span >= previous_boundary,
            "cached span {span} does not reach the previous prompt boundary \
                 {previous_boundary}"
        );
    }
    let total_pages = (prompt.len() + answer.len()).div_ceil(page);
    let boundary = synthetic_span(prompt.len(), page);
    let tokens =
        session_store_tokens(&prompt, boundary, boundary, page).expect("a prompt page boundary");
    let key = identity_for(boot, &tokens);
    if let Some(index) = index {
        let old_pages = cached[index].stored_pages;
        let suffix_pages = total_pages.saturating_sub(old_pages);
        let mut lease = pool.lease(suffix_pages).expect("the suffix pages");
        let lane_pages: Vec<i32> = cached[index]
            .pages
            .iter()
            .copied()
            .chain(lease.pages().iter().map(|id| *id as i32))
            .collect();
        let slot = cached[index].slot;
        let snapshot_slot = session.next_slot;
        session.next_slot += 1;
        let outcome = extend_prefix_in_place(
            cached,
            page,
            slot,
            snapshot_slot,
            boundary,
            key,
            &lane_pages,
            Some(&mut lease),
            0..0,
            None,
            crate::prefix_cache::StateArm::Dense,
            seq,
            released,
        );
        assert!(outcome.extended, "turn extension: {outcome:?}");
    } else {
        let mut lease = pool.lease(total_pages).expect("the turn's pages");
        let mut page_ids: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
        page_ids.truncate(boundary / page);
        let snapshot_slot = session.next_slot;
        session.next_slot += 1;
        assert_eq!(
            insert_prefix_releasing(
                cached,
                page,
                None,
                key,
                snapshot_slot,
                0,
                page_ids,
                Some(&mut lease),
                total_pages,
                crate::prefix_cache::StateArm::Dense,
                seq,
                hook,
                released,
            ),
            StoreOutcome::Stored,
            "the first turn stores one entry"
        );
    }
    session.previous_prompt = prompt.len();
    session.span = boundary;
    session.conversation.extend(answer);
    session
        .conversation
        .extend((0..new_len as u32).map(|i| session.cursor + i));
    session.cursor += new_len as u32;
    (span, prompt.len())
}

/// One scripted conversation on the real batched-wave seam.
pub(crate) struct WaveSession {
    pub(crate) conversation: Vec<u32>,
    pub(crate) previous_prompt: usize,
    /// Last prompt page boundary the resident entry advertised.
    pub(crate) span: usize,
}

/// A pooled session-cache boot with a real page pool and a live ring of
/// `rows` rows: the fixture `prefix_admit` needs to restore a resident
/// entry and reserve (or not reserve) a destination row.
pub(crate) fn pooled_hit_serving(page: usize, rows: i64) -> Serving {
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = page;
    serving.prefix_cache = true;
    serving.session_cache = true;
    serving.prefix_boot = Some(test_boot(0x11, page as u32));
    serving.max_batch = 4;
    serving.slot_lo = 1;
    serving.slot_hi = rows;
    serving.next_slot = 1;
    serving.snapshot_row_lo = 1;
    serving.kv_pool = Some(PagePool::new(256));
    serving.backed = Some(BackedPages {
        pages: 256,
        page_bytes: 1024,
    });
    serving
}

/// A pooled hit fixture on a continuation-mode boot: entries keyed under
/// `#continuation` and restores that demand a row the speculative arm
/// staged (`PrefixBoot::mode`, `prefix_eligible`, docs/442 §4.3).
pub(crate) fn continuation_hit_serving(page: usize, rows: i64) -> Serving {
    let mut serving = pooled_hit_serving(page, rows);
    serving.mtp = true;
    let mut boot = test_boot(0x11, page as u32);
    boot.namespace = crate::serve::cache::cache_namespace(&boot.namespace, ContinuationMode::Mtp);
    boot.mode = ContinuationMode::Mtp;
    serving.prefix_boot = Some(boot);
    serving
}

/// Store one resident pooled entry `span` tokens long at `slot`, with the
/// first `span / page` ids of a fresh lease as its prefix pages, staged by
/// `arm` (the arm whose prefill wrote the row).
pub(crate) fn store_pooled_entry(
    serving: &mut Serving,
    tokens: Vec<u32>,
    slot: i64,
    span: usize,
    lease_pages: usize,
    arm: StateArm,
) -> ember_core::PageLease {
    let page = serving.page_tokens;
    let render = prefix_render(false, &serving.render);
    let key = serving
        .prefix_boot
        .as_ref()
        .expect("prefix boot")
        .key(tokens, render);
    let mut lease = serving
        .kv_pool
        .as_ref()
        .expect("pool")
        .lease(lease_pages)
        .expect("lease pages");
    let page_ids: Vec<i32> = lease
        .pages()
        .iter()
        .take(span / page)
        .map(|id| *id as i32)
        .collect();
    let mut released = Vec::new();
    assert_eq!(
        insert_prefix_releasing(
            &mut serving.cached,
            page,
            None,
            key,
            slot,
            0,
            page_ids,
            Some(&mut lease),
            lease_pages,
            arm,
            &mut serving.prefix_seq,
            &mut serving.prefix_hook,
            &mut released,
        ),
        StoreOutcome::Stored,
        "the fixture entry stores"
    );
    assert!(released.is_empty());
    lease
}

pub(crate) fn boot_render() -> ember_core::RenderOptions {
    ember_core::RenderOptions::default()
}
