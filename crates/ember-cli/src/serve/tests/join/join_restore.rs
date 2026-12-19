//! A join's restore on the serving path: the admission boundary
//! cost, demotion and restaging, and the checkpoint plan.
use super::*;

/// Per-join boundary cost with pre-admission off (the synchronous path) and
/// on (the off-boundary proposal committed by the board).
///
/// ```text
/// cargo test --release -p ember-cli --bin ember -- \
///   --ignored --nocapture pre_admit_join_boundary_costs
/// ```
///
/// The same binary and request body are measured both ways; `off` is the
/// pre-change boundary path, `on` is the proposal commit. The pre-admit
/// column is the work moved off the boundary.
#[test]
#[ignore = "measurement probe: prints per-join boundary cost, not a test gate"]
fn pre_admit_join_boundary_costs() {
    use std::time::Instant;

    const PAGE: usize = 16;
    const TOKENS: usize = 168_000;
    const RUNS: usize = 3;
    let (body, ids) = large_join_prompt(TOKENS);
    assert!(
        ids.len() >= 160_000,
        "the probe prompt is 168k tokens: {}",
        ids.len()
    );
    let mut before = Vec::with_capacity(RUNS);
    let mut after = Vec::with_capacity(RUNS);
    let mut preadmit = Vec::with_capacity(RUNS);

    for _ in 0..RUNS {
        // Before: the boundary parses, renders, matches, chains, validates,
        // leases and stages the lane.
        let mut serving = join_restore_serving(PAGE);
        serving.max_batch = 3;
        serving.max_tokens = 200_000;
        serving.kv_pool = Some(ember_core::PagePool::new(1 << 16));
        serving.join_preadmit = false;
        let admission = crate::continuous::WorldAdmission::with_timeout(1, Duration::from_secs(5));
        admission
            .announce_initial(1, 1, &[false])
            .expect("the initial wave");
        admission.enter_wave(0, 1).expect("rank enters");
        admission.set_live(0, 1);
        assert!(admission.announce_join(2, 1, &[false]));
        let started = Instant::now();
        let (lane, _client) = join_boundary(&mut serving, &admission, 0, &body);
        before.push(started.elapsed());
        assert_eq!(lane.ids.len(), ids.len());

        // After: the boundary commits a lane whose admission work and
        // first rung were prepared before it.
        let mut serving = join_restore_serving(PAGE);
        serving.max_batch = 3;
        serving.max_tokens = 200_000;
        serving.kv_pool = Some(ember_core::PagePool::new(1 << 16));
        serving.join_preadmit = true;
        let prep_started = Instant::now();
        let slot = pre_admit_join(&mut serving, &body);
        preadmit.push(prep_started.elapsed());
        let admission = crate::continuous::WorldAdmission::with_timeout(1, Duration::from_secs(5));
        admission
            .announce_initial(1, 1, &[false])
            .expect("the initial wave");
        admission.enter_wave(0, 1).expect("rank enters");
        admission.set_live(0, 1);
        assert!(admission.announce_join(2, 1, &[false]));
        let mut held = std::collections::VecDeque::new();
        let mut lives = Vec::new();
        let mut joining = Vec::new();
        let mut deferred = DeferredWave::default();
        let ctx = WaveAdmissionContext {
            admission: &admission,
            rank: 0,
            wave: 2,
        };
        let mut step = 0u64;
        let mut admitted_here = 0usize;
        let mut oldest_admitted = None;
        let mut first_error = None;
        let started = Instant::now();
        serving
            .continuous_boundary(
                &mut held,
                &mut lives,
                &mut joining,
                &mut deferred,
                &ctx,
                &mut step,
                &mut admitted_here,
                &mut oldest_admitted,
                &mut first_error,
            )
            .expect("the prepared commit");
        after.push(started.elapsed());
        assert_eq!(admitted_here, 1);
        let lane = lives
            .first()
            .or_else(|| joining.first())
            .expect("the prepared lane");
        assert_eq!(lane.slot, slot);
        assert!(first_error.is_none());
    }
    let median = |values: &mut Vec<Duration>| {
        values.sort();
        values[values.len() / 2]
    };
    println!(
        "[ preadmit-cost ] tokens {} ({} chars): boundary before {:?}, after {:?} \
             ({} runs each); pre-admit off-boundary {:?}",
        ids.len(),
        body.len(),
        median(&mut before),
        median(&mut after),
        RUNS,
        median(&mut preadmit)
    );
    assert!(
        after
            .iter()
            .all(|value| *value < *before.iter().max().expect("runs")),
        "the prepared commit must be cheaper than the slowest synchronous boundary"
    );
}

/// Four ranks admit the same join against a session cache that holds its
/// prefix: every rank reports `prefix_len` = the cached span, and the plan
/// orders the rung that starts at that span, so only the suffix is
/// prefilled. The plan and the executed turn are identical on all ranks.
///
/// This is the acceptance case of slice 2 (`#456`): the hit fast lane is
/// reachable from a real continuous join, not only from the pure planner.
#[test]
fn four_ranks_admit_a_join_with_its_cached_prefix_and_plan_the_suffix() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    const RANKS: usize = 4;
    const GENERATION: u64 = 9;
    const PAGE: usize = 16;
    let (body, ids) = join_prompt(PAGE);
    let span = ids.len().saturating_sub(1) / PAGE * PAGE;
    assert!(span > 0 && span < ids.len(), "a hit needs a suffix");
    let admission = std::sync::Arc::new(crate::continuous::WorldAdmission::with_timeout(
        RANKS,
        Duration::from_secs(10),
    ));
    admission
        .announce_initial(1, 1, &[false; RANKS])
        .expect("initial wave announced");
    let plan_world = crate::rank_group::RankWorld::with_gate_timeout(
        (0..RANKS as i32).collect(),
        Duration::from_secs(5),
    )
    .expect("a four-rank test world");
    let ready = std::sync::Arc::new(std::sync::Barrier::new(RANKS + 1));
    let restored = std::sync::Arc::new(AtomicUsize::new(0));
    let results: Vec<(usize, i64, crate::launch_plan::StepPlan, Vec<i64>, Vec<i64>)> =
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..RANKS)
                .map(|rank| {
                    let admission = std::sync::Arc::clone(&admission);
                    let plan_world = std::sync::Arc::clone(&plan_world);
                    let ready = std::sync::Arc::clone(&ready);
                    let restored = std::sync::Arc::clone(&restored);
                    let body = body.clone();
                    let ids = ids.clone();
                    scope.spawn(move || {
                        let mut serving = join_restore_serving(PAGE);
                        serving.world = true;
                        serving.rank = rank;
                        serving.test_world = Some(plan_world);
                        serving.generation = GENERATION;
                        assert_eq!(
                            store_join_prefix(&mut serving, &ids),
                            span,
                            "rank {rank} stores the same span"
                        );
                        admission.enter_wave(rank, 1).expect("rank enters");
                        admission.set_live(rank, 1);
                        // Every rank is running and live; the front
                        // announces the join between the two barriers, so
                        // no boundary can run before the cohort exists.
                        ready.wait();
                        ready.wait();
                        let (mut lane, _client) =
                            join_boundary(&mut serving, &admission, rank, &body);
                        assert_eq!(
                            lane.resume.prefix_len, span,
                            "rank {rank} reports the cached prefix at admission"
                        );
                        assert_eq!(
                            serving.metrics.session_admission_hits, 1,
                            "rank {rank}'s admission is the session hit"
                        );
                        assert_eq!(
                            serving
                                .metrics
                                .session_admission_hits
                                .saturating_sub(serving.metrics.session_world_misses),
                            1,
                            "rank {rank}: the restored lane is one true hit"
                        );
                        restored.fetch_add(lane.resume.prefix_len, Ordering::SeqCst);
                        // The rung the real staging produces for this
                        // prefix: the suffix begins at the restored span.
                        lane.prefill = Some(Box::new(pending_prefill_ladder(span, span + 512)));
                        let mut joining = vec![lane];
                        // One decoding lane makes this a steady-state
                        // boundary (not the drained fast path), so the
                        // completed hit joins the live set here.
                        let mut decoding = test_live(pair().0);
                        decoding.slot = 1;
                        decoding.streaming = false;
                        let mut lives = vec![decoding];
                        let mut first_error = None;
                        let plan = serving
                            .submit_step_plan(
                                &lives,
                                &joining,
                                1,
                                false,
                                &std::collections::BTreeSet::new(),
                            )
                            .expect("the join-restore plan");
                        let work = plan.work.as_ref().expect("a prefill decision");
                        assert_eq!(
                            plan.prefix(0),
                            Some(span),
                            "rank {rank}: the plan names the cached span"
                        );
                        assert_eq!(
                            (work.prefill[0].start, work.prefill[0].end),
                            (span, span + 512),
                            "rank {rank}: the turn starts at the restored span"
                        );
                        assert!(work.restage.is_empty());
                        // This fixture's prompt is far below the 32 k
                        // resident threshold, so the class is `Cold` by the
                        // planner's table (the class order itself is
                        // `launch_plan`'s test over a 164 k prefix). What
                        // this asserts is the hit lane's reachability: the
                        // ladder starts at the restored span, not at zero.
                        assert_eq!(
                            work.classes.get(&0).copied(),
                            Some(crate::launch_plan::LaneClass::Cold),
                            "rank {rank}: a short resident prefix is cold"
                        );
                        serving
                            .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut first_error)
                            .expect("the hit's suffix turn launches");
                        assert!(first_error.is_none(), "rank {rank}: {first_error:#?}");
                        assert_eq!(serving.prefill_turns, vec![0]);
                        assert!(joining.is_empty(), "rank {rank}: the hit ladder finished");
                        let mut live: Vec<i64> = lives.iter().map(|lane| lane.slot).collect();
                        live.sort_unstable();
                        (
                            rank,
                            plan.prefix(0).expect("the plan's prefix") as i64,
                            (*plan).clone(),
                            serving.prefill_turns.clone(),
                            live,
                        )
                    })
                })
                .collect();
            ready.wait();
            assert!(
                admission.announce_join(2, 1, &[false; RANKS]),
                "a one-lane join is announced"
            );
            ready.wait();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("a rank thread"))
                .collect()
        });
    assert_eq!(
        restored.load(Ordering::SeqCst),
        RANKS * span,
        "every rank restored the cached prefix"
    );
    assert_eq!(results.len(), RANKS);
    for (rank, prefix, plan, turns, live) in &results {
        assert_eq!(*prefix, span as i64, "rank {rank}: prefix");
        assert_eq!(*turns, vec![0], "rank {rank}: one suffix turn");
        assert_eq!(
            *live,
            vec![0, 1],
            "rank {rank}: the hit joins the decoding lane"
        );
        assert_eq!(*plan, results[0].2, "rank {rank}: the same plan");
        assert_eq!(*turns, results[0].3, "rank {rank}: the same turns");
        assert_eq!(*live, results[0].4, "rank {rank}: the same live set");
    }
    assert_eq!(plan_world.abort_reason(), None);
}

/// The control for the acceptance: with no resident entry the same join is
/// a miss on every rank, reports `prefix_len = 0` and plans the full
/// ladder from token zero. The hit above is the cache's decision, not an
/// artefact of the fixture.
#[test]
fn four_ranks_admit_a_miss_join_from_token_zero() {
    const RANKS: usize = 4;
    const GENERATION: u64 = 9;
    const PAGE: usize = 16;
    let (body, _ids) = join_prompt(PAGE);
    let admission = std::sync::Arc::new(crate::continuous::WorldAdmission::with_timeout(
        RANKS,
        Duration::from_secs(10),
    ));
    admission
        .announce_initial(1, 1, &[false; RANKS])
        .expect("initial wave announced");
    let plan_world = crate::rank_group::RankWorld::with_gate_timeout(
        (0..RANKS as i32).collect(),
        Duration::from_secs(5),
    )
    .expect("a four-rank test world");
    let ready = std::sync::Arc::new(std::sync::Barrier::new(RANKS + 1));
    let plans: Vec<crate::launch_plan::StepPlan> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|rank| {
                let admission = std::sync::Arc::clone(&admission);
                let plan_world = std::sync::Arc::clone(&plan_world);
                let ready = std::sync::Arc::clone(&ready);
                let body = body.clone();
                scope.spawn(move || {
                    let mut serving = join_restore_serving(PAGE);
                    serving.world = true;
                    serving.rank = rank;
                    serving.test_world = Some(plan_world);
                    serving.generation = GENERATION;
                    admission.enter_wave(rank, 1).expect("rank enters");
                    admission.set_live(rank, 1);
                    // Every rank is running and live; the front announces
                    // the join between the two barriers.
                    ready.wait();
                    ready.wait();
                    let (mut lane, _client) = join_boundary(&mut serving, &admission, rank, &body);
                    assert_eq!(
                        lane.resume.prefix_len, 0,
                        "rank {rank}: an empty cache admits the miss"
                    );
                    assert_eq!(serving.metrics.session_admission_misses, 1);
                    lane.prefill = Some(Box::new(pending_prefill_ladder(0, 512)));
                    let mut joining = vec![lane];
                    let mut lives = Vec::new();
                    let mut first_error = None;
                    let plan = serving
                        .submit_step_plan(
                            &lives,
                            &joining,
                            1,
                            false,
                            &std::collections::BTreeSet::new(),
                        )
                        .expect("the miss plan");
                    let work = plan.work.as_ref().expect("a prefill decision");
                    assert_eq!(plan.prefix(0), Some(0));
                    assert_eq!((work.prefill[0].start, work.prefill[0].end), (0, 512));
                    assert!(work.restage.is_empty());
                    serving
                        .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut first_error)
                        .expect("the miss ladder's turn launches");
                    assert_eq!(serving.prefill_turns, vec![0]);
                    (*plan).clone()
                })
            })
            .collect();
        ready.wait();
        assert!(
            admission.announce_join(2, 1, &[false; RANKS]),
            "a one-lane join is announced"
        );
        ready.wait();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread"))
            .collect()
    });
    assert_eq!(plans.len(), RANKS);
    for rank in 1..RANKS {
        assert_eq!(plans[rank], plans[0], "rank {rank}: the same miss plan");
    }
    assert_eq!(plan_world.abort_reason(), None);
    assert!(
        plans[0]
            .work
            .as_ref()
            .is_some_and(|work| work.restage.is_empty()),
        "nothing needed a re-stage"
    );
}

/// One rank's cache lacks the prefix the others reserved. The plan demotes
/// the lane to token zero and names it for a re-stage, launching nothing on
/// any rank (`plan_admission`'s world miss). Every rank then returns its
/// hit — the pin, the row and the composed window — takes the fresh miss
/// admission, and re-stages the ladder from zero. The next plan prices the
/// miss ladder's first rung, and every rank runs it: the two-boundary
/// handshake.
#[test]
fn a_join_one_rank_cannot_restore_is_demoted_and_restaged_on_every_rank() {
    const RANKS: usize = 4;
    const GENERATION: u64 = 9;
    const PAGE: usize = 16;
    let (body, ids) = join_prompt(PAGE);
    let span = ids.len().saturating_sub(1) / PAGE * PAGE;
    assert!(span > 0 && span < ids.len());
    let admission = std::sync::Arc::new(crate::continuous::WorldAdmission::with_timeout(
        RANKS,
        Duration::from_secs(10),
    ));
    admission
        .announce_initial(1, 1, &[false; RANKS])
        .expect("initial wave announced");
    let plan_world = crate::rank_group::RankWorld::with_gate_timeout(
        (0..RANKS as i32).collect(),
        Duration::from_secs(5),
    )
    .expect("a four-rank test world");
    let ready = std::sync::Arc::new(std::sync::Barrier::new(RANKS + 1));
    // The rank whose cache misses the span: the last one.
    const MISSED: usize = RANKS - 1;
    let results: Vec<(usize, PrefillOutcome)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|rank| {
                let admission = std::sync::Arc::clone(&admission);
                let plan_world = std::sync::Arc::clone(&plan_world);
                let ready = std::sync::Arc::clone(&ready);
                let body = body.clone();
                let ids = ids.clone();
                scope.spawn(move || {
                    let mut serving = join_restore_serving(PAGE);
                    serving.world = true;
                    serving.rank = rank;
                    serving.test_world = Some(plan_world);
                    serving.generation = GENERATION;
                    if rank != MISSED {
                        assert_eq!(store_join_prefix(&mut serving, &ids), span);
                    }
                    admission.enter_wave(rank, 1).expect("rank enters");
                    admission.set_live(rank, 1);
                    // Every rank is running and live; the front announces
                    // the join between the two barriers.
                    ready.wait();
                    ready.wait();
                    let (mut lane, _client) = join_boundary(&mut serving, &admission, rank, &body);
                    assert_eq!(
                        lane.resume.prefix_len,
                        if rank == MISSED { 0 } else { span },
                        "rank {rank}: its own cache decides the reservation"
                    );
                    let start = lane.resume.prefix_len;
                    lane.prefill = Some(Box::new(pending_prefill_ladder(start, start + 512)));
                    let mut joining = vec![lane];
                    let mut lives = Vec::new();
                    let mut first_error = None;
                    // The stager had not run a rung yet: `launched` is 0.
                    let plan = serving
                        .submit_step_plan(
                            &lives,
                            &joining,
                            1,
                            false,
                            &std::collections::BTreeSet::new(),
                        )
                        .expect("the disagreeing plan");
                    assert_eq!(
                        plan.admission
                            .restore(crate::launch_plan::LaneKey::new(GENERATION, 0)),
                        Some(None),
                        "rank {rank}: one cache rank missed, so the world runs the miss"
                    );
                    assert_eq!(
                        plan.prefix(0),
                        Some(0),
                        "rank {rank}: the plan names the re-staged span"
                    );
                    let work = plan.work.as_ref().expect("a work decision");
                    assert!(work.prefill.is_empty(), "rank {rank}: no divergent rung");
                    assert_eq!(work.restage, vec![0], "rank {rank}: the lane re-stages");
                    assert!(work.ready.is_empty(), "rank {rank}: not adopted");
                    // The handshake's second half: demote, re-admit and
                    // re-stage before any rung launches.
                    serving
                        .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut first_error)
                        .expect("the demotion re-stages");
                    assert!(first_error.is_none(), "rank {rank}: {first_error:#?}");
                    assert!(
                        serving.prefill_turns.is_empty(),
                        "rank {rank}: the demotion boundary launches nothing"
                    );
                    assert_eq!(lives.len(), 1, "rank {rank}: the lane waits for its plan");
                    let lane = lives.pop().expect("the re-staged lane");
                    assert_eq!(
                        lane.resume.prefix_len, 0,
                        "rank {rank}: the hit is demoted to the miss"
                    );
                    assert_eq!(lane.cache_boundary, 0, "rank {rank}: no restored boundary");
                    assert_eq!(lane.resume.prefix_slot, 0, "rank {rank}: no source entry");
                    assert!(
                        serving.cached.iter().all(|entry| !entry.in_use),
                        "rank {rank}: the source pin is returned"
                    );
                    assert_eq!(
                        serving.metrics.session_world_misses, 1,
                        "rank {rank}: the silent cliff is counted once"
                    );
                    assert_eq!(
                        serving
                            .metrics
                            .session_admission_hits
                            .saturating_sub(serving.metrics.session_world_misses),
                        0,
                        "rank {rank}: a demoted hit is not a restored lane; \
                             hits - world_misses is the true-hit count"
                    );
                    // The next boundary: the miss ladder's first rung is
                    // priced from zero and every rank runs it.
                    let mut lane = lane;
                    lane.prefill = Some(Box::new(pending_prefill_ladder(0, 512)));
                    let mut joining = vec![lane];
                    let second = serving
                        .submit_step_plan(
                            &lives,
                            &joining,
                            2,
                            false,
                            &std::collections::BTreeSet::new(),
                        )
                        .expect("the miss plan");
                    let work = second.work.as_ref().expect("a prefill decision");
                    assert_eq!(second.prefix(0), Some(0));
                    assert_eq!(
                        (work.prefill[0].start, work.prefill[0].end),
                        (0, 512),
                        "rank {rank}: the miss ladder starts at token zero"
                    );
                    assert!(work.restage.is_empty(), "rank {rank}: one re-stage only");
                    serving
                        .prefill_joiner_turns(&mut joining, &mut lives, &second, &mut first_error)
                        .expect("the miss turn launches");
                    assert_eq!(serving.prefill_turns, vec![0]);
                    (
                        rank,
                        PrefillOutcome {
                            prefix: second.prefix(0).expect("the plan prefix"),
                            plan: (*second).clone(),
                        },
                    )
                })
            })
            .collect();
        ready.wait();
        assert!(
            admission.announce_join(2, 1, &[false; RANKS]),
            "a one-lane join is announced"
        );
        ready.wait();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread"))
            .collect()
    });
    assert_eq!(results.len(), RANKS);
    for (rank, outcome) in &results {
        assert_eq!(outcome.prefix, 0, "rank {rank}: the miss");
        assert_eq!(
            outcome.plan, results[0].1.plan,
            "rank {rank}: the same plan"
        );
    }
    assert_eq!(plan_world.abort_reason(), None);
}

/// A re-stage deferred by the in-flight dense step is not a boundary's
/// demotion: the counter moves when the demotion actually runs, exactly
/// once for the join. Counting the plan at both boundaries was the #475
/// review's double count, and a lane retired `Lost` never runs a prefill.
#[test]
fn a_deferred_restage_counts_one_world_miss() {
    use crate::continuous::WorldAdmission;
    use std::sync::atomic::AtomicUsize;

    const PAGE: usize = 16;
    let (body, ids) = join_prompt(PAGE);
    let span = ids.len().saturating_sub(1) / PAGE * PAGE;
    assert!(span > 0 && span < ids.len(), "a hit needs a suffix");
    let mut serving = join_restore_serving(PAGE);
    serving.world = true;
    serving.rank = 0;
    serving.generation = 9;
    assert_eq!(store_join_prefix(&mut serving, &ids), span);
    let admission = WorldAdmission::with_timeout(1, Duration::from_secs(5));
    admission
        .announce_initial(1, 0, &[])
        .expect("the initial wave");
    admission.enter_wave(0, 1).expect("rank enters");
    admission.set_live(0, 1);
    assert!(
        admission.announce_join(2, 1, &[false]),
        "the front announces the join"
    );
    let (mut lane, _client) = join_boundary(&mut serving, &admission, 0, &body);
    assert_eq!(lane.resume.prefix_len, span, "the join reserved the hit");
    lane.prefill = Some(Box::new(pending_prefill_ladder(span, span + 512)));
    let mut joining = vec![lane];
    let mut live = test_live(pair().0);
    live.slot = 1;
    let mut lives = vec![live];
    let plan = work_plan_restaging(Vec::new(), Vec::new(), false, vec![0]);

    let destroys = Arc::new(AtomicUsize::new(0));
    let waits = Arc::new(AtomicUsize::new(0));
    serving.dense_inflight = Some(tag_probe_inflight(
        vec![0],
        vec![1],
        vec![0],
        vec![0],
        Arc::clone(&destroys),
        Arc::clone(&waits),
    ));
    let mut first_error = None;
    serving
        .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut first_error)
        .expect("the deferred restage waits one step");
    assert_eq!(
        serving.metrics.session_world_misses, 0,
        "a deferred restage demoted nothing and counts nothing"
    );
    assert_eq!(joining.len(), 1, "the join still waits");
    assert_eq!(joining[0].resume.prefix_len, span, "the hit is intact");
    assert!(serving.admission_join_active);
    assert!(serving.dense_inflight.is_some());

    serving.dense_inflight = None;
    serving
        .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut first_error)
        .expect("the next boundary re-stages");
    assert!(first_error.is_none(), "{first_error:#?}");
    assert_eq!(
        serving.metrics.session_world_misses, 1,
        "one join, one world miss"
    );
    assert_eq!(
        serving
            .metrics
            .session_admission_hits
            .saturating_sub(serving.metrics.session_world_misses),
        0,
        "the demoted join is not a restored lane"
    );
    assert!(
        joining.is_empty(),
        "the re-staged lane waits in the live set"
    );
    assert_eq!(lives.len(), 2, "the decoding lane and the re-staged join");
    let restaged = lives
        .iter()
        .find(|lane| lane.slot == 0)
        .expect("the re-staged join");
    assert_eq!(
        restaged.resume.prefix_len, 0,
        "the hit was demoted to the miss"
    );
}

/// A joining lane whose restore one rank read back as refused is retired on
/// every rank at the same plan, before any turn it would have launched: the
/// join is not a second retirement path. The four ranks receive one plan and
/// none of them advances the ladder.
#[test]
fn a_joining_lane_whose_restore_was_refused_is_retired_on_every_rank() {
    const RANKS: usize = 4;
    const GENERATION: u64 = 9;
    const REFUSING: usize = 2;
    let world = crate::rank_group::RankWorld::with_gate_timeout(
        (0..RANKS as i32).collect(),
        Duration::from_secs(5),
    )
    .expect("a four-rank test world");
    let results: Vec<(usize, crate::launch_plan::StepPlan, bool)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|rank| {
                let world = std::sync::Arc::clone(&world);
                scope.spawn(move || {
                    let mut serving = replay_serving(false, &[], false);
                    serving.world = true;
                    serving.rank = rank;
                    serving.test_world = Some(world);
                    serving.generation = GENERATION;
                    let mut lane = test_live(pair().0);
                    lane.slot = 0;
                    lane.resume.prefix_len = 4_000;
                    lane.prefill = Some(Box::new(pending_prefill_ladder(4_000, 4_512)));
                    if rank == REFUSING {
                        assert!(lane.sink.hold(LaneFact::RestoreRefused));
                    }
                    let joining = vec![lane];
                    let plan = serving
                        .submit_step_plan(
                            &[],
                            &joining,
                            1,
                            false,
                            &std::collections::BTreeSet::new(),
                        )
                        .expect("the refusal plan");
                    assert_eq!(
                        plan.retire.get(&0),
                        Some(&crate::launch_plan::RetireReason::RestoreRefused),
                        "rank {rank}: the world retires the refused join"
                    );
                    assert!(!plan.launches_lane(0), "rank {rank}: no suffix launch");
                    assert!(
                        plan.work.is_none(),
                        "rank {rank}: no turn is priced for a retired lane"
                    );
                    let mut joining = joining;
                    let mut first_error = None;
                    serving.retire_planned_lanes(&mut joining, &mut first_error, &plan);
                    assert!(joining.is_empty(), "rank {rank}: the retired lane left");
                    assert!(first_error.is_some(), "rank {rank}: the lane is answered");
                    (rank, (*plan).clone(), true)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread"))
            .collect()
    });
    assert_eq!(results.len(), RANKS);
    for (rank, plan, retired) in &results {
        assert!(*retired, "rank {rank} retires");
        assert_eq!(*plan, results[0].1, "rank {rank}: the same retirement");
    }
    assert_eq!(world.abort_reason(), None);
}

/// A refused snapshot checkpoint on a join whose ladder has already
/// completed is not a step failure. The plan neither prices the lane nor
/// names it `ready`; the serving path keeps it in `joining` and the next
/// plan adopts it. One rank holds `CheckpointRefused`; the peers never had
/// the fact and must reach the same decision from the plan alone.
///
/// The boundary order is the production one: `apply_planned_refusals`
/// clears the hold on every rank *before* `prefill_joiner_turns`. A
/// serving path that read `ready` as the only readiness signal failed the
/// boundary on the cleared lane on every rank ("finished its prefill on
/// this rank but the world has not agreed it is ready"), which aborts the
/// wave and then the world. docs/405 §1.6: a refused snapshot costs that
/// turn's checkpoint, not its answer.
#[test]
fn a_refused_checkpoint_on_a_completed_join_waits_for_the_next_plan() {
    const RANKS: usize = 4;
    const GENERATION: u64 = 9;
    const SLOT: i64 = 0;
    const DECODING: i64 = 1;
    const REFUSING: usize = 2;
    let world = crate::rank_group::RankWorld::with_gate_timeout(
        (0..RANKS as i32).collect(),
        Duration::from_secs(5),
    )
    .expect("a four-rank test world");
    let results: Vec<(
        usize,
        crate::launch_plan::StepPlan,
        crate::launch_plan::StepPlan,
    )> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|rank| {
                let world = std::sync::Arc::clone(&world);
                scope.spawn(move || {
                    let mut serving = replay_serving(false, &[], false);
                    serving.world = true;
                    serving.rank = rank;
                    serving.test_world = Some(world);
                    serving.generation = GENERATION;
                    let mut lane = test_live(pair().0);
                    lane.slot = SLOT;
                    lane.streaming = false;
                    lane.resume.prefix_len = 4_000;
                    // The ladder finished on every rank; the join waits
                    // for the world to agree it is ready.
                    lane.prefill = None;
                    if rank == REFUSING {
                        assert!(lane.sink.hold(LaneFact::CheckpointRefused));
                    }
                    let mut joining = vec![lane];
                    let mut decoding = test_live(pair().0);
                    decoding.slot = DECODING;
                    decoding.streaming = false;
                    let mut lives = vec![decoding];
                    let pool = std::collections::BTreeSet::new();
                    let mut first_error = None;
                    let first = serving
                        .submit_step_plan(&lives, &joining, 1, true, &pool)
                        .expect("the refusal plan");
                    let work = first.work.as_ref().expect("a prefill decision");
                    assert!(work.ready.is_empty(), "rank {rank}: not world-ready");
                    assert!(work.prefill.is_empty(), "rank {rank}: no turn is priced");
                    assert!(work.restage.is_empty(), "rank {rank}: no demotion");
                    assert!(!first.retires(SLOT), "rank {rank}: the join survives");
                    assert!(
                        first.checkpoints_refused.contains(&SLOT),
                        "rank {rank}: the plan carries the checkpoint refusal"
                    );
                    // The real boundary order: the refusal applies to
                    // every rank before the join turns run.
                    serving.apply_planned_refusals(&first, &mut lives, &mut joining);
                    serving.retire_planned_lanes(&mut lives, &mut first_error, &first);
                    let mut planned = std::mem::take(&mut joining);
                    serving.retire_planned_lanes(&mut planned, &mut first_error, &first);
                    joining = planned;
                    assert!(
                        !joining[0].holds_world_fact(),
                        "rank {rank}: the plan cleared the checkpoint hold"
                    );
                    serving
                        .prefill_joiner_turns(&mut joining, &mut lives, &first, &mut first_error)
                        .expect("a refused checkpoint does not fail the step");
                    assert!(first_error.is_none(), "rank {rank}: {first_error:#?}");
                    assert_eq!(joining.len(), 1, "rank {rank}: the join waits");
                    assert_eq!(joining[0].slot, SLOT);
                    assert!(
                        joining[0].prefill.is_none(),
                        "rank {rank}: the completed ladder is not re-staged"
                    );
                    assert_eq!(lives.len(), 1, "rank {rank}: only the decode lane is live");
                    assert!(serving.prefill_turns.is_empty(), "rank {rank}: no launch");
                    // The next plan sees no fact anywhere and adopts it.
                    let second = serving
                        .submit_step_plan(&lives, &joining, 2, false, &pool)
                        .expect("the adopting plan");
                    let work = second.work.as_ref().expect("a prefill decision");
                    assert_eq!(work.ready, vec![SLOT], "rank {rank}: adopted");
                    serving
                        .prefill_joiner_turns(&mut joining, &mut lives, &second, &mut first_error)
                        .expect("the next plan adopts the join");
                    assert!(first_error.is_none(), "rank {rank}: {first_error:#?}");
                    assert!(joining.is_empty(), "rank {rank}: the join left waiting");
                    let mut live: Vec<i64> = lives.iter().map(|lane| lane.slot).collect();
                    live.sort_unstable();
                    assert_eq!(live, vec![SLOT, DECODING], "rank {rank}: the live set");
                    (rank, (*first).clone(), (*second).clone())
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread"))
            .collect()
    });
    assert_eq!(results.len(), RANKS);
    for (rank, first, second) in &results {
        assert_eq!(*first, results[0].1, "rank {rank}: the same boundary plan");
        assert_eq!(*second, results[0].2, "rank {rank}: the same adopting plan");
    }
    assert_eq!(world.abort_reason(), None);
}
