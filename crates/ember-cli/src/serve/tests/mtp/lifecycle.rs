//! Prefill progress, admission, joins and SIGINT teardown, moved out of mtp.rs.
use super::*;
/// The progress clock is only useful if serving actually publishes. The
/// prefill seam is the one that matters for a 164k-token wave: `prepare_live`
/// and every ladder rung tick the world, so a peer's boundary wait sees the
/// work instead of a clock. A gone lane is the shortest real path through
/// the seam; the epoch must still move.
#[test]
fn a_prefill_seam_publishes_plan_progress() {
    let world = crate::rank_group::RankWorld::with_gate_timeout(vec![0], Duration::from_secs(1))
        .expect("a one-rank test world");
    let mut serving = replay_serving(false, &[], false);
    serving.world = true;
    serving.rank = 0;
    serving.test_world = Some(Arc::clone(&world));
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.gone = true;
    let before = world.progress_epoch(0);
    serving
        .prepare_live(&mut lane, 1)
        .expect("a gone lane has no prefill ladder");
    assert!(
        world.progress_epoch(0) > before,
        "the prefill seam must publish: {} -> {}",
        before,
        world.progress_epoch(0)
    );
}

/// The single-request path is the other place a wave can wait behind a
/// live rank: `/v1/completions`, `/v1/responses`, `/v1/messages`, media and
/// tower rows run their whole ladder and decode inside `run_contract`, with
/// no batch boundary. It publishes at entry, every launch rung and every
/// decode round; this pins the entry (the scripted replay returns before
/// the production launch loops, so the later ticks are exercised by
/// `a_prefill_seam_publishes_plan_progress` and the dense path tests).
#[test]
fn a_single_request_round_publishes_plan_progress() {
    let world = crate::rank_group::RankWorld::with_gate_timeout(vec![0], Duration::from_secs(1))
        .expect("a one-rank test world");
    let mut serving = replay_serving(false, &[1, 2, 3], false);
    serving.world = true;
    serving.rank = 0;
    serving.test_world = Some(Arc::clone(&world));
    let before = world.progress_epoch(0);
    let mut prof = crate::profile::Profile::default();
    let mut answer = Vec::new();
    serving
        .run_contract(
            "lifecycle-test",
            &[],
            1,
            EosPolicy::default(),
            &[],
            &ember_core::stage::Sampling::default(),
            &[],
            None,
            transfer_resume(0, 0),
            None,
            None,
            None,
            None,
            |tokens, _entries| {
                answer.extend_from_slice(tokens);
                Ok(())
            },
            None,
            0,
            false,
            false,
            TestControls::default(),
            &mut prof,
        )
        .expect("the scripted single-request round runs");
    assert!(!answer.is_empty(), "the scripted round produced tokens");
    assert!(
        world.progress_epoch(0) > before,
        "the single-request path must publish: {} -> {}",
        before,
        world.progress_epoch(0)
    );
}

/// The wave-end decision includes the front's promised join on every rank.
/// A four-rank world: every rank is running with a live lane, so the front
/// classifies an arrival as a join. The ranks' last lanes then finish and
/// the step plan reports `world_idle` (no rank holds a lane), but the
/// promised cohort is still in `pending_joins`. Ending the wave here would
/// leave it no boundary to adopt the join and `leave_wave` would abort the
/// world after the leave grace. The rank must keep the boundary loop; the
/// next boundary adopts the cohort on all four ranks, and only then may
/// every rank leave.
#[test]
fn a_join_announced_as_the_last_lanes_finish_keeps_the_wave_open() {
    use crate::continuous::{LaneKey, Outcome, WorldAdmission};
    use std::collections::BTreeSet;

    let world = Arc::new(WorldAdmission::with_timeout(
        4,
        std::time::Duration::from_secs(5),
    ));
    world.announce_initial(1, 0, &[]).unwrap();
    std::thread::scope(|scope| {
        let mut entered = Vec::new();
        for rank in 0..4 {
            let world = Arc::clone(&world);
            entered.push(scope.spawn(move || world.enter_wave(rank, 1)));
        }
        for handle in entered {
            handle.join().expect("a rank thread").unwrap();
        }
    });
    for rank in 0..4 {
        world.set_live(rank, 1);
    }
    assert!(
        world.announce_join(2, 1, &[false]),
        "the front saw every rank live"
    );

    // Every rank's last lane finishes. Its next boundary publishes zero and
    // the step plan is world-idle, but the join is promised: `finish_wave`
    // withdraws the live count and refuses to leave in one critical
    // section, so no rank may leave.
    for rank in 0..4 {
        world.set_live(rank, 0);
        assert!(wave_is_idle(true, true, true));
        assert!(
            !world.finish_wave(rank),
            "rank {rank} would leave with the front's join still pending"
        );
    }
    // The world-idle half of the same decision: a peer still holding a lane
    // keeps the wave open even with no join pending.
    assert!(
        !wave_is_idle(true, true, false),
        "only the plan's world_idle may end a world wave"
    );
    assert!(!wave_is_idle(false, true, true), "wave mode is unchanged");

    // The next boundary adopts the cohort on all four ranks.
    let key = LaneKey::new(2, 0);
    let local: BTreeSet<LaneKey> = [key].into_iter().collect();
    std::thread::scope(|scope| {
        let mut arrived = Vec::new();
        for rank in 0..4 {
            let (board, held) = (&world, &local);
            arrived.push(scope.spawn(move || board.boundary(rank, 0, 1, held, Default::default())));
        }
        for (rank, handle) in arrived.into_iter().enumerate() {
            let decision = handle
                .join()
                .expect("a rank thread")
                .unwrap_or_else(|error| panic!("rank {rank} boundary: {error}"));
            assert_eq!(decision.admit, vec![key], "rank {rank} admits the join");
        }
    });
    std::thread::scope(|scope| {
        let mut confirmed = Vec::new();
        for rank in 0..4 {
            let world = Arc::clone(&world);
            confirmed
                .push(scope.spawn(move || world.confirm(rank, 0, &[(key, Outcome::Admitted)])));
        }
        for (rank, handle) in confirmed.into_iter().enumerate() {
            let confirmation = handle
                .join()
                .expect("a rank thread")
                .unwrap_or_else(|error| panic!("rank {rank} confirm: {error}"));
            assert_eq!(confirmation.admitted, vec![key]);
        }
    });
    assert_eq!(world.pending_joins(), 0, "the promised cohort settled");

    // The cohort is adopted, the plan remains world-idle, and now the
    // atomic decision may end the wave on every rank.
    assert!(wave_is_idle(true, true, true));
    for rank in 0..4 {
        assert!(
            world.finish_wave(rank),
            "rank {rank} leaves after the cohort settled"
        );
        world
            .leave_wave(rank, 1)
            .unwrap_or_else(|error| panic!("rank {rank} leaves: {error}"));
    }
    assert!(
        world.aborted_reason().is_none(),
        "a promised join the boundary adopted never ends the world: {:?}",
        world.aborted_reason()
    );
}

/// The exact slot selector `handle_batch` runs at a continuous-admission
/// boundary, over real `Live` lanes with MTP sidecars: a finished lane leaves
/// a hole and the next job takes it, while a full wave admits nothing.
#[test]
fn continuous_admission_reuses_an_mtp_lanes_hole_without_renumbering() {
    let mut first = test_live(pair().0);
    first.slot = 0;
    first.mtp = Some(mtp_test_sidecar());
    let mut survivor = test_live(pair().0);
    survivor.slot = 2;
    survivor.mtp = Some(mtp_test_sidecar());
    let lives = [first, survivor];
    assert_eq!(
        free_slot_for_lanes(&lives, 4),
        Some(1),
        "the hole between live physical slots 0 and 2 is taken"
    );
    assert_eq!(
        free_slot_for_lanes(&lives, 3),
        Some(1),
        "the selector sees the same hole in a three-slot wave"
    );
    let mut first = test_live(pair().0);
    first.slot = 0;
    first.mtp = Some(mtp_test_sidecar());
    let mut middle = test_live(pair().0);
    middle.slot = 1;
    middle.mtp = Some(mtp_test_sidecar());
    let mut last = test_live(pair().0);
    last.slot = 2;
    last.mtp = Some(mtp_test_sidecar());
    let filled = [first, middle, last];
    assert_eq!(
        free_slot_for_lanes(&filled, 3),
        None,
        "a full three-slot wave admits no replacement"
    );
    assert_eq!(
        filled.iter().map(|lane| lane.slot).collect::<Vec<_>>(),
        vec![0, 1, 2],
        "selection does not renumber the live lanes"
    );
}

/// A continuous joiner takes the epoch of the physical slot it was
/// admitted into, not of the survivor that happens to sit at that index
/// of `lives`.
///
/// `Generation[slot]` is the per-slot row epoch and the runtime publishes a
/// completion row only for a command whose epoch advances it (docs/28
/// "only admission advances that array"; docs/72 §3.2 "a reused generation
/// … is when the maintenance kernel stops publishing"). A slot that was
/// freed by a retiring lane already holds that lane's last epoch, so a
/// joiner's epoch must come from the freed slot's own counter. The batch
/// caller passes the physical slot; `lives` is not slot-dense, so
/// `lives.get(slot)` may name a *different* live lane and donate its
/// counter. Here slot 0's last admitted generation is 4 and survivor slot
/// 1's counter is 1: the pre-fix admission stages 2, reuses an epoch the
/// device has already passed, and the joiner's sampling prefill publishes
/// nothing (the typed `sampling_no_publication` frame). The fixed admission
/// stages 5.
#[test]
fn a_joiner_takes_the_freed_slots_epoch_not_a_survivors() {
    let (conn, _client) = pair();
    let mut survivor = test_live(conn);
    survivor.slot = 1;
    survivor.state_slot = 2;
    let lives = [survivor];

    let mut serving = replay_serving(false, &[], false);
    serving.max_batch = 4;
    serving.generations.clear();
    // Slot 0 has already admitted four generations; the live survivor in
    // physical slot 1 is the first at index 0 of `lives`.
    serving.generations.insert(0, 4);
    serving.generations.insert(1, 1);
    // The epoch the freed slot's device row already holds. A joiner at 5
    // advances it; the pre-fix donor epoch 2 does not.
    serving.last_admitted_epoch.insert(0, 4);

    let admission = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &lives,
            0,
            &[1, 2, 3],
            4,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Batch {
                lane: 0,
                max_batch: 4,
                page_rebinding_measured: true,
            },
            0,
            true,
        )
        .expect("a slot-0 admission beside a live slot-1 lane");
    assert_eq!(
        admission.resume.generation, 5,
        "the joiner must advance slot 0's epoch, not draw slot 1's"
    );
    assert_eq!(
        serving.generations.get(&0).copied(),
        Some(5),
        "the freed slot's own counter is the one that advances"
    );
    assert_eq!(
        serving.generations.get(&1).copied(),
        Some(1),
        "the surviving lane's counter is untouched"
    );
    assert!(
        admission.resume.generation > 4,
        "a non-advancing epoch is refused by the device and publishes nothing"
    );
    assert_eq!(
        serving.metrics.admission_generation_regressions, 0,
        "the freed slot's own issuer advanced it; nothing to count"
    );
}

/// The default `--admission wave` mode refills a hole too. Its initial
/// admission is slot-dense, but a finished lane is removed from `lives`
/// without renumbering and the next mid-wave arrival takes the lowest free
/// physical slot (`free_slot_for_lanes`), so `lives[slot]` names a
/// survivor. This is the reviewer's wave shape: slots 0 and 2 live, slot 1
/// freed with its device epoch at 4 and slot 2's counter at 1. The pre-fix
/// admission issued slot 2's next epoch (2) for slot 1, so the row could
/// not publish; the fixed admission issues slot 1's own 5.
#[test]
fn a_wave_refill_takes_the_freed_slots_epoch_not_a_survivors() {
    let (conn, _client) = pair();
    let mut first = test_live(conn);
    first.slot = 0;
    first.state_slot = 1;
    let (conn, _client) = pair();
    let mut last = test_live(conn);
    last.slot = 2;
    last.state_slot = 3;
    let lives = [first, last];
    assert_eq!(
        free_slot_for_lanes(&lives, 3),
        Some(1),
        "the default wave's refill targets the hole between slots 0 and 2"
    );

    let mut serving = replay_serving(false, &[], false);
    serving.max_batch = 3;
    serving.generations.clear();
    // Slot 1 admitted four generations before it was freed; slot 0 is
    // fresh and slot 2 is at its first admission. A position lookup reads
    // slot 2's counter and issues 2 for slot 1.
    serving.generations.insert(0, 1);
    serving.generations.insert(1, 4);
    serving.generations.insert(2, 1);
    serving.last_admitted_epoch.insert(1, 4);

    let admission = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &lives,
            1,
            &[1, 2, 3],
            4,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Batch {
                lane: 1,
                max_batch: 3,
                page_rebinding_measured: true,
            },
            0,
            true,
        )
        .expect("a slot-1 wave refill beside live slots 0 and 2");
    assert_eq!(
        admission.resume.generation, 5,
        "the refill must advance slot 1's epoch, not draw slot 2's"
    );
    assert_eq!(
        serving.generations.get(&1).copied(),
        Some(5),
        "the freed slot's own counter is the one that advances"
    );
    assert_eq!(
        serving.generations.get(&2).copied(),
        Some(1),
        "the surviving lane's counter is untouched"
    );
    assert_eq!(
        serving.metrics.admission_generation_regressions, 0,
        "the freed slot's own issuer advanced it; nothing to count"
    );
}

/// The epoch issuer is monotonic per physical slot, and a value that does
/// not advance is counted instead of silently leaving a row unadmitted.
/// The production path cannot produce one after the slot-key fix; this
/// pins the invariant the metric reports so a future admission path that
/// reintroduces a position lookup is named by `/metrics` and the log.
#[test]
fn a_non_advancing_epoch_is_counted_and_named() {
    let mut serving = replay_serving(false, &[], false);
    assert_eq!(serving.admission_epoch(0), 1);
    assert_eq!(serving.admission_epoch(0), 2);
    assert_eq!(serving.admission_epoch(0), 3);
    assert_eq!(
        serving.metrics.admission_generation_regressions, 0,
        "a slot's own issuer always advances"
    );
    // A value below the last epoch handed to this slot is the docs/384
    // condition: the device has already passed it, so the row cannot be
    // admitted and its sampling prefill publishes nothing.
    serving.generations.insert(0, 2);
    assert_eq!(serving.admission_epoch(0), 3);
    assert_eq!(serving.metrics.admission_generation_regressions, 1);
}

/// The same epoch ownership at the real continuous boundary, on two ranks
/// of the membership world. Each rank holds one survivor in physical slot 1
/// and admits the joiner into the freed slot 0; the freed slot's device
/// epoch is already 4 while the survivor's counter is 1. Both ranks must
/// issue 5 and agree. A position lookup drew the survivor's 1 and issued 2
/// on both ranks — an epoch the device had passed, which is exactly the
/// rank-identical silent prefill the GPU swarm reports.
#[test]
fn every_rank_gives_a_joiner_the_freed_slots_epoch() {
    use std::sync::Arc;

    let world = Arc::new(crate::continuous::WorldAdmission::with_timeout(
        2,
        std::time::Duration::from_secs(10),
    ));
    world
        .announce_initial(1, 1, &[false, false])
        .expect("initial wave announced");

    let body = serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 8,
        "stream": true
    }))
    .expect("request body");

    // `enter_wave` and `boundary` are two-phase barriers across the world;
    // the ranks run in threads and the test thread announces the join
    // between the phases.
    let entered = Arc::new(std::sync::Barrier::new(3));
    let announced = Arc::new(std::sync::Barrier::new(3));

    let results: Vec<(i64, i64, u64)> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for rank in 0..2usize {
            let world = Arc::clone(&world);
            let body = body.clone();
            let entered = Arc::clone(&entered);
            let announced = Arc::clone(&announced);
            handles.push(scope.spawn(move || {
                world.enter_wave(rank, 1).expect("rank enters");
                world.set_live(rank, 1);
                entered.wait();
                announced.wait();

                let mut serving = replay_serving(false, &[], false);
                serving.max_batch = 4;
                serving.admission_mode = crate::continuous::AdmissionMode::Continuous;
                serving.generations.clear();
                // The freed slot has already admitted four generations; the
                // survivor now at index 0 of `lives` is in physical slot 1.
                serving.generations.insert(0, 4);
                serving.generations.insert(1, 1);
                serving.last_admitted_epoch.insert(0, 4);

                let (conn, _client) = pair();
                let mut survivor = test_live(conn);
                survivor.slot = 1;
                survivor.state_slot = 2;
                let mut lives = vec![survivor];
                let mut joining = Vec::new();
                let (held_server, _held_client) = pair();
                let mut held = std::collections::VecDeque::from([Job {
                    stream: held_server.stream,
                    request: Some((
                        "POST".to_string(),
                        "/v1/chat/completions".to_string(),
                        body,
                        String::new(),
                    )),
                    enqueued_at: std::time::Instant::now(),
                    wave: Some(WaveTag {
                        id: 2,
                        lane: 0,
                        lanes: 1,
                    }),
                    wave_checked: true,
                    permit: None,
                }]);
                let mut deferred = DeferredWave::default();
                let ctx = WaveAdmissionContext {
                    admission: &world,
                    rank,
                    wave: 2,
                };
                let mut admitted_here = 0usize;
                let mut oldest_admitted = None;
                let mut first_error = None;
                serving
                    .continuous_boundary(
                        &mut held,
                        &mut lives,
                        &mut joining,
                        &mut deferred,
                        &ctx,
                        &mut 0u64,
                        &mut admitted_here,
                        &mut oldest_admitted,
                        &mut first_error,
                    )
                    .expect("one boundary with one joining lane");
                assert!(first_error.is_none(), "rank {rank}: {first_error:#?}");
                assert_eq!(admitted_here, 1, "rank {rank} admits the joiner");
                let lane = lives
                    .iter()
                    .find(|lane| lane.slot == 0)
                    .unwrap_or_else(|| panic!("rank {rank} has no slot-0 joiner"));
                (
                    lane.resume.generation,
                    lane.state_slot,
                    serving.metrics.admission_generation_regressions,
                )
            }));
        }
        entered.wait();
        assert!(
            world.announce_join(2, 1, &[false, false]),
            "a one-lane join is announced while both ranks run"
        );
        announced.wait();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank boundary"))
            .collect()
    });

    assert_eq!(
        results,
        vec![(5, 1, 0), (5, 1, 0)],
        "both ranks issue the freed slot's next epoch and its own state row, \
             with no epoch regression counted"
    );
}

/// FLIPCHECK risk 1: an explicit continuous boot that installs no world
/// front must refuse typed, not print a note and run the pre-continuous
/// path. A `--gpus` boot (one or more devices) installs its front before
/// the check and returns through that branch; an installed same-process
/// world (a rank child) is not refused; an explicit wave boot never is.
#[test]
fn a_continuous_boot_without_a_world_front_is_refused_typed() {
    use crate::continuous::AdmissionMode;

    let reason = continuous_world_refusal(AdmissionMode::Continuous, false)
        .expect("a single-rank continuous boot has no membership protocol");
    assert!(reason.contains("--gpus"), "{reason}");
    assert!(reason.contains("--admission wave"), "{reason}");
    assert!(
        continuous_world_refusal(AdmissionMode::Continuous, true).is_none(),
        "a same-process rank child runs behind the world front its parent installed"
    );
    assert!(
        continuous_world_refusal(AdmissionMode::Wave, false).is_none(),
        "the explicit control arm is not refused"
    );
}

/// FLIPCHECK risk 5, four-rank loop form: a vision row arrives as a join
/// while a continuous wave is live and join work never runs dry — the
/// waiting join cohort is exactly what kept the wave alive before this
/// fix. Four real `Serving` ranks drive the production `handle_batch`
/// boundary loop over a scripted CPU decode step (no device):
///
/// 1. Three live text lanes and `--max-batch 4`. The media join is
///    admitted at the first boundary and parked in `deferred`; a second
///    join cohort is announced and waits in `held` because no free lane
///    exists for it.
/// 2. Every rank publishes the park to the world admission board. From
///    the next boundary the decision offers zero free lanes, so no join is
///    adopted and the running three-lane cohort is finite.
/// 3. The lanes finish; the step plan reports the world drained; every
///    rank drains the parked row at that boundary, then adopts the
///    withheld join.
///
/// The bound is the cohort tail plus at most two boundaries. Without the
/// quiesce the withheld join is adopted as soon as a lane frees a slot, so
/// the wave has no drained boundary and the media row waits for the wave
/// end — the pre-change starvation this test fails on.
#[test]
fn four_ranks_serve_a_parked_vision_row_under_a_never_empty_live_set() {
    use std::sync::mpsc;
    use std::sync::{Arc, Barrier};

    const RANKS: usize = 4;
    const LIVE: usize = 3;
    const BUDGET: u32 = 6;
    const MEDIA_WAVE: u64 = 2;
    const NEXT_WAVE: u64 = 3;

    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect();
    let image = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/quad64.png");
    let media_body = serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": "describe"}],
        "images": [image],
        "max_tokens": 4
    }))
    .expect("vision body");
    let live_body = serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": "live"}],
        "max_tokens": BUDGET
    }))
    .expect("live body");
    let next_body = serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": "next"}],
        "max_tokens": 12
    }))
    .expect("next body");

    let admission = Arc::new(crate::continuous::WorldAdmission::with_timeout(
        RANKS,
        std::time::Duration::from_secs(10),
    ));
    admission
        .announce_initial(1, LIVE, &[false; LIVE])
        .expect("initial wave announced");
    let plan_world = crate::rank_group::RankWorld::with_gate_timeout(
        (0..RANKS as i32).collect(),
        std::time::Duration::from_secs(5),
    )
    .expect("a four-rank test world");
    let ready = Arc::new(Barrier::new(RANKS + 1));

    let results: Vec<(bool, usize, Option<u64>, Vec<usize>, bool)> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for rank in 0..RANKS {
            let admission = Arc::clone(&admission);
            let plan_world = Arc::clone(&plan_world);
            let ready = Arc::clone(&ready);
            let media_body = media_body.clone();
            let live_body = live_body.clone();
            let next_body = next_body.clone();
            let tokens = tokens.clone();
            // The front writes both joins to every rank before the
            // wave starts. They sit in the rank's work channel until a
            // boundary pulls them; the media lane is deferred by
            // admission, and the text lane waits behind the quiesce.
            let (media_server, media_client) = pair();
            let (next_server, next_client) = pair();
            let (work_tx, work) = mpsc::channel::<Job>();
            work_tx
                .send(Job {
                    stream: media_server.stream,
                    request: Some((
                        "POST".to_string(),
                        "/v1/chat/completions".to_string(),
                        media_body.clone(),
                        String::new(),
                    )),
                    enqueued_at: std::time::Instant::now(),
                    wave: Some(WaveTag {
                        id: MEDIA_WAVE,
                        lane: 0,
                        lanes: 1,
                    }),
                    wave_checked: true,
                    permit: None,
                })
                .expect("the media join queues");
            work_tx
                .send(Job {
                    stream: next_server.stream,
                    request: Some((
                        "POST".to_string(),
                        "/v1/chat/completions".to_string(),
                        next_body.clone(),
                        String::new(),
                    )),
                    enqueued_at: std::time::Instant::now(),
                    wave: Some(WaveTag {
                        id: NEXT_WAVE,
                        lane: 0,
                        lanes: 1,
                    }),
                    wave_checked: true,
                    permit: None,
                })
                .expect("the withheld join queues");
            drop(work_tx);
            handles.push(scope.spawn(move || {
                admission.enter_wave(rank, 1).expect("rank enters wave 1");
                admission.set_live(rank, LIVE);
                let mut serving = replay_serving(false, &tokens, false);
                serving.world = true;
                serving.rank = rank;
                serving.test_world = Some(plan_world);
                serving.admission_mode = crate::continuous::AdmissionMode::Continuous;
                serving.max_batch = LIVE + 1;
                serving.begin_wave(1);
                serving.scripted_decode = true;
                let mut clients = Vec::new();
                let initial: Vec<_> = (0..LIVE)
                    .map(|_| {
                        let (server, client) = pair();
                        clients.push(client);
                        BatchRow {
                            stream: server.stream,
                            method: "POST".to_string(),
                            path: "/v1/chat/completions".to_string(),
                            body: live_body.clone(),
                            headers: String::new(),
                            enqueued_at: std::time::Instant::now(),
                        }
                    })
                    .collect();
                ready.wait();
                ready.wait(); // Both joins have been announced before decode.
                let ctx = WaveAdmissionContext {
                    admission: &admission,
                    rank,
                    wave: 1,
                };
                let mut queue = crate::admission::Queue::new();
                let outcome = serving.handle_batch(initial, &work, &mut queue, Some(&ctx));
                assert!(outcome.is_ok(), "rank {rank} wave: {outcome:#?}");
                admission.leave_wave(rank, 1).expect("rank leaves wave 1");
                drop(clients);
                let media_reply = read_reply(media_client);
                let next_reply = read_reply(next_client);
                (
                    status_line(&media_reply).starts_with("HTTP/1.1 200"),
                    serving.scripted.as_ref().expect("scripted").seen_images,
                    serving.deferred_drain_at,
                    serving.join_cohorts.clone(),
                    status_line(&next_reply).starts_with("HTTP/1.1 200"),
                )
            }));
        }
        ready.wait();
        let media = admission.announce_join(MEDIA_WAVE, 1, &[false; RANKS]);
        let next = admission.announce_join(NEXT_WAVE, 1, &[false; RANKS]);
        ready.wait();
        assert!(media, "the media join was announced with live lanes");
        assert!(next, "the second join was queued behind the media row");
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank wave"))
            .collect()
    });

    let first = &results[0];
    assert!(
        first.0,
        "rank 0 did not answer the parked vision row with 200"
    );
    assert_eq!(
        first.1, 1,
        "rank 0 served the row without the image reaching generation"
    );
    let drain_at = first
        .2
        .expect("the parked row must run at a world-drained boundary");
    assert!(
        drain_at >= u64::from(BUDGET),
        "rank 0 drained at boundary {drain_at} before the live cohort could finish"
    );
    assert!(
        drain_at <= u64::from(BUDGET) + 4,
        "rank 0 drained at boundary {drain_at}, past the cohort tail + two-boundary bound"
    );
    assert_eq!(
        first.3.len(),
        1,
        "rank 0 admitted only the withheld text join after the drain; the media row was \
             deferred, never staged: {:?} (drain at {:?})",
        first.3,
        first.2
    );
    assert!(
        first.4,
        "rank 0 did not adopt and answer the withheld join after the drain"
    );
    for (rank, result) in results.iter().enumerate().skip(1) {
        assert_eq!(
            result, first,
            "rank {rank} did not serve the row at the same boundary with the same cohorts"
        );
    }
}

/// The idle stop #561: a rank whose last wave ended with a prefetched
/// successor still armed. `fence_wave_end` waits on that launch's device
/// event; a successor blocked behind a device-side wait never completes
/// and `cuEventSynchronize` cannot be woken by SIGINT. Ranks 0-2, with no
/// armed successor, print their stop; rank 3 never does and the watchdog
/// exits 130.
///
/// The child re-executes this test binary and installs the production
/// SIGINT handler. Rank 3's successor event never reports ready. The
/// parent waits until rank 3 is inside the fence (`FENCE-READY`), sends a
/// real SIGINT, and requires four `RANK-STOP` lines and exit 0.
///
/// Before the fix the fence calls the blocking event wait: the child is
/// killed by the 10 s watchdog with exit 130 and only three rank stops.
#[test]
fn sigint_stops_a_four_rank_world_with_an_armed_prefetch_fence() {
    use std::io::{BufRead, Write};
    use std::process::{Command, Stdio};

    const CHILD_ENV: &str = "EMBER_SIGINT_FENCE_CHILD";
    const CHILD_TEST: &str = "sigint_fence_child";
    if std::env::var_os(CHILD_ENV).is_some() {
        sigint_fence_child();
        return;
    }
    let exe = std::env::current_exe().expect("the test binary path");
    let mut command = Command::new(exe);
    command
        .args(["--ignored", CHILD_TEST, "--nocapture"])
        .env(CHILD_ENV, "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // SAFETY: `pre_exec` runs in the forked child before exec; the only
    // operation is `signal(2)`, which is async-signal-safe. It reproduces
    // the inherited SIG_IGN a background job of a non-interactive shell
    // receives, the #500 launch condition.
    unsafe {
        use std::os::unix::process::CommandExt;
        command.pre_exec(|| {
            libc::signal(libc::SIGINT, libc::SIG_IGN);
            Ok(())
        });
    }
    let mut child = command.spawn().expect("spawn the fence child");
    let stdout = child.stdout.take().expect("child stdout");
    let stderr = child.stderr.take().expect("child stderr");
    let (line_tx, line_rx) = std::sync::mpsc::channel::<String>();
    for stream in [
        Box::new(stdout) as Box<dyn std::io::Read + Send>,
        Box::new(stderr) as Box<dyn std::io::Read + Send>,
    ] {
        let line_tx = line_tx.clone();
        std::thread::spawn(move || {
            for line in std::io::BufReader::new(stream)
                .lines()
                .map_while(Result::ok)
            {
                if line_tx.send(line).is_err() {
                    return;
                }
            }
        });
    }
    drop(line_tx);
    let mut seen: Vec<String> = Vec::new();
    let wait_for = |needle: &str, seen: &mut Vec<String>| {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        loop {
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            match line_rx.recv_timeout(left) {
                Ok(line) if line.contains(needle) => return line,
                Ok(line) => seen.push(line),
                Err(_) => panic!("the fence child did not print {needle:?}; lines: {seen:#?}"),
            }
        }
    };
    let ready = wait_for("FENCE-READY", &mut seen);
    assert!(
        ready.contains("FENCE-READY"),
        "rank 3 reached the fence: {ready:?}"
    );
    let pid = child.id();
    // SAFETY: `kill(2)` with SIGINT on a live child owned by this test; no
    // memory is read or written by the caller.
    let rc = unsafe { libc::kill(pid as i32, libc::SIGINT) };
    assert_eq!(rc, 0, "kill(SIGINT): {}", std::io::Error::last_os_error());
    // Rank 3 must leave the fence on the stop. Ten seconds is the
    // production drain bound; a base that blocks reaches the watchdog.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(12);
    let status = loop {
        match child.try_wait().expect("try_wait") {
            Some(status) => break status,
            None if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            None => {
                let _ = child.kill();
                let _ = child.wait();
                panic!("the fence child did not exit; lines: {seen:#?}");
            }
        }
    };
    collect_child_lines(CHILD_TEST, line_rx, &mut seen);
    let stops = seen
        .iter()
        .filter(|line| line.contains("RANK-STOP"))
        .count();
    assert!(
        status.success(),
        "the idle stop must exit 0, got {status:?}; lines: {seen:#?}"
    );
    assert_eq!(stops, 4, "every rank must log its stop; lines: {seen:#?}");
    assert!(
        seen.iter().any(|line| line.contains("SIGINT-FENCE-OK")),
        "the child must complete all four ranks: {seen:#?}"
    );
    let _ = std::io::stdout().flush();
}

/// Child half of [`sigint_stops_a_four_rank_world_with_an_armed_prefetch_fence`].
#[test]
#[ignore]
fn sigint_fence_child() {
    if std::env::var_os("EMBER_SIGINT_FENCE_CHILD").is_none() {
        return;
    }
    let world =
        crate::rank_group::install(vec![0, 1, 2, 3], std::time::Duration::from_secs(5), false)
            .expect("a four-rank world");
    shutdown::install().expect("the SIGINT handler");
    let barrier = Arc::new(std::sync::Barrier::new(5));
    let (done_tx, done_rx) = std::sync::mpsc::channel::<usize>();
    for rank in 0..4usize {
        let world = Arc::clone(&world);
        let barrier = Arc::clone(&barrier);
        let done_tx = done_tx.clone();
        std::thread::spawn(move || {
            let mut serving = replay_serving(false, &[], false);
            serving.world = true;
            serving.rank = rank;
            serving.test_world = Some(Arc::clone(&world));
            serving.admission_mode = crate::continuous::AdmissionMode::Continuous;
            if rank == 3 {
                serving.dense_inflight = Some(armed_successor_blocking(
                    0,
                    Arc::new(std::sync::atomic::AtomicBool::new(false)),
                ));
            }
            serving.begin_wave(1);
            barrier.wait();
            let (_tx, rx) = std::sync::mpsc::channel::<Job>();
            let mut queue = crate::admission::Queue::new();
            let outcome = serving.handle_batch(Vec::new(), &rx, &mut queue, None);
            let ok = outcome.is_ok();
            while !shutdown::requested() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            println!("RANK-STOP rank={rank} ok={ok}");
            use std::io::Write;
            let _ = std::io::stdout().flush();
            let _ = done_tx.send(rank);
        });
    }
    barrier.wait();
    for _ in 0..4 {
        done_rx
            .recv_timeout(std::time::Duration::from_secs(15))
            .expect("every rank stopped within the drain bound");
    }
    println!("SIGINT-FENCE-OK");
    use std::io::Write;
    let _ = std::io::stdout().flush();
}

/// The #563 review 3469 blocker 1, at the H1 fence: a SIGINT that arrives
/// *after* `fence_prefetch_naming` has entered its wait must still end that
/// wait. The old shape checked the flag once at entry and then blocked in
/// `cuEventSynchronize`, which cannot be woken: the rank reached the 10 s
/// watchdog instead of its drain.
///
/// The child arms a successor whose event never reports ready and whose
/// lane is live, raises the signal after the event's first query, and
/// reports what the returning fence left behind.
#[test]
fn a_sigint_that_arrives_inside_the_h1_fence_still_ends_it() {
    let (lines, status) = run_sigint_child(
        "sigint_inside_h1_fence_child",
        "EMBER_SIGINT_H1_WAIT_CHILD",
        std::time::Duration::from_secs(10),
    );
    assert!(
        status.success(),
        "the child must stop cleanly, got {status:?}; lines: {lines:#?}"
    );
    assert_eq!(
        child_value(&lines, "RETAINED"),
        "1",
        "the abandoned launch must be retained, not dropped: lines: {lines:#?}"
    );
    assert_eq!(
        child_value(&lines, "STAGED"),
        "true",
        "its host staging frame is the source of queued H2D copies"
    );
    assert_eq!(
        child_value(&lines, "FROZEN"),
        "true",
        "the rows' pages may still be written, so the pool must stop recycling"
    );
    let pool = child_value(&lines, "POOL");
    let before = pool
        .split_whitespace()
        .find_map(|part| part.strip_prefix("before="))
        .expect("the pool before");
    let after = pool
        .split_whitespace()
        .find_map(|part| part.strip_prefix("after="))
        .expect("the pool after");
    assert_eq!(
        before, after,
        "the finishing lane's pages must not be returned while the abandoned launch can \
             still write them: {pool:?}"
    );
}

/// The #563 review 3469 blocker 2: a stop that abandons a launch frees
/// neither its host staging frame (the source of its queued
/// `copy_htod_async` calls) nor the pages its rows name.
///
/// The signal is requested *before* the fence runs, so this drives the
/// entry path the review names, where the old code took the record and
/// dropped it: the frame went back to the allocator while the driver could
/// still read it, and the lane's lease returned its pages to the pool.
#[test]
fn a_stop_before_the_h1_fence_leaks_its_staging_frame_and_its_pages() {
    let (lines, status) = run_sigint_child(
        "sigint_before_h1_fence_child",
        "EMBER_SIGINT_H1_ENTRY_CHILD",
        std::time::Duration::from_secs(10),
    );
    assert!(
        status.success(),
        "the child must stop cleanly, got {status:?}; lines: {lines:#?}"
    );
    assert_eq!(
        child_value(&lines, "RETAINED"),
        "1",
        "the record must be kept, not dropped: lines: {lines:#?}"
    );
    assert_eq!(
        child_value(&lines, "STAGED"),
        "true",
        "the staging frame must outlive the copy that reads it"
    );
    assert_eq!(child_value(&lines, "FROZEN"), "true");
    let pool = child_value(&lines, "POOL");
    let before = pool
        .split_whitespace()
        .find_map(|part| part.strip_prefix("before="))
        .expect("the pool before");
    let after = pool
        .split_whitespace()
        .find_map(|part| part.strip_prefix("after="))
        .expect("the pool after");
    assert_eq!(
        before, after,
        "no page of an unproven launch may be re-leased: {pool:?}"
    );
}

/// #563 review 3604/3612 NOTE: the H1 fence's `event: None` arm still
/// called `sync_serving_stream()` under a stop.
///
/// A synchronous launch records no completion event, so the old arm's only
/// proof was a stream sync — `cuStreamSynchronize`, which a stop cannot
/// wake. `fence_all_inflight` already polls the flag on the same arm; the
/// H1 fence now takes the same disposition instead of entering the wait.
/// The child raises the signal before the fence, arms a synchronous
/// successor (no event, no async staging frame), and finishes a lane the
/// successor names. The CPU replay's stream sync is a no-op, so the
/// observation is the disposition the old arm skipped: the record is
/// retained and the pool frozen, not cleared and released.
#[test]
fn a_stop_with_an_eventless_launch_does_not_fence_the_stream() {
    let (lines, status) = run_sigint_child(
        "sigint_eventless_h1_fence_child",
        "EMBER_SIGINT_H1_EVENTLESS_CHILD",
        std::time::Duration::from_secs(10),
    );
    assert!(
        status.success(),
        "the child must stop cleanly, got {status:?}; lines: {lines:#?}"
    );
    assert_eq!(
        child_value(&lines, "RETAINED"),
        "1",
        "the eventless launch must be retained, not cleared by a stream sync: {lines:#?}"
    );
    assert_eq!(
        child_value(&lines, "STAGED"),
        "false",
        "a synchronous launch owns no asynchronous staging frame"
    );
    assert_eq!(
        child_value(&lines, "FROZEN"),
        "true",
        "the abandoned graph can still write the lane's pages"
    );
    let pool = child_value(&lines, "POOL");
    let before = pool
        .split_whitespace()
        .find_map(|part| part.strip_prefix("before="))
        .expect("the pool before");
    let after = pool
        .split_whitespace()
        .find_map(|part| part.strip_prefix("after="))
        .expect("the pool after");
    assert_eq!(
        before, after,
        "no page of an unproven launch may be re-leased: {pool:?}"
    );
}

/// Default-path stop seam: a real SIGINT with no speculative launch in
/// flight. The seam must take `upstream/main`'s disposition exactly — no
/// Engram abort, no transfer-stream wait. The child arms a ticket and drives
/// the production `fence_all_inflight` after the signal; the ticket is the
/// witness for both abort forms (the synced one clears the ledger, the stop
/// one also marks the planes unproven), so an armed ticket with
/// `UNPROVEN=false` proves neither ran.
#[test]
fn a_stop_with_no_spec_launch_takes_no_engram_abort() {
    let (lines, status) = run_sigint_child(
        "no_spec_stop_fence_child",
        "EMBER_NO_SPEC_STOP_CHILD",
        std::time::Duration::from_secs(10),
    );
    assert!(
        status.success(),
        "the child must stop cleanly, got {status:?}; lines: {lines:#?}"
    );
    assert_eq!(
        child_value(&lines, "ARMED"),
        "true",
        "the switch-off stop fence must leave the Engram ledger armed: {lines:#?}"
    );
    assert_eq!(
        child_value(&lines, "UNPROVEN"),
        "false",
        "no Engram abort of either form may run on the switch-off path: {lines:#?}"
    );
}

/// Child half of [`a_stop_with_the_switch_off_takes_no_engram_abort`].
#[test]
#[ignore]
fn no_spec_stop_fence_child() {
    if std::env::var_os("EMBER_NO_SPEC_STOP_CHILD").is_none() {
        return;
    }
    shutdown::install().expect("the SIGINT handler");
    let mut serving = replay_serving(false, &[], false);
    let mut delivery =
        crate::engram_delivery::MailboxDelivery::witnessed_for_test(std::rc::Rc::new(()));
    let ticket = delivery.arm_for_test("no-spec-launch");
    serving.engram_delivery = Some(delivery);
    // SAFETY: `raise(3)` sends SIGINT to this process and touches no
    // memory; the production handler is installed above.
    unsafe {
        libc::raise(libc::SIGINT);
    }
    while !shutdown::requested() {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    // The stop is already requested, so this is the production seam.
    serving.fence_all_inflight();
    let delivery = serving.engram_delivery.as_ref().expect("the delivery");
    println!("ARMED {}", delivery.pending_graph_for_test().is_some());
    println!("UNPROVEN {}", delivery.staging_unproven());
    std::mem::forget(ticket);
    std::mem::forget(serving);
    use std::io::Write;
    let _ = std::io::stdout().flush();
}

/// #563 review 3499: a stop that skips the Engram transfer-stream wait must
/// leak the staging planes, not free them.
///
/// [`Serving::abandon_unproven_launch`] clears the Mailbox ledger with
/// `MailboxDelivery::abort_at_stop`, which performs no per-table
/// `cuStreamSynchronize`. The launch's copy may still be queued on a
/// worker's transfer stream, reading `MailboxTable.staging` and its mapped
/// staging flag; `Drop for MailboxDelivery` would free those planes
/// (`Pinned::drop` -> `cuMemFreeHost`) and destroy the consumer events under
/// the copy. Every SIGINT child above boots with `engram_delivery: None`
/// (`replay_serving`), so this is the only test of that disposition.
///
/// The delivery holds a strong reference the test keeps a clone of, so the
/// count reports whether its owner leaked it (`mem::forget`) instead of
/// dropping it. `Pinned` needs a device, so a CPU test cannot hold a real
/// plane: the witness pins the single drop the planes' free depends on.
#[test]
fn a_stop_that_skips_the_engram_sync_leaks_the_staging_planes() {
    // The stop disposition, through the production seam a fence uses.
    let witness = std::rc::Rc::new(());
    let mut serving = replay_serving(false, &[], false);
    let mut delivery =
        crate::engram_delivery::MailboxDelivery::witnessed_for_test(std::rc::Rc::clone(&witness));
    let ticket = delivery.arm_for_test("abandoned-mailbox");
    serving.engram_delivery = Some(delivery);
    assert!(
        serving.abandon_unproven_launch(engram_test_inflight(Some(ticket)), "test stop"),
        "the fence owns the launch it abandons"
    );
    assert!(
        serving
            .engram_delivery
            .as_ref()
            .is_some_and(|delivery| delivery.staging_unproven()),
        "the stop form must mark the delivery's planes unproven"
    );
    drop(serving);
    assert_eq!(
        std::rc::Rc::strong_count(&witness),
        2,
        "the delivery that owns the Engram staging planes must be leaked, not freed: a \
             queued H2D may still read them"
    );

    // Control: the synced abort proved every transfer stream complete, so
    // the planes are freed as usual. Without this half, an implementation
    // that always leaks would pass the assertion above.
    let witness = std::rc::Rc::new(());
    let mut serving = replay_serving(false, &[], false);
    let mut delivery =
        crate::engram_delivery::MailboxDelivery::witnessed_for_test(std::rc::Rc::clone(&witness));
    let _ticket = delivery.arm_for_test("synced");
    serving.engram_delivery = Some(delivery);
    serving
        .engram_delivery
        .as_mut()
        .expect("the delivery")
        .abort();
    assert!(
        !serving
            .engram_delivery
            .as_ref()
            .expect("the delivery")
            .staging_unproven(),
        "a synced abort is proof of completion"
    );
    drop(serving);
    assert_eq!(
        std::rc::Rc::strong_count(&witness),
        1,
        "a synced abort frees the planes"
    );
}

/// A SIGINT stop leaks the session and the Engram delivery whole (#563
/// follow-up).
///
/// After the `[  STOP  ] Rank.` line a rank's only remaining work is the
/// field drops. `SessionSlot` would drop the session, which runs `Drop for
/// Cuda` -> `cuCtxDestroy_v2` over the package's whole mapping, modules
/// and built graph execs; `MailboxDelivery` would join its mailbox workers,
/// free their pinned planes and destroy their events. Both have no timeout,
/// and the CUDA call also keeps the watchdog's `_exit` from completing.
/// The stop disposition is therefore a leak: the CPU witnesses below stand
/// in for the two owners a device boot would leak.
///
/// The control drops the same two witnesses without the disposition, so an
/// implementation that always leaks fails the second half.
#[test]
fn a_sigint_stop_leaks_the_session_and_the_engram_delivery_before_teardown() {
    let delivery_witness = std::rc::Rc::new(());
    let session_witness = std::rc::Rc::new(());
    let mut serving = replay_serving(false, &[], false);
    serving.engram_delivery = Some(crate::engram_delivery::MailboxDelivery::witnessed_for_test(
        std::rc::Rc::clone(&delivery_witness),
    ));
    serving.s.leak_witness = Some(std::rc::Rc::clone(&session_witness));
    serving.stop_disposition = true;
    drop(serving);
    assert_eq!(
        std::rc::Rc::strong_count(&delivery_witness),
        2,
        "a SIGINT stop must not run Drop for MailboxDelivery (worker joins, pinned \
             plane frees, consumer-event destroys)"
    );
    assert_eq!(
        std::rc::Rc::strong_count(&session_witness),
        2,
        "a SIGINT stop must not run Drop for Cuda (cuCtxDestroy_v2); the session is \
             leaked and the process exit reclaims the context"
    );

    // Control: a normal drop runs both destructors.
    let delivery_witness = std::rc::Rc::new(());
    let session_witness = std::rc::Rc::new(());
    let mut serving = replay_serving(false, &[], false);
    serving.engram_delivery = Some(crate::engram_delivery::MailboxDelivery::witnessed_for_test(
        std::rc::Rc::clone(&delivery_witness),
    ));
    serving.s.leak_witness = Some(std::rc::Rc::clone(&session_witness));
    drop(serving);
    assert_eq!(
        std::rc::Rc::strong_count(&delivery_witness),
        1,
        "a normal serving drop frees the delivery"
    );
    assert_eq!(
        std::rc::Rc::strong_count(&session_witness),
        1,
        "a normal serving drop drops the session owner"
    );
}

#[test]
fn stop_disposition_also_leaks_spec_timeline_event_pool() {
    let build_witnessed_serving = |stop: bool| {
        let pool = TimelineEventPool::probe();
        let overflow_w = std::rc::Rc::new(());
        let masks_w = std::rc::Rc::new(());
        let wave_ahead_w = std::rc::Rc::new(());
        let wave_upload_w = std::rc::Rc::new(());
        let prefill_upload_w = std::rc::Rc::new(());
        let prefill_upload_alt_w = std::rc::Rc::new(());
        let local_state_burst_w = std::rc::Rc::new(());
        let wide_stage_w = std::rc::Rc::new(());

        let mut serving = replay_serving(false, &[], false);
        serving.spec_timeline_event_pool = Some(std::rc::Rc::clone(&pool));
        let mut overflow =
            crate::serve::SnapshotOverflow::new(8, 4, 100, &[8], 256).expect("overflow tier");
        overflow.leak_witness = Some(std::rc::Rc::clone(&overflow_w));
        serving.overflow = Some(overflow);
        serving.pending_page = Some(ember_cuda::Pinned::new(64).expect("pending page pinned"));
        let words = serving.tokenizer.id_bound().div_ceil(32).max(1);
        let mut masks = crate::serve::mtp::packed_mask::PackedMasks::for_boot_with_width_one(
            Some(crate::packed_mask_contract::Layout {
                batch: 4,
                depth: 3,
                width: 4,
                words,
                drafts_va: 1024,
                mask_va: 2048,
            }),
            true,
            true,
            &serving.tokenizer,
        )
        .expect("packed masks")
        .expect("packed masks enabled");
        masks.set_leak_witness_for_test(std::rc::Rc::clone(&masks_w));
        serving.packed_masks = Some(masks);
        serving.wave_ahead.leak_witness = Some(std::rc::Rc::clone(&wave_ahead_w));
        serving.wave_upload.leak_witness = Some(std::rc::Rc::clone(&wave_upload_w));
        serving.prefill_upload.leak_witness = Some(std::rc::Rc::clone(&prefill_upload_w));
        serving.prefill_upload_alt.leak_witness = Some(std::rc::Rc::clone(&prefill_upload_alt_w));
        serving.local_state_burst.leak_witness = Some(std::rc::Rc::clone(&local_state_burst_w));
        serving.wide_stage.leak_witness = Some(std::rc::Rc::clone(&wide_stage_w));
        serving.stop_disposition = stop;
        drop(serving);

        let expected = if stop { 2 } else { 1 };
        let mode = if stop {
            "stop/world-abort disposition must leak"
        } else {
            "normal serving drop must release"
        };
        assert_eq!(
            std::rc::Rc::strong_count(&pool),
            expected,
            "{mode} spec_timeline_event_pool"
        );
        for (name, witness) in [
            ("overflow", overflow_w),
            ("packed_masks.staging", masks_w),
            ("wave_ahead", wave_ahead_w),
            ("wave_upload", wave_upload_w),
            ("prefill_upload", prefill_upload_w),
            ("prefill_upload_alt", prefill_upload_alt_w),
            ("local_state_burst", local_state_burst_w),
            ("wide_stage", wide_stage_w),
        ] {
            assert_eq!(std::rc::Rc::strong_count(&witness), expected, "{mode} {name}");
        }
    };

    build_witnessed_serving(true);
    // Control: a normal drop releases every owner cleanly.
    build_witnessed_serving(false);
}

/// The stop joins the mailbox workers; a leaked thread is not terminal.
///
/// #603's receipt (c26322) is exit 0, no forced-130 FAIL line, and 26.26 s
/// SIGINT→exit. Those facts put `_exit(0)` inside the 10 s bound — the
/// watchdog sets 130 at the bound — so the residual wall time is after the
/// clean exit, where `exit_group` waits for every remaining thread and no
/// Ember bound can see the wait. #602's stop leaked the Engram delivery,
/// which also left its workers running: one parked in a cold row gather
/// (this receipt's own first rung took 59.1 s) or one the stop cancelled
/// but never joined holds the process open after the drain has proven
/// itself. The stop must join them; only the pinned planes and the
/// consumer events stay leaked.
///
/// The stand-in worker is the thread half of a table (`Pinned` needs a
/// device). It sets its flag only after its channel closes, which the join
/// is what makes happen.
#[test]
fn a_sigint_stop_joins_the_mailbox_workers_before_the_process_exits() {
    let (delivery, exited) = crate::engram_delivery::MailboxDelivery::with_test_worker();
    let mut serving = replay_serving(false, &[], false);
    serving.engram_delivery = Some(delivery);
    serving.stop_disposition = true;
    drop(serving);
    assert!(
        exited.load(std::sync::atomic::Ordering::Acquire),
        "a SIGINT stop must join the Engram mailbox workers: a live worker holds \
             exit_group open after _exit(0), where the drain bound cannot see it"
    );

    // Control: the same delivery without the stop disposition joins through
    // `Drop for MailboxDelivery`, which shares the teardown. Without this
    // half, the stop arm above could pass by never creating a worker.
    let (delivery, exited) = crate::engram_delivery::MailboxDelivery::with_test_worker();
    let mut serving = replay_serving(false, &[], false);
    serving.engram_delivery = Some(delivery);
    drop(serving);
    assert!(
        exited.load(std::sync::atomic::Ordering::Acquire),
        "a normal serving drop joins the workers"
    );
}

/// #563 review 3566 (ubuntu-4): once this branch is merged, the warm-restart
/// park is on the stop path of a rank whose last fence abandoned a launch.
/// [`Serving::park_warm_restart`] fenced the serving stream
/// (`stream_sync(self.stream)` and `stream_sync(0)`) before it even computed
/// its cutoff. After [`Serving::abandon_unproven_launch`] that fence is
/// `cuStreamSynchronize` on a launch the driver may never retire, so the
/// rank that had just printed `[  STOP  ] Rank.` blocks until the watchdog's
/// `_exit(130)`: #561's acceptance ("idle SIGINT exits 0") fails in the
/// `--warm-restart-dir` configuration, and §6.5's stop-path rule is false
/// two lines into the park.
///
/// The guard is before the park reads the model session, so a CPU boot
/// (`SessionSlot::empty()`) proves the order: with the disposition set the park
/// logs its note and writes no store, and it never dereferences the absent
/// GPU session. With the guard removed this test panics at the first
/// `self.s.plan` read — the same `self.s` whose `cuda` the fence would use —
/// so the fence is unreachable at a stop that could not prove its launch.
#[test]
fn a_park_after_an_unproven_launch_stop_fences_nothing_and_keeps_the_store() {
    let mut serving = replay_serving(false, &[], false);
    serving.prefix_cache = true;
    serving.session_cache = true;
    serving.cached.push_back(cached(&[1, 2, 3], 9, 0, 1));
    let dir =
        std::env::temp_dir().join(format!("ember-warm-park-abandoned-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    serving.warm_restart = Some(WarmRestartState {
        config: crate::warm_restart::Config {
            dir: dir.clone(),
            limit_bytes: 1 << 20,
        },
        identity: crate::warm_restart::StoreIdentity {
            content_id: [0; 32],
            content_kind: 0,
            package_domain: [0; 32],
            binary_digest: [0; 32],
            layout_digest: [0; 32],
            page_tokens: 16,
            state_row_bytes: crate::warm_restart::STATE_ROW_BYTES as u32,
            rank: 0,
            world: 0,
        },
    });
    // The stop disposition, through the production seam a fence uses: an
    // armed successor whose event query never reports ready.
    let entered = Arc::new(std::sync::atomic::AtomicBool::new(false));
    assert!(
        serving.abandon_unproven_launch(
            armed_successor_blocking(0, Arc::clone(&entered)),
            "test stop"
        ),
        "the fence owns the launch it abandons"
    );
    serving.park_warm_restart();
    assert!(
        !dir.join("warm-restart.bin").exists(),
        "the park must keep the previous store, not publish rows from a step the stop could \
             not prove complete"
    );
    assert_eq!(
        serving.retired_launches.len(),
        1,
        "the abandoned record must stay retained for the final drop"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// The #563 review 3465 blocker: a SIGINT during an active wave must
/// abandon the wave as a unit, not let it decode another step.
///
/// On the world-less `--admission wave` path nothing fails the next step —
/// there is no plan board and no world abort — so the old loop kept
/// launching after the stop. A prefetch the H1 fence gave up had already
/// advanced the device state, and the next step published from it. The
/// child runs a real single-lane wave (production `handle_batch`, scripted
/// CPU decode) and raises a real SIGINT inside its second decode step, then
/// waits for the production handler to record it, so the stop is at a known
/// boundary rather than racing the first client byte.
#[test]
fn a_sigint_stop_abandons_a_worldless_wave_before_its_next_decode_step() {
    let (lines, status) = run_sigint_child(
        "sigint_worldless_wave_child",
        "EMBER_SIGINT_WAVE_CHILD",
        std::time::Duration::from_secs(20),
    );
    assert!(
        status.success(),
        "the child must stop cleanly, got {status:?}; lines: {lines:#?}"
    );
    let error = child_value(&lines, "WAVE-ERR");
    assert!(
        error.contains("SIGINT") || error.contains("shutting down"),
        "the wave must fail with the stop, not a decode failure: {error:?}"
    );
    assert!(
        !lines.iter().any(|line| line.starts_with("WAVE-OK")),
        "a wave that was live when the stop arrived must not run to completion: \
             {lines:#?}"
    );
    assert_eq!(
        child_value(&lines, "RETAINED"),
        "0",
        "a stop with no unproven launch arms nothing to leak"
    );
    assert_eq!(
        child_value(&lines, "FROZEN"),
        "false",
        "pages are only withheld when a launch could not be proven complete"
    );
    assert_eq!(
        child_value(&lines, "SHUTDOWN-IN-REPLY"),
        "true",
        "the live lane must be answered with the typed shutdown code"
    );
}

/// A SIGINT during an active completion group must abandon the group
/// before its next decode step (#563, review 3604/3612/3642).
///
/// `drive_completion_group` is the second production wave driver. Its inner
/// loop used to exit only on `lives.is_empty()` or `group.cancelled`, so a
/// stop that landed in `finish_completion` left it decoding: the fence had
/// abandoned the armed successor, and the next `decode_completion` launched
/// another step from the pending page that successor already advanced. The
/// next choice then published that token — a wrong result — and a device
/// wait the stop cannot wake would have parked the rank to the watchdog.
///
/// The child raises a real SIGINT through the production handler inside
/// its first decode step. The decode and publication counts show whether
/// the driver launched another step or published its wrong result.
#[test]
fn a_sigint_stop_abandons_a_completion_group_before_its_next_decode_step() {
    let (lines, status) = run_sigint_child(
        "sigint_completion_group_child",
        "EMBER_SIGINT_COMPLETION_CHILD",
        std::time::Duration::from_secs(10),
    );
    assert!(
        status.success(),
        "the child must stop cleanly, got {status:?}; lines: {lines:#?}"
    );
    assert!(
        !lines.iter().any(|line| line.starts_with("GROUP-OK")),
        "a completion group that was live when the stop arrived must not run to \
             completion: {lines:#?}"
    );
    let error = child_value(&lines, "GROUP-ERR");
    assert!(
        error.contains("SIGINT") || error.contains("shutting down"),
        "the group must fail with the stop, not a decode failure: {error:?}"
    );
    assert_eq!(
        child_value(&lines, "DECODED"),
        "1",
        "the driver must not decode after the stop: {lines:#?}"
    );
    assert_eq!(
        child_value(&lines, "FINISHED"),
        "[0]",
        "only the choice that finished before the stop may be published: {lines:#?}"
    );
    assert_eq!(
        child_value(&lines, "CHOICES"),
        "1",
        "no post-stop decode may record a choice (the wrong result): {lines:#?}"
    );
    assert_eq!(
        child_value(&lines, "RELEASED"),
        "1",
        "the live choice's lease returns through the terminal release: {lines:#?}"
    );
}

/// Child half of [`a_sigint_stop_abandons_a_completion_group_before_its_next_decode_step`].
#[test]
#[ignore]
fn sigint_completion_group_child() {
    if std::env::var_os("EMBER_SIGINT_COMPLETION_CHILD").is_none() {
        return;
    }
    shutdown::install().expect("the SIGINT handler");
    let tokenizer = wire_tokenizer();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({"prompt": "hello", "n": 2, "max_tokens": 4}),
    );
    let inputs = completion_test_inputs(&plan);
    let (mut conn, _client) = pair();
    let mut ops = FakeCompletionOps::new(tokenizer);
    ops.sigint_at_decode = Some(1);
    let outcome = drive_completion_group(&mut ops, &mut conn, &plan, &inputs, &group, 2);
    match &outcome {
        Ok(()) => println!("GROUP-OK"),
        Err(CompletionGroupFailure::Error(error)) => {
            let text = format!("{error:#}");
            println!("GROUP-ERR {}", text.lines().next().unwrap_or_default());
        }
        Err(CompletionGroupFailure::Refusal(_)) => println!("GROUP-REFUSAL"),
    }
    println!("DECODED {}", ops.decoded);
    println!("FINISHED {:?}", ops.finished);
    println!("CHOICES {}", group.borrow().finished);
    println!("RELEASED {}", ops.released);
    use std::io::Write;
    let _ = std::io::stdout().flush();
}

/// Child half of [`a_sigint_that_arrives_inside_the_h1_fence_still_ends_it`].
#[test]
#[ignore]
fn sigint_inside_h1_fence_child() {
    if std::env::var_os("EMBER_SIGINT_H1_WAIT_CHILD").is_none() {
        return;
    }
    shutdown::install().expect("the SIGINT handler");
    let mut serving = replay_serving(false, &[], false);
    serving.kv_pool = Some(PagePool::new(8));
    let mut live = pooled_session_lane(&mut serving, 7);
    let before = serving.kv_pool.as_ref().expect("pool").free_pages();
    let entered = Arc::new(std::sync::atomic::AtomicBool::new(false));
    serving.dense_inflight = Some(armed_successor_blocking_staged(
        live[0].slot,
        Arc::clone(&entered),
    ));
    // Raise the signal only once the fence is inside its wait: the event's
    // first query prints `FENCE-READY` and sets `entered`.
    let raiser = std::thread::spawn(move || {
        while !entered.load(std::sync::atomic::Ordering::SeqCst) {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        // SAFETY: `raise(3)` sends SIGINT to this process and touches no
        // memory; the production handler is installed above.
        unsafe {
            libc::raise(libc::SIGINT);
        }
    });
    let lane = live.pop().expect("one pooled lane");
    let kept = serving.finish_lane(lane, &mut None);
    println!("LANE-KEPT {}", kept.is_some());
    print_stop_disposition(&serving, before);
    raiser.join().expect("the signal thread");
    use std::io::Write;
    let _ = std::io::stdout().flush();
}

/// Child half of [`a_stop_before_the_h1_fence_leaks_its_staging_frame_and_its_pages`].
#[test]
#[ignore]
fn sigint_before_h1_fence_child() {
    if std::env::var_os("EMBER_SIGINT_H1_ENTRY_CHILD").is_none() {
        return;
    }
    shutdown::install().expect("the SIGINT handler");
    let mut serving = replay_serving(false, &[], false);
    serving.kv_pool = Some(PagePool::new(8));
    let mut live = pooled_session_lane(&mut serving, 7);
    let before = serving.kv_pool.as_ref().expect("pool").free_pages();
    serving.dense_inflight = Some(armed_successor_blocking_staged(
        live[0].slot,
        Arc::new(std::sync::atomic::AtomicBool::new(false)),
    ));
    // SAFETY: `raise(3)` sends SIGINT to this process and touches no
    // memory; the production handler is installed above.
    unsafe {
        libc::raise(libc::SIGINT);
    }
    while !shutdown::requested() {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    // The stop is already requested, so this is the fence's entry path.
    let lane = live.pop().expect("one pooled lane");
    let kept = serving.finish_lane(lane, &mut None);
    println!("LANE-KEPT {}", kept.is_some());
    print_stop_disposition(&serving, before);
    use std::io::Write;
    let _ = std::io::stdout().flush();
}

/// Child half of [`a_stop_with_an_eventless_launch_does_not_fence_the_stream`].
#[test]
#[ignore]
fn sigint_eventless_h1_fence_child() {
    if std::env::var_os("EMBER_SIGINT_H1_EVENTLESS_CHILD").is_none() {
        return;
    }
    shutdown::install().expect("the SIGINT handler");
    let mut serving = replay_serving(false, &[], false);
    serving.kv_pool = Some(PagePool::new(8));
    let mut live = pooled_session_lane(&mut serving, 7);
    let before = serving.kv_pool.as_ref().expect("pool").free_pages();
    // A synchronous launch: no completion event and no asynchronous
    // staging frame, so the old fence fell through to a stream sync.
    serving.dense_inflight = Some(armed_successor(live[0].slot));
    // SAFETY: `raise(3)` sends SIGINT to this process and touches no
    // memory; the production handler is installed above.
    unsafe {
        libc::raise(libc::SIGINT);
    }
    while !shutdown::requested() {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    // The stop is already requested, so this is the fence's entry path.
    let lane = live.pop().expect("one pooled lane");
    let kept = serving.finish_lane(lane, &mut None);
    println!("LANE-KEPT {}", kept.is_some());
    print_stop_disposition(&serving, before);
    use std::io::Write;
    let _ = std::io::stdout().flush();
}

/// Child half of [`a_sigint_stop_abandons_a_worldless_wave_before_its_next_decode_step`].
#[test]
#[ignore]
fn sigint_worldless_wave_child() {
    if std::env::var_os("EMBER_SIGINT_WAVE_CHILD").is_none() {
        return;
    }
    shutdown::install().expect("the SIGINT handler");
    let (_tokenizer, ids) = replay_tokenizer();
    // One scripted publication per entry: a two-token list drains the wave
    // at step 2, the very step the stop is raised in, so the loop can end
    // before its next top. Sixty-four entries leave the lane live when the
    // stop lands and the abort's typed frame goes to an open stream.
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .cycle()
        .take(64)
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect();
    let body = serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": "live"}],
        "max_tokens": 64,
        // Streaming, so the lane has published a chunk when the stop lands
        // and its terminal frame is the typed one.
        "stream": true
    }))
    .expect("wave body");
    let (server, mut client) = pair();
    let (_tx, work) = std::sync::mpsc::channel::<Job>();
    let mut serving = replay_serving(false, &tokens, false);
    serving.max_batch = 2;
    serving.scripted_decode = true;
    serving.admission_mode = crate::continuous::AdmissionMode::Wave;
    // Raise the real SIGINT inside the second decode step. The first client
    // byte is not a synchronisation point: it can be published before the
    // first step and the monitor thread can lose the race to the last one
    // (~15 ms for 64 scripted steps), so a reader-triggered raise makes
    // this test scheduling-dependent. The step hook waits for the handler
    // to record the stop, so the loop-top check below is what ends the wave.
    serving.scripted_sigint_at_step = Some(2);
    // Drain the reply concurrently: the lane is still streaming when the
    // abort writes its terminal frame.
    let reader = std::thread::spawn(move || {
        use std::io::Read;
        client
            .set_read_timeout(Some(std::time::Duration::from_secs(20)))
            .expect("read timeout");
        let mut reply = Vec::new();
        client.read_to_end(&mut reply).expect("wave reply EOF");
        String::from_utf8_lossy(&reply).into_owned()
    });
    let mut queue = crate::admission::Queue::new();
    let started = std::time::Instant::now();
    let outcome = serving.handle_batch(
        vec![BatchRow {
            stream: server.stream,
            method: "POST".to_string(),
            path: "/v1/chat/completions".to_string(),
            body,
            headers: String::new(),
            enqueued_at: std::time::Instant::now(),
        }],
        &work,
        &mut queue,
        None,
    );
    println!("WAVE-ELAPSED us={}", started.elapsed().as_micros());
    match &outcome {
        Ok(()) => println!("WAVE-OK"),
        Err(BatchFailure::Lane(error) | BatchFailure::Wave(error)) => {
            let text = format!("{error:#}");
            println!("WAVE-ERR {}", text.lines().next().unwrap_or_default());
        }
    }
    let frozen = serving
        .kv_pool
        .as_ref()
        .is_some_and(ember_core::PagePool::frozen);
    println!("FROZEN {frozen}");
    println!("RETAINED {}", serving.retired_launches.len());
    let reply = reader.join().expect("the reader thread");
    println!("SHUTDOWN-IN-REPLY {}", reply.contains(shutdown::CODE));
    println!("REPLY-BYTES {}", reply.len());
    use std::io::Write;
    let _ = std::io::stdout().flush();
}

/// On a ladder with a trailing `snapshot1` (`last_prefill + 1 < reports.len()`),
/// `publish_mtp_admission` streams `first_token` and stamps `live.timing` right
/// after `last_prefill`, keeps `live.mtp == None` while `live.mtp_prefill` is
/// still `Some`, and `install_mtp_prefill` finishes without duplicating tokens
/// or re-running host-stop checks.
#[test]
fn early_admission_publishes_first_token_before_trailing_snapshot() {
    let (_, ids) = replay_tokenizer();
    let first_token = ids[&'A'];
    let mut serving = replay_serving(false, &[], false);
    serving.contracts.model.vocabulary = 1_024;

    let mut state = mtp_staged_ladder(128, 0, 0, 1, 0, 128);

    // Simulate `last_prefill` (index 0) completed while `snapshot1` (index 1) remains.
    state.next = 1;
    state.last_prefill = 0;
    state.cache_boundary = 0;
    state.first_token = i64::from(first_token);
    state.admission = Some(ember_core::mtp::Record {
        generation: state.resume.generation,
        sequence: 1,
        consumed: 128,
        generated: 1,
        sampled: i64::from(first_token),
        status: 1,
        error: 0,
        emitted: 1,
        offered: 0,
        accepted: 0,
        copy_mask: 0,
        draft_cursor: -1,
        width: 1,
        tokens: ember_core::mtp::padded_tokens(
            ember_core::mtp::ABI4_RECORD_TOKENS,
            &[i64::from(first_token)],
        ),
    });

    let (conn, mut client) = pair();
    let mut live = test_live(conn);
    live.streaming = true;
    live.req = serde_json::json!({
        "model": "replay-model",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": true,
        "stop": ["STOP"]
    }).into();
    assert!(crate::serve::begin_lane_stream(&mut live).expect("begin sse stream"));
    // Drain the initial 200 OK SSE header before publishing the admission token.
    let header_bytes = read_until_contains(&mut client, "\r\n\r\n");
    assert!(!header_bytes.is_empty(), "SSE header must be sent");

    live.mtp_prefill = Some(Box::new(state));
    let mut taken = live.mtp_prefill.take().expect("staged ladder");
    assert!(taken.next == taken.last_prefill + 1 && taken.next < taken.reports.len());
    serving
        .publish_mtp_admission(&mut live, &mut taken)
        .expect("early admission publication succeeds");
    live.mtp_prefill = Some(taken);

    assert!(
        live.mtp.is_none(),
        "live.mtp must remain None while live.mtp_prefill is Some"
    );
    assert!(live.mtp_prefill.is_some());
    assert_eq!(live.out, vec![first_token]);
    assert!(
        live.timing.first.is_some(),
        "TTFT timing must be stamped at early admission publication"
    );
    let first_ttft = live.timing.first;

    let delta_text = read_until_contains(&mut client, "\n\n");
    assert!(
        delta_text.contains("\"A\""),
        "first_token must stream before trailing snapshot1; got {delta_text:?}"
    );

    let mut finished = live.mtp_prefill.take().expect("still waiting on snapshot1");
    assert_eq!(
        finished
            .published
            .as_ref()
            .expect("published sidecar cached")
            .lane
            .lane
            .last_sequence,
        Some(2),
        "last_sequence from trailing snapshot1 report must be preserved"
    );
    // Simulate trailing snapshot1 completing and advancing the cache boundary.
    finished.next = finished.reports.len();
    finished.cache_boundary = 128;

    serving
        .install_mtp_prefill(&mut live, &mut finished)
        .expect("install_mtp_prefill completes cleanly");

    assert!(live.mtp.is_some());
    assert!(live.mtp_prefill.is_none());
    assert_eq!(live.state_arm, StateArm::Speculative);
    assert_eq!(live.cache_boundary, 128);
    assert_eq!(live.mtp_launches, 2);
    assert_eq!(live.out, vec![first_token], "no duplicate tokens");
    assert_eq!(live.timing.first, first_ttft, "TTFT timestamp unchanged");
    drop(live);
    assert!(read_reply(client).is_empty(), "no duplicate SSE frame");

    // Probe events are never recycled into `Serving::event_pool`.
    let probe = DenseEvent::probe(Default::default());
    assert!(!probe.is_cuda_reusable());
    serving.retire_event(probe);
    assert!(serving.event_pool.is_empty());
}
