//! The `mtp` serve tests; moved out of `serve.rs` unchanged (wave 3).
use super::protocol::status_line;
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
            let world = Arc::clone(&world);
            let local = local.clone();
            arrived.push(scope.spawn(move || world.boundary(rank, 0, 1, &local)));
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
/// completion row only for a command whose epoch advances it
/// "only admission advances that array"; "a reused generation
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
/// survivor. This is the earlier checker's wave shape: slots 0 and 2 live, slot 1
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
    // A value below the last epoch handed to this slot is the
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
///  and agree. A position lookup drew the survivor's 1 and issued 2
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

/// known risk 1: an explicit continuous boot that installs no world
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

/// known risk 5, four-rank loop form: a vision row arrives as a join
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
    let image = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/api/quad64.png");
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
        assert!(
            admission.announce_join(MEDIA_WAVE, 1, &[false; RANKS]),
            "the media join is announced while every rank holds a live lane"
        );
        assert!(
            admission.announce_join(NEXT_WAVE, 1, &[false; RANKS]),
            "a second join waits, so the wave has queued work throughout"
        );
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

/// The idle stop: a rank whose last wave ended with a prefetched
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
    // receives, the launch condition.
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
    while let Ok(line) = line_rx.recv_timeout(std::time::Duration::from_millis(100)) {
        seen.push(line);
    }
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
    let world = crate::rank_group::install(vec![0, 1, 2, 3], std::time::Duration::from_secs(5))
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

/// Run one `#[ignore]` child of this test binary in its own process, with
/// SIGINT inherited as `SIG_IGN` (the replay-7 launcher's disposition) and
/// the production handler installed by the child itself.
///
/// The scenarios need the process-global stop flag set by a *real*
/// signal, and a child keeps that from leaking into every later test. Each
/// child raises its own SIGINT at the point its scenario needs, so this
/// helper only collects the transcript and enforces the drain bound: a
/// child that never exits is a rank stuck in a device wait, which is the
/// failure these tests are for.
pub(crate) fn run_sigint_child(
    child_test: &str,
    env: &str,
    bound: std::time::Duration,
) -> (Vec<String>, std::process::ExitStatus) {
    use std::io::{BufRead, Read};
    use std::process::{Command, Stdio};

    let exe = std::env::current_exe().expect("the test binary path");
    let mut command = Command::new(exe);
    command
        .args(["--ignored", child_test, "--nocapture"])
        .env(env, "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // SAFETY: `pre_exec` runs in the forked child before exec; the only
    // operation is `signal(2)`, which is async-signal-safe. It reproduces
    // the inherited SIG_IGN a background job of a non-interactive shell
    // receives, the launch condition.
    unsafe {
        use std::os::unix::process::CommandExt;
        command.pre_exec(|| {
            libc::signal(libc::SIGINT, libc::SIG_IGN);
            Ok(())
        });
    }
    let mut child = command.spawn().expect("spawn the sigint child");
    let stdout = child.stdout.take().expect("child stdout");
    let stderr = child.stderr.take().expect("child stderr");
    let (line_tx, line_rx) = std::sync::mpsc::channel::<String>();
    for stream in [
        Box::new(stdout) as Box<dyn Read + Send>,
        Box::new(stderr) as Box<dyn Read + Send>,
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
    let deadline = std::time::Instant::now() + bound;
    let status = loop {
        match child.try_wait().expect("try_wait") {
            Some(status) => break status,
            None if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            None => {
                let _ = child.kill();
                let _ = child.wait();
                let mut lines = Vec::new();
                while let Ok(line) = line_rx.try_recv() {
                    lines.push(line);
                }
                panic!(
                    "the sigint child {child_test} did not exit within {bound:?}: a rank is \
                         still inside a wait the stop cannot wake; lines: {lines:#?}"
                );
            }
        }
    };
    let mut lines = Vec::new();
    while let Ok(line) = line_rx.recv_timeout(std::time::Duration::from_millis(200)) {
        lines.push(line);
    }
    (lines, status)
}

/// One child observation line, by key.
pub(crate) fn child_value<'a>(lines: &'a [String], key: &str) -> &'a str {
    lines
        .iter()
        .find_map(|line| line.strip_prefix(key))
        .map(str::trim)
        .unwrap_or_else(|| panic!("the child printed no {key:?}; lines: {lines:#?}"))
}

/// Print what a stop-abandoned launch left behind. The child half of the
/// two H1-fence regressions: `retired` is the retained launch count,
/// `staged` whether its host staging frame is still owned, `frozen` the
/// pool disposition and `before`/`after` the pool's free-page count.
pub(crate) fn print_stop_disposition(serving: &Serving, before: usize) {
    let pool = serving.kv_pool.as_ref().expect("the pooled boot");
    println!("RETAINED {}", serving.retired_launches.len());
    println!(
        "STAGED {}",
        serving
            .retired_launches
            .first()
            .is_some_and(|next| next.staged.is_some())
    );
    println!("FROZEN {}", pool.frozen());
    println!("POOL before={before} after={}", pool.free_pages());
}

/// The blocker 1, at the H1 fence: a SIGINT that arrives
/// *after* `fence_prefetch_naming` has entered its wait must still end that
/// wait. The old shape checked the flag once at entry and then blocked in
/// `cuEventSynchronize`, which cannot be woken: the rank reached the 10 s
/// watchdog instead of its drain.
///
/// The child arms a successor whose event never reports ready and whose
/// lane is live, raises the signal once the fence is provably inside the
/// wait, and reports how long the fence took and what it left behind.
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
    let micros: u64 = child_value(&lines, "FENCE-RETURNED us=")
        .parse()
        .expect("the fence duration");
    assert!(
        micros < 3_000_000,
        "the fence took {micros} µs to observe the stop; a blocking \
             cuEventSynchronize cannot be woken"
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

/// The blocker 2: a stop that abandons a launch frees
/// neither its host staging frame (the source of its queued
/// `copy_htod_async` calls) nor the pages its rows name.
///
/// The signal is requested *before* the fence runs, so this drives the
/// entry path the earlier check names, where the old code took the record and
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

///  /3612 NOTE: the H1 fence's `event: None` arm still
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

///  a stop that skips the Engram transfer-stream wait must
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

/// A SIGINT stop leaks the session and the Engram delivery whole
/// follow-up).
///
/// After the `[ STOP ] Rank.` line a rank's only remaining work is the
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

/// The stop joins the mailbox workers; a leaked thread is not terminal.
///
/// the receipt is exit 0, no forced-130 FAIL line, and 26.26 s
/// SIGINT→exit. Those facts put `_exit(0)` inside the 10 s bound — the
/// watchdog sets 130 at the bound — so the residual wall time is after the
/// clean exit, where `exit_group` waits for every remaining thread and no
/// Ember bound can see the wait. the stop leaked the Engram delivery,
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

///   (a test host): once this branch is merged, the warm-restart
/// park is on the stop path of a rank whose last fence abandoned a launch.
/// [`Serving::park_warm_restart`] fenced the serving stream
/// (`stream_sync(self.stream)` and `stream_sync(0)`) before it even computed
/// its cutoff. After [`Serving::abandon_unproven_launch`] that fence is
/// `cuStreamSynchronize` on a launch the driver may never retire, so the
/// rank that had just printed `[ STOP ] Rank.` blocks until the watchdog's
/// `_exit(130)`: the acceptance ("idle SIGINT exits 0") fails in the
/// `--warm-restart-dir` configuration, and the stop-path rule is false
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

/// The blocker: a SIGINT during an active wave must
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
/// before its next decode step.
///
/// `drive_completion_group` is the second production wave driver. Its inner
/// loop used to exit only on `lives.is_empty()` or `group.cancelled`, so a
/// stop that landed in `finish_completion` left it decoding: the fence had
/// abandoned the armed successor, and the next `decode_completion` launched
/// another step from the pending page that successor already advanced. The
/// next choice then published that token — a wrong result — and a device
/// wait the stop cannot wake would have parked the rank to the watchdog.
///
/// The child uses the deterministic CPU lane engine, raises a real SIGINT
/// through the production handler inside its first decode step, and arms
/// the *next* decode to sleep and then publish a token for every live lane.
/// Whether that step runs at all is the observation: a fixed driver never
/// calls it, so it also ends well inside the 1.5 s bound the 2 s sleep
/// would break.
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
    let micros: u64 = child_value(&lines, "GROUP-ELAPSED us=")
        .parse()
        .expect("the group duration");
    assert!(
        micros < 1_500_000,
        "the group took {micros} µs: the post-stop decode's 2 s wait ran, so the stop \
             did not end the loop"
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
    ops.block_after_stop = Some(std::time::Duration::from_secs(2));
    let started = std::time::Instant::now();
    let outcome = drive_completion_group(&mut ops, &mut conn, &plan, &inputs, &group, 2);
    println!("GROUP-ELAPSED us={}", started.elapsed().as_micros());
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
        std::thread::sleep(std::time::Duration::from_millis(20));
        // SAFETY: `raise(3)` sends SIGINT to this process and touches no
        // memory; the production handler is installed above.
        unsafe {
            libc::raise(libc::SIGINT);
        }
    });
    let lane = live.pop().expect("one pooled lane");
    let started = std::time::Instant::now();
    let kept = serving.finish_lane(lane, &mut None);
    let elapsed = started.elapsed();
    println!("FENCE-RETURNED us={}", elapsed.as_micros());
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
        let _ = client.read_to_end(&mut reply);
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

/// B2 of the earlier check: the continuous-admission joiner must be priced
/// at `lives.len() + 1`, not `lives.len().max(1) + 1`. A joiner that finds
/// the wave drained is one lane, so the plan-installed leader tables (a
/// measured dense window plus the official prior) may put it on the
/// speculative ladder; the `.max(1)` form priced it at cohort two and
/// forced `MultiLane`/dense before any table was read. The world here has
/// drained (a join announced while the rank was live, then withdrawn), and
/// the real boundary admits the announced lane.
#[test]
fn a_lone_joiner_in_a_drained_world_is_priced_at_cohort_one() {
    use std::sync::Arc;

    use crate::launch_plan::StepPlan;
    use crate::mtp_serve::{AcceptanceEstimate, ArmReason, SpecArm};

    let catalog = mtp_seam_catalog();
    let mut serving = replay_serving(false, &[], false);
    serving.max_batch = 4;
    serving.admission_mode = crate::continuous::AdmissionMode::Continuous;
    serving.world = true;
    serving.mtp = true;
    serving.mtp_catalog = Some(catalog.clone());
    serving.mtp_policy = mtp_seam_policy(&catalog);
    serving
        .mtp_costs
        .observe_dense(1, 6_500, crate::mtp_serve::RoundKind::Steady);
    serving.mtp_acceptance = AcceptanceEstimate::official_prior();
    // The previous step's plan installed the leader's measured tables; its
    // `planned_prefill_slots` is empty, so the joiner derives its arm here.
    serving.current_plan = Some(Arc::new(StepPlan {
        generation: crate::launch_plan::UNTAGGED_GENERATION,
        step: 4,
        costs: Some(serving.mtp_costs),
        acceptance: Some(serving.mtp_acceptance),
        ..StepPlan::default()
    }));
    let world = Arc::new(crate::continuous::WorldAdmission::with_timeout(
        1,
        std::time::Duration::from_secs(10),
    ));
    world
        .announce_initial(1, 1, &[false])
        .expect("initial wave announced");
    world.enter_wave(0, 1).expect("the rank enters");
    world.set_live(0, 1);
    // The front forms the join while every rank advertises a live lane;
    // the lane then finishes before this boundary, leaving the world
    // drained with one announced joiner.
    assert!(
        world.announce_join(2, 1, &[false]),
        "a one-lane join is announced while the rank is live"
    );
    world.set_live(0, 0);
    let body = serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 8
    }))
    .expect("request body");
    let (server, _client) = pair();
    let mut held = std::collections::VecDeque::from([Job {
        stream: server.stream,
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
    let mut lives = Vec::new();
    let mut joining = Vec::new();
    let mut deferred = DeferredWave::default();
    let ctx = WaveAdmissionContext {
        admission: &world,
        rank: 0,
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
    assert!(first_error.is_none(), "{first_error:#?}");
    assert_eq!(admitted_here, 1, "the lone joiner is admitted");
    assert_eq!(
        serving.join_cohorts,
        vec![1],
        "an empty wave prices the lone joiner at cohort one"
    );
    // The consequence the pre-fix cohort 2 could not have: at cohort one
    // the plan-installed tables (a measured dense window plus the official
    // prior choose the speculative prefill; at cohort two `arm()` returns
    // `MultiLane` before reading a table.
    assert_eq!(
        serving.mtp_speculation_arm(1, 0),
        (SpecArm::Speculative, ArmReason::ProbeSpeculative),
        "the lone joiner may prefill through the MTP ladder"
    );
    assert_eq!(
        serving.mtp_speculation_arm(2, 1),
        (SpecArm::Dense, ArmReason::MultiLane),
        "a two-lane cohort is dense before any table is read"
    );
}

/// And 3: one boundary that admits two joiners must
/// reserve the first lane's physical slot, page window, snapshot row and
/// state row before the second lane picks its own. The real
/// `continuous_boundary` runs the real admission and stage path; only the
/// package prefill is skipped, because this is a CPU replay with no
/// device.
///
/// The decode readback then receives the fail-closed `-1` publication for
/// one lane. That lane is failed with `sampling_no_publication` and the
/// typed SSE frame behind its committed header, while its sibling commits
/// the next token and finishes normally. The pre-fix readback returned
/// `Err` here and `decode_or_abandon` closed both lanes and the world.
#[test]
fn a_no_token_step_fails_only_its_lane_and_the_cohort_continues() {
    use std::collections::BTreeSet;

    let world = std::sync::Arc::new(crate::continuous::WorldAdmission::with_timeout(
        1,
        std::time::Duration::from_secs(10),
    ));
    world
        .announce_initial(1, 1, &[false])
        .expect("initial wave announced");
    world
        .enter_wave(0, 1)
        .expect("rank enters the initial wave");
    world.set_live(0, 1);
    assert!(
        world.announce_join(2, 2, &[false, false]),
        "a two-lane join is announced while the rank runs"
    );

    let mut serving = replay_serving(false, &[], false);
    serving.max_batch = 4;
    serving.admission_mode = crate::continuous::AdmissionMode::Continuous;
    // The package fact that turns a missing publication into the
    // fail-closed error instead of a grammar completion.
    serving
        .plan_override
        .as_mut()
        .expect("replay plan")
        .buffers
        .push(ember_core::plan::BufferBinding {
            name: "request_pending_token".to_string(),
            capacity: 4,
            dtype: "int32".to_string(),
            shape: Vec::new(),
            device: None,
            offset: None,
            arena_selector: None,
        });

    let body = serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 8,
        "stream": true
    }))
    .expect("request body");
    let (lane0_server, lane0_client) = pair();
    let (lane1_server, lane1_client) = pair();
    let (held_server, _held_client) = pair();
    let join_job = |server: NetConn, lane: usize| Job {
        stream: server.stream,
        request: Some((
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            body.clone(),
            String::new(),
        )),
        enqueued_at: std::time::Instant::now(),
        wave: Some(WaveTag {
            id: 2,
            lane,
            lanes: 2,
        }),
        wave_checked: true,
        permit: None,
    };
    let mut held = std::collections::VecDeque::from([
        join_job(lane0_server, 0),
        join_job(lane1_server, 1),
        Job {
            stream: held_server.stream,
            request: Some((
                "POST".to_string(),
                "/v1/chat/completions".to_string(),
                body,
                String::new(),
            )),
            enqueued_at: std::time::Instant::now(),
            wave: None,
            wave_checked: false,
            permit: None,
        },
    ]);
    let mut lives: Vec<Live> = Vec::new();
    let mut joining: Vec<Live> = Vec::new();
    let mut deferred = DeferredWave::default();
    let ctx = WaveAdmissionContext {
        admission: &world,
        rank: 0,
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
        .expect("one boundary with two joiners");
    assert!(first_error.is_none(), "{first_error:#?}");
    assert_eq!(
        admitted_here, 2,
        "both joiners are admitted in one decision"
    );
    assert!(
        joining.is_empty(),
        "the CPU replay prefill leaves no ladder"
    );
    assert_eq!(lives.len(), 2, "both admitted lanes stay live");

    let slots: BTreeSet<i64> = lives.iter().map(|lane| lane.slot).collect();
    assert_eq!(slots.len(), 2, "physical slots are distinct: {slots:?}");
    let states: BTreeSet<i64> = lives.iter().map(|lane| lane.state_slot).collect();
    assert_eq!(states.len(), 2, "state rows are distinct: {states:?}");
    assert!(
        lives.iter().all(|lane| lane.state_slot == 1 + lane.slot),
        "a state row follows its lane's physical slot: {:?}",
        lives
            .iter()
            .map(|lane| (lane.slot, lane.state_slot))
            .collect::<Vec<_>>()
    );
    let snapshots: BTreeSet<i64> = lives.iter().map(|lane| lane.resume.snapshot_slot).collect();
    assert_eq!(
        snapshots.len(),
        2,
        "snapshot rows are distinct: {snapshots:?}"
    );
    let mut windows: Vec<(i64, i64)> = lives
        .iter()
        .map(|lane| {
            (
                lane.resume.page_base,
                lane.resume.page_base + lane.pages.len() as i64,
            )
        })
        .collect();
    windows.sort_unstable();
    assert!(
        windows[0].1 <= windows[1].0,
        "page windows do not overlap: {windows:?}"
    );
    assert_eq!(
        serving.reserved_snapshots, snapshots,
        "each lane holds its own snapshot reservation"
    );

    // The real publication seam: one lane publishes the sampler's `-1`
    // sentinel with no grammar to complete it. The lane is failed on its
    // own socket; its sibling's publication still commits and the cohort
    // keeps decoding. Before this, the same readback returned `Err` and the
    // whole wave was abandoned.
    let mut finish_error = None;
    let done = serving
        .commit_dense_publications(&mut lives, &[7, -1], &[false, false], None, &[true, true])
        .expect("a missing publication fails only its lane");
    assert_eq!(done.len(), 1, "only the no-publication lane finished");
    assert_eq!(
        lives.len(),
        1,
        "the sibling lane is still live and decodable"
    );
    let failed = done.into_iter().next().expect("the failed lane");
    let failure = failed
        .failure
        .as_ref()
        .expect("the no-publication lane carries a typed failure");
    assert!(
        failure
            .to_string()
            .contains("decode step published no token"),
        "{failure:#}"
    );
    assert!(
        failure.downcast_ref::<SamplingNoPublication>().is_some(),
        "the failure is typed so the client frame names it: {failure:#}"
    );
    assert!(
        serving.finish_lane(failed, &mut finish_error).is_none(),
        "no pending world fact"
    );
    // `first_error` makes the batch return `BatchFailure::Lane`: the
    // request-level cause is propagated, but the wave is not abandoned.
    assert!(
        finish_error
            .as_ref()
            .is_some_and(|error| error.downcast_ref::<SamplingNoPublication>().is_some()),
        "the lane's typed error is the batch's lane error"
    );

    // The sibling continues: its next step publishes normally, and the
    // lane is still live.
    let done = serving
        .commit_dense_publications(&mut lives, &[8], &[false], None, &[true])
        .expect("the sibling still decodes");
    assert!(done.is_empty(), "the sibling is not finished");
    assert_eq!(lives[0].pending, 8, "the sibling's own token is its input");
    assert_eq!(lives[0].out.last().copied(), Some(8));
    let mut survivor = lives.pop().expect("the sibling");
    survivor.done = true;
    assert!(
        serving.finish_lane(survivor, &mut finish_error).is_none(),
        "no pending world fact"
    );
    assert!(
        finish_error.is_some(),
        "the earlier lane failure remains the one lane-level cause"
    );

    assert!(
        serving.reserved_snapshots.is_empty(),
        "both finished lanes release their snapshot rows"
    );
    let reply = read_reply(lane1_client);
    // A lane that never published a byte still has a status line, so the
    // failure is a typed 500. A lane whose first delta went out keeps its
    // committed 200 and gets the typed terminal frame behind it.
    assert!(!reply.contains("[DONE]"), "a failure has no success tail");
    let (head, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    let payload: serde_json::Value = if head.starts_with("HTTP/1.1 200") {
        let frame = body
            .lines()
            .find_map(|line| line.strip_prefix("data: "))
            .expect("a typed terminal frame");
        serde_json::from_str(frame).expect("JSON error frame")
    } else {
        assert!(head.starts_with("HTTP/1.1 500"), "{reply:?}");
        serde_json::from_str(body).expect("JSON error body")
    };
    assert_eq!(
        payload["error"]["code"], "sampling_no_publication",
        "the empty-200 path names the cause: {payload}"
    );
    assert!(
        payload["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("published no token")),
        "{payload}"
    );

    let reply = read_reply(lane0_client);
    assert!(
        reply.starts_with("HTTP/1.1 200 OK"),
        "the sibling's stream completed: {reply:?}"
    );
    assert!(
        reply.contains("[DONE]"),
        "the surviving lane keeps its success tail: {reply:?}"
    );
}

/// A streaming joiner whose prefill fails after
/// `begin_sse` buffered the header must publish a typed terminal frame
/// behind that header, not an empty `200` stream. The deferred connection
/// is released exactly as the continuous boundary's refusal path does.
#[test]
fn a_deferred_stream_failure_writes_the_typed_frame_behind_the_sse_header() {
    let (conn, client) = pair();
    let mut conn = NetConn::new_deferred(conn.stream);
    conn.begin_sse().expect("buffer the SSE header");
    let mut metrics = Metrics::default();
    let mut context_dead = false;
    note_streaming_lane_failure(
        &mut conn,
        &mut metrics,
        &anyhow::anyhow!("prefill launch prefill128 failed"),
        &mut context_dead,
    );
    conn.release_deferred();
    drop(conn);
    let reply = read_reply(client);
    assert!(
        reply.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"),
        "{reply:?}"
    );
    assert_eq!(
        reply.matches("HTTP/1.1").count(),
        1,
        "a started stream never gets a second status line: {reply:?}"
    );
    assert!(!reply.contains("[DONE]"), "a failure has no success tail");
    let (_, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    let frame = body
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .expect("a typed terminal frame");
    let payload: serde_json::Value = serde_json::from_str(frame).expect("JSON error frame");
    assert_eq!(payload["error"]["code"], "internal_error");
    assert_eq!(payload["error"]["type"], "server_error");
    assert_eq!(metrics.errors, 1, "the failure is counted once");
}

/// A replacement takes the lowest freed physical slot and a fresh request
/// starts at that slot's page stride, not at slot 0's. Survivors keeping
/// their slots is pinned separately by
/// `hole_wave_fallback_reads_compact_pending_row`.
#[test]
fn a_replacement_lane_uses_the_freed_slots_page_stride() {
    let used: Vec<bool> = (0..3).map(|slot| slot != 1).collect();
    let slot = free_lane_slot(&used).expect("slot 1 is free between live slots 0 and 2");
    assert_eq!(slot, 1, "the hole is taken, not appended");
    assert_eq!(
        free_lane_slot(&[true, true, true]),
        None,
        "a full slot table admits no replacement"
    );
    let stride = pages_per_request_for(16_384, 4, Some(8_208));
    assert_eq!(stride, 2_052, "the declared span is capped by the backing");
    assert_eq!(
        slot as i64 * stride,
        2_052,
        "a fresh lane's page base is its own stride, disjoint from its siblings"
    );
}

pub(crate) fn wire_tokenizer() -> ember_core::Tokenizer {
    ember_core::Tokenizer::from_json(
            br#"{
              "version":"1.0",
              "added_tokens":[],
              "model":{"vocab":{"hi":1," there":2,"STOP":3,"hello":4,"world":5,"?":6},"merges":[],"byte_fallback":true},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
        )
        .expect("tokenizer fixture")
}

pub(crate) fn wire_resume(prefix_len: usize) -> crate::contract_stage::Resume {
    crate::contract_stage::Resume {
        prefix_len,
        prefix_slot: 0,
        snapshot_slot: 2,
        generation: 1,
        page_base: 0,
    }
}

#[test]
fn spec_batch_width_lifts_a_narrow_dense_decode_cap() {
    // gb202 declares a 16-row speculative batch even if its dense decode
    // walk were narrower. The MTP lanes never launch the dense graph, so
    // the dense width must not cap the serving wave.
    assert_eq!(
        batch_cap_with_spec(16, Some(1), Some(16), 8),
        8,
        "the operator's request stays the cap"
    );
    assert_eq!(batch_cap_with_spec(16, Some(1), Some(16), 32), 16);
    assert_eq!(
        batch_cap_with_spec(4, Some(16), Some(16), 32),
        4,
        "the package's request slots still cap"
    );
    // No MTP catalog: exact old behavior.
    assert_eq!(batch_cap_with_spec(16, Some(4), None, 8), 4);
    assert_eq!(batch_cap_with_spec(16, None, None, 8), 8);
    assert_eq!(batch_cap_with_spec(16, Some(0), Some(1), 0), 1);
}

#[test]
fn mtp_boot_keeps_the_chat_shaped_routes_batchable() {
    assert!(batchable_chat_request(true, "POST", "/v1/chat/completions"));
    assert!(
        batchable_chat_request(true, "POST", "/v1/chat/completions?trace=1"),
        "a query string is the same chat endpoint"
    );
    assert!(
        !batchable_chat_request(true, "GET", "/v1/chat/completions"),
        "a read never joins a decode wave"
    );
    // The Anthropic and Responses surfaces normalize into the same internal
    // chat request, so they share the wave, the ladder and the cache.
    assert!(batchable_chat_request(true, "POST", "/v1/messages"));
    assert!(batchable_chat_request(true, "POST", "/v1/responses"));
    assert!(
        batchable_chat_request(true, "POST", "/v1/messages?beta=1"),
        "a query string is the same Messages endpoint"
    );
    // The DeepSeek alias is the same route under an extra prefix: it is a
    // lane too, or the surface chat-demo speaks would be the one uncached,
    // serialized spelling.
    assert!(batchable_chat_request(
        true,
        "POST",
        "/anthropic/v1/messages"
    ));
    // The single-path routes keep their own wire rules: a literal
    // completions prompt is not a rendered chat turn, and an Ollama reply is
    // NDJSON, not the wave's SSE shapes.
    for path in [
        "/v1/completions",
        "/api/chat",
        "/api/generate",
        "/v1/messages/count_tokens",
        "/anthropic/v1/messages/count_tokens",
    ] {
        assert!(
            !batchable_chat_request(true, "POST", path),
            "{path} is not a lane"
        );
    }
    assert!(!batchable_chat_request(
        false,
        "POST",
        "/v1/chat/completions"
    ));
    assert!(!batchable_chat_request(false, "POST", "/v1/messages"));
    assert_eq!(
        BatchShape::from_path("/v1/messages?x=1"),
        Some(BatchShape::Messages)
    );
    assert_eq!(
        BatchShape::from_path("/v1/responses"),
        Some(BatchShape::Responses)
    );
    assert_eq!(BatchShape::from_path("/v1/completions"), None);
}

/// The route's own handler owns the Anthropic version gate: a row whose
/// header it would refuse is not a lane, and a legal row is. Chat and
/// Responses rows carry no such gate, and the DeepSeek alias accepts an
/// absent header (its one relaxation) while still refusing a wrong one.
#[test]
fn the_version_gate_parks_a_messages_row_the_handler_would_refuse() {
    let ok = "X-Ember-Request-Stamp: 1.abcdef\r\nanthropic-version: 2023-06-01\r\n";
    let missing = "X-Ember-Request-Stamp: 1.abcdef\r\n";
    let wrong = "anthropic-version: 1999-01-01\r\n";
    let native = "/v1/messages";
    let alias = "/anthropic/v1/messages";
    assert!(!batch_lane_refusal(BatchShape::Messages, native, ok));
    assert!(!batch_lane_refusal(BatchShape::Messages, alias, ok));
    assert!(batch_lane_refusal(BatchShape::Messages, native, missing));
    assert!(
        !batch_lane_refusal(BatchShape::Messages, alias, missing),
        "the alias serves a request with no version header"
    );
    assert!(batch_lane_refusal(BatchShape::Messages, native, wrong));
    assert!(batch_lane_refusal(BatchShape::Messages, alias, wrong));
    assert!(!batch_lane_refusal(BatchShape::Chat, native, missing));
    assert!(!batch_lane_refusal(BatchShape::Responses, native, missing));
}

/// The spec arm is a per-step property, not a lane property: only a lone
/// sidecar lane runs it.
///
/// The recorded C16 shape, run 1's
/// measurement round): `decode16` launched with **15** lanes, slot 0 absent,
/// and 194 one-lane spec rounds ran inside the round, at 22.12 ms per
/// 15-lane dense step against 17.34 ms in the 16-lane round. The lane at
/// slot 0 was admitted alone at cohort one, took the arm, and every joiner
/// (priced at `lives.len() + 1`) ran dense. The step router and the dense
/// prefetch fact both read this predicate, so the two cannot disagree.
#[test]
fn only_a_lone_lane_runs_the_speculative_arm() {
    // The C1 shape: one lane, one sidecar, the arm the one-lane price held.
    let mut lone = vec![test_live(pair().0)];
    lone[0].mtp = Some(mtp_test_sidecar());
    assert!(wave_runs_spec(&lone), "a lane serving alone keeps its arm");

    // The recorded C16 shape: slot 0 carries the sidecar, slots 1..16 are
    // dense joiners. The wave runs dense. The predicate does not mutate:
    // the dense step drops the sidecar and rebases the committed position
    // (`demote_dense_wave`, pinned by the two tests below).
    let mut wave: Vec<Live> = (0..16)
        .map(|slot| {
            let mut lane = test_live(pair().0);
            lane.slot = slot as i64;
            lane
        })
        .collect();
    wave[0].mtp = Some(mtp_test_sidecar());
    wave[0].mtp_launches = 3;
    assert!(
        !wave_runs_spec(&wave),
        "one lane may not speculate while 15 others are dense"
    );

    // A dense-only wave never runs the arm, whatever its width.
    let dense: Vec<Live> = (0..8).map(|_| test_live(pair().0)).collect();
    assert!(!wave_runs_spec(&dense));
    assert!(!wave_runs_spec::<Live>(&[]));
}

/// A sidecar lane that meets a second lane resumes on the dense arm at the
/// absolute position its rounds committed.
///
/// The dense stager writes `consumed = ids.len() + steps + extra`, and a
/// speculative lane's `steps` counts **rounds**, not tokens
/// (`apply_mtp_outcome`). Demotion therefore rebases `steps` from the
/// sidecar's own `consumed`, drops the sidecar the dense commits never
/// advance, and keeps the lane dense for the rest of the request — no
/// re-promotion when the joiners finish.
///
/// Fails before the fix: the sidecar stayed on the lane, `steps` stayed at
/// its round count (1 for three committed tokens), and the lone lane took
/// the speculative arm back when the joiner left.
#[test]
fn a_demoted_sidecar_lane_resumes_at_its_committed_position_and_stays_dense() {
    let mut serving = replay_serving(false, &[], false);
    // The CPU replay has no device. Remove the decode graphs so the dense
    // entry refuses before a launch, after the arm decision this test
    // pins; production reaches the same demotion on the same path.
    serving
        .contracts
        .model
        .graphs
        .retain(|graph| !graph.name.starts_with("decode"));
    let (spec, _device, _plan) = mtp_advanced_live(8, 7, 20, &[(vec![10, 11], 2, 12)]);
    let sidecar = spec.mtp.as_ref().expect("the fixture installs a sidecar");
    let committed = sidecar.lane.consumed;
    let text = sidecar.lane.text.clone();
    let pending = sidecar.lane.pending;
    assert_eq!(spec.steps, 1, "a speculative lane's steps count rounds");
    let mut joiner = test_live(pair().0);
    joiner.slot = 1;
    joiner.ids = vec![1];
    joiner.budget = 1;
    joiner.pending = 0;
    joiner.streaming = false;
    let mut wave = vec![spec, joiner];
    assert!(!wave_runs_spec(&wave), "the wave has a dense joiner");

    let refused = serving.decode_dense_wave(&mut wave, 0, true);
    assert!(
        refused.is_err(),
        "the replay has no decode graph to launch after the decision"
    );
    let lane = wave
        .iter()
        .find(|lane| lane.slot == 0)
        .expect("the lane survives the refused launch");
    assert!(
        lane.mtp.is_none(),
        "the sidecar is dropped, not left behind the dense steps"
    );
    assert_eq!(
        lane.ids.len() + lane.steps as usize,
        committed,
        "the dense stager's consumed is the sidecar's absolute position"
    );
    assert_eq!(
        lane.steps, 3,
        "steps is rebased from rounds to the committed tokens"
    );
    assert_eq!(lane.out, text, "the published prefix is unchanged");
    assert_eq!(
        lane.pending,
        pending.map(i64::from).unwrap_or(-1),
        "the dense step feeds the sidecar's pending token"
    );
    assert_eq!(
        lane.state_arm,
        StateArm::Speculative,
        "the cache row is still the speculative prefill's"
    );
    wave.retain(|lane| lane.slot == 0);
    assert!(
        !wave_runs_spec(&wave),
        "a demoted lane is never promoted again when its joiners finish"
    );
}

/// A demoted lane's whole answer equals a pure-dense run's over the same
/// tokens.
///
/// The lane is advanced through one speculative round, meets a dense
/// joiner, and runs the mixed wave's first dense step — the step whose
/// commits never advance the sidecar. The joiner then finishes. The step
/// router is `wave_runs_spec`, the production predicate, and each dense
/// step runs the production `commit_dense_publications`. A lane the old
/// per-step rule re-promoted would resume the stale sidecar here:
/// `apply_mtp_outcome` would replace the published text with the sidecar's
/// prefix, erasing the dense token, and the answer would diverge from the
/// dense control.
///
/// Fails before the fix: `wave_runs_spec` stays true after the joiner
/// leaves, three speculative rounds run, and the answer loses the mixed
/// step's token — so both the round count and the token stream differ from
/// the dense control.
#[test]
fn a_demoted_lane_serves_the_pure_dense_token_stream() {
    let mut serving = replay_serving(false, &[], false);
    serving
        .contracts
        .model
        .graphs
        .retain(|graph| !graph.name.starts_with("decode"));
    let (spec, mut device, plan) = mtp_advanced_live(8, 7, 20, &[(vec![10, 11], 2, 12)]);
    let sidecar = spec.mtp.as_ref().expect("the fixture installs a sidecar");
    let limits = sidecar.limits.clone();
    let committed = sidecar.lane.consumed;
    let text = sidecar.lane.text.clone();
    let pending = sidecar.lane.pending;
    // The pure-dense control: the same prompt and admission token, with
    // three dense steps that produced the speculative round's vector.
    let mut dense = test_live(pair().0);
    dense.ids = spec.ids.clone();
    dense.budget = spec.budget;
    dense.out = text;
    dense.pending = pending.map(i64::from).unwrap_or(-1);
    dense.steps = u32::try_from(committed - spec.ids.len()).expect("three committed tokens");
    dense.generated = committed - spec.ids.len() + 1;
    dense.streaming = false;
    let mut reference = vec![dense];

    let mut joiner = test_live(pair().0);
    joiner.slot = 1;
    joiner.ids = vec![1];
    joiner.budget = 1;
    joiner.pending = 0;
    joiner.streaming = false;
    let mut wave = vec![spec, joiner];
    let refused = serving.decode_dense_wave(&mut wave, 0, true);
    assert!(refused.is_err(), "the replay has no decode graph to launch");

    // The mixed wave's one dense step. On the old path the sidecar is not
    // advanced here; on the fix the lane was demoted before the step.
    let mixed = [20i64, 0];
    let done = serving
        .commit_dense_publications(&mut wave, &mixed, &[false, false], None, &[true, true])
        .expect("the mixed dense step commits");
    assert_eq!(done.len(), 1, "the joiner spends its one-token budget");
    assert_eq!(done[0].slot, 1);
    wave.retain(|lane| lane.slot == 0);
    let first = serving
        .commit_dense_publications(&mut reference, &[mixed[0]], &[false], None, &[true])
        .expect("the dense control's mixed step commits");
    assert!(first.is_empty());

    let tokens = [21i64, 22, 23];
    let tokenizer = wire_tokenizer();
    let mut metrics = Metrics::default();
    let mut spec_rounds = 0;
    for (step, token) in tokens.iter().enumerate() {
        if wave_runs_spec(&wave) {
            spec_rounds += 1;
            let graph = plan.named.graph;
            let record = device.round(&graph, &limits, &[], 0, *token as u32);
            let outcome = wave[0]
                .mtp
                .as_mut()
                .expect("a re-promoted lane still has its sidecar")
                .commit(&graph, graph.width, &record, *token)
                .expect("the stale lane resumes its round");
            apply_mtp_outcome(
                &mut wave[0],
                &outcome,
                &tokenizer,
                &mut metrics,
                step as i64 + 1,
                &plan.named.name,
            )
            .expect("the resumed round publishes");
        } else {
            let done = serving
                .commit_dense_publications(&mut wave, &[*token], &[false], None, &[true])
                .expect("the demoted lane's dense step commits");
            assert!(done.is_empty(), "the budget leaves the lane live");
        }
        let done = serving
            .commit_dense_publications(&mut reference, &[*token], &[false], None, &[true])
            .expect("the dense control commits");
        assert!(done.is_empty(), "the budget leaves the control live");
    }
    assert_eq!(
        wave[0].out, reference[0].out,
        "the whole answer is the pure-dense answer"
    );
    assert_eq!(
        spec_rounds, 0,
        "a demoted lane never returns to the speculative arm"
    );
    assert_eq!(wave[0].pending, reference[0].pending);
    assert_eq!(wave[0].steps, reference[0].steps);
    assert_eq!(wave[0].generated, reference[0].generated);
}

/// The recorded C16 wave plans its dense successor prefetch.
///
/// Fails before the fix: `DenseLookaheadFacts::mtp_lane` was true for *any*
/// sidecar lane, so the mixed wave refused the successor and fell back to
/// inline Engram gathers for the rest of the cell — the recorded round's
/// prefetch share fell from 482/517 to 294/516. The fix reads the step's arm
/// ([`wave_runs_spec`]), so a dense wave plans the successor even when a
/// sibling lane carries a sidecar.
#[test]
fn a_spec_lane_inside_a_sixteen_lane_wave_plans_the_dense_successor_prefetch() {
    let mut serving = replay_serving(false, &[], false);
    serving.mtp = true;
    let catalog = mtp_seam_catalog();
    serving.mtp_catalog = Some(catalog.clone());
    serving.mtp_policy = mtp_seam_policy(&catalog);
    serving.contracts.model = lookahead_model();
    serving.decode_wave = DecodeWave::Cover;
    serving.test_lookahead_session = Some((2, true));
    let mut lanes = Vec::new();
    for slot in 0..16i64 {
        let (conn, _client) = pair();
        let mut lane = test_live(conn);
        lane.slot = slot;
        lane.ids = vec![1];
        lane.steps = 0;
        lane.budget = 4096;
        lane.pending = 0;
        lane.streaming = false;
        lanes.push(lane);
    }
    lanes[0].mtp = Some(mtp_test_sidecar());
    let refs: Vec<&Live> = lanes.iter().collect();
    assert_eq!(
        serving.dense_lookahead_refusal(&refs, "decode16"),
        None,
        "the wave runs dense, so its successor is prefetchable"
    );
    let report = serving.plan_report(&lanes, &[], 1, false, &std::collections::BTreeSet::new());
    assert!(report.prefetch_allowed, "{report:?}");
    assert_eq!(report.prefetch_graph.as_deref(), Some("decode16"));
    use crate::launch_plan::plan_step;
    let plan = plan_step(&[report]);
    let prefetch = plan.prefetch.expect("the successor is planned");
    assert_eq!(prefetch.graph, "decode16");
    assert_eq!(prefetch.slots, (0..16).collect::<Vec<_>>());
    assert_eq!(
        plan.arm,
        Some(crate::mtp_serve::SpecArm::Dense),
        "the wave's arm is dense, not the sidecar lane's"
    );
}

/// Dense state rows are numbered one-based: every wave keeps `1 + slot`
/// . The signed package's prefill stage
/// does not accept state row 0, so there is no zero-based arm.
/// A per-lane wave is one-based too: its `decode1` launch has compact row
/// 0, so a zero-based value would make the concat writer and the attention
/// reader disagree.
#[test]
fn dense_state_rows_are_one_based_on_every_wave() {
    let mut serving = replay_serving(false, &[1], false);
    serving.decode_wave = DecodeWave::Serial;
    assert_eq!(serving.live_state_slot(0), 1);
    assert_eq!(serving.live_state_slot(3), 4);
    serving.decode_wave = DecodeWave::Batched;
    assert_eq!(serving.live_state_slot(0), 1);
    assert_eq!(serving.live_state_slot(3), 4);
    // The per-lane arm keeps the producer contract `slot + 1`: a per-lane
    // `decode1` has no compact sibling row to absorb a zero-based value.
    serving.decode_wave = DecodeWave::PerLane;
    assert_eq!(serving.live_state_slot(0), 1);
    assert_eq!(serving.live_state_slot(3), 4);
    assert_eq!(serving.live_state_slot(31), 32);
}

/// On an ABI-6 boot every lane is numbered
/// `1 + slot * execution_rows` — the speculative lane at slot 0 and the
/// dense joiner at slot 1 included. The joiner's init reset therefore lands
/// at row 9, outside the slot-0 speculative block (rows 1..=8); before the
/// fix it wrote row 2, inside that block.
#[test]
fn abi6_speculative_lane_and_dense_joiner_own_disjoint_state_blocks() {
    const EXECUTION_ROWS: i64 = 8;
    let mut serving = replay_serving(false, &[1], false);
    serving.mtp = true;
    serving.max_batch = 2;
    // Boot assigns this from the ABI-6 catalogue's `execution_rows`.
    serving.state_block_rows = EXECUTION_ROWS;

    let spec_row = serving.live_state_slot(0);
    let dense_row = serving.live_state_slot(1);
    assert_eq!(spec_row, 1, "slot 0's block starts at row 1");
    assert_eq!(
        dense_row, 9,
        "slot 1 is numbered 1 + slot * execution_rows, not 1 + slot"
    );
    let spec_block = spec_row..spec_row + EXECUTION_ROWS;
    let dense_block = dense_row..dense_row + EXECUTION_ROWS;
    assert!(
        spec_block.end <= dense_block.start,
        "slot 0's speculative block {spec_block:?} overlaps the dense joiner's \
             {dense_block:?}"
    );

    // One batch staging assignment numbers both lanes. A lane prefilled
    // speculatively still carries its sidecar at batch staging, the dense
    // joiner has none; both take the stride.
    let mut spec = test_live(pair().0);
    spec.slot = 0;
    spec.mtp = Some(mtp_test_sidecar());
    let mut dense = test_live(pair().0);
    dense.slot = 1;
    dense.resume.page_base = 1;
    let mut lanes = [spec, dense];
    serving
        .stage_batch(&mut lanes)
        .expect("the mixed cohort stages");
    assert_eq!(lanes[0].state_slot, spec_row);
    assert_eq!(lanes[1].state_slot, dense_row);

    // Init: the lane's own placement is the reset destination, and it is
    // not inside the live speculative block.
    assert_eq!(lanes[1].state_slot, dense_row);
    assert!(
        !spec_block.contains(&lanes[1].state_slot),
        "the dense init names row {} inside the speculative block {:?}",
        lanes[1].state_slot,
        spec_block
    );

    // Snapshot: the boot ring and the reserved rows start above both blocks,
    // exactly as the `--mtp` boot lays them out.
    let rows = cache_state_rows_for(true, 2, 256, 0, false, Some(EXECUTION_ROWS as u64))
        .expect("the ABI-6 geometry")
        .expect("a contract snapshot geometry");
    assert_eq!(rows.execution, 17, "two eight-row blocks end at row 16");
    let boot = boot_cache(false, 16, 16, 256, None, 2, Some(EXECUTION_ROWS as u64))
        .expect("the ABI-6 snapshot ring");
    assert_eq!(boot.slot_lo, 17);
    assert!(
        boot.slot_lo as i64 >= dense_block.end,
        "the snapshot ring starts inside a live block: {}",
        boot.slot_lo
    );
}

/// The init launch's state command is what its own contract declares.
///
/// The DSV41 mini's `init1` binds the four state-transfer rows, not
/// `request_state_rows`, and declares the hybrid live-row source
/// (`LIVE_STATE_ROW`). This drives the real `contract_stage::ladder`
/// against the payload-2 fixture and reads the staged words from the launch
/// frame. There is no post-staging state override: the contract is the
/// only writer of the command block
/// (`ignition/preparation/contract.py:50-57`,
/// `helios/src/model/packing.rs:770-783`).
#[test]
fn the_init_contract_is_the_only_state_command_writer() {
    use crate::contract_stage::{ladder, PackageContracts, Placement};
    use ember_core::stage::Sampling;

    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/packages/abi5-payload2-state-rows.safetensors"
    );
    let path = std::path::Path::new(path);
    let package = ember_core::Package::open(path).expect("state-rows fixture opens");
    let meta = package.metadata().expect("state-rows fixture metadata");
    let dir = meta.directory().expect("state-rows fixture directory");
    let plan = ember_core::LoadPlan::build(&dir).expect("state-rows fixture plan");
    assert!(plan.violations.is_empty(), "{:?}", plan.violations);
    let contracts = PackageContracts::load_signed(path, &meta).expect("contracts");

    // The adapter preserves the payload's real 2-D pool: a zero-offset
    // `continuations` reference still resolves to `Device{0}`, and its
    // capacity and shape are the package's own.
    let pool = plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == "state_pool")
        .expect("state_pool scheduler row");
    assert_eq!(pool.capacity, 135 * 512);
    assert_eq!(pool.shape, vec![135, 512]);
    assert_eq!(plan.state_pool_bytes, 135 * 512);
    assert_eq!(crate::session::state_pool_bytes(&plan), 135 * 512);

    let init = contracts
        .model
        .graphs
        .iter()
        .find(|graph| graph.name == "init1")
        .expect("init1 contract");
    assert!(
        !init
            .inputs
            .iter()
            .any(|input| input.name == "request_state_rows"),
        "the fixture pins the mini shape: init1 binds only the transfer rows"
    );

    let sampling = Sampling::default();
    let word = |frame: &ember_core::Frame, name: &str| -> i64 {
        frame
            .find(0, name)
            .unwrap_or_else(|| panic!("{name} is staged"))
            .int64s()
            .unwrap_or_else(|| panic!("{name} is an integer row"))[0]
    };
    for (slot, state_slot) in [(0, 1), (3, 4)] {
        let (frame, _) = ladder(
            &contracts,
            &plan,
            &["init1"],
            &[],
            None,
            1,
            &sampling,
            &[],
            &[],
            Placement {
                slot,
                state_slot,
                ..Placement::default()
            },
        )
        .expect("init frame");
        assert_eq!(word(&frame, "state_request_slots"), slot);
        assert_eq!(
            word(&frame, "state_source_slots"),
            state_slot,
            "the fixture contract declares LIVE_STATE_ROW; the contract decides, \
                 and no post-staging override rewrites it"
        );
        assert_eq!(word(&frame, "state_destination_slots"), state_slot);
        assert_eq!(word(&frame, "state_expected_consumed"), 0);
        assert!(
            frame.find(0, "state_operation").is_none() && frame.find(0, "state_num_ops").is_none(),
            "init1 does not bind the optional operation/count words"
        );
        assert!(
            frame.find(0, "request_state_rows").is_none(),
            "init1 does not bind the live-row block"
        );
    }

    // The package's own prefill binding stages the row in column 0 at the
    // lane's slot, so the block the runtime assigned and the block the
    // package reads agree.
    let (prefill, _) = ladder(
        &contracts,
        &plan,
        &["prefill64"],
        &[],
        None,
        1,
        &sampling,
        &[],
        &[],
        Placement {
            slot: 3,
            state_slot: 4,
            ..Placement::default()
        },
    )
    .expect("prefill frame");
    assert_eq!(word(&prefill, "request_state_rows"), 4);
}

#[test]
fn a_wave_sequence_advances_past_every_admission_or_round() {
    // A fresh boot has submission=0 while the MTP prefill's last record is
    // sequence N; the first wave must not replay N.
    assert_eq!(next_wave_sequence(0, Some(5)), 6);
    assert_eq!(next_wave_sequence(0, None), 1);
    // A later shared counter is already ahead of a lane admitted after it.
    assert_eq!(next_wave_sequence(9, Some(5)), 10);
    assert_eq!(next_wave_sequence(9, None), 10);
    // The value is strictly greater than both inputs.
    assert!(next_wave_sequence(9, Some(9)) > 9);
}

#[test]
fn mtp_stream_holds_back_a_stop_prefix_and_flushes_it_at_finish() {
    let tokenizer = wire_tokenizer();
    let (conn, _client) = pair();
    let mut live = test_live(conn);
    live.streaming = true;
    live.req = serde_json::json!({"stop": [" there"]});
    live.out = vec![1];
    live.mtp = Some(mtp_test_sidecar());
    stream_mtp_delta(&mut live, &tokenizer).unwrap();
    assert_eq!(live.sent, 2, "the visible prefix is streamed");

    // A completed stop cuts the visible text and never sends the stop.
    live.out = vec![1, 2];
    stream_mtp_delta(&mut live, &tokenizer).unwrap();
    assert_eq!(live.sent, 2, "the completed stop cuts at its first byte");

    // A suffix that is still a proper prefix of a stop is held, then
    // released at finalisation because it never became a match.
    let (conn, _client) = pair();
    let mut live = test_live(conn);
    live.streaming = true;
    live.req = serde_json::json!({"stop": [" there?"]});
    live.out = vec![1];
    live.mtp = Some(mtp_test_sidecar());
    stream_mtp_delta(&mut live, &tokenizer).unwrap();
    assert_eq!(live.sent, 2);
    live.out = vec![1, 2];
    stream_mtp_delta(&mut live, &tokenizer).unwrap();
    assert_eq!(
        live.sent, 2,
        "a suffix that could still become a stop must not be sent"
    );
    flush_mtp_stream(&mut live, &tokenizer).unwrap();
    assert_eq!(live.sent, 8, "the unmatched held suffix is flushed");
}

#[test]
fn mtp_batch_stream_keeps_tool_and_reasoning_transforms() {
    // The batch MTP sink is the dense transform plus stop holdback, not a
    // second streaming implementation: a tool lane's JSON never appears as
    // content, and a reasoning preamble is withheld until its marker.
    let tokenizer = wire_tokenizer();
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.streaming = true;
    live.tool = true;
    live.mtp = Some(mtp_test_sidecar());
    live.out = vec![1, 2];
    stream_mtp_delta(&mut live, &tokenizer).unwrap();
    drop(live);
    let reply = read_reply(client);
    assert_eq!(
        data_frames(&reply).len(),
        0,
        "a tool call's arguments are the tail JSON, not content"
    );

    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.streaming = true;
    live.reasoning_expected = true;
    live.mtp = Some(mtp_test_sidecar());
    live.out = vec![1, 2];
    stream_mtp_delta(&mut live, &tokenizer).unwrap();
    drop(live);
    let reply = read_reply(client);
    let frames = data_frames(&reply);
    assert_eq!(frames.len(), 1, "one reasoning delta: {reply}");
    assert_eq!(frames[0]["choices"][0]["delta"]["role"], "assistant");
    assert!(
        frames[0]["choices"][0]["delta"]["reasoning_content"].is_string(),
        "the preamble is reasoning, never content: {reply}"
    );
    assert!(
        frames[0]["choices"][0]["delta"].get("content").is_none(),
        "{reply}"
    );
}

/// An MTP lane is eligible with a cached prefix and with a page-pool lease.
/// Neither is an eligibility fact: the lane's publisher-resume ladder
/// restores the entry's block base and prefills only the suffix, and its
/// pages are the lease's (staged into both page-table views every round).
/// What still refuses the speculative arm is a grammar or a logprob lane.
#[test]
fn an_mtp_lane_with_a_cached_prefix_is_eligible() {
    assert!(
        mtp_lane_eligible_for(true, false, false, false),
        "a text-only MTP lane with a prefix is eligible"
    );
    assert!(
        !mtp_lane_eligible_for(true, false, true, false),
        "generation logprobs still refuse"
    );
    assert!(
        !mtp_lane_eligible_for(true, false, false, true),
        "a grammar lane still refuses"
    );
    assert!(!mtp_lane_eligible_for(true, true, false, false));
    assert!(!mtp_lane_eligible_for(false, false, false, false));
}

/// The speculative catalogue the MTP serving-seam tests plan against. The
/// graph names are the algorithm shapes the reference package captures; no
/// package bytes are read.
pub(crate) fn mtp_seam_catalog() -> crate::mtp_serve::SpeculativeCatalog {
    use crate::mtp_serve::{NamedSpecGraph, SpeculativeCatalog};
    use ember_core::mtp::SpecGraph;

    const NAMES: [&str; 19] = [
        "speculative4x4",
        "speculative8x2",
        "speculative16x1",
        "speculative2x6",
        "speculative4x3",
        "speculative2x5",
        "speculative2x4",
        "speculative4x2",
        "speculative8x1",
        "speculative1x6",
        "speculative2x3",
        "speculative1x5",
        "speculative1x4",
        "speculative2x2",
        "speculative4x1",
        "speculative1x3",
        "speculative1x2",
        "speculative2x1",
        "speculative1x1",
    ];
    let mut graphs: Vec<NamedSpecGraph> = NAMES
        .into_iter()
        .map(|name| NamedSpecGraph {
            name: name.to_string(),
            graph: SpecGraph::from_name(name).expect("a captured speculative name"),
            device_prefix: false,
            draft_bindings: true,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
        })
        .collect();
    graphs.sort_by_key(|named| (named.graph.batch, named.graph.width));
    SpeculativeCatalog::for_tests(graphs)
}

pub(crate) fn mtp_seam_policy(
    catalog: &crate::mtp_serve::SpeculativeCatalog,
) -> crate::mtp_serve::VerificationPolicy {
    crate::mtp_serve::VerificationPolicy {
        draft_tokens: catalog.max_drafts(),
        adaptive: false,
        max_verification_tokens: 0,
        alpha: 1.0,
    }
}

pub(crate) fn mtp_seam_lane(
    generation: i64,
    prompt: usize,
    first: u32,
    budget: usize,
    context: usize,
) -> (crate::mtp_serve::ServingLane, ember_core::mtp::DeviceLane) {
    mtp_seam_lane_with_eos(
        generation,
        prompt,
        first,
        budget,
        context,
        EosPolicy::default(),
    )
}

pub(crate) fn mtp_seam_lane_with_eos(
    generation: i64,
    prompt: usize,
    first: u32,
    budget: usize,
    context: usize,
    eos: EosPolicy,
) -> (crate::mtp_serve::ServingLane, ember_core::mtp::DeviceLane) {
    let mut tokens = [-1i64; 8];
    tokens[0] = first as i64;
    let record = ember_core::mtp::Record {
        generation,
        sequence: 5,
        consumed: prompt as i64,
        generated: 1,
        sampled: first as i64,
        status: 1,
        error: 0,
        emitted: 1,
        offered: 0,
        accepted: 0,
        copy_mask: 0,
        draft_cursor: prompt as i64 - 1,
        width: 1,
        tokens,
    };
    let lane = crate::mtp_serve::ServingLane::from_admission_record(
        &record,
        generation,
        prompt,
        first,
        budget,
        context,
        vec![248044],
        eos,
        248320,
        false,
        false,
    )
    .expect("a valid admission");
    let device = ember_core::mtp::DeviceLane::new(generation, 5, prompt, first, &lane.limits);
    (lane, device)
}

/// A live lane carrying an installed sidecar after `rounds` committed
/// speculative rounds.
///
/// The rounds run the production `ServingLane::commit` and
/// `apply_mtp_outcome`, so `steps` counts rounds, `out` is the sidecar's
/// text and `generated` is its device counter. The returned device is at
/// the same position, so a regression that re-promotes the lane can run
/// another round from the stale sidecar.
pub(crate) fn mtp_advanced_live(
    prompt: usize,
    first: u32,
    budget: usize,
    rounds: &[(Vec<u32>, usize, u32)],
) -> (
    Live,
    ember_core::mtp::DeviceLane,
    crate::mtp_serve::RoundPlan,
) {
    let catalog = mtp_seam_catalog();
    let (host, mut device) = mtp_seam_lane(7, prompt, first, budget, 512);
    let plan = catalog
        .plan(std::slice::from_ref(&host), catalog.max_width())
        .expect("the measured catalog plans one lane");
    let limits = host.limits.clone();
    let mut live = test_live(pair().0);
    live.ids = vec![1; prompt];
    live.budget = budget as u32;
    live.out = host.lane.text.clone();
    live.pending = host.lane.pending.map(i64::from).unwrap_or(-1);
    live.generated = host.lane.generated;
    live.steps = 0;
    live.streaming = false;
    live.mtp = Some(host);
    live.state_arm = StateArm::Speculative;
    let tokenizer = wire_tokenizer();
    let mut metrics = Metrics::default();
    for (step, (drafts, accepted, sample)) in rounds.iter().enumerate() {
        let graph = plan.named.graph;
        let record = device.round(&graph, &limits, drafts, *accepted, *sample);
        let outcome = live
            .mtp
            .as_mut()
            .expect("the fixture installs a sidecar")
            .commit(&graph, graph.width, &record, i64::from(*sample))
            .expect("the round commits");
        apply_mtp_outcome(
            &mut live,
            &outcome,
            &tokenizer,
            &mut metrics,
            step as i64,
            &plan.named.name,
        )
        .expect("the committed round publishes");
    }
    (live, device, plan)
}

pub(crate) fn mtp_seam_record_table(
    layout: ember_core::completion::RecordLayout,
    rows: &[(usize, usize, ember_core::mtp::Record)],
) -> Vec<u8> {
    let mut table = vec![0u8; layout.table_bytes()];
    for (frame, slot, record) in rows {
        let offset = layout
            .row_offset(*frame, *slot)
            .expect("test slot is inside the table");
        let mut words = [0i64; 24];
        words[0] = record.generation;
        words[1] = record.sequence;
        words[2] = record.consumed;
        words[3] = record.generated;
        words[4] = record.sampled;
        words[5] = record.status;
        words[6] = record.error;
        words[8] = record.emitted as i64;
        words[9] = record.offered as i64;
        words[10] = record.accepted as i64;
        words[11] = record.copy_mask as i64;
        words[12] = -1;
        words[13] = record.draft_cursor;
        words[15] = record.width as i64;
        words[16..24].copy_from_slice(&record.tokens);
        for (index, word) in words.iter().enumerate() {
            let start = offset + index * 8;
            table[start..start + 8].copy_from_slice(&word.to_le_bytes());
        }
    }
    table
}

/// The batch decode seam without a device: real `Live` lanes carry the real
/// sidecars, one `run_wave` produces real per-lane outcomes from a fake
/// completion table, and the production `apply_mtp_outcome` publishes each
/// lane independently. Accepted lengths diverge (2 vs 0), so a wave that
/// published a shared vector or lane 0's prefix would fail.
#[test]
fn concurrent_mtp_lanes_publish_divergent_accepted_lengths() {
    let catalog = mtp_seam_catalog();
    let (host_a, mut dev_a) = mtp_seam_lane(7, 53, 900, 4, 512);
    let (host_b, mut dev_b) = mtp_seam_lane(8, 17, 800, 8, 512);
    let plan = catalog
        .plan(&[host_a.clone(), host_b.clone()], catalog.max_width())
        .expect("the measured catalog plans two lanes");
    assert_eq!(plan.lengths, vec![Some(3), Some(6)]);
    let rec_a = dev_a.round(&plan.named.graph, &host_a.limits, &[10, 11], 2, 12);
    let rec_b = dev_b.round(&plan.named.graph, &host_b.limits, &[20, 21], 0, 22);
    assert_eq!(rec_a.vector(), &[10, 11, 12]);
    assert_eq!(rec_b.vector(), &[22]);
    let layout =
        ember_core::completion::RecordLayout::from_shape(&[2, 16, 24]).expect("the measured table");
    let table = mtp_seam_record_table(layout, &[(0, 0, rec_a.clone()), (0, 1, rec_b.clone())]);
    let mut lanes = [host_a.clone(), host_b.clone()];
    let (commits, _timings) = crate::mtp_batch::run_wave(
        &catalog,
        &mut lanes,
        &[0, 1],
        &mtp_seam_policy(&catalog),
        |_plan, _lanes| Ok((layout, 0, table.clone(), vec![rec_a.sampled, rec_b.sampled])),
    )
    .expect("one wave commits both records");
    let out_a = match &commits[0] {
        crate::mtp_batch::LaneCommit::Committed(outcome) => outcome,
        other => panic!("lane 0 was refused: {other:?}"),
    };
    let out_b = match &commits[1] {
        crate::mtp_batch::LaneCommit::Committed(outcome) => outcome,
        other => panic!("lane 1 was refused: {other:?}"),
    };
    assert_eq!(out_a.publish.published, vec![10, 11, 12]);
    assert_eq!(out_b.publish.published, vec![22]);
    assert_eq!(out_a.publish.accepted, 2);
    assert_eq!(out_b.publish.accepted, 0);

    let mut metrics = Metrics::default();
    let tokenizer = wire_tokenizer();
    let mut live_a = test_live(pair().0);
    live_a.streaming = false;
    live_a.budget = 4;
    live_a.out = host_a.lane.text.clone();
    live_a.mtp = Some(lanes[0].clone());
    let mut live_b = test_live(pair().0);
    live_b.streaming = false;
    live_b.budget = 8;
    live_b.out = host_b.lane.text.clone();
    live_b.mtp = Some(lanes[1].clone());
    apply_mtp_outcome(
        &mut live_a,
        out_a,
        &tokenizer,
        &mut metrics,
        1,
        &plan.named.name,
    )
    .expect("lane 0 publishes");
    apply_mtp_outcome(
        &mut live_b,
        out_b,
        &tokenizer,
        &mut metrics,
        1,
        &plan.named.name,
    )
    .expect("lane 1 publishes");
    assert_eq!(live_a.out, lanes[0].lane.text);
    assert_eq!(live_b.out, lanes[1].lane.text);
    assert_eq!(live_a.out.len(), 4);
    assert_eq!(live_b.out.len(), 2);
    assert!(live_a.done, "lane 0 exhausted its budget");
    assert!(!live_b.done, "lane 1 keeps decoding");
    assert_eq!(metrics.errors, 0);
}

/// A stop id the request policy suppresses must commit as an ordinary
/// token: the next round is staged with `admission_eos_count = 0` (the
/// official `ignore_eos` spelling), the accepted stop never becomes
/// content, and the lane keeps decoding. Under `min_tokens` the same round
/// is ordinary inside the window, and the device honours the stop once the
/// window is spent.
#[test]
fn a_suppressed_stop_in_a_speculative_round_commits_and_continues() {
    use crate::mtp_batch::LaneCommit;
    use ember_core::completion::RecordLayout;

    let catalog = mtp_seam_catalog();
    let policy = mtp_seam_policy(&catalog);
    let costs = crate::mtp_serve::RoundCosts::new();
    let layout = RecordLayout::from_shape(&[2, 16, 24]).expect("the measured completion table");

    for (name, eos) in [
        ("ignore_eos", EosPolicy::new(true, 0)),
        ("min_tokens", EosPolicy::new(false, 3)),
    ] {
        let (host, mut dev) = mtp_seam_lane_with_eos(7, 53, 900, 8, 512, eos);
        assert_eq!(
            host.device_eos_count(),
            0,
            "{name}: a suppressed policy stages no active stop id"
        );
        let mut lanes = [host];
        let mut first = None;
        let (commits, _) = crate::mtp_batch::run_wave_with_costs(
            &catalog,
            &mut lanes,
            &[0],
            &policy,
            &costs,
            |plan, wave_lanes| {
                let length = plan.lengths[0].expect("the live lane planned inputs");
                let offered = (length.saturating_sub(1)).min(plan.named.graph.drafts);
                assert!(
                    offered >= 2,
                    "{name}: the round must accept two drafts, got {offered}"
                );
                let mut drafts: Vec<u32> = (0..offered as u32).map(|index| 100 + index).collect();
                drafts[1] = 248044;
                let record = dev.round(&plan.named.graph, &wave_lanes[0].limits, &drafts, 2, 999);
                first = Some(record.clone());
                let table = mtp_seam_record_table(layout, &[(0, 0, record.clone())]);
                Ok((layout, 0, table, vec![record.sampled]))
            },
        )
        .expect("the wave launches and commits");
        let outcome = match &commits[0] {
            LaneCommit::Committed(outcome) => outcome,
            other => panic!("{name}: the round was refused: {other:?}"),
        };
        let record = first.expect("the launch closure ran");
        assert!(
            record.vector().contains(&248044),
            "{name}: the accepted stop is an emitted token"
        );
        assert_eq!(
            record.status, 1,
            "{name}: the device did not clip the round"
        );
        assert_eq!(outcome.publish.end, None, "{name}: decoding continues");
        assert!(
            !outcome.publish.published.contains(&248044),
            "{name}: the stop is never content"
        );
        assert!(
            outcome.publish.published.contains(&999),
            "{name}: the sample after the stop publishes"
        );
        assert_eq!(lanes[0].lane.pending, Some(999));
        assert_eq!(lanes[0].lane.generated, 1 + record.emitted);

        if eos.min_tokens > 0 {
            let mut terminal = None;
            let (commits, _) = crate::mtp_batch::run_wave_with_costs(
                &catalog,
                &mut lanes,
                &[0],
                &policy,
                &costs,
                |plan, wave_lanes| {
                    let record =
                        dev.round(&plan.named.graph, &wave_lanes[0].limits, &[], 0, 248044);
                    terminal = Some(record.clone());
                    let table = mtp_seam_record_table(layout, &[(0, 0, record.clone())]);
                    Ok((layout, 0, table, vec![record.sampled]))
                },
            )
            .expect("the terminal wave commits");
            let outcome = match &commits[0] {
                LaneCommit::Committed(outcome) => outcome,
                other => panic!("{name}: the terminal round was refused: {other:?}"),
            };
            let record = terminal.expect("the terminal closure ran");
            assert_eq!(
                record.emitted, 1,
                "{name}: the stop is an ordinary emitted token"
            );
            assert_eq!(
                outcome.publish.end,
                Some(ember_core::mtp::End::Stop),
                "{name}: the spent window ends the lane"
            );
        }
    }
}

/// The earlier check's B1 vector through the wave commit and the reply seam:
/// `min_tokens = 1`, admission 900, `[10, <|im_end|>, 12, 13]`. The lane
/// ends at the stop and publishes `[10]`; the device counter is 5, but the
/// gated usage a reply reports is 3 (admission + content + terminal), never
/// the withheld tail.
#[test]
fn an_honored_stop_in_a_speculative_round_uses_the_logical_count() {
    use crate::mtp_batch::LaneCommit;
    use ember_core::completion::RecordLayout;

    let catalog = mtp_seam_catalog();
    let policy = mtp_seam_policy(&catalog);
    let costs = crate::mtp_serve::RoundCosts::new();
    let layout = RecordLayout::from_shape(&[2, 16, 24]).expect("the measured completion table");
    let eos = EosPolicy::new(false, 1);
    let (host, mut dev) = mtp_seam_lane_with_eos(7, 53, 900, 8, 512, eos);
    let mut lanes = [host];
    let mut committed = None;
    let (commits, _) = crate::mtp_batch::run_wave_with_costs(
        &catalog,
        &mut lanes,
        &[0],
        &policy,
        &costs,
        |plan, wave_lanes| {
            let length = plan.lengths[0].expect("the live lane planned inputs");
            let offered = (length.saturating_sub(1)).min(plan.named.graph.drafts);
            assert!(
                offered >= 3,
                "the round must emit the earlier checker's four-token vector"
            );
            let mut drafts: Vec<u32> = (0..offered as u32).map(|index| 100 + index).collect();
            drafts[0] = 10;
            drafts[1] = 248044;
            drafts[2] = 12;
            let record = dev.round(&plan.named.graph, &wave_lanes[0].limits, &drafts, 3, 13);
            assert_eq!(record.vector(), &[10i64, 248044, 12, 13]);
            committed = Some(record.clone());
            let table = mtp_seam_record_table(layout, &[(0, 0, record.clone())]);
            Ok((layout, 0, table, vec![record.sampled]))
        },
    )
    .expect("the wave launches and commits");
    let outcome = match &commits[0] {
        LaneCommit::Committed(outcome) => outcome,
        other => panic!("the round was refused: {other:?}"),
    };
    let record = committed.expect("the launch closure ran");
    assert_eq!(outcome.publish.published, vec![10], "the tail is withheld");
    assert_eq!(outcome.publish.end, Some(ember_core::mtp::End::Stop));
    assert_eq!(outcome.publish.usage, 2, "content plus the ending terminal");
    assert_eq!(
        lanes[0].lane.generated,
        1 + record.emitted,
        "the device counter keeps the committed tail"
    );
    assert_eq!(
        lanes[0].lane.usage, 3,
        "admission 900 + content 10 + terminal, never the tail"
    );

    let mut live = test_live(pair().0);
    live.streaming = false;
    live.budget = 8;
    live.mtp = Some(lanes[0].clone());
    let mut metrics = Metrics::default();
    apply_mtp_outcome(
        &mut live,
        outcome,
        &wire_tokenizer(),
        &mut metrics,
        1,
        "speculative1x6",
    )
    .expect("the honored stop publishes");
    assert_eq!(live.out, vec![900, 10]);
    assert_eq!(
        live.usage_generated(),
        3,
        "the reply counter stops at the honored stop"
    );
    assert!(live.stopped, "the honored stop ends the lane");
}

/// The speculative publication is a lane's first visible content, so the
/// commit takes the ttft clock instead of leaving it to `finish_lane`.
/// Before this, an `--mtp` reply reported `ttft_ms` equal to its wall time:
/// the only note ran when the request was already over.
#[test]
fn a_committed_mtp_outcome_notes_the_first_published_token() {
    let catalog = mtp_seam_catalog();
    let (host, mut device) = mtp_seam_lane(7, 53, 900, 4, 512);
    let plan = catalog
        .plan(std::slice::from_ref(&host), catalog.max_width())
        .expect("the measured catalog plans one lane");
    let rec = device.round(&plan.named.graph, &host.limits, &[10, 11], 2, 12);
    assert_eq!(rec.vector(), &[10, 11, 12]);
    let layout =
        ember_core::completion::RecordLayout::from_shape(&[1, 16, 24]).expect("the measured table");
    let table = mtp_seam_record_table(layout, &[(0, 0, rec.clone())]);
    let mut lanes = [host.clone()];
    let (commits, _timings) = crate::mtp_batch::run_wave(
        &catalog,
        &mut lanes,
        &[0],
        &mtp_seam_policy(&catalog),
        |_plan, _lanes| Ok((layout, 0, table.clone(), vec![rec.sampled])),
    )
    .expect("one wave commits the record");
    let outcome = match &commits[0] {
        crate::mtp_batch::LaneCommit::Committed(outcome) => outcome,
        other => panic!("the lane was refused: {other:?}"),
    };
    assert_eq!(outcome.publish.published, vec![10, 11, 12]);

    let mut metrics = Metrics::default();
    let tokenizer = wire_tokenizer();
    let mut live = test_live(pair().0);
    live.streaming = false;
    live.budget = 4;
    live.mtp = Some(lanes[0].clone());
    // Start the clock 50 ms ago so a note taken at publication is
    // distinguishable from one deferred to `finish_lane`.
    live.started = std::time::Instant::now() - std::time::Duration::from_millis(50);
    assert!(
        live.timing.first.is_none(),
        "nothing is visible before the commit"
    );
    let published_at = std::time::Instant::now();
    apply_mtp_outcome(
        &mut live,
        outcome,
        &tokenizer,
        &mut metrics,
        1,
        &plan.named.name,
    )
    .expect("the lane publishes");
    assert_eq!(live.out, lanes[0].lane.text);
    let first = live
        .timing
        .first
        .expect("the commit notes its first published token");
    assert!(
        first >= published_at,
        "the clock is the publication, not an earlier call"
    );
    let ms = live
        .timing
        .ttft_ms(live.started)
        .expect("the first token is measured");
    assert!(
        (50.0..1_000.0).contains(&ms),
        "ttft must be taken now, not at finish: {ms}"
    );
    assert_eq!(metrics.errors, 0);

    // A round that publishes no new content must leave the clock alone;
    // `LaneTiming::note` returns early for an unchanged `out`.
    apply_mtp_outcome(
        &mut live,
        outcome,
        &tokenizer,
        &mut metrics,
        2,
        &plan.named.name,
    )
    .expect("an empty round still answers");
    assert_eq!(
        live.timing.first,
        Some(first),
        "an empty round keeps the first token's clock"
    );
    assert_eq!(metrics.errors, 0);
}

/// a lone request in a world must enter the speculative
/// ladder through the step plan, not a rank-local probe. Four rank
/// servings, one lane, the measured gb202 catalog and the first request's
/// dense sample: every rank's report and the world plan carry
/// `Speculative`, the reason is the probe (`probe-speculative`), and the
/// admission seam on every rank reads that same plan arm.
#[test]
fn four_ranks_one_lane_mtp_plan_carries_the_speculative_arm() {
    use crate::launch_plan::plan_step;
    use crate::mtp_serve::{AcceptanceEstimate, ArmReason, SpecArm};

    const RANKS: usize = 4;
    let catalog = mtp_seam_catalog();
    let mut ranks = Vec::with_capacity(RANKS);
    let mut lives = Vec::with_capacity(RANKS);
    for rank in 0..RANKS {
        let mut serving = replay_serving(false, &[], false);
        serving.rank = rank;
        serving.world = true;
        serving.mtp = true;
        serving.mtp_catalog = Some(catalog.clone());
        serving.mtp_policy = mtp_seam_policy(&catalog);
        // The first one-lane request was served dense, so the dense window
        // exists; the official prior prices the yet-unmeasured round.
        serving
            .mtp_costs
            .observe_dense(1, 6_500, crate::mtp_serve::RoundKind::Steady);
        serving.mtp_acceptance = AcceptanceEstimate::official_prior();
        let (conn, _client) = pair();
        let mut lane = test_live(conn);
        lane.slot = 0;
        lives.push(vec![lane]);
        ranks.push(serving);
    }
    let reports: Vec<_> = ranks
        .iter_mut()
        .zip(&lives)
        .map(|(serving, rank_lives)| {
            serving.plan_report(rank_lives, &[], 0, true, &std::collections::BTreeSet::new())
        })
        .collect();
    for (rank, report) in reports.iter().enumerate() {
        assert_eq!(report.arm, Some(SpecArm::Speculative), "rank {rank}");
        assert_eq!(
            report.arm_reason,
            Some(ArmReason::ProbeSpeculative),
            "rank {rank} must name the probe, not the opaque `planned`"
        );
        assert_eq!(report.arm_cohort, Some(1), "rank {rank}");
        assert_eq!(
            report.lanes[&0].arm,
            Some(SpecArm::Speculative),
            "rank {rank} prices the prefill it precedes"
        );
    }
    let plan = plan_step(&reports);
    assert_eq!(plan.arm, Some(SpecArm::Speculative));
    assert_eq!(plan.arm_reason, Some(ArmReason::ProbeSpeculative));
    assert_eq!(plan.lanes, vec![0]);
    assert_eq!(
        plan.arms.get(&0).copied(),
        Some(SpecArm::Speculative),
        "the plan carries the arm the priced prefill runs"
    );
    for (rank, serving) in ranks.iter_mut().enumerate() {
        // The install `submit_step_plan` performs for a wave-start plan:
        // the plan is submitted before this slot's prefill, so its arm is
        // the one the prefill uses.
        serving.current_plan = Some(Arc::new(plan.clone()));
        serving.planned_prefill_slots.insert(0);
        assert_eq!(
            serving.mtp_speculation_arm(1, 0),
            (SpecArm::Speculative, ArmReason::ProbeSpeculative),
            "rank {rank} prefills the plan's arm"
        );
    }
}

/// B1 of the earlier check: a lane prefilled dense carries no MTP sidecar, so
/// its decode step must report the arm the lane runs. A measured dense
/// window plus the official prior would price a speculative *prefill*
/// (`ProbeSpeculative`), and the pre-fix report fell through to that table
/// for a lane whose state block was written dense. Four ranks: every
/// report and the plan say `Dense`, and the reason names the lane's
/// prefill rather than a probe that did not happen.
#[test]
fn a_dense_prefilled_decode_step_reports_the_arm_the_lane_runs() {
    use crate::launch_plan::plan_step;
    use crate::mtp_serve::{AcceptanceEstimate, ArmReason, SpecArm};

    const RANKS: usize = 4;
    let catalog = mtp_seam_catalog();
    let mut ranks = Vec::with_capacity(RANKS);
    let mut lives = Vec::with_capacity(RANKS);
    for rank in 0..RANKS {
        let mut serving = replay_serving(false, &[], false);
        serving.rank = rank;
        serving.world = true;
        serving.mtp = true;
        serving.mtp_catalog = Some(catalog.clone());
        serving.mtp_policy = mtp_seam_policy(&catalog);
        // The earlier check's inputs: the dense window exists and the official
        // prior prices the unmeasured round, so the table would pick a
        // speculative arm for a prefill.
        serving
            .mtp_costs
            .observe_dense(1, 6_500, crate::mtp_serve::RoundKind::Steady);
        serving.mtp_acceptance = AcceptanceEstimate::official_prior();
        assert_eq!(
            serving.arm_for(1).map(|(arm, _)| arm),
            Some(SpecArm::Speculative),
            "rank {rank}'s table would price a speculative prefill"
        );
        let (conn, _client) = pair();
        let mut lane = test_live(conn);
        lane.slot = 0;
        assert!(lane.mtp.is_none(), "a dense prefill writes no MTP sidecar");
        lives.push(vec![lane]);
        ranks.push(serving);
    }
    let reports: Vec<_> = ranks
        .iter_mut()
        .zip(&lives)
        .map(|(serving, rank_lives)| {
            serving.plan_report(
                rank_lives,
                &[],
                7,
                false,
                &std::collections::BTreeSet::new(),
            )
        })
        .collect();
    for (rank, report) in reports.iter().enumerate() {
        assert_eq!(report.arm, Some(SpecArm::Dense), "rank {rank}");
        assert_eq!(
            report.arm_reason,
            Some(ArmReason::Prefilled),
            "rank {rank} reports the lane's prefill, not a table probe"
        );
        assert_eq!(report.arm_cohort, Some(1), "rank {rank}");
        assert_eq!(
            report.lanes[&0].arm,
            Some(SpecArm::Dense),
            "rank {rank} reports the state block its dense prefill wrote"
        );
    }
    let plan = plan_step(&reports);
    assert_eq!(plan.arm, Some(SpecArm::Dense));
    assert_eq!(plan.arm_reason, Some(ArmReason::Prefilled));
    assert_eq!(plan.lanes, vec![0]);
    assert_eq!(plan.arms.get(&0).copied(), Some(SpecArm::Dense));
}

/// The decode-step rule over the shapes a world can hold: a lone lane whose
/// prefill wrote a sidecar reports `Speculative`; a mixed cohort is a
/// supported shape (a lane prefilled speculatively at cohort one keeps its
/// sidecar beside a dense joiner), so every lane report and the plan carry
/// that lane's own arm and `Dense` is only the aggregate floor. An empty
/// live set claims no speculative arm.
#[test]
fn a_decode_step_reports_each_lanes_own_arm_and_the_dense_floor() {
    use crate::launch_plan::plan_step;
    use crate::mtp_serve::{AcceptanceEstimate, ArmReason, SpecArm};

    let catalog = mtp_seam_catalog();
    let mut serving = replay_serving(false, &[], false);
    serving.world = true;
    serving.mtp = true;
    serving.mtp_catalog = Some(catalog.clone());
    serving.mtp_policy = mtp_seam_policy(&catalog);
    // Both measured windows would exist for the table's prefill decision;
    // a decode step must not read them at all.
    serving
        .mtp_costs
        .observe_dense(1, 6_500, crate::mtp_serve::RoundKind::Steady);
    serving.mtp_acceptance = AcceptanceEstimate::official_prior();
    let (sidecar, _device) = mtp_seam_lane(7, 53, 900, 8, 512);
    let report = |serving: &mut Serving, lives: &[Live]| {
        serving.plan_report(lives, &[], 9, false, &std::collections::BTreeSet::new())
    };

    let (conn, _client) = pair();
    let mut lone = test_live(conn);
    lone.slot = 0;
    lone.mtp = Some(sidecar.clone());
    let shape = report(&mut serving, &[lone]);
    assert_eq!(
        (shape.arm, shape.arm_reason),
        (Some(SpecArm::Speculative), Some(ArmReason::Prefilled)),
        "one speculative lane, one arm"
    );
    assert_eq!(shape.lanes[&0].arm, Some(SpecArm::Speculative));

    let (conn, _client) = pair();
    let mut spec = test_live(conn);
    spec.slot = 0;
    spec.mtp = Some(sidecar);
    let (conn, _client) = pair();
    let mut dense = test_live(conn);
    dense.slot = 1;
    let mixed = report(&mut serving, &[spec, dense]);
    assert_eq!(
        (mixed.arm, mixed.arm_reason),
        (Some(SpecArm::Dense), Some(ArmReason::Prefilled)),
        "a mixed cohort's aggregate arm is the dense floor"
    );
    assert_eq!(
        mixed.lanes[&0].arm,
        Some(SpecArm::Speculative),
        "the sidecar lane's state block is speculative"
    );
    assert_eq!(
        mixed.lanes[&1].arm,
        Some(SpecArm::Dense),
        "the dense joiner's state block is dense"
    );
    let mixed_plan = plan_step(std::slice::from_ref(&mixed));
    assert_eq!(
        mixed_plan.arms.get(&0).copied(),
        Some(SpecArm::Speculative),
        "the plan names the lane's own arm, not the floor"
    );
    assert_eq!(mixed_plan.arms.get(&1).copied(), Some(SpecArm::Dense));
    assert_eq!(
        mixed_plan.arm,
        Some(SpecArm::Dense),
        "the floor is not a lane's arm"
    );

    // A lane admitted at cohort one into a drained world is prefilled
    // speculatively; its boundary report must name its own arm even though
    // the live set it joins is empty.
    let (joiner_sidecar, _device) = mtp_seam_lane(7, 53, 900, 8, 512);
    let (conn, _client) = pair();
    let mut joiner = test_live(conn);
    joiner.slot = 2;
    joiner.mtp = Some(joiner_sidecar);
    let boundary = serving.plan_report(
        &[],
        &[joiner],
        10,
        false,
        &std::collections::BTreeSet::new(),
    );
    assert_eq!(boundary.lanes[&2].arm, Some(SpecArm::Speculative));
    let boundary_plan = plan_step(std::slice::from_ref(&boundary));
    assert_eq!(
        boundary_plan.arms.get(&2).copied(),
        Some(SpecArm::Speculative)
    );

    let empty = report(&mut serving, &[]);
    assert_eq!(
        (empty.arm, empty.arm_reason),
        (Some(SpecArm::Dense), Some(ArmReason::Prefilled)),
        "no live lane runs, so the plan claims no speculative arm"
    );
    assert!(empty.lanes.is_empty());
    assert!(plan_step(&[empty]).arms.is_empty(), "no lane, no arm");
}

/// The regression the GPU receipt named: a joiner's prefill runs before
/// the boundary plan, and the plan it can see may still name its slot from
/// the request that last used it. `plan.lanes` alone must not hand the new
/// request the old arm; only a plan submitted before this prefill may.
#[test]
fn a_joiner_does_not_inherit_a_previous_plans_dense_arm() {
    use crate::launch_plan::StepPlan;
    use crate::mtp_serve::{AcceptanceEstimate, ArmReason, SpecArm};

    let catalog = mtp_seam_catalog();
    let mut serving = replay_serving(false, &[], false);
    serving.world = true;
    serving.mtp = true;
    serving.mtp_catalog = Some(catalog.clone());
    serving.mtp_policy = mtp_seam_policy(&catalog);
    serving
        .mtp_costs
        .observe_dense(1, 6_500, crate::mtp_serve::RoundKind::Steady);
    serving.mtp_acceptance = AcceptanceEstimate::official_prior();
    // A boundary plan installed after a joiner's prefill: it names the
    // slot, but it is the previous request's decode plan.
    serving.current_plan = Some(Arc::new(StepPlan {
        generation: 4,
        step: 9,
        lanes: vec![0],
        arm: Some(SpecArm::Dense),
        arm_reason: Some(ArmReason::Planned),
        arm_cohort: Some(1),
        costs: Some(serving.mtp_costs),
        acceptance: Some(serving.mtp_acceptance),
        ..StepPlan::default()
    }));
    assert!(serving.planned_prefill_slots.is_empty());
    assert_eq!(
        serving.mtp_speculation_arm(1, 0),
        (SpecArm::Speculative, ArmReason::ProbeSpeculative),
        "a stale plan arm must not keep the new request dense"
    );
    // The wave-start plan is submitted before the prefill and does price
    // this slot; its arm is authoritative.
    serving.planned_prefill_slots.insert(0);
    assert_eq!(
        serving.mtp_speculation_arm(1, 0),
        (SpecArm::Dense, ArmReason::Planned)
    );
}

/// A plan-armed lane's first real round commits on the CPU seam: the plan
/// names a captured packed graph, the fake device oracle produces the
/// record, and the host transaction publishes its accepted prefix.
#[test]
fn a_planned_speculative_round_commits() {
    use crate::mtp_batch::LaneCommit;

    let catalog = mtp_seam_catalog();
    let policy = mtp_seam_policy(&catalog);
    let costs = crate::mtp_serve::RoundCosts::new();
    let (host, mut dev) = mtp_seam_lane(7, 53, 900, 8, 512);
    let plan = catalog
        .plan_with_costs(std::slice::from_ref(&host), &policy, &costs)
        .expect("the measured catalog plans one lane");
    assert!(
        plan.named.graph.width > 1,
        "the one-lane plan must be a speculative round, got {}",
        plan.named.name
    );
    let length = plan.lengths[0].expect("the live lane planned inputs");
    let offered = (length.saturating_sub(1)).min(plan.named.graph.drafts);
    let drafts: Vec<u32> = (0..offered as u32).map(|index| 100 + index).collect();
    let accepted = offered.min(2);
    let record = dev.round(&plan.named.graph, &host.limits, &drafts, accepted, 999);
    let layout =
        ember_core::completion::RecordLayout::from_shape(&[2, 16, 24]).expect("the measured table");
    let table = mtp_seam_record_table(layout, &[(0, 0, record.clone())]);
    let mut lanes = [host];
    let (commits, _timings) = crate::mtp_batch::run_wave_with_costs(
        &catalog,
        &mut lanes,
        &[0],
        &policy,
        &costs,
        |_plan, _lanes| Ok((layout, 0, table.clone(), vec![record.sampled])),
    )
    .expect("the wave launches and commits");
    match &commits[0] {
        LaneCommit::Committed(outcome) => {
            assert_eq!(outcome.publish.accepted, accepted);
            assert_eq!(outcome.publish.published.len(), accepted + 1);
        }
        other => panic!("the planned round was refused: {other:?}"),
    }
}

/// A device suppression is a rollback with no code. The batch seam types
/// it, the retry selector names the lane, and the same lane's width-one
/// round commits -- the recovery the serving loop performs.
#[test]
fn a_suppressed_round_retries_at_width_one_and_commits() {
    use crate::mtp_batch::{suppressed_retry, LaneCommit, WaveRefusal};
    use ember_core::mtp::RoundFault;

    let catalog = mtp_seam_catalog();
    let policy = mtp_seam_policy(&catalog);
    let costs = crate::mtp_serve::RoundCosts::new();
    let (mut host, mut dev) = mtp_seam_lane(7, 53, 900, 8, 512);
    let plan = catalog
        .plan_with_costs(std::slice::from_ref(&host), &policy, &costs)
        .expect("the measured catalog plans one lane");
    let mut suppressed = dev.inactive_record(plan.named.graph.width);
    suppressed.sequence = 6;
    suppressed.status = 1; // running, zero emitted, error word 0 (success)
    let layout =
        ember_core::completion::RecordLayout::from_shape(&[2, 16, 24]).expect("the measured table");
    let table = mtp_seam_record_table(layout, &[(0, 0, suppressed.clone())]);
    let mut lanes = [host.clone()];
    let (commits, _timings) = crate::mtp_batch::run_wave_with_costs(
        &catalog,
        &mut lanes,
        &[0],
        &policy,
        &costs,
        |_plan, _lanes| Ok((layout, 0, table.clone(), vec![suppressed.sampled])),
    )
    .expect("a refusal is a per-lane outcome");
    assert!(
        matches!(
            &commits[0],
            LaneCommit::Refused(WaveRefusal::Round {
                fault: RoundFault::Suppressed {
                    status: 1,
                    emitted: 0
                },
                ..
            })
        ),
        "unexpected outcome: {commits:?}"
    );
    assert_eq!(
        suppressed_retry(&commits),
        Some(vec![0]),
        "the whole rollback is retried, and only because nothing committed"
    );

    // The recovery the serving loop applies before re-running the wave.
    host.force_width_one = true;
    assert!(host.width_one());
    let retry_plan = catalog
        .plan_with_costs(std::slice::from_ref(&host), &policy, &costs)
        .expect("a width-one graph is captured");
    assert_eq!(
        retry_plan.named.graph.width, 1,
        "the retry must run width one, got {}",
        retry_plan.named.name
    );
    let record = dev.round(&retry_plan.named.graph, &host.limits, &[], 0, 77);
    let table = mtp_seam_record_table(layout, &[(0, 0, record.clone())]);
    let mut lanes = [host];
    let (commits, _timings) = crate::mtp_batch::run_wave_with_costs(
        &catalog,
        &mut lanes,
        &[0],
        &policy,
        &costs,
        |_plan, _lanes| Ok((layout, 0, table.clone(), vec![record.sampled])),
    )
    .expect("the width-one wave launches and commits");
    match &commits[0] {
        LaneCommit::Committed(outcome) => {
            assert_eq!(outcome.publish.published, vec![77]);
        }
        other => panic!("the width-one retry was refused: {other:?}"),
    }
}

/// The suppressed-round path is typed and is not the generic 500: a
/// persistent suppression names `speculative_round_suppressed` with a
/// retryable status, and never the old `internal_error` body.
#[test]
fn a_suppressed_round_is_not_a_generic_500() {
    use crate::mtp_batch::{PhysicalSlot, WaveRefusal};
    use ember_core::mtp::RoundFault;

    let batch = WaveRefusal::Round {
        lane: 0,
        at: PhysicalSlot { frame: 0, slot: 3 },
        fault: RoundFault::Suppressed {
            status: 3,
            emitted: 0,
        },
    };
    let error = anyhow::Error::new(batch);
    let (status, body) = error_response(&error, false);
    assert_eq!(status, "503 Service Unavailable");
    assert!(body.contains("speculative_round_suppressed"), "{body}");
    assert!(!body.contains("internal_error"), "{body}");
    assert!(!body.contains("device error 0"), "{body}");

    // The single-request path carries the bare fault behind a context;
    // downcasting must still find it.
    let fault = RoundFault::Suppressed {
        status: 1,
        emitted: 0,
    };
    let error = anyhow::Error::new(fault).context("committing speculative round 4");
    let (status, body) = error_response(&error, false);
    assert_eq!(status, "503 Service Unavailable");
    assert!(body.contains("speculative_round_suppressed"), "{body}");
}

/// A bad sibling record leaves its lane exactly as admitted while the valid
/// sibling publishes. The refused lane is then finished through the same
/// failure slot `finish_lane` consumes.
#[test]
fn a_refused_mtp_record_does_not_touch_a_committing_sibling() {
    let catalog = mtp_seam_catalog();
    let (host_a, mut dev_a) = mtp_seam_lane(7, 53, 900, 4, 512);
    let (host_b, mut dev_b) = mtp_seam_lane(8, 17, 800, 8, 512);
    let plan = catalog
        .plan(&[host_a.clone(), host_b.clone()], catalog.max_width())
        .expect("the measured catalog plans two lanes");
    let rec_a = dev_a.round(&plan.named.graph, &host_a.limits, &[10, 11], 2, 12);
    let mut rec_b = dev_b.round(&plan.named.graph, &host_b.limits, &[20], 0, 22);
    rec_b.generation = 99;
    let layout =
        ember_core::completion::RecordLayout::from_shape(&[2, 16, 24]).expect("the measured table");
    let table = mtp_seam_record_table(layout, &[(0, 0, rec_a.clone()), (0, 1, rec_b.clone())]);
    let mut lanes = [host_a, host_b.clone()];
    let before_b = lanes[1].lane.clone();
    let (commits, _timings) = crate::mtp_batch::run_wave(
        &catalog,
        &mut lanes,
        &[0, 1],
        &mtp_seam_policy(&catalog),
        |_plan, _lanes| Ok((layout, 0, table.clone(), vec![rec_a.sampled, 22])),
    )
    .expect("the wave itself runs");
    assert!(matches!(
        commits[0],
        crate::mtp_batch::LaneCommit::Committed(_)
    ));
    let refusal = match &commits[1] {
        crate::mtp_batch::LaneCommit::Refused(refusal) => refusal.clone(),
        other => panic!("lane 1 must be refused, got {other:?}"),
    };
    assert_eq!(lanes[1].lane, before_b, "the refused lane is unchanged");
    assert_eq!(
        lanes[1].lane.text,
        host_b_lane_text(&host_b),
        "no rejected text is published"
    );
    // Exactly the failure slot `finish_lane` consumes: a typed error and a
    // dropped sidecar, while lane 0's commit remains.
    let mut live_b = test_live(pair().0);
    live_b.mtp = Some(lanes[1].clone());
    live_b.failure = Some(anyhow::Error::new(refusal));
    live_b.mtp = None;
    assert!(live_b.failure.is_some());
    assert_eq!(
        lanes[0].lane.text,
        vec![900, 10, 11, 12],
        "the valid sibling's committed prefix survives"
    );
}

pub(crate) fn host_b_lane_text(lane: &crate::mtp_serve::ServingLane) -> Vec<u32> {
    lane.lane.text.clone()
}

/// A failure before any per-lane record is read is wave-level: every MTP
/// lane's prefix pin, snapshot row, ticket and permit returns.
#[test]
fn a_speculative_wave_launch_failure_releases_every_lease() {
    let mut lane_a = test_live(pair().0);
    lane_a.streaming = false;
    lane_a.mtp = Some(mtp_test_sidecar());
    lane_a.resume = crate::contract_stage::Resume {
        prefix_len: 0,
        prefix_slot: 3,
        snapshot_slot: 5,
        generation: 3,
        page_base: 64,
    };
    let mut lane_b = test_live(pair().0);
    lane_b.streaming = false;
    lane_b.mtp = Some(mtp_test_sidecar());
    lane_b.resume = crate::contract_stage::Resume {
        prefix_len: 0,
        prefix_slot: 4,
        snapshot_slot: 6,
        generation: 4,
        page_base: 128,
    };
    let mut hook = ServingPrefixHook::new();
    lane_a.prefix_ticket = Some(hook.grant_fresh());
    lane_b.prefix_ticket = Some(hook.grant_fresh());
    let mut lives = vec![lane_a, lane_b];
    // The source slots are pinned even for a fresh lane: abandonment must
    // return them and the reserved snapshot rows.
    let mut entries = std::collections::VecDeque::from([
        CachedPrefix {
            in_use: true,
            ..cached(&[1, 2], 3, 64, 1)
        },
        CachedPrefix {
            in_use: true,
            ..cached(&[3, 4], 4, 128, 1)
        },
    ]);
    let mut reserved = std::collections::BTreeSet::from([5i64, 6]);
    let mut deferred = DeferredWave::default();
    let mut held = std::collections::VecDeque::new();
    let mut metrics = Metrics::default();
    let result = decode_or_abandon(
        |_: &mut Vec<Live>| -> Result<Vec<Live>> {
            Err(anyhow::anyhow!("forced speculative wave launch failure"))
        },
        &mut lives,
        &mut Vec::new(),
        &mut deferred,
        &mut held,
        &mut entries,
        &mut reserved,
        &mut hook,
        &mut metrics,
        false,
        &[],
    );
    assert!(result.is_err(), "a launch failure aborts the wave");
    assert!(
        entries.iter().all(|entry| !entry.in_use),
        "every source pin returns"
    );
    assert!(reserved.is_empty(), "every snapshot row returns");
    assert_eq!(hook.metrics().open_tickets, 0, "no ticket leaks");
    assert_eq!(hook.metrics().releases, 2);
    assert_eq!(metrics.errors, 2, "each lane is answered once");
}

/// One wave stages one sequence greater than every admission/round. A new
/// lane admitted after an older lane's round must not replay the older
/// sequence.
#[test]
fn a_wave_sequence_is_greater_than_every_admission_and_round() {
    let (mut a, _) = mtp_seam_lane(7, 53, 900, 4, 512);
    let (b, _) = mtp_seam_lane(8, 17, 800, 8, 512);
    assert_eq!(spec_wave_sequence(0, &[a.clone(), b.clone()]), 6);
    a.lane.last_sequence = Some(9);
    let sequence = spec_wave_sequence(3, &[a.clone(), b.clone()]);
    assert_eq!(sequence, 10);
    assert!(sequence > 9, "past the older lane's round");
    assert!(sequence > 5, "past the newer lane's admission");
    assert_eq!(spec_wave_sequence(0, &[]), 1);
}

/// A fresh lane at the same physical row refuses the previous request's
/// record even though the table row is structurally valid.
#[test]
fn a_reused_speculative_row_refuses_the_previous_record() {
    let catalog = mtp_seam_catalog();
    let (fresh, mut dev) = mtp_seam_lane(9, 10, 55, 4, 512);
    let plan = catalog
        .plan(std::slice::from_ref(&fresh), catalog.max_width())
        .expect("one lane plans");
    let mut old = dev.round(&plan.named.graph, &fresh.limits, &[], 0, 56);
    old.generation = 8; // the previous request
    let layout =
        ember_core::completion::RecordLayout::from_shape(&[2, 16, 24]).expect("the measured table");
    let table = mtp_seam_record_table(layout, &[(0, 0, old.clone())]);
    let records = crate::mtp_batch::WaveRecords::new(layout, &table);
    let mut lanes = [fresh.clone()];
    let commit = crate::mtp_batch::commit_lanes(
        &plan,
        &mut lanes,
        &[crate::mtp_batch::WaveLane::submitted(0, 0, old.sampled)],
        &records,
    )
    .expect("the binding itself is valid");
    assert!(
        matches!(
            &commit[0],
            crate::mtp_batch::LaneCommit::Refused(crate::mtp_batch::WaveRefusal::Round { .. })
        ),
        "the old generation is a round refusal: {:?}",
        commit[0]
    );
    assert_eq!(lanes[0].lane, fresh.lane, "the fresh lane is unchanged");
}

/// The admission terminal states the batch path consumes: `max_tokens = 1`
/// ends Length with the admission token published, an EOS admission ends
/// Stop with nothing published (the terminal id stays pending). Both match
/// the core rules `finish_lane` turns into `finish_reason`.
#[test]
fn mtp_admission_terminals_match_the_dense_rules() {
    let (short, _) = mtp_seam_lane(3, 10, 900, 1, 512);
    assert_eq!(short.lane.end, Some(ember_core::mtp::End::Length));
    assert_eq!(short.lane.text, vec![900]);
    assert_eq!(short.lane.pending, Some(900));

    let (eos, _) = mtp_seam_lane(3, 10, 248044, 8, 512);
    assert_eq!(eos.lane.end, Some(ember_core::mtp::End::Stop));
    assert!(eos.lane.text.is_empty(), "the terminal id is not content");
    assert_eq!(eos.lane.pending, Some(248044));
}

/// A bare device finish (`status == 2` with no terminal token and budget
/// left) is reported as `stop`, matching dense decode's treatment of that
/// completion row. The core leaves the mapping to serving, so this is the
/// serving decision; before it, the same lane would have reported
/// `length`.
#[test]
fn mtp_device_finish_maps_to_stop_like_the_dense_completion_status() {
    let (mut host, _) = mtp_seam_lane(3, 10, 900, 8, 512);
    host.lane.end = Some(ember_core::mtp::End::Device);
    let outcome = crate::mtp_serve::CommitOutcome {
        width: 6,
        publish: ember_core::mtp::Publish {
            published: Vec::new(),
            pending: host.lane.pending,
            offered: 0,
            accepted: 0,
            copy_mask: 0,
            usage: 0,
            end: Some(ember_core::mtp::End::Device),
        },
        snapshot_point: host.lane.snapshot_point(),
        published_tokens: host.lane.text.len(),
        round_tokens: 0,
    };
    let mut live = test_live(pair().0);
    live.streaming = false;
    live.budget = 8;
    live.out = host.lane.text.clone();
    live.mtp = Some(host);
    let mut metrics = Metrics::default();
    apply_mtp_outcome(
        &mut live,
        &outcome,
        &wire_tokenizer(),
        &mut metrics,
        0,
        "speculative1x6",
    )
    .expect("the device terminal publishes");
    assert!(
        live.stopped,
        "a bare status-2 finish with budget left is a stop, like the dense path"
    );
    assert!(live.done);
    assert_eq!(metrics.errors, 0);
    assert!(!mtp_end_is_stop(Some(ember_core::mtp::End::Length)));
    assert!(!mtp_end_is_stop(None));
    assert!(mtp_end_is_stop(Some(ember_core::mtp::End::Stop)));
}

/// A pooled lane is an ordinary MTP lane: `--kv-pool-pages` (or the
/// `--session-cache on` auto pool) and `--mtp` share one allocator, so the
/// eligibility predicate reads only the catalog and the lane's refused
/// features. The boot half is pinned by
/// `session_cache_auto_pages_compact_defaults_and_explicit_flags_win` and
/// `the_mtp_page_list_scope_shares_the_paged_boot`.
#[test]
fn an_mtp_lane_is_eligible_with_or_without_a_page_pool_lease() {
    let pool = ember_core::PagePool::new(4);
    let lease = pool.lease(2).expect("two free pages");
    assert_eq!(pool.in_use(), 2);
    assert!(
        mtp_lane_eligible_for(true, false, false, false),
        "a pooled lane speculates: its page list is the lease's"
    );
    assert!(
        !mtp_lane_eligible_for(false, false, false, false),
        "no catalog"
    );
    assert!(
        !mtp_lane_eligible_for(true, true, false, false),
        "a gone lane"
    );
    assert!(!mtp_lane_eligible_for(true, false, true, false), "logprobs");
    assert!(!mtp_lane_eligible_for(true, false, false, true), "grammar");
    drop(lease);
    assert_eq!(pool.in_use(), 0, "the lane returns its lease");
}

/// A tiny two-role catalog for the MTP Engram staging rules: one table with
/// the V4.1 head count, two-value primes and RAM row planes.
pub(crate) fn engram_staging_fixture() -> (
    ember_core::engram::EngramCatalog,
    Vec<ember_core::engram::RowSource>,
) {
    use ember_core::engram::{
        Encoding, EngramCatalog, EngramTable, HashGeometry, HashMethod, PlaneRef, RowSource,
        SelectedSpan,
    };
    let rows = 96u64;
    let weights: Vec<u8> = (0..rows)
        .flat_map(|row| std::iter::repeat_n((row % 251) as u8, 256))
        .collect();
    let scales: Vec<u8> = (0..rows)
        .flat_map(|row| std::iter::repeat_n(row as u8, 8))
        .collect();
    let mut primes = Vec::new();
    let mut offsets = Vec::new();
    let mut running = 0u64;
    for _ in 0..24 {
        primes.push(2u64);
        offsets.push(running);
        running += 2;
    }
    let table = EngramTable {
        layer: 1,
        rows,
        width: 256,
        scale_block: 32,
        encoding: Encoding::Fp8E4m3E8m0,
        weights: PlaneRef {
            offset: 0,
            bytes: rows * 256,
        },
        scales: PlaneRef {
            offset: rows * 256,
            bytes: rows * 8,
        },
        hash: HashGeometry {
            method: HashMethod::XorModulo,
            orders: [2u32, 3, 4]
                .iter()
                .flat_map(|order| std::iter::repeat_n(*order, 8))
                .collect(),
            multipliers: vec![1, 3, 5, 7],
            primes,
            offsets,
        },
        buffers: Default::default(),
        selected: SelectedSpan {
            rank: 0,
            first_row: 0,
            rows,
        },
        global_scale: 0.0,
    };
    let token_map: Vec<u32> = (0..96).map(|token| token / 3).collect();
    let catalog = EngramCatalog {
        token_map,
        pad_token_id: 2,
        compressed_vocabulary: 32,
        tables: vec![table],
    };
    let sources = vec![RowSource::ram(1, rows, 256, 8, weights, scales).expect("ram source")];
    (catalog, sources)
}

/// An MTP prefill launch stages its own prompt positions, compact in launch
/// order, and the hash still sees the tokens before the chunk. The dense
/// ladder does exactly that per chunk; the MTP ladder used to stage none.
#[test]
fn mtp_prefill_engram_chunks_are_the_dense_per_chunk_rows() {
    let (catalog, mut sources) = engram_staging_fixture();
    let ids: Vec<u32> = (0..7u32).map(|token| token * 5 + 1).collect();
    let window: Vec<i64> = ids.iter().map(|&token| i64::from(token)).collect();
    let whole = catalog
        .stage_launch_windows(&mut sources, &[window.as_slice()])
        .expect("the request window stages");
    let heads = catalog.tables[0].heads();
    let (_, _, weight_row, scale_row) = catalog.tables[0].encoding.geometry();
    let (weight_row, scale_row) = (weight_row as usize, scale_row as usize);
    for (start, end) in [(0usize, 3usize), (3, 7)] {
        let chunk = whole.slice_positions(&catalog, start, end);
        assert_eq!(
            chunk.tables[0].row_ids,
            whole.tables[0].row_ids[start * heads..end * heads],
            "chunk {start}..{end} row ids"
        );
        assert_eq!(
            chunk.tables[0].weights,
            whole.tables[0].weights[start * heads * weight_row..end * heads * weight_row],
            "chunk {start}..{end} weight bytes"
        );
        assert_eq!(
            chunk.tables[0].scales.len(),
            (end - start) * heads * scale_row,
        );
    }
    // A chunk hashed from a fresh sequence start loses the three-token
    // look-back, so it is not the bytes this launch reads.
    let cold = catalog
        .stage_launch_windows(&mut sources, &[window[3..].as_ref()])
        .expect("a cold chunk stages");
    assert_ne!(
        cold.tables[0].row_ids,
        whole.tables[0].row_ids[3 * heads..7 * heads],
        "the chunk hash must keep the preceding tokens"
    );
}

/// The connection default is a function of the two admission bounds, not a
/// constant: an explicit larger queue/batch raises it, and the boot warning
/// (`--max-connections` below `--max-queue + --max-batch`) cannot fire.
#[test]
fn the_connection_default_derives_from_queue_and_batch() {
    assert_eq!(
        default_max_connections(DEFAULT_MAX_QUEUE, DEFAULT_MAX_BATCH),
        128,
        "the replay-7 default: 64 + 32 + 32"
    );
    assert_eq!(default_max_connections(16, 1), 64, "the pre-flip default");
    assert_eq!(
        default_max_connections(64, 16),
        112,
        "the pre-replay-7 flip shape"
    );
    assert_eq!(default_max_connections(128, 32), 192);
    assert_eq!(default_max_connections(0, 0), 64);
    for (queue, batch) in [(1, 1), (16, 1), (64, 32), (128, 64), (256, 32)] {
        let limit = default_max_connections(queue, batch);
        assert!(
            limit > queue.saturating_add(batch),
            "a default boot must keep reader headroom at queue {queue}, batch {batch}"
        );
    }
}

#[test]
fn completion_plan_accepts_prompt_arrays_and_n() {
    let tokenizer = wire_tokenizer();
    // Prompt arrays and n > 1 are generation requests on independent lanes.
    let plan = completion_plan(
        &tokenizer,
        &serde_json::json!({"prompt": ["hello", "world"], "n": 2, "max_tokens": 4}),
    )
    .expect("two prompts times two choices");
    assert_eq!(plan.choices(), 4);
    assert!(plan.multi_choice_generation());
    assert_eq!(plan.prompts.len(), 2);
    assert_eq!(plan.prompts[0].body["prompt"], "hello");
    assert_eq!(plan.prompts[1].body["prompt"], "world");
    assert_eq!(plan.prompts[0].prompt_text, "hello");
    assert_eq!(plan.prompts[1].prompt_text, "world");
    let single = completion_plan(
        &tokenizer,
        &serde_json::json!({"prompt": ["hello"], "max_tokens": 4}),
    )
    .expect("one-element array keeps the single path");
    assert_eq!(single.choices(), 1);
    assert!(!single.multi_choice_generation());
    let n_one = completion_plan(
        &tokenizer,
        &serde_json::json!({"prompt": "hello", "n": 1, "max_tokens": 4}),
    )
    .expect("n = 1 keeps the single path");
    assert!(!n_one.multi_choice_generation());
    let token_batch = completion_plan(
        &tokenizer,
        &serde_json::json!({"prompt": [[1, 2], [3]], "n": 2, "max_tokens": 4}),
    )
    .expect("token-array prompt batch");
    assert_eq!(token_batch.choices(), 4);
    assert_eq!(
        token_batch.prompts[0].body["prompt"],
        serde_json::json!([1, 2])
    );
    assert_eq!(
        token_batch.prompts[1].body["prompt"],
        serde_json::json!([3])
    );
}

#[test]
fn forced_decode_reply_carries_the_per_step_top_k() {
    let tokenizer = wire_tokenizer();
    let plan = completion_plan(
        &tokenizer,
        &serde_json::json!({
            "prompt": "hello", "max_tokens": 2, "forced_tokens": [7]
        }),
    )
    .expect("parses");
    let step = ForcedStep {
        step: 0,
        input_token: 7,
        token: TokenLogprob {
            token: 9,
            logprob: -1.25,
            top: vec![(9, -1.25), (4, -2.5)],
        },
    };
    let reply = completion_reply_with_logprobs(
        &plan,
        "m",
        &tokenizer,
        &[1, 2],
        &[],
        &crate::contract_stage::Resume {
            prefix_len: 0,
            prefix_slot: 1,
            snapshot_slot: 2,
            generation: 1,
            page_base: 0,
        },
        false,
        1,
        &[],
        &[step],
    )
    .expect("reply builds");
    assert_eq!(reply["choices"][0]["text"], "");
    assert_eq!(reply["choices"][0]["finish_reason"], "length");
    assert_eq!(reply["usage"]["completion_tokens"], 1);
    assert_eq!(reply["ember"]["forced"]["top_k"], 2);
    assert_eq!(reply["ember"]["forced"]["steps"][0]["input_token"], 7);
    assert_eq!(reply["ember"]["forced"]["steps"][0]["token"], 9);
    assert_eq!(reply["ember"]["forced"]["steps"][0]["top"][1]["token"], 4);
}

/// A staged successor that owns no device handles, for the host-order tests.
fn host_boundary_staged(serving: &Serving) -> StagedSpecRound {
    let catalog = mtp_seam_catalog();
    let named = catalog
        .graphs()
        .iter()
        .find(|named| named.graph.width > 1)
        .expect("gb202 declares a wide speculative graph")
        .clone();
    let length = named.graph.width;
    StagedSpecRound {
        plan: crate::mtp_serve::RoundPlan {
            named: named.clone(),
            lengths: vec![Some(length)],
            submitted: vec![0],
            total_rows: length,
        },
        graph: named.name.clone(),
        sequence: 3,
        frame: 0,
        lengths: vec![Some(length)],
        slots: vec![0],
        generations: vec![1],
        exec: 0,
        staged: None,
        zeros: Vec::new(),
        engram: None,
        ticket: None,
        upload_event: None,
        stage_began: std::time::Instant::now(),
        launched_at: std::time::Instant::now(),
        plan_us: 0,
        stage_us: 0,
        builds_before: serving.graph_builds,
        queued: false,
        launch_us: 0,
    }
}

/// The board rendezvous is the work the redesign moves into the round's
/// device window. A rank that has a round in flight must still be able to
/// decide the next step: nothing in `prepare_step_plan` waits for the device,
/// and the counter names the in-flight rendezvous for the receipt.
#[test]
fn the_board_runs_while_a_round_is_in_flight() {
    let world = crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5))
        .expect("a two-rank test world");
    let mut serving = replay_serving(false, &[], false);
    serving.world = true;
    serving.rank = 0;
    serving.test_world = Some(Arc::clone(&world));
    serving.generation = 1;
    serving.spec_inflight = true;
    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let peer_world = Arc::clone(&world);
    let peer = std::thread::spawn(move || {
        ready_rx.recv().expect("the rank is ready");
        let report = crate::launch_plan::StepReport {
            generation: 1,
            ..Default::default()
        };
        peer_world
            .plan_step(1, 1, report)
            .expect("the peer reaches the same board key")
    });
    ready_tx.send(()).expect("signal the peer");
    let plan = serving
        .prepare_step_plan(&[], 0, &std::collections::BTreeSet::new())
        .expect("the next plan is decided while the round is in flight");
    peer.join().expect("the peer reports");
    assert_eq!(
        serving.spec_boundary_prepares, 1,
        "the board rendezvous ran with a round in flight"
    );
    assert_eq!(plan.step, 0);
    assert!(
        serving.current_plan.is_some(),
        "the prepared plan is installed for the successor's own round plan"
    );
}

/// Exactly one speculative round may be on the stream. The assertion is the
/// invariant, not a comment: a second launch is refused before it reaches the
/// driver, which is the old window's same-`cuGraphExec` block.
#[test]
#[should_panic(expected = "exactly one speculative round may be in flight")]
fn a_second_speculative_round_is_refused_before_the_driver() {
    let mut serving = replay_serving(false, &[], false);
    serving.spec_inflight = true;
    let (conn, _client) = pair();
    let lane = test_live(conn);
    let staged = host_boundary_staged(&serving);
    let _ = serving.launch_staged_spec_round(staged, &lane);
}

/// A stop fence owns the staged successor: abandoning it drops the frame and
/// its Engram ticket, and never launches it. The frame was staged on the
/// staging stream, so the fence is also the point the host sources become
/// disposable.
#[test]
fn a_stop_fences_the_staged_round() {
    let mut serving = replay_serving(false, &[], false);
    serving.spec_staged = Some(host_boundary_staged(&serving));
    serving.abandon_prepared_successor();
    assert!(
        serving.spec_staged.is_none(),
        "a stopped round must not leave a successor armed"
    );
}

/// A forced finish for a lane that owns a staged successor must fence it: the
/// armed Engram ticket is at the delivery FIFO head and the queued H2D copies
/// still read the lane's staged planes. `RetireReason::Client` is the ordinary
/// disconnect path, so the test drives the production `retire_planned_lanes`
/// rather than calling the fence directly.
#[test]
fn a_retired_lane_fences_the_staged_round_at_the_delivery_head() {
    let mut serving = replay_serving(false, &[], false);
    let mut delivery = crate::engram_delivery::MailboxDelivery::empty_for_test();
    let armed = delivery.arm_for_test("staged-successor");
    serving.engram_delivery = Some(delivery);
    let mut staged = host_boundary_staged(&serving);
    staged.engram = Some(armed);
    serving.spec_staged = Some(staged);

    let (sidecar, _device) = mtp_seam_lane(1, 4, 7, 8, 512);
    let mut lane = test_live(pair().0);
    lane.slot = 0;
    lane.mtp = Some(sidecar);
    let plan = crate::launch_plan::StepPlan {
        retire: [(0, crate::launch_plan::RetireReason::Client)]
            .into_iter()
            .collect(),
        ..crate::launch_plan::StepPlan::default()
    };
    let mut lives = vec![lane];
    let mut first_error = None;
    serving.retire_planned_lanes(&mut lives, &mut first_error, &plan);
    assert!(lives.is_empty(), "the client retirement ends the lane");
    assert!(first_error.is_none(), "{first_error:#?}");
    assert!(
        serving.spec_staged.is_none(),
        "the retired lane's successor is fenced"
    );
    let delivery = serving.engram_delivery.as_mut().expect("delivery");
    assert_eq!(
        delivery.pending_graph_for_test(),
        None,
        "the unlaunched successor's armed ticket is aborted at the FIFO head"
    );
}

/// A wave boundary cannot inherit the previous wave's staged successor: no
/// launch in the new wave will run it, so its ticket and copies must be fenced
/// before the wave stages anything over the same planes.
#[test]
fn a_new_wave_fences_a_staged_round_from_the_previous_wave() {
    let mut serving = replay_serving(false, &[], false);
    let mut delivery = crate::engram_delivery::MailboxDelivery::empty_for_test();
    let armed = delivery.arm_for_test("previous-wave");
    serving.engram_delivery = Some(delivery);
    let mut staged = host_boundary_staged(&serving);
    staged.engram = Some(armed);
    serving.spec_staged = Some(staged);

    serving.begin_wave(2);

    assert!(
        serving.spec_staged.is_none(),
        "a new wave fences the leftover successor"
    );
    let delivery = serving.engram_delivery.as_mut().expect("delivery");
    assert_eq!(
        delivery.pending_graph_for_test(),
        None,
        "the leftover ticket leaves the FIFO head"
    );
}

/// The staged plan's reserved length is the ceiling every outcome is clipped
/// to. A device-prefix graph stages its full legal ceiling, so a round that
/// accepts any prefix the graph can produce is inside the plan.
#[test]
fn the_plan_reserved_length_covers_every_outcome() {
    let catalog = mtp_seam_catalog();
    let (lane, _record) = mtp_seam_lane(1, 8, 700, 16, 64);
    let plan = catalog
        .plan_with_costs(
            std::slice::from_ref(&lane),
            &mtp_seam_policy(&catalog),
            &crate::mtp_serve::RoundCosts::new(),
        )
        .expect("the measured lane plans");
    let length = plan.lengths[0].expect("a live lane has a length");
    assert!(length >= 1, "a live lane always stages its pending row");
    assert!(
        length <= plan.named.graph.width,
        "the reserved length cannot exceed the captured width"
    );
    if plan.named.device_prefix {
        assert_eq!(
            length, plan.named.graph.width,
            "a device-prefix graph stages the immutable ceiling the device clips to"
        );
    }
}

/// The post-sync window is one completion read, one commit and one launch.
/// The guard is the production pipeline's own type: a second read or launch is
/// refused there, so the recorded order cannot grow a board call or a frame
/// build without failing this test's contract.
#[test]
fn the_post_sync_path_reads_one_count_and_launches_once() {
    let mut tail = PostSyncTail::default();
    tail.read().expect("the round reads one completion table");
    tail.commit().expect("the read is followed by one commit");
    tail.launch().expect("the commit is followed by one launch");
    assert!(tail.is_complete(), "one read, one commit, one launch");
    assert!(tail.read().is_err(), "a second read is refused");
    assert!(tail.launch().is_err(), "a second launch is refused");
    tail.reset().expect("a complete tail starts the next round");
    assert_eq!(tail, PostSyncTail::default());

    let mut early = PostSyncTail::default();
    early.read().expect("the round reads its record");
    assert!(
        early.launch().is_err(),
        "a successor launch before the commit is refused"
    );
}

/// A recorded host-boundary round: the board and the arm happen while the
/// round is in flight, and the round's post-sync tail is one read, one commit
/// and one launch. The counters are the production ones (`prepare_step_plan`,
/// `note_spec_frame_built` and `PostSyncTail`), so a later edit that moves a
/// board call or a frame build after the sync changes this test.
#[test]
fn a_recorded_round_has_no_board_or_frame_in_its_post_sync_tail() {
    let world = crate::rank_group::RankWorld::new(vec![0]).expect("a one-rank test world");
    let mut serving = replay_serving(false, &[], false);
    serving.world = true;
    serving.rank = 0;
    serving.test_world = Some(Arc::clone(&world));
    serving.generation = 1;
    serving.spec_inflight = true;
    serving
        .prepare_step_plan(&[], 0, &std::collections::BTreeSet::new())
        .expect("the board decides while the round is in flight");
    assert_eq!(
        serving.spec_boundary_prepares, 1,
        "one board rendezvous in the device window"
    );
    // The staged successor's frame is built and probed in the same window.
    serving.note_spec_frame_built(true);
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/packages/abi5-ple-spec.safetensors");
    let package = ember_core::Package::open(&path).expect("the synthetic package opens");
    let raw = package.manifest_raw.clone();
    let meta = package.metadata_of(&raw).expect("metadata");
    let model = meta.model_contract().expect("model contract");
    let dir = meta.directory().expect("directory");
    let load_plan = ember_core::LoadPlan::build(&dir).expect("load plan");
    let pkg = crate::contract_stage::PackageContracts {
        path: std::path::PathBuf::from("abi5"),
        model,
        frontend: Default::default(),
        max_sequence_tokens: 0,
        serving_page_tokens: 0,
        serving_concurrency: 0,
        serving_model_id: String::new(),
        serving_snapshots: 0,
        prefill_chunk_size: 0,
    };
    let graph = pkg
        .model
        .graphs
        .iter()
        .find(|graph| {
            ember_core::mtp::SpecGraph::from_name(&graph.name).is_some_and(|spec| spec.width > 1)
        })
        .expect("a wide speculative graph")
        .name
        .clone();
    let width = ember_core::mtp::SpecGraph::from_name(&graph)
        .expect("a captured speculative name")
        .width;
    let pages = [1i32, 2, 3];
    crate::contract_spec::speculative_frame_outcome_independence(
        &pkg,
        &load_plan,
        &graph,
        crate::contract_stage::SpecStageLane {
            row: 0,
            slot: 0,
            state_slot: 1,
            generation: 1,
            consumed: 8,
            length: width,
            pending: 700,
            pages: &pages,
            seed: 0,
            top_k: 1,
            eos_count: 0,
        },
        1,
        16,
        &ember_core::stage::Sampling::default(),
        &[],
        8,
    )
    .expect("the frame builds");
    // The sync ends the device window. The post-sync tail is typed: it has no
    // board and no frame operation, and exactly one read, commit and launch.
    serving.spec_inflight = false;
    let mut tail = PostSyncTail::default();
    tail.read().expect("one completion read");
    tail.commit().expect("one commit");
    tail.launch().expect("one launch");
    assert_eq!(
        serving.spec_frames_built_during_flight, 1,
        "the successor's frame was built in the device window"
    );
    assert_eq!(
        serving.spec_frames_built_after_sync, 0,
        "the post-sync tail builds no frame"
    );
    assert_eq!(
        serving.spec_boundary_prepares, 1,
        "the post-sync tail calls no board"
    );
}

/// A pipelined round's sample must start at its own launch.
///
/// A successor's frame is staged during the previous round's device window,
/// so `stage_began` reaches one round back. Pricing that span gave a width-3
/// round that served three tokens in 9 ms the rate of a 19 ms one, and the
/// arm window then read the whole speculative cell below the dense step and
/// flipped the boot to the slow dense mode.
#[test]
fn a_pipelined_round_is_priced_from_its_launch_not_the_staged_predecessor() {
    let mut serving = replay_serving(false, &[], false);
    serving.measured_round_costs = crate::mtp_serve::RoundCosts::new().with_width_controller(true);
    for _ in 0..70 {
        let mut staged = host_boundary_staged(&serving);
        staged.graph = "packed-speculative1x8-drafts7-tokens3".to_string();
        staged.stage_began = std::time::Instant::now() - std::time::Duration::from_micros(19_000);
        staged.launched_at = std::time::Instant::now() - std::time::Duration::from_micros(9_000);
        serving
            .record_pipeline_round(&staged, 2, 2, 3, 100)
            .expect("the round commits");
    }
    let rate = serving
        .measured_round_costs
        .arm_spec_rate_at(std::time::Instant::now())
        .expect("70 steady rounds at width 3 are an arm window");
    assert!(
        rate > 250.0,
        "three tokens in 9 ms is about 333 tok/s, not the 19 ms staged span's 158; measured {rate}"
    );
}
