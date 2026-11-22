//! The `restore` serve tests; moved out of `serve.rs` unchanged (wave 3).
use super::*;

/// Read until the accumulated bytes contain `needle`, or 10 s pass. A lane's
/// bounded writer is its own thread, so a frame the step already published
/// can reach the socket after `read_available`'s 50 ms window on a loaded host.
fn read_until_contains(client: &mut TcpStream, needle: &str) -> String {
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    let mut text = read_available(client);
    while !text.contains(needle) && std::time::Instant::now() < deadline {
        text.push_str(&read_available(client));
    }
    text
}

/// Every MTP state-transfer rung is validated against this request's own
/// row: init (consumed 0), restore (the admitted prefix), snapshot (the
/// staged boundary), and a status-3 row is final because an MTP ladder has
/// no retry seam. Before this fix only the last suffix prefill read a row,
/// so a refused restore was silently accepted.
#[test]
fn mtp_state_transfer_rows_are_refused_at_every_rung() {
    use crate::contract_stage::kind;
    use ember_core::completion::RecordHeader;

    let mut serving = join_restore_serving(16);
    declare_restore_graph(&mut serving);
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
    let resume = crate::contract_stage::Resume {
        prefix_len: 64,
        prefix_slot: 1,
        snapshot_slot: 4,
        generation: 9,
        page_base: 0,
    };
    let good = |_graph: &str, sequence: i64, consumed: i64, generated: i64| RecordHeader {
        generation: 9,
        sequence,
        consumed,
        generated,
        sampled: -1,
        status: 2,
        error: 0,
        reserved: 0,
    };

    let init = mtp_report("init1", 1, None);
    assert_eq!(
        serving.mtp_state_transfer_row(&resume, &init, kind::INIT, &good("init1", 1, 0, 0), 0),
        None,
        "a fresh init row is this request's"
    );
    let mut wrong = good("init1", 1, 0, 0);
    wrong.generation = 8;
    assert!(
        matches!(
            serving.mtp_state_transfer_row(&resume, &init, kind::INIT, &wrong, 0),
            Some((kind::INIT, StateTransferRefusal::Mismatch(_)))
        ),
        "an init row from another generation is refused"
    );

    let restore = mtp_report("restore1", 2, None);
    assert_eq!(
        serving.mtp_state_transfer_row(
            &resume,
            &restore,
            kind::RESTORE,
            &good("restore1", 2, 64, 0),
            0,
        ),
        None,
        "the admitted prefix is the restore endpoint"
    );
    assert!(
        matches!(
            serving.mtp_state_transfer_row(
                &resume,
                &restore,
                kind::RESTORE,
                &good("restore1", 2, 48, 0),
                0,
            ),
            Some((kind::RESTORE, StateTransferRefusal::Mismatch(_)))
        ),
        "a restore at another endpoint is refused"
    );
    let mut refused = good("restore1", 2, 64, 0);
    refused.status = 3;
    assert!(
        matches!(
            serving.mtp_state_transfer_row(&resume, &restore, kind::RESTORE, &refused, 0),
            Some((kind::RESTORE, StateTransferRefusal::Device { .. }))
        ),
        "a package-refused restore is a refusal"
    );

    let snapshot = mtp_report("snapshot1", 3, Some(80));
    assert_eq!(
        serving.mtp_state_transfer_row(
            &resume,
            &snapshot,
            kind::SNAPSHOT,
            &good("snapshot1", 3, 80, 0),
            0,
        ),
        None,
        "a snapshot at its staged boundary is this request's"
    );
    assert!(
        matches!(
            serving.mtp_state_transfer_row(
                &resume,
                &snapshot,
                kind::SNAPSHOT,
                &good("snapshot1", 3, 96, 0),
                0,
            ),
            Some((kind::SNAPSHOT, StateTransferRefusal::Mismatch(_)))
        ),
        "a snapshot at another endpoint is refused"
    );
    assert_eq!(
        serving.mtp_state_transfer_row(&resume, &snapshot, kind::SNAPSHOT, &refused, 0),
        None,
        "status 3 keeps the dense retry policy (the row may carry a previous launch)"
    );

    // The publisher frame's prompt-end snapshot follows the sampling
    // prefill, so its row reports `generated = 1` (the admission token).
    // The expected count is the rung's, not a constant: refusing it ended
    // every cache-off `--mtp` request.
    let prompt_end = mtp_report("snapshot1", 4, Some(96));
    assert!(
        matches!(
            serving.mtp_state_transfer_row(
                &resume,
                &prompt_end,
                kind::SNAPSHOT,
                &good("snapshot1", 4, 96, 1),
                0,
            ),
            Some((kind::SNAPSHOT, StateTransferRefusal::Mismatch(_)))
        ),
        "a post-sampling row at generated 0 is not this launch's"
    );
    assert_eq!(
        serving.mtp_state_transfer_row(
            &resume,
            &prompt_end,
            kind::SNAPSHOT,
            &good("snapshot1", 4, 96, 1),
            1,
        ),
        None,
        "the prompt-end snapshot reports the request's own one generated token"
    );
}

/// A cache-off `--mtp` one-lane request installs its lane and publishes its
/// admission token.
///
/// A fresh request that cannot store stages no snapshot: nothing could
/// restore the row, so the publisher ladder's prompt-end checkpoint is
/// dropped (`contract_stage::mtp_prefill_ladder`). The lane runs its
/// admission and its sampling prefill, installs the sidecar and publishes
/// the first token. The per-rung validation still takes a rung's expected
/// generated count from the ladder (`state.reports[..k]`), as the dense
/// loop and `helios/src/scheduler.rs:2381-2397` do; this shape has no
/// snapshot rung left to validate.
///
/// Failing before: the prompt-end snapshot ran after the sampling prefill
/// and its row was validated against a constant 0, which ended the lane
/// (`StateTransferRefused`, no token published). It now never stages.
#[test]
fn a_cache_off_mtp_lane_reaches_decode_and_publishes_its_admission_token() {
    use crate::contract_stage::kind;

    let mut serving = replay_serving(false, &[], false);
    for (name, kind) in [
        ("prefill128", kind::PREFILL),
        ("snapshot1", kind::SNAPSHOT),
        ("speculative1x1", kind::SPECULATIVE),
    ] {
        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                pending_token: None,
                name: name.to_string(),
                kind,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            });
    }
    serving.mtp = true;
    // The replay contract declares no vocabulary; the synthetic admission
    // publishes a replay tokenizer id, so give the lane a bound it fits.
    serving.contracts.model.vocabulary = 1_024;
    // The builder's boot: `--mtp --session-cache off`. Neither cache is on,
    // so `mtp_store_boundary` is 0 and the fresh request keeps the
    // publisher's frame instead of the resume ladder.
    serving.prefix_cache = false;
    serving.session_cache = false;
    serving.prefill_split = 0;
    let ids: Vec<u32> = (0..96).collect();
    let resume = crate::contract_stage::Resume {
        prefix_len: 0,
        prefix_slot: 3,
        snapshot_slot: 4,
        generation: 9,
        page_base: 0,
    };
    let window: Vec<i32> = (0..6).collect();
    let store_boundary = serving.mtp_store_boundary(ids.len(), 0, 0);
    assert_eq!(
        store_boundary, 0,
        "a boot with both caches off schedules no checkpoint"
    );
    // The script must precede staging: a replay has no session page table.
    serving.scripted = Some(ScriptedRun {
        tokens: Vec::new(),
        stopped: false,
        seen_images: 0,
        seen_audio_tokens: 0,
        prefill_graphs: Vec::new(),
        stage_prefill: false,
        cache_boundary: 0,
        prefill_rows: Vec::new(),
        prefill_publications: Vec::new(),
        prefill_errors: Vec::new(),
    });
    let state = crate::contract_stage::with_prefill_chunk_cap(Some(128), || {
        serving.stage_mtp_lane(
            &ids,
            8,
            resume,
            &window,
            0,
            1,
            1,
            &ember_core::stage::Sampling::default(),
            EosPolicy::default(),
            false,
            store_boundary,
            0,
        )
    })
    .expect("the cache-off publisher ladder stages");
    assert_eq!(
        state
            .reports
            .iter()
            .map(|report| report.graph.as_str())
            .collect::<Vec<_>>(),
        vec!["init1", "prefill128"],
        "a fresh no-store ladder is the publisher's frame without a snapshot"
    );
    assert_eq!(
        state.last_prefill, 1,
        "the sampling prefill publishes the admission"
    );
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.ids = ids.clone();
    lane.resume = resume;
    lane.mtp_prefill = Some(Box::new(state));
    // One rung per production prefill step: the admission and the sampling
    // prefill. No snapshot rung exists to read a row for.
    for _ in 0..2 {
        serving
            .prefill_step(&mut lane)
            .expect("the cache-off ladder runs");
    }
    assert!(
        lane.failure.is_none(),
        "the cache-off lane has no state-transfer rung to refuse: {:?}",
        lane.failure.as_ref().map(std::string::ToString::to_string)
    );
    assert!(lane.mtp_prefill.is_none(), "the ladder completed");
    assert!(
        lane.mtp.is_some(),
        "the lane is installed for its speculative rounds"
    );
    assert!(
        !lane.done && !lane.stopped,
        "install leaves the request in decode, not finished"
    );
    assert!(
        !lane.out.is_empty(),
        "the admission token is the lane's first content"
    );
    assert!(lane.sent > 0, "the admission token reached the sink");
}

/// A lane at physical slot ≥ 1 validates the completion row **it** published,
/// not the table's base.
///
/// The completion table is per physical slot (`session::read_record_header`'s
/// doc): a lane staged for slot 1 writes row 1, so a read at row 0 validates
/// its restore against lane 0's record — which the publisher may have
/// cleared, or another live request may own. The script is the row source
/// the device read stands in for; it holds lane 0's package-refused restore
/// and this lane's own usable row. The decision must take this lane's row
/// and refuse the opposite shape.
#[test]
fn an_mtp_state_transfer_row_is_read_at_the_lanes_own_slot() {
    use crate::contract_stage::kind;
    use ember_core::completion::RecordHeader;

    let mut serving = join_restore_serving(16);
    declare_restore_graph(&mut serving);
    let row = |status: i64| RecordHeader {
        generation: 9,
        sequence: 1,
        consumed: 64,
        generated: 0,
        sampled: -1,
        status,
        error: 0,
        reserved: 0,
    };
    let script = |rows: Vec<(usize, i64, RecordHeader)>| ScriptedRun {
        tokens: Vec::new(),
        stopped: false,
        seen_images: 0,
        seen_audio_tokens: 0,
        prefill_graphs: Vec::new(),
        stage_prefill: false,
        cache_boundary: 0,
        prefill_rows: rows,
        prefill_publications: Vec::new(),
        prefill_errors: Vec::new(),
    };
    // Lane 0's restore is the package's own refusal; this ladder's slot-1
    // row answers with the same facts at status 2.
    serving.scripted = Some(script(vec![(0, 0, row(3)), (0, 1, row(2))]));

    let mut state = mtp_staged_ladder(96, 64, 1, 9, 64, 96);
    state.reports.insert(0, mtp_report("restore1", 1, None));
    state.last_prefill += 1;
    state.resume.prefix_slot = 1;
    assert_eq!(state.slot, 1, "the fixture's ladder is at slot 1");

    let refusal = serving
        .mtp_state_transfer_refusal(&state, 0)
        .expect("a scripted row is readable");
    assert!(
        refusal.is_none(),
        "slot 1's own usable row is not a refusal; the read took lane 0's: {refusal:?}"
    );

    // The opposite direction is a refusal: the row at the lane's own slot
    // is the one the package refused.
    serving.scripted = Some(script(vec![(0, 0, row(2)), (0, 1, row(3))]));
    let refusal = serving
        .mtp_state_transfer_refusal(&state, 0)
        .expect("a scripted row is readable");
    assert!(
        matches!(
            refusal,
            Some((
                kind::RESTORE,
                StateTransferRefusal::Device { status: 3, .. }
            ))
        ),
        "the lane's own refused restore is a refusal: {refusal:?}"
    );
}

/// A refused restore row on a pooled MTP lane ends the lane, counts the
/// refusal and drops the entry; the scripted replay stages the same
/// decision the device path takes.
#[test]
fn a_refused_mtp_restore_row_ends_a_pooled_lane_and_counts() {
    use ember_core::completion::RecordHeader;

    let page = 16usize;
    let mut serving = join_restore_serving(page);
    declare_restore_graph(&mut serving);
    serving.mtp = true;
    serving.kv_pool = Some(PagePool::new(16));
    serving.backed = Some(BackedPages {
        pages: 16,
        page_bytes: 1024,
    });
    let tokens: Vec<u32> = (0..64).collect();
    let _lease = store_pooled_entry(&mut serving, tokens, 1, 64, 8, StateArm::Dense);
    assert_eq!(serving.cached.len(), 1);
    serving.scripted = Some(ScriptedRun {
        tokens: Vec::new(),
        stopped: false,
        seen_images: 0,
        seen_audio_tokens: 0,
        prefill_graphs: Vec::new(),
        stage_prefill: false,
        cache_boundary: 0,
        prefill_rows: vec![(
            0,
            1,
            RecordHeader {
                generation: 9,
                sequence: 1,
                consumed: 64,
                generated: 0,
                sampled: -1,
                status: 3,
                error: 0,
                reserved: 0,
            },
        )],
        prefill_publications: Vec::new(),
        prefill_errors: Vec::new(),
    });

    let mut state = mtp_staged_ladder(96, 64, 1, 9, 64, 96);
    state.reports.insert(0, mtp_report("restore1", 1, None));
    state.last_prefill += 1;
    state.resume.prefix_slot = 1;
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.slot = 1;
    lane.state_slot = 9;
    lane.resume = state.resume;
    lane.mtp_prefill = Some(Box::new(state));

    serving
        .mtp_prefill_step(&mut lane)
        .expect("the refused row is a typed lane failure, not a panic");
    assert_eq!(
        serving.metrics.prefix_refused_restores, 1,
        "the MTP restore is counted (ember_prefix_refused_restores_total)"
    );
    assert!(lane.done, "a pooled MTP restore refusal ends the lane");
    assert!(
        lane.failure
            .as_ref()
            .is_some_and(|e| e.downcast_ref::<StateTransferRefused>().is_some()),
        "the lane carries the typed refusal: {:?}",
        lane.failure.as_ref().map(|e| e.to_string())
    );
    assert!(
        serving.cached.iter().all(|entry| entry.poisoned),
        "the entry whose row was refused is either removed or poisoned"
    );
    assert!(
        lane.mtp_prefill.is_none(),
        "the refused ladder is not retained"
    );
}

/// A refused restore on a boot that owns its whole page window re-stages
/// the fresh publisher ladder: `init` plus the store-boundary snapshot, and
/// the caller reports the replacement resume.
#[test]
fn a_refused_mtp_restore_replans_single_path_as_a_full_prefill() {
    use crate::contract_stage::kind;

    let mut serving = join_restore_serving(16);
    declare_restore_graph(&mut serving);
    for (name, kind) in [
        ("snapshot1", kind::SNAPSHOT),
        ("speculative1x1", kind::SPECULATIVE),
        ("prefill128", kind::PREFILL),
    ] {
        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                pending_token: None,
                name: name.to_string(),
                kind,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            });
    }
    let ids: Vec<u32> = (0..96).collect();
    let window: Vec<i32> = (0..8).collect();
    let state = mtp_staged_ladder(ids.len(), 64, 0, 1, 64, ids.len());
    let restaged = serving
        .mtp_refuse_single_transfer(
            &state,
            MtpStateRefusal {
                kind: kind::RESTORE,
                refusal: StateTransferRefusal::Device {
                    status: 3,
                    error: 0,
                },
                graph: "restore1".to_string(),
            },
            &ids,
            8,
            &window,
            0,
            1,
            8,
            &ember_core::stage::Sampling::default(),
            EosPolicy::default(),
            false,
            false,
            80,
        )
        .expect("a static-slice restore re-plans");
    assert_eq!(
        restaged.resume.prefix_len, 0,
        "the replacement is a full prefill"
    );
    assert!(restaged.hit_refused, "the caller closes the hit as refused");
    assert!(
        restaged.reports[0].graph.starts_with("init"),
        "the fresh ladder starts from init: {:?}",
        restaged.reports[0].graph
    );
    assert!(
        restaged
            .reports
            .iter()
            .all(|report| !report.graph.starts_with("restore")),
        "no restore rung survives the re-plan"
    );
    assert_eq!(serving.metrics.prefix_refused_restores, 1);
}

/// A production MTP join admitted against a seeded session cache reports the
/// staged speculative state to the plan, and the plan names the suffix rung
/// with `Speculative` on every rank. This is the restored-join arm the
/// ticket asks for; the round below is the plan-armed speculative launch.
#[test]
fn four_ranks_restore_an_mtp_join_and_speculate() {
    use crate::mtp_serve::SpecArm;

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
    let results: Vec<(usize, crate::launch_plan::StepPlan, Vec<i64>, usize)> =
        std::thread::scope(|scope| {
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
                        serving.mtp = true;
                        declare_restore_graph(&mut serving);
                        let catalog = mtp_seam_catalog();
                        serving.mtp_policy = mtp_seam_policy(&catalog);
                        serving.mtp_catalog = Some(catalog);
                        serving.mtp_costs.observe_dense(
                            1,
                            6_500,
                            crate::mtp_serve::RoundKind::Steady,
                        );
                        serving.mtp_acceptance =
                            crate::mtp_serve::AcceptanceEstimate::official_prior();
                        assert_eq!(store_join_prefix(&mut serving, &ids), span);
                        admission.enter_wave(rank, 1).expect("rank enters");
                        admission.set_live(rank, 1);
                        ready.wait();
                        ready.wait();
                        let mut lane = join_boundary(&mut serving, &admission, rank, &body);
                        assert_eq!(
                            lane.resume.prefix_len, span,
                            "rank {rank}: the restored span"
                        );
                        // The staged ladder the real `prepare_mtp_lane`
                        // installs: the restore and suffix rung, unlaunched.
                        lane.prefill = None;
                        lane.mtp = None;
                        lane.mtp_launches = 0;
                        lane.mtp_prefill = Some(Box::new(mtp_staged_ladder(
                            ids.len(),
                            span,
                            lane.slot,
                            crate::contract_stage::speculative_state_slot(lane.slot, 8),
                            span,
                            span + 512,
                        )));
                        let joining = vec![lane];
                        let mut decoding = test_live(pair().0);
                        decoding.slot = 1;
                        decoding.streaming = false;
                        let lives = vec![decoding];
                        let plan = serving
                            .submit_step_plan(
                                &lives,
                                &joining,
                                1,
                                false,
                                &std::collections::BTreeSet::new(),
                            )
                            .expect("the MTP join plan");
                        assert_eq!(
                            plan.prefix(0),
                            Some(span),
                            "rank {rank}: the plan names the restored span"
                        );
                        assert_eq!(
                            plan.arms.get(&0).copied(),
                            Some(SpecArm::Speculative),
                            "rank {rank}: the staged MTP lane is speculative"
                        );
                        let work = plan.work.as_ref().expect("a prefill decision");
                        assert_eq!(
                            (work.prefill[0].start, work.prefill[0].end),
                            (span, span + 512),
                            "rank {rank}: only the suffix is planned"
                        );
                        assert!(work.restage.is_empty());
                        // The join's arm is the plan's installed table; a
                        // restored join must choose the speculative branch.
                        serving.current_plan = Some(plan.clone());
                        assert_eq!(
                            serving.mtp_speculation_arm(1, 0),
                            (
                                SpecArm::Speculative,
                                crate::mtp_serve::ArmReason::ProbeSpeculative
                            ),
                            "rank {rank}: the restored join speculates"
                        );
                        // One plan-armed round on the real catalog seam.
                        let (sidecar, mut device) =
                            mtp_seam_lane(GENERATION as i64, ids.len(), 900, 8, 512);
                        let catalog = serving.mtp_catalog.clone().expect("catalog");
                        let policy = mtp_seam_policy(&catalog);
                        let costs = crate::mtp_serve::RoundCosts::new();
                        let round = catalog
                            .plan_with_costs(std::slice::from_ref(&sidecar), &policy, &costs)
                            .expect("a one-lane speculative plan");
                        assert!(round.named.graph.width > 1);
                        let length = round.lengths[0].expect("a reserved length");
                        let offered = (length.saturating_sub(1)).min(round.named.graph.drafts);
                        let drafts: Vec<u32> =
                            (0..offered as u32).map(|index| 100 + index).collect();
                        let accepted = offered.min(2);
                        let record = device.round(
                            &round.named.graph,
                            &sidecar.limits,
                            &drafts,
                            accepted,
                            999,
                        );
                        let layout = ember_core::completion::RecordLayout::from_shape(&[2, 16, 24])
                            .expect("the measured table");
                        let table = mtp_seam_record_table(layout, &[(0, 0, record.clone())]);
                        let mut lanes = [sidecar];
                        let (commits, _) = crate::mtp_batch::run_wave_with_costs(
                            &catalog,
                            &mut lanes,
                            &[0],
                            &policy,
                            &costs,
                            |_plan, _lanes| Ok((layout, 0, table.clone(), vec![record.sampled])),
                        )
                        .expect("the restored join's round launches");
                        let accepted = match &commits[0] {
                            crate::mtp_batch::LaneCommit::Committed(outcome) => {
                                assert_eq!(outcome.publish.accepted, accepted);
                                outcome.publish.accepted
                            }
                            other => panic!("rank {rank}: the round was refused: {other:?}"),
                        };
                        assert!(accepted > 0, "rank {rank}: a speculative accept");
                        (
                            rank,
                            (*plan).clone(),
                            serving.prefill_turns.clone(),
                            accepted,
                        )
                    })
                })
                .collect();
            ready.wait();
            assert!(admission.announce_join(2, 1, &[false; RANKS]));
            ready.wait();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("a rank thread"))
                .collect()
        });
    assert_eq!(results.len(), RANKS);
    for (rank, plan, turns, accepted) in &results {
        assert_eq!(*accepted, results[0].3, "rank {rank}: accepted tokens");
        assert_eq!(*plan, results[0].1, "rank {rank}: the same plan");
        assert_eq!(
            *turns, results[0].2,
            "rank {rank}: no turn ran before the plan"
        );
        assert_eq!(
            plan.arms.get(&0).copied(),
            Some(crate::mtp_serve::SpecArm::Speculative)
        );
    }
    assert_eq!(plan_world.abort_reason(), None);
}

/// Four ranks restore the same MTP join and the step plan advances its
/// publisher ladder **one rung per boundary**, at the joiner's
/// `--admission-prefill-chunk` width. The trace is asserted at the same
/// seam: each rank emits one `[ mtp ] prefill 1 launches` line per
/// boundary, and the last line carries the admission record. This is
/// known risk 9's CPU check: the pre-fix shape
/// launched the whole ladder in one synchronous loop, so a live cohort
/// stalled behind every suffix rung at one boundary.
#[test]
fn four_ranks_chunk_step_an_mtp_join_one_rung_per_boundary() {
    use std::sync::{Arc, Barrier};

    const RANKS: usize = 4;
    const GENERATION: u64 = 9;
    const PAGE: usize = 16;
    const RUNGS: usize = 3;
    let (body, ids) = join_prompt(PAGE);
    let span = ids.len().saturating_sub(1) / PAGE * PAGE;
    assert!(span > 0 && span < ids.len(), "a hit needs a suffix");
    let suffix = ids.len() - span;
    assert!(suffix >= RUNGS, "the fixture suffix needs {RUNGS} rungs");
    let admission = Arc::new(crate::continuous::WorldAdmission::with_timeout(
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
    let ready = Arc::new(Barrier::new(RANKS + 1));
    let results: Vec<(
        usize,
        Vec<(usize, usize, usize)>,
        Vec<i64>,
        usize,
        Vec<String>,
    )> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|rank| {
                let admission = Arc::clone(&admission);
                let plan_world = Arc::clone(&plan_world);
                let ready = Arc::clone(&ready);
                let body = body.clone();
                let ids = ids.clone();
                scope.spawn(move || {
                    crate::serve_log::capture_mtp_prefill_lines();
                    let mut serving = join_restore_serving(PAGE);
                    serving.world = true;
                    serving.rank = rank;
                    serving.test_world = Some(plan_world);
                    serving.generation = GENERATION;
                    serving.mtp = true;
                    // The synthetic admission the scripted rung stands
                    // in for still passes the product vocabulary gate.
                    serving.contracts.model.vocabulary = 248_320;
                    declare_restore_graph(&mut serving);
                    let catalog = mtp_seam_catalog();
                    serving.mtp_policy = mtp_seam_policy(&catalog);
                    serving.mtp_catalog = Some(catalog);
                    assert_eq!(store_join_prefix(&mut serving, &ids), span);
                    admission.enter_wave(rank, 1).expect("rank enters");
                    admission.set_live(rank, 1);
                    ready.wait();
                    ready.wait();
                    let mut lane = join_boundary(&mut serving, &admission, rank, &body);
                    assert_eq!(
                        lane.resume.prefix_len, span,
                        "rank {rank}: the restored span"
                    );
                    // The real `prepare_mtp_lane` stages one rung per
                    // `--admission-prefill-chunk`; this is that ladder
                    // without a package frame.
                    lane.prefill = None;
                    lane.mtp = None;
                    lane.mtp_launches = 0;
                    let slot = lane.slot;
                    lane.mtp_prefill = Some(Box::new(mtp_chunked_ladder(
                        ids.len(),
                        span,
                        slot,
                        crate::contract_stage::speculative_state_slot(slot, 8),
                        span,
                        ids.len(),
                        RUNGS,
                    )));
                    let staged_rungs = lane
                        .mtp_prefill
                        .as_ref()
                        .expect("the staged ladder")
                        .reports
                        .len();
                    let mut joining = vec![lane];
                    let mut lives = vec![{
                        let mut decoding = test_live(pair().0);
                        decoding.slot = 1;
                        decoding.streaming = false;
                        decoding
                    }];
                    let mut first_error = None;
                    let mut turns = Vec::new();
                    let mut boundaries = 0usize;
                    while !joining.is_empty() {
                        let plan = serving
                            .submit_step_plan(
                                &lives,
                                &joining,
                                1 + boundaries as u64,
                                false,
                                &std::collections::BTreeSet::new(),
                            )
                            .unwrap_or_else(|error| {
                                panic!("rank {rank} boundary {boundaries}: {error:#}")
                            });
                        let work = plan.work.as_ref().expect("a prefill decision");
                        assert_eq!(
                            work.prefill.len(),
                            1,
                            "rank {rank} boundary {boundaries}: one rung is planned, \
                                     not the whole ladder"
                        );
                        let turn = work.prefill[0];
                        assert_eq!(turn.slot, slot);
                        let staged = joining[0].mtp_prefill.as_ref().expect("the rung");
                        let report = &staged.reports[staged.next];
                        assert_eq!(
                            (turn.start, turn.end),
                            (report.prompt_start, report.prompt_end),
                            "rank {rank} boundary {boundaries}: the planned window is \
                                     the next staged rung"
                        );
                        assert_eq!(
                            plan.arms.get(&slot).copied(),
                            Some(crate::mtp_serve::SpecArm::Speculative),
                            "rank {rank}: the restored join speculates"
                        );
                        turns.push((turn.start, turn.end, work.prefill.len()));
                        serving
                            .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut first_error)
                            .unwrap_or_else(|error| {
                                panic!("rank {rank} boundary {boundaries}: {error:#}")
                            });
                        assert!(
                            first_error.is_none(),
                            "rank {rank} boundary {boundaries}: {first_error:#?}"
                        );
                        boundaries += 1;
                        if let Some(state) =
                            joining.first().and_then(|lane| lane.mtp_prefill.as_ref())
                        {
                            assert_eq!(
                                state.next, boundaries,
                                "rank {rank}: exactly one rung launched per boundary"
                            );
                        }
                        assert!(
                            boundaries <= staged_rungs,
                            "rank {rank}: the ladder did not finish in {staged_rungs} \
                                     boundaries"
                        );
                    }
                    assert_eq!(
                        boundaries, staged_rungs,
                        "rank {rank}: one boundary per rung"
                    );
                    assert_eq!(
                        serving.prefill_turns,
                        vec![slot; staged_rungs],
                        "rank {rank}: one planned turn per boundary"
                    );
                    let join = lives
                        .iter()
                        .find(|lane| lane.slot == slot)
                        .expect("the restored join went live");
                    assert!(join.mtp.is_some(), "rank {rank}: sidecar installed");
                    assert_eq!(
                        join.mtp_launches, staged_rungs,
                        "rank {rank}: the launched rung count reaches the plan"
                    );
                    let trace = crate::serve_log::take_mtp_prefill_lines();
                    assert_eq!(
                        trace.len(),
                        staged_rungs,
                        "rank {rank}: one MTP prefill line per boundary"
                    );
                    for (index, line) in trace.iter().enumerate() {
                        assert!(
                            line.starts_with("[ mtp ] prefill 1 launches, slot="),
                            "rank {rank} rung {index}: {line}"
                        );
                    }
                    assert!(
                        trace
                            .last()
                            .is_some_and(|line| line.contains("admission=Some(Record")),
                        "rank {rank}: the last rung publishes the admission record"
                    );
                    // Clone rather than move: a `Drop` on `Serving` (the
                    // shutdown fence, forbids moving a field out,
                    // and this vector is one small test value.
                    (
                        rank,
                        turns,
                        serving.prefill_turns.clone(),
                        staged_rungs,
                        trace,
                    )
                })
            })
            .collect();
        ready.wait();
        assert!(admission.announce_join(2, 1, &[false; RANKS]));
        ready.wait();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread"))
            .collect()
    });
    assert_eq!(results.len(), RANKS);
    for (rank, turns, prefill_turns, rungs, trace) in &results {
        assert_eq!(*turns, results[0].1, "rank {rank}: the same rung schedule");
        assert_eq!(
            *prefill_turns, results[0].2,
            "rank {rank}: the same planned turns"
        );
        assert_eq!(*rungs, results[0].3, "rank {rank}: the same ladder");
        assert_eq!(*trace, results[0].4, "rank {rank}: the same trace");
        assert_eq!(
            turns.len(),
            RUNGS,
            "rank {rank}: {RUNGS} boundaries, not one drained ladder"
        );
    }
    assert_eq!(plan_world.abort_reason(), None);
}

/// A restored join's committed tokens equal a cold-prefill-then-MTP run's.
/// The restored sidecar comes from the suffix prefill record (the only
/// admission a resume ladder publishes), the cold one from the full
/// prefill's record. Both see the same device round, so any host difference
/// in the resume path — counters, lag or pending state — shows as a
/// different publication.
#[test]
fn a_restored_mtp_join_accepts_the_same_tokens_as_a_cold_prefill() {
    use crate::mtp_batch::LaneCommit;

    const RANKS: usize = 4;
    let catalog = mtp_seam_catalog();
    let policy = mtp_seam_policy(&catalog);
    let costs = crate::mtp_serve::RoundCosts::new();
    let results: Vec<(Vec<u32>, usize)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|_| {
                let catalog = catalog.clone();
                let costs = costs.clone();
                scope.spawn(move || {
                    // The same prompt and sampled admission token; only the
                    // record's submission sequence differs.
                    let restored = mtp_seam_record(9, 53, 900, 12, 52);
                    let cold = mtp_seam_record(9, 53, 900, 2, 52);
                    let mut published = Vec::new();
                    let mut accepted_tokens = 0;
                    for record in [restored, cold] {
                        let (host, mut device) = mtp_seam_lane_from_record(&record);
                        let round = catalog
                            .plan_with_costs(std::slice::from_ref(&host), &policy, &costs)
                            .expect("a one-lane speculative plan");
                        let length = round.lengths[0].expect("a reserved length");
                        let offered = (length.saturating_sub(1)).min(round.named.graph.drafts);
                        let drafts: Vec<u32> =
                            (0..offered as u32).map(|index| 200 + index).collect();
                        let accepted = offered.min(3);
                        let rec = device.round(
                            &round.named.graph,
                            &host.limits,
                            &drafts,
                            accepted,
                            1_000,
                        );
                        let layout = ember_core::completion::RecordLayout::from_shape(&[2, 16, 24])
                            .expect("the measured table");
                        let table = mtp_seam_record_table(layout, &[(0, 0, rec.clone())]);
                        let mut lanes = [host];
                        let (commits, _) = crate::mtp_batch::run_wave_with_costs(
                            &catalog,
                            &mut lanes,
                            &[0],
                            &policy,
                            &costs,
                            |_plan, _lanes| Ok((layout, 0, table.clone(), vec![rec.sampled])),
                        )
                        .expect("the round launches");
                        match &commits[0] {
                            LaneCommit::Committed(outcome) => {
                                published.push(outcome.publish.published.clone());
                                accepted_tokens = outcome.publish.accepted;
                            }
                            other => panic!("a refused round: {other:?}"),
                        }
                    }
                    assert_eq!(
                        published[0], published[1],
                        "the restored join published the cold run's tokens"
                    );
                    assert_eq!(accepted_tokens, 3);
                    (published[0].clone(), accepted_tokens)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread"))
            .collect()
    });
    assert_eq!(results.len(), RANKS);
    for (published, accepted) in &results {
        assert_eq!(
            *published, results[0].0,
            "every rank publishes the same tokens"
        );
        assert_eq!(*accepted, results[0].1);
    }
}

/// The `Record` a cold prefill and a restored suffix prefill publish for
/// the same lane. `draft_cursor` is the endpoint's cursor in both.
pub(crate) fn mtp_seam_record(
    generation: i64,
    prompt: usize,
    first: u32,
    sequence: i64,
    cursor: i64,
) -> ember_core::mtp::Record {
    let mut tokens = [-1i64; 8];
    tokens[0] = first as i64;
    ember_core::mtp::Record {
        generation,
        sequence,
        consumed: prompt as i64,
        generated: 1,
        sampled: first as i64,
        status: 1,
        error: 0,
        emitted: 1,
        offered: 0,
        accepted: 0,
        copy_mask: 0,
        draft_cursor: cursor,
        width: 1,
        tokens,
    }
}

pub(crate) fn mtp_seam_lane_from_record(
    record: &ember_core::mtp::Record,
) -> (crate::mtp_serve::ServingLane, ember_core::mtp::DeviceLane) {
    let lane = crate::mtp_serve::ServingLane::from_admission_record(
        record,
        record.generation,
        record.consumed as usize,
        record.sampled as u32,
        8,
        512,
        vec![248044],
        EosPolicy::default(),
        248320,
        false,
        false,
    )
    .expect("a valid admission");
    let device = ember_core::mtp::DeviceLane::new(
        record.generation,
        record.sequence,
        record.consumed as usize,
        record.sampled as u32,
        &lane.limits,
    );
    (lane, device)
}

/// One rank's cache lacks the restored prefix. The world demotes the lane
/// to token zero before any MTP rung runs: every rank returns the hit,
/// drops the staged MTP state, re-admits the miss and plans the first miss
/// rung from zero. The two-boundary handshake is the same one gave the
/// dense ladder.
#[test]
fn a_one_rank_mtp_restore_miss_demotes_on_every_rank() {
    const RANKS: usize = 4;
    const GENERATION: u64 = 9;
    const PAGE: usize = 16;
    const MISSED: usize = RANKS - 1;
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
    let results: Vec<(usize, crate::launch_plan::StepPlan, Vec<i64>, u64)> =
        std::thread::scope(|scope| {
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
                        serving.mtp = true;
                        declare_restore_graph(&mut serving);
                        let catalog = mtp_seam_catalog();
                        serving.mtp_policy = mtp_seam_policy(&catalog);
                        serving.mtp_catalog = Some(catalog);
                        if rank != MISSED {
                            assert_eq!(store_join_prefix(&mut serving, &ids), span);
                        }
                        admission.enter_wave(rank, 1).expect("rank enters");
                        admission.set_live(rank, 1);
                        ready.wait();
                        ready.wait();
                        let mut lane = join_boundary(&mut serving, &admission, rank, &body);
                        let reserved = if rank == MISSED { 0 } else { span };
                        assert_eq!(lane.resume.prefix_len, reserved);
                        let start = reserved;
                        lane.prefill = None;
                        lane.mtp = None;
                        lane.mtp_launches = 0;
                        lane.mtp_prefill = Some(Box::new(mtp_staged_ladder(
                            ids.len(),
                            reserved,
                            lane.slot,
                            crate::contract_stage::speculative_state_slot(lane.slot, 8),
                            start,
                            start + 512,
                        )));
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
                            .expect("the disagreeing MTP plan");
                        assert_eq!(
                            plan.admission
                                .restore(crate::launch_plan::LaneKey::new(GENERATION, 0)),
                            Some(None),
                            "rank {rank}: one cache miss is the world miss"
                        );
                        assert_eq!(plan.prefix(0), Some(0));
                        let work = plan.work.as_ref().expect("a work decision");
                        assert!(work.prefill.is_empty());
                        assert_eq!(work.restage, vec![0]);
                        serving
                            .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut first_error)
                            .expect("the demotion re-stages");
                        assert!(first_error.is_none(), "rank {rank}: {first_error:#?}");
                        assert!(serving.prefill_turns.is_empty());
                        let lane = lives.pop().expect("the re-staged lane");
                        assert_eq!(lane.resume.prefix_len, 0);
                        assert_eq!(lane.cache_boundary, 0);
                        assert!(lane.mtp.is_none(), "rank {rank}: no sidecar");
                        assert!(
                            lane.mtp_prefill.is_none(),
                            "rank {rank}: the refused staged ladder is gone"
                        );
                        assert_eq!(lane.mtp_launches, 0);
                        assert_eq!(serving.metrics.session_world_misses, 1);
                        // The next boundary stages the miss ladder from
                        // token zero and the plan prices its first rung.
                        let mut lane = lane;
                        lane.mtp_prefill = Some(Box::new(mtp_staged_ladder(
                            ids.len(),
                            0,
                            lane.slot,
                            crate::contract_stage::speculative_state_slot(lane.slot, 8),
                            0,
                            512,
                        )));
                        let joining = vec![lane];
                        let second = serving
                            .submit_step_plan(
                                &lives,
                                &joining,
                                2,
                                false,
                                &std::collections::BTreeSet::new(),
                            )
                            .expect("the miss plan");
                        assert_eq!(second.prefix(0), Some(0));
                        let work = second.work.as_ref().expect("a prefill decision");
                        assert_eq!(
                            (work.prefill[0].start, work.prefill[0].end),
                            (0, 512),
                            "rank {rank}: the miss rung starts at zero"
                        );
                        assert!(work.restage.is_empty());
                        (
                            rank,
                            (*second).clone(),
                            serving.prefill_turns.clone(),
                            serving.metrics.session_world_misses,
                        )
                    })
                })
                .collect();
            ready.wait();
            assert!(admission.announce_join(2, 1, &[false; RANKS]));
            ready.wait();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("a rank thread"))
                .collect()
        });
    assert_eq!(results.len(), RANKS);
    for (rank, plan, turns, misses) in &results {
        assert_eq!(plan.prefix(0), Some(0), "rank {rank}: the miss");
        assert_eq!(*turns, Vec::<i64>::new(), "rank {rank}: nothing launched");
        assert_eq!(*misses, 1);
        assert_eq!(*plan, results[0].1, "rank {rank}: the same plan");
    }
    assert_eq!(plan_world.abort_reason(), None);
}

/// A demoted join drops the refused attempt's MTP sidecar and launch count
/// before the miss re-stages. The re-stage rebuilds both from the fresh
/// admission; leaving the old ones would let speculative rounds read a
/// state block the miss re-leased.
#[test]
fn a_demoted_join_drops_the_mtp_sidecar() {
    let mut serving = join_restore_serving(16);
    let mut lane = test_live(pair().0);
    lane.slot = 1;
    lane.ids = vec![7; 64];
    lane.resume.prefix_len = 32;
    lane.mtp = Some(mtp_test_sidecar());
    lane.mtp_launches = 2;
    let mut siblings = Vec::new();
    serving
        .demote_join_hit(&mut lane, &mut siblings)
        .expect("the miss admission");
    assert!(lane.mtp.is_none(), "the refused sidecar is gone");
    assert_eq!(lane.mtp_launches, 0, "the refused launch count is gone");
    assert_eq!(lane.cache_boundary, 0);
}

/// A fresh MTP request stores from the checkpoint its publisher-resume
/// ladder wrote at a whole page. The boundary, not the boot's `--mtp`
/// flag, is the gate: a lane that took no snapshot has `cache_boundary = 0`
/// and stores nothing.
#[test]
fn an_mtp_miss_stores_at_the_snapshot_boundary() {
    let page = 16usize;
    let ids: Vec<u32> = (0..64).collect();
    let boundary = synthetic_span(ids.len(), page);
    let mut serving = session_store_serving(page);
    serving.mtp = true;
    declare_restore_graph(&mut serving);
    let stored = serving.prefix_store(
        &ids,
        boundary,
        boundary,
        false,
        1,
        0,
        &[],
        None,
        ids.len() / page,
        // The publisher-resume ladder is the speculative arm's prefill, so
        // its checkpoint is the one this boot may restore.
        StateArm::Speculative,
        &[],
        false,
    );
    assert!(stored, "an MTP miss with a checkpoint stored no entry");
    assert_eq!(
        serving.cached.front().map(|entry| entry.key.span()),
        Some(boundary),
        "the entry advertises the page boundary the ladder snapshotted"
    );

    // The legacy path has no session boundary to recompute from: the
    // recorded checkpoint itself must be the page span being advertised.
    // A publisher ladder that closed at the prompt end records
    // `cache_boundary = prompt_len`, which is ahead of the page span.
    let mut legacy = session_store_serving_with(page, false);
    legacy.mtp = true;
    declare_restore_graph(&mut legacy);
    assert!(
        !legacy.prefix_store(
            &ids,
            ids.len(),
            ids.len(),
            false,
            1,
            0,
            &[],
            None,
            ids.len() / page,
            StateArm::Speculative,
            &[],
            false,
        ),
        "an MTP store named a row past the advertised page span"
    );
    assert!(legacy.cached.is_empty());

    // The control: no snapshot (a caching-off store ladder, or a prompt
    // with no whole page) leaves nothing.
    let mut control = session_store_serving(page);
    control.mtp = true;
    assert!(
        !control.prefix_store(
            &ids,
            0,
            0,
            false,
            1,
            0,
            &[],
            None,
            ids.len() / page,
            StateArm::Speculative,
            &[],
            false,
        ),
        "an MTP lane with no checkpoint stored an entry"
    );
    assert!(control.cached.is_empty());
}

/// Every early gate in `prefix_store` moves the suppressed-store counter
/// once, under a stable reason. A suppressed store used to be silent, so a
/// replay could not attribute a hit-rate drop.
#[test]
fn a_suppressed_session_store_is_counted_by_reason() {
    let page = 16usize;
    let ids: Vec<u32> = (0..48).collect();
    let span = synthetic_span(ids.len(), page);
    assert_eq!(span, 32, "the fixture needs a whole page and a suffix");
    let count = |serving: &Serving, reason: &str| {
        serving
            .metrics
            .session_store_suppressed
            .get(reason)
            .copied()
            .unwrap_or(0)
    };

    // A scratch fallback row is not part of the snapshot ring.
    let mut serving = session_store_serving(page);
    assert!(!serving.prefix_store(
        &ids,
        span,
        span,
        false,
        0,
        0,
        &[],
        None,
        3,
        StateArm::Dense,
        &[],
        false,
    ));
    assert_eq!(count(&serving, "row_not_in_ring"), 1);
    assert!(serving.metrics.session_store_suppressed.len() == 1);

    // No accepted checkpoint.
    let mut serving = session_store_serving(page);
    assert!(!serving.prefix_store(
        &ids,
        0,
        span,
        false,
        1,
        0,
        &[],
        None,
        3,
        StateArm::Dense,
        &[],
        false,
    ));
    assert_eq!(count(&serving, "no_checkpoint"), 1);

    // A boundary that is not a whole page at or below the session end.
    let mut serving = session_store_serving(page);
    assert!(!serving.prefix_store(
        &ids,
        page + 1,
        span,
        false,
        1,
        0,
        &[],
        None,
        3,
        StateArm::Dense,
        &[],
        false,
    ));
    assert_eq!(count(&serving, "not_whole_span"), 1);

    // A pooled boot needs the lease that backs the entry.
    let mut serving = session_store_serving(page);
    serving.kv_pool = Some(PagePool::new(8));
    assert!(!serving.prefix_store(
        &ids,
        span,
        span,
        false,
        1,
        0,
        &[],
        None,
        3,
        StateArm::Dense,
        &[],
        false,
    ));
    assert_eq!(count(&serving, "lease_too_short"), 1);

    // A store whose prefix pages overlap the row's own alias.
    let mut serving = session_store_serving(page);
    serving.snapshot_pages = std::iter::once(4..6).collect();
    assert!(!serving.prefix_store(
        &ids,
        span,
        span,
        false,
        1,
        4,
        &[],
        None,
        3,
        StateArm::Dense,
        &[],
        false,
    ));
    assert_eq!(count(&serving, "alias_overlap"), 1);

    // A boot that never proved its package identity.
    let mut serving = session_store_serving(page);
    serving.prefix_boot = None;
    assert!(!serving.prefix_store(
        &ids,
        span,
        span,
        false,
        1,
        0,
        &[],
        None,
        3,
        StateArm::Dense,
        &[],
        false,
    ));
    assert_eq!(count(&serving, "no_boot"), 1);

    // An MTP boot without a restore graph publishes nothing a hit can read.
    let mut serving = session_store_serving(page);
    serving.mtp = true;
    assert!(!serving.prefix_store(
        &ids,
        span,
        span,
        false,
        1,
        0,
        &[],
        None,
        3,
        StateArm::Dense,
        &[],
        false,
    ));
    assert_eq!(count(&serving, "no_restore_graph"), 1);

    // An MTP legacy store must name exactly the row its ladder snapshotted.
    let mut serving = session_store_serving_with(page, false);
    serving.mtp = true;
    declare_restore_graph(&mut serving);
    assert!(!serving.prefix_store(
        &ids,
        span + 1,
        span,
        false,
        1,
        0,
        &[],
        None,
        3,
        StateArm::Speculative,
        &[],
        false,
    ));
    assert_eq!(count(&serving, "not_the_checkpoint"), 1);

    // The same `--mtp` boot stores a page-whole checkpoint from the
    // speculative arm: that is the shape the publisher-resume ladder
    // stages, so the gate refuses the untrimmed endpoint, not the arm.
    let mut serving = session_store_serving_with(page, false);
    serving.mtp = true;
    declare_restore_graph(&mut serving);
    assert!(
        serving.prefix_store(
            &ids,
            span,
            span,
            false,
            1,
            0,
            &[],
            None,
            3,
            StateArm::Speculative,
            &[],
            false,
        ),
        "a page-whole speculative checkpoint stores on an --mtp boot"
    );
    assert_eq!(count(&serving, "not_the_checkpoint"), 0);

    // A dense-arm checkpoint stores on that boot. A one-lane admission that
    // selects it is forced to the dense prefill (`ArmReason::DenseCheckpoint`),
    // so there is no `dense_arm` suppression to count.
    let mut serving = session_store_serving_with(page, false);
    serving.mtp = true;
    declare_restore_graph(&mut serving);
    assert!(serving.prefix_store(
        &ids,
        span,
        span,
        false,
        1,
        0,
        &[],
        None,
        3,
        StateArm::Dense,
        &[],
        false,
    ));
    assert_eq!(count(&serving, "dense_arm"), 0);
    assert_eq!(
        serving.cached.len(),
        1,
        "the dense probe's checkpoint is stored"
    );

    // An equal span: the resident entry already serves every future turn.
    let mut serving = session_store_serving(page);
    assert!(
        serving.prefix_store(
            &ids,
            span,
            span,
            false,
            1,
            0,
            &[],
            None,
            3,
            StateArm::Dense,
            &[],
            false,
        ),
        "the first store takes the span"
    );
    assert!(!serving.prefix_store(
        &ids,
        span,
        span,
        false,
        1,
        0,
        &[],
        None,
        3,
        StateArm::Dense,
        &[],
        false,
    ));
    assert_eq!(count(&serving, "equal_span"), 1);
    assert_eq!(
        serving.metrics.session_store_suppressed.len(),
        1,
        "the successful store added no suppression"
    );

    // A pinned lineage copy cannot be moved aside.
    let mut serving = session_store_serving(page);
    let boot = serving.prefix_boot.clone().expect("the fixture boot");
    let key =
        store_key(&boot, &ids[..span], false, &serving.render, span).expect("the store's key");
    let render = prefix_render(false, &serving.render);
    let mut resident = cached_for(&boot, &ids[..page], 3, 0, 1);
    resident.key = boot.key(ids[..page].to_vec(), render);
    resident.in_use = true;
    assert!(
        same_session_lineage(&resident, &key, &ids[..span]),
        "the fixture entry is the same lineage"
    );
    serving.cached.push_back(resident);
    assert!(!serving.prefix_store(
        &ids,
        span,
        span,
        false,
        1,
        0,
        &[],
        None,
        3,
        StateArm::Dense,
        &[],
        false,
    ));
    assert_eq!(count(&serving, "lineage_pinned"), 1);
}

/// The hit half of the media gate: the same token prefix is cacheable and
/// restorable for text, but a media store with those ids must leave nothing
/// a text request can restore.
#[test]
fn a_text_prompt_sharing_a_media_prompts_prefix_gets_no_hit() {
    let page = 16usize;
    let ids: Vec<u32> = (0..64).collect();
    let mut prompt = ids.clone();
    prompt.extend([900, 901]);

    let mut text = session_store_serving(page);
    assert!(
        text.prefix_store(
            &ids,
            synthetic_span(ids.len(), page),
            synthetic_span(ids.len(), page),
            false,
            1,
            0,
            &[],
            None,
            4,
            crate::prefix_cache::StateArm::Dense,
            &[],
            false,
        ),
        "a text store of the same prompt is eligible"
    );
    let text_hit = admitted_lookup(
        text.prefix_boot.as_ref().expect("boot"),
        &text.cached,
        &prompt,
        prefix_render(false, &text.render),
        8,
        page,
    );
    assert_eq!(text_hit.index, Some(0), "the control text store restores");

    let mut media = session_store_serving(page);
    let images = [vision_image(1, 4)];
    assert!(
        !media.prefix_store(
            &ids,
            synthetic_span(ids.len(), page),
            synthetic_span(ids.len(), page),
            false,
            1,
            0,
            &[],
            None,
            4,
            crate::prefix_cache::StateArm::Dense,
            &images,
            false,
        ),
        "the media miss must not store"
    );
    let media_hit = admitted_lookup(
        media.prefix_boot.as_ref().expect("boot"),
        &media.cached,
        &prompt,
        prefix_render(false, &media.render),
        8,
        page,
    );
    assert_eq!(
        media_hit.index, None,
        "a text request must not restore KV conditioned on media"
    );
}

/// The suppression counter is labelled by the first refusing gate and its
/// document is stable: one HELP/TYPE block, one series per reason in
/// `BTreeMap` order, and a flat zero when nothing was suppressed.
#[test]
fn session_store_suppression_metrics_are_labelled_and_stable() {
    let boot = test_boot(0x11, 16);
    let entries = std::collections::VecDeque::new();
    let hook = ServingPrefixHook::new();
    let mut view = prefix_metrics_view_from(&entries, 16, &boot, &hook);
    view.session_cache = true;
    let mut metrics = Metrics::default();
    metrics
        .session_store_suppressed
        .insert("pin_during_eviction", 2);
    metrics.session_store_suppressed.insert("no_checkpoint", 1);
    let body = metrics_body_full(&metrics, None, Some(&view));
    assert!(
        body.contains("ember_session_store_suppressed_total{reason=\"no_checkpoint\"} 1\n"),
        "{body}"
    );
    assert!(
        body.contains("ember_session_store_suppressed_total{reason=\"pin_during_eviction\"} 2\n"),
        "{body}"
    );
    assert_eq!(
        body.matches("ember_session_store_suppressed_total{reason=")
            .count(),
        2,
        "one series per suppressed reason:\n{body}"
    );
    assert_eq!(
        body.matches("# TYPE ember_session_store_suppressed_total counter")
            .count(),
        1,
        "the counter must declare its TYPE once:\n{body}"
    );
    assert_eq!(
        body.matches("# HELP ember_session_store_suppressed_total")
            .count(),
        1,
        "the counter must declare its HELP once:\n{body}"
    );
    let json = metrics_json_full(&metrics, None, Some(&view));
    assert_eq!(
        json["ember_session_store_suppressed_total{reason=\"no_checkpoint\"}"],
        1
    );
    assert_eq!(
        json["ember_session_store_suppressed_total{reason=\"pin_during_eviction\"}"],
        2
    );
    let empty = metrics_body_full(&Metrics::default(), None, Some(&view));
    assert!(
        empty.contains("\nember_session_store_suppressed_total 0\n"),
        "an empty map must still name the metric:\n{empty}"
    );
}

/// A turn that staged no checkpoint suppresses its store before any span
/// work, and says why.
#[test]
fn a_store_without_a_checkpoint_counts_no_checkpoint() {
    let page = 16usize;
    let ids: Vec<u32> = (0..64).collect();
    let mut serving = session_store_serving(page);
    assert!(!serving.prefix_store(
        &ids,
        0,
        0,
        false,
        1,
        0,
        &[],
        None,
        4,
        StateArm::Dense,
        &[],
        false
    ));
    assert_eq!(
        serving
            .metrics
            .session_store_suppressed
            .get("no_checkpoint"),
        Some(&1)
    );
}

/// A scratch fallback row is not part of the ring, so its store is
/// suppressed as `row_not_in_ring`.
#[test]
fn a_scratch_row_suppresses_a_session_store_by_reason() {
    let page = 16usize;
    let ids: Vec<u32> = (0..64).collect();
    let mut serving = session_store_serving(page);
    assert!(!serving.prefix_store(
        &ids,
        32,
        32,
        false,
        999,
        0,
        &[],
        None,
        2,
        StateArm::Dense,
        &[],
        false
    ));
    assert_eq!(
        serving
            .metrics
            .session_store_suppressed
            .get("row_not_in_ring"),
        Some(&1)
    );
}

/// The session row is an exact endpoint: a boundary that is not a whole
/// page cannot be advertised, so nothing is stored.
#[test]
fn a_non_page_multiple_boundary_counts_not_whole_span() {
    let page = 16usize;
    let ids: Vec<u32> = (0..64).collect();
    let mut serving = session_store_serving(page);
    assert!(!serving.prefix_store(
        &ids,
        40,
        synthetic_span(ids.len(), page),
        false,
        1,
        0,
        &[],
        None,
        2,
        crate::prefix_cache::StateArm::Dense,
        &[],
        false,
    ));
    assert_eq!(
        serving
            .metrics
            .session_store_suppressed
            .get("not_whole_span"),
        Some(&1)
    );
}

/// A pooled store larger than the whole capacity is refused by the insert
/// and reported as `entry_too_large`.
#[test]
fn an_oversized_session_store_counts_entry_too_large() {
    let page = 16usize;
    let ids: Vec<u32> = (0..33).collect();
    let mut serving = session_store_serving(page);
    serving.prefix_boot.as_mut().expect("boot").capacity_pages = Some(1);
    let pool = PagePool::new(8);
    let mut lease = pool.lease(2).expect("two pages");
    let page_ids: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
    serving.kv_pool = Some(pool);
    assert!(!serving.prefix_store(
        &ids,
        32,
        32,
        false,
        1,
        0,
        &page_ids,
        Some(&mut lease),
        2,
        crate::prefix_cache::StateArm::Dense,
        &[],
        false,
    ));
    assert_eq!(
        serving
            .metrics
            .session_store_suppressed
            .get("entry_too_large"),
        Some(&1)
    );
}

/// The control: a committed store counts nothing.
#[test]
fn a_successful_session_store_counts_no_suppression() {
    let page = 16usize;
    let ids: Vec<u32> = (0..64).collect();
    let mut serving = session_store_serving(page);
    assert!(serving.prefix_store(
        &ids,
        48,
        synthetic_span(ids.len(), page),
        false,
        1,
        0,
        &[],
        None,
        0,
        crate::prefix_cache::StateArm::Dense,
        &[],
        false,
    ));
    assert!(
        serving.metrics.session_store_suppressed.is_empty(),
        "{:?}",
        serving.metrics.session_store_suppressed
    );
}

#[test]
fn thirty_three_sessions_against_thirty_two_slots_evict_one_whole_session() {
    let page = 16usize;
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    for slot in 0..33i64 {
        let tokens: Vec<u32> = (0..16u32).map(|token| (slot as u32) * 16 + token).collect();
        let boot = test_boot(0x11, page as u32);
        let key = identity_for(&boot, &tokens);
        let outcome = insert_prefix_releasing(
            &mut cached,
            page,
            Some(32),
            key,
            slot,
            0,
            Vec::new(),
            None,
            1,
            crate::prefix_cache::StateArm::Dense,
            &mut seq,
            &mut hook,
            &mut released,
        );
        assert_eq!(outcome, StoreOutcome::Stored, "session {slot}");
    }
    assert_eq!(cached.len(), 32, "one page per session, 32 pages");
    assert_eq!(hook.metrics().evictions, 1);
    assert!(
        cached.iter().all(|entry| entry.slot != 0),
        "the least recently used whole session left"
    );

    // A running lane's entry is pinned. The next store must refuse rather
    // than evict it, even when every other entry is also pinned.
    let mut pinned = std::collections::VecDeque::new();
    let boot = test_boot(0x11, page as u32);
    for slot in 0..32i64 {
        let tokens: Vec<u32> = (0..16u32).map(|token| 7_000 + token).collect();
        let key = identity_for(&boot, &tokens);
        let mut entry = self::cached(&tokens, slot, slot * 16, 1);
        entry.key = key;
        entry.in_use = true;
        pinned.push_back(entry);
    }
    let tokens: Vec<u32> = (0..16u32).map(|token| 9_000 + token).collect();
    let key = identity_for(&boot, &tokens);
    let outcome = insert_prefix_releasing(
        &mut pinned,
        page,
        Some(32),
        key,
        40,
        0,
        Vec::new(),
        None,
        1,
        crate::prefix_cache::StateArm::Dense,
        &mut seq,
        &mut hook,
        &mut released,
    );
    assert_eq!(
        outcome,
        StoreOutcome::Rejected(crate::prefix_cache::CacheError::PinDuringEviction { slot: 40 })
    );
    assert_eq!(pinned.len(), 32, "no pinned session was evicted");
}

pub(crate) fn text_tokens(tokenizer: &ember_core::Tokenizer, text: &str) -> Vec<u32> {
    tokenizer.encode(text).expect("replay text encodes")
}

/// The span a turn may advertise is its prompt's last whole page strictly
/// inside the prompt, never the generated answer. A tool-call answer is the
/// sharpest case: the recipe re-renders the call with a leading blank line,
/// so the sampled call bytes are not a prefix of the next prompt at all.
/// The store refuses any boundary past the prompt instead of advertising
/// bytes the next turn will not contain.
#[test]
fn a_turn_never_advertises_the_generated_answer() {
    let (tokenizer, _) = replay_tokenizer();
    let page = 16usize;
    let prompt = text_tokens(&tokenizer, &"p".repeat(48));
    let span = synthetic_span(prompt.len(), page);
    assert_eq!(span, 32);
    let stored = session_store_tokens(&prompt, span, span, page).expect("the prompt boundary");
    assert_eq!(stored, prompt[..32].to_vec());
    for past in [span + page, prompt.len() - 1, prompt.len()] {
        assert_eq!(
            session_store_tokens(&prompt, past, span, page),
            None,
            "a boundary at {past} must not be advertised"
        );
    }
    assert_eq!(
        session_store_tokens(&prompt, span + 1, span, page),
        None,
        "a misaligned boundary is refused"
    );
}

pub(crate) fn transfer_report(
    graph: &str,
    sequence: i64,
    boundary: Option<usize>,
) -> crate::contract_stage::Report {
    crate::contract_stage::Report {
        graph: graph.to_string(),
        bytes: 0,
        skipped: Vec::new(),
        sample: false,
        pending_input: false,
        prompt_start: 0,
        prompt_end: 0,
        frame: 0,
        sequence,
        boundary,
    }
}

pub(crate) fn transfer_graph(name: &str, kind: u64) -> ember_core::GraphContract {
    ember_core::GraphContract {
        name: name.to_string(),
        kind,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        pending_token: None,
        inputs: Vec::new(),
    }
}

pub(crate) fn transfer_resume(prefix_len: usize, generation: i64) -> crate::contract_stage::Resume {
    crate::contract_stage::Resume {
        prefix_len,
        prefix_slot: 3,
        snapshot_slot: 5,
        generation,
        page_base: 0,
    }
}

/// Which launched rows the validator owns, and what each must report
/// (`helios/src/scheduler.rs:2377-2397`). A snapshot's endpoint is the one
/// the ladder staged, so a session-ladder checkpoint after a decode step is
/// checked at its own boundary rather than at the prompt's end; a vision
/// launch is deliberately not checked because Ember stages no request-row
/// command for it.
#[test]
fn state_transfer_facts_name_the_endpoint_each_launch_staged() {
    use crate::contract_stage::kind;
    let graphs = [
        transfer_graph("init1", kind::INIT),
        transfer_graph("restore1", kind::RESTORE),
        transfer_graph("snapshot1", kind::SNAPSHOT),
        transfer_graph("vision1", kind::VISION),
        transfer_graph("prefill64", kind::PREFILL),
    ];
    let resume = transfer_resume(160, 4);
    let facts = |name: &str, boundary: Option<usize>| {
        state_transfer_facts(&graphs, &transfer_report(name, 7, boundary), &resume, 3)
    };
    assert_eq!(
        facts("init1", None),
        Some((
            kind::INIT,
            ember_core::completion::StateTransferFacts {
                generation: 4,
                sequence: 7,
                consumed: 0,
                generated: 3,
            }
        )),
        "an init transfers no prompt and reports this request's counters"
    );
    assert_eq!(
        facts("restore1", None).map(|(_, facts)| facts.consumed),
        Some(160),
        "a restore's row must hold the restored prefix length"
    );
    assert_eq!(
        facts("snapshot1", Some(176)).map(|(_, facts)| facts.consumed),
        Some(176),
        "a snapshot is checked at the boundary the ladder staged for it"
    );
    assert_eq!(
        facts("snapshot1", None),
        None,
        "a snapshot with no staged boundary has no endpoint to check"
    );
    assert_eq!(facts("vision1", Some(0)), None, "vision stages no row");
    assert_eq!(
        facts("prefill64", None),
        None,
        "a prefill publishes a token"
    );
    assert_eq!(facts("absent", None), None, "an unknown graph owns no row");
}

/// Issue row 27, at the decision the ladder makes: a restore row left
/// at another endpoint with status 2 is refused, and the refusal is a
/// re-plan (a refused hit) on a boot whose request owns its whole page
/// window, or a typed end everywhere else. Before this, only `status == 3`
/// was read, so the suffix prefilled at the wrong position.
#[test]
fn a_restore_row_at_another_endpoint_replans_the_hit_as_a_full_prefill() {
    use crate::contract_stage::kind;
    use ember_core::completion::{StateTransferFacts, StateTransferFault};
    let graphs = [transfer_graph("restore1", kind::RESTORE)];
    let resume = transfer_resume(160, 4);
    let (kind, facts) =
        state_transfer_facts(&graphs, &transfer_report("restore1", 1, None), &resume, 0)
            .expect("a restore row");
    assert_eq!(
        facts,
        StateTransferFacts {
            generation: 4,
            sequence: 1,
            consumed: 160,
            generated: 0,
        }
    );
    let accepted = ember_core::completion::RecordHeader {
        generation: 4,
        sequence: 1,
        consumed: 160,
        generated: 0,
        sampled: -1,
        status: 2,
        error: 0,
        reserved: 0,
    };
    assert!(
        accepted.validate_state_transfer(facts).is_ok(),
        "the official restore row (gen/seq/consumed/-1) is accepted"
    );
    let stale = ember_core::completion::RecordHeader {
        consumed: 128,
        ..accepted
    };
    let fault = stale
        .validate_state_transfer(facts)
        .expect_err("a status-2 row at another endpoint must be refused");
    assert_eq!(
        fault,
        StateTransferFault::Consumed {
            recorded: 128,
            expected: 160
        }
    );
    assert_eq!(
        state_transfer_refusal(kind, &resume, &stale, facts),
        Some(StateTransferRefusal::Mismatch(fault)),
        "the ladder refuses the row the validator refuses"
    );
    assert_eq!(
        state_transfer_refusal(kind, &resume, &accepted, facts),
        None,
        "the accepted row is not a refusal"
    );
    // The package's own refusal of a *restore* is refused too: the retry
    // seam would re-run the same restore against the same row. A device
    // failure on an init keeps its retry, and a restore that is not this
    // request's (no prefix) has no hit to refuse.
    let device = ember_core::completion::RecordHeader {
        status: 3,
        error: 73,
        ..accepted
    };
    assert_eq!(
        state_transfer_refusal(kind, &resume, &device, facts),
        Some(StateTransferRefusal::Device {
            status: 3,
            error: 73
        })
    );
    assert_eq!(
        state_transfer_refusal(kind::INIT, &resume, &device, facts),
        None,
        "a refused init keeps the status-3 retry"
    );
    assert_eq!(
        state_transfer_refusal(kind, &transfer_resume(0, 4), &device, facts),
        None,
        "a restore with no prefix has no hit to refuse"
    );
    assert_eq!(
        transfer_refusal_action(kind, true),
        TransferRefusal::Refill,
        "a static-slice boot re-plans the request over its own window"
    );
    assert_eq!(
        transfer_refusal_action(kind, false),
        TransferRefusal::End,
        "a pooled boot cannot take over the entry's leased ids"
    );
    assert_eq!(
        transfer_refusal_action(crate::contract_stage::kind::INIT, true),
        TransferRefusal::End,
        "an init has no hit to demote"
    );
    assert_eq!(
        transfer_refusal_action(crate::contract_stage::kind::SNAPSHOT, true),
        TransferRefusal::End,
        "the suffix has already run under a refused snapshot"
    );
}

/// A status-3 init or snapshot that still carries the previous launch's
/// generation/sequence keeps the documented status-3 retry.
///
/// This is the exact shape records: the second request's `init1`
/// "still reports status 3 with the previous row's counters"
///  and "with a generation that never
/// advances" (`:652`). The official predicate checks attribution before the
/// status-3 exception, so `validate_state_transfer` refuses this row; the
/// ladder's policy must not, or the retry seam never runs.
#[test]
fn a_status_three_init_or_snapshot_with_stale_attribution_keeps_its_retry() {
    use crate::contract_stage::kind;
    use ember_core::completion::{StateTransferFacts, StateTransferFault};
    let graphs = [
        transfer_graph("init1", kind::INIT),
        transfer_graph("snapshot1", kind::SNAPSHOT),
        transfer_graph("restore1", kind::RESTORE),
    ];
    let resume = transfer_resume(160, 4);
    let (_, facts) = state_transfer_facts(&graphs, &transfer_report("init1", 7, None), &resume, 0)
        .expect("an init row");
    assert_eq!(
        facts,
        StateTransferFacts {
            generation: 4,
            sequence: 7,
            consumed: 0,
            generated: 0,
        }
    );
    // The previous launch's row: status 3, one generation back, another
    // sequence, and counters from that earlier request.
    let stale = ember_core::completion::RecordHeader {
        generation: 3,
        sequence: 1,
        consumed: 44,
        generated: 0,
        sampled: -1,
        status: 3,
        error: 72,
        reserved: 0,
    };
    assert_eq!(
        stale.validate_state_transfer(facts),
        Err(StateTransferFault::Generation {
            recorded: 3,
            expected: 4
        }),
        "the predicate checks attribution before the status-3 exception"
    );
    for (graph, kind) in [("init1", kind::INIT), ("snapshot1", kind::SNAPSHOT)] {
        let (_, facts) =
            state_transfer_facts(&graphs, &transfer_report(graph, 7, Some(0)), &resume, 0)
                .expect("a state row");
        assert_eq!(
            state_transfer_refusal(kind, &resume, &stale, facts),
            None,
            "{graph} at status 3 must reach the retry seam, not End"
        );
    }
    // A stale *sequence* with the right generation takes the same path.
    let stale_sequence = ember_core::completion::RecordHeader {
        generation: 4,
        sequence: 2,
        ..stale
    };
    assert_eq!(
        stale_sequence.validate_state_transfer(facts),
        Err(StateTransferFault::Sequence {
            recorded: 2,
            expected: 7
        })
    );
    assert_eq!(
        state_transfer_refusal(kind::SNAPSHOT, &resume, &stale_sequence, facts),
        None,
        "a status-3 snapshot with a stale sequence is still a retry"
    );
    // A restore is the one kind that must not retry: the same row answers
    // the same failure, and the hit would stay advertised.
    let (_, restore_facts) =
        state_transfer_facts(&graphs, &transfer_report("restore1", 7, None), &resume, 0)
            .expect("a restore row");
    assert_eq!(
        state_transfer_refusal(kind::RESTORE, &resume, &stale, restore_facts),
        Some(StateTransferRefusal::Device {
            status: 3,
            error: 72
        }),
        "a device-refused restore has no retry that can succeed"
    );
}

/// A refused restore/init row does **not** stop this rank's ladder: the
/// rank keeps running the launches the current plan names (the output is
/// discarded), so its launch sequence stays lockstep with its peers. The
/// refusal is reported in the next step plan, which retires the lane on
/// every rank before any rank decodes the refused state. The refusal takes
/// no rendezvous, so a rank cannot wait on it while a peer waits on the
/// step board.
#[test]
fn a_state_refusal_continues_the_ladder_and_the_next_step_plan_retires_it() {
    use crate::contract_stage::kind;
    use crate::launch_plan::RetireReason;

    let world = crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5))
        .expect("a two-rank test world");
    let mut serving = replay_serving(false, &[], false);
    serving.world = true;
    serving.rank = 0;
    serving.test_world = Some(Arc::clone(&world));
    serving.generation = 9;
    let mut lane = test_live(pair().0);
    lane.slot = 2;
    lane.resume = transfer_resume(160, 4);
    let report = transfer_report("restore1", 7, None);
    let decision = serving
        .apply_state_transfer_decision(
            &mut lane,
            1,
            &report,
            kind::RESTORE,
            Some(StateTransferRefusal::Device {
                status: 3,
                error: 72,
            }),
        )
        .expect("a refusal is a lane decision, not a board error");
    assert_eq!(
        decision,
        TransferDecision::Continue,
        "the refused rank keeps running the plan's launches; stopping it would \
             make its launch sequence diverge from its peers"
    );
    assert!(
        lane.sink.holds(LaneFact::RestoreRefused),
        "the fact travels with the lane, not in a serving-wide slot-keyed set"
    );
    assert_eq!(
        serving.metrics.prefix_refused_restores, 1,
        "the refused hit is counted once on the rank that read it"
    );
    assert!(lane.failure.is_none(), "the plan, not this rank, ends it");
    assert!(!lane.done, "the plan, not this rank, ends it");

    // The same refusal twice (the lane has more than one state-transfer
    // rung) is one report and one counter increment.
    let decision = serving
        .apply_state_transfer_decision(
            &mut lane,
            1,
            &report,
            kind::RESTORE,
            Some(StateTransferRefusal::Device {
                status: 3,
                error: 72,
            }),
        )
        .expect("the second rung is still a lane decision");
    assert_eq!(decision, TransferDecision::Continue);
    assert_eq!(serving.metrics.prefix_refused_restores, 1);

    let report = serving.plan_report(
        std::slice::from_ref(&lane),
        &[],
        1,
        false,
        &std::collections::BTreeSet::new(),
    );
    assert_eq!(report.restore_refused, [2].into_iter().collect());
    let plan = crate::launch_plan::plan_step(&[report]);
    assert_eq!(
        plan.retire.get(&2),
        Some(&RetireReason::RestoreRefused),
        "the step plan retires the lane on every rank"
    );
    assert!(!plan.launches_lane(2));
    // Apply the plan: the fact is spent by the retirement, which is the
    // only way this lane may leave (a held lane dropped first trips the
    // `LaneHolds` guard).
    let mut lanes = vec![lane];
    let mut first_error = None;
    serving.apply_planned_refusals(&plan, &mut lanes, &mut []);
    serving.retire_planned_lanes(&mut lanes, &mut first_error, &plan);
    assert!(lanes.is_empty(), "the retired lane left the live set");
    let error = first_error.expect("the retirement answers the lane");
    assert!(
        format!("{error:#}").contains("retired at step boundary"),
        "the plan's world refusal is the answer: {error:#}"
    );
}

/// A restore one rank reads back as not its own must not shorten that
/// rank's ladder: the peers keep launching the suffix, and a rank that
/// stopped would leave the world at the launch gate. All four ranks run
/// the same rungs, the next plan retires the lane on every rank, and every
/// rank answers the same terminal bytes for it. At `0f57fbf5` rank 2
/// stopped after the refused rung (one launch; peers three) and the plan
/// carried only a slot.
#[test]
fn a_refused_restore_keeps_every_rank_lockstep_and_answers_identically() {
    use crate::contract_stage::kind;
    use crate::launch_plan::RetireReason;
    use ember_core::completion::RecordHeader;
    use std::sync::Mutex;

    const RANKS: usize = 4;
    const LANE: i64 = 2;
    const GENERATION: u64 = 9;
    let world =
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("a four-rank test world");
    // The front stamps every rank's copy with one request identity, so a
    // terminal frame can be compared byte for byte.
    let stamp = RequestStamp::now();
    let answers = Arc::new(Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        for rank in 0..RANKS {
            let world = Arc::clone(&world);
            let answers = Arc::clone(&answers);
            let stamp = stamp.clone();
            scope.spawn(move || {
                let mut serving = replay_serving(false, &[], false);
                serving.world = true;
                serving.rank = rank;
                serving.test_world = Some(Arc::clone(&world));
                serving.generation = GENERATION;
                serving
                    .contracts
                    .model
                    .graphs
                    .push(transfer_graph("restore1", kind::RESTORE));
                let (conn, client) = pair();
                let mut lane = test_live(conn);
                lane.slot = LANE;
                lane.resume = transfer_resume(160, 4);
                lane.chunk = ChunkMeta::stamped("replay-model", &stamp);
                lane.stamp = stamp;
                let mut state = PrefillState {
                    frame: ember_core::Frame::default(),
                    reports: vec![
                        transfer_report("restore1", 7, None),
                        transfer_report("prefill64", 7, None),
                        transfer_report("prefill128", 7, None),
                    ],
                    next: 0,
                    first_rung: None,
                    sentinel_staged: true,
                    cohort: RANKS,
                    prearmed: None,
                    whole_ladder: true,
                    staging: Default::default(),
                };
                // The wave commits the SSE header before the step-0 plan,
                // so the retirement is a streamed terminal frame, not a
                // fresh 500.
                start_batch_streams(std::slice::from_mut(&mut lane), Duration::ZERO);
                // Only rank 2 reads a row the package refused.
                if rank == 2 {
                    serving
                        .scripted
                        .as_mut()
                        .expect("a replay serving")
                        .prefill_rows
                        .push((
                            0,
                            LANE,
                            RecordHeader {
                                generation: 4,
                                sequence: 7,
                                consumed: 160,
                                generated: 0,
                                sampled: -1,
                                status: 3,
                                error: 72,
                                reserved: 0,
                            },
                        ));
                }
                let mut stops = Vec::new();
                for k in 0..3 {
                    let mut launched = false;
                    let stop = serving
                        .prefill_launch(&mut lane, &mut state, k, &mut launched)
                        .expect("the ladder runs on every rank");
                    stops.push(stop);
                    if stop {
                        break;
                    }
                }
                assert_eq!(
                    stops,
                    vec![false, false, false],
                    "rank {rank}: the refused rank must run every rung its peers run"
                );
                assert_eq!(
                    serving.metrics.prefix_refused_restores,
                    u64::from(rank == 2),
                    "rank {rank}: the refusal is counted on the rank that read it"
                );

                // The next step plan is the one ordered round that carries
                // the refusal; it retires the lane on every rank.
                let report = serving.plan_report(
                    std::slice::from_ref(&lane),
                    &[],
                    1,
                    false,
                    &std::collections::BTreeSet::new(),
                );
                let plan = world
                    .plan_step(rank, 1, report)
                    .expect("one ordered plan round");
                assert_eq!(
                    plan.retire.get(&LANE),
                    Some(&RetireReason::RestoreRefused),
                    "rank {rank}: the world retires the refused lane"
                );
                let mut lives = vec![lane];
                let mut first_error = None;
                serving.retire_planned_lanes(&mut lives, &mut first_error, &plan);
                assert!(
                    lives.is_empty(),
                    "rank {rank}: the retired lane left the live set"
                );
                let error = first_error.expect("the retirement is a lane failure");
                answers
                    .lock()
                    .unwrap()
                    .push((rank, read_reply(client), format!("{error:#}")));
            });
        }
    });
    let answers = answers.lock().unwrap();
    assert_eq!(answers.len(), RANKS, "every rank answered");
    for rank in 1..RANKS {
        assert_eq!(
            answers[rank].1, answers[0].1,
            "rank {rank} answered different terminal bytes"
        );
        assert_eq!(
            answers[rank].2, answers[0].2,
            "rank {rank} carries a different terminal error"
        );
    }
    assert!(
        answers[0].1.contains("\"type\":\"server_error\""),
        "the streamed terminal frame is the typed server error: {}",
        answers[0].1
    );
    assert!(
        answers[0].2.contains("retired at step boundary"),
        "the typed lane error names the world retirement: {}",
        answers[0].2
    );
}

/// A refused restore's suffix still launches on the refusing rank, but
/// nothing it produces is this request's answer. Two ranks drive the real
/// ladder: the refusing rank reads a refused restore row and then runs two
/// sampling suffix rungs - the first publishes nothing (the sampler's
/// fail-closed return, which leaves the suffix-local failure), the second
/// publishes a token from the refused state - while the peer publishes on
/// both. The refusing rank must publish none of it, keep running every
/// rung, and answer the same terminal bytes as the peer: the world refusal
/// replaces the suffix-local failure the settlement recorded.
///
/// At `2cf7933a` `stream_delta` published the refused state's token (the
/// comments calling it discarded were false) and `retire_planned_lanes`
/// kept the lane-local failure (`lane.failure.is_none()`), so the refusing
/// rank answered `sampling_no_publication` while its peer answered
/// `WorldRestoreRefused`. The committed four-rank test could not see it:
/// its scripted ladder returned before the suffix publication code.
#[test]
fn a_refused_restore_publishes_nothing_and_the_world_refusal_wins() {
    use crate::contract_stage::kind;
    use crate::launch_plan::RetireReason;
    use ember_core::completion::RecordHeader;
    use std::sync::Mutex;

    const RANKS: usize = 2;
    const PEER: usize = 0;
    const REFUSING: usize = 1;
    const LANE: i64 = 2;
    const GENERATION: u64 = 9;

    /// The last SSE frame a reply carries: the terminal failure frame when
    /// the stream published content before it, and the only frame when it
    /// did not.
    fn terminal_frame(reply: &str) -> &str {
        reply.rsplit("data: ").next().unwrap_or_default()
    }

    fn sampling_report(graph: &str, sequence: i64) -> crate::contract_stage::Report {
        let mut report = transfer_report(graph, sequence, None);
        report.sample = true;
        report
    }

    let world = crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5))
        .expect("a two-rank test world");
    let stamp = RequestStamp::now();
    let (tokenizer, _) = replay_tokenizer();
    let first = text_tokens(&tokenizer, "A");
    let second = text_tokens(&tokenizer, "B");
    let refused = text_tokens(&tokenizer, "Z");
    let answers = Arc::new(Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        for rank in 0..RANKS {
            let world = Arc::clone(&world);
            let answers = Arc::clone(&answers);
            let stamp = stamp.clone();
            let first = first.clone();
            let second = second.clone();
            let refused = refused.clone();
            scope.spawn(move || {
                let mut serving = replay_serving(false, &[], false);
                serving.world = true;
                serving.rank = rank;
                serving.test_world = Some(Arc::clone(&world));
                serving.generation = GENERATION;
                serving
                    .contracts
                    .model
                    .graphs
                    .push(transfer_graph("restore1", kind::RESTORE));
                let (conn, client) = pair();
                let mut lane = test_live(conn);
                lane.slot = LANE;
                lane.resume = transfer_resume(160, 4);
                lane.chunk = ChunkMeta::stamped("replay-model", &stamp);
                lane.stamp = stamp;
                let state = PrefillState {
                    frame: ember_core::Frame::default(),
                    reports: vec![
                        transfer_report("restore1", 7, None),
                        sampling_report("prefill64", 7),
                        sampling_report("prefill128", 7),
                    ],
                    next: 0,
                    first_rung: None,
                    sentinel_staged: true,
                    cohort: RANKS,
                    prearmed: None,
                    whole_ladder: true,
                    staging: Default::default(),
                };
                // The wave commits the SSE header before the step-0 plan,
                // so the refusal is a streamed terminal frame, not a fresh
                // 500.
                start_batch_streams(std::slice::from_mut(&mut lane), Duration::ZERO);
                let script = serving.scripted.as_mut().expect("a replay serving");
                if rank == REFUSING {
                    script.prefill_rows.push((
                        0,
                        LANE,
                        RecordHeader {
                            generation: 4,
                            sequence: 7,
                            consumed: 160,
                            generated: 0,
                            sampled: -1,
                            status: 3,
                            error: 72,
                            reserved: 0,
                        },
                    ));
                    // The first suffix rung publishes nothing (the
                    // fail-closed return), which leaves the suffix-local
                    // failure the world overrides; the second produces a
                    // token from the other request's state. Both rungs
                    // must still run, and neither byte may reach this
                    // client.
                    script.prefill_publications.push((
                        2,
                        LANE,
                        refused.clone(),
                        i64::from(*refused.last().expect("a published token")),
                    ));
                } else {
                    script.prefill_publications.push((
                        1,
                        LANE,
                        first.clone(),
                        i64::from(*first.last().expect("a published token")),
                    ));
                    script.prefill_publications.push((
                        2,
                        LANE,
                        second.clone(),
                        i64::from(*second.last().expect("a published token")),
                    ));
                }
                // The real loop: a stop clears the stored ladder, so an
                // early suffix failure would end this rank's rungs while
                // its peer keeps launching.
                lane.prefill = Some(Box::new(state));
                let mut launches = 0;
                while lane.prefill.is_some() {
                    serving
                        .prefill_step(&mut lane)
                        .expect("every rank runs the rungs the plan names");
                    launches += 1;
                    assert!(
                        launches <= 3,
                        "rank {rank}: the ladder did not consume its stored launches"
                    );
                }
                assert_eq!(
                    launches, 3,
                    "rank {rank}: the refused rank must run every rung its peer runs"
                );
                assert_eq!(
                    lane.restore_refused(),
                    rank == REFUSING,
                    "rank {rank}: only the rank that read the refused row suppresses output"
                );
                if rank == REFUSING {
                    let local = lane
                        .failure
                        .as_ref()
                        .expect("the refused state's suffix published nothing");
                    assert!(
                        format!("{local:#}").contains("published no token"),
                        "the suffix-local failure is recorded before the world decides: {local:#}"
                    );
                    assert_eq!(
                        serving.metrics.prefix_refused_restores, 1,
                        "the refused hit is counted on the rank that read it"
                    );
                } else {
                    assert!(lane.failure.is_none(), "the peer's suffix published");
                    assert!(!lane.out.is_empty(), "the peer's answer has content");
                }

                // The next step plan is the one ordered round that carries
                // the refusal; it retires the lane on every rank.
                let report = serving.plan_report(
                    std::slice::from_ref(&lane),
                    &[],
                    1,
                    false,
                    &std::collections::BTreeSet::new(),
                );
                let plan = world
                    .plan_step(rank, 1, report)
                    .expect("one ordered plan round");
                assert_eq!(
                    plan.retire.get(&LANE),
                    Some(&RetireReason::RestoreRefused),
                    "rank {rank}: the world retires the lane the refusal named"
                );
                let mut lives = vec![lane];
                let mut first_error = None;
                serving.retire_planned_lanes(&mut lives, &mut first_error, &plan);
                assert!(
                    lives.is_empty(),
                    "rank {rank}: the retired lane left the live set"
                );
                let error = first_error.expect("the retirement is a lane failure");
                let error = format!("{error:#}");
                assert!(
                    error.contains("retired at step boundary"),
                    "rank {rank}: the world refusal is the answer, not the suffix: {error}"
                );
                answers
                    .lock()
                    .unwrap()
                    .push((rank, read_reply(client), error));
            });
        }
    });
    let answers = answers.lock().unwrap();
    assert_eq!(answers.len(), RANKS, "every rank answered");
    let answer = |rank: usize| {
        answers
            .iter()
            .find(|(at, _, _)| *at == rank)
            .map(|(_, reply, error)| (reply.as_str(), error.as_str()))
            .expect("rank answered")
    };
    let (peer_reply, peer_error) = answer(PEER);
    let (refusing_reply, refusing_error) = answer(REFUSING);
    assert_eq!(
        peer_error, refusing_error,
        "the ranks must answer the same terminal error"
    );
    assert!(
        peer_reply.contains("\"content\":\""),
        "the peer's valid suffix publishes: {peer_reply}"
    );
    assert!(
        !refusing_reply.contains("\"content\":\""),
        "the refusing rank published the refused state: {refusing_reply}"
    );
    assert_eq!(
        refusing_reply.matches("data: ").count(),
        1,
        "the refusing rank wrote only its terminal frame: {refusing_reply}"
    );
    assert_eq!(
        terminal_frame(peer_reply),
        terminal_frame(refusing_reply),
        "the ranks wrote different terminal frames"
    );
    assert!(
        terminal_frame(refusing_reply).contains("\"type\":\"server_error\""),
        "the terminal frame is the typed server error: {refusing_reply}"
    );
}

/// Every client-visible lane reply route goes through the sink's choke
/// point. A lane holding a rank-local fact publishes **nothing** - not a
/// chat delta, not a final body, not a completion delta/choice or its
/// usage, not a typed terminal error - until the step plan releases it.
/// The route registry in `serve::lane_sink` names the variants; this test
/// drives each production caller.
#[test]
fn every_lane_reply_route_waits_for_the_plan() {
    let (tokenizer, _) = replay_tokenizer();

    // ChatDelta: stream_delta is the only chat content writer.
    {
        let (conn, mut client) = pair();
        let mut lane = test_live(conn);
        lane.out = text_tokens(&tokenizer, "A");
        lane.sink.hold(LaneFact::RestoreRefused);
        stream_delta(&mut lane, &tokenizer, true).expect("a held lane is not a failure");
        assert_no_bytes(&mut client);
        lane.sink.release(LaneFact::RestoreRefused);
        stream_delta(&mut lane, &tokenizer, true).expect("the plan releases the lane");
        let published = read_available(&mut client);
        assert!(
            published.contains("data: "),
            "the released lane publishes its delta: {published:?}"
        );
    }

    // ChatFinal: the buffered body and the streamed tail are the same
    // finalizer route; a held lane is returned, not finished.
    {
        let (conn, mut client) = pair();
        let mut serving = replay_serving(false, &[], false);
        let mut lane = test_live(conn);
        lane.streaming = false;
        lane.out = text_tokens(&tokenizer, "A");
        lane.stopped = true;
        lane.sink.hold(LaneFact::RestoreRefused);
        let mut first_error = None;
        let mut lane = serving
            .finish_lane(lane, &mut first_error)
            .expect("a held lane is not finished");
        assert_no_bytes(&mut client);
        lane.sink.release(LaneFact::RestoreRefused);
        assert!(
            serving.finish_lane(lane, &mut first_error).is_none(),
            "the release lets the finalizer answer"
        );
        let reply = read_reply(client);
        assert!(reply.starts_with("HTTP/1.1 200 OK"), "{reply:?}");
        assert!(reply.contains("\"choices\""), "{reply:?}");
    }

    // Terminal: a started stream's typed error frame and an unstarted
    // lane's error body both wait for the plan.
    {
        let (conn, mut client) = pair();
        let mut lane = test_live(conn);
        let mut metrics = Metrics::default();
        let mut dead = false;
        lane.sink.hold(LaneFact::CheckpointRefused);
        note_streaming_lane_failure_to(
            &mut lane,
            &mut metrics,
            &anyhow::anyhow!("refused"),
            &mut dead,
        );
        assert_no_bytes(&mut client);
        assert_eq!(metrics.errors, 0, "a held lane is not counted as failed");
        lane.sink.release(LaneFact::CheckpointRefused);
        note_streaming_lane_failure_to(
            &mut lane,
            &mut metrics,
            &anyhow::anyhow!("refused"),
            &mut dead,
        );
        assert_eq!(metrics.errors, 1);
        let reply = read_available(&mut client);
        assert!(reply.starts_with("HTTP/1.1 500"), "{reply:?}");
    }

    // CompletionDelta: the choice's streamed text.
    {
        let (conn, mut client) = pair();
        let (plan, group) = completion_test_group(
            &tokenizer,
            serde_json::json!({"prompt": "a", "n": 1, "max_tokens": 4, "stream": true}),
        );
        let mut lane = completion_test_lane(
            conn,
            &group,
            &plan,
            0,
            0,
            "a",
            text_tokens(&tokenizer, "A"),
            true,
            1,
        );
        lane.sink.hold(LaneFact::RestoreRefused);
        stream_completion_delta(&mut lane, &tokenizer, true).expect("a held lane is a no-op");
        assert_no_bytes(&mut client);
        lane.sink.release(LaneFact::RestoreRefused);
        stream_completion_delta(&mut lane, &tokenizer, true).expect("the released delta");
        let published = read_available(&mut client);
        assert!(published.contains("data: "), "{published:?}");
    }

    // CompletionChoice: the buffered choice body and its usage. A held
    // choice records neither the text nor the generated token.
    {
        let (conn, mut client) = pair();
        let (mut group_conn, _group_client) = pair();
        let (plan, group) = completion_test_group(
            &tokenizer,
            serde_json::json!({"prompt": "a", "n": 1, "max_tokens": 4}),
        );
        let mut lane = completion_test_lane(
            conn,
            &group,
            &plan,
            0,
            0,
            "a",
            text_tokens(&tokenizer, "A"),
            true,
            1,
        );
        lane.sink.hold(LaneFact::RestoreRefused);
        assert!(
            publish_completion_choice(&mut group_conn, &mut lane, &group, "Z".to_string(), "stop",)
                .is_none(),
            "a held choice is not recorded as finished"
        );
        assert_eq!(group.borrow().finished, 0);
        assert_eq!(
            group.borrow().generated[0],
            0,
            "the refused token is not counted in usage"
        );
        assert_no_bytes(&mut client);
        lane.sink.release(LaneFact::RestoreRefused);
        assert!(
            publish_completion_choice(&mut group_conn, &mut lane, &group, "Z".to_string(), "stop",)
                .is_some(),
            "the released choice completes the request"
        );
        let body = read_available(&mut client);
        assert!(body.contains("\"Z\""), "{body:?}");
        assert!(body.contains("completion_tokens"), "{body:?}");
    }
}

/// Mid-wave seam: a lane admitted mid-wave runs its whole
/// prefill ladder before the boundary plan. A refused init row read there
/// must hold the finished lane for that plan; answering it at admission
/// gave this rank a local `sampling_no_publication` while its peer was
/// retired `lane_retired` at the next boundary. Two ranks drive the real
/// ladder, decision, adoption seam, plan and retirement; the refused slot
/// retires on both and the terminal frames are identical.
#[test]
fn a_mid_wave_refusal_waits_for_the_boundary_plan() {
    use crate::contract_stage::kind;
    use crate::launch_plan::RetireReason;
    use ember_core::completion::RecordHeader;
    use std::sync::Mutex;

    const RANKS: usize = 2;
    const PEER: usize = 0;
    const REFUSING: usize = 1;
    const LANE: i64 = 2;
    const GENERATION: u64 = 12;

    fn sampling_report(graph: &str, sequence: i64) -> crate::contract_stage::Report {
        let mut report = transfer_report(graph, sequence, None);
        report.sample = true;
        report
    }

    fn terminal_frame(reply: &str) -> &str {
        reply.rsplit("data: ").next().unwrap_or_default()
    }

    let world = crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5))
        .expect("a two-rank test world");
    let stamp = RequestStamp::now();
    let (tokenizer, _) = replay_tokenizer();
    let first = text_tokens(&tokenizer, "A");
    let second = text_tokens(&tokenizer, "B");
    let refused = text_tokens(&tokenizer, "Z");
    let answers = Arc::new(Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        for rank in 0..RANKS {
            let world = Arc::clone(&world);
            let answers = Arc::clone(&answers);
            let stamp = stamp.clone();
            let first = first.clone();
            let second = second.clone();
            let refused = refused.clone();
            scope.spawn(move || {
                let mut serving = replay_serving(false, &[], false);
                serving.world = true;
                serving.rank = rank;
                serving.test_world = Some(Arc::clone(&world));
                serving.generation = GENERATION;
                serving
                    .contracts
                    .model
                    .graphs
                    .push(transfer_graph("init1", kind::INIT));
                let (conn, mut client) = pair();
                let mut lane = test_live(conn);
                lane.slot = LANE;
                lane.budget = 8;
                // The mid-wave world path forces `allow_hit = false`, so
                // this is a full miss whose init row is still launched and
                // read back.
                lane.resume = transfer_resume(0, 4);
                lane.chunk = ChunkMeta::stamped("replay-model", &stamp);
                lane.stamp = stamp;
                let state = PrefillState {
                    frame: ember_core::Frame::default(),
                    reports: vec![
                        transfer_report("init1", 7, None),
                        sampling_report("prefill64", 7),
                        sampling_report("prefill128", 7),
                    ],
                    next: 0,
                    first_rung: None,
                    sentinel_staged: true,
                    cohort: RANKS,
                    prearmed: None,
                    whole_ladder: true,
                    staging: Default::default(),
                };
                start_batch_streams(std::slice::from_mut(&mut lane), Duration::ZERO);
                let script = serving.scripted.as_mut().expect("a replay serving");
                if rank == REFUSING {
                    script.prefill_rows.push((
                        0,
                        LANE,
                        // A stale init row: another request's generation.
                        // (Status 3 is the restore-only device refusal; an
                        // init is refused by the row's facts.)
                        RecordHeader {
                            generation: 5,
                            sequence: 7,
                            consumed: 0,
                            generated: 0,
                            sampled: -1,
                            status: 2,
                            error: 0,
                            reserved: 0,
                        },
                    ));
                    // The first suffix rung publishes nothing (the
                    // fail-closed return); the second publishes a token
                    // from the other request's state. Neither may reach
                    // this client, and both rungs still run.
                    script.prefill_publications.push((
                        2,
                        LANE,
                        refused.clone(),
                        i64::from(*refused.last().expect("a published token")),
                    ));
                } else {
                    script.prefill_publications.push((
                        1,
                        LANE,
                        first.clone(),
                        i64::from(*first.last().expect("a published token")),
                    ));
                    script.prefill_publications.push((
                        2,
                        LANE,
                        second.clone(),
                        i64::from(*second.last().expect("a published token")),
                    ));
                }
                lane.prefill = Some(Box::new(state));
                let mut launches = 0;
                while lane.prefill.is_some() {
                    serving.prefill_step(&mut lane).expect("the ladder runs");
                    launches += 1;
                    assert!(launches <= 3, "rank {rank}: the ladder did not finish");
                }
                assert_eq!(
                    launches, 3,
                    "rank {rank}: every rank runs the same three rungs"
                );
                assert_eq!(
                    lane.holds_world_fact(),
                    rank == REFUSING,
                    "rank {rank}: only the rank that read the refused row is held"
                );
                if rank == REFUSING {
                    assert!(lane.done, "the suffix's fail-closed return ends it");
                } else {
                    assert!(!lane.done, "the peer's valid suffix keeps it live");
                }

                // The exact mid-wave seam: adopt, never answer.
                let mut lives = Vec::new();
                let mut first_error = None;
                serving.settle_mid_wave_lane(lane, &mut lives, &mut first_error);
                assert_eq!(lives.len(), 1);
                assert!(
                    first_error.is_none(),
                    "rank {rank}: adoption answers nothing"
                );
                // The peer's valid suffix is already published; the
                // refusing rank published no data frame at all.
                if rank == REFUSING {
                    let before = read_available(&mut client);
                    assert!(
                        !before.contains("data: "),
                        "rank {rank} published the refused state: {before:?}"
                    );
                } else {
                    let before = read_until_contains(&mut client, "\"content\":\"A\"");
                    assert!(before.contains("\"content\":\"A\""), "{before:?}");
                }

                // The boundary report carries the refusal and the plan
                // retires the slot on both ranks.
                let report =
                    serving.plan_report(&lives, &[], 1, false, &std::collections::BTreeSet::new());
                let plan = world
                    .plan_step(rank, 1, report)
                    .expect("one ordered boundary plan");
                assert_eq!(
                    plan.retire.get(&LANE),
                    Some(&RetireReason::RestoreRefused),
                    "rank {rank}: the world retires the refused lane"
                );
                serving.apply_planned_refusals(&plan, &mut lives, &mut []);
                serving.retire_planned_lanes(&mut lives, &mut first_error, &plan);
                assert!(
                    lives.is_empty(),
                    "rank {rank}: the retired lane left the live set"
                );
                let error = first_error.expect("the retirement is a lane failure");
                let error = format!("{error:#}");
                assert!(
                    error.contains("retired at step boundary"),
                    "rank {rank}: the world refusal is the answer: {error}"
                );
                answers
                    .lock()
                    .unwrap()
                    .push((rank, read_reply(client), error));
            });
        }
    });
    let answers = answers.lock().unwrap();
    assert_eq!(answers.len(), RANKS, "every rank answered");
    let answer = |rank: usize| {
        answers
            .iter()
            .find(|(at, _, _)| *at == rank)
            .map(|(_, reply, error)| (reply.as_str(), error.as_str()))
            .expect("rank answered")
    };
    let (peer_reply, peer_error) = answer(PEER);
    let (refusing_reply, refusing_error) = answer(REFUSING);
    assert_eq!(
        peer_error, refusing_error,
        "the ranks must answer the same terminal error"
    );
    assert!(
        !refusing_reply.contains("\"content\":\""),
        "the refusing rank published the refused state: {refusing_reply:?}"
    );
    assert_eq!(
        refusing_reply.matches("data: ").count(),
        1,
        "the refusing rank wrote only its terminal frame: {refusing_reply:?}"
    );
    assert_eq!(
        terminal_frame(peer_reply),
        terminal_frame(refusing_reply),
        "the ranks wrote different terminal frames"
    );
    assert!(
        terminal_frame(refusing_reply).contains("\"type\":\"server_error\""),
        "the terminal frame is the typed server error: {refusing_reply:?}"
    );
}

/// Seam, round 4: a mid-wave lane that read a refused state
/// and then failed a later rung must keep its fact.
///
/// Rank 1 reads a stale `init1` row, so the lane holds
/// [`LaneFact::RestoreRefused`]; the next rung's device-side build fails
/// (injected, the earlier checker's "a later rung returns an error" case). The
/// production mid-wave branch adopts the lane instead of closing its
/// socket. The boundary plan retires the slot as `RestoreRefused` on both
/// ranks and both write the same terminal frame: no silent close and no
/// `Lost` retirement.
#[test]
fn a_mid_wave_rung_error_after_a_refusal_is_held_for_the_boundary_plan() {
    use crate::contract_stage::kind;
    use crate::launch_plan::RetireReason;
    use ember_core::completion::RecordHeader;
    use std::sync::Mutex;

    const RANKS: usize = 2;
    const PEER: usize = 0;
    const REFUSING: usize = 1;
    const LANE: i64 = 2;
    const GENERATION: u64 = 13;

    fn sampling_report(graph: &str, sequence: i64) -> crate::contract_stage::Report {
        let mut report = transfer_report(graph, sequence, None);
        report.sample = true;
        report
    }

    fn terminal_frame(reply: &str) -> &str {
        reply.rsplit("data: ").next().unwrap_or_default()
    }

    let world = crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5))
        .expect("a two-rank test world");
    let stamp = RequestStamp::now();
    let (tokenizer, _) = replay_tokenizer();
    let first = text_tokens(&tokenizer, "A");
    let second = text_tokens(&tokenizer, "B");
    let answers = Arc::new(Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        for rank in 0..RANKS {
            let world = Arc::clone(&world);
            let answers = Arc::clone(&answers);
            let stamp = stamp.clone();
            let first = first.clone();
            let second = second.clone();
            scope.spawn(move || {
                let mut serving = replay_serving(false, &[], false);
                serving.world = true;
                serving.rank = rank;
                serving.test_world = Some(Arc::clone(&world));
                serving.generation = GENERATION;
                serving
                    .contracts
                    .model
                    .graphs
                    .push(transfer_graph("init1", kind::INIT));
                let (conn, mut client) = pair();
                let mut lane = test_live(conn);
                lane.slot = LANE;
                lane.sink.set_slot(LANE);
                lane.budget = 8;
                lane.resume = transfer_resume(0, 4);
                lane.chunk = ChunkMeta::stamped("replay-model", &stamp);
                lane.stamp = stamp;
                let state = PrefillState {
                    frame: ember_core::Frame::default(),
                    reports: vec![
                        transfer_report("init1", 7, None),
                        sampling_report("prefill64", 7),
                        sampling_report("prefill128", 7),
                    ],
                    next: 0,
                    first_rung: None,
                    sentinel_staged: true,
                    cohort: RANKS,
                    prearmed: None,
                    whole_ladder: true,
                    staging: Default::default(),
                };
                start_batch_streams(std::slice::from_mut(&mut lane), Duration::ZERO);
                let script = serving.scripted.as_mut().expect("a replay serving");
                if rank == REFUSING {
                    script.prefill_rows.push((
                        0,
                        LANE,
                        RecordHeader {
                            generation: 5,
                            sequence: 7,
                            consumed: 0,
                            generated: 0,
                            sampled: -1,
                            status: 2,
                            error: 0,
                            reserved: 0,
                        },
                    ));
                    // The rung after the refusal never launches: the
                    // injected device-side build error. A held lane must
                    // be adopted, not dropped with the fact.
                    script.prefill_errors.push((1, LANE));
                } else {
                    script.prefill_publications.push((
                        1,
                        LANE,
                        first.clone(),
                        i64::from(*first.last().expect("a published token")),
                    ));
                    script.prefill_publications.push((
                        2,
                        LANE,
                        second.clone(),
                        i64::from(*second.last().expect("a published token")),
                    ));
                }
                lane.prefill = Some(Box::new(state));
                let mut lives = Vec::new();
                let mut first_error = None;
                match serving.prepare_live(&mut lane, RANKS) {
                    Ok(()) => {
                        assert_eq!(rank, PEER, "rank {rank}: the peer ladder runs");
                        serving.settle_mid_wave_lane(lane, &mut lives, &mut first_error);
                    }
                    Err(e) => {
                        assert_eq!(rank, REFUSING, "rank {rank}: only the refused lane fails");
                        assert!(
                            lane.holds_world_fact(),
                            "rank {rank}: the failed lane still holds its fact"
                        );
                        // The production mid-wave seam: adopt or answer.
                        serving.settle_mid_wave_prepare_error(
                            lane,
                            e,
                            &mut lives,
                            &mut first_error,
                        );
                    }
                }
                assert_eq!(lives.len(), 1, "rank {rank}: the lane was adopted");
                assert!(
                    first_error.is_none(),
                    "rank {rank}: adoption answers nothing"
                );
                if rank == REFUSING {
                    let before = read_available(&mut client);
                    assert!(
                        !before.contains("data: "),
                        "rank {rank} published the refused state: {before:?}"
                    );
                } else {
                    let before = read_until_contains(&mut client, "\"content\":\"A\"");
                    assert!(before.contains("\"content\":\"A\""), "{before:?}");
                }

                let report =
                    serving.plan_report(&lives, &[], 1, false, &std::collections::BTreeSet::new());
                let plan = world
                    .plan_step(rank, 1, report)
                    .expect("one ordered boundary plan");
                assert_eq!(
                    plan.retire.get(&LANE),
                    Some(&RetireReason::RestoreRefused),
                    "rank {rank}: the world retires the refused lane, not Lost"
                );
                serving.apply_planned_refusals(&plan, &mut lives, &mut []);
                serving.retire_planned_lanes(&mut lives, &mut first_error, &plan);
                assert!(
                    lives.is_empty(),
                    "rank {rank}: the retired lane left the live set"
                );
                let error = first_error.expect("the retirement is a lane failure");
                let error = format!("{error:#}");
                assert!(
                    error.contains("retired at step boundary"),
                    "rank {rank}: the world refusal is the answer: {error}"
                );
                answers
                    .lock()
                    .unwrap()
                    .push((rank, read_reply(client), error));
            });
        }
    });
    let answers = answers.lock().unwrap();
    assert_eq!(answers.len(), RANKS, "every rank answered");
    let answer = |rank: usize| {
        answers
            .iter()
            .find(|(at, _, _)| *at == rank)
            .map(|(_, reply, error)| (reply.as_str(), error.as_str()))
            .expect("rank answered")
    };
    let (peer_reply, peer_error) = answer(PEER);
    let (refusing_reply, refusing_error) = answer(REFUSING);
    assert_eq!(
        peer_error, refusing_error,
        "the ranks must answer the same terminal error"
    );
    assert!(
        !refusing_reply.contains("\"content\":\""),
        "the refusing rank published the refused state: {refusing_reply:?}"
    );
    assert_eq!(
        refusing_reply.matches("data: ").count(),
        1,
        "the refusing rank wrote only its terminal frame: {refusing_reply:?}"
    );
    assert_eq!(
        terminal_frame(peer_reply),
        terminal_frame(refusing_reply),
        "the ranks wrote different terminal frames (a silent close on the refusing rank)"
    );
}

/// The earlier check's concrete grammar path: the refused state publishes a
/// token the request's grammar rejects. That is an error in the rung's
/// publication tail, not a `lane.failure` settlement. The refusing rank
/// must record it and keep running every rung its peer runs (the launch
/// gate pairs them), then let the boundary plan's world refusal answer.
#[test]
fn a_refused_mid_wave_grammar_error_keeps_the_ladder_lockstep() {
    use crate::contract_stage::kind;
    use crate::launch_plan::RetireReason;
    use ember_core::completion::RecordHeader;
    use std::sync::Mutex;

    const TOKENIZER: &str = r#"{
            "decoder": {"type": "ByteLevel"},
            "model": {"vocab": {"{": 0, "}": 1}},
            "added_tokens": [{"id": 2, "content": "<|end|>", "special": true}]
        }"#;
    const RANKS: usize = 2;
    const PEER: usize = 0;
    const REFUSING: usize = 1;
    const LANE: i64 = 2;
    const GENERATION: u64 = 14;

    fn sampling_report(graph: &str, sequence: i64) -> crate::contract_stage::Report {
        let mut report = transfer_report(graph, sequence, None);
        report.sample = true;
        report
    }

    fn terminal_frame(reply: &str) -> &str {
        reply.rsplit("data: ").next().unwrap_or_default()
    }

    let world = crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5))
        .expect("a two-rank test world");
    let stamp = RequestStamp::now();
    let (tokenizer, _) = replay_tokenizer();
    let first = text_tokens(&tokenizer, "A");
    let second = text_tokens(&tokenizer, "B");
    let answers = Arc::new(Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        for rank in 0..RANKS {
            let world = Arc::clone(&world);
            let answers = Arc::clone(&answers);
            let stamp = stamp.clone();
            let first = first.clone();
            let second = second.clone();
            scope.spawn(move || {
                let mut serving = replay_serving(false, &[], false);
                serving.world = true;
                serving.rank = rank;
                serving.test_world = Some(Arc::clone(&world));
                serving.generation = GENERATION;
                serving
                    .contracts
                    .model
                    .graphs
                    .push(transfer_graph("init1", kind::INIT));
                let (conn, mut client) = pair();
                let mut lane = test_live(conn);
                lane.slot = LANE;
                lane.sink.set_slot(LANE);
                lane.budget = 8;
                lane.resume = transfer_resume(0, 4);
                lane.chunk = ChunkMeta::stamped("replay-model", &stamp);
                lane.stamp = stamp;
                let state = PrefillState {
                    frame: ember_core::Frame::default(),
                    reports: vec![
                        transfer_report("init1", 7, None),
                        sampling_report("prefill64", 7),
                        sampling_report("prefill128", 7),
                    ],
                    next: 0,
                    first_rung: None,
                    sentinel_staged: true,
                    cohort: RANKS,
                    prearmed: None,
                    whole_ladder: true,
                    staging: Default::default(),
                };
                start_batch_streams(std::slice::from_mut(&mut lane), Duration::ZERO);
                let script = serving.scripted.as_mut().expect("a replay serving");
                if rank == REFUSING {
                    let engine = ember_core::grammar::GrammarEngine::from_tokenizer_json(
                        TOKENIZER.as_bytes(),
                        2,
                        1,
                    )
                    .expect("fixture tokenizer");
                    lane.grammar = Some(
                        crate::grammar_serve::GrammarLane::new(
                            &engine,
                            serde_json::json!({"type": "object"}),
                        )
                        .expect("an object grammar admits its first token"),
                    );
                    script.prefill_rows.push((
                        0,
                        LANE,
                        RecordHeader {
                            generation: 5,
                            sequence: 7,
                            consumed: 0,
                            generated: 0,
                            sampled: -1,
                            status: 2,
                            error: 0,
                            reserved: 0,
                        },
                    ));
                    // The refused state's suffix publishes `}` first; the
                    // object grammar rejects it. This is the exact error
                    //  injected.
                    script.prefill_publications.push((1, LANE, vec![1], 1));
                } else {
                    script.prefill_publications.push((
                        1,
                        LANE,
                        first.clone(),
                        i64::from(*first.last().expect("a published token")),
                    ));
                    script.prefill_publications.push((
                        2,
                        LANE,
                        second.clone(),
                        i64::from(*second.last().expect("a published token")),
                    ));
                }
                lane.prefill = Some(Box::new(state));
                let mut lives = Vec::new();
                let mut first_error = None;
                if let Err(e) = serving.prepare_live(&mut lane, RANKS) {
                    // Spend the fact before failing so the assertion, not
                    // the drop guard, is the test's reported panic.
                    lane.sink.release_all();
                    panic!("rank {rank}: the ladder must finish: {e:#}");
                }
                assert!(
                    lane.prefill.is_none(),
                    "rank {rank}: every rung ran despite the grammar error"
                );
                if rank == REFUSING {
                    assert!(lane.holds_world_fact());
                    assert!(
                        lane.failure.is_some(),
                        "rank {rank}: the grammar error is the lane's local failure"
                    );
                } else {
                    assert!(lane.failure.is_none(), "rank {rank}: the peer is clean");
                }
                serving.settle_mid_wave_lane(lane, &mut lives, &mut first_error);
                assert_eq!(lives.len(), 1);
                if rank == REFUSING {
                    let before = read_available(&mut client);
                    assert!(
                        !before.contains("data: "),
                        "rank {rank} published the refused state: {before:?}"
                    );
                } else {
                    let before = read_until_contains(&mut client, "\"content\":\"A\"");
                    assert!(before.contains("\"content\":\"A\""), "{before:?}");
                }

                let report =
                    serving.plan_report(&lives, &[], 1, false, &std::collections::BTreeSet::new());
                let plan = world
                    .plan_step(rank, 1, report)
                    .expect("one ordered boundary plan");
                assert_eq!(
                    plan.retire.get(&LANE),
                    Some(&RetireReason::RestoreRefused),
                    "rank {rank}: the world refusal wins over the grammar error"
                );
                serving.apply_planned_refusals(&plan, &mut lives, &mut []);
                serving.retire_planned_lanes(&mut lives, &mut first_error, &plan);
                let error = first_error.expect("the retirement is a lane failure");
                assert!(
                    format!("{error:#}").contains("retired at step boundary"),
                    "rank {rank}: the world refusal is the answer"
                );
                answers
                    .lock()
                    .unwrap()
                    .push((rank, read_reply(client), format!("{error:#}")));
            });
        }
    });
    let answers = answers.lock().unwrap();
    assert_eq!(answers.len(), RANKS, "every rank answered");
    let answer = |rank: usize| {
        answers
            .iter()
            .find(|(at, _, _)| *at == rank)
            .map(|(_, reply, error)| (reply.as_str(), error.as_str()))
            .expect("rank answered")
    };
    let (peer_reply, peer_error) = answer(PEER);
    let (refusing_reply, refusing_error) = answer(REFUSING);
    assert_eq!(peer_error, refusing_error);
    assert!(
        !refusing_reply.contains("\"content\":\""),
        "the grammar-rejected state was published: {refusing_reply:?}"
    );
    assert_eq!(
        terminal_frame(peer_reply),
        terminal_frame(refusing_reply),
        "the ranks wrote different terminal frames"
    );
}

/// Route: a buffered multi-choice completion group has no
/// step plan, so it must not run in a cross-rank world. Both ranks refuse
/// before the header with the same typed body: no choice bytes and no
/// usage can carry a state a peer would retire.
#[test]
fn a_multi_choice_group_refuses_in_a_multi_rank_world() {
    let world = crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5))
        .expect("a two-rank test world");
    let (tokenizer, _) = replay_tokenizer();
    let body = serde_json::json!({"prompt": ["hello", "world"], "n": 2, "max_tokens": 4});
    let mut replies = Vec::new();
    for rank in 0..2 {
        let mut serving = replay_serving(false, &[], false);
        serving.world = true;
        serving.rank = rank;
        serving.test_world = Some(Arc::clone(&world));
        let plan = completion_plan(&tokenizer, &body).expect("a valid group");
        let (mut conn, client) = pair();
        serving
            .run_completion_group(&mut conn, plan)
            .expect("the refusal is answered");
        drop(conn);
        replies.push(read_reply(client));
    }
    assert_eq!(
        replies[0], replies[1],
        "both ranks answer the same typed refusal"
    );
    assert!(
        replies[0].contains("multi-rank world"),
        "the refusal names the reason: {:?}",
        replies[0]
    );
    assert!(
        !replies[0].contains("\"choices\""),
        "no completion choice body: {:?}",
        replies[0]
    );
    assert!(
        !replies[0].contains("\"usage\""),
        "no usage counts a refused state: {:?}",
        replies[0]
    );
}

/// A pending refusal belongs to the lane that read it. If that lane leaves
/// before the plan and its physical slot is reused, the new request must
/// not be retired by the old refusal. At `0f57fbf5` the pending set held a
/// bare slot, so the new lane was answered `WorldRestoreRefused`; the fact
/// is now a field of the lane, so it cannot outlive it.
#[test]
fn a_reused_slot_does_not_inherit_a_refused_lanes_retirement() {
    use crate::contract_stage::kind;

    let world = crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5))
        .expect("a two-rank test world");
    let mut serving = replay_serving(false, &[], false);
    serving.world = true;
    serving.rank = 0;
    serving.test_world = Some(Arc::clone(&world));
    serving.generation = 11;
    let (conn, lane_client) = pair();
    let mut lane = test_live(conn);
    lane.slot = 4;
    lane.resume = transfer_resume(128, 4);
    serving
        .apply_state_transfer_decision(
            &mut lane,
            1,
            &transfer_report("restore1", 7, None),
            kind::RESTORE,
            Some(StateTransferRefusal::Device {
                status: 3,
                error: 72,
            }),
        )
        .expect("the refusal is a lane decision");
    assert!(
        lane.sink.holds(LaneFact::RestoreRefused),
        "the refusal is the lane's own fact"
    );
    // A fact-owning lane cannot leave before its plan; the wave abort is
    // the only pre-plan disposal authority and it spends the fact. The
    // answer is the rank-independent world refusal.
    let mut lives = vec![lane];
    serving.abandon_wave_and_clear(
        &mut lives,
        std::iter::empty(),
        Vec::new(),
        &anyhow::anyhow!("reset"),
        false,
        false,
    );
    drop(lives);
    let reply = read_reply(lane_client);
    assert!(
        reply.starts_with("HTTP/1.1 500"),
        "the aborted refused lane is answered, not closed silently: {reply:?}"
    );
    assert!(
        reply.contains("server_error"),
        "the abort answers the lane's typed failure: {reply:?}"
    );

    let (conn, _client) = pair();
    let mut next = test_live(conn);
    next.slot = 4;
    next.resume = transfer_resume(0, 4);
    let report = serving.plan_report(
        std::slice::from_ref(&next),
        &[],
        1,
        false,
        &std::collections::BTreeSet::new(),
    );
    assert!(
        report.restore_refused.is_empty(),
        "a reused slot must not inherit the old lane's refusal"
    );
    let plan = crate::launch_plan::plan_step(&[report]);
    assert!(
        !plan.retires(4),
        "the new request at the reused slot keeps running"
    );
}

/// failing before the fix: a wave that ends while its last plan named
/// a successor launch returned from `handle_batch` with the record still
/// `Some`. The graph stayed on the serving stream, its event, Engram ticket
/// and host staging frame crossed into the next wave, and the next wave's
/// first boundary paid a wasted drain — no readback, no commit, no prefetch.
/// The launch must be consumed by the wave that issued it.
#[test]
fn a_wave_that_ends_does_not_leave_its_successor_in_flight() {
    use std::sync::atomic::Ordering;

    let destroys = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let waits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut serving = replay_serving(false, &[], false);
    serving.generation = 30;
    serving.dense_inflight = Some(tag_probe_inflight(
        vec![0],
        vec![1],
        vec![0],
        vec![0],
        Arc::clone(&destroys),
        Arc::clone(&waits),
    ));
    let (_tx, work) = std::sync::mpsc::channel::<Job>();
    let mut queue = crate::admission::Queue::new();
    serving
        .handle_batch(Vec::new(), &work, &mut queue, None)
        .expect("an empty wave serves");
    assert!(
        serving.dense_inflight.is_none(),
        "the successor launch must not cross the wave boundary"
    );
    assert_eq!(
        waits.load(Ordering::SeqCst),
        1,
        "the wave end waits the launch's completion event exactly once"
    );
    assert_eq!(
        destroys.load(Ordering::SeqCst),
        1,
        "the drained record destroys its event"
    );
}

/// failing before the fix: a cohort no front tagged entered the world
/// launch gate (`vote`, generation `u64::MAX`, ordinal n+1) while the peers
/// were still in the tagged wave at entry n. The gate cannot pair the two,
/// so the entry parks until the deadline and poisons the gate. The world
/// therefore refuses it before any rendezvous, on every boot (the CPU replay
/// has no device, so the decision must be visible without one).
#[test]
fn an_untagged_cohort_is_refused_before_any_world_rendezvous() {
    use crate::launch_plan::UNTAGGED_GENERATION;

    let world = crate::rank_group::RankWorld::with_gate_timeout(
        vec![0, 1, 2, 3],
        Duration::from_millis(400),
    )
    .expect("a four-rank test world");
    let mut serving = replay_serving(false, &[], false);
    serving.world = true;
    serving.rank = 0;
    serving.test_world = Some(Arc::clone(&world));
    serving.generation = UNTAGGED_GENERATION;

    let refusal = UntaggedCohort { degree: 4 };
    let error = serving
        .vote_wave(BatchFingerprint::new(0, &[]))
        .expect_err("an untagged vote is refused");
    assert_eq!(error.downcast_ref::<UntaggedCohort>(), Some(&refusal));
    let error = serving
        .launch(0, "decode1")
        .expect_err("an untagged launch is refused");
    assert_eq!(error.downcast_ref::<UntaggedCohort>(), Some(&refusal));
    let keys_before = serving.plan_seq;
    let error = serving
        .submit_step_plan(&[], &[], 0, true, &std::collections::BTreeSet::new())
        .expect_err("an untagged plan round is refused");
    assert_eq!(error.downcast_ref::<UntaggedCohort>(), Some(&refusal));
    assert_eq!(
        serving.plan_seq, keys_before,
        "the refusal happens before the ordered plan key is consumed"
    );

    // A tagged cohort in the same world still takes its round: the refusal
    // is about the tag, not about serving.
    serving.generation = 30;
    serving
        .vote_wave(BatchFingerprint::new(0, &[]))
        .expect("a tagged cohort votes");
    assert!(!world.gate().is_aborted(), "the world is untouched");
}

/// the split itself, as a witness: the log's two states cannot share
/// a barrier. Ranks 0 and 2 left wave 30 and waited at the untagged vote
/// (`wave u64::MAX entry 5203 'vote'`); ranks 1 and 3 were still in the
/// wave, whose last entry was its `decode1` (`wave 30 entry 5202`). The gate
/// names exactly that table and poisons itself. `untagged_cohort_in_world`
/// is the refusal that keeps the product from ever producing the entry.
#[test]
fn an_untagged_gate_entry_cannot_pair_with_a_tagged_wave() {
    use crate::launch_plan::UNTAGGED_GENERATION;
    use ember_cuda::{BatchFingerprint as Fingerprint, LaunchIdentity};

    let world = crate::rank_group::RankWorld::with_gate_timeout(
        vec![0, 1, 2, 3],
        Duration::from_millis(120),
    )
    .expect("a four-rank test world");
    let gate = world.gate();
    let wave_shape = Fingerprint::new_with_slots(1, &[1], &[0]);
    // All four ranks execute the wave's last planned decode. Every rank has
    // to arrive for the barrier to release, as on the builder.
    std::thread::scope(|scope| {
        for rank in 0..4 {
            let gate = Arc::clone(&gate);
            scope.spawn(move || {
                gate.wait(rank, LaunchIdentity::new(30, 5202, "decode1"), wave_shape)
                    .expect("the wave's decode is one planned launch");
            });
        }
    });
    // The two leavers enter the untagged cohort's vote; the two stayers are
    // still in the wave, so they never reach it. The first waiter to reach
    // the deadline reports the log's table (`only 2 of 4`); the second is
    // released by the poison and names the same four states.
    let texts = Arc::new(std::sync::Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        for rank in [0usize, 2] {
            let gate = Arc::clone(&gate);
            let texts = Arc::clone(&texts);
            scope.spawn(move || {
                let error = gate
                    .wait(
                        rank,
                        LaunchIdentity::new(UNTAGGED_GENERATION, 5203, "vote"),
                        Fingerprint::new(0, &[]),
                    )
                    .expect_err("an untagged vote cannot pair");
                texts.lock().unwrap().push(error.to_string());
            });
        }
    });
    let texts = texts.lock().unwrap();
    assert_eq!(texts.len(), 2, "both leavers are answered");
    assert!(
        texts
            .iter()
            .any(|text| text.contains("only 2 of 4 ranks reached the launch barrier")),
        "the replay's line names two arrived ranks: {texts:?}"
    );
    for text in texts.iter() {
        for leaver in [0usize, 2] {
            // The identity prints the reserved generation numerically; the
            // builder's report abbreviates it as `u64::MAX`.
            assert!(
                text.contains(&format!(
                    "rank {leaver} at wave {} entry 5203 'vote'",
                    UNTAGGED_GENERATION
                )),
                "{text}"
            );
        }
        for stayer in [1usize, 3] {
            assert!(
                text.contains(&format!("rank {stayer} at wave 30 entry 5202 'decode1'")),
                "{text}"
            );
        }
    }
    assert!(gate.is_aborted(), "the un-pairable entry poisons the gate");
    assert_eq!(
        world.abort_reason(),
        None,
        "the gate, not the world, names it"
    );
    assert!(
        untagged_cohort_in_world(4, UNTAGGED_GENERATION),
        "the refusal covers the untagged cohort"
    );
    assert!(
        !untagged_cohort_in_world(4, 30),
        "a tagged wave generation is allowed"
    );
    assert!(
        !untagged_cohort_in_world(1, UNTAGGED_GENERATION),
        "a one-rank world has nothing to pair with"
    );
}

///  blocker 1: the dispatch seam refuses the untagged rows
/// that would `begin_wave(UNTAGGED_WAVE)` — the generation routes, POST only —
/// and serves every other route on the rank. The world front writes its
/// `/internal/record` witness, `/v1/models`, `/`, `/metrics` and `/health`
/// reads to these ports untagged between cohorts; refusing one of them is a
/// world abort, not a 400 (`a_two_rank_world_serves_the_fronts_reads_between_waves`
/// in `world_proxy` drives the front against this predicate).
#[test]
fn the_untagged_refusal_covers_only_the_generation_routes() {
    for path in [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/responses",
        "/v1/messages",
        // The DeepSeek spelling names the same launch: `canonical_route`
        // maps it onto `/v1/messages`, and the world front decides whether
        // to stamp and wave from this same predicate.
        "/anthropic/v1/messages",
        "/api/chat",
        "/api/generate",
    ] {
        assert!(refuses_untagged(4, "POST", path), "POST {path}");
        assert!(
            refuses_untagged(4, "POST", &format!("{path}?trace=1")),
            "POST {path} with a query"
        );
        assert!(
            !refuses_untagged(4, "GET", path),
            "GET {path} launches nothing"
        );
        assert!(
            !refuses_untagged(1, "POST", path),
            "a one-rank world has no peer to pair with"
        );
    }
    for (method, path) in [
        ("GET", "/internal/record"),
        ("GET", "/internal/lane"),
        ("GET", "/metrics"),
        ("GET", "/v1/models"),
        ("GET", "/v1/models/ember"),
        ("GET", "/models"),
        ("GET", "/anthropic/v1/models"),
        ("GET", "/health"),
        ("GET", "/v1/responses"),
        ("POST", "/v1/messages/count_tokens"),
        ("POST", "/anthropic/v1/messages/count_tokens"),
        ("GET", "/api/tags"),
        ("POST", "/api/show"),
        ("POST", "/no-such-route"),
    ] {
        assert!(!refuses_untagged(4, method, path), "{method} {path}");
    }
}

/// The world front's join witness: `/internal/lane` returns the record a
/// finished front-stamped lane left, and 404 for a stamp this rank never
/// finished. The reply is a digest, never the token ids.
#[test]
fn the_internal_lane_route_serves_a_finished_lanes_record() {
    let mut serving = replay_serving(false, &[], false);
    let digest = lane_witness_digest(&[11, 22], 33, 3);
    serving.lane_witness.record(
        "1.abcdef".to_string(),
        LaneWitnessRecord {
            digest: digest.clone(),
            tokens: 2,
            usage: 3,
            exact: true,
            ambiguous: false,
        },
    );
    let reply = run_handle_request_raw(
        &mut serving,
        "GET",
        "/internal/lane?stamp=1.abcdef",
        Vec::new(),
        "",
    );
    assert!(reply.starts_with("HTTP/1.1 200 OK"), "{reply}");
    let body = response_body(&reply);
    assert_eq!(body["tokens"], 2);
    assert_eq!(body["usage"], 3);
    assert_eq!(body["exact"], true);
    assert_eq!(body["digest"], digest);
    assert!(
        body.get("token_ids").is_none() && body.get("tokens").is_some(),
        "the record exposes a count and a digest, not ids: {body}"
    );
    let missing = run_handle_request_raw(
        &mut serving,
        "GET",
        "/internal/lane?stamp=2.abcdef",
        Vec::new(),
        "",
    );
    assert!(missing.starts_with("HTTP/1.1 404"), "{missing}");
}

/// Two lanes sharing a front stamp cannot be attributed, so neither record
/// is a witness. The digest changes with the token ids, the terminal id and
/// the usage count, and an inexact record is never served as exact.
#[test]
fn the_lane_witness_record_is_sensitive_and_unambiguous() {
    let digest = lane_witness_digest(&[1, 2], 3, 4);
    assert_eq!(digest, lane_witness_digest(&[1, 2], 3, 4));
    assert_ne!(digest, lane_witness_digest(&[1, 3], 3, 4), "token id");
    assert_ne!(digest, lane_witness_digest(&[1, 2], 4, 4), "terminal id");
    assert_ne!(digest, lane_witness_digest(&[1, 2], 3, 5), "usage");
    assert_ne!(
        digest,
        lane_witness_digest(&[1, 2, 4], 3, 4),
        "a longer sequence"
    );
    let table = LaneWitnessTable::default();
    table.record(
        "stamp".to_string(),
        LaneWitnessRecord {
            digest: digest.clone(),
            tokens: 2,
            usage: 4,
            exact: true,
            ambiguous: false,
        },
    );
    assert_eq!(table.lookup("stamp").map(|r| r.tokens), Some(2));
    table.record(
        "stamp".to_string(),
        LaneWitnessRecord {
            digest: lane_witness_digest(&[9], 3, 2),
            tokens: 1,
            usage: 2,
            exact: true,
            ambiguous: false,
        },
    );
    assert!(
        table.lookup("stamp").is_none(),
        "two lanes on one stamp are ambiguous"
    );
}

/// The cohort witness covers exactly the stamps the front listed: a lane
/// that finishes later (a live join) adds a record but leaves the cohort
/// digest unchanged, a different cohort row changes it, and an incomplete,
/// ambiguous or inexact cohort is never reported as a usable witness.
#[test]
fn the_internal_lane_route_serves_a_cohort_witness() {
    let mut serving = replay_serving(false, &[], false);
    for (stamp, digest, tokens, usage, exact) in [
        (
            "1.abcdef",
            lane_witness_digest(&[11, 22], 33, 3),
            2,
            3,
            true,
        ),
        ("2.abcdef", lane_witness_digest(&[44], -1, 1), 1, 1, true),
        ("4.abcdef", lane_witness_digest(&[55], -1, 2), 1, 2, false),
    ] {
        serving.lane_witness.record(
            stamp.to_string(),
            LaneWitnessRecord {
                digest,
                tokens,
                usage,
                exact,
                ambiguous: false,
            },
        );
    }
    let cohort = || ["1.abcdef", "2.abcdef"];
    let expected = cohort_witness_digest(&serving.lane_witness, &cohort())
        .expect("both cohort records exist")
        .0;
    let reply = run_handle_request_raw(
        &mut serving,
        "GET",
        "/internal/lane?stamps=1.abcdef,2.abcdef",
        Vec::new(),
        "",
    );
    assert!(reply.starts_with("HTTP/1.1 200 OK"), "{reply}");
    let body = response_body(&reply);
    assert_eq!(body["lanes"], 2);
    assert_eq!(body["exact"], true);
    assert_eq!(body["digest"], expected);

    // A lane that finished after the cohort must not advance its digest:
    // the witness is the cohort's own records, not the moving table.
    serving.lane_witness.record(
        "3.abcdef".to_string(),
        LaneWitnessRecord {
            digest: lane_witness_digest(&[7], -1, 1),
            tokens: 1,
            usage: 1,
            exact: true,
            ambiguous: false,
        },
    );
    let later = run_handle_request_raw(
        &mut serving,
        "GET",
        "/internal/lane?stamps=1.abcdef,2.abcdef",
        Vec::new(),
        "",
    );
    assert_eq!(
        response_body(&later)["digest"],
        expected,
        "a later lane record must not change the cohort witness"
    );
    assert_ne!(
        cohort_witness_digest(&serving.lane_witness, &["1.abcdef", "2.abcdef", "3.abcdef"])
            .unwrap()
            .0,
        expected,
        "the record set, not only its rows, is part of the digest"
    );
    assert_ne!(
        cohort_witness_digest(&serving.lane_witness, &["2.abcdef", "1.abcdef"])
            .unwrap()
            .0,
        expected,
        "the lane order is part of the digest"
    );

    let missing = run_handle_request_raw(
        &mut serving,
        "GET",
        "/internal/lane?stamps=1.abcdef,9.abcdef",
        Vec::new(),
        "",
    );
    assert!(missing.starts_with("HTTP/1.1 404"), "{missing}");

    let inexact = run_handle_request_raw(
        &mut serving,
        "GET",
        "/internal/lane?stamps=1.abcdef,4.abcdef",
        Vec::new(),
        "",
    );
    assert!(inexact.starts_with("HTTP/1.1 200 OK"), "{inexact}");
    let inexact = response_body(&inexact);
    assert_eq!(inexact["lanes"], 2);
    assert_eq!(
        inexact["exact"], false,
        "an inexact record must not be served as an exact witness"
    );

    serving.lane_witness.record(
        "1.abcdef".to_string(),
        LaneWitnessRecord {
            digest: lane_witness_digest(&[9], -1, 1),
            tokens: 1,
            usage: 1,
            exact: true,
            ambiguous: false,
        },
    );
    let ambiguous = run_handle_request_raw(
        &mut serving,
        "GET",
        "/internal/lane?stamps=1.abcdef,2.abcdef",
        Vec::new(),
        "",
    );
    assert!(
        ambiguous.starts_with("HTTP/1.1 404"),
        "two lanes on one stamp cannot witness: {ambiguous}"
    );
}

/// The finalizer records a front-stamped lane's committed ids before the
/// reply is rendered; a direct client has no front stamp and no record.
#[test]
fn a_finished_front_stamped_lane_records_its_committed_tokens() {
    let mut serving = replay_serving(false, &[], false);
    let (conn, client) = pair();
    let mut lane = test_live(conn);
    lane.streaming = false;
    lane.out = vec![11, 22];
    lane.generated = 3;
    lane.pending = 33;
    lane.stamp = RequestStamp::parse("X-Ember-Request-Stamp: 1.abcdef\n").expect("a front stamp");
    assert!(serving.finish_lane(lane, &mut None).is_none());
    let reply = read_reply(client);
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    let record = serving
        .lane_witness
        .lookup("1.abcdef")
        .expect("the finished lane's record");
    assert_eq!(record.tokens, 2);
    assert_eq!(record.usage, 3);
    assert!(
        record.exact,
        "no suppressed terminal under the default policy"
    );
    assert_eq!(record.digest, lane_witness_digest(&[11, 22], 33, 3));

    let (conn, client) = pair();
    let mut direct = test_live(conn);
    direct.streaming = false;
    direct.out = vec![11, 22];
    direct.generated = 3;
    direct.pending = 33;
    assert!(serving.finish_lane(direct, &mut None).is_none());
    let _ = read_reply(client);
    assert_eq!(
        serving.lane_witness.recorded(),
        1,
        "a direct client's lane is not recorded"
    );

    let mut minimum = test_live(pair().0);
    minimum.streaming = false;
    minimum.eos = EosPolicy::new(false, 2);
    minimum.stamp =
        RequestStamp::parse("X-Ember-Request-Stamp: 2.abcdef\n").expect("a front stamp");
    assert!(serving.finish_lane(minimum, &mut None).is_none());
    let inexact = serving
        .lane_witness
        .lookup("2.abcdef")
        .expect("a suppressed-terminal lane still records a weaker witness");
    assert!(!inexact.exact, "min_tokens makes the digest inexact");
}

/// The step-0 report is the one that carries the wave's restore
/// reservations; every later report leaves the field empty. The plan's
/// admission decision uses the physical slot as its key, which is the same
/// key `apply_wave_restore` reads and survives the retirement of a gone
/// sibling.
#[test]
fn the_step_zero_report_carries_the_wave_restore_reservations() {
    use crate::launch_plan::LaneKey;

    let mut serving = replay_serving(false, &[], false);
    serving.generation = 9;
    let mut lives = Vec::new();
    for (slot, prefix) in [(0i64, 128usize), (1, 0)] {
        let mut lane = test_live(pair().0);
        lane.slot = slot;
        lane.resume = transfer_resume(prefix, 4);
        lives.push(lane);
    }
    let step0 = serving.plan_report(&lives, &[], 0, true, &std::collections::BTreeSet::new());
    assert_eq!(
        step0.admission.hits.get(&LaneKey::new(9, 0)),
        Some(&Some(128)),
        "the step-0 report carries the reserved hit by physical slot"
    );
    assert_eq!(
        step0.admission.hits.get(&LaneKey::new(9, 1)),
        Some(&None),
        "a lane that reserved no prefix reports the miss"
    );
    let later = serving.plan_report(&lives, &[], 1, false, &std::collections::BTreeSet::new());
    assert!(
        later.admission.hits.is_empty(),
        "only the step-0 plan decides the wave restore"
    );
}

/// The step-0 plan is submitted **after** the streams start: a client that
/// already hung up is known before the report, so the plan retires the lane
/// on every rank before any rank stages its prefill. At `0f57fbf5` the
/// report was built first (the lane was still live) and only
/// `start_batch_streams` later marked it gone, which left the gone rank
/// skipping a ladder its peers ran.
#[test]
fn the_step_zero_plan_is_submitted_after_the_client_state_is_known() {
    use crate::launch_plan::RetireReason;

    let mut serving = replay_serving(false, &[], false);
    let (conn, client) = pair();
    let mut lane = test_live(conn);
    lane.slot = 0;
    drop(client);
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while !lane.sink.peer_closed() && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(
        lane.sink.peer_closed(),
        "the client close is visible before the plan"
    );
    let mut lives = vec![lane];
    let plan = serving
        .submit_wave_step_zero(&mut lives)
        .expect("the wave's step-0 plan");
    assert!(lives[0].gone, "the wave start marks the lane gone");
    assert_eq!(
        plan.retire.get(&0),
        Some(&RetireReason::Client),
        "the plan retires the gone lane on every rank"
    );
    assert!(!plan.launches_lane(0));
}

/// The acceptance replay's shape at the serving plan seam: four ranks hold
/// a decoding cohort, a join arrives at a boundary, and one rank is late by
/// 0.2-1.5 s while its peers already reached the next step round. There is
/// one plan stream, so the peers wait for that rank's own progress and the
/// late rank finds the same step key — no admission board and no
/// `PlanTimeout`.
///
/// The pre-fix sequence is the one reproduced at baseline `78bdd546`: the
/// late rank skipped the joiner's admission round (a `gone` lane or the
/// drained fast path) and entered the step round while its peers waited on
/// the admission board. Both sides answered `PlanTimeout` after the bound.
#[test]
fn a_staggered_join_with_a_late_rank_plans_without_a_timeout() {
    const RANKS: usize = 4;
    const STEPS: u64 = 6;
    let world = crate::rank_group::RankWorld::with_gate_timeout(
        vec![0, 1, 2, 3],
        Duration::from_millis(750),
    )
    .expect("a four-rank test world");
    let plans = Arc::new(std::sync::Mutex::new(vec![Vec::new(); RANKS]));
    std::thread::scope(|scope| {
        for rank in 0..RANKS {
            let world = Arc::clone(&world);
            let plans = Arc::clone(&plans);
            scope.spawn(move || {
                let mut serving = replay_serving(false, &[], false);
                serving.world = true;
                serving.rank = rank;
                serving.test_world = Some(Arc::clone(&world));
                serving.generation = 41;
                let mut lives = Vec::new();
                for slot in 0..2i64 {
                    let (conn, _client) = pair();
                    let mut lane = test_live(conn);
                    lane.slot = slot;
                    lane.resume = transfer_resume(0, 0);
                    lives.push(lane);
                }
                // Step 0: the cohort's decode plan.
                serving
                    .submit_step_plan(&lives, &[], 0, true, &std::collections::BTreeSet::new())
                    .unwrap_or_else(|error| panic!("rank {rank} step 0: {error:#}"));
                let mut seen = Vec::new();
                for step in 1..=STEPS {
                    // A join at step 3: one ready lane arrives at the
                    // boundary on every rank.
                    let mut joining = Vec::new();
                    if step == 3 {
                        let (conn, _client) = pair();
                        let mut lane = test_live(conn);
                        lane.slot = 2;
                        lane.resume = transfer_resume(0, 0);
                        joining.push(lane);
                    }
                    // Local prefill/admission work before the report. Rank 3
                    // is 1.5 s late at the first decode boundary; every rank
                    // publishes progress while it works, so the step board
                    // waits for the work rather than a clock.
                    let busy_ms = match (rank, step) {
                        (3, 2) => 1_500,
                        _ => (rank as u64 * 7 + step * 3) % 27,
                    };
                    let until = std::time::Instant::now() + Duration::from_millis(busy_ms);
                    while std::time::Instant::now() < until {
                        std::thread::sleep(Duration::from_millis(5));
                        world.progress(rank);
                    }
                    let plan = serving
                        .submit_step_plan(
                            &lives,
                            &joining,
                            step,
                            !joining.is_empty(),
                            &std::collections::BTreeSet::new(),
                        )
                        .unwrap_or_else(|error| panic!("rank {rank} step {step}: {error:#}"));
                    assert!(
                        plan.lanes.contains(&0) && plan.lanes.contains(&1),
                        "rank {rank} step {step}: the cohort launched: {:?}",
                        plan.lanes
                    );
                    if step == 3 {
                        assert!(
                            plan.lanes.contains(&2),
                            "rank {rank}: the join was adopted at its boundary"
                        );
                    }
                    seen.push((step, plan.lanes.clone()));
                    // The join decodes from the next boundary on every rank.
                    if step == 3 {
                        lives.append(&mut joining);
                    }
                }
                plans.lock().unwrap()[rank] = seen;
            });
        }
    });
    let plans = plans.lock().unwrap();
    for rank in 1..RANKS {
        assert_eq!(
            plans[rank], plans[0],
            "rank {rank} executed a different ordered plan stream"
        );
    }
    assert_eq!(plans[0].len(), STEPS as usize);
    assert_eq!(
        world.abort_reason(),
        None,
        "no plan round timed out or aborted the world"
    );
}
