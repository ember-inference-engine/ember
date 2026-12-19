//! MTP state transfer, restore rungs, demotion and snapshot stores, moved out of restore.rs.
use super::*;

/// Every MTP state-transfer rung is validated against this request's own
/// row: init (consumed 0), restore (the admitted prefix), snapshot (the
/// staged boundary), and a status-3 row is final because an MTP ladder has
/// no retry seam. Before this fix only the last suffix prefill read a row,
/// so a refused restore was silently accepted (#567 review BLOCKER).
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
    assert!(
        matches!(
            serving.mtp_state_transfer_row(&resume, &snapshot, kind::SNAPSHOT, &refused, 0),
            Some((
                kind::SNAPSHOT,
                StateTransferRefusal::Device {
                    status: 3,
                    error: 0
                }
            ))
        ),
        "a package-refused snapshot on an MTP ladder has no retry seam and must be refused"
    );

    // The publisher frame's prompt-end snapshot follows the sampling
    // prefill, so its row reports `generated = 1` (the admission token).
    // The expected count is the rung's, not a constant: refusing it ended
    // every cache-off `--mtp` request (#599).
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
    let store_boundary = serving.mtp_store_boundary(ids.len(), 0, 0, serving.prefix_exact(false));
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
        prefill_row_reads: Default::default(),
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
    lane.ids = ids.clone().into();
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
/// and refuse the opposite shape (#567 review BLOCKER at `2be69af0`).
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
        prefill_row_reads: Default::default(),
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

/// #1014 off arm (`world aborted: rank 0: wave 81 failed: the init1 MTP
/// completion row could not be read: record refused: generation 0 is not
/// positive`): the first copy of a cold ladder's `init1` row still held
/// zeroed bytes. The read returned that copy's decode error before the
/// state-transfer settle loop saw it, so the row was never copied again and
/// the wave failed. The undecodable copy is copied again and the fresh row
/// is accepted; a row that never decodes fails with the same message.
#[test]
fn a_cold_mtp_init_row_whose_first_copy_does_not_decode_is_copied_again() {
    use crate::contract_stage::kind;
    use ember_core::completion::RecordHeader;

    const SLOT: i64 = 1;
    let mut serving = join_restore_serving(16);
    serving
        .contracts
        .model
        .graphs
        .push(ember_core::GraphContract {
            pending_token: None,
            name: "init1".to_string(),
            kind: kind::INIT,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        });
    let zeroed = RecordHeader {
        generation: 0,
        sequence: 0,
        consumed: 0,
        generated: 0,
        sampled: 0,
        status: 0,
        error: 0,
        reserved: 0,
    };
    // The init row `init1` (launch 0, submission sequence 1) publishes for
    // generation 9: nothing consumed, nothing generated.
    let fresh = RecordHeader {
        generation: 9,
        sequence: 1,
        consumed: 0,
        generated: 0,
        sampled: -1,
        status: 2,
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
        prefill_row_reads: Default::default(),
    };
    // A cold ladder with the flag off: init, then the prompt's prefill.
    let mut state = mtp_staged_ladder(96, 0, SLOT, 9, 0, 96);
    state.reports.insert(0, mtp_report("init1", 1, None));
    state.last_prefill += 1;

    serving.scripted = Some(script(vec![(0, SLOT, zeroed), (0, SLOT, fresh)]));
    let refusal = serving
        .mtp_state_transfer_refusal(&state, 0)
        .expect("the zeroed copy is copied again");
    assert!(
        refusal.is_none(),
        "the fresh init row is accepted: {refusal:?}"
    );
    let reads = serving
        .scripted
        .as_ref()
        .map(|script| script.prefill_row_reads.borrow().len());
    assert_eq!(reads, Some(2), "one zeroed copy and one fresh copy");

    // A row that never decodes still fails the wave, with the message the
    // single read gave.
    serving.scripted = Some(script(vec![(0, SLOT, zeroed)]));
    let error = serving
        .mtp_state_transfer_refusal(&state, 0)
        .expect_err("a row that never decodes fails");
    assert_eq!(
        format!("{error:#}"),
        "the init1 MTP completion row could not be read: \
         record refused: generation 0 is not positive"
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
        prefill_row_reads: Default::default(),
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

/// Regression for `c143955` / `c143994`: a pooled Wide `restore1` refusal
/// must emit a structured 1-line `[  warn  ]` diagnostic capturing the P2P
/// source (`source=peer_p2p peer_cid=Some(...)`) BEFORE `invalidate_prefix_entry`
/// drops the entry and clears `wide_p2p_hydrated_sources`.
#[test]
fn pooled_wide_restore_refusal_logs_p2p_source_before_invalidation() {
    use ember_core::completion::RecordHeader;

    let page = 16usize;
    let mut serving = join_restore_serving(page);
    declare_restore_graph(&mut serving);
    serving.rank = 2;
    serving.mtp = true;
    serving.kv_pool = Some(PagePool::new(16));
    serving.backed = Some(BackedPages {
        pages: 16,
        page_bytes: 1024,
    });
    let tokens: Vec<u32> = (0..64).collect();
    let _lease = store_pooled_entry(&mut serving, tokens, 1, 64, 8, StateArm::Dense);
    let entry_seq = serving.cached.front().expect("cached prefix entry").seq;
    serving.wide_p2p_hydrated_sources.insert(entry_seq, 777);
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
                error: 72,
                reserved: 0,
            },
        )],
        prefill_publications: Vec::new(),
        prefill_errors: Vec::new(),
        prefill_row_reads: Default::default(),
    });

    let mut state = mtp_staged_ladder(96, 64, 1, 9, 64, 96);
    state.reports.insert(0, mtp_report("restore1", 1, None));
    state.last_prefill += 1;
    state.resume.prefix_slot = 1;
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.chunk.id = "chatcmpl-p2p-refusal".to_string();
    lane.slot = 1;
    lane.state_slot = 9;
    lane.pages = vec![10, 11, 12, 13, 14];
    lane.per_request.peer_hydrated = true;
    lane.resume = state.resume;
    lane.mtp_prefill = Some(Box::new(state));

    serving
        .mtp_prefill_step(&mut lane)
        .expect("refused pooled restore ends lane cleanly");
    assert!(
        serving.wide_p2p_hydrated_sources.is_empty(),
        "invalidation clears wide_p2p_hydrated_sources after logging"
    );
    let line = serving
        .prefix_refusal_log
        .last()
        .expect("pooled Wide restore refusal must emit a structured warn line");
    assert!(
        line.contains("Wide restore1 refused rank=2 id=chatcmpl-p2p-refusal")
            && line.contains("slot=1 state_slot=9 prefix_slot=1 gen=9 consumed=64")
            && line.contains("tail_block=4 tail_rem=0 pages_len=5 tail_page=Some(14)")
            && line.contains("source=peer_p2p peer_cid=Some(777)")
            && line.contains("action=end")
            && line.contains("ember_prefix_refused_restores_total=1")
            && line.contains("status 3, error 72"),
        "unexpected Wide restore diagnostic: {line}"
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
            false,
            false,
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
    let log = serving
        .prefix_refusal_log
        .last()
        .expect("single-path MTP restore refusal logs a structured warn line");
    assert!(
        log.contains("Wide restore1 refused")
            && log.contains("action=replan")
            && log.contains("source=local")
            && log.contains("ember_prefix_refused_restores_total=1"),
        "unexpected single-path MTP restore diagnostic: {log}"
    );
}

#[test]
fn run_mtp_budget_one_cold_shared_head_checkpoints_session_boundary() {
    use crate::contract_stage::kind;

    let mut serving = replay_dsv41_serving(&[42], false);
    serving.page_tokens = 128;
    serving.contracts.model.cache.page_tokens = 128;
    serving.contract = true;
    serving.prefix_cache = true;
    serving.session_cache = true;
    serving.exact_resume = true;
    serving.exact_continue = true;
    serving.mtp = true;
    serving.kv_pool = Some(ember_core::PagePool::new(128));
    serving.mtp_catalog = Some(
        crate::serve::sim4::SimWideSpec::rehearsal()
            .catalogue
            .with_sampler(crate::mtp_serve::SpecSampler::GatheredLogits),
    );
    for (name, kind) in [
        ("init1", kind::INIT),
        ("prefill256", kind::PREFILL),
        ("prefill512", kind::PREFILL),
        ("prefill1024", kind::PREFILL),
        ("prefill2048", kind::PREFILL),
        ("snapshot1", kind::SNAPSHOT),
        ("restore1", kind::RESTORE),
        ("resume1", kind::RESUME),
        ("speculative1x1", kind::SPECULATIVE),
    ] {
        if !serving.contracts.model.graphs.iter().any(|g| g.name == name) {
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
    }
    assert!(serving.continue_allowed());

    let ids: Vec<u32> = (0..2281u32).collect();
    let pooled: Vec<i32> = (0..24i32).collect();
    let miss_resume = crate::contract_stage::Resume {
        prefix_len: 0,
        prefix_slot: -1,
        snapshot_slot: 1,
        generation: 1,
        page_base: 0,
    };
    let mut prof = crate::profile::Profile::default();

    // Cold shared head (`shared_head = true`) with `budget = 1` and
    // `exact_end_ok = false` MUST checkpoint `session_boundary = 1280` on the
    // single-request MTP path (`mtp.rs`), placing `snapshot1` BEFORE the
    // trailing private suffix prefill (`1280..2281`).
    serving
        .run_mtp(
            "mtp-cold-shared-b1",
            crate::serve::mtp::MtpMedia {
                images: &[],
                feature_slot: -1,
            },
            &ids,
            1,
            EosPolicy::default(),
            &ember_core::stage::Sampling::default(),
            miss_resume,
            &pooled,
            1280,
            false,
            true,
            None,
            None,
            TestControls::default(),
            |_| Ok(()),
            &mut prof,
        )
        .expect("cold shared-head budget=1 run_mtp");
    let shared_graphs = serving.scripted.as_ref().unwrap().prefill_graphs.clone();
    let shared_snap = shared_graphs
        .iter()
        .position(|g| g.starts_with("snapshot"))
        .expect("cold shared-head ladder must stage a snapshot");
    assert!(
        shared_graphs[shared_snap + 1..]
            .iter()
            .any(|g| g.starts_with("prefill")),
        "cold shared-head budget=1 must snapshot at session_boundary=1280 before suffix prefill: {shared_graphs:?}"
    );

    // Non-shared `budget = 1` scout checkpoints exact prompt end `2281`
    // (snapshot at the end of the prefill ladder, no trailing prefill).
    serving
        .run_mtp(
            "mtp-scout-b1",
            crate::serve::mtp::MtpMedia {
                images: &[],
                feature_slot: -1,
            },
            &ids,
            1,
            EosPolicy::default(),
            &ember_core::stage::Sampling::default(),
            miss_resume,
            &pooled,
            1280,
            false,
            false,
            None,
            None,
            TestControls::default(),
            |_| Ok(()),
            &mut prof,
        )
        .expect("non-shared budget=1 run_mtp");
    let scout_graphs = serving.scripted.as_ref().unwrap().prefill_graphs.clone();
    assert!(
        scout_graphs.last().is_some_and(|g| g.starts_with("snapshot")),
        "non-shared budget=1 scout must snapshot exact prompt end 2281: {scout_graphs:?}"
    );

    // Once the 1280 shared head is already restored (`prefix_len = 1280`),
    // a `budget = 1` continuation checkpoints exact prompt end `2281`.
    let warm_resume = crate::contract_stage::Resume {
        prefix_len: 1280,
        prefix_slot: 2,
        snapshot_slot: 3,
        generation: 2,
        page_base: 0,
    };
    serving
        .run_mtp(
            "mtp-warm-shared-b1",
            crate::serve::mtp::MtpMedia {
                images: &[],
                feature_slot: -1,
            },
            &ids,
            1,
            EosPolicy::default(),
            &ember_core::stage::Sampling::default(),
            warm_resume,
            &pooled,
            1280,
            false,
            true,
            None,
            None,
            TestControls::default(),
            |_| Ok(()),
            &mut prof,
        )
        .expect("warm shared-head budget=1 run_mtp");
    let warm_graphs = serving.scripted.as_ref().unwrap().prefill_graphs.clone();
    assert!(
        warm_graphs.last().is_some_and(|g| g.starts_with("snapshot")),
        "warm shared-head budget=1 continuation must snapshot exact prompt end 2281: {warm_graphs:?}"
    );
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
                        let (mut lane, _client) =
                            join_boundary(&mut serving, &admission, rank, &body);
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

/// Four ranks restore the same MTP join and slice its publisher ladder at the
/// joiner's `--admission-prefill-chunk` width. The first plan runs the whole
/// ladder and the next adopts the lane. The trace is asserted at the same
/// seam: each rank emits one `[ mtp ] prefill 1 launches` line per rung, and
/// the last line carries the admission record. This retains FLIPCHECK risk 9's
/// CPU restore check (david/ember#518) on the sliced path.
#[test]
fn four_ranks_slice_a_restored_mtp_join() {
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
                    let (mut lane, _client) = join_boundary(&mut serving, &admission, rank, &body);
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
                        let expected_turns = if boundaries == 0 { staged_rungs } else { 0 };
                        assert_eq!(
                            work.prefill.len(),
                            expected_turns,
                            "rank {rank} boundary {boundaries}: the whole ladder is one slice"
                        );
                        for (index, turn) in work.prefill.iter().enumerate() {
                            assert_eq!(turn.slot, slot);
                            let staged = joining[0].mtp_prefill.as_ref().expect("the rung");
                            let report = &staged.reports[index];
                            assert_eq!(
                                (turn.start, turn.end),
                                (report.prompt_start, report.prompt_end),
                                "rank {rank} rung {index}: the planned window is the staged rung"
                            );
                            turns.push((turn.start, turn.end, work.prefill.len()));
                        }
                        assert_eq!(
                            plan.arms.get(&slot).copied(),
                            Some(crate::mtp_serve::SpecArm::Speculative),
                            "rank {rank}: the restored join speculates"
                        );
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
                        if boundaries == 1 {
                            assert!(
                                joining[0].mtp_prefill.is_none(),
                                "rank {rank}: the first slice launched the whole ladder"
                            );
                        }
                        assert!(
                            boundaries <= 2,
                            "rank {rank}: the next plan did not adopt the completed ladder"
                        );
                    }
                    assert_eq!(
                        boundaries, 2,
                        "rank {rank}: one sliced plan and one adoption plan"
                    );
                    assert_eq!(
                        serving.prefill_turns,
                        vec![slot; staged_rungs],
                        "rank {rank}: one planned turn per rung"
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
                        "rank {rank}: one MTP prefill line per rung"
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
                    // shutdown fence, #563) forbids moving a field out,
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
            "rank {rank}: all {RUNGS} rungs were planned"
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

/// One rank's cache lacks the restored prefix. The world demotes the lane
/// to token zero before any MTP rung runs: every rank returns the hit,
/// drops the staged MTP state, re-admits the miss and plans the first miss
/// rung from zero. The two-boundary handshake is the same one #475 gave the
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
                        let (mut lane, _client) =
                            join_boundary(&mut serving, &admission, rank, &body);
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
    lane.ids = vec![7; 64].into();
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

/// A restore completion header whose copy never lands is a typed read fault
/// only on the planner-backed batch; the unplanned single-request caller keeps
/// the same error terminal. The batch decision itself is the next gate entry
/// (`vote_restore_header`), so this seam proves the conversion and the
/// fatal/safe split without a device.
#[test]
fn a_restore_completion_header_read_fault_is_voted_only_by_the_planner_batch() {
    use crate::contract_stage::kind;
    use crate::serve::ReadFaultPolicy;

    let mut serving = join_restore_serving(16);
    declare_restore_graph(&mut serving);
    let mut state = mtp_staged_ladder(96, 64, 1, 9, 64, 96);
    state.reports.insert(0, mtp_report("restore1", 1, None));
    state.last_prefill += 1;
    state.resume.prefix_slot = 1;

    crate::serve::sim4::arm_completion_unsettled("restore1");
    let refusal = serving
        .mtp_state_transfer_refusal_with(&state, 0, ReadFaultPolicy::Vote)
        .expect("the batch turns the exhausted read into a typed refusal");
    assert!(
        matches!(
            refusal,
            Some((
                kind::RESTORE,
                StateTransferRefusal::ReadFault {
                    copies: 9,
                    unlanded: 144,
                    disagreements: 0,
                }
            ))
        ),
        "the exhausted completion header is the typed read fault: {refusal:?}"
    );

    crate::serve::sim4::arm_completion_unsettled("restore1");
    let error = serving
        .mtp_state_transfer_refusal(&state, 0)
        .expect_err("the unplanned caller keeps the read fault terminal");
    assert!(
        error
            .downcast_ref::<crate::session::readback::Unsettled>()
            .is_some(),
        "the single path propagates the original typed readback fault: {error:#}"
    );
}
