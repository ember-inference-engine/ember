//! The `join` serve tests; moved out of `serve.rs` unchanged (wave 3).
use super::protocol::status_line;
use super::*;
#[rustfmt::skip]
mod join_plan;
#[rustfmt::skip]
mod join_admission;
#[rustfmt::skip]
mod join_restore;
#[rustfmt::skip]
mod join_world;
/// A stored ladder with one 64-token rung the plan can name. Advancing it
/// once finishes the ladder without device work in a CPU replay.
pub(crate) fn pending_prefill_ladder(start: usize, end: usize) -> PrefillState {
    PrefillState {
        frame: ember_core::Frame {
            writes: Vec::new(),
            host: Vec::new(),
            launch_streams: Vec::new(),
            launches: 0,
            unresolved: Vec::new(),
        },
        local_launches: Default::default(),
        reports: vec![crate::contract_stage::Report {
            graph: "prefill64".to_string(),
            bytes: 64,
            skipped: Vec::new(),
            sample: false,
            pending_input: false,
            prompt_start: start,
            prompt_end: end,
            frame: 0,
            sequence: 1,
            boundary: None,
        }],
        next: 0,
        first_rung: None,
        sentinel_staged: true,
        cohort: 1,
        prearmed: None,
        whole_ladder: true,
        staging: Default::default(),
        page_table_window_len: 0,
        virtual_transfers: Default::default(),
    }
}

/// A stored ladder with two rungs: one chunk-stepped plan turn advances
/// only the first, so the state stays live across a boundary.
pub(crate) fn pending_two_rung_ladder() -> PrefillState {
    let mut state = pending_prefill_ladder(0, 64);
    state.reports[0].sample = true;
    state.reports.push(crate::contract_stage::Report {
        graph: "prefill64".to_string(),
        bytes: 64,
        skipped: Vec::new(),
        sample: true,
        pending_input: false,
        prompt_start: 64,
        prompt_end: 128,
        frame: 0,
        sequence: 2,
        boundary: None,
    });
    state
}

/// The plan turn that stages `[start, end)` on `slot`.
pub(crate) fn planned_turn(slot: i64, start: usize, end: usize) -> crate::launch_plan::PrefillTurn {
    crate::launch_plan::PrefillTurn {
        slot,
        start,
        end,
        tokens: end.saturating_sub(start),
        cost_us: crate::continuous::prefill_launch_cost_us(end.saturating_sub(start)),
        class: crate::launch_plan::LaneClass::Cold,
    }
}

/// A step plan carrying exactly this prefill decision.
pub(crate) fn work_plan(
    prefill: Vec<crate::launch_plan::PrefillTurn>,
    ready: Vec<i64>,
    drained: bool,
) -> crate::launch_plan::StepPlan {
    work_plan_restaging(prefill, ready, drained, Vec::new())
}

/// [`work_plan`] with the slots the plan demoted to a re-stage.
pub(crate) fn work_plan_restaging(
    prefill: Vec<crate::launch_plan::PrefillTurn>,
    ready: Vec<i64>,
    drained: bool,
    restage: Vec<i64>,
) -> crate::launch_plan::StepPlan {
    work_plan_lists(prefill, ready, Vec::new(), drained, restage)
}

/// A step plan carrying the prefill decision with every explicit list.
pub(crate) fn work_plan_lists(
    prefill: Vec<crate::launch_plan::PrefillTurn>,
    ready: Vec<i64>,
    waiting: Vec<i64>,
    drained: bool,
    restage: Vec<i64>,
) -> crate::launch_plan::StepPlan {
    crate::launch_plan::StepPlan {
        work: Some(crate::launch_plan::StepWork {
            prefill,
            ready,
            waiting,
            restage,
            stage_restore: Vec::new(),
            classes: std::collections::BTreeMap::new(),
            budget: crate::launch_plan::WorkBudget::default(),
            drained,
        }),
        ..crate::launch_plan::StepPlan::default()
    }
}

/// One fitted report at `[start, end)` with a graph name and sequence.
fn window_report(
    graph: &str,
    start: usize,
    end: usize,
    sequence: i64,
) -> crate::contract_stage::Report {
    crate::contract_stage::Report {
        graph: graph.to_string(),
        bytes: end.saturating_sub(start),
        skipped: Vec::new(),
        sample: false,
        pending_input: false,
        prompt_start: start,
        prompt_end: end,
        frame: 0,
        sequence,
        boundary: None,
    }
}

/// A session-cache serving for the join-restore tests: the resident ring,
/// the session switch and a boot identity the fixture entries carry.
pub(crate) fn join_restore_serving(page: usize) -> Serving {
    let mut serving = session_store_serving(page);
    serving.snapshot_row_lo = 1;
    serving.slot_lo = 1;
    serving.slot_hi = 8;
    serving.next_slot = 1;
    serving.max_batch = 1;
    serving
}

/// The chat body and the prompt ids the batch admission derives from it.
pub(crate) fn join_prompt(page: usize) -> (Vec<u8>, Vec<u32>) {
    let body = serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": "hello ".repeat(24)}],
        "max_tokens": 8,
        "stream": true
    }))
    .expect("request body");
    let probe = join_restore_serving(page);
    let request: serde_json::Value = serde_json::from_slice(&body).expect("request json");
    let input = chat_input(
        &probe,
        probe.tokenizer.as_ref(),
        &request,
        "/v1/chat/completions",
    )
    .expect("the join prompt admits");
    (body, std::sync::Arc::unwrap_or_clone(input.ids))
}

/// Store the resident entry a later join restores, and return its span.
///
/// The store runs on the legacy prefix path (the session store verifies an
/// answer round-trip this fixture has no request for) and the lookup runs
/// on the session index, exactly as the four-rank single-path fixture pins.
pub(crate) fn store_join_prefix(serving: &mut Serving, ids: &[u32]) -> usize {
    let page = serving.page_tokens.max(1);
    let span = ids.len().saturating_sub(1) / page * page;
    assert!(span > 0, "the fixture prompt needs a whole page");
    let session_cache = serving.session_cache;
    serving.session_cache = false;
    let stored = serving.prefix_store(
        ids,
        span,
        span,
        false,
        2,
        0,
        &[],
        None,
        span.div_ceil(page) + 1,
        // The fixture stores under the boot's own staged arm: a dense boot
        // stages `Dense`, a speculation-capable one `Speculative`
        // (`prefix_store`'s `dense_arm` gate follows the same rule).
        StateArm::staged(serving.mtp),
        &[],
        false,
    );
    serving.session_cache = session_cache;
    assert!(stored, "the fixture entry stores");
    span
}

/// Run one real continuous boundary that admits the one-lane join, and
/// return the lane together with its connected client socket (dropping the
/// peer sends a TCP FIN that `StreamMux` treats as client disconnect). A
/// scripted replay stages no ladder, so the admitted lane is live; the caller
/// attaches the rung the real staging would have produced and moves it to the
/// joining set.
pub(crate) fn join_boundary(
    serving: &mut Serving,
    admission: &crate::continuous::WorldAdmission,
    rank: usize,
    body: &[u8],
) -> (Live, std::net::TcpStream) {
    let (server, client) = pair();
    let mut held = std::collections::VecDeque::from([Job {
        stream: server.stream,
        request: Some((
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            body.to_vec(),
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
        admission,
        rank,
        wave: 2,
    };
    let mut step = 0u64;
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
            &mut step,
            &mut admitted_here,
            &mut oldest_admitted,
            &mut first_error,
        )
        .unwrap_or_else(|error| panic!("rank {rank} boundary: {error:#}"));
    assert!(first_error.is_none(), "rank {rank}: {first_error:#?}");
    assert_eq!(admitted_here, 1, "rank {rank} admits the join");
    assert!(
        joining.is_empty(),
        "rank {rank}: a scripted replay stages no ladder"
    );
    assert_eq!(lives.len(), 1, "rank {rank} holds the admitted lane");
    (lives.pop().expect("the admitted lane"), client)
}

/// Prepare one join's admission off the boundary and return the reserved
/// slot. The fixture is pooled and scripted: the CPU replay stages no
/// ladder, so the proposal carries the real admission, lease and slot.
pub(crate) fn pre_admit_join(serving: &mut Serving, body: &[u8]) -> i64 {
    let (server, _client) = pair();
    let mut held = std::collections::VecDeque::from([Job {
        stream: server.stream,
        request: Some((
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            body.to_vec(),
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
    let prep = crate::continuous::WorldAdmission::with_timeout(1, Duration::from_secs(5));
    prep.announce_initial(1, 1, &[false])
        .expect("the preparation world's initial wave");
    prep.enter_wave(0, 1).expect("the preparation rank enters");
    prep.set_live(0, 1);
    assert!(
        prep.announce_join(2, 1, &[false]),
        "the preparation world's join"
    );
    serving.pre_admit_next_join(&mut held, &mut lives, &mut joining, 0, &prep);
    assert!(held.is_empty(), "the prepared request left the held queue");
    assert!(lives.is_empty() && joining.is_empty());
    assert_eq!(serving.prepared_joins.len(), 1, "one proposal");
    serving.prepared_joins[0]
        .slot()
        .expect("a prepared lane reserves a slot")
}

/// The 168k-token body the join-handoff receipt prices (`#456` c21688).
pub(crate) fn large_join_prompt(tokens: usize) -> (Vec<u8>, Vec<u32>) {
    let body = serde_json::to_vec(&serde_json::json!({
        "messages": [{
            "role": "user",
            "content": "hello ".repeat(tokens / 6 + 1)
        }],
        "max_tokens": 8,
        "stream": true
    }))
    .expect("request body");
    let probe = join_restore_serving(16);
    let request: serde_json::Value = serde_json::from_slice(&body).expect("request json");
    let input = chat_input(
        &probe,
        probe.tokenizer.as_ref(),
        &request,
        "/v1/chat/completions",
    )
    .expect("the large join prompt admits");
    (body, std::sync::Arc::unwrap_or_clone(input.ids))
}

/// The plan a re-staged join runs, for the cross-rank comparison.
#[derive(Clone)]
pub(crate) struct PrefillOutcome {
    pub(crate) prefix: usize,
    pub(crate) plan: crate::launch_plan::StepPlan,
}
