//! The `completion` mtp tests; split out of `completion.rs` unchanged.
use super::*;

/// A package with no restore graph cannot serve a hit under `--mtp`, even
/// when a dense lane left an entry behind: both resume ladders would fail
/// at their first rung. The admission is a typed bypass, and a fresh
/// request still runs its ordinary ladder.
#[test]
fn an_mtp_boot_without_a_restore_graph_bypasses_a_hit() {
    let page = 16usize;
    let ids: Vec<u32> = (0..64).collect();
    let mut serving = session_store_serving(page);
    declare_restore_graph(&mut serving);
    assert!(serving.prefix_store(
        &ids,
        48,
        48,
        false,
        1,
        0,
        &[],
        None,
        ids.len() / page,
        crate::prefix_cache::StateArm::Dense,
        &[],
        false,
    ));
    serving.mtp = true;
    serving
        .contracts
        .model
        .graphs
        .retain(|graph| graph.kind != crate::contract_stage::kind::RESTORE);
    let admission = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &ids,
            12,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("a bypass still gets a fresh admission");
    assert_eq!(admission.resume.prefix_len, 0);
    assert_eq!(
        admission.view.map(|view| (view.decision, view.reason)),
        Some(("bypass", "no_restore_graph")),
        "the admission names the missing capability"
    );
}

/// The admission seam no longer bypasses an MTP request: a resident entry
/// whose span is a whole page and shorter than the prompt is admitted as a
/// hit, with the pin and the destination snapshot row the resume ladder
/// reads.
#[test]
fn an_mtp_lane_admits_a_resident_prefix() {
    let page = 16usize;
    let ids: Vec<u32> = (0..64).collect();
    let mut serving = session_store_serving(page);
    serving.mtp = true;
    declare_restore_graph(&mut serving);
    assert!(
        serving.prefix_store(
            &ids,
            48,
            48,
            false,
            1,
            0,
            &[],
            None,
            ids.len() / page,
            // An `--mtp` boot restores only a speculative-staged row, so
            // the resident control entry is the arm it will admit.
            StateArm::Speculative,
            &[],
            false,
        ),
        "the control entry stores"
    );
    let admission = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &ids,
            12,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("an MTP admission has a snapshot row");
    assert_eq!(
        admission.resume.prefix_len, 48,
        "the whole-page hit is admitted"
    );
    assert_eq!(
        admission.view.map(|view| view.decision),
        Some("hit"),
        "the decision view reports the hit the lane will run"
    );
    assert_eq!(
        serving.metrics.session_admission_hits, 1,
        "the session counter sees the hit"
    );
    assert!(
        serving
            .cached
            .iter()
            .any(|entry| entry.slot == admission.resume.prefix_slot && entry.in_use),
        "the source entry is pinned before the snapshot row is allocated"
    );
}

/// The store boundary the MTP prefill snapshots is the same one the
/// finalizer will advertise: the session boundary under `--session-cache`,
/// the whole-page prompt span under legacy `--prefix-cache`, and zero on a
/// hit or a package with no restore graph.
#[test]
fn an_mtp_store_boundary_follows_the_cache_mode() {
    let page = 16usize;
    let ids_len = 64usize;
    let mut serving = session_store_serving(page);
    serving.mtp = true;
    declare_restore_graph(&mut serving);
    assert_eq!(
        serving.mtp_store_boundary(ids_len, 48, 0, PrefixExact::Off),
        48,
        "the session ladder stores at the advertised session boundary"
    );
    assert_eq!(
        serving.mtp_store_boundary(ids_len, 32, 32, PrefixExact::Off),
        0,
        "a hit whose replay stops at the admitted prefix asks for no snapshot"
    );
    assert_eq!(
        serving.mtp_store_boundary(64, 64, 32, PrefixExact::Off),
        48,
        "a hit that leaves another whole page snapshots the grown boundary"
    );

    let mut legacy = session_store_serving_with(page, false);
    legacy.mtp = true;
    declare_restore_graph(&mut legacy);
    assert_eq!(
        legacy.mtp_store_boundary(ids_len, 48, 0, PrefixExact::Off),
        48,
        "legacy prefix-cache stores at the whole-page span"
    );
    assert_eq!(
        legacy.mtp_store_boundary(64, 64, 32, PrefixExact::Off),
        0,
        "the legacy arm has no extension, so a hit stores nothing"
    );
    legacy
        .contracts
        .model
        .graphs
        .retain(|graph| graph.kind != crate::contract_stage::kind::RESTORE);
    assert_eq!(
        legacy.mtp_store_boundary(ids_len, 48, 0, PrefixExact::Off),
        0,
        "a package with no restore graph stores nothing"
    );
}

/// The plan-owned restore sees an MTP ladder as already launched.
///
/// An MTP join has no `PrefillState`: its publisher ladder runs inside
/// `prepare_mtp_lane`, so `plan_report` must carry that launch count into
/// `PrefillReport.launched`. A world prefix disagreement then takes the
/// typed failure, never the slice-2 re-stage of a ladder whose suffix
/// prefill has already run.
#[test]
fn an_mtp_join_reports_its_launched_ladder_to_the_plan() {
    const SLOT: i64 = 1;
    const SPAN: usize = 3_072;
    let mut serving = join_restore_serving(64);
    serving.generation = 7;
    let mut decoding = test_live(pair().0);
    decoding.slot = 0;
    decoding.streaming = false;
    let mut joining = test_live(pair().0);
    joining.slot = SLOT;
    joining.streaming = false;
    joining.ids = vec![7; 4_096].into();
    joining.resume.prefix_len = SPAN;
    joining.mtp = Some(mtp_test_sidecar());
    joining.mtp_launches = 3;
    let report = serving.plan_report(
        &[decoding],
        &[joining],
        1,
        false,
        &std::collections::BTreeSet::new(),
    );
    let view = report
        .prefill
        .get(&SLOT)
        .expect("the joining lane's report");
    assert_eq!(view.prefix_len, SPAN);
    assert!(
        view.next.is_none(),
        "the publisher ladder has no staged rung"
    );
    assert_eq!(view.launched, 3, "the ladder's launches reach the plan");

    // One rank restored a different span. The world cannot demote a ladder
    // that already launched.
    let mut differing = report.clone();
    differing.prefill.get_mut(&SLOT).unwrap().prefix_len = 0;
    let plan =
        crate::launch_plan::plan_step(&[report, differing.clone(), differing.clone(), differing]);
    assert!(
        matches!(
            plan.failure,
            Some(crate::launch_plan::StepFailure::Prefill(
                crate::launch_plan::PrefillFailure::Prefix { slot: SLOT }
            ))
        ),
        "an MTP join's prefix disagreement fails the step: {:?}",
        plan.failure
    );
}

/// A staged MTP publisher ladder for the four-rank join tests.
///
/// The real `stage_mtp_lane` builds this frame from the package; the
/// planner and commit seams only need the reports, positions and state
/// block, so this fixture is the same shape without a device.
pub(crate) fn mtp_staged_ladder(
    prompt_len: usize,
    prefix_len: usize,
    slot: i64,
    state_slot: i64,
    start: usize,
    end: usize,
) -> MtpPrefillState {
    let report = |graph: &str, sample: bool, start: usize, end: usize, sequence: i64| {
        crate::contract_stage::Report {
            graph: graph.to_string(),
            bytes: 0,
            skipped: Vec::new(),
            sample,
            pending_input: false,
            prompt_start: start,
            prompt_end: end,
            frame: 0,
            sequence,
            boundary: None,
        }
    };
    MtpPrefillState {
        frame: ember_core::Frame {
            writes: Vec::new(),
            host: Vec::new(),
            launch_streams: vec![None, None, None],
            launches: 0,
            unresolved: Vec::new(),
        },
        local_launches: Default::default(),
        reports: vec![
            report("prefill128", true, start, end, 1),
            report("snapshot1", false, start, end, 2),
        ],
        next: 0,
        last_prefill: 0,
        resume: crate::contract_stage::Resume {
            prefix_len,
            prefix_slot: 3,
            snapshot_slot: 4,
            generation: 9,
            page_base: 0,
        },
        slot,
        state_slot,
        execution_rows: 8,
        prompt_len,
        budget: 8,
        eos: EosPolicy::default(),
        host_stop: false,
        cache_boundary: prefix_len,
        admission: None,
        first_token: -1,
        engram_rows: vec![64, 0],
        prearmed: None,
        whole_ladder: true,
        cohort: 1,
        hit_refused: false,
        refusal: None,
        media: false,
        published: None,
        page_table_window_len: 0,
        virtual_transfers: Default::default(),
    }
}

#[test]
fn mtp_prefill_upload_borrows_only_the_staged_page_window() {
    let mut state = mtp_staged_ladder(128, 0, 2, 3, 0, 128);
    let mut pages = vec![29, 3];
    state.page_table_window_len = pages.len();
    pages.push(31);
    // A packed/upcast turn can move the cursor without consuming the row.
    state.next = 1;
    let (slot, window) = state.pending_page_table(&pages).unwrap().unwrap();
    assert_eq!(slot, 2);
    assert_eq!(window.as_ptr(), pages.as_ptr());
    let mut row = [0; 16];
    crate::session::fill_page_table_row_bytes(window, 4, &mut row);
    let expected = [29, 3, -1, -1].map(i32::to_le_bytes);
    assert_eq!(row.as_slice(), expected.as_flattened());
    assert!(state.pending_page_table(&pages[..1]).is_err());
    state.page_table_window_len = 0;
    assert_eq!(state.pending_page_table(&pages).unwrap(), None);
}

/// A staged MTP publisher ladder cut into `rungs` suffix prefills with no
/// closing snapshot. The real `stage_mtp_lane` emits one report per
/// `--admission-prefill-chunk`; this is the same report shape without a
/// package, so a test can drive one plan boundary per rung.
pub(crate) fn mtp_chunked_ladder(
    prompt_len: usize,
    prefix_len: usize,
    slot: i64,
    state_slot: i64,
    start: usize,
    end: usize,
    rungs: usize,
) -> MtpPrefillState {
    let report = |graph: &str, sample: bool, start: usize, end: usize, sequence: i64| {
        crate::contract_stage::Report {
            graph: graph.to_string(),
            bytes: 0,
            skipped: Vec::new(),
            sample,
            pending_input: false,
            prompt_start: start,
            prompt_end: end,
            frame: 0,
            sequence,
            boundary: None,
        }
    };
    let rungs = rungs.max(1);
    let chunk = (end - start).div_ceil(rungs).max(1);
    let mut reports = Vec::new();
    let mut at = start;
    for index in 0..rungs {
        let next = if index + 1 == rungs {
            end
        } else {
            (at + chunk).min(end)
        };
        if next <= at {
            break;
        }
        reports.push(report("prefill64", true, at, next, index as i64 + 1));
        at = next;
    }
    assert_eq!(at, end, "the chunk fixture covers the whole suffix");
    assert!(!reports.is_empty(), "the chunk fixture needs a rung");
    let rungs = reports.len();
    MtpPrefillState {
        frame: ember_core::Frame {
            writes: Vec::new(),
            host: Vec::new(),
            launch_streams: vec![None, None, None],
            launches: 0,
            unresolved: Vec::new(),
        },
        local_launches: Default::default(),
        reports,
        next: 0,
        last_prefill: rungs - 1,
        resume: crate::contract_stage::Resume {
            prefix_len,
            prefix_slot: 3,
            snapshot_slot: 4,
            generation: 9,
            page_base: 0,
        },
        slot,
        state_slot,
        execution_rows: 8,
        prompt_len,
        budget: 8,
        eos: EosPolicy::default(),
        host_stop: false,
        cache_boundary: prefix_len,
        admission: None,
        first_token: -1,
        engram_rows: vec![0; rungs],
        prearmed: None,
        whole_ladder: true,
        cohort: 1,
        hit_refused: false,
        refusal: None,
        media: false,
        published: None,
        page_table_window_len: 0,
        virtual_transfers: Default::default(),
    }
}

pub(crate) fn mtp_report(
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
