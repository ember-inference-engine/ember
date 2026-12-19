//! The speculative wave reads the completion frame its launch staged.
//!
//! The #1014 card (`--exact-resume`, TP4, `bc8415c4`) stopped a whole world at
//! `packed-speculative…` with `RoundFault::Width { record: 1, graph: 8 }` on
//! rank 3 alone: the wave had read the frame the round did **not** write. That
//! frame still held the request's prompt-end snapshot — a width-1 state row
//! with the request's own generation and a sequence above the admission
//! record's — so the row witness accepted it as a later publication.
//!
//! Two seams are covered here, both deterministically:
//!
//! * the ladder's rows: the lane's `last_sequence` fence is the ladder's last
//!   rung, not its admission record, so a state row can never look like a
//!   round (the real `stage_mtp_lane`/`finish_mtp_lane` path);
//! * the wave readback: the frame is a property of the launch (`Report::frame`),
//!   never of the table copy, and a copy whose bound rows are not this launch's
//!   later publications is copied again (`read_spec_wave`).
use super::*;

const PAGE: usize = 128;
const PROMPT: usize = 256;
/// The hit's admitted prefix: the cold turn stored the session page at 128.
const PREFIX: usize = 128;
const GENERATION: i64 = 9;
const SLOT: i64 = 0;
const FIRST: u32 = 900;

/// A continuation-hit boot that may checkpoint the prompt end, with the MTP
/// graphs the publisher ladder names.
fn exact_end_store_serving() -> Serving {
    let mut serving = continuation_hit_serving(PAGE, 8);
    serving.exact_resume = true;
    declare_restore_graph(&mut serving);
    for (name, kind) in [
        ("resume1", crate::contract_stage::kind::RESUME),
        ("snapshot1", crate::contract_stage::kind::SNAPSHOT),
        ("speculative1x1", crate::contract_stage::kind::SPECULATIVE),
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
    // The replay package declares no vocabulary; the admission token is a
    // replay tokenizer id, so give the lane a bound it fits.
    serving.contracts.model.vocabulary = 1_024;
    // The completion table is double-buffered, as the official package's is:
    // `completion_frame` is `sequence % 2`, so a state rung and the round that
    // follows it land in different frames whenever the sequences alternate.
    serving
        .plan_override
        .as_mut()
        .expect("replay plan")
        .buffers
        .push(ember_core::plan::BufferBinding {
            name: "completion_records".to_string(),
            capacity: 2 * 16 * 24 * 8,
            dtype: "int64".to_string(),
            shape: vec![2, 16, 24],
            device: None,
            offset: None,
            arena_selector: None,
        });
    serving
}

/// The hit that stores the prompt's exact end: it admits 128 cached tokens,
/// prefills 128..256 and snapshots 256. This is the request that failed.
fn stage_exact_end_store(serving: &mut Serving) -> crate::serve::MtpPrefillState {
    let ids: Vec<u32> = (0..PROMPT as u32).collect();
    let resume = crate::contract_stage::Resume {
        prefix_len: PREFIX,
        prefix_slot: 3,
        snapshot_slot: 4,
        generation: GENERATION,
        page_base: 0,
    };
    // The package's cache page is 16 tokens (the serving page is 128): the
    // request's lease holds every prompt page.
    let window: Vec<i32> = (0..16).collect();
    let session_boundary = synthetic_span(PROMPT, PAGE);
    assert_eq!(session_boundary, PREFIX, "the session page below the end");
    let store_boundary = serving.mtp_store_boundary(
        PROMPT,
        session_boundary,
        PREFIX,
        serving.prefix_exact(false),
    );
    assert_eq!(
        store_boundary, PROMPT,
        "the hit leaves no new session page, so the exact end is the checkpoint"
    );
    crate::contract_stage::with_prefill_chunk_cap(Some(PAGE), || {
        serving
            .stage_mtp_lane(
                &ids,
                8,
                resume,
                &window,
                SLOT,
                1,
                1,
                &ember_core::stage::Sampling::default(),
                EosPolicy::default(),
                false,
                store_boundary,
                0,
            )
            .expect("the exact-end store ladder stages")
    })
}

/// The admission record the sampling prefill publishes: the request's first
/// token at consumed 256, generated 1.
fn admission_record(sequence: i64) -> ember_core::mtp::Record {
    ember_core::mtp::Record {
        generation: GENERATION,
        sequence,
        consumed: PROMPT as i64,
        generated: 1,
        sampled: i64::from(FIRST),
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
            &[i64::from(FIRST)],
        ),
    }
}

/// Install the lane the way the join does: the admission record of the last
/// prefill, with the staged ladder's launches.
fn install_exact_end_lane(
    serving: &Serving,
    state: &mut crate::serve::MtpPrefillState,
) -> crate::mtp_serve::ServingLane {
    let admission = state
        .reports
        .get(state.last_prefill)
        .expect("the admission rung");
    state.first_token = i64::from(FIRST);
    state.admission = Some(admission_record(admission.sequence));
    serving
        .finish_mtp_lane(state)
        .expect("the ladder's admission publishes the lane")
        .lane
}

/// The lazy row a state transfer writes into the ABI-4 table: a structurally
/// valid record with no sampled token, verification width one.
fn state_row(sequence: i64, consumed: i64, generated: i64) -> ember_core::mtp::Record {
    ember_core::mtp::Record {
        generation: GENERATION,
        sequence,
        consumed,
        generated,
        sampled: -1,
        status: 2,
        error: 0,
        emitted: 0,
        offered: 0,
        accepted: 0,
        copy_mask: 0,
        draft_cursor: -1,
        width: 1,
        tokens: vec![-1i64; ember_core::mtp::ABI4_RECORD_TOKENS],
    }
}

/// The measured table the official package declares: two frames, sixteen
/// physical slots, the ABI-4 24-word row.
fn table_layout() -> ember_core::completion::RecordLayout {
    ember_core::completion::RecordLayout::from_shape(&[2, 16, 24]).expect("the measured table")
}

/// The exact-end store's trailing snapshot is a state row, not a round
/// publication. The wave's row witness (`round_row_follows`) must reject it at
/// any frame, or a copy that reads the other frame commits its width-1 row and
/// `commit_round` refuses the width (`RoundFault::Width { record: 1, graph: 8 }`,
/// the card).
#[test]
fn the_exact_end_snapshot_is_not_a_later_round_publication() {
    let mut serving = exact_end_store_serving();
    let mut state = stage_exact_end_store(&mut serving);
    let names: Vec<String> = state
        .reports
        .iter()
        .map(|report| report.graph.clone())
        .collect();
    assert_eq!(
        names.first().map(String::as_str),
        Some("restore1"),
        "a hit starts from the restore rung"
    );
    assert!(
        names
            .last()
            .is_some_and(|name| name.starts_with("snapshot")),
        "a hit that stores its exact end keeps the prompt-end snapshot: {names:?}"
    );
    assert!(
        state.last_prefill + 1 < state.reports.len(),
        "the snapshot rung runs after the admission prefill"
    );
    assert_eq!(
        state
            .reports
            .iter()
            .map(|report| report.sequence)
            .collect::<Vec<_>>(),
        (1..=state.reports.len() as i64).collect::<Vec<_>>(),
        "the ladder numbers its rungs from one, in launch order"
    );
    let snapshot = state.reports.last().expect("the snapshot rung");
    let (snapshot_frame, snapshot_sequence) = (snapshot.frame, snapshot.sequence);
    assert!(
        snapshot_sequence > state.reports[state.last_prefill].sequence,
        "the snapshot's sequence is above the admission record's"
    );
    let lane = install_exact_end_lane(&serving, &mut state);
    // The lane's last device publication is the snapshot rung, not the
    // admission prefill. Seeded from the admission record the snapshot row
    // reads as a *later* publication and its width-1 record is committed as the
    // next round's.
    assert_eq!(
        lane.lane.last_sequence,
        Some(snapshot_sequence),
        "the ladder's last rung fences the lane"
    );
    let layout = table_layout();
    let table = mtp_seam_record_table(
        layout,
        &[(
            snapshot_frame,
            SLOT as usize,
            state_row(snapshot_sequence, PROMPT as i64, 1),
        )],
    );
    assert!(
        !crate::session::round_row_follows(
            &table,
            &layout,
            snapshot_frame,
            SLOT as usize,
            GENERATION,
            lane.lane.last_sequence,
        ),
        "the prompt-end snapshot row is stale for the lane's first round"
    );
    // A round's sequence is the shared counter or the lane's fence plus one, so
    // it is past every rung the prefill ladder launched — including the
    // snapshot, which therefore cannot land in the round's own frame by parity.
    let first_round =
        crate::serve::spec_wave_sequence(serving.submission, std::slice::from_ref(&lane));
    assert!(
        first_round > snapshot_sequence,
        "the first speculative round {first_round} must not replay the \
         snapshot's sequence {snapshot_sequence}"
    );
}

/// With the flag off the fence change is inert: the same hit stores no exact
/// end, its ladder ends on the admission prefill, and the lane's fence is the
/// admission record's sequence, the number main seeds it with.
#[test]
fn without_exact_resume_the_fence_is_the_admission_record() {
    let mut serving = exact_end_store_serving();
    serving.exact_resume = false;
    let ids: Vec<u32> = (0..PROMPT as u32).collect();
    let resume = crate::contract_stage::Resume {
        prefix_len: PREFIX,
        prefix_slot: 3,
        snapshot_slot: 4,
        generation: GENERATION,
        page_base: 0,
    };
    let window: Vec<i32> = (0..16).collect();
    let store_boundary = serving.mtp_store_boundary(
        PROMPT,
        synthetic_span(PROMPT, PAGE),
        PREFIX,
        serving.prefix_exact(false),
    );
    assert!(
        store_boundary < PROMPT,
        "the off arm never checkpoints the prompt end: {store_boundary}"
    );
    let mut state = crate::contract_stage::with_prefill_chunk_cap(Some(PAGE), || {
        serving
            .stage_mtp_lane(
                &ids,
                8,
                resume,
                &window,
                SLOT,
                1,
                1,
                &ember_core::stage::Sampling::default(),
                EosPolicy::default(),
                false,
                store_boundary,
                0,
            )
            .expect("the off-arm hit ladder stages")
    });
    assert_eq!(
        state.last_prefill + 1,
        state.reports.len(),
        "the off-arm ladder ends on the admission prefill: {:?}",
        state
            .reports
            .iter()
            .map(|report| report.graph.as_str())
            .collect::<Vec<_>>()
    );
    let admission = state.reports[state.last_prefill].sequence;
    let lane = install_exact_end_lane(&serving, &mut state);
    assert_eq!(
        lane.lane.last_sequence,
        Some(admission),
        "the fence is the admission record's sequence, as on main"
    );
}

#[test]
fn masked_wave_copies_and_commits_only_the_submitted_physical_span() {
    let (a, mut dev_a) = mtp_seam_lane(7, 53, 900, 4, 512);
    let (b, mut dev_b) = mtp_seam_lane(8, 53, 901, 7, 512);
    let catalog = mtp_seam_catalog();
    let mut plan = catalog
        .plan(&[a.clone(), b.clone()], catalog.max_width())
        .unwrap();
    let slots = [15, 8, 0, 6];
    let mut lanes = [a.clone(), a, b.clone(), b];
    plan.lengths = vec![None, plan.lengths[0], None, plan.lengths[1]];
    plan.submitted = vec![1, 3];

    let layout = table_layout();
    let frame = 1;
    let (commits, _) =
        crate::mtp_batch::run_wave_with_plan(&mut lanes, &slots, &plan, |plan, lanes| {
            let record = |dev: &mut ember_core::mtp::DeviceLane, lane: usize, token| {
                let drafts = vec![40; plan.lengths[lane].unwrap() - 1];
                dev.round(&plan.named.graph, &lanes[lane].limits, &drafts, 0, token)
            };
            let device = mtp_seam_record_table(
                layout,
                &[
                    (frame, 8, record(&mut dev_a, 1, 30)),
                    (frame, 6, record(&mut dev_b, 3, 31)),
                ],
            );
            let span = crate::session::CompletionRows::submitted(&plan.submitted, &slots)
                .range(layout, frame)
                .unwrap();
            assert_eq!(
                span,
                layout.row_offset(frame, 6).unwrap()..layout.row_offset(frame, 9).unwrap()
            );
            let mut copies = 0;
            let read = crate::serve::mtp::read_spec_wave(frame, plan, lanes, &slots, || {
                copies += 1;
                let mut table = vec![0xff; layout.table_bytes()];
                table[span.clone()].copy_from_slice(&device[span.clone()]);
                let idle = crate::session::PENDING_UNLANDED;
                Ok((layout, frame, table, vec![idle, 30, idle, 31]))
            })
            .unwrap();
            assert_eq!(copies, 1);
            Ok(read)
        })
        .unwrap();
    use crate::mtp_batch::LaneCommit::{Committed, Idle};
    let [Idle, Committed(a), Idle, Committed(b)] = commits.as_slice() else {
        panic!("unexpected lane commits: {commits:?}");
    };
    assert_eq!(a.publish.published, vec![30]);
    assert_eq!(b.publish.published, vec![31]);
}

/// The wave reads the frame its launch staged, whatever frame the copy claims.
///
/// `report.frame` is `completion_frame(plan, seq)`, which `plan_graph` stages as
/// `frame_index` with the launch. The device's `frame_index` word is mutable,
/// and its 4-byte pageable read is unwitnessed: a relaxed-ordering host can
/// return the previous copy's value — the other frame — and binding it reads a
/// row the round did not write.
#[test]
fn a_wave_reads_the_frame_its_launch_staged() {
    let mut serving = exact_end_store_serving();
    let mut state = stage_exact_end_store(&mut serving);
    let lane = install_exact_end_lane(&serving, &mut state);
    let snapshot = state.reports.last().expect("the snapshot rung");
    let catalog = mtp_seam_catalog();
    let plan = catalog
        .plan(std::slice::from_ref(&lane), catalog.max_width())
        .expect("the lane plans a packed round");
    let graph_width = plan.named.graph.width;
    assert!(graph_width > 1, "{}", plan.named.name);
    let slots = [SLOT as usize];
    let layout = table_layout();
    // The round's own frame, and the frame the torn copy claims: the snapshot's
    // (the other parity, because the round's sequence is the ladder's last plus
    // one).
    // The ladder's last rung plus one: the sequence a round's launch takes, and
    // the other parity from the state rung it must not replay.
    let sequence = snapshot.sequence + 1;
    let staged = usize::try_from(sequence.rem_euclid(2)).expect("a frame index");
    assert_ne!(
        staged, snapshot.frame,
        "the round writes the frame the snapshot did not"
    );
    let (_, mut device) = mtp_seam_lane(GENERATION, PROMPT, FIRST, 8, 512);
    let mut round = device.round(&plan.named.graph, &lane.limits, &[], 0, 20);
    round.sequence = sequence;
    round.width = graph_width;
    let table = mtp_seam_record_table(
        layout,
        &[
            (staged, slots[0], round),
            (
                snapshot.frame,
                slots[0],
                state_row(snapshot.sequence, PROMPT as i64, 1),
            ),
        ],
    );
    let copies = std::cell::Cell::new(0usize);
    let copy = || {
        copies.set(copies.get() + 1);
        // The live word's frame: the previous copy's parity.
        Ok((layout, snapshot.frame, table.clone(), vec![20i64]))
    };
    let (read_layout, frame, read_table, pending) =
        crate::serve::mtp::read_spec_wave(staged, &plan, std::slice::from_ref(&lane), &slots, copy)
            .expect("the wave reads one frame");
    let mut lanes = [lane.clone()];
    let (commits, _) =
        crate::mtp_batch::run_wave_with_plan(&mut lanes, &slots, &plan, move |_, _| {
            Ok((read_layout, frame, read_table, pending))
        })
        .expect("the wave commits its staged frame");
    match &commits[0] {
        crate::mtp_batch::LaneCommit::Committed(outcome) => {
            assert_eq!(
                outcome.publish.published,
                vec![20],
                "the round's own row publishes"
            );
        }
        other => panic!("the round did not commit: {other:?}"),
    }
    // The copy claimed the other frame; the launch's frame is the one bound.
    assert_eq!(frame, staged, "the launch's frame, not the copy's claim");
    assert_eq!(copies.get(), 1, "the staged frame's row is this round's");
    assert_eq!(lanes[0].lane.last_sequence, Some(sequence));
}

/// A frame whose row is a state transfer is copied again, not committed.
///
/// This is the card's stale read with the frame fixed: whichever frame a copy
/// returns, a submitted lane whose row is not this launch's later publication is
/// stale. The snapshot row's sequence is the lane's fence, so the recopy cannot
/// turn it into a width fault — the typed refusal names the sequence.
#[test]
fn a_state_row_in_the_round_frame_is_copied_again() {
    let mut serving = exact_end_store_serving();
    let mut state = stage_exact_end_store(&mut serving);
    let lane = install_exact_end_lane(&serving, &mut state);
    let snapshot = state.reports.last().expect("the snapshot rung");
    let catalog = mtp_seam_catalog();
    let plan = catalog
        .plan(std::slice::from_ref(&lane), catalog.max_width())
        .expect("the lane plans a packed round");
    assert!(plan.named.graph.width > 1, "{}", plan.named.name);
    let slots = [SLOT as usize];
    let layout = table_layout();
    // The staged frame holds only the snapshot row: the round's own write is
    // missing (a kernel that ignored the selector, or a lost row).
    let staged = usize::try_from((snapshot.sequence + 1).rem_euclid(2)).expect("a frame index");
    let table = mtp_seam_record_table(
        layout,
        &[(
            staged,
            slots[0],
            state_row(snapshot.sequence, PROMPT as i64, 1),
        )],
    );
    let copies = std::cell::Cell::new(0usize);
    let copy = || {
        copies.set(copies.get() + 1);
        Ok((layout, staged, table.clone(), vec![20i64]))
    };
    let (read_layout, frame, read_table, pending) =
        crate::serve::mtp::read_spec_wave(staged, &plan, std::slice::from_ref(&lane), &slots, copy)
            .expect("the wave reads one frame");
    assert_eq!(
        copies.get(),
        1 + crate::session::RECOPY_LIMIT as usize,
        "every copy is stale, so the reader takes its bounded recopies"
    );
    let mut lanes = [lane.clone()];
    let (commits, _) =
        crate::mtp_batch::run_wave_with_plan(&mut lanes, &slots, &plan, move |_, _| {
            Ok((read_layout, frame, read_table, pending))
        })
        .expect("the wave commits its staged frame");
    match &commits[0] {
        crate::mtp_batch::LaneCommit::Refused(refusal) => {
            assert_eq!(
                refusal.round_fault(),
                Some(&ember_core::mtp::RoundFault::Sequence {
                    record: snapshot.sequence,
                    last: snapshot.sequence
                }),
                "the snapshot row is stale by sequence, never the round's width"
            );
        }
        other => panic!("a state row was committed as the round: {other:?}"),
    }
    assert_eq!(
        lanes[0].lane.text,
        vec![FIRST],
        "the lane keeps only its admission token"
    );
}
