//! Submission order and token feedback for EOS-gated dense lookahead.
use super::*;
use std::sync::Arc;

/// The drain snapshots the pending page before it enqueues the successor: the
/// injected successor failure returns first, so the current launch's
/// completion event is never waited. A gated lane without the snapshot keeps
/// the wait-first order and would count one wait.
#[test]
fn c32_gated_successor_queues_before_host_wait() {
    let mut clients = Vec::new();
    let mut live = Vec::new();
    for slot in 0..32 {
        let (conn, client) = pair();
        clients.push(client);
        let mut lane = test_live(conn);
        lane.slot = slot;
        lane.eos = EosPolicy::new(true, 0);
        lane.pending = 5;
        lane.budget = 2048;
        live.push(lane);
    }
    let mut serving = replay_serving(false, &[], false);
    let inflight_waits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let snapshot_waits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    // A CPU probe stands in for the device scratch: the production drain still
    // runs, and the counters show which command it reached first.
    serving.pending_snapshot_probe = Some((
        DenseEvent::probe_counting(
            Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            snapshot_waits.clone(),
        ),
        vec![11; live.len()],
    ));
    let mut inflight = armed_successor(0);
    inflight.slots = live.iter().map(|lane| lane.slot).collect();
    inflight.generations = live.iter().map(|lane| lane.resume.generation).collect();
    inflight.prefix_tags.resize(live.len(), 0);
    inflight.lease_tags.resize(live.len(), 0);
    inflight.event = Some(DenseEvent::probe_counting(
        Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        inflight_waits.clone(),
    ));
    serving.dense_inflight = Some(inflight);
    FAIL_DENSE_PREFETCH.with(|flag| flag.set(true));
    let error = serving
        .drain_dense_inflight(&mut live, 0, false)
        .err()
        .expect("the injected successor failure returns");
    FAIL_DENSE_PREFETCH.with(|flag| flag.set(false));
    assert!(
        error
            .to_string()
            .contains("injected dense prefetch failure"),
        "{error:#}"
    );
    assert_eq!(
        inflight_waits.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "the successor was invoked before the current launch's wait"
    );
    assert_eq!(
        snapshot_waits.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "the snapshot is not read when no row needs it"
    );
    assert!(
        serving.fence_dense_all_inflight(),
        "the abort fence must still own N"
    );
}

/// A status-2 row with no published token takes its terminal id from the
/// snapshot. Two gated lanes with different EOS rules recover their own words,
/// and the committed IDs are the inputs selected by the successor frame.
#[test]
fn a_status_two_multi_eos_row_reads_only_its_missing_terminal() {
    let (conn0, _c0) = pair();
    let (conn1, _c1) = pair();
    let mut first = test_live(conn0);
    first.slot = 3;
    first.eos = EosPolicy::new(true, 0);
    first.pending = 5;
    first.generated = 0;
    first.steps = 0;
    first.budget = 8;
    let mut second = test_live(conn1);
    second.slot = 1;
    second.eos = EosPolicy::new(false, 4);
    second.pending = 6;
    second.generated = 0;
    second.steps = 0;
    second.budget = 8;
    let lanes = vec![first, second];
    let mut serving = replay_serving(false, &[], false);
    serving.eos = vec![11, 22];
    let rows = vec![Some((Vec::new(), 2i64)), Some((Vec::new(), 2i64))];
    let slots = [lanes[0].slot, lanes[1].slot];
    let device_pending = [-1, 22, -1, 11];
    assert!(
        Serving::dense_rows_need_terminal(&rows, &lanes),
        "both status-2 rows lack their terminal id"
    );
    // A row that published its terminal needs no pending page.
    let published = vec![Some((vec![7u32], 2i64))];
    assert!(!Serving::dense_rows_need_terminal(&published, &lanes[..1]));
    let (sampled, terminal) =
        Serving::dense_sampled_rows(&rows, &slots, &device_pending, &lanes, &serving.eos);
    assert_eq!(
        sampled,
        vec![11, 22],
        "each row recovers its own snapshot word"
    );
    assert_eq!(terminal, vec![true, true]);
    let (pkg, plan) = crate::contract_spec::measured_gb202();
    let stage = |live: &[Live], extra| {
        let inputs: Vec<_> = live
            .iter()
            .map(|l| l.dense_input_row(l.steps, extra))
            .collect();
        let (frame, report) = crate::contract_stage::decode_batch(
            &pkg,
            &plan,
            "decode2",
            &inputs,
            &inputs[0].sampling,
            8,
            &[11, 22],
            2,
            crate::contract_stage::DecodeStaging::PhysicalSlot,
            false,
        )
        .unwrap();
        assert!(report.pending_input);
        assert!(frame
            .writes
            .iter()
            .all(|w| w.buffer != "request_pending_token"));
        frame
    };
    let early = stage(&lanes, 1);
    let consume = |frame: &ember_core::Frame, page: &[i64]| {
        frame
            .writes
            .iter()
            .filter(|w| w.buffer == "row_slot_ids")
            .flat_map(|w| w.data.as_deref().unwrap().as_chunks::<4>().0)
            .map(|bytes| page[i32::from_le_bytes(*bytes) as usize])
            .collect::<Vec<_>>()
    };
    let consumed = consume(&early, &device_pending);
    let mut live = lanes;
    serving
        .commit_dense_publications(&mut live, &sampled, &terminal, None, &[true, true])
        .expect("both gated rows commit");
    assert_eq!(live[0].pending, 11);
    assert_eq!(live[1].pending, 22);
    assert_eq!(live[0].generated, 1);
    assert_eq!(live[1].generated, 1);
    assert!(
        !live[0].done && !live[1].done,
        "both terminals are suppressed"
    );
    assert!(live[0].out.is_empty() && live[1].out.is_empty());
    assert_eq!(consumed, live.iter().map(|l| l.pending).collect::<Vec<_>>());
    assert_eq!(
        early.writes,
        stage(&live, 0).writes,
        "serial and early inputs differ"
    );
    let ordinary = [-1, 68, -1, 67];
    let early = stage(&live, 1);
    let rows = [Some((vec![67], 0)), Some((vec![68], 0))];
    assert!(!Serving::dense_rows_need_terminal(&rows, &live));
    let (sampled, terminal) = Serving::dense_sampled_rows(&rows, &slots, &[], &live, &serving.eos);
    serving
        .commit_dense_publications(&mut live, &sampled, &terminal, None, &[true, true])
        .unwrap();
    assert_eq!(
        consume(&early, &ordinary),
        live.iter().map(|l| l.pending).collect::<Vec<_>>()
    );
    assert_eq!(early.writes, stage(&live, 0).writes);
}

/// The pending-page snapshot wait is a decode-path driver wait: an injected
/// stall fires the watchdog's `[  STALL ] Stream.` dump for this site, and the
/// waiter returns the typed error. The process survives because the capture
/// seam leaves the fault stop disarmed; the child-process test covers the real
/// fault and exit 130.
#[test]
fn a_pending_snapshot_wait_reports_through_the_decode_watchdog() {
    use crate::serve::stall::test_inject;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    if !super::run_isolated_test() {
        return;
    }
    let mut serving = replay_serving(false, &[], false);
    let waits = Arc::new(AtomicUsize::new(0));
    serving.pending_snapshot_probe = Some((
        DenseEvent::probe_counting(Arc::new(AtomicUsize::new(0)), Arc::clone(&waits)),
        vec![11, 22],
    ));
    test_inject::clear();
    test_inject::capture();
    test_inject::stall_at("pending snapshot probe", 1, Duration::from_millis(40));
    let error = serving
        .read_pending_snapshot()
        .expect_err("the injected stall ends the wait");
    let reports = test_inject::reports();
    test_inject::uncapture();
    test_inject::clear();

    assert!(
        error.to_string().contains("injected event stall"),
        "{error}"
    );
    assert_eq!(
        waits.load(Ordering::SeqCst),
        0,
        "the driver's event wait was replaced by the parked injection"
    );
    assert_eq!(reports.len(), 1, "one dump for the injected wait");
    let line = &reports[0];
    assert!(
        line.contains("rank 0 pending snapshot probe"),
        "the dump names the site: {line}"
    );
    // The watchdog can observe the wait after the deadline, not just at it.
    let parked_ms = line
        .split_once("within 40 ms (parked ")
        .and_then(|(_, rest)| rest.split_once(" ms)"))
        .and_then(|(ms, _)| ms.parse::<u64>().ok());
    assert!(
        parked_ms.is_some_and(|ms| ms >= 40),
        "the dump must report at least the configured wait: {line}"
    );
    assert!(
        line.contains("lanes 0 widths []"),
        "the snapshot wait has no round lanes: {line}"
    );
    assert!(
        !line.contains("record frame"),
        "the snapshot wait stages no completion row: {line}"
    );
}

#[test]
fn parallel_dense_grammar_commit_matches_serial_and_preserves_error_precedence() {
    const TOK_JSON: &str = r#"{
        "decoder": {"type": "ByteLevel"},
        "model": {"vocab": {
            "{": 0, "}": 1, "\"": 2, ":": 3, ",": 4,
            "a": 5, "b": 6, "1": 7, "2": 8, "x": 9
        }},
        "added_tokens": [{"id": 10, "content": "<|end|>", "special": true}]
    }"#;
    let tok = Arc::new(ember_core::Tokenizer::from_json(TOK_JSON.as_bytes()).unwrap());
    let engine =
        ember_core::grammar::GrammarEngine::from_tokenizer_json(TOK_JSON.as_bytes(), 10, 1)
            .expect("fixture grammar engine");
    let schema_a = serde_json::json!({
        "type": "object",
        "properties": {"a": {"enum": ["b"]}},
        "required": ["a"],
        "additionalProperties": false
    });
    let schema_b = serde_json::json!({
        "type": "object",
        "properties": {"b": {"enum": ["a"]}},
        "required": ["b"],
        "additionalProperties": false
    });
    // `{"a":"b"}` -> [0, 2, 5, 2, 3, 2, 6, 2, 1]
    let seq_a: [i64; 9] = [0, 2, 5, 2, 3, 2, 6, 2, 1];
    // `{"b":"a"}` -> [0, 2, 6, 2, 3, 2, 5, 2, 1]
    let seq_b: [i64; 9] = [0, 2, 6, 2, 3, 2, 5, 2, 1];

    let make_lane = |slot: i64, schema: Option<serde_json::Value>, budget: u32| {
        let (conn, client) = pair();
        let mut lane = test_live(conn);
        lane.slot = slot;
        lane.budget = budget;
        lane.streaming = false;
        lane.grammar =
            schema.map(|s| crate::grammar_serve::GrammarLane::new(&engine, s).expect("lane"));
        (lane, client)
    };

    // 1. Mixed 6-lane wave (4 grammar lanes + 1 plain lane + 1 uncommitted lane)
    //    compared against single-lane serial commits step by step.
    let mut par_serving = replay_serving(false, &[], false);
    par_serving.tokenizer = Arc::clone(&tok);
    let mut ser_serving = replay_serving(false, &[], false);
    ser_serving.tokenizer = Arc::clone(&tok);

    let specs = [
        (0i64, Some(schema_a.clone()), 16u32, true),
        (1, Some(schema_b.clone()), 16, true),
        (2, None, 16, true),
        (3, Some(schema_a.clone()), 3, true), // hits budget on step 3
        (4, Some(schema_b.clone()), 16, false), // uncommitted row
        (5, Some(schema_a.clone()), 16, true), // completes via -1 sentinel on step 4
    ];
    let mut par_clients = Vec::new();
    let mut ser_clients = Vec::new();
    let mut par_live = Vec::new();
    let mut ser_lanes: Vec<Option<Live>> = Vec::new();
    let mut commit_mask = Vec::new();
    for (slot, schema, budget, do_commit) in &specs {
        let (pl, pc) = make_lane(*slot, schema.clone(), *budget);
        par_clients.push(pc);
        par_live.push(pl);
        let (sl, sc) = make_lane(*slot, schema.clone(), *budget);
        ser_clients.push(sc);
        ser_lanes.push(Some(sl));
        commit_mask.push(*do_commit);
    }

    // Track per-slot sequences; remove finished lanes in lockstep.
    let mut active_slots: Vec<usize> = (0..specs.len()).collect();
    for step in 0..seq_a.len() {
        let mut sampled = Vec::with_capacity(active_slots.len());
        let terminal = vec![false; active_slots.len()];
        let mut step_commit = Vec::with_capacity(active_slots.len());
        for &orig in &active_slots {
            let t = match orig {
                0 | 3 => seq_a[step],
                1 | 4 => seq_b[step],
                2 => 9, // plain token `x`
                5 => {
                    if step == 4 {
                        -1 // grammar completion without token
                    } else {
                        seq_a[step]
                    }
                }
                _ => unreachable!(),
            };
            sampled.push(t);
            step_commit.push(commit_mask[orig]);
        }
        let par_done = par_serving
            .commit_dense_publications(&mut par_live, &sampled, &terminal, None, &step_commit)
            .expect("parallel multi-lane commit");

        let mut ser_done = Vec::new();
        let mut next_active = Vec::new();
        for (pos, &orig) in active_slots.iter().enumerate() {
            let mut single = vec![ser_lanes[orig].take().unwrap()];
            let done = ser_serving
                .commit_dense_publications(
                    &mut single,
                    &[sampled[pos]],
                    &[terminal[pos]],
                    None,
                    &[step_commit[pos]],
                )
                .expect("serial single-lane commit");
            if let Some(d) = done.into_iter().next() {
                ser_done.push(d);
            } else {
                ser_lanes[orig] = single.into_iter().next();
                next_active.push(orig);
            }
        }
        assert_eq!(par_done.len(), ser_done.len(), "step {step} done count");
        for (p, s) in par_done.iter().zip(ser_done.iter()) {
            assert_eq!(p.slot, s.slot);
            assert_eq!(p.out, s.out);
            assert_eq!(p.stopped, s.stopped);
            assert_eq!(p.done, s.done);
            assert_eq!(p.generated, s.generated);
            assert_eq!(p.pending, s.pending);
            assert_eq!(
                p.grammar.as_ref().map(|g| (g.complete, &g.mask)),
                s.grammar.as_ref().map(|g| (g.complete, &g.mask)),
            );
        }
        active_slots = next_active;
        assert_eq!(par_live.len(), active_slots.len());
        for (p, &orig) in par_live.iter().zip(active_slots.iter()) {
            let s = ser_lanes[orig].as_ref().unwrap();
            assert_eq!(p.slot, s.slot);
            assert_eq!(p.out, s.out);
            assert_eq!(p.generated, s.generated);
            assert_eq!(p.pending, s.pending);
            assert_eq!(
                p.grammar.as_ref().map(|g| (g.complete, &g.mask)),
                s.grammar.as_ref().map(|g| (g.complete, &g.mask)),
                "step {step} slot {} grammar state",
                p.slot
            );
        }
    }

    // 2. Lowest-row grammar error precedence AND every lane keeps its GrammarLane on error.
    let mut err_serving = replay_serving(false, &[], false);
    err_serving.tokenizer = Arc::clone(&tok);
    let (l0, _c0) = make_lane(0, Some(schema_a.clone()), 16);
    let (l1, _c1) = make_lane(1, Some(schema_a.clone()), 16);
    let (l2, _c2) = make_lane(2, Some(schema_b.clone()), 16);
    let (l3, _c3) = make_lane(3, Some(schema_b), 16);
    let mut err_live = vec![l0, l1, l2, l3];
    // Lane 0 gets valid `{` (0); lane 1 gets invalid `1` (7); lane 2 gets valid `{` (0);
    // lane 3 gets invalid `x` (9). Row 1's error must beat row 3's error.
    let err = err_serving
        .commit_dense_publications(&mut err_live, &[0, 7, 0, 9], &[false; 4], None, &[true; 4])
        .err()
        .expect("invalid grammar tokens must fail");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("rejects"),
        "expected grammar rejection error, got: {msg}"
    );
    // Verify the exact same error as serial single-lane commit on row 1 (not row 3).
    let (mut ref_l1, _rc1) = make_lane(1, Some(schema_a), 16);
    let ref_err = ref_l1.grammar.as_mut().unwrap().advance(&[7]).unwrap_err();
    assert_eq!(err.to_string(), ref_err.to_string());
    assert!(
        err_live.iter().all(|l| l.grammar.is_some()),
        "every lane must retain its GrammarLane even after a batch error"
    );
}
